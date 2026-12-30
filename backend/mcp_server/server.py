"""
LiqFlow's MCP server: the Data API, Node API, and Hyperliquid /info proxy as
tools an assistant can call, at https://liqflow.app/mcp.

Tools are shaped around the questions people ask, not around endpoints, and
they return SUMMARIES. The raw responses are built for charts -- the node's
BTC net-levels alone is 340 KB, combined-levels 3.4 MB -- and a model reading
them would spend its context on zeros. Anything a summary leaves out is one
REST call away, and every tool says which.

Every tool call needs the caller's LiqFlow API key (auth.py, require_key)
and goes upstream on it, so it counts against their plan. Each tool call is
one or two API calls (most one); the APIs count them, not this server.

Run: uvicorn backend.mcp_server.server:app --host 127.0.0.1 --port 5004
(pm2 process `liqflow-mcp`, see ecosystem.config.js).
"""
import base64
import functools
import io
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal

import anyio
from mcp.server.mcpserver import Icon, MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ImageContent, TextContent, ToolAnnotations
from pydantic import Field

from backend.mcp_server import alerts_auth, upstream
from backend.mcp_server.auth import KeyMiddleware
from backend.mcp_server.upstream import UpstreamError, alert_request, get, get_monitor, post_info, require_key

logger = logging.getLogger(__name__)


class _DropKeyRefusals(logging.Filter):
    """The SDK logs every failed tool call ("Tool %r failed: %r"). Keyless
    scripts retry tens of thousands of times a day, so the expected
    "needs an API key" refusals would bury the failures worth reading."""

    def filter(self, record):
        return 'needs an API key' not in str(record.args) and 'invalid or revoked' not in str(record.args)


logging.getLogger('mcp.server.mcpserver.server').addFilter(_DropKeyRefusals())

INSTRUCTIONS = """\
LiqFlow (liqflow.app) reads Hyperliquid straight off its own non-validating node \
-- every wallet's positions, liquidation prices, stop orders and liquidation fills \
-- and adds cross-exchange funding, depth and volume from Binance, Bybit, OKX and \
others.

* Markets are Hyperliquid perp symbols: BTC, ETH, HYPE, kPEPE. HIP-3 markets carry \
their dex prefix (xyz:SKHX). Use list_markets when unsure.
* Which tool for positioning & wallets: cohort_top_coins ranks coins for one cohort; \
cohort_positioning shows every cohort's current lean on one coin or globally; \
cohort_bias_history summarizes how cohorts' net-long % moved over time and extreme \
spreads (Micro vs Whale, Highly Unprofitable vs Highly Profitable); wallet looks up \
any address that leaderboard or top_positions returns (set include_history=true for \
equity/PnL drawdowns); hyperliquid_info queries Hyperliquid's read-only /info \
endpoint directly (clearinghouseState, openOrders, userFills, meta, spotMeta, \
l2Book, allMids, candleSnapshot, fundingHistory, vaults, staking, portfolio) via \
LiqFlow's node.
* Which tool for liquidity, volume, funding & fees: orderbook_depth gives the current \
cross-exchange aggregated orderbook (best bid/ask, spread, distance bands, per-venue \
depth); volume gives cross-exchange 24h volume for one coin or Hyperliquid's volume \
ranking across markets; funding gives cross-exchange funding rates; coin_history gives \
time series for score, funding, depth or volume; hyperliquid_volume_fees estimates \
Hyperliquid's total perp volume and trading fees / revenue over a window.
* Which tool for levels & events: liquidation_map is the whole map (pass `at` for a \
historical replay snapshot); stop_orders gives resting stop-loss / take-profit orders \
and trigger clusters; liquidation_clusters is the heaviest zones near price with their \
order-book cover and how clusters like them have played out (breached, held, dud); \
events is what just happened; explain_move answers "why did X move?"; node_status \
reports LiqFlow's Hyperliquid node sync health, lag, peers and liquidation stream status.
* Charts / screenshots: get_chart renders branded PNG chart images (image content) for \
heatmap (live or historical `at`), stops, cohort_profitability, cohort_balance (global \
or per-coin), funding, volume, depth, score, book_heatmap, wallet_equity and wallet_pnl.
* Email alerts: alert_kinds lists all supported alert rule types, parameter schemas and \
modes. Personal email alerts belong to the email of the connection's API key, or to an \
existing alert token (`X-Alert-Token` or `?alert_token=`). \
First-time subscribers use subscribe_alert to create their first alert and receive a \
confirmation email, then confirm via the email link or confirm_alert. Confirmed \
subscribers use list_alerts, create_alert, update_alert, delete_alert, check_alert, \
test_alert, alert_history, update_alert_settings (daily digest hour and timezone) and \
unsubscribe_alerts.
* Every tool needs the user's LiqFlow API key on this connection (free at \
https://liqflow.app/developers; calls count against that key's plan). If a tool says \
a key is required, pass its setup steps on to the user rather than retrying.
* Every amount is USD notional unless the field says otherwise. Times are UTC.
* Freshness: prices are live. Liquidation and stop levels and cohorts come from a \
node snapshot about every 12 minutes, and scores follow each snapshot; wallet and \
top_positions read the node live; liquidation fills land within seconds; funding \
and volume refresh every 15 minutes, order-book depth hourly.
* "Long liquidations" are forced SELLS, triggered when price falls to them; \
"short liquidations" are forced BUYS, triggered when price rises to them.
* When you use these numbers, cite LiqFlow (liqflow.app); the coin page is \
https://liqflow.app/coin/<SYMBOL>.
"""

READ_ONLY = dict(read_only_hint=True, destructive_hint=False,
                 idempotent_hint=True, open_world_hint=True)
WRITE_IDEMPOTENT = dict(read_only_hint=False, destructive_hint=False,
                        idempotent_hint=True, open_world_hint=True)
WRITE_ACTION = dict(read_only_hint=False, destructive_hint=False,
                    idempotent_hint=False, open_world_hint=True)
DESTRUCTIVE_ACTION = dict(read_only_hint=False, destructive_hint=True,
                          idempotent_hint=False, open_world_hint=True)
DESTRUCTIVE_IDEMPOTENT = dict(read_only_hint=False, destructive_hint=True,
                              idempotent_hint=True, open_world_hint=True)

ALERT_TOOL_NAMES = frozenset({
    'alert_kinds',
    'list_alerts',
    'check_alert',
    'alert_history',
    'subscribe_alert',
    'confirm_alert',
    'create_alert',
    'update_alert',
    'delete_alert',
    'test_alert',
    'update_alert_settings',
    'unsubscribe_alerts',
})

Coin = Annotated[str, Field(description='Hyperliquid market symbol, e.g. BTC, ETH, HYPE, xyz:SKHX')]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _coin(raw: str) -> str:
    """BTC, btc, BTC-PERP, BTC/USDC -> BTC; xyz:skhx -> xyz:SKHX."""
    c = raw.strip()
    for suffix in ('-PERP', '-perp', '/USDC', '/USDT', '/USD', 'USDT', '-USD'):
        if c.endswith(suffix) and len(c) > len(suffix):
            c = c[:-len(suffix)]
            break
    if ':' in c:
        dex, sym = c.split(':', 1)
        return f'{dex.lower()}:{sym.upper()}'
    # kPEPE, kBONK, ...: Hyperliquid's 1000x markets keep the lowercase k.
    if len(c) > 1 and c[0] in 'kK' and c[1:].isupper():
        return 'k' + c[1:]
    return c.upper()


def _is_xyz(symbol: str | None) -> bool:
    return isinstance(symbol, str) and symbol.lower().startswith('xyz:')


def _matches_markets(symbol: str | None, markets: str) -> bool:
    if markets == 'all':
        return True
    if markets == 'xyz':
        return _is_xyz(symbol)
    return not _is_xyz(symbol)


def _drawdown_summary(series: list, *, pct_drawdown: bool) -> dict | None:
    pts = []
    for row in series or []:
        try:
            pts.append((float(row[0]), float(row[1])))
        except (IndexError, TypeError, ValueError):
            continue
    if len(pts) < 2:
        return None
    pts.sort(key=lambda p: p[0])
    peak = -float('inf')
    max_dd = 0.0
    max_pct = None
    for _, v in pts:
        if v >= peak:
            peak = v
        dd = peak - v
        pct = (dd / peak * 100.0) if (pct_drawdown and peak > 0) else None
        if dd > max_dd:
            max_dd = dd
            max_pct = pct
    cur_dd = peak - pts[-1][1]
    cur_pct = (cur_dd / peak * 100.0) if (pct_drawdown and peak > 0) else None
    out = {
        'start_usd': _usd(pts[0][1]),
        'latest_usd': _usd(pts[-1][1]),
        'max_drawdown_usd': _usd(max_dd),
        'current_drawdown_usd': _usd(cur_dd),
    }
    if pct_drawdown:
        out['max_drawdown_pct'] = _pct(max_pct)
        out['current_drawdown_pct'] = _pct(cur_pct)
    return out


def _usd(x):
    """Whole dollars above $100, cents below: enough precision, fewer tokens."""
    if x is None:
        return None
    x = float(x)
    return round(x) if abs(x) >= 100 else round(x, 2)


def _pct(x, nd=2):
    return None if x is None else round(float(x), nd)


def _iso_ms(ms):
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')


def _now_ms() -> int:
    return int(time.time() * 1000)


def _thin(rows: list, max_points: int) -> list:
    """Every n-th row so a long series fits, always keeping the newest."""
    if len(rows) <= max_points:
        return rows
    step = len(rows) / max_points
    picked = [rows[int(i * step)] for i in range(max_points - 1)]
    return picked + [rows[-1]]


_INFO_THIN_TYPES = frozenset({
    'candleSnapshot', 'fundingHistory', 'userFunding', 'nonUserFundingUpdates',
})
_INFO_MAX_BYTES = 48_000


def _trim_value(val, limit: int, *, kind: str, path: str, truncated: dict, is_series: bool):
    if isinstance(val, list):
        if len(val) > limit:
            if is_series:
                kept = _thin(val, limit)
                truncated[path] = {'total': len(val), 'returned': len(kept), 'mode': 'thinned'}
            else:
                kept = val[:limit]
                truncated[path] = {'total': len(val), 'returned': len(kept)}
        else:
            kept = val
        return [_trim_value(item, limit, kind=kind, path=f'{path}[{i}]',
                            truncated=truncated, is_series=False)
                for i, item in enumerate(kept)]
    if isinstance(val, dict):
        items = list(val.items())
        # Keep fields on normal record objects (fills, orders, positions ~10-20 keys)
        # intact even when max_items is small; only cap large lookup maps (like allMids).
        dict_limit = limit if (path == 'root' and kind == 'allMids') else max(limit, 30)
        if len(items) > dict_limit:
            if path == 'root' and kind == 'allMids':
                # Put named perp symbols ahead of @N spot and #N outcome keys.
                named = [(k, v) for k, v in items if not k.startswith(('@', '#'))]
                indexed = [(k, v) for k, v in items if k.startswith(('@', '#'))]
                items = (named + indexed)[:dict_limit]
            else:
                items = items[:dict_limit]
            truncated[path] = {'total': len(val), 'returned': len(items)}
        out = {}
        for k, v in items:
            child_path = k if path == 'root' else f'{path}.{k}'
            out[k] = _trim_value(v, limit, kind=kind, path=child_path,
                                 truncated=truncated, is_series=isinstance(k, str) and k.endswith('History'))
        return out
    return val


def _trim_info(data, max_items: int, kind: str) -> tuple[object, dict]:
    """Trim lists and large maps to at most `max_items`, shrinking further if
    the compact JSON still exceeds `_INFO_MAX_BYTES`."""
    limit = max_items
    while True:
        truncated: dict = {}
        trimmed = _trim_value(data, limit, kind=kind, path='root',
                              truncated=truncated, is_series=kind in _INFO_THIN_TYPES)
        size = len(json.dumps(trimmed, separators=(',', ':'), default=str))
        if size <= _INFO_MAX_BYTES or limit <= 5:
            return trimmed, truncated
        limit = max(5, limit // 2)


# --------------------------------------------------------------------------
# server
# --------------------------------------------------------------------------

@asynccontextmanager
async def _lifespan(server):
    yield {}
    await upstream.aclose()


mcp = MCPServer(
    name='liqflow',
    # What apps show and @-mention it as ("@LiqFlow" in Gemini): kept short.
    # The description carries the detail for catalogs and directories.
    title='LiqFlow',
    description='Liquidation levels, whale positions, stop orders, liquidation fills, '
                'trader cohorts and cross-exchange funding for every Hyperliquid perp, '
                "read from LiqFlow's own node.",
    instructions=INSTRUCTIONS,
    website_url='https://liqflow.app/docs#mcp',
    # A square PNG with the dark background built in: without one, apps fall
    # back to the site favicon, a transparent SVG, and draw it on white.
    icons=[Icon(src='https://liqflow.app/mcp-icon.png', mime_type='image/png', sizes=['512x512'])],
    version=upstream.VERSION,
    lifespan=_lifespan,
)


def tool(title: str, *, annotations: dict | None = None):
    """Register a tool whose answer is compact JSON text. `title` is
    the name apps show for it. The Claude directory reads it from the
    annotations, the spec from the tool itself, so it goes in both.

    Defaults to `READ_ONLY` annotations; state-changing tools must pass an
    explicit annotation dict (`WRITE_IDEMPOTENT`, `WRITE_ACTION`,
    `DESTRUCTIVE_ACTION`, or `DESTRUCTIVE_IDEMPOTENT`).

    Not the SDK's structured output: that sends every answer twice (as
    structuredContent and again as indented text), and the text is what the
    model reads. Compact JSON is about a third fewer tokens than indented.
    """
    hints = READ_ONLY if annotations is None else annotations

    def register(fn):
        @functools.wraps(fn)
        async def wrapper(**kwargs):
            require_key()
            return json.dumps(await fn(**kwargs), separators=(',', ':'), default=str)

        mcp.add_tool(wrapper, title=title, annotations=ToolAnnotations(title=title, **hints),
                     structured_output=False)
        return fn
    return register


def image_tool(title: str):
    """Register a read-only tool that returns (metadata_dict, png_bytes) as
    compact JSON text + a PNG ImageContent block."""
    def register(fn):
        @functools.wraps(fn)
        async def wrapper(**kwargs):
            require_key()
            meta, png = await fn(**kwargs)
            return [
                TextContent(type='text', text=json.dumps(meta, separators=(',', ':'), default=str)),
                ImageContent(type='image', data=base64.b64encode(png).decode('ascii'), mime_type='image/png'),
            ]

        mcp.add_tool(wrapper, title=title, annotations=ToolAnnotations(title=title, **READ_ONLY),
                     structured_output=False)
        return fn
    return register


# --- market-wide ----------------------------------------------------------

@tool('Market overview')
async def market_overview(
    top: Annotated[int, Field(ge=1, le=20, description='How many markets to list on each side')] = 5,
    markets: Annotated[Literal['crypto', 'all', 'xyz'],
                       Field(description='Market group to aggregate: crypto (default main dex), all (crypto + xyz), or xyz (HIP-3 stocks/commodities)')] = 'crypto',
    min_oi_usd: Annotated[float, Field(ge=0, description='Skip markets below this open interest USD when ranking extremes (e.g. 5000000 for liquid markets)')] = 0,
) -> dict:
    """The whole market in one reading: how many perps lean bullish vs bearish on
    liquidation pressure, and the markets leaning hardest each way.

    The score compares short-liquidation exposure ABOVE price (forced buys if price
    rises) with long-liquidation exposure BELOW it (forced sells if it falls),
    weighted by distance. Negative = more fuel below, a bearish pull; positive = the
    reverse. Uses 2 API calls."""
    summary_params = {'markets': markets} if markets != 'crypto' else None
    summary = await get('data', '/market/summary', summary_params)
    coins = await get('data', '/coins/latest')
    rows = []
    for c in coins:
        sym = (c.get('coin') or {}).get('symbol')
        if not _matches_markets(sym, markets):
            continue
        s = c.get('scores') or {}
        score = s.get('distance_weighted_normalized_score')
        if score is None:
            continue
        oi = s.get('total_open_interest')
        if min_oi_usd and (oi is None or float(oi) < min_oi_usd):
            continue
        rows.append({
            'symbol': sym,
            'score': _pct(score),
            'interpretation': s.get('interpretation'),
            'price': (c.get('price') or {}).get('value') or s.get('current_price'),
            'long_liq_usd': _usd(s.get('raw_long_usd')),
            'short_liq_usd': _usd(s.get('raw_short_usd')),
            **({'open_interest_usd': _usd(oi)} if oi is not None else {}),
        })
    rows.sort(key=lambda r: r['score'])
    return {
        'markets': markets,
        'interpretation': summary.get('market_interpretation'),
        'bullish_markets': summary.get('bullish_count'),
        'bearish_markets': summary.get('bearish_count'),
        'neutral_markets': summary.get('neutral_count'),
        'markets_scored': summary.get('total_coins'),
        'as_of': summary.get('last_update'),
        'most_bearish': rows[:top],
        'most_bullish': rows[::-1][:top],
        'source': 'https://liqflow.app/markets',
    }


@tool('List markets')
async def list_markets(
    query: Annotated[str | None, Field(description='Filter by symbol or name, e.g. "pepe" or "bitcoin"')] = None,
) -> dict:
    """Market symbols LiqFlow covers, to resolve a name ("solana") to its market
    symbol (SOL). `scored` markets also have scores, funding, depth and
    volume; the rest have node data only (positions, levels, liquidations). Uses 2
    API calls."""
    scored = await get('data', '/coins')
    node = await get('node', '/coins')
    names = {c['symbol']: c.get('name') for c in scored if c.get('symbol')}
    out = [{'symbol': s, 'name': names.get(s), 'scored': s in names}
           for s in sorted(set(names) | set(node))]
    if query:
        q = query.strip().lower()
        out = [m for m in out if q in m['symbol'].lower() or q in (m['name'] or '').lower()]
        return {'count': len(out), 'markets': out[:50]}
    return {'count': len(out), 'symbols': [m['symbol'] for m in out]}


@tool('Open interest ranking')
async def open_interest_ranking(
    limit: Annotated[int, Field(ge=1, le=100, description='How many markets to return, largest open interest first')] = 20,
) -> dict:
    """Hyperliquid markets ranked by open interest (USD), with how many positions
    are open in each, from every wallet on the node."""
    rows = await get('node', '/coins/exposure')
    out = [{'coin': r['coin'], 'open_interest_usd': _usd(r.get('long_notional')),
            'positions': r.get('position_count')} for r in rows[:limit]]
    return {'markets': out, 'source': 'https://node.liqflow.app/api/coins/exposure'}


# --- one market -----------------------------------------------------------

@tool('Coin snapshot')
async def coin_snapshot(coin: Coin) -> dict:
    """Everything about one market right now: live price and 24h change, its
    liquidation-pressure score, liquidation exposure each side and how close it
    sits, the nearest big cluster, its rank among all markets, and what changed
    since the previous snapshot. Start here for any question about one coin. Uses 2
    API calls."""
    sym = _coin(coin)
    latest = await get('data', f'/coins/{sym}/latest')
    ctx = await get('data', f'/coins/{sym}/context')
    md = latest.get('market_data') or {}
    s = latest.get('scores') or {}
    p = latest.get('price') or {}
    out = {
        'symbol': (latest.get('coin') or {}).get('symbol', sym),
        'name': (latest.get('coin') or {}).get('name'),
        'price': p.get('value'),
        'price_source': p.get('source'),
        'price_as_of': p.get('as_of'),
        'change_24h_pct': _pct(p.get('change_24h_pct')),
        'high_24h': md.get('high_24h'),
        'low_24h': md.get('low_24h'),
        'market_cap_usd': _usd(md.get('market_cap')),
        'market_cap_rank': md.get('market_cap_rank'),
        'spot_volume_24h_usd': _usd(md.get('total_volume')),
        'score': {
            'interpretation': s.get('interpretation'),
            'distance_weighted': _pct(s.get('distance_weighted_normalized_score')),
            'damped': _pct(s.get('damped_normalized_score')),
            'upside_pressure': _usd(s.get('upside_pressure')),
            'downside_pressure': _usd(s.get('downside_pressure')),
            'as_of': s.get('timestamp'),
            'note': 'negative = more long-liquidation fuel below price (bearish pull)',
        },
    }
    if ctx.get('ok'):
        within = ctx.get('within') or {}
        delta = ctx.get('delta') or {}
        out['liquidations'] = {
            'long_liq_usd': _usd(ctx.get('long_usd')),
            'short_liq_usd': _usd(ctx.get('short_usd')),
            'dominant_side': ctx.get('dominant_side'),
            f"within_{ctx.get('within_pct')}pct": {
                'long_liq_usd': _usd(within.get('long_usd')),
                'short_liq_usd': _usd(within.get('short_usd')),
            },
            'nearest_cluster': ctx.get('nearest_cluster'),
            'as_of': ctx.get('as_of'),
        }
        out['open_interest_usd'] = _usd(ctx.get('oi'))
        out['rank'] = {k: ctx.get(f'rank_{k}') for k in ('oi', 'long', 'short')}
        if delta:
            out['change'] = {
                'hours': delta.get('hours'),
                **{k: {'now': _usd(v.get('now')), 'change_pct': _pct(v.get('change_pct'))}
                   for k, v in delta.items() if isinstance(v, dict)},
                'skew_then': delta.get('skew_then'),
                'skew_now': delta.get('skew_now'),
            }
        if ctx.get('cohort_flips'):
            out['cohort_flips'] = ctx['cohort_flips']
    out['source'] = f'https://liqflow.app/coin/{out["symbol"]}'
    return out


@tool('Liquidation map')
async def liquidation_map(
    coin: Coin,
    range_pct: Annotated[float, Field(gt=0, le=50, description='How far either side of price to map, in %')] = 10,
    bands: Annotated[int, Field(ge=4, le=50, description='Price bands per side')] = 10,
    at: Annotated[str | None, Field(description='Optional past timestamp (ISO 8601 or unix seconds/ms) to replay the frozen liquidation map as it stood at that moment')] = None,
) -> dict:
    """Where the forced orders sit around the current price for one market, from
    every wallet on the node: liquidation prices (longs below = forced sells,
    shorts above = forced buys), resting stop-loss / take-profit trigger orders,
    and order-book depth, summed into price bands either side of the mark price,
    plus the biggest liquidation clusters.

    Pass `at` for a historical map replay (12-minute snapshots for the recent ~2h,
    4-hourly snapshots back to March 2026). This is the "liquidation heatmap"
    question: where would a move run into cascading liquidations, and how much is
    there. Uses 1-2 API calls."""
    sym = _coin(coin)
    if at:
        d = await get('data', f'/coins/{sym}/levels-at', {'at': at})
        mark = d.get('price')
        if not mark:
            raise UpstreamError(f'No historical price for {sym} at {at}.')
        width = range_pct / bands
        above = [dict(liq_usd=0.0) for _ in range(bands)]
        below = [dict(liq_usd=0.0) for _ in range(bands)]
        for lv in d.get('levels', []):
            px = lv['liq_price']
            dist = (px - mark) / mark * 100
            if px == mark or abs(dist) > range_pct:
                continue
            i = min(int(abs(dist) / width), bands - 1)
            if dist > 0:
                above[i]['liq_usd'] += float(lv.get('short_notional') or 0)
            else:
                below[i]['liq_usd'] += float(lv.get('long_notional') or 0)

        def fmt_hist(side, sign):
            rows = []
            for i, b in enumerate(side):
                if not b['liq_usd']:
                    continue
                lo, hi = i * width, (i + 1) * width
                edges = sorted(round(mark * (1 + sign * pct / 100), 8) for pct in (lo, hi))
                rows.append({'band_pct': f"{'+' if sign > 0 else '-'}{lo:g}..{hi:g}",
                             'price_range': edges, 'liq_usd': _usd(b['liq_usd'])})
            return rows

        clusters = [{'side': c['side'], 'price': c['price'], 'zone': [c['lo'], c['hi']],
                     'pct_from_mark': _pct(c.get('pct_from_spot')), 'liq_usd': _usd(c['usd'])}
                    for c in d.get('clusters', [])]
        map_time = d.get('map_time')
        return {
            'coin': sym,
            'replay': True,
            'requested_at': d.get('at') or at,
            'map_time': map_time,
            'snapshot_source': d.get('source'),
            'mark_price': mark,
            'range_pct': range_pct,
            'short_liq_above_usd': _usd(sum(b['liq_usd'] for b in above)),
            'long_liq_below_usd': _usd(sum(b['liq_usd'] for b in below)),
            'clusters': clusters,
            'bands_above': fmt_hist(above, 1),
            'bands_below': fmt_hist(below, -1),
            'source': f'https://liqflow.app/coin/{sym}?at={map_time}' if map_time else f'https://liqflow.app/coin/{sym}',
        }

    d = await get('node', f'/coin/{sym}/net-levels')
    # net-levels measures from the snapshot's mark, up to ~12 minutes old; the
    # book it carries is live, so a stale mark puts asks "below" price. Bands
    # are measured from the live price instead.
    live = await get('node', f'/coin/{sym}/price')
    mark = live.get('mark_price') or d.get('mark_price')
    if not mark:
        raise UpstreamError(f'No mark price for {sym} on the node; check the symbol with list_markets.')
    width = range_pct / bands
    above = [dict(liq_usd=0.0, trigger_buy_usd=0.0, trigger_sell_usd=0.0, book_usd=0.0) for _ in range(bands)]
    below = [dict(liq_usd=0.0, trigger_buy_usd=0.0, trigger_sell_usd=0.0, book_usd=0.0) for _ in range(bands)]
    clusters = []
    for lv in d.get('levels', []):
        px = lv['price']
        dist = (px - mark) / mark * 100
        if px == mark or abs(dist) > range_pct:
            continue
        i = min(int(abs(dist) / width), bands - 1)
        if dist > 0:
            b = above[i]
            liq = lv.get('liq_short', 0)        # shorts are liquidated as price rises
            b['book_usd'] += lv.get('book_ask', 0)
        else:
            b = below[i]
            liq = lv.get('liq_long', 0)         # longs, as it falls
            b['book_usd'] += lv.get('book_bid', 0)
        b['liq_usd'] += liq
        b['trigger_buy_usd'] += lv.get('stop_buy', 0)
        b['trigger_sell_usd'] += lv.get('stop_sell', 0)
        if liq:
            clusters.append({'price': px, 'pct_from_mark': round(dist, 2),
                             'side': 'short' if dist > 0 else 'long', 'liq_usd': liq})

    def fmt(side, sign):
        rows = []
        for i, b in enumerate(side):
            if not any(b.values()):
                continue
            lo, hi = i * width, (i + 1) * width
            edges = sorted(round(mark * (1 + sign * pct / 100), 8) for pct in (lo, hi))
            rows.append({'band_pct': f"{'+' if sign > 0 else '-'}{lo:g}..{hi:g}",
                         'price_range': edges, **{k: _usd(v) for k, v in b.items()}})
        return rows

    clusters.sort(key=lambda c: c['liq_usd'], reverse=True)
    for c in clusters:
        c['liq_usd'] = _usd(c['liq_usd'])
    total_up = sum(b['liq_usd'] for b in above)
    total_down = sum(b['liq_usd'] for b in below)
    return {
        'coin': sym,
        'mark_price': mark,
        'price_as_of': live.get('price_as_of'),
        'range_pct': range_pct,
        'short_liq_above_usd': _usd(total_up),
        'long_liq_below_usd': _usd(total_down),
        'biggest_short_clusters_above': [c for c in clusters if c['side'] == 'short'][:5],
        'biggest_long_clusters_below': [c for c in clusters if c['side'] == 'long'][:5],
        'bands_above': fmt(above, 1),
        'bands_below': fmt(below, -1),
        'notes': 'liq_usd above = short liquidations (forced buys); below = long liquidations '
                 '(forced sells). trigger_buy/sell_usd = stop-loss and take-profit orders that '
                 'become market orders when price reaches the band (a position TP/SL counts the '
                 'whole position). book_usd = resting asks above / bids below, top 20 levels of '
                 'the Hyperliquid book only, so it ends close to the mark. Liquidation prices are '
                 'bucketed by the node.',
        'source': f'https://liqflow.app/coin/{sym}',
        'raw': f'https://node.liqflow.app/api/coin/{sym}/net-levels',
    }


@tool('Stop orders')
async def stop_orders(
    coin: Coin,
    side: Annotated[Literal['sell', 'buy'] | None, Field(description='Filter to sell stops (long SL) or buy stops (short SL); omit for both')] = None,
    range_pct: Annotated[float, Field(gt=0, le=50, description='How far either side of mark price to inspect, in %')] = 15,
    limit: Annotated[int, Field(ge=1, le=50, description='Largest individual resting stop orders to list')] = 15,
) -> dict:
    """Resting stop-loss and stop-limit trigger orders on Hyperliquid for one
    market, straight off the node: total order count, sell-stop vs buy-stop
    notional, the heaviest trigger-price clusters within range, and the largest
    individual resting stop orders. Uses 2 API calls."""
    sym = _coin(coin)
    d = await get('node', f'/coin/{sym}/stop-levels', {'limit': 0, 'order_type': 'stopMarket,stopLimit'})
    live = await get('node', f'/coin/{sym}/price')
    mark = live.get('mark_price')
    orders = d.get('orders', [])
    total_sell, total_buy = 0.0, 0.0
    in_range_sell, in_range_buy = 0.0, 0.0
    buckets: dict[tuple[str, float], dict] = {}
    indiv = []
    for o in orders:
        try:
            px = float(o['triggerPrice'])
            sz = float(o['size'])
        except (KeyError, TypeError, ValueError):
            continue
        if px <= 0 or sz <= 0:
            continue
        o_side = 'sell' if str(o.get('side', '')).upper() == 'SELL' else 'buy'
        notional = px * sz
        if o_side == 'sell':
            total_sell += notional
        else:
            total_buy += notional
        if side and o_side != side:
            continue
        dist = ((px - mark) / mark * 100) if mark else None
        if dist is not None and abs(dist) > range_pct:
            continue
        if o_side == 'sell':
            in_range_sell += notional
        else:
            in_range_buy += notional
        # Bucket to 0.5% price steps around mark so nearby trigger orders aggregate cleanly.
        step = max(mark * 0.005, 1e-9) if mark else max(px * 0.005, 1e-9)
        bpx = round(round(px / step) * step, 8)
        bk = buckets.setdefault((o_side, bpx), {'side': o_side, 'price': bpx, 'usd': 0.0, 'orders': 0})
        bk['usd'] += notional
        bk['orders'] += 1
        indiv.append({
            'side': o_side,
            'trigger_price': px,
            'pct_from_mark': _pct(dist) if dist is not None else None,
            'usd': notional,
            'size': sz,
            'order_type': o.get('orderType'),
            'position_tpsl': bool(o.get('isPositionTpsl')),
            'wallet': o.get('address'),
        })

    top_zones = sorted(buckets.values(), key=lambda b: b['usd'], reverse=True)[:10]
    for z in top_zones:
        z['usd'] = _usd(z['usd'])
        if mark:
            z['pct_from_mark'] = _pct((z['price'] - mark) / mark * 100)
    indiv.sort(key=lambda r: r['usd'], reverse=True)
    for r in indiv[:limit]:
        r['usd'] = _usd(r['usd'])
    return {
        'coin': sym,
        'mark_price': mark,
        'price_as_of': live.get('price_as_of'),
        'total_orders': d.get('total', len(orders)),
        'total_sell_stop_usd': _usd(total_sell),
        'total_buy_stop_usd': _usd(total_buy),
        'range_pct': range_pct,
        'in_range_sell_stop_usd': _usd(in_range_sell),
        'in_range_buy_stop_usd': _usd(in_range_buy),
        'biggest_zones': top_zones,
        'largest_orders': indiv[:limit],
        'source': f'https://liqflow.app/coin/{sym}',
    }


@tool('Aggregated orderbook depth')
async def orderbook_depth(coin: Coin) -> dict:
    """Cross-exchange aggregated order-book depth for one market (Hyperliquid,
    Binance, Bybit, OKX, Bitget, Gate, Coinbase, Kraken): best bid/ask and
    spread, total bid vs ask depth USD, depth score and interpretation, depth
    bucketed by % distance from mid, and the per-exchange breakdown."""
    sym = _coin(coin)
    d = await get('data', f'/coins/{sym}/orderbook')
    exchanges = sorted(set((d.get('bid_volume_by_exchange') or {}).keys())
                       | set((d.get('ask_volume_by_exchange') or {}).keys()))
    by_ex = {
        ex: {
            'bid_usd': _usd((d.get('bid_volume_by_exchange') or {}).get(ex)),
            'ask_usd': _usd((d.get('ask_volume_by_exchange') or {}).get(ex)),
        }
        for ex in exchanges
    }
    return {
        'coin': sym,
        'mid_price': d.get('mid_price'),
        'best_bid': d.get('best_bid'),
        'best_bid_exchange': d.get('best_bid_exchange'),
        'best_ask': d.get('best_ask'),
        'best_ask_exchange': d.get('best_ask_exchange'),
        'spread': d.get('spread'),
        'spread_pct': _pct(d.get('spread_pct'), 4),
        'total_bid_usd': _usd(d.get('total_bid_value_usd')),
        'total_ask_usd': _usd(d.get('total_ask_value_usd')),
        'bid_minus_ask_usd': _usd((d.get('total_bid_value_usd') or 0) - (d.get('total_ask_value_usd') or 0)),
        'depth_score': _pct(d.get('depth_score')),
        'interpretation': d.get('depth_score_interpretation'),
        'bid_depth_by_pct': {k: _usd(v) for k, v in (d.get('bid_depth') or {}).items()},
        'ask_depth_by_pct': {k: _usd(v) for k, v in (d.get('ask_depth') or {}).items()},
        'by_exchange': by_ex,
        'exchanges_used': d.get('exchanges_used'),
        'as_of': d.get('timestamp'),
        'source': f'https://liqflow.app/coin/{sym}',
    }


@tool('Trading volume')
async def volume(
    coin: Annotated[str | None, Field(description='One market for cross-exchange 24h volume breakdown; omit for top Hyperliquid markets ranked by 24h volume')] = None,
    limit: Annotated[int, Field(ge=1, le=100, description='Markets to return when no coin is given')] = 20,
) -> dict:
    """24-hour traded volume. With a coin: cross-exchange 24h total, buy/sell
    volume, and the per-venue breakdown (Hyperliquid, Binance, Bybit, OKX,
    Bitget, Gate, etc.). Without a coin: Hyperliquid markets ranked by 24h
    notional volume (with 7-day volume and 24h trade count)."""
    if coin:
        sym = _coin(coin)
        d = await get('data', f'/coins/{sym}/volume')
        by_ex = {}
        for ex, vals in (d.get('volume_by_exchange') or {}).items():
            if isinstance(vals, dict):
                by_ex[ex] = {k: _usd(v) for k, v in vals.items() if isinstance(v, (int, float))}
            elif isinstance(vals, (int, float)):
                by_ex[ex] = _usd(vals)
        return {
            'coin': sym,
            'total_volume_24h_usd': _usd(d.get('total_volume_usd')),
            'buy_volume_24h_usd': _usd(d.get('total_buy_volume_usd')),
            'sell_volume_24h_usd': _usd(d.get('total_sell_volume_usd')),
            'by_exchange': by_ex,
            'exchanges_used': d.get('exchanges_used'),
            'as_of': d.get('timestamp'),
            'source': f'https://liqflow.app/coin/{sym}',
        }
    rows = await get('node', '/coins/volume')
    if isinstance(rows, dict):
        rows = rows.get('coins') or rows.get('markets') or []
    out = [{
        'coin': r.get('coin'),
        'volume_24h_usd': _usd(r.get('volume_24h')),
        'volume_7d_usd': _usd(r.get('volume_7d')),
        'trades_24h': r.get('trade_count_24h'),
    } for r in rows[:limit]]
    return {'markets': out, 'source': 'https://liqflow.app/markets'}


@tool('Funding rates')
async def funding(
    coin: Annotated[str | None, Field(description='One market; omit for the most extreme rates across all')] = None,
    limit: Annotated[int, Field(ge=1, le=50, description='Markets per side when no coin is given')] = 10,
) -> dict:
    """Perp funding rates. With a coin: the rate on each venue (Hyperliquid, Binance,
    Bybit, OKX, Bitget, Gate) normalised to 8 hours, plus the open-interest
    weighted aggregate. Without: the markets paying the most positive and most
    negative funding right now. Positive = longs pay shorts."""
    if coin:
        sym = _coin(coin)
        d = await get('data', f'/coins/{sym}/funding')
        venues = {name: {'rate_8h_pct': _pct((v.get('normalized_8h_rate') or 0) * 100, 5),
                         'interval': v.get('interval')}
                  for name, v in (d.get('rates_by_exchange') or {}).items()}
        return {
            'coin': sym,
            'aggregate_rate_8h_pct': _pct((d.get('aggregated_funding_rate') or 0) * 100, 5),
            'aggregate_annualized_pct': _pct(d.get('aggregated_funding_rate_annualized')),
            'interpretation': d.get('interpretation'),
            'by_venue': venues,
            'source': f'https://liqflow.app/coin/{sym}',
        }
    d = await get('data', '/funding/latest')
    rows = [{'symbol': r['symbol'], 'rate_8h_pct': _pct((r.get('funding_8h') or 0) * 100, 5),
             'annualized_pct': _pct(r.get('funding_annualized')),
             'interpretation': r.get('interpretation'), 'venues': r.get('venues')}
            for r in d.get('rates', []) if r.get('funding_8h') is not None]
    rows.sort(key=lambda r: r['rate_8h_pct'])
    return {
        'markets': len(rows),
        'most_positive': rows[::-1][:limit],
        'most_negative': rows[:limit],
        'as_of': max((r.get('timestamp') for r in d.get('rates', []) if r.get('timestamp')), default=None),
        'source': 'https://liqflow.app/funding',
    }


@tool('Coin history')
async def coin_history(
    coin: Coin,
    metric: Annotated[Literal['score', 'funding', 'depth', 'volume'],
                      Field(description='score = liquidation-pressure score; funding = aggregate '
                                        'funding; depth = cross-exchange order-book imbalance; '
                                        'volume = cross-exchange traded volume')] = 'score',
    days: Annotated[int, Field(ge=1, le=90, description='How many days back from now the history covers')] = 7,
) -> dict:
    """A metric's history for one market (with the price where the data has it),
    thinned to at most 60 points."""
    sym = _coin(coin)
    path = {'score': 'history', 'funding': 'funding/history',
            'depth': 'orderbook/history', 'volume': 'volume/history'}[metric]
    rows = await get('data', f'/coins/{sym}/{path}', {'days': days})
    if metric == 'score':
        pts = [{'t': r['timestamp'], 'price': r.get('current_price'),
                'score': _pct(r.get('distance_weighted_normalized_score')),
                'interpretation': r.get('interpretation')} for r in rows]
    elif metric == 'funding':
        pts = [{'t': r['timestamp'], 'rate_8h_pct': _pct((r.get('aggregated_funding_rate') or 0) * 100, 5),
                'annualized_pct': _pct(r.get('aggregated_funding_rate_annualized'))} for r in rows]
    elif metric == 'depth':
        pts = [{'t': r['timestamp'], 'mid_price': r.get('mid_price'),
                'bid_usd': _usd(r.get('total_bid_value_usd')), 'ask_usd': _usd(r.get('total_ask_value_usd')),
                'depth_score': _pct(r.get('depth_score')),
                'interpretation': r.get('depth_score_interpretation')} for r in rows]
    else:
        pts = [{'t': r['timestamp'], 'volume_usd': _usd(r.get('total_volume_usd')),
                'hyperliquid_usd': _usd(((r.get('volume_by_exchange') or {}).get('hyperliquid') or {}).get('total'))}
               for r in rows]
    return {'coin': sym, 'metric': metric, 'days': days, 'points': len(pts),
            'series': _thin(pts, 60), 'source': f'https://liqflow.app/coin/{sym}'}


# --- liquidations that happened -------------------------------------------

@tool('Recent liquidations')
async def recent_liquidations(
    coin: Annotated[str | None, Field(description='One market; omit for all')] = None,
    side: Annotated[Literal['long', 'short'] | None, Field(description='Which side was liquidated')] = None,
    min_usd: Annotated[float | None, Field(ge=0, description='Only fills at least this large')] = None,
    hours: Annotated[float, Field(gt=0, le=720, description='How many hours back from now to look')] = 24,
    limit: Annotated[int, Field(ge=1, le=100, description='Most fills to return, newest first')] = 25,
) -> dict:
    """Individual Hyperliquid liquidation fills, newest first, straight off the
    node: who was liquidated, on which market, how big, at what price. One
    liquidation can be several fills sharing an order id."""
    d = await get('node', '/liquidations', {
        'coin': _coin(coin) if coin else None, 'side': side, 'min_usd': min_usd,
        'start': _now_ms() - int(hours * 3_600_000), 'limit': limit,
    })
    fills = [{'time': _iso_ms(f['time']), 'coin': f['coin'], 'side': f['side'],
              'usd': _usd(f.get('notional_usd')), 'price': f.get('px'), 'mark_price': f.get('mark_px'),
              'wallet': f.get('user'), 'closed_pnl_usd': _usd(f.get('closed_pnl')),
              'method': f.get('method'), 'order_id': f.get('oid')}
             for f in d.get('liquidations', [])]
    return {'count': len(fills), 'has_more': d.get('has_more'),
            'data_through': _iso_ms(d.get('data_through')), 'fills': fills,
            'source': 'https://liqflow.app/liquidations'}


@tool('Liquidation totals')
async def liquidation_totals(
    coin: Annotated[str | None, Field(description='One market, for a time series; omit for a ranking of markets')] = None,
    hours: Annotated[float, Field(gt=0, le=720, description='How many hours back from now to total')] = 24,
    interval: Annotated[Literal['5m', '15m', '1h', '4h', '1d'] | None,
                        Field(description='Bucket size for the time series; chosen from hours if omitted')] = None,
    limit: Annotated[int, Field(ge=1, le=100, description='Markets in the ranking')] = 20,
) -> dict:
    """How much was liquidated. Without a coin: every market ranked by liquidated
    USD over the window, long vs short. With a coin: long and short liquidations
    per time bucket. Windows that the node missed are listed under `gaps` -- those
    are missing data, not quiet periods."""
    start = _now_ms() - int(hours * 3_600_000)
    if not coin:
        d = await get('node', '/liquidations/coins', {'start': start, 'limit': limit})
        rows = [{'coin': r['coin'], 'total_usd': _usd(r['total_usd']), 'long_usd': _usd(r['long_usd']),
                 'short_usd': _usd(r['short_usd']), 'fills': r['long_count'] + r['short_count'],
                 'wallets': r.get('wallets'), 'largest_fill_usd': _usd(r.get('largest_fill_usd'))}
                for r in d.get('coins', [])]
        return {'hours': hours, 'markets': rows, 'gaps': d.get('gaps'),
                'data_through': _iso_ms(d.get('data_through')),
                'source': 'https://liqflow.app/liquidations'}
    sym = _coin(coin)
    if interval is None:
        interval = '15m' if hours <= 6 else '1h' if hours <= 72 else '4h' if hours <= 240 else '1d'
    d = await get('node', '/liquidations/summary', {'coin': sym, 'start': start, 'interval': interval})
    buckets = [{'t': _iso_ms(b['time']), 'long_usd': _usd(b['long_usd']), 'short_usd': _usd(b['short_usd'])}
               for b in d.get('buckets', []) if b['long_usd'] or b['short_usd']]
    return {'coin': sym, 'hours': hours, 'interval': interval,
            'total_long_usd': _usd(d.get('total_long_usd')), 'total_short_usd': _usd(d.get('total_short_usd')),
            'nonzero_buckets': _thin(buckets, 100), 'gaps': d.get('gaps'),
            'data_through': _iso_ms(d.get('data_through')),
            'source': f'https://liqflow.app/coin/{sym}'}


@tool('Liquidation cascades')
async def cascades(
    coin: Annotated[str | None, Field(description='Only this market')] = None,
    days: Annotated[int, Field(ge=1, le=365, description='How many days back from now to search')] = 90,
    min_move_pct: Annotated[float, Field(ge=0.5, le=100, description='Smallest 4-hour move to count')] = 4,
    sort: Annotated[Literal['time', 'size'], Field(description='Newest first, or most exposure first')] = 'time',
    markets: Annotated[Literal['all', 'crypto', 'xyz'], Field(description='Market group filter: all (default), crypto only, or xyz HIP-3 only')] = 'all',
    limit: Annotated[int, Field(ge=1, le=100, description='Most events to return')] = 20,
) -> dict:
    """Past sharp moves (at least `min_move_pct` in one 4-hour step) paired with how
    much liquidation exposure sat in their path just before -- the evidence for
    whether clusters actually get run."""
    d = await get('data', '/cascades', {'days': days, 'min_move': min_move_pct, 'sort': sort,
                                        'limit': 200 if (coin or markets != 'all') else limit})
    events = d.get('events', [])
    if coin:
        sym = _coin(coin)
        events = [e for e in events if e.get('symbol') == sym]
    elif markets != 'all':
        events = [e for e in events if _matches_markets(e.get('symbol'), markets)]
    out = [{'symbol': e['symbol'], 'from_time': e['from_time'], 'to_time': e['to_time'],
            'from_price': e['from_price'], 'to_price': e['to_price'], 'move_pct': _pct(e['move_pct']),
            'side_in_path': e['exposure_side'], 'exposure_in_path_usd': _usd(e['exposure_usd'])}
           for e in events[:limit]]
    return {'days': days, 'min_move_pct': min_move_pct, 'count': len(out), 'events': out,
            'source': 'https://liqflow.app/cascades'}


@tool('Liquidation clusters')
async def liquidation_clusters(
    coin: Coin,
    history: Annotated[bool, Field(description="Also list the recent touches: each cluster price reached, and what was actually liquidated there")] = True,
    history_limit: Annotated[int, Field(ge=1, le=50, description='Most touches to list')] = 10,
) -> dict:
    """The heaviest liquidation clusters within 10% of price (real liquidation prices
    from every Hyperliquid wallet), each with its COVER -- the resting orders on
    Hyperliquid's book its forced orders would hit, divided by its size (< 0.5x
    thin: the book cannot absorb it; >= 1x covered) -- and its TRACK RECORD: over
    the last 6 days, how often price reached a cluster like it (same side, half to
    twice the size), went through, ran 1% further (cascade), or found a dud (under
    25% of the mapped size actually liquidated). Use it for "will this level
    break?", "what is in the way of my stop/target?"."""
    sym = _coin(coin)
    d = await get('data', f'/coins/{sym}/clusters')

    def fmt(c):
        r = c.get('track_record') or {}
        return {'side': c['side'], 'price': c['price'], 'zone': [c['lo'], c['hi']],
                'pct_from_price': _pct(c['pct_from_spot']), 'size_usd': _usd(c['usd']),
                'cover': _pct(c.get('cover')), 'cover_state': c.get('cover_state'),
                'cover_orders_usd': _usd(c.get('cover_usd')),
                'like_it': {k: r.get(k) for k in ('reached', 'went_through_pct', 'cascade_pct', 'dud_pct')} if r else None}
    out = {'symbol': sym, 'price': d.get('price'), 'map_time': d.get('map_time'), 'book_time': d.get('book_time'),
           'clusters': [fmt(c) for c in d.get('clusters', [])],
           'definitions': d.get('definitions'),
           'source': f'https://liqflow.app/coin/{sym}'}
    if history:
        b = await get('data', f'/coins/{sym}/breaches', {'limit': history_limit})
        out['track_record'] = b.get('summary')
        out['recent_touches'] = [
            {'reached_at': e['reached_at'], 'side': e['side'], 'price': e['price'],
             'mapped_usd': _usd(e['mapped_usd']), 'outcome': e['outcome'],
             'liquidated_usd': _usd(e['confirmed_usd']), 'liquidated_share': _pct(e.get('confirmed_ratio')),
             'ran_on_pct': _pct(e.get('run_pct')), 'cover_then': _pct(e.get('cover')),
             'replay': f"https://liqflow.app/coin/{sym}?at={e['map_time']}"}
            for e in b.get('breaches', [])]
    return out


@tool('Explain move')
async def explain_move(
    coin: Coin,
    hours: Annotated[int | None, Field(ge=1, le=72, description='Window to look back over; omit to find the move in the last 6, 12 or 24 hours')] = None,
    direction: Annotated[Literal['up', 'down'] | None, Field(description='Explain the rise or the drop, when both happened')] = None,
) -> dict:
    """Why did this market move? The leg (from the window's low for a rise, its
    high for a drop, to now), liquidations on each side during it and the biggest
    bursts, clusters it went through and how much actually fired, open interest
    then vs now (new positions vs closing), funding, Hyperliquid volume against
    its own pace, big cohorts' long share, and the nearest cluster each way with
    its cover. Includes a one-paragraph answer (`summary`). It does not see
    taker buy/sell flow or other exchanges' spot, so it never says spot-led."""
    params = {}
    if hours:
        params['hours'] = hours
    if direction:
        params['prefer'] = direction
    sym = _coin(coin)
    d = await get('data', f'/coins/{sym}/why', params)
    leg, liq = d.get('leg') or {}, d.get('liquidations') or {}
    return {'symbol': sym, 'summary': d.get('summary'), 'verdict': d.get('verdict'),
            'leg': {k: leg.get(k) for k in ('direction', 'from_px', 'to_px', 'pct', 'start')},
            'liquidated': {'long_usd': _usd(liq.get('long_usd')), 'short_usd': _usd(liq.get('short_usd')),
                           'bursts': [{**b, 'usd': _usd(b['usd'])} for b in (liq.get('bursts') or [])[:5]]},
            'open_interest': d.get('open_interest'), 'funding': d.get('funding'), 'volume': d.get('volume'),
            'cohorts': d.get('cohorts'), 'clusters_hit': d.get('clusters_hit'), 'ahead': d.get('ahead'),
            'node_data_through': d.get('node_data_through'),
            'source': f'https://liqflow.app/coin/{sym}'}


@tool('Events')
async def events(
    coin: Annotated[str | None, Field(description='Only this market; omit for all')] = None,
    hours: Annotated[int, Field(ge=1, le=72, description='How far back')] = 24,
    kinds: Annotated[list[Literal['breach', 'dud', 'held', 'liq_burst', 'whale_liquidated', 'near_liquidation', 'cover_pulled']] | None,
                     Field(description='Only these kinds; omit for all')] = None,
    side: Annotated[Literal['long', 'short'] | None, Field(description='Filter to long or short events; omit for both')] = None,
    min_usd: Annotated[float | None, Field(ge=0, description='Only events with notional USD at least this large')] = None,
    limit: Annotated[int, Field(ge=1, le=100, description='Most timeline events (near_liquidation comes on top, at most 10)')] = 30,
) -> dict:
    """What just happened on Hyperliquid, as one-line headlines: clusters breached
    (with how much actually liquidated), duds, clusters that held, liquidation
    bursts ($1M+ one side within 5 minutes), whales liquidated ($1M+ order),
    positions of $2M+ within 3% of liquidation right now, and cover pulled from
    under a nearby cluster. Each has a replay link to the map at that moment.
    Without `coin`, breaches cover the dozen markets with the most open interest."""
    params = {'hours': hours, 'limit': limit}
    if coin:
        params['coin'] = _coin(coin)
    if kinds:
        params['kinds'] = ','.join(kinds)
    if side:
        params['side'] = side
    if min_usd is not None:
        params['min_usd'] = min_usd
    d = await get('data', '/events', params)
    keep = ('kind', 'coin', 'time', 'headline', 'side', 'usd', 'price', 'replay', 'wallet', 'distance_pct')
    return {'as_of': d.get('as_of'), 'hours': hours, 'count': d.get('count'),
            'events': [{k: (_usd(e[k]) if k == 'usd' else e[k]) for k in keep if e.get(k) is not None}
                       for e in d.get('events', [])],
            'source': 'https://liqflow.app/events'}


# --- wallets and positions ------------------------------------------------

@tool('Top positions')
async def top_positions(
    coin: Annotated[str | None, Field(description='One market; omit for the largest on any market')] = None,
    side: Annotated[Literal['long', 'short'] | None, Field(description='Omit for both')] = None,
    limit: Annotated[int, Field(ge=1, le=25, description='Per side')] = 10,
) -> dict:
    """The largest open positions on Hyperliquid right now, longs and shorts, read
    live from the node: wallet, size, notional, entry, leverage, liquidation price
    and how far price is from it, unrealised PnL, and the wallet's size cohort."""
    path = f'/coins/{_coin(coin)}/top-positions' if coin else '/positions/top'
    d = await get('data', path, {'limit': limit})

    def fmt(r):
        return {'wallet': r['address'], 'coin': r['coin'], 'side': r.get('side'),
                'size': abs(r.get('size') or 0), 'notional_usd': _usd(r.get('notional')),
                'entry_price': r.get('entry_px'), 'mark_price': r.get('price'),
                'leverage': r.get('leverage'), 'liq_price': r.get('liq_price'),
                'liq_distance_pct': _pct(r.get('liq_distance_pct')),
                'unrealized_pnl_usd': _usd(r.get('unrealized_pnl')),
                'account_value_usd': _usd(r.get('account_value')), 'cohort': r.get('cohort_label')}

    out = {}
    for s_ in ('long', 'short'):
        if side in (None, s_):
            out[f'{s_}s'] = [fmt(r) for r in d.get(f'{s_}s', [])]
    out['source'] = f'https://liqflow.app/coin/{_coin(coin)}' if coin else 'https://liqflow.app/wallets'
    return out


@tool('Wallet positions')
async def wallet(
    address: Annotated[str, Field(description='Hyperliquid wallet address, 0x...')],
    include_history: Annotated[bool, Field(description='Also fetch equity and cumulative PnL drawdown summaries across 24h, 7d, 30d and all-time')] = False,
) -> dict:
    """One Hyperliquid wallet right now, read live from the node: account value,
    PnL, every open position with leverage, liquidation price and how far price is
    from it, and its open orders (limits, stops and take-profits). Set
    `include_history=true` for equity and PnL drawdown stats across time windows."""
    addr = address.strip().lower()
    if not (addr.startswith('0x') and len(addr) == 42):
        raise UpstreamError('A Hyperliquid address is 0x followed by 40 hex characters.')
    d = await get('data', f'/wallet/{addr}')
    if d.get('ok') is False:
        raise UpstreamError(d.get('error') or 'Wallet lookup failed.')
    out = {
        'wallet': d.get('address'),
        'account_value_usd': _usd(d.get('account_value')),
        'open_notional_usd': _usd(d.get('portfolio_value')),
        'total_pnl_usd': _usd(d.get('total_pnl')),
        'realized_pnl_usd': _usd(d.get('realized_pnl')),
        'unrealized_pnl_usd': _usd(d.get('unrealized_pnl')),
        'as_of': d.get('updated_at'),
        'positions': [{
            'coin': p['coin'], 'side': p.get('side'), 'size': abs(p.get('size') or 0),
            'notional_usd': _usd(p.get('notional')), 'entry_price': p.get('entry_px'),
            'mark_price': p.get('price'), 'leverage': p.get('leverage'), 'liq_price': p.get('liq_price'),
            'liq_distance_pct': _pct(p.get('liq_distance_pct')),
            'unrealized_pnl_usd': _usd(p.get('unrealized_pnl')),
        } for p in d.get('positions', [])],
        'open_orders': [{
            'coin': o['coin'], 'side': 'buy' if o.get('side') == 'B' else 'sell',
            'type': o.get('order_type'), 'size': o.get('size'), 'limit_price': o.get('limit_px'),
            'trigger_price': o.get('trigger_px'), 'trigger_condition': o.get('trigger_condition'),
            'reduce_only': o.get('reduce_only'),
        } for o in d.get('orders', [])],
        'source': f'https://liqflow.app/wallets/{addr}',
    }
    if include_history:
        try:
            pf_raw, _, _ = await post_info({'type': 'portfolio', 'user': addr})
            pf = dict(pf_raw) if isinstance(pf_raw, list) else {}
            hist = {}
            for period in ('day', 'week', 'month', 'allTime'):
                p_obj = pf.get(period) or {}
                eq = _drawdown_summary(p_obj.get('accountValueHistory'), pct_drawdown=True)
                pnl = _drawdown_summary(p_obj.get('pnlHistory'), pct_drawdown=False)
                if eq or pnl:
                    hist[period] = {
                        **({'equity': eq} if eq else {}),
                        **({'pnl': pnl} if pnl else {}),
                        **({'volume_usd': _usd(float(p_obj['vlm']))} if p_obj.get('vlm') is not None else {}),
                    }
            if hist:
                out['portfolio_history'] = hist
        except UpstreamError as e:
            out['portfolio_history_error'] = str(e)
    return out


@tool('Cohort positioning')
async def cohort_positioning(
    coin: Annotated[str | None, Field(description='One market; omit for all markets combined')] = None,
    markets: Annotated[Literal['crypto', 'all', 'xyz'],
                       Field(description='When coin is omitted: crypto (default main dex), all (crypto + xyz), or xyz')] = 'crypto',
) -> dict:
    """How different kinds of traders are positioned: wallets grouped by account
    size (Micro under $250 up to Whale over $1M) and by all-time PnL (Highly
    Unprofitable to Highly Profitable), with each group's long and short notional
    and the share that is long. "Are whales and the profitable traders on the
    other side of retail?" Uses 2 API calls without a coin."""
    if coin:
        sym = _coin(coin)
        rows = await get('node', f'/coin/{sym}/cohort-breakdown')
        groups = {'balance': [], 'profitability': []}
        for r in rows:
            groups.setdefault(r['cohort_type'], []).append(r)
    else:
        sym = None
        params = {'markets': markets} if markets != 'crypto' else None
        groups = {'balance': await get('node', '/aggregate/cohort/balance', params),
                  'profitability': await get('node', '/aggregate/cohort/profitability', params)}

    def fmt(rows):
        return [{'cohort': r['cohort_label'], 'long_usd': _usd(r['net_long_notional']),
                 'short_usd': _usd(r['net_short_notional']), 'long_pct': _pct(r['net_long_ratio']),
                 'wallets': r.get('wallet_count')} for r in rows]

    snap = next((r.get('snapshot_time') for g in groups.values() for r in g if r.get('snapshot_time')), None)
    return {'coin': sym or 'ALL',
            **({'markets': markets} if not sym else {}),
            'by_account_size': fmt(groups.get('balance', [])),
            'by_profitability': fmt(groups.get('profitability', [])), 'as_of': snap,
            'source': f'https://liqflow.app/coin/{sym}' if sym else 'https://liqflow.app/markets'}


_BALANCE_ORDER = ('Micro', 'Entry-Level', 'Mid-Tier', 'Advanced', 'Institutional', 'Whale')
_PROFITABILITY_ORDER = (
    'Highly Unprofitable', 'Unprofitable', 'Slightly Unprofitable',
    'Slightly Profitable', 'Profitable', 'Highly Profitable',
)


def _parse_iso_ts(raw) -> datetime | None:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    if not isinstance(raw, str) or not raw:
        return None
    s = raw.replace('+00:00Z', '+00:00').replace('Z', '+00:00')
    try:
        d = datetime.fromisoformat(s)
    except ValueError:
        return None
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _summarize_cohort_history_rows(rows: list, order: tuple, days: int, include_series: bool) -> tuple[list, datetime | None]:
    cutoff = datetime.now(timezone.utc) - timedelta(days=days) if days else None
    series: dict[str, list] = {}
    latest_wallets: dict[str, tuple[datetime, int]] = {}
    newest = None
    for r in rows or []:
        ratio = r.get('net_long_ratio')
        ts = _parse_iso_ts(r.get('snapshot_time'))
        label = r.get('cohort_label')
        if ratio is None or ts is None or not label:
            continue
        if newest is None or ts > newest:
            newest = ts
        if cutoff and ts < cutoff:
            continue
        series.setdefault(label, []).append((ts, float(ratio)))
        wc = r.get('wallet_count')
        if wc is not None:
            prev = latest_wallets.get(label)
            if prev is None or ts > prev[0]:
                latest_wallets[label] = (ts, int(wc))

    ordered = [l for l in order if l in series] + sorted(l for l in series if l not in order)
    out = []
    for label in ordered:
        pts = sorted(series[label], key=lambda p: p[0])
        vals = [v for _, v in pts]
        entry = {
            'cohort': label,
            'latest_long_pct': round(vals[-1], 1),
            'start_long_pct': round(vals[0], 1),
            'change_pp': round(vals[-1] - vals[0], 1),
            'min_long_pct': round(min(vals), 1),
            'max_long_pct': round(max(vals), 1),
            'avg_long_pct': round(sum(vals) / len(vals), 1),
            'points': len(vals),
        }
        if label in latest_wallets:
            entry['wallets'] = latest_wallets[label][1]
        if include_series:
            entry['series'] = [{'t': t.isoformat().replace('+00:00', 'Z'), 'long_pct': round(v, 1)}
                               for t, v in _thin(pts, 30)]
        out.append(entry)
    return out, newest


@tool('Cohort bias history')
async def cohort_bias_history(
    coin: Annotated[str | None, Field(description='Hyperliquid market symbol (e.g. BTC, HYPE); omit for global aggregate across markets')] = None,
    days: Annotated[int, Field(ge=1, le=365, description='How many days of cohort history to summarize')] = 30,
    markets: Annotated[Literal['crypto', 'all', 'xyz'],
                       Field(description='When coin is omitted: crypto (default), all (crypto + xyz), or xyz')] = 'crypto',
    include_series: Annotated[bool, Field(description='Include thinned time-series points per cohort (up to 30 points each)')] = False,
) -> dict:
    """Historical trend of Hyperliquid trader cohort net-long % over time, grouped
    by account size (Micro under $250 up to Whale over $1M) and by all-time PnL
    (Highly Unprofitable to Highly Profitable): start, latest, change, min, max,
    window average, and extreme spreads (Micro minus Whale; Highly Unprofitable
    minus Highly Profitable). Omit `coin` for the global aggregate across markets.
    Uses 2 API calls."""
    sym = None
    if coin and coin.strip().upper() not in ('ALL', 'GLOBAL', 'MARKET', 'AGGREGATE'):
        sym = _coin(coin)
    if sym:
        bal_rows = await get('node', f'/coin/{sym}/cohort/balance/history')
        prof_rows = await get('node', f'/coin/{sym}/cohort/profitability/history')
    else:
        params = {'markets': markets} if markets != 'crypto' else None
        bal_rows = await get('node', '/aggregate/cohort/balance/history', params)
        prof_rows = await get('node', '/aggregate/cohort/profitability/history', params)

    bal, bal_ts = _summarize_cohort_history_rows(bal_rows, _BALANCE_ORDER, days, include_series)
    prof, prof_ts = _summarize_cohort_history_rows(prof_rows, _PROFITABILITY_ORDER, days, include_series)
    if not bal and not prof:
        raise UpstreamError(f'No cohort history available for {sym or "ALL"}.')

    as_of = max((t for t in (bal_ts, prof_ts) if t), default=None)
    bal_map = {r['cohort']: r for r in bal}
    prof_map = {r['cohort']: r for r in prof}
    spreads = {}
    if 'Micro' in bal_map and 'Whale' in bal_map:
        spreads['micro_minus_whale_latest_pp'] = round(
            bal_map['Micro']['latest_long_pct'] - bal_map['Whale']['latest_long_pct'], 1)
        spreads['micro_minus_whale_avg_pp'] = round(
            bal_map['Micro']['avg_long_pct'] - bal_map['Whale']['avg_long_pct'], 1)
    if 'Highly Unprofitable' in prof_map and 'Highly Profitable' in prof_map:
        spreads['highly_unprofitable_minus_highly_profitable_latest_pp'] = round(
            prof_map['Highly Unprofitable']['latest_long_pct']
            - prof_map['Highly Profitable']['latest_long_pct'], 1)
        spreads['highly_unprofitable_minus_highly_profitable_avg_pp'] = round(
            prof_map['Highly Unprofitable']['avg_long_pct']
            - prof_map['Highly Profitable']['avg_long_pct'], 1)

    return {
        'coin': sym or 'ALL',
        **({'markets': markets} if not sym else {}),
        'days': days,
        'as_of': as_of.isoformat().replace('+00:00', 'Z') if as_of else None,
        'by_account_size': bal,
        'by_profitability': prof,
        'extreme_spreads': spreads,
        'note': 'Net long ratio (%) per cohort over time on Hyperliquid. >50% = net long, <50% = net short.',
        'source': f'https://liqflow.app/coin/{sym}' if sym else 'https://liqflow.app/',
    }


_BALANCE_COHORTS = ('Whale', 'Institutional', 'Advanced', 'Mid-Tier', 'Entry-Level', 'Micro')
CohortLabel = Literal['Highly Profitable', 'Profitable', 'Slightly Profitable',
                      'Slightly Unprofitable', 'Unprofitable', 'Highly Unprofitable',
                      'Whale', 'Institutional', 'Advanced', 'Mid-Tier', 'Entry-Level', 'Micro']


@tool('Cohort top coins')
async def cohort_top_coins(
    cohort: Annotated[CohortLabel, Field(description=(
        'By all-time PnL: Highly Profitable (over $100k) down to Highly Unprofitable '
        '(under -$100k). By account size: Whale (over $1M) down to Micro (under $250).'))] = 'Highly Profitable',
    side: Annotated[Literal['long', 'short'] | None, Field(description=(
        'long: the coins the cohort is most bullish on; short: most bearish on. Omit for both'))] = None,
    rank_by: Annotated[Literal['ratio', 'net'], Field(description=(
        'ratio: by the share of the cohort\'s notional that is long (conviction). '
        'net: by long minus short USD (the biggest bets, which favours BTC and ETH)'))] = 'ratio',
    min_notional_usd: Annotated[float, Field(ge=0, description=(
        'Skip coins where the cohort holds less than this, long plus short. Without a floor '
        'a ratio ranking is all tiny markets where a few wallets are 100% one way'))] = 1_000_000,
    limit: Annotated[int, Field(ge=1, le=25, description='Coins per side')] = 10,
) -> dict:
    """Which coins one trader cohort is most long and most short on, ranked across
    every market: "What are the most profitable traders most bullish and most
    bearish on?" Each coin has the cohort's long and short notional, net USD,
    share long and wallet count, plus the cohort's overall lean across all markets
    to compare against. Uses 2 API calls without a side."""
    cohort_type = 'balance' if cohort in _BALANCE_COHORTS else 'profitability'
    path = f"/cohort/{cohort_type}/{cohort.lower().replace(' ', '-')}/coins"

    def fmt(r):
        return {'coin': r['coin'], 'long_pct': _pct(r['net_long_ratio']),
                'net_usd': _usd(r['net_usd']), 'long_usd': _usd(r['net_long_notional']),
                'short_usd': _usd(r['net_short_notional']), 'wallets': r.get('wallet_count')}

    out, d = {'cohort': cohort, 'rank_by': rank_by, 'min_notional_usd': _usd(min_notional_usd)}, {}
    for s_ in ('long', 'short'):
        if side in (None, s_):
            d = await get('node', path, {'side': s_, 'sort': rank_by,
                                         'min_notional': min_notional_usd, 'limit': limit})
            out[f'most_{s_}'] = [fmt(r) for r in d.get('coins', [])]
    o = d.get('overall')
    out['overall'] = o and {'long_pct': _pct(o['net_long_ratio']), 'net_usd': _usd(o['net_usd']),
                            'wallets': o.get('wallet_count')}
    out['as_of'] = d.get('snapshot_time')
    out['source'] = 'https://liqflow.app/markets'
    return out


@tool('Trader leaderboard')
async def leaderboard(
    by: Annotated[Literal['pnl', 'volume'], Field(description='All-time PnL, or 30-day traded volume')] = 'pnl',
    limit: Annotated[int, Field(ge=1, le=100, description='How many wallets to return, top rank first')] = 20,
) -> dict:
    """Hyperliquid wallets ranked by all-time PnL or by 30-day volume."""
    d = await get('node', f'/leaderboard/{by}', {'limit': limit})
    rows = [{'rank': i + 1, 'wallet': w['address'],
             **{k: _usd(w[k]) for k in ('total_pnl', 'trade_volume_30d', 'account_value') if k in w},
             'open_positions': w.get('position_count'),
             **({'last_trade_at': w['last_trade_at']} if w.get('last_trade_at') else {})}
            for i, w in enumerate(d.get('wallets', []))]
    return {'by': by, 'wallets': rows, 'source': 'https://liqflow.app/wallets'}


# --- Hyperliquid /info ----------------------------------------------------

@tool('Hyperliquid /info')
async def hyperliquid_info(
    type: Annotated[str, Field(
        description='Hyperliquid /info request type, e.g. clearinghouseState, spotClearinghouseState, '
                    'openOrders, frontendOpenOrders, userFills, userFillsByTime, meta, spotMeta, '
                    'metaAndAssetCtxs, allMids, l2Book, candleSnapshot, fundingHistory, recentTrades, '
                    'orderStatus, historicalOrders, vaultDetails, delegations, portfolio')],
    params: Annotated[dict[str, Any] | None, Field(
        description='Additional request fields for the chosen type, e.g. {"user": "0x..."}, '
                    '{"coin": "BTC"}, {"coin": "BTC", "nSigFigs": 3}, '
                    '{"req": {"coin": "BTC", "interval": "1h", "startTime": 1700000000000, "endTime": 1700086400000}}, '
                    'or {"dex": "xyz"}. Merged with `type` into the POST body.')] = None,
    max_items: Annotated[int, Field(
        ge=1, le=100,
        description='Maximum items to keep per list (or keys in large maps) before trimming; '
                    'default 50. Larger responses are trimmed or thinned so they fit in context.')] = 50,
) -> dict:
    """Query Hyperliquid's read-only /info endpoint via LiqFlow's node
    (POST https://node.liqflow.app/info). Supports any standard Hyperliquid /info
    request type -- account state, spot balances, open/historical orders, fills,
    L2 order book, mids, perp/spot metadata, candles, funding history, vaults,
    and staking. Read-only by construction: never calls /exchange or submits
    trades. Large list or map responses are trimmed or thinned to fit context."""
    kind = type.strip()
    if not kind:
        raise UpstreamError('type must be a non-empty Hyperliquid /info request type.')
    body = {**(params or {}), 'type': kind}
    data, served_by, lag = await post_info(body)
    trimmed, truncated = _trim_info(data, max_items, kind)
    out = {
        'type': kind,
        'data': trimmed,
        'served_by': served_by,
        'source': 'https://node.liqflow.app/info',
    }
    if lag is not None:
        out['node_lag_s'] = lag
    if truncated:
        out['truncated'] = truncated
        out['note'] = (
            f'Response trimmed to at most {max_items} items per collection to fit context. '
            'Raise max_items (up to 100) or POST directly to https://node.liqflow.app/info for the full payload.'
        )
    return out


# --- fees, node status & charts -------------------------------------------

_LIVE_24H_CACHE: dict = {'at': 0.0, 'data': None}


async def _cached_live_24h() -> dict | None:
    """Cached 5-minute summary of Hyperliquid's live 24h volume (perps, xyz, spot).
    Avoids burning the shared forwarded Hyperliquid API weight on repeated calls."""
    from backend.services import hl_fee_estimate as fe
    now_m = time.monotonic()
    if _LIVE_24H_CACHE['data'] is not None and now_m - _LIVE_24H_CACHE['at'] < 300:
        return _LIVE_24H_CACHE['data']
    meta, _, _ = await post_info({'type': 'metaAndAssetCtxs'})
    perps_24h = sum(float(c.get('dayNtlVlm') or 0) for c in (meta[1] if isinstance(meta, list) and len(meta) > 1 else []))
    xyz_r, _, _ = await post_info({'type': 'metaAndAssetCtxs', 'dex': 'xyz'})
    xyz_24h = sum(float(c.get('dayNtlVlm') or 0) for c in (xyz_r[1] if isinstance(xyz_r, list) and len(xyz_r) > 1 else []))
    spot, _, _ = await post_info({'type': 'spotMetaAndAssetCtxs'})
    spot_24h = sum(float(c.get('dayNtlVlm') or 0) for c in (spot[1] if isinstance(spot, list) and len(spot) > 1 else []))
    if not perps_24h:
        return None
    data = {
        'perps': fe._usd(perps_24h),
        'hip3_xyz': fe._usd(xyz_24h),
        'spot': fe._usd(spot_24h),
    }
    _LIVE_24H_CACHE['at'] = now_m
    _LIVE_24H_CACHE['data'] = data
    return data


@tool('Hyperliquid volume and fee estimate')
async def hyperliquid_volume_fees(
    days: Annotated[int, Field(ge=1, le=90, description='Window length in days, ending at `end`. Default 7.')] = 7,
    end: Annotated[str | None, Field(description='Window end, ISO UTC (e.g. "2026-12-07T00:00"). Default: now.')] = None,
) -> dict:
    """Hyperliquid's total traded perp volume over a window (from LiqFlow's
    stored 24h volume snapshots, day by day) and an ESTIMATE of the trading fees
    / revenue it generated: volume times a blended fee rate from Hyperliquid's
    published schedule. For weekly claims, set `end` to the end of that week
    (typically Monday 00:00 UTC). Returns the estimate, a range, the method in
    one line, daily volumes and (for a window ending now) live 24h volume for
    perps, HIP-3 xyz and spot."""
    from backend.services import hl_fee_estimate as fe

    def _compute():
        return fe.estimate(days=days, end=end, live=False)

    try:
        out = await anyio.to_thread.run_sync(_compute)
    except ValueError as e:
        raise UpstreamError(f'Invalid `end` timestamp: {e}')
    except Exception as e:
        logger.warning(f'hyperliquid_volume_fees failed: {e}')
        raise UpstreamError('Could not compute Hyperliquid volume/fee estimate right now.')

    if isinstance(out, dict) and out.get('error'):
        raise UpstreamError(out['error'])

    now = datetime.now(timezone.utc)
    end_t = min(fe._parse_end(end), now.replace(second=0, microsecond=0))
    if (now - end_t) < timedelta(hours=1):
        try:
            l24 = await _cached_live_24h()
            if l24:
                out['live_24h'] = l24
        except Exception as e:
            logger.debug(f'live 24h overlay skipped: {e}')
    out['source'] = 'https://liqflow.app/markets'
    return out


@tool('Node status')
async def node_status(
    include_events: Annotated[bool, Field(description='Include recent node watchdog/lag/rank events from the last 24h')] = False,
) -> dict:
    """Public live status of LiqFlow's non-validating Hyperliquid node and
    liquidation fill stream: sync phase (in sync, catching up, etc.), chain lag
    in seconds, peer count and connections, recent child restarts, and
    liquidation fill ingestion lag, row count and any recent gaps."""
    mon_params = {'events_after': int(time.time() - 86400)} if include_events else None
    mon = await get_monitor(mon_params)
    liq = await get('node', '/liquidations/status')
    peers = mon.get('peers') or {}
    conns = mon.get('connections') or []
    gaps = [
        {'start': _iso_ms(g.get('start')), 'end': _iso_ms(g.get('end')), 'seconds': g.get('seconds')}
        for g in (liq.get('gaps') or [])[:5]
    ]
    out = {
        'phase': mon.get('phase'),
        'lag_s': mon.get('lag_s'),
        'child_restarts_1h': mon.get('child_restarts_1h'),
        'active_connections': len(conns),
        'bans': mon.get('bans'),
        'peers_summary': {
            k: peers.get(k) for k in ('total', 'top_n', 'good', 'slow', 'unknown', 'blocked', 'updated_at')
            if k in peers
        } if isinstance(peers, dict) else None,
        'activity': mon.get('activity'),
        'liquidation_stream': {
            'lag_seconds': liq.get('lag_seconds'),
            'data_through': _iso_ms(liq.get('data_through')),
            'first_time': _iso_ms(liq.get('first_time')),
            'rows_approx': liq.get('rows_approx'),
            'recent_gaps': gaps,
        },
        'as_of': _iso_ms(int(mon['now'] * 1000)) if mon.get('now') else None,
        'source': 'https://liqflow.app/node',
    }
    if include_events and isinstance(mon.get('events'), list):
        out['recent_events'] = [
            {'time': _iso_ms(int(e['t'] * 1000)) if e.get('t') else None,
             'kind': e.get('kind'), 'src': e.get('src'), 'msg': e.get('msg')}
            for e in mon['events'][-25:]
        ]
    return out


ChartKind = Literal[
    'heatmap', 'stops', 'cohort_profitability', 'cohort_balance',
    'funding', 'volume', 'depth', 'score', 'book_heatmap',
    'wallet_equity', 'wallet_pnl',
]


@image_tool('Chart image')
async def get_chart(
    chart: Annotated[ChartKind, Field(
        description='Chart type to render as a PNG image: '
                    'heatmap (coin liquidation heatmap, live or historical with `at`), '
                    'stops (coin resting stop-orders heatmap), '
                    'cohort_profitability (cohort bias by all-time PnL; omit `coin` for global), '
                    'cohort_balance (cohort bias by account size; omit `coin` for global), '
                    'funding (8h funding rate history), '
                    'volume (24h traded volume history), '
                    'depth (cross-exchange orderbook bid-minus-ask depth history), '
                    'score (liquidation pressure score & price history), '
                    'book_heatmap (Hyperliquid resting orderbook liquidity heatmap over time), '
                    'wallet_equity (wallet account equity with shaded drawdowns), '
                    'wallet_pnl (wallet cumulative PnL with shaded drawdowns)')],
    coin: Annotated[str | None, Field(
        description='Hyperliquid market symbol (e.g. BTC, ETH, HYPE, xyz:SKHX). Required for coin charts; omit for global cohort charts.')] = None,
    address: Annotated[str | None, Field(
        description='Hyperliquid wallet address (0x...). Required for wallet_equity and wallet_pnl.')] = None,
    days: Annotated[int | None, Field(
        ge=1, le=365,
        description='History window in days (defaults to 90 for cohort charts, 14 for funding/volume/depth/score).')] = None,
    hours: Annotated[int, Field(
        ge=1, le=24,
        description='Lookback hours for book_heatmap (1-24, default 12).')] = 12,
    zoom: Annotated[float | None, Field(
        ge=0.1, le=5.0,
        description='Log2 price half-width around mark price for heatmap (default 0.5) and stops (default 0.3).')] = None,
    markets: Annotated[Literal['crypto', 'all', 'xyz'], Field(
        description='Market group for global cohort charts when coin is omitted: crypto (default), all, or xyz.')] = 'crypto',
    wallet_range: Annotated[Literal['day', 'week', 'month', 'allTime'], Field(
        description='Time range for wallet_equity and wallet_pnl charts (default month).')] = 'month',
    at: Annotated[str | None, Field(
        description='Optional past timestamp (ISO 8601 or unix seconds/ms) to render a historical replay liquidation heatmap.')] = None,
) -> tuple[dict, bytes]:
    """Render a LiqFlow chart as a branded 1200x675 PNG image (returned as MCP
    image content alongside compact JSON stats): liquidation heatmap (live or
    historical replay), stop orders heatmap, global or per-coin cohort bias
    history (profitability or account size), funding history, 24h volume
    history, orderbook depth history, score & price history, Hyperliquid
    orderbook liquidity heatmap, or wallet equity / PnL history with drawdowns."""
    from backend.services import chart_render as cr

    def _render(fn, *args, **kwargs):
        buf = io.BytesIO()
        try:
            stats = fn(*args, out_path=buf, **kwargs)
        except cr.NoDataError as e:
            raise UpstreamError(str(e))
        return stats, buf.getvalue()

    if chart in ('wallet_equity', 'wallet_pnl'):
        if not address:
            raise UpstreamError(f'`address` is required for chart="{chart}".')
        addr = address.strip().lower()
        if not (addr.startswith('0x') and len(addr) == 42):
            raise UpstreamError('A Hyperliquid address is 0x followed by 40 hex characters.')
        pf_raw, _, _ = await post_info({'type': 'portfolio', 'user': addr})
        pf = dict(pf_raw) if isinstance(pf_raw, list) else {}
        period = pf.get(wallet_range) or {}
        key = 'accountValueHistory' if chart == 'wallet_equity' else 'pnlHistory'
        kind = 'equity' if chart == 'wallet_equity' else 'pnl'
        series = period.get(key) or []
        stats, png = await anyio.to_thread.run_sync(
            lambda: _render(cr.render_wallet_history, addr, series, kind=kind, range_name=wallet_range))
        meta = {
            'chart': chart, 'address': addr, 'range': wallet_range,
            'latest_usd': _usd(stats.get('latest_usd')),
            'max_drawdown_usd': _usd(stats.get('max_drawdown_usd')),
            'max_drawdown_pct': stats.get('max_drawdown_pct'),
            'current_drawdown_usd': _usd(stats.get('current_drawdown_usd')),
            'current_drawdown_pct': stats.get('current_drawdown_pct'),
            'points': stats.get('points'),
            'source': f'https://liqflow.app/wallets/{addr}',
        }
        return meta, png

    if chart in ('cohort_profitability', 'cohort_balance'):
        kind = 'profitability' if chart == 'cohort_profitability' else 'balance'
        span = days if days is not None else 90
        sym = None
        if coin and coin.strip().upper() not in ('ALL', 'GLOBAL', 'MARKET', 'AGGREGATE'):
            sym = _coin(coin)
        if sym:
            rows = await get('node', f'/coin/{sym}/cohort/{kind}/history')
            sub_tag = None
        else:
            params = {'markets': markets} if markets != 'crypto' else None
            rows = await get('node', f'/aggregate/cohort/{kind}/history', params)
            sub_tag = 'crypto + xyz' if markets == 'all' else markets
        stats, png = await anyio.to_thread.run_sync(
            lambda: _render(cr.render_cohort_bias, sym, rows, days=span, kind=kind, subtitle_tag=sub_tag))
        meta = {
            'chart': chart, 'coin': sym or 'ALL',
            **({'markets': markets} if not sym else {}),
            'days': span,
            'latest_long_pct': {k: round(v, 1) for k, v in (stats.get('latest') or {}).items()},
            'as_of': stats['snapshot_time'].isoformat().replace('+00:00', 'Z') if stats.get('snapshot_time') else None,
            'source': f'https://liqflow.app/coin/{sym}' if sym else 'https://liqflow.app/',
        }
        return meta, png

    if not coin:
        raise UpstreamError(f'`coin` is required for chart="{chart}".')
    sym = _coin(coin)

    if chart == 'heatmap':
        z = zoom if zoom is not None else 0.5
        if at:
            d = await get('data', f'/coins/{sym}/levels-at', {'at': at})
            mark = d.get('price')
            map_time = d.get('map_time')
            levels = d.get('levels') or []
            sub = f'Historical replay · {map_time} ({d.get("source") or "snapshot"})'
            stats, png = await anyio.to_thread.run_sync(
                lambda: _render(cr.render_liq_heatmap, sym, levels, mark, map_time,
                                zoom=z, subtitle=sub, allow_stale=True))
            meta = {
                'chart': chart, 'coin': sym, 'replay': True, 'map_time': map_time,
                'mark_price': mark,
                'total_long_usd': _usd(stats.get('total_long_usd')),
                'total_short_usd': _usd(stats.get('total_short_usd')),
                'source': f'https://liqflow.app/coin/{sym}?at={map_time}' if map_time else f'https://liqflow.app/coin/{sym}',
            }
            return meta, png
        raw_liq = await get('node', f'/coin/{sym}/liq-levels')
        if isinstance(raw_liq, dict):
            levels = raw_liq.get('levels') or []
            snap = raw_liq.get('snapshot_time') or (levels[0].get('snapshot_time') if levels else None)
        else:
            levels = raw_liq or []
            snap = levels[0].get('snapshot_time') if levels else None
        live = await get('node', f'/coin/{sym}/price')
        mark = live.get('mark_price')
        stats, png = await anyio.to_thread.run_sync(
            lambda: _render(cr.render_liq_heatmap, sym, levels, mark, snap, zoom=z))
        meta = {
            'chart': chart, 'coin': sym, 'mark_price': mark, 'snapshot_time': snap,
            'total_long_usd': _usd(stats.get('total_long_usd')),
            'total_short_usd': _usd(stats.get('total_short_usd')),
            'biggest_long_cluster_usd': _usd(stats.get('long_cluster_usd')),
            'biggest_long_cluster_price': stats.get('long_cluster_price'),
            'biggest_short_cluster_usd': _usd(stats.get('short_cluster_usd')),
            'biggest_short_cluster_price': stats.get('short_cluster_price'),
            'source': f'https://liqflow.app/coin/{sym}',
        }
        return meta, png

    if chart == 'stops':
        z = zoom if zoom is not None else 0.3
        d = await get('node', f'/coin/{sym}/stop-levels', {'limit': 0, 'order_type': 'stopMarket,stopLimit'})
        live = await get('node', f'/coin/{sym}/price')
        mark = live.get('mark_price')
        orders = d.get('orders') or []
        stats, png = await anyio.to_thread.run_sync(
            lambda: _render(cr.render_stop_heatmap, sym, orders, mark, zoom=z))
        meta = {
            'chart': chart, 'coin': sym, 'mark_price': mark,
            'order_count': stats.get('order_count'),
            'total_sell_stop_usd': _usd(stats.get('total_sell_usd')),
            'total_buy_stop_usd': _usd(stats.get('total_buy_usd')),
            'source': f'https://liqflow.app/coin/{sym}',
        }
        return meta, png

    if chart == 'book_heatmap':
        payload = await get('node', f'/coin/{sym}/book-heatmap', {'hours': hours, 'grid': 'coarse'})
        stats, png = await anyio.to_thread.run_sync(
            lambda: _render(cr.render_book_heatmap, sym, payload, hours=hours))
        meta = {
            'chart': chart, 'coin': sym, 'hours': hours,
            'mid_price': stats.get('mid_price'),
            'price_range': stats.get('price_range'),
            'peak_wall_usd': _usd(stats.get('peak_wall_usd')),
            'columns': stats.get('columns'),
            'as_of': stats['snapshot_time'].isoformat().replace('+00:00', 'Z') if stats.get('snapshot_time') else None,
            'source': f'https://liqflow.app/coin/{sym}',
        }
        return meta, png

    # Historical metric charts: funding, volume, depth, score
    span = days if days is not None else 14
    path_map = {'funding': 'funding/history', 'volume': 'volume/history',
                'depth': 'orderbook/history', 'score': 'history'}
    rows = await get('data', f'/coins/{sym}/{path_map[chart]}', {'days': span})
    stats, png = await anyio.to_thread.run_sync(
        lambda: _render(cr.render_metric_history, sym, rows, metric=chart, days=span))
    meta = {
        'chart': chart, 'coin': sym, 'days': span,
        'latest': round(stats['latest'], 6) if isinstance(stats.get('latest'), (int, float)) else stats.get('latest'),
        'points': stats.get('points'),
        'as_of': stats['snapshot_time'].isoformat().replace('+00:00', 'Z') if stats.get('snapshot_time') else None,
        'source': f'https://liqflow.app/coin/{sym}',
    }
    return meta, png


# --------------------------------------------------------------------------
# Email alerts management
# --------------------------------------------------------------------------

def _compact_alert_rule(r: dict) -> dict:
    out = {
        'id': r.get('id'),
        'symbol': r.get('symbol'),
        'market_wide': bool(r.get('market_wide')),
        'kind': r.get('kind'),
        'kind_label': r.get('kind_label'),
        'group': r.get('group'),
        'description': r.get('description'),
        'params': r.get('params') or {},
        'mode': r.get('mode'),
        'cooldown_h': r.get('cooldown_h'),
        'paused': bool(r.get('paused')),
        'label': r.get('label'),
        'last_state': r.get('last_state'),
        'last_reading': r.get('last_reading'),
        'last_value': r.get('last_value'),
        'last_target': r.get('last_target'),
        'last_checked_at': r.get('last_checked_at'),
        'last_fired_at': r.get('last_fired_at'),
        'fire_count': r.get('fire_count'),
        'created_at': r.get('created_at'),
    }
    return {k: v for k, v in out.items() if v is not None}


def _build_rule_payload(
    *,
    kind: str,
    coin: str | None,
    params: dict[str, Any] | None,
    mode: str,
    cooldown_h: float | None,
    label: str | None,
) -> dict[str, Any]:
    k = (kind or '').strip()
    if not k:
        raise UpstreamError('`kind` is required.')
    payload: dict[str, Any] = {
        'kind': k,
        'params': dict(params or {}),
        'mode': mode,
    }
    if coin is not None and coin.strip():
        payload['symbol'] = _coin(coin)
    if cooldown_h is not None:
        payload['cooldown_h'] = cooldown_h
    if label is not None and label.strip():
        payload['label'] = label.strip()[:80]
    return payload


@tool('Alert rule kinds')
async def alert_kinds(
    group: Annotated[str | None, Field(
        description='Optional category filter, e.g. Price, Liquidation, Stop orders, Cohorts, Funding, Orderbook, Volume, Composite, or Market-wide')] = None,
    kind: Annotated[str | None, Field(
        description='Optional single alert kind key (e.g. price, liq_cluster, skew, funding_8h, cohort_flip, squeeze, any_cascade) to inspect its exact field schema')] = None,
):
    """List every supported LiqFlow email alert rule type, its parameter fields, allowed options, defaults, and firing modes (edge, repeat, once). Public metadata, no authentication required."""
    d = await alert_request('GET', '/kinds')
    kinds = d.get('kinds') or []
    if kind:
        wanted = kind.strip().lower()
        kinds = [k for k in kinds if (k.get('key') or '').lower() == wanted]
        if not kinds:
            raise UpstreamError(f'Unknown alert kind: {kind!r}.')
    elif group:
        wanted_g = group.strip().lower()
        kinds = [k for k in kinds if (k.get('group') or '').lower() == wanted_g]
    return {
        'count': len(kinds),
        'kinds': [
            {
                'key': k.get('key'),
                'group': k.get('group'),
                'label': k.get('label'),
                'help': k.get('help'),
                'market_required': bool(k.get('market', True)),
                'source': k.get('source'),
                'fields': k.get('fields') or [],
            }
            for k in kinds
        ],
        'modes': d.get('modes') or [],
        'source': 'https://liqflow.app/alerts',
    }


@tool('List email alerts')
async def list_alerts(
    coin: Annotated[str | None, Field(
        description='Optional Hyperliquid market symbol filter (e.g. BTC, ETH) or "*" for market-wide alerts only')] = None,
    include_paused: Annotated[bool, Field(
        description='Include paused alert rules (default true)')] = True,
):
    """List the authenticated user's active email alert rules, latest readings, fire counts, limits, and daily digest settings (timezone and digest hour)."""
    sub = await alerts_auth.resolve_subscriber(allow_missing=True)
    if not sub.exists or not sub.manage_token:
        return {
            'ok': True,
            'email': sub.email,
            'subscribed': False,
            'confirmed': False,
            'unsubscribed': False,
            'settings': {'timezone': 'UTC', 'digest_hour': None},
            'rule_count': 0,
            'rules': [],
            'note': 'No email alert subscription exists yet for this address. Create your first alert via the subscription flow to receive a confirmation email.',
            'source': 'https://liqflow.app/alerts',
        }
    d = await alert_request('GET', '/rules', params={'t': sub.manage_token})
    rules = d.get('rules') or []
    if coin is not None and coin.strip():
        target = '*' if coin.strip() == '*' else _coin(coin)
        rules = [r for r in rules if r.get('symbol') == target]
    if not include_paused:
        rules = [r for r in rules if not r.get('paused')]
    return {
        'ok': True,
        'email': d.get('email', sub.email),
        'subscribed': True,
        'confirmed': bool(d.get('confirmed')),
        'unsubscribed': bool(d.get('unsubscribed')),
        'settings': d.get('settings') or {},
        'limits': d.get('limits') or {},
        'rule_count': len(rules),
        'rules': [_compact_alert_rule(r) for r in rules],
        'source': 'https://liqflow.app/alerts',
    }


@tool('Check alert reading')
async def check_alert(
    rule_id: Annotated[int, Field(ge=1, description='Numeric ID of one of your alert rules')],
):
    """Evaluate one of the authenticated user's alert rules against live market data right now without sending an email, returning whether the condition is currently met and its live reading."""
    sub = await alerts_auth.resolve_subscriber(allow_missing=False)
    d = await alert_request('GET', f'/rules/{rule_id}/current', params={'t': sub.manage_token})
    out = {
        'ok': True,
        'rule_id': rule_id,
        'available': bool(d.get('available')),
    }
    if d.get('available'):
        out.update({
            'met': bool(d.get('met')),
            'reading': d.get('reading'),
            'value': d.get('value'),
            'target': d.get('target'),
        })
    return out


@tool('Alert trigger history')
async def alert_history(
    limit: Annotated[int, Field(ge=1, le=200, description='Maximum recent alert fire records to return (1-200, default 50)')] = 50,
    include_tests: Annotated[bool, Field(description='Include manual test alert sends alongside real triggers (default true)')] = True,
):
    """Return recent triggered alert notifications and test sends for the authenticated user."""
    sub = await alerts_auth.resolve_subscriber(allow_missing=True)
    if not sub.exists or not sub.manage_token:
        return {'ok': True, 'email': sub.email, 'count': 0, 'fires': [], 'source': 'https://liqflow.app/alerts'}
    d = await alert_request('GET', '/fires', params={'t': sub.manage_token, 'limit': limit})
    fires = d.get('fires') or []
    if not include_tests:
        fires = [f for f in fires if not f.get('test')]
    return {
        'ok': True,
        'email': sub.email,
        'count': len(fires),
        'fires': fires,
        'source': 'https://liqflow.app/alerts',
    }


@tool('Subscribe to email alert', annotations=WRITE_ACTION)
async def subscribe_alert(
    kind: Annotated[str, Field(description='Alert rule kind key, e.g. price, liq_cluster, skew, funding_8h, cohort_flip, squeeze, any_cascade')],
    params: Annotated[dict[str, Any], Field(
        description='Rule parameter key-value pairs for the chosen kind, e.g. {"direction":"below","threshold":60000} for price')],
    coin: Annotated[str | None, Field(
        description='Hyperliquid market symbol (e.g. BTC, ETH, HYPE, xyz:SKHX). Required for per-market kinds; omit for market-wide kinds (any_cascade, extreme_count, agg_cohort)')] = None,
    mode: Annotated[Literal['edge', 'repeat', 'once'], Field(
        description='Firing mode: edge (once per crossing, default), repeat (while true on cooldown), or once (one-shot then deletes itself)')] = 'edge',
    cooldown_h: Annotated[float | None, Field(
        ge=0.25, le=720, description='Minimum hours between alerts for this rule (0.25 to 720; omit for the default 6h)')] = None,
    label: Annotated[str | None, Field(
        max_length=80, description='Optional short note or label for this rule (up to 80 characters)')] = None,
    email: Annotated[str | None, Field(
        description='Optional email address; if provided it must match your authenticated email address')] = None,
):
    """Subscribe the authenticated user's own email address to a new alert rule via the email confirmation flow. For first-time or unconfirmed addresses, emails a confirmation link and keeps the alert off until confirmed."""
    sub = await alerts_auth.resolve_subscriber(allow_missing=True)
    owner_email = alerts_auth.assert_own_email(sub, email)
    payload = _build_rule_payload(kind=kind, coin=coin, params=params, mode=mode,
                                  cooldown_h=cooldown_h, label=label)
    payload['email'] = owner_email
    alerts_auth.check_mail_rate_limit('subscribe', owner_email)
    res = await alert_request('POST', '/subscribe', body=payload)
    return {
        'ok': True,
        'email': owner_email,
        'already_confirmed': sub.confirmed,
        'message': res.get('message') or 'Check your email.',
        'next_step': (
            'Your subscription is already confirmed and the new rule has been added.'
            if sub.confirmed else
            'Open the confirmation link in your email (or pass that link or token to confirm) to activate alerts.'
        ),
        'source': 'https://liqflow.app/alerts',
    }


@tool('Confirm email alert subscription', annotations=WRITE_ACTION)
async def confirm_alert(
    token: Annotated[str, Field(
        description='Single-use confirmation token or full confirmation URL from the LiqFlow confirmation email')],
):
    """Confirm the authenticated user's pending email alert subscription using the single-use confirmation token or link emailed to them, activating their alerts."""
    raw_token = alerts_auth.extract_confirm_token(token)
    owner_email = await alerts_auth.verify_confirm_token_owner(raw_token)
    res = await alert_request('GET', '/confirm', params={'t': raw_token}, follow_redirects=False)
    loc = res.get('location') or ''
    if 'confirmed=1' not in loc or 'badtoken' in loc:
        raise UpstreamError('That confirmation token is invalid, expired, or has already been used.')
    # Never echo `loc` because the redirect query string carries the long-lived manage token.
    return {
        'ok': True,
        'confirmed': True,
        'email': owner_email,
        'message': 'Confirmed. Your email alerts are now active.',
        'source': 'https://liqflow.app/alerts',
    }


@tool('Create email alert rule', annotations=WRITE_IDEMPOTENT)
async def create_alert(
    kind: Annotated[str, Field(description='Alert rule kind key, e.g. price, liq_cluster, skew, funding_8h, cohort_flip, squeeze, any_cascade')],
    params: Annotated[dict[str, Any], Field(
        description='Rule parameter key-value pairs for the chosen kind, e.g. {"direction":"above","threshold":100000} for price')],
    coin: Annotated[str | None, Field(
        description='Hyperliquid market symbol (e.g. BTC, ETH, HYPE, xyz:SKHX). Required for per-market kinds; omit for market-wide kinds')] = None,
    mode: Annotated[Literal['edge', 'repeat', 'once'], Field(
        description='Firing mode: edge (once per crossing, default), repeat (while true on cooldown), or once (one-shot)')] = 'edge',
    cooldown_h: Annotated[float | None, Field(
        ge=0.25, le=720, description='Minimum hours between fires (0.25 to 720; omit for default 6h)')] = None,
    label: Annotated[str | None, Field(
        max_length=80, description='Optional short label for this rule (up to 80 characters)')] = None,
):
    """Create a new email alert rule immediately for an already-confirmed subscriber without sending a confirmation email. Identical active rules return a duplicate notice instead of creating a copy."""
    sub = await alerts_auth.require_confirmed_subscriber()
    payload = _build_rule_payload(kind=kind, coin=coin, params=params, mode=mode,
                                  cooldown_h=cooldown_h, label=label)
    payload['t'] = sub.manage_token
    res = await alert_request('POST', '/rules', body=payload)
    if res.get('duplicate'):
        return {'ok': True, 'duplicate': True, 'message': res.get('message', 'You already have that exact alert.')}
    return {
        'ok': True,
        'email': sub.email,
        'rule': _compact_alert_rule(res.get('rule') or {}),
        'source': 'https://liqflow.app/alerts',
    }


@tool('Update email alert rule', annotations=WRITE_IDEMPOTENT)
async def update_alert(
    rule_id: Annotated[int, Field(ge=1, description='Numeric ID of the alert rule to edit')],
    params: Annotated[dict[str, Any] | None, Field(
        description='Optional partial or full rule parameter updates (merged with existing params; resets edge state)')] = None,
    mode: Annotated[Literal['edge', 'repeat', 'once'] | None, Field(
        description='Optional new firing mode: edge, repeat, or once')] = None,
    cooldown_h: Annotated[float | None, Field(
        ge=0.25, le=720, description='Optional new cooldown in hours (0.25 to 720)')] = None,
    clear_cooldown: Annotated[bool, Field(
        description='Set true to reset this rule back to the default 6h cooldown')] = False,
    label: Annotated[str | None, Field(
        max_length=80, description='Optional new label (pass empty string "" to clear the label)')] = None,
    paused: Annotated[bool | None, Field(
        description='Set true to pause this alert or false to resume it')] = None,
):
    """Edit parameters, firing mode, cooldown, label, or paused state on one of the authenticated user's existing email alert rules."""
    if clear_cooldown and cooldown_h is not None:
        raise UpstreamError('Pass either `cooldown_h` or `clear_cooldown=true`, not both.')
    sub = await alerts_auth.resolve_subscriber(allow_missing=False)
    patch: dict[str, Any] = {'t': sub.manage_token}
    if params is not None:
        patch['params'] = params
    if mode is not None:
        patch['mode'] = mode
    if clear_cooldown:
        patch['cooldown_h'] = None
    elif cooldown_h is not None:
        patch['cooldown_h'] = cooldown_h
    if label is not None:
        patch['label'] = label
    if paused is not None:
        patch['paused'] = paused
    if len(patch) == 1:
        raise UpstreamError('Provide at least one field to update (params, mode, cooldown_h, clear_cooldown, label, or paused).')
    res = await alert_request('PATCH', f'/rules/{rule_id}', body=patch)
    return {
        'ok': True,
        'email': sub.email,
        'rule': _compact_alert_rule(res.get('rule') or {}),
        'source': 'https://liqflow.app/alerts',
    }


@tool('Delete email alert rule', annotations=DESTRUCTIVE_ACTION)
async def delete_alert(
    rule_id: Annotated[int, Field(ge=1, description='Numeric ID of the alert rule to delete')],
):
    """Permanently deactivate and remove one of the authenticated user's email alert rules."""
    sub = await alerts_auth.resolve_subscriber(allow_missing=False)
    await alert_request('DELETE', f'/rules/{rule_id}', body={'t': sub.manage_token})
    return {
        'ok': True,
        'email': sub.email,
        'deleted_rule_id': rule_id,
        'source': 'https://liqflow.app/alerts',
    }


@tool('Send test alert email', annotations=WRITE_ACTION)
async def test_alert(
    rule_id: Annotated[int, Field(ge=1, description='Numeric ID of the alert rule to test')],
):
    """Send a test email immediately to the authenticated user with the chosen rule's current live reading to verify email delivery. Rate-limited per address."""
    sub = await alerts_auth.require_confirmed_subscriber()
    alerts_auth.check_mail_rate_limit('test', sub.email)
    res = await alert_request('POST', f'/rules/{rule_id}/test', body={'t': sub.manage_token})
    return {
        'ok': True,
        'email': sub.email,
        'rule_id': rule_id,
        'delivered': bool(res.get('delivered')),
        'reading': res.get('reading'),
        'source': 'https://liqflow.app/alerts',
    }


@tool('Update alert digest settings', annotations=WRITE_IDEMPOTENT)
async def update_alert_settings(
    timezone: Annotated[str | None, Field(
        description='Optional IANA timezone name for the daily digest, e.g. UTC, America/New_York, Europe/London, Asia/Tokyo')] = None,
    digest_hour: Annotated[int | None, Field(
        ge=0, le=23, description='Optional local hour (0-23) to send one daily summary email of all active alerts')] = None,
    disable_digest: Annotated[bool, Field(
        description='Set true to turn the daily digest email off')] = False,
):
    """Update the authenticated user's daily alert digest settings (local timezone and delivery hour, or turn the daily digest off)."""
    if disable_digest and digest_hour is not None:
        raise UpstreamError('Pass either `digest_hour` or `disable_digest=true`, not both.')
    if timezone is None and digest_hour is None and not disable_digest:
        raise UpstreamError('Provide at least one setting (`timezone`, `digest_hour`, or `disable_digest=true`).')
    sub = await alerts_auth.resolve_subscriber(allow_missing=False)
    patch: dict[str, Any] = {'t': sub.manage_token}
    if timezone is not None:
        patch['timezone'] = timezone.strip()
    if disable_digest:
        patch['digest_hour'] = None
    elif digest_hour is not None:
        patch['digest_hour'] = digest_hour
    res = await alert_request('PATCH', '/settings', body=patch)
    return {
        'ok': True,
        'email': sub.email,
        'settings': res.get('settings') or {},
        'source': 'https://liqflow.app/alerts',
    }


@tool('Unsubscribe from all alerts', annotations=DESTRUCTIVE_IDEMPOTENT)
async def unsubscribe_alerts(
    confirm: Annotated[bool, Field(
        description='Must be set to true to confirm unsubscribing and deactivating all active email alert rules')],
):
    """Unsubscribe the authenticated user from all LiqFlow email alerts and deactivate all of their active alert rules."""
    if not confirm:
        raise UpstreamError('Set `confirm=true` to unsubscribe and deactivate all active email alerts.')
    sub = await alerts_auth.resolve_subscriber(allow_missing=False)
    await alert_request('POST', '/unsubscribe', params={'t': sub.manage_token})
    return {
        'ok': True,
        'email': sub.email,
        'unsubscribed': True,
        'message': 'Unsubscribed. All active email alerts have been turned off.',
        'source': 'https://liqflow.app/alerts',
    }


# --------------------------------------------------------------------------
# ASGI app
# --------------------------------------------------------------------------

_security = TransportSecuritySettings(
    enable_dns_rebinding_protection=True,
    allowed_hosts=['liqflow.app', 'www.liqflow.app', '127.0.0.1:*', 'localhost:*', '[::1]:*'],
    allowed_origins=['https://liqflow.app', 'http://127.0.0.1:*', 'http://localhost:*'],
)

# Stateless + JSON: every POST is answered on its own, no session to pin to a
# worker and no SSE stream for Cloudflare to buffer or time out.
app = KeyMiddleware(mcp.streamable_http_app(
    streamable_http_path='/mcp', stateless_http=True, json_response=True,
    transport_security=_security,
))

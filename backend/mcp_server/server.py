"""
LiqFlow's MCP server: both public APIs as a handful of tools an assistant can
call, at https://liqflow.app/mcp.

Tools are shaped around the questions people ask, not around endpoints, and
they return SUMMARIES. The raw responses are built for charts -- the node's
BTC net-levels alone is 340 KB, combined-levels 3.4 MB -- and a model reading
them would spend its context on zeros. Anything a summary leaves out is one
REST call away, and every tool says which.

It is free and needs no key: tool calls go upstream with the server's own
key, or with the caller's if they send one (auth.py). Each tool call is one
or two API calls (most one); the APIs count them, not this server.

Run: uvicorn backend.mcp_server.server:app --host 127.0.0.1 --port 5004
(pm2 process `liqflow-mcp`, see ecosystem.config.js).
"""
import functools
import json
import logging
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Annotated, Literal

from mcp.server.mcpserver import Icon, MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations
from pydantic import Field

from backend.mcp_server import upstream
from backend.mcp_server.auth import KeyMiddleware
from backend.mcp_server.upstream import UpstreamError, get

logger = logging.getLogger(__name__)

INSTRUCTIONS = """\
LiqFlow (liqflow.app) reads Hyperliquid straight off its own non-validating node \
-- every wallet's positions, liquidation prices, stop orders and liquidation fills \
-- and adds cross-exchange funding, depth and volume from Binance, Bybit, OKX and \
others.

* Markets are Hyperliquid perp symbols: BTC, ETH, HYPE, kPEPE. HIP-3 markets carry \
their dex prefix (xyz:SKHX). Use list_markets when unsure.
* Which tool: cohort_top_coins ranks coins for one cohort, cohort_positioning \
shows every cohort on one coin; wallet looks up any address that leaderboard or \
top_positions returns.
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


def tool(title: str):
    """Register a read-only tool whose answer is compact JSON text. `title` is
    the name apps show for it. The Claude directory reads it from the
    annotations, the spec from the tool itself, so it goes in both.

    Not the SDK's structured output: that sends every answer twice (as
    structuredContent and again as indented text), and the text is what the
    model reads. Compact JSON is about a third fewer tokens than indented.
    """
    def register(fn):
        @functools.wraps(fn)
        async def wrapper(**kwargs):
            return json.dumps(await fn(**kwargs), separators=(',', ':'), default=str)

        mcp.add_tool(wrapper, title=title, annotations=ToolAnnotations(title=title, **READ_ONLY),
                     structured_output=False)
        return fn
    return register


# --- market-wide ----------------------------------------------------------

@tool('Market overview')
async def market_overview(
    top: Annotated[int, Field(ge=1, le=20, description='How many markets to list on each side')] = 5,
) -> dict:
    """The whole market in one reading: how many perps lean bullish vs bearish on
    liquidation pressure, and the markets leaning hardest each way.

    The score compares short-liquidation exposure ABOVE price (forced buys if price
    rises) with long-liquidation exposure BELOW it (forced sells if it falls),
    weighted by distance. Negative = more fuel below, a bearish pull; positive = the
    reverse. Uses 2 API calls."""
    summary = await get('data', '/market/summary')
    coins = await get('data', '/coins/latest')
    rows = []
    for c in coins:
        s = c.get('scores') or {}
        score = s.get('distance_weighted_normalized_score')
        if score is None:
            continue
        rows.append({
            'symbol': (c.get('coin') or {}).get('symbol'),
            'score': _pct(score),
            'interpretation': s.get('interpretation'),
            'price': (c.get('price') or {}).get('value') or s.get('current_price'),
            'long_liq_usd': _usd(s.get('raw_long_usd')),
            'short_liq_usd': _usd(s.get('raw_short_usd')),
        })
    rows.sort(key=lambda r: r['score'])
    return {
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
) -> dict:
    """Where the forced orders sit around the current price for one market, from
    every wallet on the node: liquidation prices (longs below = forced sells,
    shorts above = forced buys), resting stop-loss / take-profit trigger orders,
    and order-book depth, summed into price bands either side of the mark price,
    plus the biggest liquidation clusters.

    This is the "liquidation heatmap" question: where would a move run into
    cascading liquidations, and how much is there. Uses 2 API calls."""
    sym = _coin(coin)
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
    limit: Annotated[int, Field(ge=1, le=100, description='Most events to return')] = 20,
) -> dict:
    """Past sharp moves (at least `min_move_pct` in one 4-hour step) paired with how
    much liquidation exposure sat in their path just before -- the evidence for
    whether clusters actually get run."""
    d = await get('data', '/cascades', {'days': days, 'min_move': min_move_pct, 'sort': sort,
                                        'limit': 200 if coin else limit})
    events = d.get('events', [])
    if coin:
        sym = _coin(coin)
        events = [e for e in events if e.get('symbol') == sym]
    out = [{'symbol': e['symbol'], 'from_time': e['from_time'], 'to_time': e['to_time'],
            'from_price': e['from_price'], 'to_price': e['to_price'], 'move_pct': _pct(e['move_pct']),
            'side_in_path': e['exposure_side'], 'exposure_in_path_usd': _usd(e['exposure_usd'])}
           for e in events[:limit]]
    return {'days': days, 'min_move_pct': min_move_pct, 'count': len(out), 'events': out,
            'source': 'https://liqflow.app/cascades'}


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
) -> dict:
    """One Hyperliquid wallet right now, read live from the node: account value,
    PnL, every open position with leverage, liquidation price and how far price is
    from it, and its open orders (limits, stops and take-profits)."""
    addr = address.strip().lower()
    if not (addr.startswith('0x') and len(addr) == 42):
        raise UpstreamError('A Hyperliquid address is 0x followed by 40 hex characters.')
    d = await get('data', f'/wallet/{addr}')
    if d.get('ok') is False:
        raise UpstreamError(d.get('error') or 'Wallet lookup failed.')
    return {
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


@tool('Cohort positioning')
async def cohort_positioning(
    coin: Annotated[str | None, Field(description='One market; omit for all markets combined')] = None,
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
        groups = {'balance': await get('node', '/aggregate/cohort/balance'),
                  'profitability': await get('node', '/aggregate/cohort/profitability')}

    def fmt(rows):
        return [{'cohort': r['cohort_label'], 'long_usd': _usd(r['net_long_notional']),
                 'short_usd': _usd(r['net_short_notional']), 'long_pct': _pct(r['net_long_ratio']),
                 'wallets': r.get('wallet_count')} for r in rows]

    snap = next((r.get('snapshot_time') for g in groups.values() for r in g if r.get('snapshot_time')), None)
    return {'coin': sym or 'ALL', 'by_account_size': fmt(groups.get('balance', [])),
            'by_profitability': fmt(groups.get('profitability', [])), 'as_of': snap,
            'source': f'https://liqflow.app/coin/{sym}' if sym else 'https://liqflow.app/markets'}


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

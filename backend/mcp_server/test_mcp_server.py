"""
Tests for the MCP server, run with its own venv (the backend venv has no mcp):

    PYTHONPATH=. backend/mcp_server/venv/bin/python -m pytest -q backend/mcp_server

No network and no database: upstream.get and the key check are replaced.
scripts/mcp_smoke_test.py is the end-to-end check against the real APIs.
"""
import asyncio
import json

import httpx2
import pytest
from mcp import Client

from backend.mcp_server import auth, server, upstream


def run(coro):
    return asyncio.run(coro)


async def _call(name, args):
    async with Client(server.mcp) as c:
        res = await c.call_tool(name, args)
        return res.is_error, ''.join(x.text for x in res.content)


@pytest.fixture
def caller():
    token = upstream.current_caller.set(upstream.Caller(key='lqf_test', ip='203.0.113.9', user_agent='pytest'))
    yield
    upstream.current_caller.reset(token)


@pytest.fixture
def fake_get(monkeypatch):
    """Replace upstream.get with canned answers keyed by (api, path)."""
    answers, seen = {}, []

    async def get(api, path, params=None):
        seen.append((api, path, params))
        return answers[(api, path)]

    monkeypatch.setattr(server, 'get', get)
    return answers, seen


@pytest.mark.parametrize('raw,want', [
    ('btc', 'BTC'), (' BTC-PERP ', 'BTC'), ('ETH/USDC', 'ETH'), ('kpepe', 'KPEPE'),
    ('kPEPE', 'kPEPE'), ('xyz:skhx', 'xyz:SKHX'), ('HYPE', 'HYPE'),
])
def test_coin_normalisation(raw, want):
    assert server._coin(raw) == want


def test_thin_keeps_newest():
    rows = list(range(100))
    out = server._thin(rows, 10)
    assert len(out) == 10 and out[0] == 0 and out[-1] == 99


def test_tools_are_read_only_and_titled():
    # Both are required by the Claude connectors directory.
    tools = run(server.mcp.list_tools())
    assert len(tools) == 15
    assert all(t.annotations.read_only_hint and not t.annotations.destructive_hint for t in tools)
    assert all(t.title and t.annotations.title == t.title for t in tools)


def test_every_tool_argument_is_described():
    # Directories (mcptry's "tool quality") and models both read the per-argument
    # descriptions; one bare `limit` marks the whole tool as under-described.
    for t in run(server.mcp.list_tools()):
        bare = [k for k, v in t.input_schema.get('properties', {}).items() if not v.get('description')]
        assert not bare, f'{t.name}: {bare}'


def test_tool_descriptions_do_not_point_at_other_tools():
    # Claude directory policy: no instructions about other tools in tool
    # descriptions. Which-tool-when lives in the server's INSTRUCTIONS.
    tools = run(server.mcp.list_tools())
    named = [t.name for t in tools if '_' in t.name]  # 'wallet', 'funding' are ordinary words too
    for t in tools:
        assert not [n for n in named if n != t.name and n in t.description], t.name


def test_missing_server_key_is_a_plain_outage():
    # In-process there is no HTTP request and so no key at all -- the state a
    # server without MCP_ANON_API_KEY would be in.
    is_error, text = run(_call('funding', {'coin': 'BTC'}))
    assert is_error and 'temporarily unavailable' in text


def test_answers_are_compact_json(caller, fake_get):
    answers, _ = fake_get
    answers[('node', '/leaderboard/pnl')] = {'wallets': [
        {'address': '0xabc', 'total_pnl': 1234567.891, 'account_value': 12.345, 'position_count': 3}]}
    is_error, text = run(_call('leaderboard', {'by': 'pnl', 'limit': 1}))
    assert not is_error and '\n' not in text
    row = json.loads(text)['wallets'][0]
    assert row == {'rank': 1, 'wallet': '0xabc', 'total_pnl': 1234568, 'account_value': 12.35, 'open_positions': 3}


def test_liquidation_map_bands_by_side(caller, fake_get):
    answers, _ = fake_get
    answers[('node', '/coin/BTC/price')] = {'mark_price': 100.0, 'price_as_of': 'now'}
    answers[('node', '/coin/BTC/net-levels')] = {'mark_price': 99.0, 'levels': [
        # above: short liqs count, long liqs do not; asks are the book
        {'price': 101.5, 'liq_long': 7, 'liq_short': 500, 'stop_buy': 40, 'stop_sell': 0, 'book_bid': 0, 'book_ask': 9},
        # below: long liqs count; bids are the book
        {'price': 97.2, 'liq_long': 800, 'liq_short': 3, 'stop_buy': 0, 'stop_sell': 60, 'book_bid': 11, 'book_ask': 0},
        # outside the range: ignored
        {'price': 150.0, 'liq_long': 0, 'liq_short': 10**9, 'stop_buy': 0, 'stop_sell': 0, 'book_bid': 0, 'book_ask': 0},
    ]}
    is_error, text = run(_call('liquidation_map', {'coin': 'btc', 'range_pct': 10, 'bands': 10}))
    assert not is_error, text
    d = json.loads(text)
    assert d['mark_price'] == 100.0                       # the live price, not the snapshot's 99
    assert d['short_liq_above_usd'] == 500 and d['long_liq_below_usd'] == 800
    assert d['bands_above'] == [{'band_pct': '+1..2', 'price_range': [101.0, 102.0], 'liq_usd': 500,
                                 'trigger_buy_usd': 40, 'trigger_sell_usd': 0, 'book_usd': 9}]
    assert d['bands_below'][0]['band_pct'] == '-2..3' and d['bands_below'][0]['book_usd'] == 11
    assert d['biggest_long_clusters_below'][0]['price'] == 97.2


def test_cascades_filters_by_coin_after_asking_for_more(caller, fake_get):
    answers, seen = fake_get
    ev = dict(from_time='a', to_time='b', from_price=1, to_price=2, move_pct=5.123,
              exposure_side='short', exposure_usd=1000)
    answers[('data', '/cascades')] = {'events': [dict(ev, symbol='ETH'), dict(ev, symbol='BTC')]}
    _, text = run(_call('cascades', {'coin': 'btc', 'limit': 5}))
    assert [e['symbol'] for e in json.loads(text)['events']] == ['BTC']
    assert seen[-1][2]['limit'] == 200


def test_cohort_top_coins_asks_for_both_ends(caller, fake_get):
    answers, seen = fake_get
    overall = {'net_long_notional': 40, 'net_short_notional': 60, 'net_usd': -20,
               'net_long_ratio': 40.0, 'wallet_count': 9}
    row = {'coin': 'HYPE', 'net_long_notional': 600.4, 'net_short_notional': 400,
           'net_usd': 200.4, 'net_long_ratio': 60.01, 'wallet_count': 5}
    answers[('node', '/cohort/balance/mid-tier/coins')] = {
        'snapshot_time': 't', 'overall': overall, 'coins': [row]}
    is_error, text = run(_call('cohort_top_coins', {'cohort': 'Mid-Tier'}))
    assert not is_error, text
    d = json.loads(text)
    assert d['most_long'][0] == {'coin': 'HYPE', 'long_pct': 60.01, 'net_usd': 200, 'long_usd': 600,
                                 'short_usd': 400, 'wallets': 5}
    assert d['overall'] == {'long_pct': 40.0, 'net_usd': -20, 'wallets': 9} and d['as_of'] == 't'
    assert [p['side'] for _, _, p in seen] == ['long', 'short']
    assert seen[0][2]['min_notional'] == 1_000_000 and seen[0][2]['sort'] == 'ratio'


# --- upstream: what the caller's request looks like, and how refusals read --

def _mock(handler):
    upstream._client = httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def test_upstream_forwards_key_and_real_ip(caller):
    got = {}

    def handler(request):
        got.update(request.headers)
        return httpx2.Response(200, json={'ok': True})

    _mock(handler)
    try:
        assert run(upstream.get('data', '/market/summary')) == {'ok': True}
    finally:
        upstream._client = None
    assert got['authorization'] == 'Bearer lqf_test'
    # Without these the APIs would take a loopback call for one of this
    # machine's own scripts: exempt, and uncounted.
    assert got['x-real-ip'] == got['cf-connecting-ip'] == '203.0.113.9'
    assert got['user-agent'].startswith('LiqFlow-MCP/')


@pytest.mark.parametrize('status,body,expect', [
    (429, {'error': 'Monthly quota of 50,000 calls reached.'}, 'Monthly quota of 50,000 calls reached.'),
    (404, {'error': 'Coin not found'}, 'list_markets'),
    (401, {'error': 'An API key is required.'}, 'liqflow.app/developers'),
    (502, 'bad gateway', 'answered 502'),
])
def test_upstream_refusals_reach_the_model(caller, status, body, expect):
    _mock(lambda r: httpx2.Response(status, json=body) if isinstance(body, dict) else httpx2.Response(status, text=body))
    try:
        with pytest.raises(upstream.UpstreamError) as e:
            run(upstream.get('node', '/x'))
    finally:
        upstream._client = None
    assert expect in str(e.value)


# --- the HTTP door -------------------------------------------------------------

def _http(app, headers=(), query=b'', method='POST', path='/mcp'):
    sent = []

    async def receive():
        return {'type': 'http.request', 'body': b'', 'more_body': False}

    async def send(msg):
        sent.append(msg)

    scope = {'type': 'http', 'method': method, 'path': path, 'query_string': query,
             'headers': [(k.encode(), v.encode()) for k, v in headers], 'client': ('127.0.0.1', 1)}
    run(app(scope, receive, send))
    return sent


def _inner(seen):
    async def app(scope, receive, send):
        seen.append((upstream.current_caller.get(), dict(auth._headers(scope))))
    return app


@pytest.fixture
def keys(monkeypatch):
    """lqf_good works, everything else does not; the server key is lqf_anon."""
    monkeypatch.setattr(auth, 'ANON_KEY', 'lqf_anon')
    monkeypatch.setattr(auth, '_verify', lambda raw: raw == 'lqf_good')
    auth._cache.clear()


def test_no_key_uses_the_servers_own(keys):
    seen = []
    sent = _http(auth.KeyMiddleware(_inner(seen)), headers=[('cf-connecting-ip', '198.51.100.7')])
    assert not sent                                    # passed through, nothing refused
    assert seen[0][0].key == 'lqf_anon' and seen[0][0].ip == '198.51.100.7'


@pytest.mark.parametrize('where', [{'headers': [('authorization', 'Bearer lqf_good')]},
                                   {'headers': [('x-api-key', 'lqf_good')]},
                                   {'query': b'api_key=lqf_good'}])
def test_a_working_key_of_the_callers_is_used(keys, where):
    seen = []
    _http(auth.KeyMiddleware(_inner(seen)), **where)
    assert seen[0][0].key == 'lqf_good'


@pytest.mark.parametrize('token', ['lqf_revoked', 'lqfa_old_oauth_token', 'garbage'])
def test_a_bad_key_is_ignored_not_refused(keys, token):
    seen = []
    sent = _http(auth.KeyMiddleware(_inner(seen)), headers=[('authorization', f'Bearer {token}')])
    assert not sent and seen[0][0].key == 'lqf_anon'


@pytest.mark.parametrize('accept', ['text/html,application/xhtml+xml', 'text/event-stream'])
def test_get_mcp_never_opens_a_stream(accept):
    sent = _http(auth.KeyMiddleware(_inner([])), method='GET', headers=[('accept', accept)])
    assert sent[0]['status'] == 405


def test_the_whole_server_answers_without_a_key(monkeypatch, fake_get):
    """Over HTTP, as an assistant would: no 401, no sign-in, a tool answers
    and goes upstream with the server's key."""
    from starlette.testclient import TestClient

    monkeypatch.setattr(auth, 'ANON_KEY', 'lqf_anon')
    answers, _ = fake_get
    answers[('node', '/leaderboard/pnl')] = {'wallets': []}
    used = []

    async def get(api, path, params=None):
        used.append(upstream.current_caller.get().key)
        return answers[(api, path)]
    monkeypatch.setattr(server, 'get', get)
    hdrs = {'accept': 'application/json, text/event-stream', 'mcp-protocol-version': '2025-06-18'}
    with TestClient(server.app, base_url='https://liqflow.app') as client:
        r = client.post('/mcp', headers=hdrs, json={
            'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
            'params': {'name': 'leaderboard', 'arguments': {'limit': 1}}})
        assert r.status_code == 200 and not r.json()['result'].get('isError'), r.text
        assert client.get('/.well-known/oauth-protected-resource/mcp').status_code == 404
    assert used == ['lqf_anon']

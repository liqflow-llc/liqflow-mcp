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

from backend.mcp_server import alerts_auth, auth, server, upstream


def run(coro):
    return asyncio.run(coro)


async def _call(name, args):
    async with Client(server.mcp) as c:
        res = await c.call_tool(name, args)
        return res.is_error, ''.join(getattr(x, 'text', '') for x in res.content)


async def _call_raw(name, args):
    async with Client(server.mcp) as c:
        return await c.call_tool(name, args)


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


@pytest.fixture
def fake_post_info(monkeypatch):
    """Replace upstream.post_info with a canned response and record payloads."""
    state = {'data': {}, 'source': 'node', 'lag': None}
    seen = []

    async def post_info(body):
        seen.append(body)
        return state['data'], state['source'], state['lag']

    monkeypatch.setattr(server, 'post_info', post_info)
    return state, seen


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


def test_tool_annotations_and_titles():
    # Required by the Claude connectors directory: every tool has a matching
    # title and truthful readOnlyHint / destructiveHint / idempotentHint flags.
    tools = run(server.mcp.list_tools())
    assert len(tools) == 38
    assert all(t.title and t.annotations.title == t.title for t in tools)
    assert all(t.annotations.open_world_hint is True for t in tools)

    by_name = {t.name: t for t in tools}
    write_non_destructive = {
        'subscribe_alert', 'confirm_alert', 'create_alert',
        'update_alert', 'test_alert', 'update_alert_settings',
    }
    destructive = {'delete_alert', 'unsubscribe_alerts'}
    read_only = set(by_name) - write_non_destructive - destructive

    assert len(read_only) == 30  # 26 data/chart + 4 read-only alert tools
    for name in read_only:
        a = by_name[name].annotations
        assert a.read_only_hint is True and a.destructive_hint is False, name
    for name in write_non_destructive:
        a = by_name[name].annotations
        assert a.read_only_hint is False and a.destructive_hint is False, name
    for name in destructive:
        a = by_name[name].annotations
        assert a.read_only_hint is False and a.destructive_hint is True, name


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


def test_no_key_is_refused_with_setup_steps():
    # In-process there is no HTTP request and so no key at all.
    is_error, text = run(_call('funding', {'coin': 'BTC'}))
    assert is_error and 'needs an API key' in text
    assert 'liqflow.app/developers' in text and 'Authorization: Bearer' in text
    assert 'docs#mcp' in text


@pytest.mark.parametrize('name,args', [('node_status', {}), ('alert_kinds', {}),
                                       ('get_chart', {'chart': 'heatmap', 'coin': 'BTC'})])
def test_tools_that_skip_the_apis_still_need_a_key(name, args):
    # Not every tool goes through upstream.get; the gate is on every tool.
    is_error, text = run(_call(name, args))
    assert is_error and 'needs an API key' in text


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


def test_liquidation_clusters_summarises_cover_and_touches(caller, fake_get):
    answers, seen = fake_get
    answers[('data', '/coins/BTC/clusters')] = {
        'price': 100.0, 'map_time': 'm', 'book_time': 'b', 'definitions': {'cover': 'x'},
        'clusters': [{'side': 'long', 'price': 95.123, 'lo': 95, 'hi': 95.2, 'pct_from_spot': -4.877,
                      'usd': 2_000_000.4, 'cover': 0.3456, 'cover_state': 'thin', 'cover_usd': 691_200,
                      'track_record': {'reached': 3, 'went_through_pct': 66.7, 'cascade_pct': 33.3,
                                       'dud_pct': 0.0, 'by_cover': {}}}]}
    answers[('data', '/coins/BTC/breaches')] = {
        'summary': {'reached': 3},
        'breaches': [{'reached_at': 'r', 'side': 'long', 'price': 97, 'mapped_usd': 1e6, 'outcome': 'dud',
                      'confirmed_usd': 1e5, 'confirmed_ratio': 0.1, 'run_pct': None, 'cover': None,
                      'map_time': '2026-12-01T00:00:00Z'}]}
    is_error, text = run(_call('liquidation_clusters', {'coin': 'btc', 'history_limit': 5}))
    assert not is_error, text
    d = json.loads(text)
    c = d['clusters'][0]
    assert c['cover'] == 0.35 and c['cover_state'] == 'thin' and c['size_usd'] == 2_000_000
    assert c['like_it'] == {'reached': 3, 'went_through_pct': 66.7, 'cascade_pct': 33.3, 'dud_pct': 0.0}
    assert d['recent_touches'][0]['outcome'] == 'dud'
    assert d['recent_touches'][0]['replay'] == 'https://liqflow.app/coin/BTC?at=2026-12-01T00:00:00Z'
    assert seen[-1][2] == {'limit': 5}


def test_events_passes_filters_and_drops_empty_fields(caller, fake_get):
    answers, seen = fake_get
    answers[('data', '/events')] = {'as_of': 'now', 'count': 1, 'events': [
        {'kind': 'breach', 'coin': 'ETH', 'time': 't', 'headline': 'h', 'side': 'long', 'usd': 1234.56,
         'price': 1, 'replay': 'u', 'wallet': None, 'confirmed_ratio': 0.5}]}
    is_error, text = run(_call('events', {'coin': 'eth', 'kinds': ['breach', 'dud'], 'hours': 6}))
    assert not is_error, text
    e = json.loads(text)['events'][0]
    assert e['usd'] == 1235 and 'wallet' not in e and 'confirmed_ratio' not in e
    assert seen[-1][2] == {'hours': 6, 'limit': 30, 'coin': 'ETH', 'kinds': 'breach,dud'}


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


# --- hyperliquid_info ------------------------------------------------------

def test_hyperliquid_info_forwards_body_and_metadata(caller, fake_post_info):
    state, seen = fake_post_info
    state['data'] = {'withdrawable': '123.45', 'assetPositions': []}
    state['source'] = 'node'
    state['lag'] = 18.5
    is_error, text = run(_call('hyperliquid_info', {
        'type': 'clearinghouseState',
        'params': {'user': '0x0000000000000000000000000000000000000001', 'type': 'ignored'},
    }))
    assert not is_error, text
    assert seen == [{'user': '0x0000000000000000000000000000000000000001', 'type': 'clearinghouseState'}]
    d = json.loads(text)
    assert d['type'] == 'clearinghouseState'
    assert d['data'] == {'withdrawable': '123.45', 'assetPositions': []}
    assert d['served_by'] == 'node' and d['node_lag_s'] == 18.5
    assert d['source'] == 'https://node.liqflow.app/info'
    assert 'truncated' not in d


def test_hyperliquid_info_rejects_blank_type(caller, fake_post_info):
    is_error, text = run(_call('hyperliquid_info', {'type': '   '}))
    assert is_error and 'non-empty' in text


def test_hyperliquid_info_trims_large_fills(caller, fake_post_info):
    state, _ = fake_post_info
    # Each fill carries 15 fields (like Hyperliquid's real userFills); a small
    # max_items must trim the list without dropping fields from kept fills.
    state['data'] = [
        {'coin': 'BTC', 'px': str(i), 'sz': '1', 'side': 'B', 'time': 1000 - i,
         'startPosition': '0', 'dir': 'Open Long', 'closedPnl': '0', 'hash': '0x0',
         'oid': i, 'crossed': True, 'fee': '0.1', 'tid': i, 'feeToken': 'USDC', 'builderFee': '0'}
        for i in range(500)
    ]
    state['source'] = 'node-fills'
    is_error, text = run(_call('hyperliquid_info', {
        'type': 'userFills', 'params': {'user': '0xabc'}, 'max_items': 5,
    }))
    assert not is_error, text
    d = json.loads(text)
    assert len(d['data']) == 5 and d['data'][0]['px'] == '0' and d['data'][-1]['px'] == '4'
    assert len(d['data'][0]) == 15 and d['data'][0]['closedPnl'] == '0'
    assert d['truncated'] == {'root': {'total': 500, 'returned': 5}}
    assert 'node.liqflow.app/info' in d['note']


def test_hyperliquid_info_thins_time_series(caller, fake_post_info):
    state, _ = fake_post_info
    state['data'] = [{'t': i, 'c': str(i)} for i in range(400)]
    state['source'] = 'node-candles'
    is_error, text = run(_call('hyperliquid_info', {
        'type': 'candleSnapshot',
        'params': {'req': {'coin': 'BTC', 'interval': '1h', 'startTime': 0, 'endTime': 1}},
        'max_items': 20,
    }))
    assert not is_error, text
    d = json.loads(text)
    assert len(d['data']) == 20 and d['data'][0]['t'] == 0 and d['data'][-1]['t'] == 399
    assert d['truncated'] == {'root': {'total': 400, 'returned': 20, 'mode': 'thinned'}}


def test_hyperliquid_info_all_mids_prefers_named_symbols(caller, fake_post_info):
    state, _ = fake_post_info
    state['data'] = {**{f'#{i}': '0.5' for i in range(20)}, '@1': '1.0', 'BTC': '100000', 'ETH': '3500'}
    is_error, text = run(_call('hyperliquid_info', {'type': 'allMids', 'max_items': 5}))
    assert not is_error, text
    d = json.loads(text)
    assert 'BTC' in d['data'] and 'ETH' in d['data'] and len(d['data']) == 5
    assert d['truncated'] == {'root': {'total': 23, 'returned': 5}}


def test_hyperliquid_info_enforces_byte_cap(caller, fake_post_info):
    state, _ = fake_post_info
    # 50 rows x ~2 KB each = ~100 KB, exceeding _INFO_MAX_BYTES so the cap shrinks limit.
    state['data'] = [{'i': i, 'blob': 'x' * 2000} for i in range(50)]
    is_error, text = run(_call('hyperliquid_info', {'type': 'userFills', 'max_items': 50}))
    assert not is_error, text
    d = json.loads(text)
    assert len(d['data']) < 50
    assert len(json.dumps(d['data'], separators=(',', ':'))) <= server._INFO_MAX_BYTES


def test_hyperliquid_info_without_key_is_refused():
    is_error, text = run(_call('hyperliquid_info', {'type': 'meta'}))
    assert is_error and 'needs an API key' in text


def test_upstream_post_info_forwards_key_ip_and_headers(caller):
    seen = {}

    def handler(request):
        seen['method'] = request.method
        seen['url'] = str(request.url)
        seen['headers'] = dict(request.headers)
        seen['body'] = json.loads(request.content)
        return httpx2.Response(
            200,
            json={'universe': []},
            headers={'X-LiqFlow-Source': 'node', 'X-LiqFlow-Node-Lag': '2.5'},
        )

    _mock(handler)
    try:
        data, src, lag = run(upstream.post_info({'type': 'meta'}))
    finally:
        upstream._client = None
    assert seen['method'] == 'POST'
    assert seen['url'].endswith('/info') and '/exchange' not in seen['url']
    assert seen['body'] == {'type': 'meta'}
    assert seen['headers']['authorization'] == 'Bearer lqf_test'
    assert seen['headers']['x-real-ip'] == seen['headers']['cf-connecting-ip'] == '203.0.113.9'
    assert seen['headers']['user-agent'].startswith('LiqFlow-MCP/')
    assert data == {'universe': []} and src == 'node' and lag == 2.5


@pytest.mark.parametrize('status,body,expect', [
    (422, {'error': 'Failed to deserialize'}, 'Invalid /info request'),
    (413, {'error': 'Request body too large.'}, 'Request too large'),
    (429, {'error': 'Monthly quota of 25,000 calls reached.'}, 'Monthly quota of 25,000 calls reached.'),
    (401, {'error': 'An API key is required.'}, 'liqflow.app/developers'),
    (502, 'bad gateway', 'answered 502'),
])
def test_upstream_post_info_refusals(caller, status, body, expect):
    _mock(lambda r: httpx2.Response(status, json=body) if isinstance(body, dict) else httpx2.Response(status, text=body))
    try:
        with pytest.raises(upstream.UpstreamError) as e:
            run(upstream.post_info({'type': 'bogus'}))
    finally:
        upstream._client = None
    assert expect in str(e.value)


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
    (429, {'error': 'Monthly quota of 25,000 calls reached.'}, 'Monthly quota of 25,000 calls reached.'),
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
    """lqf_good works, everything else does not."""
    monkeypatch.setattr(auth, '_verify', lambda raw: raw == 'lqf_good')
    auth._cache.clear()


def test_no_key_has_no_upstream_key(keys):
    """The handshake passes through (tools/list stays open); the caller has no
    key, so every tool call is refused by require_key."""
    seen = []
    sent = _http(auth.KeyMiddleware(_inner(seen)), headers=[('cf-connecting-ip', '198.51.100.7')])
    assert not sent
    caller = seen[0][0]
    assert caller.key is None and caller.key_problem == 'missing' and caller.ip == '198.51.100.7'


@pytest.mark.parametrize('where', [{'headers': [('authorization', 'Bearer lqf_good')]},
                                   {'headers': [('x-api-key', 'lqf_good')]},
                                   {'query': b'api_key=lqf_good'}])
def test_a_working_key_of_the_callers_is_used(keys, where):
    seen = []
    _http(auth.KeyMiddleware(_inner(seen)), **where)
    assert seen[0][0].key == 'lqf_good'


@pytest.mark.parametrize('token', ['lqf_revoked', 'lqfa_old_oauth_token', 'garbage'])
def test_a_bad_key_is_never_swapped_for_the_servers(keys, token):
    seen = []
    sent = _http(auth.KeyMiddleware(_inner(seen)), headers=[('authorization', f'Bearer {token}')])
    assert not sent
    assert seen[0][0].key is None and seen[0][0].key_problem == 'invalid'


@pytest.mark.parametrize('accept', ['text/html,application/xhtml+xml', 'text/event-stream'])
def test_get_mcp_never_opens_a_stream(accept):
    sent = _http(auth.KeyMiddleware(_inner([])), method='GET', headers=[('accept', accept)])
    assert sent[0]['status'] == 405


HDRS = {'accept': 'application/json, text/event-stream', 'mcp-protocol-version': '2025-06-18'}


def _fresh_app():
    return auth.KeyMiddleware(server.mcp.streamable_http_app(
        streamable_http_path='/mcp', stateless_http=True, json_response=True,
        transport_security=server._security,
    ))


def test_without_a_key_it_connects_and_lists_but_tools_refuse(monkeypatch, fake_get):
    """Over HTTP, as an assistant would: the connector can be added and the
    tool list read, but a tool call answers with how to add a key, and nothing
    goes upstream."""
    from starlette.testclient import TestClient

    monkeypatch.setattr(auth, '_verify', lambda raw: False)
    auth._cache.clear()
    _, seen = fake_get
    with TestClient(_fresh_app(), base_url='https://liqflow.app') as client:
        r = client.post('/mcp', headers=HDRS, json={
            'jsonrpc': '2.0', 'id': 1, 'method': 'initialize',
            'params': {'protocolVersion': '2025-06-18', 'capabilities': {},
                       'clientInfo': {'name': 'pytest', 'version': '1'}}})
        assert r.status_code == 200 and 'result' in r.json(), r.text
        r = client.post('/mcp', headers=HDRS, json={'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'})
        assert r.status_code == 200 and r.json()['result']['tools'], r.text
        for extra in ({}, {'authorization': 'Bearer lqf_revoked'}):
            r = client.post('/mcp', headers={**HDRS, **extra}, json={
                'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call',
                'params': {'name': 'leaderboard', 'arguments': {'limit': 1}}})
            res = r.json()['result']
            text = res['content'][0]['text']
            assert r.status_code == 200 and res['isError'], r.text
            assert ('invalid or revoked' in text) == bool(extra)
            assert 'liqflow.app/developers' in text
        # No OAuth to discover: a 401 would send apps looking for one.
        assert client.get('/.well-known/oauth-protected-resource/mcp').status_code == 404
    assert seen == []


@pytest.mark.parametrize('where', [{'headers': {'authorization': 'Bearer lqf_good'}},
                                   {'headers': {'x-api-key': 'lqf_good'}},
                                   {'query': '?api_key=lqf_good'}])
def test_with_a_key_tools_answer_on_that_key(monkeypatch, where):
    """Keyed callers are unaffected: their own key goes upstream, so the call
    counts against their plan like any API call."""
    from starlette.testclient import TestClient

    monkeypatch.setattr(auth, '_verify', lambda raw: raw == 'lqf_good')
    auth._cache.clear()
    used = []

    async def post_info(body):
        used.append((upstream.current_caller.get().key, body))
        return {'universe': [{'name': 'BTC'}]}, 'node', None

    monkeypatch.setattr(server, 'post_info', post_info)
    with TestClient(_fresh_app(), base_url='https://liqflow.app') as client:
        r = client.post('/mcp' + where.get('query', ''), headers={**HDRS, **where.get('headers', {})}, json={
            'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call',
            'params': {'name': 'hyperliquid_info', 'arguments': {'type': 'meta'}}})
        assert r.status_code == 200 and not r.json()['result'].get('isError'), r.text
    assert used == [('lqf_good', {'type': 'meta'})]


def test_explain_move_passes_window_and_direction(caller, fake_get):
    answers, seen = fake_get
    answers[('data', '/coins/BTC/why')] = {
        'summary': 'BTC rose.', 'verdict': {'kind': 'short_squeeze', 'phrase': 'x'},
        'leg': {'direction': 'up', 'from_px': 1, 'to_px': 2, 'pct': 100.0, 'start': 's', 'high': 9},
        'liquidations': {'long_usd': 10.4, 'short_usd': 5000.6, 'bursts': [{'side': 'short', 'time': 't', 'usd': 4000.4}]}}
    is_error, text = run(_call('explain_move', {'coin': 'btc', 'hours': 6, 'direction': 'up'}))
    assert not is_error, text
    d = json.loads(text)
    assert d['summary'] == 'BTC rose.' and 'high' not in d['leg']
    assert d['liquidated']['short_usd'] == 5001 and d['liquidated']['bursts'][0]['usd'] == 4000
    assert seen[-1][2] == {'hours': 6, 'prefer': 'up'}


# --- parity additions: stops, depth, volume, cohort history, replay, node, fees, charts ---

def test_stop_orders_buckets_zones_and_largest_orders(caller, fake_get):
    answers, _ = fake_get
    answers[('node', '/coin/BTC/price')] = {'mark_price': 50000.0, 'price_as_of': 'now'}
    answers[('node', '/coin/BTC/stop-levels')] = {
        'total': 3,
        'orders': [
            {'triggerPrice': 48000.0, 'size': 10.0, 'side': 'SELL', 'orderType': 'stopMarket',
             'isPositionTpsl': True, 'address': '0x1'},
            {'triggerPrice': 52000.0, 'size': 5.0, 'side': 'BUY', 'orderType': 'stopLimit',
             'isPositionTpsl': False, 'address': '0x2'},
            {'triggerPrice': 10000.0, 'size': 1.0, 'side': 'SELL', 'orderType': 'stopMarket',
             'isPositionTpsl': False, 'address': '0x3'},  # outside 15%
        ],
    }
    is_error, text = run(_call('stop_orders', {'coin': 'btc', 'range_pct': 15, 'limit': 5}))
    assert not is_error, text
    d = json.loads(text)
    assert d['total_orders'] == 3
    assert d['total_sell_stop_usd'] == 490_000 and d['total_buy_stop_usd'] == 260_000
    assert d['in_range_sell_stop_usd'] == 480_000 and d['in_range_buy_stop_usd'] == 260_000
    assert d['largest_orders'][0]['trigger_price'] == 48000.0 and d['largest_orders'][0]['usd'] == 480_000


def test_orderbook_depth_summarises_venues_and_bands(caller, fake_get):
    answers, _ = fake_get
    answers[('data', '/coins/ETH/orderbook')] = {
        'mid_price': 3000.0, 'best_bid': 2999.5, 'best_bid_exchange': 'binance',
        'best_ask': 3000.5, 'best_ask_exchange': 'hyperliquid',
        'spread': 1.0, 'spread_pct': 0.03333,
        'total_bid_value_usd': 12_500_000.4, 'total_ask_value_usd': 10_000_000.2,
        'depth_score': 11.11, 'depth_score_interpretation': 'Bullish',
        'bid_depth': {'1%': 5_000_000}, 'ask_depth': {'1%': 4_000_000},
        'bid_volume_by_exchange': {'binance': 8_000_000, 'hyperliquid': 4_500_000},
        'ask_volume_by_exchange': {'binance': 6_000_000, 'hyperliquid': 4_000_000},
        'exchanges_used': ['binance', 'hyperliquid'], 'timestamp': '2026-12-13T19:00:00Z',
    }
    is_error, text = run(_call('orderbook_depth', {'coin': 'eth'}))
    assert not is_error, text
    d = json.loads(text)
    assert d['total_bid_usd'] == 12_500_000 and d['bid_minus_ask_usd'] == 2_500_000
    assert d['by_exchange']['hyperliquid'] == {'bid_usd': 4_500_000, 'ask_usd': 4_000_000}


def test_volume_single_coin_and_ranking(caller, fake_get):
    answers, _ = fake_get
    answers[('data', '/coins/SOL/volume')] = {
        'total_volume_usd': 900_000_000, 'total_buy_volume_usd': 460_000_000,
        'total_sell_volume_usd': 440_000_000,
        'volume_by_exchange': {'hyperliquid': {'total': 200_000_000}, 'binance': {'total': 700_000_000}},
        'exchanges_used': ['hyperliquid', 'binance'], 'timestamp': '2026-12-13T19:00:00Z',
    }
    answers[('node', '/coins/volume')] = [
        {'coin': 'BTC', 'volume_24h': 2_100_000_000, 'volume_7d': 22_000_000_000, 'trade_count_24h': 300000},
    ]
    err1, t1 = run(_call('volume', {'coin': 'sol'}))
    assert not err1, t1
    assert json.loads(t1)['by_exchange']['hyperliquid']['total'] == 200_000_000
    err2, t2 = run(_call('volume', {'limit': 5}))
    assert not err2, t2
    assert json.loads(t2)['markets'][0]['coin'] == 'BTC'


def test_cohort_bias_history_computes_spreads_and_series(caller, fake_get):
    from datetime import datetime, timedelta, timezone
    answers, seen = fake_get
    now = datetime.now(timezone.utc)
    t0 = (now - timedelta(days=5)).isoformat()
    t1 = (now - timedelta(hours=1)).isoformat()
    answers[('node', '/aggregate/cohort/balance/history')] = [
        {'cohort_label': 'Micro', 'net_long_ratio': 68.0, 'wallet_count': 1000, 'snapshot_time': t0},
        {'cohort_label': 'Micro', 'net_long_ratio': 72.0, 'wallet_count': 1100, 'snapshot_time': t1},
        {'cohort_label': 'Whale', 'net_long_ratio': 46.0, 'wallet_count': 200, 'snapshot_time': t0},
        {'cohort_label': 'Whale', 'net_long_ratio': 42.0, 'wallet_count': 210, 'snapshot_time': t1},
    ]
    answers[('node', '/aggregate/cohort/profitability/history')] = [
        {'cohort_label': 'Highly Unprofitable', 'net_long_ratio': 74.0, 'wallet_count': 500, 'snapshot_time': t0},
        {'cohort_label': 'Highly Unprofitable', 'net_long_ratio': 76.0, 'wallet_count': 510, 'snapshot_time': t1},
        {'cohort_label': 'Highly Profitable', 'net_long_ratio': 34.0, 'wallet_count': 300, 'snapshot_time': t0},
        {'cohort_label': 'Highly Profitable', 'net_long_ratio': 32.0, 'wallet_count': 310, 'snapshot_time': t1},
    ]
    is_error, text = run(_call('cohort_bias_history', {'days': 30, 'markets': 'all', 'include_series': True}))
    assert not is_error, text
    d = json.loads(text)
    assert d['coin'] == 'ALL' and d['markets'] == 'all'
    assert d['extreme_spreads']['micro_minus_whale_latest_pp'] == 30.0
    assert d['extreme_spreads']['highly_unprofitable_minus_highly_profitable_latest_pp'] == 44.0
    assert len(d['by_account_size'][0]['series']) == 2
    assert seen[0][2] == {'markets': 'all'}


def test_liquidation_map_historical_replay(caller, fake_get):
    answers, seen = fake_get
    answers[('data', '/coins/BTC/levels-at')] = {
        'at': '2026-12-12T12:00:00Z', 'map_time': '2026-12-12T11:55:00Z', 'source': '4h',
        'price': 50000.0,
        'levels': [
            {'liq_price': 49000.0, 'long_notional': 10_000_000, 'short_notional': 0},
            {'liq_price': 51000.0, 'long_notional': 0, 'short_notional': 5_000_000},
        ],
        'clusters': [{'side': 'long', 'price': 49000.0, 'lo': 48900.0, 'hi': 49100.0,
                      'pct_from_spot': -2.0, 'usd': 10_000_000}],
    }
    is_error, text = run(_call('liquidation_map', {'coin': 'BTC', 'at': '2026-12-12T12:00:00Z'}))
    assert not is_error, text
    d = json.loads(text)
    assert d['replay'] is True and d['map_time'] == '2026-12-12T11:55:00Z'
    assert d['long_liq_below_usd'] == 10_000_000 and d['short_liq_above_usd'] == 5_000_000
    assert '?at=2026-12-12T11:55:00Z' in d['source']
    assert seen[-1][2] == {'at': '2026-12-12T12:00:00Z'}


def test_wallet_include_history_summarises_drawdowns(caller, fake_get, fake_post_info):
    answers, _ = fake_get
    state, _ = fake_post_info
    addr = '0x' + 'a' * 40
    answers[('data', f'/wallet/{addr}')] = {
        'address': addr, 'account_value': 80_000, 'portfolio_value': 200_000,
        'total_pnl': 15_000, 'realized_pnl': 10_000, 'unrealized_pnl': 5_000,
        'updated_at': 'now', 'positions': [], 'orders': [],
    }
    state['data'] = [
        ['month', {
            'accountValueHistory': [[1000, '100000'], [2000, '120000'], [3000, '90000']],
            'pnlHistory': [[1000, '0'], [2000, '20000'], [3000, '-10000']],
            'vlm': '5000000',
        }],
    ]
    is_error, text = run(_call('wallet', {'address': addr, 'include_history': True}))
    assert not is_error, text
    d = json.loads(text)
    m = d['portfolio_history']['month']
    assert m['equity']['max_drawdown_usd'] == 30_000 and m['equity']['max_drawdown_pct'] == 25.0
    assert m['pnl']['max_drawdown_usd'] == 30_000 and m['volume_usd'] == 5_000_000


def test_node_status_combines_monitor_and_liquidation_stream(caller, fake_get, monkeypatch):
    answers, _ = fake_get
    answers[('node', '/liquidations/status')] = {
        'lag_seconds': 0.8, 'data_through': 1797191844000, 'first_time': 1790207999000,
        'rows_approx': 1_800_000, 'gaps': [{'start': 1795853541000, 'end': 1795853595000, 'seconds': 54}],
    }

    async def fake_monitor(params=None):
        return {
            'now': 1797191845.0, 'phase': 'in sync', 'lag_s': 0.9, 'child_restarts_1h': 0,
            'bans': 3, 'connections': [{'ip': '1.2.3.4'}],
            'peers': {'total': 50, 'good': 16}, 'activity': {'blocks_s': 10},
            'events': [{'t': 1797191000.0, 'kind': 'lag', 'src': 'node', 'msg': 'caught up'}],
        }

    monkeypatch.setattr(server, 'get_monitor', fake_monitor)
    is_error, text = run(_call('node_status', {'include_events': True}))
    assert not is_error, text
    d = json.loads(text)
    assert d['phase'] == 'in sync' and d['active_connections'] == 1
    assert d['liquidation_stream']['rows_approx'] == 1_800_000
    assert len(d['recent_events']) == 1


def test_hyperliquid_volume_fees_uses_fee_estimator(caller, fake_post_info, monkeypatch):
    # Needs LiqFlow's backend (not in the public mirror of this directory).
    pytest.importorskip('backend.services.hl_fee_estimate')
    from backend.services import hl_fee_estimate
    monkeypatch.setattr(
        hl_fee_estimate, 'estimate',
        lambda days=7, end=None, live=False, **_: {
            'window_utc': '2026-12-01 00:00 to 2026-12-08 00:00', 'days': days,
            'perps_volume_usd': 80_000_000_000, 'perps_volume': '$80.0B',
            'estimated_fees': '$32.0M', 'estimated_fees_usd': 32_000_000,
        },
    )
    is_error, text = run(_call('hyperliquid_volume_fees', {'days': 7, 'end': '2026-12-08T00:00'}))
    assert not is_error, text
    d = json.loads(text)
    assert d['estimated_fees'] == '$32.0M' and d['source'] == 'https://liqflow.app/markets'


def test_get_chart_returns_png_image_and_metadata(caller, fake_get, fake_post_info):
    # Needs LiqFlow's backend (not in the public mirror of this directory).
    pytest.importorskip('backend.services.chart_render')
    import base64
    from datetime import datetime, timedelta, timezone
    answers, _ = fake_get
    state, _ = fake_post_info
    now = datetime.now(timezone.utc)
    snap = (now - timedelta(minutes=5)).isoformat()

    # 1. Live heatmap (real node /liq-levels returns {'snapshot_time': ..., 'levels': [...]})
    answers[('node', '/coin/BTC/price')] = {'mark_price': 50000.0}
    answers[('node', '/coin/BTC/liq-levels')] = {
        'snapshot_time': snap,
        'levels': [
            {'liq_price': 47000.0, 'long_notional': 40_000_000, 'short_notional': 0},
            {'liq_price': 49000.0, 'long_notional': 20_000_000, 'short_notional': 0},
            {'liq_price': 51000.0, 'long_notional': 0, 'short_notional': 15_000_000},
            {'liq_price': 53000.0, 'long_notional': 0, 'short_notional': 30_000_000},
        ],
    }
    res = run(_call_raw('get_chart', {'chart': 'heatmap', 'coin': 'btc'}))
    assert not res.is_error
    assert len(res.content) == 2
    assert res.content[0].type == 'text' and res.content[1].type == 'image'
    assert res.content[1].mime_type == 'image/png'
    png = base64.b64decode(res.content[1].data)
    assert png[:8] == b'\x89PNG\r\n\x1a\n' and len(png) > 10_000
    meta = json.loads(res.content[0].text)
    assert meta['chart'] == 'heatmap' and meta['coin'] == 'BTC' and meta['total_long_usd'] == 60_000_000

    # 2. Historical replay heatmap (older than 60m freshness gate -- allowed via `at`)
    old_snap = (now - timedelta(days=5)).isoformat()
    answers[('data', '/coins/BTC/levels-at')] = {
        'map_time': old_snap, 'source': '4h', 'price': 50000.0,
        'levels': [
            {'liq_price': 48000.0, 'long_notional': 25_000_000, 'short_notional': 0},
            {'liq_price': 52000.0, 'long_notional': 0, 'short_notional': 20_000_000},
        ],
    }
    res_hist = run(_call_raw('get_chart', {'chart': 'heatmap', 'coin': 'BTC', 'at': old_snap}))
    assert not res_hist.is_error and res_hist.content[1].type == 'image'
    assert json.loads(res_hist.content[0].text)['replay'] is True

    # 3. Global cohort bias chart
    t0 = (now - timedelta(days=10)).isoformat()
    t1 = (now - timedelta(hours=2)).isoformat()
    answers[('node', '/aggregate/cohort/profitability/history')] = [
        {'cohort_label': 'Highly Profitable', 'net_long_ratio': 38.0, 'snapshot_time': t0},
        {'cohort_label': 'Highly Profitable', 'net_long_ratio': 33.0, 'snapshot_time': t1},
        {'cohort_label': 'Highly Unprofitable', 'net_long_ratio': 70.0, 'snapshot_time': t0},
        {'cohort_label': 'Highly Unprofitable', 'net_long_ratio': 74.0, 'snapshot_time': t1},
    ]
    res_c = run(_call_raw('get_chart', {'chart': 'cohort_profitability'}))
    assert not res_c.is_error and res_c.content[1].type == 'image'
    assert json.loads(res_c.content[0].text)['coin'] == 'ALL'

    # 4. Wallet equity chart
    addr = '0x' + 'b' * 40
    state['data'] = [
        ['month', {'accountValueHistory': [[1700000000000, '100000'], [1700086400000, '90000'], [1700172800000, '110000']]}],
    ]
    res_w = run(_call_raw('get_chart', {'chart': 'wallet_equity', 'address': addr, 'wallet_range': 'month'}))
    assert not res_w.is_error and res_w.content[1].type == 'image'
    assert json.loads(res_w.content[0].text)['max_drawdown_usd'] == 10_000

    # 5. Missing required args returns clear tool error
    err_m, msg_m = run(_call('get_chart', {'chart': 'heatmap'}))
    assert err_m and '`coin` is required' in msg_m
    err_w, msg_w = run(_call('get_chart', {'chart': 'wallet_pnl'}))
    assert err_w and '`address` is required' in msg_w


# --- email alerts management --------------------------------------------------

@pytest.fixture
def fake_alert_request(monkeypatch):
    """Replace upstream.alert_request with canned answers keyed by (method, path)."""
    answers, seen = {}, []

    async def req(method, path, *, params=None, body=None, follow_redirects=True):
        seen.append((method, path, params, body, follow_redirects))
        val = answers[(method, path)]
        return val(params, body, follow_redirects) if callable(val) else val

    monkeypatch.setattr(server, 'alert_request', req)
    alerts_auth.reset_rate_limits()
    yield answers, seen
    alerts_auth.reset_rate_limits()


@pytest.fixture
def owner_caller():
    token = upstream.current_caller.set(upstream.Caller(
        key='lqf_owner', ip='203.0.113.10', user_agent='pytest',
        owner_email='alice@example.com', owner_email_canonical='alice@example.com',
    ))
    yield
    upstream.current_caller.reset(token)


@pytest.fixture
def alert_token_caller():
    token = upstream.current_caller.set(upstream.Caller(
        key='lqf_anon', ip='203.0.113.11', user_agent='pytest',
        alert_token='tok_manage_abc',
    ))
    yield
    upstream.current_caller.reset(token)


def test_auth_extracts_owner_email_and_alert_token(monkeypatch):
    auth._cache.clear()
    monkeypatch.setattr(auth, '_verify', lambda raw: {
        'valid': raw in ('lqf_user', 'lqf_server'),
        'owner_email': 'alice@example.com' if raw == 'lqf_user' else None,
        'owner_email_canonical': 'alice@example.com' if raw == 'lqf_user' else None,
    })

    # User key sets owner_email
    seen = []
    _http(auth.KeyMiddleware(_inner(seen)), headers=[('authorization', 'Bearer lqf_user')])
    assert seen[0][0].key == 'lqf_user' and seen[0][0].owner_email == 'alice@example.com'

    # Server MCP key (`kind='mcp'`) NEVER grants owner_email
    seen = []
    _http(auth.KeyMiddleware(_inner(seen)), headers=[('authorization', 'Bearer lqf_server')])
    assert seen[0][0].key == 'lqf_server' and seen[0][0].owner_email is None

    # X-Alert-Token header and ?alert_token= query parameter both work
    seen = []
    _http(auth.KeyMiddleware(_inner(seen)), headers=[('x-alert-token', 'tok_123')])
    # An alert token is not an API key: tool calls still need one.
    assert seen[0][0].alert_token == 'tok_123' and seen[0][0].key is None

    seen = []
    _http(auth.KeyMiddleware(_inner(seen)), query=b'alert_token=tok_456')
    assert seen[0][0].alert_token == 'tok_456'


def test_alert_kinds_is_public_and_filterable(caller, fake_alert_request):
    answers, _ = fake_alert_request
    answers[('GET', '/kinds')] = {
        'kinds': [
            {'key': 'price', 'group': 'Price', 'label': 'Price crosses a level', 'help': 'h',
             'market': True, 'source': 'live', 'fields': [{'name': 'threshold', 'type': 'number'}]},
            {'key': 'any_cascade', 'group': 'Market-wide', 'label': 'A cascade on any market', 'help': 'h',
             'market': False, 'source': 'db', 'fields': [{'name': 'threshold', 'type': 'number'}]},
        ],
        'modes': [{'value': 'edge', 'label': 'Once per crossing'}],
    }
    err, txt = run(_call('alert_kinds', {}))
    assert not err, txt
    d = json.loads(txt)
    assert d['count'] == 2 and d['kinds'][1]['market_required'] is False

    err2, txt2 = run(_call('alert_kinds', {'kind': 'price'}))
    assert not err2 and json.loads(txt2)['count'] == 1

    err3, txt3 = run(_call('alert_kinds', {'kind': 'nonexistent'}))
    assert err3 and 'Unknown alert kind' in txt3


@pytest.mark.parametrize('name,args', [
    ('list_alerts', {}),
    ('check_alert', {'rule_id': 1}),
    ('alert_history', {}),
    ('subscribe_alert', {'kind': 'price', 'coin': 'BTC', 'params': {'direction': 'below', 'threshold': 50000}}),
    ('confirm_alert', {'token': 'abc'}),
    ('create_alert', {'kind': 'price', 'coin': 'BTC', 'params': {'direction': 'below', 'threshold': 50000}}),
    ('update_alert', {'rule_id': 1, 'paused': True}),
    ('delete_alert', {'rule_id': 1}),
    ('test_alert', {'rule_id': 1}),
    ('update_alert_settings', {'timezone': 'UTC'}),
    ('unsubscribe_alerts', {'confirm': True}),
])
def test_personal_alert_tools_refuse_unauthenticated_caller(caller, name, args):
    # `caller` has no owner_email and no alert_token (same as anonymous MCP traffic).
    is_error, text = run(_call(name, args))
    assert is_error and 'Authentication required' in text


def test_list_alerts_handles_unsubscribed_owner_and_filters(owner_caller, fake_alert_request, monkeypatch):
    answers, seen = fake_alert_request

    # No subscriber row yet -> clean empty payload, no upstream call needed.
    monkeypatch.setattr(alerts_auth, '_lookup_by_email', lambda email: None)
    err, txt = run(_call('list_alerts', {}))
    assert not err, txt
    d = json.loads(txt)
    assert d['subscribed'] is False and d['rules'] == [] and d['email'] == 'alice@example.com'
    assert seen == []

    # Existing confirmed subscriber -> fetches and filters rules.
    monkeypatch.setattr(alerts_auth, '_lookup_by_email', lambda email: alerts_auth.AlertSubscriber(
        email='alice@example.com', confirmed=True, unsubscribed=False, manage_token='tok_secret',
    ))
    answers[('GET', '/rules')] = {
        'ok': True, 'email': 'alice@example.com', 'confirmed': True, 'unsubscribed': False,
        'settings': {'timezone': 'America/New_York', 'digest_hour': 8},
        'limits': {'max_rules': 25, 'default_cooldown_h': 6},
        'rules': [
            {'id': 10, 'symbol': 'BTC', 'market_wide': False, 'kind': 'price', 'paused': False,
             'description': 'BTC: price goes below $60,000', 'params': {'direction': 'below', 'threshold': 60000},
             'mode': 'edge', 'last_state': 'unmet', 'fire_count': 0},
            {'id': 11, 'symbol': 'ETH', 'market_wide': False, 'kind': 'skew', 'paused': True,
             'description': 'ETH: skew > 20', 'params': {'direction': 'above', 'threshold': 20},
             'mode': 'edge', 'last_state': 'unmet', 'fire_count': 1},
        ],
    }
    err2, txt2 = run(_call('list_alerts', {'coin': 'btc-perp', 'include_paused': False}))
    assert not err2, txt2
    d2 = json.loads(txt2)
    assert d2['rule_count'] == 1 and d2['rules'][0]['id'] == 10
    assert 'tok_secret' not in txt2


def test_subscribe_alert_blocks_other_emails_and_rate_limits(owner_caller, fake_alert_request, monkeypatch):
    answers, seen = fake_alert_request
    monkeypatch.setattr(alerts_auth, '_lookup_by_email', lambda email: None)
    answers[('POST', '/subscribe')] = {'ok': True, 'message': 'Check your email.'}

    # Attempting to create an alert for someone else's email is refused!
    err, txt = run(_call('subscribe_alert', {
        'kind': 'price', 'coin': 'BTC', 'params': {'direction': 'below', 'threshold': 50000},
        'email': 'victim@other.com',
    }))
    assert err and 'authenticated email' in txt
    assert seen == []

    # Own email succeeds and hits POST /subscribe with verified owner email.
    err2, txt2 = run(_call('subscribe_alert', {
        'kind': 'price', 'coin': 'btc-perp', 'params': {'direction': 'below', 'threshold': 50000},
    }))
    assert not err2, txt2
    d2 = json.loads(txt2)
    assert d2['ok'] is True and d2['email'] == 'alice@example.com' and d2['already_confirmed'] is False
    assert seen[-1][3]['email'] == 'alice@example.com' and seen[-1][3]['symbol'] == 'BTC'

    # Per-subscriber hourly cap kicks in after SUBSCRIBE_MAX_PER_HOUR calls.
    for _ in range(alerts_auth.SUBSCRIBE_MAX_PER_HOUR - 1):
        e_ok, _ = run(_call('subscribe_alert', {
            'kind': 'any_cascade', 'params': {'threshold': 50_000_000},
        }))
        assert not e_ok
    e_lim, msg_lim = run(_call('subscribe_alert', {
        'kind': 'any_cascade', 'params': {'threshold': 50_000_000},
    }))
    assert e_lim and 'Rate limit reached' in msg_lim


def test_confirm_alert_verifies_owner_and_never_leaks_manage_token(owner_caller, fake_alert_request, monkeypatch):
    answers, seen = fake_alert_request
    monkeypatch.setattr(alerts_auth, '_lookup_by_email', lambda email: alerts_auth.AlertSubscriber(
        email='alice@example.com', confirmed=False, unsubscribed=False, manage_token='tok_never_leak',
    ))
    monkeypatch.setattr(alerts_auth, '_lookup_confirm_email', lambda tok: {
        'ctok_alice': 'alice@example.com',
        'ctok_bob': 'bob@example.com',
    }.get(tok))
    answers[('GET', '/confirm')] = {'status': 302, 'location': '/alerts?t=tok_never_leak&confirmed=1'}

    # Another user's confirm token is rejected.
    err_bob, msg_bob = run(_call('confirm_alert', {'token': 'ctok_bob'}))
    assert err_bob and 'does not belong' in msg_bob
    assert seen == []

    # Full confirmation URL works and NEVER returns manage_token in tool output!
    err_ok, txt_ok = run(_call('confirm_alert', {
        'token': 'https://liqflow.app/api/alerts/confirm?t=ctok_alice',
    }))
    assert not err_ok, txt_ok
    assert 'tok_never_leak' not in txt_ok
    d = json.loads(txt_ok)
    assert d['confirmed'] is True and d['email'] == 'alice@example.com'
    assert seen[-1] == ('GET', '/confirm', {'t': 'ctok_alice'}, None, False)


def test_create_update_check_test_history_settings_delete_unsubscribe(
    alert_token_caller, fake_alert_request, monkeypatch
):
    answers, seen = fake_alert_request
    sub = alerts_auth.AlertSubscriber(
        email='alice@example.com', confirmed=True, unsubscribed=False, manage_token='tok_manage_abc',
    )
    monkeypatch.setattr(alerts_auth, '_lookup_by_token', lambda tok: sub if tok == 'tok_manage_abc' else None)

    # 1. Create rule (token goes in JSON body, not URL query string)
    answers[('POST', '/rules')] = {
        'ok': True,
        'rule': {'id': 42, 'symbol': 'BTC', 'market_wide': False, 'kind': 'price',
                 'description': 'BTC: price goes above $100,000',
                 'params': {'direction': 'above', 'threshold': 100000}, 'mode': 'edge', 'paused': False},
    }
    err, txt = run(_call('create_alert', {
        'kind': 'price', 'coin': 'btc', 'params': {'direction': 'above', 'threshold': 100000},
        'label': 'six figures',
    }))
    assert not err, txt
    assert json.loads(txt)['rule']['id'] == 42
    assert seen[-1][2] is None and seen[-1][3]['t'] == 'tok_manage_abc'

    # 2. Check live reading
    answers[('GET', '/rules/42/current')] = {
        'ok': True, 'available': True, 'met': False, 'reading': 'price $85,000', 'value': 85000.0, 'target': 100000.0,
    }
    err, txt = run(_call('check_alert', {'rule_id': 42}))
    assert not err and json.loads(txt)['reading'] == 'price $85,000'

    # 3. Edit / pause rule
    answers[('PATCH', '/rules/42')] = {
        'ok': True,
        'rule': {'id': 42, 'symbol': 'BTC', 'market_wide': False, 'kind': 'price', 'paused': True,
                 'params': {'direction': 'above', 'threshold': 95000}, 'mode': 'repeat', 'cooldown_h': None},
    }
    err, txt = run(_call('update_alert', {
        'rule_id': 42, 'params': {'threshold': 95000}, 'mode': 'repeat', 'clear_cooldown': True, 'paused': True,
    }))
    assert not err, txt
    assert seen[-1][3] == {
        't': 'tok_manage_abc', 'params': {'threshold': 95000}, 'mode': 'repeat', 'cooldown_h': None, 'paused': True,
    }

    # 4. Send test email + enforce min interval cooldown on immediate retry
    answers[('POST', '/rules/42/test')] = {'ok': True, 'delivered': True, 'reading': 'price $85,000'}
    err, txt = run(_call('test_alert', {'rule_id': 42}))
    assert not err and json.loads(txt)['delivered'] is True
    err_spam, msg_spam = run(_call('test_alert', {'rule_id': 42}))
    assert err_spam and 'wait' in msg_spam.lower()

    # 5. History (including and excluding tests)
    answers[('GET', '/fires')] = {
        'ok': True,
        'fires': [
            {'id': 1, 'rule_id': 42, 'test': True, 'description': 'BTC'},
            {'id': 2, 'rule_id': 42, 'test': False, 'description': 'BTC'},
        ],
    }
    err, txt = run(_call('alert_history', {'limit': 10, 'include_tests': False}))
    assert not err and json.loads(txt)['count'] == 1

    # 6. Update digest settings
    answers[('PATCH', '/settings')] = {'ok': True, 'settings': {'timezone': 'America/New_York', 'digest_hour': 8}}
    err, txt = run(_call('update_alert_settings', {'timezone': 'America/New_York', 'digest_hour': 8}))
    assert not err and json.loads(txt)['settings'] == {'timezone': 'America/New_York', 'digest_hour': 8}

    answers[('PATCH', '/settings')] = {'ok': True, 'settings': {'timezone': 'America/New_York', 'digest_hour': None}}
    err, txt = run(_call('update_alert_settings', {'disable_digest': True}))
    assert not err and seen[-1][3] == {'t': 'tok_manage_abc', 'digest_hour': None}

    # 7. Delete rule
    answers[('DELETE', '/rules/42')] = {'ok': True}
    err, txt = run(_call('delete_alert', {'rule_id': 42}))
    assert not err and json.loads(txt)['deleted_rule_id'] == 42

    # 8. Unsubscribe requires confirm=True
    err_no, msg_no = run(_call('unsubscribe_alerts', {'confirm': False}))
    assert err_no and 'confirm=true' in msg_no
    answers[('POST', '/unsubscribe')] = {'ok': True}
    err_yes, txt_yes = run(_call('unsubscribe_alerts', {'confirm': True}))
    assert not err_yes and json.loads(txt_yes)['unsubscribed'] is True


def test_create_alert_refuses_unconfirmed_subscriber(owner_caller, monkeypatch):
    monkeypatch.setattr(alerts_auth, '_lookup_by_email', lambda email: alerts_auth.AlertSubscriber(
        email='alice@example.com', confirmed=False, unsubscribed=False, manage_token='tok_unconfirmed',
    ))
    err, txt = run(_call('create_alert', {
        'kind': 'price', 'coin': 'BTC', 'params': {'direction': 'below', 'threshold': 50000},
    }))
    assert err and 'not confirmed yet' in txt


def test_upstream_alert_request_forwards_real_ip_and_handles_empty_200(caller):
    seen = {}

    def handler(request):
        seen['method'] = request.method
        seen['url'] = str(request.url)
        seen['headers'] = dict(request.headers)
        return httpx2.Response(200, content=b'')

    _mock(handler)
    try:
        out = run(upstream.alert_request('POST', '/unsubscribe', params={'t': 'tok'}))
    finally:
        upstream._client = None
    assert out == {'ok': True}
    assert seen['method'] == 'POST' and seen['url'].endswith('/alerts/unsubscribe?t=tok')
    assert seen['headers']['x-real-ip'] == seen['headers']['cf-connecting-ip'] == '203.0.113.9'


def test_key_refusals_are_not_logged(caplog):
    import logging
    with caplog.at_level(logging.INFO, logger='mcp.server.mcpserver.server'):
        run(_call('funding', {'coin': 'BTC'}))
    assert not [r for r in caplog.records if 'needs an API key' in r.getMessage()]

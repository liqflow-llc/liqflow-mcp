"""
The MCP server's only way to data: LiqFlow's public HTTP APIs (Data, Node, and
Hyperliquid /info), called with the key auth.py picked (the caller's own, or
the server's).

Going through the APIs rather than the database is the point. Rate limits and
usage counting then apply to MCP traffic exactly as they do to a script, and
an endpoint fix lands here for free.

Both APIs are called on loopback, so the request has to be made to look like
what it is -- a public caller -- or the guards would treat it as one of this
machine's own scripts (`_internal()` in both api_key guards: loopback with no
proxy headers is exempt and uncounted). Forwarding the caller's real IP in
X-Real-IP / X-Forwarded-For / CF-Connecting-IP does that, and also puts their
calls in their own per-IP rate-limit bucket instead of a shared one.
"""
import contextvars
import logging
import os
from dataclasses import dataclass

import httpx2 as httpx
from mcp.server.mcpserver.exceptions import ToolError

logger = logging.getLogger(__name__)
# Suppress httpx/httpx2 INFO request-URL logging so query-string tokens
# (`?t=` on alert GET/confirm/unsubscribe requests) are never written to pm2 logs.
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('httpx2').setLevel(logging.WARNING)

VERSION = '1.5.0'

DATA_API = os.getenv('MCP_DATA_API', 'http://127.0.0.1:5000/api').rstrip('/')
NODE_API = os.getenv('MCP_NODE_API', 'http://127.0.0.1:5001/api').rstrip('/')
INFO_API = os.getenv('MCP_INFO_API', 'http://127.0.0.1:5001/info').rstrip('/')
MONITOR_API = os.getenv('MCP_NODE_MONITOR_URL', 'http://127.0.0.1:8787/api/public-state').rstrip('/')

KEYS_URL = 'https://liqflow.app/developers'


@dataclass(frozen=True)
class Caller:
    key: str | None
    ip: str
    user_agent: str
    owner_email: str | None = None
    owner_email_canonical: str | None = None
    alert_token: str | None = None
    # Why `key` is None: 'missing' (none sent) or 'invalid' (sent, not live).
    key_problem: str | None = None


# Set per HTTP request by auth.KeyMiddleware; tasks the SDK spawns to run the
# tool inherit it.
current_caller: contextvars.ContextVar[Caller | None] = contextvars.ContextVar('current_caller', default=None)


class UpstreamError(ToolError):
    """A refusal or failure worth showing the model verbatim (the SDK returns a
    ToolError as an is_error result carrying this message)."""


SETUP_URL = 'https://liqflow.app/docs#mcp'


def key_required_message(problem: str | None) -> str:
    """What a tool call without a working key answers. The model shows it to
    the user, so it says what to do, in the user's terms."""
    lead = ('That LiqFlow API key is invalid or revoked.' if problem == 'invalid' else
            'LiqFlow needs an API key for this: the same key as the LiqFlow API '
            '(free keys include 25,000 calls a month).')
    return (f'{lead} Get one at {KEYS_URL}, then add it to this connection as the header '
            '`Authorization: Bearer lqf_...` (or `X-API-Key: lqf_...`). Apps that only take a URL '
            '(Claude and ChatGPT custom connectors) can use https://liqflow.app/mcp?api_key=lqf_... -- '
            f'keep that URL private, it contains your key. Setup for each app: {SETUP_URL}')


def require_key() -> None:
    """Refuse a tool call that has no working key (UpstreamError -> tool error)."""
    caller = current_caller.get()
    if caller is None or not caller.key:
        raise UpstreamError(key_required_message(caller.key_problem if caller else None))


_client: httpx.AsyncClient | None = None


def client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=3.0),
                                    limits=httpx.Limits(max_connections=50))
    return _client


async def aclose() -> None:
    global _client
    if _client is not None:
        await _client.aclose()
        _client = None


def _headers(caller: Caller) -> dict:
    return {
        'Authorization': f'Bearer {caller.key}',
        'X-Real-IP': caller.ip,
        'X-Forwarded-For': caller.ip,
        'CF-Connecting-IP': caller.ip,
        # The access logs tell MCP traffic apart by this prefix.
        'User-Agent': f'LiqFlow-MCP/{VERSION} ({caller.user_agent[:150]})',
        'Accept': 'application/json',
    }


def _message(resp) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:300]
    if isinstance(body, dict):
        return str(body.get('error') or body.get('message') or body)[:500]
    return str(body)[:300]


async def get(api: str, path: str, params: dict | None = None):
    """GET `path` on 'data' or 'node' as the current caller; the decoded JSON."""
    caller = current_caller.get()
    require_key()
    base = DATA_API if api == 'data' else NODE_API
    params = {k: v for k, v in (params or {}).items() if v is not None}
    try:
        resp = await client().get(f'{base}{path}', params=params, headers=_headers(caller))
    except httpx.TimeoutException:
        raise UpstreamError('The LiqFlow API took too long to answer. Try again shortly.')
    except httpx.HTTPError as e:
        logger.warning(f'upstream {api} {path} failed: {e}')
        raise UpstreamError('The LiqFlow API could not be reached. Try again shortly.')

    if resp.status_code == 200:
        return resp.json()
    msg = _message(resp)
    if resp.status_code == 404:
        raise UpstreamError(f'Not found: {msg}. Check the market symbol with list_markets.')
    if resp.status_code in (401, 403):
        raise UpstreamError(f'{msg} Keys and plans: {KEYS_URL}')
    if resp.status_code == 429:
        raise UpstreamError(msg)
    if resp.status_code == 400:
        raise UpstreamError(f'Bad request: {msg}')
    logger.warning(f'upstream {api} {path} -> {resp.status_code}: {msg}')
    raise UpstreamError(f'The LiqFlow API answered {resp.status_code}. Try again shortly.')


async def post_info(body: dict) -> tuple[object, str | None, float | None]:
    """POST `body` to LiqFlow's read-only Hyperliquid /info proxy as the current
    caller. Returns `(decoded_json, x_liqflow_source, x_liqflow_node_lag)`."""
    caller = current_caller.get()
    require_key()
    headers = {**_headers(caller), 'Content-Type': 'application/json'}
    try:
        resp = await client().post(INFO_API, json=body, headers=headers)
    except httpx.TimeoutException:
        raise UpstreamError('The LiqFlow /info API took too long to answer. Try again shortly.')
    except httpx.HTTPError as e:
        logger.warning(f'upstream info failed: {e}')
        raise UpstreamError('The LiqFlow /info API could not be reached. Try again shortly.')

    if resp.status_code == 200:
        try:
            data = resp.json()
        except ValueError:
            logger.warning(f'upstream info returned non-JSON 200: {resp.text[:200]}')
            raise UpstreamError('The LiqFlow /info API returned an unreadable response.')
        source = resp.headers.get('X-LiqFlow-Source')
        lag_raw = resp.headers.get('X-LiqFlow-Node-Lag')
        try:
            lag = float(lag_raw) if lag_raw is not None else None
        except ValueError:
            lag = None
        return data, source, lag

    msg = _message(resp)
    if resp.status_code in (400, 422):
        raise UpstreamError(f'Invalid /info request: {msg}')
    if resp.status_code == 413:
        raise UpstreamError(f'Request too large: {msg}')
    if resp.status_code in (401, 403):
        raise UpstreamError(f'{msg} Keys and plans: {KEYS_URL}')
    if resp.status_code == 429:
        raise UpstreamError(msg)
    logger.warning(f'upstream info -> {resp.status_code}: {msg}')
    raise UpstreamError(f'The LiqFlow /info API answered {resp.status_code}. Try again shortly.')


async def get_monitor(params: dict | None = None):
    """GET the scrubbed public node monitor state (the feed behind /node)."""
    params = {k: v for k, v in (params or {}).items() if v is not None}
    try:
        resp = await client().get(MONITOR_API, params=params, headers={'Accept': 'application/json'})
    except httpx.TimeoutException:
        raise UpstreamError('The LiqFlow node monitor took too long to answer. Try again shortly.')
    except httpx.HTTPError as e:
        logger.warning(f'upstream monitor failed: {e}')
        raise UpstreamError('The LiqFlow node monitor could not be reached. Try again shortly.')
    if resp.status_code == 200:
        return resp.json()
    msg = _message(resp)
    logger.warning(f'upstream monitor -> {resp.status_code}: {msg}')
    raise UpstreamError(f'The LiqFlow node monitor answered {resp.status_code}. Try again shortly.')


async def alert_request(
    method: str,
    path: str,
    *,
    params: dict | None = None,
    body: dict | None = None,
    follow_redirects: bool = True,
):
    """Call LiqFlow's `/api/alerts{path}` endpoint as the current caller,
    forwarding the caller's real IP so Flask-Limiter budgets apply."""
    caller = current_caller.get()
    require_key()
    headers = _headers(caller)
    if body is not None:
        headers = {**headers, 'Content-Type': 'application/json'}
    params = {k: v for k, v in (params or {}).items() if v is not None}
    try:
        resp = await client().request(
            method,
            f'{DATA_API}/alerts{path}',
            params=params or None,
            json=body,
            headers=headers,
            follow_redirects=follow_redirects,
        )
    except httpx.TimeoutException:
        raise UpstreamError('The LiqFlow alerts API took too long to answer. Try again shortly.')
    except httpx.HTTPError as e:
        logger.warning(f'upstream alerts {method} {path} failed: {e}')
        raise UpstreamError('The LiqFlow alerts API could not be reached. Try again shortly.')

    if not follow_redirects and resp.status_code in (301, 302, 303, 307, 308):
        return {'status': resp.status_code, 'location': resp.headers.get('location', '')}
    if resp.status_code == 200:
        if not resp.content:
            return {'ok': True}
        try:
            return resp.json()
        except ValueError:
            return {'ok': True}
    msg = _message(resp)
    if resp.status_code == 400:
        raise UpstreamError(msg or 'Invalid alert request.')
    if resp.status_code == 404:
        raise UpstreamError(msg or 'Alert not found.')
    if resp.status_code == 429:
        raise UpstreamError(msg or 'Too many alert requests. Please wait before trying again.')
    logger.warning(f'upstream alerts {method} {path} -> {resp.status_code}: {msg}')
    raise UpstreamError(f'The LiqFlow alerts API answered {resp.status_code}. Try again shortly.')

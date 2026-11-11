"""
The MCP server's only way to data: the two public HTTP APIs, called with the
key auth.py picked (the caller's own, or the server's).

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

VERSION = '1.1.1'

DATA_API = os.getenv('MCP_DATA_API', 'http://127.0.0.1:5000/api').rstrip('/')
NODE_API = os.getenv('MCP_NODE_API', 'http://127.0.0.1:5001/api').rstrip('/')

KEYS_URL = 'https://liqflow.app/developers'


@dataclass(frozen=True)
class Caller:
    key: str
    ip: str
    user_agent: str


# Set per HTTP request by auth.KeyMiddleware; tasks the SDK spawns to run the
# tool inherit it.
current_caller: contextvars.ContextVar[Caller | None] = contextvars.ContextVar('current_caller', default=None)


class UpstreamError(ToolError):
    """A refusal or failure worth showing the model verbatim (the SDK returns a
    ToolError as an is_error result carrying this message)."""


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
    if caller is None or not caller.key:
        # Only when MCP_ANON_API_KEY is missing from the server's env.
        logger.error('no API key for an MCP call: is MCP_ANON_API_KEY set?')
        raise UpstreamError('LiqFlow is temporarily unavailable. Try again shortly.')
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

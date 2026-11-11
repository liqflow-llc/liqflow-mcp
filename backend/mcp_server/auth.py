"""
Which key a request's tool calls go upstream with, and the caller's real IP.

The MCP server is free and open: no sign-in, no key needed. Nobody using it
through an assistant comes near the free allowance -- the assistant's own
usage limits bite long before -- so asking people to sign up first only costs
connections. Calls are made with the server's own key (MCP_ANON_API_KEY,
api_keys.kind = 'mcp'), which has a quota nobody reaches and the business
tier's per-IP rate limit: users of one assistant all arrive from that
company's servers, so they share an IP.

A caller who does send a working key (`Authorization: Bearer`, `X-API-Key`
or `?api_key=`, as the APIs take it) is served on it instead, so their usage
shows against their own key. A key that does not work is ignored, never
refused: an old token from the OAuth sign-in this server used to have must
not lock anyone out.

GET /mcp is answered here with 405 (see below).
"""
import json
import logging
import os
import time
from urllib.parse import parse_qs

import anyio
from dotenv import load_dotenv

from backend.mcp_server.upstream import Caller, current_caller

# The server key lives in the backend's env file (ENV_FILE, set by pm2), which
# nothing else here has loaded yet at import time.
load_dotenv(os.getenv('ENV_FILE'))

logger = logging.getLogger(__name__)

DOCS_URL = 'https://liqflow.app/docs#mcp'
MCP_PATHS = ('/mcp', '/mcp/')
ANON_KEY = os.getenv('MCP_ANON_API_KEY', '')

_CACHE_TTL_S = 60
_cache: dict = {}


def _headers(scope) -> dict:
    return {k.decode('latin-1').lower(): v.decode('latin-1') for k, v in scope.get('headers', [])}


def present_key(scope, headers: dict) -> str:
    """A key in any of the places the APIs accept one."""
    auth = headers.get('authorization', '')
    if auth.startswith('Bearer '):
        return auth[7:].strip()
    if headers.get('x-api-key'):
        return headers['x-api-key'].strip()
    qs = parse_qs(scope.get('query_string', b'').decode('latin-1'))
    return (qs.get('api_key') or [''])[0].strip()


def client_ip(scope, headers: dict) -> str:
    """Cloudflare's header first (nginx passes it through), then nginx's own,
    then the socket -- the order backend/services/analytics.client_ip uses."""
    for name in ('cf-connecting-ip', 'x-real-ip'):
        if headers.get(name):
            return headers[name].strip()
    if headers.get('x-forwarded-for'):
        return headers['x-forwarded-for'].split(',')[0].strip()
    client = scope.get('client')
    return client[0] if client else '0.0.0.0'


def _verify(raw: str) -> bool:
    """True if `raw` is a working key. A key store that cannot be asked counts
    as working (fail open, as both API guards do): the key goes upstream and
    is checked and counted there."""
    from backend.services import api_keys
    try:
        return api_keys.verify(raw) is not None
    except api_keys.Unavailable:
        return True


async def key_for(token: str) -> str:
    """The caller's key if it works, else the server's own."""
    if not token.startswith('lqf_'):
        return ANON_KEY
    now = time.monotonic()
    hit = _cache.get(token)
    if hit and now - hit[0] < _CACHE_TTL_S:
        ok = hit[1]
    else:
        ok = await anyio.to_thread.run_sync(_verify, token)
        if len(_cache) > 5000:
            _cache.clear()
        _cache[token] = (now, ok)
    return token if ok else ANON_KEY


async def _send_json(send, status: int, body: dict, extra=()) -> None:
    payload = json.dumps(body).encode()
    await send({'type': 'http.response.start', 'status': status,
                'headers': [(b'content-type', b'application/json'),
                            (b'content-length', str(len(payload)).encode()), *extra]})
    await send({'type': 'http.response.body', 'body': payload})


class KeyMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        headers = _headers(scope)
        if scope.get('path', '') in MCP_PATHS and scope.get('method') == 'GET':
            # The SDK answers GET with an event stream that stays open even in
            # stateless mode, and nothing here ever pushes on it, so every
            # browser, crawler and link preview would hold a connection for
            # Cloudflare's full 100s. 405 is the spec's "no stream here".
            # The same answer for everyone, because Cloudflare's edge cache
            # rule stores GET /mcp regardless of Cache-Control or Accept.
            return await _send_json(send, 405, {'error': f'POST JSON-RPC to this URL. Setup: {DOCS_URL}'},
                                    extra=[(b'allow', b'POST')])
        token = present_key(scope, headers)
        caller = Caller(key=await key_for(token) if token else ANON_KEY,
                        ip=client_ip(scope, headers),
                        user_agent=headers.get('user-agent', 'unknown'))
        reset = current_caller.set(caller)
        try:
            await self.app(scope, receive, send)
        finally:
            current_caller.reset(reset)

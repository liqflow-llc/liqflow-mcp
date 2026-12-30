"""
Which key a request's tool calls go upstream with, and the caller's real IP.

Every tool call needs a LiqFlow API key -- the same key as the APIs, sent the
way the APIs take it (`Authorization: Bearer`, `X-API-Key` or `?api_key=`).
The calls go upstream on that key, so MCP use counts against the owner's plan
quota and rate limit exactly like their scripts do (Philip, 2026-12-31: the
open server had become a free, unmetered API for scripts -- 99.7% of its
December calls -- next to the paid one).

The handshake and tools/list stay open, so a connector can be added and
directories can read the tool list. A tool call without a working key gets a
tool error (require_key) saying where to get a free key and how to add it,
which the assistant shows the user, rather than an HTTP 401 that apps would
answer with an OAuth sign-in this server does not have.

The server's own key (MCP_ANON_API_KEY, api_keys.kind = 'mcp') is no longer
lent to callers; LiqFlow's own clients (the X bot) send it explicitly.

GET /mcp is answered here with 405 (see below).
"""
import json
import logging
import os
import time
from urllib.parse import parse_qs

import anyio
from dotenv import load_dotenv

from backend.mcp_server.upstream import Caller, current_caller, require_key  # noqa: F401

# The backend's env file (ENV_FILE, set by pm2): the alert and DB settings
# that nothing else here has loaded yet at import time.
load_dotenv(os.getenv('ENV_FILE'))

logger = logging.getLogger(__name__)

DOCS_URL = 'https://liqflow.app/docs#mcp'
MCP_PATHS = ('/mcp', '/mcp/')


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


def present_alert_token(scope, headers: dict) -> str:
    """An alert manage token passed in `X-Alert-Token` or `?alert_token=`."""
    if headers.get('x-alert-token'):
        return headers['x-alert-token'].strip()
    qs = parse_qs(scope.get('query_string', b'').decode('latin-1'))
    return (qs.get('alert_token') or [''])[0].strip()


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


def _verify(raw: str):
    """Look up `raw` in `api_keys`.

    Returns:
      - `{'valid': True, 'owner_email': ..., 'owner_email_canonical': ...}` for
        a live key (`owner_email` is set ONLY when `kind == 'key'`, never for
        the server's anonymous `kind == 'mcp'` key).
      - `{'valid': False, 'owner_email': None, 'owner_email_canonical': None}`
        for an unknown or revoked key.
      - On database errors, fails OPEN for data-API key forwarding (`valid=True`)
        and fails CLOSED for alert ownership (`owner_email=None`).
    """
    from backend.config.database import get_db_cursor
    from backend.services import api_keys
    try:
        with get_db_cursor() as cur:
            cur.execute("""
                SELECT kind, email, email_canonical
                FROM api_keys
                WHERE key_hash = %s AND revoked_at IS NULL
            """, (api_keys._hash(raw),))
            row = cur.fetchone()
    except Exception as e:
        logger.warning(f'api key lookup failed: {e}')
        return {'valid': True, 'owner_email': None, 'owner_email_canonical': None}
    if not row:
        return {'valid': False, 'owner_email': None, 'owner_email_canonical': None}
    kind, email, canonical = row
    if kind == 'key' and email:
        norm = email.strip().lower()
        return {'valid': True, 'owner_email': norm, 'owner_email_canonical': (canonical or norm).strip().lower()}
    return {'valid': True, 'owner_email': None, 'owner_email_canonical': None}


def _normalise_verify_result(res) -> dict:
    """Support both dict returns and boolean mocks from unit tests."""
    if isinstance(res, dict):
        return {
            'valid': bool(res.get('valid')),
            'owner_email': res.get('owner_email'),
            'owner_email_canonical': res.get('owner_email_canonical'),
        }
    return {'valid': bool(res), 'owner_email': None, 'owner_email_canonical': None}


async def resolve_key(token: str) -> tuple[str | None, str | None, str | None]:
    """Return `(upstream_key, owner_email, owner_email_canonical)`; the key is
    None when `token` is missing or does not work."""
    if not token or not token.startswith('lqf_'):
        return None, None, None
    now = time.monotonic()
    hit = _cache.get(token)
    if hit and now - hit[0] < _CACHE_TTL_S:
        info = hit[1]
    else:
        raw_res = await anyio.to_thread.run_sync(_verify, token)
        info = _normalise_verify_result(raw_res)
        if len(_cache) > 5000:
            _cache.clear()
        _cache[token] = (now, info)
    if info['valid']:
        return token, info['owner_email'], info['owner_email_canonical']
    return None, None, None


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
        alert_token = present_alert_token(scope, headers) or None
        key, owner_email, owner_email_canonical = await resolve_key(token) if token else (None, None, None)
        caller = Caller(key=key,
                        key_problem=None if key else ('invalid' if token else 'missing'),
                        ip=client_ip(scope, headers),
                        user_agent=headers.get('user-agent', 'unknown'),
                        owner_email=owner_email,
                        owner_email_canonical=owner_email_canonical,
                        alert_token=alert_token)
        reset = current_caller.set(caller)
        try:
            await self.app(scope, receive, send)
        finally:
            current_caller.reset(reset)

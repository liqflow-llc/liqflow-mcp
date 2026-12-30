"""
Alert ownership resolution and abuse/spam guards for LiqFlow MCP.

Auth model (does not weaken the site's passwordless email-ownership model):
* A caller proves ownership through an HTTP credential, NEVER a tool argument
  (long-lived bearer secrets must not enter LLM chat transcripts):
    1. A live user API key (`Authorization: Bearer lqf_...`, `X-API-Key`, or
       `?api_key=lqf_...`) with `api_keys.kind = 'key'`. The key was issued
       only after clicking a single-use claim link sent to `api_keys.email`,
       which proves ownership of that email address (same model as
       `backend/api/account_auth.py`). The server's anonymous `MCP_ANON_API_KEY`
       (`kind = 'mcp'`) NEVER grants alert ownership.
    2. An alert manage token (`X-Alert-Token: <token>` or `?alert_token=<token>`)
       from the subscriber's `/alerts?t=<token>` email link.

Abuse & spam controls:
* Every tool, `alert_kinds` included, needs a working API key (upstream.require_key);
  a key alone (with no matching subscription) cannot trigger outbound emails or
  mutate any subscriber's rules.
* Authenticated callers can only subscribe, confirm, read, edit, test, or delete
  alerts for their OWN verified email address — passing another email is refused.
* New subscribers still go through the email confirmation flow (`subscribe_alert`
  -> confirmation link / `confirm_alert`). `confirm_alert` verifies the token
  belongs to the authenticated caller and never echoes `manage_token` back into
  chat output.
* Per-subscriber in-memory rate limits cap mail-sending tools (`subscribe_alert`,
  `test_alert`) on top of Flask-Limiter's per-IP budgets and `alerts.py`'s DB
  cooldowns, stopping runaway agent retry loops.
"""
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass
from urllib.parse import parse_qs, urlparse

import anyio

from backend.mcp_server.upstream import Caller, UpstreamError, current_caller

logger = logging.getLogger(__name__)

DOCS_URL = 'https://liqflow.app/docs#mcp'
KEYS_URL = 'https://liqflow.app/developers'
ALERTS_URL = 'https://liqflow.app/alerts'

AUTH_HELP = (
    'Authentication required to manage email alerts. Connect with your free '
    'LiqFlow API key (Authorization: Bearer lqf_..., X-API-Key, or ?api_key=) '
    f'from {KEYS_URL}, or your alert token (X-Alert-Token or ?alert_token=) '
    f'from {ALERTS_URL}.'
)

# Per-subscriber sliding-window caps inside liqflow-mcp (on top of Flask's IP
# limits and alerts.py's DB cooldowns).
SUBSCRIBE_MAX_PER_HOUR = 5
TEST_MAX_PER_HOUR = 5
TEST_MIN_INTERVAL_S = 30.0

_rate_lock = threading.Lock()
_rate_buckets: dict[tuple[str, str], deque[float]] = {}


@dataclass(frozen=True)
class AlertSubscriber:
    email: str
    confirmed: bool
    unsubscribed: bool
    manage_token: str | None
    exists: bool = True


def reset_rate_limits() -> None:
    """Clear in-memory mail rate limits (for unit tests)."""
    with _rate_lock:
        _rate_buckets.clear()


def check_mail_rate_limit(scope: str, email: str, *, now: float | None = None) -> None:
    """Enforce per-subscriber caps on outbound-email tools (`subscribe`, `test`)."""
    t = time.monotonic() if now is None else now
    key = (scope, email.strip().lower())
    limit = SUBSCRIBE_MAX_PER_HOUR if scope == 'subscribe' else TEST_MAX_PER_HOUR
    min_gap = TEST_MIN_INTERVAL_S if scope == 'test' else 0.0
    cutoff = t - 3600.0
    with _rate_lock:
        q = _rate_buckets.setdefault(key, deque())
        while q and q[0] <= cutoff:
            q.popleft()
        if min_gap and q and (t - q[-1]) < min_gap:
            wait = max(1, int(min_gap - (t - q[-1]) + 0.999))
            raise UpstreamError(f'Please wait {wait}s before sending another test alert email.')
        if len(q) >= limit:
            raise UpstreamError(
                f'Rate limit reached: at most {limit} {scope} alert emails per hour per address.'
            )
        q.append(t)


def _lookup_by_token(manage_token: str) -> AlertSubscriber | None:
    from backend.config.database import get_db_cursor
    with get_db_cursor() as cur:
        cur.execute("""
            SELECT email, confirmed_at, unsubscribed_at, manage_token
            FROM alert_subscribers
            WHERE manage_token = %s
        """, (manage_token,))
        row = cur.fetchone()
    if not row:
        return None
    return AlertSubscriber(
        email=row[0],
        confirmed=row[1] is not None,
        unsubscribed=row[2] is not None,
        manage_token=row[3],
        exists=True,
    )


def _lookup_by_email(email: str) -> AlertSubscriber | None:
    from backend.config.database import get_db_cursor
    with get_db_cursor() as cur:
        cur.execute("""
            SELECT email, confirmed_at, unsubscribed_at, manage_token
            FROM alert_subscribers
            WHERE email = %s
        """, (email.strip().lower(),))
        row = cur.fetchone()
    if not row:
        return None
    return AlertSubscriber(
        email=row[0],
        confirmed=row[1] is not None,
        unsubscribed=row[2] is not None,
        manage_token=row[3],
        exists=True,
    )


def _lookup_confirm_email(confirm_token: str) -> str | None:
    from backend.config.database import get_db_cursor
    with get_db_cursor() as cur:
        cur.execute("""
            SELECT email
            FROM alert_subscribers
            WHERE confirm_token = %s
        """, (confirm_token,))
        row = cur.fetchone()
    return row[0] if row else None


def extract_confirm_token(raw: str) -> str:
    """Accept either a bare confirmation token or the full confirmation URL."""
    val = (raw or '').strip()
    if not val:
        raise UpstreamError('Confirmation token is required.')
    if '://' in val or '?' in val:
        parsed = urlparse(val)
        qs = parse_qs(parsed.query)
        tok = (qs.get('t') or [''])[0].strip()
        if not tok:
            raise UpstreamError('Could not find a confirmation token (`t=`) in that URL.')
        return tok
    return val


def _require_caller() -> Caller:
    caller = current_caller.get()
    if caller is None:
        raise UpstreamError(AUTH_HELP)
    return caller


async def resolve_subscriber(*, allow_missing: bool = False) -> AlertSubscriber:
    """Resolve the authenticated caller's alert subscriber record.

    - `X-Alert-Token` / `?alert_token=` resolves directly by `manage_token`.
    - Otherwise a verified user API key (`caller.owner_email`, `kind='key'`)
      resolves by exact normalized email.
    - When `allow_missing=True` and the API key owner has no subscriber row yet,
      returns an `AlertSubscriber(..., exists=False, manage_token=None)`.
    """
    caller = _require_caller()
    if caller.alert_token:
        try:
            sub = await anyio.to_thread.run_sync(_lookup_by_token, caller.alert_token)
        except Exception as e:
            logger.warning(f'alert token lookup failed: {e}')
            raise UpstreamError('Could not verify your alert token right now. Try again shortly.')
        if sub is None:
            raise UpstreamError(
                'Invalid or expired alert token. Request a fresh link at '
                f'{ALERTS_URL} or authenticate with a LiqFlow API key from {KEYS_URL}.'
            )
        return sub

    if not caller.owner_email:
        raise UpstreamError(AUTH_HELP)

    try:
        sub = await anyio.to_thread.run_sync(_lookup_by_email, caller.owner_email)
    except Exception as e:
        logger.warning(f'alert subscriber lookup failed: {e}')
        raise UpstreamError('Could not look up your alert subscription right now. Try again shortly.')

    if sub is None:
        if allow_missing:
            return AlertSubscriber(
                email=caller.owner_email,
                confirmed=False,
                unsubscribed=False,
                manage_token=None,
                exists=False,
            )
        raise UpstreamError(
            f'No email alert subscription exists yet for {caller.owner_email}. '
            'Create your first alert via the subscription flow to receive a confirmation email.'
        )
    return sub


async def require_confirmed_subscriber() -> AlertSubscriber:
    """Resolve the caller's subscriber and require that their email is confirmed."""
    sub = await resolve_subscriber(allow_missing=False)
    if not sub.confirmed:
        raise UpstreamError(
            f'Alerts for {sub.email} are not confirmed yet. Check your inbox for '
            'the LiqFlow confirmation link and confirm before managing rules.'
        )
    if not sub.manage_token:
        raise UpstreamError('Alert subscription could not be loaded. Try again shortly.')
    return sub


async def verify_confirm_token_owner(confirm_token: str) -> str:
    """Ensure the authenticated caller owns the pending `confirm_token`."""
    sub = await resolve_subscriber(allow_missing=True)
    try:
        token_email = await anyio.to_thread.run_sync(_lookup_confirm_email, confirm_token)
    except Exception as e:
        logger.warning(f'confirm token lookup failed: {e}')
        raise UpstreamError('Could not verify that confirmation token right now. Try again shortly.')
    if not token_email:
        raise UpstreamError(
            'That confirmation token is invalid, expired, or has already been used.'
        )
    if token_email.strip().lower() != sub.email.strip().lower():
        raise UpstreamError(
            'That confirmation token does not belong to your authenticated email address.'
        )
    return sub.email


def assert_own_email(sub: AlertSubscriber, requested_email: str | None) -> str:
    """Return the verified owner email; refuse attempts to target another address."""
    owner = sub.email.strip().lower()
    if requested_email is not None and requested_email.strip():
        req = requested_email.strip().lower()
        if req != owner:
            raise UpstreamError(
                f'You can only manage alerts for your authenticated email ({owner}), '
                f'not {req}.'
            )
    return owner

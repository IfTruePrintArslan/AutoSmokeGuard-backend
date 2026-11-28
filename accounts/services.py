"""
Business logic for the accounts API.

Kept separate from ``accounts.views`` so the token/reset mechanics — minting
a JWT pair, issuing and consuming a password-reset token, revoking every
refresh token a user holds — can be read (and reused) without any DRF
request/response plumbing in the way.  Views stay thin: parse input, call
one of these, shape the response.
"""
import hashlib
import logging
import threading

from django.conf import settings
from django.core.mail import send_mail
from django.db import transaction
from django.utils import timezone
from rest_framework_simplejwt.token_blacklist.models import (
    BlacklistedToken,
    OutstandingToken,
)
from rest_framework_simplejwt.tokens import RefreshToken

from .models import PasswordResetToken

logger = logging.getLogger('asg.accounts')


# ---------------------------------------------------------------------------
# Client metadata
# ---------------------------------------------------------------------------

def get_client_ip(request):
    """
    The caller's address, as far as this deployment can vouch for it.

    Delegates to DRF's ``BaseThrottle.get_ident`` — the very method every
    per-IP throttle keys on — so the audit log always names the address that
    is actually being rate limited, and there is one definition of "client
    address" in the project rather than two that can drift.

    That method honours ``REST_FRAMEWORK['NUM_PROXIES']`` (env
    ``ASG_TRUSTED_PROXIES``, see config/settings.py): with 0 it returns the
    socket peer (``REMOTE_ADDR``) and ignores ``X-Forwarded-For`` entirely;
    with N it returns the N-th entry from the *right* of that header, i.e.
    the address the outermost trusted proxy appended.  This used to return
    the *first* X-Forwarded-For entry, which is whatever the client chose to
    send, so a failed-login line could be made to blame any address at all.
    """
    from rest_framework.throttling import BaseThrottle

    return BaseThrottle().get_ident(request) or ''


# ---------------------------------------------------------------------------
# JWT issuance / revocation
# ---------------------------------------------------------------------------

def issue_tokens(user):
    """
    Mint a fresh access/refresh pair for ``user``.

    Used by register and login so the client walks away authenticated in
    the same round trip that created/verified the account — no separate
    login call needed straight after signing up.
    """
    refresh = RefreshToken.for_user(user)
    return {
        'access': str(refresh.access_token),
        'refresh': str(refresh),
    }


def revoke_all_refresh_tokens(user):
    """
    Blacklist every outstanding refresh token belonging to ``user``.

    Called after a password change: a stolen, or merely still-cached, old
    refresh token must not be able to keep a session alive once the
    password it was issued under is no longer valid.

    This is only *half* of "log everyone out", and on its own it was the
    review's finding ASG-08.  Blacklisting is a lookup the *refresh* endpoint
    performs; an access token is never looked up anywhere, so one already in
    flight stayed valid until its own ``exp`` — up to 30 more minutes of full
    API access for the attacker the reset was meant to evict.

    The other half is ``accounts.User.password_changed_at``, stamped by
    ``User.set_password`` and enforced by
    ``accounts.authentication.PasswordChangeAwareJWTAuthentication``.  Both
    run in ``accounts.views.PasswordResetConfirmView``; changing one without
    the other reopens the hole, so they are cross-referenced here on purpose.
    """
    outstanding = OutstandingToken.objects.filter(user=user)
    revoked = 0
    for token in outstanding:
        _, created = BlacklistedToken.objects.get_or_create(token=token)
        if created:
            revoked += 1
    logger.info('Revoked %s outstanding refresh token(s) for %s',
               revoked, user.email)


# ---------------------------------------------------------------------------
# Password reset
# ---------------------------------------------------------------------------

def create_reset_token(user):
    """
    Issue a new password-reset token for ``user``.

    Any tokens still outstanding for this user are invalidated first, so a
    user who requests several resets in a row only ever has one live link —
    a stale, previously issued token cannot be used after a newer one has
    been minted.

    Logging (security review finding ASG-05)
    ----------------------------------------
    The token itself is **never** written to the log.  A password-reset token
    is a live, single-use account-takeover credential for a full hour; writing
    it to ``backend/logs/backend.log`` put a working credential for every
    account that ever requested a reset into a plain file that outlives the
    token's TTL, is rotated rather than purged, and is routinely shipped to
    log aggregators and attached to bug reports.

    What is logged instead is a *reference*: the token row's UUID primary key
    plus a truncated SHA-256 of the secret.  That is enough to correlate "a
    reset was issued" with "that reset was consumed" when investigating an
    incident, and cannot be used to reset anybody's password.

    There is no mail server in this deployment; the delivery channel is the
    ``debug_token`` field the view returns while ``DEBUG`` is on (see
    ``accounts.views.PasswordResetRequestView``), not the log.
    """
    PasswordResetToken.objects.filter(user=user, used=False).update(used=True)
    token = PasswordResetToken.objects.create(user=user)
    logger.info(
        'Password reset token issued for %s (token_id=%s ref=%s)',
        user.email, token.token_id, token_reference(token.token),
    )
    return token


def token_reference(raw_token):
    """
    A short, non-reversible handle for a secret, safe to write to a log.

    Twelve hex characters of SHA-256 — enough to tie two log lines together
    when reconstructing an incident, far too little to recover the 256-bit
    token it refers to.
    """
    if not raw_token:
        return 'none'
    return hashlib.sha256(str(raw_token).encode('utf-8')).hexdigest()[:12]


def send_password_reset_email(user, reset_token):
    """
    E-mail ``user`` the link that lets them choose a new password.

    Never raises: a mail outage must not turn the (deliberately uniform)
    reset response into a 500, and must not reveal whether the address
    exists.  Failures are logged and swallowed; returns True on success.
    """
    base = str(settings.ASG.get('FRONTEND_URL', '')).rstrip('/')
    link = f'{base}/reset-password?token={reset_token.token}'
    minutes = max(1, int((reset_token.expires_at - timezone.now()).total_seconds() // 60))
    if minutes >= 60:
        expiry = f'{round(minutes / 60)} hour(s)'
    else:
        expiry = f'{minutes} minute(s)'
    body = (
        'Hello,\n\n'
        'We received a request to reset your AutoSmokeGuard password. '
        'Open the link below to choose a new one:\n\n'
        f'{link}\n\n'
        f'This link expires in {expiry} and can be used once. '
        'If you did not request this, you can ignore this e-mail.\n'
    )
    try:
        send_mail(
            'Reset your AutoSmokeGuard password', body,
            settings.DEFAULT_FROM_EMAIL, [user.email], fail_silently=False,
        )
    except Exception:
        logger.exception('Failed to send password reset e-mail to %s', user.email)
        return False
    return True


def dispatch_password_reset_email(user, reset_token):
    """
    Send the reset e-mail off the request path.

    Sending inline would make the response for a known address measurably
    slower than for an unknown one (account enumeration by timing) and let an
    SMTP stall block the request thread.  The send runs in a daemon thread
    once the surrounding transaction commits; ``send_password_reset_email``
    never raises and logs its own failures.
    """
    def _start():
        threading.Thread(
            target=send_password_reset_email,
            args=(user, reset_token),
            name='asg-reset-email',
            daemon=True,
        ).start()

    transaction.on_commit(_start)


def peek_reset_token_user(raw_token):
    """
    Return the user owning a live reset token, WITHOUT consuming it.

    Used so password validation can compare the new password against the
    account's own attributes (``UserAttributeSimilarityValidator``), and by
    ``POST /api/password-reset/validate`` to tell the page up front whether
    the link is still usable.  Has no side effects.
    Returns ``None`` for anything unknown, expired or used; the confirm view
    still answers those with ``invalid_reset_token`` via ``consume_reset_token``.
    """
    if not isinstance(raw_token, str) or not raw_token:
        return None
    reset_token = PasswordResetToken.objects.select_related('user').filter(
        token=raw_token,
    ).first()
    if reset_token is None or not reset_token.is_valid():
        return None
    return reset_token.user


def consume_reset_token(raw_token):
    """
    Validate ``raw_token`` and mark it used, returning the owning user.

    Raises ``PasswordResetToken.DoesNotExist`` for anything that is not a
    live, unused token within its TTL — unknown, expired and already-used
    tokens are all indistinguishable to the caller by design (the view
    answers all three with the same ``code="invalid_reset_token"``).
    """
    reset_token = PasswordResetToken.objects.select_related('user').get(
        token=raw_token,
    )

    if not reset_token.is_valid():
        # Logged as a reference only — never the token (finding ASG-05).
        logger.warning(
            'Rejected an expired or already-used password reset token '
            '(token_id=%s ref=%s)',
            reset_token.token_id, token_reference(raw_token),
        )
        raise PasswordResetToken.DoesNotExist(
            'Password reset token is expired or already used.',
        )

    reset_token.mark_used()
    logger.info(
        'Password reset token consumed for %s (token_id=%s ref=%s)',
        reset_token.user.email, reset_token.token_id,
        token_reference(raw_token),
    )
    return reset_token.user

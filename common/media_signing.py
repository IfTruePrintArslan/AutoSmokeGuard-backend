"""
Signed, expiring media URLs (security review finding ASG-04).

The problem this closes
-----------------------
Everything the pipeline writes for a user — the uploaded footage, the
annotated preview, every frame, crop and smoke mask — is shown in the SPA
through ``<img src=...>``.  An image request cannot carry the ``Bearer``
header the API authenticates with, so these files used to be *capability
URLs*: the unguessable UUID path was the only credential, it never expired,
and nothing short of deleting the file could revoke it.  A URL that leaked
through browser history, a screenshot, a proxy log or a copied API response
granted permanent anonymous access.

What a media URL looks like now
-------------------------------
::

    /media/<relative path>?exp=<unix seconds>&sig=<token>

``sig`` is ``HMAC-SHA256`` over ``"<exp>:<relative path>"`` keyed with a key
derived from ``SECRET_KEY`` through :func:`django.utils.crypto.salted_hmac`
(salt :data:`SALT`, so the key is useless for anything but this), encoded as
unpadded url-safe base64.  The path is the *canonical* MEDIA_ROOT-relative
form (see :func:`canonical_path`), so a request for a different file — or a
different spelling of the same file — needs a different signature.

The serving view (``common.views.serve_media``) refuses, with ``403``, a
request whose signature is missing, malformed, wrong, expired, or carries an
``exp`` further in the future than this server would ever issue.  It checks
the expiry *before* the HMAC, so "expired" is answered for any stale ``exp``
regardless of the signature and is not an oracle for signature validity.

Why ``exp`` is rounded (cacheability)
-------------------------------------
A naive ``exp = now + TTL`` changes every second, so every API response would
carry a fresh URL and the browser could never reuse a cached image.  Instead
``exp`` is ``now + TTL`` rounded **up** to the next multiple of
``BUCKET`` (multiples of the Unix epoch, so every worker process agrees).
Every response inside one bucket therefore emits byte-identical URLs; a link
stays valid for between ``TTL`` and ``TTL + BUCKET`` seconds.  Defaults: 6 h
TTL, 1 h bucket — long enough that a results page left open over lunch keeps
its images, short enough that a leaked link is dead by the next working day.
Both come from ``settings.ASG`` (``MEDIA_URL_TTL_SECONDS`` /
``MEDIA_URL_BUCKET_SECONDS``, env ``ASG_MEDIA_URL_TTL_SECONDS`` /
``ASG_MEDIA_URL_BUCKET_SECONDS``).

Key rotation
------------
Verification also accepts signatures made with any key in
``SECRET_KEY_FALLBACKS``, the same mechanism Django's own signing uses, so a
rotation does not break images that are already on screen.  Rotating
``SECRET_KEY`` *without* a fallback revokes every outstanding media link at
once — the emergency lever the old capability URLs never had.

What this deliberately does not do
----------------------------------
A signed link is still a bearer token for its lifetime: whoever holds a
fresh URL can fetch that one file until ``exp``, without logging in.  Binding
it to a user would need a cookie, which an ``<img>`` on a different origin
(the Vite dev server) cannot be relied on to send.  The window is what is
bounded — from "forever" to at most ``TTL + BUCKET``.
"""
import base64
import posixpath
import time
from urllib.parse import quote

from django.conf import settings
from django.utils.crypto import constant_time_compare, salted_hmac

#: Key-derivation salt.  Changing it invalidates every outstanding link.
SALT = 'asg.media-url'

#: Query-string parameter names.
EXP_PARAM = 'exp'
SIG_PARAM = 'sig'

#: Fallbacks used only if ``settings.ASG`` lacks the keys (a test that
#: replaces the whole block).  Mirror config/settings.py.
DEFAULT_TTL_SECONDS = 6 * 60 * 60
DEFAULT_BUCKET_SECONDS = 60 * 60

#: Longest ``exp`` accepted, in digits.  A Unix timestamp has 10 until 2286;
#: anything much longer is garbage and is refused before ``int()``.
_MAX_EXP_DIGITS = 12

#: An HMAC-SHA256 digest is 43 characters of unpadded base64; anything far
#: longer is refused before it reaches the comparison.
_MAX_SIG_LENGTH = 128

# Denial reasons returned by :func:`check_signature`.  ``EXPIRED`` is the
# only one an honest client hits (a page left open past ``exp``); every other
# one means the URL was not issued by this server as presented.
MISSING = 'missing'
MALFORMED = 'malformed'
EXPIRED = 'expired'
TOO_FAR = 'expiry too far in the future'
BAD_SIGNATURE = 'bad signature'


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

def _asg(key, default):
    return getattr(settings, 'ASG', {}).get(key, default)


def _positive_int(value, default):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def ttl_seconds():
    """Minimum lifetime of a freshly issued link, in seconds."""
    return _positive_int(_asg('MEDIA_URL_TTL_SECONDS', DEFAULT_TTL_SECONDS),
                         DEFAULT_TTL_SECONDS)


def bucket_seconds():
    """Granularity ``exp`` is rounded up to, in seconds."""
    return _positive_int(
        _asg('MEDIA_URL_BUCKET_SECONDS', DEFAULT_BUCKET_SECONDS),
        DEFAULT_BUCKET_SECONDS,
    )


def max_lifetime_seconds():
    """The longest a link this server issues can possibly stay valid."""
    return ttl_seconds() + bucket_seconds()


def accel_redirect_prefix():
    """Internal nginx location to hand verified requests to, or ``''``."""
    prefix = _asg('MEDIA_ACCEL_REDIRECT_PREFIX', '') or ''
    if prefix and not prefix.endswith('/'):
        prefix += '/'
    return prefix


def _now():
    """Current Unix time in whole seconds.  Patched by the tests."""
    return int(time.time())


# ---------------------------------------------------------------------------
# Signing
# ---------------------------------------------------------------------------

def canonical_path(relative_path):
    """
    The one spelling of a media path that gets signed, or ``None``.

    Leading slashes are dropped and the path is normalised (``a/./b``,
    ``a//b`` and ``a/x/../b`` all become ``a/b``), so the URL a browser
    sends back is exactly the string that was signed — browsers resolve dot
    segments themselves before requesting.  ``None`` for an empty value and
    for anything that normalises outside the media root: such a path can
    never be served, so no URL is minted for it.
    """
    if relative_path is None:
        return None
    text = str(relative_path).lstrip('/')
    if not text:
        return None
    normalised = posixpath.normpath(text)
    if normalised in ('.', '..') or normalised.startswith('../'):
        return None
    return normalised


def expiry_for(now=None):
    """``now + TTL`` rounded *up* to the next bucket boundary."""
    now = _now() if now is None else int(now)
    bucket = bucket_seconds()
    deadline = now + ttl_seconds()
    return -(-deadline // bucket) * bucket


def compute_signature(relative_path, exp, *, secret=None):
    """``sig`` for ``(relative_path, exp)`` under ``secret`` (default key)."""
    message = f'{int(exp)}:{relative_path}'
    digest = salted_hmac(SALT, message, secret=secret,
                         algorithm='sha256').digest()
    return base64.urlsafe_b64encode(digest).rstrip(b'=').decode('ascii')


def signed_media_url(relative_path, *, now=None):
    """
    ``/media/<path>?exp=..&sig=..`` for a MEDIA_ROOT-relative path.

    ``None`` when there is nothing to link to (see :func:`canonical_path`).
    The path is percent-encoded so a character such as ``?`` or ``#`` in a
    stored name cannot break out of the path into the query string.
    """
    path = canonical_path(relative_path)
    if path is None:
        return None
    exp = expiry_for(now)
    sig = compute_signature(path, exp)
    base = settings.MEDIA_URL.rstrip('/') + '/'
    return f'{base}{quote(path, safe="/")}?{EXP_PARAM}={exp}&{SIG_PARAM}={sig}'


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def _verification_keys():
    yield settings.SECRET_KEY
    yield from getattr(settings, 'SECRET_KEY_FALLBACKS', None) or ()


def check_signature(relative_path, exp_raw, sig_raw, *, now=None):
    """
    ``None`` if ``(relative_path, exp, sig)`` is a live link, else why not.

    ``relative_path`` is the decoded path after ``MEDIA_URL`` exactly as the
    request carried it.  It must already be canonical — a URL this server
    issued always is — so ``uploads/1/./x.jpg`` is refused rather than
    quietly treated as ``uploads/1/x.jpg``.
    """
    if not exp_raw or not sig_raw:
        return MISSING
    if (not exp_raw.isascii() or not exp_raw.isdigit()
            or len(exp_raw) > _MAX_EXP_DIGITS
            or exp_raw != str(int(exp_raw))):
        return MALFORMED
    if not sig_raw.isascii() or len(sig_raw) > _MAX_SIG_LENGTH:
        return MALFORMED

    exp = int(exp_raw)
    now = _now() if now is None else int(now)
    # Expiry first, on purpose: see the module docstring.
    if exp <= now:
        return EXPIRED
    if exp > now + max_lifetime_seconds():
        return TOO_FAR

    path = canonical_path(relative_path)
    if path is None or path != relative_path:
        return MALFORMED

    for key in _verification_keys():
        if constant_time_compare(sig_raw,
                                 compute_signature(path, exp, secret=key)):
            return None
    return BAD_SIGNATURE


def seconds_until(exp, *, now=None):
    """Remaining lifetime of a verified link, for ``Cache-Control``."""
    now = _now() if now is None else int(now)
    return max(0, min(int(exp) - now, max_lifetime_seconds()))

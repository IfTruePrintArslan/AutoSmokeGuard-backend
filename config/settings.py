"""
Django settings for the AutoSmokeGuard backend.

Layout of this module
---------------------
Settings are grouped into labelled blocks separated by ``# ---`` rules so that
the file stays readable as the project grows.  Anything environment-specific is
read from the process environment (optionally seeded from a ``.env`` file that
sits next to ``manage.py``) and always has a development-safe fallback, so a
fresh clone runs with zero configuration — beyond the PostgreSQL server every
environment needs, which ``python start.py`` finds, provisions or starts.

Reference: https://docs.djangoproject.com/en/6.0/ref/settings/
"""

import os
import re
from pathlib import Path
from urllib.parse import parse_qsl, unquote, urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from django.core.exceptions import ImproperlyConfigured
from dotenv import load_dotenv

# Build paths inside the project like this: BASE_DIR / 'subdir'.
BASE_DIR = Path(__file__).resolve().parent.parent

# Load ``backend/.env`` before anything else reads os.environ.  ``load_dotenv``
# is a no-op when the file is absent, which is the normal case in CI.
load_dotenv(BASE_DIR / '.env')


def _env_bool(name, default='False'):
    """Read a boolean-ish env var. Only the exact string 'True' means True."""
    return os.environ.get(name, default) == 'True'


def _env_int(name, default):
    """Read an int env var, falling back to ``default`` when unset/garbage."""
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


def _env_trusted_proxies(name, default=0):
    """
    Read a reverse-proxy hop count: a non-negative integer.

    Unset or blank means ``default``.  Anything else is refused at import
    time rather than coerced: this value decides which address every per-IP
    rate limit keys on, and a silent fallback would either let clients pick
    their own throttle bucket (too high) or put every proxied client in the
    proxy's single bucket (too low) without anyone noticing.
    """
    raw = os.environ.get(name, '').strip()
    if not raw:
        return default
    if not re.fullmatch(r'\d+', raw, flags=re.ASCII):
        raise ImproperlyConfigured(
            f'{name} must be a non-negative integer (the number of reverse '
            f'proxies in front of Django that append to X-Forwarded-For), '
            f'got {raw!r}.'
        )
    return int(raw)


#: Period spellings accepted for a throttle rate.  DRF's
#: ``SimpleRateThrottle.parse_rate`` only looks at the first letter, so it
#: would happily read '10/month' as ten per *minute*; an explicit allow-list
#: refuses that instead of silently loosening the limit.
_THROTTLE_RATE_RE = re.compile(
    r'(\d+)\s*/\s*(s|sec|second|seconds|m|min|minute|minutes'
    r'|h|hour|hours|d|day|days)',
    flags=re.ASCII,
)


def _env_throttle_rate(name, default):
    """
    Read a DRF throttle rate (``'<count>/<period>'``, e.g. ``'10/min'``).

    Unset or blank means ``default``.  A malformed value is refused at import
    time: DRF only parses rates when a throttled request arrives, so a typo
    would otherwise surface as a 500 on every request to the endpoint.
    """
    raw = os.environ.get(name, '').strip()
    if not raw:
        return default
    match = _THROTTLE_RATE_RE.fullmatch(raw)
    if match is None:
        raise ImproperlyConfigured(
            f"{name} must look like '<count>/<period>' with period one of "
            f"s/sec/second(s), m/min/minute(s), h/hour(s), d/day(s) "
            f"(e.g. '10/min'), got {raw!r}."
        )
    count, period = match.groups()
    return f'{int(count)}/{period}'


def _env_positive_seconds(name, default):
    """
    Read a strictly positive whole number of seconds.

    Unset or blank means ``default``.  Anything else that is not a positive
    integer is refused at import time rather than coerced: these values bound
    how long a signed media link stays valid, and a silent fallback (or a
    zero that later divides by zero) would change that lifetime without
    anyone noticing.
    """
    raw = os.environ.get(name, '').strip()
    if not raw:
        return default
    if not re.fullmatch(r'\d+', raw, flags=re.ASCII) or int(raw) <= 0:
        raise ImproperlyConfigured(
            f'{name} must be a positive whole number of seconds, got {raw!r}.'
        )
    return int(raw)


def _env_accel_redirect_prefix(name):
    """
    Read the internal nginx location media is handed off to, or ``''``.

    Blank/unset disables the hand-off and Django streams media itself.  When
    set it must be an absolute URL path (``/protected-media/``); a trailing
    slash is added if missing so the value can be concatenated with a
    relative media path.  Anything that could not be a plain location prefix
    is refused at import time, because a wrong value here does not fail
    loudly — nginx simply serves its SPA fallback for every image.
    """
    raw = os.environ.get(name, '').strip()
    if not raw:
        return ''
    segments = raw.strip('/').split('/')
    if (not re.fullmatch(r'/[A-Za-z0-9._~/-]+', raw, flags=re.ASCII)
            or '//' in raw
            or any(segment in ('', '.', '..') for segment in segments)):
        raise ImproperlyConfigured(
            f'{name} must be an absolute URL path such as '
            f"'/protected-media/', got {raw!r}."
        )
    return raw if raw.endswith('/') else raw + '/'


# ---------------------------------------------------------------------------
# Security — read from environment; fall back to dev-only defaults.
# In production, set SECRET_KEY, DEBUG=False, and ALLOWED_HOSTS via env vars
# or a .env file loaded before Django starts (handled above with python-dotenv).
# ---------------------------------------------------------------------------

DEBUG = _env_bool('DEBUG', 'True')

#: The zero-configuration development key.  It is committed to this repository,
#: so it is public: anyone who can read this file can mint a valid token with
#: it.  It is only ever acceptable with DEBUG=True — see the guard below.
INSECURE_DEV_SECRET_KEY = (
    'django-insecure-dev-fallback-replace-in-production-do-not-use-as-is'
)

_SECRET_KEY_FROM_ENV = os.environ.get('SECRET_KEY', '').strip()

# Fail closed, not open (security review finding ASG-01).
#
# SECRET_KEY is also SIMPLE_JWT['SIGNING_KEY'] (see the JWT block below), so a
# deployment that boots on the public fallback above is not merely "using a
# weak key": every access token in the system can be forged by anyone who has
# read this file, which is a complete authentication bypass.  Django's own
# ``check --deploy`` reports that only as a *warning* (security.W009), and only
# when somebody remembers to run it, so it cannot be the control we rely on.
#
# With DEBUG=False an explicit SECRET_KEY is therefore mandatory, and its
# absence stops the process at import time instead of serving traffic on a
# publicly known key.  docker-compose.yml already enforces the same rule from
# the outside (``${SECRET_KEY:?...}``); this covers every other way the app
# can be started.
#: Published placeholders (.env.example) that people copy unchanged.  Matched
#: case-insensitively as a prefix so ``replace-me-...`` variants are caught too.
_PLACEHOLDER_SECRET_KEY_PREFIXES = (
    'replace-me',
    'changeme',
    'change-me',
    'django-insecure-',
)


def _is_placeholder_secret(value):
    """True if ``value`` starts with a placeholder published in .env.example."""
    return value.lower().startswith(_PLACEHOLDER_SECRET_KEY_PREFIXES)


def _secret_key_problem(key):
    """Why ``key`` is unusable as a production key, or ``None`` if it is fine.

    Mirrors Django's own ``check_secret_key`` heuristics (at least 50
    characters, at least 5 unique characters, not a ``django-insecure-``
    key) and adds the placeholders this repository publishes.
    """
    if _is_placeholder_secret(key):
        return 'it is a published placeholder value, not a real secret'
    if len(key) < 50:
        return 'it is shorter than 50 characters (%d)' % len(key)
    if len(set(key)) < 5:
        return 'it has fewer than 5 unique characters'
    return None


if _SECRET_KEY_FROM_ENV and not DEBUG and _secret_key_problem(_SECRET_KEY_FROM_ENV):
    from django.core.exceptions import ImproperlyConfigured

    raise ImproperlyConfigured(
        'SECRET_KEY is not acceptable when DEBUG=False: %s. It signs every '
        'JWT this service issues, so a guessable or publicly known key lets '
        'anyone forge a token for any account. Generate one with:\n'
        '    python -c "import secrets; print(secrets.token_urlsafe(64))"\n'
        'and supply it via the SECRET_KEY environment variable or backend/.env.'
        % _secret_key_problem(_SECRET_KEY_FROM_ENV)
    )
elif _SECRET_KEY_FROM_ENV:
    SECRET_KEY = _SECRET_KEY_FROM_ENV
elif DEBUG:
    SECRET_KEY = INSECURE_DEV_SECRET_KEY
else:
    from django.core.exceptions import ImproperlyConfigured

    raise ImproperlyConfigured(
        'SECRET_KEY must be set in the environment when DEBUG=False. It signs '
        'every JWT this service issues, so booting on the built-in development '
        'fallback would let anyone who has read config/settings.py forge a '
        'token for any account. Generate one with:\n'
        '    python -c "import secrets; print(secrets.token_urlsafe(64))"\n'
        'and supply it via the SECRET_KEY environment variable or backend/.env.'
    )

ALLOWED_HOSTS = [
    host.strip()
    for host in os.environ.get('ALLOWED_HOSTS', '127.0.0.1,localhost').split(',')
    if host.strip()
]

# The whole project authenticates against our own UUID-keyed user table.
AUTH_USER_MODEL = 'accounts.User'


# ---------------------------------------------------------------------------
# Application definition
# Local apps are listed last so their checks/signals load after third-party
# machinery is in place.  ``common`` comes first among them because the other
# apps import its abstract models, validators and storage helpers.
# ---------------------------------------------------------------------------

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    # Third-party
    'rest_framework',
    'rest_framework_simplejwt',
    'rest_framework_simplejwt.token_blacklist',
    'corsheaders',
    'django_filters',
    'drf_spectacular',
    # Local
    'common',
    'accounts',
    'uploads',
    'analysis',
    'reports',
    'system_config',   # Django app label is 'sysconfig' — see its __init__.py
    'health',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    # Gates the /media/ tree (blocks the reports/ subtree and any traversal
    # attempt) before anything can serve a file from it. Sits this high on
    # purpose: it must run ahead of WhiteNoise and ahead of the signed-URL
    # media view config.urls registers (which repeats the same check as
    # defence in depth). See common.middleware for the scope of what it does
    # and common.media_signing for the signature layer (finding ASG-04).
    'common.middleware.MediaGuardMiddleware',
    # Rewrites an HTML 404 under /api/ into the {detail, code, errors}
    # envelope (robustness finding §B: a malformed <uuid:...> path parameter
    # 404s at the URL resolver, so DRF's exception handler never runs — and
    # under DEBUG Django's technical 404 page lists every registered URL
    # pattern to an unauthenticated caller). Placed here, near the top, so
    # its *response* phase runs last: CommonMiddleware has already had its
    # APPEND_SLASH say and CorsMiddleware has already attached its headers.
    # See common.middleware for the full rationale and for the responses it
    # deliberately leaves alone.
    'common.middleware.ApiErrorEnvelopeMiddleware',
    # WhiteNoise serves collected static files (admin CSS, Swagger UI assets)
    # straight from the WSGI app; it must sit directly after SecurityMiddleware.
    'whitenoise.middleware.WhiteNoiseMiddleware',
    # CorsMiddleware must come as high as possible — before any middleware that
    # generates responses such as CommonMiddleware.
    'corsheaders.middleware.CorsMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
    # Last in the chain so the timing it records covers every other middleware.
    'common.middleware.RequestLogMiddleware',
]

ROOT_URLCONF = 'config.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
            ],
        },
    },
]

WSGI_APPLICATION = 'config.wsgi.application'


# ---------------------------------------------------------------------------
# Database — PostgreSQL in every environment
#
# PostgreSQL is the only supported application database.  Local development
# (python start.py), the test suite, CI and Docker all run on it, so what the
# tests exercise is what production runs: row-level locks and
# ``SELECT ... FOR UPDATE``, enforced column lengths, server-side JSON paths.
#
# DATABASE_URL picks the server.  It must be a ``postgres://`` or
# ``postgresql://`` URL and is parsed by hand with urllib, so we take no
# dependency on dj-database-url; anything after '?' (``?sslmode=require``) is
# handed to psycopg verbatim.
#
# * Unset, DEBUG=True  -> DEV_DATABASE_URL below.  The launcher provisions
#   that database on a local server (or in a Docker container) and writes the
#   URL it actually chose into backend/.env, which load_dotenv() above has
#   already applied — so plain ``manage.py`` and pytest follow it too.
# * Unset, DEBUG=False -> refused.  A production process must never quietly
#   fall back to a loopback default.
# * Not PostgreSQL     -> refused, sqlite:// included.  An old SQLite file is
#   copied over once with ``manage.py import_sqlite <path>`` (the launcher
#   does that automatically for backend/db.sqlite3); it is never served.
#
# Concurrency (NFR: 10 concurrent users).  The analysis worker pool writes
# from threads inside the web process while requests write too.  PostgreSQL
# handles that natively — MVCC readers never wait for writers, and writers
# only queue behind a lock on the *same row* — so there is no database-wide
# write lock to tune around.  ``analysis.services.retry_on_lock`` stays as
# defence in depth for the one lock failure PostgreSQL can still report (a
# deadlock, which aborts only the losing transaction).
# ---------------------------------------------------------------------------

#: Password of the local development role.  It is public on purpose: the role
#: only ever lives on a developer's own loopback-bound server or container,
#: and the guard below refuses it whenever DEBUG is off.
DEV_DATABASE_PASSWORD = 'asg-local-dev'

#: The documented local development database (see the launcher,
#: tools/dev_db.py, which provisions exactly this role and database).
DEV_DATABASE_URL = (
    f'postgresql://asg:{DEV_DATABASE_PASSWORD}@127.0.0.1:5432/autosmokeguard'
)

_DATABASE_URL = os.environ.get('DATABASE_URL', '').strip()

if not _DATABASE_URL:
    if not DEBUG:
        raise ImproperlyConfigured(
            'DATABASE_URL must be set when DEBUG=False, e.g. '
            'postgresql://<user>:<password>@<host>:5432/<database>. '
            'PostgreSQL is the only supported database; the local '
            'development default is only used with DEBUG=True.'
        )
    _DATABASE_URL = DEV_DATABASE_URL

_url = urlparse(_DATABASE_URL)
if _url.scheme not in ('postgres', 'postgresql'):
    # The URL itself is not echoed: it may carry a password.
    raise ImproperlyConfigured(
        f'DATABASE_URL must be a postgres:// or postgresql:// URL (got a '
        f'{_url.scheme or "scheme-less"} URL). PostgreSQL is the only '
        f'supported database. To bring data over from an old SQLite file '
        f'run: python manage.py import_sqlite <path-to-db.sqlite3>'
    )

_db_password = unquote(_url.password or '')
# docker-compose builds DATABASE_URL from POSTGRES_PASSWORD, so an un-edited
# .env.example would otherwise boot production with a password that is
# published in the repository.  The same goes for the development password
# above.  The message deliberately does not echo the password back.
if not DEBUG and (_is_placeholder_secret(_db_password)
                  or _db_password == DEV_DATABASE_PASSWORD):
    raise ImproperlyConfigured(
        'DATABASE_URL uses a database password that is published in this '
        'repository (the .env.example placeholder or the local-development '
        'default); set POSTGRES_PASSWORD in .env to a real secret '
        '(python -c "import secrets; print(secrets.token_urlsafe(32))") '
        'and restart the stack.'
    )

_db_options = dict(parse_qsl(_url.query))
# Fail in seconds, not minutes, when the server is down or firewalled: libpq
# has no connect timeout of its own.  A ?connect_timeout= in the URL wins.
_db_options.setdefault('connect_timeout', '10')

DATABASES = {
    'default': {
        'ENGINE': 'django.db.backends.postgresql',
        'NAME': unquote(_url.path.lstrip('/')),
        'USER': unquote(_url.username or ''),
        'PASSWORD': _db_password,
        'HOST': _url.hostname or 'localhost',
        'PORT': str(_url.port or 5432),
        # Close each connection when its request ends.  Connections belong to
        # threads, and runserver (the launcher's server) starts a new thread
        # per HTTP connection: a kept connection can never be reused there and
        # stays open after its thread is gone, until max_connections runs out
        # and every request fails.  Only a server with a fixed thread pool may
        # raise this; docker/entrypoint.sh does so for gunicorn.
        'CONN_MAX_AGE': _env_int('DB_CONN_MAX_AGE', 0),
        # Reused connections are re-validated first, so a server or container
        # restart costs one reconnect instead of a 500.
        'CONN_HEALTH_CHECKS': True,
        'OPTIONS': _db_options,
        # Django's test runner creates test_<NAME> on the same server (the
        # role needs CREATEDB).  ASG_TEST_DB_NAME overrides that name, e.g.
        # to keep two simultaneous test runs on one server apart.
        'TEST': {'NAME': os.environ.get('ASG_TEST_DB_NAME', '').strip() or None},
    }
}


# ---------------------------------------------------------------------------
# Password storage and validation
# PBKDF2 is listed first explicitly: it is the hasher every password in this
# project is written with, and pinning it keeps hashes reproducible across
# machines that may or may not have argon2/bcrypt available.
# ---------------------------------------------------------------------------

PASSWORD_HASHERS = [
    'django.contrib.auth.hashers.PBKDF2PasswordHasher',
    'django.contrib.auth.hashers.PBKDF2SHA1PasswordHasher',
    'django.contrib.auth.hashers.ScryptPasswordHasher',
]

AUTH_PASSWORD_VALIDATORS = [
    {
        'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator',
        'OPTIONS': {'user_attributes': ('username', 'first_name', 'last_name', 'email', 'full_name')},
    },
    {
        'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator',
        'OPTIONS': {'min_length': 8},
    },
    {
        'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator',
    },
    {
        'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator',
    },
    {
        'NAME': 'accounts.validators.LetterAndDigitValidator',
    },
]


# ---------------------------------------------------------------------------
# Internationalization
# https://docs.djangoproject.com/en/6.0/topics/i18n/
# ---------------------------------------------------------------------------

LANGUAGE_CODE = 'en-us'

TIME_ZONE = 'UTC'

# Zone the PDF report prints its times in, e.g. Asia/Karachi.  Blank uses the
# zone of the machine the server runs on (see reports/report_timezone.py).
ASG_REPORT_TIME_ZONE = os.environ.get('ASG_REPORT_TIME_ZONE', '').strip()
if ASG_REPORT_TIME_ZONE:
    try:
        ZoneInfo(ASG_REPORT_TIME_ZONE)
    except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
        raise ImproperlyConfigured(
            f'ASG_REPORT_TIME_ZONE={ASG_REPORT_TIME_ZONE!r} is not a known '
            f'time zone; use a name like Asia/Karachi.'
        ) from exc

USE_I18N = True

USE_TZ = True


# ---------------------------------------------------------------------------
# Static and media files
# STATIC_ROOT is where `collectstatic` writes; WhiteNoise serves from there.
# MEDIA_ROOT holds user uploads plus every artefact the ML pipeline produces
# (annotated previews, vehicle crops, smoke masks, generated PDF reports).
# ---------------------------------------------------------------------------

STATIC_URL = 'static/'
STATIC_ROOT = BASE_DIR / 'staticfiles'

MEDIA_URL = '/media/'
MEDIA_ROOT = BASE_DIR / 'media'

# Created eagerly so WhiteNoise does not warn on a checkout that has not run
# `collectstatic` yet, and so the first upload does not race on mkdir.  Both
# directories are gitignored.
STATIC_ROOT.mkdir(parents=True, exist_ok=True)
MEDIA_ROOT.mkdir(parents=True, exist_ok=True)

# Default primary key field type
# https://docs.djangoproject.com/en/6.0/ref/settings/#default-auto-field
DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'


# ---------------------------------------------------------------------------
# Upload limits
# Keep the in-memory threshold small (5 MB) so multi-hundred-megabyte videos
# are streamed to a temporary file on disk instead of being buffered in RAM.
# The real per-file ceiling lives only in the SystemSetting row
# (``max_upload_mb``, edited in System Settings) and is enforced by
# common.validators.validate_upload; there is no environment variable for it.
# ---------------------------------------------------------------------------

DATA_UPLOAD_MAX_MEMORY_SIZE = 5 * 1024 * 1024
FILE_UPLOAD_MAX_MEMORY_SIZE = 5 * 1024 * 1024
DATA_UPLOAD_MAX_NUMBER_FIELDS = 2000


# ---------------------------------------------------------------------------
# Django REST Framework
# ---------------------------------------------------------------------------

REST_FRAMEWORK = {
    # SimpleJWT's JWTAuthentication plus one extra check: an access token
    # issued before the owner's last password change is refused with
    # code="token_not_valid" (security review finding ASG-08 — blacklisting
    # refresh tokens on a reset left the already-minted access token alive for
    # up to its full 30-minute lifetime).  Set as the *default* rather than
    # per-view so no endpoint can be added later that quietly skips it.
    'DEFAULT_AUTHENTICATION_CLASSES': (
        'accounts.authentication.PasswordChangeAwareJWTAuthentication',
    ),
    # Locked down by default — public endpoints (health, schema, docs, auth)
    # opt out explicitly with permission_classes = [AllowAny].
    'DEFAULT_PERMISSION_CLASSES': (
        'rest_framework.permissions.IsAuthenticated',
    ),
    'DEFAULT_PAGINATION_CLASS': 'common.pagination.StandardPagination',
    'PAGE_SIZE': 10,
    'DEFAULT_FILTER_BACKENDS': (
        'django_filters.rest_framework.DjangoFilterBackend',
        'rest_framework.filters.OrderingFilter',
        'rest_framework.filters.SearchFilter',
    ),
    'EXCEPTION_HANDLER': 'common.exceptions.api_exception_handler',
    'DEFAULT_SCHEMA_CLASS': 'drf_spectacular.openapi.AutoSchema',
    'DEFAULT_THROTTLE_CLASSES': (
        'rest_framework.throttling.AnonRateThrottle',
        'rest_framework.throttling.UserRateThrottle',
    ),
    # Every rate is overridable from the environment (ASG_THROTTLE_<SCOPE>)
    # so an operator can tune it, or an E2E bench relax it, without a code
    # change.  'login' / 'register' / 'password_reset' are the per-endpoint
    # scopes of the throttles in accounts.views.
    'DEFAULT_THROTTLE_RATES': {
        'anon': _env_throttle_rate('ASG_THROTTLE_ANON', '60/min'),
        'user': _env_throttle_rate('ASG_THROTTLE_USER', '600/min'),
        'login': _env_throttle_rate('ASG_THROTTLE_LOGIN', '10/min'),
        'register': _env_throttle_rate('ASG_THROTTLE_REGISTER', '20/hour'),
        'password_reset': _env_throttle_rate(
            'ASG_THROTTLE_PASSWORD_RESET', '5/hour',
        ),
    },
    # How many reverse proxies in front of Django append to X-Forwarded-For,
    # i.e. how far from the right-hand end of that header the real client
    # address sits.  This is what every per-IP throttle keys on (DRF's
    # BaseThrottle.get_ident) and what the audit log records
    # (accounts.services.get_client_ip).
    #
    #   0  (default) X-Forwarded-For is ignored; the socket peer
    #      (REMOTE_ADDR) is the client.  Right for runserver and for any
    #      deployment where clients reach Django directly.
    #   1  one proxy — the docker-compose stack, whose nginx sets
    #      ``X-Forwarded-For $proxy_add_x_forwarded_for`` (it *appends* the
    #      peer it saw), so the last entry is the client.  Set
    #      ASG_TRUSTED_PROXIES=1 there.
    #   N  add one per additional appending proxy (e.g. an ALB/CloudFront in
    #      front of that nginx).
    #
    # It must never be left as DRF's default of ``None``: in that mode DRF
    # keys the throttle on the *entire raw header*, so a client sending a
    # fresh X-Forwarded-For per request got a fresh bucket every time and
    # was never rate limited at all.  It must also not exceed the real number
    # of proxies, or the address it picks is again one the client wrote.
    'NUM_PROXIES': _env_trusted_proxies('ASG_TRUSTED_PROXIES', 0),
}


# ---------------------------------------------------------------------------
# JSON Web Tokens (djangorestframework-simplejwt)
# Short-lived access tokens with rotating refresh tokens; rotated refreshes are
# blacklisted so a stolen refresh token cannot be replayed after the legitimate
# client has used it.  Claims carry our UUID primary key, not an integer id.
# ---------------------------------------------------------------------------

from datetime import timedelta  # noqa: E402  (kept next to the block it serves)

SIMPLE_JWT = {
    'ACCESS_TOKEN_LIFETIME': timedelta(minutes=30),
    'REFRESH_TOKEN_LIFETIME': timedelta(days=7),
    'ROTATE_REFRESH_TOKENS': True,
    'BLACKLIST_AFTER_ROTATION': True,
    'UPDATE_LAST_LOGIN': True,
    'ALGORITHM': 'HS256',
    'SIGNING_KEY': SECRET_KEY,
    'AUTH_HEADER_TYPES': ('Bearer',),
    'USER_ID_FIELD': 'user_id',
    'USER_ID_CLAIM': 'user_id',
    'TOKEN_TYPE_CLAIM': 'token_type',
    'JTI_CLAIM': 'jti',
}


# ---------------------------------------------------------------------------
# OpenAPI schema (drf-spectacular)
# Served at /api/schema/ with Swagger UI at /api/docs/.
# ---------------------------------------------------------------------------

SPECTACULAR_SETTINGS = {
    'TITLE': 'AutoSmokeGuard API',
    'VERSION': '1.0.0',
    'DESCRIPTION': (
        'REST API for AutoSmokeGuard — upload traffic images or video, run the '
        'YOLO vehicle-detection plus U-Net smoke-segmentation pipeline, review '
        'per-vehicle emission severity, and download a PDF emission report.'
    ),
    # The schema endpoint itself should not appear as an operation in the docs.
    'SERVE_INCLUDE_SCHEMA': False,
    'SCHEMA_PATH_PREFIX': '/api',
    'COMPONENT_SPLIT_REQUEST': True,
    'ENUM_NAME_OVERRIDES': {
        'StatusEnum': 'analysis.models.STATUS_CHOICES',
        'PlateStatusEnum': 'analysis.models.PLATE_STATUS_CHOICES',
        'PlateSourceEnum': 'analysis.models.PLATE_SOURCE_CHOICES',
    },
    # Keeps the deprecated '/health/' alias out of the docs so it does not
    # collide with '/api/health/' on operationId.
    'PREPROCESSING_HOOKS': ['common.schema.exclude_legacy_paths'],
}


# ---------------------------------------------------------------------------
# CORS — the React/Vite front end runs on a different origin in development.
# Override with CORS_ORIGINS (comma separated) in any deployed environment.
# ---------------------------------------------------------------------------

_DEFAULT_CORS_ORIGINS = ','.join([
    'http://localhost:5173',    # vite dev server
    'http://127.0.0.1:5173',
    'http://localhost:4173',    # vite preview
    'http://127.0.0.1:4173',
])

CORS_ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.environ.get('CORS_ORIGINS', _DEFAULT_CORS_ORIGINS).split(',')
    if origin.strip()
]

CORS_ALLOW_CREDENTIALS = True
# Browsers hide non-safelisted response headers from cross-origin JS; the SPA reads the report download filename from this one.
CORS_EXPOSE_HEADERS = ['Content-Disposition']


# ---------------------------------------------------------------------------
# Hardening — only switched on outside DEBUG so local http:// development and
# the test suite are unaffected.
# ---------------------------------------------------------------------------

SECURE_CONTENT_TYPE_NOSNIFF = True
X_FRAME_OPTIONS = 'DENY'

# NOTE: Django 6.0 removed SECURE_BROWSER_XSS_FILTER (the X-XSS-Protection
# header is deprecated by every current browser).  It is declared here for
# documentation/parity with the SDS security checklist; Django ignores it.
SECURE_BROWSER_XSS_FILTER = True

if not DEBUG:
    SESSION_COOKIE_HTTPONLY = True
    CSRF_COOKIE_HTTPONLY = True
    SESSION_COOKIE_SECURE = _env_bool('SESSION_COOKIE_SECURE', 'True')
    CSRF_COOKIE_SECURE = _env_bool('CSRF_COOKIE_SECURE', 'True')
    SECURE_SSL_REDIRECT = _env_bool('SECURE_SSL_REDIRECT', 'True')
    SECURE_HSTS_SECONDS = _env_int('SECURE_HSTS_SECONDS', 31536000)
    SECURE_HSTS_INCLUDE_SUBDOMAINS = True
    SECURE_HSTS_PRELOAD = True
    SECURE_PROXY_SSL_HEADER = ('HTTP_X_FORWARDED_PROTO', 'https')
    STORAGES = {
        'default': {
            'BACKEND': 'django.core.files.storage.FileSystemStorage',
        },
        'staticfiles': {
            'BACKEND': 'whitenoise.storage.CompressedManifestStaticFilesStorage',
        },
    }


# ---------------------------------------------------------------------------
# E-mail — used for the password-reset link.  Backend selection:
#   EMAIL_BACKEND env, if set; else SMTP when EMAIL_HOST is set; else console
#   under DEBUG (messages are printed — fine for development); else the dummy
#   backend.  The console backend is deliberately NOT the production fallback:
#   it would print live reset links (credentials) into the server logs.  An
#   unconfigured production deployment sends nothing and accounts.checks
#   raises warning asg.W001.
# ---------------------------------------------------------------------------

def _default_email_backend(debug, host):
    """Pick the e-mail backend when EMAIL_BACKEND is not given explicitly."""
    if host:
        return 'django.core.mail.backends.smtp.EmailBackend'
    if debug:
        return 'django.core.mail.backends.console.EmailBackend'
    return 'django.core.mail.backends.dummy.EmailBackend'


EMAIL_HOST = os.environ.get('EMAIL_HOST', '')
EMAIL_BACKEND = os.environ.get(
    'EMAIL_BACKEND', _default_email_backend(DEBUG, EMAIL_HOST),
)
EMAIL_PORT = _env_int('EMAIL_PORT', 587)
EMAIL_HOST_USER = os.environ.get('EMAIL_HOST_USER', '')
EMAIL_HOST_PASSWORD = os.environ.get('EMAIL_HOST_PASSWORD', '')
EMAIL_USE_SSL = _env_bool('EMAIL_USE_SSL', 'False')
# TLS and SSL are mutually exclusive in Django; SSL wins when both are asked for.
EMAIL_USE_TLS = _env_bool('EMAIL_USE_TLS', 'True') and not EMAIL_USE_SSL
EMAIL_TIMEOUT = _env_int('EMAIL_TIMEOUT', 10)
DEFAULT_FROM_EMAIL = os.environ.get(
    'DEFAULT_FROM_EMAIL', 'AutoSmokeGuard <no-reply@autosmokeguard.local>',
)

# ---------------------------------------------------------------------------
# AutoSmokeGuard application settings
# One namespaced dict rather than a dozen loose module-level names, so app code
# can do `settings.ASG['YOLO_WEIGHTS']` and tests can override the whole block.
# Values that an administrator can change at runtime (UC-09) live in the
# sysconfig.SystemSetting singleton; the entries here are the boot defaults.
# ---------------------------------------------------------------------------

ASG = {
    'ML_ASSETS_DIR': BASE_DIR / 'ml_assets',
    'SAMPLE_MEDIA_DIR': BASE_DIR / 'sample_media',
    'YOLO_WEIGHTS': BASE_DIR / 'ml_assets' / 'yolo11n.pt',
    'SEGMENTER_WEIGHTS': BASE_DIR / 'ml_assets' / 'smoke_unet.pt',
    # Video smoke detector (DB-Net regions confirmed by the SmokeUNet).  Not
    # committed: downloaded by the launcher / Docker build and sha256-pinned in
    # mlcore/config.py; missing -> the shipped smoke path (ml_assets/dbnet/SOURCE.md).
    # Same location rule as mlcore and tools/fetch_dbnet.py: $ASG_ML_ASSETS if set.
    'DBNET_WEIGHTS': (Path(os.environ.get('ASG_ML_ASSETS') or (BASE_DIR / 'ml_assets'))
                      / 'dbnet' / 'Coarse2fine.pth'),
    'WORKER_THREADS': int(os.environ.get('ASG_WORKER_THREADS', '2')),
    'WORKER_ENABLED': os.environ.get('ASG_WORKER_ENABLED', 'True') == 'True',
    'ALLOWED_IMAGE_FORMATS': ['jpg', 'jpeg', 'png'],
    'ALLOWED_VIDEO_FORMATS': ['mp4', 'avi', 'mov'],
    # Base URL of the React front end, used to build links in e-mails.
    'FRONTEND_URL': os.environ.get('ASG_FRONTEND_URL', 'http://127.0.0.1:5173'),

    # --- Signed, expiring media URLs (security review ASG-04) -------------
    # Every /media/ URL the API emits carries ?exp=<unix>&sig=<hmac> and is
    # refused once exp has passed (see common.media_signing).  exp is
    # (now + TTL) rounded *up* to the next BUCKET boundary, so every response
    # inside one bucket hands out byte-identical URLs and the browser cache
    # keeps working; a link therefore lives between TTL and TTL + BUCKET.
    'MEDIA_URL_TTL_SECONDS': _env_positive_seconds(
        'ASG_MEDIA_URL_TTL_SECONDS', 6 * 60 * 60),
    'MEDIA_URL_BUCKET_SECONDS': _env_positive_seconds(
        'ASG_MEDIA_URL_BUCKET_SECONDS', 60 * 60),
    # When set (the docker-compose stack sets '/protected-media/'), a verified
    # media request is answered with an empty body and
    # ``X-Accel-Redirect: <prefix><path>`` so nginx streams the file from an
    # ``internal`` location (Range requests included).  Blank: Django streams
    # the file itself — runserver, or any deployment without nginx in front.
    'MEDIA_ACCEL_REDIRECT_PREFIX': _env_accel_redirect_prefix(
        'ASG_MEDIA_ACCEL_REDIRECT_PREFIX'),
}


# ---------------------------------------------------------------------------
# Logging
# Everything the project emits goes through the 'asg' logger (and its children,
# e.g. 'asg.request', 'asg.worker').  Two sinks: the console for development
# and a size-rotating file under backend/logs/ for anything long-running.
# ---------------------------------------------------------------------------

LOGS_DIR = BASE_DIR / 'logs'
LOGS_DIR.mkdir(parents=True, exist_ok=True)

LOGGING = {
    'version': 1,
    'disable_existing_loggers': False,
    'filters': {
        'redact_query': {'()': 'common.logging_filters.RedactQueryParams'},
    },
    'formatters': {
        'verbose': {
            'format': '[{asctime}] {levelname:<8} {name}: {message}',
            'style': '{',
        },
        'simple': {
            'format': '{levelname:<8} {name}: {message}',
            'style': '{',
        },
    },
    'handlers': {
        'console': {
            'class': 'logging.StreamHandler',
            'formatter': 'simple',
        },
        'file': {
            'class': 'logging.handlers.RotatingFileHandler',
            'filename': str(LOGS_DIR / 'backend.log'),
            'maxBytes': 5 * 1024 * 1024,   # 5 MB per file
            'backupCount': 5,
            'encoding': 'utf-8',
            'formatter': 'verbose',
        },
    },
    'root': {
        'handlers': ['console'],
        'level': 'WARNING',
    },
    'loggers': {
        'asg': {
            'handlers': ['console', 'file'],
            'level': 'INFO',
            'propagate': False,
        },
        'django.request': {
            'handlers': ['console', 'file'],
            'level': 'WARNING',
            'propagate': False,
        },
        # runserver's request line carries the query string; redact it
        # (a ?plate= term identifies a vehicle's owner).
        'django.server': {
            'handlers': ['console'],
            'level': 'INFO',
            'propagate': False,
            'filters': ['redact_query'],
        },
    },
}

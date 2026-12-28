#!/usr/bin/env python3
"""Local PostgreSQL for the developer launcher: find it, provision it, reset it.

AutoSmokeGuard runs on PostgreSQL in every environment.  This module is how
``python start.py`` gets a developer a working database without any manual
setup.  It has two halves.

**Pure helpers** (standard library only): the development defaults, building,
parsing and redacting ``postgresql://`` URLs, and reading or updating a single
key in ``backend/.env``.  ``tools/dev_runner.py`` imports these directly — it
runs on the system Python, before the virtualenv exists, so nothing here may
import a third-party package at module level.

**Database operations** that need psycopg (``probe``, ``provision``, ``wait``
and ``reset``).  The launcher runs them as a subprocess with the backend
virtualenv's interpreter::

    backend/.venv/bin/python tools/dev_db.py provision  < request.json

The request is one JSON object on stdin — never argv, where any local user
could read a password from the process list — and the answer is one JSON
object on the last line of stdout: ``{"ok": true|false, "kind": ..., ...}``.
The exit status is 0 when ``ok`` is true and 1 otherwise.

Defaults and overrides
----------------------
The development database is ``postgresql://asg:asg-local-dev@127.0.0.1:5432/
autosmokeguard`` — the same URL ``config/settings.py`` falls back to under
``DEBUG=True``.  The Docker fallback publishes its container on
``127.0.0.1:55432`` instead, so it can never collide with a local server.
These environment variables override the defaults (mainly for testing the
launcher itself without touching a real development database):

=========================  =================  =================================
``ASG_DEV_DB_NAME``        autosmokeguard     database the launcher provisions
``ASG_DEV_DB_USER``        asg                role the launcher provisions
``ASG_DEV_PG_HOST``        127.0.0.1          where to look for a local server
``ASG_DEV_PG_PORT``        5432               ... and on which port
``ASG_DEV_DOCKER_PORT``    55432              host port for the dev container
``ASG_DEV_DOCKER_CONTAINER`` asg-dev-postgres name of the dev container
``ASG_DEV_DOCKER_VOLUME``  asg-dev-postgres-data  its named data volume
=========================  =================  =================================
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit, urlunsplit

# ---------------------------------------------------------------------------
# Development defaults.  Keep DEV_DB_PASSWORD and the default URL in step with
# DEV_DATABASE_PASSWORD / DEV_DATABASE_URL in config/settings.py — a test
# (tests/test_dev_database.py) holds the two together.
# ---------------------------------------------------------------------------
DEV_DB_NAME = 'autosmokeguard'
DEV_DB_USER = 'asg'
#: Public on purpose: the role only ever exists on a developer's own
#: loopback-bound server or container, and settings.py refuses this password
#: whenever DEBUG is off.
DEV_DB_PASSWORD = 'asg-local-dev'

LOCAL_HOST = '127.0.0.1'
LOCAL_PORT = 5432

DOCKER_CONTAINER = 'asg-dev-postgres'
DOCKER_VOLUME = 'asg-dev-postgres-data'
DOCKER_IMAGE = 'postgres:16-alpine'
DOCKER_PORT = 55432
#: Label put on the container so it is recognisable in ``docker ps``.
DOCKER_LABEL = 'org.autosmokeguard.role=dev-database'

#: Oldest server Django 6.0 accepts (django.db.backends.postgresql.features
#: .minimum_database_version); the project is developed and deployed on 16.
MIN_SERVER_MAJOR = 14
RECOMMENDED_SERVER_MAJOR = 16

#: Suffix of the marker ``manage.py import_sqlite`` writes next to a SQLite
#: file it has imported, so the launcher never imports the same file twice.
SQLITE_IMPORT_MARKER_SUFFIX = '.imported'

#: Hosts that mean "this machine" for the purposes of the local-server probe.
LOOPBACK_HOSTS = ('127.0.0.1', 'localhost', '::1')

#: Kinds of failure a caller can act on (``result['kind']``).
TRANSIENT_KINDS = ('unreachable', 'timeout', 'starting')


def build_url(user, password, host, port, dbname, query=''):
    """A ``postgresql://`` URL with every component percent-encoded."""
    auth = quote(str(user), safe='')
    if password:
        auth += ':' + quote(str(password), safe='')
    host = str(host)
    host_part = '[%s]' % host if ':' in host else host
    url = 'postgresql://%s@%s:%d/%s' % (
        auth, host_part, int(port), quote(str(dbname), safe=''))
    return url + ('?' + query if query else '')


DEFAULT_DEV_DATABASE_URL = build_url(
    DEV_DB_USER, DEV_DB_PASSWORD, LOCAL_HOST, LOCAL_PORT, DEV_DB_NAME)


def is_postgres_url(url):
    """True for a ``postgres://`` or ``postgresql://`` URL."""
    try:
        return urlsplit(str(url).strip()).scheme in ('postgres', 'postgresql')
    except ValueError:
        return False


def parse_url(url):
    """Split a PostgreSQL URL into libpq keyword arguments.

    Returns ``{'user', 'password', 'host', 'port', 'dbname', 'query'}``.
    Raises ``ValueError`` for anything that is not a PostgreSQL URL.
    """
    parts = urlsplit(str(url).strip())
    if parts.scheme not in ('postgres', 'postgresql'):
        raise ValueError('not a postgres:// or postgresql:// URL')
    return {
        'user': unquote(parts.username or ''),
        'password': unquote(parts.password or ''),
        'host': parts.hostname or 'localhost',
        'port': parts.port or 5432,
        'dbname': unquote(parts.path.lstrip('/')),
        'query': parts.query,
    }


def redact(url):
    """``url`` with any password replaced by ``***`` — safe to print."""
    try:
        parts = urlsplit(str(url))
        has_password = parts.password is not None
    except ValueError:
        return '<unparseable URL>'
    if not has_password:
        return str(url)
    userinfo, _, hostinfo = parts.netloc.rpartition('@')
    user = userinfo.split(':', 1)[0]
    return urlunsplit(parts._replace(netloc='%s:***@%s' % (user, hostinfo)))


def describe_server(url):
    """``"127.0.0.1:5432/autosmokeguard"`` — the human part of a URL."""
    try:
        p = parse_url(url)
    except ValueError:
        return redact(url)
    return '%s:%s/%s' % (p['host'], p['port'], p['dbname'])


def dev_config(environ=None):
    """The development defaults with any ``ASG_DEV_*`` overrides applied."""
    env = os.environ if environ is None else environ

    def text(name, default):
        return (env.get(name) or '').strip() or default

    def port(name, default):
        raw = text(name, str(default))
        if not re.fullmatch(r'\d{1,5}', raw) or not 1 <= int(raw) <= 65535:
            raise ValueError('%s must be a TCP port number (1-65535), got %r'
                             % (name, raw))
        return int(raw)

    return {
        'name': text('ASG_DEV_DB_NAME', DEV_DB_NAME),
        'user': text('ASG_DEV_DB_USER', DEV_DB_USER),
        'password': DEV_DB_PASSWORD,
        'local_host': text('ASG_DEV_PG_HOST', LOCAL_HOST),
        'local_port': port('ASG_DEV_PG_PORT', LOCAL_PORT),
        'docker_container': text('ASG_DEV_DOCKER_CONTAINER', DOCKER_CONTAINER),
        'docker_volume': text('ASG_DEV_DOCKER_VOLUME', DOCKER_VOLUME),
        'docker_image': DOCKER_IMAGE,
        'docker_port': port('ASG_DEV_DOCKER_PORT', DOCKER_PORT),
    }


def sqlite_import_marker(path):
    """Where ``manage.py import_sqlite`` records that ``path`` was imported."""
    path = Path(path)
    return path.with_name(path.name + SQLITE_IMPORT_MARKER_SUFFIX)


# ---------------------------------------------------------------------------
# backend/.env — read one key, update one key, leave everything else alone.
#
# The format is python-dotenv's (config/settings.py loads the file with it):
# ``KEY=value``, optional ``export`` prefix, ``#`` comments, single or double
# quotes.  Only the subset this project writes has to round-trip exactly; for
# reading, the last assignment of a key wins, as it does in python-dotenv.
# ---------------------------------------------------------------------------
_ENV_ASSIGNMENT = re.compile(
    r'^(?P<indent>\s*)(?P<export>export\s+)?(?P<key>[A-Za-z_][A-Za-z0-9_]*)'
    r'\s*=\s*(?P<value>.*?)\s*$')

#: Characters a value may contain and still be written without quotes.
_UNQUOTED_SAFE = re.compile(r'[A-Za-z0-9_.:/@%?&=+~,-]*')

ENV_FILE_HEADER = (
    '# Local settings for this backend checkout. This file is gitignored —\n'
    '# never commit it. config/settings.py loads it on start-up; real\n'
    '# environment variables still win over anything set here.\n'
)


def _unquote_env_value(raw):
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ('"', "'"):
        inner = raw[1:-1]
        if raw[0] == '"':
            inner = (inner.replace('\\\\', '\0').replace('\\"', '"')
                     .replace('\\n', '\n').replace('\0', '\\'))
        return inner
    # Unquoted: an inline comment starts at " #".
    return re.split(r'\s+#', raw, maxsplit=1)[0].strip()


def read_env_keys(path):
    """The keys assigned in the dotenv file at ``path``, in order; none if it cannot be read."""
    try:
        text = Path(path).read_text(encoding='utf-8-sig')
    except (OSError, UnicodeDecodeError):
        return []
    found = (_ENV_ASSIGNMENT.match(line) for line in text.splitlines() if not line.lstrip().startswith('#'))
    return list(dict.fromkeys(match.group('key') for match in found if match))


def read_env_value(path, key):
    """The value of ``key`` in the dotenv file at ``path``, or ``None``.

    ``None`` also covers a missing file and an empty value (``KEY=``), which
    is how .env.example ships DATABASE_URL — both mean "not configured".
    """
    try:
        text = Path(path).read_text(encoding='utf-8-sig')
    except (OSError, UnicodeDecodeError):
        return None
    value = None
    for line in text.splitlines():
        if line.lstrip().startswith('#'):
            continue
        match = _ENV_ASSIGNMENT.match(line)
        if match and match.group('key') == key:
            value = _unquote_env_value(match.group('value'))
    return value or None


def _format_env_value(value):
    if _UNQUOTED_SAFE.fullmatch(value):
        return value
    if "'" not in value:
        return "'%s'" % value
    return '"%s"' % value.replace('\\', '\\\\').replace('"', '\\"')


def set_env_value(path, key, value, header=ENV_FILE_HEADER):
    """Set ``key`` in the dotenv file at ``path``; touch nothing else.

    Every other line — other keys, comments, blank lines, line endings — is
    kept byte for byte.  The first assignment of ``key`` is rewritten in
    place and any later duplicate (which would silently win) is removed; if
    there is none the line is appended.  A missing file is created, readable
    by its owner only.  The write is atomic (temp file + rename).

    Returns ``'created'``, ``'updated'``, ``'added'`` or ``'unchanged'``.
    """
    path = Path(path)
    new_line_body = '%s=%s' % (key, _format_env_value(str(value)))
    try:
        original = path.read_bytes().decode('utf-8')
        exists = True
    except FileNotFoundError:
        original, exists = '', False

    newline = '\r\n' if '\r\n' in original else '\n'
    lines = original.splitlines(keepends=True)
    out, replaced = [], False
    for line in lines:
        body = line.rstrip('\r\n')
        ending = line[len(body):]
        match = None if body.lstrip().startswith('#') else _ENV_ASSIGNMENT.match(body)
        if match and match.group('key') == key:
            if replaced:
                continue                       # a later duplicate: drop it
            replaced = True
            out.append(match.group('indent') + (match.group('export') or '')
                       + new_line_body + (ending or newline))
            continue
        out.append(line)

    if not replaced:
        if out and not out[-1].endswith(('\n', '\r')):
            out[-1] += newline
        if not exists and header:
            out.append(header.replace('\n', newline))
        out.append(new_line_body + newline)

    updated = ''.join(out)
    if exists and updated == original:
        return 'unchanged'

    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(
        prefix='.env.', suffix='.tmp', dir=str(path.parent))
    try:
        with os.fdopen(handle, 'w', encoding='utf-8', newline='') as stream:
            stream.write(updated)
        if exists:
            try:
                shutil.copymode(str(path), temporary)
            except OSError:
                pass
        os.replace(temporary, str(path))
    except BaseException:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise
    if not exists:
        return 'created'
    return 'updated' if replaced else 'added'


# ---------------------------------------------------------------------------
# psycopg operations.  Everything below imports psycopg lazily, so the pure
# helpers above stay importable from the system Python.
# ---------------------------------------------------------------------------
def _first_lines(exc, count=3):
    lines = [line.strip() for line in str(exc).strip().splitlines() if line.strip()]
    return ' | '.join(lines[:count]) or exc.__class__.__name__


def classify(exc):
    """Map a connection error to a kind the launcher can act on."""
    state = getattr(exc, 'sqlstate', None) or ''
    text = str(exc).lower()
    if state == '3D000' or re.search(r'database "[^"]*" does not exist', text):
        return 'no_database'
    if re.search(r'role "[^"]*" does not exist', text):
        return 'no_role'
    if state in ('28P01', '28000') or any(token in text for token in (
            'password authentication failed', 'no password supplied',
            'peer authentication failed', 'ident authentication failed',
            'no pg_hba.conf entry', 'authentication failed')):
        return 'auth'
    if state == '42501' or 'permission denied' in text or 'must be owner' in text:
        return 'permission'
    if 'the database system is starting up' in text or \
            'the database system is shutting down' in text or \
            'in recovery mode' in text:
        return 'starting'
    if 'timeout expired' in text or 'timed out' in text:
        return 'timeout'
    if any(token in text for token in (
            'connection refused', 'could not connect', 'connection failed',
            'no such file or directory', 'server closed the connection',
            'connection reset', 'could not translate host name',
            'network is unreachable', 'host is unreachable')):
        return 'unreachable'
    return 'error'


def _connect(params, dbname, timeout=5):
    import psycopg

    kwargs = {key: value for key, value in params.items()
              if value not in (None, '')}
    kwargs['dbname'] = dbname
    kwargs['connect_timeout'] = int(timeout)
    kwargs.setdefault('application_name', 'asg-dev-launcher')
    return psycopg.connect(autocommit=True, **kwargs)


def _server_version(conn):
    number = int(conn.info.server_version or 0)
    return number // 10000, number % 10000


def _version_text(conn):
    major, minor = _server_version(conn)
    return '%d.%d' % (major, minor)


def _too_old(conn):
    major, _ = _server_version(conn)
    if major and major < MIN_SERVER_MAJOR:
        return ('PostgreSQL %s is too old: Django 6 needs %d or newer '
                '(this project is developed on %d)'
                % (_version_text(conn), MIN_SERVER_MAJOR, RECOMMENDED_SERVER_MAJOR))
    return None


def _role_flags(conn, role=None):
    """``(rolsuper, rolcreaterole, rolcreatedb)`` for ``role`` (default: me)."""
    if role is None:
        row = conn.execute(
            'SELECT rolsuper, rolcreaterole, rolcreatedb FROM pg_roles '
            'WHERE rolname = current_user').fetchone()
    else:
        row = conn.execute(
            'SELECT rolsuper, rolcreaterole, rolcreatedb FROM pg_roles '
            'WHERE rolname = %s', (role,)).fetchone()
    return tuple(bool(flag) for flag in row) if row else None


def _dev_params(request):
    return {
        'host': request['host'], 'port': int(request['port']),
        'user': request['user'], 'password': request['password'],
    }


def op_probe(request):
    """Can the role in ``request['url']`` connect to its database?"""
    try:
        params = parse_url(request['url'])
    except (KeyError, ValueError) as exc:
        return {'ok': False, 'kind': 'bad_url', 'message': str(exc)}
    import psycopg

    dbname = params.pop('dbname')
    params.pop('query')
    try:
        conn = _connect(params, dbname, timeout=request.get('timeout', 5))
    except psycopg.Error as exc:
        return {'ok': False, 'kind': classify(exc), 'message': _first_lines(exc)}
    with conn:
        old = _too_old(conn)
        if old:
            return {'ok': False, 'kind': 'too_old', 'message': old}
        flags = _role_flags(conn) or (False, False, False)
        return {
            'ok': True, 'kind': 'ok',
            'server_version': _version_text(conn),
            'can_create_db': bool(flags[0] or flags[2]),
        }


def _os_user():
    try:
        return getpass.getuser()
    except Exception:                                 # noqa: BLE001
        return None


def admin_candidates(host, port, dev_user, dev_password, environ=None):
    """Ways to reach the server with enough rights to provision, in order.

    1. The development role itself — enough when it already exists with
       CREATEDB and only the database is missing (and it *is* the superuser
       in the Docker container).
    2. On POSIX, the OS account over the server's Unix socket: Homebrew and
       Postgres.app make the installing user a superuser, and Linux packages
       authenticate local socket users by peer.
    3. The OS account, then ``postgres``, over TCP.  No password is passed,
       so libpq falls back to PGPASSWORD / the pgpass file — which is how a
       password-protected ``postgres`` superuser (the Windows installer's
       default) can be used: set PGPASSWORD for one launcher run.
    4. ``PGUSER``, when set.
    """
    env = os.environ if environ is None else environ
    seen, out = set(), []

    def add(label, **params):
        key = tuple(sorted((k, str(v)) for k, v in params.items()))
        if key not in seen:
            seen.add(key)
            out.append((label, params))

    add('the %s role' % dev_user, host=host, port=port, user=dev_user,
        password=dev_password)
    me = _os_user()
    if os.name != 'nt' and host in LOOPBACK_HOSTS:
        for directory in ('/tmp', '/var/run/postgresql', '/run/postgresql'):
            if os.path.exists(os.path.join(directory, '.s.PGSQL.%d' % int(port))):
                if me:
                    add('OS user %s (socket %s)' % (me, directory),
                        host=directory, port=port, user=me)
                add('postgres (socket %s)' % directory,
                    host=directory, port=port, user='postgres')
    if me:
        add('OS user %s' % me, host=host, port=port, user=me)
    add('postgres', host=host, port=port, user='postgres')
    pguser = (env.get('PGUSER') or '').strip()
    if pguser:
        add('PGUSER=%s' % pguser, host=host, port=port, user=pguser)
    return out


def _open_admin(params):
    """Connect to a maintenance database. ``(conn, None)`` or ``(None, kind)``."""
    import psycopg

    kind = 'error'
    for maintenance_db in ('postgres', 'template1'):
        try:
            return _connect(params, maintenance_db, timeout=5), None
        except psycopg.Error as exc:
            kind = classify(exc)
            if kind != 'no_database':
                return None, kind
    return None, kind


def op_provision(request):
    """Make ``user``/``password`` able to connect to ``dbname``.

    Creates the role (LOGIN CREATEDB — the test runner creates test_<db>)
    and/or the database (owned by the role) when they are missing, using the
    first admin connection from :func:`admin_candidates` that works.  An
    existing role's password is never changed.
    """
    import psycopg
    from psycopg import sql

    dev = _dev_params(request)
    dbname = request['dbname']
    report = {'ok': False, 'kind': 'error', 'created_role': False,
              'created_db': False, 'granted_createdb': False,
              'admin': None, 'attempts': []}

    try:
        with _connect(dev, dbname) as conn:
            old = _too_old(conn)
            if old:
                return dict(report, kind='too_old', message=old)
            flags = _role_flags(conn) or (False, False, False)
            return dict(report, ok=True, kind='ok',
                        server_version=_version_text(conn),
                        can_create_db=bool(flags[0] or flags[2]),
                        message='the %s role can already connect' % dev['user'])
    except psycopg.Error as exc:
        kind = classify(exc)
        if kind in TRANSIENT_KINDS:
            return dict(report, kind=kind, message=_first_lines(exc))
        report['attempts'].append('%s -> %s: %s' % (dev['user'], dbname, kind))
        first_error = _first_lines(exc)

    for label, params in admin_candidates(dev['host'], dev['port'],
                                          dev['user'], dev['password']):
        admin, kind = _open_admin(params)
        if admin is None:
            report['attempts'].append('%s: %s' % (label, kind))
            continue
        with admin:
            old = _too_old(admin)
            if old:
                return dict(report, kind='too_old', message=old)
            me_super, me_createrole, me_createdb = _role_flags(admin)
            is_dev_role = params.get('user') == dev['user'] and \
                params.get('host') == dev['host']
            role = _role_flags(admin, dev['user'])
            try:
                if role is None:
                    if not (me_super or me_createrole):
                        report['attempts'].append('%s: may not create roles' % label)
                        continue
                    admin.execute(sql.SQL(
                        'CREATE ROLE {} LOGIN CREATEDB PASSWORD {}').format(
                            sql.Identifier(dev['user']),
                            sql.Literal(dev['password'])))
                    report['created_role'] = True
                elif not (role[0] or role[2]) and me_super:
                    # Django's test runner creates test_<db>: CREATEDB is
                    # what makes `pytest` work against this role.
                    admin.execute(sql.SQL('ALTER ROLE {} CREATEDB').format(
                        sql.Identifier(dev['user'])))
                    report['granted_createdb'] = True

                exists = admin.execute(
                    'SELECT 1 FROM pg_database WHERE datname = %s',
                    (dbname,)).fetchone()
                if exists is None:
                    if me_super:
                        admin.execute(sql.SQL('CREATE DATABASE {} OWNER {}').format(
                            sql.Identifier(dbname), sql.Identifier(dev['user'])))
                    elif is_dev_role and me_createdb:
                        admin.execute(sql.SQL('CREATE DATABASE {}').format(
                            sql.Identifier(dbname)))
                    else:
                        report['attempts'].append(
                            '%s: may not create the %s database' % (label, dbname))
                        continue
                    report['created_db'] = True
            except psycopg.Error as exc:
                report['attempts'].append('%s: %s' % (label, _first_lines(exc, 1)))
                continue
            report['admin'] = label

        try:
            with _connect(dev, dbname) as conn:
                flags = _role_flags(conn) or (False, False, False)
                return dict(report, ok=True, kind='ok',
                            server_version=_version_text(conn),
                            can_create_db=bool(flags[0] or flags[2]),
                            message='provisioned via %s' % label)
        except psycopg.Error as exc:
            kind = classify(exc)
            message = _first_lines(exc)
            if kind == 'auth' and not report['created_role']:
                message = ('the %s role already exists but the development '
                           'password does not work for it (%s)'
                           % (dev['user'], message))
            return dict(report, kind=kind, message=message)

    return dict(report, kind='no_admin', message=(
        'could not log in as %s (%s), and no administrator login could '
        'create it' % (dev['user'], first_error)))


def op_wait(request):
    """Poll ``request['url']`` until it accepts a login or the time runs out.

    Transient failures (refused, timeout, "starting up") are retried; any
    other failure is final and returned at once — credentials do not fix
    themselves by waiting.
    """
    timeout = float(request.get('timeout', 90))
    deadline = time.monotonic() + timeout
    started = time.monotonic()
    result = {'ok': False, 'kind': 'timeout', 'message': 'never polled'}
    while True:
        result = op_probe(dict(request, timeout=3))
        if result['ok'] or result['kind'] not in TRANSIENT_KINDS:
            break
        if time.monotonic() >= deadline:
            result = dict(result, message='still not accepting connections '
                          'after %.0fs (last error: %s)'
                          % (timeout, result.get('message')))
            break
        time.sleep(1.0)
    result['waited'] = round(time.monotonic() - started, 1)
    return result


def op_reset(request):
    """Drop and recreate the database in ``request['url']``.

    Uses the URL's own role, connected to a maintenance database.  Other
    sessions (a dev server left running in another terminal) are
    disconnected: ``DROP DATABASE ... WITH (FORCE)``.  ``kind='permission'``
    tells the caller to fall back to ``manage.py flush``.
    """
    import psycopg
    from psycopg import sql

    try:
        params = parse_url(request['url'])
    except (KeyError, ValueError) as exc:
        return {'ok': False, 'kind': 'bad_url', 'message': str(exc)}
    dbname = params.pop('dbname')
    params.pop('query')
    admin, kind = _open_admin(params)
    if admin is None:
        return {'ok': False, 'kind': kind,
                'message': 'cannot reach a maintenance database as %s'
                % params['user']}
    with admin:
        # Check both rights *before* dropping anything: a role that may drop
        # the database but not create one would otherwise leave none at all.
        me_super, _, me_createdb = _role_flags(admin) or (False, False, False)
        owner = admin.execute(
            'SELECT pg_catalog.pg_get_userbyid(datdba) = current_user '
            'FROM pg_database WHERE datname = %s', (dbname,)).fetchone()
        if not (me_super or me_createdb) or \
                (owner is not None and not (owner[0] or me_super)):
            return {'ok': False, 'kind': 'permission', 'message': (
                'the %s role may not drop and recreate %s (it needs to own '
                'it and have CREATEDB)' % (params['user'], dbname))}
        try:
            admin.execute(sql.SQL('DROP DATABASE IF EXISTS {} WITH (FORCE)').format(
                sql.Identifier(dbname)))
            admin.execute(sql.SQL('CREATE DATABASE {}').format(
                sql.Identifier(dbname)))
        except psycopg.Error as exc:
            return {'ok': False, 'kind': classify(exc), 'message': _first_lines(exc)}
    return {'ok': True, 'kind': 'ok',
            'message': 'dropped and recreated %s' % dbname}


OPERATIONS = {
    'probe': op_probe,
    'provision': op_provision,
    'wait': op_wait,
    'reset': op_reset,
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog='dev_db.py',
        description='Launcher helper: PostgreSQL probe/provision/wait/reset. '
                    'Reads one JSON request on stdin, prints one JSON result.')
    parser.add_argument('operation', choices=sorted(OPERATIONS))
    args = parser.parse_args(argv)

    try:
        # Bytes, decoded as UTF-8 explicitly: a text-mode stdin would use the
        # locale encoding (cp1252 on Windows).
        raw = sys.stdin.buffer.read() if hasattr(sys.stdin, 'buffer') \
            else sys.stdin.read().encode('utf-8')
        request = json.loads(raw.decode('utf-8') or '{}')
    except ValueError as exc:                  # UnicodeDecodeError included
        result = {'ok': False, 'kind': 'bad_request', 'message': str(exc)}
    else:
        try:
            import psycopg  # noqa: F401
        except ImportError as exc:
            result = {'ok': False, 'kind': 'no_driver', 'message': (
                'psycopg is not installed in this interpreter (%s); run the '
                'launcher with --reinstall' % exc)}
        else:
            try:
                result = OPERATIONS[args.operation](request)
            except Exception as exc:                  # noqa: BLE001
                result = {'ok': False, 'kind': 'error',
                          'message': '%s: %s' % (exc.__class__.__name__,
                                                 _first_lines(exc))}
    # The answer is ASCII anyway (json.dumps escapes non-ASCII), but written
    # as UTF-8 bytes so the protocol never depends on the locale.
    payload = (json.dumps(result) + '\n').encode('utf-8')
    if hasattr(sys.stdout, 'buffer'):
        sys.stdout.flush()
        sys.stdout.buffer.write(payload)
        sys.stdout.buffer.flush()
    else:                                                 # pragma: no cover
        sys.stdout.write(payload.decode('utf-8'))
        sys.stdout.flush()
    return 0 if result.get('ok') else 1


if __name__ == '__main__':
    sys.exit(main())

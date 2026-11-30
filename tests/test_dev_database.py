"""
PostgreSQL everywhere: the settings contract, the launcher's database phase,
and the concurrency requirement on the real server.

Three groups, from cheapest to most real:

1. **Pure helpers** in ``tools/dev_db.py`` — URL building/redaction and the
   one-key ``backend/.env`` editor.  The editor is what the launcher uses to
   persist ``DATABASE_URL``, so "never clobber another key" is pinned here
   byte for byte.
2. **The launcher's decision order** (``Launcher._resolve_database``):
   DATABASE_URL, then a local server, then Docker, then a clear failure.  The
   psycopg helper and Docker are replaced by recorders here — the real thing
   needs a server and a Docker engine, and is exercised end to end by the
   ``launcher-smoke-test`` CI job on macOS (local server), Windows (local
   server behind a password) and Linux (Docker).  What these tests pin is the
   *order*, what gets persisted, and what the user is told.
3. **The database itself**: the suite really is on PostgreSQL, and ten users
   writing at once never hit a lock error (the NFR the old SQLite WAL tuning
   existed for).
"""
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from django.conf import settings as django_settings
from django.db import connection, connections

from tools import dev_db, dev_runner

BACKEND_DIR = Path(__file__).resolve().parent.parent


# ===========================================================================
# 1. tools/dev_db.py — pure helpers
# ===========================================================================

class TestUrls:
    def test_settings_and_launcher_agree_on_the_dev_database(self):
        """settings.py's DEBUG fallback is exactly what the launcher provisions."""
        assert django_settings.DEV_DATABASE_URL == dev_db.DEFAULT_DEV_DATABASE_URL
        assert django_settings.DEV_DATABASE_PASSWORD == dev_db.DEV_DB_PASSWORD

    def test_build_url_percent_encodes_every_component(self):
        url = dev_db.build_url('a@b', 'p:w/d?#', 'db.local', 6543, 'my db')
        assert url == 'postgresql://a%40b:p%3Aw%2Fd%3F%23@db.local:6543/my%20db'
        parsed = dev_db.parse_url(url)
        assert (parsed['user'], parsed['password'], parsed['host'],
                parsed['port'], parsed['dbname']) == (
            'a@b', 'p:w/d?#', 'db.local', 6543, 'my db')

    def test_redact_hides_only_the_password(self):
        assert dev_db.redact('postgresql://asg:s3cret@h:5432/db?sslmode=require') == (
            'postgresql://asg:***@h:5432/db?sslmode=require')
        assert dev_db.redact('postgresql://asg@h/db') == 'postgresql://asg@h/db'

    def test_only_postgres_urls_are_accepted(self):
        assert dev_db.is_postgres_url('postgres://u:p@h/d')
        assert dev_db.is_postgres_url('postgresql://u:p@h/d')
        assert not dev_db.is_postgres_url('sqlite:///db.sqlite3')
        with pytest.raises(ValueError):
            dev_db.parse_url('sqlite:///db.sqlite3')

    def test_overrides_are_validated(self):
        cfg = dev_db.dev_config({'ASG_DEV_PG_PORT': '6000',
                                 'ASG_DEV_DB_NAME': 'asg_e2e'})
        assert (cfg['local_port'], cfg['name'], cfg['user']) == (6000, 'asg_e2e', 'asg')
        assert dev_db.dev_config({})['docker_port'] == 55432
        with pytest.raises(ValueError, match='ASG_DEV_DOCKER_PORT'):
            dev_db.dev_config({'ASG_DEV_DOCKER_PORT': '70000'})

    def test_the_import_marker_sits_next_to_the_file(self, tmp_path):
        assert dev_db.sqlite_import_marker(tmp_path / 'db.sqlite3') == (
            tmp_path / 'db.sqlite3.imported')

    @pytest.mark.parametrize('message, kind', [
        ('connection failed: connection to server at "127.0.0.1", port 5999 '
         'failed: Connection refused', 'unreachable'),
        ('FATAL:  password authentication failed for user "asg"', 'auth'),
        ('FATAL:  role "asg" does not exist', 'no_role'),
        ('FATAL:  database "autosmokeguard" does not exist', 'no_database'),
        ('FATAL:  the database system is starting up', 'starting'),
        ('timeout expired', 'timeout'),
    ])
    def test_connection_errors_are_classified(self, message, kind):
        assert dev_db.classify(Exception(message)) == kind


class TestEnvFile:
    """backend/.env: set one key, keep every other byte."""

    def test_a_missing_file_is_created_owner_only(self, tmp_path):
        env = tmp_path / '.env'
        assert dev_db.set_env_value(env, 'DATABASE_URL', 'postgresql://a:b@h:1/d') == 'created'
        text = env.read_text(encoding='utf-8')
        assert text.startswith('# Local settings')
        assert text.endswith('DATABASE_URL=postgresql://a:b@h:1/d\n')
        assert dev_db.read_env_value(env, 'DATABASE_URL') == 'postgresql://a:b@h:1/d'
        if os.name != 'nt':
            assert env.stat().st_mode & 0o077 == 0

    def test_other_keys_comments_and_crlf_survive_byte_for_byte(self, tmp_path):
        env = tmp_path / '.env'
        original = ('# my settings\r\nSECRET_KEY="keep #me"\r\n\r\n'
                    '# DATABASE_URL=postgresql://commented/out\r\n'
                    'DATABASE_URL=\r\nDEBUG=True\r\n')
        env.write_bytes(original.encode('utf-8'))

        assert dev_db.set_env_value(env, 'DATABASE_URL', 'postgresql://x:y@h:5/d') == 'updated'
        assert env.read_bytes().decode('utf-8') == original.replace(
            'DATABASE_URL=\r\n', 'DATABASE_URL=postgresql://x:y@h:5/d\r\n')
        assert dev_db.read_env_value(env, 'SECRET_KEY') == 'keep #me'
        assert dev_db.set_env_value(env, 'DATABASE_URL', 'postgresql://x:y@h:5/d') == 'unchanged'

    def test_a_later_duplicate_is_dropped_and_export_is_kept(self, tmp_path):
        env = tmp_path / '.env'
        env.write_text('export DATABASE_URL=postgresql://old\nA=1\n'
                       'DATABASE_URL=postgresql://older\n', encoding='utf-8')
        dev_db.set_env_value(env, 'DATABASE_URL', 'postgresql://new')
        assert env.read_text(encoding='utf-8') == (
            'export DATABASE_URL=postgresql://new\nA=1\n')

    def test_a_key_is_appended_after_a_last_line_without_newline(self, tmp_path):
        env = tmp_path / '.env'
        env.write_text('A=1', encoding='utf-8')
        assert dev_db.set_env_value(env, 'DATABASE_URL', 'postgresql://n') == 'added'
        assert env.read_text(encoding='utf-8') == 'A=1\nDATABASE_URL=postgresql://n\n'

    def test_blank_and_missing_values_read_as_not_configured(self, tmp_path):
        env = tmp_path / '.env'
        env.write_text('DATABASE_URL=\n', encoding='utf-8')
        assert dev_db.read_env_value(env, 'DATABASE_URL') is None
        assert dev_db.read_env_value(tmp_path / 'absent', 'DATABASE_URL') is None

    def test_env_files_stay_out_of_git_and_the_image(self):
        for ignore_file in ('.gitignore', '.dockerignore'):
            patterns = (BACKEND_DIR / ignore_file).read_text(encoding='utf-8').splitlines()
            assert '.env' in patterns, ignore_file
            assert '*.sqlite3.imported' in patterns, ignore_file


# ===========================================================================
# 2. The launcher's database phase
# ===========================================================================

class Recorder:
    """Stands in for ``tools/dev_db.py`` (psycopg) and the docker CLI."""

    def __init__(self, answers):
        self.answers = answers
        self.calls = []

    def __call__(self, operation, request, timeout=120):
        self.calls.append((operation, request))
        answer = self.answers[operation]
        return answer(request) if callable(answer) else dict(answer)


@pytest.fixture
def no_dev_overrides(monkeypatch):
    """Hide any ASG_DEV_* overrides the developer running the suite has set."""
    for name in list(os.environ):
        if name.startswith('ASG_DEV_'):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture
def launcher(monkeypatch, tmp_path, no_dev_overrides):
    """A Launcher wired to a temp backend/.env, with no real I/O."""
    monkeypatch.delenv('DATABASE_URL', raising=False)
    monkeypatch.setattr(dev_runner, 'ENV_FILE', tmp_path / '.env')
    monkeypatch.setattr(dev_runner, 'LEGACY_SQLITE_FILE', tmp_path / 'db.sqlite3')
    args = dev_runner.build_parser().parse_args(['--backend-only', '--no-color'])
    instance = dev_runner.Launcher(args)
    instance.ran = []
    monkeypatch.setattr(instance, 'run',
                        lambda cmd, **kw: instance.ran.append(list(cmd)) or (0, ''))
    return instance


OK_PROBE = {'ok': True, 'kind': 'ok', 'server_version': '16.13', 'can_create_db': True}


def test_a_configured_database_url_is_checked_and_used_as_is(launcher, monkeypatch):
    url = 'postgresql://me:pw@db.example:5432/mine'
    monkeypatch.setenv('DATABASE_URL', url)
    helper = Recorder({'probe': OK_PROBE})
    monkeypatch.setattr(launcher, 'dev_db_call', helper)
    monkeypatch.setattr(dev_runner, 'tcp_reachable',
                        lambda *a, **k: pytest.fail('local probe must not run'))

    choice = launcher._resolve_database()

    assert choice['url'] == url and choice['persist'] is False
    assert helper.calls == [('probe', {'url': url})]
    assert not (dev_runner.ENV_FILE).exists()


def test_a_database_url_in_backend_env_is_used(launcher, monkeypatch):
    url = 'postgresql://asg:asg-local-dev@127.0.0.1:55432/autosmokeguard'
    dev_db.set_env_value(dev_runner.ENV_FILE, 'DATABASE_URL', url)
    monkeypatch.setattr(launcher, 'dev_db_call', Recorder({'probe': OK_PROBE}))

    assert launcher._resolve_database()['url'] == url


def test_a_sqlite_database_url_stops_the_launcher_with_the_way_out(launcher, monkeypatch):
    monkeypatch.setenv('DATABASE_URL', 'sqlite:///db.sqlite3')
    with pytest.raises(dev_runner.LauncherError) as exc:
        launcher._resolve_database()
    assert 'not a PostgreSQL URL' in exc.value.message
    assert 'import_sqlite' in exc.value.hint


def test_an_unreachable_configured_database_fails_with_an_actionable_hint(
        launcher, monkeypatch):
    monkeypatch.setenv('DATABASE_URL', 'postgresql://me:topsecret@db.example:5432/mine')
    monkeypatch.setattr(launcher, 'dev_db_call', Recorder({'probe': {
        'ok': False, 'kind': 'unreachable', 'message': 'Connection refused'}}))
    monkeypatch.setattr(launcher, '_our_container_for', lambda url: None)

    with pytest.raises(dev_runner.LauncherError) as exc:
        launcher._resolve_database()
    assert 'Start the PostgreSQL server' in exc.value.hint
    assert 'topsecret' not in exc.value.render()


def test_with_no_url_a_local_server_is_provisioned_and_persisted(launcher, monkeypatch):
    dev_runner.ENV_FILE.write_text('SECRET_KEY=mine\n', encoding='utf-8')
    monkeypatch.setattr(dev_runner, 'tcp_reachable', lambda host, port, **k: port == 5432)
    helper = Recorder({'provision': dict(OK_PROBE, created_role=True, created_db=True,
                                         admin='OS user me')})
    monkeypatch.setattr(launcher, 'dev_db_call', helper)
    monkeypatch.setattr(launcher, '_docker',
                        lambda: pytest.fail('docker must not be tried first'))

    choice = launcher._resolve_database()
    launcher._persist_database_url(choice['url'])

    assert choice['url'] == dev_db.DEFAULT_DEV_DATABASE_URL
    assert helper.calls == [('provision', {
        'host': '127.0.0.1', 'port': 5432, 'user': 'asg',
        'password': 'asg-local-dev', 'dbname': 'autosmokeguard'})]
    assert dev_runner.ENV_FILE.read_text(encoding='utf-8') == (
        'SECRET_KEY=mine\nDATABASE_URL=%s\n' % dev_db.DEFAULT_DEV_DATABASE_URL)


def test_when_the_local_server_is_unusable_docker_is_next(launcher, monkeypatch):
    monkeypatch.setattr(dev_runner, 'tcp_reachable', lambda *a, **k: True)
    helper = Recorder({
        'provision': {'ok': False, 'kind': 'no_admin', 'message': 'no admin login',
                      'attempts': ['postgres: auth']},
        'wait': OK_PROBE,
    })
    monkeypatch.setattr(launcher, 'dev_db_call', helper)
    monkeypatch.setattr(launcher, '_docker', lambda: ('docker', None))
    states = iter([None])
    monkeypatch.setattr(launcher, '_docker_state', lambda docker, name: next(states))
    monkeypatch.setattr(launcher, '_docker_host_port', lambda docker, name: 55432)
    monkeypatch.setattr(dev_runner, 'port_is_free', lambda port, host='127.0.0.1': True)

    choice = launcher._resolve_database()

    docker_run = launcher.ran[0]
    assert docker_run[:4] == ['docker', 'run', '--detach', '--name']
    assert 'asg-dev-postgres' in docker_run
    assert '127.0.0.1:55432:5432' in docker_run
    assert 'asg-dev-postgres-data:/var/lib/postgresql/data' in docker_run
    assert docker_run[-1] == 'postgres:16-alpine'
    assert choice['url'] == dev_db.build_url(
        'asg', 'asg-local-dev', '127.0.0.1', 55432, 'autosmokeguard')
    assert choice['persist'] is True
    assert [op for op, _ in helper.calls] == ['provision', 'wait']


def test_an_existing_stopped_container_is_started_not_recreated(launcher, monkeypatch):
    monkeypatch.setattr(dev_runner, 'tcp_reachable', lambda *a, **k: False)
    monkeypatch.setattr(launcher, 'dev_db_call', Recorder({'wait': OK_PROBE}))
    monkeypatch.setattr(launcher, '_docker', lambda: ('docker', None))
    monkeypatch.setattr(launcher, '_docker_state', lambda docker, name: 'exited')
    monkeypatch.setattr(launcher, '_docker_host_port', lambda docker, name: 55433)

    choice = launcher._resolve_database()

    assert launcher.ran == [['docker', 'start', 'asg-dev-postgres']]
    assert ':55433/' in choice['url']


def test_with_nothing_available_the_failure_says_exactly_what_to_do(launcher, monkeypatch):
    monkeypatch.setattr(dev_runner, 'tcp_reachable', lambda *a, **k: False)
    monkeypatch.setattr(launcher, '_docker',
                        lambda: (None, 'Docker is not installed (or not on PATH)'))

    with pytest.raises(dev_runner.LauncherError) as exc:
        launcher._resolve_database()

    error = exc.value
    assert error.message == 'no PostgreSQL database is available'
    assert 'nothing is listening on 127.0.0.1:5432' in error.detail
    assert 'Docker is not installed' in error.detail
    assert 'PostgreSQL 16' in error.hint and 'Docker Desktop' in error.hint
    assert ('DATABASE_URL=postgresql://<user>:<password>@127.0.0.1:5432/'
            'autosmokeguard') in error.hint
    assert not dev_runner.ENV_FILE.exists()


def test_reset_drops_and_recreates_and_never_touches_sqlite(launcher, monkeypatch):
    legacy = dev_runner.LEGACY_SQLITE_FILE
    legacy.write_bytes(b'SQLite format 3\x00 old data')
    launcher.args.yes = True
    helper = Recorder({'reset': {'ok': True, 'kind': 'ok', 'message': 'done'}})
    monkeypatch.setattr(launcher, 'dev_db_call', helper)

    assert launcher._reset_database(dev_db.DEFAULT_DEV_DATABASE_URL) is False
    assert helper.calls == [('reset', {'url': dev_db.DEFAULT_DEV_DATABASE_URL})]
    assert legacy.read_bytes() == b'SQLite format 3\x00 old data'


def test_reset_falls_back_to_flush_when_the_role_may_not_drop(launcher, monkeypatch):
    launcher.args.yes = True
    monkeypatch.setattr(launcher, 'dev_db_call', Recorder({'reset': {
        'ok': False, 'kind': 'permission', 'message': 'may not drop'}}))
    assert launcher._reset_database(dev_db.DEFAULT_DEV_DATABASE_URL) is True


def test_reset_asks_first_without_yes(launcher, monkeypatch):
    monkeypatch.setattr(sys, 'stdin', None)
    with pytest.raises(dev_runner.LauncherError, match='needs confirmation'):
        launcher._reset_database(dev_db.DEFAULT_DEV_DATABASE_URL)


def test_the_sqlite_import_runs_once(launcher):
    legacy = dev_runner.LEGACY_SQLITE_FILE
    launcher._import_sqlite_once({})
    assert launcher.ran == []                      # no file: nothing to do

    legacy.write_bytes(b'SQLite format 3\x00')
    launcher._import_sqlite_once({})
    assert launcher.ran[-1][-3:] == ['import_sqlite', str(legacy), '--auto']

    dev_db.sqlite_import_marker(legacy).write_text('{}', encoding='utf-8')
    launcher.ran.clear()
    launcher._import_sqlite_once({})
    assert launcher.ran == []                      # marker: never again


def test_children_inherit_the_chosen_database(launcher, monkeypatch):
    monkeypatch.setenv('DATABASE_URL', 'postgresql://from-the-shell/x')
    launcher.database_url = 'postgresql://chosen:pw@127.0.0.1:55432/autosmokeguard'
    assert launcher.base_env()['DATABASE_URL'] == launcher.database_url


def test_help_and_dry_run_describe_postgres_not_sqlite(capsys, no_dev_overrides):
    help_text = dev_runner.build_parser().format_help()
    assert 'PostgreSQL' in help_text and 'sqlite' not in help_text.lower()

    args = dev_runner.build_parser().parse_args(['--simulate-os', 'windows', '--no-color'])
    assert dev_runner.Launcher(args).simulate() == 0
    out = capsys.readouterr().out
    assert 'database (PostgreSQL)' in out
    assert 'asg-dev-postgres' in out and '127.0.0.1:55432' in out
    assert 'import_sqlite' in out


# ===========================================================================
# 3. The database itself
# ===========================================================================

@pytest.mark.django_db
def test_the_suite_runs_on_postgresql():
    """Guards against anyone quietly reintroducing a SQLite path."""
    assert connection.vendor == 'postgresql'
    assert django_settings.DATABASES['default']['ENGINE'] == (
        'django.db.backends.postgresql')
    major = connection.pg_version // 10000
    assert major >= dev_db.MIN_SERVER_MAJOR


@pytest.mark.django_db(transaction=True)
def test_ten_concurrent_users_write_without_a_single_lock_error(
        user_factory, monkeypatch):
    """
    NFR: ten simultaneous users.  Ten threads, ten connections, one instant.

    Each thread is one user doing what an active session does to the
    database, through the same lock-retry wrapper the worker uses: register
    an upload, admit an analysis for it under ``SELECT ... FOR UPDATE`` (the
    admission lock), then twelve rounds of progress writes and detection
    inserts into the shared tables, interleaved with reads of the shared
    settings row and of the user's history.  This is the workload the old
    SQLite configuration needed WAL, a 20 s busy timeout and ``BEGIN
    IMMEDIATE`` to survive (45 lock collisions without them, measured as
    10 jobs x 4 threads x 12 rounds).

    On PostgreSQL it must need *nothing*: every write lands, and
    ``retry_on_lock`` never even sees a database error to consider retrying
    (it consults ``is_lock_error`` for every ``OperationalError`` it
    catches, so counting those calls counts the collisions).
    """
    from django.db import transaction

    from analysis import services
    from analysis.models import AnalysisResult, DetectedVehicle
    from analysis.services import retry_on_lock
    from system_config.models import SystemSetting
    from uploads.models import UploadedMedia

    collisions = []
    real_is_lock_error = services.is_lock_error

    def counting_is_lock_error(exc):
        collisions.append(repr(exc))
        return real_is_lock_error(exc)

    monkeypatch.setattr(services, 'is_lock_error', counting_is_lock_error)

    users = [user_factory() for _ in range(10)]
    SystemSetting.get_solo()
    rounds = 12
    barrier = threading.Barrier(len(users))
    failures = []

    def session(user):
        try:
            barrier.wait(timeout=30)
            media = retry_on_lock(lambda: UploadedMedia.objects.create(
                user=user, filename=f'{user.pk}.jpg', format='jpg',
                media_type='image', size_bytes=1,
                file=f'uploads/{user.pk}/x.jpg'), 'upload')

            def admit():
                with transaction.atomic():
                    UploadedMedia.objects.select_for_update().filter(pk=media.pk).first()
                    return AnalysisResult.objects.create(
                        media=media, user=user, status='running',
                        settings_snapshot={})
            analysis = retry_on_lock(admit, 'admission')

            for step in range(1, rounds + 1):
                retry_on_lock(lambda: AnalysisResult.objects.filter(
                    pk=analysis.pk).update(progress=step * 8), 'progress')
                retry_on_lock(lambda: DetectedVehicle.objects.create(
                    analysis=analysis, vehicle_type='car', confidence=0.9,
                    bounding_box={'x': step, 'y': 0, 'w': 8, 'h': 8},
                    frame_number=step), 'vehicle')
                retry_on_lock(SystemSetting.get_solo, 'settings')
                assert AnalysisResult.objects.filter(user=user).count() == 1

            retry_on_lock(lambda: AnalysisResult.objects.filter(
                pk=analysis.pk).update(status='done', progress=100), 'finish')
        except Exception as exc:                       # noqa: BLE001
            failures.append(repr(exc))
        finally:
            for conn in connections.all():
                conn.close()

    threads = [threading.Thread(target=session, args=(user,)) for user in users]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)

    assert not any(thread.is_alive() for thread in threads), 'a session hung'
    assert failures == []
    assert collisions == []
    assert AnalysisResult.objects.filter(status='done', progress=100).count() == 10
    assert DetectedVehicle.objects.count() == 10 * rounds


def test_an_unreachable_server_stops_pytest_once_with_the_fix():
    """The suite fails fast with the URL it tried, not 900 tracebacks."""
    env = dict(os.environ, PYTHONIOENCODING='utf-8',
               DATABASE_URL='postgresql://asg:topsecret@127.0.0.1:9/nowhere')
    env.pop('PYTEST_ADDOPTS', None)
    result = subprocess.run(
        [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider',
         'tests/test_dev_database.py::test_the_suite_runs_on_postgresql'],
        cwd=str(BACKEND_DIR), env=env, capture_output=True,
        encoding='utf-8', errors='replace', timeout=180)

    output = result.stdout + result.stderr
    assert result.returncode != 0, output
    assert 'PostgreSQL is not reachable' in output, output
    assert 'postgresql://asg:***@127.0.0.1:9/nowhere' in output
    assert 'topsecret' not in output


#: Child interpreter settings that force a non-UTF-8 default text encoding:
#: no UTF-8 mode (on Windows that leaves the ANSI code page, cp1252) and no
#: C.UTF-8 locale coercion on POSIX (so LC_ALL=C means ASCII).
NON_UTF8_ENV = {'PYTHONUTF8': '0', 'PYTHONCOERCECLOCALE': '0',
                'LC_ALL': 'C', 'LANG': 'C'}


def test_child_output_is_decoded_as_utf8_whatever_the_locale(tmp_path):
    """
    The launcher decodes what its children print as UTF-8, not the locale.

    Children are told to write UTF-8 (``PYTHONIOENCODING`` in ``base_env``),
    but ``run_cmd`` used to decode their pipes in the locale encoding, so on
    Windows every "—" in pytest's or a management command's output reached
    the console and the logs as "â€”".  Here the real ``run_cmd`` runs in an
    interpreter forced off UTF-8 and captures a child printing
    "Straße — 煙" in UTF-8.
    """
    script = tmp_path / 'capture.py'
    script.write_text(
        'import os, sys\n'
        'sys.path.insert(0, sys.argv[1])\n'
        'from tools.dev_runner import run_cmd\n'
        'child = [sys.executable, "-c", '
        '"print(chr(0x53)+\'tra\'+chr(0xdf)+\'e \'+chr(0x2014)+\' \'+chr(0x7159))"]\n'
        'env = dict(os.environ, PYTHONIOENCODING="utf-8")\n'
        'code, out = run_cmd(child, env=env)\n'
        'sys.stdout.write(ascii(out.strip()))\n', encoding='utf-8')
    env = dict(os.environ, **NON_UTF8_ENV)
    probe = subprocess.run(
        [sys.executable, '-c',
         'import locale; print(locale.getpreferredencoding(False))'],
        env=env, capture_output=True, encoding='utf-8', check=True)
    if probe.stdout.strip().lower().replace('-', '') in ('utf8',):
        pytest.skip('cannot force a non-UTF-8 default encoding on this platform')

    result = subprocess.run(
        [sys.executable, str(script), str(BACKEND_DIR)], env=env,
        capture_output=True, encoding='utf-8', errors='replace', timeout=60)

    assert result.returncode == 0, result.stderr
    assert result.stdout == ascii('Stra\u00dfe \u2014 \u7159'), (
        f'default encoding {probe.stdout.strip()}: {result.stdout}')


# ---------------------------------------------------------------------------
# Setup steps must never start the analysis worker's boot thread
# ---------------------------------------------------------------------------

def test_setup_env_turns_the_worker_bootstrap_off(launcher, monkeypatch):
    monkeypatch.delenv('ASG_WORKER_BOOTSTRAP', raising=False)
    assert launcher.setup_env()['ASG_WORKER_BOOTSTRAP'] == 'False'
    assert 'ASG_WORKER_BOOTSTRAP' not in launcher.base_env()


def test_setup_children_run_with_the_bootstrap_off(launcher, monkeypatch, tmp_path):
    """migrate, import_sqlite, seed and samples never start the boot thread."""
    monkeypatch.delenv('ASG_WORKER_BOOTSTRAP', raising=False)
    seen = []
    monkeypatch.setattr(launcher, 'run', lambda cmd, **kw: seen.append(
        (list(cmd), kw.get('env') or {})) or (0, ''))
    monkeypatch.setattr(launcher, '_resolve_database', lambda: {
        'url': dev_db.DEFAULT_DEV_DATABASE_URL, 'description': 'x',
        'summary': 'x', 'persist': False})
    dev_runner.LEGACY_SQLITE_FILE.write_bytes(b'SQLite format 3\x00')
    seed = tmp_path / 'seed.py'
    seed.write_text('', encoding='utf-8')
    monkeypatch.setattr(dev_runner, 'SEED_SCRIPT', seed)
    launcher.args.reset_db = False

    class Step:
        def skip(self, *a): pass
        def done(self, *a): pass

    launcher.phase_database(Step())

    monkeypatch.setattr(dev_runner, 'SAMPLE_MEDIA_DIR', tmp_path / 'samples')
    make = tmp_path / 'make.py'
    make.write_text('', encoding='utf-8')
    monkeypatch.setattr(dev_runner, 'SAMPLES_SCRIPT', make)
    launcher.phase_sample_media(Step())

    whats = [c[-1] if 'manage.py' not in ' '.join(c) else c[2] for c, _ in seen]
    assert len(seen) == 4, whats          # migrate, import_sqlite, seed, samples
    for cmd, env in seen:
        assert env.get('ASG_WORKER_BOOTSTRAP') == 'False', cmd


def test_the_serving_child_keeps_the_bootstrap(launcher, monkeypatch):
    monkeypatch.delenv('ASG_WORKER_BOOTSTRAP', raising=False)
    started = []

    class FakeProc:
        label = 'api'
        pid = 1
        def __init__(self, name, color, cmd, cwd, env, *a, **k):
            self.cmd = cmd
            started.append((cmd, env))
        def start(self): pass
        def is_running(self): return True

    monkeypatch.setattr(dev_runner, 'ManagedProcess', FakeProc)
    monkeypatch.setattr(launcher, '_resolve_ports', lambda: None)
    monkeypatch.setattr(launcher, '_install_signal_handlers', lambda: None)
    monkeypatch.setattr(dev_runner.time, 'sleep', lambda s: None)
    monkeypatch.setattr(launcher, 'api_port', 8000, raising=False)
    monkeypatch.setattr(dev_runner, 'LOG_DIR', dev_runner.ENV_FILE.parent)

    class Step:
        def done(self, *a): pass

    launcher.phase_start_servers(Step())
    assert len(started) == 1
    cmd, env = started[0]
    assert 'runserver' in cmd
    assert env.get('ASG_WORKER_BOOTSTRAP') != 'False'


def test_seed_script_defaults_the_bootstrap_off_before_django_setup(tmp_path):
    """Run seed.py's header with django.setup() replaced by a probe."""
    probe = (
        'import os, sys, types, runpy\n'
        'import django\n'
        'def fake_setup(*a, **k):\n'
        '    print("AT_SETUP=" + os.environ.get("ASG_WORKER_BOOTSTRAP", "<unset>"))\n'
        '    raise SystemExit(0)\n'
        'django.setup = fake_setup\n'
        'runpy.run_path(%r, run_name="__main__")\n' % str(dev_runner.SEED_SCRIPT)
    )
    clean = {k: v for k, v in os.environ.items() if k != 'ASG_WORKER_BOOTSTRAP'}
    result = subprocess.run([sys.executable, '-c', probe], capture_output=True,
                            text=True, cwd=str(dev_runner.BACKEND_DIR), env=clean)
    assert 'AT_SETUP=False' in result.stdout, result.stdout + result.stderr

    explicit = subprocess.run(
        [sys.executable, '-c', probe], capture_output=True, text=True,
        cwd=str(dev_runner.BACKEND_DIR),
        env={**os.environ, 'ASG_WORKER_BOOTSTRAP': 'True'})
    assert 'AT_SETUP=True' in explicit.stdout     # an explicit value still wins


def test_import_sqlite_help_does_not_boot_the_worker_or_import_torch():
    code = (
        'import sys, runpy\n'
        'sys.argv = ["manage.py", "import_sqlite", "--help"]\n'
        'try:\n'
        '    runpy.run_path("manage.py", run_name="__main__")\n'
        'except SystemExit:\n'
        '    pass\n'
        'from analysis import worker\n'
        'print("TORCH=%s" % ("torch" in sys.modules))\n'
        'print("BOOT=%s" % worker.is_serving_context(["manage.py", "import_sqlite"], {}))\n'
    )
    env = {k: v for k, v in os.environ.items() if k != 'ASG_WORKER_BOOTSTRAP'}
    result = subprocess.run([sys.executable, '-c', code], capture_output=True,
                            text=True, cwd=str(dev_runner.BACKEND_DIR), env=env,
                            timeout=120)
    assert 'TORCH=False' in result.stdout, result.stdout + result.stderr
    assert 'BOOT=False' in result.stdout

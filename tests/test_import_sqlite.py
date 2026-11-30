"""
``manage.py import_sqlite`` — the one-time copy of a pre-PostgreSQL database.

The source is a *real* SQLite database built the way the old default built
it: Django migrations run against a SQLite connection, rows written through
the ORM, and the file left in WAL mode (the old settings' journal mode).  The
target is the PostgreSQL test database, so every test here runs the command
exactly as the launcher does: migrated, empty target; read-only source.

What is pinned:

* every row arrives, keys and all, and the sequences move past them;
* the SQLite file is byte-for-byte unchanged and gains no sidecar files;
* a load PostgreSQL rejects (a value SQLite let through) is rolled back
  completely, with the reason — never half an import;
* it happens once: the marker, and the "target already has users" rule;
* it does not depend on the machine's default text encoding.
"""
import codecs
import hashlib
import os
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from django.core.management import CommandError, call_command
from django.db import connection, connections

from analysis.models import AnalysisResult, DetectedVehicle
from common.management.commands import import_sqlite
from system_config.models import SystemSetting
from tools.dev_db import build_url, sqlite_import_marker
from uploads.models import UploadedMedia

BACKEND_DIR = Path(__file__).resolve().parent.parent

ALIAS = import_sqlite.SOURCE_ALIAS
PASSWORD = 'Legacy@12345'


@pytest.fixture(scope='module')
def legacy_template(tmp_path_factory, django_db_setup, django_db_blocker):
    """A migrated, populated, WAL-mode SQLite database (built once).

    Depends on ``django_db_setup`` so the PostgreSQL test database exists
    first: building the source runs every migration, and a data migration
    that wrote to 'default' instead of the database being migrated would
    otherwise go unnoticed (see test_an_older_file_is_migrated_before_it_is_copied).
    """
    path = tmp_path_factory.mktemp('legacy') / 'template.sqlite3'
    with django_db_blocker.unblock():
        import_sqlite._register_source(path)
        try:
            call_command('migrate', database=ALIAS, interactive=False, verbosity=0)
            users = get_user_model().objects.db_manager(ALIAS)
            alice = users.create_user(email='alice@example.com', password=PASSWORD,
                                      full_name='Alice Ahmed')
            users.create_superuser(email='root@example.com', password=PASSWORD)
            media = UploadedMedia.objects.using(ALIAS).create(
                user=alice, filename='Straße-clip.mp4', format='mp4',
                media_type='video', size_bytes=1234, duration_seconds=2.0,
                file=f'uploads/{alice.pk}/clip.mp4')
            analysis = AnalysisResult.objects.using(ALIAS).create(
                media=media, user=alice, status='done', progress=100,
                total_vehicles=2, settings_snapshot={'confidence_threshold': 0.4,
                                                     '_runtime': {'device': 'cpu'}})
            for frame in (1, 2):
                DetectedVehicle.objects.using(ALIAS).create(
                    analysis=analysis, vehicle_type='truck', confidence=0.8,
                    bounding_box={'x': frame, 'y': 2, 'w': 3, 'h': 4},
                    frame_number=frame)
            SystemSetting.objects.using(ALIAS).create(max_upload_mb=77)

            from rest_framework_simplejwt.token_blacklist.models import (
                OutstandingToken,
            )
            OutstandingToken.objects.using(ALIAS).create(
                user=alice, jti='legacy-jti-1', token='x', expires_at=analysis.created_at)

            with connections[ALIAS].cursor() as cursor:
                cursor.execute('PRAGMA journal_mode=WAL')
        finally:
            import_sqlite._unregister_source()
    return path


@pytest.fixture
def legacy(legacy_template, tmp_path):
    """A private copy of the template, so markers never leak between tests."""
    path = tmp_path / 'db.sqlite3'
    shutil.copyfile(legacy_template, path)
    return path


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(path, *flags):
    from io import StringIO

    out = StringIO()
    call_command('import_sqlite', str(path), *flags, stdout=out, stderr=out)
    return out.getvalue()


@pytest.mark.django_db
def test_every_row_is_imported_and_the_source_is_untouched(legacy):
    before = sha256(legacy)
    siblings = set(legacy.parent.iterdir())

    output = run(legacy)

    User = get_user_model()
    alice = User.objects.get(email='alice@example.com')
    assert alice.check_password(PASSWORD)            # hash carried over intact
    assert User.objects.get(email='root@example.com').is_superuser
    media = UploadedMedia.objects.get()
    assert (media.user_id, media.filename, media.file.name) == (
        alice.pk, 'Straße-clip.mp4', f'uploads/{alice.pk}/clip.mp4')
    analysis = AnalysisResult.objects.get()
    assert analysis.settings_snapshot == {'confidence_threshold': 0.4,
                                          '_runtime': {'device': 'cpu'}}
    assert sorted(analysis.vehicles.values_list('frame_number', flat=True)) == [1, 2]
    assert SystemSetting.get_solo().max_upload_mb == 77

    # Sequences were reset past the imported ids: a new token does not
    # collide with the imported one.
    from rest_framework_simplejwt.token_blacklist.models import OutstandingToken
    imported = OutstandingToken.objects.get(jti='legacy-jti-1')
    fresh = OutstandingToken.objects.create(user=alice, jti='fresh', token='y',
                                            expires_at=imported.expires_at)
    assert fresh.pk > imported.pk

    # Read-only in the strictest sense: same bytes, no -wal/-shm, only the
    # marker added next to it.
    assert sha256(legacy) == before
    marker = sqlite_import_marker(legacy)
    assert set(legacy.parent.iterdir()) == siblings | {marker}
    assert '"accounts.user": 2' in marker.read_text(encoding='utf-8')
    assert 'accounts.user' in output and 'Imported' in output


@pytest.mark.django_db
def test_a_load_postgresql_rejects_is_rolled_back_completely(legacy):
    """SQLite never enforced VARCHAR lengths; PostgreSQL does."""
    db = sqlite3.connect(str(legacy))
    db.execute("UPDATE uploads_media SET filename = ?", ('x' * 300 + '.mp4',))
    db.commit()
    db.close()
    before = sha256(legacy)

    with pytest.raises(CommandError, match='rolled back') as exc:
        run(legacy)

    assert 'value too long' in str(exc.value)
    assert get_user_model().objects.count() == 0     # nothing half-imported
    assert AnalysisResult.objects.count() == 0
    assert not sqlite_import_marker(legacy).exists()
    assert sha256(legacy) == before


@pytest.mark.django_db
def test_it_happens_once(legacy):
    run(legacy)
    with pytest.raises(CommandError, match='already imported'):
        run(legacy)
    assert 'already imported' in run(legacy, '--auto')     # quiet skip

    # --force ignores the marker, never the "target already has users" rule.
    with pytest.raises(CommandError, match='already holds user accounts'):
        run(legacy, '--force')


@pytest.mark.django_db
def test_auto_mode_leaves_a_database_with_users_alone(legacy, user_factory):
    user_factory(email='someone@example.com')
    assert 'already holds user accounts' in run(legacy, '--auto')
    assert not get_user_model().objects.filter(email='alice@example.com').exists()
    assert not sqlite_import_marker(legacy).exists()


@pytest.mark.django_db
def test_auto_mode_with_no_file_is_a_no_op(tmp_path):
    assert 'nothing to import' in run(tmp_path / 'db.sqlite3', '--auto')
    with pytest.raises(CommandError, match='does not exist'):
        run(tmp_path / 'db.sqlite3')


@pytest.mark.django_db
def test_files_that_are_not_ours_are_refused(legacy, tmp_path):
    not_sqlite = tmp_path / 'notes.sqlite3'
    not_sqlite.write_text('hello', encoding='utf-8')
    with pytest.raises(CommandError, match='not a SQLite 3 database'):
        run(not_sqlite)

    db = sqlite3.connect(str(legacy))
    db.execute("INSERT INTO django_migrations (app, name, applied) "
               "VALUES ('accounts', '9999_from_the_future', '2030-01-01')")
    db.commit()
    db.close()
    with pytest.raises(CommandError, match='newer version'):
        run(legacy)
    assert get_user_model().objects.count() == 0


@pytest.mark.django_db
def test_an_older_file_is_migrated_before_it_is_copied(tmp_path):
    """
    A file from an older checkout is brought up to the current schema first
    — on the *snapshot*, by the data migrations themselves.

    Built at ``analysis 0002``, before ``0003_overall_severity_none`` turned
    a finished run's ``''`` severity into ``'none'``.  That data migration
    must run against the SQLite snapshot being migrated: when it wrote to
    'default' instead (it used the default manager), the UPDATE went to
    PostgreSQL, the snapshot kept ``''``, and the stale value was imported.
    """
    from django.db.migrations.executor import MigrationExecutor

    path = tmp_path / 'old.sqlite3'
    old_state = ('analysis', '0002_analysisresult_report_status')
    import_sqlite._register_source(path)
    try:
        call_command('migrate', *old_state, database=ALIAS, interactive=False,
                     verbosity=0)
        old = MigrationExecutor(connections[ALIAS]).loader.project_state(
            [old_state]).apps
        user = old.get_model('accounts', 'User').objects.using(ALIAS).create(
            email='old@example.com', password='!unusable', full_name='Old')
        media = old.get_model('uploads', 'UploadedMedia').objects.using(ALIAS).create(
            user=user, filename='a.jpg', format='jpg', media_type='image',
            size_bytes=1, file='uploads/a.jpg')
        old.get_model('analysis', 'AnalysisResult').objects.using(ALIAS).create(
            media=media, user=user, status='done', overall_severity='',
            settings_snapshot={})
    finally:
        import_sqlite._unregister_source()

    run(path)

    assert AnalysisResult.objects.get().overall_severity == 'none'


@pytest.mark.django_db(transaction=True)
def test_the_import_does_not_depend_on_the_locale_encoding(legacy):
    """
    "Straße" survives an import run under a non-UTF-8 default encoding.

    Regression for the Windows CI failure: ``dumpdata --output`` writes its
    file with ``open(path, "wt")`` — the locale encoding, cp1252 on Windows —
    while ``loaddata`` decodes fixtures as UTF-8, so the first non-ASCII
    character ("ß" = 0xDF) aborted the whole import.

    Reproduced on every OS by running the real command in a child process
    whose default text encoding is forced off UTF-8: ``PYTHONUTF8=0`` (no
    UTF-8 mode, which on Windows leaves the ANSI code page),
    ``PYTHONCOERCECLOCALE=0`` and ``LC_ALL=C`` (no C.UTF-8 coercion on
    POSIX) — ASCII on Linux and macOS, cp1252 on Windows.  Stdio stays UTF-8
    (``PYTHONIOENCODING``) so only the file encoding is under test.
    ``transaction=True``: the child commits through its own connection.
    """
    env = dict(os.environ, PYTHONUTF8='0', PYTHONCOERCECLOCALE='0',
               LC_ALL='C', LANG='C', PYTHONIOENCODING='utf-8')
    probe = subprocess.run(
        [sys.executable, '-c',
         'import locale; print(locale.getpreferredencoding(False))'],
        env=env, capture_output=True, encoding='utf-8', check=True)
    default_encoding = probe.stdout.strip()
    if codecs.lookup(default_encoding).name == 'utf-8':
        pytest.skip('cannot force a non-UTF-8 default encoding on this '
                    'platform; the Windows CI legs cover this case')

    db = connection.settings_dict                     # the test database
    env['DATABASE_URL'] = build_url(db['USER'], db['PASSWORD'],
                                    db['HOST'] or 'localhost',
                                    db['PORT'] or 5432, db['NAME'])
    result = subprocess.run(
        [sys.executable, 'manage.py', 'import_sqlite', str(legacy)],
        cwd=str(BACKEND_DIR), env=env, capture_output=True,
        encoding='utf-8', errors='replace', timeout=300)

    assert result.returncode == 0, (
        f'default encoding {default_encoding}:\n{result.stdout}{result.stderr}')
    assert UploadedMedia.objects.get().filename == 'Straße-clip.mp4'

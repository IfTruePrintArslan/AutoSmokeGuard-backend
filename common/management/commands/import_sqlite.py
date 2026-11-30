"""
``manage.py import_sqlite <path>`` — copy a pre-PostgreSQL SQLite database in.

AutoSmokeGuard used to default to ``backend/db.sqlite3``.  It now runs on
PostgreSQL everywhere, and this command carries the data of such a file over,
once.  The launcher (``python start.py``) runs it automatically with
``--auto`` when it finds ``backend/db.sqlite3``; it can equally be run by hand::

    python manage.py migrate                       # target must be migrated
    python manage.py import_sqlite db.sqlite3

What it guarantees
------------------
* **The SQLite file is only ever read.**  It is opened read-only and copied
  with SQLite's online-backup API into a temporary directory; everything
  below happens to that copy.  Nothing ever deletes or rewrites the original.
* **All or nothing.**  The rows are loaded into PostgreSQL inside one
  transaction, and the per-model row counts are compared inside that same
  transaction.  Any error or any mismatch rolls the whole load back, leaving
  PostgreSQL exactly as it was: migrated and empty.
* **Once.**  The target must hold no users yet, and a successful import
  writes ``<file>.imported`` (JSON: when, where, row counts) next to the
  source.  ``--auto`` skips quietly when either says "already done";
  ``--force`` ignores the marker (never the "no users yet" rule).

How
---
1. The copy is migrated to the current schema (``migrate --database`` on the
   copy only), so a file from an older checkout still matches the models.  A
   file that has migrations this code does not know is refused.
2. ``dumpdata --natural-foreign`` from the copy, excluding
   ``contenttypes`` and ``auth.permission`` (``migrate`` already created
   both in PostgreSQL, under different ids — natural keys map the references)
   and ``admin.logentry`` / ``sessions`` (disposable, and the log entries
   point at content-type ids).
3. ``loaddata`` into PostgreSQL, which also resets the sequences of every
   table it loaded, then the row-count check.

Media files are not touched: ``FileField`` values are paths relative to
``MEDIA_ROOT``, so the same ``backend/media/`` tree serves the imported rows.
"""
import hashlib
import json
import sqlite3
import tempfile
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

from django.apps import apps
from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError
from django.db import DEFAULT_DB_ALIAS, connections, transaction
from django.db.utils import ConnectionDoesNotExist, load_backend
from django.db.migrations.executor import MigrationExecutor
from django.db.migrations.loader import MigrationLoader
from django.db.migrations.recorder import MigrationRecorder

from tools.dev_db import build_url, redact, sqlite_import_marker

#: Connection alias the temporary SQLite copy is registered under.
SOURCE_ALIAS = 'asg_sqlite_import'

#: Left out of the dump — see the module docstring for why each one.
EXCLUDED = ('contenttypes', 'auth.permission', 'admin.logentry', 'sessions')
EXCLUDED_MODELS = frozenset({
    'contenttypes.contenttype', 'auth.permission', 'admin.logentry',
    'sessions.session',
})

SQLITE_HEADER = b'SQLite format 3\x00'


class Command(BaseCommand):
    help = ('Import an old AutoSmokeGuard SQLite database (e.g. '
            'backend/db.sqlite3) into the configured PostgreSQL database, '
            'once. The SQLite file is only read, never modified.')

    def add_arguments(self, parser):
        parser.add_argument('path', help='the SQLite database file to import')
        parser.add_argument(
            '--auto', action='store_true',
            help='launcher mode: when the file is missing, already imported, '
                 'or the database already has users, say so and exit 0 '
                 'instead of failing')
        parser.add_argument(
            '--force', action='store_true',
            help='import even if the <path>.imported marker says it was '
                 'imported before (the target must still hold no users)')

    # ------------------------------------------------------------------
    def handle(self, *args, **options):
        source = Path(options['path']).expanduser().resolve()
        marker = sqlite_import_marker(source)
        auto = options['auto']

        def stop(message):
            """End without importing: a note in --auto mode, else an error."""
            if auto:
                self.stdout.write('import_sqlite: ' + message)
                return
            raise CommandError(message)

        if not source.is_file():
            return stop('nothing to import: %s does not exist' % source)
        if marker.exists() and not options['force']:
            return stop('%s was already imported (see %s); delete that file '
                        'or pass --force to import it again'
                        % (source.name, marker))
        self._check_is_sqlite(source)

        target = connections[DEFAULT_DB_ALIAS]
        if target.vendor != 'postgresql':
            raise CommandError('the target database must be PostgreSQL, not %s'
                               % target.vendor)
        self._require_migrated(DEFAULT_DB_ALIAS)
        if get_user_model()._base_manager.using(DEFAULT_DB_ALIAS).exists():
            return stop(
                'not importing %s: the PostgreSQL database already holds user '
                'accounts, and merging two databases is not supported. To '
                'replace its contents with the SQLite data, empty it first '
                '(python manage.py flush) and run this again — or, for '
                'backend/db.sqlite3, delete %s and run python start.py '
                '--reset-db, which imports it before seeding.'
                % (source.name, marker.name))

        target_url = _describe_target(target)
        self.stdout.write('Importing %s into %s' % (source, target_url))
        # ignore_cleanup_errors: on Windows a lingering file handle must not
        # turn a committed import into a reported failure.
        with tempfile.TemporaryDirectory(prefix='asg-sqlite-import-',
                                         ignore_cleanup_errors=True) as workdir:
            snapshot = Path(workdir) / 'snapshot.sqlite3'
            _snapshot(source, snapshot)
            self.stdout.write('  copied the file read-only to a temporary '
                              'snapshot (%s)' % _human(snapshot.stat().st_size))
            _register_source(snapshot)
            try:
                counts = self._import(snapshot, Path(workdir) / 'data.json',
                                      source)
            finally:
                _unregister_source()

        self._report(counts)
        self._write_marker(marker, source, target_url, counts)
        self.stdout.write(self.style.SUCCESS(
            'Imported %d row(s) from %s. The SQLite file was not modified; '
            'it is no longer used and can be archived.'
            % (sum(row['target'] for row in counts.values()), source.name)))

    # ------------------------------------------------------------------
    def _import(self, snapshot, fixture, source):
        self._check_source_migrations(source)
        try:
            call_command('migrate', database=SOURCE_ALIAS, interactive=False,
                         verbosity=0)
            # The fixture is opened here, explicitly as UTF-8, and handed to
            # dumpdata as its stdout.  dumpdata's own --output opens the file
            # with open(path, "wt") — the *locale* encoding (cp1252 on
            # Windows, ASCII under LC_ALL=C) — while loaddata reads fixtures
            # as bytes and decodes them as UTF-8 whatever the locale.  With
            # --output, the first "ß" broke every Windows import.
            with open(fixture, 'w', encoding='utf-8', newline='') as handle:
                call_command('dumpdata', database=SOURCE_ALIAS,
                             exclude=list(EXCLUDED),
                             use_natural_foreign_keys=True,
                             use_base_manager=True, stdout=handle, verbosity=0)
        except Exception as exc:
            raise CommandError(
                'could not read %s (nothing was imported; PostgreSQL and the '
                'file are unchanged). Cause: %s: %s'
                % (source.name, exc.__class__.__name__, exc)) from exc
        source_pks = _primary_keys(SOURCE_ALIAS)
        self.stdout.write('  dumped %d row(s) from the snapshot'
                          % sum(len(pks) for pks in source_pks.values()))
        try:
            with transaction.atomic(using=DEFAULT_DB_ALIAS):
                before = _primary_keys(DEFAULT_DB_ALIAS)
                # loaddata opens the file in binary and decodes it as UTF-8,
                # independent of the locale — matching the writer above.
                call_command('loaddata', str(fixture),
                             database=DEFAULT_DB_ALIAS, verbosity=0)
                after = _primary_keys(DEFAULT_DB_ALIAS)
                counts = _compare(source_pks, before, after)
        except Exception as exc:
            raise CommandError(
                'the import failed and was rolled back — PostgreSQL is '
                'unchanged (migrated, no imported rows) and %s was not '
                'modified. Cause: %s: %s'
                % (source.name, exc.__class__.__name__, exc)) from exc
        return counts

    def _check_is_sqlite(self, source):
        try:
            with source.open('rb') as handle:
                header = handle.read(len(SQLITE_HEADER))
        except OSError as exc:
            raise CommandError('cannot read %s: %s' % (source, exc)) from exc
        if header != SQLITE_HEADER:
            raise CommandError('%s is not a SQLite 3 database' % source)

    def _require_migrated(self, alias):
        executor = MigrationExecutor(connections[alias])
        plan = executor.migration_plan(executor.loader.graph.leaf_nodes())
        if plan:
            raise CommandError(
                'the PostgreSQL database is not fully migrated (%d migration(s) '
                'pending); run "python manage.py migrate" first' % len(plan))

    def _check_source_migrations(self, source):
        connection = connections[SOURCE_ALIAS]
        recorder = MigrationRecorder(connection)
        if not recorder.has_table():
            raise CommandError('%s has no django_migrations table — it is not a '
                               'Django database' % source.name)
        applied = set(recorder.applied_migrations())
        if not any(app == 'accounts' for app, _ in applied):
            raise CommandError('%s is not an AutoSmokeGuard database (no '
                               'accounts migrations)' % source.name)
        known = set(MigrationLoader(connection, ignore_no_migrations=True).graph.nodes)
        installed = {config.label for config in apps.get_app_configs()}
        unknown = sorted('%s.%s' % key for key in applied
                         if key[0] in installed and key not in known)
        if unknown:
            raise CommandError(
                '%s was written by a newer version of the code (unknown '
                'migrations: %s). Import it from that version instead.'
                % (source.name, ', '.join(unknown)))

    def _report(self, counts):
        width = max([len(label) for label in counts] + [5])
        self.stdout.write('  %-*s %8s %8s' % (width, 'model', 'sqlite', 'postgres'))
        for label, row in counts.items():
            if row['source'] or row['target']:
                self.stdout.write('  %-*s %8d %8d' % (
                    width, label, row['source'], row['target']))

    def _write_marker(self, marker, source, target_url, counts):
        record = {
            'imported_at': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'source': str(source),
            'source_bytes': source.stat().st_size,
            'source_sha256': _sha256(source),
            'target': target_url,
            'excluded': list(EXCLUDED),
            'rows': {label: row['target'] for label, row in counts.items()},
        }
        try:
            marker.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        except OSError as exc:
            # The data is in; the only loss is that the launcher cannot tell
            # it was imported — and it will still skip, because the target
            # now holds users.
            self.stderr.write('warning: could not write %s (%s)' % (marker, exc))
        else:
            self.stdout.write('  recorded the import in %s' % marker)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _snapshot(source, destination):
    """Copy ``source`` to ``destination`` without writing to ``source``.

    The online-backup API reads through the source's write-ahead log, so a
    file last used in WAL mode is copied completely even if its ``-wal``
    sidecar was never checkpointed — a plain file copy would silently miss
    those pages.  ``mode=ro`` makes the source connection unable to write.

    The old settings ran SQLite in WAL mode, and opening such a file — even
    read-only — makes SQLite create empty ``-wal``/``-shm`` files beside it.
    When there is no pending WAL (the normal case: the last connection
    checkpointed and removed it) the file alone is the whole database, so it
    is opened ``immutable=1`` instead, which creates nothing.  Nothing else
    writes to it any more: the application can no longer run on SQLite.
    """
    wal = source.with_name(source.name + '-wal')
    pending_wal = wal.exists() and wal.stat().st_size > 0
    query = '?mode=ro' if pending_wal else '?mode=ro&immutable=1'
    reader = sqlite3.connect(source.as_uri() + query, uri=True)
    try:
        writer = sqlite3.connect(str(destination))
        try:
            reader.backup(writer)
            verdict = writer.execute('PRAGMA quick_check').fetchone()[0]
        finally:
            writer.close()
    except sqlite3.Error as exc:
        raise CommandError('cannot read %s as SQLite: %s' % (source, exc)) from exc
    finally:
        reader.close()
    if verdict != 'ok':
        raise CommandError('%s is damaged (PRAGMA quick_check: %s); nothing was '
                           'imported' % (source, verdict))


def _register_source(path):
    """Expose the snapshot as a connection alias, on this thread only.

    The connection object is created directly and is *not* added to
    ``settings.DATABASES``: nothing else in the process can see it, and
    nothing needs undoing in the settings afterwards.  ``call_command``
    passes ``database=`` through without the CLI's ``choices`` check, and
    every command used here looks the alias up via ``connections[alias]``.
    """
    configured = connections.configure_settings({DEFAULT_DB_ALIAS: {
        'ENGINE': 'django.db.backends.sqlite3', 'NAME': str(path)}})
    backend = load_backend('django.db.backends.sqlite3')
    connections[SOURCE_ALIAS] = backend.DatabaseWrapper(
        configured[DEFAULT_DB_ALIAS], SOURCE_ALIAS)


def _unregister_source():
    try:
        connection = connections[SOURCE_ALIAS]
    except ConnectionDoesNotExist:
        return
    try:
        connection.close()                  # Windows cannot delete an open file
    finally:
        del connections[SOURCE_ALIAS]


def _models():
    """Every concrete table dumpdata covers, auto-created M2M tables included."""
    for model in apps.get_models(include_auto_created=True):
        meta = model._meta
        if meta.proxy or not meta.managed or meta.label_lower in EXCLUDED_MODELS:
            continue
        yield meta.label_lower, model


def _primary_keys(alias):
    keys = OrderedDict()
    for label, model in _models():
        keys[label] = set(model._base_manager.using(alias)
                          .values_list('pk', flat=True))
    return keys


def _compare(source, before, after):
    """Every source row must now exist in PostgreSQL — and nothing else new.

    ``before`` covers rows ``migrate`` itself may have created (none today,
    but a data migration could add a default row); those may stay alongside
    the imported ones.  Comparing key sets rather than bare counts also
    catches a load that replaced rows instead of adding them.
    """
    counts, problems = OrderedDict(), []
    for label, source_keys in source.items():
        expected = source_keys | before[label]
        actual = after[label]
        counts[label] = {'source': len(source_keys), 'target': len(actual)}
        if actual != expected:
            problems.append('%s: %d in SQLite, %d expected in PostgreSQL, %d '
                            'found' % (label, len(source_keys), len(expected),
                                       len(actual)))
    if problems:
        raise RuntimeError('row check failed — ' + '; '.join(problems))
    return counts


def _describe_target(connection):
    settings = connection.settings_dict
    return redact(build_url(settings['USER'] or 'postgres',
                            settings['PASSWORD'] or '',
                            settings['HOST'] or 'localhost',
                            settings['PORT'] or 5432, settings['NAME']))


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _human(size):
    for unit in ('B', 'KB', 'MB', 'GB'):
        if size < 1024 or unit == 'GB':
            return '%.1f %s' % (size, unit) if unit != 'B' else '%d B' % size
        size /= 1024.0
    return '%d B' % size                                  # pragma: no cover

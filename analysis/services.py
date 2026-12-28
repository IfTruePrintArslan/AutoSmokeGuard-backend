"""
Business logic that sits between the analysis HTTP layer and the ML core.

Everything in here is deliberately framework-light: views call it, the worker
thread calls it, and a management command could call it.  Keeping the rules in
one module means "what does the system actually do when you press Analyse?"
has a single answer instead of being smeared across a view, a serializer and a
thread.

Four responsibilities live here:

1. **Freezing configuration** (:func:`build_settings_snapshot`).  An admin can
   retune thresholds at any time (UC-09); a run must stay explainable, so the
   effective configuration is copied onto the row before any work starts.
   Client-supplied overrides are *clamped*, never trusted — a browser sending
   ``confidence_threshold: 99`` gets 0.95, not a 400 and not a broken run.

2. **Translating that snapshot into an** :class:`mlcore.MLConfig`.  The two
   vocabularies differ on purpose: the product speaks
   ``confidence_threshold`` / ``smoke_mask_threshold`` (what an inspector
   understands), the ML package speaks ``conf_threshold`` / ``mask_threshold``.
   ``MLConfig.from_dict`` silently drops keys it does not know, so handing it
   the raw snapshot would quietly run every analysis at the library defaults.
   :func:`build_ml_config` does the mapping explicitly for exactly that reason.

3. **Admission control** (:func:`start_analysis`).  One in-flight run per
   upload, ownership enforced by the caller, row created *then* enqueued.
   Its inverse, :func:`cancel_analysis`, lives beside it.

4. **Dashboard aggregation** (:func:`dashboard_stats`).  A handful of grouped
   queries plus in-Python zero-filling — never a loop that issues one query
   per day.

``mlcore`` is imported lazily inside functions throughout.  Importing torch at
module scope would add seconds to ``manage.py`` startup, would break
``manage.py check`` on a machine without the ML extras installed, and would
make the test suite impossible to monkeypatch.
"""
import logging
import math
import random
import time
from datetime import timedelta

from django.conf import settings
from django.db import OperationalError, transaction
from django.db.models import Avg, Count, Q, Sum
from django.db.models.functions import TruncDate
from django.utils import timezone

from system_config import rules
from system_config.models import SystemSetting

from .models import (
    REPORT_SKIPPED,
    SEVERITY_HIGH,
    SEVERITY_LOW,
    SEVERITY_MODERATE,
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_PENDING,
    STATUS_QUEUED,
    STATUS_RUNNING,
    VEHICLE_UNIDENTIFIED,
    AnalysisResult,
    DetectedVehicle,
)

logger = logging.getLogger('asg.analysis')

# ---------------------------------------------------------------------------
# Clamping ranges
#
# These are the *hard* bounds the server will accept from a client, and they
# are intentionally narrower than what the models technically tolerate.  A
# confidence threshold of 0.0 turns the detector into a noise generator and a
# frame sample rate of 0 is a division by zero three layers down; neither is a
# useful thing for a user to ask for, so both are silently corrected.
# ---------------------------------------------------------------------------

# The confidence / mask / frame-rate bounds are shared with the settings
# validators (system_config.rules) so a saved value is never silently clamped.
CONFIDENCE_MIN = rules.CONFIDENCE_MIN
CONFIDENCE_MAX = rules.CONFIDENCE_MAX
FRAME_SAMPLE_RATE_MIN = rules.FRAME_SAMPLE_RATE_MIN
FRAME_SAMPLE_RATE_MAX = rules.FRAME_SAMPLE_RATE_MAX
SENSITIVITY_MIN = 0
SENSITIVITY_MAX = 100
PLATE_CONFIDENCE_MIN = rules.PLATE_CONFIDENCE_MIN
PLATE_CONFIDENCE_MAX = rules.PLATE_CONFIDENCE_MAX
MASK_THRESHOLD_MIN = rules.MASK_THRESHOLD_MIN
MASK_THRESHOLD_MAX = rules.MASK_THRESHOLD_MAX

#: How the 0-100 "Smoke sensitivity" slider maps onto the segmenter's mask
#: threshold: ``0.25`` at sensitivity 0 ("Low"), rising to ``0.75`` at 100
#: ("Strict").  Ascending, because a higher threshold keeps only the pixels
#: the model is most confident about and is therefore the *stricter* run —
#: see :func:`build_settings_snapshot` and review finding F21.  The whole
#: range sits inside ``[MASK_THRESHOLD_MIN, MASK_THRESHOLD_MAX]``, so no
#: valid slider position is ever clamped.
MASK_THRESHOLD_AT_ZERO_SENSITIVITY = 0.25
MASK_THRESHOLD_SENSITIVITY_SPAN = 0.50

#: Statuses that mean "this upload is already being worked on".
ACTIVE_STATUSES = (STATUS_PENDING, STATUS_QUEUED, STATUS_RUNNING)

#: Statuses a cancel stops outright: nothing has started, so nothing is
#: running that would have to be asked.
NOT_STARTED_STATUSES = (STATUS_PENDING, STATUS_QUEUED)

#: ``stage`` of a ``running`` row whose user has asked it to stop.  Shown by
#: every poller until the worker notices — the progress ``UPDATE`` will not
#: overwrite it (see ``analysis.worker._ProgressReporter``).
STAGE_CANCELLING = 'cancelling'

#: ``stage`` of a ``cancelled`` row, however it got there.
STAGE_CANCELLED = 'cancelled'

#: What :func:`cancel_analysis` did.  ``cancelled``: the row is ``cancelled``
#: now (by this call or an earlier one).  ``requested``: the row is still
#: ``running`` and its worker has been asked to stop.
CANCEL_DONE = 'cancelled'
CANCEL_REQUESTED = 'requested'

#: Severity ordering, weakest first — used to pick an overall verdict.
SEVERITY_ORDER = (SEVERITY_LOW, SEVERITY_MODERATE, SEVERITY_HIGH)

#: Product palette for the dashboard donut. Kept here (not in the front end)
#: so the PDF report and the web UI cannot drift apart.
SEVERITY_PALETTE = {
    SEVERITY_LOW: '#4ade80',
    SEVERITY_MODERATE: '#fbbf24',
    SEVERITY_HIGH: '#f87171',
}

SEVERITY_LABELS = {
    SEVERITY_LOW: 'Low',
    SEVERITY_MODERATE: 'Moderate',
    SEVERITY_HIGH: 'High',
}

#: Number of points in every dashboard sparkline.
SPARKLINE_POINTS = 14

#: Bounds on ``?days=`` so a client cannot ask us to group ten years by day.
DASHBOARD_DAYS_MIN = 1
DASHBOARD_DAYS_MAX = 365
DASHBOARD_DAYS_DEFAULT = 30

#: How many rows the dashboard's "recent" strip shows.
RECENT_ANALYSES_LIMIT = 5

#: Reserved key inside ``settings_snapshot`` holding *outputs* of the run that
#: the frozen schema has no column for (annotated frame list, device,
#: segmenter mode).  Stripped back out by the detail serializer so the
#: ``settings_snapshot`` the API exposes stays pure configuration.
RUNTIME_KEY = '_runtime'


#: How many times a statement that lost a lock race (a PostgreSQL deadlock)
#: is retried, and the initial back-off in seconds (doubling, with jitter).
DB_RETRY_ATTEMPTS = 6
DB_RETRY_BACKOFF = 0.05


class ReportsUnavailable(RuntimeError):
    """The reports app could not be imported or is not wired up yet."""


class AnalysisAlreadyFinished(RuntimeError):
    """
    A cancel arrived for a run that already ended ``done`` or ``failed``.

    Carries the terminal status so the view can put it in the 409 body.
    (``cancelled`` is not "already finished" for this purpose: cancelling a
    cancelled run is an idempotent success.)
    """

    def __init__(self, analysis_id, status):
        self.analysis_id = analysis_id
        self.status = status
        super().__init__(
            f'Analysis {analysis_id} has already finished (status={status!r}).'
        )


class AnalysisInFlight(RuntimeError):
    """
    Admission refused: this upload already has a non-terminal run.

    Raised from inside :func:`start_analysis`'s transaction, which is the
    only place the answer can be trusted — the pre-flight
    :func:`active_analysis_for` the view does is a courtesy, not a guarantee
    (review finding F20b).  Carries the offending row so the view can put its
    id in the 409 body without going back to the database.
    """

    def __init__(self, analysis):
        self.analysis = analysis
        super().__init__(
            f'Media {analysis.media_id} already has analysis '
            f'{analysis.analysis_id} in flight (status={analysis.status!r}).'
        )


# ---------------------------------------------------------------------------
# Database resilience
#
# This app is the only part of the system where a *background thread* and a
# *web request* write to the same tables at the same time.  On PostgreSQL
# (the only supported database) that is mostly a non-event: readers never
# wait for writers, and a writer only waits for another writer holding the
# *same row*, then proceeds.  What PostgreSQL can still report is a deadlock
# ("deadlock detected", raised as OperationalError) when two transactions
# take row locks in opposite orders; it aborts one of them, and that one is
# safe to run again from the top.
#
# Losing a user's analysis to that would be indefensible, so the handful of
# statements that can race are retried with jittered back-off.  Each retried
# operation is a whole transaction (or a single autocommit statement), so a
# retry never resumes a half-aborted transaction.  Only lock errors are
# retried; every other database error propagates untouched, so this can
# never mask a real bug by silently repeating it.
# ---------------------------------------------------------------------------

def is_lock_error(exc):
    """True for lock failures: PostgreSQL's "deadlock detected" and
    "could not obtain lock" / "canceling statement due to lock timeout"."""
    return 'lock' in str(exc).lower()


def retry_on_lock(operation, description, attempts=DB_RETRY_ATTEMPTS):
    """Run ``operation``, retrying while the database write lock is held."""
    delay = DB_RETRY_BACKOFF
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except OperationalError as exc:
            if attempt == attempts or not is_lock_error(exc):
                raise
            wait = delay + random.uniform(0, delay)
            logger.warning('%s lost a race for the database lock '
                           '(attempt %d/%d); retrying in %.0f ms',
                           description, attempt, attempts, wait * 1000)
            time.sleep(wait)
            delay *= 2
    return None                                       # pragma: no cover


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------

def clamp_float(value, low, high, default=None):
    """
    Coerce ``value`` to a float inside ``[low, high]``; ``default`` if junk.

    An int too large for a float (``float(10**400)``) is out of range, not
    junk: it clamps to the bound on its own side, like ``1e999`` does.
    """
    try:
        number = float(value)
    except OverflowError:
        number = math.inf if value > 0 else -math.inf
    except (TypeError, ValueError):
        return default
    if number != number:            # NaN — the only value that fails self-equality.
        return default
    return min(max(number, low), high)


def clamp_int(value, low, high, default=None):
    """
    Coerce ``value`` to an int inside ``[low, high]``; ``default`` if junk.

    Ints are clamped exactly, without a round trip through ``float`` (which
    overflows for ints beyond ~1e308). Infinities clamp to the bound on their
    own side; NaN is junk and yields ``default``.
    """
    try:
        number = int(value) if isinstance(value, int) else float(value)
    except (TypeError, ValueError):
        return default
    if isinstance(number, float):
        if number != number:        # NaN
            return default
        if math.isinf(number):
            return high if number > 0 else low
        number = int(number)
    return min(max(number, low), high)


def worst_severity(counts):
    """
    The strongest severity present in a ``{severity: count}`` histogram.

    Returns ``''`` (the model's "no verdict" value) when nothing was detected,
    which is what a clean image should read as — not ``"low"``, which would
    imply we found something mild.
    """
    for level in reversed(SEVERITY_ORDER):
        if int(counts.get(level) or 0) > 0:
            return level
    return ''


# ---------------------------------------------------------------------------
# Configuration freezing
# ---------------------------------------------------------------------------

#: Detector checkpoints a client may select via ``settings.model``.  Anything
#: else in ``ml_assets`` (the segmenter, training checkpoints) is not a YOLO
#: detector and must never be loaded as one.
SELECTABLE_DETECTOR_MODELS = frozenset({'yolo11n', 'yolo11s', 'yolov8n'})

#: The one that goes with the smoke map, and only with it: a run that turns out
#: not to use the map takes the configured default instead (``build_ml_config``).
SMOKE_MAP_DETECTOR_MODEL = 'yolo11s'


def smoke_map_runs():
    """
    Whether a new analysis is going to use the smoke map, by the setting and
    the files.

    ``mlcore`` is imported lazily and may be missing or broken; that must not
    take the settings page down, so any error means no.
    """
    try:
        from mlcore.smoke_map import smoke_map_in_use

        return smoke_map_in_use()
    except Exception:  # noqa: BLE001 - see above
        logger.debug('Could not ask mlcore for the smoke map.', exc_info=True)
        return False


def default_model_name():
    """
    Model id (file stem, never a path) of the detector a run uses when the
    client names none: :data:`SMOKE_MAP_DETECTOR_MODEL` if the smoke map is
    going to run and that file is there, else the configured default.
    """
    from pathlib import Path

    if _resolve_model_weights(SMOKE_MAP_DETECTOR_MODEL) and smoke_map_runs():
        return SMOKE_MAP_DETECTOR_MODEL
    return Path(str(settings.ASG['YOLO_WEIGHTS'])).stem


def _resolve_model_weights(name):
    """
    Turn a client-supplied ``model`` name into a weights path, or ``None``.

    Security: the client picks a *model id*, never a path.  The candidate is
    reduced to its basename, stripped of ``.pt`` and must be in
    :data:`SELECTABLE_DETECTOR_MODELS` *and* exist directly inside
    ``ASG['ML_ASSETS_DIR']``.  Anything else -- an absolute path, a traversal,
    a non-detector checkpoint, a name we do not ship -- is silently ignored and
    the run uses the configured default.
    """
    if not name:
        return None

    from pathlib import Path

    candidate = Path(str(name)).name
    if candidate.endswith('.pt'):
        candidate = candidate[:-3]
    if candidate not in SELECTABLE_DETECTOR_MODELS:
        logger.debug('Ignoring unknown model %r; using the configured '
                     'default.', name)
        return None

    assets_dir = Path(settings.ASG['ML_ASSETS_DIR'])
    weights = assets_dir / f'{candidate}.pt'
    if not weights.is_file():
        logger.debug('Model %r is not installed; using the configured '
                     'default.', name)
        return None
    return str(weights)


def build_settings_snapshot(setting=None, overrides=None):
    """
    Freeze the effective configuration for one run.

    Starts from :meth:`SystemSetting.as_snapshot`, layers the (already
    validated, still untrusted) client ``overrides`` on top, and clamps
    everything into a range the pipeline can actually survive.

    ``sensitivity`` deserves a note.  The API contract exposes a 0-100
    "Smoke sensitivity" slider but no client-settable
    ``smoke_mask_threshold`` — :class:`AnalysisSettingsSerializer` has no
    such field and would silently drop one — so the server derives the
    threshold the pipeline actually understands from the raw slider value.
    :func:`build_settings_snapshot` is the *only* place that derivation
    happens; keep it that way, or the two ends of the control can drift
    apart again.

    The two ascend **together**: a higher ``sensitivity`` means a *stricter*
    run.  With the smoke map ``smoke_mask_threshold`` moves the strength smoke
    must have (``MLConfig.moved_by_sensitivity``); with the older smoke
    detectors it binarises the segmenter's probability map, so raising it keeps
    only the pixels the model is most confident about.

    ``confidence_threshold``, the detector's threshold for a *vehicle*, is
    another matter: it stays the administrator's unless a client sends one of
    its own next to the slider, which the API allows.

    This was inverted until review finding F21: the mapping was
    ``smoke_mask_threshold = 1 - s/100`` and this docstring asserted the two
    values "are inverses", which made the end of the slider *labelled*
    ``Strict`` the loosest, highest-false-positive setting on offer — on a
    run whose PDF is explicitly framed as enforcement evidence.  An
    inspector dragging toward "Strict" was getting the noisiest possible
    analysis.

    The mapping is now ``0.25 + (s/100) * 0.50`` — 0.25 at Low, 0.50 at
    Balanced, 0.75 at Strict — which sits wholly inside
    ``[MASK_THRESHOLD_MIN, MASK_THRESHOLD_MAX]``, so a valid slider position
    is never silently corrected by the clamp.  The clamp stays anyway, for
    the same reason every other one here does: ``sensitivity`` is untrusted
    input and the band is the pipeline's survivable range, not a formatting
    detail.  Both values are recorded in the snapshot so a report can
    explain the run either way round.
    """
    setting = setting or SystemSetting.get_solo()
    overrides = overrides or {}

    snapshot = dict(setting.as_snapshot())
    snapshot['auto_generate_pdf'] = bool(setting.auto_generate_pdf)

    if 'confidence_threshold' in overrides:
        snapshot['confidence_threshold'] = clamp_float(
            overrides['confidence_threshold'], CONFIDENCE_MIN, CONFIDENCE_MAX,
            default=snapshot['confidence_threshold'],
        )

    if 'frame_sample_rate' in overrides:
        snapshot['frame_sample_rate'] = clamp_int(
            overrides['frame_sample_rate'],
            FRAME_SAMPLE_RATE_MIN, FRAME_SAMPLE_RATE_MAX,
            default=snapshot['frame_sample_rate'],
        )

    if 'sensitivity' in overrides:
        sensitivity = clamp_int(overrides['sensitivity'],
                                SENSITIVITY_MIN, SENSITIVITY_MAX)
        if sensitivity is not None:
            snapshot['sensitivity'] = sensitivity
            # Ascending with sensitivity: higher slider = stricter run.
            # See the docstring (review finding F21) before touching the
            # direction of this line -- it is half of a control whose other
            # half lives in the front end.
            snapshot['smoke_mask_threshold'] = clamp_float(
                MASK_THRESHOLD_AT_ZERO_SENSITIVITY
                + (sensitivity / 100.0) * MASK_THRESHOLD_SENSITIVITY_SPAN,
                MASK_THRESHOLD_MIN, MASK_THRESHOLD_MAX,
                default=snapshot['smoke_mask_threshold'],
            )

    if 'auto_generate_pdf' in overrides:
        snapshot['auto_generate_pdf'] = bool(overrides['auto_generate_pdf'])

    # The snapshot records the model id the run is going to use -- never a path,
    # never the raw request value.  ``build_ml_config`` re-resolves id -> file,
    # and the worker writes down the one that ran (``analysis.worker._persist``).
    weights = _resolve_model_weights(overrides.get('model'))
    from pathlib import Path
    snapshot['model'] = Path(weights).stem if weights else default_model_name()

    # Belt and braces: clamp the server-side values too.  An admin can write
    # anything into SystemSetting through the Django admin, and a bad row must
    # not be able to wedge the worker.
    snapshot['confidence_threshold'] = clamp_float(
        snapshot.get('confidence_threshold'), CONFIDENCE_MIN, CONFIDENCE_MAX,
        default=0.35,
    )
    snapshot['smoke_mask_threshold'] = round(clamp_float(
        snapshot.get('smoke_mask_threshold'),
        MASK_THRESHOLD_MIN, MASK_THRESHOLD_MAX, default=0.5,
    ), 4)
    snapshot['frame_sample_rate'] = clamp_int(
        snapshot.get('frame_sample_rate'),
        FRAME_SAMPLE_RATE_MIN, FRAME_SAMPLE_RATE_MAX, default=5,
    )
    snapshot['plate_reading_enabled'] = bool(
        snapshot.get('plate_reading_enabled', True))
    snapshot['plate_confidence_threshold'] = round(clamp_float(
        snapshot.get('plate_confidence_threshold'),
        PLATE_CONFIDENCE_MIN, PLATE_CONFIDENCE_MAX,
        default=rules.PLATE_CONFIDENCE_DEFAULT,
    ), 4)
    return snapshot


def build_ml_config(snapshot):
    """
    Translate a frozen ``settings_snapshot`` into an :class:`mlcore.MLConfig`.

    The mapping is written out by hand rather than passed through
    ``MLConfig.from_dict(snapshot)`` because the two key sets only partially
    overlap; ``from_dict`` ignores unknown keys, so the shorthand would throw
    away the confidence and mask thresholds without a word.
    """
    from pathlib import Path

    from mlcore import MLConfig

    snapshot = snapshot or {}
    default_weights = str(settings.ASG['YOLO_WEIGHTS'])
    model = snapshot.get('model') or default_model_name()
    weights = _resolve_model_weights(model) or default_weights
    with_smoke_map = model == SMOKE_MAP_DETECTOR_MODEL and weights != default_weights
    # '': the detector above, also when the smoke map runs.
    for_smoke_map = weights if with_smoke_map else ''
    if weights == default_weights and not _resolve_model_weights(SMOKE_MAP_DETECTOR_MODEL):
        # Not installed, so the default was all there was to choose.  The pipeline
        # is given the missing file: it falls back the same way, and says so.
        for_smoke_map = str(Path(settings.ASG['ML_ASSETS_DIR']) / f'{SMOKE_MAP_DETECTOR_MODEL}.pt')
    kwargs = {
        'yolo_weights': default_weights if with_smoke_map else weights,
        'smoke_map_yolo_weights': for_smoke_map,
        'segmenter_weights': str(settings.ASG['SEGMENTER_WEIGHTS']),
        'dbnet_weights': (str(settings.ASG['DBNET_WEIGHTS'])
                          if settings.ASG.get('DBNET_WEIGHTS') else None),
        'conf_threshold': snapshot.get('confidence_threshold', 0.35),
        'mask_threshold': snapshot.get('smoke_mask_threshold', 0.5),
        'frame_sample_rate': snapshot.get('frame_sample_rate', 5),
        'max_video_seconds': snapshot.get('max_video_seconds', 300),
        'severity_low_max': snapshot.get('severity_low_max', 0.50),
        'severity_moderate_max': snapshot.get('severity_moderate_max', 0.65),
        'plate_enabled': bool(snapshot.get('plate_reading_enabled', True)),
        'plate_confidence_threshold': snapshot.get(
            'plate_confidence_threshold', rules.PLATE_CONFIDENCE_DEFAULT),
    }
    return MLConfig.from_dict({k: v for k, v in kwargs.items() if v is not None})


# ---------------------------------------------------------------------------
# Admission control
# ---------------------------------------------------------------------------

def active_analysis_for(media):
    """The queued/running/pending analysis for ``media``, or ``None``."""
    return retry_on_lock(
        lambda: AnalysisResult.objects
        .filter(media=media, status__in=ACTIVE_STATUSES)
        .order_by('-created_at')
        .first(),
        'checking for an analysis already in flight',
    )


def _serialise_admissions_for(media):
    """
    Make "is a run already in flight for this upload?" a question only one
    caller at a time can be answering (review finding F20b).

    Must be called as the first statement inside the ``atomic()`` block that
    then does the check and the insert.  The mutual exclusion is a real
    database guarantee rather than a narrower check window:
    ``SELECT ... FOR UPDATE`` on the parent ``UploadedMedia`` row.  The
    second request blocks on the row lock until the first commits.
    Django runs at the backend default isolation level, ``READ COMMITTED``,
    under which every statement takes a fresh snapshot; so once the loser is
    unblocked its *next* statement — the in-flight check below — sees the
    winner's committed ``AnalysisResult`` and refuses.  (A deployment that
    forces ``REPEATABLE READ`` would keep the pre-lock snapshot and this
    would degrade to the original race; nothing here sets that, and the
    project's ``DATABASES`` config does not expose it.)

    It depends on no schema change, so this needs no migration and no
    partial unique index.
    """
    from uploads.models import UploadedMedia

    UploadedMedia.objects.select_for_update().filter(pk=media.pk).first()


def start_analysis(user, media, overrides=None, setting=None):
    """
    Admit ``media`` for analysis, create the row, and hand it to the worker.

    Returns the row.  Ownership is the caller's problem (the view has already
    404'd a foreign ``media_id``).  Admission is *not*: the one-in-flight-run
    rule is enforced here, inside the same transaction as the insert, and a
    refusal is raised as :class:`AnalysisInFlight` carrying the row that is
    already going.  A caller that checks :func:`active_analysis_for` first
    still gets the cheap common-case answer, but two clicks 50 ms apart used
    to sail past that check and start the same upload twice — two artefact
    trees, two reports, two history rows, and the promised 409 never fired
    (review finding F20b).

    The row is created and committed *before* the job is enqueued: a worker
    thread has its own database connection and can only see committed data.
    For the same reason this must not be called from inside an ``atomic()``
    block when the threaded worker is enabled — the ``atomic()`` below would
    then be a savepoint of the caller's transaction and the worker would
    chase a row that is not visible to it yet.
    """
    from . import worker

    snapshot = build_settings_snapshot(setting=setting, overrides=overrides)

    def admit():
        with transaction.atomic():
            _serialise_admissions_for(media)
            in_flight = (
                AnalysisResult.objects
                .filter(media=media, status__in=ACTIVE_STATUSES)
                .order_by('-created_at')
                .first()
            )
            if in_flight is not None:
                raise AnalysisInFlight(in_flight)
            return AnalysisResult.objects.create(
                media=media,
                user=user,
                status=STATUS_PENDING,
                stage='waiting for a worker',
                settings_snapshot=snapshot,
            )

    analysis = retry_on_lock(admit, 'creating the analysis row')
    logger.info('Analysis %s created for media %s by %s',
                analysis.analysis_id, media.media_id, user.pk)

    worker.job_queue.enqueue(analysis.analysis_id)
    analysis.refresh_from_db()
    return analysis


def cancel_analysis(analysis_id):
    """
    Stop ``analysis_id`` if it is still waiting or running.

    Ownership is the caller's problem, as for :func:`start_analysis`.  Returns
    :data:`CANCEL_DONE` or :data:`CANCEL_REQUESTED`; raises
    :class:`AnalysisAlreadyFinished` for a ``done``/``failed`` run and
    ``AnalysisResult.DoesNotExist`` for a missing one.

    Three compare-and-set steps, in the order the state machine moves
    (``pending -> queued -> running -> terminal``), so a row that advances
    between two of them is caught by the next one and no interleaving is
    left uncovered:

    1. **Not started** (``pending``/``queued``): flip straight to
       ``cancelled``.  ``WHERE status IN ('pending', 'queued')`` is the same
       predicate :func:`worker._claim` needs to start the job, so the
       database lets exactly one of the two win: a job cancelled here can
       never also be claimed, and its stale entry in the in-process queue is
       declined by ``_claim`` when its turn comes.
    2. **Running**: a thread cannot be stopped from here, so record the
       request — ``cancel_requested_at`` plus the ``'cancelling'`` stage —
       and nudge the run if it lives in this process.  The worker stops at
       its next progress tick, discards its partial artefacts and finishes
       the row as ``cancelled`` itself.  The first request wins; a repeat
       finds ``cancel_requested_at`` already set and is answered from step 3.
    3. **Neither matched**: read the row and answer idempotently —
       ``cancelled`` or already-``cancelling`` is success; ``done``/``failed``
       is :class:`AnalysisAlreadyFinished`.
    """
    from . import worker

    now = timezone.now()

    stopped = retry_on_lock(
        lambda: AnalysisResult.objects.filter(
            pk=analysis_id, status__in=NOT_STARTED_STATUSES,
        ).update(
            status=STATUS_CANCELLED,
            stage=STAGE_CANCELLED,
            error_message='',
            cancel_requested_at=now,
            end_time=now,
            report_status=REPORT_SKIPPED,
        ),
        f'cancelling queued analysis {analysis_id}',
    )
    if stopped:
        logger.info('Analysis %s cancelled before it started.', analysis_id)
        return CANCEL_DONE

    asked = retry_on_lock(
        lambda: AnalysisResult.objects.filter(
            pk=analysis_id, status=STATUS_RUNNING,
            cancel_requested_at__isnull=True,
        ).update(cancel_requested_at=now, stage=STAGE_CANCELLING),
        f'requesting cancellation of analysis {analysis_id}',
    )
    if asked:
        # Only after the durable write: the column is the source of truth,
        # this is just the in-process shortcut to it.
        here = worker.signal_cancel(analysis_id)
        logger.info('Cancellation requested for running analysis %s (%s).',
                    analysis_id,
                    'signalled in this process' if here
                    else 'its worker will see the request on its next tick')
        return CANCEL_REQUESTED

    status = retry_on_lock(
        lambda: AnalysisResult.objects.filter(pk=analysis_id)
        .values_list('status', flat=True).first(),
        f'reading the status of analysis {analysis_id}',
    )
    if status is None:
        raise AnalysisResult.DoesNotExist(analysis_id)
    if status == STATUS_CANCELLED:
        return CANCEL_DONE
    if status == STATUS_RUNNING:
        # Already asked (step 2 only misses a running row whose request is
        # already recorded). Re-nudging is free and covers a request that
        # raced the run's registration in this process.
        worker.signal_cancel(analysis_id)
        return CANCEL_REQUESTED
    raise AnalysisAlreadyFinished(analysis_id, status)


def set_report_status(analysis, value):
    """
    Record where report generation for ``analysis`` has got to.

    The one writer of ``AnalysisResult.report_status``.  Every caller that
    starts, finishes or abandons a render goes through here, so the vocabulary
    is enforced in a single place and the transitions read as a sequence
    rather than as scattered column assignments.

    A targeted ``UPDATE`` rather than ``analysis.save()``, for the same reason
    the worker's progress reporter uses one: the caller is usually holding a
    fully-loaded row it fetched before a render that took seconds, and saving
    that instance would push its whole stale in-memory copy over whatever the
    current owner has written since.  ``exclude()`` makes a repeated
    transition free of writes — the worker and the reports seam both announce
    ``generating`` for the same render, which is the normal case, not an error.

    **Never raises.**  This is bookkeeping *about* report generation, not the
    generation itself.  If the write fails, the caller's own outcome — a
    rendered PDF, or the exception that stopped one — is still the truth that
    matters, and a client that gets no signal falls back to the wall-clock
    budget it has always had.  Crucially, a failure here must not replace the
    exception a failed render is in the middle of raising: that exception is
    the thing worth knowing.

    Args:
        analysis: The ``AnalysisResult`` whose report state is being recorded.
            Its in-memory ``report_status`` is updated to match, so a
            serializer handed this same instance does not describe a state two
            transitions old.
        value: One of ``analysis.models.REPORT_STATUS_CHOICES``.

    Returns:
        ``True`` when the stored value actually changed.
    """
    try:
        changed = retry_on_lock(
            lambda: AnalysisResult.objects.filter(pk=analysis.pk)
            .exclude(report_status=value)
            .update(report_status=value),
            f'recording report_status={value!r} for analysis {analysis.pk}',
        )
    except Exception:                       # noqa: BLE001 - advisory by design
        logger.exception('Could not record report_status=%r for analysis %s',
                         value, analysis.pk)
        return False

    analysis.report_status = value
    return bool(changed)


def generate_report(analysis):
    """
    Re-render the PDF for ``analysis`` via the reports app.

    Always passes ``force=True``.  The only caller is ``POST /api/analysis/
    {id}/report``, whose contract is "generate / regenerate" and which answers
    ``201 Created``: without the flag ``generate_report_for_analysis``
    short-circuits on the existing row and the endpoint hands back the *old*
    ``generated_at`` and the *old* bytes while claiming to have created
    something (review finding F3).  A caller that only wants "a report, if one
    does not exist yet" — the worker's post-run hook — calls
    ``reports.services.generate_report_for_analysis`` directly.

    Imported lazily and by name so this app has no import-time dependency on
    a sibling that may not have landed yet.  Raises :class:`ReportsUnavailable`
    when the reports service is missing, which the view turns into a 503; any
    other exception is the reports app's own failure and propagates.
    """
    try:
        from reports.services import generate_report_for_analysis
    except Exception as exc:                # noqa: BLE001 - ImportError or worse
        raise ReportsUnavailable(str(exc)) from exc
    return generate_report_for_analysis(analysis, force=True)


# ---------------------------------------------------------------------------
# Dashboard aggregation
# ---------------------------------------------------------------------------

def _day_label(day):
    """``date(2026, 9, 1)`` -> ``'Sep 1'`` — portable across macOS/Windows."""
    return f'{day:%b} {day.day}'


def _pct_delta(current, previous):
    """
    Percentage change between two windows, rounded to one decimal.

    A previous window of zero has no defined percentage change, so there is
    nothing to compare against: ``None`` (JSON ``null``) when something
    appeared out of nothing, and ``0.0`` for "still nothing".  Reporting
    ``+100%`` for a brand-new user would be a made-up number.
    """
    current = float(current or 0)
    previous = float(previous or 0)
    if previous == 0:
        return 0.0 if current == 0 else None
    return round(((current - previous) / previous) * 100.0, 1)


def _integer_percentages(counts, total):
    """
    Split ``counts`` into integer percentages that sum to exactly 100.

    Naive rounding of 1/3, 1/3, 1/3 gives 33+33+33 = 99 and a donut chart with
    a visible gap.  The largest-remainder (Hamilton) method hands the leftover
    points to the buckets with the biggest fractional parts, so the slices
    always add up.
    """
    if total <= 0:
        return {key: 0 for key in counts}

    exact = {key: (value * 100.0) / total for key, value in counts.items()}
    floors = {key: int(value) for key, value in exact.items()}
    remainder = 100 - sum(floors.values())

    ranked = sorted(exact, key=lambda key: (exact[key] - floors[key], counts[key]),
                    reverse=True)
    for key in ranked[:max(0, remainder)]:
        floors[key] += 1
    return floors


def _window_totals(queryset, start, end):
    """Counts and averages for one time window, in a single query."""
    window = queryset.filter(created_at__gte=start, created_at__lt=end)
    aggregated = window.aggregate(
        analyses=Count('pk'),
        high_severity=Count('pk', filter=Q(overall_severity=SEVERITY_HIGH)),
        avg_confidence=Avg('avg_confidence', filter=Q(avg_confidence__gt=0)),
    )
    return {
        'analyses': int(aggregated['analyses'] or 0),
        'high_severity': int(aggregated['high_severity'] or 0),
        'avg_confidence': round(float(aggregated['avg_confidence'] or 0.0), 4),
    }


def dashboard_stats(user, days=DASHBOARD_DAYS_DEFAULT):
    """
    Everything the dashboard screen renders, for one user, in ~9 queries.

    Scoped to ``user`` even for administrators: "my dashboard" being the same
    thing for everybody is far easier to reason about (and to test) than a
    number that silently changes meaning when you are promoted.  Admin-wide
    reporting, if it is ever needed, belongs on its own endpoint.

    Empty accounts get zeros and empty lists — never ``null``, never seeded
    demo data.

    ``cancelled`` runs are left out of every count, sparkline and the donut's
    ``severity_ungraded`` remainder: the user withdrew them, they produced no
    result, and "Run again" creates a fresh row, so counting the withdrawn
    one would show one piece of work twice.  (``failed`` runs still count —
    the system attempted them and the user saw the outcome.)  They do still
    appear in ``recent_analyses``, which is a list of recent activity rather
    than a statistic.
    """
    days = clamp_int(days, DASHBOARD_DAYS_MIN, DASHBOARD_DAYS_MAX,
                     default=DASHBOARD_DAYS_DEFAULT)

    now = timezone.now()
    today = timezone.localdate(now)
    window_start_day = today - timedelta(days=days - 1)
    # One query has to cover both the requested window and the fixed-length
    # sparkline, so group over whichever reaches further back.
    series_start_day = min(window_start_day,
                           today - timedelta(days=SPARKLINE_POINTS - 1))

    start = _start_of_day(series_start_day)
    window_start = _start_of_day(window_start_day)
    window_end = _start_of_day(today + timedelta(days=1))
    previous_start = window_start - timedelta(days=days)

    owned = AnalysisResult.objects.filter(user=user)
    # Everything that is a statistic reads ``counted``; see the docstring.
    counted = owned.exclude(status=STATUS_CANCELLED)

    # -- per-day analysis buckets (1 query) ------------------------------
    per_day = {}
    daily = (
        counted.filter(created_at__gte=start, created_at__lt=window_end)
        .annotate(day=TruncDate('created_at'))
        .values('day')
        .annotate(
            total=Count('pk'),
            high=Count('pk', filter=Q(overall_severity=SEVERITY_HIGH)),
            confidence=Avg('avg_confidence', filter=Q(avg_confidence__gt=0)),
        )
        .order_by('day')
    )
    for bucket in daily:
        per_day[bucket['day']] = bucket

    # -- per-day vehicle detections (2 queries) ---------------------------
    # ``detections`` is VEHICLES, not analyses: the sum of ``total_vehicles``
    # over the user's DONE analyses created that day.  ``high`` is in the same
    # unit: vehicles carrying at least one high-severity smoke region, so smoke
    # without a vehicle is in neither.
    vehicles_per_day = {}
    done_in_series = owned.filter(status=STATUS_DONE, created_at__gte=start,
                                  created_at__lt=window_end)
    for bucket in (done_in_series.annotate(day=TruncDate('created_at'))
                   .values('day')
                   .annotate(vehicles=Sum('total_vehicles'))):
        vehicles_per_day[bucket['day']] = int(bucket['vehicles'] or 0)
    high_vehicles_per_day = {}
    for bucket in (
        DetectedVehicle.objects.filter(
            analysis__in=done_in_series,
            smoke_regions__severity=SEVERITY_HIGH)
        .exclude(vehicle_type=VEHICLE_UNIDENTIFIED)
        .annotate(day=TruncDate('analysis__created_at'))
        .values('day')
        .annotate(vehicles=Count('pk', distinct=True))
    ):
        high_vehicles_per_day[bucket['day']] = int(bucket['vehicles'] or 0)

    # -- per-day report buckets (1 query) --------------------------------
    per_day_reports = {}
    daily_reports = (
        owned.filter(report__isnull=False,
                     report__generated_at__gte=start,
                     report__generated_at__lt=window_end)
        .annotate(day=TruncDate('report__generated_at'))
        .values('day')
        .annotate(total=Count('pk'))
        .order_by('day')
    )
    for bucket in daily_reports:
        per_day_reports[bucket['day']] = int(bucket['total'] or 0)

    # -- window totals and their predecessors (4 queries) ----------------
    current = _window_totals(counted, window_start, window_end)
    previous = _window_totals(counted, previous_start, window_start)
    current['reports'] = _count_reports(owned, window_start, window_end)
    previous_reports = _count_reports(owned, previous_start, window_start)

    totals = {
        'analyses': current['analyses'],
        'high_severity': current['high_severity'],
        'reports': current['reports'],
        'avg_confidence': current['avg_confidence'],
        'analyses_delta_pct': _pct_delta(current['analyses'],
                                         previous['analyses']),
        'high_delta_pct': _pct_delta(current['high_severity'],
                                     previous['high_severity']),
        'reports_delta_pct': _pct_delta(current['reports'], previous_reports),
        'confidence_delta_pct': _pct_delta(current['avg_confidence'],
                                           previous['avg_confidence']),
    }

    # -- dense, zero-filled series ---------------------------------------
    detections_over_time = []
    for offset in range(days):
        day = window_start_day + timedelta(days=offset)
        detections_over_time.append({
            'date': day.isoformat(),
            'label': _day_label(day),
            'detections': vehicles_per_day.get(day, 0),
            'high': high_vehicles_per_day.get(day, 0),
        })

    sparklines = {'analyses': [], 'high': [], 'reports': [], 'confidence': []}
    for offset in range(SPARKLINE_POINTS):
        day = today - timedelta(days=SPARKLINE_POINTS - 1 - offset)
        bucket = per_day.get(day)
        sparklines['analyses'].append(int(bucket['total']) if bucket else 0)
        sparklines['high'].append(int(bucket['high']) if bucket else 0)
        sparklines['reports'].append(per_day_reports.get(day, 0))
        sparklines['confidence'].append(
            round(float(bucket['confidence']), 4)
            if bucket and bucket['confidence'] else 0.0
        )

    # -- severity distribution (1 query) ---------------------------------
    severity_counts = {level: 0 for level in SEVERITY_ORDER}
    breakdown = (
        counted.filter(created_at__gte=window_start, created_at__lt=window_end)
        .values('overall_severity')
        .annotate(total=Count('pk'))
    )
    for bucket in breakdown:
        level = bucket['overall_severity']
        if level in severity_counts:
            severity_counts[level] = int(bucket['total'] or 0)

    graded_total = sum(severity_counts.values())
    # Analyses in the window that are NOT in the donut (clean "none" runs,
    # pending/running, failed).  ``analyses`` KPI == graded + ungraded;
    # cancelled runs are in neither.
    ungraded_total = max(0, current['analyses'] - graded_total)
    percentages = _integer_percentages(severity_counts, graded_total)
    severity_distribution = [
        {
            'key': level,
            'label': SEVERITY_LABELS[level],
            'value': severity_counts[level],
            'pct': percentages[level],
            'color': SEVERITY_PALETTE[level],
        }
        for level in SEVERITY_ORDER
    ]

    # -- recent rows and the live queue (2 queries + prefetch) -----------
    recent_analyses = list(
        owned.select_related('media', 'report')
        .order_by('-created_at')[:RECENT_ANALYSES_LIMIT]
    )
    processing_queue = [
        {
            'analysis_id': str(row['analysis_id']),
            'filename': row['media__filename'],
            'status': row['status'],
            'progress': int(row['progress'] or 0),
            'stage': row['stage'] or '',
        }
        for row in owned.filter(status__in=ACTIVE_STATUSES)
        .order_by('created_at')
        .values('analysis_id', 'media__filename', 'status', 'progress', 'stage')
    ]

    return {
        'totals': totals,
        'sparklines': sparklines,
        'detections_over_time': detections_over_time,
        'severity_distribution': severity_distribution,
        'severity_total': graded_total,
        'severity_ungraded': ungraded_total,
        'recent_analyses': recent_analyses,
        'processing_queue': processing_queue,
    }


def _count_reports(queryset, start, end):
    """Reports generated for this user's analyses inside a window."""
    return queryset.filter(
        report__isnull=False,
        report__generated_at__gte=start,
        report__generated_at__lt=end,
    ).count()


def _start_of_day(day):
    """Midnight at the start of ``day``, in the active timezone."""
    from datetime import datetime, time as time_of_day

    naive = datetime.combine(day, time_of_day.min)
    if settings.USE_TZ:
        return timezone.make_aware(naive, timezone.get_current_timezone())
    return naive


# ---------------------------------------------------------------------------
# Deletion
#
# An analysis owns files in two separate trees:
#
#   MEDIA_ROOT/analyses/<analysis_id>/   preview, frames, crops, masks
#   MEDIA_ROOT/reports/<report_id>.pdf   the generated report
#
# and the only pointer to the second one is the ``GeneratedReport`` row that
# the ``AnalysisResult`` cascade destroys.  Deleting the row first and then
# calling ``delete_analysis_artifacts`` — which is what this module used to
# do — therefore reclaimed the first tree and orphaned the PDF forever
# (review finding F6).  The functions below resolve *everything* an analysis
# owns while the rows are still there; ``common.storage.delete_paths`` does
# the reclaiming afterwards.
# ---------------------------------------------------------------------------

def artifact_paths_for_analyses(analysis_ids):
    """
    Every path on disk owned by these analyses.

    One artefact directory per analysis plus one PDF per generated report.
    Directories and files are returned in a single list on purpose —
    :func:`common.storage.delete_paths` dispatches per entry, so no caller
    has to keep them apart.

    The reports app is consulted through a lazy import, matching
    :func:`generate_report`: a deployment where ``reports`` cannot be
    imported still deletes its artefact trees, and says so in the log rather
    than failing the delete.
    """
    from common.storage import analysis_artifact_dir

    ids = [analysis_id for analysis_id in (analysis_ids or ()) if analysis_id]
    if not ids:
        return []

    paths = [analysis_artifact_dir(analysis_id, create=False)
             for analysis_id in ids]

    try:
        from reports.services import report_paths_for_analyses
    except Exception:                       # noqa: BLE001 - ImportError or worse
        logger.warning(
            'reports app unavailable; %d analysis PDF(s) may be left behind '
            'on disk.', len(ids), exc_info=True,
        )
    else:
        paths.extend(report_paths_for_analyses(ids))

    return paths


def artifact_paths_for_analysis(analysis):
    """Everything one analysis owns on disk. See :func:`artifact_paths_for_analyses`."""
    return artifact_paths_for_analyses([analysis.analysis_id])


def artifact_paths_for_media(media):
    """
    Everything ``media``'s analyses own on disk.

    For the ``DELETE /api/media/{id}`` path, whose cascade
    (``UploadedMedia`` -> ``AnalysisResult`` -> ``GeneratedReport``) wipes
    out the rows that were the only record of those files.  Usage::

        leftovers = artifact_paths_for_media(media)   # before the delete
        media.delete()                                # cascade
        delete_paths(leftovers)                       # after it commits

    Deliberately *excludes* the upload's own file: that one is a Django
    ``FileField``, and its owner already deletes it through the storage API.
    """
    ids = list(
        AnalysisResult.objects.filter(media=media)
        .values_list('analysis_id', flat=True)
    )
    return artifact_paths_for_analyses(ids)


def delete_analysis(analysis):
    """
    Remove an analysis row and every file it owns — artefacts *and* its PDF.

    Order matters twice over.  The paths are resolved first, because the
    ``GeneratedReport`` row is the only thing that knows where the PDF is.
    The row goes next, inside a transaction.  The files go last, after the
    commit: if the reclaim fails we would rather leak a few megabytes than
    leave a live row pointing at bytes that are already gone, and a rollback
    must never be able to destroy data that is still referenced.
    """
    from common.storage import delete_paths

    analysis_id = analysis.analysis_id
    leftovers = artifact_paths_for_analysis(analysis)

    def drop():
        with transaction.atomic():
            analysis.delete()

    retry_on_lock(drop, f'deleting analysis {analysis_id}')
    reclaimed = delete_paths(leftovers)
    logger.info('Analysis %s deleted; reclaimed %d of %d path(s) on disk',
                analysis_id, reclaimed, len(leftovers))

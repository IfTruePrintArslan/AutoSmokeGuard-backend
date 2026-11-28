"""
Cancelling an analysis: ``POST /api/analysis/{analysis_id}/cancel``.

What has to hold, and where each property is pinned down:

* **A job that has not started is cancelled outright** and can never run
  afterwards — not from the in-process queue, not after a restart.
* **A running job stops cooperatively** at its next progress tick, from
  either channel (the in-process signal, or the database column alone for a
  request served by a different process), discards its partial artefacts,
  ends ``cancelled`` and always gives the inference lock back.
* **The API is honest and idempotent**: 404 for a run you cannot see, 409
  ``analysis_already_finished`` for one that already ended ``done`` or
  ``failed``, 200 again for one already cancelled or already stopping.
* **``cancelled`` is a first-class status** everywhere a status is
  enumerated: the history filter, the dashboard, the restart sweep, the
  report endpoint and the OpenAPI document.

The fake pipeline and the inline worker come from ``test_analysis`` (see its
module docstring); the dead-process helpers from ``test_robustness``.
"""
import threading
import time
import uuid
from pathlib import Path

import pytest
from django.urls import reverse
from django.utils import timezone

from analysis import services, worker
from analysis.models import (
    REPORT_SKIPPED,
    STATUS_CANCELLED,
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_QUEUED,
    STATUS_RUNNING,
    AnalysisResult,
    DetectedVehicle,
)
from common.storage import analysis_artifact_dir

from .test_analysis import (  # noqa: F401 - fixtures are used by name
    analyze,
    fake_mlcore,
    fake_result,
    inline_worker,
    make_analysis,
    media,
    media_factory,
)
from .test_robustness import (  # noqa: F401 - live_sibling is a fixture
    a_dead_pid,
    live_sibling,
    owner_stamp,
    sibling_stamp,
    snapshot_owned_by,
)


def cancel(client, analysis_id):
    """POST the cancel endpoint and return the response."""
    return client.post(reverse('analysis-cancel', args=[analysis_id]))


def artefacts_of(analysis_id):
    """The run's artefact directory, without creating it."""
    return analysis_artifact_dir(analysis_id, create=False)


def seed_artefacts(analysis_id):
    """Leave partial output behind, as an interrupted run would."""
    root = analysis_artifact_dir(analysis_id)
    (root / 'frames').mkdir(parents=True, exist_ok=True)
    (root / 'frames' / 'frame_000001.jpg').write_bytes(b'partial')
    (root / 'preview.jpg').write_bytes(b'partial')
    return root


@pytest.fixture
def held_submissions(monkeypatch):
    """
    Accept submissions onto "the queue" without running them.

    ``enqueue`` still performs its real ``pending -> queued`` stamp; only the
    hand-off to the pool is replaced, so the row sits ``queued`` exactly as
    it would behind a busy pool, and a test can later play the stale queue
    entry back through :func:`worker.run_analysis`.
    """
    held = []

    def hold(analysis_id):
        held.append(str(analysis_id))
        return True

    monkeypatch.setattr(worker.job_queue, '_submit', hold)
    return held


class TickingPipeline:
    """
    A fake ``analyze_media`` that works frame by frame, like the real one.

    Writes one artefact and reports progress per "frame", and calls
    ``on_tick(analysis_id, index)`` before each report so a test can make a
    cancel request land mid-run.  ``ticks`` counts the progress reports that
    returned normally — i.e. how far the run got before it was stopped.
    """

    def __init__(self, frames=12, on_tick=None, before_return=None):
        self.frames = frames
        self.on_tick = on_tick
        self.before_return = before_return
        self.calls = 0
        self.ticks = 0
        self.finished = False

    def __call__(self, media_path, output_dir, config=None, progress_cb=None):
        self.calls += 1
        root = Path(output_dir)
        analysis_id = root.name
        (root / 'frames').mkdir(parents=True, exist_ok=True)
        (root / 'preview.jpg').write_bytes(b'partial preview')
        progress_cb(5, 'loading')
        for index in range(self.frames):
            (root / 'frames' / f'frame_{index:06d}.jpg').write_bytes(b'frame')
            if self.on_tick is not None:
                self.on_tick(analysis_id, index)
            progress_cb(15 + index, 'segmenting')
            self.ticks += 1
        if self.before_return is not None:
            self.before_return(analysis_id)
        progress_cb(100, 'done')
        self.finished = True
        return fake_result()


def assert_cleanly_cancelled(analysis_id):
    """Every invariant a cancelled run leaves behind."""
    row = AnalysisResult.objects.get(pk=analysis_id)
    assert row.status == STATUS_CANCELLED
    assert row.stage == services.STAGE_CANCELLED
    assert row.error_message == ''
    assert row.end_time is not None
    assert row.cancel_requested_at is not None
    assert row.report_status == REPORT_SKIPPED
    assert row.total_vehicles == 0
    assert not DetectedVehicle.objects.filter(analysis_id=analysis_id).exists()
    assert not artefacts_of(analysis_id).exists(), 'partial artefacts survived'
    assert not worker._INFERENCE_LOCK.locked(), 'inference lock leaked'
    assert len(worker._cancel_signals) == 0, 'cancel signal leaked'
    return row


# ---------------------------------------------------------------------------
# Queued / pending: cancelled outright, never run
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_cancel_queued_job_answers_cancelled_and_it_never_runs(
        auth_client, media, fake_mlcore, held_submissions):
    """The conditional UPDATE wins against the claim; the stale entry is a no-op."""
    job_id = analyze(auth_client, media).json()['job_id']
    assert held_submissions == [job_id]
    assert AnalysisResult.objects.get(pk=job_id).status == STATUS_QUEUED

    response = cancel(auth_client, job_id)

    assert response.status_code == 200
    body = response.json()
    assert body['status'] == STATUS_CANCELLED
    assert body['stage'] == services.STAGE_CANCELLED
    assert body['cancel_requested'] is True
    assert body['ended_at'] is not None
    assert body['overall_severity'] is None
    assert body['error_message'] == ''
    # The cancel response is exactly what the next poll returns.
    assert auth_client.get(
        reverse('analysis-status', args=[job_id])).json() == body

    # The pool finally reaches the stale queue entry: _claim declines it.
    assert worker._claim(job_id) is None
    assert worker.run_analysis(job_id) is None
    assert fake_mlcore.pipeline.calls == []

    row = assert_cleanly_cancelled(job_id)
    assert row.start_time is None
    assert row.progress == 0


@pytest.mark.django_db
def test_cancel_pending_job_is_never_enqueued(auth_client, media,
                                              fake_mlcore, held_submissions):
    """A row that was created but never queued is stopped the same way."""
    analysis = make_analysis(auth_client.user, media, status=STATUS_PENDING,
                             progress=0, start_time=None, end_time=None)

    assert cancel(auth_client, analysis.analysis_id).json()['status'] == (
        STATUS_CANCELLED)
    assert worker.job_queue.enqueue(analysis.analysis_id) is False
    assert held_submissions == []
    assert fake_mlcore.pipeline.calls == []
    assert AnalysisResult.objects.get(pk=analysis.pk).status == (
        STATUS_CANCELLED)


# ---------------------------------------------------------------------------
# Running: cooperative stop
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_cancel_running_job_stops_at_the_next_tick_in_process(
        auth_client, media, fake_mlcore):
    """
    The request lands mid-run in the same process: the in-process signal stops
    the pipeline at its very next progress report, artefacts are discarded,
    the lock is released and the row ends ``cancelled``.
    """
    requested = {}

    def cancel_at_frame_three(analysis_id, index):
        if index == 3:
            # What the view does, on what would be the request thread.
            requested['outcome'] = services.cancel_analysis(analysis_id)
            row = AnalysisResult.objects.get(pk=analysis_id)
            requested['seen'] = (row.status, row.stage)

    pipeline = TickingPipeline(on_tick=cancel_at_frame_three)
    fake_mlcore.analyze_media = pipeline

    response = analyze(auth_client, media)

    assert response.status_code == 202
    job_id = response.json()['job_id']
    # The request only asked; the row stayed running until the worker acted.
    assert requested['outcome'] == services.CANCEL_REQUESTED
    assert requested['seen'] == (STATUS_RUNNING, services.STAGE_CANCELLING)
    # Stopped at the first report after the request: frames 0-2 only.
    assert pipeline.ticks == 3
    assert pipeline.finished is False
    # The synchronous 202 reports the real terminal status.
    assert response.json()['status'] == STATUS_CANCELLED

    assert_cleanly_cancelled(job_id)
    status = auth_client.get(reverse('analysis-status', args=[job_id])).json()
    assert status['status'] == STATUS_CANCELLED
    assert status['cancel_requested'] is True
    assert status['overall_severity'] is None


@pytest.mark.django_db
def test_cancel_running_job_stops_from_the_database_flag_alone(
        auth_client, media, fake_mlcore, monkeypatch):
    """
    A request served by *another* process can only write the column.  The
    run still stops, from its own poll, without the in-process signal.
    """
    monkeypatch.setattr(worker, 'CANCEL_POLL_INTERVAL', 0.0)
    signalled = []
    monkeypatch.setattr(worker, 'signal_cancel',
                        lambda analysis_id: signalled.append(analysis_id))

    def other_process_cancels(analysis_id, index):
        if index == 4:
            assert services.cancel_analysis(analysis_id) == (
                services.CANCEL_REQUESTED)

    pipeline = TickingPipeline(on_tick=other_process_cancels)
    fake_mlcore.analyze_media = pipeline

    job_id = analyze(auth_client, media).json()['job_id']

    assert signalled == [job_id]              # the shortcut went nowhere
    assert pipeline.ticks == 4
    assert pipeline.finished is False
    assert_cleanly_cancelled(job_id)


@pytest.mark.django_db
@pytest.mark.parametrize('caught_by', ['final-tick', 'persist-gate'])
def test_a_late_cancel_never_becomes_a_done_row(
        auth_client, media, fake_mlcore, monkeypatch, caught_by):
    """
    A cancel that lands from another process after the last frame must not
    produce a ``done`` row: the user was told "stopping".

    ``final-tick``: the pipeline's closing 100% report is throttle-exempt, so
    its ``UPDATE`` — which refuses a cancel-requested row — is the probe.
    ``persist-gate``: a cancel that lands after even that report is caught by
    ``_persist``'s gate, inside the transaction, before anything is written.
    """
    monkeypatch.setattr(worker, 'signal_cancel', lambda analysis_id: False)

    def cancel_from_elsewhere(analysis_id):
        AnalysisResult.objects.filter(pk=analysis_id).update(
            cancel_requested_at=timezone.now())

    pipeline = TickingPipeline(frames=2, before_return=cancel_from_elsewhere)
    fake_mlcore.analyze_media = pipeline
    if caught_by == 'persist-gate':
        # Make the 100% report miss it, as if the cancel came a moment later.
        monkeypatch.setattr(worker._ProgressReporter, '_poll',
                            lambda self: None)

    job_id = analyze(auth_client, media).json()['job_id']

    assert pipeline.finished is (caught_by == 'persist-gate')
    assert_cleanly_cancelled(job_id)


@pytest.mark.django_db
def test_cancel_while_waiting_for_the_inference_lock(
        auth_client, media, fake_mlcore, monkeypatch):
    """
    A claimed job queued behind another job's forward pass must not have to
    wait the whole pass out before it can be stopped — and must not take (or
    release) a lock it never held.
    """
    monkeypatch.setattr(worker, 'INFERENCE_LOCK_POLL_SECONDS', 0.01)
    real_claim = worker._claim

    def claim_then_cancel(analysis_id):
        claimed = real_claim(analysis_id)
        # The request lands just after the claim, before the run has even
        # registered its in-process signal: only the column can carry it.
        assert services.cancel_analysis(analysis_id) == (
            services.CANCEL_REQUESTED)
        return claimed

    monkeypatch.setattr(worker, '_claim', claim_then_cancel)

    assert worker._INFERENCE_LOCK.acquire(timeout=5)   # "another job"
    try:
        job_id = analyze(auth_client, media).json()['job_id']
        # Still held by the other job: the cancelled one never took it.
        assert worker._INFERENCE_LOCK.locked()
    finally:
        worker._INFERENCE_LOCK.release()

    assert fake_mlcore.pipeline.calls == []
    assert_cleanly_cancelled(job_id)


@pytest.mark.django_db
def test_cancel_running_job_via_the_api_reports_stopping(auth_client, media):
    """The endpoint itself, on a row a worker elsewhere is running."""
    analysis = make_analysis(auth_client.user, media, status=STATUS_RUNNING,
                             progress=37, stage='segmenting', end_time=None)

    response = cancel(auth_client, analysis.analysis_id)

    assert response.status_code == 200
    body = response.json()
    assert body['status'] == STATUS_RUNNING
    assert body['stage'] == services.STAGE_CANCELLING
    assert body['cancel_requested'] is True
    assert body['progress'] == 37
    assert body['ended_at'] is None

    # Further progress from the worker does not overwrite "cancelling" ...
    reporter = worker._ProgressReporter(analysis.analysis_id, min_interval=0,
                                        poll_interval=3600)
    with pytest.raises(worker.AnalysisCancelled):
        reporter(55, 'segmenting')
    analysis.refresh_from_db()
    assert (analysis.progress, analysis.stage) == (
        37, services.STAGE_CANCELLING)


# ---------------------------------------------------------------------------
# The progress reporter as the cancellation probe
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_reporter_in_process_signal_costs_no_query(auth_client, media,
                                                    django_assert_num_queries):
    analysis = make_analysis(auth_client.user, media, status=STATUS_RUNNING,
                             end_time=None)
    event = threading.Event()
    reporter = worker._ProgressReporter(analysis.analysis_id,
                                        cancel_event=event, min_interval=0)
    reporter(10, 'loading')
    event.set()

    with django_assert_num_queries(0):
        with pytest.raises(worker.AnalysisCancelled):
            reporter(20, 'detecting')
        with pytest.raises(worker.AnalysisCancelled):
            reporter.check_cancelled()


@pytest.mark.django_db
def test_reporter_polls_at_most_once_per_interval_while_idle(
        auth_client, media, django_assert_num_queries):
    """No new progress means no write; the cancel poll is throttled too."""
    analysis = make_analysis(auth_client.user, media, status=STATUS_RUNNING,
                             end_time=None)
    reporter = worker._ProgressReporter(analysis.analysis_id,
                                        min_interval=3600, poll_interval=3600)
    reporter(10, 'segmenting')                  # one write
    with django_assert_num_queries(0):
        for _ in range(200):
            reporter(10, 'segmenting')
            reporter.check_cancelled()
    assert (reporter.writes, reporter.polls) == (1, 0)

    # An idle run whose poll is due does find the request.
    eager = worker._ProgressReporter(analysis.analysis_id,
                                     min_interval=3600, poll_interval=0)
    eager(10, 'segmenting')
    eager(10, 'segmenting')                     # duplicate -> poll, nothing
    AnalysisResult.objects.filter(pk=analysis.pk).update(
        cancel_requested_at=timezone.now())
    with pytest.raises(worker.AnalysisCancelled):
        eager(10, 'segmenting')


@pytest.mark.django_db
def test_reporter_never_raises_for_a_run_nobody_cancelled(auth_client, media):
    """A terminal row makes the write match nothing; that is not a cancel."""
    failed = make_analysis(auth_client.user, media, status=STATUS_FAILED,
                           progress=0, stage='failed')
    reporter = worker._ProgressReporter(failed.analysis_id, min_interval=0,
                                        poll_interval=0)
    for percent in range(1, 50):
        reporter(percent, 'segmenting')
    reporter.check_cancelled()
    failed.refresh_from_db()
    assert (failed.status, failed.stage) == (STATUS_FAILED, 'failed')


def test_the_real_pipeline_lets_the_cancel_signal_through(tmp_path):
    """
    ``mlcore`` swallows every ``Exception`` a progress callback raises, by
    design.  The cancel signal is a ``BaseException`` precisely so it is not
    one of them — proven against the real ``_emit`` and the real
    ``analyze_media``, not the fake.
    """
    from mlcore import pipeline as real_pipeline

    def broken(percent, stage):
        raise ValueError('a buggy callback')

    real_pipeline._emit(broken, 5, 'loading')         # still swallowed

    def cancelled(percent, stage):
        raise worker.AnalysisCancelled('x')

    with pytest.raises(worker.AnalysisCancelled):
        real_pipeline._emit(cancelled, 5, 'loading')

    # End to end: the first report (5%, before any model is loaded) stops it.
    import cv2
    import numpy as np

    source = tmp_path / 'still.jpg'
    cv2.imwrite(str(source), np.full((32, 32, 3), 90, dtype=np.uint8))
    with pytest.raises(worker.AnalysisCancelled):
        real_pipeline.analyze_media(source, tmp_path / 'out',
                                    progress_cb=cancelled)


# ---------------------------------------------------------------------------
# The real thread pool: queued skip + cross-thread stop + lock-wait stop
# ---------------------------------------------------------------------------

def wait_for(predicate, timeout=15.0, message='condition'):
    """Poll ``predicate`` until it is truthy; fail the test on timeout."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail(f'timed out waiting for {message}')


@pytest.mark.django_db(transaction=True)
def test_cancel_on_the_real_pool_queued_waiting_and_running(
        settings, auth_client, media_factory, fake_mlcore):
    """
    Two pool threads, three jobs: one runs (holding the inference lock), one
    is claimed but waiting for the lock, one sits in the executor's queue.
    Each is cancelled over HTTP from the test thread, the way a browser would.

    Needs ``transaction=True`` so the pool threads see committed rows.
    """
    started = threading.Event()
    calls = []          # analysis ids that reached the pipeline, in order

    def endless_pipeline(media_path, output_dir, config=None,
                         progress_cb=None):
        calls.append(Path(output_dir).name)
        root = Path(output_dir)
        (root / 'frames').mkdir(parents=True, exist_ok=True)
        started.set()
        for index in range(3000):                # ~30 s cap, never reached
            (root / 'frames' / f'f{index % 5}.jpg').write_bytes(b'x')
            progress_cb(15 + index % 50, f'segmenting {index % 7}')
            time.sleep(0.01)
        return fake_result()

    fake_mlcore.analyze_media = endless_pipeline
    settings.ASG = {**settings.ASG, 'WORKER_ENABLED': True,
                    'WORKER_THREADS': 2}
    worker.job_queue.reset()

    try:
        a, b, c = (
            analyze(auth_client, media_factory(auth_client.user,
                                               filename=f'{name}.mp4'))
            .json()['job_id']
            for name in ('a', 'b', 'c')
        )
        assert started.wait(15), 'no job reached the pipeline'
        wait_for(lambda: AnalysisResult.objects.filter(
            pk__in=[a, b], status=STATUS_RUNNING).count() == 2,
            message='both pool threads to claim a job')
        assert AnalysisResult.objects.get(pk=c).status == STATUS_QUEUED
        # Whichever of the first two won the inference lock is running; the
        # other is parked on the lock.
        runner = calls[0]
        assert runner in (a, b)
        waiter = b if runner == a else a

        # Still in the executor's queue -> cancelled outright.
        assert cancel(auth_client, c).json()['status'] == STATUS_CANCELLED

        # Claimed, blocked on the inference lock -> stops while waiting.
        stopping = cancel(auth_client, waiter).json()
        assert (stopping['status'], stopping['cancel_requested']) == (
            STATUS_RUNNING, True)
        wait_for(lambda: AnalysisResult.objects.get(pk=waiter).status
                 == STATUS_CANCELLED, timeout=5,
                 message='the waiting job to stop')

        # Mid-pipeline on another thread -> stops within a tick or two.
        clicked = time.monotonic()
        assert cancel(auth_client, runner).json()['stage'] in (
            services.STAGE_CANCELLING, services.STAGE_CANCELLED)
        wait_for(lambda: AnalysisResult.objects.get(pk=runner).status
                 == STATUS_CANCELLED, timeout=5,
                 message='the running job to stop')
        assert time.monotonic() - clicked < 5

        assert worker.job_queue.wait(timeout=30), 'pool did not drain'
        assert calls == [runner], 'only the running job reached the pipeline'
        for job_id in (a, b, c):
            assert_cleanly_cancelled(job_id)
    finally:
        worker.job_queue.reset()


# ---------------------------------------------------------------------------
# API contract: 404 / 409 / idempotency / admin
# ---------------------------------------------------------------------------

@pytest.mark.django_db
@pytest.mark.parametrize('status', [STATUS_DONE, STATUS_FAILED])
def test_cancel_a_finished_run_is_409(auth_client, media, status):
    analysis = make_analysis(auth_client.user, media, status=status)

    response = cancel(auth_client, analysis.analysis_id)

    assert response.status_code == 409
    body = response.json()
    assert body['code'] == 'analysis_already_finished'
    assert body['status'] == status
    assert body['analysis_id'] == str(analysis.analysis_id)
    assert set(body) >= {'detail', 'code', 'errors'}
    analysis.refresh_from_db()
    assert analysis.status == status
    assert analysis.cancel_requested_at is None


@pytest.mark.django_db
def test_cancel_someone_elses_or_a_missing_run_is_404(auth_client, media,
                                                      user_factory,
                                                      media_factory):
    stranger = user_factory()
    theirs = make_analysis(stranger, media_factory(stranger),
                           status=STATUS_QUEUED, end_time=None)

    for target in (theirs.analysis_id, uuid.uuid4()):
        response = cancel(auth_client, target)
        assert response.status_code == 404
        assert response.json()['code'] == 'analysis_not_found'

    theirs.refresh_from_db()
    assert theirs.status == STATUS_QUEUED
    assert theirs.cancel_requested_at is None


@pytest.mark.django_db
def test_cancel_requires_authentication(api, auth_client, media):
    analysis = make_analysis(auth_client.user, media, status=STATUS_QUEUED,
                             end_time=None)
    assert cancel(api, analysis.analysis_id).status_code == 401
    assert AnalysisResult.objects.get(pk=analysis.pk).status == STATUS_QUEUED


@pytest.mark.django_db
def test_an_admin_may_cancel_any_run(auth_client, media, admin_client):
    """Same widening as status/detail/delete: support work on one object."""
    analysis = make_analysis(auth_client.user, media, status=STATUS_QUEUED,
                             end_time=None)
    response = cancel(admin_client, analysis.analysis_id)
    assert response.status_code == 200
    assert response.json()['status'] == STATUS_CANCELLED


@pytest.mark.django_db
def test_cancel_is_idempotent(auth_client, media, media_factory):
    queued = make_analysis(auth_client.user, media, status=STATUS_QUEUED,
                           end_time=None)
    first = cancel(auth_client, queued.analysis_id)
    second = cancel(auth_client, queued.analysis_id)
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()

    running = make_analysis(auth_client.user, media_factory(auth_client.user),
                            status=STATUS_RUNNING, end_time=None)
    cancel(auth_client, running.analysis_id)
    asked_at = AnalysisResult.objects.get(pk=running.pk).cancel_requested_at
    again = cancel(auth_client, running.analysis_id)
    assert again.status_code == 200
    assert again.json()['stage'] == services.STAGE_CANCELLING
    # The first request is the one on record.
    assert AnalysisResult.objects.get(
        pk=running.pk).cancel_requested_at == asked_at


# ---------------------------------------------------------------------------
# After cancelling: run again, report, delete
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_run_again_after_cancel(auth_client, media, fake_mlcore, monkeypatch):
    """A cancelled run does not block a fresh one, just like a failed run."""
    real_run_analysis = worker.run_analysis
    monkeypatch.setattr(worker, 'run_analysis', lambda analysis_id: None)
    first = analyze(auth_client, media).json()['job_id']
    assert AnalysisResult.objects.get(pk=first).status == STATUS_QUEUED
    assert cancel(auth_client, first).json()['status'] == STATUS_CANCELLED

    # "Run again" is POST /api/analyze for the same media; let it run inline.
    monkeypatch.setattr(worker, 'run_analysis', real_run_analysis)
    rerun = analyze(auth_client, media)

    assert rerun.status_code == 202
    second = rerun.json()['job_id']
    assert second != first
    assert AnalysisResult.objects.get(pk=second).status == STATUS_DONE
    assert AnalysisResult.objects.get(pk=first).status == STATUS_CANCELLED
    assert len(fake_mlcore.pipeline.calls) == 1


@pytest.mark.django_db
def test_run_again_after_a_running_cancel(auth_client, media, fake_mlcore):
    def cancel_immediately(analysis_id, index):
        services.cancel_analysis(analysis_id)

    fake_mlcore.analyze_media = TickingPipeline(on_tick=cancel_immediately)
    first = analyze(auth_client, media).json()['job_id']
    assert_cleanly_cancelled(first)

    fake_mlcore.analyze_media = TickingPipeline()
    rerun = analyze(auth_client, media)
    assert rerun.status_code == 202
    assert rerun.json()['status'] == STATUS_DONE


@pytest.mark.django_db
def test_a_cancelled_run_has_no_report_and_can_be_deleted(auth_client,
                                                          media):
    analysis = make_analysis(auth_client.user, media, status=STATUS_QUEUED,
                             end_time=None)
    cancel(auth_client, analysis.analysis_id)

    detail = auth_client.get(
        reverse('analysis-detail', args=[analysis.analysis_id])).json()
    assert detail['status'] == STATUS_CANCELLED
    assert detail['report_status'] == REPORT_SKIPPED
    assert detail['overall_severity'] is None

    report = auth_client.post(
        reverse('analysis-report', args=[analysis.analysis_id]))
    assert report.status_code == 409
    assert report.json()['code'] == 'report_not_ready'

    deleted = auth_client.delete(
        reverse('analysis-detail', args=[analysis.analysis_id]))
    assert deleted.status_code == 204


# ---------------------------------------------------------------------------
# Restart recovery
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_sweep_never_adopts_or_fails_a_cancelled_row(auth_client, media,
                                                     media_factory,
                                                     fake_mlcore):
    """
    Cancelled rows are terminal: whatever process they were stamped with,
    the sweep does not select them, so a job cancelled while queued stays
    cancelled across any number of restarts.
    """
    dead = snapshot_owned_by(owner_stamp(pid=a_dead_pid()))
    was_queued = make_analysis(
        auth_client.user, media, status=STATUS_CANCELLED,
        stage=services.STAGE_CANCELLED, settings_snapshot=dead,
        cancel_requested_at=timezone.now(), start_time=None)
    was_running = make_analysis(
        auth_client.user, media_factory(auth_client.user),
        status=STATUS_CANCELLED, stage=services.STAGE_CANCELLED,
        settings_snapshot=dead, cancel_requested_at=timezone.now())

    sweep = worker.recover_interrupted_jobs()

    assert sweep == worker.RecoverySweep(failed=0, adopted=(), left_alone=0,
                                         cancelled=0)
    for row in (was_queued, was_running):
        before = (row.status, row.stage, row.end_time, row.settings_snapshot)
        row.refresh_from_db()
        assert (row.status, row.stage, row.end_time,
                row.settings_snapshot) == before
    assert fake_mlcore.pipeline.calls == []


@pytest.mark.django_db
def test_sweep_finishes_a_dead_runs_requested_cancel_as_cancelled(
        auth_client, media, media_factory):
    """
    The user asked to stop it and then its process died: that is a cancel,
    not an "interrupted by server restart" failure.  A dead run nobody
    cancelled is still failed exactly as before.
    """
    dead = snapshot_owned_by(owner_stamp(pid=a_dead_pid()))
    asked = make_analysis(auth_client.user, media, status=STATUS_RUNNING,
                          stage=services.STAGE_CANCELLING, end_time=None,
                          progress=40, total_vehicles=0, total_smoke=0,
                          overall_severity='', settings_snapshot=dead,
                          cancel_requested_at=timezone.now())
    seed_artefacts(asked.analysis_id)
    interrupted = make_analysis(
        auth_client.user, media_factory(auth_client.user),
        status=STATUS_RUNNING, end_time=None, settings_snapshot=dead)
    seed_artefacts(interrupted.analysis_id)

    sweep = worker.recover_interrupted_jobs()

    assert sweep == worker.RecoverySweep(failed=1, adopted=(), left_alone=0,
                                         cancelled=1)
    assert_cleanly_cancelled(asked.analysis_id)
    interrupted.refresh_from_db()
    assert interrupted.status == STATUS_FAILED
    assert interrupted.error_message == worker.INTERRUPTED_MESSAGE
    # Failures keep their partial artefacts, as they always have.
    assert artefacts_of(interrupted.analysis_id).exists()


@pytest.mark.django_db
def test_sweep_leaves_a_live_owners_cancelling_run_to_its_owner(
        auth_client, media, live_sibling):
    """A live owner will see the column itself; the sweep must not race it."""
    live = snapshot_owned_by(sibling_stamp(live_sibling))
    stopping = make_analysis(auth_client.user, media, status=STATUS_RUNNING,
                             stage=services.STAGE_CANCELLING, end_time=None,
                             settings_snapshot=live,
                             cancel_requested_at=timezone.now())

    sweep = worker.recover_interrupted_jobs()

    assert (sweep.left_alone, sweep.cancelled, sweep.failed) == (1, 0, 0)
    stopping.refresh_from_db()
    assert stopping.status == STATUS_RUNNING


# ---------------------------------------------------------------------------
# Everywhere a status is enumerated
# ---------------------------------------------------------------------------

def ids_in(response):
    assert response.status_code == 200, response.content
    return [row['analysis_id'] for row in response.json()['results']]


@pytest.mark.django_db
def test_history_and_list_filter_on_cancelled(auth_client, media_factory):
    user = auth_client.user
    done = make_analysis(user, media_factory(user), status=STATUS_DONE)
    failed = make_analysis(user, media_factory(user), status=STATUS_FAILED,
                           overall_severity='')
    cancelled = make_analysis(user, media_factory(user),
                              status=STATUS_CANCELLED, overall_severity='',
                              cancel_requested_at=timezone.now())

    for name in ('analysis-history', 'analysis-list'):
        only_cancelled = auth_client.get(reverse(name),
                                         {'status': 'cancelled'})
        assert ids_in(only_cancelled) == [str(cancelled.analysis_id)]
        row = only_cancelled.json()['results'][0]
        assert row['status'] == STATUS_CANCELLED
        assert row['overall_severity'] is None

        only_failed = auth_client.get(reverse(name), {'status': 'failed'})
        assert ids_in(only_failed) == [str(failed.analysis_id)]
        everything = auth_client.get(reverse(name))
        assert set(ids_in(everything)) == {
            str(done.analysis_id), str(failed.analysis_id),
            str(cancelled.analysis_id)}

    bogus = auth_client.get(reverse('analysis-history'),
                            {'status': 'canceled'})       # US spelling
    assert bogus.status_code == 400


@pytest.mark.django_db
def test_dashboard_leaves_cancelled_runs_out_of_the_statistics(
        auth_client, media_factory):
    user = auth_client.user
    now = timezone.now()
    make_analysis(user, media_factory(user), overall_severity='high',
                  created_at=now)
    make_analysis(user, media_factory(user), status=STATUS_FAILED,
                  overall_severity='', created_at=now)
    cancelled = make_analysis(user, media_factory(user),
                              status=STATUS_CANCELLED, overall_severity='',
                              avg_confidence=0.99, created_at=now,
                              cancel_requested_at=now)
    stopping = make_analysis(
        user, media_factory(user, filename='stopping.mp4'),
        status=STATUS_RUNNING, stage=services.STAGE_CANCELLING,
        overall_severity='', avg_confidence=0.0, end_time=None,
        created_at=now, cancel_requested_at=now)

    body = auth_client.get(reverse('dashboard-stats')).json()

    # done + failed + the still-running one; the cancelled run is not work
    # the user wants counted (it would double-count with its "Run again").
    assert body['totals']['analyses'] == 3
    assert body['sparklines']['analyses'][-1] == 3
    assert body['severity_total'] == 1
    assert body['severity_ungraded'] == 2
    assert body['totals']['avg_confidence'] == pytest.approx(0.8)
    # Still visible as recent activity, with its own status ...
    recent = {row['analysis_id']: row['status']
              for row in body['recent_analyses']}
    assert recent[str(cancelled.analysis_id)] == STATUS_CANCELLED
    # ... but never in the live queue; a stopping run is, labelled so.
    queue = body['processing_queue']
    assert [item['analysis_id'] for item in queue] == [
        str(stopping.analysis_id)]
    assert queue[0]['stage'] == services.STAGE_CANCELLING


@pytest.mark.django_db
def test_openapi_documents_the_endpoint_and_the_status(api):
    import json

    schema = json.loads(api.get('/api/schema/?format=json').content)

    operation = schema['paths']['/api/analysis/{analysis_id}/cancel']['post']
    assert set(operation['responses']) == {'200', '404', '409'}
    assert 'requestBody' not in operation

    enums = [component.get('enum') or []
             for component in schema['components']['schemas'].values()]
    status_enums = [values for values in enums if 'running' in values]
    assert status_enums, 'no analysis status enum in the schema'
    for values in status_enums:
        assert set(values) >= {'pending', 'queued', 'running', 'done',
                               'failed', 'cancelled'}

    status_props = schema['components']['schemas']['Status']['properties']
    assert status_props['cancel_requested']['type'] == 'boolean'


@pytest.mark.django_db
def test_cancelled_is_terminal_on_the_model():
    row = AnalysisResult(status=STATUS_CANCELLED)
    assert row.is_terminal is True
    assert row.is_active is False
    assert STATUS_CANCELLED not in services.ACTIVE_STATUSES


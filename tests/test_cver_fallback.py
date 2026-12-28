"""The sources below the smoke map: when DB-Net cannot run -- and for every still image -- the shipped path does.

These runs ask for the DB-Net path (``smoke_source="cver"``), which is what takes over
when the smoke map is not available; ``test_smoke_map_gate.py`` covers that step.

``analyze_media(...)["smoke_source"]`` records the decision, like ``plate_run``
does for plates:

* ``dbnet_confirmed``: a video, DB-Net regions confirmed by the SmokeUNet;
* ``still_image``: a single image always keeps the exhaust-ROI SmokeUNet path
  (the DB-Net path's evidence is multi-frame confirmation and has no
  validation on stills);
* ``fallback``: DB-Net weights missing, failing their sha256 pin or not
  loadable -- every media uses the shipped path, with the reason;
* ``off``: ``smoke_source="unet"``.

A fallback must give exactly the shipped result.  The real SmokeUNet runs on
CPU; vehicle boxes come from the parity fixture so the tests do not depend on
the detector.
"""
import hashlib
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from mlcore import dbnet
from mlcore import pipeline as P
from mlcore.config import DBNET_SHA256, DBNET_WEIGHTS, SAMPLE_MEDIA_DIR, MLConfig
from mlcore.smoke_cver import STATUS_READY

from .test_cver_parity import SPEC, _detections, platform_expected

BACKEND = Path(__file__).resolve().parent.parent
TRUCK = 'sample_truck_smoking.mp4'


@pytest.fixture(autouse=True)
def fresh_dbnet_cache():
    dbnet.clear_cache()
    yield
    dbnet.clear_cache()


def cfg(**overrides):
    return MLConfig(**{'device': 'cpu', 'plate_enabled': False, 'smoke_source': 'cver', **overrides}).validate()


def sample(name):
    path = Path(SAMPLE_MEDIA_DIR) / name
    if not path.is_file():
        pytest.skip(f'{name} is not in sample_media/')
    return path


def smoke_view(result):
    return (result['total_vehicles'], result['total_smoke'], result['severity_counts'],
            result['overall_severity'], result['vehicles'])


def must_not_run(*_args, **_kwargs):
    raise AssertionError('the DB-Net path must not be used here')


# --------------------------------------------------------------------------- #
# the gate
# --------------------------------------------------------------------------- #
def test_missing_weights_fall_back_with_a_reason(tmp_path):
    gate = P._smoke_gate(cfg(dbnet_weights=str(tmp_path / 'Coarse2fine.pth')), 'video')
    assert not gate.ready
    assert gate.as_result() == {
        'status': 'fallback', 'detector': 'smokeunet_exhaust_roi',
        'reason': 'DB-Net weights not found (Coarse2fine.pth); fetch them with: python tools/fetch_dbnet.py',
        'dbnet_stride': None,
    }


def test_weights_failing_the_sha256_pin_fall_back(tmp_path):
    bad = tmp_path / 'Coarse2fine.pth'
    bad.write_bytes(b'\0' * 4096)
    gate = P._smoke_gate(cfg(dbnet_weights=str(bad)), 'video')
    assert gate.status == 'fallback' and not gate.ready
    assert gate.reason.startswith('DB-Net weights failed the sha256 check')


_UNPICKLED = []


def _side_effect():
    _UNPICKLED.append(True)
    return {}


class _CodeInThePickle:
    def __reduce__(self):
        return (_side_effect, ())


@pytest.mark.parametrize('content', ['code', 'wrong_tensors'])
def test_a_file_matching_the_pin_is_still_loaded_tensors_only_and_strictly(tmp_path, monkeypatch, content):
    path = tmp_path / 'Coarse2fine.pth'
    torch.save({'scores1.weight': _CodeInThePickle()} if content == 'code' else {'x': torch.zeros(2)}, path)
    # pretend this file is the pinned one: the loader itself must still refuse it
    monkeypatch.setattr(P, 'DBNET_SHA256', hashlib.sha256(path.read_bytes()).hexdigest())
    gate = P._smoke_gate(cfg(dbnet_weights=str(path)), 'video')
    assert gate.status == 'fallback'
    assert gate.reason.startswith('DB-Net weights could not be loaded')
    assert _UNPICKLED == [], 'weights_only=True must never run code from the checkpoint'


def test_smoke_source_unet_switches_the_new_path_off(monkeypatch):
    monkeypatch.setattr(dbnet, 'load_dbnet', must_not_run)
    gate = P._smoke_gate(cfg(smoke_source='unet'), 'video')
    assert gate.as_result()['status'] == 'off' and not gate.ready


def test_stills_never_load_dbnet(monkeypatch):
    monkeypatch.setattr(dbnet, 'load_dbnet', must_not_run)
    gate = P._smoke_gate(cfg(), 'image')
    assert gate.as_result() == {
        'status': 'still_image', 'detector': 'smokeunet_exhaust_roi',
        'reason': P.SMOKE_REASON_STILL, 'dbnet_stride': None,
    }
    assert 'multi-frame' in gate.reason and 'no validation on stills' in gate.reason


def test_a_gate_failure_is_a_fallback_not_a_crash(monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError('mps went away')

    monkeypatch.setattr(dbnet, 'load_dbnet', broken)
    gate = P._smoke_gate(cfg(), 'video')
    assert gate.status == 'fallback' and gate.reason == 'DB-Net check failed (RuntimeError)'


# --------------------------------------------------------------------------- #
# whole analyses
# --------------------------------------------------------------------------- #
def scripted_detections(monkeypatch):
    stream = iter(_detections(SPEC['videos'][TRUCK]))
    monkeypatch.setattr(P.VehicleDetector, 'detect', lambda self, frame, conf=None: next(stream))


def test_a_fallback_video_gets_exactly_the_shipped_result(monkeypatch, tmp_path):
    video = sample(TRUCK)
    monkeypatch.setattr(P, '_use_dbnet', must_not_run)

    scripted_detections(monkeypatch)
    fallback = P.analyze_media(video, tmp_path / 'fallback', cfg(dbnet_weights=str(tmp_path / 'missing.pth')))
    scripted_detections(monkeypatch)
    shipped = P.analyze_media(video, tmp_path / 'shipped', cfg(smoke_source='unet'))

    assert smoke_view(fallback) == smoke_view(shipped)
    assert fallback['smoke_source']['status'] == 'fallback'
    assert 'not found' in fallback['smoke_source']['reason']
    assert shipped['smoke_source']['status'] == 'off'


@pytest.mark.parametrize('image', ['sample_bus_smoking.jpg', 'sample_street_clean.jpg'])
def test_still_images_get_the_shipped_result_even_with_dbnet_ready(monkeypatch, tmp_path, image):
    path = sample(image)
    monkeypatch.setattr(dbnet, 'load_dbnet', must_not_run)
    monkeypatch.setattr(P, '_use_dbnet', must_not_run)

    still = P.analyze_media(path, tmp_path / 'still', cfg())
    shipped = P.analyze_media(path, tmp_path / 'shipped', cfg(smoke_source='unet'))

    assert smoke_view(still) == smoke_view(shipped)
    assert still['smoke_source']['status'] == 'still_image'


def test_warmup_reports_the_video_smoke_source(monkeypatch, tmp_path):
    monkeypatch.setattr(P.VehicleDetector, 'warmup', lambda self: True)
    info = P.warmup(cfg(dbnet_weights=str(tmp_path / 'missing.pth')))
    assert info['smoke_source']['status'] == 'fallback'


# --------------------------------------------------------------------------- #
# no onnxruntime: plates are unavailable, the smoke path is not affected
# --------------------------------------------------------------------------- #
PROBE = (
    "import sys\n"
    "sys.modules['onnxruntime'] = None  # as if it were not installed\n"
    "from mlcore.plates.runtime import plate_runtime_status\n"
    "from mlcore.smoke_cver import status_lines\n"
    "print(status_lines()[0])\n"
    "print(plate_runtime_status().reason)\n"
)


def run_probe(**env):
    merged = {**os.environ, 'PYTHONPATH': str(BACKEND), 'ASG_FORCE_CPU': '1', 'ASG_SMOKE_SOURCE': 'cver', **env}
    done = subprocess.run([sys.executable, '-c', PROBE], cwd=BACKEND, env=merged, capture_output=True,
                          text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip().splitlines()


def test_without_onnxruntime_the_dbnet_path_still_runs():
    if not dbnet.dbnet_status(DBNET_WEIGHTS, DBNET_SHA256)[0]:
        pytest.skip('DB-Net weights are not on disk (python tools/fetch_dbnet.py)')
    smoke, plates = run_probe()
    assert smoke == STATUS_READY
    assert plates == 'onnxruntime is not installed'


def test_without_onnxruntime_or_weights_the_fallback_is_reported(tmp_path):
    smoke, plates = run_probe(ASG_DBNET_WEIGHTS=str(tmp_path / 'missing.pth'))
    assert smoke.startswith('smoke detector: SmokeUNet exhaust ROI (fallback: DB-Net weights not found')
    assert plates == 'onnxruntime is not installed'


def test_no_weights_path_is_not_the_file_none(tmp_path):
    from mlcore.config import DBNET_WEIGHTS as DEFAULT

    assert MLConfig(dbnet_weights=None).validate().dbnet_weights == str(DEFAULT)
    assert dbnet.dbnet_status(None, DBNET_SHA256) == (False, 'no DB-Net weights path configured')
    assert dbnet.load_dbnet('', DBNET_SHA256, torch.device('cpu')) == (None, 'no DB-Net weights path configured')


def test_the_checked_bytes_are_the_loaded_bytes(tmp_path, monkeypatch):
    import io

    path = tmp_path / 'Coarse2fine.pth'
    path.write_bytes(b'not really a checkpoint')
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = []

    def spy(source, **kwargs):
        loaded.append((source, kwargs))
        raise RuntimeError('stop here')

    monkeypatch.setattr(dbnet.torch, 'load', spy)
    net, reason = dbnet.load_dbnet(path, sha, torch.device('cpu'))
    assert net is None and reason == 'DB-Net weights could not be loaded (RuntimeError)'
    ((source, kwargs),) = loaded
    assert isinstance(source, io.BytesIO) and source.getvalue() == b'not really a checkpoint'
    assert kwargs['weights_only'] is True


def test_without_the_smoke_unet_checkpoint_there_is_no_dbnet_path(monkeypatch):
    monkeypatch.setattr(dbnet, 'load_dbnet', must_not_run)
    monkeypatch.setattr(P.SmokeSegmenter, 'resolved_mode', lambda self: 'classical')
    gate = P._smoke_gate(cfg(), 'video')
    assert gate.status == 'fallback' and not gate.ready
    assert gate.reason.startswith('SmokeUNet checkpoint unavailable (segmenter: classical)')


# --------------------------------------------------------------------------- #
# DB-Net failing during a run (GPU out of memory, driver reset, ...)
# --------------------------------------------------------------------------- #
def recorded_gate(monkeypatch, video, fail_from):
    """A ready gate replaying the parity grids, raising from sampled frame *fail_from* on."""
    from .test_cver_parity import _frames as decode

    with np.load(Path(__file__).parent / 'fixtures' / 'cver' / 'grids.npz') as data:
        grids = data[Path(video).stem].astype(np.float32)
    by_frame = {raw.tobytes(): seq for seq, (_fi, _ts, raw) in enumerate(decode(video, cfg()))}

    def grid_fn(raw):
        seq = by_frame[raw.tobytes()]
        if seq >= fail_from:
            raise RuntimeError('MPS backend out of memory')
        return grids[seq]

    gate = P._SmokeGate(P.SMOKE_STATUS_DBNET, '', 1, 'cpu', grid_fn)
    monkeypatch.setattr(P, '_smoke_gate', lambda _cfg, kind, planned=None, failure=None: gate)


@pytest.mark.parametrize('fail_from', [0, 10], ids=['every-frame', 'mid-run'])
def test_a_dbnet_failure_during_the_run_keeps_the_vehicles_and_falls_back(monkeypatch, tmp_path, caplog,
                                                                         fail_from):
    video = sample(TRUCK)
    frames = SPEC['videos'][TRUCK]['frames']
    recorded_gate(monkeypatch, video, fail_from)
    scripted_detections(monkeypatch)
    with caplog.at_level('WARNING', logger='asg.ml'):
        result = P.analyze_media(video, tmp_path / 'run', cfg())

    assert result['frames_processed'] == len(frames)
    assert result['total_vehicles'] == sum(n for _fi, n in frames)
    assert result['total_smoke'] > 0
    source = result['smoke_source']
    assert source['status'] == 'fallback' and source['detector'] == 'smokeunet_exhaust_roi'
    assert 'RuntimeError' in source['reason'] and f'at frame {frames[fail_from][0]};' in source['reason']
    assert '/' not in source['reason']
    if fail_from == 0:
        assert source['reason'].endswith('it was the first frame, so the whole run used the SmokeUNet '
                                         'exhaust-ROI path')
        assert 'earlier' not in source['reason']
    else:
        assert source['reason'].endswith(f'the {fail_from} earlier frames DB-Net')
    failures = [r for r in caplog.records if 'Smoke source (DB-Net) failed' in r.getMessage()]
    assert len(failures) == 1 and failures[0].exc_info

    if fail_from == 0:
        # every frame went the shipped way: exactly the shipped result
        monkeypatch.undo()
        scripted_detections(monkeypatch)
        shipped = P.analyze_media(video, tmp_path / 'shipped', cfg(smoke_source='unet'))
        assert smoke_view(result) == smoke_view(shipped)


# --------------------------------------------------------------------------- #
# videos with a single sampled frame take the still-image path
# --------------------------------------------------------------------------- #
def short_clip(tmp_path, frames):
    """The first *frames* frames of the truck sample, re-encoded."""
    import cv2

    cap = cv2.VideoCapture(str(sample(TRUCK)))
    out = tmp_path / 'short.mp4'
    writer = None
    for _ in range(frames):
        ok, frame = cap.read()
        assert ok
        if writer is None:
            writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*'mp4v'), 20.0,
                                     (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    writer.release()
    cap.release()
    return out


def first_frame_detections(monkeypatch):
    first = _detections(SPEC['videos'][TRUCK])[0]
    monkeypatch.setattr(P.VehicleDetector, 'detect', lambda self, frame, conf=None: [dict(d) for d in first])


def test_a_video_probed_as_one_sampled_frame_takes_the_still_path(monkeypatch, tmp_path):
    clip = short_clip(tmp_path, 4)                    # 4 frames at sample rate 5 -> frame 0 only
    monkeypatch.setattr(dbnet, 'load_dbnet', must_not_run)
    monkeypatch.setattr(P, '_use_dbnet', must_not_run)
    first_frame_detections(monkeypatch)
    result = P.analyze_media(clip, tmp_path / 'out', cfg())
    assert result['frames_processed'] == 1
    assert result['smoke_source'] == {'status': 'still_image', 'detector': 'smokeunet_exhaust_roi',
                                      'reason': P.SMOKE_REASON_SINGLE_FRAME, 'dbnet_stride': None}


def test_a_video_that_turns_out_to_have_one_frame_is_redone_on_the_still_path(monkeypatch, tmp_path):
    clip = short_clip(tmp_path, 4)
    first_frame_detections(monkeypatch)
    with np.load(Path(__file__).parent / 'fixtures' / 'cver' / 'grids.npz') as data:
        grid0 = data[Path(TRUCK).stem][0].astype(np.float32)
    used = []
    ready = P._SmokeGate(P.SMOKE_STATUS_DBNET, '', 1, 'cpu', lambda raw: used.append(1) or grid0)
    real_gate = P._smoke_gate
    # the probe "cannot tell" how many frames there are, so the run starts on DB-Net
    monkeypatch.setattr(P, '_planned_frames', lambda probe, c: None)
    monkeypatch.setattr(P, '_smoke_gate',
                        lambda c, kind, planned=None, *failure: (
                            ready if planned is None else real_gate(c, kind, planned, *failure)))
    progress = []
    result = P.analyze_media(clip, tmp_path / 'out', cfg(), progress_cb=lambda p, s: progress.append(p))

    assert used, 'the first pass ran on DB-Net'
    assert result['smoke_source']['status'] == 'still_image'
    assert result['smoke_source']['reason'] == P.SMOKE_REASON_SINGLE_FRAME
    assert progress == sorted(progress) and progress[-1] == 100
    # nothing from the discarded DB-Net pass is left on disk
    written = {v['smoke']['mask_path'] for v in result['vehicles'] if v['smoke'] and v['smoke']['mask_path']}
    on_disk = {f'masks/{p.name}' for p in (tmp_path / 'out' / 'masks').iterdir()}
    assert on_disk == written

    monkeypatch.undo()
    first_frame_detections(monkeypatch)
    shipped = P.analyze_media(clip, tmp_path / 'shipped', cfg(smoke_source='unet'))
    assert smoke_view(result) == smoke_view(shipped)


def test_a_dbnet_run_with_no_processed_frame_says_so(monkeypatch, tmp_path):
    video = sample(TRUCK)
    recorded_gate(monkeypatch, video, fail_from=99)
    monkeypatch.setattr(P, 'iter_frames', lambda *a, **k: iter(()))
    result = P.analyze_media(video, tmp_path / 'out', cfg())
    assert result['frames_processed'] == 0
    assert result['smoke_source'] == {'status': 'fallback', 'detector': 'none',
                                      'reason': P.SMOKE_REASON_NO_FRAMES, 'dbnet_stride': None}


def test_a_probe_that_under_reports_the_frames_still_gets_dbnet(monkeypatch, tmp_path):
    """The container claims one sampled frame, the decoder yields 24: redo without the probe."""
    from .test_cver_parity import _frames as decode

    video = sample(TRUCK)
    spec = SPEC['videos'][TRUCK]
    with np.load(Path(__file__).parent / 'fixtures' / 'cver' / 'grids.npz') as data:
        grids = data[Path(TRUCK).stem].astype(np.float32)
    decoded = decode(video, cfg())
    seq_of = {raw.tobytes(): seq for seq, (_fi, _ts, raw) in enumerate(decoded)}
    working_seq = {}
    dets = _detections(spec)
    from mlcore.preprocess import enhance

    for seq, (_fi, _ts, raw) in enumerate(decoded):
        working_seq[enhance(raw).tobytes()] = seq
    monkeypatch.setattr(P.VehicleDetector, 'detect',
                        lambda self, frame, conf=None: [dict(d) for d in dets[working_seq[frame.tobytes()]]])
    ready = P._SmokeGate(P.SMOKE_STATUS_DBNET, '', 1, 'cpu', lambda raw: grids[seq_of[raw.tobytes()]])
    real_gate = P._smoke_gate
    monkeypatch.setattr(P, '_planned_frames', lambda probe, c: 1)
    monkeypatch.setattr(P, '_smoke_gate',
                        lambda c, kind, planned=None, *failure: (
                            ready if planned is None else real_gate(c, kind, planned, *failure)))
    progress = []
    result = P.analyze_media(video, tmp_path / 'out', cfg(), progress_cb=lambda p, s: progress.append(p))

    assert result['frames_processed'] == len(spec['frames'])
    assert result['smoke_source']['status'] == 'dbnet_confirmed'
    # the offline replay's count, with this platform's borderline confirmations (test_cver_parity)
    assert result['total_smoke'] == sum(len(c) for c in platform_expected(TRUCK, '1'))
    assert progress == sorted(progress) and progress[-1] == 100
    written = {v['smoke']['mask_path'] for v in result['vehicles'] if v['smoke'] and v['smoke']['mask_path']}
    assert {f'masks/{p.name}' for p in (tmp_path / 'out' / 'masks').iterdir()} == written
    crops = {v['crop_path'] for v in result['vehicles'] if v['crop_path']}
    assert {f'crops/{p.name}' for p in (tmp_path / 'out' / 'crops').iterdir()} == crops


class _BrokenNet(torch.nn.Module):
    def forward(self, x):
        raise RuntimeError('MPS backend out of memory')


def test_the_dbnet_path_never_takes_the_classical_fallback(monkeypatch):
    from mlcore.segmenter import SmokeSegmenter

    seg = SmokeSegmenter(cfg())
    monkeypatch.setattr(seg, '_ensure_net', lambda: _BrokenNet())
    crop = np.full((40, 60, 3), 90, np.uint8)
    (mask, _conf), = seg.segment_many([crop])                 # shipped path: classical fallback
    assert mask.shape == (40, 60)
    with pytest.raises(RuntimeError, match='out of memory'):
        seg.segment_many([crop], fallback=False)
    monkeypatch.setattr(seg, '_ensure_net', lambda: None)
    with pytest.raises(RuntimeError, match='checkpoint unavailable'):
        seg.segment_many([crop], fallback=False)


def test_a_smoke_unet_failure_on_the_dbnet_path_falls_back_for_the_run(monkeypatch, tmp_path):
    from mlcore.segmenter import SmokeSegmenter

    video = sample(TRUCK)
    recorded_gate(monkeypatch, video, fail_from=99)            # DB-Net itself never fails
    scripted_detections(monkeypatch)
    real = SmokeSegmenter.segment_many

    def segment_many(self, rois, *, fallback=True):
        if not fallback:
            raise RuntimeError('SmokeUNet batch failed')
        return real(self, rois, fallback=fallback)

    monkeypatch.setattr(SmokeSegmenter, 'segment_many', segment_many)
    result = P.analyze_media(video, tmp_path / 'out', cfg())
    assert result['total_vehicles'] == sum(n for _fi, n in SPEC['videos'][TRUCK]['frames'])
    assert result['smoke_source']['status'] == 'fallback'
    assert 'RuntimeError' in result['smoke_source']['reason']


def _frame_keyed(monkeypatch, video):
    """Recorded boxes and grids looked up by the decoded frame itself (any pass, any order)."""
    from mlcore.preprocess import enhance

    from .test_cver_parity import _frames as decode

    decoded = decode(video, cfg())
    dets = _detections(SPEC['videos'][TRUCK])
    by_working = {enhance(raw).tobytes(): seq for seq, (_fi, _ts, raw) in enumerate(decoded)}
    by_raw = {raw.tobytes(): seq for seq, (_fi, _ts, raw) in enumerate(decoded)}
    with np.load(Path(__file__).parent / 'fixtures' / 'cver' / 'grids.npz') as data:
        grids = data[Path(TRUCK).stem].astype(np.float32)
    monkeypatch.setattr(P.VehicleDetector, 'detect',
                        lambda self, frame, conf=None: [dict(d) for d in dets[by_working[frame.tobytes()]]])
    return decoded, (lambda raw: grids[by_raw[raw.tobytes()]])


def _record_modes(monkeypatch):
    modes = []
    real = P._analyze_media

    def spy(media_path, output_dir, config, progress_cb, started, gate_mode, map_failure):
        modes.append(gate_mode)
        return real(media_path, output_dir, config, progress_cb, started, gate_mode, map_failure)

    monkeypatch.setattr(P, '_analyze_media', spy)
    return modes


def test_the_redo_chain_ends_on_the_still_path(monkeypatch, tmp_path):
    """Probe says 1 frame, 3 come (redo without the probe), then only 1 comes (redo as a still)."""
    video = sample(TRUCK)
    decoded, grid_fn = _frame_keyed(monkeypatch, video)
    yields = iter([decoded[:3], decoded[:1], decoded[:1]])
    monkeypatch.setattr(P, 'iter_frames', lambda *a, **k: iter(next(yields)))
    ready = P._SmokeGate(P.SMOKE_STATUS_DBNET, '', 1, 'cpu', grid_fn)
    real_gate = P._smoke_gate
    monkeypatch.setattr(P, '_planned_frames', lambda probe, c: 1)
    monkeypatch.setattr(P, '_smoke_gate',
                        lambda c, kind, planned=None, *failure: (
                            ready if planned is None else real_gate(c, kind, planned, *failure)))
    modes = _record_modes(monkeypatch)
    progress = []
    result = P.analyze_media(video, tmp_path / 'out', cfg(), progress_cb=lambda p, s: progress.append(p))

    assert modes == ['probe', 'no_probe', 'still']
    assert result['frames_processed'] == 1
    assert result['smoke_source']['status'] == 'still_image'
    assert result['smoke_source']['reason'] == P.SMOKE_REASON_SINGLE_FRAME
    assert progress == sorted(progress) and progress[-1] == 100
    written = {v['smoke']['mask_path'] for v in result['vehicles'] if v['smoke'] and v['smoke']['mask_path']}
    assert {f'masks/{p.name}' for p in (tmp_path / 'out' / 'masks').iterdir()} == written
    crops = {v['crop_path'] for v in result['vehicles'] if v['crop_path']}
    assert {f'crops/{p.name}' for p in (tmp_path / 'out' / 'crops').iterdir()} == crops


def test_no_redo_for_an_under_reported_probe_when_dbnet_cannot_run(monkeypatch, tmp_path):
    video = sample(TRUCK)
    _frame_keyed(monkeypatch, video)
    monkeypatch.setattr(P, '_planned_frames', lambda probe, c: 1)
    modes = _record_modes(monkeypatch)
    result = P.analyze_media(video, tmp_path / 'out', cfg(dbnet_weights=str(tmp_path / 'missing.pth')))

    assert modes == ['probe'], 'the redo would change nothing'
    assert result['frames_processed'] == len(SPEC['videos'][TRUCK]['frames'])
    assert result['smoke_source']['status'] == 'fallback'
    assert result['smoke_source']['reason'].startswith('DB-Net weights not found')

    monkeypatch.undo()
    _frame_keyed(monkeypatch, video)
    shipped = P.analyze_media(video, tmp_path / 'shipped', cfg(smoke_source='unet'))
    assert smoke_view(result) == smoke_view(shipped)

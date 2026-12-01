"""When DB-Net cannot run -- and for every still image -- analyses use the shipped smoke path and say why.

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

import pytest
import torch

from mlcore import dbnet
from mlcore import pipeline as P
from mlcore.config import DBNET_SHA256, DBNET_WEIGHTS, SAMPLE_MEDIA_DIR, MLConfig
from mlcore.smoke_cver import STATUS_READY

from .test_cver_parity import SPEC, _detections

BACKEND = Path(__file__).resolve().parent.parent
TRUCK = 'sample_truck_smoking.mp4'


@pytest.fixture(autouse=True)
def fresh_dbnet_cache():
    dbnet.clear_cache()
    yield
    dbnet.clear_cache()


def cfg(**overrides):
    return MLConfig(device='cpu', plate_enabled=False, **overrides).validate()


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
        'reason': "DB-Net weights not found (Coarse2fine.pth); run the launcher's ML-assets step",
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
    merged = {**os.environ, 'PYTHONPATH': str(BACKEND), 'ASG_FORCE_CPU': '1', **env}
    merged.pop('ASG_SMOKE_SOURCE', None)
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

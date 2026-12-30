"""
Without helper boxes the app does exactly what it did before they existed.

``fixtures/cver/before_helper_boxes.json`` holds whole results of ``analyze_media``
recorded with the code just before helper boxes (commit bd31425).  To record them
again, put this file and ``test_cver_rules.py`` into a checkout of that commit::

    python -m tests.test_smoke_before_helper_boxes

The three networks are scripted; the frame analyzer, the DB-Net step, the smoke
gate, the tracker, the persistence rule and the vehicle list are real.  The clips
hold what helper boxes act on: vehicles boxed below the threshold, one whose box
flickers around it, a vehicle boxed twice, and smoke that does not last.
"""
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

from mlcore import dbnet
from mlcore import pipeline as P
from mlcore.config import MLConfig
from mlcore.detector import VehicleDetector

from .test_cver_rules import ScriptedSegmenter

RECORDED = Path(__file__).resolve().parent / 'fixtures' / 'cver' / 'before_helper_boxes.json'


# --------------------------------------------------------------------------- #
# scripted networks (also used by test_smoke_helper_boxes.py)
# --------------------------------------------------------------------------- #
class _Tensor:
    def __init__(self, a):
        self.a = np.asarray(a, float)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class ScriptedYolo:
    """Returns the ``(x0, y0, x1, y1, confidence, class)`` rows above the confidence it is asked for."""

    def __init__(self, rows):
        self.rows, self.confs = rows, []

    def predict(self, frame, conf, **_kwargs):
        self.confs.append(conf)
        rows = [r for r in self.rows if r[4] > conf]

        class Boxes:
            xyxy = _Tensor([r[:4] for r in rows])
            conf = _Tensor([r[4] for r in rows])
            cls = _Tensor([r[5] for r in rows])

            def __len__(self):
                return len(rows)

        class Result:
            boxes = Boxes()

        return [Result()]


class ScriptedNetworks:
    """Per frame: YOLO rows ``(x0, y0, x1, y1, conf, class)`` and smoke blobs ``(x0, y0, x1, y1)`` (16 px blocks)."""

    frames = []

    @classmethod
    def index(cls, frame):
        return int(frame[0, 0, 0])

    @classmethod
    def grid(cls, raw):
        grid = np.zeros((15, 20), np.float32)
        for x0, y0, x1, y1 in cls.frames[cls.index(raw)][1]:
            grid[y0 // 16:-(-y1 // 16), x0 // 16:-(-x1 // 16)] = 0.9
        return grid

    def predict(self, frame, conf, **kwargs):
        return ScriptedYolo(self.frames[self.index(frame)][0]).predict(frame, conf, **kwargs)


def scripted_segmenter(probability):
    """A SmokeUNet that gives every pixel the same probability of smoke."""
    class Segmenter(ScriptedSegmenter):
        def __init__(self, _config=None):
            super().__init__([probability])

        @staticmethod
        def resolved_mode():
            return 'unet'

    return Segmenter


def scripted_clip(monkeypatch, tmp_path, frames, probability=0.9):
    """A 320x240 video whose networks answer as *frames* says; returns its path."""
    ScriptedNetworks.frames = frames
    monkeypatch.setattr(VehicleDetector, '_ensure_model', lambda self: ScriptedNetworks())
    monkeypatch.setattr(P, 'SmokeSegmenter', scripted_segmenter(probability))
    stream = []
    for i in range(len(frames)):
        image = np.random.default_rng(i).integers(0, 255, (240, 320, 3), dtype=np.uint8)
        image[0, 0, 0] = i
        stream.append((i, i * 0.2, image))
    monkeypatch.setattr(P, 'probe_video', lambda _path: {
        'width': 320, 'height': 240, 'fps': 15.0, 'frame_count': len(frames) * 5, 'duration': 4.0})
    monkeypatch.setattr(P, 'iter_frames', lambda *a, **kw: iter(stream))
    path = Path(tmp_path) / 'clip.mp4'
    path.write_bytes(b'every decoder is stubbed out')
    return path


# --------------------------------------------------------------------------- #
# the recorded clips
# --------------------------------------------------------------------------- #
CAR, BUS, TRUCK = 2, 5, 7


def lasting_smoke():
    """A smoking car boxed twice, a truck whose box flickers, a smoking vehicle never sure enough, a clean bus."""
    frames = []
    for i in range(10):
        x = 10 + 2 * i
        frames.append(([(x, 50, x + 80, 130, 0.9, CAR), (x + 1, 50, x + 81, 130, 0.6, TRUCK),
                        (200, 10, 300, 90, 0.8 if i % 3 else 0.2, TRUCK), (180, 140, 260, 200, 0.25, CAR),
                        (100, 170, 170, 230, 0.7, BUS)],
                       [(32, 112, 80, 144), (224, 80, 272, 96), (208, 192, 240, 224)]))
    return frames


def passing_smoke():
    """Smoke on two frames of a car (no alarm) and on every frame of a vehicle below the threshold."""
    return [([(20, 40, 110, 120, 0.9, CAR), (200, 100, 290, 180, 0.3, TRUCK)],
             [(224, 176, 272, 208)] + ([(48, 112, 96, 144)] if i in (2, 7) else [])) for i in range(10)]


CLIPS = {'lasting smoke': lasting_smoke, 'passing smoke': passing_smoke}
#: On a GPU DB-Net runs on every sampled frame, on a CPU on every other one.
DEVICES = {'gpu': 'mps', 'cpu': 'cpu'}


def analyse(monkeypatch, tmp_path, clip, device, **config):
    """The result, as JSON and without timings, and the names of the files it wrote."""
    monkeypatch.setattr(MLConfig, 'torch_device', lambda self: torch.device(device))
    monkeypatch.setattr(dbnet, 'load_dbnet', lambda *a: (object(), ''))
    monkeypatch.setattr(dbnet, 'predict_grid', lambda net, raw, device: ScriptedNetworks.grid(raw))
    path = scripted_clip(monkeypatch, tmp_path, CLIPS[clip]())
    out = Path(tmp_path) / 'out'
    cfg = MLConfig(enhance=False, plate_enabled=False, smoke_source='cver', **config)
    result = json.loads(json.dumps(P.analyze_media(path, out, cfg)))
    for timing_or_place in ('elapsed_seconds', 'device'):
        result.pop(timing_or_place)
    result['plate_run'].pop('elapsed_s')
    return result, sorted(p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file())


def same(got, want):
    """Equal, up to float rounding between platforms."""
    if isinstance(want, dict):
        return isinstance(got, dict) and got.keys() == want.keys() and all(same(got[k], want[k]) for k in want)
    if isinstance(want, list):
        return isinstance(got, list) and len(got) == len(want) and all(map(same, got, want))
    if isinstance(want, float):
        return got == pytest.approx(want, abs=1e-4)
    return got == want


@pytest.mark.parametrize('clip', CLIPS)
@pytest.mark.parametrize('device, recorded_on, config', [
    ('mps', 'gpu', {'smoke_helper_boxes': 'off'}),
    ('mps', 'gpu', {'smoke_helper_boxes': False}),
    ('cuda', 'gpu', {}),
    ('cpu', 'cpu', {}),
], ids=['switched off', 'switched off with false', 'cuda', 'cpu'])
def test_the_result_is_the_one_from_before(monkeypatch, tmp_path, clip, device, recorded_on, config):
    monkeypatch.delenv('ASG_SMOKE_HELPER_BOXES', raising=False)
    # Recorded before the detector kept one of two boxes on one place; a clip has a car boxed twice.
    monkeypatch.setattr('mlcore.detector.VEHICLE_DUPLICATE_IOU', 2)
    result, files = analyse(monkeypatch, tmp_path, clip, device, **config)
    # Added to the result since the recording:
    assert result.pop('smoke_helper_boxes') == {'used': False, 'failure': None}
    assert result.pop('vehicle_detector') == {'model': 'yolo11n', 'reason': ''}
    assert result.pop('smoke_detector') == {'source': 'dbnet', 'backup': False, 'note': ''}
    recorded = json.loads(RECORDED.read_text(encoding='utf-8'))[f'{clip}, {recorded_on}']
    assert files == recorded['files']
    assert result.keys() == recorded['result'].keys()
    for key in result:
        assert same(result[key], recorded['result'][key]), key


@pytest.mark.parametrize('clip', CLIPS)
def test_the_recorded_clips_are_ones_helper_boxes_would_change(monkeypatch, tmp_path, clip):
    monkeypatch.delenv('ASG_SMOKE_HELPER_BOXES', raising=False)
    result, _files = analyse(monkeypatch, tmp_path, clip, 'mps')
    assert result['smoke_helper_boxes']['used'] is True
    assert not same(result['vehicles'], json.loads(RECORDED.read_text(encoding='utf-8'))[f'{clip}, gpu'][
        'result']['vehicles'])


def record():
    assert 'smoke_helper_boxes' not in MLConfig.__dataclass_fields__, 'record with the code before helper boxes'
    recorded = {}
    for clip in CLIPS:
        for name, device in DEVICES.items():
            with pytest.MonkeyPatch.context() as monkeypatch, tempfile.TemporaryDirectory() as folder:
                result, files = analyse(monkeypatch, folder, clip, device)
            recorded[f'{clip}, {name}'] = {'result': result, 'files': files}
    RECORDED.write_text(json.dumps(recorded, separators=(',', ':')) + '\n', encoding='utf-8')
    for name, entry in recorded.items():
        result = entry['result']
        print(name, result['total_vehicles'], result['total_smoke'], result['overall_severity'],
              result['smoke_source']['dbnet_stride'], len(result['identified_vehicles']), len(entry['files']))


if __name__ == '__main__':
    record()

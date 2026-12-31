"""
Helper boxes (``MLConfig.smoke_helper_boxes``) on the DB-Net path: on for an Apple GPU, off elsewhere.

Low-confidence YOLO boxes that exist only inside the smoke step: they may
own a smoke region no normal vehicle got, and reach the result only when their
own track is confirmed as smoking.  What these tests pin:

* the device decides unless the setting or ``ASG_SMOKE_HELPER_BOXES`` does, once
  per run, and a run on the shipped exhaust-ROI path cannot have them;
* switched on, the SmokeUNet has to be surer of every region; switched off, only
  the result's note that they were not used is new
  (``test_smoke_before_helper_boxes.py`` compares whole results);
* switched on, normal vehicles keep their boxes, track ids, smoke, severity,
  plates and files, whatever the helpers do, unless the helper *is* that vehicle;
* a confirmed helper is one more vehicle, called "vehicle" (the detector's
  label at that confidence is a guess), consistent in every part of the result.

Frames, detections and smoke are scripted; no model runs here.  How the smoke map
uses the same boxes: ``test_smoke_map_gate.py``.
"""
import json
import logging
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis import services
from mlcore import dbnet, smoke_cver, smoke_map
from mlcore import pipeline as P
from mlcore.config import MLConfig
from mlcore.detector import VehicleDetector
from mlcore.plates import runtime as runtime_mod
from mlcore.plates.runtime import PlateRuntimeStatus
from mlcore.smoke_cver import CVerSource
from mlcore.smoke_helpers import resolve_helper_boxes

from .test_analysis import (  # noqa: F401  (fixtures)
    FakePipeline,
    analyze,
    fake_mlcore,
    fake_result,
    inline_worker,
    media,
    media_factory,
)
from .test_cver_rules import FRAME_IMG, PLUME, TRUCK, ScriptedSegmenter, det, grid_with
from .test_plate_pipeline import FakePlateReader, plate_result, plates  # noqa: F401  (fixture)
from .test_smoke_before_helper_boxes import ScriptedNetworks, ScriptedYolo, scripted_clip
from .test_smoke_persistence import detection

FRAMES = 12


def helper(x, y=60, w=90, h=80, smoking=False, conf=0.2, vehicle_type='motorcycle', **smoke):
    record = detection(x, y, w, h, smoking=smoking, vehicle_type=vehicle_type, **{'severity': 'low', **smoke})
    record['confidence'] = conf
    return record


class HelperAnalyzer:
    """Stands in for ``_FrameAnalyzer``; ``script`` holds ``(vehicles, helpers)`` per frame."""

    script = []

    def __init__(self, config=None):
        self.frames = iter(HelperAnalyzer.script)
        self.helper_vehicles = []

        class _Segmenter:
            @staticmethod
            def resolved_mode():
                return 'unet'

        self.segmenter = _Segmenter()

    def process(self, frame_bgr):
        vehicles, helpers = next(self.frames)
        self.helper_vehicles = [dict(d) for d in helpers]
        return [dict(d) for d in vehicles], frame_bgr


def dbnet_gate(on, stride=1, grid_fn=lambda raw: None):
    return P._SmokeGate(P.SMOKE_STATUS_DBNET, '', stride, 'cpu', grid_fn, helper_boxes=on)


def run(monkeypatch, tmp_path, script, name='out', on=True, **config):
    HelperAnalyzer.script = script
    monkeypatch.setattr(P, '_FrameAnalyzer', HelperAnalyzer)
    monkeypatch.setattr(P, '_smoke_gate', lambda *a, **k: dbnet_gate(on))
    monkeypatch.setattr(P, '_use_dbnet', lambda *a: None)
    rng = np.random.default_rng(7)
    stream = [(i, i * 0.2, rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)) for i in range(len(script))]
    monkeypatch.setattr(P, 'probe_video', lambda _path: {
        'width': 320, 'height': 240, 'fps': 15.0, 'frame_count': len(script) * 5, 'duration': 4.0})
    monkeypatch.setattr(P, 'iter_frames', lambda *a, **kw: iter(stream))
    source = tmp_path / 'clip.mp4'
    source.write_bytes(b'every decoder is stubbed out')
    cfg = MLConfig(device='cpu', **{'plate_enabled': False, **config})
    return P.analyze_media(source, tmp_path / name, cfg)


def comparable(result):
    """The result without timings and without what it says about helper boxes."""
    out = json.loads(json.dumps(result))
    out.pop('elapsed_seconds')
    out['plate_run'].pop('elapsed_s')
    out.pop('smoke_helper_boxes')
    out['smoke_persistence'].pop('helper_boxes', None)
    return out


def files(root):
    root = Path(root)
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob('*')) if p.is_file()}


def car(i, smoking=False):
    return detection(20 + 3 * i, y=130, w=80, h=60, smoking=smoking)


# --------------------------------------------------------------------------- #
# the switch
# --------------------------------------------------------------------------- #
@pytest.fixture(autouse=True)
def no_environment_override(monkeypatch):
    monkeypatch.delenv('ASG_SMOKE_HELPER_BOXES', raising=False)


def setting(value):
    """The switch after a settings mapping went through the config, as the web layer does it."""
    return MLConfig.from_dict({'smoke_helper_boxes': value}).validate().smoke_helper_boxes


def test_the_shipped_values_are_the_tested_ones():
    cfg = MLConfig().validate()
    assert cfg.smoke_helper_boxes == 'auto'
    assert (cfg.smoke_helper_min_conf, cfg.smoke_helper_confirm_min_prob, cfg.conf_threshold) == (0.15, 0.7, 0.35)
    assert cfg.cver_confirm_min_prob == 0.5, 'unchanged for runs without helper boxes'


@pytest.mark.parametrize('value, expected', [
    (True, 'on'), (False, 'off'), ('true', 'on'), ('False', 'off'), (1, 'on'), (0, 'off'),
    ('on', 'on'), ('OFF', 'off'), (' Auto ', 'auto'),
])
def test_settings_may_say_true_or_false(value, expected):
    assert setting(value) == expected
    assert MLConfig(smoke_helper_boxes=value).validate().validate().smoke_helper_boxes == expected


def test_an_unknown_value_means_auto_and_is_logged(monkeypatch, caplog):
    with caplog.at_level(logging.WARNING, logger='asg.ml'):
        assert setting('sometimes') == 'auto'
        assert MLConfig(smoke_helper_boxes=None).validate().smoke_helper_boxes == 'auto'
    assert [name in record.getMessage() for name, record in zip(('sometimes', 'None'), caplog.records)] == [True] * 2


@pytest.mark.parametrize('configured', ['off', 'on', 'auto'])
def test_a_typo_in_the_environment_is_ignored_and_logged(monkeypatch, caplog, configured):
    """The run keeps its setting: a mistyped "off" must not switch anything on."""
    monkeypatch.setenv('ASG_SMOKE_HELPER_BOXES', 'disabled')
    with caplog.at_level(logging.WARNING, logger='asg.ml'):
        assert setting(configured) == configured
    assert ["ASG_SMOKE_HELPER_BOXES='disabled'" in record.getMessage() for record in caplog.records] == [True]


@pytest.mark.parametrize('env, configured, expected', [
    ('on', 'off', 'on'), ('off', 'on', 'off'), ('0', True, 'off'), ('true', False, 'on'), ('auto', 'on', 'auto'),
    ('', 'off', 'off'),
])
def test_the_environment_overrides_the_setting(monkeypatch, env, configured, expected):
    monkeypatch.setenv('ASG_SMOKE_HELPER_BOXES', env)
    assert setting(configured) == expected


def test_the_thresholds_stay_in_range():
    assert MLConfig(smoke_helper_min_conf=0.9).validate().smoke_helper_min_conf == 0.35
    assert MLConfig(smoke_helper_min_conf=-1).validate().smoke_helper_min_conf == 0.01
    assert MLConfig(smoke_helper_confirm_min_prob=7).validate().smoke_helper_confirm_min_prob == 0.99


DEVICES = [('mps', True), ('mps:0', True), ('cpu', False), ('cuda', False), ('cuda:0', False)]


@pytest.mark.parametrize('device, expected', DEVICES)
def test_auto_is_on_for_an_apple_gpu_only(device, expected):
    for given in (device, torch.device(device)):
        assert resolve_helper_boxes('auto', given) is expected
        assert resolve_helper_boxes('on', given) is True
        assert resolve_helper_boxes('off', given) is False


@pytest.fixture
def dbnet_on(monkeypatch):
    """The real ``_smoke_gate`` on a machine with the named device and DB-Net's weights, but not the smoke map's."""
    class Segmenter:
        def __init__(self, _config):
            pass

        @staticmethod
        def resolved_mode():
            return 'unet'

    def use(device, problem=None):
        monkeypatch.setattr(P, 'SmokeSegmenter', Segmenter)
        monkeypatch.setattr(MLConfig, 'torch_device', lambda self: torch.device(device))
        monkeypatch.setattr(smoke_map, 'load_smoke_map', lambda *a: (None, 'smoke map backbone not found'))
        monkeypatch.setattr(dbnet, 'load_dbnet', lambda *a: (None, problem) if problem else (object(), ''))

    return use


@pytest.mark.parametrize('device, expected', DEVICES)
def test_a_videos_gate_follows_the_device(dbnet_on, device, expected):
    dbnet_on(device)
    gate = P._smoke_gate(MLConfig().validate(), 'video')
    assert gate.ready and gate.helper_boxes is expected
    assert P._smoke_gate(MLConfig(smoke_helper_boxes='on').validate(), 'video').helper_boxes is True
    assert P._smoke_gate(MLConfig(smoke_helper_boxes=False).validate(), 'video').helper_boxes is False


def test_the_environment_reaches_the_gate(monkeypatch, dbnet_on):
    dbnet_on('mps')
    monkeypatch.setenv('ASG_SMOKE_HELPER_BOXES', 'off')
    assert P._smoke_gate(MLConfig(smoke_helper_boxes='on').validate(), 'video').helper_boxes is False


@pytest.mark.parametrize('vehicle_threshold, expected', [(0.35, True), (0.16, True), (0.15, False), (0.05, False)])
def test_no_room_below_the_vehicle_threshold_means_no_helper_boxes(dbnet_on, vehicle_threshold, expected):
    """The loosest vehicle threshold already keeps those boxes, and must not get the stricter confirmation."""
    dbnet_on('mps')
    cfg = MLConfig(conf_threshold=vehicle_threshold, smoke_helper_boxes='on').validate()
    assert P._smoke_gate(cfg, 'video').helper_boxes is expected


@pytest.mark.parametrize('vehicle_threshold', [0.36, 0.45, 0.75])
def test_a_stricter_vehicle_threshold_means_no_helper_boxes(dbnet_on, vehicle_threshold):
    """Else the boxes it leaves out would come back as helper boxes, with their alarms."""
    dbnet_on('mps')
    cfg = MLConfig(conf_threshold=vehicle_threshold, smoke_helper_boxes='on').validate()
    assert P._smoke_gate(cfg, 'video').helper_boxes is False


@pytest.mark.django_db
@pytest.mark.parametrize('sent, expected', [
    ({}, True), ({'confidence_threshold': 0.35, 'sensitivity': 33}, True),
    ({'confidence_threshold': 0.75, 'sensitivity': 100}, False),
], ids=['slider untouched', 'slider at the default threshold', 'strict'])
def test_the_apps_default_threshold_is_within_the_limit(dbnet_on, sent, expected):
    """The limit is the default itself: a rounding error on the way would switch helper boxes off for everybody."""
    dbnet_on('mps')
    stored = json.loads(json.dumps(services.build_settings_snapshot(overrides=sent)))
    assert P._smoke_gate(services.build_ml_config(stored).validate(), 'video').helper_boxes is expected


def test_without_dbnet_there_are_no_helper_boxes(dbnet_on):
    """Whatever the setting: photos, one-frame videos, missing weights, the old smoke source."""
    dbnet_on('mps')
    on = MLConfig(smoke_helper_boxes='on').validate()
    old = MLConfig(smoke_helper_boxes='on', smoke_source='unet').validate()
    gates = [P._smoke_gate(on, 'image'), P._smoke_gate(on, 'video', 1), P._smoke_gate(old, 'video')]
    dbnet_on('mps', problem='DB-Net weights not found')
    gates.append(P._smoke_gate(on, 'video'))
    assert [gate.status for gate in gates] == ['still_image', 'still_image', 'off', 'fallback']
    assert not any(gate.helper_boxes for gate in gates)


@pytest.mark.parametrize('device, line', [
    ('mps', 'helper boxes: on (low-confidence vehicle boxes, smoke step only)'), ('cpu', 'helper boxes: off')])
def test_the_status_lines_say_it(dbnet_on, device, line):
    dbnet_on(device)
    lines = smoke_cver.status_lines(MLConfig(smoke_source='cver'))
    assert lines[0] == smoke_cver.STATUS_READY and line in lines[1:]
    lines = smoke_cver.status_lines(MLConfig())
    assert lines[0] == (f'{smoke_cver.STATUS_READY} (fallback: smoke map not used: smoke map backbone not found)')
    assert line in lines[1:]


# --------------------------------------------------------------------------- #
# detector: one forward pass, split by confidence
# --------------------------------------------------------------------------- #
def detector(rows):
    d = VehicleDetector(MLConfig(device='cpu').validate())
    d._model, d._loaded = ScriptedYolo(rows), True
    return d


ROWS = [(10, 10, 60, 60, 0.9, 2), (100, 10, 150, 60, 0.34998, 7), (100, 100, 150, 150, 0.2, 3),
        (12, 10, 60, 60, 0.3, 7), (102, 100, 150, 150, 0.18, 2), (0, 0, 5, 5, 0.1, 2), (0, 100, 50, 150, 0.8, 8)]


def test_normal_detections_are_those_of_a_plain_detect():
    d = detector(ROWS)
    normal, helpers = d.detect_with_helpers(FRAME_IMG, 0.15)
    assert d._model.confs == [0.15], 'one forward pass'
    assert normal == detector(ROWS).detect(FRAME_IMG)
    assert [n['confidence'] for n in normal] == [0.9]
    # 0.34998 rounds to 0.35 but is below the threshold: a helper, not a vehicle.
    # 0.3 lies on the 0.9 box and 0.18 on the 0.2 box: dropped.  Class 8 (boat) never appears.
    assert [h['confidence'] for h in helpers] == [0.35, 0.2]


LORRY = (100, 40, 300, 140, 0.9, 7)


@pytest.mark.parametrize('box, kept', [
    ((210, 40, 300, 140), False),                 # its rear, IoU 0.45
    ((214, 44, 304, 144), False),                 # the same with a few pixels of jitter
    ((180, 80, 240, 160), True),                  # a car in front: closer, so its wheels stand lower
    ((60, 90, 130, 150), True),                   # beside it, partly hidden
], ids=['part', 'jittered part', 'in front', 'beside'])
@pytest.mark.parametrize('lorry_conf', [0.9, 0.3], ids=['on a vehicle', 'on a helper'])
def test_a_box_on_part_of_a_kept_box_is_dropped(box, kept, lorry_conf):
    rows = [(*LORRY[:4], lorry_conf, 7), (*box, 0.2, 2)]
    _normal, helpers = detector(rows).detect_with_helpers(np.zeros((240, 320, 3), np.uint8), 0.15)
    assert (0.2 in [h['confidence'] for h in helpers]) is kept


def test_a_larger_box_around_a_vehicle_is_dropped():
    normal, helpers = detector([(210, 40, 300, 140, 0.9, 2), (*LORRY[:4], 0.2, 7)]).detect_with_helpers(
        np.zeros((240, 320, 3), np.uint8), 0.15)
    assert len(normal) == 1 and helpers == []


# --------------------------------------------------------------------------- #
# smoke step: left-over regions only
# --------------------------------------------------------------------------- #
def source(values, grid, stride=1):
    calls = []

    def grid_fn(raw):
        calls.append(1)
        return grid

    return CVerSource(MLConfig(enhance=False).validate(), ScriptedSegmenter(values), grid_fn, stride), calls


def test_a_region_a_vehicle_owns_never_goes_to_a_helper():
    src, calls = source([0.9], PLUME)
    normal = src.analyze(FRAME_IMG, FRAME_IMG, [TRUCK], 100.0, index=0)
    better = det(30, 30, 70, 60, conf=0.2)                      # sits right on the plume
    assert src.analyze_helpers(FRAME_IMG, FRAME_IMG, [TRUCK], [better], index=0) == {}
    assert set(normal) == {0} and len(calls) == 1 and len(src.segmenter.crops) == 1


def test_a_left_over_region_goes_to_the_helper():
    grid = grid_with((2, 2), (2, 3), (8, 7), (8, 8))
    src, calls = source([0.9], grid)
    small = det(0, 0, 60, 60)
    alone, _ = source([0.9], grid)
    expected = alone.analyze(FRAME_IMG, FRAME_IMG, [small], 1.0, index=0)
    src.config.cver_match_distance_px = alone.config.cver_match_distance_px = 0.0
    normal = src.analyze(FRAME_IMG, FRAME_IMG, [small], 1.0, index=0)
    out = src.analyze_helpers(FRAME_IMG, FRAME_IMG, [small], [det(100, 100, 150, 150, conf=0.2)], index=0)
    assert set(out) == {0} and out[0]['source'] == 'dbnet_confirmed'
    assert set(normal) == {0} and len(calls) == 1, 'the grid is reused'
    assert normal[0]['intensity'] == expected[0]['intensity']


def test_a_frame_with_only_a_helper_still_looks_for_smoke():
    src, calls = source([0.9], PLUME)
    assert src.analyze(FRAME_IMG, FRAME_IMG, [], 100.0, index=0) == {} and calls == []
    assert set(src.analyze_helpers(FRAME_IMG, FRAME_IMG, [], [TRUCK], index=0)) == {0}
    assert src.analyze_helpers(FRAME_IMG, FRAME_IMG, [], [], index=1) == {}
    assert len(calls) == 1


def test_stride_two_carries_to_helpers_but_never_from_a_helper_to_a_vehicle():
    src, calls = source([0.9], PLUME, stride=2)
    src.analyze(FRAME_IMG, FRAME_IMG, [], 1.0, index=0)
    assert set(src.analyze_helpers(FRAME_IMG, FRAME_IMG, [], [TRUCK], index=0)) == {0}
    # the same vehicle, now above the threshold: without helpers it would have no smoke here
    assert src.analyze(FRAME_IMG, FRAME_IMG, [TRUCK], 1.0, index=1) == {}
    out = src.analyze_helpers(FRAME_IMG, FRAME_IMG, [], [TRUCK], index=1)
    assert out[0]['carried'] is True and len(calls) == 1


def halves(box, confs=(0.2, 0.2)):
    b = box['bbox']
    w = b['w'] // 2
    return [{**box, 'bbox': {**b, 'x': b['x'] + k * w, 'w': w}, 'confidence': c} for k, c in enumerate(confs)]


def test_one_region_is_carried_to_one_helper():
    src, _ = source([0.9], PLUME, stride=2)
    src.analyze(FRAME_IMG, FRAME_IMG, [], 1.0, index=0)
    src.analyze_helpers(FRAME_IMG, FRAME_IMG, [], [TRUCK], index=0)
    src.analyze(FRAME_IMG, FRAME_IMG, [], 1.0, index=1)
    whole = {**TRUCK, 'confidence': 0.16}
    assert set(src.analyze_helpers(FRAME_IMG, FRAME_IMG, [], halves(TRUCK), index=1)) == {0}
    assert set(src.analyze_helpers(FRAME_IMG, FRAME_IMG, [], [halves(TRUCK)[0], whole], index=1)) == {1}, \
        'the best overlap gets it'


def test_a_carried_region_is_scored_with_the_helpers_own_confidence():
    src, _ = source([0.9], PLUME, stride=2)
    sure = src.analyze(FRAME_IMG, FRAME_IMG, [TRUCK], 1.0, index=0)[0]                     # confidence 0.9
    src.analyze(FRAME_IMG, FRAME_IMG, [], 1.0, index=1)
    carried = src.analyze_helpers(FRAME_IMG, FRAME_IMG, [], [{**TRUCK, 'confidence': 0.18}], index=1)[0]
    assert sure['severity'] == 'high' and carried['severity'] == 'low'
    assert carried['intensity'] == pytest.approx(sure['intensity'] / 5, abs=1e-5)


def test_a_region_carried_from_a_vehicle_does_not_share_its_mask_file():
    src, _ = source([0.9], PLUME, stride=2)
    first = src.analyze(FRAME_IMG, FRAME_IMG, [TRUCK], 1.0, index=0)
    first[0]['_mask_artifact'] = ('masks/m00000_f000000.png', {})
    src.analyze(FRAME_IMG, FRAME_IMG, [], 1.0, index=1)
    out = src.analyze_helpers(FRAME_IMG, FRAME_IMG, [], [TRUCK], index=1)
    assert out[0]['carried'] is True and not out[0].get('_mask_artifact')


def test_a_region_already_carried_by_a_vehicle_is_not_carried_again():
    src, _ = source([0.9], PLUME, stride=2)
    src.analyze(FRAME_IMG, FRAME_IMG, [TRUCK], 1.0, index=0)
    assert set(src.analyze(FRAME_IMG, FRAME_IMG, [TRUCK], 1.0, index=1)) == {0}
    assert src.analyze_helpers(FRAME_IMG, FRAME_IMG, [TRUCK], [det(30, 30, 80, 90, conf=.2)], index=1) == {}


# --------------------------------------------------------------------------- #
# the frame analyzer
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('on, threshold', [(True, 0.7), (False, 0.5)])
def test_helper_boxes_bring_their_own_confirmation_threshold(on, threshold):
    cfg = MLConfig(device='cpu', smoke_helper_boxes=on).validate()
    a = P._FrameAnalyzer(cfg)
    P._use_dbnet(a, cfg, dbnet_gate(on))
    assert a.helper_boxes is on and a.cver.config.cver_confirm_min_prob == threshold
    assert cfg.cver_confirm_min_prob == 0.5, "the run's configuration is not changed"


def frame_analyzer(monkeypatch, on, analyze_helpers=None):
    calls = []
    monkeypatch.setattr(VehicleDetector, 'detect', lambda self, f, conf=None: calls.append('detect') or [dict(TRUCK)])
    monkeypatch.setattr(VehicleDetector, 'detect_with_helpers', lambda self, f, c: (
        calls.append(('helpers', c)) or ([dict(TRUCK)], [det(100, 100, 150, 150, conf=0.2)])))
    a = P._FrameAnalyzer(MLConfig(device='cpu', enhance=False).validate())
    a.helper_boxes = on
    a.cver = source([0.9], grid_with((2, 2), (2, 3), (8, 8), (8, 9)))[0]
    if analyze_helpers:
        monkeypatch.setattr(a.cver, 'analyze_helpers', analyze_helpers)
    return a, calls


def test_switched_off_the_analyzer_only_calls_the_plain_detector(monkeypatch):
    a, calls = frame_analyzer(monkeypatch, on=False)
    monkeypatch.setattr(a.cver, 'analyze_helpers', None)       # calling it would raise
    vehicles, _ = a.process(FRAME_IMG)
    assert calls == ['detect'] and a.helper_vehicles == [] and len(vehicles) == 1


def test_switched_on_helpers_are_kept_apart_from_the_vehicles(monkeypatch):
    a, calls = frame_analyzer(monkeypatch, on=True)
    vehicles, _ = a.process(FRAME_IMG)
    assert calls == [('helpers', 0.15)]
    assert [v['confidence'] for v in vehicles] == [0.9] and [h['confidence'] for h in a.helper_vehicles] == [0.2]
    assert vehicles[0]['smoke'] and a.helper_vehicles[0]['smoke']


def test_a_helper_failure_costs_only_the_helpers(monkeypatch):
    def boom(*_a, **_k):
        raise RuntimeError('MPS backend out of memory')

    a, calls = frame_analyzer(monkeypatch, on=True, analyze_helpers=boom)
    vehicles, _ = a.process(FRAME_IMG)
    assert vehicles[0]['smoke'] and a.helper_vehicles == []
    assert a.cver is not None and a.cver_failure is None and a.helper_failure == 'RuntimeError'
    a.process(FRAME_IMG)
    assert calls == [('helpers', 0.15), 'detect'], 'off for the rest of the run'


# --------------------------------------------------------------------------- #
# whole runs: switched off, or nothing confirmed
# --------------------------------------------------------------------------- #
def busy_script(helper_hits):
    """A confirmed car, a car that fires twice, and a helper firing on *helper_hits* frames."""
    return [([car(i, smoking=i < 6), detection(230, y=10, w=60, h=50, smoking=i in (2, 9), vehicle_type='truck')],
             [helper(140, smoking=i in helper_hits)]) for i in range(FRAMES)]


def quiet_script(helper_hits):
    """No confirmed car; one car with two stray responses; the helper as above."""
    return [([car(i, smoking=i in (3, 8))], [helper(200, y=10, smoking=i in helper_hits)]) for i in range(FRAMES)]


def test_switched_off_only_the_result_says_so(monkeypatch, tmp_path):
    result = run(monkeypatch, tmp_path, busy_script(range(FRAMES)), on=False)
    assert result['smoke_helper_boxes'] == {'used': False, 'failure': None}
    assert 'helper_boxes' not in result['smoke_persistence']
    assert result['total_vehicles'] == 2 * FRAMES
    assert all(v['confidence'] == 0.9 for v in result['vehicles'])


def test_a_run_says_that_helper_boxes_were_used(monkeypatch, tmp_path):
    """Also when they added nothing."""
    result = run(monkeypatch, tmp_path, busy_script(()))
    assert result['smoke_helper_boxes'] == {'used': True, 'failure': None}
    assert result['smoke_source']['status'] == 'dbnet_confirmed'


def test_a_photo_on_the_shipped_path_never_uses_helper_boxes(monkeypatch, tmp_path):
    from PIL import Image

    monkeypatch.setattr(P, '_FrameAnalyzer', HelperAnalyzer)
    HelperAnalyzer.script = [([car(0, smoking=True)], [helper(200, smoking=True)])]
    photo = tmp_path / 'photo.png'
    Image.new('RGB', (320, 240), (90, 90, 90)).save(photo)
    result = P.analyze_media(photo, tmp_path / 'out', MLConfig(
        device='cpu', plate_enabled=False, smoke_source='cver', smoke_helper_boxes='on'))
    assert result['smoke_helper_boxes'] == {'used': False, 'failure': None}
    assert result['total_vehicles'] == 1 and 'helper_boxes' not in result['smoke_persistence']


@pytest.mark.parametrize('script', [busy_script, quiet_script])
@pytest.mark.parametrize('hits', [(), (1, 4, 7, 10), (0, 1, 2)], ids=['silent', 'flicker', 'too few'])
def test_unconfirmed_helpers_change_nothing(monkeypatch, tmp_path, script, hits):
    off = run(monkeypatch, tmp_path, script(hits), 'off', on=False)
    on = run(monkeypatch, tmp_path, script(hits), 'on')
    assert comparable(on) == comparable(off)
    assert files(tmp_path / 'on') == files(tmp_path / 'off')
    assert on['smoke_persistence']['helper_boxes']['confirmed_vehicles'] == 0


# --------------------------------------------------------------------------- #
# whole runs: a confirmed helper
# --------------------------------------------------------------------------- #
def test_a_confirmed_helper_is_one_more_vehicle(monkeypatch, tmp_path):
    off = run(monkeypatch, tmp_path, busy_script(range(2, 9)), 'off', on=False)
    on = run(monkeypatch, tmp_path, busy_script(range(2, 9)), 'on')

    added = [v for v in on['vehicles'] if v['confidence'] < 0.35]
    normal = [v for v in on['vehicles'] if v['confidence'] >= 0.35]
    assert normal == off['vehicles'], 'normal vehicles are untouched, smoke and files included'
    assert len(added) == FRAMES and {v['vehicle_type'] for v in added} == {'vehicle'}
    assert {v['track_index'] for v in added} == {2}, 'a new id after the two normal ones'
    assert sum(v['smoke'] is not None for v in added) == 7
    frames = [v['frame_number'] for v in on['vehicles']]
    assert frames == sorted(frames)

    assert on['total_vehicles'] == off['total_vehicles'] + FRAMES
    assert on['total_smoke'] == off['total_smoke'] + 7 == sum(on['severity_counts'].values())
    off_ids = {e['track_index']: e for e in off['identified_vehicles']}
    on_ids = {e['track_index']: e for e in on['identified_vehicles']}
    assert set(on_ids) == {0, 1, 2} and on_ids[2]['vehicle_type'] == 'vehicle'
    for entry in on['identified_vehicles']:
        row = on['vehicles'][entry['representative']]
        assert row['track_index'] == entry['track_index'] and row['crop_path'] == entry['crop_path']
    for track in (0, 1):
        assert on_ids[track]['crop_path'] == off_ids[track]['crop_path']

    rule = on['smoke_persistence']
    assert rule['confirmed_vehicles'] == 2 and rule['tracked_vehicles'] == 3
    assert [t['track_id'] for t in rule['confirmed']] == [0, 2]
    assert rule['confirmed'][1]['hits'] == 7 and rule['confirmed'][1]['vehicle_type'] == 'vehicle'
    for v in added:
        if v['smoke']:
            assert (tmp_path / 'on' / v['crop_path']).is_file()
            assert (tmp_path / 'on' / v['smoke']['mask_path']).is_file()
        else:
            assert v['crop_path'] is None


def test_only_the_helper_is_smoking(monkeypatch, tmp_path):
    """Another vehicle's stray responses stay discarded, as they are without helpers."""
    off = run(monkeypatch, tmp_path, quiet_script(range(6)), 'off', on=False)
    on = run(monkeypatch, tmp_path, quiet_script(range(6)), 'on')
    assert off['total_smoke'] == 0 and off['overall_severity'] == 'none'
    assert on['total_smoke'] == 6 and on['overall_severity'] == 'low'
    assert [v for v in on['vehicles'] if v['confidence'] >= 0.35] == off['vehicles']
    assert on['smoke_persistence']['discarded_regions'] == 2
    masks = {name for name in files(tmp_path / 'on') if name.startswith('masks/')}
    assert masks == {v['smoke']['mask_path'] for v in on['vehicles'] if v['smoke']}


def test_unconfirmed_helpers_leave_no_files_beside_a_confirmed_one(monkeypatch, tmp_path):
    script = [([], [helper(10, smoking=True), helper(200, smoking=i in (1, 5))]) for i in range(FRAMES)]
    result = run(monkeypatch, tmp_path, script)
    kept = {v['crop_path'] for v in result['vehicles'] if v['crop_path']}
    kept |= {v['smoke']['mask_path'] for v in result['vehicles'] if v['smoke']}
    on_disk = {n for n in files(tmp_path / 'out') if n.startswith(('crops/', 'masks/'))}
    assert on_disk == kept and len(result['vehicles']) == FRAMES
    assert result['total_vehicles'] == FRAMES and result['overall_severity'] == 'low'


def flickering(i, smoking=True, every=3):
    """One vehicle whose box is above the threshold only on every third frame."""
    if i % every == 0:
        return [detection(40, smoking=smoking, vehicle_type='truck')], []
    return [], [helper(40, y=100, w=120, h=90, smoking=smoking)]


def test_a_vehicle_seen_both_ways_keeps_its_id_and_type(monkeypatch, tmp_path):
    script = [flickering(i) for i in range(FRAMES)]
    result = run(monkeypatch, tmp_path, script)
    # Without helpers the tracker steps only on frames with a vehicle: 4 hits in a row.
    assert {v['track_index'] for v in result['vehicles']} == {0}
    assert {v['vehicle_type'] for v in result['vehicles']} == {'truck'}


@pytest.mark.parametrize('every, frames, kind', [(2, 6, 'truck'), (3, 8, 'vehicle')],
                         ids=['type seen on half of the frames', 'type seen on fewer'])
def test_a_helper_completes_a_vehicle_that_was_not_confirmed(monkeypatch, tmp_path, every, frames, kind):
    script = [flickering(i, every=every) for i in range(frames)]                  # 3 normal hits: one short
    off = run(monkeypatch, tmp_path, script, 'off', on=False)
    on = run(monkeypatch, tmp_path, script, 'on')
    assert off['total_smoke'] == 0
    assert on['total_smoke'] == frames, 'its normal rows keep their smoke too'
    assert {v['track_index'] for v in on['vehicles']} == {0} and len(on['identified_vehicles']) == 1
    assert on['identified_vehicles'][0]['vehicle_type'] == kind
    assert {v['vehicle_type'] for v in on['vehicles'] if v['confidence'] >= 0.35} == {'truck'}
    assert on['smoke_persistence']['confirmed_vehicles'] == 1
    assert on['smoke_persistence']['tracked_vehicles'] == 1


def test_a_confirmed_vehicle_gets_no_extra_rows(monkeypatch, tmp_path):
    """Already reported by its normal boxes: helper boxes of the same vehicle add nothing."""
    script = [([detection(40, smoking=True)], []) if i < 8 else
              ([], [helper(40, y=100, w=120, h=90, smoking=True)]) for i in range(FRAMES)]
    off = run(monkeypatch, tmp_path, script, 'off', on=False)
    on = run(monkeypatch, tmp_path, script, 'on')
    assert off['total_smoke'] == 8
    assert comparable(on) == comparable(off)
    assert files(tmp_path / 'on') == files(tmp_path / 'off')


def test_annotated_frames_show_the_confirmed_helper(monkeypatch, tmp_path):
    drawn = []
    real = P.draw
    monkeypatch.setattr(P, 'draw', lambda frame, vehicles, **k: drawn.append(
        (k['frame_number'], [(v['vehicle_type'], v['confidence'], bool(v['smoke'])) for v in vehicles]))
        or real(frame, vehicles, **k))
    script = [([car(i)], [helper(200, y=10, smoking=10 <= i < 16), helper(120, y=10)]) for i in range(18)]
    result = run(monkeypatch, tmp_path, script)
    assert len(drawn) == P.MAX_ANNOTATED_FRAMES == len(result['annotated_frames'])
    first = {int(Path(name).stem.split('_')[1]) for name in result['annotated_frames'][:6]}
    assert first == set(range(10, 16)), 'smoking frames first, though none has a smoking car'
    for _frame, vehicles in drawn:
        assert [v[0] for v in vehicles] == ['car', 'vehicle'], 'the silent helper is never drawn'


def test_a_silent_helper_never_borrows_a_vehicles_hits(monkeypatch, tmp_path):
    """The car moves on; a box without smoke on its old place takes over its joint track."""
    script = [([detection(20 if i < 4 else 45, w=80, h=80, smoking=True)],
               [helper(20, y=100, w=80, h=80)] if i >= 4 else []) for i in range(FRAMES)]
    off = run(monkeypatch, tmp_path, script, 'off', on=False)
    on = run(monkeypatch, tmp_path, script, 'on')
    assert off['total_smoke'] == FRAMES
    assert comparable(on) == comparable(off)


@pytest.mark.parametrize('hits, reported', [(3, False), (4, True)])
def test_a_new_vehicle_is_confirmed_on_its_own_hits_only(monkeypatch, tmp_path, hits, reported):
    """One stray vehicle box in the helper's track fires too; it is not the helper's evidence."""
    script = [([detection(40, y=60, w=90, h=80, smoking=True)] if i == 0 else [],
               [helper(40, smoking=i <= hits)] if i else []) for i in range(10)]
    result = run(monkeypatch, tmp_path, script)
    assert result['smoke_persistence']['helper_boxes']['confirmed_vehicles'] == int(reported)
    assert result['total_smoke'] == (hits if reported else 0)


def test_one_stray_vehicle_box_does_not_lend_its_id_or_severity(monkeypatch, tmp_path):
    script = [([detection(60, y=60, w=90, h=80, smoking=True, severity='high', vehicle_type='bus')], []) if i == 5
              else ([], [helper(40, smoking=True)]) for i in range(10)]
    result = run(monkeypatch, tmp_path, script)
    assert result['overall_severity'] == 'low' and result['total_smoke'] == 9
    assert {e['track_index']: e['vehicle_type'] for e in result['identified_vehicles']} == {0: 'bus', 1: 'vehicle'}
    assert [(t['track_id'], t['hits']) for t in result['smoke_persistence']['confirmed']] == [(1, 9)]


def test_silent_helpers_do_not_confirm_a_vehicle(monkeypatch, tmp_path):
    """They bridge the gaps in its boxes, but add no smoke of their own."""
    script = [([detection(40, smoking=True)] if i in (0, 1, 2, 6, 7, 8) else [],
               [] if i in (0, 1, 2, 6, 7, 8) else [helper(40, y=100, w=120, h=90)]) for i in range(9)]
    script = [(v + [detection(250, y=5, w=50, h=40)], h) for v, h in script]      # keeps the tracker stepping
    off = run(monkeypatch, tmp_path, script, 'off', on=False)
    on = run(monkeypatch, tmp_path, script, 'on')
    assert off['total_smoke'] == 0
    assert comparable(on) == comparable(off)


# --------------------------------------------------------------------------- #
# whole runs through the real frame analyzer, DB-Net step and tracker:
# only the three networks are scripted
# --------------------------------------------------------------------------- #
def run_real(monkeypatch, tmp_path, frames, name='on', on=True, stride=1, probability=0.9, grid=ScriptedNetworks.grid,
             plate_enabled=False):
    clip = scripted_clip(monkeypatch, tmp_path, frames, probability)
    monkeypatch.setattr(P, '_smoke_gate', lambda *a, **k: dbnet_gate(on, stride, grid))
    return P.analyze_media(clip, tmp_path / name, MLConfig(device='cpu', enhance=False, plate_enabled=plate_enabled))


def helper_rows(result):
    return [v for v in result['vehicles'] if v['confidence'] < 0.35]


def test_real_wiring_a_missed_vehicle_beside_a_clean_one(monkeypatch, tmp_path):
    frames = [([(10, 20, 90, 80, 0.9, 2), (200, 100, 300, 180, 0.2, 7)], [(224, 176, 272, 208)])] * 8
    off = run_real(monkeypatch, tmp_path, frames, 'off', on=False)
    on = run_real(monkeypatch, tmp_path, frames)
    assert off['total_smoke'] == 0 and on['total_smoke'] == 8
    assert [v for v in on['vehicles'] if v['confidence'] >= 0.35] == off['vehicles']
    assert {(v['track_index'], v['vehicle_type']) for v in helper_rows(on)} == {(1, 'vehicle')}
    assert on['overall_severity'] == 'low'


@pytest.mark.parametrize('probability, without, with_helpers', [(0.6, 8, 0), (0.75, 8, 16)],
                         ids=['between the two thresholds', 'above both'])
def test_real_wiring_the_smoke_unet_has_to_be_surer(monkeypatch, tmp_path, probability, without, with_helpers):
    """A smoking car beside a smoking helper: the stricter threshold holds for both."""
    frames = [([(10, 20, 90, 80, 0.9, 2), (200, 100, 300, 180, 0.2, 7)],
               [(32, 64, 64, 96), (224, 176, 272, 208)])] * 8
    off = run_real(monkeypatch, tmp_path, frames, 'off', on=False, probability=probability)
    on = run_real(monkeypatch, tmp_path, frames, probability=probability)
    assert off['total_smoke'] == without and on['total_smoke'] == with_helpers


def broken_from(frame):
    """A DB-Net that fails on that frame and after it."""
    def grid(raw):
        if ScriptedNetworks.index(raw) >= frame:
            raise RuntimeError('MPS backend out of memory')
        return ScriptedNetworks.grid(raw)

    return grid


@pytest.mark.parametrize('first_bad, used', [(0, False), (3, True)], ids=['on the first frame', 'part-way'])
def test_real_wiring_dbnet_fails(monkeypatch, tmp_path, first_bad, used):
    strict = ScriptedSegmenter.segment_many                     # the exhaust-ROI path takes over here
    monkeypatch.setattr(ScriptedSegmenter, 'segment_many', lambda self, rois, *, fallback=True: strict(
        self, rois, fallback=False))
    frames = [([(10, 20, 90, 80, 0.9, 2), (200, 100, 300, 180, 0.2, 7)], [(224, 176, 272, 208)])] * 8
    result = run_real(monkeypatch, tmp_path, frames, grid=broken_from(first_bad))
    assert result['smoke_source']['status'] == 'fallback' and result['frames_processed'] == 8
    assert result['smoke_helper_boxes'] == {'used': used, 'failure': None}
    assert helper_rows(result) == [], 'three hits are one short'


def test_real_wiring_a_helper_failure_is_recorded(monkeypatch, tmp_path):
    def boom(*_a, **_k):
        raise RuntimeError('MPS backend out of memory')

    frames = [([(10, 20, 90, 80, 0.9, 2)], [(32, 64, 64, 96)])] * 8
    off = run_real(monkeypatch, tmp_path, frames, 'off', on=False)
    monkeypatch.setattr(CVerSource, 'analyze_helpers', boom)
    on = run_real(monkeypatch, tmp_path, frames)
    assert on['smoke_helper_boxes'] == {'used': True, 'failure': 'RuntimeError'}
    assert on['smoke_source']['status'] == 'dbnet_confirmed' and comparable(on) == comparable(off)


def test_real_wiring_a_silent_helper_on_a_vehicles_old_place(monkeypatch, tmp_path):
    frames = []
    for i in range(FRAMES):
        x = 20 if i < 4 else 60                                 # moves half a box: still one track
        old = [(20, 60, 100, 140, 0.2, 7)] if i >= 4 else []
        frames.append(([(x, 60, x + 80, 140, 0.9, 2), *old], [(112, 80, 144, 112)] if i >= 4 else [(48, 80, 80, 112)]))
    off = run_real(monkeypatch, tmp_path, frames, 'off', on=False)
    on = run_real(monkeypatch, tmp_path, frames)
    assert off['total_smoke'] == FRAMES
    assert on['smoke_persistence']['helper_boxes']['boxes_considered'] == 8
    assert comparable(on) == comparable(off)


def test_real_wiring_a_box_on_part_of_a_lorry_is_not_a_second_vehicle(monkeypatch, tmp_path):
    # one lorry seen only as a helper, a plume at each end; the second box is its rear
    whole, rear = (40, 40, 240, 140, 0.3, 7), (154, 44, 244, 144, 0.2, 2)
    plumes = [(48, 128, 80, 160), (208, 128, 240, 160)]
    on = run_real(monkeypatch, tmp_path, [([whole, rear], plumes)] * 10)
    assert on['smoke_persistence']['confirmed_vehicles'] == 1 and on['total_smoke'] == 10
    assert len(helper_rows(on)) == 10


def test_real_wiring_one_stray_vehicle_box_in_a_helper_track(monkeypatch, tmp_path):
    frames = [([(60, 60, 150, 140, 0.9, 5) if i == 5 else (40, 60, 130, 140, 0.2, 3)], [(80, 128, 112, 160)])
              for i in range(10)]
    on = run_real(monkeypatch, tmp_path, frames)
    assert {e['track_index']: e['vehicle_type'] for e in on['identified_vehicles']} == {0: 'bus', 1: 'vehicle'}
    assert on['total_smoke'] == 9 and on['overall_severity'] == 'low'


def test_real_wiring_a_vehicle_seen_both_ways(monkeypatch, tmp_path):
    frames = [([(40, 60, 160, 150, 0.9 if i % 2 else 0.2, 7)], [(80, 144, 128, 176)]) for i in range(6)]
    off = run_real(monkeypatch, tmp_path, frames, 'off', on=False)
    on = run_real(monkeypatch, tmp_path, frames)
    assert off['total_smoke'] == 0, 'three hits: one short'
    assert on['total_smoke'] == 6 and {v['track_index'] for v in on['vehicles']} == {0}
    assert on['smoke_persistence']['confirmed_vehicles'] == 1
    assert [(t['track_id'], t['hits'], t['vehicle_type']) for t in on['smoke_persistence']['confirmed']] == [
        (0, 6, 'truck')]


def test_real_wiring_one_plume_is_carried_to_one_helper(monkeypatch, tmp_path):
    """Stride 2: one box on the DB-Net frames, two half boxes on the skipped ones."""
    whole, plume = [(40, 40, 200, 140, 0.3, 7)], [(96, 128, 144, 160)]
    halves = [(40, 40, 118, 140, 0.2, 7), (122, 40, 200, 140, 0.16, 7)]
    frames = [(whole, plume) if i % 2 == 0 else (halves, plume) for i in range(12)]
    fired = []
    real = P._collect_helpers
    monkeypatch.setattr(P, '_collect_helpers', lambda collector, analyzer, *a: fired.append(
        sum(h['smoke'] is not None for h in analyzer.helper_vehicles)) or real(collector, analyzer, *a))
    on = run_real(monkeypatch, tmp_path, frames, stride=2)
    assert fired == [1] * 12, 'one plume, one smoking box per frame'
    assert on['smoke_persistence']['confirmed_vehicles'] == 1


# --------------------------------------------------------------------------- #
# plates
# --------------------------------------------------------------------------- #
def test_plates_are_read_for_confirmed_helpers_only(monkeypatch, tmp_path, plates):  # noqa: F811
    monkeypatch.setattr(runtime_mod, 'plate_runtime_status', lambda cfg=None: PlateRuntimeStatus(True, ''))
    result = run(monkeypatch, tmp_path, busy_script(range(2, 9)), plate_enabled=True)
    status = {e['track_index']: e['plate']['status'] for e in result['identified_vehicles']}
    assert status == {0: 'read', 1: 'read', 2: 'read'}
    on_calls = [[c.shape for c in crops] for crops in FakePlateReader.calls]
    assert on_calls[2] and all(shape == (80, 90, 3) for shape in on_calls[2])

    FakePlateReader.reset()
    run(monkeypatch, tmp_path, busy_script(()), 'silent', plate_enabled=True)
    assert [[c.shape for c in crops] for crops in FakePlateReader.calls] == on_calls[:2]


@pytest.mark.parametrize('x, status', [(230, 'uncertain'), (200, 'read')], ids=['at the edge', 'whole'])
def test_a_helpers_plate_cut_off_by_the_picture_is_uncertain(monkeypatch, tmp_path, plates, x, status):  # noqa: F811
    """As for any vehicle: the picture (320 px wide) may end inside the plate."""
    plates.results = [replace(plate_result(), box=(20, 40, 90, 60))]           # up to the right side of the crop
    result = run(monkeypatch, tmp_path, [([], [helper(x, smoking=True)])] * 6, plate_enabled=True)
    entry, = result['identified_vehicles']
    assert (entry['vehicle_type'], entry['plate']['status']) == ('vehicle', status)


# --------------------------------------------------------------------------- #
# one vehicle boxed twice (mlcore.listing)
# --------------------------------------------------------------------------- #
def test_a_vehicle_boxed_twice_is_listed_once_beside_a_helper(monkeypatch, tmp_path):
    script = [([car(i, smoking=True), {**car(i, smoking=True), 'vehicle_type': 'truck'}],
               [helper(200, y=10, smoking=True)]) for i in range(FRAMES)]
    off = run(monkeypatch, tmp_path, script, 'off', on=False)
    on = run(monkeypatch, tmp_path, script, 'on')
    listed = [(e['track_index'], e['vehicle_type']) for e in on['identified_vehicles']]
    assert listed == [(0, 'car'), (2, 'vehicle')], 'the helper keeps the id it got before the merge'
    assert on['identified_vehicles'][0]['crop_path'] == off['identified_vehicles'][0]['crop_path']
    assert {v['track_index'] for v in on['vehicles']} == {0, 2}
    assert [v for v in on['vehicles'] if v['confidence'] >= 0.35] == off['vehicles']


# --------------------------------------------------------------------------- #
# the web layer
# --------------------------------------------------------------------------- #
@pytest.mark.django_db
def test_the_app_stores_and_reports_a_vehicle_of_unknown_type(auth_client, media, fake_mlcore, tmp_path):  # noqa: F811
    from analysis.models import AnalysisResult
    from reports.pdf import build_report

    def result():
        out = fake_result()
        out['vehicles'] = [{**v, 'vehicle_type': 'vehicle', 'confidence': 0.2} if v.get('smoke') else v
                           for v in out['vehicles']]
        return out

    fake_mlcore.analyze_media = FakePipeline(result_factory=result)
    analysis_id = analyze(auth_client, media).json()['analysis_id']
    row = AnalysisResult.objects.get(pk=analysis_id)
    assert 'vehicle' in {v.vehicle_type for v in row.vehicles.all()}
    body = auth_client.get(f'/api/analysis/{analysis_id}').json()
    assert 'vehicle' in {v['vehicle_type'] for v in body['vehicles']}
    for kind, found in (('vehicle', 1), ('bus', 0)):
        response = auth_client.get('/api/history', {'vehicle_type': kind})
        assert response.status_code == 200 and response.json()['count'] == found
    pdf = tmp_path / 'report.pdf'
    build_report(row, 'R-1', pdf)
    assert b'%PDF' == pdf.read_bytes()[:4]


@pytest.mark.django_db
def test_vehicle_is_a_declared_type_everywhere():
    from analysis.filters import VEHICLE_TYPE_FILTER_CHOICES
    from analysis.models import VEHICLE_TYPE_CHOICES, DetectedVehicle, IdentifiedVehicle
    from mlcore.smoke_helpers import HELPER_VEHICLE_TYPE

    assert HELPER_VEHICLE_TYPE in dict(VEHICLE_TYPE_CHOICES)
    assert dict(VEHICLE_TYPE_FILTER_CHOICES) == dict(VEHICLE_TYPE_CHOICES)
    for model in (DetectedVehicle, IdentifiedVehicle):
        assert HELPER_VEHICLE_TYPE in dict(model._meta.get_field('vehicle_type').choices)

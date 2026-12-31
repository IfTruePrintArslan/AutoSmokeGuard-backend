"""
Which smoke source a run uses, and whole runs on the smoke map.

``_smoke_gate`` decides once per run: the smoke map if its two files verify and load,
else exactly what the app did before the map existed (DB-Net for videos, the shipped
exhaust-ROI path for photos), and the result says why.  Photos and one-frame videos may
have other thresholds than videos; a run whose frame count was guessed wrong is done
again only when that would change something.  What happens when the map fails in the middle
of a run is in ``test_smoke_map_failure.py``.

Whole runs: only the networks are scripted (``ScriptedNetworks``); the frame analyzer,
the source, trackers, persistence rule, helper boxes and files are real.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from mlcore import dbnet, selftest, smoke_cver, smoke_map, smoke_map_source
from mlcore import pipeline as P
from mlcore.config import MLConfig
from mlcore.selftest import CheckResult, _check_smoke_source, smoke_source_line

from . import tiny_smoke_map as tiny
from .test_cver_rules import ScriptedSegmenter
from .test_smoke_before_helper_boxes import CAR, TRUCK, ScriptedNetworks, scripted_clip

NOT_FOUND = 'smoke map backbone not found (dinov3_vits16.safetensors); fetch it with: python tools/fetch_smoke_map.py'
DBNET_NOT_FOUND = 'DB-Net weights not found (Coarse2fine.pth); fetch them with: python tools/fetch_dbnet.py'

# 320x240 frames: a car above the vehicle threshold and a truck below it, each with a plume at its side.
CAR_ROW, TRUCK_ROW = (20, 40, 110, 120, 0.9, CAR), (200, 100, 290, 180, 0.3, TRUCK)
CAR_SMOKE, TRUCK_SMOKE = (48, 112, 96, 144), (224, 176, 272, 208)


@pytest.fixture(autouse=True)
def no_environment_override(monkeypatch):
    for name in ('ASG_SMOKE_SOURCE', 'ASG_SMOKE_MAP_STRIDE', 'ASG_SMOKE_HELPER_BOXES', 'ASG_SMOKE_EXTRAS_ON_CPU',
                 'ASG_DBNET_STRIDE'):
        monkeypatch.delenv(name, raising=False)


def config(**overrides):
    """The map with the default vehicle detector and as it is, uncorrected; its own detector is tested in
    ``test_vehicle_detector_choice.py``, the motion reader in ``test_smoke_motion_runs.py``."""
    return MLConfig(**{'device': 'cpu', 'enhance': False, 'plate_enabled': False, 'smoke_map_yolo_weights': '',
                       'smoke_motion': False, **overrides})


def must_not_run(*_args, **_kwargs):
    raise AssertionError('this must not run here')


@pytest.fixture
def networks(monkeypatch):
    """Which of the networks can be loaded; ``None``: ready, else the reason why not."""
    class Segmenter(ScriptedSegmenter):
        def __init__(self, _config=None):
            super().__init__([0.9])

        @staticmethod
        def resolved_mode():
            return 'unet'

    def use(smoke_map_problem=None, dbnet_problem=None, device='cpu', grid=ScriptedNetworks.grid, dbnet_grid=None):
        monkeypatch.setattr(P, 'SmokeSegmenter', Segmenter)
        monkeypatch.setattr(MLConfig, 'torch_device', lambda self: torch.device(device))
        monkeypatch.setattr(smoke_map, 'load_smoke_map', lambda *a: (
            (None, smoke_map_problem) if smoke_map_problem else ('map', '')))
        monkeypatch.setattr(dbnet, 'load_dbnet', lambda *a: (None, dbnet_problem) if dbnet_problem else ('dbnet', ''))
        monkeypatch.setattr(smoke_map, 'predict_map', lambda net, raw, device, video: grid(raw))
        monkeypatch.setattr(smoke_map, 'start_map', lambda net, raw, device: raw)
        monkeypatch.setattr(smoke_map, 'finish_map', grid)
        monkeypatch.setattr(dbnet, 'predict_grid', lambda net, raw, device: (dbnet_grid or grid)(raw))
        monkeypatch.setattr(P, 'empty_device_cache', lambda device: None)      # no real GPU in these tests

    return use


# --------------------------------------------------------------------------- #
# the order of the sources
# --------------------------------------------------------------------------- #
MEDIA = {'photo': ('image', 1), 'video': ('video', 40), 'video of unknown length': ('video', None),
         'one-frame video': ('video', 1)}


@pytest.mark.parametrize('media', MEDIA)
def test_the_smoke_map_comes_first_for_every_kind_of_media(networks, monkeypatch, media):
    networks()
    monkeypatch.setattr(dbnet, 'load_dbnet', must_not_run)
    gate = P._smoke_gate(config().validate(), *MEDIA[media])
    assert gate.ready and gate.as_result() == {
        'status': 'smoke_map', 'detector': 'dinov3_smoke_map', 'reason': '', 'dbnet_stride': None,
        'smoke_map_stride': 2, 'motion_reader': {'used': False, 'reason': (
            'switched off' if MEDIA[media][1] != 1 else 'a single frame has no motion')}}


@pytest.mark.parametrize('device, setting, stride', [
    ('cpu', 'auto', 2), ('mps', 'auto', 1), ('cuda:0', 'auto', 1), ('cpu', '1', 1), ('mps', '2', 2)])
def test_the_stride_follows_the_device(networks, device, setting, stride):
    networks(device=device)
    assert P._smoke_gate(config(smoke_map_stride=setting).validate(), 'video').stride == stride


@pytest.mark.parametrize('media, status, detector, own_reason', [
    ('video', 'dbnet_confirmed', 'dbnet+smokeunet', ''),
    ('video of unknown length', 'dbnet_confirmed', 'dbnet+smokeunet', ''),
    ('photo', 'still_image', 'smokeunet_exhaust_roi', P.SMOKE_REASON_STILL),
    ('one-frame video', 'still_image', 'smokeunet_exhaust_roi', P.SMOKE_REASON_SINGLE_FRAME),
])
def test_without_the_map_the_earlier_logic_decides_and_the_reason_is_kept(networks, media, status, detector,
                                                                          own_reason):
    networks(smoke_map_problem=NOT_FOUND)
    gate = P._smoke_gate(config().validate(), *MEDIA[media])
    before = P._smoke_gate(config(smoke_source='cver').validate(), *MEDIA[media])
    assert before.as_result() == {'status': status, 'detector': detector, 'reason': own_reason,
                                  'dbnet_stride': 2 if before.ready else None}
    why = (f'{own_reason}; ' if own_reason else '') + f'smoke map not used: {NOT_FOUND}'
    assert gate.as_result() == {**before.as_result(), 'reason': why}
    assert (gate.ready, gate.helper_boxes, gate.one_frame) == (before.ready, before.helper_boxes, before.one_frame)


def test_without_either_network_both_reasons_are_given(networks):
    networks(smoke_map_problem=NOT_FOUND, dbnet_problem=DBNET_NOT_FOUND)
    gate = P._smoke_gate(config().validate(), 'video')
    assert gate.status == 'fallback' and not gate.ready
    assert gate.reason == f'{DBNET_NOT_FOUND}; smoke map not used: {NOT_FOUND}'


@pytest.mark.parametrize('source, status', [('cver', 'dbnet_confirmed'), ('unet', 'off')])
def test_a_setting_can_start_further_down(networks, monkeypatch, source, status):
    networks()
    monkeypatch.setattr(smoke_map, 'load_smoke_map', must_not_run)
    assert P._smoke_gate(config(smoke_source=source).validate(), 'video').status == status
    monkeypatch.setenv('ASG_SMOKE_SOURCE', source)
    assert P._smoke_gate(config().validate(), 'video').status == status


def test_a_failing_check_of_the_map_is_a_reason_not_a_crash(networks, monkeypatch):
    networks()

    def broken(*_a):
        raise RuntimeError('mps went away')

    monkeypatch.setattr(smoke_map, 'load_smoke_map', broken)
    gate = P._smoke_gate(config().validate(), 'video')
    assert gate.status == 'dbnet_confirmed'
    assert gate.reason == 'smoke map not used: smoke map check failed (RuntimeError)'


def test_the_configured_files_are_the_ones_loaded(tmp_path, monkeypatch):
    """The real gate and loader on a small network; and without its file."""
    backbone, head = tmp_path / 'b.safetensors', tmp_path / 'h.pt'
    data = tiny.safetensors(tiny.backbone('plain'))
    backbone.write_bytes(data)
    torch.save({'meta': {'side': 160, 'head': tiny.HEADS['plain'], 'layers': (1, 2, 3),
                         'backbone_sha256': tiny.sha256(data)},
                'heads': [{k: torch.from_numpy(v) for k, v in tiny.head('plain').items()}]}, head)
    monkeypatch.setattr(smoke_map, 'SMOKE_MAP_BACKBONE_SHA256', tiny.sha256(data))
    monkeypatch.setattr(smoke_map, 'SMOKE_MAP_HEAD_SHA256', tiny.sha256(head.read_bytes()))
    cfg = config(smoke_map_backbone=str(backbone), smoke_map_head=str(head)).validate()
    smoke_map.clear_cache()
    try:
        gate = P._smoke_gate(cfg, 'video')
        assert gate.status == 'smoke_map' and gate.device == 'cpu'
        assert gate.grid_fn(tiny.picture(240, 320)).shape == (8, 10)
        backbone.unlink()
        monkeypatch.setattr(dbnet, 'load_dbnet', lambda *a: (None, DBNET_NOT_FOUND))
        gate = P._smoke_gate(cfg, 'video')
        assert gate.status == 'fallback' and 'smoke map backbone not found (b.safetensors)' in gate.reason
    finally:
        smoke_map.clear_cache()


# --------------------------------------------------------------------------- #
# helper boxes with the map
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('device', ['cpu', 'mps', 'cuda'])
@pytest.mark.parametrize('media', ['photo', 'video', 'one-frame video'])
def test_helper_boxes_are_on_for_every_device_unless_switched_off(networks, device, media):
    networks(device=device)
    assert P._smoke_gate(config().validate(), *MEDIA[media]).helper_boxes is True
    assert P._smoke_gate(config(smoke_helper_boxes='on').validate(), *MEDIA[media]).helper_boxes is True
    assert P._smoke_gate(config(smoke_helper_boxes='off').validate(), *MEDIA[media]).helper_boxes is False


@pytest.mark.parametrize('threshold, expected', [(0.15, False), (0.16, True), (0.35, True), (0.36, True), (0.75, True)])
def test_a_stricter_vehicle_threshold_keeps_them(networks, threshold, expected):
    """Unlike on the DB-Net path; a threshold down where they begin leaves none on either."""
    networks()
    cfg = config(conf_threshold=threshold)
    assert P._smoke_gate(cfg.validate(), 'video').helper_boxes is expected
    assert P._smoke_gate(cfg.validate(), 'image').helper_boxes is expected


def test_the_smoke_unets_stricter_threshold_is_not_used_for_the_map(networks):
    """0.70 is a threshold of the SmokeUNet; the map keeps its own with helper boxes."""
    networks()
    cfg = config().validate()
    gate, analyzer = P._smoke_gate(cfg, 'video'), P._FrameAnalyzer(cfg)
    P._use_smoke_map(analyzer, gate)
    assert analyzer.helper_boxes is True and analyzer.cver.config is cfg
    assert analyzer.cver.rule == cfg.smoke_map_regions(one_frame=False)


# --------------------------------------------------------------------------- #
# whole runs
# --------------------------------------------------------------------------- #
def run_video(monkeypatch, tmp_path, frames, name='out', progress=None, **overrides):
    clip = scripted_clip(monkeypatch, tmp_path, frames)
    return P.analyze_media(clip, tmp_path / name, config(**overrides), progress_cb=progress)


def run_photo(tmp_path, frame, name='out', **overrides):
    ScriptedNetworks.frames = [frame]
    image = np.random.default_rng(0).integers(0, 255, (240, 320, 3), dtype=np.uint8)
    image[0, 0, 0] = 0                                         # which scripted frame it is
    photo = tmp_path / 'photo.png'
    cv2.imwrite(str(photo), image)
    return P.analyze_media(photo, tmp_path / name, config(**overrides))


@pytest.fixture
def photo_networks(networks, monkeypatch):
    networks()
    monkeypatch.setattr(P.VehicleDetector, '_ensure_model', lambda self: ScriptedNetworks())


def files(folder):
    return sorted(p.relative_to(folder).as_posix() for p in Path(folder).rglob('*') if p.is_file())


def written(result):
    """The files the result names."""
    names = set(result['annotated_frames']) | {result['preview_path']}
    for vehicle in result['vehicles']:
        names |= {vehicle['crop_path'], (vehicle['smoke'] or {}).get('mask_path')}
    return sorted(names - {None})


def smoking(result):
    return [(v['track_index'], v['vehicle_type']) for v in result['vehicles'] if v['smoke']]


def test_a_video_on_the_map(networks, monkeypatch, tmp_path):
    networks()
    frames = [([CAR_ROW, TRUCK_ROW], [CAR_SMOKE, TRUCK_SMOKE])] * 8
    monkeypatch.setattr(dbnet, 'load_dbnet', must_not_run)
    clip = scripted_clip(monkeypatch, tmp_path, frames)
    monkeypatch.setattr(P.SmokeSegmenter, 'segment_many', must_not_run)
    result = P.analyze_media(clip, tmp_path / 'out', config())

    assert result['smoke_source'] == {'status': 'smoke_map', 'detector': 'dinov3_smoke_map', 'reason': '',
                                      'dbnet_stride': None, 'smoke_map_stride': 2,
                                      'motion_reader': {'used': False, 'reason': 'switched off'}}
    assert result['smoke_helper_boxes'] == {'used': True, 'failure': None}
    # the car, and the truck known only from helper boxes, on every frame: odd ones carry the region over
    assert sorted(set(smoking(result))) == [(0, 'car'), (1, 'vehicle')] and result['total_smoke'] == 16
    assert result['smoke_persistence']['applied'] is True
    assert result['smoke_persistence']['confirmed_vehicles'] == 2
    smoke = result['vehicles'][0]['smoke']
    assert smoke['confidence'] == pytest.approx(0.9) and smoke['area_ratio'] > 0
    mask = cv2.imread(str(tmp_path / 'out' / smoke['mask_path']), cv2.IMREAD_UNCHANGED)
    assert mask is not None and mask.shape[:2] == (smoke['mask_box']['height'], smoke['mask_box']['width'])
    assert round(mask.max() / 255, 2) == 0.9 and mask[0, 0] == 0
    # a skipped frame shows the mask file of the frame before it
    for track in (0, 1):
        masks = [v['smoke']['mask_path'] for v in result['vehicles'] if v['track_index'] == track]
        assert masks[::2] == masks[1::2] and len(set(masks)) == 4 and None not in masks
    json.dumps(result)
    assert files(tmp_path / 'out') == written(result)


def test_smoke_that_does_not_last_is_no_alarm(networks, monkeypatch, tmp_path):
    networks(device='mps')
    frames = [([CAR_ROW], [CAR_SMOKE] if i in (2, 7) else []) for i in range(10)]
    result = run_video(monkeypatch, tmp_path, frames)
    assert result['smoke_source']['smoke_map_stride'] == 1
    assert result['total_smoke'] == 0 and result['smoke_persistence']['discarded_regions'] == 2


def test_a_photo_on_the_map(photo_networks, monkeypatch, tmp_path):
    monkeypatch.setattr(P.SmokeSegmenter, 'segment_many', must_not_run)
    result = run_photo(tmp_path, ([CAR_ROW, TRUCK_ROW], [CAR_SMOKE, TRUCK_SMOKE]))
    assert result['smoke_source']['status'] == 'smoke_map'
    assert result['smoke_helper_boxes'] == {'used': True, 'failure': None}
    assert smoking(result) == [(0, 'car'), (1, 'vehicle')], 'one look is enough, for a helper box as well'
    assert result['smoke_persistence']['applied'] is False
    assert {e['track_index']: e['vehicle_type'] for e in result['identified_vehicles']} == {0: 'car', 1: 'vehicle'}
    assert files(tmp_path / 'out') == written(result)


def test_the_frames_of_a_video_and_only_those_are_read_as_such(photo_networks, monkeypatch, tmp_path):
    """Their maps may be smaller.  With a single sampled frame it is a video all the same."""
    frame, seen = ([CAR_ROW], [CAR_SMOKE]), []
    monkeypatch.setattr(smoke_map, 'predict_map', lambda net, raw, device, video: (
        seen.append(video) or ScriptedNetworks.grid(raw)))
    assert run_photo(tmp_path, frame)['total_smoke'] == 1 and seen == [False]
    for length, maps in ((1, 1), (4, 2)):
        seen.clear()
        assert run_video(monkeypatch, tmp_path, [frame] * length, f'video {length}')['total_smoke'] == length
        assert seen == [True] * maps


@pytest.mark.parametrize('boxed', [True, False])
@pytest.mark.parametrize('shape, grid_shape', [((1, 1), (56, 56)), ((2, 3), (37, 56))])
def test_a_photo_of_a_few_pixels(networks, monkeypatch, tmp_path, shape, grid_shape, boxed):
    """Whatever the networks make of it."""
    middle = np.zeros(grid_shape, np.float32)
    middle[grid_shape[0] // 4, grid_shape[1] // 4 + 1:][:2] = 0.95
    networks(grid=lambda raw: middle)
    car = {'vehicle_type': 'car', 'confidence': 0.9, 'bbox': {'x': 0, 'y': 0, 'w': shape[1], 'h': shape[0]}}
    monkeypatch.setattr(P.VehicleDetector, 'detect_with_helpers', lambda *a: ([car] if boxed else [], []))
    cv2.imwrite(str(tmp_path / 'photo.png'), np.full((*shape, 3), 90, np.uint8))
    result = P.analyze_media(tmp_path / 'photo.png', tmp_path / 'out', config())
    assert result['smoke_detector'] == {'source': 'smoke_map', 'backup': False, 'note': ''}
    assert smoking(result) == [(0, 'car') if boxed else (None, 'unidentified')]
    assert files(tmp_path / 'out') == written(result)


@pytest.mark.parametrize('blobs, expected', [([], []), ([CAR_SMOKE], [(0, 'car')]), ([TRUCK_SMOKE], [(1, 'vehicle')])],
                         ids=['clean', 'the car', 'the missed truck'])
def test_a_photos_helper_boxes_show_up_only_with_smoke(photo_networks, tmp_path, blobs, expected):
    result = run_photo(tmp_path, ([CAR_ROW, TRUCK_ROW], blobs))
    assert smoking(result) == expected
    assert result['total_vehicles'] == (2 if expected == [(1, 'vehicle')] else 1)
    off = run_photo(tmp_path, ([CAR_ROW, TRUCK_ROW], blobs), 'off', smoke_helper_boxes='off')
    assert off['total_vehicles'] == 1 and off['smoke_helper_boxes'] == {'used': False, 'failure': None}


def test_a_photo_without_the_map_gets_the_shipped_path(photo_networks, networks, monkeypatch, tmp_path):
    networks(smoke_map_problem=NOT_FOUND)
    monkeypatch.setattr(ScriptedSegmenter, 'segment_many', lambda self, rois, *, fallback=True: [
        (np.zeros(roi.shape[:2], np.float32), 0.0) for roi in rois])
    scripted = ([CAR_ROW, TRUCK_ROW], [CAR_SMOKE, TRUCK_SMOKE])
    result = run_photo(tmp_path, scripted)
    before = run_photo(tmp_path, scripted, 'before', smoke_source='cver')
    assert result['smoke_source'] == {**before['smoke_source'], 'reason': (
        f'{P.SMOKE_REASON_STILL}; smoke map not used: {NOT_FOUND}')}
    assert (before['smoke_detector']['backup'], result['smoke_detector']['backup']) == (False, True)
    for key in set(result) - {'smoke_source', 'smoke_detector', 'elapsed_seconds', 'plate_run'}:
        assert result[key] == before[key], key


# --------------------------------------------------------------------------- #
# photo thresholds, and videos whose number of frames was guessed wrong
# --------------------------------------------------------------------------- #
STRICT_PHOTOS = {'smoke_map_photo_confirm_threshold': 0.95}    # the scripted smoke has 0.9
ALIKE = {f'smoke_map{kind}_{name}': value for kind in ('', '_photo') for name, value in {
    'region_threshold': 0.3, 'min_blocks': 2, 'score': 'max', 'confirm_threshold': 0.4}.items()}
ALIKE.update(smoke_map_photo_unowned_threshold=0, smoke_map_unowned_min_strength=0)       # each has a rule of its own


@pytest.fixture
def passes(monkeypatch):
    """The frame counts of the passes a run made over its media."""
    seen = []
    original = P._smoke_gate
    monkeypatch.setattr(P, '_smoke_gate', lambda cfg, kind, planned=None, *failure: (
        seen.append(planned) or original(cfg, kind, planned, *failure)))
    return seen


def test_a_photo_and_a_one_frame_video_use_the_photo_thresholds(photo_networks, monkeypatch, tmp_path):
    frame = ([CAR_ROW], [CAR_SMOKE])
    assert run_photo(tmp_path, frame, **STRICT_PHOTOS)['total_smoke'] == 0
    assert run_photo(tmp_path, frame, 'b', smoke_map_confirm_threshold=0.95)['total_smoke'] == 1
    assert run_video(monkeypatch, tmp_path, [frame], 'c', **STRICT_PHOTOS)['total_smoke'] == 0
    assert run_video(monkeypatch, tmp_path, [frame] * 6, 'd', **STRICT_PHOTOS)['total_smoke'] == 6


@pytest.mark.parametrize('promised, yielded', [(8, 1), (1, 8), (None, 1), (None, 8)])
def test_a_wrong_frame_count_is_harmless_when_photos_and_videos_are_judged_alike(networks, monkeypatch, tmp_path,
                                                                                 passes, promised, yielded):
    networks()
    monkeypatch.setattr(P, '_planned_frames', lambda probe, cfg: promised)
    result = run_video(monkeypatch, tmp_path, [([CAR_ROW], [CAR_SMOKE])] * yielded, **ALIKE)
    assert passes == [promised], 'one pass is enough'
    assert result['frames_processed'] == yielded == result['total_smoke']
    assert result['smoke_source']['status'] == 'smoke_map'


@pytest.mark.parametrize('name, value', [
    ('region_threshold', 0.31), ('min_blocks', 3), ('score', 'top5'), ('confirm_threshold', 0.41),
    ('unowned_threshold', 0.6)])
def test_one_setting_apart_is_enough_for_a_second_pass(networks, monkeypatch, tmp_path, passes, name, value):
    networks()
    monkeypatch.setattr(P, '_planned_frames', lambda probe, cfg: 8)
    run_video(monkeypatch, tmp_path, [([CAR_ROW], [CAR_SMOKE])], **{**ALIKE, f'smoke_map_photo_{name}': value})
    assert passes == [8, 1]


@pytest.mark.parametrize('promised, yielded, runs, smoke', [
    (8, 1, [8, 1], 0), (None, 1, [None, 1], 0), (1, 8, [1, None], 8), (1, 1, [1], 0), (8, 8, [8], 8)])
def test_with_thresholds_of_their_own_the_run_is_done_again_with_the_right_ones(
        networks, monkeypatch, tmp_path, passes, promised, yielded, runs, smoke):
    networks()
    monkeypatch.setattr(P, '_planned_frames', lambda probe, cfg: promised)
    progress = []
    frames = [([CAR_ROW, TRUCK_ROW], [CAR_SMOKE])] * yielded
    result = run_video(monkeypatch, tmp_path, frames, progress=lambda pct, stage: progress.append(pct),
                       **STRICT_PHOTOS)
    assert passes == runs
    assert result['total_smoke'] == smoke and result['smoke_source']['status'] == 'smoke_map'
    assert progress == sorted(progress) and progress[-1] == 100
    assert files(tmp_path / 'out') == written(result), 'nothing is left of a discarded pass'


def test_a_wrong_probe_and_a_shrinking_video_end_after_two_repeats(networks, monkeypatch, tmp_path, passes):
    """The probe says one frame, the first pass sees three, the second one: no endless loop."""
    networks()
    clip = scripted_clip(monkeypatch, tmp_path, [([CAR_ROW], [CAR_SMOKE])] * 3)
    frames = list(P.iter_frames())
    yields = iter([3, 1, 1])
    monkeypatch.setattr(P, 'iter_frames', lambda *a, **k: iter(frames[:next(yields)]))
    monkeypatch.setattr(P, '_planned_frames', lambda probe, cfg: 1)
    result = P.analyze_media(clip, tmp_path / 'out', config(**STRICT_PHOTOS))
    assert passes == [1, None, 1] and result['frames_processed'] == 1 and result['total_smoke'] == 0


# --------------------------------------------------------------------------- #
# errors
# --------------------------------------------------------------------------- #
def broken_from(frame):
    def grid(raw):
        if ScriptedNetworks.index(raw) >= frame:
            raise RuntimeError('MPS backend out of memory')
        return ScriptedNetworks.grid(raw)

    return grid


def fail(*_args, **_kwargs):
    raise RuntimeError('injected')


@pytest.mark.parametrize('module, name', [
    (smoke_map, 'load_smoke_map'), (smoke_cver, 'resolve_stride'), (smoke_map_source.MapSource, '__init__')])
def test_an_error_while_the_map_is_set_up_picks_the_next_source(networks, monkeypatch, tmp_path, module, name):
    networks()
    clip = scripted_clip(monkeypatch, tmp_path, [([CAR_ROW], [CAR_SMOKE])] * 6)
    real, calls = getattr(module, name), []

    def fail_once(*args, **kwargs):                            # DB-Net uses resolve_stride as well
        calls.append(name)
        return fail() if len(calls) == 1 else real(*args, **kwargs)

    monkeypatch.setattr(module, name, fail_once)
    result = P.analyze_media(clip, tmp_path / 'out', config())
    assert result['smoke_source']['status'] == 'dbnet_confirmed' and result['total_smoke'] == 6
    assert result['smoke_source']['reason'] == 'smoke map not used: smoke map check failed (RuntimeError)'


@pytest.mark.parametrize('module, name', [
    (smoke_map, 'predict_map'), (smoke_cver, 'block_regions'), (smoke_cver, 'assign_regions'),
    (smoke_map_source, 'region_strength'), (smoke_map_source, '_region_crop'),
    (smoke_cver, 'extract_features'), (smoke_map_source.MapSource, 'score')])
@pytest.mark.parametrize('kind', ['photo', 'video'])
def test_an_error_anywhere_in_the_map_step_never_ends_the_analysis(photo_networks, monkeypatch, tmp_path, kind,
                                                                    module, name):
    monkeypatch.setattr(ScriptedSegmenter, 'segment_many', lambda self, rois, *, fallback=True: [
        (np.zeros(roi.shape[:2], np.float32), 0.0) for roi in rois])
    frame = ([CAR_ROW, TRUCK_ROW], [CAR_SMOKE, TRUCK_SMOKE])
    monkeypatch.setattr(module, name, staticmethod(fail) if name == 'score' else fail)
    result = run_photo(tmp_path, frame) if kind == 'photo' else run_video(monkeypatch, tmp_path, [frame] * 4)
    assert result['frames_processed'] == result['total_vehicles'] == (1 if kind == 'photo' else 4)
    assert result['smoke_source']['status'] != 'smoke_map', 'some of these are steps of DB-Net too: it fails as well'
    assert 'smoke map not used: it failed during the run (RuntimeError) at frame 0' in result['smoke_source']['reason']
    assert files(tmp_path / 'out') == written(result)


@pytest.mark.parametrize('first_bad', [0, 1, 5])
def test_a_failing_helper_step_changes_nothing_for_the_vehicles(networks, monkeypatch, tmp_path, first_bad):
    """The map keeps its thresholds, whether helper boxes run, are switched off or fail part-way."""
    networks(device='mps')
    frames = [([CAR_ROW, TRUCK_ROW], [CAR_SMOKE, TRUCK_SMOKE])] * 8
    off = run_video(monkeypatch, tmp_path, frames, 'off', smoke_helper_boxes='off')
    real = smoke_cver.RegionSource.analyze_helpers

    def analyze_helpers(self, *args, index):
        return fail() if index >= first_bad else real(self, *args, index=index)

    monkeypatch.setattr(smoke_cver.RegionSource, 'analyze_helpers', analyze_helpers)
    result = run_video(monkeypatch, tmp_path, frames)
    assert result['smoke_source']['status'] == 'smoke_map'
    assert result['smoke_helper_boxes'] == {'used': True, 'failure': 'RuntimeError'}

    def cars(run):
        return [{**v, 'vehicle_index': 0, 'crop_path': '', 'smoke': {**v['smoke'], 'mask_path': ''}}
                for v in run['vehicles'] if v['vehicle_type'] == 'car']

    assert len(cars(off)) == 8 and cars(result) == cars(off)


def test_when_the_stand_in_fails_too_both_reasons_are_given(networks, monkeypatch, tmp_path):
    networks(smoke_map_problem=NOT_FOUND, grid=broken_from(2))
    result = run_video(monkeypatch, tmp_path, [([CAR_ROW], [CAR_SMOKE])] * 6)
    reason = result['smoke_source']['reason']
    assert result['smoke_source']['status'] == 'fallback'
    assert reason.startswith('DB-Net failed during the run (RuntimeError) at frame 2; that frame and the rest used')
    assert reason.endswith(f'; smoke map not used: {NOT_FOUND}')


@pytest.mark.parametrize('kind, reason', [('video', P.SMOKE_REASON_NO_FRAMES), ('photo', P.SMOKE_REASON_NO_PICTURE)])
def test_without_a_single_processed_frame_no_detector_is_named(photo_networks, monkeypatch, tmp_path, kind, reason):
    monkeypatch.setattr(P._FrameAnalyzer, 'process', must_not_run)     # every frame fails
    frame = ([CAR_ROW], [CAR_SMOKE])
    result = run_photo(tmp_path, frame) if kind == 'photo' else run_video(monkeypatch, tmp_path, [frame] * 4)
    assert result['frames_processed'] == 0
    assert result['smoke_source'] == {'status': 'fallback', 'detector': 'none', 'reason': reason, 'dbnet_stride': None}


# --------------------------------------------------------------------------- #
# what the launcher, warm-up and the self test say
# --------------------------------------------------------------------------- #
def test_the_status_lines(networks):
    networks(device='mps')
    assert smoke_cver.status_lines(config()) == [
        'smoke detector: smoke map (photos and videos)',
        'smoke map on mps: photos; in videos every sampled frame; motion reader not used (switched off)',
        'vehicle detector: yolo11n',
        'helper boxes: on (low-confidence vehicle boxes, smoke step only)']
    networks(device='cpu')
    assert smoke_cver.status_lines(config(smoke_helper_boxes='off'))[1:] == [
        'smoke map on cpu: photos; in videos every other sampled frame, regions carried over in between; '
        'motion reader not used (switched off)',
        'vehicle detector: yolo11n', 'helper boxes: off']


def test_the_status_line_of_a_stand_in_gives_the_reason(networks):
    networks(smoke_map_problem=NOT_FOUND)
    lines = smoke_cver.status_lines(config())
    assert lines[0] == f'{smoke_cver.STATUS_READY} (fallback: smoke map not used: {NOT_FOUND})'
    assert lines[-1] == smoke_cver.STILLS_NOTE
    networks(smoke_map_problem=NOT_FOUND, dbnet_problem=DBNET_NOT_FOUND)
    assert smoke_cver.status_lines(config()) == [
        f'smoke detector: SmokeUNet exhaust ROI (fallback: {DBNET_NOT_FOUND}; smoke map not used: {NOT_FOUND})']


def test_warm_up_loads_the_map_and_reports_it(networks, monkeypatch):
    networks()
    monkeypatch.setattr(P.VehicleDetector, 'warmup', lambda self: True)
    monkeypatch.setattr(P.SmokeSegmenter, 'warmup', lambda self: True, raising=False)
    monkeypatch.setattr(P.SmokeSegmenter, 'mode', 'unet', raising=False)
    assert P.warmup(config())['smoke_source']['status'] == 'smoke_map'


@pytest.mark.parametrize('announced, kind, status, ok', [
    ('smoke_map', 'image', 'smoke_map', True), ('smoke_map', 'image', 'still_image', False),
    ('smoke_map', 'video', 'smoke_map', True), ('smoke_map', 'video', 'fallback', False),
    ('dbnet_confirmed', 'image', 'still_image', True), ('dbnet_confirmed', 'image', 'smoke_map', False),
    ('off', 'image', 'off', True),
])
def test_the_self_test_expects_what_warm_up_announced(announced, kind, status, ok):
    check = CheckResult(name='sample', kind=kind)
    _check_smoke_source(check, {'smoke_source': {'status': status, 'reason': 'why'}, 'frames_processed': 9}, announced)
    assert check.ok is ok


@pytest.mark.parametrize('status, segmenter, asked, used, enforced', [
    ('smoke_map', 'unet', None, 'real', True), ('smoke_map', 'classical', None, 'real', True),
    ('dbnet_confirmed', 'unet', None, 'painted', True), ('fallback', 'classical', None, 'painted', False),
    ('off', 'unet', None, 'painted', True), ('smoke_map', 'unet', 'painted', 'painted', True)])
def test_the_self_test_takes_the_samples_that_fit_the_detector(
        monkeypatch, tmp_path, status, segmenter, asked, used, enforced):
    """The map reports no smoke on painted plumes, the other detectors miss some of the real ones."""
    for name in ('real', 'painted'):
        (tmp_path / name).mkdir()
        for file in ('README.md', f'{name}_smoking.jpg'):
            (tmp_path / name / file).write_bytes(b'')
    monkeypatch.setattr(selftest, 'REAL_SAMPLE_MEDIA_DIR', tmp_path / 'real')
    monkeypatch.setattr(selftest, 'SAMPLE_MEDIA_DIR', tmp_path / 'painted')
    monkeypatch.setattr(selftest, 'warmup', lambda cfg: {
        'device': 'cpu', 'segmenter_mode': segmenter, 'segmenter_ready': True, 'smoke_source': {'status': status}})
    seen = []
    monkeypatch.setattr(selftest, 'check_sample', lambda path, root, cfg, enforce_smoke, expected_video_source: (
        seen.append((path.parent.name, path.name, enforce_smoke, expected_video_source))
        or CheckResult(path.name, 'image')))
    assert selftest.main(['--media', str(tmp_path / asked)] if asked else []) == 0
    assert seen == [(used, f'{used}_smoking.jpg', enforced, status)]


@pytest.mark.parametrize('status, hint', [('smoke_map', False), ('off', True)])
def test_the_self_test_without_its_samples_says_so(monkeypatch, tmp_path, caplog, status, hint):
    monkeypatch.setattr(selftest, 'REAL_SAMPLE_MEDIA_DIR', tmp_path / 'real')
    monkeypatch.setattr(selftest, 'SAMPLE_MEDIA_DIR', tmp_path / 'painted')
    monkeypatch.setattr(selftest, 'warmup', lambda cfg: {'smoke_source': {'status': status}})
    assert selftest.run() == 2
    assert ('tools/make_samples.py' in caplog.text) is hint, 'which makes the painted ones only'
    assert str(tmp_path / ('painted' if hint else 'real')) in caplog.text


def test_the_self_test_names_the_source(networks):
    networks()
    line = smoke_source_line(P._smoke_gate(config().validate(), 'video').as_result())
    assert line == ('smoke   : photos and videos -- smoke map (videos: on every other sampled frame, regions carried '
                    'over; motion reader not used: switched off)')
    networks(smoke_map_problem=NOT_FOUND)
    line = smoke_source_line(P._smoke_gate(config().validate(), 'video').as_result())
    assert 'DB-Net regions confirmed by SmokeUNet' in line and line.endswith(f'fallback: smoke map not used: {NOT_FOUND}')

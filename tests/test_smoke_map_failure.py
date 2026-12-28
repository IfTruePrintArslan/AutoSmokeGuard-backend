"""
The smoke map failing in the middle of a file.

The frame gets a second try, with the GPU's cache emptied.  If that fails as well, the whole
file is analysed again as if there were no map: the result is the one the next smoke source
gives by itself, with its own rule, vehicle detector and thresholds, and nothing of the first
pass is left in it or on the disk.

Whole runs with scripted networks, as in ``test_smoke_map_gate.py``.
"""
import weakref
from collections import Counter

import numpy as np
import pytest
import torch

from mlcore import config as config_mod
from mlcore import pipeline as P

from .test_cver_rules import ScriptedSegmenter
from .test_plate_pipeline import plates  # noqa: F401  (fixture: scripted plate reader)
from .test_smoke_before_helper_boxes import ScriptedNetworks, scripted_clip
from .test_smoke_map_gate import (  # noqa: F401  (fixtures)
    CAR_ROW,
    CAR_SMOKE,
    DBNET_NOT_FOUND,
    TRUCK_ROW,
    TRUCK_SMOKE,
    config,
    files,
    networks,
    no_environment_override,
    passes,
    run_photo,
    smoking,
)
from .test_smoke_map_rule import map_of

CLIPS = {
    'a car and an unsure truck': [([CAR_ROW, TRUCK_ROW], [(*CAR_SMOKE, 0.9), (*TRUCK_SMOKE, 0.9)])] * 8,
    'an unsure truck alone': [([TRUCK_ROW], [(*TRUCK_SMOKE, 0.9)])] * 8,       # the map runs for the helper step only
    'smoke without a vehicle': [([], [(*CAR_SMOKE, 0.95)])] * 8,
}


def failed_at(frame):
    return f'smoke map not used: it failed during the run (RuntimeError) at frame {frame}, twice; ' \
           'the whole file was analysed again'


class Failing:
    """The map of ``map_of``; on *frames* it fails the first *times* it is asked."""

    def __init__(self, *frames, times=10 ** 6):
        self.frames, self.times, self.asked = frames, times, Counter()

    def __call__(self, raw):
        frame = ScriptedNetworks.index(raw)
        self.asked[frame] += 1
        if frame in self.frames and self.asked[frame] <= self.times:
            raise RuntimeError('MPS backend out of memory')
        return map_of(raw)


@pytest.fixture
def run(networks, monkeypatch, tmp_path):  # noqa: F811
    """Analyse a clip of scripted frames; DB-Net sees the same smoke as the map, and never fails."""
    def analyse(frames, name='out', grid=map_of, device='mps', dbnet_problem=None, progress=None, **settings):
        networks(device=device, grid=grid, dbnet_grid=map_of, dbnet_problem=dbnet_problem)
        clip = scripted_clip(monkeypatch, tmp_path, frames)
        return P.analyze_media(clip, tmp_path / name, config(**settings), progress_cb=progress)

    return analyse


def findings(result, *without):
    """The result without the timings and the keys *without*."""
    return {key: value for key, value in result.items() if key not in {'elapsed_seconds', 'plate_run', *without}}


# --------------------------------------------------------------------------- #
# a second try
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('clip', CLIPS)
@pytest.mark.parametrize('device, bad', [('mps', 0), ('mps', 3), ('mps', 7), ('cpu', 0), ('cpu', 4)])
def test_a_frame_that_works_the_second_time_changes_nothing(run, monkeypatch, tmp_path, plates,  # noqa: F811
                                                            clip, device, bad):
    """On the CPU the map runs on every other frame, and the next one takes the regions of the repeated one over."""
    settings = {'device': device, 'plate_enabled': True}
    fine = run(CLIPS[clip], 'fine', **settings)
    emptied, once = [], Failing(bad, times=1)
    monkeypatch.setattr(P.MLConfig, 'torch_device', lambda self: torch.device(device))
    real = P._FrameAnalyzer._source_smoke
    monkeypatch.setattr(P._FrameAnalyzer, '_source_smoke', lambda self, *a: (
        monkeypatch.setattr(P, 'empty_device_cache', emptied.append) or real(self, *a)))
    result = run(CLIPS[clip], grid=once, **settings)
    assert fine['total_smoke'] > 0 and fine['smoke_source']['status'] == 'smoke_map'
    assert findings(result) == findings(fine)
    assert files(tmp_path / 'out') == files(tmp_path / 'fine')
    assert once.asked[bad] == 2 and emptied == [torch.device(device)]


def test_the_cache_is_emptied_when_the_failed_run_has_let_go_of_it(networks, monkeypatch, tmp_path):  # noqa: F811
    class Tensor:
        pass

    held, seen = [], []

    def grid(_raw):
        activations = Tensor()
        held.append(weakref.ref(activations))
        raise RuntimeError('MPS backend out of memory')

    monkeypatch.setattr(P.logger, 'disabled', True)            # pytest keeps the log's errors, with their frames
    networks(device='mps', grid=grid, dbnet_grid=map_of)
    monkeypatch.setattr(P, 'empty_device_cache', lambda device: seen.append([ref() is None for ref in held]))
    P.analyze_media(scripted_clip(monkeypatch, tmp_path, CLIPS['smoke without a vehicle']), tmp_path / 'out', config())
    assert seen == [[True], [True, True]]


@pytest.mark.parametrize('device', ['mps', 'cuda:1', 'cpu'])
@pytest.mark.parametrize('error', [None, RuntimeError('no such device')])
def test_emptying_the_cache(monkeypatch, device, error):
    called = []

    def empty(name):
        def cache():
            called.append(name)
            if error:
                raise error
        return cache

    monkeypatch.setattr(torch.mps, 'empty_cache', empty('mps'))
    monkeypatch.setattr(torch.cuda, 'empty_cache', empty('cuda'))
    config_mod.empty_device_cache(torch.device(device))
    assert called == ([] if device == 'cpu' else [device.split(':')[0]])


# --------------------------------------------------------------------------- #
# the whole file again
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('dbnet_problem', [None, DBNET_NOT_FOUND], ids=['DB-Net next', 'the shipped path next'])
@pytest.mark.parametrize('first_bad', [0, 1, 7])
@pytest.mark.parametrize('clip', CLIPS)
def test_a_map_that_keeps_failing_is_as_good_as_none(run, monkeypatch, tmp_path, plates,  # noqa: F811
                                                     clip, first_bad, dbnet_problem):
    if dbnet_problem:
        unet_says(monkeypatch, lambda frame: True)
    settings = {'dbnet_problem': dbnet_problem, 'plate_enabled': True}
    alone = run(CLIPS[clip], 'alone', smoke_source='cver', **settings)
    broken = Failing(*range(first_bad, 8))
    result = run(CLIPS[clip], grid=broken, **settings)
    assert findings(result, 'smoke_source', 'smoke_detector') == findings(alone, 'smoke_source', 'smoke_detector')
    assert files(tmp_path / 'out') == files(tmp_path / 'alone')
    reason = '; '.join(filter(None, (dbnet_problem, failed_at(first_bad))))
    assert result['smoke_source'] == {**alone['smoke_source'], 'reason': reason}
    assert result['frames_processed'] == 8 and broken.asked[first_bad] == 2 == broken.asked.total() - first_bad


def test_the_log_has_both_failures(run, caplog):
    with caplog.at_level('WARNING', logger='asg.ml'):
        run(CLIPS['a car and an unsure truck'], grid=Failing(3, 4))
    said = [r.getMessage() for r in caplog.records if 'Smoke source' in r.getMessage()]
    assert said == [f'Smoke source (the smoke map) failed on sampled frame 3 (RuntimeError); {step}.' for step in (
        'it gets a second try', 'the whole file is analysed again with the next smoke source')]


def unet_says(monkeypatch, when):
    """The SmokeUNet finds dense smoke under the vehicle on the frames *when* names."""
    calls = iter(range(10 ** 6))
    monkeypatch.setattr(ScriptedSegmenter, 'segment_many', lambda self, rois, *, fallback=True: [
        (np.full(roi.shape[:2], 0.9 if smokes else 0.0, np.float32), 0.9 if smokes else 0.0)
        for smokes in [when(next(calls))] for roi in rois])


@pytest.mark.parametrize('first_bad', [0, 1])
def test_one_faint_hit_of_the_map_does_not_outweigh_the_next_source(run, monkeypatch, first_bad):
    """The SmokeUNet sees smoke on all 12 frames; the map had 0.25 on the first one, which no vehicle passes with."""
    unet_says(monkeypatch, lambda frame: True)
    result = run([([CAR_ROW], [(*CAR_SMOKE, 0.25)])] * 12, grid=Failing(*range(first_bad, 12)),
                 dbnet_problem=DBNET_NOT_FOUND)
    assert result['total_smoke'] == 12 and result['smoke_persistence']['rule'] == {
        'min_hits': 4, 'min_run': 3, 'min_fraction': 0.30}


def test_the_next_source_keeps_its_own_rule_on_a_long_video(run, monkeypatch):
    """22 of 200 rows, all within 40: enough on the best 60 rows, as the map counts, too few of all of them."""
    unet_says(monkeypatch, lambda frame: 100 <= frame < 140 and frame % 2 == 0 or frame in (101, 103))
    result = run([([CAR_ROW], [(*CAR_SMOKE, 0.9)])] * 200, grid=Failing(0), dbnet_problem=DBNET_NOT_FOUND)
    assert result['frames_processed'] == 200 and result['total_smoke'] == 0
    assert result['smoke_persistence']['applied'] is True


def test_smoke_without_a_vehicle_survives_one_failure(run):
    result = run([([], [(*CAR_SMOKE, 0.95)])] * 60, grid=Failing(59, times=1))
    assert smoking(result) == [(None, 'unidentified')] * 60


def test_a_photo(networks, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(P.VehicleDetector, '_ensure_model', lambda self: ScriptedNetworks())
    unet_says(monkeypatch, lambda frame: True)
    frame = ([CAR_ROW, TRUCK_ROW], [(*CAR_SMOKE, 0.9), (*TRUCK_SMOKE, 0.9)])
    networks(grid=map_of)
    fine = run_photo(tmp_path, frame, 'fine')
    alone = run_photo(tmp_path, frame, 'alone', smoke_source='cver')
    networks(grid=Failing(0, times=1))
    assert findings(run_photo(tmp_path, frame, 'twice')) == findings(fine)
    networks(grid=Failing(0))
    result = run_photo(tmp_path, frame)
    assert findings(result, 'smoke_source', 'smoke_detector') == findings(alone, 'smoke_source', 'smoke_detector')
    assert result['smoke_source'] == {**alone['smoke_source'],
                                      'reason': f'{P.SMOKE_REASON_STILL}; {failed_at(0)}'}
    assert smoking(result) == [(0, 'car')] and files(tmp_path / 'out') == files(tmp_path / 'alone')


def test_with_a_wrong_number_of_frames_on_top(networks, monkeypatch, tmp_path, passes):  # noqa: F811
    """Eight frames promised, three come and the map fails on the last; the next time there is only one."""
    networks(device='mps', grid=Failing(2), dbnet_grid=map_of)
    unet_says(monkeypatch, lambda frame: True)
    clip = scripted_clip(monkeypatch, tmp_path, CLIPS['a car and an unsure truck'])
    frames, yields = list(P.iter_frames()), iter([3, 1, 1])
    monkeypatch.setattr(P, 'iter_frames', lambda *a, **k: iter(frames[:next(yields)]))
    result = P.analyze_media(clip, tmp_path / 'out', config())
    # Three passes; in the last two the gate also asks itself for the source after the map.
    assert passes == [8, 8, 8, 1, 1] and result['frames_processed'] == 1
    assert result['smoke_source']['status'] == 'still_image'
    assert result['smoke_source']['reason'] == f'{P.SMOKE_REASON_SINGLE_FRAME}; {failed_at(2)}'


@pytest.mark.parametrize('dbnet_problem', [None, DBNET_NOT_FOUND], ids=['DB-Net next', 'the shipped path next'])
def test_when_more_frames_come_than_promised(networks, monkeypatch, tmp_path, dbnet_problem):  # noqa: F811
    """One frame promised, eight come: a photo to the map, which fails, then a video to whatever is next."""
    unet_says(monkeypatch, lambda frame: True)
    monkeypatch.setattr(P, '_planned_frames', lambda probe, cfg: 1)

    def analyse(name, **settings):
        networks(device='mps', grid=Failing(0), dbnet_grid=map_of, dbnet_problem=dbnet_problem)
        clip = scripted_clip(monkeypatch, tmp_path, CLIPS['a car and an unsure truck'])
        return P.analyze_media(clip, tmp_path / name, config(**settings))

    result, alone = analyse('out'), analyse('alone', smoke_source='cver')
    assert result['frames_processed'] == 8 and result['total_smoke'] >= 8
    assert findings(result, 'smoke_source', 'smoke_detector') == findings(alone, 'smoke_source', 'smoke_detector')
    assert files(tmp_path / 'out') == files(tmp_path / 'alone')
    assert result['smoke_source']['status'] == alone['smoke_source']['status']
    assert result['smoke_source']['reason'].endswith(failed_at(0))


def test_the_next_file_has_the_map_again(run):
    clip = CLIPS['a car and an unsure truck']
    assert run(clip, grid=Failing(0))['smoke_source']['status'] == 'dbnet_confirmed'
    assert run(clip, 'next')['smoke_source']['status'] == 'smoke_map'


# --------------------------------------------------------------------------- #
# progress meanwhile
# --------------------------------------------------------------------------- #
def test_the_progress_stands_still_and_never_goes_back(run):
    seen = []
    run(CLIPS['a car and an unsure truck'], grid=Failing(6), progress=lambda *report: seen.append(report))
    percents = [percent for percent, _stage in seen]
    assert percents == sorted(percents) and seen[-1] == (100, 'done')
    before = seen[len([p for p in percents if p < 60]) - 1]
    assert before[1] == 'segmenting' and percents[-1] == 100
    stages = list(dict.fromkeys(stage for _percent, stage in seen))
    assert stages == ['loading', 'detecting', 'segmenting', 'aggregating', 'writing artifacts', 'done']
    assert len([seen[i] for i in range(1, len(seen)) if seen[i][1] != seen[i - 1][1]]) == 5, 'one after the other'
    assert max(Counter(seen).values()) >= 8, 'the host is asked all the same, on every frame'


def test_the_second_pass_can_be_cancelled(networks, monkeypatch, tmp_path):  # noqa: F811
    class Cancelled(BaseException):
        pass

    again = []

    def dbnet_grid(raw):
        again.append(ScriptedNetworks.index(raw))
        return map_of(raw)

    def progress(_percent, _stage):
        if again:
            raise Cancelled

    networks(device='mps', grid=Failing(7), dbnet_grid=dbnet_grid)
    clip = scripted_clip(monkeypatch, tmp_path, CLIPS['a car and an unsure truck'])
    with pytest.raises(Cancelled):
        P.analyze_media(clip, tmp_path / 'out', config(), progress_cb=progress)
    assert again == [0], 'on its first frame, although the first pass had got further'

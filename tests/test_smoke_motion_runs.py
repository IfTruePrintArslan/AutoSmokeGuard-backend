"""
Whole runs with the motion reader: in a video every smoke map is the corrected one, and
everything after the map works on that.

Only the networks are scripted (``ScriptedNetworks``, and ``ScriptedReader`` for the heads);
the pictures the reader is asked with are made by the run itself, from a clip that moves.
What the reader does with them is in ``test_smoke_motion.py``.
"""
import threading

import numpy as np
import pytest

from health.views import _ml_asset_status
from mlcore import pipeline as P
from mlcore import smoke_cver, smoke_map, smoke_motion
from mlcore.config import MLConfig
from mlcore.selftest import smoke_source_line
from mlcore.smoke_map import predict_map
from mlcore.smoke_motion import PictureSettings

from . import smoke_motion_reference as reference
from . import tiny_smoke_map as tiny
from .test_smoke_before_helper_boxes import ScriptedNetworks, scripted_clip
from .test_smoke_map import CPU, files  # noqa: F401  (fixture)
from .test_smoke_map_failure import findings
from .test_smoke_map_gate import (  # noqa: F401  (fixtures)
    CAR_ROW,
    CAR_SMOKE,
    config,
    must_not_run,
    networks,
    no_environment_override,
    passes,
    photo_networks,
    run_photo,
)
from .test_smoke_map_rule import map_of
from .test_smoke_motion import (  # noqa: F401  (fixtures)
    CONSTANTS,
    REACH,
    assert_same_pictures,
    by_the_training_code,
    motion_file,
    motion_files,
    pan,
    settled,
    stream,
)

USED, OFF = {'used': True, 'reason': ''}, {'used': False, 'reason': 'switched off'}
ONE_FRAME = {'used': False, 'reason': 'a single frame has no motion'}
SMOKING, CLEAN = ([CAR_ROW], [CAR_SMOKE]), ([CAR_ROW], [])
#: The strength that smoke needs, of a vehicle and without one: on the plain map and on the corrected one.
LINES = {'smoke_map_min_strength': 0.5, 'smoke_map_unowned_min_strength': 0.6,
         'smoke_motion_min_strength': 0.8, 'smoke_motion_unowned_min_strength': 0.9}
SWAPPED = dict(zip(LINES, [0.8, 0.9, 0.5, 0.6]))
SAME = dict.fromkeys(LINES, 0.7)


class ScriptedReader:
    """The heads: *answer* turns the map of a frame into the corrected one."""

    settings = PictureSettings.from_meta(CONSTANTS, patch=16)

    def __init__(self, answer=lambda grid: grid):
        self.answer, self.asked = answer, []

    def look(self, picture, _part):
        return picture

    def corrected(self, grid, frame, motion):
        self.asked.append((grid, frame, motion))
        return self.answer(grid)


@pytest.fixture
def run(networks, monkeypatch, tmp_path):  # noqa: F811
    """Analyse a panned clip of scripted frames with *reader* in the place of the heads (``None``: the real loader).

    Frame ``i`` is frame ``5 * i`` of the file; ``run.raw`` has the pictures.
    """
    def analyse(frames, reader=None, name='out', device='mps', grid=ScriptedNetworks.grid, progress=None, **settings):
        networks(device=device, grid=grid, dbnet_grid=ScriptedNetworks.grid)
        if reader is not None:
            monkeypatch.setattr(smoke_motion, 'load_motion_reader', lambda *a: (reader, ''))
        clip = scripted_clip(monkeypatch, tmp_path, frames)
        analyse.raw = pan(len(frames), 240, 320)
        for i, picture in enumerate(analyse.raw):
            picture[0, 0, 0] = i                                       # which scripted frame it is
        monkeypatch.setattr(P, 'iter_frames', lambda *a, **kw: stream(analyse.raw))
        return P.analyze_media(clip, tmp_path / name, config(**{'smoke_motion': True, **settings}),
                               progress_cb=progress)

    return analyse


# --------------------------------------------------------------------------- #
# a video
# --------------------------------------------------------------------------- #
def test_smoke_that_only_the_reader_sees_is_an_alarm_and_smoke_it_takes_away_is_none(run):
    smoke = np.zeros((15, 20), np.float32)
    x0, y0, x1, y1 = CAR_SMOKE
    smoke[y0 // 16:y1 // 16, x0 // 16:x1 // 16] = 0.95
    found = run([CLEAN] * 8, ScriptedReader(lambda grid: smoke))
    assert found['total_smoke'] == 8 and found['vehicles'][0]['smoke']['confidence'] == pytest.approx(0.95)
    assert found['smoke_source'] == {
        'status': 'smoke_map', 'detector': 'dinov3_smoke_map', 'reason': '', 'dbnet_stride': None,
        'smoke_map_stride': 1, 'motion_reader': USED}
    gone = run([SMOKING] * 8, ScriptedReader(np.zeros_like), 'gone')
    assert gone['total_smoke'] == 0 and gone['smoke_source']['motion_reader'] == USED
    assert run([SMOKING] * 8, name='alone', smoke_motion=False)['total_smoke'] == 8


@pytest.mark.parametrize('device, stride', [('mps', 1), ('cpu', 2)])
def test_every_map_is_corrected_with_the_pictures_of_its_own_frame(run, device, stride):
    """Where the map runs on every other frame the motion still comes from all of them."""
    reader = ScriptedReader()
    result = run([SMOKING if i % 3 else CLEAN for i in range(13)], reader, device=device)
    assert result['frames_processed'] == 13 and result['smoke_source']['smoke_map_stride'] == stride
    assert_same_pictures([asked[1:] for asked in reader.asked], reference.pictures(run.raw)[::stride])
    for i, (grid, _small, _motion) in zip(range(0, 13, stride), reader.asked, strict=True):
        np.testing.assert_array_equal(grid, ScriptedNetworks.grid(run.raw[i]))


@pytest.mark.parametrize('clip', [[SMOKING] * 8, [([], [CAR_SMOKE])] * 8, [CLEAN] * 8])
def test_a_reader_that_changes_nothing_changes_nothing(run, clip):
    """Frames, times and results are those of a run without it, although it looks at frames ahead."""
    with_it = run(clip, ScriptedReader(), 'with', **SAME)
    without = run(clip, name='without', smoke_motion=False, **SAME)
    assert findings(with_it, 'smoke_source') == findings(without, 'smoke_source')
    assert with_it['smoke_source'] == {**without['smoke_source'], 'motion_reader': USED}


def test_the_whole_chain_with_small_networks(motion_files, monkeypatch, tmp_path):  # noqa: F811
    """What the regions are taken from is the map of the training code, corrected by the training code."""
    path, net = motion_files(motion_file((4, 5)))
    seen, original = [], smoke_cver.block_regions
    monkeypatch.setattr(smoke_cver, 'block_regions', lambda grid, *a: seen.append(grid) or original(grid, *a))
    clip, raw = scripted_clip(monkeypatch, tmp_path, [CLEAN] * 7), pan(7, 240, 320)
    for picture in raw:
        picture[0, 0, 0] = 0
    monkeypatch.setattr(P, 'iter_frames', lambda *a, **kw: stream(raw))
    result = P.analyze_media(clip, tmp_path / 'out', config(
        smoke_motion=True, smoke_motion_weights=str(path), smoke_map_stride='1',
        smoke_map_backbone=str(tmp_path / 'backbone.safetensors'), smoke_map_head=str(tmp_path / 'head.pt')))
    assert result['smoke_source']['motion_reader'] == USED and len(seen) == 7
    for grid, picture, (small, motion) in zip(seen, raw, reference.pictures(raw)):
        want = by_the_training_code(net, (4, 5), predict_map(net, picture, CPU), small, motion)
        np.testing.assert_allclose(grid, want, atol=1e-3)


# --------------------------------------------------------------------------- #
# without it
# --------------------------------------------------------------------------- #
def test_a_photo_and_a_video_of_one_frame_have_no_motion(photo_networks, run, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(smoke_motion, 'load_motion_reader', must_not_run)
    for result in (run_photo(tmp_path, SMOKING, 'photo', smoke_motion=True), run([SMOKING], name='video')):
        assert result['smoke_source']['motion_reader'] == ONE_FRAME and result['total_smoke'] == 1


@pytest.mark.parametrize('promised, yielded, counts, motion', [
    (1, 8, [1, None], USED), (8, 1, [8, 1], ONE_FRAME), (None, 8, [None], USED)])
def test_a_wrong_number_of_frames_is_put_right(run, monkeypatch, passes,  # noqa: F811
                                               promised, yielded, counts, motion):
    """Also where photos and videos are judged alike, because only a video has motion."""
    monkeypatch.setattr(P, '_planned_frames', lambda probe, cfg: promised)
    alike = {'smoke_map_photo_score': 'max', 'smoke_map_photo_confirm_threshold': 0,
             'smoke_map_photo_unowned_threshold': 0, 'smoke_map_unowned_min_strength': 0}
    result = run([SMOKING] * yielded, ScriptedReader(), **alike)
    assert passes == counts and result['smoke_source']['motion_reader'] == motion
    assert result['total_smoke'] == yielded


@pytest.mark.parametrize('problem', ['switched off', 'missing', 'other bytes', 'another backbone'])
def test_without_the_reader_the_map_works_alone_and_the_run_says_why_once(
        run, motion_files, monkeypatch, tmp_path, caplog, problem):  # noqa: F811
    path, net = motion_files(motion_file(backbone_sha256='0' * 64))
    if problem == 'missing':
        path.unlink()
    elif problem == 'other bytes':
        path.write_bytes(b'something else')
    reason = {'switched off': 'switched off', 'another backbone': 'the motion reader was trained on another backbone',
              'missing': 'motion reader not found (motion_reader.pt); it is part of the source tree',
              'other bytes': f'motion reader failed the sha256 check (got {tiny.sha256(b"something else")[:12]}...)'}
    with caplog.at_level('WARNING', logger='asg.ml'):
        result = run([SMOKING] * 8, smoke_motion=problem != 'switched off', smoke_motion_weights=str(path), **SAME)
    assert result['smoke_source'] == {
        'status': 'smoke_map', 'detector': 'dinov3_smoke_map', 'reason': '', 'dbnet_stride': None,
        'smoke_map_stride': 1, 'motion_reader': {'used': False, 'reason': reason[problem]}}
    assert [record.getMessage() for record in caplog.records] == [
        f'Motion reader not used: {reason[problem]}; the smoke map works without it.']
    alone = run([SMOKING] * 8, ScriptedReader(), 'alone', **SAME)
    assert findings(result, 'smoke_source') == findings(alone, 'smoke_source')


# --------------------------------------------------------------------------- #
# how strong the smoke must be
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('lines', [LINES, SWAPPED], ids=['higher', 'lower'])
@pytest.mark.parametrize('used', [True, False], ids=['corrected', 'reader missing'])
@pytest.mark.parametrize('vehicles, name', [([CAR_ROW], 'smoke_{}_min_strength'),
                                            ([], 'smoke_{}_unowned_min_strength')], ids=['vehicle', 'no vehicle'])
def test_a_corrected_map_has_lines_of_its_own(run, tmp_path, lines, used, vehicles, name):
    """They take the place of the map's own, whichever are higher, and only where the reader works."""
    line = lines[name.format('motion' if used else 'map')]
    settings = {'grid': map_of, 'smoke_motion_weights': str(tmp_path / 'none.pt'), **lines}
    for strength in (line - 0.05, line + 0.05):
        result = run([(vehicles, [(*CAR_SMOKE, strength)])] * 8, ScriptedReader() if used else None,
                     f'out {strength}', **settings)
        assert result['smoke_source']['motion_reader']['used'] is used
        assert result['total_smoke'] == (8 if strength > line else 0)
        rule = result['smoke_persistence']
        assert (rule['rule']['min_strength'], rule['unidentified']['min_strength']) == tuple(
            lines[f'smoke_{"motion" if used else "map"}_{which}'] for which in ('min_strength', 'unowned_min_strength'))


def test_a_line_of_zero_for_smoke_without_a_vehicle_switches_it_off_where_it_counts(run):
    clip = [([], [CAR_SMOKE])] * 8
    off = run(clip, ScriptedReader(), 'off', smoke_motion_unowned_min_strength=0)
    assert off['total_smoke'] == 0 and 'unidentified' not in off['smoke_persistence']
    assert run(clip, ScriptedReader(), 'on', smoke_map_unowned_min_strength=0)['total_smoke'] == 8


def test_the_settings_of_the_lines():
    cfg = MLConfig(smoke_motion_min_strength=7, smoke_motion_unowned_min_strength=-1).validate()
    assert (cfg.smoke_motion_min_strength, cfg.smoke_motion_unowned_min_strength) == (0.999, 0.0)


# --------------------------------------------------------------------------- #
# errors
# --------------------------------------------------------------------------- #
class Failing(ScriptedReader):
    """The first *times* it is asked for the frame *bad* it fails; :meth:`map` has to be the run's smoke map."""

    def __init__(self, bad, times):
        super().__init__()
        self.bad, self.times, self.frame = bad, times, None

    def map(self, raw):
        self.frame = ScriptedNetworks.index(raw)
        return ScriptedNetworks.grid(raw)

    def corrected(self, grid, _frame, _motion):
        self.asked.append(self.frame)
        if self.frame == self.bad and self.asked.count(self.bad) <= self.times:
            raise RuntimeError('MPS backend out of memory')
        return grid


@pytest.mark.parametrize('bad', [0, 3, 7])
def test_a_frame_the_reader_fails_on_gets_a_second_try(run, bad):
    reader = Failing(bad, times=1)
    result, fine = run([SMOKING] * 8, reader, grid=reader.map), run([SMOKING] * 8, ScriptedReader(), 'fine')
    assert findings(result) == findings(fine) and result['total_smoke'] == 8
    assert reader.asked == sorted([*range(8), bad])


@pytest.mark.parametrize('bad', [0, 3, 7])
def test_after_two_failures_the_file_is_analysed_without_the_map(run, networks, tmp_path, bad):  # noqa: F811
    """As when the map itself fails: the result is that of the next smoke source, and nothing else is left over."""
    reader = Failing(bad, times=2)
    result = run([SMOKING] * 8, reader, grid=reader.map)
    before = run([SMOKING] * 8, name='before', smoke_source='cver')
    assert result['smoke_source'] == {**before['smoke_source'], 'reason': (
        f'smoke map not used: it failed during the run (RuntimeError) at frame {5 * bad}, twice; '
        'the whole file was analysed again')}
    assert findings(result, 'smoke_source', 'smoke_detector') == findings(before, 'smoke_source', 'smoke_detector')
    names = [sorted(p.relative_to(tmp_path / out).as_posix() for p in (tmp_path / out).rglob('*') if p.is_file())
             for out in ('out', 'before')]
    assert names[0] == names[1]


@pytest.mark.parametrize('step, times, source', [('_motion_picture', 1, 'smoke_map'),
                                                 ('_motion_picture', 2, 'dbnet_confirmed'),
                                                 ('_homography', 1, 'dbnet_confirmed')])
def test_an_error_in_the_pictures_counts_as_one_of_the_map(run, monkeypatch, step, times, source):
    """It happens on another thread, before the map is asked for.  A step between two frames is measured once."""
    original, calls = getattr(smoke_motion, step), []

    def fails(*args):
        calls.append(1)
        if 4 <= len(calls) < 4 + times:
            raise MemoryError
        return original(*args)

    # The fourth picture is that of frame 3, on the run's own thread the second time.
    monkeypatch.setattr(smoke_motion, step, fails)
    result = run([SMOKING] * 8, ScriptedReader())
    assert result['smoke_source']['status'] == source and result['total_smoke'] == 8
    assert ('(MemoryError)' in result['smoke_source']['reason']) == (source != 'smoke_map')


class Cancelled(BaseException):
    pass


def test_a_cancelled_run_leaves_no_thread_behind(run):
    before = threading.active_count()

    def cancel(percent, _stage):
        if percent > 40:
            raise Cancelled

    with pytest.raises(Cancelled):
        run([SMOKING] * 12, ScriptedReader(), progress=cancel)
    assert settled(threading.active_count, before) == before


# --------------------------------------------------------------------------- #
# what the launcher, warm-up, the self test and the health probe say
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('on, status, line', [
    (True, ', corrected by the motion reader', ', corrected by the motion reader'),
    (False, '; motion reader not used (switched off)', '; motion reader not used: switched off')])
def test_it_is_named_next_to_the_map(networks, monkeypatch, on, status, line):  # noqa: F811
    networks(device='mps')
    monkeypatch.setattr(smoke_motion, 'load_motion_reader', lambda *a: (ScriptedReader(), ''))
    assert smoke_cver.status_lines(config(smoke_motion=on))[1] == (
        f'smoke map on mps: photos; in videos every sampled frame{status}')
    said = smoke_source_line(P._smoke_gate(config(smoke_motion=on).validate(), 'video').as_result())
    assert said == f'smoke   : photos and videos -- smoke map (videos: on every sampled frame{line})'


def test_warm_up_loads_it(networks, monkeypatch):  # noqa: F811
    networks()
    loaded = []
    monkeypatch.setattr(smoke_motion, 'load_motion_reader', lambda path, net, device: (
        loaded.append((net, device)) or ScriptedReader(), ''))
    monkeypatch.setattr(P.VehicleDetector, 'warmup', lambda self: True)
    monkeypatch.setattr(P.SmokeSegmenter, 'warmup', lambda self: True, raising=False)
    monkeypatch.setattr(P.SmokeSegmenter, 'mode', 'unet', raising=False)
    assert P.warmup(config(smoke_motion=True))['smoke_source']['motion_reader'] == USED
    assert loaded == [('map', CPU)]


def test_health_lists_the_file(monkeypatch):
    assert _ml_asset_status()['motion_reader'] is True
    monkeypatch.setattr(smoke_motion, 'SMOKE_MOTION_SHA256', '0' * 64)
    assert _ml_asset_status()['motion_reader'] is False

    def broken(_path):
        raise RuntimeError('no torch here')

    monkeypatch.setattr(smoke_motion, 'motion_reader_status', broken)
    assert _ml_asset_status()['motion_reader'] is False

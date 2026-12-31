"""
Whole runs with the motion reader: in a video every smoke map is the corrected one, and
everything after the map works on that.

Only the networks are scripted (``ScriptedNetworks``, and ``ScriptedReader`` for the heads);
the pictures the reader is asked with are made by the run itself, from a clip that moves.
What the reader does with them is in ``test_smoke_motion.py``.
"""
import concurrent.futures.thread as pools
from types import SimpleNamespace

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
from .test_smoke_map_failure import findings as all_findings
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
from .test_smoke_map_gate import files as written
from .test_smoke_map_rule import map_of
from .test_smoke_motion import (  # noqa: F401  (fixtures)
    CONSTANTS,
    REACH,
    assert_same_pictures,
    by_the_training_code,
    logits,
    motion_file,
    motion_files,
    moved,
    pan,
    settled,
    stream,
    threads,
)

ONE_FRAME = {'used': False, 'reason': 'a single frame has no motion'}
LEFT_OUT = 'left out on a machine without a GPU (smoke_extras_on_cpu)'
#: What the reader of the result is told: nothing, or that the reader is missing although it should be there.
NOTHING = {'source': 'smoke_map', 'backup': False, 'note': ''}
MISSING = {**NOTHING, 'note': 'The step that looks at movement did not run, so faint smoke may be missed.'}
SMOKING, CLEAN = ([CAR_ROW], [CAR_SMOKE]), ([CAR_ROW], [])
#: The strength that smoke needs, of a vehicle and without one: on the plain map and on the corrected one.
LINES = {'smoke_map_min_strength': 0.5, 'smoke_map_unowned_min_strength': 0.6,
         'smoke_motion_min_strength': 0.8, 'smoke_motion_unowned_min_strength': 0.9}
SWAPPED = dict(zip(LINES, [0.8, 0.9, 0.5, 0.6]))
SAME = dict.fromkeys(LINES, 0.7)


def findings(result, *without):
    """``findings`` but for the entry of the rule that only a run with the reader has (``test_smoke_any_owner.py``)."""
    out = all_findings(result, *without)
    out['smoke_persistence'] = {k: v for k, v in out['smoke_persistence'].items() if k != 'any_owner'}
    return out


def used(frames_read, frames=None):
    """What the result says of the reader when it was there for *frames* maps and read *frames_read* of them."""
    return {'used': True, 'reason': '', 'frames': frames_read if frames is None else frames, 'frames_read': frames_read}


def with_reader(**settings):
    """The settings of a run with the reader.

    Tests run on the processor, where it is left out unless asked for.  A corrected map has the lines of a plain one
    here: the default ones go with the weights of the reader.
    """
    return config(**{'smoke_motion': True, 'smoke_extras_on_cpu': True, **SAME, **settings})


def smoke_of(strength):
    """A frame with a car and smoke of this P behind it (``map_of``)."""
    return [CAR_ROW], [(*CAR_SMOKE, strength)]


class ScriptedReader:
    """The heads: *answer* turns the map of a frame into the corrected one.

    It says of itself that it changed the map a lot, so that it is asked for every map; with *rests* the truth.
    """

    settings = PictureSettings.from_meta(CONSTANTS, patch=16)
    net, device = SimpleNamespace(fit=lambda raw, video: raw), 'scripted'

    def __init__(self, answer=lambda grid: grid, rests=False):
        self.answer, self.rests, self.asked = answer, rests, []

    def look(self, picture, _part):
        return picture

    def corrected(self, grid, frame, motion):
        self.asked.append((grid, frame, motion))
        out = self.answer(grid)
        return out, (logits(out) - logits(grid) if self.rests else np.full(grid.shape, 9)).astype(np.float32)


@pytest.fixture
def run(networks, monkeypatch, tmp_path):  # noqa: F811
    """Analyse a panned clip of scripted frames with *reader* in the place of the heads (``None``: the real loader).

    Frame ``i`` is frame ``5 * i`` of the file; ``run.raw`` has the pictures, ``run.started`` the frames whose map
    was started ahead of time.
    """
    def analyse(frames, reader=None, name='out', device='mps', grid=ScriptedNetworks.grid, progress=None, **settings):
        networks(device=device, grid=grid, dbnet_grid=ScriptedNetworks.grid)
        analyse.started = []
        monkeypatch.setattr(smoke_map, 'start_map', lambda net, raw, device: (
            analyse.started.append(ScriptedNetworks.index(raw)) or raw))
        if reader is not None:
            monkeypatch.setattr(smoke_motion, 'load_motion_reader', lambda *a: (reader, ''))
        clip = scripted_clip(monkeypatch, tmp_path, frames)
        analyse.raw = pan(len(frames), 240, 320)
        for i, picture in enumerate(analyse.raw):
            picture[0, 0, 0] = i                                       # which scripted frame it is
        monkeypatch.setattr(P, 'iter_frames', lambda *a, **kw: stream(analyse.raw))
        return P.analyze_media(clip, tmp_path / name, with_reader(**settings), progress_cb=progress)

    return analyse


@pytest.fixture
def maps(monkeypatch):
    """The maps that the regions of a run are taken from."""
    seen, original = [], smoke_cver.block_regions
    monkeypatch.setattr(smoke_cver, 'block_regions', lambda grid, *a: seen.append(grid) or original(grid, *a))
    return seen


# --------------------------------------------------------------------------- #
# a video
# --------------------------------------------------------------------------- #
def test_smoke_that_only_the_reader_sees_is_an_alarm_and_smoke_it_takes_away_is_none(run):
    found = run([smoke_of(0.05)] * 8, ScriptedReader(lambda grid: 19 * grid), grid=map_of)
    assert found['total_smoke'] == 8 and found['vehicles'][0]['smoke']['confidence'] == pytest.approx(0.95)
    assert found['smoke_source'] == {
        'status': 'smoke_map', 'detector': 'dinov3_smoke_map', 'reason': '', 'dbnet_stride': None,
        'smoke_map_stride': 1, 'motion_reader': used(8)}
    assert found['smoke_detector'] == NOTHING
    gone = run([SMOKING] * 8, ScriptedReader(np.zeros_like), 'gone')
    assert gone['total_smoke'] == 0 and gone['smoke_source']['motion_reader'] == used(8)
    assert run([SMOKING] * 8, name='alone', smoke_motion=False)['total_smoke'] == 8


@pytest.mark.parametrize('device, stride', [('mps', 1), ('cpu', 2)])
def test_every_map_is_corrected_with_the_pictures_of_its_own_frame(run, device, stride):
    """Where the map runs on every other frame the motion still comes from all of them."""
    reader = ScriptedReader()
    result = run([SMOKING if i % 3 else CLEAN for i in range(13)], reader, device=device, smoke_motion_min_map=0)
    assert result['frames_processed'] == 13 and result['smoke_source']['smoke_map_stride'] == stride
    assert_same_pictures([asked[1:] for asked in reader.asked], reference.pictures(run.raw)[::stride])
    for i, (grid, _small, _motion) in zip(range(0, 13, stride), reader.asked, strict=True):
        np.testing.assert_array_equal(grid, ScriptedNetworks.grid(run.raw[i]))


@pytest.mark.parametrize('limit, read', [
    ({}, [1, 3, 5, 7]), ({'smoke_motion_min_map': 0.02}, range(8)), ({'smoke_motion_min_map': 0}, range(8)),
    ({'smoke_motion_min_map': 0.9, 'smoke_map_region_threshold': 0.03}, [1, 3, 5, 7])])
def test_a_map_that_shows_next_to_nothing_is_not_read(run, maps, limit, read):
    """Just below the limit it stays as it is, just above it is corrected with the pictures of all frames around.

    No limit keeps the reader from a map that has a region.
    """
    reader = ScriptedReader(lambda grid: 19 * grid)
    result = run([smoke_of(0.0301 if i % 2 else 0.0299) for i in range(8)], reader, grid=map_of, **limit)
    assert len(maps) == 8
    for i, (raw, grid) in enumerate(zip(run.raw, maps)):
        np.testing.assert_array_equal(grid, map_of(raw) * (19 if i in read else 1))
    assert_same_pictures([asked[1:] for asked in reader.asked], [reference.pictures(run.raw)[i] for i in read])
    assert result['smoke_source']['motion_reader'] == used(len(read), 8)


@pytest.mark.parametrize('clip', [[SMOKING] * 8, [([], [CAR_SMOKE])] * 8, [CLEAN] * 8])
def test_a_reader_that_changes_nothing_changes_nothing(run, clip):
    """Frames, times and results are those of a run without it, although it looks at frames ahead."""
    with_it = run(clip, ScriptedReader(), 'with', smoke_motion_min_map=0)
    without = run(clip, name='without', smoke_motion=False)
    assert findings(with_it, 'smoke_source') == findings(without, 'smoke_source')
    assert with_it['smoke_source'] == {**without['smoke_source'], 'motion_reader': used(8)}


def a_little_surer(grid):
    """The map with one logit more on every patch that shows something."""
    return np.where(grid > 0, moved(grid, 1), 0).astype(np.float32)


@pytest.mark.parametrize('device, stride', [('mps', 1), ('cpu', 2)])
def test_after_a_look_that_hardly_changed_the_map_the_next_one_is_changed_alike(run, maps, device, stride):
    """The run goes on as if the reader had looked at every map, and says at how many it did."""
    clip, settings = [smoke_of(0.8 - i / 50) for i in range(16)], {'device': device, 'grid': map_of}
    always = run(clip, ScriptedReader(a_little_surer), 'always', **settings)
    looked_at, reader = maps.copy(), ScriptedReader(a_little_surer, rests=True)
    maps.clear()
    result = run(clip, reader, **settings)
    np.testing.assert_allclose(maps, looked_at, atol=1e-4)
    assert_same_pictures([asked[1:] for asked in reader.asked], reference.pictures(run.raw)[::2 * stride])
    assert run.started == (list(range(16)) if stride == 1 else []), 'the next map is started all the same'
    assert always['total_smoke'] == result['total_smoke'] == 16
    count = 16 // stride
    assert always['smoke_source']['motion_reader'] == used(count)
    assert result['smoke_source'] == {**always['smoke_source'], 'motion_reader': used(count // 2, count)}


def test_a_clip_without_a_trace_of_smoke_is_never_read(run, monkeypatch):
    """What moves in it is not even measured, and the result is that of the map alone."""
    clip = [smoke_of(0.029)] * 8
    without = run(clip, name='without', grid=map_of, smoke_motion=False)
    monkeypatch.setattr(smoke_motion, '_homography', must_not_run)
    monkeypatch.setattr(ScriptedReader, 'look', must_not_run)
    result = run(clip, ScriptedReader(), 'with', grid=map_of)
    assert findings(result, 'smoke_source') == findings(without, 'smoke_source')
    assert result['smoke_source'] == {**without['smoke_source'], 'motion_reader': used(0, 8)}


@pytest.mark.parametrize('device, setting, started', [
    ('mps', {}, range(8)), ('mps', {'smoke_map_stride': '2'}, []),
    ('mps', dict.fromkeys(['smoke_map_unowned_min_strength', 'smoke_motion_unowned_min_strength'], 0), []),
    ('cpu', {'smoke_map_stride': '1'}, [])], ids=['every frame', 'every other', 'only with a vehicle', 'no GPU'])
def test_a_gpu_that_makes_every_map_starts_each_one_early(run, device, setting, started):
    """Without a GPU the processor would only do its work in another order."""
    clip, settings = [smoke_of(0.9 - i / 50) for i in range(8)], {'device': device, **setting}
    without = run(clip, name='without', grid=map_of, smoke_motion=False, **settings)
    assert run.started == []
    result = run(clip, ScriptedReader(), 'with', grid=map_of, **settings)
    assert run.started == list(started)
    assert findings(result, 'smoke_source') == findings(without, 'smoke_source')


def test_the_whole_chain_with_small_networks(motion_files, maps, monkeypatch, tmp_path):  # noqa: F811
    """What the regions are taken from is the map of the training code, corrected by the training code."""
    path, net = motion_files(motion_file((4, 5)))
    monkeypatch.setattr(smoke_map, 'VIDEO_PATCHES', 60)
    assert (net.input_size(240, 320), net.input_size(240, 320, video=True)) == ((128, 160), (96, 144))
    clip, raw = scripted_clip(monkeypatch, tmp_path, [CLEAN] * 7), pan(7, 240, 320)
    for picture in raw:
        picture[0, 0, 0] = 0
    monkeypatch.setattr(P, 'iter_frames', lambda *a, **kw: stream(raw))
    result = P.analyze_media(clip, tmp_path / 'out', with_reader(
        smoke_motion_weights=str(path), smoke_map_stride='1',
        smoke_map_backbone=str(tmp_path / 'backbone.safetensors'), smoke_map_head=str(tmp_path / 'head.pt')))
    assert result['smoke_source']['motion_reader'] == used(7) and len(maps) == 7
    for grid, picture, (small, motion) in zip(maps, raw, reference.pictures(raw)):
        want = by_the_training_code(net, (4, 5), predict_map(net, picture, CPU, video=True), small, motion)
        np.testing.assert_allclose(grid, want, atol=1e-3)


# --------------------------------------------------------------------------- #
# without it
# --------------------------------------------------------------------------- #
def test_a_photo_and_a_video_of_one_frame_have_no_motion(photo_networks, run, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(smoke_motion, 'load_motion_reader', must_not_run)
    for result in (run_photo(tmp_path, SMOKING, 'photo', smoke_motion=True), run([SMOKING], name='video')):
        assert result['smoke_source']['motion_reader'] == ONE_FRAME and result['total_smoke'] == 1
        assert result['smoke_detector'] == NOTHING


@pytest.mark.parametrize('promised, yielded, counts, motion', [
    (1, 8, [1, None], used(8)), (8, 1, [8, 1], ONE_FRAME), (None, 8, [None], used(8))])
def test_a_wrong_number_of_frames_is_put_right(run, monkeypatch, passes,  # noqa: F811
                                               promised, yielded, counts, motion):
    """Also where photos and videos are judged alike, because only a video has motion."""
    monkeypatch.setattr(P, '_planned_frames', lambda probe, cfg: promised)
    alike = {'smoke_map_photo_score': 'max', 'smoke_map_photo_confirm_threshold': 0,
             'smoke_map_photo_unowned_threshold': 0, 'smoke_map_unowned_min_strength': 0}
    result = run([SMOKING] * yielded, ScriptedReader(), **alike)
    assert passes == counts and result['smoke_source']['motion_reader'] == motion
    assert result['total_smoke'] == yielded


@pytest.mark.parametrize('problem', ['switched off', 'missing', 'other bytes', 'another map'])
def test_without_the_reader_the_map_works_alone_and_the_run_says_why_once(
        run, motion_files, monkeypatch, tmp_path, caplog, problem):  # noqa: F811
    path, _net = motion_files(motion_file(map_head_sha256='0' * 64))
    if problem == 'missing':
        path.unlink()
    elif problem == 'other bytes':
        path.write_bytes(b'something else')
    reason = {'switched off': 'switched off', 'another map': 'the motion reader was trained on another smoke map',
              'missing': 'motion reader not found (motion_reader.pt); it is part of the source tree',
              'other bytes': f'motion reader failed the sha256 check (got {tiny.sha256(b"something else")[:12]}...)'}
    with caplog.at_level('INFO', logger='asg.ml'):
        result = run([SMOKING] * 8, smoke_motion=problem != 'switched off', smoke_motion_weights=str(path))
    assert result['smoke_source'] == {
        'status': 'smoke_map', 'detector': 'dinov3_smoke_map', 'reason': '', 'dbnet_stride': None,
        'smoke_map_stride': 1, 'motion_reader': {'used': False, 'reason': reason[problem]}}
    said = ('INFO', 'Motion reader switched off.') if problem == 'switched off' else (
        'WARNING', f'Motion reader not used: {reason[problem]}; the smoke map works without it.')
    assert [(r.levelname, r.getMessage()) for r in caplog.records if 'otion reader' in r.getMessage()] == [said]
    assert result['smoke_detector'] == (NOTHING if problem == 'switched off' else MISSING)
    alone = run([SMOKING] * 8, ScriptedReader(), 'alone')
    assert findings(result, 'smoke_source', 'smoke_detector') == findings(alone, 'smoke_source', 'smoke_detector')


@pytest.mark.parametrize('device, on_cpu, there', [
    ('cpu', MLConfig.smoke_extras_on_cpu, False), ('cpu', True, True), ('mps', False, True), ('cuda:0', False, True)])
def test_on_the_processor_alone_it_is_left_out_unless_asked_for(run, networks, monkeypatch, caplog,  # noqa: F811
                                                                device, on_cpu, there):
    """A video would take far longer with it there.  The map then works alone, with the lines of its own."""
    settings, maps = {'smoke_extras_on_cpu': on_cpu, **LINES}, 4 if device == 'cpu' else 8
    if not there:
        monkeypatch.setattr(smoke_motion, 'load_motion_reader', must_not_run)
    with caplog.at_level('INFO', logger='asg.ml'):
        result = run([smoke_of(0.65)] * 8, ScriptedReader() if there else None, device=device, grid=map_of, **settings)
    assert result['smoke_source']['motion_reader'] == (used(maps) if there else {'used': False, 'reason': LEFT_OUT})
    assert result['total_smoke'] == (0 if there else 8), 'between the two lines'
    assert result['smoke_detector'] == NOTHING, 'by design, not a fault'
    assert [(r.levelname, r.getMessage()) for r in caplog.records if 'otion reader' in r.getMessage()] == (
        [] if there else [('INFO', f'Motion reader {LEFT_OUT}.')])
    named = 'every sampled frame, corrected by the motion reader' if device != 'cpu' else (
        'every other sampled frame, regions carried over in between'
        + (', corrected by the motion reader' if there else f'; motion reader not used ({LEFT_OUT})'))
    assert smoke_cver.status_lines(with_reader(**settings))[1].endswith(f'in videos {named}')


# --------------------------------------------------------------------------- #
# how strong the smoke must be
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('lines', [LINES, SWAPPED], ids=['higher', 'lower'])
@pytest.mark.parametrize('corrected', [True, False], ids=['corrected', 'reader missing'])
@pytest.mark.parametrize('vehicles, name', [([CAR_ROW], 'smoke_{}_min_strength'),
                                            ([], 'smoke_{}_unowned_min_strength')], ids=['vehicle', 'no vehicle'])
def test_a_corrected_map_has_lines_of_its_own(run, tmp_path, lines, corrected, vehicles, name):
    """They take the place of the map's own, whichever are higher, and only where the reader works."""
    line = lines[name.format('motion' if corrected else 'map')]
    settings = {'grid': map_of, 'smoke_motion_weights': str(tmp_path / 'none.pt'), **lines}
    for strength in (line - 0.05, line + 0.05):
        result = run([(vehicles, [(*CAR_SMOKE, strength)])] * 8, ScriptedReader() if corrected else None,
                     f'out {strength}', **settings)
        assert result['smoke_source']['motion_reader']['used'] is corrected
        assert result['total_smoke'] == (8 if strength > line else 0)
        rule = result['smoke_persistence']
        assert (rule['rule']['min_strength'], rule['unidentified']['min_strength']) == tuple(
            lines[f'smoke_{"motion" if corrected else "map"}_{which}']
            for which in ('min_strength', 'unowned_min_strength'))


def test_a_line_of_zero_for_smoke_without_a_vehicle_switches_it_off_where_it_counts(run):
    clip = [([], [CAR_SMOKE])] * 8
    off = run(clip, ScriptedReader(), 'off', smoke_motion_unowned_min_strength=0)
    assert off['total_smoke'] == 0 and 'unidentified' not in off['smoke_persistence']
    assert run(clip, ScriptedReader(), 'on', smoke_map_unowned_min_strength=0)['total_smoke'] == 8


@pytest.mark.parametrize('name', ['smoke_motion_min_strength', 'smoke_motion_unowned_min_strength'])
def test_the_settings_stay_probabilities(name):
    assert [getattr(MLConfig(**{name: value}).validate(), name) for value in (-1, 0, 0.4, 7)] == [0, 0, 0.4, 0.999]


def test_the_limit_of_the_reader_stays_under_that_of_a_region():
    def limit(**settings):
        return MLConfig(**settings).validate().smoke_motion_min_map

    assert limit() == 0.03 and [limit(smoke_motion_min_map=value) for value in (-1, 0, 0.1)] == [0, 0, 0.1]
    assert limit(smoke_motion_min_map=0.5) == MLConfig().smoke_map_region_threshold == 0.2
    assert limit(smoke_motion_min_map=0.5, smoke_map_region_threshold=0.6) == 0.5
    assert limit(smoke_map_region_threshold=0) == 0.01, 'the lowest there is for a region'


# --------------------------------------------------------------------------- #
# errors
# --------------------------------------------------------------------------- #
class Failing(ScriptedReader):
    """On the frame *bad* one try after the other fails in these *places*, as long as there are any.

    ``'reader'``: in the heads; ``'map'``: before they are asked.  :meth:`map` has to be the smoke map of the run.
    """

    def __init__(self, bad, *places, grid=ScriptedNetworks.grid, rests=False):
        super().__init__(rests=rests)
        self.bad, self.places, self.grid, self.frame = bad, list(places), grid, None

    def fail(self, place, error):
        if self.frame == self.bad and self.places[:1] == [place]:
            self.places.pop(0)
            raise error('MPS backend out of memory')

    def map(self, raw):
        self.frame = ScriptedNetworks.index(raw)
        self.fail('map', RuntimeError)
        return self.grid(raw)

    def corrected(self, grid, frame, motion):
        answer = super().corrected(grid, frame, motion)
        self.asked[-1] = self.frame
        self.fail('reader', MemoryError)
        return answer


def gave_up(frame, error='MemoryError'):
    """What the result says of a reader that failed on this frame."""
    return {'used': False, 'reason': f'failed during the run ({error}) at frame {5 * frame}, twice'}


@pytest.mark.parametrize('bad', [0, 3, 7])
def test_a_frame_the_reader_fails_on_gets_a_second_try(run, bad):
    reader = Failing(bad, 'reader')
    result, fine = run([SMOKING] * 8, reader, grid=reader.map), run([SMOKING] * 8, ScriptedReader(), 'fine')
    assert findings(result) == findings(fine) and result['total_smoke'] == 8
    assert reader.asked == sorted([*range(8), bad])


@pytest.mark.parametrize('bad, looks', [(2, [0, 2, 2, 4, 6]), (3, [0, 2, 4, 6]), (6, [0, 2, 4, 6, 6])])
def test_a_second_try_rests_where_the_first_one_did(run, bad, looks):
    """On the frame after a rest the reader fails; on the one it rests on only the map can."""
    fine = run([SMOKING] * 8, ScriptedReader(rests=True), 'fine')
    reader = Failing(bad, 'map' if bad % 2 else 'reader', rests=True)
    result = run([SMOKING] * 8, reader, grid=reader.map)
    assert reader.places == [] and reader.asked == looks
    assert findings(result) == findings(fine) and result['smoke_source']['motion_reader'] == used(4, 8)


def test_after_two_failures_behind_a_rest_the_map_works_alone(run):
    reader = Failing(2, 'reader', 'reader', rests=True)
    result = run([SMOKING] * 8, reader, grid=reader.map)
    assert reader.asked == [0, 2, 2] and result['smoke_source']['motion_reader'] == gave_up(2)
    assert result['total_smoke'] == 8


@pytest.mark.parametrize('rests', [False, True], ids=['it looks at every map', 'it rests on every other'])
@pytest.mark.parametrize('bad', [3, 4])
def test_an_error_behind_the_map_never_mixes_up_the_maps(run, monkeypatch, bad, rests):
    """The next frame's has been started by then, and the second try needs this frame's again."""
    clip = [smoke_of(0.9 - i / 50) for i in range(8)]
    fine = run(clip, ScriptedReader(a_little_surer, rests), 'fine', grid=map_of)
    original, calls = smoke_cver.assign_regions, []

    def fails_once(*args, **kwargs):
        calls.append(1)
        if len(calls) == bad + 1:
            raise RuntimeError('out of memory')
        return original(*args, **kwargs)

    monkeypatch.setattr(smoke_cver, 'assign_regions', fails_once)
    result = run(clip, ScriptedReader(a_little_surer, rests), grid=map_of)
    assert len(calls) == 9 and run.started == list(range(8))
    assert findings(result) == findings(fine), 'which counts each frame once'


@pytest.mark.parametrize('device, stride, bad', [('mps', 1, 0), ('mps', 1, 3), ('mps', 1, 7), ('cpu', 2, 4)])
def test_after_two_failures_the_map_works_alone_from_the_first_frame_on(
        run, passes, tmp_path, device, stride, bad):  # noqa: F811
    """As if there were no reader: with the lines of the plain map, and nothing else is left over."""
    clip = [smoke_of(0.65)] * 8                 # enough on a plain map, too little on a corrected one
    alone = run(clip, name='alone', device=device, grid=map_of, smoke_motion=False, **LINES)
    reader = Failing(bad, *['reader'] * 100, grid=map_of)
    passes.clear()
    result = run(clip, reader, device=device, grid=reader.map, **LINES)
    assert passes == [8, 8] and reader.asked == [*range(0, bad + 1, stride), bad], 'and is not asked any more'
    assert result['smoke_persistence']['rule']['strength_frames'] == 6 * stride
    assert alone['total_smoke'] == 8 == result['total_smoke']
    assert result['smoke_source'] == {**alone['smoke_source'], 'motion_reader': gave_up(bad)}
    assert (alone['smoke_detector'], result['smoke_detector']) == (NOTHING, MISSING)
    assert findings(result, 'smoke_source', 'smoke_detector') == findings(alone, 'smoke_source', 'smoke_detector')
    assert written(tmp_path / 'out') == written(tmp_path / 'alone')


@pytest.mark.parametrize('bad', [0, 3, 7])
def test_after_two_failures_of_the_map_itself_the_file_is_analysed_without_it(run, tmp_path, bad):
    """The result is that of the next smoke source, as without the reader."""
    reader = Failing(bad, 'map', 'map')
    result = run([SMOKING] * 8, reader, grid=reader.map)
    before = run([SMOKING] * 8, name='before', smoke_source='cver')
    assert result['smoke_source'] == {**before['smoke_source'], 'reason': (
        f'smoke map not used: it failed during the run (RuntimeError) at frame {5 * bad}, twice; '
        'the whole file was analysed again')}
    assert findings(result, 'smoke_source', 'smoke_detector') == findings(before, 'smoke_source', 'smoke_detector')
    assert written(tmp_path / 'out') == written(tmp_path / 'before')


@pytest.mark.parametrize('places, status, reader, count', [
    (['reader'], 'smoke_map', used(8), 1),
    (['map'], 'smoke_map', used(8), 1),
    (['reader', 'map'], 'smoke_map', gave_up(3), 2),            # one of the two was not the map's fault
    (['map', 'reader'], 'smoke_map', gave_up(3), 2),
    (['reader', 'reader', 'map'], 'smoke_map', gave_up(3), 2),
    (['map', 'map'], 'dbnet_confirmed', None, 3),               # the gate asks itself for what comes after the map
    (['reader', 'reader', 'map', 'map'], 'dbnet_confirmed', None, 4)])
def test_only_a_map_that_fails_by_itself_twice_is_given_up(run, passes, places, status, reader, count):  # noqa: F811
    failing = Failing(3, *places)
    result = run([SMOKING] * 8, failing, grid=failing.map)
    assert failing.places == [] and passes == [8] * count
    assert result['smoke_source']['status'] == status and result['smoke_source'].get('motion_reader') == reader
    assert result['total_smoke'] == 8


def test_the_log_says_that_it_was_the_reader(run, caplog):
    reader = Failing(3, 'reader', 'reader')
    with caplog.at_level('WARNING', logger='asg.ml'):
        run([SMOKING] * 8, reader, grid=reader.map)
    assert [record.getMessage() for record in caplog.records] == [
        f'Smoke source (the motion reader) failed on sampled frame 3 (MemoryError); {step}.' for step in (
            'it gets a second try', 'the whole file is analysed again with the smoke map alone')]


@pytest.mark.parametrize('step, times, frame', [
    ('_frame_picture', 1, None), ('_motion_picture', 1, None), ('_homography', 1, None),
    ('_frame_picture', 2, 3), ('_motion_picture', 2, 3), ('_homography', 2, 0),
    ('_small', 1, 0)])                          # made once, for all the frames around it
def test_an_error_in_the_pictures_is_one_of_the_reader(run, monkeypatch, step, times, frame):
    """Also one on the other thread.  *frame*: the one it gives up on."""
    original, calls = getattr(smoke_motion, step), []

    def fails(*args):
        calls.append(1)
        if 4 <= len(calls) < 4 + times:
            raise MemoryError
        return original(*args)

    monkeypatch.setattr(smoke_motion, step, fails)
    result = run([SMOKING] * 8, ScriptedReader())
    assert settled(threads, 0) == 0, 'a pass that failed is over'
    assert result['smoke_source']['status'] == 'smoke_map' and result['total_smoke'] == 8
    assert result['smoke_source']['motion_reader'] == (used(8) if frame is None else gave_up(frame))


@pytest.mark.parametrize('device', ['mps', 'cpu'])
def test_a_server_that_ends_meanwhile_gets_the_whole_result(run, monkeypatch, device):
    """Its thread for the analyses is waited for, but no pool takes work any more: the video was one without smoke."""
    clip = [smoke_of(0.9 - i / 50) for i in range(12)]
    fine = run(clip, ScriptedReader(), 'fine', device=device, grid=map_of)

    def ends(percent, _stage):
        if percent > 40:
            monkeypatch.setattr(pools, '_shutdown', True)

    result = run(clip, ScriptedReader(), device=device, grid=map_of, progress=ends)
    assert pools._shutdown and findings(result) == findings(fine) and result['total_smoke'] == 12


class Cancelled(BaseException):
    pass


def test_a_cancelled_run_leaves_no_thread_behind(run):
    def cancel(percent, _stage):
        if percent > 40:
            raise Cancelled

    with pytest.raises(Cancelled):
        run([SMOKING] * 12, ScriptedReader(), progress=cancel)
    assert settled(threads, 0) == 0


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
    assert P.warmup(with_reader())['smoke_source']['motion_reader'] == used(0)
    assert loaded == [('map', CPU)]


def test_health_lists_the_file(monkeypatch):
    assert _ml_asset_status()['motion_reader'] is True
    monkeypatch.setattr(smoke_motion, 'SMOKE_MOTION_SHA256', '0' * 64)
    assert _ml_asset_status()['motion_reader'] is False

    def broken(_path):
        raise RuntimeError('no torch here')

    monkeypatch.setattr(smoke_motion, 'motion_reader_status', broken)
    assert _ml_asset_status()['motion_reader'] is False

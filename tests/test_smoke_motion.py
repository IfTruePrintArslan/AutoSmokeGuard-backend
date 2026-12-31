"""
The motion reader (``mlcore.smoke_motion``): what moves between the sampled frames of a video
corrects its smoke map.

The heads only know the pictures of their training.  So the two pictures of a frame, and
what a head makes of them, must be those of the training code (``smoke_motion_reference.py``),
although the app sees a video once, frame by frame, and can keep only a few of them.

The file is accepted like those of the smoke map: only with the pinned bytes, never running
code from it, and with a reason instead of an error.  Whole runs are in
``test_smoke_motion_runs.py``.
"""
import concurrent.futures.thread as pools
import threading
import time
import weakref
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

from mlcore import smoke_map, smoke_motion
from mlcore.config import (
    SMOKE_MAP_BACKBONE_SHA256,
    SMOKE_MAP_HEAD_SHA256,
    SMOKE_MOTION_SHA256,
    SMOKE_MOTION_WEIGHTS,
    MLConfig,
)
from mlcore.smoke_map import load_smoke_map, predict_map
from mlcore.smoke_motion import (
    MotionHead,
    MotionReader,
    PictureSettings,
    ReaderFailed,
    VideoMotion,
    load_motion_reader,
    motion_reader_status,
)

from . import smoke_motion_reference as reference
from . import tiny_smoke_map as tiny
from .test_smoke_map import _UNPICKLED, CPU, _CodeInThePickle, files, head_file, tensors, tiny_net  # noqa: F401

#: What the training code has as numbers in its lines.
CONSTANTS = {'side': 512, 'motion_side': 480, 'reach': 5, 'blur': 1.6, 'gain': 5.0, 'jpeg': [92, 95],
             'shapes': [list(shape) for shape in reference.SHAPES]}
REACH = CONSTANTS['reach']


def motion_file(seeds=(4,), **meta):
    return {'meta': {**CONSTANTS, 'head': tiny.MOTION_HEAD, 'layers': tiny.BACKBONES['plain']['layers'],
                     'shift': 0.0, **meta},
            'heads': [tensors(tiny.motion_head(seed)) for seed in seeds]}


# --------------------------------------------------------------------------- #
# clips
# --------------------------------------------------------------------------- #
def scene(seed, height=480, width=880):
    """Soft coloured spots: corners to hold on to."""
    spots = np.random.RandomState(seed).randint(0, 256, (height // 20, width // 20, 3)).astype(np.uint8)
    return cv2.resize(spots, (width, height), interpolation=cv2.INTER_CUBIC)


def with_puff(picture, t):
    """A faint cloud, a few grey levels brighter than what is behind it, that crosses the picture."""
    h, w = picture.shape[:2]
    y, x = np.mgrid[:h, :w]
    cloud = 14 * np.exp(-((x / w - 0.3 - 0.02 * t) ** 2 + (y / h - 0.6) ** 2) / 0.006)
    return np.clip(picture + cloud[..., None], 0, 255).astype(np.uint8)


def pan(n, h, w):
    return [with_puff(scene(1)[20 + 2 * t:20 + 2 * t + h, 10 + 7 * t:10 + 7 * t + w], t) for t in range(n)]


def zoom(n, h, w):
    out = []
    for t in range(n):
        dy, dx = round(h * 0.004 * t), round(w * 0.004 * t)
        out.append(with_puff(cv2.resize(scene(2)[dy:h - dy, dx:w - dx], (w, h)), t))
    return out


def hard_cut(n, h, w):
    """Another place after half of the frames."""
    return [with_puff(scene(3 if t < n / 2 else 4)[3 * t:3 * t + h, 5 * t:5 * t + w], t) for t in range(n)]


def flat(n, h, w):
    """No corner to hold on to; the light changes a little."""
    return [np.full((h, w, 3), 90 + 4 * (t % 3), np.uint8) for t in range(n)]


def always_another(n, h, w):
    return [scene(10 + t)[:h, :w] for t in range(n)]


def near_cut(contrast=1.0, share=1.0):
    """After half of the frames another place, but with little *contrast*, or only in this *share* of the width."""
    def clip(n, h, w):
        frames, there = pan(n, h, w), int(w * (1 - share))
        for frame in frames[n // 2:]:
            frame[:, there:] = frame[::-1, there:].copy()
        return [np.clip(128 + contrast * (frame.astype(np.float32) - 128), 0, 255).astype(np.uint8)
                for frame in frames]

    return clip


def fast_zoom(n, h, w):
    """Nearer by a factor of 1.3 with every frame, and after eight of them back to where it began."""
    big, out = scene(7, 960, 1600), []
    for t in range(n):
        rows, cols = (int(side * 1.8 / 1.3 ** (t % 8)) for side in (h, w))
        y, x = (960 - rows) // 2, (1600 - cols) // 2
        out.append(cv2.resize(big[y:y + rows, x:x + cols], (w, h)))
    return out


CLIPS = {'pan': pan, 'zoom': zoom, 'hard cut': hard_cut, 'flat': flat, 'another picture every time': always_another,
         # Near the limits between a cut and a movement of the camera.  Each of these limits, and each step towards
         # the numbers that are held against them, changes the pictures of at least one of these clips.
         'cut at contrast .3': near_cut(contrast=0.3), 'cut at contrast .5': near_cut(contrast=0.5),
         'cut in 70 % of the width': near_cut(share=0.7), 'cut in 85 % of the width': near_cut(share=0.85),
         'zoom by 1.3 a frame': fast_zoom}


def stream(raw):
    """The sampled frames as ``iter_frames`` hands them out."""
    return ((5 * i, 0.2 * i, frame) for i, frame in enumerate(raw))


#: What a look changed the logits of ``a_map`` by: after the first the reader looks at the next map as well.
LARGE, NOTHING = np.full((6, 10), 9, np.float32), np.zeros((6, 10), np.float32)


class Looking:
    """A reader without networks: what it makes of a frame are the two pictures it was given."""

    settings = PictureSettings.from_meta(CONSTANTS, patch=16)
    change = LARGE
    #: No map can be started on this device: each is made when it is asked for.
    net, device = SimpleNamespace(fit=lambda picture, video: picture), 'a GPU'

    def look(self, picture, _part):
        return picture

    def corrected(self, _grid, frame, motion):
        return (frame, motion), self.change


def a_map(highest=1.0):
    """A smoke map whose highest patch is this one."""
    grid = np.zeros((6, 10), np.float32)
    grid[3, 4] = highest
    return grid


def pictures(motion):
    """The frame in hand and its motion picture."""
    return motion.correct(a_map)


def followed(raw, wanted=lambda t: True):
    """The two pictures of the frames that are *wanted*."""
    motion = VideoMotion(Looking())
    return [pictures(motion) for t, _frame in enumerate(motion.follow(stream(raw))) if wanted(t)]


def assert_same_pictures(got, want):
    assert len(got) == len(want)
    for ours, theirs in zip(got, want):
        for a, b in zip(ours, theirs):
            np.testing.assert_array_equal(a, b)


# --------------------------------------------------------------------------- #
# the two pictures of a frame
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('length', [1, 2, 3, 7, 30])
@pytest.mark.parametrize('clip', CLIPS)
def test_the_pictures_are_those_of_the_training(clip, length):
    raw = CLIPS[clip](length, *((180, 320) if length == 30 else (360, 640)))
    want = reference.pictures(raw)
    assert_same_pictures(followed(raw), want)
    if clip != 'another picture every time':
        assert any(np.any(motion != 128) for _frame, motion in want) == (length > 3), 'nothing moves in this clip'


@pytest.mark.parametrize('height, width, size', [
    (360, 640, (288, 512)), (1080, 1920, (288, 512)), (270, 640, (288, 512)), (320, 640, (288, 512)),
    (640, 360, (512, 288)), (480, 640, (336, 448)), (240, 320, (336, 448)), (576, 720, (336, 448)),
    (640, 480, (448, 336)), (600, 600, (384, 384))])
def test_every_shape_of_video_gets_the_nearest_grid(height, width, size):
    """Of those of the training; a squarer one than 16:9 is made smaller, to at most 600 patches."""
    raw = [cv2.resize(frame, (width, height)) for frame in pan(5, 180, 320)]
    got = followed(raw)
    assert {picture.shape for pair in got for picture in pair} == {(*size, 3)}
    assert_same_pictures(got, reference.pictures(raw))


def test_a_faint_cloud_shows_in_the_motion_and_what_the_camera_does_not():
    """The reason for all of it: 14 grey levels at most, on a picture that moves by itself."""
    for t, (_frame, motion) in enumerate(followed(pan(9, 360, 640))):
        rows, cols = np.mgrid[:288, :512]
        cloud = (cols / 512 - 0.3 - 0.02 * t) ** 2 + (rows / 288 - 0.6) ** 2 < 0.002
        far = (cols / 512 - 0.3 - 0.02 * t) ** 2 + (rows / 288 - 0.6) ** 2 > 0.06
        change = np.abs(motion.astype(int) - 128)
        assert change[cloud].mean() > 5 * change[far].mean()


def test_with_fewer_than_three_neighbours_there_is_no_motion_only_grey():
    for length, moves in ((1, False), (3, False), (4, True)):
        assert [bool(motion.std()) for _frame, motion in followed(pan(length, 180, 320))] == [moves] * length
    before, after = pan(5, 180, 320), always_another(1, 180, 320)      # a cut: the last frame stands alone
    assert [bool(motion.std()) for _frame, motion in followed(before + after)] == [True] * 5 + [False]
    assert set(np.unique(followed(before + after)[-1][1])) == {128}


def test_nothing_from_behind_a_cut_takes_part():
    before, after = pan(6, 180, 320), [frame[::-1] for frame in zoom(6, 180, 320)]
    together, alone = followed(before + after), followed(before) + followed(after)
    assert_same_pictures(together, alone)


def test_another_size_in_the_middle_of_a_video_is_a_cut():
    before, after = pan(6, 180, 320), zoom(6, 240, 320)
    assert_same_pictures(followed(before + after), followed(before) + followed(after))


# --------------------------------------------------------------------------- #
# frame by frame
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('length', [0, 1, 4, 5, 6, 12])
def test_the_frames_come_out_as_they_went_in(length):
    frames = list(stream(pan(length, 180, 320)))
    read = []
    source = (read.append(1) or frame for frame in frames)
    ahead = []
    for n, frame in enumerate(VideoMotion(Looking()).follow(source)):
        assert frame is frames[n]
        ahead.append(len(read) - n - 1)
    assert ahead == [min(REACH, length - n - 1) for n in range(length)], 'none earlier or later than it must be'


def test_only_the_frames_around_the_one_in_hand_are_kept():
    """Of whole frames that one and those read ahead; of small ones also those before it."""
    whole, most = [], []

    def source():
        for i, picture in enumerate(pan(20, 270, 640)):       # wider than the small ones, which are copies then
            frame = (i, i / 5, picture.copy())
            whole.append(weakref.ref(frame[2]))
            yield frame
            del frame
            most.append(settled(lambda: sum(ref() is not None for ref in whole), REACH + 1))

    motion = VideoMotion(Looking())
    for frame in motion.follow(source()):
        pictures(motion)
        assert len(motion._around) <= 2 * REACH + 1
        del frame
    assert len(most) == 20 and max(most) <= REACH + 1


def test_the_thread_never_falls_behind_the_frame_in_hand(monkeypatch):
    """Not even where no map is read, so that nobody waits for it: a frame it has yet to make small is a whole one."""
    original = smoke_motion._small
    monkeypatch.setattr(smoke_motion, '_small', lambda *args: time.sleep(0.01) or original(*args))
    motion = VideoMotion(Looking())
    for _frame in motion.follow(stream(pan(12, 180, 320))):
        assert motion._around[motion._at].small.done()


def settled(count, limit):
    """*count()* once it is down to *limit*: a thread that has just finished may hold on for a moment."""
    end = time.monotonic() + 2
    while count() > limit and time.monotonic() < end:
        time.sleep(0.001)
    return count()


def threads():
    """How many of the reader's threads there are."""
    return sum(thread.name.startswith('asg-motion') for thread in threading.enumerate())


@pytest.fixture
def steps(monkeypatch):
    """The pairs of small grey pictures whose homography was measured."""
    calls = []
    original = smoke_motion._homography
    monkeypatch.setattr(smoke_motion, '_homography', lambda *greys: calls.append(greys) or original(*greys))
    return calls


@pytest.mark.parametrize('wanted, measured', [
    (range(30), 29), (range(0, 30, 2), 29),            # every other one: where the map runs on every other frame
    ([12], 10), ([12, 13], 11), ([2, 27], 7 + 7), ([], 0)])
def test_only_the_frames_that_are_read_cost_anything_and_their_neighbours_take_part(steps, wanted, measured):
    """The others are neighbours all the same.  Each step between two frames is measured once."""
    raw = pan(30, 180, 320)
    want = reference.pictures(raw)
    assert_same_pictures(followed(raw, lambda t: t in wanted), [want[t] for t in wanted])
    assert len(steps) == measured


class Logging(Looking):
    """Notes every step, with the number of the frame it knows the picture from; a step in *failing* fails once."""

    def __init__(self, raw, failing=()):
        self.log, self.failing = [], list(failing)
        self.known = {(part, t): picture for t, pair in enumerate(reference.pictures(raw))
                      for part, picture in zip(('frame', 'motion'), pair)}

    def note(self, step):
        self.log.append(step)
        if step in self.failing:
            self.failing.remove(step)
            raise RuntimeError('out of memory')

    def look(self, picture, part):
        self.note(f'{part} ' + str(next(t for (its, t), known in self.known.items()
                                        if its == part and np.array_equal(known, picture))))
        return picture

    def corrected(self, grid, frame, motion):
        self.note('correction')
        return super().corrected(grid, frame, motion)


@pytest.mark.parametrize('highest, least, read', [
    (0.0299, 0.03, False), (0.03, 0.03, True), (0.0301, 0.03, True), (0.0, 0.03, False), (0.0, 0.0, True)])
def test_a_map_that_shows_next_to_nothing_stays_as_it_is(steps, highest, least, read):
    """0: every frame is read."""
    raw, grid = pan(5, 180, 320), a_map(highest)
    reader = Logging(raw)
    motion = VideoMotion(reader, least)
    for _frame in motion.follow(stream(raw)):
        got = motion.correct(lambda: grid)
        assert (got is not grid) == read
    np.testing.assert_array_equal(grid, a_map(highest))
    assert reader.log == [step for t in range(5) for step in (f'frame {t}', f'motion {t}', 'correction') if read]
    assert len(steps) == (4 if read else 0)
    assert motion.counts == {'frames': 5, 'frames_read': 5 if read else 0}


@pytest.mark.parametrize('failing', ['map', 'frame 2', 'motion 2', 'correction'])
def test_a_second_try_starts_from_the_beginning(failing):
    """What was there before the error may be the reason for it."""
    raw = pan(5, 180, 320)
    reader = Logging(raw, [failing])
    motion = VideoMotion(reader)
    frames = motion.follow(stream(raw))
    for _t in range(3):
        next(frames)

    def corrected():
        return motion.correct(lambda: reader.note('map') or a_map())

    with pytest.raises(RuntimeError if failing == 'map' else ReaderFailed) as caught:
        corrected()
    error = caught.value if failing == 'map' else caught.value.__cause__
    assert type(error) is RuntimeError and str(error) == 'out of memory', 'and it says whose it is'
    reader.log.clear()
    assert_same_pictures([corrected()], reference.pictures(raw)[2:3])
    assert reader.log == ['map', 'frame 2', 'motion 2', 'correction']
    assert motion.counts == {'frames': 1, 'frames_read': 1}, 'a frame, not a try'
    frames.close()                  # the error holds on to it, and it to its thread


@pytest.fixture
def early(monkeypatch):
    """The maps of a clip of four frames, started early and each asked for so many times.

    What was started for frame ``t`` counts as ``t``, a map that was only made when it was asked for as 9.
    Those in *failing* cannot be started, those in *broken* turn out not to be finite.  ``early.log`` has
    the order of things.
    """
    raw, reader = pan(4, 180, 320), Looking()
    reader.net = SimpleNamespace(fit=lambda picture, video: f'frame {number(picture)} at the size of the map')
    reader.device = 'a GPU'

    def number(picture):
        return next(t for t, known in enumerate(raw) if known is picture)

    def ask(motion):
        try:
            return round(10 * float(motion.correct(lambda: a_map(0.9)).max()))
        except FloatingPointError:
            return 'not finite'

    def run(asked=(1, 1, 1, 1), failing=(), broken=()):
        run.log = []

        def start_map(net, picture, device):
            assert net is reader.net and device == 'a GPU'
            _word, t, *how = picture.split()
            assert how == ['at', 'the', 'size', 'of', 'the', 'map']
            run.log.append(f'start {t}')
            if int(t) in failing:
                raise RuntimeError('out of memory')
            return torch.from_numpy(a_map(np.nan if int(t) in broken else int(t) / 10))

        monkeypatch.setattr(smoke_map, 'start_map', start_map)
        motion, got = VideoMotion(reader, least=10, early=True), []             # none of the maps is read
        for t, _frame in enumerate(motion.follow(stream(raw))):
            run.log.append(f'frame {t}')
            got.append([ask(motion) for _ in range(asked[t])])
            run.log.append(f'results {t}')
        return got

    return run


def test_the_next_map_is_started_as_soon_as_one_is_finished(early):
    """A GPU makes it while the processor is busy with the results and with the next frame."""
    assert early() == [[0], [1], [2], [3]]
    assert early.log == ['start 0', 'frame 0', 'start 1', 'results 0', 'frame 1', 'start 2', 'results 1',
                         'frame 2', 'start 3', 'results 2', 'frame 3', 'results 3']


def test_a_started_map_is_for_its_own_frame_only(early):
    """One can be asked for twice, after an error in what comes behind the map, or not at all."""
    assert early(asked=(2, 0, 1, 1)) == [[0, 9], [], [2], [3]]
    assert early.log == ['start 0', 'frame 0', 'start 1', 'results 0', 'frame 1', 'results 1',
                         'start 2', 'frame 2', 'start 3', 'results 2', 'frame 3', 'results 3']


def test_a_second_try_makes_the_map_anew(early):
    """What was started early has failed, and would fail again."""
    assert early(asked=(1, 2, 1, 1), broken=[1]) == [[0], ['not finite', 9], [2], [3]]


@pytest.mark.parametrize('height, width, grid', [
    (360, 640, (31, 56)), (480, 640, (36, 49)), (600, 1024, (32, 55)), (320, 320, (42, 42))])
def test_a_map_that_was_started_early_is_the_one_that_is_made_at_once(height, width, grid):
    """Of a squarer video as well, whose picture is made smaller than that of a photo, and only once: the third of
    these would come out larger again the second time."""
    net = tiny_net('plain', side=896)
    raw = [cv2.resize(frame, (width, height)) for frame in pan(3, 180, 320)]
    motion = VideoMotion(MotionReader(net, motion_file(), CPU), least=2, early=True)              # no map is read
    for _index, _time, frame in motion.follow(stream(raw)):
        early = motion.correct(lambda: pytest.fail('it was not started'))
        assert early.shape == grid
        np.testing.assert_array_equal(early, predict_map(net, frame, CPU, video=True))


def test_a_map_that_cannot_be_started_is_made_when_it_is_asked_for(early):
    """In the loop over the frames the error would end the analysis."""
    assert early(failing=[0, 2]) == [[9], [1], [9], [3]]


# --------------------------------------------------------------------------- #
# where it hardly changed the map before, it rests
# --------------------------------------------------------------------------- #
def logits(p):
    p = np.clip(p.astype(np.float64), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def moved(grid, change):
    """The map after a *change* of its logits."""
    return 1 / (1 + np.exp(-(logits(grid) + change)))


class Changing(Looking):
    """Changes the logits of a map by what *changes* has for its frame, and notes the frames it looks at."""

    def __init__(self, changes, failing=()):
        self.changes, self.failing, self.frame, self.looked = changes, list(failing), None, []

    def corrected(self, grid, _frame, _motion):
        self.looked.append(self.frame)
        if self.frame in self.failing:
            self.failing.remove(self.frame)
            raise RuntimeError('out of memory')
        change = np.zeros(grid.shape, np.float32) + np.float32(self.changes[self.frame])
        return moved(grid, change).astype(np.float32), change


def some_map(t):
    """Another one for every frame, with patches that are surely smoke and surely none."""
    grid = np.random.RandomState(t).uniform(0.05, 0.95, (6, 10)).astype(np.float32)
    grid[0, :2] = 0, 1
    return grid


def resting(changes, maps=some_map, asked=lambda t: 1, failing=(), least=0.03):
    """The reader on ``len(changes)`` frames, whose maps are asked for so many times: what came out, and the reader."""
    reader, out = Changing(changes, failing), []
    motion = VideoMotion(reader, least)
    for t, _frame in enumerate(motion.follow(stream(pan(len(changes), 180, 320)))):
        reader.frame = t
        out.append([motion.correct(lambda: maps(t)) for _ in range(asked(t))])
    reader.counts = motion.counts
    return out, reader


@pytest.mark.parametrize('changes, looked', [
    ([0.5] * 8, [0, 2, 4, 6]),                          # never two rests in a row
    ([9, 9, -0.5, 9, 9, 9, 0, 9], [0, 1, 2, 4, 5, 6]),  # what counts is the change of the look right before
    ([1.5, 9], [0]), ([1.51, 9], [0, 1]), ([-1.5, 9], [0]), ([-1.51, 9], [0, 1])])
def test_after_a_look_that_hardly_changed_the_map_the_reader_rests_once(changes, looked):
    out, reader = resting(changes)
    assert reader.looked == looked
    assert reader.counts == {'frames': len(changes), 'frames_read': len(looked)}, 'a rest is no look'
    for t, (got,) in enumerate(out):
        np.testing.assert_allclose(got, moved(some_map(t), changes[t if t in looked else t - 1]), atol=1e-6)
        assert got.dtype == np.float32 and np.isfinite(got).all()


@pytest.mark.parametrize('six, seventh, rests', [
    ([0] * 6, 9, True), ([1.6] * 6, 0, False), ([9, 0, 0, 0, 0, 0], 9, True), ([9.1, 0, 0, 0, 0, 0], 0, False),
    ([3, 3, 3, -3, -3, -3], 9, True)])                  # it is their mean that has to be small
def test_the_six_patches_on_which_the_map_is_highest_tell_whether_it_changed(six, seventh, rests):
    """Not those of the corrected map: elsewhere it may have changed a lot, and all of that is used again."""
    first = np.linspace(0.1, 0.2, 60, dtype=np.float32).reshape(6, 10)
    order = np.random.RandomState(1).permutation(60)
    first = first.ravel()[order].reshape(6, 10)
    change = np.full(60, seventh, np.float32)
    change[np.argsort(first, axis=None)[-6:]] = six
    change = change.reshape(6, 10)
    out, reader = resting([change, 9], lambda t: some_map(t) if t else first)
    assert reader.looked == ([0] if rests else [0, 1])
    np.testing.assert_allclose(out[1][0], moved(some_map(1), change if rests else 9), atol=1e-6)


@pytest.mark.parametrize('faint, looked', [((2, 5), [0, 3, 6, 8]), ((1, 4), [0, 2, 5, 7])],
                         ids=['behind a rest', 'behind a look'])
def test_it_never_rests_behind_a_map_that_it_did_not_look_at(faint, looked):
    """One without a trace of smoke stays as it is, and is no look."""
    out, reader = resting([0.5] * 9, lambda t: a_map(0.02) if t in faint else some_map(t))
    assert reader.looked == looked and reader.counts == {'frames': 9, 'frames_read': 4}
    for t in faint:
        np.testing.assert_array_equal(out[t][0], a_map(0.02))


@pytest.mark.parametrize('every, looked', [(2, [0, 4, 8]), (3, [0, 3, 6, 9])])
def test_the_map_right_before_may_be_that_of_the_frame_before_the_last(every, looked):
    """As where the map runs on every other frame.  What lies further back says nothing about this one."""
    _out, reader = resting([0.5] * 12, asked=lambda t: t % every == 0)
    assert reader.looked == looked


def test_a_map_of_another_shape_is_looked_at():
    _out, reader = resting([0.5] * 4, lambda t: some_map(t).reshape((6, 10) if t < 1 else (10, 6)))
    assert reader.looked == [0, 1, 3]


def test_a_second_try_decides_as_the_first_did():
    """By the map before the frame, and not by what the first try made of the frame itself."""
    changes = [0.5, 9, 0.5, 9, 9, 0.5, 9, 9]
    once, twice = resting(changes), resting(changes, asked=lambda t: 2)
    assert once[1].looked == [0, 2, 4, 5, 7] and twice[1].looked == [0, 0, 2, 2, 4, 4, 5, 5, 7, 7]
    assert twice[1].counts == once[1].counts == {'frames': 8, 'frames_read': 5}, 'frames, not tries'
    for (want,), got in zip(once[0], twice[0]):
        np.testing.assert_array_equal(got, [want, want])


@pytest.mark.parametrize('bad', [0, 1])
def test_a_map_that_failed_first_gets_what_it_would_have_got(bad):
    """A map on which the reader looks, and one on which it rests."""
    calls = []

    def fails_once(t):
        calls.append(t)
        if t == bad and calls.count(t) == 1:
            raise RuntimeError('out of memory')
        return some_map(t)

    reader, out = Changing([0.5] * 4), []
    motion = VideoMotion(reader)
    for reader.frame, _frame in enumerate(motion.follow(stream(pan(4, 180, 320)))):
        if reader.frame == bad:
            with pytest.raises(RuntimeError):
                motion.correct(lambda: fails_once(reader.frame))
        out.append([motion.correct(lambda: fails_once(reader.frame))])
    want, fine = resting([0.5] * 4)
    assert reader.looked == fine.looked == [0, 2]
    np.testing.assert_array_equal(out, want)


@pytest.mark.parametrize('failures', [1, 2])
def test_an_error_on_the_frame_after_a_rest_is_one_of_that_frame(failures):
    """It is looked at again.  The next frame rests on that look, not on one that failed."""
    reader = Changing([0.5] * 5, [2] * failures)
    motion, got = VideoMotion(reader), []
    for reader.frame, _frame in enumerate(motion.follow(stream(pan(5, 180, 320)))):
        for _try in range(failures if reader.frame == 2 else 0):
            with pytest.raises(ReaderFailed):
                motion.correct(lambda: some_map(2))
        if reader.frame != 2 or failures < 2:
            got.append(motion.correct(lambda: some_map(reader.frame)))
    if failures == 1:
        assert reader.looked == [0, 2, 2, 4] and motion.counts == {'frames': 5, 'frames_read': 3}
        np.testing.assert_allclose(got, [moved(some_map(t), 0.5) for t in range(5)], atol=1e-6)
    else:                       # nothing was looked at right before the next one
        assert reader.looked == [0, 2, 2, 3]


def test_a_frame_it_rests_on_costs_no_pictures(steps):
    """They are neighbours all the same.  Each step between two frames is measured once."""
    raw = pan(9, 180, 320)
    reader = Logging(raw)
    reader.change = NOTHING
    motion = VideoMotion(reader)
    got = [pictures(motion) for _frame in motion.follow(stream(raw))]
    assert reader.log == [step for t in range(0, 9, 2) for step in (f'frame {t}', f'motion {t}', 'correction')]
    assert_same_pictures(got[::2], reference.pictures(raw)[::2])
    for rested in got[1::2]:
        np.testing.assert_allclose(rested, a_map(), atol=1e-4)
    assert len(steps) == 8


# --------------------------------------------------------------------------- #
# where it is certain to look, the two pictures are made ahead
# --------------------------------------------------------------------------- #
FAINT = 'a map without a trace of smoke'
#: Of each frame: what a look changes its map by, and what else there is to it.
FRAMES = {0: (9, 'the first look'), 1: (9, ''), 2: (0.5, ''), 3: (9, 'a rest'), 4: (0.5, 'behind a rest'),
          5: (9, 'a rest'), 6: (9, 'behind a rest'), 7: (9, FAINT), 8: (9, 'behind a faint map'),
          9: (9, 'correction fails'), 10: (9, 'frame fails'), 11: (9, 'motion fails'), 12: (9, FAINT + ', frame fails'),
          13: (9, 'behind a faint map'), 14: (9, 'its map is not asked for'), 15: (9, ''), 16: (-9, '')}


class Seeing(Changing):
    """Notes the pictures of the frames it looks at as well."""

    def __init__(self, *args):
        super().__init__(*args)
        self.seen = []

    def corrected(self, grid, frame, motion):
        self.seen.append((frame, motion))
        return super().corrected(grid, frame, motion)


@pytest.fixture
def through(monkeypatch):
    """The reader on ``FRAMES``: what came of each frame, and the reader.

    ``through.ahead`` has the pictures that were made before the map of their frame was asked for, ``through.made``
    all of them, and whether it was on the reader's own thread.  Those that fail do so once.
    """
    raw, original = pan(len(FRAMES), 180, 320), {}

    def noting(part, small_of):
        name = f'_{part}_picture'
        original[part] = getattr(smoke_motion, name)

        def make(*args):
            t = next(t for t, picture in enumerate(raw) if small_of(*args).frame is picture)      # too small to shrink
            run.made.append((part, t, threading.current_thread().name.startswith('asg-motion')))
            if (part, t) in run.failing:
                run.failing.remove((part, t))
                raise cv2.error('out of memory')
            return original[part](*args)

        monkeypatch.setattr(smoke_motion, name, make)

    noting('frame', lambda this, _settings: this)
    noting('motion', lambda around, at, _settings: around[at].small.result())

    def run(early):
        run.made, run.ahead, out = [], [], []
        run.failing = [(part, t) for t, (_, how) in FRAMES.items() for part in ('frame', 'motion')
                       if f'{part} fails' in how]
        reader = Seeing({t: change for t, (change, _) in FRAMES.items()}, [9])
        motion = VideoMotion(reader, least=0.03, early=early)
        for t, _frame in enumerate(motion.follow(stream(raw))):
            motion._do(int).result()                                # the thread is through with all it was given
            run.ahead += [made for made in run.made if made[1] == t]
            reader.frame, how, tries = t, FRAMES[t][1], []
            for _try in range(0 if 'not asked for' in how else 2):
                try:
                    tries.append(motion.correct(lambda: a_map(0.02) if FAINT in how else some_map(t)))
                    break
                except ReaderFailed:
                    tries.append(ReaderFailed)
            out.append(tries)
        reader.counts = motion.counts
        return out, reader

    run.raw = raw
    return run


def test_its_pictures_are_made_ahead_where_the_reader_is_certain_to_look(through):
    """Behind a look that changed the map a lot, whatever the next map shows; and only on a GPU, which would wait."""
    through(early=True)
    certain = [1, 2, 7, 9, 10, 11, 12, 14, 15, 16]
    assert through.ahead == [(part, t, True) for t in certain for part in ('frame', 'motion')]
    # The others when it looks at them, and those of a frame on which something failed once more: the frame itself
    # on the thread that asks, its motion on the other one.
    late = list(through.made)
    for picture in through.ahead:
        late.remove(picture)
    assert sorted(late) == [(part, t, part == 'motion') for part in ('frame', 'motion')
                            for t in (0, 4, 6, 8, 9, 10, 11, 13)]
    through(early=False)
    assert through.ahead == []


def test_the_reader_gets_the_pictures_that_it_would_get_without_that(through):
    """Whatever becomes of the frame before, and none that failed is used."""
    (out, reader), (want, plain) = through(early=True), through(early=False)
    looks = [0, 1, 2, 4, 6, 8, 9, 9, 10, 11, 13, 15, 16]
    assert reader.looked == plain.looked == looks and reader.counts == plain.counts
    known = reference.pictures(through.raw)
    assert_same_pictures(reader.seen, [known[t] for t in looks])
    for t, (got, expected) in enumerate(zip(out, want, strict=True)):
        assert [one is ReaderFailed for one in got] == [one is ReaderFailed for one in expected] == {
            9: [True, False], 10: [True, False], 11: [True, False], 14: []}.get(t, [False])
        np.testing.assert_array_equal([one for one in got if one is not ReaderFailed],
                                      [one for one in expected if one is not ReaderFailed])


# --------------------------------------------------------------------------- #
# errors
# --------------------------------------------------------------------------- #
def test_an_error_is_raised_where_the_map_is_asked_for_and_a_second_try_can_help(monkeypatch):
    """In the loop over the frames it would end the analysis."""
    raw, original, calls = pan(8, 180, 320), smoke_motion._motion_picture, []

    def fails_once(*args):
        calls.append(1)
        if len(calls) == 3:
            raise cv2.error('out of memory')
        return original(*args)

    monkeypatch.setattr(smoke_motion, '_motion_picture', fails_once)
    motion, got = VideoMotion(Looking()), []
    for i, _frame in enumerate(motion.follow(stream(raw))):
        if i == 2:
            with pytest.raises(ReaderFailed):
                pictures(motion)
        got.append(pictures(motion))
    assert_same_pictures(got, reference.pictures(raw))


def test_a_step_that_could_not_be_measured_is_measured_again(monkeypatch):
    raw, original, calls = pan(8, 180, 320), smoke_motion._homography, []

    def fails_at_the_third(*greys):
        calls.append(1)
        if len(calls) == 3:
            raise cv2.error('no')
        return original(*greys)

    monkeypatch.setattr(smoke_motion, '_homography', fails_at_the_third)
    motion, got = VideoMotion(Looking()), []
    for i, _frame in enumerate(motion.follow(stream(raw))):
        if i == 0:
            with pytest.raises(ReaderFailed):
                pictures(motion)
        got.append(pictures(motion))
    assert_same_pictures(got, reference.pictures(raw))
    assert len(calls) == 8


@pytest.mark.parametrize('early', [False, True])
@pytest.mark.parametrize('ends_at', [0, 3, 11])
def test_a_video_under_analysis_while_the_program_ends_is_finished(monkeypatch, ends_at, early):
    """No pool takes work any more then, although the thread that analyses the video still runs to its end."""
    raw, motion, got = pan(12, 180, 320), VideoMotion(Looking(), early=early), []

    def frames():
        if ends_at == 0:
            monkeypatch.setattr(pools, '_shutdown', True)         # before the first frame has been read
        yield from stream(raw)

    for t, _frame in enumerate(motion.follow(frames())):
        if t == ends_at:
            monkeypatch.setattr(pools, '_shutdown', True)
        got.append(pictures(motion))
    assert_same_pictures(got, reference.pictures(raw))
    assert settled(threads, 0) == 0


@pytest.mark.parametrize('ends', [False, True])
@pytest.mark.parametrize('early', [False, True])
def test_an_error_while_a_frame_is_made_small_is_one_of_its_own(monkeypatch, early, ends):
    """Not one of the loop over the frames, where it would end the analysis; also while the program *ends*."""
    raw, original = pan(8, 180, 320), smoke_motion._small
    monkeypatch.setattr(pools, '_shutdown', ends)
    monkeypatch.setattr(smoke_motion, '_small', lambda picture, settings: (
        original(picture, settings) if picture is not raw[7] else 1 / 0))
    motion, want, came = VideoMotion(Looking(), early=early), reference.pictures(raw[:2]), 0
    for t, _frame in enumerate(motion.follow(stream(raw))):
        came += 1
        if t < 2:
            assert pictures(motion)[0].tobytes() == want[t][0].tobytes(), 'whose motion needs none of the last frame'
        else:
            with pytest.raises(ReaderFailed):
                pictures(motion)
    assert came == 8


def test_a_run_that_stops_early_leaves_no_thread_behind():
    motion = VideoMotion(Looking())
    frames = motion.follow(stream(pan(12, 180, 320)))
    next(frames)
    pictures(motion)
    assert threads() == 1
    frames.close()
    assert settled(threads, 0) == 0


# --------------------------------------------------------------------------- #
# the reader
# --------------------------------------------------------------------------- #
def reference_head(seed):
    head = reference.Net(tiny.MOTION_HEAD['hid'], tiny.MOTION_HEAD['depth'], tiny.BACKBONES['plain']['dim']).eval()
    head.load_state_dict(tensors(tiny.motion_head(seed)), strict=True)
    return head


def by_the_training_code(net, seeds, grid, small, motion, shift=0.0):
    with torch.inference_mode():
        fr, fm = (net.backbone((torch.from_numpy(p[None, ..., ::-1].copy()).permute(0, 3, 1, 2) - net.mean) / net.std,
                               tiny.BACKBONES['plain']['layers'])[0] for p in (small, motion))
        q = np.mean([reference.corrected(reference_head(seed), fr, fm, grid) for seed in seeds], axis=0) + shift
    return 1 / (1 + np.exp(-q))


@pytest.mark.parametrize('seeds, shift', [((4,), 0.0), ((4, 5, 6), 0.0), ((4, 5), -0.4)])
@pytest.mark.parametrize('height, width', [(180, 320), (240, 320), (320, 180), (240, 240)])
def test_the_correction_is_that_of_the_training_code(height, width, seeds, shift):
    """Several heads are averaged as logits, and then moved together."""
    net = tiny_net('plain')
    reader = MotionReader(net, motion_file(seeds, shift=shift), CPU)
    raw = [cv2.resize(frame, (width, height)) for frame in pan(4, 180, 320)]
    small, motion = followed(raw)[1]
    grid = predict_map(net, raw[1], CPU)
    got = reader.correct(grid, small, motion)
    assert got.shape == grid.shape and got.dtype == np.float32
    np.testing.assert_allclose(got, by_the_training_code(net, seeds, grid, small, motion, shift), atol=2e-5)
    assert np.abs(got - grid).max() > 0.05, 'a correction of nothing would show nothing'
    again, change = reader.corrected(grid, reader.look(small, 'frame'), reader.look(motion, 'motion'))
    np.testing.assert_array_equal(again, got)
    assert change.shape == grid.shape and change.dtype == np.float32
    np.testing.assert_allclose(moved(grid, change), got, atol=1e-6)


def test_a_certain_map_does_not_break_it():
    """0 and 1 have no logit."""
    net = tiny_net('plain')
    small, motion = followed(pan(4, 180, 320))[1]
    grid = np.zeros((6, 10), np.float32)
    grid[2:4, 3:6] = 1
    got = MotionReader(net, motion_file(), CPU).correct(grid, small, motion)
    np.testing.assert_allclose(got, by_the_training_code(net, (4,), grid, small, motion), atol=2e-5)


def test_the_map_itself_stays_what_it_was(monkeypatch):
    """Both use one backbone, in turns and on grids of different shapes; the angles of each grid are made once."""
    made = []
    original = smoke_map._rotary
    monkeypatch.setattr(smoke_map, '_rotary', lambda *grid: made.append(grid) or original(*grid))
    net, raw = tiny_net('plain'), pan(4, 180, 320)
    small, motion = followed(raw)[1]
    reader, before = MotionReader(net, motion_file(), CPU), predict_map(net, raw[1], CPU)
    kept = before.copy()
    first = reader.correct(before, small, motion)
    np.testing.assert_array_equal(before, kept)
    np.testing.assert_array_equal(predict_map(net, raw[1], CPU), before)
    np.testing.assert_array_equal(reader.correct(before, small, motion), first)
    assert made == [(6, 10), (18, 32)]
    assert reader.backbone.cls_token is net.backbone.cls_token, 'the weights are there once'


def test_a_correction_that_is_not_finite_is_an_error_not_a_clean_frame():
    reader = MotionReader(tiny_net('plain'), motion_file(), CPU)
    reader.heads.map[1].fill_(float('nan'))
    small, motion = followed(pan(4, 180, 320))[1]
    with pytest.raises(FloatingPointError):
        reader.correct(np.full((6, 10), 0.1, np.float32), small, motion)


@pytest.mark.parametrize('limit, looked', [(0, range(8)), (100, range(0, 8, 2))])
def test_a_video_goes_through_as_a_whole(monkeypatch, limit, looked):
    """:meth:`VideoMotion.correct` takes the pictures of the frame that was handed out last, or the last change."""
    monkeypatch.setattr(smoke_motion, '_SMALL_CHANGE', limit)
    net, raw = tiny_net('plain'), pan(8, 180, 320)
    motion, maps = VideoMotion(MotionReader(net, motion_file(), CPU)), [predict_map(net, frame, CPU) for frame in raw]
    seen = [by_the_training_code(net, (4,), grid, *pair) for grid, pair in zip(maps, reference.pictures(raw))]
    for t, (_index, _time, frame) in enumerate(motion.follow(stream(raw))):
        want = seen[t] if t in looked else moved(maps[t], logits(seen[t - 1]) - logits(maps[t - 1]))
        np.testing.assert_allclose(motion.correct(lambda: predict_map(net, frame, CPU)), want, atol=1e-3)
    assert motion.counts == {'frames': 8, 'frames_read': len(looked)}


# --------------------------------------------------------------------------- #
# the loader
# --------------------------------------------------------------------------- #
@pytest.fixture
def motion_files(files, tmp_path, monkeypatch):  # noqa: F811
    """Writes the smoke map's files and that of the reader, all pinned; gives the reader's path and the map.

    The reader is one for this map.  What is ``None`` in its ``meta`` is not in the file.
    """
    smoke_motion.clear_cache()

    def write(saved=None, pin=True):
        net, reason = load_smoke_map(*files(), CPU)
        assert reason == ''
        saved = motion_file() if saved is None else saved
        saved['meta'] = {name: value for name, value in {
            'backbone_sha256': smoke_map.SMOKE_MAP_BACKBONE_SHA256,
            'map_head_sha256': smoke_map.SMOKE_MAP_HEAD_SHA256, **saved['meta']}.items() if value is not None}
        path = tmp_path / 'motion_reader.pt'
        torch.save(saved, path)
        if pin:
            monkeypatch.setattr(smoke_motion, 'SMOKE_MOTION_SHA256', tiny.sha256(path.read_bytes()))
        return path, net

    yield write
    smoke_motion.clear_cache()


def test_the_loader_returns_one_reader_for_one_map(motion_files):
    path, net = motion_files(motion_file((4, 5)))
    assert motion_reader_status(path) == (True, '')
    reader, reason = load_motion_reader(path, net, CPU)
    assert reason == '' and reader.heads.count == 2
    assert reader.net is net, 'the backbone is not loaded a second time'
    assert load_motion_reader(path, net, CPU)[0] is reader
    smoke_map.clear_cache()
    path, other = motion_files(motion_file((4, 5)))
    again, reason = load_motion_reader(path, other, CPU)
    assert reason == '' and other is not net and again.net is other, 'it goes with the map that is loaded now'


def test_a_missing_file_is_named_with_what_to_do(motion_files):
    path, net = motion_files()
    path.unlink()
    reason = 'motion reader not found (motion_reader.pt); it is part of the source tree'
    assert motion_reader_status(path) == (False, reason)
    assert load_motion_reader(path, net, CPU) == (None, reason)
    for nothing in (None, ''):
        assert motion_reader_status(nothing) == (False, 'no motion reader weights path configured')
        assert load_motion_reader(nothing, net, CPU) == (None, 'no motion reader weights path configured')


@pytest.mark.parametrize('loaded_before', [False, True])
def test_a_file_with_other_bytes_is_refused(motion_files, loaded_before):
    path, net = motion_files()
    if loaded_before:
        assert load_motion_reader(path, net, CPU)[0] is not None
    path.write_bytes(path.read_bytes()[:-1])
    for ok, reason in (motion_reader_status(path), load_motion_reader(path, net, CPU)):
        assert not ok and reason.startswith('motion reader failed the sha256 check (got ')


@pytest.mark.parametrize('meta, reason', [
    ({'backbone_sha256': '0' * 64}, 'the motion reader was trained on another backbone'),
    ({'map_head_sha256': '0' * 64}, 'the motion reader was trained on another smoke map'),
    ({'map_head_sha256': None}, 'the motion reader does not say on which smoke map it was trained')])
def test_a_reader_for_another_map_is_refused(motion_files, meta, reason):
    """What it learnt is where that one map is wrong."""
    path, net = motion_files(motion_file(**meta))
    assert load_motion_reader(path, net, CPU) == (None, reason)


def without(saved, *names):
    return {**saved, 'meta': {k: v for k, v in saved['meta'].items() if k not in names}}


@pytest.mark.parametrize('saved', [
    {**motion_file(), 'heads': []},
    {**motion_file(), 'heads': [tensors(tiny.head('plain'))]},
    {**motion_file(), 'heads': [{k: v for k, v in tensors(tiny.motion_head()).items() if k != 'a'}]},
    motion_file(layers=(1, 2, 9)),
    without(motion_file(), 'reach'),
    without(motion_file(), 'head'),
    {**motion_file(), 'heads': _CodeInThePickle()},
], ids=['no head', 'a head of the smoke map', 'a tensor missing', 'a layer the backbone lacks', 'a constant missing',
        'no head settings', 'code in the file'])
def test_the_pinned_file_is_still_read_strictly_and_never_runs_code(motion_files, saved):
    path, net = motion_files(saved)
    reader, reason = load_motion_reader(path, net, CPU)
    assert reader is None and reason.startswith('motion reader could not be loaded (')
    assert _UNPICKLED == [], 'weights_only=True must never run code from the file'


def test_without_a_real_map_there_is_no_reader_and_no_error(motion_files):
    """As in a test or a replay that stands in for the network."""
    path, _net = motion_files()
    reader, reason = load_motion_reader(path, object(), CPU)
    assert reader is None and reason.startswith('motion reader could not be loaded (')


def test_the_committed_reader_is_the_pinned_one_and_learnt_from_these_pictures():
    assert motion_reader_status(SMOKE_MOTION_WEIGHTS) == (True, '')
    assert MLConfig().validate().smoke_motion_weights == str(SMOKE_MOTION_WEIGHTS)
    saved = torch.load(SMOKE_MOTION_WEIGHTS, map_location='cpu', weights_only=True)
    meta = saved['meta']
    assert tiny.sha256(SMOKE_MOTION_WEIGHTS.read_bytes()) == SMOKE_MOTION_SHA256
    assert meta['backbone_sha256'] == SMOKE_MAP_BACKBONE_SHA256
    assert {name: meta[name] for name in CONSTANTS} == CONSTANTS, 'the pictures of smoke_motion_reference.py'
    assert saved['heads']
    for state in saved['heads']:
        MotionHead(384, len(meta['layers']), meta['head']['hid'], meta['head']['depth']).load_state_dict(state)


def test_the_committed_reader_is_one_for_the_committed_map():
    """The loader refuses it otherwise, and every video goes without."""
    meta = torch.load(SMOKE_MOTION_WEIGHTS, map_location='cpu', weights_only=True)['meta']
    assert meta.get('map_head_sha256') == SMOKE_MAP_HEAD_SHA256

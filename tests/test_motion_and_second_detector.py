"""
The motion reader and the second vehicle detector in one video.

On every sampled frame: the smoke map, the reader where that map has a trace of smoke, and the second detector
where the corrected map has a region or its own vehicle was a moment ago, though never on two frames in a row.
Only the networks are scripted; the run around them is real.
"""
import numpy as np
import pytest

from mlcore import smoke_cver

from .test_second_vehicle_detector import (  # noqa: F401  (fixture)
    TRACTOR,
    Passes,
    Second,
    Watches,
    frames_with,
    second,
)
from .test_smoke_before_helper_boxes import ScriptedNetworks
from .test_smoke_map_gate import CAR_ROW, TRUCK_SMOKE, networks, no_environment_override  # noqa: F401  (fixtures)
from .test_smoke_map_rule import map_of
from .test_smoke_motion_runs import ScriptedReader, run, used  # noqa: F401  (fixture)

FAINT, FAINTER, STRONG = 0.06, 0.04, 0.9


@pytest.fixture
def analyse(run, second):  # noqa: F811
    """A run on frames with a car and, beside it, smoke of these strengths where only *model* sees a vehicle."""
    def go(strengths, reader, model, grid=map_of, **settings):
        cfg = second(model=model)
        return run([([CAR_ROW], [(*TRUCK_SMOKE, strength)]) for strength in strengths], reader, grid=grid,
                   smoke_map_second_weights=cfg.smoke_map_second_weights, **settings)

    return go


def test_it_is_not_asked_where_the_reader_takes_the_smoke_away(analyse):
    model = Watches(TRACTOR)
    result = analyse([STRONG] * 8, ScriptedReader(lambda grid: grid / 10), model)
    assert model.frames == [] and result['total_smoke'] == 0
    assert result['smoke_source']['motion_reader'] == used(8)


def test_it_is_asked_where_only_the_reader_sees_smoke_and_gets_that_frame(analyse):
    there = (2, 3, 4, 5)
    model = Passes(*there)
    result = analyse([FAINT if n in there else FAINTER for n in range(10)],
                     ScriptedReader(lambda grid: np.where(grid > 0.05, np.float32(0.9), grid)), model)
    assert model.frames == [2, 4, 6], 'every other one, and it looks for its vehicle once more'
    assert frames_with(result, 'vehicle', smoking=True) == [5 * n for n in there], 'its numbers in the file'


def test_every_step_has_the_frame_in_hand_while_a_gpu_is_at_the_next_map(analyse, run):  # noqa: F811
    """And runs once on it at most, although the map is made before the vehicles are complete."""
    log = []

    def note(step, picture):
        log.append((step, ScriptedNetworks.index(picture), run.started[-1]))      # and the map started last

    class Reader(ScriptedReader):
        def corrected(self, grid, frame, motion):
            log.append('reader')
            return super().corrected(grid, frame, motion)

    class Model(Second):
        def predict(self, image, conf, **kwargs):
            note('second detector', image)
            return super().predict(image, conf, **kwargs)

    analyse([STRONG] * 4, Reader(), Model(TRACTOR), grid=lambda raw: note('map', raw) or map_of(raw))
    assert log == [('map', 0, 0), 'reader', ('second detector', 0, 1),
                   ('map', 1, 1), 'reader',
                   ('map', 2, 2), 'reader', ('second detector', 2, 3),
                   ('map', 3, 3), 'reader']


@pytest.mark.parametrize('trouble', ['the reader', 'behind the map', 'the second detector'])
def test_an_error_leaves_every_frame_counted_once(analyse, monkeypatch, trouble):
    """After one in the first two the frame is done again; the second detector is not asked again."""
    calls, original = [], smoke_cver.assign_regions

    def fails_once(answer):
        def step(*args, **kwargs):
            calls.append(1)
            if len(calls) == 4:
                raise RuntimeError('out of memory')
            return answer(*args, **kwargs)

        return step

    reader = ScriptedReader(fails_once(lambda grid: grid) if trouble == 'the reader' else lambda grid: grid)
    if trouble == 'behind the map':
        monkeypatch.setattr(smoke_cver, 'assign_regions', fails_once(original))
    model = Watches(TRACTOR)
    model.broken_from = 3 if trouble == 'the second detector' else None
    source = analyse([STRONG] * 8, reader, model)['smoke_source']
    assert len(calls) == (0 if model.broken_from else 9)
    assert source['status'] == 'smoke_map' and source['motion_reader'] == used(8)
    assert bool(source['second_vehicle_detector']) is (model.broken_from is None)

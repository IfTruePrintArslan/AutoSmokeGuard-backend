"""
Strong smoke whose owner changes from frame to frame (``mlcore.smoke_unowned.AnyOwnerSmoke``).

A shaken camera, or several cars that drive through smoke that hangs at one place: every
region has an owner, but no vehicle has it often enough, and the rule for smoke without a
vehicle does not see it.  With the motion reader, and when nothing else raised an alarm,
the regions are then judged whoever owns them, by a much higher line.

The runs have the reader (``ScriptedReader``, which changes nothing); a frame is
``(YOLO rows, [(x0, y0, x1, y1, P)])``.
"""
import numpy as np
import pytest

from mlcore import pipeline as P
from mlcore.config import MLConfig
from mlcore.smoke_unowned import AnyOwnerSmoke

from .test_smoke_before_helper_boxes import CAR
from .test_smoke_map_failure import findings as comparable
from .test_smoke_map_gate import (  # noqa: F401  (fixtures)
    CAR_ROW,
    CAR_SMOKE,
    networks,
    no_environment_override,
    photo_networks,
    run_photo,
)
from .test_smoke_map_gate import files, written
from .test_smoke_map_rule import map_of
from .test_smoke_motion_runs import ScriptedReader, run  # noqa: F401  (fixture)

#: One plume, and three boxes that each have a part of it and hardly any of each other.
PLUME = (144, 112, 192, 144)
BOXES = [(40, 40, 160, 150, 0.9, CAR), (176, 40, 296, 150, 0.9, CAR), (110, 130, 230, 230, 0.9, CAR)]
#: Smoke that no box has.
ALONE = (16, 192, 64, 224)
EMPTY = ([], [])


def passing_by(strength=0.97, frames=9):
    return [([BOXES[i % 3]], [(*PLUME, strength)]) for i in range(frames)]


def analyse(run, frames, name='out', **settings):  # noqa: F811
    return run(frames, ScriptedReader(), name, grid=map_of, **settings)


def found(result):
    return [v for v in result['vehicles'] if v['vehicle_type'] == 'unidentified']


def entry(result):
    return result['smoke_persistence'].get('any_owner')


def moved(line, sensitivity):
    odds = line / (1 - line) * sensitivity / (1 - sensitivity)
    return odds / (1 + odds)


def shown(result):
    """What the rule must not touch where it has nothing to say."""
    result = comparable(result, 'smoke_source')
    result['smoke_persistence'] = {k: v for k, v in result['smoke_persistence'].items() if k != 'any_owner'}
    return result


def same_as_without(run, tmp_path, frames, **settings):  # noqa: F811
    with_it = analyse(run, frames, 'with', **settings)
    without = analyse(run, frames, 'without', smoke_motion_any_owner_min_strength=0, **settings)
    assert shown(with_it) == shown(without) and entry(without) is None
    assert files(tmp_path / 'with') == files(tmp_path / 'without') == written(with_it)
    return with_it


def test_the_setting():
    assert MLConfig().validate().smoke_motion_any_owner_min_strength == 0.95
    assert MLConfig(smoke_motion_any_owner_min_strength=7).validate().smoke_motion_any_owner_min_strength == 0.999
    assert MLConfig(smoke_motion_any_owner_min_strength=-1).validate().smoke_motion_any_owner_min_strength == 0.0
    assert MLConfig.from_dict({'smoke_motion_any_owner_min_strength': '0.9'}).smoke_motion_any_owner_min_strength == 0.9


def test_smoke_whose_owner_changes_is_one_finding(run, tmp_path):  # noqa: F811
    result = analyse(run, passing_by())
    rows = found(result)
    assert [v['frame_number'] for v in rows] == list(range(0, 45, 5))
    assert all(v['bounding_box'] == {'x': 144, 'y': 112, 'w': 48, 'h': 32} and v['track_index'] is None for v in rows)
    assert all(v['smoke']['mask_path'] for v in rows[:4])
    cars = [v for v in result['vehicles'] if v['vehicle_type'] == 'car']
    assert len(cars) == 9 and not any(v['smoke'] for v in cars)
    assert {e['vehicle_type'] for e in result['identified_vehicles']} == {'car'}
    indexes = [v['track_index'] for v in cars]
    assert len(set(indexes)) >= 3 and max(map(indexes.count, indexes)) < 4, 'no vehicle has four hits'
    assert result['total_smoke'] == 9 and result['overall_severity'] != 'none'
    assert result['smoke_persistence']['confirmed_vehicles'] == 0
    assert result['smoke_persistence']['unidentified']['rows_reported'] == 0
    assert entry(result) == {'min_strength': 0.95, 'strength': pytest.approx(0.97), 'rows_reported': 9}
    assert result['annotated_frames'] and files(tmp_path / 'out') == written(result)


def test_a_frame_without_a_map_takes_over_the_regions(run):  # noqa: F811
    """On a processor every other frame has a map, and the row is there on all of them."""
    result = analyse(run, passing_by(), device='cpu')
    assert result['smoke_source']['smoke_map_stride'] == 2
    assert [v['frame_number'] for v in found(result)] == list(range(0, 45, 5))


@pytest.mark.parametrize('strength, sensitivity, alarm', [
    (0.93, 0.5, False), (0.93, 0.25, True), (0.97, 0.75, False), (0.97, 0.5, True)])
def test_the_line_and_the_sensitivity(run, strength, sensitivity, alarm):  # noqa: F811
    result = analyse(run, passing_by(strength), mask_threshold=sensitivity)
    assert entry(result)['min_strength'] == pytest.approx(moved(0.95, sensitivity))
    assert len(found(result)) == (9 if alarm else 0) and result['total_smoke'] == len(found(result))


@pytest.mark.parametrize('frames, kinds', [
    ([([CAR_ROW], [(*CAR_SMOKE, 0.97)])] * 8, {'car'}),
    ([([(*CAR_ROW[:4], 0.2, CAR)], [(*CAR_SMOKE, 0.97)])] * 8, {'vehicle'}),
    ([([BOXES[1]], [(*ALONE, 0.97)])] * 8, {'car', 'unidentified'}),
], ids=['a vehicle smokes', 'a helper vehicle smokes', 'smoke without a vehicle'])
def test_next_to_another_alarm_it_says_nothing(run, tmp_path, frames, kinds):  # noqa: F811
    result = same_as_without(run, tmp_path, [*passing_by(), EMPTY, EMPTY, EMPTY, *frames])
    assert {v['vehicle_type'] for v in result['vehicles'] if v['smoke']} == kinds - (
        {'car'} if 'unidentified' in kinds else set())
    assert entry(result) == {'min_strength': 0.95, 'strength': None, 'rows_reported': 0}


def test_off_and_without_the_reader_there_is_none(run, tmp_path):  # noqa: F811
    frames = passing_by()
    assert len(found(analyse(run, frames, 'on'))) == 9
    for name, result in [
            ('off', analyse(run, frames, 'off', smoke_motion_any_owner_min_strength=0)),
            ('plain', analyse(run, frames, 'plain', smoke_motion=False))]:
        assert result['total_smoke'] == 0 and entry(result) is None, name
        assert files(tmp_path / name) == written(result)

    def broken(grid):
        if reader.asked[4:]:
            raise RuntimeError('out of memory')
        return grid

    reader = ScriptedReader(broken)
    result = run(frames, reader, 'on the way', grid=map_of)
    assert result['smoke_source']['motion_reader']['used'] is False
    assert result['total_smoke'] == 0 and entry(result) is None


def test_a_photo_and_a_single_frame_have_none(run, photo_networks, networks, tmp_path):  # noqa: F811
    video = analyse(run, passing_by(frames=1), 'one')
    assert entry(video) is None and video['smoke_persistence']['applied'] is False
    networks(grid=map_of)
    photo = run_photo(tmp_path, passing_by(frames=1)[0], 'photo')
    assert entry(photo) is None
    assert len(found(analyse(run, passing_by(), 'many'))) == 9


@pytest.mark.parametrize('frames', [
    passing_by(frames=3),
    [*passing_by(frames=2), EMPTY, *passing_by(frames=2)],
], ids=['three hits', 'no three in a row'])
def test_it_needs_the_hits_and_the_run_of_smoke_without_a_vehicle(run, frames):  # noqa: F811
    result = analyse(run, frames)
    assert result['total_smoke'] == 0 and entry(result)['rows_reported'] == 0
    assert len(found(analyse(run, passing_by(frames=4), 'enough'))) == 4


def fail(*_args, **_kwargs):
    raise RuntimeError('broken')


@pytest.mark.parametrize('name', ['add', 'rows', 'picture'])
def test_an_error_costs_this_finding_only(run, monkeypatch, tmp_path, name):  # noqa: F811
    monkeypatch.setattr(AnyOwnerSmoke, name, fail)
    result = same_as_without(run, tmp_path, passing_by())
    assert result['total_smoke'] == 0 and len(result['vehicles']) == 9


def test_an_error_in_the_summary_costs_the_entry_only(run, monkeypatch):  # noqa: F811
    monkeypatch.setattr(AnyOwnerSmoke, 'strength', fail)
    result = analyse(run, passing_by())
    assert len(found(result)) == 9 and entry(result) is None
    assert 'unidentified' in result['smoke_persistence']


def test_stopping_early_changes_nothing(run, monkeypatch, tmp_path):  # noqa: F811
    """Once a vehicle's alarm is certain the collector stops: no later frame can take that alarm away."""
    stops, stop = [], AnyOwnerSmoke.stop
    monkeypatch.setattr(AnyOwnerSmoke, 'stop', lambda self: stops.append(1) or stop(self))
    rng, findings_made = np.random.default_rng(7), 0
    for case in range(40):
        frames = []
        steady = case % 2       # a car that smokes for a while, so that some runs stop early
        for i in range(int(rng.integers(10, 30))):
            if steady and 2 <= i < 12:
                frames.append(([CAR_ROW], [(*CAR_SMOKE, float(rng.choice([0.97, 0.99, 0.5])))]))
            else:
                box = [BOXES[int(rng.integers(3))]] if rng.random() < 0.8 else []
                smoke = [(*PLUME, float(rng.choice([0.99, 0.97, 0.6])))] if rng.random() < 0.8 else []
                frames.append((box, smoke))
        early = analyse(run, frames, f'early{case}')
        with monkeypatch.context() as patch:
            patch.setattr(P, '_alarm_for_good', lambda track, rule: False)
            late = analyse(run, frames, f'late{case}')
        assert comparable(early, 'smoke_source') == comparable(late, 'smoke_source'), case
        assert files(tmp_path / f'early{case}') == files(tmp_path / f'late{case}'), case
        findings_made += bool(entry(early)['rows_reported'])
    assert len(stops) > 5 and findings_made > 5

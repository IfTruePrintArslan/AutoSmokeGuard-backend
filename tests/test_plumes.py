"""
One owner for one plume (``mlcore.plumes``): of several vehicles that got a part of the same smoke
only the one it belongs to stays on the list with smoke.

First the rule by itself on regions written down by hand, then what the smoke map says of a frame.
Then whole runs with scripted networks: rows, numbers, files, pictures, names and plates must all
tell the same, and the alarm must be the one from before.
"""
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from mlcore import pipeline as P
from mlcore.config import MLConfig
from mlcore.plumes import PlumeRegion, Plumes
from mlcore.smoke_cver import RegionSource
from mlcore.smoke_map_source import MapSource
from mlcore.tracking import mean_strength

from .test_joined_vehicles import seen
from .test_pictures import drawn  # noqa: F401  (fixture)
from .test_plate_pipeline import plates  # noqa: F401  (fixture: scripted plate reader)
from .test_smoke_before_helper_boxes import BUS, CAR, TRUCK
from .test_smoke_map_gate import (  # noqa: F401  (fixtures)
    CAR_ROW,
    CAR_SMOKE,
    files,
    networks,
    photo_networks,
    run_photo,
    smoking,
    written,
)
from .test_smoke_map_rule import BUS_ROW, BUS_SMOKE, no_environment_override, run  # noqa: F401  (fixtures)

# --------------------------------------------------------------------------- #
# the rule
# --------------------------------------------------------------------------- #
HERE, THERE = (100, 100, 200, 200), (600, 100, 700, 200)                    # two places far apart


def region(owner=None, touches=(), at=HERE, part=1):
    return PlumeRegion(at, part, owner, tuple(touches))


def keeps(vehicles, maps, stride=1):
    """Which of the *vehicles*, ``{track: strength}``, keep their smoke; a box has the number of its track."""
    plumes = Plumes(4, stride)
    for step, regions in enumerate(maps):
        plumes.add(step, regions, [(False, track) for track in range(10)])
    return sorted(plumes.smoking(vehicles, lambda box: box[1]))


OWN_AND_OTHER = [region(0, [0]), region(1, [1], THERE, 2)]                  # each vehicle at its own plume
CASES = {
    'one vehicle': ({3: 0.9}, [[], [region(3, [3])]], [3]),
    'one drives through the smoke of the other':
        ({0: 0.95, 1: 0.97}, [[region(0, [0])]] * 5 + [[region(1, [0, 1])]] * 5, [0]),
    'one beside it only got it because nothing was nearer':
        ({0: 0.97, 1: 0.95}, [[region(0)]] * 8 + [[region(1, [1])]] * 5, [1]),
    'two plumes': ({0: 0.95, 1: 0.9}, [OWN_AND_OTHER] * 6, [0, 1]),
    'two pieces that are one part of the map on one frame':
        ({0: 0.9, 1: 0.95},
         [[region(0, [0])]] + [OWN_AND_OTHER] * 5 + [[region(0, [0]), region(1, [1], THERE, 1)]], [0]),
    'two frames without it': ({0: 0.9, 1: 0.95}, [[region(0, [0])]] * 6 + [[]] * 2 + [[region(1, [1])]] * 5, [0]),
    'three frames without it': ({0: 0.9, 1: 0.95}, [[region(0, [0])]] * 6 + [[]] * 3 + [[region(1, [1])]] * 5, [0, 1]),
    'three frames of its own': ({0: 0.9, 1: 0.95}, [[region(0, [0])]] * 6 + [[]] * 3 + [[region(1, [1])]] * 3, [0]),
    'two regions on a frame count once':
        ({0: 0.95, 1: 0.9}, [[region(0, [0]), region(0, [0], THERE)]] * 4 + [[region(1, [1])]] * 5, [1]),
    'overlapped equally often: to whom it was given':
        ({0: 0.97, 1: 0.9}, [[region(0, [0, 1])]] * 2 + [[region(1, [0, 1])]] * 4, [1]),
    'given equally often: the stronger': ({0: 0.91, 1: 0.96}, [[region(0)]] * 4 + [[region(1)]] * 4, [1]),
    'equally strong: the first': ({4: 0.9, 7: 0.9}, [[region(4, [4])]] * 4 + [[region(7, [7])]] * 4, [4]),
    'a plume can belong to one that was never given it':
        ({0: 0.9, 1: 0.95}, [[region(0, [0, 1]), region(1, [1], THERE, 2)]] * 5 + [[region(None, [1])]] * 4, [1]),
    'nobody has enough frames: the strongest':
        ({0: 0.9, 1: 0.95}, [[region(0, [0])]] * 3 + [[]] * 3 + [[region(1, [1])]] * 3, [1]),
    'boxes of others do not count':
        ({2: 0.9, 5: 0.92}, [[region(8, [8])]] * 9 + [[region(2, [2])]] * 5 + [[region(5, [5])]] * 4, [2]),
}


@pytest.mark.parametrize('vehicles, maps, stay', CASES.values(), ids=CASES)
def test_who_keeps_the_smoke(vehicles, maps, stay):
    assert keeps(vehicles, maps) == stay


def test_a_map_on_every_other_frame_stands_for_two():
    maps = [OWN_AND_OTHER] * 2 + [[region(0, [0])]]
    assert keeps({0: 0.9, 1: 0.95}, maps, stride=2) == [0, 1] and keeps({0: 0.9, 1: 0.95}, maps) == [1]
    assert keeps({0: 0.9, 1: 0.95}, [OWN_AND_OTHER] + [[region(0, [0])]] * 2, stride=2) == [0]


def test_without_tracks_for_the_helper_boxes_these_are_nobodys():
    """The helper step has failed on this frame: the regions still have its boxes."""
    plumes = Plumes(1)
    plumes.add(0, [region(1, [0, 1])], [(False, 0)])
    assert plumes.smoking({0: 0.9, 1: 0.99}, lambda box: box[1]) == {0}


# --------------------------------------------------------------------------- #
# what the map says of a frame
# --------------------------------------------------------------------------- #
def box(x0, y0, x1, y1):
    return {'bbox': {'x': x0, 'y': y0, 'w': x1 - x0, 'h': y1 - y0}, 'confidence': 0.9, 'vehicle_type': 'car'}


GRID = np.zeros((15, 20), np.float32)                                       # patches of 16 pixels
GRID[7:9, 3:6], GRID[7, 6:8], GRID[7:9, 8:10] = 0.5, 0.12, 0.4              # two regions, faint smoke between them
GRID[2:4, 15:17], GRID[12, 12] = 0.9, 0.5                                   # one elsewhere, and a single patch
LEFT, MIDDLE, RIGHT = (48.0, 112.0, 96.0, 144.0), (128.0, 112.0, 160.0, 144.0), (240.0, 32.0, 272.0, 64.0)
CARS, HELPERS = [box(20, 40, 90, 113), box(96, 100, 128, 150)], [box(150, 100, 200, 200), box(230, 30, 300, 100)]
PICTURE = np.zeros((240, 320, 3), np.uint8)


def says(index=0, stride=1, one_frame=False, **settings):
    source = MapSource(MLConfig(**settings).validate(), lambda raw: GRID, stride, one_frame=one_frame)
    for step in range(index + 1):
        source.analyze(PICTURE, PICTURE, CARS, 0, index=step)
        source.analyze_helpers(PICTURE, PICTURE, CARS, HELPERS, index=step)
    return source.plume_regions([*CARS, *HELPERS])


def test_what_a_map_says_of_its_regions():
    """The second car stands between two regions and touches their edges: near enough to get one, but no contact."""
    found = {region.box: region for region in says()}
    assert set(found) == {LEFT, MIDDLE, RIGHT}
    assert (found[LEFT].owner, found[LEFT].touches) == (0, (0,)), 'one pixel is contact'
    assert (found[MIDDLE].owner, found[MIDDLE].touches) == (1, (2,)), 'whoever it was given to'
    assert (found[RIGHT].owner, found[RIGHT].touches) == (3, (3,)), 'the helper boxes come after the vehicles'
    assert found[LEFT].part == found[MIDDLE].part != found[RIGHT].part, 'joined by faint smoke'


def test_parts_are_joined_from_the_threshold_on():
    parts = {region.box: region.part for region in says(smoke_map_part_threshold=0.13)}
    assert len(set(parts.values())) == 3


@pytest.mark.parametrize('chosen', [{'index': 1, 'stride': 2}, {'one_frame': True}, {'smoke_map_part_threshold': 0}],
                         ids=['a frame without a map', 'a photo', 'switched off'])
def test_nothing_is_said_of(chosen):
    assert says(**chosen) is None


def test_the_other_region_source_says_nothing():
    cfg = MLConfig().validate()
    source = RegionSource(cfg, lambda raw: GRID, 1, 0.2, 2)
    source._confirm_owned = lambda *a, **k: {}
    source.analyze(PICTURE, PICTURE, CARS, 0, index=0)
    assert len(source.regions) == 3 and source.plume_regions(CARS) is None


def test_the_setting_is_sanitised():
    assert MLConfig().validate().smoke_map_part_threshold == 0.1
    assert MLConfig(smoke_map_part_threshold=-1).validate().smoke_map_part_threshold == 0
    above = MLConfig(smoke_map_part_threshold=0.5, smoke_map_region_threshold=0.3).validate()
    assert above.smoke_map_part_threshold == 0.3, 'every region is in a part'


# --------------------------------------------------------------------------- #
# whole runs (320x240)
# --------------------------------------------------------------------------- #
PASSING = (40, 90, 130, 180, 0.9, BUS)              # covers all the smoke of the car, whose box covers 8 pixels of it


def passing():
    """A smoking car; its smoke is gone for two frames, then a vehicle drives through it, and it looks stronger."""
    return ([([CAR_ROW], [(*CAR_SMOKE, 0.9)])] * 10 + [([CAR_ROW], [])] * 2
            + [([CAR_ROW, PASSING], [(*CAR_SMOKE, 0.99)])] * 5)


def without_smoke(row):
    return {name: value for name, value in row.items() if name != 'smoke'}


@pytest.mark.parametrize('device', ['mps', 'cpu'])                          # cpu: a map on every other frame
def test_a_vehicle_in_the_smoke_of_another_is_a_clean_one(run, tmp_path, device):  # noqa: F811
    before = run(passing(), 'before', device=device, smoke_map_part_threshold=0)
    result = run(passing(), device=device)
    assert len(before['vehicles']) == 22 and Counter(smoking(before)) == {(0, 'car'): 10, (1, 'bus'): 5}, 'the premise'
    assert Counter(smoking(result)) == {(0, 'car'): 10}
    assert [without_smoke(row) for row in result['vehicles']] == [without_smoke(row) for row in before['vehicles']]
    assert [row['smoke'] for row in result['vehicles'] if row['track_index'] == 0] == [
        row['smoke'] for row in before['vehicles'] if row['track_index'] == 0]
    for name in ('total_vehicles', 'avg_confidence', 'frames_processed', 'smoke_persistence', 'smoke_source'):
        assert result[name] == before[name], name

    left = [row['smoke'] for row in result['vehicles'] if row['smoke']]
    assert result['total_smoke'] == 10 and result['severity_counts'] == {
        band: sum(smoke['severity'] == band for smoke in left) for band in result['severity_counts']}
    assert result['mean_intensity'] == pytest.approx(np.mean([smoke['intensity'] for smoke in left]))
    assert files(tmp_path / 'out') == written(result) and files(tmp_path / 'before') == written(before)
    assert [(entry['track_index'], entry['vehicle_type']) for entry in result['identified_vehicles']] == [
        (0, 'car'), (1, 'bus')], 'as every clean vehicle'


def test_the_pictures_show_what_is_left(run, drawn):  # noqa: F811
    run(passing(), 'before', smoke_map_part_threshold=0)
    (vehicles, stamp), *_others = drawn
    assert stamp.startswith('frame 12 ') and [v['name'] for v in vehicles] == ['Car 1', 'Bus 1'], 'the premise'
    drawn.clear()
    result = run(passing())
    strongest = max(row['smoke']['intensity'] for row in result['vehicles'] if row['smoke'])
    vehicles, _stamp = drawn[0]
    assert [(v['name'], [smoke['intensity'] for smoke in v['smoke']]) for v in vehicles] == [('Car 1', [strongest])]
    assert Path(result['annotated_frames'][0]).stem in {
        f"frame_{row['frame_number']:06d}" for row in result['vehicles'] if row['smoke']}
    for vehicles, _stamp in drawn:
        assert [(v['name'], bool(v['smoke'])) for v in vehicles if v['name'] != 'Car 1'] in ([], [('Bus', False)])


def test_its_plate_is_not_read(run, plates):  # noqa: F811
    run(passing(), 'before', plate_enabled=True, smoke_map_part_threshold=0)
    assert len(plates.calls) == 2, 'the premise'
    plates.reset()
    result = run(passing(), plate_enabled=True)
    assert len(plates.calls) == 1
    assert [entry['plate']['status'] for entry in result['identified_vehicles']] == ['read', 'skipped']


HELPER_BUS = (*PASSING[:4], 0.3, BUS)


@pytest.mark.parametrize('clip, stays, leaves', [
    # The car is hidden by the vehicle in front, which is below the vehicle threshold.
    ([([CAR_ROW], [(*CAR_SMOKE, 0.9)])] * 10 + [([HELPER_BUS], [(*CAR_SMOKE, 0.99)])] * 5, 'car', 'vehicle'),
    ([([HELPER_BUS], [(*CAR_SMOKE, 0.9)])] * 10 + [([CAR_ROW], [(*CAR_SMOKE, 0.99)])] * 5, 'vehicle', 'car'),
], ids=['a helper vehicle leaves', 'a helper vehicle stays'])
def test_with_a_vehicle_below_the_threshold(run, tmp_path, clip, stays, leaves):  # noqa: F811
    before = run(clip, 'before', smoke_map_part_threshold=0)
    result = run(clip)
    assert Counter(kind for _track, kind in smoking(before)) == {stays: 10, leaves: 5}, 'the premise'
    assert Counter(kind for _track, kind in smoking(result)) == {stays: 10}
    assert [without_smoke(row) for row in result['vehicles']] == [without_smoke(row) for row in before['vehicles']]
    assert result['smoke_persistence'] == before['smoke_persistence']
    assert files(tmp_path / 'out') == written(result)


FAINT_CAR, CLEAN_TRUCK = (*CAR_ROW[:4], 0.3, CAR), (*BUS_ROW[:5], TRUCK)


def at_the_smoke(frames, *rows, strength=0.9):
    return [([*rows, CLEAN_TRUCK], [(*CAR_SMOKE, strength)])] * frames


IN_TWO_TRACKS = {
    'neither passes alone, helper boxes between them':
        at_the_smoke(3, CAR_ROW, strength=0.95) + at_the_smoke(3, FAINT_CAR, strength=0.95)
        + at_the_smoke(3, CAR_ROW) + at_the_smoke(9, CAR_ROW, PASSING),
    'joined by the list':
        at_the_smoke(6, CAR_ROW, strength=0.95) + [([CLEAN_TRUCK], [])] * 2
        + at_the_smoke(6, CAR_ROW) + at_the_smoke(8, PASSING),
}


@pytest.mark.parametrize('clip', IN_TWO_TRACKS.values(), ids=IN_TWO_TRACKS)
def test_the_tracks_of_one_vehicle_count_together(run, monkeypatch, clip):  # noqa: F811
    """The car was lost for a while.  Neither of its tracks is at the smoke as often as the bus, but the car is."""
    before = run(clip, 'before', smoke_map_part_threshold=0)
    assert set(smoking(before)) == {(0, 'car'), (3, 'bus')}, 'the premise: 1 is the truck, 2 the car again'
    asked, smoking_of = [], Plumes.smoking
    monkeypatch.setattr(Plumes, 'smoking', lambda self, vehicles, vehicle_of: (
        asked.append(vehicles) or smoking_of(self, vehicles, vehicle_of)))
    assert set(smoking(run(clip))) == {(0, 'car')}
    strongest = max(entry['strength'] for entry in before['smoke_persistence']['confirmed'] if entry['track_id'] != 3)
    assert strongest > 0.92 and asked == [{0: pytest.approx(strongest, abs=1e-3), 3: pytest.approx(0.9)}]


def test_a_vehicle_that_loses_its_smoke_stays_one_vehicle(run):  # noqa: F811
    """Two clean tracks are never joined, but these two were one vehicle while one of them had smoke."""
    # The passing vehicle is boxed twice.  Later there is a box that fits the second one only: two clean tracks.
    second, later = (60, 90, 150, 180, 0.6, TRUCK), (80, 90, 170, 180, 0.6, TRUCK)
    clip = [(rows + [second] if PASSING in rows else rows, smoke) for rows, smoke in passing()]
    clip += [([CAR_ROW], [])] * 3 + [([CAR_ROW, later], [])] * 4
    before = run(clip, 'before', smoke_map_part_threshold=0)
    result = run(clip)
    assert {kind for _track, kind in smoking(before)} == {'car', 'bus'}, 'the premise'
    assert {kind for _track, kind in smoking(result)} == {'car'}
    assert [entry['track_index'] for entry in before['identified_vehicles']] == [0, 1, 3] == [
        entry['track_index'] for entry in result['identified_vehicles']]
    assert [row['track_index'] for row in before['vehicles']] == [row['track_index'] for row in result['vehicles']]


def test_two_smoking_vehicles_stay_two(run):  # noqa: F811
    clip = [([CAR_ROW, BUS_ROW], [(*CAR_SMOKE, 0.9), (*BUS_SMOKE, 0.85)])] * 8
    assert Counter(smoking(run(clip))) == {(0, 'car'): 8, (1, 'bus'): 8}
    joined = [([CAR_ROW, BUS_ROW], [(*CAR_SMOKE, 0.9), (*BUS_SMOKE, 0.85), (96, 128, 176, 144, 0.15),
                                    (160, 128, 224, 192, 0.15)])] * 8
    assert Counter(smoking(run(joined, 'joined'))) == {(0, 'car'): 8}, 'one cloud on the map: the stronger one'


def test_it_is_decided_with_the_strengths_of_the_result(run, monkeypatch):  # noqa: F811
    asked, smoking_of = [], Plumes.smoking
    monkeypatch.setattr(Plumes, 'smoking', lambda self, vehicles, vehicle_of: (
        asked.append(vehicles) or smoking_of(self, vehicles, vehicle_of)))
    faint, strong = [0.8, 0.85] * 3, [0.95] * 5
    clip = [frame for p in faint + strong for frame in at_the_smoke(1, CAR_ROW, strength=p)]
    result = run(clip + at_the_smoke(5, CAR_ROW, PASSING, strength=0.99), smoke_map_strength_frames=6)
    assert asked == [{0: pytest.approx(mean_strength(strong + [0.85], 6)), 2: pytest.approx(0.99)}]
    assert {entry['track_id']: entry['strength'] for entry in result['smoke_persistence']['confirmed']} == {
        track: pytest.approx(strength, abs=1e-3) for track, strength in asked[0].items()}
    asked.clear()
    run([([CAR_ROW, BUS_ROW], [(*CAR_SMOKE, 0.9)])] * 8, 'one')
    assert not asked, 'one smoking vehicle: nothing to decide'


@pytest.mark.parametrize('broken', ['add', 'smoking'])
def test_an_error_leaves_the_list_as_it_is(run, monkeypatch, tmp_path, broken):  # noqa: F811
    before = run(passing(), 'before', smoke_map_part_threshold=0)

    def fail(*_args, **_kwargs):
        raise RuntimeError('broken')

    monkeypatch.setattr(Plumes, broken, fail)
    result = run(passing())
    assert smoking(result) == smoking(before) and result['total_smoke'] == before['total_smoke'] == 15
    assert files(tmp_path / 'out') == written(result)


def test_a_photo_keeps_every_vehicle_with_smoke(photo_networks, tmp_path):  # noqa: F811
    result = run_photo(tmp_path, ([CAR_ROW, BUS_ROW], [CAR_SMOKE, BUS_SMOKE]))
    assert smoking(result) == [(0, 'car'), (1, 'bus')]


def test_the_other_smoke_sources_do_not_ask(run, monkeypatch):  # noqa: F811
    monkeypatch.setattr(P, 'Plumes', None)
    assert run(passing(), smoke_source='cver')['smoke_source']['status'] == 'dbnet_confirmed'


def test_smoke_that_was_taken_away_still_makes_two_tracks_one_vehicle():
    first, second = seen(0, range(9), smoke=False), seen(1, range(9), x=410, smoke=False)
    ask = dict(single_frame=False, frame_step=5, frame_width=1000)
    assert P.joined_tracks(first + second, {}, **ask) == {}
    assert P.joined_tracks(first + second, {}, **ask, smoked={0, 1}) == {1: 0}

"""
On the smoke map a vehicle followed as several tracks is listed once (``listing.joined_tracks``).

The boxes in the tables are 100x100 unless they say otherwise.  Shifted by ``d`` pixels, two of
them overlap by ``(100 - d) / (100 + d)`` (IoU).  Then whole runs with scripted networks: the
list, and what must not change with it.
"""
import pytest

from mlcore import pipeline as P
from mlcore.listing import joined_tracks

from .test_plate_pipeline import plates  # noqa: F401  (fixture: scripted plate reader)
from .test_smoke_before_helper_boxes import CAR, TRUCK
from .test_smoke_map_gate import (  # noqa: F401  (fixtures)
    files,
    networks,
    photo_networks,
    run_photo,
    smoking,
    written,
)
from .test_smoke_map_rule import no_environment_override, run  # noqa: F401  (fixtures)

WIDTH = 1000


def seen(track, steps, x=400, y=100, w=100, h=100, smoke=True, kind='truck'):
    """The rows of one track on these sampled frames; every fifth frame of the video is one."""
    return [{'track_index': track, 'frame_number': 5 * step, 'vehicle_type': kind,
             'bounding_box': {'x': x, 'y': y, 'w': w, 'h': h}, 'smoke': {'intensity': 0.4} if smoke else None}
            for step in steps]


def joined(*groups, read=None, single_frame=False, present=None):
    read = {track: {'status': 'read', 'text': text} for track, text in (read or {}).items()}
    return joined_tracks([row for group in groups for row in group], read,
                         single_frame=single_frame, frame_step=5, frame_width=WIDTH, present=present)


# --------------------------------------------------------------------------- #
# two tracks on frames they share
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('second, one', [
    ({'x': 442}, True), ({'x': 444}, False),                              # IoU 0.41 and 0.39
    ({'w': 40, 'h': 60}, True), ({'w': 40, 'h': 45}, False),              # all of it inside: 0.24 and 0.18
    ({'x': 390, 'w': 40, 'h': 90}, False),                                # 0.25, but only 75 % of it inside
    ({'x': 432, 'smoke': False}, True), ({'x': 435, 'smoke': False}, False),      # one is clean: 0.52 and 0.48
    ({'w': 48, 'smoke': False}, False),                                   # ... and then a part is not enough
    ({'x': 442, 'kind': 'motorcycle'}, False), ({'x': 442, 'kind': 'vehicle'}, True), ({'x': 442, 'kind': 'car'}, True),
    ({'x': 402, 'kind': 'motorcycle'}, True),                             # the same box, whatever it is called
], ids=str)
def test_two_boxes_on_the_same_frames(second, one):
    assert joined(seen(0, range(9)), seen(1, range(3, 9), **second)) == ({1: 0} if one else {})


def test_one_frame_together_is_enough_and_one_apart_is_too_much():
    first = seen(0, range(9))
    assert joined(first, seen(1, [8], x=410) + seen(1, range(9, 12), x=430)) == {1: 0}
    assert joined(first, seen(1, range(3, 8), x=410) + seen(1, [8], x=490)) == {}, 'two vehicles that passed each other'
    assert joined(first, seen(1, range(3, 8), x=410) + seen(1, [8], x=460)) == {1: 0}, 'loose, but not apart'


def test_two_clean_tracks_are_not_compared():
    assert joined(seen(0, range(9), smoke=False), seen(1, range(9), smoke=False)) == {}


# --------------------------------------------------------------------------- #
# one after the other
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('second, one', [
    ({'x': 452}, True), ({'x': 456}, False),                              # IoU 0.32 and 0.28
    ({'w': 40, 'h': 65}, True), ({'w': 40, 'h': 60}, False),              # inside: 0.26 and 0.24
    ({'x': 432, 'smoke': False}, True), ({'x': 435, 'smoke': False}, False),
    ({'kind': 'motorcycle'}, False),
], ids=str)
def test_the_last_box_of_one_and_the_first_of_the_next(second, one):
    assert joined(seen(0, range(4)), seen(1, range(5, 9), **second)) == ({1: 0} if one else {})
    assert joined(seen(0, range(5, 9)), seen(1, range(4), **second)) == ({1: 0} if one else {}), 'in either order'


@pytest.mark.parametrize('gap, one', [(1, True), (5, True), (6, False)])
def test_the_gap_between_them(gap, one):
    assert joined(seen(0, range(4)), seen(1, range(3 + gap, 12))) == ({1: 0} if one else {})


@pytest.mark.parametrize('edge', ['left', 'right'])
@pytest.mark.parametrize('w, one', [(65, True), (55, False)])
def test_at_the_same_edge_of_the_picture_the_next_vehicle_may_follow(edge, w, one):
    x = {'left': (0, 0), 'right': (WIDTH - 100, WIDTH - w)}[edge]
    assert joined(seen(0, range(4), x=x[0]), seen(1, range(4, 9), x=x[1], w=w)) == ({1: 0} if one else {})


# --------------------------------------------------------------------------- #
# groups
# --------------------------------------------------------------------------- #
def test_a_chain_is_one_vehicle_unless_two_of_it_do_not_belong_together():
    chain = seen(0, range(4)), seen(1, range(4, 8), x=420), seen(2, range(8, 12), x=440)
    assert joined(*chain) == {1: 0, 2: 0} == joined(*chain[::-1])
    # Now 0 and 2 share a frame on which nothing says that they are one vehicle.
    assert joined(seen(0, range(4)), seen(1, range(2, 8), x=415), seen(2, [3], x=470) + seen(2, [6, 7], x=432)) == {1: 0}


def test_nobody_is_listed_under_a_track_that_is_not_there_any_more():
    chain = seen(0, range(3)), seen(1, range(3, 6)), seen(2, range(6, 9)), seen(3, range(9, 12))
    assert joined(*chain) == {1: 0, 2: 0, 3: 0}
    assert joined(*chain, present={1, 3}) == {3: 1}, 'what is gone still shows that the others are one vehicle'
    assert joined(*chain, present={2}) == joined(*chain, present=()) == {}


def test_a_clean_track_does_not_come_between_two_smoking_ones():
    """It fits the first one better than the second does, but only one of the two can be the same vehicle."""
    first, second = seen(0, range(4)), seen(1, range(4, 9), x=440)
    clean = seen(2, range(4, 9), x=405, smoke=False)
    assert joined(first, clean) == {2: 0} and joined(second, clean) == {}
    assert joined(first, second, clean) == {1: 0}


def test_two_plates_are_two_vehicles():
    twins = seen(0, range(9)), seen(1, range(9), x=402)
    assert joined(*twins, read={0: 'LEA1234', 1: 'LEB5678'}) == {}
    assert joined(*twins, read={0: 'LEA1234', 1: 'LEA1234'}) == joined(*twins, read={1: 'LEB5678'}) == {1: 0}


@pytest.mark.parametrize('second, one', [
    ({'x': 432}, True), ({'x': 435}, False), ({'x': 432, 'smoke': False}, True),
    ({'w': 48}, False),                                                   # it can be the car behind
], ids=str)
def test_in_a_photo_one_look_decides(second, one):
    assert joined(seen(0, [0]), seen(1, [0], **second), single_frame=True) == ({1: 0} if one else {})


def test_rows_without_a_box_or_a_track_are_left_out():
    broken = [{'track_index': None, 'frame_number': 0, 'bounding_box': {'x': 1, 'y': 1, 'w': 9, 'h': 9}, 'smoke': {}},
              {'track_index': 3, 'frame_number': 0, 'bounding_box': None, 'smoke': {}}]
    assert joined(seen(0, range(5)), seen(1, range(5)), broken) == {1: 0}


# --------------------------------------------------------------------------- #
# whole runs (320x240)
# --------------------------------------------------------------------------- #
CAB, LOAD = (20, 40, 130, 120, 0.9, CAR), (20, 40, 200, 120, 0.6, TRUCK)         # IoU 0.61: one truck, boxed twice
AT_CAB, AT_LOAD = (16, 96, 48, 128), (176, 96, 208, 128)                         # smoke that each of them owns


def twice(strengths=((0.8, 0.9),) * 8):
    return [([CAB, LOAD], [(*AT_CAB, a), (*AT_LOAD, b)]) for a, b in strengths]


def test_a_vehicle_with_two_smoking_tracks_is_listed_once_and_nothing_else_changes(run, monkeypatch, tmp_path):  # noqa: F811
    result = run(twice())
    monkeypatch.setattr(P, 'joined_tracks', lambda *a, **k: {})
    apart = run(twice(), 'apart')
    assert (len(apart['identified_vehicles']), len(result['identified_vehicles'])) == (2, 1), 'the premise'

    assert set(smoking(apart)) == {(0, 'car'), (1, 'truck')} and {track for track, _type in smoking(result)} == {0}
    for name in ('total_vehicles', 'total_smoke', 'overall_severity', 'severity_counts', 'mean_intensity',
                 'smoke_persistence', 'avg_confidence'):
        assert result[name] == apart[name], name
    for ours, theirs in zip(result['vehicles'], apart['vehicles'], strict=True):
        assert {**ours, 'track_index': 0} == {**theirs, 'track_index': 0}, 'the rows stay what they are'
    assert files(tmp_path / 'out') == written(result)


@pytest.mark.parametrize('frames', [
    [(0.9, 0), (0.9, 0), (0, 0.9), (0, 0.9), (0.9, 0), (0, 0.9), (0, 0), (0, 0)],       # three hits each
    [(0.8, 0.84)] * 8,                                                                  # both a little too weak
], ids=['hits', 'strength'])
def test_two_tracks_that_do_not_smoke_alone_do_not_smoke_together(run, frames):  # noqa: F811
    """First each track is judged, then the list is made."""
    result = run([([CAB, LOAD], [(*at, p) for at, p in zip((AT_CAB, AT_LOAD), pair) if p]) for pair in frames],
                 smoke_map_min_strength=0.85)
    assert result['total_smoke'] == 0 == result['smoke_persistence']['confirmed_vehicles']
    assert result['smoke_persistence']['discarded_regions'] > 0, 'the premise'
    assert len(result['identified_vehicles']) == 2, 'clean tracks are not joined'


def test_its_picture_is_the_one_of_its_strongest_frame(run):  # noqa: F811
    strengths = [(0.8, 0.8)] * 8
    strengths[5] = (0.8, 0.99)
    result = run(twice(strengths))
    (entry,) = result['identified_vehicles']
    best = result['vehicles'][entry['representative']]
    assert best['frame_number'] == 5 and best['vehicle_type'] == 'truck' and entry['crop_path'] == best['crop_path']
    assert best['smoke']['intensity'] == max(row['smoke']['intensity'] for row in result['vehicles'])


def test_its_plate_is_the_best_of_all_its_tracks(run, plates):  # noqa: F811
    result = run(twice(), plate_enabled=True)
    (entry,) = result['identified_vehicles']
    assert entry['plate']['status'] == 'read'


def test_a_clean_track_of_a_smoking_vehicle_is_no_vehicle_of_its_own(run):  # noqa: F811
    frames = [([CAB, LOAD], [(*AT_LOAD, 0.9)])] * 8
    result = run(frames)
    assert len(result['identified_vehicles']) == 1 and result['total_vehicles'] == 16 and result['total_smoke'] == 8


def test_in_a_photo(photo_networks, tmp_path):  # noqa: F811
    result = run_photo(tmp_path, ([CAB, LOAD], [AT_CAB, AT_LOAD]))
    assert result['total_smoke'] == 2 and len(result['identified_vehicles']) == 1


def test_the_other_smoke_sources_list_as_before(run, monkeypatch):  # noqa: F811
    monkeypatch.setattr(P, 'joined_tracks', None)
    monkeypatch.setattr(P, 'draw_findings', None)
    result = run(twice(), smoke_source='cver')
    assert result['smoke_source']['status'] == 'dbnet_confirmed' and len(result['identified_vehicles']) == 2


def test_a_failure_leaves_the_vehicles_unmerged(run, monkeypatch):  # noqa: F811
    def fail(*_args, **_kwargs):
        raise RuntimeError('broken')

    monkeypatch.setattr(P, 'joined_tracks', fail)
    result = run(twice())
    assert len(result['identified_vehicles']) == 2 and result['total_smoke'] == 16 and result['preview_path']

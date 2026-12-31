"""
What helper boxes add to a result, and what they never do to it (``mlcore.smoke_helpers``).

``test_smoke_helper_boxes.py`` covers the switch, the detector, the smoke step and the
plain cases.  Here:

* which boxes are one vehicle: it is listed once, and two vehicles in view together stay two;
* the persistence rule counts every box of that vehicle;
* the files, pictures and plate crops of what is reported, and none of what is not;
* an error in the helper step costs the helper boxes, never the analysis.

Frames, detections and smoke are scripted; no model runs here.
"""
import random
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from mlcore import pipeline as P
from mlcore import smoke_helpers
from mlcore.config import MLConfig
from mlcore.detector import VehicleDetector
from mlcore.smoke_cver import CVerSource

from .test_cver_rules import ScriptedSegmenter
from .test_plate_pipeline import plate_result, plates  # noqa: F401  (fixture)
from .test_smoke_before_helper_boxes import ScriptedNetworks, scripted_clip
from .test_smoke_helper_boxes import HelperAnalyzer, car, comparable, dbnet_gate, files, helper, run, run_real
from .test_smoke_persistence import detection


def bystander():
    """A clean car on the far side, in view all the time."""
    return detection(230, y=10, w=60, h=50)


def truck(smoking=True, **kw):
    return detection(40, y=100, w=120, h=90, smoking=smoking, vehicle_type='truck', **kw)


def truck_helper(smoking=True):
    """The same truck, detected below the threshold."""
    return helper(40, y=100, w=120, h=90, smoking=smoking)


def smoking_ids(result):
    return sorted({v['track_index'] for v in result['vehicles'] if v['smoke']})


def listed(result):
    return {e['track_index']: e['vehicle_type'] for e in result['identified_vehicles']}


def verdict(result):
    rule = result['smoke_persistence']
    return [(t['track_id'], t['hits'], t['observations']) for t in rule['confirmed']]


def referenced(result):
    """Every crop and mask file the rows name."""
    rows = result['vehicles']
    return ({v['crop_path'] for v in rows} | {v['smoke']['mask_path'] for v in rows if v['smoke']}) - {None}


def crops_and_masks(folder):
    return {name for name in files(folder) if name.startswith(('crops/', 'masks/'))}


def drawings(monkeypatch):
    """``(frame number, [box of every smoking vehicle drawn])`` per annotated frame, in any order."""
    drawn, real = [], P.draw

    def spy(frame, vehicles, **kwargs):
        drawn.append((kwargs['frame_number'], [tuple(v['bbox'].values()) for v in vehicles if v['smoke']]))
        return real(frame, vehicles, **kwargs)

    monkeypatch.setattr(P, 'draw', spy)
    return drawn


def on_the_preview(result, drawn):
    """The box of every smoking vehicle on the first picture."""
    return dict(drawn)[int(Path(result['annotated_frames'][0]).stem.split('_')[1])]


# --------------------------------------------------------------------------- #
# one vehicle or two
# --------------------------------------------------------------------------- #
def drove_on(helper_hits):
    """A car with three stray responses drives on, clean; a low-confidence box stays on its old place."""
    return [([detection(20 if i < 3 else 50, y=100, w=80, h=80, smoking=i < 3, severity='high')],
             [helper(20, y=100, w=80, h=80, smoking=True)] if 3 <= i < 3 + helper_hits else []) for i in range(30)]


def test_a_car_does_not_get_the_smoke_of_a_box_on_its_old_place(monkeypatch, tmp_path, plates):  # noqa: F811
    off = run(monkeypatch, tmp_path, drove_on(1), 'off', on=False, plate_enabled=True)
    on = run(monkeypatch, tmp_path, drove_on(1), 'on', plate_enabled=True)
    assert off['total_smoke'] == 0
    assert comparable(on) == comparable(off)
    assert plates.calls == [], 'nor is its plate read'


def test_that_box_is_reported_on_its_own_responses(monkeypatch, tmp_path):
    result = run(monkeypatch, tmp_path, drove_on(5))
    assert listed(result) == {0: 'car', 1: 'vehicle'}
    assert smoking_ids(result) == [1] and result['total_smoke'] == 5
    assert verdict(result) == [(1, 5, 5)]


def test_real_wiring_a_car_that_drove_on(monkeypatch, tmp_path):
    """The same with the real detector split, region step and trackers."""
    frames = []
    for i in range(30):
        x = 16 if i < 3 else 56
        rows, smoke = [(x, 100, x + 80, 180, 0.9, 2)], [(32, 160, 64, 192)] if i < 3 else []
        if i == 3:
            rows, smoke = [*rows, (16, 100, 96, 180, 0.2, 7)], [(16, 64, 48, 160)]
        frames.append((rows, smoke))
    off = run_real(monkeypatch, tmp_path, frames, 'off', on=False)
    on = run_real(monkeypatch, tmp_path, frames)
    assert off['total_smoke'] == 0
    assert on['smoke_persistence']['helper_boxes']['boxes_considered'] == 1
    assert comparable(on) == comparable(off)


def in_two_pieces(smoke_on):
    """A truck whose normal boxes break off for four frames; low-confidence boxes fill the gap."""
    return [([bystander(), truck(i in smoke_on)], []) if not 3 <= i < 7 else
            ([bystander()], [truck_helper(i in smoke_on)]) for i in range(10)]


def test_a_vehicle_in_two_pieces_is_listed_once(monkeypatch, tmp_path):
    off = run(monkeypatch, tmp_path, in_two_pieces(range(10)), 'off', on=False)
    on = run(monkeypatch, tmp_path, in_two_pieces(range(10)), 'on')
    assert listed(off) == {0: 'car', 1: 'truck', 2: 'truck'} and off['total_smoke'] == 0
    assert listed(on) == {0: 'car', 1: 'truck'} and smoking_ids(on) == [1]
    assert on['total_smoke'] == 10 and verdict(on) == [(1, 10, 10)]
    rule = on['smoke_persistence']
    assert (rule['tracked_vehicles'], rule['confirmed_vehicles']) == (2, 1)
    assert rule['helper_boxes']['confirmed_vehicles'] == 1


def test_its_type_is_the_most_frequent_one_of_all_pieces(monkeypatch, tmp_path):
    """Three rows say truck, five say bus."""
    bus = [{**truck(smoking), 'vehicle_type': 'bus'} for smoking in (True, True, True, False, False)]
    script = in_two_pieces(range(7))[:7] + [([bystander(), box], []) for box in bus]
    result = run(monkeypatch, tmp_path, script)
    assert listed(result) == {0: 'car', 1: 'bus'}
    assert {v['vehicle_type'] for v in result['vehicles'] if v['confidence'] < 0.35} == {'bus'}


def test_its_plate_is_read_from_the_crops_of_all_pieces(monkeypatch, tmp_path, plates):  # noqa: F811
    """One response in each piece and two in the gap: four crops, for one reading."""
    script = in_two_pieces((2, 3, 4, 7))
    result = run(monkeypatch, tmp_path, script, plate_enabled=True, plate_crops_per_track=4)
    assert [len(crops) for crops in plates.calls] == [4]
    assert {e['track_index']: e['plate']['status'] for e in result['identified_vehicles']} == {0: 'skipped', 1: 'read'}


def test_helper_boxes_on_both_sides_of_a_gap_are_one_vehicle(monkeypatch, tmp_path):
    """The second tracker loses the truck while another box is in view; the first one, which waits, does not."""
    drawn, far = drawings(monkeypatch), helper(260, y=5, w=40, h=40)
    script = [([truck()], [])] * 2 + [([], [truck_helper()])] * 2 + [([], [far])] * 4
    script += [([], [truck_helper()])] * 2 + [([truck(smoking=False)], [])] * 2
    result = run(monkeypatch, tmp_path, script)
    assert listed(result) == {0: 'truck'} and result['smoke_persistence']['confirmed_vehicles'] == 1
    assert verdict(result) == [(0, 6, 8)]
    assert len([v for v in result['vehicles'] if v['confidence'] < 0.35]) == 4
    assert {frame for frame, smoking in drawn if smoking} == {0, 1, 2, 3, 8, 9}, 'all of it is in the pictures'


def test_a_car_that_comes_back_after_a_gap_is_still_that_car(monkeypatch, tmp_path):
    """For the second tracker it is a new track, half of it helper boxes: 4 of the car's 14 normal rows."""
    spot = {'x': 100, 'y': 60, 'w': 90, 'h': 80}
    script = [([detection(**spot)], [])] * 10 + [([], [helper(260, y=5, w=40, h=40)])] * 4
    script += [([detection(**spot, smoking=True)], [])] * 4 + [([], [helper(**spot, smoking=True)])] * 4
    result = run(monkeypatch, tmp_path, script)
    assert listed(result) == {0: 'car'} and verdict(result) == [(0, 8, 18)]


def two_trucks():
    """Truck A, then a low-confidence box on truck B, then both in view: the second tracker's track has all three."""
    a, b = (lambda: detection(50, y=60, w=120, h=90)), (lambda: detection(80, y=60, w=120, h=90, smoking=True))
    return [([detection(40, y=60, w=120, h=90)], [])] * 2 + [([], [helper(75, y=60, w=120, h=90, smoking=True)])] + [
        ([a(), b()], [])] * 2 + [([b()], [])]


def test_two_vehicles_in_view_together_are_never_one(monkeypatch, tmp_path):
    result = run(monkeypatch, tmp_path, two_trucks())
    assert len(result['identified_vehicles']) == 2
    assert smoking_ids(result) == [1] and verdict(result) == [(1, 4, 4)]
    assert max(Counter((v['frame_number'], v['track_index']) for v in result['vehicles']).values()) == 1


def test_a_box_beside_a_reported_vehicle_is_not_listed_as_another(monkeypatch, tmp_path):
    """The car moves on and smokes there; a box keeps firing on its old place, where it may be a part of it."""
    old_place, new_place = {'x': 20, 'y': 100, 'w': 80, 'h': 80}, {'x': 60, 'y': 100, 'w': 80, 'h': 80}
    remains = helper(**old_place, smoking=True)
    script = [([detection(**old_place, smoking=True)], [])] * 3 + [([detection(**new_place)], [remains])] * 2
    script += [([], [helper(**new_place, smoking=True), remains])] * 2 + [([detection(**new_place)], [remains])]
    result = run(monkeypatch, tmp_path, script)
    assert listed(result) == {0: 'car'} and verdict(result) == [(0, 5, 8)]


def test_a_box_between_two_trucks_adds_nothing_when_one_of_them_is_reported(monkeypatch, tmp_path):
    """The box of frame 5 is as likely B's as A's, and B is reported without it."""
    size = {'y': 60, 'w': 120, 'h': 90}
    script = [([detection(40, **size)], [])] * 5 + [([], [helper(75, smoking=True, **size)])]
    for i in range(6, 10):
        a, b = detection(50, smoking=True, **size), detection(80, smoking=True, **size)
        script.append(([a, b], []) if i < 8 else ([b], [helper(50, smoking=True, **size)]))
    off = run(monkeypatch, tmp_path, script, 'off', on=False)
    on = run(monkeypatch, tmp_path, script, 'on')
    assert verdict(off) == [(1, 4, 4)]
    assert comparable(on) == comparable(off)


def test_a_bus_that_stops_where_a_helper_box_smoked_is_another_vehicle(monkeypatch, tmp_path):
    """Two shared rows are not enough: they are less than half of the bus's and less than half of the track's."""
    bus = [([detection(105, y=60, w=90, h=80, vehicle_type='bus')], [])]
    script = [([], [helper(100, smoking=True)])] * 5 + bus * 2 + [([], [helper(260, y=5, w=40, h=40)])] * 3 + bus * 8
    result = run(monkeypatch, tmp_path, script)
    assert listed(result) == {0: 'bus', 1: 'vehicle'}
    assert smoking_ids(result) == [1] and verdict(result) == [(1, 5, 5)]


# --------------------------------------------------------------------------- #
# the persistence rule, on every box of the vehicle
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('hits, reported', [(5, False), (6, True)], ids=['25 %', '30 %'])
def test_a_helper_box_must_smoke_on_30_percent_of_its_frames(monkeypatch, tmp_path, hits, reported):
    script = [([bystander()], [helper(40, smoking=i < hits)]) for i in range(20)]
    result = run(monkeypatch, tmp_path, script)
    assert verdict(result) == ([(1, hits, 20)] if reported else [])


@pytest.mark.parametrize('in_the_gap, reported', [([bystander()], False), ([], True)],
                         ids=['another vehicle in view', 'an empty road'])
def test_a_gap_breaks_the_run(monkeypatch, tmp_path, in_the_gap, reported):
    """As for normal boxes: not seen while something else was.  An empty frame says nothing."""
    script = [([bystander()], [helper(40, smoking=True)]) for _ in range(4)]
    script.insert(2, (in_the_gap, []))
    result = run(monkeypatch, tmp_path, script)
    assert [t['longest_run'] for t in result['smoke_persistence']['confirmed']] == ([4] if reported else [])


def test_the_30_percent_are_of_all_frames_the_vehicle_is_in(monkeypatch, tmp_path):
    """Clean for 20 frames, hidden for 4 while only a far box is in view, back with 4 responses: 4 of 24."""
    frames = [([(100, 100, 180, 180, 0.9, 2)], [])] * 20 + [([(260, 10, 300, 40, 0.2, 7)], [])] * 4
    frames += [([(100, 100, 180, 180, conf, 2)], [(112, 160, 144, 192)]) for conf in (0.9, 0.9, 0.25, 0.25)]
    off = run_real(monkeypatch, tmp_path, frames, 'off', on=False)
    on = run_real(monkeypatch, tmp_path, frames)
    assert off['total_smoke'] == 0
    assert comparable(on) == comparable(off)


# --------------------------------------------------------------------------- #
# whatever the boxes do
# --------------------------------------------------------------------------- #
def crowded_script(rng):
    """Four lanes with one vehicle each: it moves, its box flickers around the threshold, it smokes in spells."""
    lanes = []
    for lane in range(4):
        lanes.append({'y': 5 + 58 * lane, 'x': rng.randrange(0, 200), 'speed': rng.choice([0, 0, 4, 9, 30]),
                      'sure': rng.choice([0, 0.3, 0.6, 1]), 'smoke': rng.choice([0, 0.1, 0.4, 0.9]),
                      'seen': rng.choice([0.6, 0.9, 1])})
    script = []
    for i in range(rng.randrange(10, 26)):
        vehicles, helpers = [], []
        for lane in lanes:
            if rng.random() > lane['seen']:
                continue
            box = {'x': (lane['x'] + i * lane['speed']) % 240, 'y': lane['y'], 'w': 70, 'h': 50}
            smoking = rng.random() < lane['smoke']
            if rng.random() < lane['sure']:
                vehicles.append(detection(**box, smoking=smoking, severity=rng.choice(['low', 'high'])))
            else:
                helpers.append(helper(**box, smoking=smoking))
        script.append((vehicles, helpers))
    return script


@pytest.mark.parametrize('seed', range(25))
def test_every_result_agrees_with_itself(monkeypatch, tmp_path, seed):
    script = crowded_script(random.Random(seed))
    drawn = drawings(monkeypatch)
    off = run(monkeypatch, tmp_path, script, 'off', on=False)
    drawn.clear()
    on = run(monkeypatch, tmp_path, script, 'on')
    rows, rule = on['vehicles'], on['smoke_persistence']

    # normal boxes: all there, unchanged but for the smoke of a vehicle that helper boxes confirmed
    normal = [{**v, 'track_index': 0} for v in rows if v['confidence'] >= 0.35]
    before = [{**v, 'track_index': 0} for v in off['vehicles']]
    assert [{**v, 'smoke': None} for v in normal] == [{**v, 'smoke': None} for v in before]
    assert all(now['smoke'] == then['smoke'] for now, then in zip(normal, before) if then['smoke'])

    # a vehicle is in one place at a time, and every vehicle is listed once
    assert not rows or max(Counter((v['frame_number'], v['track_index']) for v in rows).values()) == 1
    assert set(listed(on)) == {v['track_index'] for v in rows} and len(listed(on)) == len(on['identified_vehicles'])

    # the totals are those of the rows
    severities = Counter(v['smoke']['severity'] for v in rows if v['smoke'])
    assert on['total_vehicles'] == len(rows) and on['total_smoke'] == sum(severities.values())
    assert {name: n for name, n in on['severity_counts'].items() if n} == dict(severities)
    assert on['avg_confidence'] == pytest.approx(np.mean([v['confidence'] for v in rows]) if rows else 0, abs=1e-6)
    assert rule['tracked_vehicles'] == len(listed(on))
    added = [v for v in rows if v['confidence'] < 0.35]
    assert rule['helper_boxes'] == {
        'min_confidence': 0.15, 'boxes_considered': sum(len(helpers) for _vehicles, helpers in script),
        'confirmed_vehicles': len({v['track_index'] for v in added}), 'boxes_reported': len(added), 'failure': None}

    # each confirmed vehicle fulfils the rule with the rows it is reported with
    assert rule['confirmed_vehicles'] == len(rule['confirmed']) == len({t['track_id'] for t in rule['confirmed']})
    for track in rule['confirmed']:
        mine = [v for v in rows if v['track_index'] == track['track_id']]
        hits = sum(v['smoke'] is not None for v in mine)
        assert (track['observations'], track['hits']) == (len(mine), hits)
        assert hits >= P.MIN_SMOKE_TRACK_HITS and hits >= P.MIN_SMOKE_TRACK_FRACTION * len(mine)
        assert track['longest_run'] >= P.MIN_SMOKE_TRACK_RUN

    # files and pictures show what is reported and nothing else
    assert crops_and_masks(tmp_path / 'on') == referenced(on)
    boxes = {(v['frame_number'], tuple(v['bounding_box'].values())) for v in rows if v['smoke']}
    assert all((frame, box) in boxes for frame, smoking in drawn for box in smoking)
    assert (on['total_smoke'] == 0) or on_the_preview(on, drawn), 'the preview shows reported smoke'


# --------------------------------------------------------------------------- #
# files
# --------------------------------------------------------------------------- #
def test_stray_boxes_use_up_nobody_elses_files(monkeypatch, tmp_path):
    """The limit on files counts for each: normal vehicles together, and every vehicle found by helper boxes."""
    for limit in ('MAX_MASK_ARTIFACTS', 'MAX_SMOKE_CROP_ARTIFACTS', 'MAX_CLEAN_CROP_ARTIFACTS'):
        monkeypatch.setattr(P, limit, 3)
    script = [([car(i, smoking=True)], [helper((97 * i) % 250, y=5, w=30, h=30, smoking=True)] if i < 10 else
               [helper(200, y=60, smoking=True)]) for i in range(16)]
    off = run(monkeypatch, tmp_path, script, 'off', on=False)
    on = run(monkeypatch, tmp_path, script, 'on')
    assert [v for v in on['vehicles'] if v['confidence'] >= 0.35] == off['vehicles']
    helpers = [v for v in on['vehicles'] if v['confidence'] < 0.35]
    assert len(helpers) == 6
    assert [bool(v['crop_path']) for v in helpers] == [bool(v['smoke']['mask_path']) for v in helpers] == [
        True] * 3 + [False] * 3
    assert crops_and_masks(tmp_path / 'on') == referenced(on)


@pytest.mark.parametrize('reported', ['the box that wrote it', 'the box that shares it'])
def test_a_mask_shared_with_a_dropped_helper_box_stays(monkeypatch, tmp_path, reported):
    """Stride 2: the region of box A on frame 0 is carried to box B on frame 1, one PNG for both rows."""
    a, b, plume_a, plume_b = (40, 60, 140, 160, 0.25, 7), (90, 60, 190, 160, 0.25, 7), (48, 144, 80, 176), (
        144, 144, 176, 176)
    normal = (42, 60, 142, 160, 0.9, 2)                              # takes A's place in the joint track on frame 1
    stays, plume = (a, plume_a) if reported == 'the box that wrote it' else (b, plume_b)
    frames = [([a], [plume_a]), ([normal, b], [])] + [([stays], [plume])] * 8
    on = run_real(monkeypatch, tmp_path, frames, stride=2)
    rows = [v for v in on['vehicles'] if v['confidence'] < 0.35]
    first = rows[0]
    assert on['smoke_persistence']['confirmed_vehicles'] == 1
    assert (first['frame_number'], first['bounding_box']['x']) == ((0, 40) if stays is a else (1, 90))
    assert first['smoke']['mask_path'] == 'masks/hm00000_f000000.png'
    assert crops_and_masks(tmp_path / 'on') == referenced(on)


def test_a_mask_shared_by_a_kept_and_a_discarded_vehicle_stays(monkeypatch, tmp_path):
    """Stride 2: two overlapping cars carry one region; helper boxes then confirm only the second car."""
    first, second = (40, 100, 140, 200, 0.9, 2), (75, 100, 175, 200, 0.8, 7)
    frames = [([first, second], [(48, 192, 80, 224)])] * 2
    frames += [([(*second[:4], 0.25, 7)], [(128, 192, 160, 224)])] * 10
    on = run_real(monkeypatch, tmp_path, frames, stride=2)
    assert smoking_ids(on) == [1] and on['smoke_persistence']['discarded_regions'] == 2
    shared = [v for v in on['vehicles'] if v['frame_number'] == 1 and v['smoke']]
    assert [v['smoke']['mask_path'] for v in shared] == ['masks/m00000_f000000.png']
    assert crops_and_masks(tmp_path / 'on') == referenced(on)


@pytest.fixture
def any_path(monkeypatch):
    """Lets the scripted SmokeUNet serve the exhaust-ROI path too, which takes over after DB-Net."""
    strict = ScriptedSegmenter.segment_many
    monkeypatch.setattr(ScriptedSegmenter, 'segment_many',
                        lambda self, rois, *, fallback=True: strict(self, rois, fallback=False))


def test_a_video_that_turns_out_to_have_one_frame_leaves_no_helper_files(monkeypatch, tmp_path, any_path):
    """It is analysed again like a photo; the first attempt had written the helper's crop and mask."""
    clip = scripted_clip(monkeypatch, tmp_path, [
        ([(10, 20, 90, 80, 0.9, 2), (200, 100, 300, 180, 0.2, 7)], [(32, 64, 64, 96), (224, 176, 272, 208)])])
    like_a_photo = P._SmokeGate(P.SMOKE_STATUS_STILL, P.SMOKE_REASON_SINGLE_FRAME)
    real_write, written = P._write_vehicle_artifacts, []
    monkeypatch.setattr(P, '_planned_frames', lambda *a: None)       # the file does not say how many it has
    monkeypatch.setattr(P, '_smoke_gate', lambda cfg, kind, planned=None, failure=None: (
        like_a_photo if planned == 1 else dbnet_gate(True, 1, ScriptedNetworks.grid)))

    def write(record, *args, **kwargs):
        real_write(record, *args, **kwargs)
        written.append(record['crop_path'])

    monkeypatch.setattr(P, '_write_vehicle_artifacts', write)
    result = P.analyze_media(clip, tmp_path / 'on', MLConfig(device='cpu', enhance=False, plate_enabled=False))
    assert result['smoke_source']['status'] == 'still_image' and result['total_vehicles'] == 1
    assert 'crops/hv00000_f000000.jpg' in written
    assert crops_and_masks(tmp_path / 'on') == referenced(result) != set()


# --------------------------------------------------------------------------- #
# pictures
# --------------------------------------------------------------------------- #
def strays(i):
    """One stray response after the other, each somewhere else."""
    return [helper((97 * i) % 250, y=5, w=30, h=30, smoking=True)]


def blinking(i):
    """One box that fires every other frame: often, but never three times in a row."""
    return [helper(20, y=5, w=60, h=40, smoking=i % 2 == 0)]


@pytest.mark.parametrize('noise', [strays, blinking])
def test_the_pictures_show_the_reported_smoke(monkeypatch, tmp_path, noise):
    """The smoking vehicle comes last, after more unreported responses than there are annotated frames.

    Those frames look busier too: they have a second box.
    """
    drawn = drawings(monkeypatch)
    second, last = helper(120, y=5, w=60, h=40), helper(200, y=130, w=90, h=80, smoking=True)
    script = [([car(0)], [*noise(i), second] if i < 30 else [last]) for i in range(36)]
    result = run(monkeypatch, tmp_path, script)
    assert verdict(result) == [(1, 6, 6)] and result['preview_path'] == 'preview.jpg'
    shown = [frame for frame, smoking in drawn if smoking]
    assert shown and on_the_preview(result, drawn)
    assert all(smoking in ([], [(200, 130, 90, 80)]) for _frame, smoking in drawn)
    assert set(shown) <= set(range(30, 36))


def test_a_track_is_likely_from_the_rules_own_minimum_on():
    """The same number in two modules, because the pipeline imports the other one."""
    assert smoke_helpers.LIKELY_HITS == P.MIN_SMOKE_TRACK_HITS


@pytest.mark.parametrize('stride', [1, 2])
def test_the_pictures_are_of_the_frames_they_name(monkeypatch, tmp_path, stride):
    """The decoder may use the same memory for every frame."""
    drawn, real = [], P.draw
    monkeypatch.setattr(P, 'draw', lambda frame, vehicles, **k: drawn.append((
        ScriptedNetworks.index(frame), k['frame_number'], k['timestamp'],
        sorted((tuple(v['bbox'].values()), v['vehicle_type'], bool(v['smoke'])) for v in vehicles)))
        or real(frame, vehicles, **k))
    frames = [([(10, 20, 90, 80, 0.9, 2)] + ([(200, 80 + i, 300, 160 + i, 0.2, 7)] if i >= 14 else []),
               [(224, 176, 272, 208)] if i >= 14 else []) for i in range(24)]
    clip = scripted_clip(monkeypatch, tmp_path, frames)
    decoded, buffer = list(P.iter_frames(clip)), np.empty((240, 320, 3), np.uint8)

    def reusing_decoder(*_args, **_kwargs):
        for number, seconds, image in decoded:
            buffer[:] = image
            yield number, seconds, buffer

    monkeypatch.setattr(P, 'iter_frames', reusing_decoder)
    monkeypatch.setattr(P, '_smoke_gate', lambda *a, **k: dbnet_gate(True, stride, ScriptedNetworks.grid))
    result = P.analyze_media(clip, tmp_path / 'on', MLConfig(device='cpu', enhance=False, plate_enabled=False))
    rows = {}
    for v in result['vehicles']:
        rows.setdefault(v['frame_number'], []).append(
            (tuple(v['bounding_box'].values()), v['vehicle_type'], bool(v['smoke'])))
    assert smoking_ids(result) == [1] and len(drawn) == P.MAX_ANNOTATED_FRAMES
    for picture, number, seconds, vehicles in drawn:
        assert picture == number and seconds == pytest.approx(number * 0.2)
        assert vehicles == sorted(rows[number])


# --------------------------------------------------------------------------- #
# plates
# --------------------------------------------------------------------------- #
class EnhancingAnalyzer(HelperAnalyzer):
    """Hands back a working frame that differs from the raw one, as enhancement does."""

    def process(self, frame_bgr):
        vehicles, _frame = super().process(frame_bgr)
        return vehicles, np.zeros_like(frame_bgr)


def test_a_helpers_plate_is_read_from_its_own_raw_crops(monkeypatch, tmp_path, plates):  # noqa: F811
    """Its track in the second tracker has another number than its id in the result."""
    script = [([car(0)], strays(i) if i < 4 else [helper(200, y=130, w=90, h=80, smoking=True)]) for i in range(10)]
    monkeypatch.setattr('tests.test_smoke_helper_boxes.HelperAnalyzer', EnhancingAnalyzer)
    result = run(monkeypatch, tmp_path, script, plate_enabled=True)
    assert {e['track_index']: e['plate']['status'] for e in result['identified_vehicles']} == {0: 'skipped', 1: 'read'}
    (crops,), rng = plates.calls, np.random.default_rng(7)           # the frames run() makes
    raw = [rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)[130:210, 200:290] for _ in script][4:]
    assert crops and all(any(np.array_equal(crop, patch) for patch in raw) for crop in crops)


# --------------------------------------------------------------------------- #
# an error in the helper step
# --------------------------------------------------------------------------- #
BESIDE_EACH_OTHER = ([(10, 20, 90, 80, 0.9, 2), (200, 100, 300, 180, 0.2, 7)],
                     [(32, 64, 64, 96), (224, 176, 272, 208)])


def broken(real, first_bad):
    """*real*, but its call number *first_bad* and all later ones raise."""
    calls = []

    def call(*args, **kwargs):
        calls.append(1)
        if len(calls) > first_bad:
            raise MemoryError('no room for another frame')
        return real(*args, **kwargs)

    return call


@pytest.mark.parametrize('owner, name, first_bad', [
    (VehicleDetector, 'detect_with_helpers', 0), (VehicleDetector, 'detect_with_helpers', 3),
    (CVerSource, 'analyze_helpers', 0), (CVerSource, 'analyze_helpers', 3),
    (P.HelperVehicles, 'add', 0), (P.HelperVehicles, 'add', 5),
    (P.HelperVehicles, 'confirm', 0), (smoke_helpers, 'track_is_persistent', 0), (P.HelperVehicles, 'annotate', 0),
], ids=lambda value: getattr(value, '__name__', value))
def test_an_error_in_the_helper_step_costs_the_helper_boxes_only(monkeypatch, tmp_path, owner, name, first_bad):
    frames = [BESIDE_EACH_OTHER] * 8
    off = run_real(monkeypatch, tmp_path, frames, 'off', on=False)
    monkeypatch.setattr(owner, name, broken(getattr(owner, name), first_bad))
    on = run_real(monkeypatch, tmp_path, frames)
    assert off['total_smoke'] == 8, 'the car beside it'
    assert on['smoke_helper_boxes'] == {'used': True, 'failure': 'MemoryError'}
    assert on['smoke_source']['status'] == 'dbnet_confirmed'
    assert comparable(on) == comparable(off)
    assert files(tmp_path / 'on') == files(tmp_path / 'off')


def test_what_was_found_before_the_smoke_step_broke_is_still_judged(monkeypatch, tmp_path):
    monkeypatch.setattr(CVerSource, 'analyze_helpers', broken(CVerSource.analyze_helpers, 5))
    on = run_real(monkeypatch, tmp_path, [BESIDE_EACH_OTHER] * 8)
    assert on['smoke_helper_boxes'] == {'used': True, 'failure': 'MemoryError'}
    assert listed(on) == {0: 'car', 1: 'vehicle'} and verdict(on) == [(0, 8, 8), (1, 5, 5)]


@pytest.mark.parametrize('owner, name, stricter', [
    (VehicleDetector, 'detect_with_helpers', 2), (CVerSource, 'analyze_helpers', 3), (P.HelperVehicles, 'add', 3)],
    ids=['detector', 'smoke step', 'bookkeeping'])
def test_after_an_error_the_usual_confirmation_threshold_is_back(monkeypatch, tmp_path, owner, name, stricter):
    """The SmokeUNet says 0.6: enough without helper boxes (0.5), not enough with them (0.7)."""
    frames = [([(10, 20, 90, 80, 0.9, 2)], [(32, 64, 64, 96)])] * 12
    monkeypatch.setattr(owner, name, broken(getattr(owner, name), 2))
    result = run_real(monkeypatch, tmp_path, frames, probability=0.6)
    assert [v['frame_number'] for v in result['vehicles'] if v['smoke']] == list(range(stricter, 12))


def test_plate_crops_that_cannot_be_handed_over_cost_the_plate_only(monkeypatch, tmp_path, plates):  # noqa: F811
    monkeypatch.setattr(P.HelperVehicles, 'hand_over_plate_crops', broken(None, 0))
    plates.results = [plate_result(), plate_result('not_found')]
    result = run_real(monkeypatch, tmp_path, [BESIDE_EACH_OTHER] * 8, plate_enabled=True)
    assert smoking_ids(result) == [0, 1] and result['plate_run']['status'] == 'ran'
    assert [len(crops) > 0 for crops in plates.calls] == [True, False]
    assert result['smoke_helper_boxes'] == {'used': True, 'failure': 'MemoryError'}

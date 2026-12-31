"""
Smoke without a vehicle in a video (``mlcore.smoke_unowned``), and the video rule as a whole.

Regions of the smoke map on frames without a vehicle are joined over time.  When no vehicle
of the video smokes and such a chain is long and strong enough, the video has one finding of
the type ``unidentified``, with a row for every frame, as a photo has one with a single row
(``test_smoke_map_unidentified.py``, which also tests what the web layer makes of the type).

The worked cases run on scripted evidence (``video_rule.py``), whole runs on scripted networks.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from mlcore import pipeline as P
from mlcore import smoke_map_source, smoke_unowned
from mlcore.config import MLConfig
from mlcore.intensity import cut_score, map_severity_score
from mlcore.smoke_unowned import FreeFrame, FreeRegion, UnownedSmoke
from mlcore.tracking import PersistenceRule, frames_per_third, mean_strength

from .test_cver_rules import ScriptedSegmenter
from .test_smoke_before_helper_boxes import ScriptedNetworks, scripted_clip
from .test_smoke_map_gate import (  # noqa: F401  (fixtures)
    ALIKE,
    CAR_ROW,
    CAR_SMOKE,
    config,
    fail,
    files,
    networks,
    passes,
    photo_networks,
    run_photo,
    written,
)
from .test_smoke_map_rule import map_of, no_environment_override, run  # noqa: F401  (fixtures)
from .video_rule import judge

CASES = json.loads((Path(__file__).parent / 'fixtures' / 'smoke_map' / 'video_rule_cases.json').read_text())

#: Six patches of the 320x240 pictures, too far from the car to be its smoke.
SMOKE = (208, 96, 256, 128)
#: The car's box as a helper box.
UNSURE_CAR = (*CAR_ROW[:4], 0.2, CAR_ROW[5])


# --------------------------------------------------------------------------- #
# the rule
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('case', CASES['cases'], ids=lambda case: case['name'])
def test_the_worked_cases(case):
    got, want = judge(case['video'], CASES['p'], CASES['p_u']), case['result']
    assert got['c'] == want['c'] and got['alarms'] == want['alarms']
    assert {str(k): v for k, v in got['vehicles'].items()} == {
        k: pytest.approx(v, abs=1e-4) for k, v in want['vehicles'].items()}
    assert got['chains'] == [pytest.approx(v, abs=1e-4) for v in want['chains']]
    if want['entry']:
        assert [{k: row[k] for k in ('q', 'box', 'strength')} for row in got['rows']] == [
            {**row, 'strength': pytest.approx(row['strength'])} for row in want['entry']['rows']]
        assert got['strength'] == pytest.approx(want['entry']['value'], abs=1e-4)
        assert want['entry']['shown'] in got['pictures']
    else:                                                      # beside a vehicle that smokes it is not reported
        assert not got['rows'] or got['alarms']


@pytest.mark.parametrize('fps, sample_rate, frames', [
    (15, 5, 1), (22, 5, 1), (23, 5, 2), (25, 5, 2), (29.97, 5, 2), (30, 5, 2), (60, 5, 4), (5, 5, 1), (30, 1, 10),
    (130, 5, 9), (131, 5, 2), (1000, 5, 2), (0, 5, 2), (None, 5, 2)])
def test_how_many_frames_the_strength_is_taken_over_follows_the_frame_rate(fps, sample_rate, frames):
    assert frames_per_third(fps, sample_rate) == frames


def test_the_settings():
    cfg = MLConfig(smoke_map_unowned_min_strength=7, smoke_map_window_rows=-3).validate()
    assert (cfg.smoke_map_unowned_min_strength, cfg.smoke_map_window_rows) == (0.999, 0)
    assert MLConfig(smoke_map_unowned_min_strength=-1).validate().smoke_map_unowned_min_strength == 0.0
    shipped = MLConfig().validate()
    assert 0 < shipped.smoke_map_unowned_min_strength < 1


# --------------------------------------------------------------------------- #
# joining regions over time
# --------------------------------------------------------------------------- #
PICTURE = np.zeros((400, 600, 3), np.uint8)
RULE = PersistenceRule(4, 3, 0.3, 0.9, 6)


def region(x0, y0, x1, y1, strength=0.95):
    return FreeRegion((x0, y0, x1, y1), strength)


def free(regions, severities=None):
    """A frame with these regions; together they are as severe as the worst of them."""
    severities = severities or [0.5] * len(regions)
    return FreeFrame(tuple(regions), PICTURE.shape[:2], lambda places: {
        'intensity': max(severities[place] for place in places), 'features': {'mask_pixels': 100 * len(places)}},
        lambda places: None)


def chains(*frames, max_pictures=12):
    """The steps of each chain of these frames, and the collector; a frame is its regions, or :func:`free`."""
    unowned = UnownedSmoke(RULE, max_pictures)
    for step, frame in enumerate(frames):
        if frame:
            unowned.add(step, 5 * step, step / 3, frame if isinstance(frame, FreeFrame) else free(frame), PICTURE)
    return [[seen.step for seen in chain.sightings] for chain in unowned.chains], unowned


@pytest.mark.parametrize('second, same', [
    ((170, 0, 400, 10), False), ((169, 0, 399, 10), True),     # IoU 60 / 400 = 0.15, centres 0.74 apart; and just over
], ids=['at the limit', 'over it'])
def test_boxes_that_overlap_enough_are_the_same_smoke(second, same):
    joined, _ = chains([region(0, 0, 230, 10)], [region(*second)])
    assert joined == ([[0, 1]] if same else [[0], [1]])


@pytest.mark.parametrize('second, same', [
    ((30, 40, 130, 72), False), ((30, 39, 130, 71), True),     # no overlap; centres 50 / 100 apart, and just under
], ids=['at the limit', 'under it'])
def test_boxes_that_are_near_enough_are_the_same_smoke(second, same):
    joined, _ = chains([region(0, 0, 100, 32)], [region(*second)])
    assert joined == ([[0, 1]] if same else [[0], [1]])


@pytest.mark.parametrize('empty, same', [(2, True), (3, False)])
def test_two_frames_without_it_are_bridged(empty, same):
    smoke = [region(0, 0, 50, 50)]
    joined, _ = chains(smoke, *[[]] * empty, smoke)
    assert joined == ([[0, empty + 1]] if same else [[0], [empty + 1]])


def test_the_better_match_is_served_first_and_nothing_is_used_twice():
    left, right = region(0, 0, 100, 50), region(60, 0, 160, 50)
    joined, _ = chains([left, right], [region(50, 0, 150, 50), region(56, 0, 156, 50)])
    assert joined == [[0, 1], [0, 1]], 'both want the right one; the nearer gets it, the other the left one'
    joined, _ = chains([left], [region(10, 0, 110, 50), region(5, 0, 105, 50)])
    assert joined == [[0, 1], [1]]
    joined, _ = chains([left, right], [region(50, 0, 150, 50)])
    assert joined == [[0], [0, 1]], 'one region, near to both'


@pytest.mark.parametrize('last, better, other', [
    ((0, 0, 100, 50), (5, 0, 105, 50), (10, 0, 110, 50)),
    ((0, 0, 100, 100), (0, 0, 160, 160), (40, 40, 70, 70)),    # IoU 0.39 and 0.09, centres 0.27 and 0.07 apart
    ((0, 0, 100, 32), (10, 36, 110, 68), (30, 39, 130, 71)),   # no overlap, centres 0.37 and 0.49 apart
], ids=['overlap', 'overlap before distance', 'distance'])
def test_which_match_is_the_better_one(last, better, other):
    for regions in ([better, other], [other, better]):
        joined, unowned = chains([region(*last)], [region(*box) for box in regions])
        assert joined == [[0, 1], [1]] and unowned.chains[0].last.regions[0].box == better


def test_a_frame_has_one_row_with_all_regions_of_the_finding():
    left, right, stray = (0, 0, 50, 50), (500, 300, 550, 350), (250, 100, 300, 150)
    frames = [(right, left), (left, stray, right), (left, right), (stray, right), (right,), (left,)]
    joined, unowned = chains(*[[region(*box) for box in frame] for frame in frames])
    assert joined == [[0, 1, 2, 3, 4], [0, 1, 2, 5], [1, 3]], 'the stray one has too few'
    rows = unowned.rows()
    assert [(row.step, row.places, [r.box for r in row.regions]) for row in rows] == [
        (0, (0, 1), [right, left]), (1, (0, 2), [left, right]), (2, (0, 1), [left, right]), (3, (1,), [right]),
        (4, (0,), [right]), (5, (0,), [left])]
    assert rows[0].bbox == {'x': 0, 'y': 0, 'w': 550, 'h': 350}
    assert rows[4].bbox == {'x': 500, 'y': 300, 'w': 50, 'h': 50}
    assert rows[1].smoke['features']['mask_pixels'] == 200, 'both are measured together, without the stray one'


def test_the_strength_is_stated_also_of_smoke_that_is_too_weak():
    _, unowned = chains(*[[region(0, 0, 50, 50, 0.6)]] * 4, [region(0, 0, 50, 50, 0.6), region(500, 300, 550, 350)])
    assert unowned.report(0) == {'min_strength': 0.9, 'strength': 0.6, 'rows_reported': 0} and not unowned.rows()
    _, unowned = chains(*[[region(0, 0, 50, 50, 0.99)]] * 3)
    assert unowned.report(0)['strength'] is None, 'too short to be anything'


# --------------------------------------------------------------------------- #
# the pictures that are kept for it
# --------------------------------------------------------------------------- #
HERE, THERE = (0, 0, 50, 50), (500, 300, 550, 350)


def kept(unowned):
    return sorted(unowned._pictures)


def one(strength, severity, box=HERE):
    return free([region(*box, strength)], [severity])


def two(*regions):
    """A frame with a region at each of the two places: ``(strength, severity)``."""
    return free([region(*box, strength) for box, (strength, _severity) in zip((HERE, THERE), regions)],
                [severity for _strength, severity in regions])


def test_the_most_severe_pictures_are_kept_and_the_one_with_the_strongest_region():
    """A small dense plume is surer to be smoke than the cloud it becomes, which is the worse one."""
    severities = [0.40, 0.42, 0.70, 0.60, 0.71, 0.65, 0.62, 0.66]
    strengths = [0.95, 0.99, 0.91, 0.99, 0.93, 0.92, 0.94, 0.92]
    _, unowned = chains(*map(one, strengths, severities), max_pictures=3)
    assert kept(unowned) == [1, 2, 4], 'the first of two equally strong regions'
    rows = unowned.rows()
    assert [row.step for row in rows] == list(range(8)), 'the rows do not depend on it'
    assert unowned.picture(rows[1]).shape == PICTURE.shape and unowned.picture(rows[0]) is None
    _, unowned = chains(*map(one, strengths, severities), max_pictures=8)
    assert kept(unowned) == list(range(8))


def test_of_several_chains_the_best_two_pictures_stay():
    """They are one finding: its most severe picture and its strongest region, whichever chain has them."""
    severe, dense = [one(0.95, 0.8)] * 6, [one(0.99, p, THERE) for p in (0.4, 0.5, 0.3, 0.2)]
    for frames, stay in ((severe + dense, [0, 1, 6]), (dense + severe, [0, 4, 9])):
        joined, unowned = chains(*frames, max_pictures=3)
        assert len(joined) == 2 and kept(unowned) == stay and len(unowned.rows()) == 10
    frames = [one(p, severity, (100 * n, 0, 100 * n + 30, 30)) for n, (p, severity) in enumerate(
        [(0.95, 0.5), (0.99, 0.3), (0.96, 0.9), (0.97, 0.6)]) for _ in range(4)]
    joined, unowned = chains(*frames, max_pictures=4)
    assert len(joined) == 4 and kept(unowned) == [4, 8, 12, 15]


def test_smoke_that_ended_too_soon_takes_no_place():
    strong = one(0.99, 0.9)
    _, unowned = chains(strong, strong, strong, [], [], [], *[one(0.95, 0.4, THERE)] * 6, max_pictures=6)
    assert kept(unowned) == [6, 7, 8, 9, 10, 11] == [row.step for row in unowned.rows()]
    _, unowned = chains(strong, strong, strong, [], one(0.95, 0.4, THERE))
    assert kept(unowned) == [0, 1, 2, 4], 'it could still go on'


def test_smoke_that_does_not_pass_so_far_waits_behind_what_does():
    """Haze can stay for a whole video, look worse than any plume and never be strong enough."""
    plume, haze = (0.95, 0.4), (0.8, 0.9)
    _, unowned = chains(*[one(*haze, THERE)] * 9, max_pictures=4)
    assert kept(unowned) == [0, 1, 2, 3] and not unowned.rows()

    beside = [two(plume, haze)] * 7 + [two((0.95, 0.5), haze), two((0.96, 0.3), haze)] + [two(plume, haze)] * 7
    _, unowned = chains(*[one(*haze, THERE)] * 9, *beside, max_pictures=4)
    assert kept(unowned) == [9, 10, 16, 17], 'the plume is judged by itself: 16 is its worst picture, 17 its strongest'
    assert [row.step for row in unowned.rows()] == list(range(9, 25))


def test_a_picture_that_can_become_the_main_one_waits_for_its_smoke_to_pass():
    plume, late = [one(0.95, 0.4)] * 8, [one(0.8, p, THERE) for p in (0.7, 0.3, 0.9, 0.3)]
    _, unowned = chains(*plume, *late, max_pictures=3)
    assert kept(unowned) == [0, 1, 10], 'not yet, but it can'
    _, unowned = chains(*plume, *late, *[one(0.97, 0.3, THERE)] * 8, max_pictures=3)
    assert len(unowned.rows()) == 20 and kept(unowned) == [0, 10, 12], 'the most severe one and the strongest'
    _, unowned = chains(*plume, *late, [], [], [], one(0.95, 0.4), max_pictures=3)
    assert kept(unowned) == [0, 1, 15] and len(unowned.rows()) == 8, 'it has ended; what it had taken is gone'
    # Smoke that is less than what passes takes no place at all.
    _, unowned = chains(*plume, *[one(0.8, 0.3, THERE)] * 3, max_pictures=3)
    assert kept(unowned) == [0, 1, 2]


def test_smoke_that_passes_so_far_can_still_fail():
    """Until a chain has all the regions its strength is taken over, a weak one lowers it."""
    fading, plume = (0.5, 0.1), (0.95, 0.4)
    _, unowned = chains(*[one(0.95, 0.9)] * 4, two(fading, (0.95, 0.6)), *[two(fading, plume)] * 6, max_pictures=3)
    assert [row.step for row in unowned.rows()] == list(range(4, 11)) and len(unowned.rows()[0].places) == 1
    assert 4 in kept(unowned), 'the worst picture of the plume, from the time when the other one passed'


def test_the_two_pictures_are_there_whatever_happens():
    """Against the same frames with every picture kept."""
    places, findings = [HERE, THERE, (0, 300, 50, 350)], 0
    for seed in range(150):
        rng = np.random.default_rng(seed)
        level, ends = rng.uniform(0.7, 0.98, 3), np.sort(rng.integers(0, 30, (3, 2)))
        frames = []
        for step in range(30):
            there = [k for k in range(3) if ends[k][0] <= step <= ends[k][1] and rng.random() < 0.9]
            regions = [region(*places[k], float(np.clip(level[k] + rng.normal(0, 0.1), 0.2, 0.99))) for k in there]
            frames.append(free(regions, (rng.integers(20, 90, len(there)) / 100).tolist()) if there else [])
        _, unowned = chains(*frames, max_pictures=8)
        rows = unowned.rows()
        if rows:
            findings += 1
            shown = [row for row in rows if unowned.picture(row) is not None]
            assert max(row.smoke['intensity'] for row in shown) == max(row.smoke['intensity'] for row in rows), seed
            strongest = [max(r.strength for r in row.regions) for row in rows]
            assert unowned.picture(rows[int(np.argmax(strongest))]) is not None, seed
            assert len(kept(unowned)) <= 8
    assert findings > 50


def test_the_pictures_are_copies():
    unowned, picture = UnownedSmoke(RULE, 12), PICTURE.copy()
    unowned.add(0, 0, 0.0, free([region(0, 0, 50, 50)]), picture)
    picture[:] = 255                                           # the decoder uses its memory for the next frame
    assert not unowned._pictures[0].image.any()


# --------------------------------------------------------------------------- #
# whole runs
# --------------------------------------------------------------------------- #
STRENGTHS = (0.92, 0.95, 0.99, 0.97, 0.96)
PASSING = [([], [(*SMOKE, p)]) for p in STRENGTHS]
EMPTY = ([], [])


def findings(result):
    return [v for v in result['vehicles'] if v['vehicle_type'] == 'unidentified']


def test_a_video_whose_vehicle_nobody_found(run, tmp_path):  # noqa: F811
    result = run([EMPTY, *PASSING, EMPTY])
    assert (result['total_vehicles'], result['total_smoke'], result['avg_confidence']) == (0, 5, 0.0)
    assert result['identified_vehicles'] == [] and result['smoke_source']['status'] == 'smoke_map'
    assert result['overall_severity'] != 'none' and sum(result['severity_counts'].values()) == 5

    for row, frame, strength in zip(result['vehicles'], range(1, 6), STRENGTHS, strict=True):
        smoke = row['smoke']
        assert {k: v for k, v in row.items() if k != 'smoke'} == {
            'vehicle_type': 'unidentified', 'bounding_box': {'x': 208, 'y': 96, 'w': 48, 'h': 32},
            'confidence': None, 'frame_number': frame, 'timestamp_seconds': frame * 0.2, 'track_index': None,
            'crop_path': None}
        assert smoke['confidence'] == pytest.approx(strength) and smoke['intensity'] > 0
        mask = cv2.imread(str(tmp_path / 'out' / smoke['mask_path']), cv2.IMREAD_UNCHANGED)
        assert mask.shape == (smoke['mask_box']['height'], smoke['mask_box']['width'])
        assert mask.max() == int(np.float32(strength) * 255) and mask[0, 0] == 0
        assert (smoke['mask_box']['frame_width'], smoke['mask_box']['frame_height']) == (320, 240)

    persistence = result['smoke_persistence']
    assert (persistence['tracked_vehicles'], persistence['confirmed_vehicles']) == (0, 0)
    assert persistence['unidentified'] == {'min_strength': 0.9, 'rows_reported': 5,
                                           'strength': pytest.approx(mean_strength(STRENGTHS, 6))}
    assert [row['smoke']['intensity'] for row in result['vehicles']] == [0.32, 0.33, 0.34, 0.33, 0.33]
    assert result['annotated_frames'] == [f'frames/frame_{i:06d}.jpg' for i in (3, 2, 4, 5, 1)], \
        'the most severe first, of equal ones the earlier'
    assert files(tmp_path / 'out') == written(result)
    json.dumps(result)


def test_neighbours_are_neighbours_among_the_sampled_frames(networks, monkeypatch, tmp_path):  # noqa: F811
    """In a file they are five frames apart, more than any gap that is bridged."""
    networks(device='mps', grid=map_of)
    clip = scripted_clip(monkeypatch, tmp_path, PASSING)
    sampled = list(P.iter_frames(clip))
    monkeypatch.setattr(P, 'iter_frames', lambda *a, **k: ((5 * i, t, image) for i, t, image in sampled))
    result = P.analyze_media(clip, tmp_path / 'out', config())
    assert [v['frame_number'] for v in findings(result)] == [0, 5, 10, 15, 20]
    assert result['annotated_frames'][0] == 'frames/frame_000010.jpg'
    assert files(tmp_path / 'out') == written(result)


def test_the_picture_is_that_of_the_strongest_row(run, monkeypatch, tmp_path):  # noqa: F811
    drawn, slim = [], P._drawable
    monkeypatch.setattr(P, '_drawable', lambda vehicles: drawn.append(slim(vehicles)) or drawn[-1])
    result = run(PASSING)
    picture = cv2.imread(str(tmp_path / 'out' / result['preview_path'])).astype(float)
    apart = [np.abs(picture - frame).mean() for _index, _time, frame in P.iter_frames()]
    assert apart[2] < 0.8 * min(apart[:2] + apart[3:]), 'the frames are noise, each its own'
    (shown,) = drawn[2]
    assert shown['vehicle_type'] == 'unidentified' and shown['bbox'] == {'x': 208, 'y': 96, 'w': 48, 'h': 32}
    assert shown['smoke']['mask'].max() == int(np.float32(0.99) * 255)


def test_a_row_is_what_a_photo_of_that_frame_shows(photo_networks, networks, run, tmp_path):  # noqa: F811
    video = findings(run(PASSING))[2]
    networks(grid=map_of)
    (photo,) = findings(run_photo(tmp_path, PASSING[2], 'photo', smoke_map_photo_region_threshold=0.2,
                                  smoke_map_photo_score='max'))
    for row in (video, photo):
        assert row['smoke'].pop('mask_path')
        del row['frame_number'], row['timestamp_seconds']
    assert video == photo


@pytest.mark.parametrize('beside, kinds', [
    ([([CAR_ROW], [(*CAR_SMOKE, 0.95)])] * 5, {'car'}),
    ([([UNSURE_CAR], [(*CAR_SMOKE, 0.95)])] * 5, {'vehicle'}),
    ([([CAR_ROW], [(*CAR_SMOKE, 0.5)])] * 5, {'car', 'unidentified'}),
    ([([UNSURE_CAR], [(*CAR_SMOKE, 0.5)])] * 5, {'unidentified'}),
    ([([CAR_ROW], [])] * 5, {'car', 'unidentified'}),
], ids=['a vehicle smokes', 'a helper vehicle smokes', 'a vehicle smokes too faintly', 'a helper vehicle too',
        'a clean vehicle'])
def test_only_when_no_vehicle_of_the_video_smokes(run, tmp_path, beside, kinds):  # noqa: F811
    result = run([*PASSING, EMPTY, EMPTY, EMPTY, *beside])
    assert {v['vehicle_type'] for v in result['vehicles']} == kinds
    assert len(findings(result)) == result['smoke_persistence']['unidentified']['rows_reported'] == (
        5 if 'unidentified' in kinds else 0)
    assert result['total_vehicles'] == sum(v['vehicle_type'] != 'unidentified' for v in result['vehicles'])
    assert [v['frame_number'] for v in result['vehicles']] == sorted(v['frame_number'] for v in result['vehicles'])
    assert files(tmp_path / 'out') == written(result)
    if kinds == {'car', 'unidentified'}:
        assert [Path(name).stem for name in result['annotated_frames']] == [
            f'frame_{frame:06d}' for frame in (2, 1, 3, 4, 0)], 'only those with the smoke'
        assert [e['vehicle_type'] for e in result['identified_vehicles']] == ['car']


def test_a_frame_with_a_vehicle_is_not_used(run):  # noqa: F811
    """Switched to frames without a vehicle only.  Neither its region nor its place in the row of
    frames counts: the run of three is broken there."""
    busy = ([CAR_ROW], [(*SMOKE, 0.95)])
    off = {'smoke_map_unowned_every_frame': False}
    result = run([PASSING[2], PASSING[2], busy, PASSING[2], PASSING[2], PASSING[2]], **off)
    assert [v['frame_number'] for v in findings(result)] == [0, 1, 3, 4, 5]
    assert findings(run([PASSING[2], PASSING[2], busy, PASSING[2], PASSING[2]], 'b', **off)) == []


def test_smoke_a_helper_box_owns_is_not_used(run):  # noqa: F811
    near = [([UNSURE_CAR], [(*CAR_SMOKE, 0.95), (*SMOKE, 0.95)])] * 2
    result = run([*PASSING, *near, EMPTY])
    assert {tuple(v['bounding_box'].values()) for v in findings(result)} == {(208, 96, 48, 32)}
    assert len(findings(result)) == 7, 'the other region of the same frames is'


def test_all_regions_of_a_frame_are_one_row(run, monkeypatch, tmp_path):  # noqa: F811
    """As in a photo: one box and one mask around them, one severity for all of them, the strength of the strongest."""
    other = (16, 176, 64, 208)
    frames = [([], [(*SMOKE, 0.95), *([(*other, p)] if p else [])]) for p in (0.93, 0.97, 0, 0.96, 0.92, 0.96)]
    measured = []
    monkeypatch.setattr(smoke_map_source, 'map_severity_score', lambda features, vehicle, shape: (
        measured.append((features, vehicle, shape)) or map_severity_score(features, vehicle, shape)))
    monkeypatch.setattr(smoke_map_source.MapSource, 'score', staticmethod(smoke_map_source.map_severity_score))
    rows = findings(run(frames))
    assert len(rows) == 6, 'one finding, however many chains pass'
    both, alone = {'x': 16, 'y': 96, 'w': 240, 'h': 112}, {'x': 208, 'y': 96, 'w': 48, 'h': 32}
    assert [row['bounding_box'] for row in rows] == [both, both, alone, both, both, both]
    assert [row['smoke']['confidence'] for row in rows] == pytest.approx([0.95, 0.97, 0.95, 0.96, 0.95, 0.96])
    assert rows[1]['smoke']['intensity'] > rows[2]['smoke']['intensity'], 'twice the smoke'

    features, vehicle, shape = measured[-1]
    assert features['mask_pixels'] == 2 * 48 * 32 and vehicle is None and tuple(shape[:2]) == (240, 320)
    assert rows[5]['smoke']['intensity'] == cut_score(map_severity_score(features, None, shape), 0.5, 0.65)
    smoke = rows[5]['smoke']
    mask, at = cv2.imread(str(tmp_path / 'out' / smoke['mask_path']), cv2.IMREAD_UNCHANGED), smoke['mask_box']
    whole = np.zeros((240, 320), np.uint8)
    whole[at['y']:at['y'] + at['height'], at['x']:at['x'] + at['width']] = mask
    assert whole[112, 232] == int(np.float32(0.95) * 255) and whole[192, 40] == int(np.float32(0.96) * 255)
    assert not whole[140:165].any(), 'nothing between them'


def test_the_most_severe_picture_is_the_main_one_beside_that_of_the_strongest_region(run, monkeypatch,  # noqa: F811
                                                                                     tmp_path):
    """A cloud of 24 patches is worse than a dense plume of 6, which the map is surer of."""
    monkeypatch.setattr(P, 'MAX_ANNOTATED_FRAMES', 2)
    small, large = [([], [(*SMOKE, p)]) for p in (0.96, 0.99)], ([], [(192, 80, 288, 144, 0.93)])
    result = run([small[0], small[0], small[1], small[0], large, small[0], *[([CAR_ROW], [])] * 3])
    rows = findings(result)
    assert max(rows, key=lambda row: row['smoke']['intensity'])['frame_number'] == 4
    assert max(rows, key=lambda row: row['smoke']['confidence'])['frame_number'] == 2
    assert result['annotated_frames'] == ['frames/frame_000004.jpg', 'frames/frame_000002.jpg']
    assert files(tmp_path / 'out') == written(result)


def test_every_other_frame_on_a_cpu(run, networks, monkeypatch, tmp_path):  # noqa: F811
    maps = []

    def counting(raw):
        maps.append(ScriptedNetworks.index(raw))
        return map_of(raw)

    #        map    -      map    -      map    -              map                    -              map
    frames = [EMPTY, EMPTY, PASSING[2], EMPTY, PASSING[1], PASSING[1], ([CAR_ROW], []), PASSING[2], PASSING[2]]
    result = run(frames, device='cpu', grid=counting)
    assert maps == [0, 2, 4, 6, 8]
    rows = findings(result)
    assert [v['frame_number'] for v in rows] == [2, 3, 4, 5, 8], '7 has nothing to take over: 6 has a vehicle'
    masks = [v['smoke']['mask_path'] for v in rows]
    assert masks[0] == masks[1] != masks[2] == masks[3] and len(set(masks)) == 3 and None not in masks
    assert [v['smoke']['confidence'] for v in rows] == pytest.approx([0.99, 0.99, 0.95, 0.95, 0.99])
    assert result['annotated_frames'][0] == 'frames/frame_000002.jpg', 'the earlier of two equal ones'
    assert files(tmp_path / 'out') == written(result)


@pytest.mark.parametrize('chosen', [{'smoke_map_unowned_min_strength': 0}, {'smoke_source': 'cver'}],
                         ids=['switched off', 'another source'])
def test_where_it_is_not_looked_for_no_frame_without_a_box_is_analysed(run, chosen):  # noqa: F811
    seen = []

    def counting(raw):
        seen.append(ScriptedNetworks.index(raw))
        return map_of(raw)

    result = run([*PASSING, ([CAR_ROW], [])], grid=counting, **chosen)
    assert seen == [5] and findings(result) == [] and result['total_smoke'] == 0
    assert 'unidentified' not in result['smoke_persistence']


@pytest.mark.parametrize('setting, found', [
    ({'smoke_map_unowned_min_strength': 0.97}, False), ({'smoke_map_min_strength': 0.99}, True),
    ({'smoke_map_min_hits': 6}, False), ({'smoke_map_min_run': 6}, False)])
def test_its_numbers_are_settings(run, tmp_path, setting, found):  # noqa: F811
    result = run(PASSING, **setting)
    assert bool(findings(result)) is found and files(tmp_path / 'out') == written(result)
    assert result['smoke_persistence']['unidentified']['rows_reported'] == (5 if found else 0)


def test_files_and_pictures_are_limited(run, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(P, 'MAX_MASK_ARTIFACTS', 3)
    monkeypatch.setattr(P, 'MAX_ANNOTATED_FRAMES', 2)
    result = run([*[PASSING[2]] * 8, *[([CAR_ROW], [])] * 3])
    masks = [v['smoke']['mask_path'] for v in findings(result)]
    assert [m is not None for m in masks] == [True] * 3 + [False] * 5
    assert result['annotated_frames'] == ['frames/frame_000000.jpg', 'frames/frame_000001.jpg'], 'none of the clean car'
    assert result['total_smoke'] == 8
    assert files(tmp_path / 'out') == written(result)


# --------------------------------------------------------------------------- #
# when something goes wrong
# --------------------------------------------------------------------------- #
def test_a_map_that_fails_leaves_nothing_of_it(run, monkeypatch, tmp_path):  # noqa: F811
    """The file is analysed again with DB-Net, which has no such finding."""
    def broken(raw):
        if ScriptedNetworks.index(raw) >= 5:
            raise RuntimeError('MPS backend out of memory')
        return map_of(raw)

    monkeypatch.setattr(ScriptedSegmenter, 'segment_many', lambda self, rois, *, fallback=True: [])
    added, add = [], UnownedSmoke.add
    monkeypatch.setattr(UnownedSmoke, 'add', lambda self, step, *rest: added.append(step) or add(self, step, *rest))
    result = run([*PASSING, EMPTY, EMPTY], grid=broken, dbnet_grid=lambda raw: np.zeros((15, 20), np.float32))
    assert result['smoke_source']['status'] == 'dbnet_confirmed' and result['frames_processed'] == 7
    assert result['vehicles'] == [] and result['total_smoke'] == 0
    assert files(tmp_path / 'out') == written(result)
    assert added == [0, 1, 2, 3, 4], 'and the regions of the last good frame are not taken for those of the others'


@pytest.mark.parametrize('module, name', [
    (smoke_unowned.UnownedSmoke, 'add'), (smoke_unowned.UnownedSmoke, 'rows'), (smoke_unowned.UnownedSmoke, 'picture'),
    (smoke_map_source, '_region_crop'), (P, '_mask_box')])
def test_an_error_while_joining_or_reporting_costs_the_finding_only(run, monkeypatch, tmp_path, module, name):  # noqa: F811
    real, clean = getattr(module, name), ([CAR_ROW], [])
    monkeypatch.setattr(module, name, fail)
    result = run([*PASSING, clean, clean])
    assert result['smoke_source']['status'] == 'smoke_map' and result['frames_processed'] == 7
    assert [v['vehicle_type'] for v in result['vehicles']] == ['car', 'car'] and result['total_smoke'] == 0
    assert files(tmp_path / 'out') == written(result)
    monkeypatch.setattr(module, name, real)
    assert len(findings(run([*PASSING, clean, clean], 'again'))) == 5


@pytest.mark.parametrize('chosen, runs', [({}, [1, None]), (ALIKE, [1]),
                                          ({**ALIKE, 'smoke_map_unowned_min_strength': 0.9}, [1, None])])
def test_a_video_taken_for_a_single_picture_is_looked_at_again(networks, monkeypatch, tmp_path, passes,  # noqa: F811
                                                               chosen, runs):
    networks(device='mps', grid=map_of)
    monkeypatch.setattr(P, '_planned_frames', lambda probe, cfg: 1)
    clip = scripted_clip(monkeypatch, tmp_path, PASSING)
    result = P.analyze_media(clip, tmp_path / 'out', config(**chosen))
    assert passes == runs and len(findings(result)) == (5 if len(runs) == 2 else 0)

"""
What a vehicle in a video needs to count as smoking on the smoke map.

Its regions are not checked one by one, so the persistence rule has a condition of its
own there: the mean strength over the vehicle's strongest frames.  And because a region
by itself says little, only the vehicles that pass keep their smoke in the result.  The
other smoke sources do neither (``test_smoke_persistence.py``).

Whole runs with scripted networks, as in ``test_smoke_map_gate.py``.
"""
from pathlib import Path

import numpy as np
import pytest

from mlcore import pipeline as P
from mlcore.config import MLConfig
from mlcore.tracking import PersistenceRule, Track, VehicleTracker, mean_strength, track_is_persistent

from .test_plate_pipeline import plates  # noqa: F401  (fixture: scripted plate reader)
from .test_smoke_before_helper_boxes import BUS, CAR, TRUCK, ScriptedNetworks, scripted_clip
from .test_smoke_map_gate import CAR_ROW, CAR_SMOKE, config, files, networks, smoking, written  # noqa: F401
from .video_rule import judge

#: The rule these tests are written for, whatever the shipped numbers are.
RULE = {'smoke_map_region_threshold': 0.2, 'smoke_map_min_blocks': 2, 'smoke_map_score': 'max',
        'smoke_map_confirm_threshold': 0.0, 'smoke_map_min_hits': 4, 'smoke_map_min_run': 3,
        'smoke_map_min_fraction': 0.30, 'smoke_map_min_strength': 0.772, 'smoke_map_strength_frames': 6,
        'smoke_map_window_rows': 30, 'smoke_map_unowned_min_strength': 0.9,
        'smoke_map_puff_hits': 6, 'smoke_map_puff_run': 4}

# 320x240 frames, next to CAR_ROW: a bus elsewhere, with a place for its smoke.
BUS_ROW, BUS_SMOKE = (200, 100, 290, 180, 0.8, BUS), (224, 176, 272, 208)


@pytest.fixture(autouse=True)
def no_environment_override(monkeypatch):
    for name in ('ASG_SMOKE_SOURCE', 'ASG_SMOKE_MAP_STRIDE', 'ASG_SMOKE_HELPER_BOXES', 'ASG_DBNET_STRIDE'):
        monkeypatch.delenv(name, raising=False)


def map_of(raw):
    """The map of a frame scripted with smoke blobs ``(x0, y0, x1, y1, P)``."""
    grid = np.zeros((15, 20), np.float32)
    for x0, y0, x1, y1, p in ScriptedNetworks.frames[ScriptedNetworks.index(raw)][1]:
        part = grid[y0 // 16:-(-y1 // 16), x0 // 16:-(-x1 // 16)]
        np.maximum(part, p, out=part)
    return grid


@pytest.fixture
def run(networks, monkeypatch, tmp_path):  # noqa: F811
    """Analyse a clip of scripted frames; with ``device='cpu'`` every other frame has a map."""
    def analyse(frames, name='out', device='mps', grid=map_of, dbnet_grid=None, **settings):
        networks(device=device, grid=grid, dbnet_grid=dbnet_grid)
        clip = scripted_clip(monkeypatch, tmp_path, frames)
        return P.analyze_media(clip, tmp_path / name, config(**{**RULE, **settings}))

    return analyse


def car_smoke(*strengths):
    """Frames with the car, whose smoke has these strengths (0: none)."""
    return [([CAR_ROW], [(*CAR_SMOKE, p)] if p else []) for p in strengths]


# --------------------------------------------------------------------------- #
# the condition
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('strengths, frames, expected', [
    ([0.5, 0.9], 6, 0.75),                                     # logits 0 and 2.197, not (0.5 + 0.9) / 2
    ([0.5, 0.9], 1, 0.9),
    ([0.1, 0.9, 0.9, 0.2, 0.9], 3, 0.9),
    ([1.0, 0.0], 6, 0.5),                                      # neither end is infinite
    ([], 6, 0.0),
], ids=['fewer than asked', 'one', 'the strongest, in any order', 'certain', 'none'])
def test_the_strongest_frames_are_averaged_as_logits(strengths, frames, expected):
    assert mean_strength(strengths, frames) == pytest.approx(expected)


@pytest.mark.parametrize('strengths, passes', [
    ([0.5] * 10, False), ([0.8] * 6 + [0.2] * 4, True), ([0.8] * 5 + [0.2] * 5, False),
    ([0.772] * 10, True), ([0.771] * 10, False)])
def test_a_lasting_track_must_be_strong_enough_as_well(strengths, passes):
    track = Track(0, observations=10, hits=10, longest_run=10, strengths=strengths)
    assert track_is_persistent(track, 4, 3, 0.3)
    assert track_is_persistent(track, *PersistenceRule(4, 3, 0.3, 0.772, 6)) is passes
    assert not track_is_persistent(Track(0, observations=10, hits=3, longest_run=3, strengths=[0.99] * 3),
                                   *PersistenceRule(4, 3, 0.3, 0.772, 6)), 'strength alone is not enough'


@pytest.mark.parametrize('rows, passes', [
    ('.' * 21 + 'x' * 9, True), ('.' * 22 + 'x' * 8, False),                # 30 rows: as a whole
    ('.' * 15 + 'x' * 5, False),                                            # fewer: never a part of them
    ('.' * 41 + 'x' * 9, True), ('.' * 42 + 'x' * 8, False),                # 50 rows: the last 30 ...
    ('x' * 9 + '.' * 41, True), ('x' * 8 + '.' * 42, False),                # ... or the first
    ('.' * 10 + 'x' * 4 + '.' * 21 + 'x' * 5 + '.' * 10, True),             # 9 hits on exactly 30 rows
    ('.' * 10 + 'x' * 4 + '.' * 22 + 'x' * 5 + '.' * 10, False),            # ... and on 31
    ('.' * 40 + 'xx.' * 20, False),                                         # never three in a row
    ('.' * 40 + 'xx ' * 20 + 'xxx', True), ('.' * 40 + 'xx ' * 20, False),  # nor with a frame without the vehicle between
])
def test_a_vehicle_seen_for_long_needs_the_hits_on_thirty_rows_in_a_row(rows, passes):
    """``x``: smoke, ``.``: none, blank: a sampled frame on which the vehicle was not seen, which is no row."""
    track = Track(0)
    for step, row in enumerate(rows):
        if row != ' ':
            track.add(step, 5 * step, (0.5, 0.9) if row == 'x' else None)
    assert track_is_persistent(track, 4, 3, 0.3, window_rows=30) is passes


@pytest.mark.parametrize('strengths', [
    [0.3] * 11 + [0.95] * 8 + [0.3] * 11,       # a short puff among weak frames
    [0] * 95 + [0.95] * 10 + [0] * 95,          # ten frames in a long clean stretch
], ids=['short puff', 'long clean stretch'])
def test_the_shipped_rule_finds_short_smoke_at_30_fps(strengths):
    rows = [[step, p or None] for step, p in enumerate(strengths)]
    video = {'fps': 30.0, 'vehicles': [1] * len(rows), 'regions': [[] for _ in rows], 'tracks': [{'id': 0, 'rows': rows}]}
    got = judge(video, MLConfig.smoke_map_min_strength, MLConfig.smoke_map_unowned_min_strength)
    assert got['alarms'] == [0] and got['vehicles'][0] == pytest.approx(0.95)


@pytest.mark.parametrize('sample_rate, strength_frames, window_rows, strength', [
    (1, 30, 150, None),     # six frames are 0.2 s here: the mean is over thirty, and .95 on six is not enough
    (2, 15, 75, None),
    (4, 8, 38, 0.880),
    (5, 6, 30, 0.95),
    (10, 6, 30, 0.95),      # sampled less often than measured: nothing changes
])
def test_below_a_sample_rate_of_5_the_counts_of_frames_grow(sample_rate, strength_frames, window_rows, strength):
    rule = P._persistence_rule(MLConfig(frame_sample_rate=sample_rate).validate(), P._SmokeGate(P.SMOKE_STATUS_MAP, ''))
    assert (rule.min_hits, rule.min_run, rule.min_fraction) == (4, 3, 0.30)
    assert (rule.strength_frames, rule.window_rows) == (strength_frames, window_rows)
    rows = [[step, 0.95 if 12 <= step < 18 else 0.3] for step in range(30)]
    video = {'fps': 30.0, 'sample_rate': sample_rate, 'vehicles': [1] * len(rows), 'regions': [[] for _ in rows],
             'tracks': [{'id': 0, 'rows': rows}]}
    got = judge(video, MLConfig.smoke_map_min_strength, MLConfig.smoke_map_unowned_min_strength)
    assert got['alarms'] == ([] if strength is None else [0])
    if strength is not None:
        assert got['vehicles'][0] == pytest.approx(strength, abs=1e-3)


@pytest.mark.parametrize('sample_rate, hits, run', [(1, 30, 20), (2, 15, 10), (4, 8, 5), (5, 6, 4), (10, 6, 4)])
def test_a_puff_takes_the_same_time_at_every_sample_rate(sample_rate, hits, run):
    def rule(**settings):
        cfg = MLConfig(frame_sample_rate=sample_rate, **settings).validate()
        return P._persistence_rule(cfg, P._SmokeGate(P.SMOKE_STATUS_MAP, ''))

    assert (rule().puff_hits, rule().puff_run) == (hits, run)
    assert rule(smoke_map_puff_hits=0).puff_hits == 0, 'off stays off'


def at_fps(monkeypatch, fps):
    """The scripted clips that follow state this frame rate."""
    probe = P.probe_video
    monkeypatch.setattr(P, 'probe_video', lambda path: {**probe(path), 'fps': fps})


@pytest.fixture
def clip_at(networks, monkeypatch, tmp_path):  # noqa: F811
    """``run``, for a video of *fps* frames a second and with the shipped thresholds."""
    def analyse(fps, frames, device='mps'):
        networks(device=device, grid=map_of)
        clip = scripted_clip(monkeypatch, tmp_path, frames)
        at_fps(monkeypatch, fps)
        return P.analyze_media(clip, tmp_path / 'out', config(**{
            **RULE, 'smoke_map_min_strength': MLConfig.smoke_map_min_strength,
            'smoke_map_unowned_min_strength': MLConfig.smoke_map_unowned_min_strength}))

    return analyse


@pytest.mark.parametrize('fps', [30.0, 60.0])
def test_a_vehicle_needs_six_strong_frames_at_every_frame_rate(clip_at, fps):
    result = clip_at(fps, car_smoke(*[0.3] * 7, *[0.95] * 6, *[0.3] * 7))
    (track,) = result['smoke_persistence']['confirmed']
    assert track['strength'] == pytest.approx(0.95) and result['total_smoke'] == 20
    assert result['smoke_persistence']['rule']['strength_frames'] == 6


@pytest.mark.parametrize('fps, frames', [(30.0, 6), (60.0, 12)])
def test_smoke_without_a_vehicle_is_judged_on_more_frames_where_they_lie_closer(clip_at, fps, frames):
    """*frames* strong and as many faint: their mean is below the threshold, that of the strong ones is not."""
    strengths = [0.90] * frames + [0.25] * frames
    result = clip_at(fps, [([], [(*CAR_SMOKE, p)]) for p in strengths])
    assert mean_strength(strengths, 2 * frames) < MLConfig.smoke_map_unowned_min_strength
    assert result['total_smoke'] == 0
    assert result['smoke_persistence']['unidentified']['strength'] == pytest.approx(
        mean_strength(strengths, 2 * frames), abs=1e-3)


@pytest.mark.parametrize('sample_rate, vehicle, loose', [(5, 6, 12), (4, 8, 18)])
def test_with_a_map_on_every_other_frame_the_strength_is_over_twice_the_frames(sample_rate, vehicle, loose):
    """A skipped frame takes over its neighbour's strength, so these are as many maps.  No other number changes."""
    cfg = MLConfig(frame_sample_rate=sample_rate).validate()
    every, other = ([P._persistence_rule(cfg, gate), P._unowned_smoke(cfg, gate, 30.0).rule]
                    for gate in (P._SmokeGate(P.SMOKE_STATUS_MAP, '', stride) for stride in (1, 2)))
    assert [rule.strength_frames for rule in every] == [vehicle, loose]
    assert other == [rule._replace(strength_frames=2 * rule.strength_frames) for rule in every]


@pytest.mark.parametrize('boxes, maps', [([CAR_ROW], 6), ([], 12)], ids=['a vehicle', 'no vehicle'])
@pytest.mark.parametrize('device, frames', [('mps', 1), ('cpu', 2)], ids=['every map', 'every other map'])
def test_smoke_needs_as_many_strong_maps_when_every_other_frame_has_none(clip_at, boxes, maps, device, frames):
    """Half of them are as many frames there, which used to be enough.  The maps of frames 1, 3, ... are not made."""
    def smoke_with(strong):
        strengths = [p for m in [0.9] * strong + [0.3] * maps for p in (m, 0.01)[:frames]]
        return clip_at(30.0, [(boxes, [(*CAR_SMOKE, p)]) for p in strengths], device=device)['total_smoke']

    assert mean_strength([0.9, 0.3], 2) < min(MLConfig.smoke_map_min_strength, MLConfig.smoke_map_unowned_min_strength)
    assert smoke_with(maps // 2) == 0 and smoke_with(maps) == 2 * maps * frames


def test_the_tracker_keeps_the_strength_of_every_hit():
    tracker = VehicleTracker()
    box = {'bbox': {'x': 10, 'y': 10, 'w': 50, 'h': 50}}
    for smoke in ({'intensity': 0.4, 'strength': 0.9}, None, {'intensity': 0.4, 'strength': 0.25}, {'intensity': 0.4}):
        tracker.update(0, [{**box, 'smoke': smoke}])
    (track,) = tracker.tracks
    assert (track.hits, track.strengths) == (3, [0.9, 0.25])


def test_the_values_are_sanitised():
    cfg = MLConfig(smoke_map_min_hits=0, smoke_map_min_run=-2, smoke_map_min_fraction=7,
                   smoke_map_min_strength=7, smoke_map_strength_frames=0).validate()
    assert (cfg.smoke_map_min_hits, cfg.smoke_map_min_run, cfg.smoke_map_min_fraction) == (1, 1, 1.0)
    assert (cfg.smoke_map_min_strength, cfg.smoke_map_strength_frames) == (0.999, 1)
    assert MLConfig(smoke_map_min_strength=-1).validate().smoke_map_min_strength == 0.0


# --------------------------------------------------------------------------- #
# whole runs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('strengths, alarm', [
    ([0.5] * 10, None),                                        # on every frame, but faint
    ([0.8] * 6 + [0.25] * 4, 0.8),
    ([0.8] * 5 + [0.25] * 5, None),
    ([0.9] * 4 + [0] * 6, 0.9),                                # four frames only: their mean
    ([0.99] * 3 + [0] * 7, None),                              # strong, but three frames
    ([0, 0.99, 0.5] * 3, None),                                # never three in a row
])
def test_a_vehicle_must_smoke_long_and_strongly_enough(run, strengths, alarm):
    result = run(car_smoke(*strengths))
    hits = sum(p > 0 for p in strengths)
    assert result['total_smoke'] == (hits if alarm else 0)
    persistence = result['smoke_persistence']
    assert persistence['rule'] == {name.removeprefix('smoke_map_'): RULE[name] for name in (
        'smoke_map_min_hits', 'smoke_map_min_run', 'smoke_map_min_fraction', 'smoke_map_min_strength',
        'smoke_map_strength_frames', 'smoke_map_window_rows',
        'smoke_map_puff_hits', 'smoke_map_puff_run')}
    assert [t['strength'] for t in persistence['confirmed']] == ([pytest.approx(alarm)] if alarm else [])
    assert persistence['discarded_regions'] == (0 if alarm else hits)


@pytest.mark.parametrize('setting, strengths, alarm', [
    ({'smoke_map_min_strength': 0.5}, [0.5] * 10, True),
    ({'smoke_map_min_strength': 0.0}, [0.25] * 10, True),      # not asked
    ({'smoke_map_strength_frames': 5}, [0.8] * 5 + [0.25] * 5, True),
    ({'smoke_map_min_hits': 3}, [0.9] * 3 + [0] * 7, True),
    ({'smoke_map_min_hits': 5}, [0.9] * 4 + [0] * 6, False),
    ({'smoke_map_min_run': 5}, [0.9] * 4 + [0] * 6, False),
    ({'smoke_map_min_fraction': 0.41}, [0.9] * 4 + [0] * 6, False),
    ({'smoke_map_confirm_threshold': 0.6}, [0.9] * 3 + [0.5] * 7, False),      # the faint ones are no hits
], ids=lambda value: next(iter(value)) if isinstance(value, dict) else '')
def test_every_number_is_a_setting(run, setting, strengths, alarm):
    assert (run(car_smoke(*strengths), **setting)['total_smoke'] > 0) is alarm


def test_a_vehicles_strength_on_a_frame_is_that_of_its_strongest_region(run):
    """A large faint region and a small strong one: both are drawn, the strong one counts."""
    small = (32, 48, 64, 64, 0.9)
    result = run([([CAR_ROW], [(*CAR_SMOKE, 0.3), small])] * 8)
    (track,) = result['smoke_persistence']['confirmed']
    assert track['strength'] == pytest.approx(0.9) and result['total_smoke'] == 8
    smoke = result['vehicles'][0]['smoke']
    assert smoke['confidence'] == pytest.approx(0.9)
    assert smoke['mask_box']['y'] < 50 and smoke['mask_box']['y'] + smoke['mask_box']['height'] > 120


def test_the_other_sources_have_no_strength_condition(run):
    result = run(car_smoke(*[0.5] * 10), smoke_source='cver')
    assert result['smoke_source']['status'] == 'dbnet_confirmed' and result['total_smoke'] == 10
    persistence = result['smoke_persistence']
    assert persistence['rule'] == {'min_hits': 4, 'min_run': 3, 'min_fraction': 0.30}
    assert 'strength' not in persistence['confirmed'][0]


# --------------------------------------------------------------------------- #
# only the vehicles that pass keep their smoke
# --------------------------------------------------------------------------- #
def car_and_bus(bus_strengths):
    """The car smokes on every frame, the bus with these strengths."""
    return [([CAR_ROW, BUS_ROW], [(*CAR_SMOKE, 0.9), *([(*BUS_SMOKE, p)] if p else [])]) for p in bus_strengths]


@pytest.mark.parametrize('helper_boxes', ['auto', 'off'])
def test_the_single_hits_of_another_vehicle_are_dropped(run, monkeypatch, tmp_path, helper_boxes):
    drawn, draw = [], P.draw_findings
    monkeypatch.setattr(P, 'draw_findings', lambda frame, vehicles, **k: (
        drawn.append(vehicles) or draw(frame, vehicles, **k)))
    frames = car_and_bus([0, 0, 0.9, 0, 0.3, 0.3, 0, 0])
    result = run(frames, smoke_helper_boxes=helper_boxes)
    assert set(smoking(result)) == {(0, 'car')} and result['total_smoke'] == 8
    assert result['smoke_persistence']['discarded_regions'] == 3
    assert result['total_vehicles'] == 16 and len(result['identified_vehicles']) == 2, 'the bus itself stays'
    assert files(tmp_path / 'out') == written(result), 'its mask files are gone'
    shown = {(v['name'], bool(v['smoke'])) for vehicles in drawn for v in vehicles}
    assert shown == {('Car 1', True), ('Bus', False)}

    before = run(frames, 'before', smoke_source='cver')
    assert set(smoking(before)) == {(0, 'car'), (1, 'bus')}, 'the other sources judge the clip'


def test_only_the_plate_of_a_vehicle_that_passes_is_read(run, plates):  # noqa: F811
    result = run(car_and_bus([0, 0, 0.9, 0, 0.3, 0.3, 0, 0]), plate_enabled=True)
    assert {e['vehicle_type']: e['plate']['status'] for e in result['identified_vehicles']} == {
        'car': 'read', 'bus': 'skipped'}
    assert len(plates.calls) == 1


def test_the_pictures_are_ranked_by_the_smoke_that_is_left(run):
    """The bus's one large region would come first; without it that frame shows no smoke at all."""
    car, small = (*CAR_ROW[:4], 0.5, CAR), (48, 96, 80, 112, 0.85)
    frames = [([car], [small])] * 8
    frames[5] = ([car, (*BUS_ROW[:4], 0.95, BUS)], [(176, 144, 304, 240, 0.9)])

    def pictures(result):
        return [Path(path).stem for path in result['annotated_frames']]

    both = run(frames, 'both', smoke_map_min_hits=1, smoke_map_min_run=1, smoke_map_min_fraction=0)
    assert pictures(both)[0] == 'frame_000005', 'the premise'
    result = run(frames)
    assert result['total_smoke'] == len(pictures(result)) == 7 and 'frame_000005' not in pictures(result)


def test_two_smoking_vehicles_both_keep_theirs(run):
    assert set(smoking(run(car_and_bus([0.85] * 8)))) == {(0, 'car'), (1, 'bus')}


TWICE = [(20, 40, 112, 120, 0.9, CAR), (24, 40, 116, 120, 0.6, TRUCK)]
ON_THE_CAR, ON_THE_TRUCK = (16, 96, 48, 128, 0.9), (96, 96, 128, 128, 0.9)


@pytest.mark.parametrize('mostly, then', [(ON_THE_CAR, ON_THE_TRUCK), (ON_THE_TRUCK, ON_THE_CAR)])
def test_the_second_box_on_a_smoking_vehicle_keeps_its_smoke(run, mostly, then):
    """The region lies more on one box, then more on the other, which alone falls short of the rule."""
    result = run([(TWICE, [mostly if i < 6 else then]) for i in range(8)])
    assert result['total_smoke'] == 8 and result['smoke_persistence']['confirmed_vehicles'] == 1
    assert len(result['identified_vehicles']) == 1, 'listed once, not once more as a clean vehicle'


def test_a_vehicle_that_fails_loses_the_smoke_of_both_its_boxes(run):
    hits = {2: [ON_THE_CAR], 3: [ON_THE_TRUCK]}
    result = run([([*TWICE, BUS_ROW], [(*BUS_SMOKE, 0.9), *hits.get(i, [])]) for i in range(8)])
    assert {kind for _track, kind in smoking(result)} == {'bus'}
    assert result['smoke_persistence']['discarded_regions'] == 2


def test_a_mask_file_used_by_two_vehicles_stays_for_the_one_that_passes(run, tmp_path):
    """On a skipped frame the bus next to the car carries the car's region over, with its file."""
    beside = (50, 40, 140, 120, 0.8, BUS)
    result = run([([CAR_ROW, beside], [(16, 96, 48, 128, 0.9)])] * 8, device='cpu', smoke_map_min_fraction=0.6)
    assert result['smoke_source']['smoke_map_stride'] == 2
    assert set(smoking(result)) == {(0, 'car')} and result['total_smoke'] == 8
    assert result['smoke_persistence']['discarded_regions'] == 4, 'the bus had carried it over'
    assert files(tmp_path / 'out') == written(result)


def test_an_error_while_looking_for_second_boxes_does_not_end_the_analysis(run, monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError('injected')

    monkeypatch.setattr(P, 'duplicate_tracks', broken)
    assert set(smoking(run(car_and_bus([0.9] + [0] * 7)))) == {(0, 'car')}


# --------------------------------------------------------------------------- #
# helper boxes
# --------------------------------------------------------------------------- #
def flickering(sure, unsure):
    """The car's box is above the vehicle threshold on even frames only; its smoke has these two strengths."""
    return [([(*CAR_ROW[:4], 0.2 if i % 2 else 0.9, CAR)], [(*CAR_SMOKE, unsure if i % 2 else sure)])
            for i in range(10)]


@pytest.mark.parametrize('unsure, alarm', [(0.6, False), (0.9, True)])
def test_a_helper_track_is_judged_on_all_its_evidence(run, unsure, alarm):
    """Five sure rows at 0.5 fail by themselves; with five unsure ones at 0.9 the six strongest reach 0.86."""
    result = run(flickering(0.5, unsure))
    assert run(flickering(0.5, unsure), 'off', smoke_helper_boxes='off')['total_smoke'] == 0
    assert result['total_smoke'] == (10 if alarm else 0)
    confirmed = result['smoke_persistence']['confirmed']
    assert [t['strength'] for t in confirmed] == ([pytest.approx(0.8618, abs=1e-4)] if alarm else [])
    assert set(smoking(result)) == ({(0, 'car')} if alarm else set())


@pytest.mark.parametrize('strength, alarm', [(0.6, False), (0.8, True)])
def test_a_vehicle_known_only_from_helper_boxes_needs_the_strength_too(run, strength, alarm):
    result = run([([(*CAR_ROW[:4], 0.2, CAR)], [(*CAR_SMOKE, strength)])] * 8)
    assert smoking(result) == ([(0, 'vehicle')] * 8 if alarm else [])


"""
The two further ways to an alarm in a video on the smoke map, and the lines they are held to.

* A short strong puff: enough hits, enough of them in a row, whatever share of the vehicle's
  frames they are (``smoke_map_puff_hits``, ``smoke_map_puff_run``).
* Smoke that no box owns counts on frames with a vehicle in view as well
  (``smoke_map_unowned_every_frame``).

Whole runs with scripted networks and the shipped numbers.
"""
import pytest

from mlcore import pipeline as P
from mlcore.config import MLConfig
from mlcore.smoke_unowned import UnownedSmoke
from mlcore.tracking import PersistenceRule, Track, track_is_persistent

from .test_smoke_before_helper_boxes import scripted_clip
from .test_smoke_map_gate import (  # noqa: F401  (fixtures)
    CAR_ROW,
    CAR_SMOKE,
    config,
    files,
    networks,
    no_environment_override,
    smoking,
    written,
)
from .test_smoke_map_rule import map_of

#: Smoke far from CAR_ROW: no box owns it.
LOOSE = (208, 96, 256, 128)
#: Well above the lines, and below them.
STRONG, FAINT = 0.95, 0.4


@pytest.fixture
def run(networks, monkeypatch, tmp_path):  # noqa: F811
    def analyse(frames, name='out', device='mps', **settings):
        networks(device=device, grid=map_of)
        clip = scripted_clip(monkeypatch, tmp_path, frames)
        return P.analyze_media(clip, tmp_path / name, config(**settings))

    return analyse


def car(pattern, strength=STRONG):
    """The car on every frame; ``x``: with smoke of this strength, ``.``: without."""
    return [([CAR_ROW], [(*CAR_SMOKE, strength)] if mark == 'x' else []) for mark in pattern]


#: The car with smoke on no frame of its own, and loose smoke beside it.
def beside(frames, strength=STRONG):
    return [([CAR_ROW], [(*LOOSE, strength)])] * frames


def unidentified(result):
    return [v for v in result['vehicles'] if v['vehicle_type'] == 'unidentified']


def test_the_shipped_numbers():
    cfg = MLConfig().validate()
    assert (cfg.smoke_map_puff_hits, cfg.smoke_map_puff_run, cfg.smoke_map_unowned_every_frame) == (6, 4, True)
    assert cfg.smoke_map_min_strength == cfg.smoke_map_unowned_min_strength == 0.70


def test_the_new_settings_are_read_and_sanitised():
    cfg = MLConfig.from_dict({'smoke_map_unowned_every_frame': '0', 'smoke_map_puff_hits': '-3',
                              'smoke_map_puff_run': '0'}).validate()
    assert cfg.smoke_map_unowned_every_frame is False
    assert (cfg.smoke_map_puff_hits, cfg.smoke_map_puff_run) == (0, 1)


# --------------------------------------------------------------------------- #
# short strong puffs
# --------------------------------------------------------------------------- #
PUFF_RULE = PersistenceRule(4, 3, 0.30, puff_hits=6, puff_run=4)


@pytest.mark.parametrize('pattern, passes', [
    ('.' * 20 + 'xxxx' + '.' * 20 + 'x' + '.' * 20 + 'x', True),        # six hits, four in a row
    ('.' * 20 + 'xxxx' + '.' * 40 + 'x', False),                        # five hits
    ('.' * 20 + 'xxx.xxx' + '.' * 40, False),                           # never four in a row
    ('xxxx' + '.' * 100 + 'xx', True),                                  # in the whole track: no window
], ids=['just enough', 'one hit too few', 'one in a row too few', 'far apart'])
def test_a_puff_needs_hits_and_a_run_but_no_share(pattern, passes):
    track = Track(0)
    for step, mark in enumerate(pattern):
        track.add(step, step, (0.5, STRONG) if mark == 'x' else None)
    assert track_is_persistent(track, *PUFF_RULE._replace(window_rows=30)) is passes
    assert not track_is_persistent(track, *PUFF_RULE._replace(window_rows=30, puff_hits=0)), 'the usual way does not'


def test_a_puff_has_to_be_as_strong_as_anything_else():
    track = Track(0)
    for step, mark in enumerate('.' * 20 + 'xxxxxx' + '.' * 20):
        track.add(step, step, (0.5, FAINT) if mark == 'x' else None)
    assert track_is_persistent(track, *PUFF_RULE)
    assert not track_is_persistent(track, *PUFF_RULE._replace(min_strength=0.7, strength_frames=6))


def test_a_rule_without_puffs_says_nothing_of_them():
    assert PersistenceRule(4, 3, 0.3).as_dict() == {'min_hits': 4, 'min_run': 3, 'min_fraction': 0.3}
    assert PersistenceRule(4, 3, 0.3, puff_run=4).as_dict() == PersistenceRule(4, 3, 0.3).as_dict()
    assert PUFF_RULE.as_dict() == {'min_hits': 4, 'min_run': 3, 'min_fraction': 0.3, 'puff_hits': 6, 'puff_run': 4}


@pytest.mark.parametrize('pattern, chosen, alarm', [
    ('.' * 20 + 'xxxx' + '.' * 10 + 'x' + '.' * 10 + 'x', {}, True),
    ('.' * 20 + 'xxxx' + '.' * 10 + 'x' + '.' * 11, {}, False),
    ('.' * 20 + 'xxx' + '.' * 10 + 'xxx' + '.' * 10, {}, False),
    ('.' * 20 + 'xxxx' + '.' * 10 + 'x' + '.' * 10 + 'x', {'smoke_map_puff_hits': 0}, False),
], ids=['just enough', 'one hit too few', 'one in a row too few', 'puffs off'])
def test_a_short_puff_of_a_car(run, pattern, chosen, alarm):
    result = run(car(pattern), **chosen)
    assert bool(result['total_smoke']) is alarm
    rule = result['smoke_persistence']['rule']
    assert (rule.get('puff_hits'), rule.get('puff_run')) == ((None, None) if chosen else (6, 4))
    assert [t['strength'] for t in result['smoke_persistence']['confirmed']] == (
        [pytest.approx(STRONG)] if alarm else [])


def test_smoke_without_a_vehicle_has_no_puff_way():
    cfg = MLConfig().validate()
    rule = P._unowned_smoke(cfg, P._SmokeGate(P.SMOKE_STATUS_MAP, ''), 30.0).rule
    assert (rule.min_hits, rule.min_run, rule.puff_hits, rule.puff_run) == (4, 3, 0, 0)
    assert UnownedSmoke(PUFF_RULE, 12).rule.puff_hits == 0


# --------------------------------------------------------------------------- #
# smoke that no box owns, beside a vehicle
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('device', ['mps', 'cpu'], ids=['every map', 'every other map'])
def test_loose_smoke_counts_beside_a_vehicle(run, tmp_path, device):
    result = run(beside(8), device=device)
    assert [v['frame_number'] for v in unidentified(result)] == list(range(8))
    assert result['total_smoke'] == 8 and result['total_vehicles'] == 8
    assert smoking(result) == [(None, 'unidentified')] * 8
    assert result['smoke_persistence']['unidentified']['rows_reported'] == 8
    assert result['smoke_persistence']['confirmed'] == []
    assert len(set(result['annotated_frames'])) == len(result['annotated_frames']) == 8
    assert files(tmp_path / 'out') == written(result)


@pytest.mark.parametrize('device', ['mps', 'cpu'], ids=['every map', 'every other map'])
def test_switched_off_it_does_not(run, device):
    result = run(beside(8), device=device, smoke_map_unowned_every_frame=False)
    assert unidentified(result) == [] and result['total_smoke'] == 0


def test_a_skipped_frame_takes_over_from_the_frame_before_whatever_is_in_view(run):
    """Only the maps of frames 0, 2, 4, ... are made; the car comes into view on the others."""
    frames = [([], [(*LOOSE, STRONG)]), ([CAR_ROW], [(*LOOSE, STRONG)])] * 4
    assert len(unidentified(run(frames, device='cpu'))) == 8


@pytest.mark.parametrize('frames, found', [(4, 4), (3, 0)], ids=['just enough', 'one too few'])
def test_it_needs_the_hits_of_any_loose_smoke(run, frames, found):
    assert len(unidentified(run(beside(frames) + [([CAR_ROW], [])] * 4))) == found


def test_what_the_vehicle_owns_is_not_loose(run):
    result = run(car('x' * 8, strength=FAINT))
    assert result['total_smoke'] == 0 and result['smoke_persistence']['unidentified']['strength'] is None


def test_beside_a_vehicle_that_smokes_it_is_not_reported(run):
    frames = [([CAR_ROW], [(*CAR_SMOKE, STRONG), (*LOOSE, STRONG)])] * 8
    assert smoking(run(frames)) == [(0, 'car')] * 8


def test_a_long_video_keeps_no_more_pictures(run, monkeypatch, tmp_path):
    kept, add = [], UnownedSmoke.add

    def spy(self, *args):
        add(self, *args)
        kept.append(len(self._pictures))

    monkeypatch.setattr(UnownedSmoke, 'add', spy)
    result = run(beside(150))
    assert max(kept) == P.MAX_ANNOTATED_FRAMES and len(kept) == 150
    assert len(unidentified(result)) == 150
    assert len(set(result['annotated_frames'])) == len(result['annotated_frames']) == P.MAX_ANNOTATED_FRAMES
    assert files(tmp_path / 'out') == written(result)


# --------------------------------------------------------------------------- #
# the lines and the slider
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('mask', [0.25, 0.75], ids=['most sensitive', 'strictest'])
@pytest.mark.parametrize('line', ['smoke_map_min_strength', 'smoke_map_unowned_min_strength',
                                  'smoke_motion_min_strength', 'smoke_motion_unowned_min_strength'])
def test_the_ends_of_the_slider_leave_a_line_that_means_something(mask, line):
    cfg = MLConfig(mask_threshold=mask).validate()
    assert cfg.smoke_map_region_threshold < cfg.moved_by_sensitivity(getattr(cfg, line)) < 0.99

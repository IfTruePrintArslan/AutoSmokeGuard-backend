"""
The two thresholds an admin or an API client can set, and what they do to the smoke map.

* The sensitivity (``mask_threshold``; the 0-100 slider of the upload page) moves the strength
  smoke must have, in photos and videos, with a vehicle and without.  At 0.5 nothing moves.
* The vehicle threshold (``conf_threshold``) decides which vehicles are listed.  Above its
  default a smoking vehicle below it is still found, under its own type, and a vehicle that
  is in view still says whose smoke it is.
"""
import math

import pytest

from analysis import services
from mlcore import pipeline as P
from mlcore.config import MLConfig
from mlcore.tracking import mean_strength

from .test_smoke_before_helper_boxes import CAR, TRUCK, ScriptedNetworks
from .test_smoke_map_gate import (  # noqa: F401  (fixtures)
    CAR_ROW,
    CAR_SMOKE,
    TRUCK_SMOKE,
    files,
    networks,
    no_environment_override,
    run_photo,
    smoking,
    written,
)
from .test_smoke_map_rule import car_smoke, map_of, run  # noqa: F401  (fixture)

THRESHOLDS = ('smoke_map_min_strength', 'smoke_map_unowned_min_strength', 'smoke_map_photo_confirm_threshold',
              'smoke_map_photo_unowned_threshold')


def logit(p):
    return math.log(p / (1 - p))


# --------------------------------------------------------------------------- #
# the sensitivity
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('strength, low, strict', [
    (0.85, 0.6538, 0.9444), (0.90, 0.75, 0.9643), (0.44, 0.2075, 0.7021), (0.60, 0.3333, 0.8182)])
def test_a_threshold_moves_by_the_logit_of_the_setting(strength, low, strict):
    assert MLConfig(mask_threshold=0.25).moved_by_sensitivity(strength) == pytest.approx(low, abs=1e-4)
    assert MLConfig(mask_threshold=0.75).moved_by_sensitivity(strength) == pytest.approx(strict, abs=1e-4)
    for mask in (0.05, 0.3, 0.6, 0.95):
        moved = MLConfig(mask_threshold=mask).moved_by_sensitivity(strength)
        assert logit(moved) == pytest.approx(logit(strength) + logit(mask))


def test_in_the_middle_every_bit_stays_and_never_stays_never():
    for step in range(1000):
        assert MLConfig(mask_threshold=0.5).moved_by_sensitivity(step / 1000) == step / 1000
    for mask in (0.01, 0.25, 0.75, 0.99):
        assert MLConfig(mask_threshold=mask).moved_by_sensitivity(0.0) == 0.0
        assert 0 < MLConfig(mask_threshold=mask).moved_by_sensitivity(0.999) < 1


def asked_of(cfg, motion=None):
    """The thresholds a run with *cfg* works with: ``(those that move, those that do not)``."""
    gate = P._SmokeGate(P.SMOKE_STATUS_MAP, '', motion=motion)
    rule, photo, video = P._persistence_rule(cfg, gate), cfg.smoke_map_regions(True), cfg.smoke_map_regions(False)
    lone = P._unowned_smoke(cfg, gate, 15.0).rule
    return ((rule.min_strength, lone.min_strength, photo.confirm_threshold, photo.unowned_threshold),
            (rule._replace(min_strength=0), lone._replace(min_strength=0),
             photo._replace(confirm_threshold=0, unowned_threshold=0), video))


@pytest.mark.parametrize('mask', [0.25, 0.75])
def test_it_moves_the_four_strengths_and_nothing_else(mask):
    middle, moved = MLConfig().validate(), MLConfig(mask_threshold=mask).validate().validate()
    assert asked_of(middle)[0] == tuple(getattr(MLConfig, name) for name in THRESHOLDS)
    assert asked_of(moved)[0] == tuple(moved.moved_by_sensitivity(getattr(MLConfig, name)) for name in THRESHOLDS)
    assert asked_of(moved)[1] == asked_of(middle)[1], 'region thresholds and counts of frames'
    assert [getattr(moved, name) for name in THRESHOLDS] == [getattr(middle, name) for name in THRESHOLDS]


@pytest.mark.parametrize('mask', [0.25, 0.5, 0.75])
def test_it_moves_the_lines_of_a_map_corrected_by_the_motion_reader_alike(mask):
    cfg = MLConfig(mask_threshold=mask).validate()
    (owned, unowned, *photos), rest = asked_of(cfg, motion='a reader')
    assert (owned, unowned) == tuple(cfg.moved_by_sensitivity(line) for line in (
        MLConfig.smoke_motion_min_strength, MLConfig.smoke_motion_unowned_min_strength))
    plain = asked_of(cfg)
    assert (tuple(photos), rest) == (plain[0][2:], plain[1]), 'nothing else is different'


#: Strength of the smoke, and from which end of the slider on it is an alarm.
SMOKE = [(0.70, 'low'), (0.90, 'middle'), (0.96, 'strict'), (0.60, None)]
SLIDER = {'low': 0.25, 'middle': 0.5, 'strict': 0.75}


@pytest.mark.parametrize('position', SLIDER)
@pytest.mark.parametrize('strength, up_to', SMOKE)
def test_a_smoking_car_in_a_video(run, tmp_path, position, strength, up_to):  # noqa: F811
    result = run(car_smoke(*[strength] * 8), mask_threshold=SLIDER[position], smoke_map_min_strength=0.85)
    alarm = up_to is not None and list(SLIDER).index(position) <= list(SLIDER).index(up_to)
    assert (result['total_smoke'], result['total_vehicles']) == (8 if alarm else 0, 8)
    assert files(tmp_path / 'out') == written(result)


@pytest.mark.parametrize('position, alarm', [('low', True), ('middle', False), ('strict', False)])
def test_smoke_without_a_vehicle_in_a_video(run, position, alarm):  # noqa: F811
    result = run([([], [(*CAR_SMOKE, 0.8)])] * 8, mask_threshold=SLIDER[position], smoke_map_unowned_min_strength=0.9)
    assert smoking(result) == ([(None, 'unidentified')] * 8 if alarm else [])


@pytest.mark.parametrize('position, car, lone', [('low', True, True), ('middle', True, False),
                                                 ('strict', False, False)])
def test_photos(networks, monkeypatch, tmp_path, position, car, lone):  # noqa: F811
    monkeypatch.setattr(P.VehicleDetector, '_ensure_model', lambda self: ScriptedNetworks())
    networks(grid=map_of)
    settings = {'mask_threshold': SLIDER[position], 'smoke_map_photo_confirm_threshold': 0.44,
                'smoke_map_photo_unowned_threshold': 0.60}
    owned = run_photo(tmp_path, ([CAR_ROW], [(*CAR_SMOKE, 0.55)]), 'owned', **settings)
    assert smoking(owned) == ([(0, 'car')] if car else [])
    alone = run_photo(tmp_path, ([], [(*CAR_SMOKE, 0.55)]), 'alone', **settings)
    assert smoking(alone) == ([(None, 'unidentified')] if lone else [])


@pytest.mark.django_db
@pytest.mark.parametrize('sensitivity, mask, odds', [(0, 0.25, 1 / 3), (50, 0.5, 1), (100, 0.75, 3), (None, 0.5, 1)])
def test_the_slider_reaches_the_rule_and_leaves_the_vehicle_threshold_alone(settings_row, sensitivity, mask, odds):
    settings_row.confidence_threshold = 0.4
    settings_row.save()
    snapshot = services.build_settings_snapshot(
        overrides={} if sensitivity is None else {'sensitivity': sensitivity})
    cfg = services.build_ml_config(snapshot).validate()
    assert (cfg.mask_threshold, cfg.conf_threshold) == (mask, 0.4)
    assert logit(asked_of(cfg)[0][0]) == pytest.approx(logit(MLConfig().smoke_map_min_strength) + math.log(odds))
    both = services.build_settings_snapshot(overrides={'sensitivity': 100, 'confidence_threshold': 0.6})
    assert (both['smoke_mask_threshold'], both['confidence_threshold']) == (0.75, 0.6), 'an API client may send both'


# --------------------------------------------------------------------------- #
# a stricter vehicle threshold
# --------------------------------------------------------------------------- #
def car(confidence, *smoke, box=CAR_ROW[:4], kind=CAR):
    return [(*box, confidence, kind)], [(*blob, 0.9) for blob in smoke]


BESIDE = TRUCK_SMOKE        # smoke that is too far from the car to be its own


@pytest.mark.parametrize('threshold', [0.35, 0.50, 0.75])
@pytest.mark.parametrize('confidence, kind', [(0.9, 'car'), (0.6, 'car'), (0.45, 'car'), (0.2, 'vehicle')])
def test_a_smoking_vehicle_is_found_and_named(run, tmp_path, threshold, confidence, kind):  # noqa: F811
    result = run([car(confidence, CAR_SMOKE)] * 8, conf_threshold=threshold)
    assert smoking(result) == [(0, kind)] * 8 and result['total_vehicles'] == 8
    assert [v['vehicle_type'] for v in result['identified_vehicles']] == [kind]
    assert files(tmp_path / 'out') == written(result)


@pytest.mark.parametrize('threshold, listed', [(0.35, 8), (0.50, 8), (0.65, 0)])
def test_a_clean_one_is_listed_only_from_the_threshold_on(run, threshold, listed):  # noqa: F811
    result = run([car(0.6)] * 8, conf_threshold=threshold)
    assert (result['total_vehicles'], result['total_smoke']) == (listed, 0)


@pytest.mark.parametrize('sure, kind', [(4, 'truck'), (3, 'vehicle')])
def test_its_type_counts_where_the_default_would_have_kept_the_box(run, sure, kind):  # noqa: F811
    """On *sure* of the eight frames the box has 0.6, on the others 0.2; the vehicle threshold is 0.75."""
    frames = [car(0.6 if i < sure else 0.2, CAR_SMOKE, kind=TRUCK) for i in range(8)]
    assert set(smoking(run(frames, conf_threshold=0.75))) == {(0, kind)}


@pytest.mark.parametrize('helpers', ['auto', 'off'])
@pytest.mark.parametrize('threshold', [0.35, 0.75])
@pytest.mark.parametrize('confidence, in_view', [(0.8, True), (0.6, True), (0.36, True), (0.34, False), (None, False)])
def test_loose_smoke_beside_a_vehicle_in_view(run, helpers, threshold, confidence, in_view):  # noqa: F811
    """Where only frames without a vehicle count: a box from 0.35 on is a vehicle in view, listed or not."""
    boxes = [] if confidence is None else car(confidence)[0]
    result = run([(boxes, [(*BESIDE, 0.95)])] * 8, conf_threshold=threshold, smoke_helper_boxes=helpers,
                 smoke_map_unowned_every_frame=False)
    assert smoking(result) == ([] if in_view else [(None, 'unidentified')] * 8)
    assert result['total_vehicles'] == (8 if confidence and confidence >= threshold else 0)


@pytest.mark.parametrize('chosen, asked', [
    ({}, [0.15]), ({'smoke_helper_boxes': 'off'}, [0.35]), ({'conf_threshold': 0.75}, [0.15]),
    ({'conf_threshold': 0.75, 'smoke_helper_boxes': 'off'}, [0.75]),
    ({'conf_threshold': 0.75, 'smoke_helper_boxes': 'off', 'smoke_map_unowned_every_frame': False}, [0.35]),
    ({'conf_threshold': 0.75, 'smoke_helper_boxes': 'off', 'smoke_map_unowned_min_strength': 0}, [0.75])])
def test_the_detector_is_asked_once_a_frame_and_no_lower_than_needed(run, monkeypatch, chosen, asked):  # noqa: F811
    seen, scored = [], P.VehicleDetector._scored

    def spy(self, frame, conf):
        seen.append(self.config.conf_threshold if conf is None else conf)
        return scored(self, frame, conf)

    monkeypatch.setattr(P.VehicleDetector, '_scored', spy)
    run([car(0.9, CAR_SMOKE)] * 6, **chosen)
    assert seen == asked * 6


def test_a_photo_at_a_stricter_threshold(networks, monkeypatch, tmp_path):  # noqa: F811
    monkeypatch.setattr(P.VehicleDetector, '_ensure_model', lambda self: ScriptedNetworks())
    networks(grid=map_of)
    result = run_photo(tmp_path, car(0.6, CAR_SMOKE), conf_threshold=0.75)
    assert smoking(result) == [(0, 'car')] and files(tmp_path / 'out') == written(result)


def test_the_mean_of_the_strengths_is_the_one_that_is_compared(run):  # noqa: F811
    """The strength in the result and the moved threshold are in the same unit."""
    result = run(car_smoke(*[0.95] * 8), mask_threshold=0.75, smoke_map_min_strength=0.85)
    (confirmed,), rule = result['smoke_persistence']['confirmed'], result['smoke_persistence']['rule']
    assert confirmed['strength'] == pytest.approx(mean_strength([0.95] * 6, 6))
    assert rule['min_strength'] == pytest.approx(0.9444, abs=1e-4) and confirmed['strength'] >= rule['min_strength']

"""
The severity score of a smoke map region (``mlcore.intensity.map_severity_score``): how dense the smoke is
and how large, in the picture or beside its vehicle.  The other smoke sources keep ``severity_score``
(test_severity_score.py).
"""
import numpy as np
import pytest

from mlcore import intensity as I
from mlcore.intensity import map_severity_score

FRAME = (1000, 1000)


def car(share, confidence=0.5):
    """A vehicle whose box is this part of the picture."""
    return {'bbox': {'x': 0, 'y': 0, 'w': 1000, 'h': share * 1000}, 'confidence': confidence}


def score(share, density, vehicle=0.0):
    """*share* and *vehicle*: smoke and vehicle box as parts of the picture; no vehicle at 0."""
    return map_severity_score({'mask_pixels': share * 1e6, 'mean_opacity': density}, car(vehicle) if vehicle else None,
                              FRAME)


def band(value):
    return I.classify_severity(value, I.DEFAULT_SEVERITY_LOW_MAX, I.DEFAULT_SEVERITY_MODERATE_MAX)


def test_the_ends_of_the_scale():
    for nothing in ({}, None, {'mask_pixels': 0, 'mean_opacity': 0.9}):
        assert map_severity_score(nothing, car(0.2), FRAME) == 0
    assert score(1, 1, vehicle=0.5) == 1 and score(0.001, 0.3) == 0


@pytest.mark.parametrize('vehicle', [0, 0.02, 0.2])
def test_more_smoke_and_denser_smoke_never_score_lower(vehicle):
    for density in (0.4, 0.6, 0.8, 0.95):
        scores = [score(share, density, vehicle) for share in (0.001, 0.003, 0.01, 0.03, 0.1, 0.25, 0.5, 0.9)]
        assert scores == sorted(scores) and scores[0] < scores[-1]
    for share in (0.005, 0.05, 0.3):
        scores = [score(share, density, vehicle) for density in (0.35, 0.5, 0.65, 0.8, 0.95)]
        assert scores == sorted(scores) and scores[0] < scores[-1]


@pytest.mark.parametrize('at, start, end', [
    (lambda density: score(0.9, density), 0.35, 0.90),
    (lambda share: score(share, 0.9), 0.003, 0.25),
    (lambda times: score(0.002 * times, 0.9, vehicle=0.002), 0.05, 2.0),        # small in the picture
], ids=['density', 'share of the picture', 'times the vehicle box'])
def test_each_measurement_counts_between_its_two_ends(at, start, end):
    assert at(0.9 * start) == at(start) == 0 < at(1.1 * start)
    assert at(0.9 * end) < at(end) == at(1.1 * end)


def test_a_cloud_counts_beside_its_vehicle_or_in_the_picture_whichever_is_more():
    assert score(0.01, 0.85, vehicle=0.01) > score(0.01, 0.85, vehicle=0.1) >= score(0.01, 0.85)
    assert score(0.2, 0.85, vehicle=0.9) == score(0.2, 0.85), 'beside a large box the picture counts'


@pytest.mark.parametrize('share, density, vehicle, expected', [
    (0.9, 0.60, 0.4, 'moderate'),           # a faint veil over a close-up
    (0.9, 0.90, 0.4, 'high'),
    (0.012, 0.88, 0.006, 'high'),           # dense smoke of a truck far away
    (0.012, 0.88, 0, 'low'),                # as large in the picture, with nothing beside it
    (0.004, 0.55, 0.06, 'low')])
def test_the_bands(share, density, vehicle, expected):
    assert band(score(share, density, vehicle)) == expected


def test_the_grades_part_on_the_default_band_edges():
    low, high = np.log(I.MAP_PICTURE_SHARE_RANGE)
    for cut, edge in zip(I.MAP_CUTS, (I.DEFAULT_SEVERITY_LOW_MAX, I.DEFAULT_SEVERITY_MODERATE_MAX)):
        size = cut ** (1 / (1 - I.MAP_STRENGTH_POWER))              # the raw score of the densest smoke is the cut
        assert score(np.exp(low + size * (high - low)), 1.0) == pytest.approx(edge, abs=1e-5)


def test_the_vehicle_s_confidence_plays_no_part():
    smoke = {'mask_pixels': 2e5, 'mean_opacity': 0.9}
    assert map_severity_score(smoke, car(0.1, 0.1), FRAME) == map_severity_score(smoke, car(0.1, 0.99), FRAME)


@pytest.mark.parametrize('nobody', [None, {}, {'confidence': 0.3}, {'bbox': None}, {'bbox': {'w': 0, 'h': 5}}])
def test_smoke_without_a_vehicle_is_measured_against_the_picture(nobody):
    smoke = {'mask_pixels': 2e5, 'mean_opacity': 0.9}
    assert map_severity_score(smoke, nobody, FRAME) == score(0.2, 0.9) > 0.5


def test_without_a_frame_the_vehicle_s_box_is_enough():
    smoke = {'mask_pixels': 2e5, 'mean_opacity': 0.9}
    assert map_severity_score(smoke, car(0.1), None) == map_severity_score(smoke, car(0.1), FRAME)
    assert map_severity_score(smoke, None, None) == 0

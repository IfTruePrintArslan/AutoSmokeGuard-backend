"""
The severity score of a vehicle's smoke on the smoke map (``mlcore.intensity.map_severity_score``): how
large the smoke is, in the picture and beside its vehicle, and how dense.  The other smoke sources keep
``severity_score`` (test_severity_score.py).
"""
import numpy as np
import pytest

from mlcore import intensity as I
from mlcore.intensity import map_severity_score

FRAME = (1000, 1000)
SHARES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.25, 0.5, 0.9)
DENSITIES = (0.2, 0.35, 0.5, 0.65, 0.8, 0.95)


def car(share, confidence=0.5):
    """A vehicle whose box is this part of the picture."""
    return {'bbox': {'x': 0, 'y': 0, 'w': 1000, 'h': share * 1000}, 'confidence': confidence}


def score(share, density, vehicle=0.0):
    """*share* and *vehicle*: smoke and vehicle box as parts of the picture; no vehicle at 0."""
    return map_severity_score({'mask_pixels': share * 1e6, 'mean_opacity': density}, car(vehicle) if vehicle else None,
                              FRAME)


def band(value):
    return I.classify_severity(value, I.DEFAULT_SEVERITY_LOW_MAX, I.DEFAULT_SEVERITY_MODERATE_MAX)


def test_only_no_smoke_scores_0():
    for nothing in ({}, None, {'mask_pixels': 0, 'mean_opacity': 0.9}):
        assert map_severity_score(nothing, car(0.2), FRAME) == 0
    for vehicle in (0, 0.001, 0.3, 1):
        assert min(score(share, density, vehicle) for share in (1e-6, *SHARES) for density in (0, *DENSITIES)) >= 0.02


def test_the_ends_of_the_scale():
    assert score(1, 1, vehicle=0.5) == 1
    assert score(0.95, 0.93, vehicle=0.3) >= 0.95, 'thick smoke that fills the picture'
    assert 0.05 <= score(0.004, 0.55, vehicle=0.06) <= 0.15, 'a small faint puff'


@pytest.mark.parametrize('vehicle', [0, 0.02, 0.2])
def test_more_smoke_and_denser_smoke_score_higher(vehicle):
    def rises(scores):
        return all(a < b or b == 1 for a, b in zip(scores, scores[1:]))

    for density in (0.25, 0.4, 0.6, 0.8, 0.92):
        assert rises([score(share, density, vehicle) for share in SHARES])
    for share in (0.002, 0.005, 0.05, 0.3):
        assert rises([score(share, density, vehicle) for density in DENSITIES])


def test_above_a_fifth_of_the_picture_the_size_counts_less():
    knee = I.MAP_SHARE_KNEE     # at this density all three lie on the same stretch of MAP_SCALE
    assert score(knee, 0.6) - score(knee / 2, 0.6) > 2 * (score(2 * knee, 0.6) - score(knee, 0.6)) > 0
    assert score(knee * 1.001, 0.9) == pytest.approx(score(knee * 0.999, 0.9), abs=1e-3), 'no jump'


def test_the_same_cloud_counts_more_beside_a_small_vehicle():
    assert score(0.01, 0.85, vehicle=0.01) > score(0.01, 0.85, vehicle=0.1) > score(0.01, 0.85, vehicle=0.9)
    most = 0.2 / I.MAP_RATIO_MAX
    assert score(0.2, 0.8, vehicle=most) == score(0.2, 0.8, vehicle=most / 50) > score(0.2, 0.8, vehicle=2 * most), \
        'a box this small beside the cloud is mostly that of another vehicle'


@pytest.mark.parametrize('share, density, vehicle, expected', [
    (0.9, 0.45, 0.4, 'moderate'),           # a veil over a close-up that the map is unsure of
    (0.9, 0.90, 0.4, 'high'),
    (0.02, 0.95, 0.01, 'moderate'),         # dense smoke of a truck far away
    (0.02, 0.95, 0, 'low'),                 # as large in the picture, with nothing beside it
    (0.06, 0.90, 0.001, 'moderate'),        # sixty times as large as the box: counts as four times
    (0.004, 0.55, 0.06, 'low')])
def test_the_bands(share, density, vehicle, expected):
    assert band(score(share, density, vehicle)) == expected


def test_the_scale_rises_and_has_the_default_band_edges_on_it():
    raw, value = zip(*I.MAP_SCALE)
    assert list(raw) == sorted(set(raw)) and list(value) == sorted(set(value))
    assert {I.DEFAULT_SEVERITY_LOW_MAX, I.DEFAULT_SEVERITY_MODERATE_MAX} <= set(value)
    for at, expected in I.MAP_SCALE:
        # the density that gives this raw score where smoke and box both take MAP_SHARE_KNEE of the picture
        density = 1 / (1 + np.exp((np.log(I.MAP_SHARE_KNEE) - at) / I.MAP_ODDS_POWER))
        if 0.01 < density < 0.99:
            assert score(I.MAP_SHARE_KNEE, density, vehicle=I.MAP_SHARE_KNEE) == pytest.approx(expected, abs=1e-5)


def test_the_vehicle_s_confidence_plays_no_part():
    smoke = {'mask_pixels': 2e5, 'mean_opacity': 0.9}
    assert map_severity_score(smoke, car(0.1, 0.1), FRAME) == map_severity_score(smoke, car(0.1, 0.99), FRAME)


@pytest.mark.parametrize('nobody', [None, {}, {'confidence': 0.3}, {'bbox': None}, {'bbox': {'w': 0, 'h': 5}}])
def test_smoke_without_a_vehicle_is_measured_as_beside_one_of_the_usual_size(nobody):
    smoke = {'mask_pixels': 2e5, 'mean_opacity': 0.9}
    assert map_severity_score(smoke, nobody, FRAME) == score(0.2, 0.9, vehicle=I.MAP_USUAL_VEHICLE_SHARE) > 0.5


def test_without_a_frame_the_vehicle_s_box_is_enough():
    smoke, usual = {'mask_pixels': 2e5, 'mean_opacity': 0.9}, car(I.MAP_USUAL_VEHICLE_SHARE)
    assert map_severity_score(smoke, usual, None) == map_severity_score(smoke, usual, FRAME)
    assert map_severity_score(smoke, None, None) == 0

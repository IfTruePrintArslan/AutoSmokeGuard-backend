"""
One box a vehicle: the detector suppresses doubles per type only, so it can give one vehicle
as a car and as a truck.  Of two boxes that overlap this much the surer one stays.
"""
import numpy as np
import pytest

from mlcore.config import MLConfig
from mlcore.detector import VEHICLE_DUPLICATE_IOU, VehicleDetector

from .test_smoke_before_helper_boxes import BUS, CAR, TRUCK, ScriptedYolo

FRAME = np.zeros((200, 300, 3), np.uint8)
A = (0, 0, 100, 100)
B = (10, 0, 110, 100)      # 0.82 with A
C = (20, 0, 120, 100)      # 0.82 with B, 0.67 with A


def detector(rows, monkeypatch, conf_threshold=0.35):
    monkeypatch.setattr(VehicleDetector, '_ensure_model', lambda self: ScriptedYolo(rows))
    return VehicleDetector(MLConfig(device='cpu', conf_threshold=conf_threshold))


def kinds(boxes):
    return [(box['vehicle_type'], box['confidence']) for box in boxes]


@pytest.mark.parametrize('rows', [
    [(*A, 0.9, CAR), (*A, 0.6, TRUCK)],
    [(*A, 0.6, TRUCK), (*A, 0.9, CAR)],
], ids=['surer first', 'surer last'])
def test_two_types_on_one_place_are_one_vehicle(monkeypatch, rows):
    assert kinds(detector(rows, monkeypatch).detect(FRAME)) == [('car', 0.9)]


@pytest.mark.parametrize('height, vehicles', [(80, 1), (79, 2)])
def test_from_an_overlap_of_point_eight_on(monkeypatch, height, vehicles):
    assert VEHICLE_DUPLICATE_IOU == 0.8
    rows = [(*A, 0.9, CAR), (0, 0, 100, height, 0.6, TRUCK)]
    assert len(detector(rows, monkeypatch).detect(FRAME)) == vehicles


def test_a_chain_is_judged_against_the_boxes_that_stay(monkeypatch):
    """B goes with A.  C overlaps B as much, but B is gone and A is not close enough."""
    found = detector([(*A, 0.9, CAR), (*B, 0.8, TRUCK), (*C, 0.7, BUS)], monkeypatch).detect(FRAME)
    assert kinds(found) == [('car', 0.9), ('bus', 0.7)]


def test_the_order_stays_by_confidence(monkeypatch):
    rows = [(150, 0, 250, 90, 0.7, BUS), (*A, 0.9, CAR), (*A, 0.8, TRUCK), (0, 120, 90, 190, 0.5, CAR)]
    assert kinds(detector(rows, monkeypatch).detect(FRAME)) == [('car', 0.9), ('bus', 0.7), ('car', 0.5)]


def test_a_dropped_box_does_not_come_back_with_the_helpers(monkeypatch):
    """One unsure box doubles the box that goes, not quite the one that stays; two others double each other."""
    rows = [(*A, 0.9, CAR), (*B, 0.6, TRUCK), (*C, 0.2, BUS),
            (150, 0, 250, 90, 0.3, CAR), (150, 0, 250, 90, 0.2, TRUCK)]
    vehicles, helpers = detector(rows, monkeypatch).detect_with_helpers(FRAME, 0.15)
    assert kinds(vehicles) == [('car', 0.9)]
    assert kinds(helpers) == [('car', 0.3)]
    assert vehicles == detector(rows, monkeypatch).detect(FRAME)


def test_a_box_a_strict_threshold_leaves_out_stays_out_of_the_vehicles_it_doubles(monkeypatch):
    rows = [(*A, 0.9, CAR), (*A, 0.5, TRUCK)]
    vehicles, helpers = detector(rows, monkeypatch, conf_threshold=0.75).detect_with_helpers(FRAME, 0.15)
    assert (kinds(vehicles), helpers) == ([('car', 0.9)], [])

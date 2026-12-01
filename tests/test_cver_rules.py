"""The rules of the video smoke source (``mlcore.smoke_cver``), one at a time.

The source finds smoke regions with DB-Net (16x16-block probabilities), gives
each region to at most one vehicle and keeps it only when the SmokeUNet agrees
inside the region.  These tests pin every step of that rule on hand-built block
grids and boxes; ``test_cver_parity.py`` checks the whole chain against the
evaluation's offline replay on real frames.

No network weights are needed: the DB-Net grid and the SmokeUNet output are
injected.
"""
import numpy as np
import pytest
import torch

from mlcore.config import MLConfig
from mlcore.smoke_cver import (
    CVerSource,
    assign_regions,
    block_regions,
    iou,
    resolve_stride,
)

# A 10x10 block grid on a 160x160 frame: one block = 16x16 px.
GRID_SHAPE = (10, 10)
FRAME = 160


def grid_with(*blocks, value=0.9):
    grid = np.zeros(GRID_SHAPE, np.float32)
    for r, c in blocks:
        grid[r, c] = value
    return grid


def regions_of(*blocks):
    return block_regions(grid_with(*blocks), 0.4, 2, FRAME, FRAME)


def det(x0, y0, x1, y1, conf=0.9):
    return {'bbox': {'x': x0, 'y': y0, 'w': x1 - x0, 'h': y1 - y0},
            'vehicle_type': 'truck', 'confidence': conf}


# --------------------------------------------------------------------------- #
# configuration: the evaluated operating point is what ships
# --------------------------------------------------------------------------- #
def test_shipped_operating_point_is_the_evaluated_one(monkeypatch):
    for name in ('ASG_SMOKE_SOURCE', 'ASG_DBNET_STRIDE', 'ASG_DBNET_WEIGHTS'):
        monkeypatch.delenv(name, raising=False)
    cfg = MLConfig().validate()
    assert cfg.smoke_source == 'cver'
    assert cfg.dbnet_stride == 'auto'
    assert (cfg.cver_block_threshold, cfg.cver_min_blocks, cfg.cver_match_distance_px) == (0.4, 2, 150.0)
    assert (cfg.cver_above_rise, cfg.cver_above_side) == (1.0, 0.25)
    assert (cfg.cver_confirm_min_pixels, cfg.cver_confirm_min_prob) == (1, 0.5)
    assert cfg.cver_carry_iou == 0.3


def test_environment_overrides_and_bad_values(monkeypatch):
    monkeypatch.setenv('ASG_SMOKE_SOURCE', 'unet')
    monkeypatch.setenv('ASG_DBNET_STRIDE', '1')
    cfg = MLConfig().validate()
    assert cfg.smoke_source == 'unet' and cfg.dbnet_stride == '1'

    monkeypatch.delenv('ASG_SMOKE_SOURCE')
    monkeypatch.setenv('ASG_DBNET_STRIDE', 'every-third')
    cfg = MLConfig(smoke_source='nonsense').validate()
    assert cfg.smoke_source == 'cver' and cfg.dbnet_stride == 'auto'


# --------------------------------------------------------------------------- #
# stride: every sampled frame on a GPU, every other one on CPU
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('device, expected', [
    ('cpu', 2), ('mps', 1), ('cuda', 1), ('cuda:0', 1),
    (torch.device('cpu'), 2), (torch.device('mps'), 1),
])
def test_auto_stride_follows_the_device(device, expected):
    assert resolve_stride('auto', device) == expected


@pytest.mark.parametrize('setting', ['1', '2'])
def test_stride_can_be_forced(setting):
    assert resolve_stride(setting, 'cpu') == int(setting)
    assert resolve_stride(setting, 'mps') == int(setting)


# --------------------------------------------------------------------------- #
# regions
# --------------------------------------------------------------------------- #
def test_regions_are_8_connected_and_need_two_blocks():
    # a diagonal pair is one region; a lone block is dropped
    regions = regions_of((2, 2), (3, 3), (8, 8))
    assert len(regions) == 1
    region = regions[0]
    assert region['x0'].min() == 32 and region['x1'].max() == 64
    assert region['y0'].min() == 32 and region['y1'].max() == 64


def test_threshold_is_inclusive_and_applies_per_block():
    grid = grid_with((1, 1), (1, 2), value=0.4)
    assert len(block_regions(grid, 0.4, 2, FRAME, FRAME)) == 1
    grid[1, 2] = 0.399
    assert block_regions(grid, 0.4, 2, FRAME, FRAME) == []


def test_region_geometry_scales_to_the_frame():
    # 640x480 frame, 34x45 grid (what DB-Net gives for it): blocks are not 16 px
    grid = np.zeros((34, 45), np.float32)
    grid[0, 0] = grid[0, 1] = 0.9
    (region,) = block_regions(grid, 0.4, 2, 480, 640)
    assert region['x1'].max() == pytest.approx(2 * 640 / 45)
    assert region['y1'].max() == pytest.approx(480 / 34)


# --------------------------------------------------------------------------- #
# region -> vehicle
# --------------------------------------------------------------------------- #
def assign(regions, boxes, dist=150.0):
    return assign_regions(regions, boxes, dist, 1.0, 0.25)


def test_overlap_wins_for_any_vehicle_even_below_the_region():
    # the region sits over the upper half of the box: the box centre is BELOW
    # the region centroid, so the box is no "candidate", yet overlap still wins
    regions = regions_of((2, 2), (2, 3))
    box = (30, 30, 80, 120)
    assert assign(regions, [box]) == [0]


def test_largest_overlap_wins():
    regions = regions_of((5, 2), (5, 3), (5, 4), (5, 5))
    small, large = (60, 70, 72, 100), (70, 60, 100, 100)
    assert assign(regions, [small, large]) == [1]


def test_nearest_bottom_edge_below_the_vehicle():
    # region under the REAR end of a long side-on vehicle: far from the bottom
    # middle, but right below the bottom edge
    regions = regions_of((7, 0), (7, 1))
    long_vehicle = (0, 40, 160, 100)
    assert assign(regions, [long_vehicle], dist=20.0) == [0]
    # the closer of two candidates by bottom-edge distance
    near, far = (0, 60, 40, 108), (0, 20, 40, 60)
    assert assign(regions, [far, near], dist=150.0) == [1]


def test_distance_limit_and_zero_distance():
    regions = regions_of((9, 0), (9, 1))
    box = (0, 0, 32, 40)          # bottom edge at 40, region top at 144
    assert assign(regions, [box], dist=200.0) == [0]
    assert assign(regions, [box], dist=100.0) == [-1]
    assert assign(regions, [box], dist=0.0) == [-1]


def test_a_candidate_must_have_its_centre_above_the_region():
    regions = regions_of((1, 8), (1, 9))   # high up, right
    box = (0, 60, 60, 160)                  # centre far below, no overlap
    assert assign(regions, [box], dist=1000.0) == [-1]


def test_plume_above_the_cab_goes_to_that_vehicle():
    # stack plume risen clear of the cab: lowest point within one box height
    # above the box top, horizontally over the box widened by 25 % each side
    regions = regions_of((2, 6), (2, 7))    # rows 32-48 px, cols 96-128
    box = (40, 60, 100, 120)                # width 60 -> widened to 25..115
    assert assign(regions, [box], dist=0.0) == [0]
    # too high above (more than one box height): nobody's
    high_box = (40, 110, 100, 150)          # height 40, region bottom 48 < 110 - 40
    assert assign(regions, [high_box], dist=0.0) == [-1]
    # not over the widened box horizontally
    side_box = (0, 60, 40, 120)             # widened to -10..50, region starts at 96
    assert assign(regions, [side_box], dist=0.0) == [-1]


def test_each_region_has_one_owner():
    regions = regions_of((4, 4), (4, 5))
    boxes = [(60, 60, 90, 90), (70, 60, 100, 90)]
    owners = assign(regions, boxes)
    assert len(owners) == 1 and owners[0] in (0, 1)


# --------------------------------------------------------------------------- #
# confirmation by the SmokeUNet, smoke records, stride carry-over
# --------------------------------------------------------------------------- #
class ScriptedSegmenter:
    """Returns ``value`` everywhere in each crop (or a per-call list)."""

    def __init__(self, values):
        self.values = list(values)
        self.crops = []

    def segment_many(self, crops):
        out = []
        for crop in crops:
            self.crops.append(crop.shape[:2])
            value = self.values.pop(0) if len(self.values) > 1 else self.values[0]
            out.append((np.full(crop.shape[:2], value, np.float32), value))
        return out


def source(values, grids, stride=1):
    grids = list(grids)
    calls = []

    def grid_fn(raw):
        calls.append(raw.shape)
        return grids.pop(0) if len(grids) > 1 else grids[0]

    src = CVerSource(MLConfig(enhance=False).validate(), ScriptedSegmenter(values), grid_fn, stride)
    return src, calls


FRAME_IMG = np.full((FRAME, FRAME, 3), 128, np.uint8)
TRUCK = det(30, 30, 80, 120)
PLUME = grid_with((2, 2), (2, 3))       # overlaps TRUCK


def test_confirmed_when_one_region_pixel_reaches_half():
    src, _ = source([0.5], [PLUME])
    out = src.analyze(FRAME_IMG, FRAME_IMG, [TRUCK], 100.0)
    assert set(out) == {0}
    record = out[0]
    assert record['source'] == 'dbnet_confirmed'
    assert set(record) >= {'mask', 'roi', 'intensity', 'severity', 'density', 'confidence',
                           'area_ratio', 'opacity', 'features'}
    assert record['severity'] in {'low', 'moderate', 'high'}
    # roi = region bbox (x 32..64, y 32..48) + 10 % each side; mask = that crop,
    # zero outside the region
    assert record['roi'] == {'x': 29, 'y': 31, 'w': 38, 'h': 18}
    assert record['mask'].shape == (18, 38)
    assert record['mask'][0, 0] == 0.0 and record['mask'][5, 10] == pytest.approx(0.5)


def test_not_confirmed_below_half():
    src, _ = source([0.49], [PLUME])
    assert src.analyze(FRAME_IMG, FRAME_IMG, [TRUCK], 100.0) == {}


def test_unowned_regions_are_never_segmented():
    src, _ = source([0.9], [grid_with((9, 8), (9, 9))])
    far = det(0, 0, 30, 20)
    assert src.analyze(FRAME_IMG, FRAME_IMG, [far], 100.0) == {}
    assert src.segmenter.crops == []


def test_no_vehicles_means_no_dbnet_call():
    src, calls = source([0.9], [PLUME])
    assert src.analyze(FRAME_IMG, FRAME_IMG, [], 100.0) == {}
    assert calls == []


def test_best_region_per_vehicle_is_the_one_with_most_confirming_pixels():
    grid = grid_with((2, 2), (2, 3), (6, 1), (6, 2), (7, 1), (7, 2))
    truck = det(10, 30, 80, 100)
    # first region (2 blocks) confirms fully, the second (4 blocks) too: the larger wins
    src, _ = source([0.9, 0.9], [grid])
    record = src.analyze(FRAME_IMG, FRAME_IMG, [truck], 100.0)[0]
    assert record['roi']['h'] > 20


def test_stride_two_carries_confirmed_regions_to_overlapping_boxes():
    src, calls = source([0.9], [PLUME], stride=2)
    first = src.analyze(FRAME_IMG, FRAME_IMG, [TRUCK], 100.0)
    assert set(first) == {0} and len(calls) == 1

    moved = det(34, 32, 84, 122)              # IoU with TRUCK well above 0.3
    elsewhere = det(100, 100, 150, 150)
    second = src.analyze(FRAME_IMG, FRAME_IMG, [elsewhere, moved], 100.0)
    assert len(calls) == 1, 'DB-Net must not run on the skipped frame'
    assert set(second) == {1}
    assert second[1]['carried'] is True and 'carried' not in first[0]
    # same measurements, region moved with the vehicle (+4, +2)
    assert second[1]['intensity'] == first[0]['intensity']
    assert second[1]['mask'] is first[0]['mask']
    roi = first[0]['roi']
    assert second[1]['roi'] == {**roi, 'x': roi['x'] + 4, 'y': roi['y'] + 2}

    src.analyze(FRAME_IMG, FRAME_IMG, [TRUCK], 100.0)
    assert len(calls) == 2


def test_stride_one_never_carries():
    src, calls = source([0.9, 0.0], [PLUME, np.zeros(GRID_SHAPE, np.float32)], stride=1)
    assert set(src.analyze(FRAME_IMG, FRAME_IMG, [TRUCK], 100.0)) == {0}
    assert src.analyze(FRAME_IMG, FRAME_IMG, [TRUCK], 100.0) == {}
    assert len(calls) == 2


def test_carry_needs_iou_of_at_least_0_3():
    a = (0, 0, 10, 10)
    assert iou(a, a) == 1.0
    assert iou(a, (20, 20, 30, 30)) == 0.0
    src, _ = source([0.9], [PLUME], stride=2)
    src.analyze(FRAME_IMG, FRAME_IMG, [TRUCK], 100.0)
    shifted = det(70, 30, 120, 120)          # IoU with TRUCK ~0.11
    assert src.analyze(FRAME_IMG, FRAME_IMG, [shifted], 100.0) == {}


def test_a_carried_region_stays_inside_the_frame():
    from mlcore.smoke_cver import _follow

    roi = {'x': 150, 'y': 2, 'w': 20, 'h': 10}
    assert _follow(roi, (0, 0, 10, 10), (30, -5, 40, 5), (160, 160, 3)) == {'x': 140, 'y': 0, 'w': 20, 'h': 10}

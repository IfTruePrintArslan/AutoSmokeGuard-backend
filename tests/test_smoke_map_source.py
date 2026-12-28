"""
The rules of the smoke map source (``mlcore.smoke_map_source``), one at a time, on hand-built maps.

Regions, their owners, stride, carry-over and helper boxes are shared with the DB-Net
path and covered by ``test_cver_rules.py`` and ``test_smoke_helper_boxes.py``.  Here:
which owned regions count as smoke, and what the record of one looks like -- its mask
is the map itself, on frames whose size is no multiple of a patch as well.
"""
import cv2
import numpy as np
import pytest

from mlcore import pipeline as P
from mlcore.annotate import draw_findings
from mlcore.config import MLConfig
from mlcore.intensity import classify_severity, cut_score, extract_features, map_severity_score
from mlcore.pictures import findings
from mlcore.smoke_cver import CVerSource, RegionSource, block_regions
from mlcore.smoke_map_source import MapSource, region_strength

from .test_cver_rules import FRAME_IMG, GRID_SHAPE, PLUME, TRUCK, ScriptedSegmenter, det, grid_with

#: The settings these tests are written for, whatever the shipped numbers are.
SETTINGS = {f'smoke_map{kind}_{name}': value for kind in ('', '_photo') for name, value in {
    'region_threshold': 0.3, 'min_blocks': 2, 'score': 'top5', 'confirm_threshold': 0.44}.items()}


def source(*grids, stride=1, one_frame=False, **config):
    """A source on the given maps, one per call (the last one repeats), and the list of its calls."""
    grids, calls = list(grids), []

    def grid_fn(raw):
        calls.append(raw.shape)
        return grids.pop(0) if len(grids) > 1 else grids[0]

    cfg = MLConfig(enhance=False, **{**SETTINGS, **config}).validate()
    return MapSource(cfg, grid_fn, stride, one_frame=one_frame), calls


def analyze(src, detections=(TRUCK,), frame=FRAME_IMG, index=None):
    return src.analyze(frame, frame, list(detections), 100.0, index=index)


def plume(*values, row=2, column=2):
    """A map with one horizontal region of these patch values, clean elsewhere."""
    grid = np.zeros(GRID_SHAPE, np.float32)
    grid[row, column:column + len(values)] = values
    return grid


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
def test_the_shipped_operating_point(monkeypatch):
    for name in ('ASG_SMOKE_SOURCE', 'ASG_SMOKE_MAP_STRIDE'):
        monkeypatch.delenv(name, raising=False)
    cfg = MLConfig().validate()
    assert cfg.smoke_source == 'smoke_map' and cfg.smoke_map_stride == 'auto'
    # Videos: every region from 0.2 on counts, and the vehicle needs a mean strength.
    assert cfg.smoke_map_regions(one_frame=False) == (0.2, 2, 'max', 0.0, 0.0)
    assert (cfg.smoke_map_min_hits, cfg.smoke_map_min_run, cfg.smoke_map_min_fraction) == (4, 3, 0.30)
    assert (cfg.smoke_map_min_strength, cfg.smoke_map_strength_frames, cfg.smoke_map_window_rows) == (0.85, 6, 60)
    # ... and without a vehicle on the frame the smoke has to be stronger.
    assert cfg.smoke_map_unowned_min_strength == 0.90
    # Photos: one look decides; without a vehicle it has to be surer.
    assert cfg.smoke_map_regions(one_frame=True) == (0.3, 2, 'top5', 0.44, 0.60)


def test_bad_values_are_replaced(monkeypatch):
    monkeypatch.setenv('ASG_SMOKE_MAP_STRIDE', 'every-third')
    cfg = MLConfig(smoke_map_score='median', smoke_map_min_blocks=0, smoke_map_backbone=None, smoke_map_head='',
                   smoke_map_region_threshold=-1, smoke_map_confirm_threshold=7, smoke_map_photo_score=None,
                   smoke_map_photo_min_blocks=-3, smoke_map_photo_region_threshold=2,
                   smoke_map_photo_confirm_threshold=-2, smoke_map_photo_unowned_threshold=-1).validate()
    assert cfg.smoke_map_regions(one_frame=False) == (0.01, 1, MLConfig.smoke_map_score, 0.999, 0.0)
    assert cfg.smoke_map_regions(one_frame=True) == (0.999, 1, MLConfig.smoke_map_photo_score, 0.0, 0.0)
    assert cfg.smoke_map_stride == 'auto'
    assert MLConfig(smoke_map_stride='2').validate().smoke_map_stride == '2', 'a typo does not undo a setting'
    assert (cfg.smoke_map_backbone, cfg.smoke_map_head) == (MLConfig().smoke_map_backbone, MLConfig().smoke_map_head)
    monkeypatch.setenv('ASG_SMOKE_MAP_STRIDE', '2')
    cfg = MLConfig(smoke_map_score=' MAX ', smoke_map_stride=1).validate()
    assert (cfg.smoke_map_score, cfg.smoke_map_stride) == ('max', '2')
    monkeypatch.delenv('ASG_SMOKE_MAP_STRIDE')
    assert MLConfig(smoke_map_stride=1).validate().smoke_map_stride == '1'


# --------------------------------------------------------------------------- #
# which regions are smoke
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('values, top5, highest', [
    ([0.9], 0.9, 0.9),
    ([0.3, 0.5], 0.4, 0.5),
    ([0.1, 0.2, 0.3, 0.4, 0.5], 0.3, 0.5),
    ([0.31, 0.9, 0.31, 0.7, 0.8, 0.31, 0.6, 0.5], 0.7, 0.9),
], ids=['one', 'two', 'five', 'eight, in any order'])
def test_the_strength_is_the_mean_of_the_five_highest_patches_or_the_highest(values, top5, highest):
    values = np.array(values, np.float32)
    assert region_strength(values, 'top5') == pytest.approx(top5)
    assert region_strength(values, 'max') == pytest.approx(highest)


@pytest.mark.parametrize('score, smoke', [('top5', False), ('max', True)])
def test_a_region_is_smoke_when_its_strength_reaches_the_confirm_threshold(score, smoke):
    """0.6 and four times 0.4: the mean is 0.44, the highest 0.6."""
    grid = plume(0.4, 0.4, 0.6, 0.4, 0.4)
    src, _ = source(grid, smoke_map_score=score, smoke_map_confirm_threshold=0.5)
    assert set(analyze(src)) == ({0} if smoke else set())
    src, _ = source(grid, smoke_map_score=score, smoke_map_confirm_threshold=0.43)
    record = analyze(src)[0]
    assert record['confidence'] == pytest.approx(0.44 if score == 'top5' else 0.6, abs=1e-6)
    src, _ = source(plume(0.5, 0.5), smoke_map_score=score, smoke_map_confirm_threshold=0.5)
    assert set(analyze(src)) == {0}, 'exactly the threshold is enough'


@pytest.mark.parametrize('score', ['top5', 'max'])
def test_at_a_confirm_threshold_of_zero_every_region_is_smoke(score):
    faint = plume(0.31, 0.3)
    assert analyze(source(faint, smoke_map_score=score)[0]) == {}
    record = analyze(source(faint, smoke_map_score=score, smoke_map_confirm_threshold=0)[0])[0]
    assert record['strength'] == pytest.approx(0.305 if score == 'top5' else 0.31, abs=1e-6)
    assert analyze(source(plume(0.29, 0.29), smoke_map_confirm_threshold=0)[0]) == {}, 'no region at all'


def test_a_patch_counts_from_the_region_threshold_on_and_a_region_needs_two():
    grid = plume(0.9, 0.45, 0.9)
    assert set(analyze(source(grid)[0])) == {0}
    assert analyze(source(grid, smoke_map_region_threshold=0.5)[0]) == {}, 'two lone patches'
    assert set(analyze(source(grid, smoke_map_region_threshold=0.5, smoke_map_min_blocks=1)[0])) == {0}


def test_a_region_no_vehicle_owns_is_nobodys_smoke():
    src, calls = source(grid_with((9, 8), (9, 9)))
    assert analyze(src, [det(0, 0, 30, 20)]) == {} and len(calls) == 1
    assert analyze(src, []) == {} and len(calls) == 1, 'no vehicle: the map is not even computed'


@pytest.mark.parametrize('small, large', [(0.9, 0.5), (0.5, 0.9)])
@pytest.mark.parametrize('confirm', [0, 0.6], ids=['both are smoke', 'the faint one alone is none'])
def test_all_regions_of_a_vehicle_are_drawn_and_the_strongest_counts(small, large, confirm):
    truck = det(10, 30, 140, 150)
    grid = np.maximum(plume(small, small, row=2), plume(large, large, large, large, row=6))
    record = analyze(source(grid, smoke_map_confirm_threshold=confirm)[0], [truck])[0]
    assert [record['confidence'], record['strength']] == pytest.approx([0.9, 0.9])
    shown = whole(record) >= record['mask_threshold']
    assert shown[40, 40:56].all() and shown[104, 40:88].all() and not shown[64:80].any()
    assert analyze(source(grid, smoke_map_confirm_threshold=0.95)[0], [truck]) == {}, 'none of them is smoke'


def test_the_severity_is_that_of_all_regions_together():
    truck = det(10, 30, 140, 150)
    upper, lower = plume(0.7, 0.7, row=2), plume(0.7, 0.7, 0.7, 0.7, row=6)
    one, other, both = (analyze(source(grid)[0], [truck])[0] for grid in (upper, lower, np.maximum(upper, lower)))
    pixels = [record['features']['mask_pixels'] for record in (one, other, both)]
    assert pixels[2] == pixels[0] + pixels[1] and both['intensity'] > max(one['intensity'], other['intensity'])


def test_every_vehicle_gets_its_own_region():
    left, right = det(20, 30, 70, 120), det(100, 30, 150, 120)
    grid = np.maximum(plume(0.9, 0.9, row=3, column=2), plume(0.7, 0.7, row=3, column=7))
    out = analyze(source(grid)[0], [right, left])
    assert {i: round(r['confidence'], 2) for i, r in out.items()} == {0: 0.7, 1: 0.9}


def test_a_photo_has_its_own_settings():
    grid = plume(0.45, 0.45, 0.25)
    strict = {'smoke_map_photo_region_threshold': 0.2, 'smoke_map_photo_confirm_threshold': 0.5}
    assert set(analyze(source(grid, **strict)[0])) == {0}
    assert analyze(source(grid, one_frame=True, **strict)[0]) == {}
    photo = {**strict, 'smoke_map_photo_confirm_threshold': 0.3}
    record = analyze(source(grid, one_frame=True, **photo)[0])[0]
    assert record['mask_threshold'] == 0.2 and record['confidence'] == pytest.approx((0.45 + 0.45 + 0.25) / 3)
    record = analyze(source(grid, one_frame=True, **photo, smoke_map_photo_score='max')[0])[0]
    assert record['confidence'] == pytest.approx(0.45)
    assert set(analyze(source(grid, one_frame=True, **photo, smoke_map_photo_min_blocks=3)[0])) == {0}
    assert analyze(source(grid, one_frame=True, **photo, smoke_map_photo_min_blocks=4)[0]) == {}


def test_no_second_network_judges_the_regions():
    """What the DB-Net path does with the same class of regions, the map does alone."""
    segmenter = ScriptedSegmenter([0.0])
    cfg = MLConfig(enhance=False).validate()
    assert analyze(CVerSource(cfg, segmenter, lambda raw: PLUME, 1)) == {} and len(segmenter.crops) == 1
    assert set(analyze(source(PLUME)[0])) == {0}
    assert issubclass(MapSource, RegionSource) and not hasattr(source(PLUME)[0], 'segmenter')


# --------------------------------------------------------------------------- #
# the record
# --------------------------------------------------------------------------- #
def whole(record, shape=FRAME_IMG.shape):
    """The record's mask at its place in the picture, zero around it."""
    out, roi = np.zeros(shape[:2], np.float32), record['roi']
    out[roi['y']:roi['y'] + roi['h'], roi['x']:roi['x'] + roi['w']] = record['mask']
    return out


def test_the_record_has_the_fields_of_the_other_paths():
    other = analyze(CVerSource(MLConfig(enhance=False).validate(), ScriptedSegmenter([0.9]), lambda raw: PLUME, 1))[0]
    record = analyze(source(PLUME)[0])[0]
    assert set(record) == {*other, 'mask_threshold', 'strength', 'regions', 'mask_of'}
    photo = analyze(source(PLUME, one_frame=True)[0])[0]
    assert set(photo) == {*other, 'mask_threshold', 'strength'}, 'no plumes to follow'
    assert record['source'] == 'smoke_map'
    assert record['severity'] in {'low', 'moderate', 'high'} and 0 <= record['intensity'] <= 1
    assert record['mask'].dtype == np.float32


def between_patches(grid, h, w):
    """The map at every pixel of an h x w frame, straight lines between the patch centres."""
    rows, cols = grid.shape
    y, x = (np.arange(h) + 0.5) * rows / h - 0.5, (np.arange(w) + 0.5) * cols / w - 0.5
    y, x = np.clip(y, 0, rows - 1), np.clip(x, 0, cols - 1)
    r, c = np.minimum(y.astype(int), rows - 2), np.minimum(x.astype(int), cols - 2)
    a, b = (y - r)[:, None], (x - c)[None]
    return ((1 - a) * ((1 - b) * grid[np.ix_(r, c)] + b * grid[np.ix_(r, c + 1)])
            + a * ((1 - b) * grid[np.ix_(r + 1, c)] + b * grid[np.ix_(r + 1, c + 1)]))


def beside_a_patch_of(region, h, w):
    """Per pixel: is a patch of the region among the four it lies between?  ``(surely, surely not)``,
    since the lines between the patch centres may fall up to a pixel either way."""
    rows, cols = region.shape
    near = []
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            r = np.floor((np.arange(h) + 0.5 + dy) * rows / h - 0.5).astype(int)
            c = np.floor((np.arange(w) + 0.5 + dx) * cols / w - 0.5).astype(int)
            near.append(np.any([region[np.ix_(np.clip(r + down, 0, rows - 1), np.clip(c + right, 0, cols - 1))]
                                for down in (0, 1) for right in (0, 1)], axis=0))
    return np.all(near, axis=0), ~np.any(near, axis=0)


@pytest.mark.parametrize('h, w, rows, cols', [
    (303, 441, 38, 56), (726, 1280, 32, 56), (480, 270, 56, 32), (2743, 3840, 40, 56), (197, 331, 33, 56),
    (480, 854, 31, 56),
], ids=str)
def test_the_mask_is_the_map_as_far_as_it_falls_through_the_threshold_and_zero_beyond(h, w, rows, cols):
    grid = np.random.RandomState(4).uniform(0, 0.25, (rows, cols)).astype(np.float32)
    grid[10:16, 20:27] = np.random.RandomState(5).uniform(0.35, 0.95, (6, 7))
    grid[12, 27] = 0.32                                        # one patch sticks out
    truck = det(w * 18 / cols, h * 9 / rows, w * 30 / cols, h * 20 / rows)
    frame = np.full((h, w, 3), 120, np.uint8)
    record = analyze(source(grid)[0], [truck], frame)[0]

    roi = record['roi']
    assert record['mask'].shape == (roi['h'], roi['w'])
    assert 0 <= roi['x'] and roi['x'] + roi['w'] <= w and 0 <= roi['y'] and roi['y'] + roi['h'] <= h
    shown, smooth = whole(record, (h, w)), between_patches(grid, h, w)
    near, off = beside_a_patch_of(grid >= 0.3, h, w)
    assert near.sum() > 0.8 * (shown > 0).sum() > 0 and off.sum() > 0.9 * (shown == 0).sum()
    np.testing.assert_allclose(shown[near], smooth[near], atol=2e-3)
    assert not shown[off].any()
    # So its outline is the smooth line where the map falls through the threshold, without the steps of the patches.
    clear = np.abs(smooth - 0.3) > 3e-3
    np.testing.assert_array_equal((shown >= 0.3)[clear], (smooth >= 0.3)[clear])
    assert record['confidence'] == pytest.approx(float(np.sort(grid.ravel())[-5:].mean()), abs=1e-5)


@pytest.mark.parametrize('row, column, edge', [(0, 4, np.s_[0, 72:88]), (9, 4, np.s_[-1, 72:88]),
                                               (4, 0, np.s_[72, 0]), (4, 8, np.s_[72, -1])], ids=str)
def test_smoke_at_the_edge_of_the_picture_is_drawn_up_to_the_edge(row, column, edge):
    record = analyze(source(plume(0.8, 0.8, row=row, column=column))[0], [det(8 * column, 10, 150, 150)])[0]
    assert (whole(record)[edge] >= 0.3).all()


@pytest.mark.parametrize('shape, grid_shape', [((1, 1), (56, 56)), ((2, 3), (37, 56)), ((3, 2), (56, 37)),
                                               ((1, 40), (1, 56))])
def test_in_a_picture_of_a_few_pixels_smoke_can_lie_between_their_centres(shape, grid_shape):
    frame = np.full((*shape, 3), 90, np.uint8)
    whole_picture = det(0, 0, shape[1], shape[0])
    for row, column in np.ndindex(grid_shape[0], grid_shape[1] - 1):
        grid = np.zeros(grid_shape, np.float32)
        grid[row, column:column + 2] = 0.9
        src, _calls = source(grid, one_frame=True)
        smoke = analyze(src, [whole_picture], frame)[0]
        assert 0 < smoke['mask'].size == smoke['roi']['w'] * smoke['roi']['h']
        assert whole(smoke, shape).shape == shape and smoke['strength'] == pytest.approx(0.9)


def test_a_region_beside_another_vehicles_is_not_drawn_with_it():
    """The mask may reach half a patch further than the region, but not onto the patches of the next one."""
    grid = np.zeros(GRID_SHAPE, np.float32)
    grid[3:6, 2:4], grid[3:6, 5:7] = 0.9, 0.8                       # one clean patch between them
    left, right = det(24, 30, 62, 110), det(82, 30, 120, 110)
    out = analyze(source(grid)[0], [left, right])
    left, right = whole(out[0]) >= 0.3, whole(out[1]) >= 0.3
    assert left.any() and right.any() and not left[:, 80:].any() and not right[:, :64].any()
    assert not (left & right).any()


def test_faint_regions_are_measured_and_drawn_at_the_region_threshold():
    """A region can lie below the segmenter's 0.5 as a whole; it must not come out as an empty one."""
    faint = plume(0.42, 0.42, 0.42)
    record = analyze(source(faint, smoke_map_confirm_threshold=0.4)[0])[0]
    assert record['mask'].max() < 0.5 and record['mask_threshold'] == 0.3
    assert record['area_ratio'] > 0.1 and record['opacity'] > 0 and record['intensity'] > 0

    (drawable,) = P._drawable([{**TRUCK, 'smoke': record}])
    assert drawable['smoke']['mask_threshold'] == 0.3 and drawable['smoke']['mask'].dtype == np.uint8
    middle = np.s_[40, 40:72]                                       # of the three patches
    assert (draw_findings(FRAME_IMG, findings([drawable], {}))[middle] != FRAME_IMG[middle]).any(axis=1).all()
    drawable['smoke']['mask_threshold'] = None
    assert np.array_equal(draw_findings(FRAME_IMG, findings([drawable], {}))[middle], FRAME_IMG[middle])


def test_the_other_paths_draw_at_the_configured_threshold():
    (drawable,) = P._drawable([{**TRUCK, 'smoke': {'mask': np.ones((4, 4), np.float32), 'roi': None}}])
    assert 'mask_threshold' not in drawable['smoke']


def own_patches(record, *patches):
    """The record's mask on the pixels of these patches only: what its severity is measured on."""
    out, shown = np.zeros(FRAME_IMG.shape[:2], np.float32), whole(record)
    for pixels in patches:
        out[pixels] = shown[pixels]
    return out


def test_the_severity_of_a_region_is_the_map_s_own():
    """Of the map on the region's own patches from the region threshold on, against the owner's box; not of
    the wider mask that is drawn, nor of the detector's confidence."""
    grid = plume(0.6, 0.9, 0.9, 0.7)
    record = analyze(source(grid)[0])[0]
    measured = own_patches(record, np.s_[32:48, 32:96])
    assert (measured >= 0.3).sum() < (record['mask'] >= 0.3).sum()
    features = extract_features(measured, np.zeros((*measured.shape, 3), np.uint8), binarise_at=0.3)
    score = map_severity_score(features, TRUCK, FRAME_IMG.shape)
    assert record['intensity'] == cut_score(score, 0.5, 0.65) > 0 and abs(record['intensity'] - score) < 0.01
    assert record['severity'] == classify_severity(record['intensity'], 0.5, 0.65)
    unsure = analyze(source(grid)[0], [{**TRUCK, 'confidence': 0.1}])[0]
    assert unsure['intensity'] == record['intensity']


def test_severity_of_map_regions_is_scored_in_one_place(monkeypatch):
    """Records of vehicles and of helper boxes, new and carried over."""
    helper = det(100, 100, 150, 150, conf=0.2)
    grid = np.maximum(PLUME, plume(0.8, 0.8, row=8, column=8))
    seen = []

    def score(features, vehicle, shape):
        assert features['mask_pixels'] > 0 and set(vehicle['bbox']) == {'x', 'y', 'w', 'h'}
        assert shape == FRAME_IMG.shape
        seen.append(vehicle['confidence'])
        return 0.9

    monkeypatch.setattr(MapSource, 'score', staticmethod(score))
    src, calls = source(grid, stride=2)
    for index in (0, 1):
        out = analyze(src, index=index)
        helpers = src.analyze_helpers(FRAME_IMG, FRAME_IMG, [TRUCK], [helper], index=index)
        assert (out[0]['intensity'], out[0]['severity']) == (0.9, 'high')
        assert (helpers[0]['intensity'], helpers[0]['severity']) == (0.9, 'high')
    assert len(calls) == 1 and seen.count(0.2) == 2


# --------------------------------------------------------------------------- #
# stride 2 (CPU): carried over between two maps
# --------------------------------------------------------------------------- #
def test_stride_two_computes_every_other_map_and_carries_the_regions_over():
    src, calls = source(PLUME, stride=2)
    first = analyze(src)
    moved = det(34, 32, 84, 122)
    second = analyze(src, [det(100, 100, 150, 150), moved])
    assert len(calls) == 1 and set(second) == {1}
    assert second[1]['carried'] is True and second[1]['mask'] is first[0]['mask']
    assert second[1]['mask_threshold'] == 0.3 and second[1]['strength'] == first[0]['strength'] == pytest.approx(0.9)
    roi = first[0]['roi']
    assert second[1]['roi'] == {**roi, 'x': roi['x'] + 4, 'y': roi['y'] + 2}
    analyze(src)
    assert len(calls) == 2


def test_stride_one_computes_every_map():
    src, calls = source(PLUME, np.zeros(GRID_SHAPE, np.float32))
    assert set(analyze(src)) == {0} and analyze(src) == {} and len(calls) == 2


def test_a_helper_box_gets_a_region_no_vehicle_got_also_without_any_vehicle():
    helper = det(30, 30, 80, 120, conf=0.2)
    src, calls = source(PLUME, stride=2)
    assert analyze(src, [], index=0) == {}
    out = src.analyze_helpers(FRAME_IMG, FRAME_IMG, [], [helper], index=0)
    assert set(out) == {0} and out[0]['source'] == 'smoke_map' and len(calls) == 1
    assert analyze(src, [], index=1) == {}
    carried = src.analyze_helpers(FRAME_IMG, FRAME_IMG, [], [helper], index=1)
    assert carried[0]['carried'] is True and len(calls) == 1

    src, _ = source(PLUME)
    assert set(analyze(src, index=0)) == {0}
    assert src.analyze_helpers(FRAME_IMG, FRAME_IMG, [TRUCK], [helper], index=0) == {}, 'the truck has it'


def test_the_regions_no_box_owns_stay_available_for_the_frame():
    """Smoke without a vehicle is made of them: ``unidentified`` in a photo, ``free_regions`` in a video."""
    helper = det(100, 100, 150, 150, conf=0.2)
    grid = np.maximum(PLUME, np.maximum(plume(0.8, 0.8, row=8, column=8), plume(0.6, 0.5, row=0, column=6)))
    src, _ = source(grid, stride=2)

    def values():
        return [round(region_strength(r['values'], 'top5'), 2) for r in src.unowned]

    out = analyze(src, index=0)
    assert set(out) == {0} and values() == [0.55, 0.8], 'neither the truck\'s'
    assert set(src.analyze_helpers(FRAME_IMG, FRAME_IMG, [TRUCK], [helper], index=0)) == {0}
    assert values() == [0.55], 'nor the helper box\'s'
    analyze(src, index=1)
    assert src.unowned is None, 'a skipped frame has no map'
    analyze(src, [], index=2)
    assert src.unowned is None, 'nor has a frame without any box'
    src.analyze_helpers(FRAME_IMG, FRAME_IMG, [], [helper], index=2)
    assert len(src.unowned) == 2
    clean, _ = source(np.zeros(GRID_SHAPE, np.float32))
    analyze(clean)
    assert clean.unowned == []


def test_free_regions_are_measured_after_the_scan_like_those_of_a_vehicle():
    """Which of them count is known only then.  They are measured on the map of their own frame, which is kept."""
    corner, far = plume(0.6, 0.5, row=0, column=6), plume(0.8, 0.9, row=8, column=1)
    src, _ = source(np.maximum(PLUME, np.maximum(corner, far)), np.zeros(GRID_SHAPE, np.float32))
    analyze(src, [], index=0)
    free = src.free_regions(FRAME_IMG, FRAME_IMG, 0)
    analyze(src, [], index=1)
    assert src.free_regions(FRAME_IMG, FRAME_IMG, 1) is None, 'nothing on the next one'
    assert free.shape == FRAME_IMG.shape[:2] and len(free.regions) == 3
    place, = (n for n, region in enumerate(free.regions) if region.box[1] == 128)

    def numbers(record):
        """Without the mask, and without what comes from the picture, which nobody reports."""
        return {k: v for k, v in record.items() if k not in ('mask', 'features', 'density')}

    both = [n for n in range(3) if free.regions[n].box[1] != 0]
    owned = analyze(source(np.maximum(PLUME, far))[0], [det(0, 0, 160, 160)])[0]
    lone = source(np.maximum(PLUME, far), one_frame=True, smoke_map_photo_unowned_threshold=0.3,
                  smoke_map_photo_region_threshold=src.rule.threshold)[0].unidentified(FRAME_IMG, FRAME_IMG)['smoke']
    together = free.measure(tuple(both))
    assert 'mask' not in together, 'it can be as large as the picture'
    assert numbers(together) == numbers(lone) and together['strength'] == owned['strength']
    assert together['features']['mask_pixels'] == owned['features']['mask_pixels']
    np.testing.assert_array_equal(free.mask(tuple(both)), owned['mask'])
    assert free.measure((place,))['strength'] == free.regions[place].strength


def test_the_shared_region_step_keeps_the_patch_values():
    grid = plume(0.5, 0.9, 0.31)
    (region,) = block_regions(grid, 0.3, 2, 160, 160)
    assert sorted(region['values'].tolist()) == pytest.approx([0.31, 0.5, 0.9])
    resized = cv2.resize(grid, (160, 160), interpolation=cv2.INTER_LINEAR)
    record = analyze(source(grid)[0])[0]
    roi = record['roi']
    cut = resized[roi['y']:roi['y'] + roi['h'], roi['x']:roi['x'] + roi['w']]
    np.testing.assert_array_equal(record['mask'][record['mask'] > 0], cut[record['mask'] > 0])

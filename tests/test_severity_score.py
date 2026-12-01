"""
The resolution-scaled blob floor and the severity score.

* ``mlcore.pipeline.smoke_blob_floor`` -- the largest-blob floor, 1024 px at
  854x480, scaled down (by frame area) for smaller frames, never scaled up.
* ``mlcore.intensity.severity_score`` -- detector confidence x (0.6 x log
  plume size + 0.4 x darkness); what a region's ``intensity`` now holds.
* The band edges are one rule everywhere: inclusive, the same defaults in
  mlcore, the web layer and the settings model, and migration 0003 moves
  stored values onto the new scale without clobbering custom ones.

No real model runs here: ``_FrameAnalyzer`` gets a stub detector/segmenter.
"""
import importlib

import numpy as np
import pytest

from mlcore import intensity as I
from mlcore import pipeline as P
from mlcore.config import MLConfig

REF_SHAPE = (480, 854, 3)


def _features(mask_pixels=4000.0, darkness=0.5, **extra):
    base = {
        'area_ratio': 0.1, 'mean_opacity': 0.9, 'edge_density': 0.05,
        'darkness': darkness, 'compactness': 0.3, 'largest_blob_ratio': 0.1,
        'largest_blob_pixels': mask_pixels, 'mask_pixels': mask_pixels,
        'roi_pixels': 40000.0,
    }
    base.update(extra)
    return base


# ---------------------------------------------------------------------------
# Blob floor
# ---------------------------------------------------------------------------

class TestBlobFloor:
    def test_reference_resolution_gets_the_full_floor(self):
        assert P.smoke_blob_floor((480, 854)) == pytest.approx(1024.0)

    def test_larger_frames_are_not_scaled_up(self):
        for shape in ((1080, 1920), (1440, 2560), (2160, 3840)):
            assert P.smoke_blob_floor(shape) == pytest.approx(1024.0)

    def test_smaller_frames_scale_down_by_area(self):
        assert P.smoke_blob_floor((480, 640)) == pytest.approx(1024 * 640 * 480 / (854 * 480))
        assert P.smoke_blob_floor((480, 270)) == pytest.approx(1024 * 270 * 480 / (854 * 480))

    def test_never_below_the_measurement_floor(self):
        assert P.smoke_blob_floor((120, 160)) == pytest.approx(P.MIN_SMOKE_BLOB_PIXELS)
        assert P.smoke_blob_floor((1, 1)) == pytest.approx(P.MIN_SMOKE_BLOB_PIXELS)

    @pytest.mark.parametrize('shape', [None, (), ('a', 'b'), (480,)])
    def test_unreadable_shape_gets_the_full_floor(self, shape):
        assert P.smoke_blob_floor(shape) == pytest.approx(P.SMOKE_BLOB_FLOOR_PIXELS)

    def test_monotonic_in_frame_area(self):
        floors = [P.smoke_blob_floor((h, w)) for h, w in
                  ((120, 160), (240, 320), (480, 270), (480, 640), (480, 854), (720, 1280))]
        assert floors == sorted(floors)


class _StubDetector:
    def __init__(self, bbox, confidence=0.8):
        self._det = {'bbox': bbox, 'vehicle_type': 'car', 'confidence': confidence}

    def detect(self, frame):
        return [dict(self._det)]

    exhaust_roi = staticmethod(P.VehicleDetector.exhaust_roi)


class _StubSegmenter:
    """Paints one confident rectangular blob of ``h x w`` pixels in each ROI."""

    def __init__(self, h, w):
        self.h, self.w = h, w

    def segment_many(self, rois):
        out = []
        for roi in rois:
            mask = np.zeros(roi.shape[:2], np.float32)
            mask[2:2 + self.h, 2:2 + self.w] = 0.95
            out.append((mask, 0.95))
        return out


def _analyse(frame_w, blob_h, blob_w):
    analyzer = P._FrameAnalyzer(MLConfig(enhance=False))
    # ROI of this box: 320 x 88 px, so 900-1122 px blobs clear every ratio floor.
    analyzer.detector = _StubDetector({'x': 200, 'y': 100, 'w': 200, 'h': 150})
    analyzer.segmenter = _StubSegmenter(blob_h, blob_w)
    frame = np.full((480, frame_w, 3), 120, np.uint8)
    vehicles, _ = analyzer.process(frame)
    return vehicles[0]


class TestFloorInThePipeline:
    def test_a_900px_blob_is_rejected_at_854x480(self):
        assert _analyse(854, 30, 30)['smoke'] is None

    def test_a_1122px_blob_is_accepted_at_854x480(self):
        assert _analyse(854, 33, 34)['smoke'] is not None

    def test_the_same_900px_blob_is_accepted_at_640x480(self):
        # floor at 640x480 is ~767 px
        assert _analyse(640, 30, 30)['smoke'] is not None

    def test_region_carries_the_severity_score_and_its_band(self):
        vehicle = _analyse(854, 40, 40)
        smoke = vehicle['smoke']
        cfg = MLConfig()
        expected = I.severity_score(smoke['features'], vehicle['confidence'], REF_SHAPE)
        assert smoke['intensity'] == pytest.approx(expected)
        assert smoke['severity'] == I.classify_severity(
            expected, cfg.severity_low_max, cfg.severity_moderate_max)
        # the detection density is kept, but it is not the intensity any more
        assert smoke['density'] == pytest.approx(I.smoke_density(smoke['features']))


# ---------------------------------------------------------------------------
# Severity score
# ---------------------------------------------------------------------------

class TestSeverityScore:
    def test_monotonic_in_plume_size(self):
        scores = [I.severity_score(_features(px), 0.8, REF_SHAPE)
                  for px in (64, 200, 1000, 4000, 16000, 64000)]
        assert scores == sorted(scores)
        assert scores[0] < scores[-1]

    def test_monotonic_in_darkness_and_confidence(self):
        dark = [I.severity_score(_features(darkness=d), 0.8, REF_SHAPE) for d in (0.0, 0.3, 0.6, 0.9)]
        conf = [I.severity_score(_features(), c, REF_SHAPE) for c in (0.2, 0.4, 0.6, 0.9)]
        assert dark == sorted(dark) and dark[0] < dark[-1]
        assert conf == sorted(conf) and conf[0] < conf[-1]

    def test_size_term_saturates(self):
        a = I.severity_score(_features(16384), 0.8, REF_SHAPE)
        b = I.severity_score(_features(500000), 0.8, REF_SHAPE)
        assert a == pytest.approx(b)

    def test_false_alarm_like_region_scores_low(self):
        # small plume on an uncertain, distant box, pale (road/shadow-like)
        score = I.severity_score(_features(300, darkness=0.35), 0.40, REF_SHAPE)
        assert I.classify_severity(score) == 'low'

    def test_large_dark_plume_on_a_confident_vehicle_scores_high(self):
        score = I.severity_score(_features(20000, darkness=0.8), 0.92, REF_SHAPE)
        assert I.classify_severity(score) == 'high'

    def test_mid_case_is_moderate(self):
        score = I.severity_score(_features(3000, darkness=0.55), 0.85, REF_SHAPE)
        assert I.classify_severity(score) == 'moderate'

    def test_empty_plume_scores_zero(self):
        assert I.severity_score(_features(0), 0.9, REF_SHAPE) == 0.0
        assert I.severity_score({}, 0.9, REF_SHAPE) == 0.0

    def test_bounded_for_out_of_range_inputs(self):
        score = I.severity_score(_features(10 ** 7, darkness=4.0), 7.0, REF_SHAPE)
        assert 0.0 <= score <= 1.0
        assert I.severity_score(_features(), -1.0, REF_SHAPE) == 0.0

    def test_small_frames_measure_plume_size_at_the_reference_resolution(self):
        small = I.severity_score(_features(1000), 0.8, (240, 427, 3))
        ref = I.severity_score(_features(1000 * (854 * 480) / (240 * 427)), 0.8, REF_SHAPE)
        assert small == pytest.approx(ref, abs=1e-6)

    def test_large_frames_are_not_scaled_down(self):
        assert I.severity_score(_features(2000), 0.8, (1080, 1920, 3)) == \
            pytest.approx(I.severity_score(_features(2000), 0.8, REF_SHAPE))

    def test_reference_pixels(self):
        assert I.reference_pixels(100, (480, 854)) == pytest.approx(100)
        assert I.reference_pixels(100, (1080, 1920)) == pytest.approx(100)
        assert I.reference_pixels(100, (240, 427)) == pytest.approx(100 * 854 * 480 / (240 * 427))
        assert I.reference_pixels(100, None) == pytest.approx(100)
        assert I.reference_pixels(100, (0, 0)) == pytest.approx(100)


class TestBandEdges:
    @pytest.mark.parametrize('score,expected', [
        (0.0, 'low'), (0.50, 'low'), (0.5000001, 'moderate'),
        (0.65, 'moderate'), (0.6500001, 'high'), (1.0, 'high'), (1.5, 'high'), (-0.2, 'low'),
    ])
    def test_edges_are_inclusive(self, score, expected):
        assert I.classify_severity(score) == expected

    def test_custom_edges(self):
        assert I.classify_severity(0.3, 0.3, 0.4) == 'low'
        assert I.classify_severity(0.4, 0.3, 0.4) == 'moderate'
        assert I.classify_severity(0.41, 0.3, 0.4) == 'high'

    def test_defaults_are_one_rule_everywhere(self):
        from analysis.services import build_ml_config
        from system_config import rules
        from system_config.models import SystemSetting

        cfg = build_ml_config({})
        for low, mod in (
            (I.DEFAULT_SEVERITY_LOW_MAX, I.DEFAULT_SEVERITY_MODERATE_MAX),
            (MLConfig().severity_low_max, MLConfig().severity_moderate_max),
            (cfg.severity_low_max, cfg.severity_moderate_max),
            (rules.SEVERITY_LOW_MAX_DEFAULT, rules.SEVERITY_MODERATE_MAX_DEFAULT),
            (SystemSetting._meta.get_field('severity_low_max').default,
             SystemSetting._meta.get_field('severity_moderate_max').default),
        ):
            assert (low, mod) == pytest.approx((0.50, 0.65))

    @pytest.mark.django_db
    def test_web_layer_and_pipeline_band_identically(self):
        from system_config.models import SystemSetting

        row = SystemSetting.get_solo()
        for score in np.round(np.linspace(0, 1, 101), 2).tolist() + [row.severity_low_max, row.severity_moderate_max]:
            assert row.severity_for(score) == I.classify_severity(
                score, row.severity_low_max, row.severity_moderate_max)


# ---------------------------------------------------------------------------
# Migration 0003: stored band edges move onto the new scale
# ---------------------------------------------------------------------------

MIGRATION = importlib.import_module('system_config.migrations.0003_severity_score_scale')


class TestMigrationMap:
    def test_map_is_strictly_increasing_and_spans_0_to_1(self):
        xs = [x for x, _ in MIGRATION.QUANTILE_MAP]
        ys = [y for _, y in MIGRATION.QUANTILE_MAP]
        assert xs == sorted(set(xs)) and ys == sorted(set(ys))
        assert (xs[0], ys[0], xs[-1], ys[-1]) == (0.0, 0.0, 1.0, 1.0)

    def test_inverse_round_trips(self):
        inverse = tuple((b, a) for a, b in MIGRATION.QUANTILE_MAP)
        for v in (0.1, 0.33, 0.42, 0.5, 0.66, 0.9):
            assert MIGRATION._interp(MIGRATION._interp(v, MIGRATION.QUANTILE_MAP), inverse) == pytest.approx(v)

    def test_order_is_preserved(self):
        for low, mod in ((0.30, 0.31), (0.40, 0.45), (0.2, 0.9), (0.6, 0.62)):
            a = MIGRATION._interp(low, MIGRATION.QUANTILE_MAP)
            b = MIGRATION._interp(mod, MIGRATION.QUANTILE_MAP)
            assert a < b
            assert MIGRATION._ordered(a, b)[0] < MIGRATION._ordered(a, b)[1]


def _migrate(target):
    from django.db import connection
    from django.db.migrations.executor import MigrationExecutor

    executor = MigrationExecutor(connection)
    executor.migrate([target])
    executor.loader.build_graph()
    return executor.loader.project_state([target]).apps


def migrate_to_latest():
    """Every app forward to its latest migration (leaves of the graph), so a
    test that rolled migrations back never leaves later tests with pending
    ones -- whatever the test order, and without naming the newest file."""
    from django.db import connection
    from django.db.migrations.executor import MigrationExecutor

    executor = MigrationExecutor(connection)
    executor.migrate(executor.loader.graph.leaf_nodes())


@pytest.mark.django_db(transaction=True)
class TestMigrationOnData:
    OLD = ('sysconfig', '0002_setting_validators')
    NEW = ('sysconfig', '0003_severity_score_scale')

    def _row(self, apps, low, mod):
        Setting = apps.get_model('sysconfig', 'SystemSetting')
        Setting.objects.update_or_create(pk=1, defaults={
            'severity_low_max': low, 'severity_moderate_max': mod})

    def _read(self, apps):
        row = apps.get_model('sysconfig', 'SystemSetting').objects.get(pk=1)
        return row.severity_low_max, row.severity_moderate_max

    def teardown_method(self):
        migrate_to_latest()

    def test_old_defaults_become_new_defaults_and_back(self):
        apps = _migrate(self.OLD)
        self._row(apps, 0.33, 0.66)
        assert self._read(_migrate(self.NEW)) == pytest.approx((0.50, 0.65))
        assert self._read(_migrate(self.OLD)) == pytest.approx((0.33, 0.66))

    def test_custom_values_are_mapped_not_clobbered(self):
        apps = _migrate(self.OLD)
        self._row(apps, 0.42, 0.50)
        low, mod = self._read(_migrate(self.NEW))
        assert (low, mod) != pytest.approx((0.50, 0.65))
        assert low == pytest.approx(MIGRATION._interp(0.42, MIGRATION.QUANTILE_MAP), abs=1e-3)
        assert mod == pytest.approx(MIGRATION._interp(0.50, MIGRATION.QUANTILE_MAP), abs=1e-3)
        assert low < mod
        back = self._read(_migrate(self.OLD))
        assert back == pytest.approx((0.42, 0.50), abs=2e-3)

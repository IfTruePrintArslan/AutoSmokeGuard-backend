"""
Plate-reading persistence: IdentifiedVehicle rows, the admin settings that
switch plate reading on and off, and the snapshot -> MLConfig mapping.

Reuses the fake ``mlcore`` from ``test_analysis`` so no model weights load.
"""
import copy

import pytest
from django.contrib import admin as django_admin
from django.forms import modelform_factory

from analysis.models import STATUS_DONE, AnalysisResult, IdentifiedVehicle
from analysis import services
from system_config import rules
from system_config.models import SystemSetting

from .test_analysis import (  # noqa: F401  (fixtures + helpers)
    FakePipeline, analyze, fake_mlcore, fake_result, inline_worker, media,
    media_factory,
)

SETTINGS_URL = '/api/settings'


def _vehicle(track, frame, smoke=False):
    record = {
        'vehicle_type': 'truck' if track == 0 else 'car',
        'bounding_box': {'x': 1, 'y': 2, 'w': 30, 'h': 40},
        'confidence': 0.9,
        'frame_number': frame,
        'timestamp_seconds': frame / 20,
        'crop_path': f'crops/v{track}_{frame}.jpg',
        'track_index': track,
        'smoke': None,
    }
    if smoke:
        record['smoke'] = {
            'mask_path': f'masks/m{track}_{frame}.png', 'intensity': 0.7,
            'severity': 'high', 'confidence': 0.8, 'area_ratio': 0.2,
            'opacity': 0.5,
        }
    return record


def plated_result():
    """Two tracks, five detection rows; track 0 read, track 1 skipped."""
    result = fake_result()
    result['vehicles'] = [
        _vehicle(0, 10, smoke=True), _vehicle(0, 20), _vehicle(0, 30),
        _vehicle(1, 12), _vehicle(1, 22),
    ]
    result['total_vehicles'] = 5
    result['identified_vehicles'] = [
        {'track_index': 0, 'vehicle_type': 'truck', 'representative': 1,
         'crop_path': 'crops/id0.jpg',
         'plate': {'status': 'read', 'text': 'LEB1234', 'year': '24',
                   'confidence': 0.91, 'frames_read': 3,
                   'box': {'x1': 1, 'y1': 2, 'x2': 30, 'y2': 12},
                   'image_path': 'plates/p0.jpg'}},
        {'track_index': 1, 'vehicle_type': 'car', 'representative': 3,
         'crop_path': 'crops/id1.jpg',
         'plate': {'status': 'skipped', 'text': '', 'year': '',
                   'confidence': None, 'frames_read': 0, 'box': None,
                   'image_path': None}},
    ]
    result['plate_run'] = {'status': 'ran', 'reason': '', 'elapsed_s': 0.2}
    return result


@pytest.mark.django_db
def test_worker_persists_identified_vehicles_and_links_detections(
        auth_client, media, fake_mlcore):
    fake_mlcore.pipeline.result_factory = plated_result
    response = analyze(auth_client, media)
    analysis = AnalysisResult.objects.get(pk=response.json()['analysis_id'])
    assert analysis.status == STATUS_DONE

    rows = {r.track_index: r for r in analysis.identified_vehicles.all()}
    assert set(rows) == {0, 1}
    assert analysis.vehicles.count() == 5
    for vehicle in analysis.vehicles.select_related('identified_vehicle'):
        assert vehicle.identified_vehicle is not None
        expected = 0 if vehicle.vehicle_type == 'truck' else 1
        assert vehicle.identified_vehicle.track_index == expected

    read = rows[0]
    assert read.plate_text == read.plate_text_auto == 'LEB1234'
    assert read.plate_status == 'read'
    assert read.plate_year == read.plate_year_auto == '24'
    assert read.plate_source == 'auto'
    assert read.frames_read == 3
    assert read.plate_box == {'x1': 1, 'y1': 2, 'x2': 30, 'y2': 12}
    assert read.plate_image_path.startswith(
        f'analyses/{analysis.analysis_id}/plates/')
    assert read.representative_detection.frame_number == 20
    assert rows[1].plate_status == 'skipped'
    assert rows[1].plate_image_path is None

    assert analysis.plate_counts == {'read': 1, 'skipped': 1}
    assert analysis.plate_run_status == 'ran'


@pytest.mark.django_db
def test_worker_tolerates_result_without_plate_keys(
        auth_client, media, fake_mlcore):
    response = analyze(auth_client, media)
    analysis = AnalysisResult.objects.get(pk=response.json()['analysis_id'])
    assert analysis.status == STATUS_DONE
    assert IdentifiedVehicle.objects.filter(analysis=analysis).count() == 0
    assert analysis.plate_run_status == ''
    assert analysis.plate_counts == {}
    assert analysis.vehicles.count() == 2
    assert all(v.identified_vehicle_id is None for v in analysis.vehicles.all())


@pytest.mark.django_db
def test_settings_snapshot_includes_plate_settings(settings_row):
    snapshot = settings_row.as_snapshot()
    assert snapshot['plate_reading_enabled'] is True
    assert snapshot['plate_confidence_threshold'] == pytest.approx(0.99)
    built = services.build_settings_snapshot(setting=settings_row)
    assert built['plate_reading_enabled'] is True
    assert built['plate_confidence_threshold'] == pytest.approx(0.99)


def test_plate_threshold_default_is_the_measured_099_everywhere():
    # Task 7 (ruling R18): over the admin range 0.30-0.99 the lowest threshold
    # whose `read` precision reached 90% on the P-LPCD evaluation split is
    # 0.99 (87 of 96).  One value in every layer.
    from mlcore import MLConfig
    field = SystemSetting._meta.get_field('plate_confidence_threshold')
    assert rules.PLATE_CONFIDENCE_DEFAULT == 0.99
    assert field.default == rules.PLATE_CONFIDENCE_DEFAULT
    assert MLConfig().plate_confidence_threshold == rules.PLATE_CONFIDENCE_DEFAULT
    # Bounds unchanged.
    assert (rules.PLATE_CONFIDENCE_MIN, rules.PLATE_CONFIDENCE_MAX) == (0.30, 0.99)


@pytest.mark.django_db
def test_plate_threshold_junk_and_missing_values_fall_back_to_the_default(settings_row):
    settings_row.plate_confidence_threshold = 0.55
    # A client cannot override the plate threshold per run: the stored value wins.
    built = services.build_settings_snapshot(
        setting=settings_row, overrides={'plate_confidence_threshold': 'junk'})
    assert built['plate_confidence_threshold'] == pytest.approx(0.55)
    # A junk stored value (written around the validators) gets the default.
    settings_row.plate_confidence_threshold = float('nan')
    built = services.build_settings_snapshot(setting=settings_row)
    assert built['plate_confidence_threshold'] == pytest.approx(0.99)
    # An old snapshot without the key gets the default too.
    assert services.build_ml_config({}).plate_confidence_threshold == pytest.approx(0.99)


@pytest.mark.django_db
@pytest.mark.parametrize('value', [0.2, 1.0])
def test_plate_threshold_bounds_rejected(admin_client, settings_row, value):
    # API
    response = admin_client.patch(
        SETTINGS_URL, {'plate_confidence_threshold': value}, format='json')
    assert response.status_code == 400
    assert 'plate_confidence_threshold' in response.json()['errors']
    # Django admin form (model field validators)
    form_class = modelform_factory(
        SystemSetting, fields=['plate_confidence_threshold'])
    form = form_class({'plate_confidence_threshold': value},
                      instance=settings_row)
    assert not form.is_valid()
    assert 'plate_confidence_threshold' in form.errors
    # the bounds themselves are accepted
    for ok in (rules.PLATE_CONFIDENCE_MIN, rules.PLATE_CONFIDENCE_MAX):
        response = admin_client.patch(
            SETTINGS_URL, {'plate_confidence_threshold': ok}, format='json')
        assert response.status_code == 200


@pytest.mark.django_db
def test_admin_registers_identified_inline():
    from analysis.admin import IdentifiedVehicleInline
    model_admin = django_admin.site._registry[AnalysisResult]
    assert IdentifiedVehicleInline in model_admin.inlines
    assert not IdentifiedVehicleInline(
        AnalysisResult, django_admin.site).has_add_permission(None)


@pytest.mark.django_db
@pytest.mark.parametrize('enabled,threshold', [(False, 0.55), (True, 0.8)])
def test_snapshot_reaches_mlconfig(
        auth_client, media, fake_mlcore, settings_row, enabled, threshold):
    settings_row.plate_reading_enabled = enabled
    settings_row.plate_confidence_threshold = threshold
    settings_row.save()
    analyze(auth_client, media)
    config = fake_mlcore.pipeline.calls[0]['config']
    assert config.kwargs['plate_enabled'] is enabled
    assert config.kwargs['plate_confidence_threshold'] == pytest.approx(threshold)


def _run_persist(analysis, result, tmp_path):
    from analysis import worker
    analysis.refresh_from_db()
    return worker._persist(analysis, result, tmp_path)


def _running(analysis):
    from analysis import worker
    from analysis.models import STATUS_RUNNING
    snapshot = worker.snapshot_with_owner(analysis.settings_snapshot or {})
    AnalysisResult.objects.filter(pk=analysis.pk).update(
        status=STATUS_RUNNING, settings_snapshot=snapshot)


@pytest.fixture
def running_analysis(auth_client, media, fake_mlcore):
    from .test_analysis import make_analysis
    analysis = make_analysis(auth_client.user, media, status='running')
    _running(analysis)
    return analysis


@pytest.mark.django_db
def test_repersist_replaces_identified_rows(running_analysis, tmp_path):
    for _ in range(2):
        _running(running_analysis)
        assert _run_persist(running_analysis, plated_result(), tmp_path)
    assert running_analysis.identified_vehicles.count() == 2
    assert running_analysis.vehicles.count() == 5


@pytest.mark.django_db
def test_malformed_identified_items_are_skipped(running_analysis, tmp_path):
    result = plated_result()
    result['identified_vehicles'] += [
        'x',
        {'track_index': 5, 'plate': None},
        {'track_index': 6, 'plate': {'status': 'read', 'confidence': 'abc'}},
        {'track_index': 7, 'plate': {'status': 'read', 'frames_read': 'n'}},
    ]
    result['plate_run'] = 'garbage'
    assert _run_persist(running_analysis, result, tmp_path)
    running_analysis.refresh_from_db()
    assert running_analysis.status == STATUS_DONE
    assert {r.track_index for r in running_analysis.identified_vehicles.all()} == {0, 1}
    assert running_analysis.plate_counts == {'read': 1, 'skipped': 1}
    assert running_analysis.plate_run_status == ''


@pytest.mark.django_db
def test_duplicate_track_first_wins_and_unknown_status_coerced(
        running_analysis, tmp_path):
    result = plated_result()
    dup = copy.deepcopy(result['identified_vehicles'][0])
    dup['plate']['text'] = 'ZZZ999'
    result['identified_vehicles'].append(dup)
    result['identified_vehicles'][1]['plate']['status'] = 'bogus'
    assert _run_persist(running_analysis, result, tmp_path)
    rows = {r.track_index: r for r in running_analysis.identified_vehicles.all()}
    assert len(rows) == 2
    assert rows[0].plate_text == 'LEB1234'
    assert rows[1].plate_status == 'skipped'


@pytest.mark.django_db
def test_non_finite_confidence_is_stored_as_null(running_analysis, tmp_path):
    result = plated_result()
    result['identified_vehicles'][0]['plate']['confidence'] = float('nan')
    result['identified_vehicles'][1]['plate']['confidence'] = float('inf')
    assert _run_persist(running_analysis, result, tmp_path)
    rows = {r.track_index: r for r in running_analysis.identified_vehicles.all()}
    assert rows[0].plate_confidence is None and rows[1].plate_confidence is None

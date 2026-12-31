"""
Tests for the system-configuration API (UC-09): ``GET``/``PATCH
/api/settings`` over the :class:`~system_config.models.SystemSetting`
singleton.

Grouped by concern: read access and authorisation, per-field and
cross-field validation, the CSV<->list format translation, partial-update
semantics, the computed ``runtime`` block (including its two documented
failure modes — no ``metrics.json``, no ``mlcore``), and the singleton
guarantee surviving repeated writes.
"""
import json
import sys

import pytest
from django.conf import settings as django_settings

from system_config.models import SystemSetting

from .utils import migrate_to_latest

SETTINGS_URL = '/api/settings'

#: Every top-level key the contract's ``SettingsObj`` promises.
CONTRACT_KEYS = {
    'allowed_image_formats', 'allowed_video_formats', 'max_upload_mb',
    'confidence_threshold', 'smoke_mask_threshold', 'severity_low_max',
    'severity_moderate_max', 'frame_sample_rate', 'auto_generate_pdf',
    'max_video_seconds', 'plate_reading_enabled',
    'plate_confidence_threshold', 'updated_at', 'updated_by', 'runtime',
}
RUNTIME_KEYS = {
    'device', 'detector_model', 'segmenter_mode', 'yolo_weights_present',
    'segmenter_weights_present', 'smoke_map', 'smoke_detector', 'worker_threads', 'model_metrics',
}


def test_runtime_detector_model_is_an_id_not_a_path(settings):
    from system_config.serializers import _runtime_snapshot
    from analysis.services import default_model_name
    value = _runtime_snapshot()['detector_model']
    assert value == default_model_name()
    assert '/' not in value and not value.endswith('.pt')


# ---------------------------------------------------------------------------
# Read access
# ---------------------------------------------------------------------------

@pytest.mark.django_db
class TestGet:

    def test_normal_user_gets_full_object_with_list_formats(
            self, auth_client, settings_row):
        response = auth_client.get(SETTINGS_URL)

        assert response.status_code == 200
        data = response.data
        assert CONTRACT_KEYS <= set(data)
        assert data['allowed_image_formats'] == ['jpg', 'jpeg', 'png']
        assert data['allowed_video_formats'] == ['mp4', 'avi', 'mov']
        assert isinstance(data['allowed_image_formats'], list)
        assert isinstance(data['allowed_video_formats'], list)
        assert RUNTIME_KEYS == set(data['runtime'])

    def test_anonymous_is_rejected(self, api):
        response = api.get(SETTINGS_URL)

        assert response.status_code == 401


# ---------------------------------------------------------------------------
# Write authorisation
# ---------------------------------------------------------------------------

@pytest.mark.django_db
class TestPatchAuthorisation:

    def test_normal_user_gets_403_admin_required(self, auth_client, settings_row):
        response = auth_client.patch(
            SETTINGS_URL, {'max_upload_mb': 100}, format='json')

        assert response.status_code == 403
        assert response.data['code'] == 'admin_required'

    def test_anonymous_is_rejected(self, api):
        response = api.patch(SETTINGS_URL, {'max_upload_mb': 100}, format='json')

        assert response.status_code == 401

    def test_admin_updates_value_and_stamps_audit_columns(
            self, admin_client, settings_row):
        response = admin_client.patch(
            SETTINGS_URL, {'max_upload_mb': 256}, format='json')

        assert response.status_code == 200
        assert CONTRACT_KEYS <= set(response.data)
        assert response.data['max_upload_mb'] == 256
        assert response.data['updated_by'] == admin_client.user.email

        settings_row.refresh_from_db()
        assert settings_row.max_upload_mb == 256
        assert settings_row.updated_by_id == admin_client.user.user_id


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.mark.django_db
class TestValidation:

    def test_severity_low_max_must_be_below_moderate_when_both_sent(
            self, admin_client, settings_row):
        response = admin_client.patch(SETTINGS_URL, {
            'severity_low_max': 0.9, 'severity_moderate_max': 0.5,
        }, format='json')

        assert response.status_code == 400
        assert 'severity_low_max' in response.data['errors']

    def test_severity_low_max_checked_against_existing_moderate(
            self, admin_client, settings_row):
        # default severity_moderate_max is 0.66; sending only the low side
        # must still be compared against it.
        response = admin_client.patch(
            SETTINGS_URL, {'severity_low_max': 0.9}, format='json')

        assert response.status_code == 400
        assert 'severity_low_max' in response.data['errors']

    @pytest.mark.parametrize('field,value', [
        ('confidence_threshold', 1.5),
        ('confidence_threshold', -0.01),
        ('smoke_mask_threshold', 1.01),
        ('severity_low_max', 2),
        ('severity_moderate_max', -1),
    ])
    def test_thresholds_out_of_range(
            self, admin_client, settings_row, field, value):
        response = admin_client.patch(SETTINGS_URL, {field: value}, format='json')

        assert response.status_code == 400
        assert field in response.data['errors']

    def test_max_upload_mb_zero_rejected(self, admin_client, settings_row):
        response = admin_client.patch(
            SETTINGS_URL, {'max_upload_mb': 0}, format='json')

        assert response.status_code == 400
        assert 'max_upload_mb' in response.data['errors']

    def test_frame_sample_rate_zero_rejected(self, admin_client, settings_row):
        response = admin_client.patch(
            SETTINGS_URL, {'frame_sample_rate': 0}, format='json')

        assert response.status_code == 400
        assert 'frame_sample_rate' in response.data['errors']

    def test_max_video_seconds_too_large_rejected(self, admin_client, settings_row):
        response = admin_client.patch(
            SETTINGS_URL, {'max_video_seconds': 99999}, format='json')

        assert response.status_code == 400
        assert 'max_video_seconds' in response.data['errors']


# ---------------------------------------------------------------------------
# Format list <-> CSV translation
# ---------------------------------------------------------------------------

@pytest.mark.django_db
class TestFormatNormalisation:

    def test_messy_input_is_normalised_and_deduplicated(
            self, admin_client, settings_row):
        response = admin_client.patch(SETTINGS_URL, {
            'allowed_image_formats': ['  .JPG ', 'png', 'png'],
        }, format='json')

        assert response.status_code == 200
        assert response.data['allowed_image_formats'] == ['jpg', 'png']

        settings_row.refresh_from_db()
        assert settings_row.allowed_image_formats == 'jpg,png'

    def test_empty_list_rejected(self, admin_client, settings_row):
        response = admin_client.patch(
            SETTINGS_URL, {'allowed_image_formats': []}, format='json')

        assert response.status_code == 400
        assert 'allowed_image_formats' in response.data['errors']

    def test_unsupported_format_names_the_supported_list(
            self, admin_client, settings_row):
        response = admin_client.patch(
            SETTINGS_URL, {'allowed_image_formats': ['exe']}, format='json')

        assert response.status_code == 400
        message = ' '.join(response.data['errors']['allowed_image_formats'])
        assert 'exe' in message
        for supported in ('jpg', 'jpeg', 'png', 'bmp', 'webp'):
            assert supported in message

    def test_token_with_dot_slash_or_space_rejected(
            self, admin_client, settings_row):
        response = admin_client.patch(
            SETTINGS_URL, {'allowed_video_formats': ['mp/4']}, format='json')

        assert response.status_code == 400
        assert 'allowed_video_formats' in response.data['errors']

    def test_non_list_non_string_rejected(self, admin_client, settings_row):
        response = admin_client.patch(
            SETTINGS_URL, {'allowed_image_formats': 42}, format='json')

        assert response.status_code == 400
        assert 'allowed_image_formats' in response.data['errors']

    @pytest.mark.parametrize('field', [
        'allowed_image_formats', 'allowed_video_formats'])
    @pytest.mark.parametrize('value', ['mp4', 'mp4,avi', 'j p g'])
    def test_bare_string_rejected_with_list_message(
            self, admin_client, settings_row, field, value):
        before = getattr(settings_row, field)
        response = admin_client.patch(
            SETTINGS_URL, {field: value}, format='json')

        assert response.status_code == 400
        assert field in response.data['errors']
        message = ' '.join(response.data['errors'][field])
        assert 'Expected a list of format names.' in message
        settings_row.refresh_from_db()
        assert getattr(settings_row, field) == before

    @pytest.mark.parametrize('field', [
        'allowed_image_formats', 'allowed_video_formats'])
    @pytest.mark.parametrize('value', [7, {'0': 'mp4'}])
    def test_number_or_object_rejected(
            self, admin_client, settings_row, field, value):
        response = admin_client.patch(
            SETTINGS_URL, {field: value}, format='json')

        assert response.status_code == 400
        assert field in response.data['errors']

    def test_video_list_is_accepted_and_normalised(
            self, admin_client, settings_row):
        response = admin_client.patch(SETTINGS_URL, {
            'allowed_video_formats': [' MP4 ', '.mov'],
        }, format='json')

        assert response.status_code == 200
        assert response.data['allowed_video_formats'] == ['mp4', 'mov']
        settings_row.refresh_from_db()
        assert settings_row.allowed_video_formats == 'mp4,mov'

    def test_list_with_invalid_token_still_rejected(
            self, admin_client, settings_row):
        response = admin_client.patch(SETTINGS_URL, {
            'allowed_video_formats': ['mp4', 'mp/4'],
        }, format='json')

        assert response.status_code == 400
        assert 'allowed_video_formats' in response.data['errors']


# ---------------------------------------------------------------------------
# Partial update semantics
# ---------------------------------------------------------------------------

@pytest.mark.django_db
class TestPartialUpdate:

    def test_untouched_fields_keep_their_values(self, admin_client, settings_row):
        original_video_formats = settings_row.allowed_video_formats
        original_mask_threshold = settings_row.smoke_mask_threshold

        response = admin_client.patch(
            SETTINGS_URL, {'max_upload_mb': 200}, format='json')

        assert response.status_code == 200
        settings_row.refresh_from_db()
        assert settings_row.max_upload_mb == 200
        assert settings_row.allowed_video_formats == original_video_formats
        assert settings_row.smoke_mask_threshold == pytest.approx(original_mask_threshold)


# ---------------------------------------------------------------------------
# The computed `runtime` block
# ---------------------------------------------------------------------------

@pytest.mark.django_db
class TestRuntimeBlock:

    def test_model_metrics_null_when_metrics_file_absent(
            self, auth_client, settings_row, monkeypatch, tmp_path):
        monkeypatch.setitem(django_settings.ASG, 'ML_ASSETS_DIR', tmp_path)

        response = auth_client.get(SETTINGS_URL)

        assert response.status_code == 200
        assert response.data['runtime']['model_metrics'] is None

    def test_model_metrics_parsed_from_metrics_json(
            self, auth_client, settings_row, monkeypatch, tmp_path):
        (tmp_path / 'metrics.json').write_text(json.dumps({
            'val': {
                'dice': 0.876543, 'iou': 0.7912, 'pixel_accuracy': 0.941,
                'precision': 0.9, 'recall': 0.85, 'f1': 0.87,
            },
            'val_at_0.5': {'dice': 0.5},
        }))
        monkeypatch.setitem(django_settings.ASG, 'ML_ASSETS_DIR', tmp_path)

        response = auth_client.get(SETTINGS_URL)

        assert response.status_code == 200
        assert response.data['runtime']['model_metrics'] == {
            'dice': 0.876543, 'iou': 0.7912, 'pixel_accuracy': 0.941,
        }

    def test_model_metrics_null_when_file_is_unparseable(
            self, auth_client, settings_row, monkeypatch, tmp_path):
        (tmp_path / 'metrics.json').write_text('{not valid json')
        monkeypatch.setitem(django_settings.ASG, 'ML_ASSETS_DIR', tmp_path)

        response = auth_client.get(SETTINGS_URL)

        assert response.status_code == 200
        assert response.data['runtime']['model_metrics'] is None

    def test_runtime_survives_a_missing_mlcore(
            self, auth_client, settings_row, monkeypatch):
        monkeypatch.setitem(sys.modules, 'mlcore', None)
        monkeypatch.setitem(sys.modules, 'mlcore.smoke_map', None)

        response = auth_client.get(SETTINGS_URL)

        assert response.status_code == 200
        runtime = response.data['runtime']
        assert runtime['device'] == 'unknown'
        assert runtime['segmenter_mode'] == 'unknown'
        assert runtime['smoke_map'] is False


@pytest.mark.parametrize('smoke_map, segmenter, dbnet, name', [
    (True, True, True, 'Smoke map (DINOv3)'),
    (False, True, True, 'Backup: DB-Net with SmokeUNet (videos), SmokeUNet (photos)'),
    (False, True, False, 'Backup: SmokeUNet'),
    (False, False, True, 'Backup: simple image filter'),
])
def test_the_runtime_names_the_active_smoke_detector(monkeypatch, tmp_path, smoke_map, segmenter, dbnet, name):
    from system_config.serializers import _active_smoke_detector

    weights = tmp_path / 'dbnet.pt'
    if dbnet:
        weights.write_bytes(b'x')
    monkeypatch.setenv('ASG_DBNET_WEIGHTS', str(weights))
    monkeypatch.delenv('ASG_SMOKE_SOURCE', raising=False)

    assert _active_smoke_detector(smoke_map, segmenter) == name


# ---------------------------------------------------------------------------
# Singleton guarantee
# ---------------------------------------------------------------------------

@pytest.mark.django_db
class TestSingletonRoundTrip:

    def test_two_patches_still_a_single_row(self, admin_client, settings_row):
        first = admin_client.patch(
            SETTINGS_URL, {'max_upload_mb': 111}, format='json')
        second = admin_client.patch(
            SETTINGS_URL, {'max_upload_mb': 222}, format='json')

        assert first.status_code == 200
        assert second.status_code == 200
        assert SystemSetting.objects.count() == 1
        assert SystemSetting.objects.get().max_upload_mb == 222


# ---------------------------------------------------------------------------
# Shared validation rules: Django admin form + API bounds (B-L6-2, B-L6-7)
# ---------------------------------------------------------------------------

from django.contrib.auth import get_user_model  # noqa: E402
from django.test import Client  # noqa: E402

from analysis import services as analysis_services  # noqa: E402
from system_config import rules  # noqa: E402

ADMIN_URL = '/admin/sysconfig/systemsetting/1/change/'


def _valid_admin_post(**overrides):
    data = {
        'allowed_image_formats': 'jpg,jpeg,png',
        'allowed_video_formats': 'mp4,avi,mov',
        'max_upload_mb': 512, 'max_video_seconds': 300,
        'confidence_threshold': 0.35, 'smoke_mask_threshold': 0.5,
        'severity_low_max': 0.33, 'severity_moderate_max': 0.66,
        'frame_sample_rate': 5, 'auto_generate_pdf': 'on',
        'plate_reading_enabled': 'on', 'plate_confidence_threshold': 0.7,
    }
    data.update(overrides)
    return data


@pytest.fixture
def django_admin_client(settings_row):
    user = get_user_model().objects.create_superuser(
        email='dj-admin@example.com', password='Passw0rd!x', full_name='DJ')
    client = Client()
    client.force_login(user)
    return client


@pytest.mark.django_db
class TestDjangoAdminValidation:

    def test_valid_save_works_and_normalises_formats(
            self, django_admin_client, settings_row):
        response = django_admin_client.post(ADMIN_URL, _valid_admin_post(
            max_upload_mb=100, allowed_image_formats='JPG, .png'))

        assert response.status_code == 302
        row = SystemSetting.objects.get(pk=1)
        assert row.max_upload_mb == 100
        assert row.allowed_image_formats == 'jpg,png'

    @pytest.mark.parametrize('field,value', [
        ('max_upload_mb', -5),
        ('max_upload_mb', 99999),
        ('max_video_seconds', 0),
        ('frame_sample_rate', 0),
        ('frame_sample_rate', 61),
        ('confidence_threshold', 5),
        ('confidence_threshold', 0),
        ('confidence_threshold', 1),
        ('smoke_mask_threshold', 1),
        ('severity_low_max', 1.5),
        ('allowed_image_formats', 'xyz'),
        ('allowed_image_formats', 'j p g'),
        ('allowed_video_formats', 'jpg'),
        ('allowed_video_formats', ' , '),
    ])
    def test_invalid_value_is_refused_and_row_unchanged(
            self, django_admin_client, settings_row, field, value):
        before = SystemSetting.objects.values().get(pk=1)

        response = django_admin_client.post(
            ADMIN_URL, _valid_admin_post(**{field: value}))

        assert response.status_code == 200  # form re-rendered with errors
        assert field in response.context['adminform'].form.errors
        assert SystemSetting.objects.values().get(pk=1) == before

    def test_severity_order_is_refused(self, django_admin_client, settings_row):
        before = SystemSetting.objects.values().get(pk=1)

        response = django_admin_client.post(ADMIN_URL, _valid_admin_post(
            severity_low_max=0.9, severity_moderate_max=0.1))

        assert response.status_code == 200
        assert 'severity_low_max' in response.context['adminform'].form.errors
        assert SystemSetting.objects.values().get(pk=1) == before

    def test_legacy_invalid_row_does_not_break_bare_save_or_api_read(
            self, admin_client, settings_row):
        SystemSetting.objects.filter(pk=1).update(
            max_upload_mb=-5, confidence_threshold=5)

        row = SystemSetting.get_solo()
        row.save()  # validators run on clean(), never on save()

        assert admin_client.get(SETTINGS_URL).status_code == 200


@pytest.mark.django_db
class TestBoundsMatchAnalysisClamp:

    def test_clamp_constants_are_the_saved_bounds(self):
        assert analysis_services.CONFIDENCE_MIN == rules.CONFIDENCE_MIN
        assert analysis_services.CONFIDENCE_MAX == rules.CONFIDENCE_MAX
        assert analysis_services.MASK_THRESHOLD_MIN == rules.MASK_THRESHOLD_MIN
        assert analysis_services.MASK_THRESHOLD_MAX == rules.MASK_THRESHOLD_MAX

    @pytest.mark.parametrize('field,value', [
        ('confidence_threshold', 0), ('confidence_threshold', 1),
        ('confidence_threshold', 0.04), ('confidence_threshold', 0.96),
        ('smoke_mask_threshold', 0), ('smoke_mask_threshold', 1),
    ])
    def test_api_rejects_values_the_analysis_would_clamp(
            self, admin_client, settings_row, field, value):
        response = admin_client.patch(SETTINGS_URL, {field: value}, format='json')

        assert response.status_code == 400
        assert field in response.data['errors']

    @pytest.mark.parametrize('field,value', [
        ('confidence_threshold', rules.CONFIDENCE_MIN),
        ('confidence_threshold', rules.CONFIDENCE_MAX),
        ('smoke_mask_threshold', rules.MASK_THRESHOLD_MIN),
        ('smoke_mask_threshold', rules.MASK_THRESHOLD_MAX),
    ])
    def test_api_accepts_the_boundary_values(
            self, admin_client, settings_row, field, value):
        response = admin_client.patch(SETTINGS_URL, {field: value}, format='json')

        assert response.status_code == 200
        assert response.data[field] == value


# ---------------------------------------------------------------------------
# Optimistic concurrency (B-L6-5)
# ---------------------------------------------------------------------------

@pytest.mark.django_db
class TestOptimisticConcurrency:

    def _loaded(self, client):
        return client.get(SETTINGS_URL).data['updated_at']

    def test_matching_expected_updated_at_applies_and_advances_stamp(
            self, admin_client, settings_row):
        loaded = self._loaded(admin_client)

        response = admin_client.patch(SETTINGS_URL, {
            'max_upload_mb': 100, 'expected_updated_at': loaded,
        }, format='json')

        assert response.status_code == 200
        assert response.data['max_upload_mb'] == 100
        assert response.data['updated_at'] != loaded
        assert 'expected_updated_at' not in response.data

    def test_stale_expected_updated_at_gets_409_with_current_settings(
            self, admin_client, user_factory, settings_row):
        loaded = self._loaded(admin_client)
        # A second admin saves first.
        from rest_framework.test import APIClient
        from tests.conftest import authenticate
        other = authenticate(APIClient(), user_factory(role='admin'))
        assert other.patch(SETTINGS_URL, {'max_upload_mb': 77},
                           format='json').status_code == 200

        response = admin_client.patch(SETTINGS_URL, {
            'max_upload_mb': 100, 'expected_updated_at': loaded,
        }, format='json')

        assert response.status_code == 409
        assert response.data['code'] == 'settings_conflict'
        assert response.data['current']['max_upload_mb'] == 77
        assert CONTRACT_KEYS <= set(response.data['current'])
        assert SystemSetting.objects.get(pk=1).max_upload_mb == 77

    def test_overwrite_with_fresh_stamp_from_409_succeeds(
            self, admin_client, settings_row):
        loaded = self._loaded(admin_client)
        admin_client.patch(SETTINGS_URL, {'max_upload_mb': 77}, format='json')
        conflict = admin_client.patch(SETTINGS_URL, {
            'max_upload_mb': 100, 'expected_updated_at': loaded,
        }, format='json')
        assert conflict.status_code == 409

        retry = admin_client.patch(SETTINGS_URL, {
            'max_upload_mb': 100,
            'expected_updated_at': conflict.data['current']['updated_at'],
        }, format='json')

        assert retry.status_code == 200
        assert retry.data['max_upload_mb'] == 100

    def test_absent_precondition_keeps_last_write_wins(
            self, admin_client, settings_row):
        admin_client.patch(SETTINGS_URL, {'max_upload_mb': 77}, format='json')

        response = admin_client.patch(
            SETTINGS_URL, {'max_upload_mb': 100}, format='json')

        assert response.status_code == 200
        assert response.data['max_upload_mb'] == 100

    def test_malformed_expected_updated_at_is_400(
            self, admin_client, settings_row):
        response = admin_client.patch(SETTINGS_URL, {
            'max_upload_mb': 100, 'expected_updated_at': 'yesterday',
        }, format='json')

        assert response.status_code == 400
        assert 'expected_updated_at' in response.data['errors']
        assert SystemSetting.objects.get(pk=1).max_upload_mb == 512

    def test_stale_precondition_is_checked_before_validation(
            self, admin_client, settings_row):
        loaded = self._loaded(admin_client)
        admin_client.patch(SETTINGS_URL, {'max_upload_mb': 77}, format='json')

        response = admin_client.patch(SETTINGS_URL, {
            'max_upload_mb': -1, 'expected_updated_at': loaded,
        }, format='json')

        assert response.status_code == 409

    def test_non_admin_still_403_even_with_precondition(
            self, auth_client, settings_row):
        response = auth_client.patch(SETTINGS_URL, {
            'max_upload_mb': 100,
            'expected_updated_at': '2020-01-01T00:00:00Z',
        }, format='json')

        assert response.status_code == 403


# ===========================================================================
# Migration 0005: the measured plate-threshold default reaches existing rows
# ===========================================================================

def _migrate_to(target):
    from django.db import connection
    from django.db.migrations.executor import MigrationExecutor

    executor = MigrationExecutor(connection)
    executor.migrate([target])
    executor.loader.build_graph()
    return executor.loader.project_state([target]).apps


@pytest.mark.django_db(transaction=True)
class TestPlateThresholdDefaultMigration:
    """0005 moves a row still on the old default 0.70 (never changed by an
    admin) to the measured 0.99; any other value is the admin's and stays.
    The reverse step is a no-op."""

    BEFORE = ('sysconfig', '0004_plate_settings')
    AFTER = ('sysconfig', '0005_plate_confidence_default_099')

    def teardown_method(self):
        migrate_to_latest()

    @staticmethod
    def _store(apps, value):
        apps.get_model('sysconfig', 'SystemSetting').objects.update_or_create(
            pk=1, defaults={'plate_confidence_threshold': value})

    @staticmethod
    def _stored(apps):
        return apps.get_model('sysconfig', 'SystemSetting').objects.get(
            pk=1).plate_confidence_threshold

    @pytest.mark.parametrize('stored, expected', [
        (0.70, 0.99),     # the old default: never changed by an admin
        (0.55, 0.55),     # an admin's value is left alone
        (0.71, 0.71),
        (0.90, 0.90),
    ])
    def test_only_the_untouched_old_default_moves(self, stored, expected):
        self._store(_migrate_to(self.BEFORE), stored)
        assert self._stored(_migrate_to(self.AFTER)) == pytest.approx(expected)

    def test_reverse_leaves_stored_values_alone(self):
        self._store(_migrate_to(self.BEFORE), 0.70)
        assert self._stored(_migrate_to(self.AFTER)) == pytest.approx(0.99)
        assert self._stored(_migrate_to(self.BEFORE)) == pytest.approx(0.99)

"""
One authorisation rule for "administrator" across every endpoint.

App-level privileges (cross-user media/report/analysis access, settings
PATCH) follow ``User.role == 'admin'`` and nothing else.  ``is_staff`` only
opens the Django ``/admin/`` site; it must not widen API data access.
"""
import pytest
from django.contrib.auth import get_user_model
from rest_framework.test import APIClient

from reports.services import generate_report_for_analysis
from uploads.models import UploadedMedia

from .conftest import DEFAULT_TEST_PASSWORD, authenticate
from .test_reports import _make_analysis, _make_media

PERSONAS = ['plain', 'staff_role_user', 'admin_role', 'superuser']
APP_ADMINS = {'admin_role', 'superuser'}


@pytest.fixture
def make_persona(db, user_factory):
    def _make(name):
        if name == 'plain':
            user = user_factory()
        elif name == 'staff_role_user':
            user = user_factory(is_staff=True)
        elif name == 'admin_role':
            user = user_factory(role='admin')
        else:
            user = get_user_model().objects.create_superuser(
                email='root-matrix@example.com', password=DEFAULT_TEST_PASSWORD,
            )
        return authenticate(APIClient(), user)
    return _make


@pytest.fixture
def victim_data(db, user_factory):
    owner = user_factory()
    media = _make_media(owner)
    analysis = _make_analysis(owner, media=media)
    report = generate_report_for_analysis(analysis)
    return owner, media, analysis, report


@pytest.mark.django_db
@pytest.mark.parametrize('persona', PERSONAS)
class TestSingleAdminRule:

    def test_media_list_and_delete(self, persona, make_persona, victim_data):
        _owner, media, _a, _r = victim_data
        client = make_persona(persona)
        is_admin = persona in APP_ADMINS

        ids = {r['media_id'] for r in client.get('/api/media').data['results']}
        assert (str(media.media_id) in ids) is is_admin

        response = client.delete(f'/api/media/{media.media_id}')
        assert response.status_code == (204 if is_admin else 404)
        assert UploadedMedia.objects.filter(
            media_id=media.media_id).exists() is (not is_admin)

    def test_reports_list_detail_download(self, persona, make_persona, victim_data):
        _o, _m, _a, report = victim_data
        client = make_persona(persona)
        is_admin = persona in APP_ADMINS

        ids = {r['report_id'] for r in client.get('/api/reports').data['results']}
        assert (str(report.report_id) in ids) is is_admin
        want = 200 if is_admin else 404
        assert client.get(f'/api/report/{report.report_id}').status_code == want
        assert client.get(
            f'/api/download-report/{report.report_id}').status_code == want

    def test_analysis_detail(self, persona, make_persona, victim_data):
        _o, _m, analysis, _r = victim_data
        client = make_persona(persona)
        response = client.get(f'/api/analysis/{analysis.analysis_id}')
        assert response.status_code == (200 if persona in APP_ADMINS else 404)

    def test_settings_patch(self, persona, make_persona, settings_row):
        client = make_persona(persona)
        response = client.patch('/api/settings', {'max_upload_mb': 100},
                                format='json')
        if persona in APP_ADMINS:
            assert response.status_code == 200
        else:
            assert response.status_code == 403
            assert response.data['code'] == 'admin_required'


@pytest.mark.django_db
def test_superuser_created_via_manager_has_admin_role():
    user = get_user_model().objects.create_superuser(
        email='su@example.com', password='x')
    assert user.role == 'admin' and user.is_admin is True


@pytest.mark.django_db
def test_staff_flag_alone_is_not_an_app_admin(user_factory):
    assert user_factory(is_staff=True).is_admin is False

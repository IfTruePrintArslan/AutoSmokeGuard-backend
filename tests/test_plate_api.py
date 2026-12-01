"""Plate API: identified vehicles on the detail, the correction endpoint, plate search."""
import logging

import pytest
from django.utils import timezone

from analysis.models import (
    AnalysisResult, DetectedVehicle, IdentifiedVehicle, SmokeRegion,
)
from reports.models import GeneratedReport

from .conftest import authenticate, signed_media_path
from .test_analysis import make_analysis, media, media_factory  # noqa: F401


def _identified(analysis, track=0, text='LEA1234', **kw):
    fields = dict(
        analysis=analysis, track_index=track, vehicle_type='car',
        crop_path=f'crops/id{track}.jpg', plate_image_path=f'plates/p{track}.jpg',
        plate_status='read', plate_text_auto=text, plate_text=text,
        plate_year='24', plate_year_auto='24', plate_confidence=0.9,
    )
    fields.update(kw)
    return IdentifiedVehicle.objects.create(**fields)


def _detection(analysis, ident, smoke=False, frame=1):
    det = DetectedVehicle.objects.create(
        analysis=analysis, vehicle_type='car', confidence=0.9,
        frame_number=frame, identified_vehicle=ident,
        bounding_box={'x': 1, 'y': 2, 'w': 3, 'h': 4}, crop_path='crops/d.jpg',
    )
    if smoke:
        SmokeRegion.objects.create(
            vehicle=det, mask_path='masks/m.png', intensity=0.5,
            severity='high', confidence=0.8, area_ratio=0.1, opacity=0.5)
    return det


def _patch(client, analysis, ident, text):
    return client.patch(
        f'/api/analysis/{analysis.analysis_id}/identified-vehicles/{ident.id}/plate',
        {'plate_text': text}, format='json')


@pytest.fixture
def ticking_clock(monkeypatch):
    """Strictly increasing ``timezone.now`` (coarse Windows clocks tick ~15.6 ms)."""
    from datetime import timedelta
    from django.utils import timezone as dj_timezone
    real_now, ticks = dj_timezone.now, iter(range(1, 100_000))
    monkeypatch.setattr(
        dj_timezone, 'now',
        lambda: real_now() + timedelta(microseconds=next(ticks)))


@pytest.fixture
def seeded(auth_client, media):  # noqa: F811
    analysis = make_analysis(auth_client.user, media)
    ident = _identified(analysis)
    return analysis, ident


@pytest.mark.django_db
def test_detail_lists_identified_vehicles_with_signed_urls(auth_client, media):
    analysis = make_analysis(
        auth_client.user, media, plate_run_status='ran',
        plate_counts={'read': 2})
    smoky = _identified(analysis, 0)
    clean = _identified(analysis, 1, plate_status='skipped', plate_text='',
                        plate_text_auto='', plate_image_path=None)
    _detection(analysis, smoky, smoke=True)
    _detection(analysis, smoky, frame=2)
    _detection(analysis, clean, frame=3)
    body = auth_client.get(f'/api/analysis/{analysis.analysis_id}').json()
    assert body['plate_run'] == {'status': 'ran', 'reason': '',
                                 'counts': {'read': 2}}
    assert body['report_stale'] is False
    rows = {r['track_index']: r for r in body['identified_vehicles']}
    assert set(rows) == {0, 1}
    a = rows[0]
    assert a['has_smoke'] is True and rows[1]['has_smoke'] is False
    assert a['detections'] == 2 and a['vehicle_type'] == 'car'
    assert signed_media_path(a['crop']) == 'crops/id0.jpg'
    assert signed_media_path(a['plate']['image']) == 'plates/p0.jpg'
    assert a['plate']['text'] == 'LEA1234'
    assert a['plate']['display'] == 'LEA-1234'
    assert a['plate']['text_auto'] == 'LEA1234'
    assert a['plate']['year'] == '24' and a['plate']['status'] == 'read'
    assert a['plate']['year_auto'] == '24'
    assert a['plate']['source'] == 'auto'
    assert a['plate']['corrected_at'] is None and a['plate']['corrected_by'] is None
    assert rows[1]['plate']['image'] is None
    assert all('identified_vehicle_id' in v for v in body['vehicles'])
    assert {v['identified_vehicle_id'] for v in body['vehicles']} == {
        str(smoky.id), str(clean.id)}


@pytest.mark.django_db
def test_detail_for_pre_feature_analysis_has_empty_plates(auth_client, media):
    analysis = make_analysis(auth_client.user, media)
    body = auth_client.get(f'/api/analysis/{analysis.analysis_id}').json()
    assert body['identified_vehicles'] == []
    assert body['plate_run']['status'] == ''
    assert body['report_stale'] is False


@pytest.mark.django_db
def test_patch_plate_normalises_and_marks_officer(auth_client, seeded):
    analysis, ident = seeded
    r = _patch(auth_client, analysis, ident, 'lea 1234')
    assert r.status_code == 200, r.content
    p = r.json()['plate']
    assert p['text'] == 'LEA1234' and p['display'] == 'LEA-1234'
    assert p['source'] == 'officer' and p['text_auto'] == 'LEA1234'
    assert p['corrected_at'] and p['corrected_by']
    ident.refresh_from_db()
    assert ident.plate_source == 'officer'
    assert ident.plate_corrected_by == auth_client.user


@pytest.mark.django_db
def test_patch_plate_keeps_year_and_allows_personalised(auth_client, seeded):
    analysis, ident = seeded
    r = _patch(auth_client, analysis, ident, 'ABCD')
    assert r.status_code == 200
    assert r.json()['plate']['text'] == 'ABCD'
    r = _patch(auth_client, analysis, ident, 'LEB 1234 25')
    assert r.json()['plate']['text'] == 'LEB1234'
    assert r.json()['plate']['year'] == '25'
    # A plate typed without a year means no year.
    r = _patch(auth_client, analysis, ident, 'LEB 1234')
    assert r.json()['plate']['year'] == ''
    assert r.json()['plate']['year_auto'] == '24'
    # Reverting restores the automatic year.
    r = _patch(auth_client, analysis, ident, '')
    assert r.json()['plate']['year'] == '24'


@pytest.mark.django_db
@pytest.mark.parametrize('bad', ['!!!', 'ABCDEFGHIJK1', 'ابت'])
def test_patch_plate_rejects_bad_input(auth_client, seeded, bad):
    analysis, ident = seeded
    r = _patch(auth_client, analysis, ident, bad)
    assert r.status_code == 400
    assert r.json()['errors']['plate_text'] == [
        'Enter 2–10 letters and digits, e.g. LEA-1234.']
    ident.refresh_from_db()
    assert ident.plate_source == 'auto'


@pytest.mark.django_db
@pytest.mark.parametrize('blank', ['', '   '])
def test_patch_plate_empty_reverts_to_auto(auth_client, seeded, blank):
    analysis, ident = seeded
    _patch(auth_client, analysis, ident, 'XYZ 999')
    r = _patch(auth_client, analysis, ident, blank)
    assert r.status_code == 200
    p = r.json()['plate']
    assert p['text'] == 'LEA1234' and p['source'] == 'auto'
    assert p['corrected_at'] is None and p['corrected_by'] is None


@pytest.mark.django_db
def test_patch_plate_forbidden_for_other_user(user_factory, auth_client, seeded):
    from rest_framework.test import APIClient
    analysis, ident = seeded
    other = authenticate(APIClient(), user_factory())
    assert _patch(other, analysis, ident, 'ABC 123').status_code == 404
    admin = authenticate(APIClient(), user_factory(role='admin'))
    assert _patch(admin, analysis, ident, 'ABC 123').status_code == 200


@pytest.mark.django_db
def test_patch_unknown_identified_vehicle_is_404(auth_client, seeded):
    import uuid
    analysis, _ = seeded
    r = auth_client.patch(
        f'/api/analysis/{analysis.analysis_id}/identified-vehicles/{uuid.uuid4()}/plate',
        {'plate_text': 'ABC123'}, format='json')
    assert r.status_code == 404


@pytest.mark.django_db
def test_patch_marks_report_stale_and_regenerate_clears(
        auth_client, seeded, monkeypatch, ticking_clock):
    analysis, ident = seeded
    # No report yet: the change is stamped, but nothing is "stale" to show.
    _patch(auth_client, analysis, ident, 'ABC 123')
    analysis.refresh_from_db()
    assert analysis.report_stale_at is not None
    body = auth_client.get(f'/api/analysis/{analysis.analysis_id}').json()
    assert body['report_stale'] is False

    report = GeneratedReport.objects.create(
        analysis=analysis, report_path='reports/x.pdf')
    _patch(auth_client, analysis, ident, 'ABC 124')
    analysis.refresh_from_db()
    assert analysis.report_stale_at is not None
    body = auth_client.get(f'/api/analysis/{analysis.analysis_id}').json()
    assert body['report_stale'] is True

    from reports import services as report_services
    monkeypatch.setattr(
        report_services, 'build_report',
        lambda a, rid, t: (t.parent.mkdir(parents=True, exist_ok=True),
                           t.write_bytes(b'%PDF-'), 1)[2])
    r = auth_client.post(f'/api/analysis/{analysis.analysis_id}/report')
    assert r.status_code == 201, r.content
    analysis.refresh_from_db()
    assert analysis.report_stale_at is None


@pytest.fixture
def history_data(auth_client, user_factory, media_factory):  # noqa: F811
    mine = make_analysis(auth_client.user, media_factory(auth_client.user))
    _identified(mine)
    other_user = user_factory(full_name='Other Person')
    theirs = make_analysis(other_user, media_factory(other_user, 'b.mp4'))
    _identified(theirs, text='LEA1234')
    return mine, theirs


@pytest.mark.django_db
@pytest.mark.parametrize('q', ['LEA-1234', 'lea1234', 'LE'])
def test_history_plate_search_variants(auth_client, history_data, q):
    mine, _ = history_data
    r = auth_client.get('/api/history', {'plate': q})
    ids = [row['analysis_id'] for row in r.json()['results']]
    assert ids == [str(mine.analysis_id)]


@pytest.mark.django_db
def test_history_plate_search_miss(auth_client, history_data):
    r = auth_client.get('/api/history', {'plate': 'ZZZ'})
    assert r.json()['results'] == []


@pytest.mark.django_db
def test_history_rows_carry_owner_and_plates(auth_client, history_data):
    mine, _ = history_data
    IdentifiedVehicle.objects.create(
        analysis=mine, track_index=5, vehicle_type='car',
        plate_status='unreadable', plate_text='JUNK1', plate_text_auto='JUNK1')
    IdentifiedVehicle.objects.create(
        analysis=mine, track_index=6, vehicle_type='car',
        plate_status='unreadable', plate_text='OFC1', plate_text_auto='',
        plate_source='officer')
    rows = auth_client.get('/api/history').json()['results']
    row = rows[0]
    assert row['owner']
    assert sorted(row['plates'], key=lambda p: p['display']) == [
        {'display': 'LEA-1234', 'status': 'read', 'source': 'auto'},
        {'display': 'OFC-1', 'status': 'unreadable', 'source': 'officer'},
    ]


@pytest.mark.django_db
def test_history_plate_search_admin_spans_users_user_does_not(
        user_factory, auth_client, history_data):
    from rest_framework.test import APIClient
    mine, theirs = history_data
    admin = authenticate(APIClient(), user_factory(role='admin'))
    r = admin.get('/api/history', {'plate': 'LEA1234'})
    ids = {row['analysis_id'] for row in r.json()['results']}
    assert ids == {str(mine.analysis_id), str(theirs.analysis_id)}
    assert len(ids) == len(r.json()['results'])          # distinct
    r = auth_client.get('/api/history', {'plate': 'LEA1234'})
    assert [x['analysis_id'] for x in r.json()['results']] == [
        str(mine.analysis_id)]


@pytest.mark.django_db
def test_history_without_plate_param_stays_own_for_admin(
        user_factory, history_data, media_factory):  # noqa: F811
    from rest_framework.test import APIClient
    admin_user = user_factory(role='admin')
    admin = authenticate(APIClient(), admin_user)
    own = make_analysis(admin_user, media_factory(admin_user, 'c.mp4'))
    rows = admin.get('/api/history').json()['results']
    assert [r['analysis_id'] for r in rows] == [str(own.analysis_id)]


@pytest.mark.django_db
def test_plate_text_not_logged(auth_client, seeded, caplog):
    analysis, ident = seeded
    caplog.set_level(logging.DEBUG)
    _patch(auth_client, analysis, ident, 'QWE 9876')
    auth_client.get('/api/history', {'plate': 'QWE9876'})
    auth_client.get(f'/api/analysis/{analysis.analysis_id}')
    text = caplog.text
    assert 'QWE9876' not in text and 'QWE-9876' not in text
    assert 'QWE 9876' not in text and 'LEA1234' not in text


# ---------------------------------------------------------------------------
# Review fix round 1
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_request_log_escapes_path_and_redacts_plate_variants(
        auth_client, caplog):
    caplog.set_level(logging.DEBUG)
    auth_client.get('/api/x%0A2026-12-01%20ERROR%20forged')
    for line in caplog.text.splitlines():
        assert not line.startswith('2026-12-01')
    assert '\n2026-12-01' not in caplog.text
    caplog.clear()
    auth_client.get('/api/history?%70late=QWE9876&PLATE=ASD4567&page=1')
    assert 'QWE9876' not in caplog.text and 'ASD4567' not in caplog.text
    assert 'page=1' in caplog.text


@pytest.mark.django_db
def test_loggable_path_has_no_raw_newline():
    from django.test import RequestFactory
    from common.middleware import _loggable_path
    request = RequestFactory().get('/api/x\n2026 ERROR forged?plate=ABC123')
    out = _loggable_path(request)
    assert '\n' not in out and 'ABC123' not in out


@pytest.mark.django_db
def test_report_regeneration_keeps_correction_made_while_rendering(
        auth_client, seeded, monkeypatch, ticking_clock):
    from reports import services as report_services
    analysis, ident = seeded
    GeneratedReport.objects.create(analysis=analysis, report_path='r/x.pdf')
    _patch(auth_client, analysis, ident, 'ABC 123')      # stale before render
    analysis.refresh_from_db()
    assert analysis.report_stale_at is not None

    def fake_build(a, report_id, target):
        # A second correction lands while the PDF is being rendered.
        _patch(auth_client, analysis, ident, 'ABC 124')
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b'%PDF-')
        return 1

    monkeypatch.setattr(report_services, 'build_report', fake_build)
    analysis.refresh_from_db()
    report_services.generate_report_for_analysis(analysis, force=True)
    analysis.refresh_from_db()
    assert analysis.report_stale_at is not None

    # A regeneration with no concurrent correction clears it.
    monkeypatch.setattr(report_services, 'build_report',
                        lambda a, rid, t: (t.write_bytes(b'%PDF-'), 1)[1])
    report_services.generate_report_for_analysis(analysis, force=True)
    analysis.refresh_from_db()
    assert analysis.report_stale_at is None


@pytest.mark.django_db
def test_year_only_correction_marks_report_stale(auth_client, seeded):
    analysis, ident = seeded
    GeneratedReport.objects.create(analysis=analysis, report_path='r/x.pdf')
    r = _patch(auth_client, analysis, ident, 'LEA 1234 25')
    assert r.json()['plate']['year'] == '25'
    analysis.refresh_from_db()
    assert analysis.report_stale_at is not None


@pytest.mark.django_db
def test_corrected_at_uses_z_suffix(auth_client, seeded):
    analysis, ident = seeded
    r = _patch(auth_client, analysis, ident, 'ABC 123')
    assert r.json()['plate']['corrected_at'].endswith('Z')


@pytest.mark.django_db
def test_patch_vehicle_of_another_analysis_is_404(auth_client, seeded, media_factory):  # noqa: F811
    analysis, _ = seeded
    second = make_analysis(auth_client.user,
                           media_factory(auth_client.user, 'z.mp4'))
    foreign = _identified(second, 3, text='ZZZ999')
    assert _patch(auth_client, analysis, foreign, 'ABC123').status_code == 404


@pytest.mark.django_db
def test_patch_anonymous_is_401(api, seeded):
    analysis, ident = seeded
    assert _patch(api, analysis, ident, 'ABC123').status_code == 401


@pytest.mark.django_db
def test_analysis_list_plate_param_stays_own_only_for_admin(
        user_factory, history_data):
    from rest_framework.test import APIClient
    admin = authenticate(APIClient(), user_factory(role='admin'))
    r = admin.get('/api/analysis', {'plate': 'LEA1234'})
    assert r.json()['results'] == []


@pytest.mark.django_db
def test_history_with_year_in_search_term(auth_client, history_data):
    mine, _ = history_data
    r = auth_client.get('/api/history', {'plate': 'LEA-1234-24'})
    assert [x['analysis_id'] for x in r.json()['results']] == [
        str(mine.analysis_id)]


@pytest.mark.django_db
def test_history_query_count_constant_with_identified_vehicles(
        auth_client, media_factory, django_assert_num_queries):  # noqa: F811
    for i in range(3):
        a = make_analysis(auth_client.user,
                          media_factory(auth_client.user, f'h{i}.mp4'))
        _identified(a, 0)
        _identified(a, 1, text='LEB5678')
    with django_assert_num_queries(4):
        r = auth_client.get('/api/history', {'page_size': 50})
    assert r.json()['count'] == 3
    assert r.json()['results'][0]['plates']


# ---------------------------------------------------------------------------
# PR 2 fix wave
# ---------------------------------------------------------------------------

def test_django_server_filter_redacts_plate_in_runserver_record():
    from common.logging_filters import RedactQueryParams
    record = logging.LogRecord(
        'django.server', logging.INFO, __file__, 1,
        '"%s" %s %s',
        ('GET /api/history?%70late=LEA-1234&page=2 HTTP/1.1', '200', '123'),
        None)
    assert RedactQueryParams().filter(record) is True
    line = record.getMessage()
    assert 'LEA-1234' not in line
    assert 'page=2' in line and line.startswith('"GET /api/history?')
    plain = logging.LogRecord(
        'django.server', logging.INFO, __file__, 1,
        '"GET /api/history?plate=LEA-1234 HTTP/1.1" 200 123', None, None)
    RedactQueryParams().filter(plain)
    assert 'LEA-1234' not in plain.getMessage()


def test_django_server_logger_has_the_filter_configured():
    server = logging.getLogger('django.server')
    assert any(type(f).__name__ == 'RedactQueryParams' for f in server.filters)


@pytest.mark.django_db
def test_history_plates_are_deduped_and_capped(auth_client, media):  # noqa: F811
    analysis = make_analysis(auth_client.user, media)
    for i in range(8):
        _identified(analysis, i, text=f'AB{i}{i}')
    _identified(analysis, 20, text='AB00')            # duplicate display
    row = auth_client.get('/api/history').json()['results'][0]
    displays = [p['display'] for p in row['plates']]
    assert len(displays) == 5 and len(set(displays)) == 5
    assert all(set(p) == {'display', 'status', 'source'} for p in row['plates'])


@pytest.mark.django_db
def test_report_stale_requires_an_existing_report(auth_client, seeded):
    analysis, ident = seeded
    _patch(auth_client, analysis, ident, 'ABC 123')
    url = f'/api/analysis/{analysis.analysis_id}'
    assert auth_client.get(url).json()['report_stale'] is False
    GeneratedReport.objects.create(analysis=analysis, report_path='r/x.pdf')
    assert auth_client.get(url).json()['report_stale'] is True


@pytest.mark.django_db
def test_source_only_change_marks_stale(auth_client, seeded):
    analysis, ident = seeded
    GeneratedReport.objects.create(analysis=analysis, report_path='r/x.pdf')
    # Same text and year as the automatic reading, but now officer-confirmed.
    _patch(auth_client, analysis, ident, 'LEA 1234 24')
    analysis.refresh_from_db()
    assert analysis.report_stale_at is not None


def test_patch_body_is_required_in_openapi(api):
    from drf_spectacular.generators import SchemaGenerator
    schema = SchemaGenerator().get_schema(request=None, public=True)
    comp = schema['components']['schemas']['PlateCorrectionRequest']
    assert comp['required'] == ['plate_text']
    plate = schema['components']['schemas']['Plate']
    assert 'PlateStatusEnum' in str(plate['properties']['status'])
    assert 'PlateSourceEnum' in str(plate['properties']['source'])


# ---------------------------------------------------------------------------
# Strict officer input
# ---------------------------------------------------------------------------

@pytest.mark.django_db
@pytest.mark.parametrize('bad', [
    123, 12.5, True, ['LEA1234'], {'a': 1},
    'ÄÖÜ12', 'LEA_1234', 'LEA/1234', 'LEA.1234', 'LEA 1234', '١٢٣٤',
])
def test_patch_plate_rejects_non_strings_and_foreign_characters(
        auth_client, seeded, bad):
    analysis, ident = seeded
    r = _patch(auth_client, analysis, ident, bad)
    assert r.status_code == 400, r.content
    assert r.json()['errors']['plate_text'] == [
        'Enter 2–10 letters and digits, e.g. LEA-1234.']
    ident.refresh_from_db()
    assert ident.plate_source == 'auto' and ident.plate_text == 'LEA1234'


@pytest.mark.django_db
def test_patch_plate_null_or_missing_is_400(auth_client, seeded):
    analysis, ident = seeded
    assert _patch(auth_client, analysis, ident, None).status_code == 400
    url = (f'/api/analysis/{analysis.analysis_id}/identified-vehicles/'
           f'{ident.id}/plate')
    assert auth_client.patch(url, {}, format='json').status_code == 400


@pytest.mark.django_db
@pytest.mark.parametrize('good,text', [
    ('lea 1234', 'LEA1234'), ('LEA-1234', 'LEA1234'),
    ('LEM 16 A 6660', 'LEMA6660'), ('  lea-1234  ', 'LEA1234'),
])
def test_patch_plate_accepts_ascii_letters_digits_spaces_hyphens(
        auth_client, seeded, good, text):
    analysis, ident = seeded
    r = _patch(auth_client, analysis, ident, good)
    assert r.status_code == 200, r.content
    assert r.json()['plate']['text'] == text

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
        plate_year='24', plate_confidence=0.9,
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
        auth_client, seeded, monkeypatch):
    analysis, ident = seeded
    # No report yet: a correction does not mark anything stale.
    _patch(auth_client, analysis, ident, 'ABC 123')
    analysis.refresh_from_db()
    assert analysis.report_stale_at is None

    report = GeneratedReport.objects.create(
        analysis=analysis, report_path='reports/x.pdf')
    _patch(auth_client, analysis, ident, 'ABC 124')
    analysis.refresh_from_db()
    assert analysis.report_stale_at is not None
    body = auth_client.get(f'/api/analysis/{analysis.analysis_id}').json()
    assert body['report_stale'] is True

    from analysis import services
    monkeypatch.setattr(services, 'generate_report', lambda a: report)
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
    assert sorted(row['plates']) == ['LEA-1234', 'OFC-1']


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

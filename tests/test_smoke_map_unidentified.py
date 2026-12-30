"""
Smoke that belongs to no vehicle the detector found (type ``unidentified``).

When no vehicle and no helper box in a photo has smoke, the strong regions no box owns are one
finding.  It is a smoke region, not a vehicle: "0 vehicles, 1 smoke region" has to work in the
result, the pictures, the API, the dashboard, the history and the PDF.  In a video it has one row
for each frame; how it is found there is in ``test_smoke_unowned.py``, what becomes of it here.

Networks are scripted; no model runs here.
"""
import json
import re

import cv2
import numpy as np
import pytest
from django.urls import reverse

from mlcore import annotate, selftest, smoke_map_source
from mlcore import pipeline as P
from mlcore.config import UNIDENTIFIED_VEHICLE_TYPE, MLConfig
from mlcore.intensity import cut_score, extract_features, map_severity_score
from mlcore.pictures import findings

from .test_analysis import (  # noqa: F401  (fixtures)
    FakePipeline,
    analyze as start_analysis,
    fake_mlcore,
    fake_result,
    inline_worker,
    media_factory,
)
from .test_cver_rules import FRAME_IMG, ScriptedSegmenter, det
from .test_reports import _in_pdf, _report_text
from .test_smoke_before_helper_boxes import scripted_clip
from .test_smoke_map_gate import (  # noqa: F401  (fixtures)
    CAR_ROW,
    CAR_SMOKE,
    TRUCK_ROW,
    TRUCK_SMOKE,
    broken_from,
    config,
    fail,
    files,
    must_not_run,
    networks,
    no_environment_override,
    passes,
    photo_networks,
    run_photo,
    run_video,
    written,
)
from .test_smoke_map_source import analyze, own_patches, plume, source, whole

#: At the top of the 320x240 pictures, between the car and the truck and near neither.
FAR_SMOKE = (144, 0, 176, 32)


# --------------------------------------------------------------------------- #
# which regions (a 10x10 map on a 160x160 picture)
# --------------------------------------------------------------------------- #
def photo(grid, **settings):
    return source(grid, one_frame=True, **{'smoke_map_photo_unowned_threshold': 0.6, **settings})


def test_all_strong_regions_no_box_owns_are_one_finding():
    grid = np.maximum(plume(0.8, 0.9, 0.7, row=1, column=1), plume(0.7, 0.65, row=7, column=6))
    grid = np.maximum(grid, plume(0.5, 0.5, row=4, column=4))                 # too weak, but between the two
    src, calls = photo(grid)
    found = src.unidentified(FRAME_IMG, FRAME_IMG)
    assert len(calls) == 1
    assert found['vehicle_type'] == UNIDENTIFIED_VEHICLE_TYPE and found['confidence'] is None
    assert found['bbox'] == {'x': 16, 'y': 16, 'w': 112, 'h': 112}, 'the box around both'

    smoke = found['smoke']
    assert smoke['strength'] == pytest.approx(0.8) and smoke['confidence'] == pytest.approx(0.8), 'of the stronger'
    mask = whole(smoke)
    assert mask[24, 40] > 0.6 and mask[120, 104] > 0.6 and not mask[64:80].any()
    measured = own_patches(smoke, np.s_[16:32, 16:64], np.s_[112:128, 96:128])
    features = extract_features(measured, np.zeros((*measured.shape, 3), np.uint8), binarise_at=0.3)
    assert smoke['intensity'] == cut_score(map_severity_score(features, None, FRAME_IMG.shape), 0.5, 0.65) > 0
    assert smoke['mask_threshold'] == 0.3 and smoke['source'] == 'smoke_map'


@pytest.mark.parametrize('strength, found', [(0.59, False), (0.6, True)])
def test_it_has_a_threshold_of_its_own(strength, found):
    src, _ = photo(plume(strength, strength), smoke_map_photo_confirm_threshold=0.44)
    assert (src.unidentified(FRAME_IMG, FRAME_IMG) is not None) is found
    src, _ = photo(plume(strength, strength, row=6, column=3), smoke_map_photo_confirm_threshold=0.44)
    assert set(analyze(src, [det(40, 40, 100, 100)])) == {0}


def test_a_faint_region_of_a_box_is_no_part_of_it():
    truck, far = det(40, 40, 100, 100), plume(0.9, 0.9, row=0, column=8)
    faint = plume(0.4, 0.4, row=6, column=3)
    for helper in (False, True):
        for grid, found in ((faint, False), (np.maximum(faint, far), True)):
            src, calls = photo(grid)
            if helper:
                assert analyze(src, []) == {} == src.analyze_helpers(FRAME_IMG, FRAME_IMG, [], [truck], index=0)
            else:
                assert analyze(src, [truck]) == {}
            smoke = src.unidentified(FRAME_IMG, FRAME_IMG)
            assert (smoke is not None) is found and len(calls) == 1, 'the map runs once a photo'
            assert not found or smoke['bbox'] == {'x': 128, 'y': 0, 'w': 32, 'h': 16}


def test_switched_off_and_in_videos_nothing_is_looked_for():
    for src, calls in (photo(plume(0.9, 0.9), smoke_map_photo_unowned_threshold=0),
                       source(plume(0.9, 0.9), smoke_map_photo_unowned_threshold=0.6)):
        assert src.unidentified(FRAME_IMG, FRAME_IMG) is None and calls == []


# --------------------------------------------------------------------------- #
# whole runs
# --------------------------------------------------------------------------- #
def rows(result):
    return [(v['vehicle_type'], v['track_index'], v['smoke'] is not None) for v in result['vehicles']]


@pytest.mark.parametrize('kind', ['photo', 'one-frame video'])
def test_a_picture_without_any_vehicle(photo_networks, monkeypatch, tmp_path, kind):
    drawn = []
    monkeypatch.setattr(P, 'draw_findings', lambda frame, vehicles, **k: (
        drawn.append(vehicles) or annotate.draw_findings(frame, vehicles, **k)))
    frame = ([], [CAR_SMOKE, FAR_SMOKE])
    result = run_photo(tmp_path, frame) if kind == 'photo' else run_video(monkeypatch, tmp_path, [frame])

    assert (result['total_vehicles'], result['total_smoke'], result['avg_confidence']) == (0, 1, 0.0)
    (row,) = result['vehicles']
    smoke = row.pop('smoke')
    assert row == {'vehicle_type': 'unidentified', 'bounding_box': {'x': 48, 'y': 0, 'w': 128, 'h': 144},
                   'confidence': None, 'frame_number': 0, 'timestamp_seconds': 0.0, 'track_index': None,
                   'crop_path': None}
    assert smoke['confidence'] == pytest.approx(0.9) and smoke['severity'] == result['overall_severity'] != 'none'
    assert result['severity_counts'][smoke['severity']] == 1 and result['mean_intensity'] == smoke['intensity'] > 0
    assert result['identified_vehicles'] == [] and result['smoke_source']['status'] == 'smoke_map'
    mask = cv2.imread(str(tmp_path / 'out' / smoke['mask_path']), cv2.IMREAD_UNCHANGED)
    assert mask.shape == (smoke['mask_box']['height'], smoke['mask_box']['width'])

    assert len(result['annotated_frames']) == 1 and result['preview_path'] == 'preview.jpg'
    assert [[(v['name'], v['bbox'], len(v['smoke'])) for v in vehicles] for vehicles in drawn] == [[(None, None, 1)]]
    row['smoke'] = smoke
    assert files(tmp_path / 'out') == written(result)
    json.dumps(result)


@pytest.mark.parametrize('blobs, expected', [
    ([FAR_SMOKE], [('car', 0, False), ('unidentified', None, True)]),
    ([FAR_SMOKE, CAR_SMOKE], [('car', 0, True)]),
    ([FAR_SMOKE, TRUCK_SMOKE], [('car', 0, False), ('vehicle', 1, True)]),
], ids=['nobody smokes', 'a vehicle smokes', 'a helper box smokes'])
def test_only_when_no_box_in_the_photo_has_smoke(photo_networks, tmp_path, blobs, expected):
    result = run_photo(tmp_path, ([CAR_ROW, TRUCK_ROW], blobs))
    assert rows(result) == expected and result['total_smoke'] == 1
    assert result['total_vehicles'] == sum(kind != 'unidentified' for kind, _track, _smoke in expected)
    assert [e['vehicle_type'] for e in result['identified_vehicles']] == [
        kind for kind, track, _smoke in expected if track is not None]
    assert files(tmp_path / 'out') == written(result)
    check = selftest.CheckResult('photo', 'image')
    selftest._check_plates(check, result, tmp_path / 'out')
    assert not check.failures


def test_the_self_test_misses_its_picture(monkeypatch, tmp_path):
    photo = tmp_path / 'sample_smoking.png'
    cv2.imwrite(str(photo), FRAME_IMG)
    monkeypatch.setattr(selftest, 'analyze_media', lambda *a, **k: {
        **finding_result(), 'preview_path': None, 'annotated_frames': []})
    check = selftest.check_sample(photo, tmp_path / 'out', MLConfig())
    assert 'vehicles or smoke were found but no preview was written' in check.failures


def test_no_plate_is_looked_for(photo_networks, monkeypatch, tmp_path):
    monkeypatch.setattr(P, '_plate_gate', lambda cfg: P._PlateGate('ready', '', 0.0))
    monkeypatch.setattr(P, '_offer_plate_crop', must_not_run)
    result = run_photo(tmp_path, ([CAR_ROW], [FAR_SMOKE]), plate_enabled=True)
    assert result['total_smoke'] == 1 and result['plate_run']['status'] == 'ran'
    assert [e['plate']['status'] for e in result['identified_vehicles']] == ['skipped']


@pytest.mark.parametrize('threshold', [0, 0.95])
def test_the_threshold_is_a_setting(photo_networks, tmp_path, threshold):
    result = run_photo(tmp_path, ([CAR_ROW], [FAR_SMOKE]), smoke_map_photo_unowned_threshold=threshold)
    assert rows(result) == [('car', 0, False)] and result['total_smoke'] == 0
    assert result['overall_severity'] == 'none'


@pytest.mark.parametrize('promised, runs', [(8, [8]), (1, [1, None]), (None, [None])])
def test_a_video_does_not_report_it_beside_a_vehicle(networks, monkeypatch, tmp_path, passes, promised, runs):
    """Where only frames without a vehicle count.  Not even when the first pass took it for a single
    picture, where it would be a finding."""
    networks()
    monkeypatch.setattr(P, '_planned_frames', lambda probe, cfg: promised)
    result = run_video(monkeypatch, tmp_path, [([CAR_ROW], [FAR_SMOKE])] * 8, smoke_map_unowned_every_frame=False)
    assert passes == runs and result['frames_processed'] == 8
    assert set(rows(result)) == {('car', 0, False)} and result['total_smoke'] == 0
    assert files(tmp_path / 'out') == written(result), 'nothing is left of the first pass'


def test_a_video_that_yields_one_frame_is_judged_like_a_photo(networks, monkeypatch, tmp_path, passes):
    networks()
    monkeypatch.setattr(P, '_planned_frames', lambda probe, cfg: 8)
    result = run_video(monkeypatch, tmp_path, [([CAR_ROW], [FAR_SMOKE])])
    assert passes == [8, 1] and rows(result) == [('car', 0, False), ('unidentified', None, True)]
    assert files(tmp_path / 'out') == written(result)


def test_a_file_that_yields_more_frames_the_second_time_loses_it(networks, monkeypatch, tmp_path, passes):
    """Set up for one picture, three came: the rule for a picture does not count for several."""
    networks()
    monkeypatch.setattr(P, '_planned_frames', lambda probe, cfg: 8)
    clip = scripted_clip(monkeypatch, tmp_path, [([CAR_ROW], [FAR_SMOKE])] * 3)
    frames, yields = list(P.iter_frames()), iter([1, 3])
    monkeypatch.setattr(P, 'iter_frames', lambda *a, **k: iter(frames[:next(yields)]))
    result = P.analyze_media(clip, tmp_path / 'out', config())
    assert passes == [8, 1] and result['frames_processed'] == 3
    assert rows(result) == [('car', 0, False)] * 3 and result['total_smoke'] == 0
    assert files(tmp_path / 'out') == written(result)


@pytest.mark.parametrize('boxes', [[], [CAR_ROW]])
@pytest.mark.parametrize('broken', ['the map', 'the search'])
def test_an_error_never_ends_the_analysis_and_is_named(photo_networks, networks, monkeypatch, tmp_path, boxes, broken):
    if broken == 'the map':
        networks(grid=broken_from(0))
    else:
        monkeypatch.setattr(smoke_map_source.MapSource, 'unidentified', fail)
    monkeypatch.setattr(ScriptedSegmenter, 'segment_many', lambda self, rois, *, fallback=True: [
        (np.zeros(roi.shape[:2], np.float32), 0.0) for roi in rois])
    result = run_photo(tmp_path, (boxes, [FAR_SMOKE]))
    assert result['total_vehicles'] == len(result['vehicles']) == len(boxes) and result['total_smoke'] == 0
    assert result['smoke_source']['status'] == 'still_image'
    assert 'smoke map not used: it failed during the run (RuntimeError) at frame 0' in result['smoke_source']['reason']


# --------------------------------------------------------------------------- #
# the picture
# --------------------------------------------------------------------------- #
def test_the_picture_names_the_smoke_and_shows_no_vehicle_box(monkeypatch):
    texts, frame = [], np.full((480, 640, 3), 90, np.uint8)
    write = annotate._draw_label
    monkeypatch.setattr(annotate, '_draw_label', lambda canvas, text, *a, **k: (
        texts.append(text) or write(canvas, text, *a, **k)))
    smoke = {'mask': np.full((60, 80), 0.9, np.float32), 'roi': {'x': 300, 'y': 200, 'w': 80, 'h': 60},
             'severity': 'high', 'intensity': 0.93, 'mask_threshold': 0.3}
    finding = {'vehicle_type': 'unidentified', 'bbox': {'x': 200, 'y': 150, 'w': 280, 'h': 160}, 'confidence': None,
               'track_index': None, 'smoke': smoke}
    corner = np.s_[305:315, 474:484]                                       # of the box, away from smoke and label
    picture = annotate.draw_findings(frame, findings([finding], {}))
    assert texts == ['Vehicle not identified: HIGH 0.93']
    assert np.array_equal(picture[corner], frame[corner]) and (picture[230, 340] != frame[230, 340]).any()

    truck = findings([{**finding, 'vehicle_type': 'truck', 'confidence': 0.9, 'track_index': 3}], {3: 'Truck 1'})
    vehicle = annotate.draw_findings(frame, truck)
    assert texts[1:] == ['Truck 1: HIGH 0.93'] and not np.array_equal(vehicle[corner], frame[corner])


# --------------------------------------------------------------------------- #
# the web layer: a photo has one row, a video one for each frame with such smoke
# --------------------------------------------------------------------------- #
VIDEO_FRAMES = (140, 145, 155)


def finding_result(frames=VIDEO_FRAMES[:1]):
    out = fake_result()
    smoking = next(v for v in out['vehicles'] if v['smoke'])
    out['vehicles'] = [{**smoking, 'vehicle_type': 'unidentified', 'confidence': None, 'track_index': None,
                        'crop_path': None, 'frame_number': frame, 'timestamp_seconds': frame / 25}
                       for frame in frames]
    out.update(total_vehicles=0, total_smoke=len(frames), avg_confidence=0.0, identified_vehicles=[],
               severity_counts={'low': 0, 'moderate': 0, 'high': len(frames)},
               plate_run={'status': 'ran', 'reason': '', 'elapsed_s': 0.0},
               smoke_source={'status': 'smoke_map', 'detector': 'dinov3_smoke_map', 'reason': '',
                             'dbnet_stride': None, 'smoke_map_stride': 1})
    return out


@pytest.fixture(params=['photo', 'video'])
def analysis(request, auth_client, media_factory, fake_mlcore):  # noqa: F811
    from analysis.models import AnalysisResult

    if request.param == 'photo':
        fake_mlcore.analyze_media = FakePipeline(result_factory=finding_result)
        media = media_factory(auth_client.user, filename='photo.jpg', media_type='image', extension='jpg')
    else:
        fake_mlcore.analyze_media = FakePipeline(result_factory=lambda: finding_result(VIDEO_FRAMES))
        media = media_factory(auth_client.user)
    return AnalysisResult.objects.get(pk=start_analysis(auth_client, media).json()['analysis_id'])


def frames_of(analysis):
    return list(VIDEO_FRAMES[:1] if analysis.media.media_type == 'image' else VIDEO_FRAMES)


@pytest.mark.django_db
def test_no_vehicle_and_its_smoke_regions_are_stored(analysis):
    frames = frames_of(analysis)
    assert (analysis.status, analysis.total_vehicles, analysis.total_smoke) == ('done', 0, len(frames))
    assert (analysis.overall_severity, analysis.avg_confidence) == ('high', 0.0)
    assert analysis.severity_counts['high'] == len(frames)
    rows = list(analysis.vehicles.all())
    assert [(row.frame_number, row.timestamp_seconds) for row in rows] == [(f, pytest.approx(f / 25)) for f in frames]
    for row in rows:
        assert (row.vehicle_type, row.confidence, row.crop_path, row.identified_vehicle) == (
            'unidentified', 0.0, '', None)
        assert row.smoke_regions.count() == 1
    assert not analysis.identified_vehicles.exists()


@pytest.mark.django_db
def test_the_api_names_it_and_claims_no_vehicle(auth_client, analysis):
    body = auth_client.get(f'/api/analysis/{analysis.pk}').json()
    frames = frames_of(analysis)
    assert (body['total_vehicles'], body['total_smoke']) == (0, len(frames))
    assert [row['frame_number'] for row in body['vehicles']] == frames and body['identified_vehicles'] == []
    for row in body['vehicles']:
        assert (row['vehicle_type'], row['vehicle_type_label']) == ('unidentified', 'Vehicle not identified')
        assert row['confidence'] is row['crop_path'] is row['identified_vehicle_id'] is None
        assert row['smoke']['severity'] == 'high' and row['bounding_box'] and row['smoke']['mask_path']


@pytest.mark.django_db
def test_the_admin_site_shows_no_confidence(client, user_factory, analysis):
    analysis.vehicles.create(vehicle_type='car', confidence=0.87, bounding_box={'x': 1, 'y': 2, 'w': 3, 'h': 4})
    client.force_login(user_factory(is_staff=True, is_superuser=True))
    for page in ('detectedvehicle/', f'analysisresult/{analysis.pk}/change/'):
        html = client.get(f'/admin/analysis/{page}').content.decode()
        shown = re.findall(r'<td class="field-detector_confidence">(?:\s*<p>)?([^<]*)<', html)
        assert sorted(shown) == ['-'] * len(frames_of(analysis)) + ['0.87'], page


@pytest.mark.django_db
def test_the_history_finds_it_by_its_type(auth_client, analysis):
    for kind, count in (('unidentified', 1), ('vehicle', 0), ('truck', 0)):
        body = auth_client.get('/api/history', {'vehicle_type': kind}).json()
        assert body['count'] == count, kind


@pytest.mark.django_db
def test_the_dashboard_counts_the_smoke_and_no_vehicle(auth_client, analysis):
    body = auth_client.get(reverse('dashboard-stats')).json()
    today = body['detections_over_time'][-1]
    assert (today['detections'], today['high']) == (0, 0), 'both are numbers of vehicles'
    assert (body['totals']['analyses'], body['totals']['high_severity'], body['totals']['avg_confidence']) == (1, 1, 0)


@pytest.mark.django_db
def test_the_report_names_it_and_claims_no_vehicle(analysis):
    text = _report_text(analysis)
    frames = frames_of(analysis)
    assert _in_pdf(f'Vehicle detections 0 Smoke regions {len(frames)}', text)
    if analysis.media.media_type == 'image':
        assert _in_pdf('Vehicle not identified — 140 — HIGH 0.74', text), 'no plate and no confidence'
    else:
        for frame, time in zip(frames, ('5.6s', '5.8s', '6.2s')):
            assert _in_pdf(f'Vehicle not identified — {frame} {time} — HIGH 0.74', text)
    assert _in_pdf('It is not counted as a vehicle detection.', text)
    assert not _in_pdf('No vehicles were detected', text) and not _in_pdf('No smoke was detected', text)


@pytest.mark.django_db
def test_an_average_made_here_leaves_it_out(auth_client, media_factory, fake_mlcore):  # noqa: F811
    from analysis.models import AnalysisResult

    def result():
        out = finding_result()
        del out['avg_confidence']
        out['vehicles'].append(next(v for v in fake_result()['vehicles'] if not v['smoke']))
        return out

    fake_mlcore.analyze_media = FakePipeline(result_factory=result)
    picture = media_factory(auth_client.user, filename='photo.jpg', media_type='image', extension='jpg')
    row = AnalysisResult.objects.get(pk=start_analysis(auth_client, picture).json()['analysis_id'])
    assert (row.total_vehicles, row.total_smoke, row.avg_confidence) == (1, 1, pytest.approx(0.71))


def test_the_type_is_declared_under_one_name():
    from analysis.models import VEHICLE_TYPE_CHOICES, VEHICLE_UNIDENTIFIED

    assert VEHICLE_UNIDENTIFIED == UNIDENTIFIED_VEHICLE_TYPE
    assert dict(VEHICLE_TYPE_CHOICES)[UNIDENTIFIED_VEHICLE_TYPE] == 'Vehicle not identified'

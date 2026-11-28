"""
Smoke-mask placement (``smoke.mask_box``), media metadata on the media brief,
and the dense-scene annotation labels.
"""
import numpy as np
import pytest
from django.urls import reverse

from analysis.models import DetectedVehicle, SmokeRegion
from mlcore import annotate

from .test_analysis import analyze, fake_mlcore, inline_worker, make_analysis, media, media_factory  # noqa: F401,E501
from .test_smoke_persistence import detection, run_pipeline, smoking_for


# -- pipeline ---------------------------------------------------------------

def test_pipeline_records_where_each_mask_sits(monkeypatch, tmp_path):
    result = run_pipeline(monkeypatch, tmp_path, smoking_for(12, hits=8))
    smoking = [v for v in result['vehicles'] if v['smoke']]
    assert smoking
    for vehicle in smoking:
        box = vehicle['smoke']['mask_box']
        # The stub's ROI is {'x': x, 'y': y + h, 'w': w, 'h': 30}; the mask it
        # wrote is 90x120, and the frames are 320x240.
        assert box['x'] == vehicle['bounding_box']['x']
        assert box['y'] == vehicle['bounding_box']['y'] + 90
        assert (box['width'], box['height']) == (120, 90)
        assert (box['frame_width'], box['frame_height']) == (320, 240)


# -- API: mask_box ----------------------------------------------------------

def _detail(client, analysis_id):
    response = client.get(reverse('analysis-detail', args=[analysis_id]))
    assert response.status_code == 200
    return response.json()


@pytest.mark.django_db
def test_mask_box_is_persisted_and_served_with_frame_info(
        auth_client, media, fake_mlcore):  # noqa: F811
    job_id = analyze(auth_client, media).json()['analysis_id']
    region = SmokeRegion.objects.get(vehicle__analysis_id=job_id)
    assert region.mask_box['x'] == 400

    body = _detail(auth_client, job_id)
    truck = next(v for v in body['vehicles'] if v['vehicle_type'] == 'truck')
    assert truck['smoke']['mask_box'] == {
        'x': 400, 'y': 360, 'width': 220, 'height': 60,
        'frame_width': 1280, 'frame_height': 720,
        'frame_index': 140, 'timestamp_seconds': 7.0,
    }


@pytest.mark.django_db
def test_mask_box_is_null_for_rows_saved_before_it_existed(auth_client, media):
    analysis = make_analysis(auth_client.user, media)
    vehicle = DetectedVehicle.objects.create(
        analysis=analysis, vehicle_type='car', confidence=0.9,
        bounding_box={'x': 1, 'y': 2, 'w': 3, 'h': 4}, frame_number=3)
    SmokeRegion.objects.create(
        vehicle=vehicle, mask_path='analyses/x/masks/m.png', intensity=0.5,
        severity='moderate', confidence=0.8)
    body = _detail(auth_client, analysis.analysis_id)
    assert body['vehicles'][0]['smoke']['mask_box'] is None


@pytest.mark.django_db
def test_detail_does_not_query_per_vehicle_for_mask_box(
        auth_client, media, django_assert_max_num_queries):
    analysis = make_analysis(auth_client.user, media)
    for i in range(6):
        vehicle = DetectedVehicle.objects.create(
            analysis=analysis, vehicle_type='car', confidence=0.9,
            bounding_box={}, frame_number=i)
        SmokeRegion.objects.create(
            vehicle=vehicle, mask_path='analyses/x/masks/m.png', intensity=0.5,
            severity='moderate', confidence=0.8,
            mask_box={'x': 0, 'y': 0, 'width': 5, 'height': 5,
                      'frame_width': 50, 'frame_height': 50})
    with django_assert_max_num_queries(12):
        body = _detail(auth_client, analysis.analysis_id)
    assert all(v['smoke']['mask_box']['frame_index'] is not None
               for v in body['vehicles'])


# -- media metadata ---------------------------------------------------------

@pytest.mark.django_db
def test_analysis_media_brief_carries_the_media_own_properties(
        auth_client, media_factory):  # noqa: F811
    video = media_factory(auth_client.user)
    video.fps, video.frame_count = 25.0, 312
    video.save(update_fields=['fps', 'frame_count'])
    analysis = make_analysis(auth_client.user, video)

    brief = _detail(auth_client, analysis.analysis_id)['media']
    assert brief['duration_seconds'] == 12.5     # the clip, not processing time
    assert (brief['width'], brief['height']) == (1280, 720)
    assert (brief['fps'], brief['frame_count']) == (25.0, 312)

    listed = auth_client.get(reverse('analysis-list')).json()
    rows = listed['results'] if isinstance(listed, dict) else listed
    assert rows[0]['media']['duration_seconds'] == 12.5


@pytest.mark.django_db
def test_image_media_brief_has_dimensions_and_null_video_fields(
        auth_client, media_factory):  # noqa: F811
    image = media_factory(auth_client.user, filename='a.jpg',
                          media_type='image', extension='jpg')
    brief = _detail(auth_client, make_analysis(
        auth_client.user, image).analysis_id)['media']
    assert (brief['width'], brief['height']) == (1280, 720)
    assert brief['duration_seconds'] is None
    assert brief['fps'] is None and brief['frame_count'] is None


def test_probe_video_details_reports_fps_and_frame_count(tmp_path):
    cv2 = pytest.importorskip('cv2')
    from uploads.services import probe_video, probe_video_details

    path = tmp_path / 'c.mp4'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'),
                             10.0, (64, 48))
    for _ in range(20):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()

    width, height, duration, fps, frames = probe_video_details(path, 300)
    assert (width, height, frames) == (64, 48, 20)
    assert fps == pytest.approx(10.0)
    assert duration == pytest.approx(2.0)
    assert probe_video(path, 300) == (width, height, duration)


@pytest.mark.django_db
def test_upload_stores_fps_and_frame_count(auth_client, settings):
    from tests.test_uploads import VIDEO_WIDTH  # noqa: F401  (sanity: helper exists)
    # Covered end to end by tests/test_uploads.py; here we only assert the
    # fields are exposed by the upload response shape.
    from uploads.serializers import UploadedMediaSerializer
    assert {'fps', 'frame_count'} <= set(UploadedMediaSerializer.Meta.fields)


# -- annotation labels ------------------------------------------------------

def _vehicle(x, y, smoking=None, w=60, h=40):
    v = {'bbox': {'x': x, 'y': y, 'w': w, 'h': h},
         'vehicle_type': 'car', 'confidence': 0.9, 'smoke': None}
    if smoking:
        v['smoke'] = {'mask': np.ones((10, w), np.float32),
                      'roi': {'x': x, 'y': y + h, 'w': w, 'h': 10},
                      'severity': smoking, 'intensity': 0.5}
    return v


def test_clean_vehicles_get_a_box_but_no_label():
    frame = np.full((480, 640, 3), 90, np.uint8)
    out = annotate.draw(frame, [_vehicle(200, 200)], legend=False)
    # box edge is drawn ...
    assert (out[198:203, 230] != 90).any()
    # ... but nothing is drawn in the strip above it (where the old chip went)
    assert (out[170:196, 200:290] == 90).all()


def test_smoking_vehicle_gets_a_severity_coloured_label_and_box():
    frame = np.full((480, 640, 3), 90, np.uint8)
    out = annotate.draw(frame, [_vehicle(200, 200, 'high')], legend=False)
    high = annotate.SEVERITY_COLORS_BGR['high']
    assert tuple(out[200, 230]) == high
    above = out[150:200, 200:300].reshape(-1, 3)
    assert (above == np.array(high)).all(axis=1).any()


def test_dense_scene_labels_never_overlap_and_boxes_all_drawn(monkeypatch):
    placed = []
    real = annotate.draw_text_with_backing

    def spy(frame, text, origin, **kw):
        rect = real(frame, text, origin, **kw)
        placed.append((text, rect))
        return rect
    monkeypatch.setattr(annotate, 'draw_text_with_backing', spy)

    frame = np.full((480, 854, 3), 90, np.uint8)
    vehicles = [_vehicle(10 + (i % 20) * 40, 60 + (i // 20) * 20, 'moderate', w=45, h=30)
                for i in range(400)]
    annotate.draw(frame, vehicles, frame_number=1, timestamp=0.1)

    labels = [r for t, r in placed if t.startswith('MODERATE')]
    assert 0 < len(labels) < 400           # some placed, the crowded rest skipped
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            assert not annotate._overlaps(a, b, gap=0)
    stamp = next(r for t, r in placed if t.startswith('frame'))
    assert not any(annotate._overlaps(stamp, r, gap=0) for r in labels)

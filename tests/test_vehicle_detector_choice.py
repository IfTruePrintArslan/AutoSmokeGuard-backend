"""
Which vehicle detector a run uses, and what is written down about it.

The smoke map brings a larger detector (``yolo11s``) that takes the place of the default
one (``yolo11n``).  Every other smoke source keeps the default, and so does the map when
the larger file is missing or does not load.  A detector the client names is used as it
is.  The run says which one it was: in the result, in the stored settings and in the
report.  The settings page and the launcher name the one the next run will use.

The smoke map's persistence rule, which has values of its own, is tested here as well.
"""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from analysis import services
from analysis.models import AnalysisResult
from mlcore import detector, smoke_cver, smoke_map
from mlcore import pipeline as P
from mlcore.config import DEFAULT_YOLO_WEIGHTS, SMOKE_MAP_YOLO_WEIGHTS, MLConfig
from tools import dev_runner

from .test_analysis import (  # noqa: F401  (fixtures)
    analyze,
    fake_mlcore,
    fake_result,
    inline_worker,
    media,
    media_factory,
)
from .test_cver_rules import ScriptedSegmenter
from .test_launcher_plate_check import _run_phase, ml_launcher  # noqa: F401  (fixture)
from .test_smoke_before_helper_boxes import ScriptedNetworks, ScriptedYolo, scripted_clip
from .test_smoke_map_gate import (  # noqa: F401  (fixtures)
    CAR_ROW,
    CAR_SMOKE,
    MEDIA,
    NOT_FOUND,
    TRUCK_SMOKE,
    broken_from,
    config,
    must_not_run,
    networks,
    no_environment_override,
)

LORRY_ROW = (200, 100, 290, 180, 0.6, 7)          # a vehicle only the larger detector finds
LARGE, DEFAULT = {'model': 'yolo11s', 'reason': ''}, {'model': 'yolo11n', 'reason': ''}


class Sees:
    """A YOLO model that finds the same rows in every frame."""

    def __init__(self, *rows):
        self.rows = rows

    def predict(self, frame, conf, **kwargs):
        return ScriptedYolo(self.rows).predict(frame, conf, **kwargs)


@pytest.fixture
def detectors(monkeypatch, tmp_path):
    """``yolo11s.pt`` in a folder of its own; both detectors load, and each sees rows of its own.

    Returns the settings of a run that may use it, and the list of the weights loaded.
    """
    weights = tmp_path / 'weights' / 'yolo11s.pt'
    weights.parent.mkdir()
    weights.write_bytes(b'scripted')
    models = {'yolo11n': Sees(CAR_ROW), 'yolo11s': Sees(CAR_ROW, LORRY_ROW), 'yolov8n': Sees(LORRY_ROW)}
    loaded = []

    def ensure_model(self):
        loaded.append(Path(self.weights).stem)
        return models[loaded[-1]]

    def make(**overrides):
        monkeypatch.setattr(P.VehicleDetector, '_ensure_model', ensure_model)     # after scripted_clip's own
        return config(**{'smoke_map_yolo_weights': str(weights), **overrides})

    make.weights, make.loaded = weights, loaded
    return make


@pytest.fixture
def shipped_path(monkeypatch):
    """The exhaust-ROI path runs and sees no smoke."""
    monkeypatch.setattr(ScriptedSegmenter, 'segment_many', lambda self, rois, *, fallback=True: [
        (np.zeros(roi.shape[:2], np.float32), 0.0) for roi in rois])


def run(monkeypatch, tmp_path, detectors, blobs=(CAR_SMOKE, TRUCK_SMOKE), frames=8, **overrides):  # noqa: F811
    clip = scripted_clip(monkeypatch, tmp_path, [([], list(blobs))] * frames)
    return P.analyze_media(clip, tmp_path / 'out', detectors(**overrides))


def found(result):
    """Rows of each vehicle: type -> rows, rows with smoke."""
    rows = {}
    for vehicle in result['vehicles']:
        row = rows.setdefault(vehicle['vehicle_type'], [0, 0])
        row[0] += 1
        row[1] += vehicle['smoke'] is not None
    return {k: tuple(v) for k, v in rows.items()}


# --------------------------------------------------------------------------- #
# which one runs
# --------------------------------------------------------------------------- #
def test_the_setting_follows_the_default_detector_and_leaves_any_other_alone():
    assert MLConfig().validate().smoke_map_yolo_weights == str(SMOKE_MAP_YOLO_WEIGHTS)
    assert MLConfig(yolo_weights='elsewhere/yolov8n.pt').validate().smoke_map_yolo_weights == ''
    assert MLConfig(smoke_map_yolo_weights='').validate().smoke_map_yolo_weights == ''
    both = MLConfig(yolo_weights='a.pt', smoke_map_yolo_weights='b.pt').validate()
    assert (both.yolo_weights, both.smoke_map_yolo_weights) == ('a.pt', 'b.pt') == (
        both.validate().yolo_weights, both.validate().smoke_map_yolo_weights)
    assert MLConfig.from_dict({'smoke_map_yolo_weights': None}).smoke_map_yolo_weights is None


@pytest.mark.parametrize('media', MEDIA)  # noqa: F811
def test_the_smoke_map_brings_its_own_detector(networks, detectors, media):  # noqa: F811
    networks()
    gate = P._smoke_gate(detectors().validate(), *MEDIA[media])
    assert gate.status == 'smoke_map' and gate.vehicle_detector.weights == str(detectors.weights)
    assert P._vehicle_detector_result(detectors(), gate) == LARGE


def test_its_boxes_are_the_ones_analysed(networks, monkeypatch, tmp_path, detectors):  # noqa: F811
    """The lorry is a vehicle of its own, with its smoke; the default detector's model is never loaded."""
    networks()
    result = run(monkeypatch, tmp_path, detectors)
    assert result['vehicle_detector'] == LARGE
    assert found(result) == {'car': (8, 8), 'truck': (8, 8)}
    assert set(detectors.loaded) == {'yolo11s'}


@pytest.mark.parametrize('problem, reason', [('missing', 'yolo11s.pt not found'), ('broken', 'yolo11s.pt does not load')])
def test_without_a_usable_file_the_map_runs_on_the_default_detector(networks, monkeypatch, tmp_path, detectors,  # noqa: F811
                                                                    caplog, problem, reason):
    networks()
    clip = scripted_clip(monkeypatch, tmp_path, [([], [CAR_SMOKE])] * 8)
    cfg = detectors()
    if problem == 'missing':
        detectors.weights.unlink()
    else:
        monkeypatch.setattr(P.VehicleDetector, '_ensure_model', lambda self: (
            None if self.weights == str(detectors.weights) else Sees(CAR_ROW)))
    with caplog.at_level('WARNING', logger='asg.ml'):
        result = P.analyze_media(clip, tmp_path / 'out', cfg)
    assert result['smoke_source']['status'] == 'smoke_map'
    assert result['vehicle_detector'] == {'model': 'yolo11n', 'reason': reason}
    assert found(result) == {'car': (8, 8)}
    said = [r.getMessage() for r in caplog.records if 'Vehicle detector of the smoke map' in r.getMessage()]
    assert said == [f'Vehicle detector of the smoke map not used: {reason}; yolo11n.pt finds the vehicles.']


def test_a_file_that_is_no_model_does_not_load(monkeypatch, tmp_path):
    """The real loader, on bytes that are not a checkpoint."""
    weights = tmp_path / 'yolo11s.pt'
    weights.write_bytes(b'not a checkpoint')
    try:
        assert P._smoke_map_vehicle_detector(config(smoke_map_yolo_weights=str(weights))) == (
            None, 'yolo11s.pt does not load')
    finally:
        detector.clear_model_cache()


@pytest.mark.parametrize('source, status', [
    ('smoke_map', 'dbnet_confirmed'), ('cver', 'dbnet_confirmed'), ('unet', 'off')])
def test_every_other_smoke_source_keeps_the_default_detector(networks, shipped_path, monkeypatch, tmp_path,  # noqa: F811
                                                             detectors, source, status):
    networks(smoke_map_problem=NOT_FOUND)
    result = run(monkeypatch, tmp_path, detectors, smoke_source=source)
    assert result['smoke_source']['status'] == status
    assert result['vehicle_detector'] == DEFAULT, 'no reason: the larger one is not wanted here'
    assert set(found(result)) == {'car'} and set(detectors.loaded) == {'yolo11n'}


def test_a_named_detector_is_used_with_the_map_too(networks, monkeypatch, tmp_path, detectors):  # noqa: F811
    networks()
    result = run(monkeypatch, tmp_path, detectors, yolo_weights='anywhere/yolov8n.pt', smoke_map_yolo_weights=None)
    assert result['smoke_source']['status'] == 'smoke_map'
    assert result['vehicle_detector'] == {'model': 'yolov8n', 'reason': ''} and set(found(result)) == {'truck'}


def test_a_map_failing_part_way_takes_its_detector_along(networks, monkeypatch, tmp_path, detectors):  # noqa: F811
    """The file is analysed again with DB-Net and the detector that goes with it: no box of the larger one is left."""
    networks(device='mps', grid=broken_from(3), dbnet_grid=ScriptedNetworks.grid)
    result = run(monkeypatch, tmp_path, detectors)
    assert result['smoke_source']['status'] == 'dbnet_confirmed'
    assert result['vehicle_detector'] == DEFAULT
    assert found(result) == {'car': (8, 8)} and set(detectors.loaded) == {'yolo11s', 'yolo11n'}


def test_helper_boxes_come_from_it_as_well(networks, monkeypatch, tmp_path, detectors):  # noqa: F811
    networks()
    clip = scripted_clip(monkeypatch, tmp_path, [([], [TRUCK_SMOKE])] * 8)
    cfg = detectors()
    unsure = Sees(CAR_ROW, (*LORRY_ROW[:4], 0.2, 7))
    monkeypatch.setattr(P.VehicleDetector, '_ensure_model', lambda self: (
        unsure if self.weights == str(detectors.weights) else Sees(CAR_ROW)))
    result = P.analyze_media(clip, tmp_path / 'out', cfg)
    assert found(result) == {'car': (8, 0), 'vehicle': (8, 8)}


def test_warm_up_loads_the_one_that_will_run(networks, monkeypatch, detectors):  # noqa: F811
    networks()
    monkeypatch.setattr(P.SmokeSegmenter, 'warmup', lambda self: True, raising=False)
    monkeypatch.setattr(P.SmokeSegmenter, 'mode', 'unet', raising=False)
    info = P.warmup(detectors())
    assert info['vehicle_detector'] == LARGE and info['detector_ready'] is True
    assert set(detectors.loaded) == {'yolo11s'}
    detectors.loaded.clear()
    networks(smoke_map_problem=NOT_FOUND)
    assert P.warmup(detectors())['vehicle_detector'] == DEFAULT and set(detectors.loaded) == {'yolo11n'}


def test_the_status_lines_name_it(networks, detectors):  # noqa: F811
    networks()
    assert smoke_cver.status_lines(detectors())[2] == 'vehicle detector: yolo11s'
    detectors.weights.unlink()
    assert smoke_cver.status_lines(detectors())[2] == 'vehicle detector: yolo11n (yolo11s.pt not found)'




# --------------------------------------------------------------------------- #
# the web layer: planned, asked for, and what ran
# --------------------------------------------------------------------------- #
@pytest.fixture
def map_in_use(monkeypatch, settings, tmp_path):
    """Whether the smoke map is going to run, and which detector files are installed."""
    def make(ready=True, files=('yolo11n', 'yolo11s', 'yolov8n')):
        assets = tmp_path / 'ml_assets'
        assets.mkdir(exist_ok=True)
        for name in files:
            (assets / f'{name}.pt').write_bytes(b'x')
        settings.ASG = {**settings.ASG, 'ML_ASSETS_DIR': assets, 'YOLO_WEIGHTS': assets / 'yolo11n.pt'}
        monkeypatch.setattr(smoke_map, 'smoke_map_in_use', ready if callable(ready) else lambda config=None: ready)
        return assets

    return make


def broken_mlcore(config=None):
    raise RuntimeError('no torch here')


@pytest.mark.parametrize('ready, files, name', [
    (True, ('yolo11n', 'yolo11s'), 'yolo11s'), (False, ('yolo11n', 'yolo11s'), 'yolo11n'),
    (True, ('yolo11n',), 'yolo11n'), (broken_mlcore, ('yolo11n', 'yolo11s'), 'yolo11n')])
def test_the_default_model_is_the_one_the_next_run_will_use(map_in_use, ready, files, name):
    from system_config.serializers import _runtime_snapshot

    map_in_use(ready, files)
    assert services.default_model_name() == name == _runtime_snapshot()['detector_model']


@pytest.mark.parametrize('model, default, with_map', [
    ('yolo11s', 'yolo11n', 'yolo11s'), (None, 'yolo11n', 'yolo11s'),
    ('yolo11n', 'yolo11n', ''), ('yolov8n', 'yolov8n', ''), ('deleted', 'yolo11n', '')])
def test_the_snapshot_becomes_the_two_detector_settings(map_in_use, model, default, with_map):
    assets = map_in_use()
    built = services.build_ml_config({'model': model} if model else {})
    assert Path(built.yolo_weights) == assets / f'{default}.pt'
    assert built.smoke_map_yolo_weights == (str(assets / f'{with_map}.pt') if with_map else '')
    assert built.validate().smoke_map_yolo_weights == built.smoke_map_yolo_weights


@pytest.mark.parametrize('model', ['yolo11s', 'yolo11n', None])
def test_a_larger_detector_that_is_not_installed_is_named_all_the_same(map_in_use, model):
    """The default was all there was to choose; the pipeline finds the file missing and says so in the result."""
    assets = map_in_use(files=('yolo11n',))
    built = services.build_ml_config({'model': model} if model else {})
    assert Path(built.yolo_weights) == assets / 'yolo11n.pt'
    assert P._smoke_map_vehicle_detector(built.validate()) == (None, 'yolo11s.pt not found')


def test_another_detector_that_was_asked_for_needs_no_larger_one(map_in_use):
    map_in_use(files=('yolo11n', 'yolov8n'))
    assert services.build_ml_config({'model': 'yolov8n'}).smoke_map_yolo_weights == ''


@pytest.mark.django_db
@pytest.mark.parametrize('asked, planned', [(None, 'yolo11s'), ('yolo11s', 'yolo11s'), ('yolo11n', 'yolo11n'),
                                            ('yolov8n', 'yolov8n')])
def test_the_request_is_frozen_by_name(auth_client, media, fake_mlcore, map_in_use, asked, planned):  # noqa: F811
    map_in_use()
    fake_mlcore.VehicleDetector = type('Loads', (), {'__init__': lambda self, config: None, 'available': True})
    response = analyze(auth_client, media, **({'model': asked} if asked else {}))
    assert response.status_code == 202
    row = AnalysisResult.objects.get(pk=response.json()['analysis_id'])
    assert row.settings_snapshot['model'] == planned and row.status == 'done'


@pytest.mark.django_db
@pytest.mark.parametrize('asked, status', [(None, 'done'), ('yolo11s', 'done'), ('yolov8n', 'failed')])
def test_only_a_detector_without_a_fallback_must_load(auth_client, media, fake_mlcore, map_in_use, asked, status):  # noqa: F811
    """If the smoke map's own one does not load, ``mlcore`` takes the default and says so."""
    map_in_use()
    fake_mlcore.VehicleDetector = type('Broken', (), {'__init__': lambda self, config: None, 'available': False})
    response = analyze(auth_client, media, **({'model': asked} if asked else {}))
    assert AnalysisResult.objects.get(pk=response.json()['analysis_id']).status == status


@pytest.mark.django_db
def test_the_detector_that_ran_is_stored(auth_client, media, fake_mlcore, map_in_use):  # noqa: F811
    """The map was going to run, its files changed, and the run went on without it."""
    map_in_use()
    ran = {'model': 'yolo11n', 'reason': 'yolo11s.pt does not load'}
    fake_mlcore.pipeline.result_factory = lambda: {**fake_result(), 'vehicle_detector': ran}
    analysis_id = analyze(auth_client, media).json()['analysis_id']
    snapshot = AnalysisResult.objects.get(pk=analysis_id).settings_snapshot
    assert snapshot['model'] == 'yolo11n' and snapshot[services.RUNTIME_KEY]['vehicle_detector'] == ran
    shown = auth_client.get(f'/api/analysis/{analysis_id}').json()['settings_snapshot']
    assert shown['model'] == 'yolo11n' and services.RUNTIME_KEY not in shown


@pytest.mark.django_db
@pytest.mark.parametrize('answer', [None, 'yolo11s', {}, {'model': None}])
def test_a_result_without_it_changes_nothing(auth_client, media, fake_mlcore, map_in_use, answer):  # noqa: F811
    map_in_use()
    fake_mlcore.pipeline.result_factory = lambda: {**fake_result(), 'vehicle_detector': answer}
    snapshot = AnalysisResult.objects.get(pk=analyze(auth_client, media).json()['analysis_id']).settings_snapshot
    assert snapshot['model'] == 'yolo11s'
    assert snapshot[services.RUNTIME_KEY]['vehicle_detector'] == (answer if isinstance(answer, dict) else {})


@pytest.mark.parametrize('snapshot, text', [
    ({'model': 'yolo11s', '_runtime': {'vehicle_detector': LARGE}}, 'YOLO11s (Ultralytics)'),
    ({'model': 'yolo11n', '_runtime': {'vehicle_detector': {'model': 'yolo11n', 'reason': 'yolo11s.pt not found'}}},
     'YOLO11n (Ultralytics); yolo11s.pt not found'),
    ({'model': 'yolov8n', '_runtime': {}}, 'YOLOv8n (Ultralytics)'),          # stored before the reason was
    ({'model': 'yolo11n'}, 'YOLO11n (Ultralytics)'), ({}, 'YOLO (Ultralytics)')])
def test_the_report_names_it(snapshot, text):
    from reports.pdf import _vehicle_detector_name

    assert _vehicle_detector_name(AnalysisResult(settings_snapshot=snapshot)) == text


@pytest.mark.parametrize('source, files_ok, expected', [
    ('smoke_map', True, True), ('smoke_map', False, False), ('cver', True, False), ('unet', True, False)])
def test_the_map_is_in_use_when_it_is_wanted_and_its_files_verify(monkeypatch, source, files_ok, expected):
    monkeypatch.setattr(smoke_map, 'smoke_map_status', lambda backbone, head: (files_ok, '' if files_ok else 'why'))
    monkeypatch.setattr(smoke_map, 'load_smoke_map', must_not_run)
    assert smoke_map.smoke_map_in_use(MLConfig(smoke_source=source)) is expected
    monkeypatch.setenv('ASG_SMOKE_SOURCE', source)
    assert smoke_map.smoke_map_in_use() is expected


# --------------------------------------------------------------------------- #
# the launcher
# --------------------------------------------------------------------------- #
@pytest.fixture
def downloads(monkeypatch, tmp_path):
    """The launcher's file and a scripted download of it: what it writes, or the error."""
    path = tmp_path / 'yolo11s.pt'
    monkeypatch.setattr(dev_runner, 'YOLO_MAP_WEIGHTS', path)
    asked = []

    def script(content=b'', error=None):
        def download_file(url, dest, timeout=90):
            asked.append((url, Path(dest)))
            if error is not None:
                raise error
            Path(dest).write_bytes(content)
            return len(content)

        monkeypatch.setattr(dev_runner, 'download_file', download_file)
        return path, asked

    return script


def test_the_committed_file_is_the_pinned_one():
    assert dev_runner.YOLO_MAP_WEIGHTS.name == SMOKE_MAP_YOLO_WEIGHTS.name == f'{services.SMOKE_MAP_DETECTOR_MODEL}.pt'
    assert dev_runner.YOLO_WEIGHTS.name == DEFAULT_YOLO_WEIGHTS.name
    assert dev_runner.sha256_file(dev_runner.YOLO_MAP_WEIGHTS) == dev_runner.YOLO_MAP_SHA256


def test_the_launcher_leaves_a_file_that_is_there_alone(ml_launcher, downloads, capsys):  # noqa: F811
    path, asked = downloads(error=AssertionError('no download'))
    path.write_bytes(b'x' * 1_000_001)
    made = ml_launcher(output='plate reading: available\n')
    assert _run_phase(made).summary == 'ML assets ready' and asked == [] and made.warnings == []
    assert 'detector for the smoke map: yolo11s.pt already present' in capsys.readouterr().out


@pytest.mark.parametrize('content, kept', [(b'published', True), (b'an error page', False)])
def test_the_launcher_downloads_a_missing_one_and_checks_it(ml_launcher, downloads, monkeypatch, capsys,  # noqa: F811
                                                            content, kept):
    path, asked = downloads(content=content)
    monkeypatch.setattr(dev_runner, 'YOLO_MAP_SHA256', hashlib.sha256(b'published').hexdigest())
    made = ml_launcher(output='plate reading: available\n')
    assert _run_phase(made).summary == 'ML assets ready'
    assert asked == [(dev_runner.YOLO_MAP_URL, path)] and path.exists() is kept
    assert made.warnings == ([] if kept else [
        'the downloaded yolo11s.pt is not the published file (sha256 differs); '
        'yolo11n.pt finds the vehicles instead, so some smoke may be missed'])
    assert ('sha256 verified' in capsys.readouterr().out) is kept


@pytest.mark.parametrize('error', [dev_runner.LauncherError('download failed: yolo11s.pt'), OSError('disk full')])
def test_no_error_of_its_download_fails_the_launch(ml_launcher, downloads, error):  # noqa: F811
    downloads(error=error)
    made = ml_launcher(output='plate reading: available\n')
    assert _run_phase(made).summary == 'ML assets ready'
    assert made.warnings == [f'{error}; yolo11n.pt finds the vehicles instead, so some smoke may be missed']

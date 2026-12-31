"""
What the reader of a result is told about the smoke detector that made it.

``smoke_detector`` in the detail answer names the detector and, when something stood in for a
better part or did not work, says so in a plain sentence: without a file name or an error, which
stay in the log.  The health check and the settings page say beforehand whether the smoke map
is going to run.
"""
import hashlib
import re

import numpy as np
import pytest

from analysis.models import AnalysisResult
from analysis.serializers import SmokeDetectorSerializer
from analysis.services import RUNTIME_KEY
from mlcore import pipeline as P
from mlcore import run_notes, smoke_map
from mlcore.weights import PinnedFile

from .test_analysis import (  # noqa: F401  (fixtures)
    FakePipeline,
    analyze,
    fake_mlcore,
    fake_result,
    inline_worker,
    media,
    media_factory,
)
from .test_cver_rules import ScriptedSegmenter
from .test_smoke_before_helper_boxes import ScriptedNetworks, scripted_clip
from .test_smoke_map_gate import (  # noqa: F401  (fixtures)
    CAR_ROW,
    CAR_SMOKE,
    DBNET_NOT_FOUND,
    NOT_FOUND,
    broken_from,
    config,
    networks,
    no_environment_override,
    run_photo,
)

MAP_MISSING = 'The smoke map was not available, so DB-Net was used instead.'
MAP_FAILED = 'The smoke map failed during the analysis, so the whole file was analysed again with DB-Net.'


# --------------------------------------------------------------------------- #
# the sentences
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('source, better, note', [
    ('smoke_map', {}, ''), ('dbnet', {}, ''), ('exhaust_roi', None, ''),
    ('dbnet', {'smoke_map': False}, MAP_MISSING), ('dbnet', {'smoke_map': True}, MAP_FAILED),
    ('exhaust_roi', {'smoke_map': False, 'dbnet': False},
     'The smoke map and DB-Net were not available, so the SmokeUNet was used instead.'),
    ('exhaust_roi', {'smoke_map': True, 'dbnet': False},
     'DB-Net was not available and the smoke map failed during the analysis, '
     'so the whole file was analysed again with the SmokeUNet.'),
    ('exhaust_roi', {'smoke_map': False, 'dbnet': True},
     'The smoke map was not available and DB-Net failed during the analysis, so the SmokeUNet took over.'),
    ('exhaust_roi', {'smoke_map': True, 'dbnet': True},
     'The smoke map and DB-Net failed during the analysis, so the SmokeUNet took over.'),
    ('classical', {'smoke_map': False, 'dbnet': False, 'exhaust_roi': False},
     'The smoke map, DB-Net and the SmokeUNet were not available, so a simple image filter was used instead.'),
])
def test_what_stood_in_for_what(source, better, note):
    assert run_notes.smoke_detector(source, better) == {'source': source, 'backup': note != '', 'note': note}


def test_the_vehicle_detector_and_unreadable_files_are_worth_a_note_too():
    def note(source='smoke_map', better=None, **facts):
        found = run_notes.smoke_detector(source, better, **facts)
        assert found['source'] == source and found['backup'] is True
        return found['note']

    never, partly = (40, 40), (4, 40)
    fewer = 'The vehicle detector did not work on 4 of the 40 frames, so vehicles may be missing from this result.'
    assert note(smaller_vehicle_detector=True) == run_notes.SMALLER_VEHICLE_DETECTOR
    assert note(vehicle_failures=never) == run_notes.NO_VEHICLES
    assert note(vehicle_failures=never, smaller_vehicle_detector=True) == run_notes.NO_VEHICLES, 'neither found any'
    assert note(vehicle_failures=partly) == fewer
    assert note(vehicle_failures=partly, smaller_vehicle_detector=True) == (
        f'{run_notes.SMALLER_VEHICLE_DETECTOR} {fewer}')
    assert note('dbnet', {'smoke_map': False}, vehicle_failures=never) == f'{MAP_MISSING} {run_notes.NO_VEHICLES}'
    assert note('dbnet', {'smoke_map': True}, frames=0, vehicle_failures=never) == run_notes.NO_FRAMES


def test_a_missing_motion_reader_is_told_but_nothing_stood_in_for_it():
    """The smoke map itself ran.  Which runs lack the reader is in ``test_smoke_motion_runs.py``."""
    def found(source='smoke_map', better=None, **facts):
        return run_notes.smoke_detector(source, better, motion_reader_missing=True, **facts)

    said = 'The step that looks at movement did not run, so faint smoke may be missed.'
    assert found() == {'source': 'smoke_map', 'backup': False, 'note': said}
    assert found(smaller_vehicle_detector=True) == {
        'source': 'smoke_map', 'backup': True, 'note': f'{run_notes.SMALLER_VEHICLE_DETECTOR} {said}'}
    assert found(frames=0) == {'source': 'smoke_map', 'backup': True, 'note': run_notes.NO_FRAMES}


@pytest.mark.parametrize('failures', [(0, 0), (0, 40), (3, 40)])
def test_a_frame_the_vehicle_detector_lost_now_and_then_is_not_worth_one(failures):
    assert run_notes.smoke_detector('smoke_map', vehicle_failures=failures)['note'] == ''


# --------------------------------------------------------------------------- #
# whole runs
# --------------------------------------------------------------------------- #
@pytest.fixture
def note(networks, monkeypatch, tmp_path):  # noqa: F811
    """``smoke_detector`` of a run over eight frames with a smoking car."""
    monkeypatch.setattr(ScriptedSegmenter, 'segment_many', lambda self, rois, *, fallback=True: [
        (np.full(roi.shape[:2], 0.9, np.float32), 0.9) for roi in rois])

    def analyse(kind='video', settings=None, prepare=None, **which):
        networks(**{'device': 'mps', **which})
        clip = scripted_clip(monkeypatch, tmp_path, [([CAR_ROW], [CAR_SMOKE])] * 8)
        if prepare:
            prepare()
        settings = settings or {}
        result = (run_photo(tmp_path, ([CAR_ROW], [CAR_SMOKE]), **settings) if kind == 'photo'
                  else P.analyze_media(clip, tmp_path / 'out', config(**settings)))
        found = result['smoke_detector']
        assert set(found) == {'source', 'backup', 'note'} and found['backup'] is bool(found['note'])
        assert not re.search(r'[/\\_]|\.(pt|pth|safetensors)|Error|frame \d', found['note'])
        return found['source'], found['note']

    return analyse


def test_the_smoke_map_needs_no_note(note):
    assert note() == note('photo') == ('smoke_map', '')


def test_a_detector_the_operator_chose_is_no_backup(note):
    assert note(settings={'smoke_source': 'cver'}) == ('dbnet', '')
    assert note('photo', settings={'smoke_source': 'cver'}) == ('exhaust_roi', '')
    assert note(settings={'smoke_source': 'unet'}) == ('exhaust_roi', '')


def test_weights_that_are_missing(note):
    assert note(smoke_map_problem=NOT_FOUND) == ('dbnet', MAP_MISSING)
    assert note('photo', smoke_map_problem=NOT_FOUND) == (
        'exhaust_roi', 'The smoke map was not available, so the SmokeUNet was used instead.')
    assert note(smoke_map_problem=NOT_FOUND, dbnet_problem=DBNET_NOT_FOUND) == (
        'exhaust_roi', 'The smoke map and DB-Net were not available, so the SmokeUNet was used instead.')
    assert note(settings={'smoke_source': 'cver'}, dbnet_problem=DBNET_NOT_FOUND) == (
        'exhaust_roi', 'DB-Net was not available, so the SmokeUNet was used instead.')


def test_without_the_smoke_unet_its_stand_in_is_named(note, monkeypatch):
    def classical():
        monkeypatch.setattr(ScriptedSegmenter, 'resolved_mode', staticmethod(lambda: 'classical'), raising=False)
        monkeypatch.setattr(P.SmokeSegmenter, 'resolved_mode', staticmethod(lambda: 'classical'))

    assert note(prepare=classical) == ('smoke_map', ''), 'the map does not use it'
    assert note(prepare=classical, smoke_map_problem=NOT_FOUND) == (
        'classical', 'The smoke map, DB-Net and the SmokeUNet were not available, so a simple image filter was used '
                     'instead.')
    assert note(prepare=classical, settings={'smoke_source': 'unet'}) == (
        'classical', 'The SmokeUNet was not available, so a simple image filter was used instead.')


@pytest.mark.parametrize('first_bad', [0, 5])
def test_networks_that_fail_on_the_way(note, first_bad):
    good, bad = ScriptedNetworks.grid, broken_from(first_bad)
    assert note(grid=bad, dbnet_grid=good) == ('dbnet', MAP_FAILED)
    assert note(smoke_map_problem=NOT_FOUND, dbnet_grid=bad) == (
        'exhaust_roi', 'The smoke map was not available and DB-Net failed during the analysis, so the SmokeUNet took '
                       'over.')
    assert note(grid=bad, dbnet_grid=bad)[1].startswith('The smoke map and DB-Net failed during the analysis')
    assert note('photo', grid=broken_from(0))[1].endswith('so the whole file was analysed again with the SmokeUNet.')


@pytest.mark.parametrize('answers, note_expected', [
    (0, run_notes.NO_VEHICLES),
    (1, 'The vehicle detector did not work on 7 of the 8 frames, so vehicles may be missing from this result.'),
    (8, '')], ids=['on every frame', 'after its first answer', 'never'])
@pytest.mark.parametrize('failure', ['raises', 'does not load'])
def test_a_vehicle_detector_that_fails(note, monkeypatch, failure, answers, note_expected):
    """Without the note "0 vehicles" reads as an empty road."""
    asked = []

    class Net(ScriptedNetworks):
        def predict(self, *args, **kwargs):
            asked.append(1)
            if len(asked) > answers:
                raise RuntimeError('MPS backend out of memory')
            return super().predict(*args, **kwargs)

    def load(self):
        if failure == 'raises':
            return Net()
        asked.append(1)
        return None if len(asked) > answers else ScriptedNetworks()

    assert note(prepare=lambda: monkeypatch.setattr(P.VehicleDetector, '_ensure_model', load)) == (
        'smoke_map', note_expected)


def test_the_larger_vehicle_detector_is_missing(note, tmp_path):
    settings = {'smoke_map_yolo_weights': str(tmp_path / 'yolo11s.pt')}
    assert note(settings=settings) == ('smoke_map', run_notes.SMALLER_VEHICLE_DETECTOR)
    assert note('photo', settings=settings) == ('smoke_map', run_notes.SMALLER_VEHICLE_DETECTOR)
    assert note(settings=settings, smoke_map_problem=NOT_FOUND) == ('dbnet', MAP_MISSING), 'which does without it'


@pytest.mark.parametrize('kind', ['video', 'photo'])
def test_a_file_of_which_no_frame_could_be_processed(note, monkeypatch, kind):
    def fail(*_args):
        raise ValueError('no frame')

    assert note(kind, prepare=lambda: monkeypatch.setattr(P._FrameAnalyzer, 'process', fail)) == (
        'smoke_map', run_notes.NO_FRAMES)


# --------------------------------------------------------------------------- #
# the web layer
# --------------------------------------------------------------------------- #
SAID = {'source': 'dbnet', 'backup': True, 'note': MAP_FAILED}


@pytest.mark.django_db
@pytest.mark.parametrize('result, answer', [
    (SAID, SAID), ({'source': 'smoke_map', 'backup': False, 'note': ''},) * 2,
    (None, None), ('dbnet', None), ({}, None), ({'source': 'dbnet'}, {'source': 'dbnet', 'backup': False, 'note': ''})])
def test_it_is_stored_and_answered(auth_client, media, fake_mlcore, result, answer):  # noqa: F811
    fake_mlcore.analyze_media = FakePipeline(result_factory=lambda: {**fake_result(), 'smoke_detector': result})
    analysis_id = analyze(auth_client, media).json()['analysis_id']
    body = auth_client.get(f'/api/analysis/{analysis_id}').json()
    assert body['smoke_detector'] == answer and body['status'] == 'done'
    stored = AnalysisResult.objects.get(pk=analysis_id).settings_snapshot[RUNTIME_KEY]['smoke_detector']
    assert stored == (result if isinstance(result, dict) else None)
    assert RUNTIME_KEY not in body['settings_snapshot']


@pytest.mark.django_db
def test_an_analysis_from_before_has_none(auth_client, media, fake_mlcore):  # noqa: F811
    analysis = AnalysisResult.objects.get(pk=analyze(auth_client, media).json()['analysis_id'])
    del analysis.settings_snapshot[RUNTIME_KEY]['smoke_detector']
    analysis.save(update_fields=['settings_snapshot'])
    assert auth_client.get(f'/api/analysis/{analysis.pk}').json()['smoke_detector'] is None


def test_the_schema_names_every_source():
    assert list(SmokeDetectorSerializer().fields['source'].choices) == list(run_notes.DETECTOR_NAMES)


@pytest.mark.django_db
@pytest.mark.parametrize('files_fine', [True, False])
@pytest.mark.parametrize('chosen', ['smoke_map', 'cver'])
def test_health_and_settings_say_it_beforehand(auth_client, api, settings_row, monkeypatch, files_fine, chosen):
    """Health: are the files there; settings: will a run use them."""
    monkeypatch.setenv('ASG_SMOKE_SOURCE', chosen)
    monkeypatch.setattr(smoke_map, 'smoke_map_status', lambda *paths: (files_fine, '' if files_fine else NOT_FOUND))
    health = api.get('/api/health/')
    assert health.status_code == 200 and health.json()['status'] == 'ok'
    assert health.json()['ml_assets']['smoke_map'] is files_fine
    runtime = auth_client.get('/api/settings').json()['runtime']
    assert runtime['smoke_map'] is (files_fine and chosen == 'smoke_map')


@pytest.mark.django_db
def test_health_goes_by_the_pinned_checksums(api, monkeypatch, tmp_path):
    """A file of the right name that was cut short is no smoke map."""
    weights = tmp_path / 'weights'
    weights.write_bytes(b'all of it')
    pinned = PinnedFile('smoke map head', weights, hashlib.sha256(b'all of it').hexdigest(), '')
    monkeypatch.setattr(smoke_map, '_pinned', lambda *paths: (pinned,))

    def reported():
        return api.get('/api/health/').json()['ml_assets']['smoke_map']

    assert reported() is True
    weights.write_bytes(b'all of')
    assert reported() is False
    weights.unlink()
    assert reported() is False


@pytest.mark.django_db
def test_health_survives_a_broken_mlcore(api, monkeypatch):
    def broken(*_paths):
        raise RuntimeError('no torch here')

    monkeypatch.setattr(smoke_map, 'smoke_map_status', broken)
    answer = api.get('/api/health/')
    assert answer.status_code == 200 and answer.json()['ml_assets']['smoke_map'] is False

"""The video smoke source reproduces the evaluation's offline replay, frame by frame.

``fixtures/cver/`` was recorded with the offline replay the evaluation scored
(its own region, assignment, confirmation, carry-over and persistence code --
not ``mlcore.smoke_cver``) on the two bundled sample videos, on CPU:

* ``parity.json``: per sampled frame, the product detector's boxes and, for
  DB-Net stride 1 and 2, the detections whose region the SmokeUNet confirmed,
  plus the media verdict after the product's persistence rule;
* ``grids.npz``: DB-Net's block probabilities per frame (float16, as the
  evaluation cached them).

Here the product code gets the same frames, boxes and grids, runs the real
SmokeUNet on CPU and has to land on the same confirmed set on every frame and
the same verdict -- through :class:`CVerSource` directly and through
:func:`analyze_media`.  A last test checks the product's own DB-Net wrapper
against the recorded grids when the checkpoint is on disk.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from mlcore import pipeline as P
from mlcore.config import DBNET_SHA256, DBNET_WEIGHTS, SAMPLE_MEDIA_DIR, MLConfig
from mlcore.preprocess import enhance, iter_frames
from mlcore.segmenter import SmokeSegmenter
from mlcore.smoke_cver import CVerSource

from .test_plate_pipeline import plates  # noqa: F401  (fixture: scripted plate reader, runtime available)

FIXTURES = Path(__file__).parent / 'fixtures' / 'cver'
SPEC = json.loads((FIXTURES / 'parity.json').read_text(encoding='utf-8'))
VIDEOS = sorted(SPEC['videos'])
CASES = [(video, stride) for video in VIDEOS for stride in ('1', '2')]


@pytest.fixture(scope='module')
def grids():
    with np.load(FIXTURES / 'grids.npz') as data:
        return {name: data[name].astype(np.float32) for name in data.files}


@pytest.fixture(scope='module')
def segmenter():
    seg = SmokeSegmenter(_config())
    if seg.resolved_mode() != 'unet':
        pytest.skip('the SmokeUNet checkpoint is not available')
    return seg


def _config(**overrides):
    return MLConfig(device='cpu', **overrides).validate()


def _video(name):
    path = Path(SAMPLE_MEDIA_DIR) / name
    if not path.is_file():
        pytest.skip(f'{name} is not in sample_media/')
    return path


def _frames(path, cfg):
    return list(iter_frames(path, cfg.frame_sample_rate, cfg.max_frames, float(cfg.max_video_seconds)))


def _detections(spec):
    out, k = [], 0
    for _fi, n in spec['frames']:
        out.append([{'bbox': {'x': x, 'y': y, 'w': w, 'h': h}, 'confidence': c, 'vehicle_type': t}
                    for x, y, w, h, c, t in spec['detections'][k:k + n]])
        k += n
    return out


def test_fixture_covers_both_verdicts_and_the_above_the_cab_clause():
    verdicts = {SPEC['videos'][v]['expected']['1']['alarm'] for v in VIDEOS}
    assert verdicts == {True, False}
    assert sum(SPEC['videos'][v]['confirming_clauses_stride1']['up'] for v in VIDEOS) > 0


@pytest.mark.parametrize('video, stride', CASES)
def test_confirmed_detections_match_the_offline_replay(video, stride, grids, segmenter):
    spec = SPEC['videos'][video]
    cfg = _config()
    frames = _frames(_video(video), cfg)
    assert [fi for fi, _ts, _raw in frames] == [fi for fi, _n in spec['frames']]

    current = {}
    src = CVerSource(cfg, segmenter, lambda raw: grids[Path(video).stem][current['seq']], int(stride))
    floor = P.smoke_blob_floor(frames[0][2].shape)
    got = []
    for seq, ((_fi, _ts, raw), dets) in enumerate(zip(frames, _detections(spec))):
        current['seq'] = seq
        got.append(sorted(src.analyze(raw, enhance(raw), dets, floor)))
    assert got == spec['expected'][stride]['confirmed']


def _analyze_with_recordings(video, stride, grids, monkeypatch, tmp_path, cfg):
    """``analyze_media`` with DB-Net replaced by the recorded grids and YOLO by the recorded boxes."""
    path = _video(video)
    by_frame = {raw.tobytes(): seq for seq, (_fi, _ts, raw) in enumerate(_frames(path, cfg))}
    grid_of = grids[Path(video).stem]
    gate = P._SmokeGate(P.SMOKE_STATUS_DBNET, '', int(stride), 'cpu',
                        lambda raw: grid_of[by_frame[raw.tobytes()]])
    monkeypatch.setattr(P, '_smoke_gate', lambda _cfg, kind, planned=None: gate if kind == 'video' else None)
    scripted = iter(_detections(SPEC['videos'][video]))
    monkeypatch.setattr(P.VehicleDetector, 'detect', lambda self, frame, conf=None: next(scripted))
    return P.analyze_media(path, tmp_path / 'out', cfg)


@pytest.mark.parametrize('video, stride', CASES)
def test_analyze_media_reaches_the_offline_verdict(video, stride, grids, segmenter, monkeypatch, tmp_path):
    spec = SPEC['videos'][video]
    expected = spec['expected'][stride]
    result = _analyze_with_recordings(video, stride, grids, monkeypatch, tmp_path, _config(plate_enabled=False))

    assert result['smoke_source'] == {'status': 'dbnet_confirmed', 'detector': 'dbnet+smokeunet',
                                      'reason': '', 'dbnet_stride': int(stride)}
    assert result['frames_processed'] == len(spec['frames'])
    assert (result['total_smoke'] > 0) == expected['alarm']
    if expected['alarm']:
        assert result['total_smoke'] == expected['confirmed_detections']
        assert result['overall_severity'] in {'low', 'moderate', 'high'}
        assert result['annotated_frames']
    else:
        assert result['overall_severity'] in (None, 'none')


def test_plates_are_read_for_the_vehicles_flagged_with_smoke(grids, segmenter, monkeypatch, tmp_path, plates):
    result = _analyze_with_recordings('sample_truck_smoking.mp4', '1', grids, monkeypatch, tmp_path, _config())
    smoky = {v['track_index'] for v in result['vehicles'] if v['smoke']}
    assert smoky and result['plate_run']['status'] == 'ran'
    assert result['identified_vehicles']
    for entry in result['identified_vehicles']:
        assert (entry['plate']['status'] != 'skipped') == (entry['track_index'] in smoky)


def test_product_dbnet_reproduces_the_recorded_grids(grids):
    from mlcore.dbnet import dbnet_status, load_dbnet, predict_grid

    if not dbnet_status(DBNET_WEIGHTS, DBNET_SHA256)[0]:
        pytest.skip('DB-Net weights are not on disk (python tools/fetch_dbnet.py)')
    import torch

    device = torch.device('cpu')
    net, reason = load_dbnet(DBNET_WEIGHTS, DBNET_SHA256, device)
    assert net is not None, reason
    cfg = _config()
    for video in VIDEOS:
        frames = _frames(_video(video), cfg)
        for seq in (0, len(frames) // 2, len(frames) - 1):
            grid = predict_grid(net, frames[seq][2], device)
            recorded = grids[Path(video).stem][seq]
            assert grid.shape == recorded.shape
            assert np.abs(grid - recorded).max() < 2e-3


def test_carried_regions_reuse_the_mask_of_their_dbnet_frame(grids, segmenter, monkeypatch, tmp_path):
    video = 'sample_truck_smoking.mp4'
    result = _analyze_with_recordings(video, '2', grids, monkeypatch, tmp_path, _config(plate_enabled=False))
    frames = SPEC['videos'][video]['frames']
    seq_of = {fi: seq for seq, (fi, _n) in enumerate(frames)}
    smoky = [v for v in result['vehicles'] if v['smoke']]
    carried = [v for v in smoky if seq_of[v['frame_number']] % 2]
    own = [v for v in smoky if not seq_of[v['frame_number']] % 2]
    assert carried and own
    assert all(v['smoke']['mask_path'] for v in own)
    # no second PNG: one file per DB-Net-frame record
    assert len(list((tmp_path / 'out' / 'masks').iterdir())) == len(own)
    # each carried record points at a PNG (and its placement) written on the previous DB-Net frame
    own_by_path = {v['smoke']['mask_path']: v for v in own}
    for v in carried:
        source = own_by_path[v['smoke']['mask_path']]
        assert seq_of[source['frame_number']] == seq_of[v['frame_number']] - 1
        assert v['smoke']['mask_box'] == source['smoke']['mask_box']

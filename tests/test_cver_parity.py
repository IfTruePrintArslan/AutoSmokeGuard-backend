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

**Platforms.**  The fixture was recorded on arm64 macOS.  On x86-64 Linux the
bundled FFmpeg decodes the same clip differently (up to 4 grey levels on ~95 %
of the pixels of a frame), and that alone moves the SmokeUNet's maximum inside
a region by up to 0.153 on these clips; with identical decoded frames the two
platforms agree to 0.0025.  ``parity.json`` therefore also records every owned
region's reference SmokeUNet maximum (``regions``: ``[region, vehicle, max
probability, pixels >= 0.5]``).  A region whose reference maximum lies within
:data:`BORDERLINE` of the 0.5 confirm threshold may confirm differently here;
every other region must confirm exactly as recorded, and the product must then
reproduce, frame by frame, what the reference rule gives with this platform's
confirmations (2 of the 77 owned regions are borderline).
"""
import functools
import json
import math
from pathlib import Path

import numpy as np
import pytest

from mlcore import pipeline as P
from mlcore.config import DBNET_SHA256, DBNET_WEIGHTS, SAMPLE_MEDIA_DIR, MLConfig
from mlcore.preprocess import enhance, iter_frames
from mlcore.segmenter import SmokeSegmenter
from mlcore.smoke_cver import CVerSource, _region_crop, assign_regions, block_regions, iou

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
    return MLConfig(**{'device': 'cpu', 'smoke_source': 'cver', **overrides}).validate()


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


#: Half-width of the band around the 0.5 confirm threshold in which a region's
#: reference SmokeUNet maximum counts as borderline.  Measured cross-platform
#: decode noise moves that maximum by up to 0.153 on these clips (see above).
BORDERLINE = 0.2


@functools.lru_cache(maxsize=None)
def _grids_of(video):
    with np.load(FIXTURES / 'grids.npz') as data:
        return data[Path(video).stem].astype(np.float32)


@functools.lru_cache(maxsize=None)
def platform_confirmations(video):
    """Per sampled frame, the set of vehicles with a region the SmokeUNet confirms *on this platform*.

    Measured region by region with the product's own region, assignment and crop
    code on the recorded boxes and grids.  Every region whose reference maximum
    is not borderline must confirm exactly as recorded.
    """
    spec = SPEC['videos'][video]
    cfg = _config()
    seg = SmokeSegmenter(cfg)
    if seg.resolved_mode() != 'unet':
        pytest.skip('the SmokeUNet checkpoint is not available')
    frames = _frames(_video(video), cfg)
    confirmed, flips = [], []
    for seq, ((_fi, _ts, raw), dets, reference) in enumerate(zip(frames, _detections(spec), spec['regions'])):
        work = enhance(raw)
        h, w = work.shape[:2]
        here = {}
        if dets:
            boxes = [(d['bbox']['x'], d['bbox']['y'], d['bbox']['x'] + d['bbox']['w'],
                      d['bbox']['y'] + d['bbox']['h']) for d in dets]
            regions = block_regions(_grids_of(video)[seq], cfg.cver_block_threshold, cfg.cver_min_blocks, h, w)
            owners = assign_regions(regions, boxes, cfg.cver_match_distance_px * math.sqrt(h * w / (960 * 540.0)),
                                    cfg.cver_above_rise, cfg.cver_above_side)
            for ri, (region, owner) in enumerate(zip(regions, owners)):
                if owner < 0:
                    continue
                box, inside = _region_crop(region, h, w)
                (prob, _conf), = seg.segment_many([work[box[1]:box[3], box[0]:box[2]]], fallback=False)
                here[ri] = (owner, float(np.asarray(prob, np.float32)[inside].max()))
        assert sorted(here) == [r[0] for r in reference], f'frame {seq}: owned regions differ'
        frame_set = set()
        for ri, owner, ref_max, _n50 in reference:
            got_owner, got_max = here[ri]
            assert got_owner == owner
            if abs(ref_max - 0.5) >= BORDERLINE:
                assert (got_max >= 0.5) == (ref_max >= 0.5), (
                    f'frame {seq} region {ri}: SmokeUNet max {got_max:.4f} vs reference {ref_max:.4f}')
            elif (got_max >= 0.5) != (ref_max >= 0.5):
                flips.append((seq, ri, ref_max, got_max))
            if got_max >= cfg.cver_confirm_min_prob:
                frame_set.add(owner)
        confirmed.append(frame_set)
    return tuple(frozenset(c) for c in confirmed), tuple(flips)


def platform_expected(video, stride):
    """The reference rule (offline replay) applied to this platform's confirmations: per-frame sets."""
    spec = SPEC['videos'][video]
    confirmed, flips = platform_confirmations(video)
    if not flips:
        return spec['expected'][stride]['confirmed']
    if stride == '1':
        return [sorted(c) for c in confirmed]
    boxes = [[(d['bbox']['x'], d['bbox']['y'], d['bbox']['x'] + d['bbox']['w'], d['bbox']['y'] + d['bbox']['h'])
              for d in dets] for dets in _detections(spec)]
    out = []
    for seq, c in enumerate(confirmed):
        if seq % 2 == 0:
            out.append(sorted(c))
        else:   # skipped frame: carried from the previous DB-Net frame's confirmed boxes, IoU >= 0.3
            previous = [boxes[seq - 1][k] for k in out[seq - 1]]
            out.append([k for k, b in enumerate(boxes[seq]) if any(iou(b, p) >= 0.3 for p in previous)])
    return out


def test_only_borderline_regions_may_confirm_differently_from_the_reference():
    regions = [r for v in VIDEOS for frame in SPEC['videos'][v]['regions'] for r in frame]
    borderline = [r for r in regions if abs(r[2] - 0.5) < BORDERLINE]
    assert (len(regions), len(borderline)) == (77, 2)
    for video in VIDEOS:
        platform_confirmations(video)       # asserts every non-borderline region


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
    assert got == platform_expected(video, stride)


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
        assert result['total_smoke'] == sum(len(c) for c in platform_expected(video, stride))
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

    import hashlib

    device = torch.device('cpu')
    net, reason = load_dbnet(DBNET_WEIGHTS, DBNET_SHA256, device)
    assert net is not None, reason
    cfg = _config()
    compared = 0
    for video in VIDEOS:
        frames = _frames(_video(video), cfg)
        shas = SPEC['videos'][video]['frame_sha256']
        for seq in (0, len(frames) // 2, len(frames) - 1):
            raw = frames[seq][2]
            # The grids were recorded from arm64-macOS decodes; another platform's
            # FFmpeg decodes the clip a few grey levels differently, so only an
            # identically decoded frame can be compared.
            if hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest() != shas[seq]:
                continue
            grid = predict_grid(net, raw, device)
            recorded = grids[Path(video).stem][seq]
            assert grid.shape == recorded.shape
            assert np.abs(grid - recorded).max() < 2e-3
            compared += 1
    if not compared:
        pytest.skip('this platform decodes the sample clips differently from the recording platform')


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
    # each carried record points at the PNG written on the previous DB-Net frame, placed on
    # its OWN frame: the source placement moved with the vehicle box (as the overlay is)
    own_by_path = {v['smoke']['mask_path']: v for v in own}
    moved = 0
    for v in carried:
        source = own_by_path[v['smoke']['mask_path']]
        assert seq_of[source['frame_number']] == seq_of[v['frame_number']] - 1
        src, box = source['smoke']['mask_box'], v['smoke']['mask_box']
        dx = v['bounding_box']['x'] - source['bounding_box']['x']
        dy = v['bounding_box']['y'] - source['bounding_box']['y']
        expected = {**src,
                    'x': min(max(0, src['x'] + dx), max(0, src['frame_width'] - src['width'])),
                    'y': min(max(0, src['y'] + dy), max(0, src['frame_height'] - src['height']))}
        assert box == expected
        moved += box != src
    assert moved, 'the clip must exercise a carried region that moved'


def test_a_carried_record_whose_source_mask_was_never_written_has_none(grids, segmenter, monkeypatch, tmp_path):
    monkeypatch.setattr(P, 'MAX_MASK_ARTIFACTS', 3)            # budget spent after three PNGs
    video = 'sample_truck_smoking.mp4'
    result = _analyze_with_recordings(video, '2', grids, monkeypatch, tmp_path, _config(plate_enabled=False))
    seq_of = {fi: seq for seq, (fi, _n) in enumerate(SPEC['videos'][video]['frames'])}
    smoky = [v for v in result['vehicles'] if v['smoke']]
    def box(v):
        b = v['bounding_box']
        return (b['x'], b['y'], b['x'] + b['w'], b['y'] + b['h'])

    from mlcore.smoke_cver import iou

    with_png = without_png = 0
    for v in smoky:
        seq = seq_of[v['frame_number']]
        if not seq % 2:
            continue
        # the DB-Net-frame records it can have been carried from (IoU >= 0.3)
        sources = [o for o in smoky if seq_of[o['frame_number']] == seq - 1 and iou(box(o), box(v)) >= 0.3]
        assert sources
        paths = {o['smoke']['mask_path'] for o in sources}
        if v['smoke']['mask_path']:
            assert v['smoke']['mask_path'] in paths
            with_png += 1
        else:
            assert v['smoke']['mask_box'] is None
            if paths == {None}:
                without_png += 1
    assert with_png and without_png
    assert len(list((tmp_path / 'out' / 'masks').iterdir())) == 3

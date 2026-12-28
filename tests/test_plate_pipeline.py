"""
Number-plate reading inside the analysis pipeline.

The pipeline keeps a few raw crops of every vehicle that showed a smoke
response, and after the persistence decision reads the plate of every
tracked vehicle that ends up with a smoke region in the result.  What has to
hold:

* only vehicles with smoke in the *final* result are read -- including a
  track that failed the persistence rule but kept its smoke because another
  track passed it -- and every other vehicle is ``skipped``;
* plate reading can never change or fail the smoke analysis: switched off,
  runtime unavailable or a crash in the plate code all leave the smoke
  results identical and explain themselves in ``plate_run``;
* the crop bank is bounded, holds raw (un-enhanced) crops and only crops of
  detections that showed a smoke response;
* cancellation is honoured inside the plate stage, and the documented
  progress checkpoints are unchanged;
* plate text never reaches the log.

**No real models** in the pipeline tests: ``_FrameAnalyzer`` is the
``StubAnalyzer`` from ``test_smoke_persistence`` and the plate reader is a
scripted fake.  :class:`PlateReader` itself is unit-tested with a fake
detector/OCR, plus one real ONNX run on a committed fixture.
"""
import logging
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from mlcore import pipeline as P
from mlcore.config import MLConfig
from mlcore.plates import reader as reader_mod
from mlcore.plates import runtime as runtime_mod
from mlcore.plates.crops import MAX_CROP_SIDE, CropBank, crop_quality
from mlcore.plates.reader import PlateReader, PlateResult, plate_layout
from mlcore.plates.runtime import PlateRuntimeStatus

from .test_smoke_persistence import StubAnalyzer, detection

FIXTURES = Path(__file__).resolve().parent / 'fixtures' / 'plates'
CHECKPOINTS = (5, 15, 40, 75, 90, 100)
PLATE_STATUSES = {'read', 'uncertain', 'unreadable', 'not_found', 'skipped'}
#: Looks like a plate on purpose: it must never appear in a log line.
SECRET_PLATE = 'LEA1234'


# ---------------------------------------------------------------------------
# Fakes and helpers
# ---------------------------------------------------------------------------

def plate_result(status='read', text=SECRET_PLATE, confidence=0.93):
    """A scripted reading with a small plate image (to check the upscale)."""
    found = status not in ('not_found', 'skipped')
    return PlateResult(
        status=status,
        text=text if status in ('read', 'uncertain') else '',
        year='16' if status in ('read', 'uncertain') else None,
        confidence=confidence if status in ('read', 'uncertain') else 0.0,
        frames_read=3 if status in ('read', 'uncertain') else 0,
        plate_image=np.full((20, 64, 3), 200, dtype=np.uint8) if found else None,
        box=(5, 40, 69, 60) if found else None,
        crop_index=0 if found else None,
    )


class FakePlateReader:
    """Stands in for :class:`mlcore.plates.reader.PlateReader`.

    Class-level bookkeeping because the pipeline constructs it itself.
    ``results`` is consumed in call order; an exception instance in it is
    raised instead of returned.
    """

    instances = []
    calls = []
    results = []
    raise_on_init = None
    on_read = None

    @classmethod
    def reset(cls):
        cls.instances = []
        cls.calls = []
        cls.results = []
        cls.raise_on_init = None
        cls.on_read = None

    def __init__(self, cfg, **_kwargs):
        if FakePlateReader.raise_on_init is not None:
            raise FakePlateReader.raise_on_init
        FakePlateReader.instances.append(self)
        self.cfg = cfg

    def read_vehicle(self, crops):
        FakePlateReader.calls.append([np.array(c, copy=True) for c in crops])
        if FakePlateReader.on_read is not None:
            FakePlateReader.on_read(len(FakePlateReader.calls))
        outcome = FakePlateReader.results.pop(0) if FakePlateReader.results else plate_result()
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.fixture
def plates(monkeypatch):
    """A scripted plate reader behind an "available" runtime."""
    FakePlateReader.reset()
    monkeypatch.setattr(reader_mod, 'PlateReader', FakePlateReader)
    monkeypatch.setattr(runtime_mod, 'plate_runtime_status',
                        lambda cfg=None: PlateRuntimeStatus(True, ''))
    yield FakePlateReader
    FakePlateReader.reset()


def run(monkeypatch, tmp_path, script, *, kind='video', config=None,
        progress_cb=None, out='out', frames=None, analyzer=StubAnalyzer):
    """Drive the real :func:`analyze_media` over a scripted detection stream.

    On the exhaust-ROI source, whatever weights are installed: on the smoke map a track
    that fails the persistence rule keeps no smoke (``test_smoke_map_rule.py``).
    """
    # StubAnalyzer.__init__ reads StubAnalyzer.script by name, subclasses included.
    StubAnalyzer.script = script
    monkeypatch.setattr(P, '_FrameAnalyzer', analyzer)
    if frames is None:
        frames = [np.full((240, 320, 3), 40, dtype=np.uint8) for _ in script]
    stream = [(index, index * 0.2, frame) for index, frame in enumerate(frames)]
    if kind == 'video':
        monkeypatch.setattr(P, 'probe_video', lambda _path: {
            'width': 320, 'height': 240, 'fps': 15.0,
            'frame_count': len(script) * 5, 'duration': len(script) / 3.0,
        })
        monkeypatch.setattr(P, 'iter_frames', lambda *a, **kw: iter(stream))
        source = tmp_path / 'clip.mp4'
    else:
        monkeypatch.setattr(P, 'load_image', lambda _path: stream[0][2])
        source = tmp_path / 'still.jpg'
    source.write_bytes(b'not really media; every decoder is stubbed out')
    config = replace(config or MLConfig(), smoke_source='unet')
    return P.analyze_media(source, tmp_path / out, config, progress_cb=progress_cb)


def two_vehicles(frames=12, hits=8, b_smoking=()):
    """Vehicle A (left, moving) fires on its first *hits* frames; B (top right) on *b_smoking*."""
    script = []
    for index in range(frames):
        script.append([
            detection(20 + index * 4, y=120, smoking=index < hits),
            detection(220, y=10, w=80, h=60, smoking=index in b_smoking,
                      vehicle_type='truck'),
        ])
    return script


def by_track(result):
    return {entry['track_index']: entry for entry in result['identified_vehicles']}


def plate_files(tmp_path, out='out'):
    return sorted((tmp_path / out / 'plates').glob('*')) if (tmp_path / out / 'plates').exists() else []


# ---------------------------------------------------------------------------
# Which vehicles are read
# ---------------------------------------------------------------------------

def test_only_tracks_with_smoke_are_read(monkeypatch, tmp_path, plates):
    result = run(monkeypatch, tmp_path, two_vehicles())

    assert result['smoke_persistence']['confirmed_vehicles'] == 1
    assert len(plates.calls) == 1, 'only the smoking vehicle is read'
    assert result['plate_run']['status'] == 'ran'
    assert result['plate_run']['reason'] == ''

    tracks = by_track(result)
    assert sorted(tracks) == [0, 1], 'one entry per tracked vehicle'
    assert tracks[0]['plate']['status'] == 'read'
    assert tracks[0]['plate']['text'] == SECRET_PLATE
    assert tracks[0]['plate']['year'] == '16'
    assert tracks[0]['plate']['frames_read'] == 3
    assert tracks[1]['plate'] == {
        'status': 'skipped', 'text': '', 'year': None, 'confidence': None,
        'frames_read': 0, 'box': None, 'image_path': None,
    }
    # Every detection row carries its track, and the two agree.
    assert all(isinstance(v['track_index'], int) for v in result['vehicles'])
    assert {v['track_index'] for v in result['vehicles']} == {0, 1}
    assert [v['track_index'] for v in result['vehicles'][:2]] == [0, 1]


def test_failed_persistence_track_with_kept_smoke_is_read(monkeypatch, tmp_path, plates):
    """B fires once (never persistent) but keeps its region because A passed."""
    result = run(monkeypatch, tmp_path, two_vehicles(b_smoking=(9,)))

    persistence = result['smoke_persistence']
    assert persistence['confirmed_vehicles'] == 1
    assert [t['track_id'] for t in persistence['confirmed']] == [0]
    assert any(v['smoke'] for v in result['vehicles'] if v['track_index'] == 1), \
        'precondition: B kept its smoke region'

    assert len(plates.calls) == 2
    tracks = by_track(result)
    assert tracks[1]['plate']['status'] != 'skipped'


def test_transient_smoke_is_not_read(monkeypatch, tmp_path, plates):
    """A clip whose responses were all discarded has no vehicle with smoke to read."""
    result = run(monkeypatch, tmp_path, two_vehicles(hits=1))

    assert result['total_smoke'] == 0
    assert plates.calls == []
    assert result['plate_run']['status'] == 'ran'
    assert {e['plate']['status'] for e in result['identified_vehicles']} == {'skipped'}


def test_still_image_vehicle_with_smoke_is_read(monkeypatch, tmp_path, plates):
    result = run(monkeypatch, tmp_path, [[detection(60, smoking=True), detection(200, y=10)]],
                 kind='image')

    assert len(plates.calls) == 1
    assert len(plates.calls[0]) == 1, 'a still image offers one appearance'
    tracks = by_track(result)
    assert tracks[0]['plate']['status'] == 'read'
    assert tracks[1]['plate']['status'] == 'skipped'


def test_identified_vehicle_fields(monkeypatch, tmp_path, plates):
    script = two_vehicles()
    # A is mostly a car; one frame calls it a truck.
    script[3][0]['vehicle_type'] = 'truck'
    result = run(monkeypatch, tmp_path, script)

    tracks = by_track(result)
    a = tracks[0]
    assert a['vehicle_type'] == 'car'
    rep = result['vehicles'][a['representative']]
    assert rep['track_index'] == 0
    assert rep['smoke'] is not None, 'a smoking vehicle is represented by a smoking row'
    assert a['crop_path'] == rep['crop_path']
    assert (tmp_path / 'out' / a['crop_path']).is_file()
    assert tracks[1]['vehicle_type'] == 'truck'
    assert result['vehicles'][tracks[1]['representative']]['track_index'] == 1

    plate = a['plate']
    assert set(plate) == {'status', 'text', 'year', 'confidence', 'frames_read', 'box', 'image_path'}
    assert plate['confidence'] == pytest.approx(0.93)
    assert plate['box'] == [5, 40, 69, 60]


def test_plate_image_written_upscaled(monkeypatch, tmp_path, plates):
    result = run(monkeypatch, tmp_path, two_vehicles())

    plate = by_track(result)[0]['plate']
    assert plate['image_path'] == 'plates/p0.jpg'
    image = cv2.imread(str(tmp_path / 'out' / plate['image_path']))
    assert image is not None
    assert image.shape[0] >= 96, 'small plate crops are upscaled for legibility'
    # Aspect ratio kept (scripted crop is 64x20).
    assert image.shape[1] / image.shape[0] == pytest.approx(64 / 20, rel=0.05)
    assert [p.name for p in plate_files(tmp_path)] == ['p0.jpg']


@pytest.mark.parametrize('status', ['not_found', 'unreadable', 'uncertain'])
def test_reader_statuses_pass_through(monkeypatch, tmp_path, plates, status):
    plates.results = [plate_result(status, confidence=0.41)]
    result = run(monkeypatch, tmp_path, two_vehicles())

    plate = by_track(result)[0]['plate']
    assert plate['status'] == status
    if status == 'not_found':
        assert plate['image_path'] is None and plate['box'] is None
        assert plate['confidence'] is None
    if status == 'unreadable':
        assert plate['text'] == '' and plate['confidence'] is None
        assert plate['image_path'] == 'plates/p0.jpg', 'the officer can still read it'
    if status == 'uncertain':
        assert plate['confidence'] == pytest.approx(0.41)


# ---------------------------------------------------------------------------
# A plate cut off by the edge of the picture is never "read"
# ---------------------------------------------------------------------------

def still_with_vehicle(x, y, w, h):
    """One smoking vehicle in the 320 x 240 still image."""
    return [[detection(x, y=y, w=w, h=h, smoking=True)]]


@pytest.mark.parametrize('vehicle, plate_box', [
    ((200, 60, 120, 90), (40, 40, 120, 60)),      # right edge, exactly
    ((198, 60, 120, 90), (40, 40, 119, 60)),      # right edge, 3 px short after two truncations
    ((0, 60, 120, 90), (0, 40, 80, 60)),          # left
    ((100, 0, 120, 90), (20, 0, 90, 20)),         # top
    ((100, 150, 120, 90), (20, 70, 90, 90)),      # bottom
], ids=['right', 'right-nearly', 'left', 'top', 'bottom'])
def test_plate_touching_the_image_edge_is_uncertain(monkeypatch, tmp_path, plates, vehicle, plate_box):
    plates.results = [replace(plate_result(confidence=0.9999), box=plate_box)]
    result = run(monkeypatch, tmp_path, still_with_vehicle(*vehicle), kind='image')

    plate = by_track(result)[0]['plate']
    assert plate['status'] == 'uncertain'
    assert plate['text'] == SECRET_PLATE and plate['confidence'] == pytest.approx(0.9999), \
        'only the status changes; the officer still sees the reading'
    assert plate['image_path'] == 'plates/p0.jpg'


@pytest.mark.parametrize('vehicle, plate_box', [
    ((100, 60, 120, 90), (40, 40, 120, 60)),      # touches the vehicle crop, not the picture
    ((200, 60, 120, 90), (30, 40, 110, 60)),      # vehicle touches the picture, plate does not
], ids=['crop-edge-only', 'vehicle-edge-only'])
def test_whole_plate_away_from_the_image_edge_stays_read(monkeypatch, tmp_path, plates, vehicle, plate_box):
    plates.results = [replace(plate_result(), box=plate_box)]
    result = run(monkeypatch, tmp_path, still_with_vehicle(*vehicle), kind='image')
    assert by_track(result)[0]['plate']['status'] == 'read'


@pytest.mark.parametrize('status', ['uncertain', 'unreadable'])
def test_other_statuses_are_kept_at_the_image_edge(monkeypatch, tmp_path, plates, status):
    plates.results = [replace(plate_result(status), box=(40, 40, 120, 60))]
    result = run(monkeypatch, tmp_path, still_with_vehicle(200, 60, 120, 90), kind='image')
    assert by_track(result)[0]['plate']['status'] == status


def test_image_edge_is_found_on_a_downscaled_crop(monkeypatch, tmp_path, plates):
    """A banked crop of a huge vehicle is smaller than its box in the picture."""
    frame = np.full((2000, 4000, 3), 40, dtype=np.uint8)
    script = still_with_vehicle(1440, 500, 2560, 1000)          # banked at half size: 1280 x 500
    for box, expected in (((1000, 300, 1278, 360), 'uncertain'), ((900, 300, 1200, 360), 'read')):
        plates.results = [replace(plate_result(), box=box)]
        result = run(monkeypatch, tmp_path, script, kind='image', frames=[frame])
        assert by_track(result)[0]['plate']['status'] == expected


def test_edge_rule_follows_the_crop_the_plate_was_read_from():
    """Whole-plate areas stay aligned with the crops, best first."""
    bank = CropBank(per_track=2)
    bank.offer(5, np.full((10, 20, 3), 1, dtype=np.uint8), 1.0, whole_area=(0, 0, 11, 10))
    bank.offer(5, np.full((10, 20, 3), 2, dtype=np.uint8), 9.0, whole_area=(0, 0, 22, 10))
    bank.offer(5, np.full((10, 20, 3), 3, dtype=np.uint8), 5.0)
    assert [int(c[0, 0, 0]) for c in bank.crops(5)] == [2, 3]
    assert bank.whole_areas(5) == [(0.0, 0.0, 22.0, 10.0), None]
    assert bank.whole_areas(99) == []


def test_real_reader_does_not_call_a_cut_off_plate_read(monkeypatch, tmp_path):
    """The real ONNX path: the same car, whole and with the picture ending inside its plate."""
    pytest.importorskip('onnxruntime')
    if not runtime_mod.plate_runtime_status(MLConfig().validate()).available:
        pytest.skip('plate runtime unavailable on this machine')
    scene = cv2.imread(str(FIXTURES / 'scene_car.png'))
    height, width = scene.shape[:2]
    whole = PlateReader(MLConfig().validate()).read_vehicle([scene])
    x1, _y1, x2, _y2 = whole.box
    cut_at = x1 + int((x2 - x1) * 0.55)

    statuses = {}
    for name, picture in (('whole', scene), ('cut', scene[:, :cut_at])):
        script = still_with_vehicle(0, 0, picture.shape[1], height)
        result = run(monkeypatch, tmp_path, script, kind='image', frames=[picture.copy()],
                     config=MLConfig(plate_confidence_threshold=0.30), out=name)
        statuses[name] = by_track(result)[0]['plate']
    assert statuses['whole']['status'] == 'read' and statuses['whole']['text'] == 'LEA1234'
    assert statuses['cut']['text'], 'precondition: part of the plate is still read'
    assert statuses['cut']['status'] == 'uncertain'


# ---------------------------------------------------------------------------
# Plate reading never changes the smoke analysis
# ---------------------------------------------------------------------------

def smoke_view(result):
    return (result['vehicles'], result['total_smoke'], result['severity_counts'],
            result['overall_severity'], result['total_vehicles'])


def test_plate_disabled_marks_off(monkeypatch, tmp_path, plates):
    def must_not_be_called(cfg=None):
        raise AssertionError('runtime checked while plate reading is off')

    monkeypatch.setattr(runtime_mod, 'plate_runtime_status', must_not_be_called)
    result = run(monkeypatch, tmp_path, two_vehicles(), config=MLConfig(plate_enabled=False))

    assert result['plate_run']['status'] == 'off'
    assert result['plate_run']['reason']
    assert result['plate_run']['elapsed_s'] >= 0
    assert plates.instances == [], 'reader never constructed'
    assert len(result['identified_vehicles']) == 2
    assert {e['plate']['status'] for e in result['identified_vehicles']} == {'skipped'}
    assert plate_files(tmp_path) == []
    assert result['total_smoke'] == 8


def test_runtime_unavailable_keeps_smoke_results(monkeypatch, tmp_path, plates):
    off = run(monkeypatch, tmp_path, two_vehicles(b_smoking=(9,)),
              config=MLConfig(plate_enabled=False), out='off')

    monkeypatch.setattr(runtime_mod, 'plate_runtime_status',
                        lambda cfg=None: PlateRuntimeStatus(False, 'onnxruntime is not installed'))
    result = run(monkeypatch, tmp_path, two_vehicles(b_smoking=(9,)), out='unavailable')

    assert smoke_view(result) == smoke_view(off)
    assert result['plate_run']['status'] == 'unavailable'
    assert result['plate_run']['reason'] == 'onnxruntime is not installed'
    assert plates.instances == []
    assert {e['plate']['status'] for e in result['identified_vehicles']} == {'skipped'}
    assert plate_files(tmp_path, 'unavailable') == []


@pytest.mark.parametrize('where', ['runtime_check', 'model_load', 'read'])
def test_reader_exception_marks_failed_not_analysis(monkeypatch, tmp_path, plates, caplog, where):
    off = run(monkeypatch, tmp_path, two_vehicles(b_smoking=(9,)),
              config=MLConfig(plate_enabled=False), out='off')

    # Only the read phase has plate text in scope; its error must not leak it.
    boom = RuntimeError(f'exploded while reading {SECRET_PLATE}' if where == 'read'
                        else 'session exploded')
    if where == 'runtime_check':
        def broken(cfg=None):
            raise boom
        monkeypatch.setattr(runtime_mod, 'plate_runtime_status', broken)
    elif where == 'model_load':
        plates.raise_on_init = boom
    else:
        # First vehicle reads fine, the second blows up: nothing partial survives.
        plates.results = [plate_result(), boom]

    caplog.set_level(logging.DEBUG)
    result = run(monkeypatch, tmp_path, two_vehicles(b_smoking=(9,)), out='failed')

    assert result['plate_run']['status'] == 'failed'
    reason = result['plate_run']['reason']
    assert reason and len(reason) <= 200 and 'RuntimeError' in reason
    assert SECRET_PLATE not in reason
    assert SECRET_PLATE not in caplog.text
    # The analysis is otherwise complete and identical.
    assert smoke_view(result) == smoke_view(off)
    assert result['preview_path'] and (tmp_path / 'failed' / result['preview_path']).is_file()
    assert {e['plate']['status'] for e in result['identified_vehicles']} == {'skipped'}
    assert plate_files(tmp_path, 'failed') == []


def test_malformed_reader_result_marks_failed_and_cleans_up(monkeypatch, tmp_path, plates):
    """A result the pipeline cannot store fails the stage, not the analysis.

    The first vehicle's plate image is written before the second result turns
    out to be malformed; it must not outlive the "failed" verdict.
    """
    bad = plate_result()
    bad.status = 'definitely-not-a-status'
    plates.results = [plate_result(), bad]
    result = run(monkeypatch, tmp_path, two_vehicles(b_smoking=(9,)))

    assert result['plate_run']['status'] == 'failed'
    assert result['total_smoke'] == 9
    assert {e['plate']['status'] for e in result['identified_vehicles']} == {'skipped'}
    assert plate_files(tmp_path) == []


def test_plate_text_never_logged(monkeypatch, tmp_path, plates, caplog):
    caplog.set_level(logging.DEBUG)
    result = run(monkeypatch, tmp_path, two_vehicles(b_smoking=(9,)))

    assert by_track(result)[0]['plate']['text'] == SECRET_PLATE
    assert SECRET_PLATE not in caplog.text
    assert 'LEA-1234' not in caplog.text


# ---------------------------------------------------------------------------
# The crop bank
# ---------------------------------------------------------------------------

def test_crop_bank_bounded():
    bank = CropBank(per_track=4)
    rng = np.random.default_rng(7)
    qualities = rng.permutation(50).astype(float)
    for quality in qualities:
        crop = np.full((10, 12, 3), int(quality), dtype=np.uint8)
        bank.offer(3, crop, float(quality))

    kept = bank.crops(3)
    assert len(kept) == 4
    assert [int(c[0, 0, 0]) for c in kept] == [49, 48, 47, 46], 'the 4 best, best first'
    assert bank.crops(99) == []
    bank.drop(3)
    assert bank.crops(3) == []


def test_crop_bank_keeps_copies_and_ignores_empty_crops():
    bank = CropBank(per_track=2)
    frame = np.full((50, 50, 3), 10, dtype=np.uint8)
    view = frame[0:10, :]                      # contiguous view of the frame
    bank.offer(0, view, 1.0)
    frame[:] = 250                             # a decoder reusing its buffer
    bank.offer(0, np.zeros((0, 5, 3), dtype=np.uint8), 99.0)
    assert len(bank.crops(0)) == 1
    assert int(bank.crops(0)[0][0, 0, 0]) == 10


def test_crop_bank_caps_the_stored_crop_size():
    bank = CropBank(per_track=2)
    huge = np.random.default_rng(5).integers(0, 255, size=(2000, 3000, 3), dtype=np.uint8)
    small = np.full((300, 500, 3), 7, dtype=np.uint8)
    bank.offer(0, huge, 2.0)
    bank.offer(0, small, 1.0)

    stored_huge, stored_small = bank.crops(0)
    assert MAX_CROP_SIDE == 1280
    assert max(stored_huge.shape[:2]) <= 1280
    assert stored_huge.shape[:2] == (853, 1280), 'aspect ratio kept'
    assert stored_huge.dtype == np.uint8 and stored_huge.shape[2] == 3
    assert np.array_equal(stored_small, small), 'small crops are stored as offered'
    portrait = CropBank(per_track=1)
    portrait.offer(1, np.zeros((4000, 1000, 3), dtype=np.uint8), 1.0)
    assert portrait.crops(1)[0].shape[:2] == (1280, 320)


def test_crop_quality_prefers_large_sharp_crops():
    rng = np.random.default_rng(1)
    sharp = rng.integers(0, 255, size=(40, 60, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(sharp, (9, 9), 4)
    flat = np.full((40, 60, 3), 90, dtype=np.uint8)
    big = np.tile(sharp, (2, 2, 1))
    assert crop_quality(flat) == 0.0
    assert crop_quality(sharp) > crop_quality(blurred) > 0.0
    assert crop_quality(big) > crop_quality(sharp)
    assert crop_quality(np.zeros((0, 0, 3), dtype=np.uint8)) == 0.0


class InvertingAnalyzer(StubAnalyzer):
    """Its "enhanced" working frame differs from the raw frame."""

    def process(self, frame_bgr):
        vehicles, _ = super().process(frame_bgr)
        return vehicles, 255 - frame_bgr


def test_bank_gets_raw_crops_only_for_smoke_responses(monkeypatch, tmp_path, plates):
    rng = np.random.default_rng(3)
    frames = [rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8) for _ in range(12)]
    # A fires on frames 0..7 only; the bank must see none of frames 8..11.
    run(monkeypatch, tmp_path, two_vehicles(), frames=frames, analyzer=InvertingAnalyzer)

    assert len(plates.calls) == 1
    crops = plates.calls[0]
    assert len(crops) == 4, 'at most plate_crops_per_track crops per vehicle'

    def region(frame, index):
        x = 20 + index * 4
        return frame[120:210, x:x + 120]

    for crop in crops:
        sources = [i for i, f in enumerate(frames) if np.array_equal(crop, region(f, i))]
        assert sources, 'every crop is a raw (un-enhanced) region of its frame'
        assert all(i < 8 for i in sources), 'only detections with a smoke response'
        assert not any(np.array_equal(crop, region(255 - f, i)) for i, f in enumerate(frames))


class SpyBank(CropBank):
    instances = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        SpyBank.instances.append(self)
        self.offers = 0

    def offer(self, *args, **kwargs):
        self.offers += 1
        super().offer(*args, **kwargs)


@pytest.mark.parametrize('case', ['ready', 'off', 'unavailable', 'check_raises'])
def test_bank_only_exists_when_plates_can_run(monkeypatch, tmp_path, plates, case):
    """Availability is decided once before the scan; off/unavailable keep no crop."""
    SpyBank.instances = []
    monkeypatch.setattr(P, 'CropBank', SpyBank)
    offered = []
    real_offer = P._offer_plate_crop
    monkeypatch.setattr(P, '_offer_plate_crop',
                        lambda *a, **kw: (offered.append(a[1]), real_offer(*a, **kw)))
    checks = []

    def status(cfg=None):
        checks.append(cfg)
        if case == 'check_raises':
            raise RuntimeError('broken runtime check')
        if case == 'unavailable':
            return PlateRuntimeStatus(False, 'onnxruntime is not installed')
        return PlateRuntimeStatus(True, '')

    monkeypatch.setattr(runtime_mod, 'plate_runtime_status', status)
    config = MLConfig(plate_enabled=case != 'off')
    result = run(monkeypatch, tmp_path, two_vehicles(b_smoking=(9,)), config=config)

    expected = {'ready': 'ran', 'off': 'off', 'unavailable': 'unavailable', 'check_raises': 'failed'}
    assert result['plate_run']['status'] == expected[case]
    assert len(checks) == (0 if case == 'off' else 1), 'checked once, before the scan'
    if case == 'ready':
        assert len(SpyBank.instances) == 1 and SpyBank.instances[0].offers == 9
        assert len(offered) == 9, 'one offer per detection with a smoke response'
    else:
        assert SpyBank.instances == [] and offered == []
        assert plates.calls == []
    assert result['total_smoke'] == 9


# ---------------------------------------------------------------------------
# Cancellation and progress
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('when', ['before_stage', 'mid_stage'])
def test_cancel_honoured_in_plate_stage(monkeypatch, tmp_path, plates, when):
    from analysis.worker import AnalysisCancelled

    flag = {'set': False}
    seen = []

    def progress(percent, stage):
        if flag['set']:
            raise AnalysisCancelled('x')
        seen.append((percent, stage))
        if when == 'before_stage' and percent == 75:
            flag['set'] = True

    if when == 'mid_stage':
        plates.on_read = lambda count: flag.update(set=True)

    with pytest.raises(AnalysisCancelled):
        run(monkeypatch, tmp_path, two_vehicles(b_smoking=(9,)), progress_cb=progress)

    assert len(plates.calls) == (0 if when == 'before_stage' else 1)
    assert plate_files(tmp_path) == [], 'no plate images written'
    assert 90 not in [p for p, _ in seen]


def test_progress_checkpoints_unchanged(monkeypatch, tmp_path, plates):
    seen = []
    result = run(monkeypatch, tmp_path, two_vehicles(b_smoking=(9,)),
                 progress_cb=lambda pct, stage: seen.append((pct, stage)))

    assert result['plate_run']['status'] == 'ran' and len(plates.calls) == 2
    percents = [p for p, _ in seen]
    milestones = [p for p in percents if p in CHECKPOINTS]
    collapsed = [p for i, p in enumerate(milestones) if i == 0 or p != milestones[i - 1]]
    assert collapsed == list(CHECKPOINTS)
    assert percents == sorted(percents), 'progress never goes backwards'
    assert percents[-1] == 100
    plate_ticks = [p for p, stage in seen if stage == 'reading plates']
    assert plate_ticks, 'the plate stage reports progress'
    assert all(75 < p < 90 for p in plate_ticks)

    # Plates off: the exact sequence the pipeline reported before this stage existed.
    off = []
    run(monkeypatch, tmp_path, two_vehicles(b_smoking=(9,)), out='off',
        config=MLConfig(plate_enabled=False), progress_cb=lambda pct, stage: off.append((pct, stage)))
    assert [entry for entry in seen if entry[1] != 'reading plates'] == off


# ---------------------------------------------------------------------------
# PlateReader (unit)
# ---------------------------------------------------------------------------

class FakeDetector:
    """Boxes keyed by the crop's fill value."""

    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, image):
        return list(self.boxes.get(int(image[0, 0, 0]), []))


class FakeOCR:
    """Readings keyed by the plate crop's fill value."""

    def __init__(self, readings):
        self.readings = readings
        self.batches = []

    def read_many(self, crops):
        crops = list(crops)
        self.batches.append(crops)
        return [self.readings[int(c[0, 0, 0])] for c in crops]


def crop_of(value, h=60, w=120):
    return np.full((h, w, 3), value, dtype=np.uint8)


def make_reader(boxes, readings, threshold=0.70):
    cfg = MLConfig(plate_confidence_threshold=threshold).validate()
    return PlateReader(cfg, detector=FakeDetector(boxes), ocr=FakeOCR(readings))


WIDE = (10, 20, 110, 40, 0.9)     # 100 x 20: one-row
SQUARE = (10, 5, 70, 35, 0.8)     # 60 x 30 (0.5): two-row


def test_reader_status_rules():
    sure = (SECRET_PLATE, (0.99,) * 7)
    shaky = (SECRET_PLATE, (0.40,) * 7)

    # No plate box on any crop -> not_found (also: no crops at all).
    none = make_reader({}, {}).read_vehicle([crop_of(10), crop_of(20)])
    assert (none.status, none.text, none.plate_image, none.box, none.frames_read) == \
        ('not_found', '', None, None, 0)
    assert make_reader({}, {}).read_vehicle([]).status == 'not_found'

    # Boxes found but no usable text -> unreadable; the best plate image is kept.
    blank = make_reader({10: [WIDE], 20: [WIDE]}, {10: ('', ()), 20: ('A', (0.9,))})
    unreadable = blank.read_vehicle([crop_of(10), crop_of(20)])
    assert (unreadable.status, unreadable.text, unreadable.year) == ('unreadable', '', None)
    assert unreadable.plate_image is not None and unreadable.box is not None

    # Confident text -> read.
    read = make_reader({10: [WIDE]}, {10: sure}).read_vehicle([crop_of(10)])
    assert (read.status, read.text, read.frames_read) == ('read', SECRET_PLATE, 1)
    assert read.confidence >= 0.70

    # Text below the threshold -> uncertain.
    shaky_result = make_reader({10: [WIDE]}, {10: shaky}).read_vehicle([crop_of(10)])
    assert (shaky_result.status, shaky_result.text) == ('uncertain', SECRET_PLATE)
    assert shaky_result.confidence < 0.70

    # Exactly at the threshold counts as read.
    edge = make_reader({10: [WIDE]}, {10: (SECRET_PLATE, (0.5,) * 7)}, threshold=0.5)
    assert edge.read_vehicle([crop_of(10)]).status == 'read'


def test_reader_combines_frames_and_points_at_the_best_one():
    ocr = FakeOCR({20: (SECRET_PLATE, (0.80,) * 7), 30: (SECRET_PLATE, (0.97,) * 7)})
    detector = FakeDetector(
        {10: [], 20: [(5, 5, 85, 25, 0.7)], 30: [(8, 10, 98, 32, 0.9), (0, 0, 20, 10, 0.5)]})
    # Explicit threshold: combined confidence is 0.885 (mean of 0.80 and 0.97),
    # "read" at 0.70; the shipped default (0.99) is not what this test is about.
    reader = PlateReader(MLConfig(plate_confidence_threshold=0.70).validate(),
                         detector=detector, ocr=ocr)
    crops = [crop_of(10), crop_of(20), crop_of(30)]
    result = reader.read_vehicle(crops)

    assert result.status == 'read'
    assert result.frames_read == 2
    assert result.crop_index == 2
    assert result.box == (8, 10, 98, 32), 'the best-scoring box of the best reading'
    assert result.plate_image.shape[:2] == (22, 90)
    assert np.array_equal(result.plate_image, crops[2][10:32, 8:98])
    # One OCR batch for the whole vehicle.
    assert len(ocr.batches) == 1 and len(ocr.batches[0]) == 2


def test_plate_layout_from_box_aspect():
    assert plate_layout((0, 0, 100, 45)) == 'two_row'      # exactly 0.45
    assert plate_layout((0, 0, 100, 44)) == 'one_row'
    assert plate_layout((0, 0, 60, 50)) == 'two_row'
    assert plate_layout((0, 0, 200, 40)) == 'one_row'


def test_layout_hint_changes_the_year_split():
    """``LED138531`` is ambiguous by text alone; the plate's shape decides."""
    reading = ('LED138531', (0.99,) * 9)
    two_row = make_reader({10: [SQUARE]}, {10: reading}).read_vehicle([crop_of(10)])
    one_row = make_reader({10: [WIDE]}, {10: reading}).read_vehicle([crop_of(10)])

    assert (two_row.text, two_row.year) == ('LED8531', '13')
    assert (one_row.text, one_row.year) == ('LED1385', '31')


def test_real_reader_reads_a_fixture_vehicle():
    """The real ONNX path end to end on a committed CC0 scene."""
    pytest.importorskip('onnxruntime')
    cfg = MLConfig().validate()
    if not runtime_mod.plate_runtime_status(cfg).available:
        pytest.skip('plate runtime unavailable on this machine')

    scene = cv2.imread(str(FIXTURES / 'scene_car.png'))
    result = PlateReader(cfg).read_vehicle([scene])

    assert (result.status, result.text, result.year) == ('read', 'LEA1234', None)
    x1, y1, x2, y2 = result.box
    assert 0 <= x1 < x2 <= scene.shape[1] and 0 <= y1 < y2 <= scene.shape[0]
    assert result.plate_image.shape[:2] == (y2 - y1, x2 - x1)
    assert result.crop_index == 0

    # The near-square two-row bike plate: the layout hint splits the year out.
    # Loose on purpose: the box is a fraction of a pixel from a truncation edge
    # (decode_detections truncates to int), so the last character and the
    # confidence may differ across onnxruntime builds.
    bike = PlateReader(cfg).read_vehicle([cv2.imread(str(FIXTURES / 'scene_bike.png'))])
    assert bike.status in ('read', 'uncertain')
    assert bike.year == '16'
    assert bike.text.startswith('LEMA666')

    blank = PlateReader(cfg).read_vehicle([np.full((200, 300, 3), 128, dtype=np.uint8)])
    assert blank.status == 'not_found'


# ---------------------------------------------------------------------------
# Self-test plate reporting
# ---------------------------------------------------------------------------

def test_selftest_plate_line_and_checks(monkeypatch, tmp_path, plates):
    from mlcore import selftest

    def check_of(result):
        check = selftest.CheckResult(name='clip.mp4', kind='video', result=result)
        selftest._check_plates(check, result, tmp_path / 'out')
        return check

    ran = run(monkeypatch, tmp_path, two_vehicles())
    check = check_of(ran)
    assert check.ok, check.failures
    line = selftest._plates_line([check])
    assert line.startswith('plates  : ran in ')
    assert 'read 1' in line and 'skipped 1' in line

    off = run(monkeypatch, tmp_path, two_vehicles(), out='off', config=MLConfig(plate_enabled=False))
    assert check_of(off).ok
    assert selftest._plates_line([check_of(off)]) == 'plates  : skipped (switched off)'

    monkeypatch.setattr(runtime_mod, 'plate_runtime_status',
                        lambda cfg=None: PlateRuntimeStatus(False, 'onnxruntime is not installed'))
    unavailable = run(monkeypatch, tmp_path, two_vehicles(), out='unavailable')
    assert check_of(unavailable).ok, 'an unavailable runtime never fails the self-test'
    assert selftest._plates_line([check_of(unavailable)]) == \
        'plates  : skipped (runtime unavailable: onnxruntime is not installed)'

    # A crashed plate stage is a real defect: it fails the sample.
    crashed = dict(ran, plate_run={'status': 'failed', 'reason': 'plate reading failed (RuntimeError)',
                                   'elapsed_s': 0.0})
    assert not check_of(crashed).ok
    # So does a smoking vehicle the stage did not read.
    unread = dict(ran, identified_vehicles=[
        dict(entry, plate=dict(entry['plate'], status='skipped')) for entry in ran['identified_vehicles']])
    assert not check_of(unread).ok


# ---------------------------------------------------------------------------
# Self-test: a sample named *_plate* must actually yield a plate reading
# ---------------------------------------------------------------------------

def _plate_stub(status='read', text='TEST123', run_status='ran', smoky=True):
    """A minimal pipeline result: one tracked vehicle carrying the given plate."""
    plate = {'status': status, 'text': text, 'year': None, 'confidence': 0.8, 'frames_read': 1,
             'box': [1, 2, 3, 4], 'image_path': None}
    return {
        'vehicles': [{'track_index': 0, 'smoke': {'mask_path': None} if smoky else None}],
        'identified_vehicles': [{'track_index': 0, 'vehicle_type': 'car', 'plate': plate}],
        'plate_run': {'status': run_status, 'reason': 'stub' if run_status != 'ran' else '', 'elapsed_s': 0.1},
    }


def _plate_check(tmp_path, name, result):
    from mlcore import selftest
    check = selftest.CheckResult(name=name, kind='image', result=result)
    selftest._check_plates(check, result, tmp_path)
    return check


@pytest.mark.parametrize('status', ['read', 'uncertain'])
def test_selftest_plate_sample_accepts_read_or_uncertain(tmp_path, status):
    check = _plate_check(tmp_path, 'sample_car_smoking_plate.jpg', _plate_stub(status=status))
    assert check.ok, check.failures


@pytest.mark.parametrize('status,text', [('unreadable', ''), ('not_found', ''), ('uncertain', '')])
def test_selftest_plate_sample_fails_without_a_reading(tmp_path, status, text):
    check = _plate_check(tmp_path, 'sample_car_smoking_plate.jpg', _plate_stub(status=status, text=text))
    assert not check.ok
    assert any('plate' in message for message in check.failures)


@pytest.mark.parametrize('run_status', ['unavailable', 'off'])
def test_selftest_plate_sample_is_not_failed_when_runtime_is_absent(tmp_path, run_status):
    result = _plate_stub(status='skipped', text='', run_status=run_status)
    check = _plate_check(tmp_path, 'sample_car_smoking_plate.jpg', result)
    assert check.ok, check.failures
    assert check.warnings, 'the unmet expectation should still be reported'


def test_selftest_other_samples_need_no_plate(tmp_path):
    check = _plate_check(tmp_path, 'sample_bus_smoking.jpg', _plate_stub(status='not_found', text=''))
    assert check.ok, check.failures


def test_selftest_plate_sample_without_smoke_warns_in_fallback_mode(tmp_path):
    """Plates are read only on smoky vehicles; with the classical fallback (smoke not
    enforced) a skipped plate on the plate sample is a warning that names what was found."""
    from mlcore import selftest
    result = _plate_stub(status='skipped', text='', smoky=False)
    result['total_smoke'] = 0
    soft = selftest.CheckResult(name='sample_car_smoking_plate.jpg', kind='image', result=result)
    selftest._check_plates(soft, result, tmp_path, enforce_smoke=False)
    assert soft.ok, soft.failures
    assert any('car skipped' in w and 'no smoke confirmed' in w for w in soft.warnings), soft.warnings

    hard = selftest.CheckResult(name='sample_car_smoking_plate.jpg', kind='image', result=result)
    selftest._check_plates(hard, result, tmp_path, enforce_smoke=True)
    assert not hard.ok
    assert any('car skipped' in f for f in hard.failures), hard.failures

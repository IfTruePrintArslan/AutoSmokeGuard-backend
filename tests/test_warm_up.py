"""
The warm-up on a GPU: the networks of a video see a blank frame of every usual shape.

A GPU sets a network up for each new shape, once per process, and the first video would wait for
it.  The networks are scripted; the detectors around them and the reader's pictures are real.
What else the warm-up loads is tested next to each network.
"""
import sys
from functools import partial

import numpy as np
import pytest

from mlcore import detector as D
from mlcore import pipeline as P
from mlcore import smoke_map, smoke_motion
from mlcore.smoke_motion import MotionReader

from .test_second_vehicle_detector import NAMES, second  # noqa: F401  (fixture)
from .test_smoke_before_helper_boxes import scripted_clip
from .test_smoke_map import tiny_net
from .test_smoke_map_gate import NOT_FOUND, networks, no_environment_override  # noqa: F401  (fixtures)
from .test_smoke_motion import stream
from .test_smoke_motion_runs import ScriptedReader

SHAPES = [(1080, 1920), (1920, 1080), (1280, 720), (960, 1280)]
#: The patches of the reader's pictures for them.
PATCHES = [(18, 32), (32, 18), (32, 18), (21, 28)]
SQUARE = (640, 640)
ALL = {'first', 'second', 'map', 'reader'}


class Networks:
    """What each network is asked, in order: ``(network, shape of the frame, everything else that counts)``."""

    def __init__(self, broken=None):
        #: The network that fails on standing frames.
        self.broken, self.calls = broken, []

    def ask(self, name, shape, **options):
        self.calls.append((name, tuple(shape), tuple(sorted((key, repr(value)) for key, value in options.items()))))
        if name == self.broken and shape[0] > shape[1]:
            raise RuntimeError('out of memory')

    def shapes(self, name):
        return [shape for asked, shape, _options in self.calls if asked == name]

    def yolo(self, name):
        """A model that finds nothing.  How sure it has to be is no part of its set-up."""
        class Model:
            names = NAMES

            @staticmethod
            def predict(frame, conf, **options):
                self.ask(name, frame.shape[:2], **options)
                return []

        return Model()

    def map(self, _net, raw, _device, video=False):
        self.ask('map', raw.shape[:2], video=video)
        return np.full((raw.shape[0] // 40, raw.shape[1] // 40), 0.9, np.float32)

    def reader(self):
        class Reader(ScriptedReader):
            correct, warm_up = MotionReader.correct, MotionReader.warm_up

            def corrected(reader, grid, frame, motion):
                assert frame.dtype == motion.dtype == np.uint8 and grid.dtype == np.float32
                self.ask('reader', frame.shape[:2], motion=motion.shape, grid=grid.shape)
                return super().corrected(grid, frame, motion)

        return Reader()


@pytest.fixture
def warm(networks, monkeypatch, second):  # noqa: F811
    """Warm up with these networks *loaded* and return what is said of it; ``warm.asked``: what they were asked."""
    def make(loaded=ALL, device='mps', broken=None):
        make.asked = asked = Networks(broken)
        networks(None if 'map' in loaded else NOT_FOUND, device=device)
        make.emptied = emptied = []
        monkeypatch.setattr(P, 'empty_device_cache', lambda device: emptied.append((device.type, sys.exc_info()[0])))
        monkeypatch.setattr(P.SmokeSegmenter, 'warmup', lambda self: True, raising=False)
        monkeypatch.setattr(P.SmokeSegmenter, 'mode', 'unet', raising=False)
        monkeypatch.setattr(smoke_map, 'predict_map', asked.map)
        monkeypatch.setattr(smoke_map, 'start_map', lambda net, raw, device: asked.map(net, raw, device, video=True))
        monkeypatch.setattr(smoke_map, 'finish_map', lambda grid: grid)
        monkeypatch.setattr(smoke_motion, 'load_motion_reader', lambda *a: (
            (asked.reader(), '') if 'reader' in loaded else (None, 'motion reader not found')))
        make.config = second(model=asked.yolo('second'), smoke_motion=True)
        if 'second' not in loaded:
            second.weights.unlink()
        monkeypatch.setattr(D.VehicleDetector, '_ensure_model', lambda self: asked.yolo('first'))
        return P.warmup(make.config)

    return make


@pytest.fixture
def failed(caplog):
    """The errors in the log so far."""
    return lambda: [record.getMessage() for record in caplog.records if ' failed' in record.getMessage()]


def test_on_a_gpu_every_network_of_a_video_sees_the_usual_shapes(warm):
    warm()
    assert warm.asked.shapes('first') == warm.asked.shapes('second') == [SQUARE, *SHAPES]
    assert warm.asked.shapes('map') == SHAPES
    assert warm.asked.shapes('reader') == [(16 * rows, 16 * cols) for rows, cols in PATCHES]


@pytest.mark.parametrize('shape', SHAPES)
def test_the_first_video_of_such_a_shape_brings_them_nothing_new(warm, monkeypatch, tmp_path, shape):
    """Neither a shape nor an option: it asks them as the warm-up did."""
    warm()
    known = set(warm.asked.calls)
    warm.asked.calls.clear()
    clip = scripted_clip(monkeypatch, tmp_path, [([], [])] * 8)
    monkeypatch.setattr(D.VehicleDetector, '_ensure_model', lambda self: warm.asked.yolo('first'))
    monkeypatch.setattr(P, 'iter_frames', lambda *a, **k: stream([np.zeros((*shape, 3), np.uint8)] * 8))
    result = P.analyze_media(clip, tmp_path / 'out', warm.config)
    assert result['frames_processed'] == 8 and result['smoke_source']['motion_reader']['used']
    assert {name for name, *_ in warm.asked.calls} == ALL and set(warm.asked.calls) <= known


@pytest.mark.parametrize('missing', [{'second'}, {'reader'}, {'second', 'reader'}])
def test_only_what_is_loaded_takes_part(warm, failed, missing):
    warm(ALL - missing)
    assert not failed()
    for name in ALL:
        assert len(warm.asked.shapes(name)) == (0 if name in missing else 4 + (name in ('first', 'second'))), name


def test_a_processor_and_a_run_without_the_map_get_nothing_more(warm):
    """The first has no such set-up, and would take seconds."""
    said = warm(device='cpu')
    assert said['smoke_source']['motion_reader']['used'] and said['smoke_source']['second_vehicle_detector']
    assert warm.asked.shapes('first') == warm.asked.shapes('second') == [SQUARE]
    assert not warm.asked.shapes('map') and not warm.asked.shapes('reader')
    assert warm({'first', 'second'})['smoke_source']['status'] == 'dbnet_confirmed'
    assert [(name, shape) for name, shape, _options in warm.asked.calls] == [('first', SQUARE)]


def test_no_usual_video_has_a_map_of_another_size():
    """Standing 720p has one of its own, narrower than that of 1080p.  The map's own warm-up adds 480 x 854."""
    size = partial(tiny_net('plain', side=896).input_size, video=True)
    assert size(1280, 720) == (896, 496) != size(1920, 1080)
    assert {size(*shape) for shape in ((720, 1280), (854, 480), (480, 640))} <= {
        size(*shape) for shape in [*SHAPES, (480, 854)]}


@pytest.mark.parametrize('broken', sorted(ALL))
def test_an_error_there_is_logged_and_switches_nothing_off(warm, failed, broken):
    """After one the memory is given back, as in a run, and not while the error still holds on to the tensors.  The
    detectors deal with their own errors."""
    good = warm()
    everything = warm.asked.calls
    assert not failed() and not warm.emptied
    said = warm(broken=broken)
    assert {**said, 'elapsed_seconds': 0} == {**good, 'elapsed_seconds': 0}
    errors = failed()
    assert len(errors) == 2 and all(error.endswith(': out of memory') for error in errors), 'on both standing shapes'
    assert warm.emptied == ([('mps', None)] * 2 if broken in ('map', 'reader') else [])
    # Without its map the reader has nothing to correct on that frame.
    left_out = [call for call in everything if call[0] == 'reader' and broken == 'map' and call[1][0] > call[1][1]]
    assert sorted(warm.asked.calls + left_out) == sorted(everything)
    gate = P._smoke_gate(warm.config.validate(), 'video')
    assert gate.as_result() == good['smoke_source'] and gate.motion is not None and gate.second_detector is not None

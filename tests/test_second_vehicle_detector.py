"""The second vehicle detector (Objects365) of videos on the smoke map.

``yolo11s`` has no class for a tractor or a machine and misses some motorcycles, so their
smoke goes to the neighbour.  A second model finds them; its boxes are vehicles like the
first one's.  The networks are scripted; the detectors' code, the frame analyzer, the
tracker and the persistence rule are real.
"""
import hashlib

import pytest

from mlcore import detector as D
from mlcore import pipeline as P
from mlcore import smoke_cver, smoke_map
from mlcore.config import MLConfig

from .test_smoke_before_helper_boxes import CAR, ScriptedNetworks, ScriptedYolo, scripted_clip
from .test_smoke_map_gate import (  # noqa: F401  (fixtures)
    CAR_ROW,
    CAR_SMOKE,
    NOT_FOUND,
    TRUCK,
    TRUCK_ROW,
    TRUCK_SMOKE,
    config,
    networks,
    no_environment_override,
)

NAME = 'yolo26l_objects365.pt'
#: Numbers unlike any real model's, and capitals: the classes are looked up by name.
NAMES = {0: 'Person', 3: 'Car', 4: 'SUV', 6: 'Van', 9: 'Sports Car', 11: 'Race car', 12: 'Ambulance', 20: 'Truck',
         21: 'Pickup Truck', 22: 'Fire Truck', 30: 'Bus', 40: 'Motorcycle', 50: 'Machinery Vehicle', 51: 'Crane',
         52: 'Train', 53: 'Tricycle', 54: 'Rickshaw', 60: 'Carriage', 61: 'Bicycle'}
NUMBER = {name.lower(): number for number, name in NAMES.items()}
TYPES = {'car': 'car', 'suv': 'car', 'van': 'car', 'sports car': 'car', 'race car': 'car', 'ambulance': 'car',
         'truck': 'truck', 'pickup truck': 'truck', 'fire truck': 'truck', 'bus': 'bus', 'motorcycle': 'motorcycle',
         'machinery vehicle': 'vehicle', 'crane': 'vehicle', 'train': 'vehicle', 'tricycle': 'vehicle',
         'rickshaw': 'vehicle'}


def row(box, confidence, name):
    return (*box, confidence, NUMBER[name])


class Second:
    """The second model: the same rows in every frame; an exception from call *broken_from* on."""

    names = NAMES

    def __init__(self, *rows, broken_from=None):
        self.rows, self.broken_from, self.calls = rows, broken_from, []

    def predict(self, frame, conf, **kwargs):
        self.calls.append({'conf': conf, **kwargs})
        if self.broken_from is not None and len(self.calls) > self.broken_from:
            raise RuntimeError('out of memory')
        return ScriptedYolo([r for r in self.rows if r[5] in kwargs['classes']]).predict(frame, conf)


@pytest.fixture
def second(monkeypatch, tmp_path):
    """The weights' file with its pin, and the model it loads; returns the settings of a run with them."""
    weights = tmp_path / 'weights' / NAME
    weights.parent.mkdir()
    weights.write_bytes(b'scripted objects365')
    monkeypatch.setattr(D, 'SMOKE_MAP_SECOND_SHA256', hashlib.sha256(weights.read_bytes()).hexdigest())

    def make(*rows, broken_from=None, model=None, **overrides):
        make.model = model or Second(*rows, broken_from=broken_from)
        monkeypatch.setattr(D.SecondVehicleDetector, '_ensure_model', lambda self: make.model)
        # These tests run on the processor, where it is left out unless asked for.
        return config(**{'smoke_map_second_weights': str(weights), 'smoke_map_stride': '1', 'smoke_extras_on_cpu': True,
                         **overrides})

    make.weights = weights
    return make


def finder(second, *rows, **overrides):
    made = D.SecondVehicleDetector(second(*rows, **overrides).validate())
    assert made.load() == ''
    return made


def frame():
    import numpy as np

    return np.zeros((240, 320, 3), dtype=np.uint8)


def added(made, known=(), helpers=()):
    """``(vehicles, helper boxes)`` that it adds to these of the first detector on one frame."""
    return made.compare(made.look(frame()), known, helpers)


def box(x, y, w, h, vehicle_type='car'):
    return {'bbox': {'x': x, 'y': y, 'w': w, 'h': h}, 'vehicle_type': vehicle_type, 'confidence': 0.9}


# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #
def test_the_default_file_and_the_clamped_confidence(monkeypatch):
    from mlcore import config as C

    monkeypatch.setattr(C, 'SMOKE_MAP_SECOND_WEIGHTS', C.ML_ASSETS_DIR / NAME)   # tests run with it off
    cfg = MLConfig().validate()
    assert cfg.smoke_map_second_weights == str(C.ML_ASSETS_DIR / NAME) and cfg.smoke_map_second_conf == 0.25
    assert MLConfig(smoke_map_second_weights='').validate().smoke_map_second_weights == ''
    assert MLConfig(yolo_weights='a.pt').validate().smoke_map_second_weights == str(C.ML_ASSETS_DIR / NAME)
    assert MLConfig(smoke_map_second_conf=0).validate().smoke_map_second_conf == 0.01
    assert MLConfig(smoke_map_second_conf=3).validate().smoke_map_second_conf == 0.99


# --------------------------------------------------------------------------- #
# types, classes, order, duplicates, threshold
# --------------------------------------------------------------------------- #
def test_types_go_by_the_class_names_of_the_model(second):
    rows = [row((8 * i, 0, 8 * i + 6, 6), 0.9 - i / 100, name) for i, name in enumerate(TYPES)]
    rows += [row((0, 100, 50, 150), 0.99, name) for name in ('person', 'carriage', 'bicycle')]
    made = finder(second, *rows)
    got, _below = added(made)
    assert [d['vehicle_type'] for d in got] == list(TYPES.values())
    (call,) = second.model.calls
    assert sorted(call['classes']) == sorted(NUMBER[name] for name in TYPES) and call['imgsz'] == 640


def test_known_vehicles_are_not_taken_again(second):
    known = [box(0, 0, 100, 100)]
    made = finder(
        second,
        row((0, 0, 100, 100), 0.9, 'car'),          # the same place
        row((60, 0, 160, 100), 0.8, 'truck'),       # IoU 0.25, 40 % inside: another vehicle
        row((10, 10, 40, 40), 0.7, 'car'),          # wholly inside the known box
    )
    assert [d['vehicle_type'] for d in added(made, known)[0]] == ['truck']


@pytest.mark.parametrize('other, taken', [
    ((0, 0, 100, 50), False),       # IoU 0.50
    ((0, 0, 100, 49), False),       # IoU 0.49, but wholly inside
    ((51, 0, 151, 100), True),      # IoU 0.32, 49 % inside
    ((10, 0, 110, 100), False),     # IoU 0.82
    ((11, 50, 111, 150), True),     # just apart from both rules
])
def test_the_limits_are_those_of_the_same_vehicle(second, other, taken):
    made = finder(second, row(other, 0.9, 'car'))
    assert bool(added(made, [box(0, 0, 100, 100)])[0]) is taken


def test_ninety_percent_inside_is_the_same_vehicle_and_less_is_not(second):
    known = [box(0, 0, 100, 100)]
    assert added(finder(second, row((91, 0, 101, 100), 0.9, 'car')), known) == ([], [])
    assert len(added(finder(second, row((92, 0, 112, 100), 0.9, 'car')), known)[0]) == 1


def test_of_two_of_its_own_boxes_on_one_vehicle_the_surer_stays(second):
    made = finder(second, row((200, 100, 300, 200), 0.4, 'car'), row((202, 100, 302, 200), 0.8, 'machinery vehicle'),
                  row((20, 20, 80, 80), 0.6, 'bus'))
    assert [(d['vehicle_type'], d['confidence']) for d in added(made)[0]] == [('vehicle', 0.8), ('bus', 0.6)]


@pytest.mark.parametrize('threshold, listed, below', [
    (0.15, [0.66, 0.3], []),            # up to the default threshold: from its own limit on
    (0.35, [0.66, 0.3], []),
    (0.5, [0.66], [0.3]),               # above it: listed from the user's threshold on
    (0.75, [], [0.66, 0.3]),
])
def test_above_the_default_threshold_the_rest_are_helper_boxes(second, threshold, listed, below):
    made = finder(second, row((0, 0, 50, 50), 0.66, 'car'), row((100, 0, 150, 50), 0.3, 'car'),
                  row((200, 0, 250, 50), 0.2, 'car'), conf_threshold=threshold)
    got = added(made)
    assert second.model.calls[0]['conf'] == pytest.approx(0.25)
    assert [[d['confidence'] for d in part] for part in got] == [listed, below]


def test_its_helper_boxes_leave_out_the_vehicles_of_the_first_one(second):
    made = finder(second, row((0, 0, 100, 100), 0.6, 'car'), row((200, 0, 300, 100), 0.6, 'bus'),
                  row((0, 140, 100, 240), 0.6, 'truck'), conf_threshold=0.75)
    listed, below = added(made, [box(0, 0, 100, 100)], [box(200, 0, 100, 100)])
    assert listed == [] and [d['vehicle_type'] for d in below] == ['truck']


def test_one_look_can_be_compared_again_and_gives_new_records_each_time(second):
    """The records of a frame are changed further on; the next frame must not see that."""
    made = finder(second, row((0, 0, 100, 100), 0.9, 'car'), row((200, 0, 300, 100), 0.8, 'bus'),
                  row((0, 140, 100, 240), 0.6, 'truck'), conf_threshold=0.75)
    seen = made.look(frame())
    (_car, bus), (truck,) = made.compare(seen, [])
    for record in (bus, truck):
        record['bbox']['x'] = 7
        record['vehicle_type'] = 'changed'
    (bus,), (truck,) = made.compare(seen, [box(0, 0, 100, 100)])
    assert (bus['vehicle_type'], bus['bbox']) == ('bus', {'x': 200, 'y': 0, 'w': 100, 'h': 100})
    assert (truck['vehicle_type'], truck['bbox']) == ('truck', {'x': 0, 'y': 140, 'w': 100, 'h': 100})
    assert (made.asked, made.failed, len(second.model.calls)) == (1, 0, 1), 'the looks are counted'


# --------------------------------------------------------------------------- #
# whole runs
# --------------------------------------------------------------------------- #
TRACTOR = row(TRUCK_ROW[:4], 0.6, 'machinery vehicle')    # where only the first one's weak box is


def run(monkeypatch, tmp_path, cfg, rows=(CAR_ROW,), blobs=(CAR_SMOKE, TRUCK_SMOKE), frames=8, name='out'):
    clip = scripted_clip(monkeypatch, tmp_path, [(list(rows), list(blobs))] * frames)
    return P.analyze_media(clip, tmp_path / name, cfg)


def of_type(result, vehicle_type):
    return [v for v in result['vehicles'] if v['vehicle_type'] == vehicle_type]


def test_its_vehicles_follow_the_first_ones_and_are_vehicles_like_them(networks, monkeypatch, tmp_path, second):
    networks()
    result = run(monkeypatch, tmp_path, second(TRACTOR, row(CAR_ROW[:4], 0.9, 'suv')))
    assert [(v['frame_number'], v['vehicle_type']) for v in result['vehicles']] == [
        (n, t) for n in range(8) for t in ('car', 'vehicle')]
    assert all(v['smoke'] for v in result['vehicles']) and result['smoke_persistence']['confirmed_vehicles'] == 2
    assert {e['vehicle_type'] for e in result['identified_vehicles']} == {'car', 'vehicle'}
    assert len(result['identified_vehicles']) == 2
    source = result['smoke_source']
    assert source['second_vehicle_detector'] == NAME and source['second_vehicle_detector_reason'] == ''
    assert result['vehicle_detector'] == {'model': 'yolo11n', 'reason': ''}
    assert len(second.model.calls) == 4


def test_a_weak_box_of_the_first_one_that_it_doubles_is_no_helper_box(networks, monkeypatch, tmp_path, second):
    networks()
    result = run(monkeypatch, tmp_path, second(TRACTOR), rows=(CAR_ROW, TRUCK_ROW))
    assert len(of_type(result, 'vehicle')) == 8 and of_type(result, 'truck') == []
    assert len(result['identified_vehicles']) == 2


def test_a_doubled_weak_box_cannot_own_smoke_beside_the_vehicle(networks, monkeypatch, tmp_path, second):
    """The weak box is the wider of the two: kept, it would be a second vehicle with the smoke the other does not reach."""
    networks()
    wide = (120, 100, 290, 180, 0.3, TRUCK_ROW[5])
    result = run(monkeypatch, tmp_path, second(row((230, 100, 290, 180), 0.6, 'truck')), rows=(wide,),
                 blobs=((128, 144, 160, 176),))
    assert [v['bounding_box']['x'] for v in result['vehicles'] if v['smoke'] and v['track_index'] is not None] == []
    assert result['smoke_persistence']['helper_boxes']['boxes_considered'] == 0


def test_it_gets_the_frame_of_the_first_one(networks, monkeypatch, tmp_path, second):
    networks()
    seen = {}

    class Looks(Second):
        def predict(self, image, conf, **kwargs):
            seen.setdefault('second', []).append(image.copy())
            return super().predict(image, conf, **kwargs)

    first = ScriptedNetworks.predict
    monkeypatch.setattr(ScriptedNetworks, 'predict', lambda self, image, conf, **kw: (
        seen.setdefault('first', []).append(image.copy()), first(self, image, conf, **kw))[1])
    run(monkeypatch, tmp_path, second(model=Looks(), enhance=True), frames=3)
    assert (len(seen['first']), len(seen['second'])) == (3, 2)
    assert all((a == b).all() for a, b in zip(seen['first'][::2], seen['second']))


def test_off_the_result_says_nothing_of_it(networks, monkeypatch, tmp_path, second):
    networks()
    result = run(monkeypatch, tmp_path, second(TRACTOR, smoke_map_second_weights=''))
    assert second.model.calls == [] and 'second_vehicle_detector' not in result['smoke_source']


def _forbid(monkeypatch):
    def must_not_load(self):
        raise AssertionError('the second detector has nothing to do here')

    monkeypatch.setattr(D.SecondVehicleDetector, 'load', must_not_load)


def test_a_photo_never_loads_it(networks, monkeypatch, second):
    networks()
    cfg = second().validate()
    _forbid(monkeypatch)
    gate = P._smoke_gate(cfg, 'image')
    assert gate.status == 'smoke_map' and gate.second_detector is None
    assert 'second_vehicle_detector' not in gate.as_result()


@pytest.mark.parametrize('overrides, problem', [
    ({'smoke_source': 'cver'}, None), ({'smoke_source': 'unet'}, None), ({}, NOT_FOUND)],
    ids=['dbnet', 'unet', 'no map'])
def test_no_other_smoke_source_loads_it(networks, monkeypatch, second, overrides, problem):
    networks(smoke_map_problem=problem)
    cfg = second(**overrides).validate()
    _forbid(monkeypatch)
    gate = P._smoke_gate(cfg, 'video')
    assert gate.status != 'smoke_map' and gate.second_detector is None


def test_a_video_of_one_sampled_frame_never_loads_it(networks, monkeypatch, tmp_path, second):
    networks()
    cfg = second(TRACTOR)
    _forbid(monkeypatch)
    result = run(monkeypatch, tmp_path, cfg, frames=1)
    assert result['smoke_source']['status'] == 'smoke_map' and second.model.calls == []
    assert 'second_vehicle_detector' not in result['smoke_source']


@pytest.mark.parametrize('unowned', [MLConfig.smoke_map_unowned_min_strength, 0.0], ids=['as set', 'same thresholds'])
def test_a_video_that_turns_out_to_have_one_frame_is_done_again_without_it(networks, monkeypatch, tmp_path, second,
                                                                           unowned):
    networks()
    monkeypatch.setattr(P, '_planned_frames', lambda *a: None)
    alike = {} if unowned else {
        'smoke_map_photo_region_threshold': MLConfig.smoke_map_region_threshold,
        'smoke_map_photo_min_blocks': MLConfig.smoke_map_min_blocks,
        'smoke_map_photo_score': MLConfig.smoke_map_score,
        'smoke_map_photo_confirm_threshold': MLConfig.smoke_map_confirm_threshold,
        'smoke_map_photo_unowned_threshold': 0.0}
    cfg = second(TRACTOR, smoke_map_unowned_min_strength=unowned, **alike)
    assert unowned or cfg.validate().smoke_map_regions(True) == cfg.validate().smoke_map_regions(False)
    result = run(monkeypatch, tmp_path, cfg, frames=1)
    assert 'second_vehicle_detector' not in result['smoke_source']
    assert of_type(result, 'vehicle') == []


# --------------------------------------------------------------------------- #
# only where the map has a region, and behind its own vehicles
# --------------------------------------------------------------------------- #
class Watches(Second):
    """Notes the scripted frame of every question."""

    def __init__(self, *rows):
        super().__init__(*rows)
        self.frames = []

    def predict(self, image, conf, **kwargs):
        self.frames.append(ScriptedNetworks.index(image))
        return super().predict(image, conf, **kwargs)


ONE_PATCH = (224, 176, 240, 192)        # below the two touching patches a region takes


def clip_of(monkeypatch, tmp_path, cfg, blobs, rows=(CAR_ROW,)):
    clip = scripted_clip(monkeypatch, tmp_path, [(list(rows), list(found)) for found in blobs])
    return P.analyze_media(clip, tmp_path / 'out', cfg)


def frames_with(result, vehicle_type, smoking=False):
    return [v['frame_number'] for v in of_type(result, vehicle_type) if v['smoke'] or not smoking]


def test_it_is_asked_from_the_first_region_on_as_long_as_it_sees_its_vehicle(networks, monkeypatch, tmp_path,
                                                                             second):
    networks()
    model = Watches(TRACTOR)
    blobs = [[], [TRUCK_SMOKE], [ONE_PATCH], [TRUCK_SMOKE], [], [], [], []]
    result = clip_of(monkeypatch, tmp_path, second(model=model), blobs)
    assert model.frames == [1, 3, 5, 7] and frames_with(result, 'vehicle') == list(range(1, 8))
    assert frames_with(result, 'car') == list(range(8))


@pytest.mark.parametrize('regions, looks', [
    ([0, 1, 2, 3, 4, 5], [0, 2, 4]),
    ([1, 2, 3, 4, 5], [1, 3, 5]),
    ([0, 2, 3, 5], [0, 2, 5]),              # a frame without a region between two: both are looked at
    ([0, 1, 3, 4, 5], [0, 3, 5]),           # and it starts anew after one
])
def test_it_never_looks_at_two_sampled_frames_in_a_row(networks, monkeypatch, tmp_path, second, regions, looks):
    networks()
    model = Watches()
    clip_of(monkeypatch, tmp_path, second(model=model), [[TRUCK_SMOKE] if n in regions else [] for n in range(6)])
    assert model.frames == looks


@pytest.mark.parametrize('first_has_it', [(0, 2), (1, 3)], ids=['on the frames it looks at', 'on the others'])
def test_boxes_that_serve_again_are_compared_with_the_vehicles_of_that_frame(networks, monkeypatch, tmp_path, second,
                                                                             first_has_it):
    networks()
    model, truck = Watches(TRACTOR), (*TRUCK_ROW[:4], 0.9, TRUCK)
    clip = scripted_clip(monkeypatch, tmp_path, [
        ([CAR_ROW, truck] if n in first_has_it else [CAR_ROW], [TRUCK_SMOKE]) for n in range(4)])
    result = P.analyze_media(clip, tmp_path / 'out', second(model=model))
    assert model.frames == [0, 2]
    assert [v['frame_number'] for v in result['vehicles'] if v['bounding_box']['x'] == TRUCK_ROW[0]] == [0, 1, 2, 3]
    assert [v['frame_number'] for v in result['vehicles'] if v['confidence'] == TRACTOR[4]] == [
        n for n in range(4) if n not in first_has_it]


def test_a_box_that_serves_again_counts_as_its_own_vehicle(networks, monkeypatch, tmp_path, second):
    """Added on frame 1, it is followed until 3: there it is needed, though the first detector had it on 2."""
    networks()
    model, truck = Watches(TRACTOR), (*TRUCK_ROW[:4], 0.9, TRUCK)
    clip = scripted_clip(monkeypatch, tmp_path, [
        ([CAR_ROW, truck] if n == 2 else [CAR_ROW], [] if n else [TRUCK_SMOKE]) for n in range(6)])
    result = P.analyze_media(clip, tmp_path / 'out', second(model=model))
    assert model.frames == [0, 2, 4]
    assert [v['frame_number'] for v in result['vehicles'] if v['confidence'] == TRACTOR[4]] == [0, 1, 3, 4, 5]


class Passes(Watches):
    """Its vehicle is in the picture on *there* only."""

    def __init__(self, *there):
        super().__init__(TRACTOR)
        self.there = there

    def predict(self, image, conf, **kwargs):
        found = super().predict(image, conf, **kwargs)
        return found if self.frames[-1] in self.there else ScriptedYolo([]).predict(image, conf)


@pytest.mark.parametrize('there, looks, listed', [
    ((1,), [1, 3], [1, 2]),                     # its box serves on 2 as well; 3 and 4 are without it
    ((1, 3), [1, 3, 5], [1, 2, 3, 4]),          # seen again on 3: followed on
    ((1, 2, 3, 4), [1, 3, 5], [1, 2, 3, 4]),
    ((), [1], []),                              # nothing of its own: nothing to follow
])
def test_it_follows_its_vehicle_until_a_look_is_without_it(networks, monkeypatch, tmp_path, second, there, looks,
                                                           listed):
    networks()
    model = Passes(*there)
    result = clip_of(monkeypatch, tmp_path, second(model=model), [[], [TRUCK_SMOKE]] + [[]] * 7)
    assert model.frames == looks
    assert frames_with(result, 'vehicle') == listed


@pytest.mark.parametrize('smoke, looks, listed, tracks', [
    (range(14), range(0, 14, 2), [*range(6), *range(8, 14)], 2),        # its smoke asks for it again
    ([0], [0, 2, 4, 6], range(6), 1),                                   # nothing does
], ids=['smoke on every frame', 'on the first one alone'])
def test_a_look_that_misses_its_vehicle_is_two_frames_without_it(networks, monkeypatch, tmp_path, second, smoke, looks,
                                                                 listed, tracks):
    """On 6: one frame more than the tracker bridges.  So it has two tracks then, which are listed as one vehicle."""
    networks()
    model = Passes(*(n for n in range(14) if n != 6))
    result = clip_of(monkeypatch, tmp_path, second(model=model),
                     [[TRUCK_SMOKE] if n in smoke else [] for n in range(14)])
    assert model.frames == list(looks) and frames_with(result, 'vehicle') == list(listed)
    assert result['smoke_persistence']['tracked_vehicles'] == 1 + tracks
    assert [e['vehicle_type'] for e in result['identified_vehicles']] == ['car', 'vehicle']
    assert result['total_smoke'] == (12 if tracks == 2 else 0)


# --------------------------------------------------------------------------- #
# its boxes a second time, when the vehicles have moved on
# --------------------------------------------------------------------------- #
class Sees(Watches):
    """Has the rows of *rows_of(frame)* on each frame."""

    def __init__(self, rows_of):
        super().__init__()
        self.rows_of = rows_of

    def predict(self, image, conf, **kwargs):
        self.rows = self.rows_of(ScriptedNetworks.index(image))
        return super().predict(image, conf, **kwargs)


def driving(n, step=24):
    """Where a car of 60 px is that moves by so many per sampled frame: by 40 % of its width."""
    return 10 + step * n, 60, 70 + step * n, 120


def smoke_of(box):
    return box[0], 112, box[0] + 32, 144


@pytest.mark.parametrize('step, threshold', [
    (21, 0.35), (24, 0.35), (32, 0.35),     # its boxes on two frames in a row overlap by 0.48, 0.43 and 0.30
    (24, 0.85)])                            # the second one's are helper boxes
def test_a_moving_car_that_both_know_is_listed_once(networks, monkeypatch, tmp_path, second, step, threshold):
    """Its box of the frame before took its track, the real one began another, and no track was long enough."""
    networks()
    model = Sees(lambda n: [row(driving(n, step), 0.8, 'car')])
    clip = scripted_clip(monkeypatch, tmp_path, [
        ([(*driving(n, step), 0.9, CAR)], [smoke_of(driving(n, step))]) for n in range(8)])
    result = P.analyze_media(clip, tmp_path / 'out', second(model=model, conf_threshold=threshold))
    assert model.frames == [0, 2, 4, 6]
    assert [(v['frame_number'], v['confidence'], v['track_index']) for v in result['vehicles']] == [
        (n, 0.9, 0) for n in range(8)]
    assert all(v['smoke'] for v in result['vehicles']) and result['smoke_persistence']['confirmed_vehicles'] == 1
    assert result['total_smoke'] == 8 and len(result['identified_vehicles']) == 1
    assert result['smoke_persistence']['helper_boxes']['boxes_considered'] == 0


def test_its_own_vehicle_close_to_another_stays_when_its_box_serves_again(networks, monkeypatch, tmp_path, second):
    """The two boxes overlap by 0.4 on the frame it looks at: there they are two vehicles, and on the next one too."""
    networks()
    beside = (CAR_ROW[0] + 38, CAR_ROW[1], CAR_ROW[2] + 38, CAR_ROW[3])
    model = Watches(row(beside, 0.6, 'machinery vehicle'))
    result = clip_of(monkeypatch, tmp_path, second(model=model), [[CAR_SMOKE]] * 6)
    assert model.frames == [0, 2, 4]
    assert frames_with(result, 'car') == frames_with(result, 'vehicle') == list(range(6))
    assert {v['track_index'] for v in of_type(result, 'vehicle')} == {1}


def test_two_of_its_own_close_together_stay_where_the_first_one_finds_the_other(networks, monkeypatch, tmp_path,
                                                                                second):
    """Standing, with an overlap of 0.4.  On the frames after a look the first detector finds the car, and the
    smoking truck beside it was left out there: on every other frame alone it is no alarm."""
    networks()
    beside = (CAR_ROW[0] + 38, CAR_ROW[1], CAR_ROW[2] + 38, CAR_ROW[3])
    model = Watches(row(CAR_ROW[:4], 0.8, 'truck'), row(beside, 0.6, 'car'))
    clip = scripted_clip(monkeypatch, tmp_path, [
        ([(*beside, 0.9, CAR)] if n % 2 else [], [(16, 96, 48, 128)]) for n in range(8)])
    result = P.analyze_media(clip, tmp_path / 'out', second(model=model))
    assert model.frames == [0, 2, 4, 6]
    assert frames_with(result, 'truck', smoking=True) == frames_with(result, 'car') == list(range(8))
    assert frames_with(result, 'car', smoking=True) == [] and len(result['identified_vehicles']) == 2
    assert result['total_smoke'] == 8 and result['smoke_persistence']['confirmed_vehicles'] == 1


def test_a_moving_car_that_is_a_weak_box_of_the_first_one_where_it_looks_is_one_vehicle(networks, monkeypatch, tmp_path,
                                                                                        second):
    """Its own weak box is no neighbour.  Taken for one, its box would serve again where the car has left it, and the
    car fall into seven tracks without an alarm."""
    networks()
    model = Sees(lambda n: [row(driving(n, 21), 0.8, 'car')])
    clip = scripted_clip(monkeypatch, tmp_path, [
        ([(*driving(n, 21), 0.9 if n % 2 else 0.3, CAR)], [smoke_of(driving(n, 21))]) for n in range(8)])
    result = P.analyze_media(clip, tmp_path / 'out', second(model=model))
    assert model.frames == [0, 2, 4, 6]
    assert [(v['frame_number'], v['confidence'], v['track_index']) for v in result['vehicles'] if v['smoke']] == [
        (n, 0.9 if n % 2 else 0.8, 0) for n in range(8)]
    assert result['total_vehicles'] == 8 and result['smoke_persistence']['confirmed_vehicles'] == 1


def test_a_moving_vehicle_that_the_first_one_finds_a_frame_later_is_listed_once(networks, monkeypatch, tmp_path,
                                                                                second):
    """Its box that is left out there is no reason to follow it: on 3 nothing asks for the second detector."""
    networks()
    model = Sees(lambda n: [row(driving(n), 0.8, 'suv')])
    clip = scripted_clip(monkeypatch, tmp_path, [
        ([(*driving(n), 0.9, CAR)] if n in (1, 2, 4) else [], [] if n else [smoke_of(driving(n))]) for n in range(5)])
    result = P.analyze_media(clip, tmp_path / 'out', second(model=model))
    assert model.frames == [0, 2]
    assert [(v['frame_number'], v['confidence']) for v in result['vehicles']] == [
        (0, 0.8), (1, 0.9), (2, 0.9), (4, 0.9)]


# --------------------------------------------------------------------------- #
# after four looks for nothing
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('stride', ['1', '2'])
def test_after_four_looks_for_nothing_it_looks_at_every_fourth_frame(networks, monkeypatch, tmp_path, second, stride):
    networks()
    model = Watches()
    clip_of(monkeypatch, tmp_path, second(model=model, smoke_map_stride=stride), [[TRUCK_SMOKE]] * 24)
    assert model.frames == [0, 2, 4, 6, 10, 14, 18, 22]


@pytest.mark.parametrize('every, looks', [(3, [0, 3, 6, 9, 15, 21, 27]), (4, range(0, 30, 4)), (7, range(0, 30, 7))])
def test_the_pause_is_counted_from_its_last_look(networks, monkeypatch, tmp_path, second, every, looks):
    """Regions that are rare are looked at as before."""
    networks()
    model = Watches()
    clip_of(monkeypatch, tmp_path, second(model=model), [[] if n % every else [TRUCK_SMOKE] for n in range(30)])
    assert model.frames == list(looks)


@pytest.mark.parametrize('threshold', [0.35, 0.75], ids=['a vehicle', 'a helper box'])
def test_a_vehicle_it_adds_ends_the_pause_and_the_count(networks, monkeypatch, tmp_path, second, threshold):
    networks()
    model = Passes(*range(10, 14))
    result = clip_of(monkeypatch, tmp_path, second(model=model, conf_threshold=threshold), [[TRUCK_SMOKE]] * 30)
    assert model.frames == [0, 2, 4, 6, 10, 12, 14, 16, 18, 20, 24, 28]
    assert frames_with(result, 'vehicle') == list(range(10, 14))


@pytest.mark.parametrize('missed, looks, listed', [
    ((7,), [0, 2, 4, 6, 10], []),                       # the first frame of a pause
    ((5,), [0, 2, 4, 6, 10], [5]),                      # one before it
    ((5, 7), [0, 2, 4, 6, 8, 12], [5, 7])])             # 7 is a frame on which it follows its own of 5
def test_a_pause_never_cuts_the_frames_on_which_it_follows(networks, monkeypatch, tmp_path, second, missed, looks,
                                                           listed):
    """The first detector has the vehicle as well, but on the frames it *missed*.

    There the boxes of the last look add it, though not in a pause.
    """
    networks()
    model, truck = Watches(TRACTOR), (*TRUCK_ROW[:4], 0.9, TRUCK)
    clip = scripted_clip(monkeypatch, tmp_path, [
        ([CAR_ROW] if n in missed else [CAR_ROW, truck], [TRUCK_SMOKE]) for n in range(13)])
    result = P.analyze_media(clip, tmp_path / 'out', second(model=model))
    assert model.frames == looks
    assert [v['frame_number'] for v in result['vehicles'] if v['confidence'] == TRACTOR[4]] == listed


@pytest.mark.parametrize('bad', [0, 6, 7, 10])
def test_a_second_try_neither_looks_nor_counts_again(networks, monkeypatch, tmp_path, second, bad):
    """On the frame of a look, of the fourth one, of a pause and of the look after it."""
    from mlcore.smoke_map_source import MapSource

    networks()
    model, planes, calls = Watches(), MapSource.plume_regions, []

    def fails_once(self, boxes):
        calls.append(1)
        if len(calls) == bad + 1:
            raise RuntimeError('out of memory')
        return planes(self, boxes)

    monkeypatch.setattr(MapSource, 'plume_regions', fails_once)
    clip_of(monkeypatch, tmp_path, second(model=model), [[TRUCK_SMOKE]] * 14)
    assert len(calls) == 15 and model.frames == [0, 2, 4, 6, 10]


def test_a_box_the_first_one_has_already_is_not_followed(networks, monkeypatch, tmp_path, second):
    networks()
    model = Watches(row(CAR_ROW[:4], 0.9, 'suv'))
    clip_of(monkeypatch, tmp_path, second(model=model), [[], [CAR_SMOKE], [], [], []])
    assert model.frames == [1]


def test_single_regions_far_apart_do_not_make_a_lone_tractor_smoke(networks, monkeypatch, tmp_path, second):
    """Asked only where there is smoke, its rows would all have some and follow one another."""
    networks()
    blobs = ([[TRUCK_SMOKE]] + [[]] * 9) * 4
    result = clip_of(monkeypatch, tmp_path, second(TRACTOR), blobs, rows=())
    assert frames_with(result, 'vehicle') == list(range(40))
    assert result['total_smoke'] == 0 and result['smoke_persistence']['confirmed_vehicles'] == 0


def test_a_tractor_smoking_in_bursts_is_one_vehicle(networks, monkeypatch, tmp_path, second):
    networks()
    blobs = ([[TRUCK_SMOKE]] * 4 + [[]] * 8) * 5
    result = clip_of(monkeypatch, tmp_path, second(TRACTOR), blobs)
    assert result['total_smoke'] > 0
    assert [e['vehicle_type'] for e in result['identified_vehicles']] == ['car', 'vehicle']
    assert len({v['track_index'] for v in of_type(result, 'vehicle')}) == 1


@pytest.mark.parametrize('failing', [2, 3], ids=['its boxes serve again', 'it looks at the frame'])
def test_a_second_try_on_a_followed_frame_changes_nothing(networks, monkeypatch, tmp_path, second, failing):
    from mlcore.smoke_map_source import MapSource

    networks()
    model, planes, calls = Watches(TRACTOR), MapSource.plume_regions, []

    def fails_once(self, boxes):
        calls.append(1)
        if len(calls) == failing:           # without a region: there only to follow
            raise RuntimeError('out of memory')
        return planes(self, boxes)

    monkeypatch.setattr(MapSource, 'plume_regions', fails_once)
    result = clip_of(monkeypatch, tmp_path, second(model=model), [[TRUCK_SMOKE]] + [[]] * 5)
    assert result['smoke_source']['status'] == 'smoke_map'
    assert len(calls) == 7 and model.frames == [0, 2, 4]
    assert frames_with(result, 'vehicle') == list(range(6))


def test_what_it_finds_gets_the_smoke_of_that_same_frame(networks, monkeypatch, tmp_path, second):
    """Also on a frame on which the first detector has nothing at all."""
    networks()
    blobs = [[TRUCK_SMOKE]] * 6
    result = clip_of(monkeypatch, tmp_path, second(TRACTOR), blobs, rows=())
    assert frames_with(result, 'vehicle', smoking=True) == list(range(6))
    assert result['smoke_persistence']['confirmed_vehicles'] == 1
    assert [v['vehicle_type'] for v in result['vehicles']] == ['vehicle'] * 6, 'no smoke without a vehicle'


@pytest.mark.parametrize('rows', [(CAR_ROW,), ()], ids=['a vehicle', 'none'])
def test_the_map_still_runs_once_a_frame(networks, monkeypatch, tmp_path, second, rows):
    seen = []

    def grid(raw):
        seen.append(ScriptedNetworks.index(raw))
        return ScriptedNetworks.grid(raw)

    networks(grid=grid)
    clip_of(monkeypatch, tmp_path, second(TRACTOR), [[TRUCK_SMOKE], [], [TRUCK_SMOKE]] * 2, rows=rows)
    assert seen == list(range(6))


@pytest.mark.parametrize('there, looks', [((), [0, 4, 6]), (range(8), [0, 2, 4, 6])],
                         ids=['nothing of its own', 'a tractor, which it follows'])
def test_a_frame_that_the_map_skips_has_its_boxes_of_the_one_before(networks, monkeypatch, tmp_path, second,
                                                                    there, looks):
    """It takes over that one's regions too, so a vehicle only this detector sees has a hit there as well."""
    seen, model = [], Passes(*there)

    def grid(raw):
        seen.append(ScriptedNetworks.index(raw))
        return ScriptedNetworks.grid(raw)

    networks(grid=grid)
    blobs = [[TRUCK_SMOKE], [], [], [TRUCK_SMOKE], [TRUCK_SMOKE], [], [TRUCK_SMOKE], [TRUCK_SMOKE]]
    result = clip_of(monkeypatch, tmp_path, second(model=model, smoke_map_stride='2'), blobs)
    assert seen == [0, 2, 4, 6], 'the map itself still skips it'
    assert model.frames == looks
    assert frames_with(result, 'vehicle') == list(there)
    assert frames_with(result, 'vehicle', smoking=True) == ([0, 1, 4, 5, 6, 7] if there else [])


def test_with_a_map_on_every_other_frame_it_follows_over_the_frames_between(networks, monkeypatch, tmp_path, second):
    """A region starts it on a frame with a map; following counts every sampled frame."""
    networks()
    model = Watches(TRACTOR)
    blobs = [[], [TRUCK_SMOKE], [TRUCK_SMOKE]] + [[]] * 5
    result = clip_of(monkeypatch, tmp_path, second(model=model, smoke_map_stride='2'), blobs)
    assert model.frames == [2, 4, 6] and frames_with(result, 'vehicle') == list(range(2, 8))


def test_a_map_that_needs_a_second_try_adds_each_vehicle_once(networks, monkeypatch, tmp_path, second):
    calls = []

    def grid(raw):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError('out of memory')
        return ScriptedNetworks.grid(raw)

    networks(grid=grid)
    result = clip_of(monkeypatch, tmp_path, second(TRACTOR), [[TRUCK_SMOKE]] * 5)
    assert result['smoke_source']['status'] == 'smoke_map'
    assert frames_with(result, 'vehicle') == list(range(5))


@pytest.mark.parametrize('device', ['cpu', 'mps', 'cuda:0'])
def test_it_is_asked_in_full_precision_on_every_device(second, device):
    """In half precision a practice clip's smoke went to another vehicle than the smoking one."""
    made = finder(second, row((0, 0, 50, 50), 0.66, 'car'))
    made.device = device
    assert made.look(frame())
    (call,) = second.model.calls
    assert 'quantize' not in call and 'half' not in call and call['imgsz'] == 640


# --------------------------------------------------------------------------- #
# a raised vehicle threshold
# --------------------------------------------------------------------------- #
def test_at_a_raised_threshold_its_box_under_it_is_listed_if_it_smokes(networks, monkeypatch, tmp_path, second):
    networks()
    cfg = second(TRACTOR, row((10, 150, 100, 230), 0.66, 'bus'), conf_threshold=0.75)
    result = run(monkeypatch, tmp_path, cfg)
    assert frames_with(result, 'vehicle', smoking=True) == list(range(8))
    assert of_type(result, 'bus') == [] and len(result['identified_vehicles']) == 2
    assert result['smoke_persistence']['helper_boxes']['confirmed_vehicles'] == 1


def test_a_second_try_adds_its_helper_box_once(networks, monkeypatch, tmp_path, second):
    from mlcore.smoke_map_source import MapSource

    networks()
    planes, seen = MapSource.plume_regions, []

    def fails_once(self, boxes):
        seen.append(len(boxes))
        if len(seen) == 2:
            raise RuntimeError('out of memory')
        return planes(self, boxes)

    monkeypatch.setattr(MapSource, 'plume_regions', fails_once)
    result = run(monkeypatch, tmp_path, second(TRACTOR, conf_threshold=0.75), frames=4)
    assert result['smoke_source']['status'] == 'smoke_map'
    assert seen == [2] * 5
    assert result['smoke_persistence']['helper_boxes']['boxes_considered'] == 4


def test_its_helper_boxes_that_serve_again_are_compared_with_those_of_that_frame(networks, monkeypatch, tmp_path,
                                                                                 second):
    """The first detector's weak box is there on every other frame, and stays the only one there."""
    networks()
    clip = scripted_clip(monkeypatch, tmp_path, [
        ([CAR_ROW, TRUCK_ROW] if n % 2 else [CAR_ROW], [TRUCK_SMOKE]) for n in range(6)])
    result = P.analyze_media(clip, tmp_path / 'out', second(TRACTOR, conf_threshold=0.75))
    assert len(second.model.calls) == 3
    assert result['smoke_persistence']['helper_boxes']['boxes_considered'] == 6


@pytest.mark.parametrize('found_from', [0, 1], ids=['both see it', 'the first one from the next frame on'])
def test_a_moving_car_that_both_see_below_the_threshold_is_one_helper_box(networks, monkeypatch, tmp_path, second,
                                                                          found_from):
    """Its helper box of the frame before broke the track, as one among the vehicles would."""
    networks()
    model = Sees(lambda n: [row(driving(n), 0.6, 'car')])
    clip = scripted_clip(monkeypatch, tmp_path, [
        ([(*driving(n), 0.5, CAR)] if n >= found_from else [], [smoke_of(driving(n))]) for n in range(8)])
    result = P.analyze_media(clip, tmp_path / 'out', second(model=model, conf_threshold=0.75))
    assert model.frames == [0, 2, 4, 6]
    assert result['smoke_persistence']['helper_boxes']['boxes_considered'] == 8
    assert [v['frame_number'] for v in result['vehicles'] if v['smoke']] == list(range(8))
    assert result['total_smoke'] == 8 and len(result['identified_vehicles']) == 1


@pytest.mark.parametrize('confidence, boxes', [(0.5, 12), (0.9, 6)], ids=['a helper box', 'a vehicle'])
def test_its_own_helper_box_close_to_another_one_stays_when_it_serves_again(networks, monkeypatch, tmp_path, second,
                                                                            confidence, boxes):
    networks()
    beside = (CAR_ROW[0] + 38, CAR_ROW[1], CAR_ROW[2] + 38, CAR_ROW[3])
    cfg = second(row(beside, 0.6, 'machinery vehicle'), conf_threshold=0.75)
    result = clip_of(monkeypatch, tmp_path, cfg, [[CAR_SMOKE]] * 6, rows=[(*CAR_ROW[:4], confidence, CAR)])
    assert len(second.model.calls) == 3
    assert result['smoke_persistence']['helper_boxes']['boxes_considered'] == boxes


def test_its_helper_box_is_followed_too(networks, monkeypatch, tmp_path, second):
    networks()
    blobs = ([[TRUCK_SMOKE]] + [[]] * 9) * 4
    result = clip_of(monkeypatch, tmp_path, second(TRACTOR, conf_threshold=0.75), blobs, rows=())
    assert result['smoke_persistence']['helper_boxes']['boxes_considered'] == 40
    assert result['total_smoke'] == 0


# --------------------------------------------------------------------------- #
# when it cannot run
# --------------------------------------------------------------------------- #
def without_it(monkeypatch, tmp_path, second):
    return run(monkeypatch, tmp_path, second(smoke_map_second_weights=''), name='alone')


def assert_alone(result, alone, caplog, reason):
    assert result['vehicles'] == alone['vehicles'] and result['total_smoke'] == alone['total_smoke']
    assert result['smoke_source']['status'] == 'smoke_map'
    assert result['smoke_source']['second_vehicle_detector'] is None
    assert reason in result['smoke_source']['second_vehicle_detector_reason']
    assert [r.levelname for r in caplog.records if 'Second vehicle detector' in r.getMessage()] == ['WARNING']


@pytest.mark.parametrize('problem, reason', [
    ('missing', f'not found ({NAME}); fetch it with: python tools/fetch_vehicle_detector.py'),
    ('altered', 'failed the sha256 check'),
    ('load', 'does not load'),
    ('classes', 'has none of the vehicle classes'),
    ('check', 'RuntimeError'),
])
def test_a_detector_that_cannot_start_leaves_the_run_to_the_first(networks, monkeypatch, tmp_path, second, caplog,
                                                                  problem, reason):
    networks()
    alone = without_it(monkeypatch, tmp_path, second)
    cfg = second(TRACTOR)
    if problem == 'missing':
        second.weights.unlink()
    elif problem == 'altered':
        second.weights.write_bytes(b'other bytes')
    elif problem == 'load':
        second.model = None
    elif problem == 'classes':
        second.model.names = {0: 'Person'}
    else:
        def broken(self):
            raise RuntimeError('mps went away')

        monkeypatch.setattr(D.SecondVehicleDetector, 'load', broken)
    caplog.clear()
    assert_alone(run(monkeypatch, tmp_path, cfg), alone, caplog, reason)


def test_an_error_on_a_frame_ends_it_for_the_rest_of_the_run(networks, monkeypatch, tmp_path, second, caplog):
    networks()
    alone = without_it(monkeypatch, tmp_path, second)
    caplog.clear()
    result = run(monkeypatch, tmp_path, second(TRACTOR, broken_from=3))
    assert [v['frame_number'] for v in of_type(result, 'vehicle')] == [0, 1, 2, 3, 4, 5], 'three looks, twice each'
    assert [v['bounding_box'] for v in of_type(result, 'car')] == [v['bounding_box'] for v in of_type(alone, 'car')]
    assert len(second.model.calls) == 4, 'not asked again'
    assert result['smoke_source']['second_vehicle_detector'] is None
    assert 'failed on sampled frame 7' in result['smoke_source']['second_vehicle_detector_reason']
    assert [r.levelname for r in caplog.records if 'Second vehicle detector' in r.getMessage()] == ['WARNING']
    assert result['smoke_detector'] == alone['smoke_detector'], 'the first one did not fail'


def test_boxes_that_cannot_be_read_do_not_fail_the_run_either(networks, monkeypatch, tmp_path, second):
    networks()

    class Garbled(Second):
        def predict(self, image, conf, **kwargs):
            return [object.__new__(type('Result', (), {'boxes': 7}))]

    result = run(monkeypatch, tmp_path, second(model=Garbled()))
    assert result['total_smoke'] > 0 and result['smoke_source']['second_vehicle_detector'] is None


# --------------------------------------------------------------------------- #
# a machine without a GPU
# --------------------------------------------------------------------------- #
LEFT_OUT = 'left out on a machine without a GPU (smoke_extras_on_cpu)'


@pytest.mark.parametrize('there', [True, False], ids=['the file is there', 'it is not'])
def test_on_the_processor_alone_it_is_left_out(networks, monkeypatch, tmp_path, second, caplog, there):
    """A Docker image has no file: nobody is to be warned of a missing one that would not be used."""
    networks()
    alone = without_it(monkeypatch, tmp_path, second)
    cfg = second(TRACTOR, smoke_extras_on_cpu=MLConfig.smoke_extras_on_cpu)
    if not there:
        second.weights.unlink()
    _forbid(monkeypatch)
    caplog.clear()
    with caplog.at_level('INFO', logger='asg.ml'):
        result = run(monkeypatch, tmp_path, cfg)
    assert result['vehicles'] == alone['vehicles'] and second.model.calls == []
    source = result['smoke_source']
    assert (source['second_vehicle_detector'], source['second_vehicle_detector_reason']) == (None, LEFT_OUT)
    assert [r.levelname for r in caplog.records if 'Second vehicle detector' in r.getMessage()] == ['INFO']
    assert f'second vehicle detector (videos): not used ({LEFT_OUT})' in smoke_cver.status_lines(cfg)


@pytest.mark.parametrize('device', ['mps', 'cuda:0'])
def test_a_gpu_has_it_without_the_setting(monkeypatch, second, device):
    import torch

    cfg = second(TRACTOR, smoke_extras_on_cpu=False).validate()
    monkeypatch.setattr(MLConfig, 'torch_device', lambda self: torch.device(device))
    detector, reason = P._second_vehicle_detector(cfg)
    assert detector is not None and reason == ''


def test_the_setting_is_off_and_the_environment_overrides_it(monkeypatch):
    assert MLConfig().validate().smoke_extras_on_cpu is False
    for text, value in (('1', True), ('true', True), ('off', False), ('0', False)):
        monkeypatch.setenv('ASG_SMOKE_EXTRAS_ON_CPU', text)
        assert MLConfig(smoke_extras_on_cpu=not value).validate().smoke_extras_on_cpu is value
    monkeypatch.setenv('ASG_SMOKE_EXTRAS_ON_CPU', 'sometimes')
    assert MLConfig(smoke_extras_on_cpu=True).validate().smoke_extras_on_cpu is True


# --------------------------------------------------------------------------- #
# status output
# --------------------------------------------------------------------------- #
def test_the_status_lines_and_the_warmup_name_it(networks, monkeypatch, second):
    networks()
    monkeypatch.setattr(smoke_map, 'smoke_map_status', lambda *a: (True, ''))
    monkeypatch.setattr(D.VehicleDetector, '_ensure_model', lambda self: Second())
    monkeypatch.setattr(P.SmokeSegmenter, 'warmup', lambda self: True, raising=False)
    monkeypatch.setattr(P.SmokeSegmenter, 'mode', 'unet', raising=False)
    cfg = second()
    assert f'second vehicle detector (videos): {NAME}' in smoke_cver.status_lines(cfg)
    assert P.warmup(cfg)['smoke_source']['second_vehicle_detector'] == NAME
    second.weights.unlink()
    (line,) = [l for l in smoke_cver.status_lines(cfg) if l.startswith('second vehicle detector')]
    assert line.startswith('second vehicle detector (videos): not used (') and 'not found' in line
    off = smoke_cver.status_lines(second(smoke_map_second_weights=''))
    assert not any(l.startswith('second') for l in off)

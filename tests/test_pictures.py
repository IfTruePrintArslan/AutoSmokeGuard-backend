"""
The pictures of a run on the smoke map: which frames they show (``mlcore.pictures``) and how the
smoke is drawn and named on them (``annotate.draw_findings``).
"""
import concurrent.futures.thread as pools
import re
import threading
import time
import weakref
from pathlib import Path

import cv2
import numpy as np
import pytest

from mlcore import annotate, pictures
from mlcore import pipeline as P
from mlcore.annotate import EDGE_COLOR_BGR, FILL_ALPHA, SEVERITY_COLORS_BGR, draw_findings
from mlcore.pictures import candidates, chosen, findings, show_strongest, shortlist, smoke_interest, vehicle_names

from .test_joined_vehicles import twice
from .test_smoke_before_helper_boxes import scripted_clip
from .test_smoke_helper_boxes import comparable, files
from .test_smoke_map_gate import (  # noqa: F401  (fixtures)
    CAR_ROW,
    CAR_SMOKE,
    config,
    networks,
    photo_networks,
    run_photo,
)
from .test_smoke_map_rule import (  # noqa: F401  (fixtures)
    BUS_ROW,
    BUS_SMOKE,
    RULE,
    map_of,
    no_environment_override,
    run,
)

HIGH, LOW = SEVERITY_COLORS_BGR['high'], SEVERITY_COLORS_BGR['low']


# --------------------------------------------------------------------------- #
# which frames
# --------------------------------------------------------------------------- #
def on(track, intensity=None, pixels=100, confidence=0.9, kind='truck'):
    """One vehicle of a frame as ``pipeline._drawable`` leaves it."""
    smoke = None if intensity is None else {'intensity': intensity, 'severity': 'high', 'pixels': pixels}
    return {'track_index': track, 'vehicle_type': kind, 'confidence': confidence, 'smoke': smoke,
            'bbox': {'x': 1, 'y': 2, 'w': 3, 'h': 4}}


def entry(frame, *vehicles):
    return (smoke_interest(vehicles), frame, frame / 15, np.full((2, 2, 3), frame, np.uint8), list(vehicles))


def frames(entries):
    return [e[1] for e in entries]


def test_the_strongest_smoke_comes_first_then_the_larger():
    entries = [entry(1, on(0, 0.5), on(0, 0.5)), entry(2, on(0, 0.7, pixels=10)),
               entry(3, on(0, 0.7, pixels=90)), entry(5, on(0, 0.7, pixels=90))]
    assert frames(chosen(entries, 9)) == [3, 5, 2, 1], 'and of two alike the earlier'
    assert chosen([], 9) == []


def test_a_frame_without_smoke_is_shown_only_when_there_is_none_with_it():
    empty, clean, busy = entry(0), entry(4, on(0)), entry(6, on(0), on(1))
    assert frames(chosen([empty, clean, busy], 9)) == [6, 4, 0]
    assert frames(chosen(iter([empty, clean, entry(1, on(0, 0.1)), busy, entry(2, on(0), on(None, 0.2))]), 9)) == [2, 1]


def test_after_the_main_picture_every_smoking_vehicle_has_its_best_one():
    strong = [entry(n, on(0, 0.9 - n / 100)) for n in range(9)]
    weak = [entry(20, on(1, 0.4)), entry(21, on(1, 0.45)), entry(22, on(2, 0.3)), entry(23, on(None, 0.35))]
    assert frames(chosen(strong + weak, 6)) == [0, 21, 23, 22, 1, 2]
    assert frames(chosen(strong + weak, 2)) == [0, 21]


def test_the_choice_uses_the_smoke_that_is_left():
    """A vehicle that did not pass has lost its smoke since the frame was kept."""
    first, second = entry(0, on(0, 0.9)), entry(1, on(1, 0.5))
    first[4][0]['smoke'] = None
    assert frames(chosen([first, second], 9)) == [1]


def keep(stream, size=6, evidence=lambda track: 0):
    """What is left of *stream* where there are *size* places."""
    kept = []
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pictures, 'MAX_CANDIDATES', size)
        for item in stream:
            kept = shortlist(kept, item, size, evidence)
            assert len(kept) <= size
            assert frames(kept) == frames(sorted(kept, key=lambda e: (e[0], -e[1]), reverse=True))
    return kept


def test_during_the_scan_the_most_interesting_frames_stay():
    stream = [entry(n, on(0, value)) for n, value in enumerate([0.1, 0.8, 0.3, 0.9, 0.2, 0.7, 0.4, 0.6])]
    assert frames(keep(stream)) == [3, 1, 5, 7, 6, 2]


def test_a_likely_vehicle_keeps_its_best_frame_beside_a_stronger_stray():
    """Track 1 has the strongest smoke, but it is track 0 that will pass the rule."""
    stream = [entry(0, on(0, 0.3)), entry(1, on(0, 0.4)), entry(2, on(0, 0.35))]
    stream += [entry(n, on(1, 0.9)) for n in range(3, 12)]
    assert 1 in frames(keep(stream, evidence={0: 9, 1: 1}.get))
    assert frames(keep(stream, size=2, evidence={0: 9, 1: 1}.get)) == [3, 1]


def test_at_most_half_of_the_places_are_safe():
    """However many vehicles smoke, the other half is for the most interesting frames."""
    stream = [entry(n, on(n, 0.1 + n / 100)) for n in range(10)]
    assert frames(keep(stream, evidence=lambda track: -track)) == [9, 8, 7, 2, 1, 0]


def test_the_picture_is_copied_only_when_it_stays(monkeypatch):
    """The decoder may use its memory again for the next frame."""
    monkeypatch.setattr(pictures, 'MAX_CANDIDATES', 1)
    first, second, weak = entry(0, on(0, 0.9)), entry(1, on(0, 0.8)), entry(2, on(0, 0.1))
    kept = shortlist(shortlist([], first, 1, lambda track: 0), second, 1, lambda track: 0)
    assert frames(kept) == [0] and kept[0][3] is not first[3]
    first[3][:] = 77
    assert not kept[0][3].any()
    (still,) = shortlist(kept, weak, 1, lambda track: 0)
    assert still is kept[0], 'what is kept already is not copied again'


@pytest.mark.parametrize('height, width, kept', [
    (240, 320, 120), (480, 854, 120), (720, 1280, 54), (1080, 1920, 24), (1088, 1920, 24), (1920, 1080, 24),
    (1440, 2560, 13), (2160, 3840, 12)])
def test_as_many_candidates_as_there_is_memory_for(height, width, kept):
    size = height * width * 3
    assert candidates(P.MAX_ANNOTATED_FRAMES, size) == kept
    assert kept * size <= max(24 * 1920 * 1088 * 3, 12 * size), 'one for each picture there always is'


def test_when_a_video_goes_on_in_a_larger_size_several_leave_at_once(monkeypatch):
    """There is room for 24 of the small frames, or for 12 with one of four times the size among them."""
    monkeypatch.setattr(pictures, 'CANDIDATE_BYTES', 24 * entry(0)[3].nbytes)
    kept = []
    for n in range(30):
        kept = shortlist(kept, entry(n, on(n, 0.1 + n / 100)), 12, lambda track: -track)
    assert frames(kept) == [*range(29, 17, -1), *range(11, -1, -1)], 'the premise: 24, half of them safe'
    large = (*entry(30, on(30, 0.05))[:3], np.zeros((4, 4, 3), np.uint8), [on(30, 0.05)])
    kept = shortlist(kept, large, 12, lambda track: (track == 30, -track))
    assert frames(kept) == [29, 28, 27, 26, 25, 24, 4, 3, 2, 1, 0, 30]
    kept = shortlist(kept, entry(31, on(31, 0.9)), 12, lambda track: (track == 30, -track))
    assert len(kept) == 12, 'and small frames after it do not make room as long as it stays'


# --------------------------------------------------------------------------- #
# names and entries
# --------------------------------------------------------------------------- #
def listed(*kinds):
    return [{'track_index': track, 'vehicle_type': kind} for track, kind in enumerate(kinds)]


def test_the_names_are_those_of_the_result_page():
    """Numbered within their type, in the order of the list, the vehicles without smoke left out."""
    vehicles = listed('truck', 'car', 'truck', 'bus', 'truck')
    rows = [{'track_index': track, 'smoke': {'intensity': 0.5}} for track in (4, 0, 3, 4)]
    rows += [{'track_index': 1, 'smoke': None}, {'track_index': None, 'smoke': {'intensity': 0.5}}]
    assert vehicle_names(vehicles[::-1], rows) == {0: 'Truck 1', 3: 'Bus 1', 4: 'Truck 2'}
    assert vehicle_names(vehicles, []) == {}


def test_the_picture_of_a_vehicle_is_that_of_its_strongest_frame():
    rows = [{'track_index': track, 'smoke': value and {'intensity': value}, 'confidence': confidence, 'crop_path': crop}
            for track, value, confidence, crop in (
                (0, None, 0.99, None), (0, 0.6, 0.7, 'a.jpg'), (0, 0.8, 0.5, 'b.jpg'), (0, 0.8, 0.6, 'c.jpg'),
                (0, 0.9, 0.9, None), (1, None, 0.9, 'd.jpg'))]
    vehicles = [{**vehicle, 'representative': 7, 'crop_path': 'old.jpg'} for vehicle in listed('truck', 'car')]
    show_strongest(vehicles, rows)
    assert [(v['representative'], v['crop_path']) for v in vehicles] == [(3, 'c.jpg'), (7, 'old.jpg')]


def test_a_vehicle_with_two_boxes_gets_the_surer_one_and_all_its_smoke():
    clean, first, second = on(0, confidence=0.5), on(0, 0.6, confidence=0.7), on(0, 0.4, confidence=0.9)
    second['bbox'] = {'x': 9, 'y': 9, 'w': 9, 'h': 9}
    beside, lone = on(4, kind='bus'), on(None, 0.5, kind='unidentified', confidence=None)
    assert findings([clean, first, second, beside, lone, lone], {0: 'Truck 1'}) == [
        {'name': 'Truck 1', 'bbox': second['bbox'], 'smoke': [first['smoke'], second['smoke']]},
        {'name': 'Bus', 'bbox': beside['bbox'], 'smoke': []},
        {'name': None, 'bbox': None, 'smoke': [lone['smoke']]},
        {'name': None, 'bbox': None, 'smoke': [lone['smoke']]},
    ]


# --------------------------------------------------------------------------- #
# the drawing
# --------------------------------------------------------------------------- #
def grey(width=640, height=360, tone=100):
    return np.full((height, width, 3), tone, np.uint8)


def smoke(x, y, w, h, severity='high', intensity=0.82, mask=None):
    mask = np.full((h, w), 255, np.uint8) if mask is None else mask
    return {'mask': mask, 'roi': {'x': x, 'y': y, 'w': w, 'h': h}, 'severity': severity, 'intensity': intensity,
            'mask_threshold': 0.3}


def vehicle(name, box, *found):
    return {'name': name, 'bbox': box and dict(zip('xywh', box)), 'smoke': list(found)}


@pytest.fixture
def labels(monkeypatch):
    """What is written on the pictures: ``(text, (x0, y0, x1, y1))``."""
    out, write = [], annotate._draw_label

    def noted(canvas, text, *a, **k):
        rect = write(canvas, text, *a, **k)
        out.append((text, rect))
        return rect

    monkeypatch.setattr(annotate, '_draw_label', noted)
    return out


def test_the_tint_is_thin_and_only_on_the_smoke():
    frame = grey()
    picture = draw_findings(frame, [vehicle(None, None, smoke(200, 100, 200, 120))])
    assert (frame == 100).all(), 'drawn on a copy'
    expected = np.float32(100) * (1 - FILL_ALPHA) + np.float32(HIGH) * FILL_ALPHA
    np.testing.assert_allclose(picture[120:200, 220:380].reshape(-1, 3), np.tile(expected, (80 * 160, 1)), atol=1)
    assert FILL_ALPHA == 0.15 and (picture[300:, :] == 100).all()


def beside_the_line(width, height, tone):
    """The twelve pixels outside the left side of a plume, up to the middle of its outline."""
    x, y, w, h = width // 4, height // 4, width // 2, height // 2
    picture = draw_findings(grey(width, height, tone), [vehicle(None, None, smoke(x, y, w, h, 'low', 0.4))])
    return picture[y + h // 2, x - 12:x].astype(float)


@pytest.mark.parametrize('width, height, line', [(270, 480, 2), (640, 360, 2), (1280, 720, 4), (1920, 1080, 6)])
def test_the_outline_grows_with_the_picture(width, height, line):
    green = (beside_the_line(width, height, 20)[:, 1] - 20) / (LOW[1] - 20)
    assert green[-1] > 0.95 and np.clip(green, 0, 1).sum() == pytest.approx(line / 2, abs=0.2)


def test_a_dark_edge_keeps_the_outline_visible_on_a_bright_sky():
    beside = beside_the_line(640, 360, 235)
    assert (beside[:-3] == 235).all() and beside[-2].max() < 0.6 * 235 and beside[-1][1] > 200
    assert max(EDGE_COLOR_BGR) < 30


def test_no_line_runs_along_the_edge_of_the_picture():
    picture = draw_findings(grey(), [vehicle(None, None, smoke(0, 100, 640, 260))])
    tint = picture[230, 320]
    for edge in (picture[150:, 0], picture[150:, -1], picture[-1, :]):
        assert np.abs(edge.astype(int) - tint).max() <= 1
    everywhere = draw_findings(grey(), [vehicle('Truck 1', (100, 100, 200, 200), smoke(0, 0, 640, 360))])
    assert np.abs(everywhere[0].astype(int) - tint).max() <= 1


def test_specks_are_left_out_and_small_holes_filled_but_not_a_second_plume():
    mask = np.full((200, 300), 255, np.uint8)
    mask[90:100, 140:150] = 0                                             # a hole of 0.2 %
    plume = vehicle('Truck 1', (300, 60, 200, 200), smoke(20, 100, 300, 200, mask=mask), smoke(500, 300, 12, 12),
                    smoke(560, 280, 50, 40))
    picture = draw_findings(grey(), [plume])
    assert np.array_equal(picture[195, 165], picture[250, 165]), 'tinted like the rest'
    assert (picture[295:320, 495:520] == 100).all()
    assert (picture[300, 585] != 100).any()
    lone = draw_findings(grey(), [vehicle(None, None, smoke(500, 300, 5, 5))])
    assert (lone[300:305, 500:505] != 100).any(), 'the only smoke there is'


def test_a_narrow_inlet_leaves_no_hole_in_the_smoke():
    mask = np.full((200, 300), 255, np.uint8)
    mask[:60, 148:151] = 0                                                # an inlet three pixels wide
    mask[60:80, 140:160] = 0                                              # opens into a pocket
    picture = draw_findings(grey(), [vehicle('Truck 1', (300, 60, 200, 200), smoke(20, 100, 300, 200, mask=mask))])
    assert np.array_equal(picture[170, 170], picture[250, 170]), 'the pocket is tinted like the rest'
    assert np.array_equal(picture[130, 169], picture[250, 170]), 'and so is the inlet'


def test_the_box_has_the_colour_of_the_smoke_and_a_clean_vehicle_a_quiet_one(labels):
    picture = draw_findings(grey(), [vehicle('Truck 1', (100, 100, 200, 150), smoke(20, 200, 60, 60, 'high', 0.7),
                                             smoke(400, 200, 60, 60, 'low', 0.3)),
                                     vehicle('Car', (400, 50, 100, 100))])
    assert np.array_equal(picture[175, 101], HIGH) and np.array_equal(picture[230, 400], HIGH), 'both of its plumes'
    assert 100 < picture[100, 400].min() < 200 and np.array_equal(picture[100, 402], [100] * 3)
    assert [text for text, _rect in labels] == ['Truck 1: HIGH 0.70']


# --------------------------------------------------------------------------- #
# the labels
# --------------------------------------------------------------------------- #
def overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def distance(rect, box):
    x, y, w, h = box
    return max(x - rect[2], rect[0] - x - w, 0) + max(y - rect[3], rect[1] - y - h, 0)


def test_the_label_stands_at_the_box_and_not_on_the_smoke(labels):
    box = (200, 120, 200, 120)
    draw_findings(grey(), [vehicle('Truck 1', box, smoke(20, 200, 200, 60))])
    draw_findings(grey(), [vehicle('Truck 1', box, smoke(100, 20, 400, 150))])
    draw_findings(grey(), [vehicle('Truck 1', (0, 0, 640, 360), smoke(20, 200, 200, 60))])
    (_, above), (_, below), (_, inside) = labels
    assert above[0] == 200 and above[3] == 120 and below[1] == 240 and distance(below, box) == 0
    assert 0 < inside[0] < 20 and 0 < inside[1] < 20


def test_a_box_without_room_above_it_has_its_label_inside_the_top_edge(labels):
    aside = smoke(300, 250, 60, 40)
    for box in ((100, 0, 400, 300), (100, 12, 400, 300)):                  # a close-up with room below it
        draw_findings(grey(), [vehicle('Truck 1', box, aside)])
        (_text, rect), = labels
        assert box[1] < rect[1] and rect[3] < box[1] + 30 and 100 < rect[0] < 110
        labels.clear()
    draw_findings(grey(), [vehicle('Truck 1', (100, 0, 400, 300), smoke(100, 0, 250, 200))])
    draw_findings(grey(), [vehicle('Truck 1', (100, 0, 400, 300), smoke(0, 0, 640, 290))])
    draw_findings(grey(), [vehicle('Truck 1', (100, 0, 120, 40), aside)])
    (_, beside_the_smoke), (_, on_smoke), (_, far_away) = labels
    assert beside_the_smoke[0] > 350 and beside_the_smoke[3] < 30, 'in the corner without smoke'
    assert on_smoke[3] < 30, 'and there is none without'
    assert far_away[1] == 40, 'inside, the label would hide the vehicle'


@pytest.mark.parametrize('width', [640, 1280, 1920, 4324, 6000])
def test_a_label_takes_about_the_same_part_of_every_picture(labels, width):
    """So it can be read on the page, which shows a photo of any size about equally large."""
    height = width * 9 // 16
    draw_findings(grey(width, height), [vehicle('Truck 1', (width // 4, height // 2, width // 4, height // 4),
                                                smoke(width // 2, height // 2, width // 8, height // 8))])
    (_text, (x0, y0, x1, y1)), = labels
    assert (x1 - x0) / width == pytest.approx(0.18, abs=0.02) and (y1 - y0) / height == pytest.approx(0.055, abs=0.005)


def test_smoke_without_a_vehicle_is_named_at_the_smoke(labels):
    draw_findings(grey(), [vehicle(None, None, smoke(300, 200, 90, 80, intensity=0.76))], stamp='frame 5')
    (_stamp, _), (text, rect) = labels
    assert text == 'Vehicle not identified: HIGH 0.76'
    assert not overlap(rect, (300, 200, 390, 280)) and distance(rect, (300, 200, 90, 80)) <= 5


@pytest.mark.parametrize('width, height', [(640, 360), (270, 480), (1920, 1080)])
def test_labels_are_in_the_picture_and_never_on_one_another(labels, width, height):
    crowd = [vehicle(f'Truck {n}', (width // 3 + 2 * n, height // 2 + 3 * n, width // 4, height // 6),
                     smoke(width // 3, height // 2, width // 2, height // 4, intensity=0.9 - n / 100)) for n in range(6)]
    draw_findings(grey(width, height), crowd, stamp='frame 1234  |  t=82.27s')
    assert len(labels) == 7 and labels[0][0].startswith('frame'), 'the stamp has its place first'
    rects = [rect for _text, rect in labels]
    assert all(0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height for x0, y0, x1, y1 in rects)
    assert not any(overlap(a, b) for n, a in enumerate(rects) for b in rects[:n])
    height_of_one = rects[1][3] - rects[1][1]
    assert max(distance(rect, crowd[n]['bbox'].values()) for n, rect in enumerate(rects[1:])) <= 3 * height_of_one


def test_the_letters_of_small_labels_stand_apart():
    """On a 270x480 video: each letter is an own patch of ink, and the longest label fits."""
    look = annotate._Look.of(grey(270, 480))
    assert look.letter == 9
    for text in ('Truck 1: HIGH 0.82', 'Vehicle not identified: MODERATE 0.55', 'Motorcycle 12: LOW 0.08'):
        ink = annotate._letters(text, look.letter).max(axis=0) > 0.5
        assert (np.diff(ink.astype(int)) == 1).sum() + ink[0] == len(text.replace(' ', ''))
        assert annotate._label_size(text, look)[0] <= 270


def test_on_a_tiny_picture_the_label_is_made_to_fit_or_left_out(labels):
    finding = vehicle(None, None, smoke(60, 60, 50, 50, 'moderate', 0.55))
    draw_findings(grey(176, 144), [finding])
    ((_text, rect),) = labels
    assert 0 <= rect[0] < rect[2] <= 176
    assert draw_findings(grey(90, 90), [finding]).shape == (90, 90, 3) and len(labels) == 1


# --------------------------------------------------------------------------- #
# whole runs (320x240)
# --------------------------------------------------------------------------- #
@pytest.fixture
def drawn(monkeypatch):
    out, draw = [], P.draw_findings
    monkeypatch.setattr(P, 'draw_findings', lambda frame, vehicles, **k: (
        out.append((vehicles, k['stamp'])) or draw(frame, vehicles, **k)))
    return out


def test_the_main_picture_is_the_strongest_frame_of_the_video(run, drawn):  # noqa: F811
    """Also when it comes early, before the vehicle has passed, among many frames of a stronger stray."""
    clip = [([CAR_ROW, BUS_ROW], [(*CAR_SMOKE, 0.99 if n == 2 else 0.85),
                                  *([(*BUS_SMOKE, 0.999)] if n % 3 == 0 else [])]) for n in range(40)]
    result = run(clip)
    assert {row['vehicle_type'] for row in result['vehicles'] if row['smoke']} == {'car'}, 'the premise'
    best = max((row for row in result['vehicles'] if row['smoke']), key=lambda row: row['smoke']['intensity'])
    assert best['frame_number'] == 2
    assert Path(result['annotated_frames'][0]).stem == 'frame_000002' and len(result['annotated_frames']) == 12
    (vehicles,) = [vehicles for vehicles, stamp in drawn if stamp == 'frame 2  |  t=0.40s']
    assert [(v['name'], [s['intensity'] for s in v['smoke']]) for v in vehicles] == [
        ('Car 1', [best['smoke']['intensity']]), ('Bus', [])]


def test_a_strong_stray_does_not_cost_the_smoking_vehicle_its_pictures(run, drawn, monkeypatch):  # noqa: F811
    """The bus has the strongest smoke on 30 of the 75 frames, but never on three in a row."""
    clip = [([CAR_ROW, BUS_ROW], [(*BUS_SMOKE, 0.999) if n % 5 < 2 else (*CAR_SMOKE, 0.85)]) for n in range(75)]
    result = run(clip)
    assert {row['vehicle_type'] for row in result['vehicles'] if row['smoke']} == {'car'}, 'the premise'
    assert len(result['annotated_frames']) == len(drawn) == 12
    assert all([v['name'] for v in vehicles if v['smoke']] == ['Car 1'] for vehicles, _stamp in drawn)
    monkeypatch.setattr(pictures, 'CANDIDATE_BYTES', 24 * 320 * 240 * 3)
    assert 1 <= len(run(clip, name='larger')['annotated_frames']) < 12, 'of large frames there are fewer to choose from'


@pytest.mark.parametrize('clip, name, regions', [
    (twice(), 'Car 1', 2),                                                  # two tracks, listed as one vehicle
    ([([(*CAR_ROW[:4], 0.2, CAR_ROW[5])], [(*CAR_SMOKE, 0.9)])] * 8, 'Vehicle 1', 1),    # a helper box
], ids=['two tracks', 'helper box'])
def test_on_every_picture_a_vehicle_is_the_one_of_the_list(run, drawn, clip, name, regions):  # noqa: F811
    result = run(clip)
    assert len(result['identified_vehicles']) == 1 and len(drawn) == 8
    for vehicles, _stamp in drawn:
        assert [(v['name'], len(v['smoke'])) for v in vehicles] == [(name, regions)]


def test_a_photo_has_no_frame_number(photo_networks, drawn, tmp_path):  # noqa: F811
    run_photo(tmp_path, ([CAR_ROW], [CAR_SMOKE]))
    ((vehicles, stamp),) = drawn
    assert stamp is None and [v['name'] for v in vehicles] == ['Car 1']


def test_label_and_page_show_the_same_number_and_band(run, labels):  # noqa: F811
    """The page and the PDF print the stored value with two decimals and the band worked out from it."""
    result = run([([CAR_ROW], [(*CAR_SMOKE, 0.8 + n / 100)]) for n in range(10)])
    said = {text for text, _rect in labels if ':' in text}
    rows = [row['smoke'] for row in result['vehicles'] if row['smoke']]
    assert said == {f"Car 1: {row['severity'].upper()} {row['intensity']:.2f}" for row in rows}
    for row in rows:
        assert round(row['intensity'], 2) == row['intensity']
        assert row['severity'] == P.classify_severity(row['intensity'], 0.5, 0.65)
    assert all(re.fullmatch(r'Car 1: (LOW|MODERATE|HIGH) 0\.\d\d', text) for text in said)


# --------------------------------------------------------------------------- #
# three threads draw and write them
# --------------------------------------------------------------------------- #
@pytest.fixture(params=['smoke_map', 'cver'])
def analysed(request, networks, monkeypatch, tmp_path, caplog):  # noqa: F811
    """A clip with twelve pictures: its result without the times, its files and the warnings.  With ``cver`` it is
    ``draw`` that makes them.

    The frames *undrawn* cannot be drawn, and the files *unwritten* not be written.  When the program *ends* no pool
    takes work any more, and one picture is made after the other.
    """
    name = 'draw' if request.param == 'cver' else 'draw_findings'
    draw, save = getattr(P, name), P.save_frame
    clip = [([CAR_ROW], [(*CAR_SMOKE, 0.99 - 0.02 * abs(n - 6))]) for n in range(15)]

    def analyse(folder, undrawn=(), unwritten=(), ends=False, first=lambda number: None, error=OSError):
        analyse.threads, analyse.most, analyse.previews, there = set(), 0, 0, []

        def drawing(frame, vehicles, **how):
            number = how['frame_number'] if name == 'draw' else int(how['stamp'].split()[1])
            analyse.threads.add(threading.current_thread().name)
            first(number)
            if number in undrawn:
                raise RuntimeError(f'no room for {number}')
            picture = draw(frame, vehicles, **how)
            there.append(weakref.ref(picture))
            return picture

        def saving(picture, target, **how):
            if target.stem == 'preview' or target.parent.name == 'frames':
                analyse.previews += target.stem == 'preview'
                analyse.most = max(analyse.most, sum(ref() is not None for ref in there))
                if target.stem in unwritten:
                    raise error(f'no space for {target.stem}')
            return save(picture, target, **how)

        networks(device='mps', grid=map_of)
        monkeypatch.setattr(P, name, drawing)
        monkeypatch.setattr(P, 'save_frame', saving)
        monkeypatch.setattr(pools, '_shutdown', False)
        caplog.clear()
        out = tmp_path / folder
        result = P.analyze_media(scripted_clip(monkeypatch, tmp_path, clip), out,
                                 config(**{**RULE, 'smoke_source': request.param}),
                                 progress_cb=lambda percent, _stage: monkeypatch.setattr(
                                     pools, '_shutdown', ends and percent >= 90))
        warnings = [record.getMessage().replace(str(out), '') for record in caplog.records
                    if record.levelname == 'WARNING']
        return comparable(result), files(out), warnings

    return analyse


@pytest.mark.parametrize('undrawn, unwritten', [
    ([], []), ([4], []), ([], [4]), ([0], []), ([], [0]), ([0], [1]), ([1], [0]), ([2, 7], [0, 5, 11]),
    (range(11), []), (range(12), []), ([], range(12)), ([], ['preview']), ([0], ['preview'])])
def test_a_picture_that_fails_costs_no_other_and_the_first_good_one_is_the_preview(
        analysed, undrawn, unwritten):
    good, whole, warnings = analysed('good')
    names = good['annotated_frames']
    stems = [Path(name).stem for name in names]
    assert len(names) == 12 and not warnings and good['preview_path'] == 'preview.jpg'

    fails = [int(stems[k][-6:]) for k in undrawn], [stems[k] if k in range(12) else k for k in unwritten]
    result, got, warnings = analysed('out', *fails)
    left = [name for k, name in enumerate(names) if k not in {*undrawn, *unwritten}]
    want = {name: whole[name] for name in left}
    if left and 'preview' not in unwritten:
        want['preview.jpg'] = whole[left[0]]
    assert result['annotated_frames'] == left
    assert result['preview_path'] == ('preview.jpg' if 'preview.jpg' in want else left[0] if left else None)
    assert {name: data for name, data in got.items() if name.startswith(('frames/', 'preview'))} == want
    assert analysed.previews == bool(left)
    said = {k: f'Annotation failed for frame {int(stems[k][-6:])}: no room for {int(stems[k][-6:])}' for k in undrawn}
    said |= {k: f'Could not write annotated frame {Path("/", names[k])}: no space for {stems[k]}'
             for k in unwritten if k in range(12)}
    assert [line for line in warnings if 'preview' not in line] == [said[k] for k in sorted(said)]
    assert [line for line in warnings if 'preview' in line] == [
        'Could not write preview: no space for preview'] * ('preview' in unwritten)

    assert analysed('before', *fails, ends=True) == (result, got, warnings), 'as one after the other'
    assert analysed.threads == {threading.current_thread().name} and analysed.most <= 1


def test_the_preview_waits_for_the_best_picture(analysed, tmp_path):
    """The next two are written before that one is drawn."""
    good, whole, _warnings = analysed('good')
    best, *others = good['annotated_frames'][:3]
    end = time.monotonic() + 30

    def last(number):
        while f'{number:06d}' in best and not all((tmp_path / 'out' / other).exists() for other in others):
            assert time.monotonic() < end
            time.sleep(0.001)

    result, got, _warnings = analysed('out', first=last)
    assert result == good and got == whole and got['preview.jpg'] == got[best] and analysed.previews == 1


def test_three_are_made_at_a_time_and_no_more(analysed):
    """A picture of a large video takes a lot of memory."""
    gate = threading.Barrier(3)
    result, _files, _warnings = analysed('out', first=lambda _number: gate.wait(30))
    assert len(result['annotated_frames']) == 12
    assert len(analysed.threads) == 3 and threading.current_thread().name not in analysed.threads
    assert 1 <= analysed.most <= 3
    stems = [Path(name).stem for name in result['annotated_frames']]
    analysed('unwritten', unwritten=stems, first=lambda _number: gate.wait(30))
    assert 1 <= analysed.most <= 3, 'an error does not hold on to its picture'
    assert not [thread for thread in threading.enumerate() if thread.name in analysed.threads]


@pytest.mark.parametrize('taken', [1, 5])
def test_the_program_ends_while_the_pictures_are_made(analysed, monkeypatch, taken):
    """The threads get the first few, and the rest is made on the spot."""
    good, submit, asked = analysed('good'), pools.ThreadPoolExecutor.submit, []

    def some(pool, *work):
        if pool._thread_name_prefix == 'asg-annotate':
            asked.append(work)
            if len(asked) > taken:
                raise RuntimeError('cannot schedule new futures after interpreter shutdown')
        return submit(pool, *work)

    monkeypatch.setattr(pools.ThreadPoolExecutor, 'submit', some)
    assert analysed('out') == good and len(asked) == 12
    assert threading.current_thread().name in analysed.threads and len(analysed.threads) > 1


@pytest.mark.parametrize('ends', [False, True])
def test_an_error_that_is_not_about_the_file_ends_the_run_as_before(analysed, ends):
    good, _files, _warnings = analysed('good')
    with pytest.raises(cv2.error, match='no space for'):
        analysed('out', unwritten=[Path(good['annotated_frames'][3]).stem], error=cv2.error, ends=ends)

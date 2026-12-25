"""
One smoking vehicle is listed once under "Identified vehicles".

The detector can box one vehicle twice in the same frame ("car" and "truck"),
and the tracker then follows it as several tracks.  ``mlcore.listing`` merges
those tracks after the smoke decision.  What has to hold:

* duplicates are merged, and every consumer of the result agrees;
* two different vehicles are never merged on thin or contradicting evidence;
* a plate that was read is never lost;
* the alarm, the per-frame smoke and the overall severity do not change.
"""
import copy

import pytest
from django.utils import timezone

from analysis.models import STATUS_DONE, AnalysisResult
from mlcore import pipeline as P
from mlcore.config import MLConfig
from mlcore.listing import best_plate, duplicate_tracks

from .test_analysis import (  # noqa: F401  (fixtures + helpers)
    FakePipeline, analyze, fake_mlcore, inline_worker, media, media_factory,
)
from .test_plate_pipeline import (  # noqa: F401  (fixture + helpers)
    SECRET_PLATE, plate_files, plate_result, plates, run,
)
from .test_reports import _report_text
from .test_smoke_persistence import detection


# ---------------------------------------------------------------------------
# The rule on its own
# ---------------------------------------------------------------------------

def rows(track, frames, x=100, smoking=True, w=100):
    return [{'track_index': track, 'frame_number': frame,
             'bounding_box': {'x': x, 'y': 50, 'w': w, 'h': 100},
             'smoke': {'intensity': 0.4} if smoking else None}
            for frame in frames]


def merged(*groups, reads=None, single_frame=False):
    records = [row for group in groups for row in group]
    found = {track: {'status': 'read', 'text': text}
             for track, text in (reads or {}).items()}
    return duplicate_tracks(records, found, single_frame=single_frame)


def test_same_box_in_every_shared_frame_is_one_vehicle():
    assert merged(rows(0, range(0, 50, 5)), rows(1, (20, 25), x=102)) == {1: 0}


def test_overlap_threshold_is_90_percent_inclusive():
    # Same corner and height, so the IoU is the ratio of the widths.
    assert merged(rows(0, (0, 5)), rows(1, (0, 5), w=90)) == {1: 0}
    assert merged(rows(0, (0, 5)), rows(1, (0, 5), w=89)) == {}


def test_neighbouring_vehicles_are_kept():
    assert merged(rows(0, range(10)), rows(1, range(10), x=140)) == {}


def test_partial_box_of_a_vehicle_is_kept():
    """A 55-70% overlap also occurs between different vehicles: not merged."""
    assert merged(rows(0, range(10)), rows(1, range(10), w=65)) == {}


def test_one_coincident_frame_is_not_enough():
    assert merged(rows(0, range(10)), rows(1, (9,))) == {}


def test_brief_overlap_of_two_vehicles_is_kept():
    """One passes in front of the other: near-identical boxes, but only for a while."""
    passing = (rows(1, (0, 5), x=300) + rows(1, (10, 15, 20)) + rows(1, (25,), x=20))
    assert merged(rows(0, range(0, 30, 5)), passing) == {}


def test_tracks_that_never_share_a_frame_are_kept():
    assert merged(rows(0, (0, 5, 10)), rows(1, (15, 20, 25))) == {}


def test_only_smoking_tracks_are_merged():
    assert merged(rows(0, (0, 5)), rows(1, (0, 5), smoking=False)) == {}


def test_three_way_chain_is_one_vehicle():
    """0 and 2 never meet; 1 is the same vehicle as both."""
    chain = (rows(0, (0, 5, 10)), rows(1, (5, 10, 15, 20)), rows(2, (15, 20, 25)))
    assert merged(*chain) == {1: 0, 2: 0}


def test_chain_stops_at_two_vehicles_seen_apart():
    """1 matches both 0 and 2, but 0 and 2 are visibly apart in frame 30."""
    records = (rows(0, (0, 5, 10, 30)), rows(1, (0, 5, 10, 15, 20)),
               rows(2, (15, 20)) + rows(2, (30,), x=400))
    assert merged(*records) == {1: 0}


def test_grouping_does_not_depend_on_row_order():
    records = [*rows(0, (0, 5, 10, 30)), *rows(1, (0, 5, 10, 15, 20)),
               *rows(2, (15, 20)), *rows(2, (30,), x=400)]
    assert merged(records) == merged(records[::-1]) == {1: 0}


def test_two_different_read_plates_are_two_vehicles():
    twins = (rows(0, range(5)), rows(1, range(5)))
    assert merged(*twins, reads={0: 'LEA1234', 1: 'LEB5678'}) == {}
    assert merged(*twins, reads={0: 'LEA1234', 1: 'LEA1234'}) == {1: 0}
    assert merged(*twins, reads={1: 'LEB5678'}) == {1: 0}


def test_chain_never_joins_two_different_read_plates():
    chain = (rows(0, (0, 5, 10)), rows(1, (5, 10, 15, 20)), rows(2, (15, 20, 25)))
    result = merged(*chain, reads={0: 'LEA1234', 2: 'LEB5678'})
    assert len(result) == 1, 'one link holds, the other would lose a plate'


def test_a_single_picture_is_judged_on_its_one_frame():
    twins = (rows(0, (0,)), rows(1, (0,), x=101))
    assert merged(*twins, single_frame=True) == {1: 0}
    assert merged(*twins, single_frame=False) == {}
    assert merged(rows(0, (0,)), rows(1, (0,), x=125), single_frame=True) == {}


def test_malformed_rows_are_ignored():
    broken = [{'track_index': None, 'smoke': {}}, {'track_index': 3, 'smoke': {}, 'bounding_box': None}]
    assert merged(rows(0, (0, 5)), rows(1, (0, 5)), broken) == {1: 0}


@pytest.mark.parametrize('order', [1, -1])
def test_best_plate_prefers_status_then_confidence(order):
    read = {'status': 'read', 'text': 'A', 'confidence': 0.99, 'frames_read': 1}
    surer = {'status': 'read', 'text': 'A', 'confidence': 0.999, 'frames_read': 1}
    unsure = {'status': 'uncertain', 'text': 'B', 'confidence': 0.9999, 'frames_read': 9}
    nothing = {'status': 'not_found', 'text': '', 'confidence': None, 'frames_read': 0}
    assert best_plate([nothing, unsure, read, surer][::order]) is surer
    assert best_plate([nothing, unsure][::order]) is unsure


# ---------------------------------------------------------------------------
# In the pipeline
# ---------------------------------------------------------------------------

def pickup(frames=12):
    """One moving pickup boxed as car and truck, plus a smoking bus beside it."""
    script = []
    for i in range(frames):
        frame = [detection(20 + i * 4, y=120, smoking=True, intensity=0.4),
                 detection(200, y=10, w=80, h=60, smoking=True, vehicle_type='bus')]
        if 3 <= i < 9:
            twin = detection(21 + i * 4, y=120, smoking=True, intensity=0.7,
                             severity='high', vehicle_type='truck')
            twin['confidence'] = 0.95
            frame.append(twin)
        script.append(frame)
    return script


def without_listing(result):
    """Everything that must not depend on the merge."""
    kept = {key: value for key, value in result.items()
            if key not in ('identified_vehicles', 'elapsed_seconds', 'plate_run')}
    kept['vehicles'] = [{k: v for k, v in row.items() if k != 'track_index'}
                        for row in result['vehicles']]
    return kept


def test_duplicate_is_listed_once_and_smoke_is_unchanged(monkeypatch, tmp_path, plates):
    with monkeypatch.context() as patch:
        patch.setattr(P, 'duplicate_tracks', lambda *a, **kw: {})
        before = run(patch, tmp_path, pickup(), out='before')
    after = run(monkeypatch, tmp_path, pickup(), out='after')

    assert len(before['identified_vehicles']) == 3, 'precondition: the bug'
    assert [e['track_index'] for e in after['identified_vehicles']] == [0, 1]
    assert after['total_smoke'] > 0 and after['overall_severity'] == 'high'
    assert without_listing(after) == without_listing(before)

    vehicle = after['identified_vehicles'][0]
    assert vehicle['vehicle_type'] == 'car', 'the label seen most often: 12 car, 6 truck'
    shown = after['vehicles'][vehicle['representative']]
    assert shown['confidence'] == 0.95, 'the most confident smoking row of either track'
    assert vehicle['crop_path'] == shown['crop_path']
    # Every row points at a listed vehicle: 12 car + 6 truck rows, 12 bus rows.
    tracks = [row['track_index'] for row in after['vehicles']]
    assert (tracks.count(0), tracks.count(1), len(tracks)) == (18, 12, 30)


def test_plate_read_on_the_merged_track_is_kept(monkeypatch, tmp_path, plates):
    plates.results = [plate_result('unreadable'), plate_result('not_found'), plate_result('read')]
    result = run(monkeypatch, tmp_path, pickup())

    first = result['identified_vehicles'][0]
    assert first['track_index'] == 0
    assert first['plate']['status'] == 'read' and first['plate']['text'] == 'LEA1234'
    assert (tmp_path / 'out' / first['plate']['image_path']).is_file()
    assert len(plate_files(tmp_path)) == 1, 'the unused plate image is removed'


def test_different_plates_keep_both_vehicles(monkeypatch, tmp_path, plates):
    plates.results = [plate_result(), plate_result('not_found'), plate_result(text='LEB5678')]
    result = run(monkeypatch, tmp_path, pickup())
    assert [e['plate']['text'] for e in result['identified_vehicles']] == ['LEA1234', '', 'LEB5678']


def test_merge_does_not_need_plate_reading(monkeypatch, tmp_path, plates):
    result = run(monkeypatch, tmp_path, pickup(), config=MLConfig(plate_enabled=False))
    assert [e['plate']['status'] for e in result['identified_vehicles']] == ['skipped', 'skipped']


def test_no_alarm_leaves_the_tracks_alone(monkeypatch, tmp_path, plates):
    script = [[detection(60, smoking=i == 0), detection(61, smoking=i == 0, vehicle_type='truck')]
              for i in range(8)]
    result = run(monkeypatch, tmp_path, script)
    assert result['overall_severity'] == 'none'
    assert len(result['identified_vehicles']) == 2


def test_photo_with_a_double_box_lists_one_vehicle(monkeypatch, tmp_path, plates):
    picture = [[detection(60, smoking=True), detection(61, smoking=True, vehicle_type='truck'),
                detection(200, y=10, smoking=True)]]
    result = run(monkeypatch, tmp_path, picture, kind='image')
    assert [e['track_index'] for e in result['identified_vehicles']] == [0, 2]
    assert result['total_smoke'] == 3, 'the smoke regions themselves are untouched'


# ---------------------------------------------------------------------------
# An error in the merge never fails the analysis
# ---------------------------------------------------------------------------

class RefusesRelabel(dict):
    """A row that cannot be given another track."""

    def __setitem__(self, key, value):
        if key == 'track_index' and value != self['track_index']:
            raise RuntimeError(f'broken row, plate {SECRET_PLATE}')
        super().__setitem__(key, value)


def break_rule(patch):
    def broken(*args, **kwargs):
        raise RuntimeError(f'broken rule, plate {SECRET_PLATE}')
    patch.setattr(P, 'duplicate_tracks', broken)


def break_entry(patch):
    real = P._list_duplicates_once

    def wrapped(*args, **kwargs):
        def broken(*a, **kw):
            raise RuntimeError(f'broken entry, plate {SECRET_PLATE}')
        with patch.context() as inner:
            inner.setattr(P, '_identified_vehicle', broken)
            return real(*args, **kwargs)
    patch.setattr(P, '_list_duplicates_once', wrapped)


def break_last_relabel(patch):
    real = P._list_duplicates_once

    def wrapped(records, *args, **kwargs):
        last = max(i for i, row in enumerate(records) if row['track_index'] == 2)
        records[last] = RefusesRelabel(records[last])
        return real(records, *args, **kwargs)
    patch.setattr(P, '_list_duplicates_once', wrapped)


@pytest.mark.parametrize('break_it', [break_rule, break_entry, break_last_relabel],
                         ids=['early', 'building-the-entry', 'late-relabelling'])
def test_error_in_the_merge_keeps_the_unmerged_result(monkeypatch, tmp_path, plates, caplog, break_it):
    readings = [plate_result('unreadable'), plate_result('not_found'), plate_result('read')]
    with monkeypatch.context() as patch:
        patch.setattr(P, 'duplicate_tracks', lambda *a, **kw: {})
        plates.results = list(readings)
        unmerged = run(patch, tmp_path, pickup(), out='unmerged')
    plates.results = list(readings)
    caplog.clear()
    with monkeypatch.context() as patch:
        break_it(patch)
        result = run(patch, tmp_path, pickup(), out='failed')

    assert result['vehicles'] == unmerged['vehicles'], 'no row is half-relabelled'
    assert result['identified_vehicles'] == unmerged['identified_vehicles']
    assert len(result['identified_vehicles']) == 3
    assert without_listing(result) == without_listing(unmerged)
    for entry in result['identified_vehicles']:
        for path in (entry['crop_path'], entry['plate']['image_path']):
            assert path is None or (tmp_path / 'failed' / path).is_file()
    assert len(plate_files(tmp_path, 'failed')) == 2

    logged = [r for r in caplog.records if 'duplicate vehicles' in r.getMessage()]
    assert len(logged) == 1
    text = logged[0].getMessage()
    assert 'RuntimeError' in text and 'Traceback' in text and '_merge_duplicates' in text
    assert SECRET_PLATE not in caplog.text


def test_failed_image_cleanup_keeps_the_merged_result(monkeypatch, tmp_path, plates):
    """Cleanup comes last: the merge is complete, only a stray file stays."""
    plates.results = [plate_result('unreadable'), plate_result('not_found'), plate_result('read')]

    def broken(*args, **kwargs):
        raise RuntimeError('cannot delete')
    monkeypatch.setattr(P, '_unlink_artifact', broken)
    result = run(monkeypatch, tmp_path, pickup())
    assert [e['track_index'] for e in result['identified_vehicles']] == [0, 1]
    assert {row['track_index'] for row in result['vehicles']} == {0, 1}
    assert (tmp_path / 'out' / result['identified_vehicles'][0]['plate']['image_path']).is_file()


def test_uncertain_plates_do_not_block_a_merge(monkeypatch, tmp_path, plates):
    plates.results = [plate_result('uncertain', confidence=0.5), plate_result('not_found'),
                      plate_result('uncertain', text='LEB5678', confidence=0.8)]
    result = run(monkeypatch, tmp_path, pickup())
    assert [e['plate']['text'] for e in result['identified_vehicles']] == ['LEB5678', '']


# ---------------------------------------------------------------------------
# Saved results, API, history and PDF agree
# ---------------------------------------------------------------------------

@pytest.mark.django_db
def test_every_screen_shows_the_merged_vehicle(monkeypatch, tmp_path, plates, auth_client,
                                               media, fake_mlcore):
    plates.results = [plate_result('not_found'), plate_result('not_found'), plate_result('read')]
    result = run(monkeypatch, tmp_path, pickup())
    fake_mlcore.pipeline.result_factory = lambda: copy.deepcopy(result)

    analysis_id = analyze(auth_client, media).json()['analysis_id']
    analysis = AnalysisResult.objects.get(pk=analysis_id)
    assert analysis.status == STATUS_DONE
    assert analysis.plate_counts == {'read': 1, 'not_found': 1}
    assert analysis.overall_severity == 'high'
    assert (analysis.total_vehicles, analysis.total_smoke) == (30, 30)

    detail = auth_client.get(f'/api/analysis/{analysis_id}').json()
    listed = [v for v in detail['identified_vehicles'] if v['has_smoke']]
    assert [(v['vehicle_type'], v['detections'], v['plate']['text']) for v in listed] == [
        ('car', 18, 'LEA1234'), ('bus', 12, '')]
    assert {row['identified_vehicle_id'] for row in detail['vehicles']} == {v['id'] for v in listed}

    history = auth_client.get('/api/history').json()['results'][0]
    assert [p['display'] for p in history['plates']] == ['LEA-1234']

    analysis.end_time = timezone.now()
    text = _report_text(analysis)
    section = text[text.index('Identified vehicles'):]
    assert section.count('LEA-1234') == 1
    assert section.count('No plate found') == 1

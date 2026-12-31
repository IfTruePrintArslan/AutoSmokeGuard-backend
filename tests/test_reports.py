"""
Tests for the reports API (UC-07): ``reports.services.generate_report_for_
analysis`` plus the ``GET /api/report/{id}``, ``GET /api/download-report/
{id}`` and ``GET /api/reports`` endpoints.

Fixtures build an ``AnalysisResult`` (with ``DetectedVehicle``/``SmokeRegion``
children) directly through the ORM — the ML pipeline is out of scope here,
only the report built from its *output* is under test. Test names carry the
project's TC ids where the task brief assigns one (``TC-10``..``TC-13``); the
rest cover force-regeneration semantics, ownership, edge cases and the UC-07
30-second NFR.
"""
import base64
import os
import re
import subprocess
import sys
import time
import uuid
import zlib
import zoneinfo
from datetime import datetime, timezone as dt_timezone
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from django.core.files.uploadedfile import SimpleUploadedFile
from django.utils import timezone
from PIL import Image
from reportlab.pdfbase import pdfmetrics
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from analysis.models import (
    REPORT_FAILED,
    REPORT_GENERATING,
    REPORT_PENDING,
    REPORT_READY,
    STATUS_DONE,
    STATUS_RUNNING,
    AnalysisResult,
    DetectedVehicle,
    SmokeRegion,
    default_severity_counts,
)
from common.storage import analysis_artifact_dir, from_media_relative
from reports import pdf as report_pdf
from reports import report_timezone
from reports import services as reports_services
from reports.models import GeneratedReport
from reports.services import ReportNotReady, generate_report_for_analysis
from uploads.models import UploadedMedia

from .conftest import make_jpeg_bytes, make_mp4_bytes

REPORT_URL = '/api/report/{}'
DOWNLOAD_URL = '/api/download-report/{}'
LIST_URL = '/api/reports'

VEHICLE_TYPES = ('car', 'truck', 'bus', 'motorcycle')
SEVERITIES = ('low', 'moderate', 'high')


# ---------------------------------------------------------------------------
# A minimal, dependency-free PDF text extractor.
#
# The rest of this file's own words are "no pypdf installed, so this asserts
# on raw bytes" (see TestPdfStructure below) -- true, and still the reason
# every other test here never looks past page/byte counts. Proving that a
# *character* survives the renderer needs more than that, and pulling in a
# PDF-parsing dependency just for a test is not a reason to change what
# reports/pdf.py takes as a hard runtime dependency.
#
# So this walks exactly what ``reportlab`` is observed to emit: objects
# delimited by ``obj``/``endobj``, streams filtered through some combination
# of ``/ASCII85Decode`` and ``/FlateDecode`` (both handled by the stdlib --
# ``base64``/``zlib``), literal strings on ``Tj``/``TJ`` operators, and two
# kinds of font: the built-in Helvetica/Times faces (``/WinAnsiEncoding``,
# decodable with the stdlib ``cp1252`` codec, which is a superset-compatible
# match), the embedded DejaVu TrueType faces (an explicit ``/ToUnicode``
# CMap, parsed directly off its ``beginbfchar``/``endbfchar`` pairs -- the
# same mechanism a real PDF viewer's "copy text" or a tool like ``pdftotext``
# ultimately relies on), and the built-in CJK CID faces (``/Type0`` fonts on
# a predefined ``Uni*-UCS2-H`` CMap, whose string bytes are UTF-16BE code
# units). It is not a general PDF parser and does not need to be: it only
# has to read back what this one module writes.
# ---------------------------------------------------------------------------

_PDF_OBJECT_RE = re.compile(rb'(\d+)\s+0\s+obj(.*?)endobj', re.S)
_FONT_NAME_RE = re.compile(rb'/Name\s*/([A-Za-z0-9+]+)')
_UCS2_ENCODING_RE = re.compile(rb'/Encoding\s*/Uni[A-Za-z]+-UCS2-H')
#: Marker in ``font_tables`` for a two-byte (UTF-16BE) CID font.
_UCS2_FONT = object()
_TOUNICODE_REF_RE = re.compile(rb'/ToUnicode\s+(\d+)\s+0\s+R')
_BFCHAR_RE = re.compile(rb'<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>')
_TEXT_TOKEN_RE = re.compile(
    rb'/(?P<font>[A-Za-z0-9+]+)\s+[-\d.]+\s+Tf'
    rb'|\((?P<lit>(?:[^()\\]|\\.)*)\)\s*Tj'
    rb'|\[(?P<arr>(?:[^\[\]]|\\.)*)\]\s*TJ',
    re.S,
)


def _pdf_split_object(body):
    """``(header, raw_stream_bytes_or_None)`` for one ``obj ... endobj`` body."""
    idx = body.find(b'stream')
    if idx == -1:
        return body, None
    header = body[:idx]
    rest = body[idx + len(b'stream'):]
    if rest[:2] == b'\r\n':
        rest = rest[2:]
    elif rest[:1] == b'\n':
        rest = rest[1:]
    end = rest.rfind(b'endstream')
    return header, (rest[:end] if end != -1 else rest)


def _pdf_decode_stream(header, raw):
    if raw is None:
        return None
    raw = raw.rstrip(b'\r\n')
    if b'ASCII85Decode' in header:
        if raw.endswith(b'~>'):
            raw = raw[:-2]
        try:
            raw = base64.a85decode(raw, adobe=False)
        except ValueError:
            return None
    if b'FlateDecode' in header:
        try:
            raw = zlib.decompress(raw)
        except zlib.error:
            return None
    return raw


def _pdf_decode_literal(lit):
    """A PDF literal string's bytes (``\\ddd``/``\\n`` etc. escapes undone)."""
    out = bytearray()
    i = 0
    while i < len(lit):
        byte = lit[i]
        if byte == 0x5c and i + 1 < len(lit):  # backslash
            octal = re.match(rb'^[0-7]{1,3}', lit[i + 1:i + 4])
            if octal:
                out.append(int(octal.group(0), 8) & 0xFF)
                i += 1 + len(octal.group(0))
                continue
            out.append({0x6e: 0x0a, 0x72: 0x0d, 0x74: 0x09,
                        0x62: 0x08, 0x66: 0x0c}.get(lit[i + 1], lit[i + 1]))
            i += 2
            continue
        out.append(byte)
        i += 1
    return bytes(out)


def extract_pdf_text(pdf_bytes):
    """
    Reconstruct the visible text of a ``reports.pdf``-generated PDF, in the
    logical (drawing) order the renderer emitted it -- i.e. *not* re-ordered
    for right-to-left display the way a viewer would. Good enough to prove a
    value survived the renderer; see the section banner above for scope.
    """
    objects = {}
    for match in _PDF_OBJECT_RE.finditer(pdf_bytes):
        header, raw = _pdf_split_object(match.group(2))
        objects[int(match.group(1))] = (header, _pdf_decode_stream(header, raw))

    font_tables = {}
    for header, dec in objects.values():
        if b'/Type /Font' not in header and b'/Type/Font' not in header:
            continue
        name_match = _FONT_NAME_RE.search(header)
        if not name_match:
            continue
        name = name_match.group(1).decode('ascii')
        touc_match = _TOUNICODE_REF_RE.search(header)
        if touc_match:
            cmap_bytes = objects.get(int(touc_match.group(1)), (None, None))[1]
            table = {}
            if cmap_bytes:
                for code_hex, uni_hex in _BFCHAR_RE.findall(cmap_bytes):
                    codepoint = int(uni_hex, 16)
                    if codepoint:
                        table[int(code_hex, 16)] = codepoint
            font_tables[name] = table
        elif b'/Type0' in header and _UCS2_ENCODING_RE.search(header):
            font_tables[name] = _UCS2_FONT
        elif b'WinAnsiEncoding' in header:
            font_tables[name] = {
                code: ord(bytes([code]).decode('cp1252', errors='replace'))
                for code in range(256)
            }

    chars = []
    for _num, (_header, dec) in sorted(objects.items()):  # deterministic order
        if dec is None or b'Tf' not in dec or (b'Tj' not in dec and b'TJ' not in dec):
            continue
        current_font = None
        for token in _TEXT_TOKEN_RE.finditer(dec):
            if token.group('font') is not None:
                current_font = token.group('font').decode('ascii')
                continue
            table = font_tables.get(current_font, {})
            literals = (
                [token.group('lit')] if token.group('lit') is not None else
                [m.group(0)[1:-1] for m in re.finditer(rb'\((?:[^()\\]|\\.)*\)', token.group('arr'))]
            )
            for lit in literals:
                if table is _UCS2_FONT:
                    chars.append(_pdf_decode_literal(lit).decode('utf-16-be', errors='replace'))
                    continue
                for byte in _pdf_decode_literal(lit):
                    codepoint = table.get(byte)
                    if codepoint:
                        chars.append(chr(codepoint))
        chars.append('\n')
    return ''.join(chars)


# ---------------------------------------------------------------------------
# Fixture builders — real ORM rows, no ML pipeline involved.
# ---------------------------------------------------------------------------

def _make_media(user, filename='clip.mp4', kind='video'):
    """A genuine ``UploadedMedia`` row, with a real (small) file on disk."""
    if kind == 'video':
        data = make_mp4_bytes()
        upload = SimpleUploadedFile(filename, data, content_type='video/mp4')
        return UploadedMedia.objects.create(
            user=user, filename=filename, format='mp4', media_type='video',
            size_bytes=len(data), file=upload, width=1280, height=720,
            duration_seconds=12.5,
        )
    data = make_jpeg_bytes()
    upload = SimpleUploadedFile(filename, data, content_type='image/jpeg')
    return UploadedMedia.objects.create(
        user=user, filename=filename, format='jpg', media_type='image',
        size_bytes=len(data), file=upload, width=1280, height=720,
    )


def _make_analysis(user, media=None, status=STATUS_DONE, **overrides):
    """A bare ``AnalysisResult`` — no vehicles yet, see :func:`_populate_vehicles`."""
    media = media or _make_media(user)
    now = timezone.now()
    defaults = dict(
        media=media, user=user, status=status,
        progress=100 if status == STATUS_DONE else 40,
        stage='' if status == STATUS_DONE else 'segmenting frames',
        start_time=now, end_time=now if status == STATUS_DONE else None,
        total_vehicles=0, total_smoke=0, frames_processed=1,
        avg_confidence=0.0, overall_severity='',
        severity_counts=default_severity_counts(),
        settings_snapshot={
            'confidence_threshold': 0.35, 'smoke_mask_threshold': 0.5,
            'severity_low_max': 0.33, 'severity_moderate_max': 0.66,
            'frame_sample_rate': 5, 'max_video_seconds': 300,
        },
    )
    defaults.update(overrides)
    return AnalysisResult.objects.create(**defaults)


def _add_vehicle(analysis, vehicle_type='car', confidence=0.9, frame_number=1,
                  timestamp=1.0, smoke=None):
    vehicle = DetectedVehicle.objects.create(
        analysis=analysis, vehicle_type=vehicle_type,
        bounding_box={'x': 10, 'y': 10, 'w': 100, 'h': 80},
        confidence=confidence, frame_number=frame_number,
        timestamp_seconds=timestamp,
    )
    if smoke is not None:
        SmokeRegion.objects.create(vehicle=vehicle, **smoke)
    return vehicle


def _populate_vehicles(analysis, count, with_smoke=True):
    """Add *count* vehicles (roughly half smoking, cycling through severities)."""
    counts = {'low': 0, 'moderate': 0, 'high': 0}
    for i in range(count):
        smoke = None
        if with_smoke and i % 2 == 0:
            severity = SEVERITIES[i % 3]
            smoke = dict(
                intensity=round(0.2 + (i % 3) * 0.3, 3), severity=severity,
                confidence=0.8, area_ratio=round(0.1 + 0.01 * i, 3),
                opacity=0.5, mask_path='',
            )
            counts[severity] += 1
        _add_vehicle(
            analysis, vehicle_type=VEHICLE_TYPES[i % len(VEHICLE_TYPES)],
            confidence=round(0.5 + (i % 5) * 0.09, 3),
            frame_number=i, timestamp=float(i), smoke=smoke,
        )

    analysis.total_vehicles = count
    analysis.total_smoke = sum(counts.values())
    analysis.severity_counts = counts
    if counts['high']:
        analysis.overall_severity = 'high'
    elif counts['moderate']:
        analysis.overall_severity = 'moderate'
    elif counts['low']:
        analysis.overall_severity = 'low'
    analysis.avg_confidence = 0.8
    analysis.frames_processed = max(count, 1)
    analysis.save()
    return counts


def _write_frame(analysis, frame_number, size=(640, 480), colour=(80, 120, 160)):
    """A real, decodable annotated frame under ``analyses/<id>/frames/``."""
    frames_dir = analysis_artifact_dir(analysis.analysis_id, 'frames')
    path = frames_dir / f'frame_{frame_number:06d}.jpg'
    Image.new('RGB', size, colour).save(path, format='JPEG')
    return path


# ===========================================================================
# TC-10 — a report for an analysis that is not done yet
# ===========================================================================

@pytest.mark.django_db
class TestTC10ReportNotReady:

    def test_generate_report_raises_for_running_analysis(self, auth_client):
        analysis = _make_analysis(auth_client.user, status=STATUS_RUNNING, end_time=None)

        with pytest.raises(ReportNotReady) as exc_info:
            generate_report_for_analysis(analysis)

        assert 'not ready' in str(exc_info.value).lower()
        assert not GeneratedReport.objects.filter(analysis=analysis).exists()

    def test_download_surfaces_409_report_not_ready(self, auth_client):
        """
        The download endpoint regenerates a report whose file has gone
        missing from disk. If the underlying analysis has since regressed out
        of 'done' (a race in principle, exercised directly here), that
        regeneration attempt must surface the same 409 envelope, not a 500.
        """
        analysis = _make_analysis(auth_client.user, status=STATUS_DONE)
        report = generate_report_for_analysis(analysis)
        from_media_relative(report.report_path).unlink()
        AnalysisResult.objects.filter(pk=analysis.pk).update(
            status=STATUS_RUNNING, end_time=None,
        )

        response = auth_client.get(DOWNLOAD_URL.format(report.report_id))

        assert response.status_code == 409
        assert response.data['code'] == 'report_not_ready'
        assert 'not ready' in response.data['detail'].lower()


# ===========================================================================
# TC-11 — generate_report_for_analysis produces a real file and row
# ===========================================================================

@pytest.mark.django_db
class TestTC11GenerateReport:

    def test_produces_file_on_disk_and_a_populated_row(self, auth_client):
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 5)

        report = generate_report_for_analysis(analysis)

        assert isinstance(report, GeneratedReport)
        assert report.analysis_id == analysis.analysis_id
        assert report.page_count > 0
        assert report.file_size_bytes > 0

        absolute = from_media_relative(report.report_path)
        assert absolute.is_file()
        assert absolute.stat().st_size == report.file_size_bytes
        assert absolute.read_bytes()[:4] == b'%PDF'


# ===========================================================================
# TC-12 — GET /api/download-report/{id}
# ===========================================================================

@pytest.mark.django_db
class TestTC12Download:

    def test_download_ok(self, auth_client):
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 3)
        report = generate_report_for_analysis(analysis)

        response = auth_client.get(DOWNLOAD_URL.format(report.report_id))

        assert response.status_code == 200
        assert response['Content-Type'] == 'application/pdf'
        assert 'attachment' in response['Content-Disposition']
        assert f'{str(report.report_id)[:8]}' in response['Content-Disposition']

        body = b''.join(response.streaming_content)
        assert body[:4] == b'%PDF'

    def test_download_exposes_content_disposition_to_cross_origin_spa(self, auth_client):
        """The SPA runs on another origin in dev; the browser hides any
        response header not listed in Access-Control-Expose-Headers."""
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 1)
        report = generate_report_for_analysis(analysis)

        response = auth_client.get(
            DOWNLOAD_URL.format(report.report_id),
            HTTP_ORIGIN='http://127.0.0.1:5173',
        )

        assert response.status_code == 200
        exposed = [
            h.strip().lower()
            for h in response['Access-Control-Expose-Headers'].split(',')
        ]
        assert 'content-disposition' in exposed


# ===========================================================================
# TC-13 — unknown report id
# ===========================================================================

@pytest.mark.django_db
class TestTC13UnknownReport:

    def test_unknown_id_json_404(self, auth_client):
        response = auth_client.get(REPORT_URL.format(uuid.uuid4()))

        assert response.status_code == 404
        assert response.data['code'] == 'report_not_found'

    def test_unknown_id_download_404(self, auth_client):
        response = auth_client.get(DOWNLOAD_URL.format(uuid.uuid4()))

        assert response.status_code == 404
        assert response.data['code'] == 'report_not_found'


# ===========================================================================
# Ownership — another user's report is invisible; an admin can see everything.
# ===========================================================================

@pytest.mark.django_db
class TestOwnership:

    def test_other_users_report_is_404_for_json_and_download(self, auth_client, user_factory):
        owner = user_factory()
        analysis = _make_analysis(owner)
        report = generate_report_for_analysis(analysis)

        json_response = auth_client.get(REPORT_URL.format(report.report_id))
        download_response = auth_client.get(DOWNLOAD_URL.format(report.report_id))

        assert json_response.status_code == 404
        assert json_response.data['code'] == 'report_not_found'
        assert download_response.status_code == 404
        assert download_response.data['code'] == 'report_not_found'

    def test_admin_can_fetch_another_users_report(self, admin_client, user_factory):
        owner = user_factory()
        analysis = _make_analysis(owner)
        _populate_vehicles(analysis, 2)
        report = generate_report_for_analysis(analysis)

        response = admin_client.get(REPORT_URL.format(report.report_id))

        assert response.status_code == 200
        assert response.data['report_id'] == str(report.report_id)
        assert response.data['analysis']['analysis_id'] == str(analysis.analysis_id)

    def test_admin_can_download_another_users_report(self, admin_client, user_factory):
        owner = user_factory()
        analysis = _make_analysis(owner)
        report = generate_report_for_analysis(analysis)

        response = admin_client.get(DOWNLOAD_URL.format(report.report_id))

        assert response.status_code == 200


# ===========================================================================
# force=True / force=False semantics
# ===========================================================================

@pytest.mark.django_db
class TestForceRegeneration:

    def test_force_false_returns_existing_row_unchanged(self, auth_client):
        analysis = _make_analysis(auth_client.user)
        first = generate_report_for_analysis(analysis)
        first_path = from_media_relative(first.report_path)
        first_mtime = first_path.stat().st_mtime

        second = generate_report_for_analysis(analysis, force=False)

        assert second.report_id == first.report_id
        assert first_path.stat().st_mtime == first_mtime

    def test_force_true_regenerates_and_replaces_the_file(self, auth_client):
        analysis = _make_analysis(auth_client.user)
        first = generate_report_for_analysis(analysis)
        first_bytes = from_media_relative(first.report_path).read_bytes()

        _populate_vehicles(analysis, 4)
        second = generate_report_for_analysis(analysis, force=True)
        second_bytes = from_media_relative(second.report_path).read_bytes()

        assert second.report_id == first.report_id  # same row, same on-disk path
        assert second_bytes != first_bytes
        assert GeneratedReport.objects.filter(analysis=analysis).count() == 1


# ===========================================================================
# Edge cases that must not crash
# ===========================================================================

@pytest.mark.django_db
class TestEdgeCases:

    def test_zero_vehicles_still_produces_a_valid_pdf(self, auth_client):
        analysis = _make_analysis(auth_client.user)  # no vehicles added

        report = generate_report_for_analysis(analysis)
        raw = from_media_relative(report.report_path).read_bytes()

        assert raw.startswith(b'%PDF-')
        assert raw.rstrip().endswith(b'%%EOF')
        assert report.page_count >= 1

    def test_vehicles_without_smoke_do_not_crash(self, auth_client):
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 4, with_smoke=False)

        report = generate_report_for_analysis(analysis)

        assert report.page_count > 0
        assert analysis.total_smoke == 0

    def test_missing_annotated_frames_directory_is_skipped(self, auth_client):
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 3)
        # No analyses/<id>/frames/ directory is ever created on disk.

        report = generate_report_for_analysis(analysis)

        assert report.page_count > 0

    def test_corrupt_frame_file_is_skipped_gracefully(self, auth_client):
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 2)
        frames_dir = analysis_artifact_dir(analysis.analysis_id, 'frames')
        (frames_dir / 'frame_000001.jpg').write_bytes(b'not actually a jpeg')
        _write_frame(analysis, 2)  # one genuine frame alongside the corrupt one

        report = generate_report_for_analysis(analysis)

        assert report.page_count > 0

    def test_missing_preview_image_is_skipped(self, auth_client):
        analysis = _make_analysis(auth_client.user, preview_path='analyses/does-not-exist/preview.jpg')
        _populate_vehicles(analysis, 1)

        report = generate_report_for_analysis(analysis)

        assert report.page_count > 0

    def test_extremely_long_filename_does_not_crash(self, auth_client):
        # 255 characters: the longest name the column holds, and the longest
        # an upload can ever produce (Django's UploadedFile truncates client
        # names to 255; see test_uploads' long-filename test).  It used to be
        # 304, which only SQLite — which ignores VARCHAR lengths — accepted;
        # PostgreSQL rejects the INSERT, a row the app can never create.
        long_name = ('x' * 251) + '.jpg'
        assert len(long_name) == UploadedMedia._meta.get_field('filename').max_length
        media = _make_media(auth_client.user, filename=long_name, kind='image')
        analysis = _make_analysis(auth_client.user, media=media)
        _populate_vehicles(analysis, 1)

        report = generate_report_for_analysis(analysis)

        assert report.page_count > 0

    def test_prefers_the_worker_stashed_runtime_metadata(self, auth_client):
        """
        When the analysis worker has stashed device/segmenter_mode/annotated
        frames under settings_snapshot['_runtime'] (see analysis.services
        .RUNTIME_KEY), the report should use that authoritative, per-run data
        rather than guessing the current render-time device.
        """
        media = _make_media(auth_client.user, kind='video')
        analysis = _make_analysis(auth_client.user, media=media)
        _populate_vehicles(analysis, 2)
        frame_path = _write_frame(analysis, 0)
        relative_frame = str(
            Path('analyses') / str(analysis.analysis_id) / 'frames' / frame_path.name
        )
        snapshot = dict(analysis.settings_snapshot)
        snapshot['_runtime'] = {
            'device': 'mps', 'segmenter_mode': 'unet',
            'annotated_frames': [relative_frame],
        }
        analysis.settings_snapshot = snapshot
        analysis.save(update_fields=['settings_snapshot'])

        report = generate_report_for_analysis(analysis)

        assert report.page_count > 0

    def test_deleted_pdf_is_regenerated_on_download(self, auth_client):
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 2)
        report = generate_report_for_analysis(analysis)
        absolute = from_media_relative(report.report_path)
        absolute.unlink()
        assert not absolute.is_file()

        response = auth_client.get(DOWNLOAD_URL.format(report.report_id))

        assert response.status_code == 200
        assert absolute.is_file()
        body = b''.join(response.streaming_content)
        assert body[:4] == b'%PDF'


# ===========================================================================
# NFR — a report must be produced within 30 seconds (UC-07).
# ===========================================================================

@pytest.mark.django_db
class TestNFRTiming:

    def test_thirty_vehicles_six_frames_within_budget(self, auth_client):
        media = _make_media(auth_client.user, kind='video')
        analysis = _make_analysis(auth_client.user, media=media)
        _populate_vehicles(analysis, 30)
        for i in range(6):
            _write_frame(analysis, i)

        started = time.monotonic()
        report = generate_report_for_analysis(analysis)
        elapsed = time.monotonic() - started

        print(f'\n[NFR] report for 30 vehicles / 6 frames took {elapsed:.2f}s '
              f'({report.page_count} pages, {report.file_size_bytes} bytes)')

        assert elapsed < 30
        assert report.page_count > 0


# ===========================================================================
# Structural parse-back — no pypdf installed, so this asserts on raw bytes.
# ===========================================================================

@pytest.mark.django_db
class TestPdfStructure:

    def test_page_count_matches_raw_page_object_count(self, auth_client):
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 60)  # enough rows to force a page break

        report = generate_report_for_analysis(analysis)
        raw = from_media_relative(report.report_path).read_bytes()

        assert raw.startswith(b'%PDF-')
        assert b'/Type /Page' in raw
        assert raw.rstrip().endswith(b'%%EOF')

        # '/Type /Page' is a substring of the single '/Type /Pages' container
        # object too, so it is subtracted out to get the real page count.
        page_objects = raw.count(b'/Type /Page') - raw.count(b'/Type /Pages')
        assert page_objects == report.page_count
        assert report.page_count > 1  # 60 detection rows must have paginated


# ===========================================================================
# The 200-row detection cap — never exercised by any test above, all of
# which stay at <=60 vehicles.
# ===========================================================================

@pytest.mark.django_db
class TestDetectionRowCap:

    def test_over_200_vehicles_are_capped_with_a_correct_remainder_message(self, auth_client):
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 215)  # 15 over the MAX_DETECTION_ROWS cap

        report = generate_report_for_analysis(analysis)
        text = extract_pdf_text(from_media_relative(report.report_path).read_bytes())

        note = ('Showing the first 200 of 215 detections — '
                'full data in the AutoSmokeGuard web app / API.')
        assert note in text
        # Stated before the table, not after its last row several pages on.
        assert text.index(note) < text.index('Timestamp')
        # Exactly one note -- not one per page the table spills onto.
        assert text.count('Showing the first') == 1
        assert report.page_count > 1

    def test_exactly_200_vehicles_shows_no_remainder_message(self, auth_client):
        """No-change guard: the cap's edge is '> 200', not '>= 200'."""
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 200)

        report = generate_report_for_analysis(analysis)
        text = extract_pdf_text(from_media_relative(report.report_path).read_bytes())

        assert 'Showing the first' not in text


# ===========================================================================
# Layout: long filenames wrap at their own break points, never mid-word.
# ===========================================================================

def _filename_cell():
    """``(style, width, measure)`` of the summary's 'Source file' value cell."""
    style = report_pdf._styles()['kv_value_unicode']
    width = report_pdf.CONTENT_WIDTH / 4.0 - 2 * report_pdf._KV_CELL_PADDING
    return style, width, lambda s: pdfmetrics.stringWidth(s, style.fontName, style.fontSize)


class TestFilenameWrapping:

    def test_the_reported_filename_breaks_after_an_underscore_not_mid_word(self):
        style, width, _measure = _filename_cell()
        markup = report_pdf._truncate(
            'sample_truck_smoking.mp4', fontname=style.fontName,
            font_size=style.fontSize, max_width=width,
        )
        assert markup == 'sample_truck_<br/>smoking.mp4'

    @pytest.mark.parametrize('name', [
        'sample_truck_smoking.mp4',
        'clip.mp4',
        'a_very_long-file.name_for-testing_the-wrapping_behaviour.mp4',
        'dashcam 2026-11-28 morning commute.mp4',
        'x' * 60 + '.mp4',            # no break point at all: split by character
        'ÜNICODE_ファイル_名前.jpg',
    ])
    def test_every_line_fits_and_nothing_is_lost(self, name):
        _style, width, measure = _filename_cell()
        lines = report_pdf._break_lines(name, width, measure)

        assert ''.join(lines) == name
        assert all(measure(line) <= width for line in lines)
        for line in lines[:-1]:
            # Each line ends at a break point, unless the segment it ends in
            # was too wide for any line on its own.
            segment = re.split(r'[_\-./\\ ]', line)[-1]
            assert line[-1] in report_pdf._FILENAME_BREAK_AFTER or measure(segment) > width * 0.9

    def test_reportlab_keeps_the_prewrapped_lines_as_they_are(self):
        style, width, _measure = _filename_cell()
        markup = report_pdf._truncate(
            'a_very_long-file.name_for-testing.mp4', fontname=style.fontName,
            font_size=style.fontSize, max_width=width,
        )
        _w, height = Paragraph(markup, style).wrap(width, 1000)
        assert height == pytest.approx(style.leading * (markup.count('<br/>') + 1))

    def test_markup_characters_are_escaped_inside_the_wrapped_value(self):
        style, width, _measure = _filename_cell()
        markup = report_pdf._truncate(
            'a&b_<i>x</i>_smoking_truck.mp4', fontname=style.fontName,
            font_size=style.fontSize, max_width=width,
        )
        assert '<i>' not in markup
        assert '&amp;' in markup and '&lt;i&gt;' in markup


# ===========================================================================
# Layout: a section heading must never be the last thing on a page.
# ===========================================================================

class _PageRecordingDoc(SimpleDocTemplate):
    """Records ``(page, flowable)`` for every flowable as it is drawn."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.placed = []

    def afterFlowable(self, flowable):
        self.placed.append((self.page, flowable))


def _heading_and_next_pages(build_section, title, filler):
    """
    Lay out *build_section()* below a *filler*-point spacer and return the
    page the *title* heading landed on and the page of the first real
    content drawn after it.
    """
    doc = _PageRecordingDoc(
        BytesIO(), pagesize=report_pdf.PAGE_SIZE,
        leftMargin=report_pdf.MARGIN, rightMargin=report_pdf.MARGIN,
        topMargin=report_pdf.MARGIN, bottomMargin=report_pdf.MARGIN,
    )
    doc.build([Spacer(1, filler)] + build_section())
    placed = doc.placed
    index = next(
        i for i, (_page, f) in enumerate(placed)
        if isinstance(f, Paragraph) and f.getPlainText() == title
    )
    following = next(
        page for page, f in placed[index + 1:] if not isinstance(f, Spacer)
    )
    return placed[index][0], following


#: Filler heights sweeping the bottom of page 1 in 8pt steps, from "plenty
#: of room" down to "not even the heading fits" (the frame is ~728pt tall).
_FILLERS = range(440, 728, 8)


@pytest.mark.django_db
class TestHeadingsNeverEndAPage:

    def test_annotated_evidence_heading_stays_with_the_first_frames(self, auth_client):
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 4)
        for frame_number in range(4):
            _write_frame(analysis, frame_number)

        for filler in _FILLERS:
            heading_page, content_page = _heading_and_next_pages(
                lambda: report_pdf._evidence_section(analysis), 'Annotated Evidence', filler,
            )
            assert heading_page == content_page, f'orphaned with a {filler}pt filler'

    def test_detections_heading_stays_with_the_table(self, auth_client):
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 40)

        for filler in _FILLERS:
            heading_page, content_page = _heading_and_next_pages(
                lambda: report_pdf._detections_section(analysis), 'Detections', filler,
            )
            assert heading_page == content_page, f'orphaned with a {filler}pt filler'

    def test_methodology_heading_stays_with_its_table(self, auth_client):
        analysis = _make_analysis(auth_client.user)

        for filler in _FILLERS:
            heading_page, content_page = _heading_and_next_pages(
                lambda: report_pdf._methodology_section(analysis), 'Methodology & Thresholds', filler,
            )
            assert heading_page == content_page, f'orphaned with a {filler}pt filler'


# ===========================================================================
# Layout: every wall-clock timestamp names its time zone.
# ===========================================================================

_INSTANT = datetime(2026, 11, 28, 2, 14, 11, tzinfo=dt_timezone.utc)


class TestTimestampsAreZoneLabelled:
    """Same shape as the web page ("Nov 28, 2026, 07:14"), plus the zone."""

    def test_utc_is_labelled(self, settings):
        settings.ASG_REPORT_TIME_ZONE = 'UTC'
        assert report_pdf._fmt_dt(_INSTANT) == 'Nov 28, 2026, 02:14 UTC'

    def test_a_configured_zone_is_converted_and_labelled(self, settings):
        settings.ASG_REPORT_TIME_ZONE = 'Asia/Karachi'
        assert report_pdf._fmt_dt(_INSTANT) == 'Nov 28, 2026, 07:14 PKT'

    def test_the_day_is_not_zero_padded_and_minutes_are_not_rounded_up(self, settings):
        settings.ASG_REPORT_TIME_ZONE = 'UTC'
        value = datetime(2026, 11, 5, 9, 7, 59, tzinfo=dt_timezone.utc)
        assert report_pdf._fmt_dt(value) == 'Nov 5, 2026, 09:07 UTC'

    def test_a_zone_without_an_abbreviation_is_labelled_by_offset(self, settings):
        settings.ASG_REPORT_TIME_ZONE = 'Asia/Kathmandu'
        assert report_pdf._fmt_dt(_INSTANT) == 'Nov 28, 2026, 07:59 UTC+05:45'

    @pytest.mark.skipif(os.name == 'nt', reason='Windows has no zone file')
    def test_the_default_is_the_zone_of_this_machine(self, settings, monkeypatch):
        """
        Django sets this process's TZ to UTC, so the machine's zone has to come
        from its zone file and not from the C library.
        """
        karachi = next(Path(root, 'Asia/Karachi') for root in zoneinfo.TZPATH
                       if Path(root, 'Asia/Karachi').is_file())
        settings.ASG_REPORT_TIME_ZONE = ''
        monkeypatch.setattr(report_timezone, 'LOCALTIME_FILE', karachi)
        assert report_pdf._fmt_dt(_INSTANT) == 'Nov 28, 2026, 07:14 PKT'

    @pytest.mark.skipif(os.name == 'nt', reason='Windows has no zone file')
    def test_a_machine_without_a_zone_file_uses_utc(self, settings, monkeypatch, tmp_path):
        settings.ASG_REPORT_TIME_ZONE = ''
        monkeypatch.setattr(report_timezone, 'LOCALTIME_FILE', tmp_path / 'missing')
        assert report_pdf._fmt_dt(_INSTANT) == 'Nov 28, 2026, 02:14 UTC'

    def test_an_unknown_zone_refuses_to_boot(self):
        env = dict(os.environ, ASG_REPORT_TIME_ZONE='Mars/Olympus')
        result = subprocess.run(
            [sys.executable, '-c', 'import config.settings'], env=env,
            cwd=Path(__file__).resolve().parent.parent,
            capture_output=True, text=True, timeout=60)
        assert result.returncode != 0
        assert 'ASG_REPORT_TIME_ZONE' in result.stderr

    def test_a_missing_value_is_still_an_em_dash(self):
        assert report_pdf._fmt_dt(None) == '—'

    @pytest.mark.django_db
    def test_no_unlabelled_timestamp_reaches_the_pdf(self, auth_client, settings):
        settings.ASG_REPORT_TIME_ZONE = 'Asia/Karachi'
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 3)

        report = generate_report_for_analysis(analysis)
        text = extract_pdf_text(from_media_relative(report.report_path).read_bytes())

        # Table cells wrap, so any whitespace may be a line break.
        stamp = r'[A-Z][a-z]{2}\s+\d{1,2},\s+\d{4},\s+\d{2}:\d{2}'
        assert re.search(rf'Generated: {stamp} PKT', text)
        # Generated, Uploaded, Analysis started, Analysis ended.
        assert len(re.findall(rf'{stamp}\s+PKT', text)) >= 4
        assert not re.search(rf'{stamp}(?!\s+PKT)', text)


# ===========================================================================
# The PDF and the results page describe one analysis: same words, same numbers.
# ===========================================================================

class TestReportMatchesTheResultsPage:

    @pytest.mark.parametrize('value, shown', [
        # The page uses JavaScript's toFixed(1): exact halves go up, where
        # Python's own formatting picks the even digit (0.25 -> 0.2).
        (0.25, '0.3s'), (1.25, '1.3s'), (0.75, '0.8s'), (2.5, '2.5s'),
        # 1.45 is stored slightly below 1.45, so both round it down.
        (1.45, '1.4s'), (0.0, '0.0s'), (12, '12.0s'),
        (None, '—'), ('x', '—'), (float('nan'), '—'),
    ])
    def test_timestamps_round_like_the_page(self, value, shown):
        assert report_pdf._fmt_seconds(value) == shown

    @pytest.mark.parametrize('value, shown', [
        (0.913, '0.91'), (0.125, '0.13'), (0.0, '0.00'), (None, '—'),
    ])
    def test_confidence_is_shown_as_on_the_page(self, value, shown):
        assert report_pdf._fmt_fixed(value, 2) == shown

    @pytest.mark.parametrize('value, shown', [
        (12.4, '0:12'), (12.5, '0:13'), (75, '1:15'), (600, '10:00'), (None, '—'),
    ])
    def test_video_length_is_shown_as_on_the_page(self, value, shown):
        assert report_pdf._fmt_length(value) == shown

    @pytest.mark.django_db
    def test_the_summary_uses_the_words_of_the_page(self, auth_client):
        analysis = _make_analysis(auth_client.user)
        _populate_vehicles(analysis, 3)
        AnalysisResult.objects.filter(pk=analysis.pk).update(avg_confidence=0.913)
        analysis.refresh_from_db()

        report = generate_report_for_analysis(analysis)
        text = ' '.join(extract_pdf_text(
            from_media_relative(report.report_path).read_bytes()).split())

        assert 'Total vehicles' not in text
        assert re.search(r'Vehicle detections\s*3\D', text)
        assert 'not unique vehicles' in text
        assert re.search(r'Avg\. confidence\s*0\.91', text)
        for label in ('Smoke regions', 'Video length', 'Processing time'):
            assert label in text

    @pytest.mark.django_db
    def test_a_photo_has_no_detection_times(self, auth_client):
        """The page leaves the column out for photos; "0.0s" means nothing."""
        media = _make_media(auth_client.user, filename='photo.jpg', kind='image')
        analysis = _make_analysis(auth_client.user, media=media)
        _add_vehicle(analysis, frame_number=0, timestamp=0.0)
        _write_frame(analysis, 0)

        report = generate_report_for_analysis(analysis)
        text = extract_pdf_text(from_media_relative(report.report_path).read_bytes())

        assert 'Frame 0 ·' in text
        assert not re.search(r'Frame 0 · 0\.0s', text)
        assert 'Timestamp' not in text
        assert 'sampled frames' not in text


    @pytest.mark.django_db
    @pytest.mark.parametrize('smoke', [True, False])
    def test_the_filled_part_of_the_box_is_not_called_an_area(self, auth_client, smoke):
        """``area_ratio`` says how compact the smoke is; a reader would take "Area 38%" for a share of the picture."""
        analysis = _make_analysis(auth_client.user)
        _add_vehicle(analysis, smoke=dict(intensity=0.5, severity='moderate', confidence=0.8, area_ratio=0.38,
                                          opacity=0.5, mask_path='') if smoke else None)
        report = generate_report_for_analysis(analysis)
        text = extract_pdf_text(from_media_relative(report.report_path).read_bytes())
        assert 'Box fill' in text and 'Area' not in text
        assert ('38%' in text) is ('It does not say how large the smoke is' in ' '.join(text.split())) is smoke


# ===========================================================================
# Fix 1 — non-Latin-1 free text (filename, analyst name/email) must survive
# the renderer, never render as silent ``.notdef`` boxes.
# ===========================================================================

@pytest.mark.django_db
class TestNonLatin1FreeText:

    def test_urdu_filename_and_analyst_name_survive_into_the_pdf(
            self, user_factory):
        """
        The concrete, realistic case the fix exists for: a Pakistani user
        uploading a file named in Urdu, and an Urdu analyst name. Both are
        genuinely user-supplied free text (media.filename, user.full_name),
        drawn in the embedded DejaVu Unicode font -- extracting the PDF's
        own text proves the characters made it in, not merely that nothing
        crashed.
        """
        user = user_factory(full_name='محمد علی')
        media = _make_media(user, filename='درخواست فائل.mp4', kind='video')
        analysis = _make_analysis(user, media=media)
        _populate_vehicles(analysis, 2)

        report = generate_report_for_analysis(analysis)
        text = extract_pdf_text(from_media_relative(report.report_path).read_bytes())

        assert 'درخواست فائل.mp4' in text
        assert 'محمد علی' in text
        assert '�' not in text  # nothing here was outside the embedded font

    def test_characters_outside_every_report_font_become_a_visible_marker(
            self, auth_client, caplog):
        """
        Neither DejaVu Sans nor the CJK fallback faces have emoji, and the
        CJK faces' UCS-2 encodings cannot address supplementary-plane
        ideographs: each such character must become a visible U+FFFD marker
        -- never a silent ``.notdef`` box -- and the field it came from must
        be named in a logged warning.
        """
        media = _make_media(auth_client.user, filename='\U0001F984\U00020000.mp4', kind='video')
        analysis = _make_analysis(auth_client.user, media=media)
        _populate_vehicles(analysis, 1)

        report = generate_report_for_analysis(analysis)
        text = extract_pdf_text(from_media_relative(report.report_path).read_bytes())

        assert '\ufffd\ufffd.mp4' in text  # one marker per unsupported character
        assert 'filename' in caplog.text
        assert '\U0001F984' in caplog.text  # the field's actual value is named, not hidden


# ===========================================================================
# CJK free text -- DejaVu has no CJK glyphs, so runs of Chinese, Japanese or
# Korean characters must switch to reportlab's built-in CID faces rather
# than degrade to the U+FFFD marker.
# ===========================================================================

def _pdf_font_names(pdf_bytes):
    """Every ``/BaseFont`` a PDF references, e.g. ``{'STSong-Light', ...}``."""
    return {m.decode('ascii') for m in re.findall(rb'/BaseFont\s*/([A-Za-z0-9+\-]+)', pdf_bytes)}


@pytest.mark.django_db
class TestCJKFreeText:

    @pytest.mark.parametrize('filename, face', [
        ('\u00dcNICODE-\u7159.jpg', 'STSong-Light'),
        ('\u30c6\u30b9\u30c8.mp4', 'HeiseiKakuGo-W5'),
        ('\ud55c\uad6d.jpg', 'HYSMyeongJo-Medium'),
    ])
    def test_cjk_analyst_name_and_filename_survive_into_the_pdf(
            self, user_factory, caplog, filename, face):
        user = user_factory(full_name='Zo\u00eb \u00c5ngstr\u00f6m \u7159\u6d4b\u8bd5')
        kind = 'video' if filename.endswith('.mp4') else 'image'
        media = _make_media(user, filename=filename, kind=kind)
        analysis = _make_analysis(user, media=media)
        _populate_vehicles(analysis, 2)

        report = generate_report_for_analysis(analysis)
        raw = from_media_relative(report.report_path).read_bytes()
        text = extract_pdf_text(raw)

        assert 'Zo\u00eb \u00c5ngstr\u00f6m \u7159\u6d4b\u8bd5' in text
        assert filename in text
        assert '\ufffd' not in text
        assert 'unsupported' not in caplog.text
        fonts = _pdf_font_names(raw)
        assert 'STSong-Light' in fonts  # the Chinese analyst name
        assert face in fonts
        assert any(name.endswith('DejaVuSans') for name in fonts)  # Latin runs unchanged

    def test_mixed_script_filename_from_the_bug_report_survives_intact(self, auth_client):
        """
        The filename the bug was found with mixes Latin, a kanji also used in
        Chinese, simplified-Chinese-only ideographs and katakana. The Japanese
        face is preferred for the ideographs (the value has kana) but has no
        glyph for the simplified ones, which must fall back to the Chinese
        face rather than become markers.
        """
        filename = 'uni_Zo\u00eb_\u7159\u6d4b\u8bd5_\u30d5\u30a1\u30a4\u30eb.jpg'
        media = _make_media(auth_client.user, filename=filename, kind='image')
        analysis = _make_analysis(auth_client.user, media=media)

        report = generate_report_for_analysis(analysis)
        raw = from_media_relative(report.report_path).read_bytes()
        text = extract_pdf_text(raw)

        assert filename in text
        assert '\ufffd' not in text
        assert {'HeiseiKakuGo-W5', 'STSong-Light'} <= _pdf_font_names(raw)

    def test_markup_in_a_cjk_filename_is_drawn_literally(self, auth_client):
        """
        Filenames are user-controlled and the CJK fix builds ``<font>``
        markup around them: the value must be escaped before any tag is
        added, so a filename cannot close the tag or pick its own font.
        """
        filename = 'a<b>&amp;\u7159</font><font name="Courier">x.jpg'
        media = _make_media(auth_client.user, filename=filename, kind='image')
        analysis = _make_analysis(auth_client.user, media=media)

        report = generate_report_for_analysis(analysis)
        raw = from_media_relative(report.report_path).read_bytes()
        text = extract_pdf_text(raw)

        # Compared without whitespace: a narrow cell may wrap the value at
        # its one space, and a space at a line break is not drawn.
        assert ''.join(filename.split()) in ''.join(text.split())
        assert '</font><font' in text
        assert 'Courier' not in _pdf_font_names(raw)

    def test_latin_and_urdu_reports_reference_no_cjk_font(self, user_factory):
        """No-change guard: without CJK text the DejaVu path is untouched."""
        user = user_factory(full_name='Zo\u00eb \u0645\u062d\u0645\u062f')
        media = _make_media(user, filename='caf\u00e9-\u062f\u0631\u062e\u0648\u0627\u0633\u062a.mp4')
        analysis = _make_analysis(user, media=media)
        _populate_vehicles(analysis, 2)

        report = generate_report_for_analysis(analysis)
        fonts = _pdf_font_names(from_media_relative(report.report_path).read_bytes())

        assert not fonts & {'STSong-Light', 'HeiseiKakuGo-W5', 'HYSMyeongJo-Medium'}

    def test_unicode_markup_escapes_before_tagging(self):
        from reports.pdf import _unicode_markup

        assert _unicode_markup('a<b>&\u7159') == 'a&lt;b&gt;&amp;<font name="STSong-Light">\u7159</font>'
        assert _unicode_markup('caf\u00e9.jpg') == 'caf\u00e9.jpg'
        assert _unicode_markup('') == ''


# ===========================================================================
# Fix 2 — the severity chip must not dress up 'none' or unrecognised junk
# as a real low/moderate/high severity band.
# ===========================================================================

@pytest.mark.django_db
class TestSeverityChipRobustness:

    def test_overall_severity_none_renders_as_none_chip(self, auth_client):
        """
        ``AnalysisResult.overall_severity`` genuinely stores the literal
        string ``'none'`` (the pipeline's internal sentinel for "no smoke
        detected" -- see mlcore/pipeline.py), distinct from ``''`` at the
        database level even though both mean the same thing to a reader.
        A completed clean run now reads "NONE" (a verdict), not N/A.
        """
        analysis = _make_analysis(auth_client.user, overall_severity='none')

        report = generate_report_for_analysis(analysis)
        text = extract_pdf_text(from_media_relative(report.report_path).read_bytes())

        assert 'NONE' in text

    def test_unrecognised_overall_severity_is_flagged_not_legitimised(
            self, auth_client, caplog):
        """
        Any value outside {'', 'none', 'low', 'moderate', 'high'} is not a
        real severity band -- rendering it upper-cased in the normal chip
        style would dress up a bad value (e.g. a typo'd 'critical') as one
        the reader could mistake for real output. It must render distinctly
        and be logged instead.
        """
        analysis = _make_analysis(auth_client.user, overall_severity='critical')

        report = generate_report_for_analysis(analysis)
        text = extract_pdf_text(from_media_relative(report.report_path).read_bytes())

        assert 'UNKNOWN' in text
        assert 'CRITICAL' not in text
        assert 'critical' in caplog.text


# ===========================================================================
# GET /api/reports — pagination and per-user scoping
# ===========================================================================

@pytest.mark.django_db
class TestListEndpoint:

    def test_paginates_and_only_shows_the_callers_reports(self, auth_client, user_factory):
        other = user_factory()
        mine_ids = set()
        for i in range(3):
            media = _make_media(auth_client.user, filename=f'mine-{i}.jpg', kind='image')
            analysis = _make_analysis(auth_client.user, media=media)
            report = generate_report_for_analysis(analysis)
            mine_ids.add(str(report.report_id))

        other_analysis = _make_analysis(other)
        generate_report_for_analysis(other_analysis)

        response = auth_client.get(LIST_URL, {'page': 1, 'page_size': 2})

        assert response.status_code == 200
        body = response.data
        assert {'count', 'page', 'pages', 'page_size', 'next', 'previous', 'results'} <= set(body)
        assert body['count'] == 3
        assert body['page_size'] == 2
        assert len(body['results']) == 2
        for row in body['results']:
            assert row['report_id'] in mine_ids
            # Slim nested analysis summary, not the full AnalysisDetail.
            assert set(row['analysis']) == {
                'analysis_id', 'overall_severity', 'total_vehicles',
                'total_smoke', 'media',
            }
            assert 'vehicles' not in row['analysis']
            assert 'settings_snapshot' not in row['analysis']

        second_page = auth_client.get(LIST_URL, {'page': 2, 'page_size': 2})
        assert second_page.status_code == 200
        assert len(second_page.data['results']) == 1

    def test_row_analysis_summary_has_filename_and_severity(self, auth_client):
        """
        The fields the Reports screen actually renders: source filename and
        overall severity, both of which only exist inside the nested
        analysis — this is the G16 fix, replacing the old bare ReportObj
        that forced the frontend to fall back to '—' placeholders.
        """
        media = _make_media(auth_client.user, filename='smoking-truck.mp4', kind='video')
        analysis = _make_analysis(auth_client.user, media=media)
        _populate_vehicles(analysis, 5)
        report = generate_report_for_analysis(analysis)

        response = auth_client.get(LIST_URL)

        assert response.status_code == 200
        row = next(r for r in response.data['results'] if r['report_id'] == str(report.report_id))
        assert row['analysis']['analysis_id'] == str(analysis.analysis_id)
        assert row['analysis']['overall_severity'] == analysis.overall_severity
        assert row['analysis']['total_vehicles'] == analysis.total_vehicles
        assert row['analysis']['total_smoke'] == analysis.total_smoke
        assert row['analysis']['media'] == {
            'media_id': str(media.media_id),
            'filename': 'smoking-truck.mp4',
            'media_type': 'video',
        }

    def test_row_analysis_summary_legacy_empty_done_severity_is_none(self, auth_client):
        """
        `overall_severity` is stored as `''` on the model until anything is
        detected; the wire value must be `null`, matching the severity
        vocabulary (`"low"|"moderate"|"high"`), not an empty string.
        """
        analysis = _make_analysis(auth_client.user)  # no vehicles -> overall_severity == ''
        assert analysis.overall_severity == ''
        report = generate_report_for_analysis(analysis)

        response = auth_client.get(LIST_URL)

        row = next(r for r in response.data['results'] if r['report_id'] == str(report.report_id))
        # A done run with a legacy '' verdict is a clean run -> "none".
        assert row['analysis']['overall_severity'] == 'none'

    def test_list_endpoint_analysis_summary_has_no_n_plus_one(self, auth_client, django_assert_num_queries):
        """
        The nested `analysis` summary must not reintroduce an N+1: listing
        one report and listing several must cost the exact same number of
        queries, proving `_visible_reports`'s `select_related('analysis',
        'analysis__media')` — not a per-row lookup — is what backs the
        nested filename/severity/media fields.
        """
        def make_report(i):
            media = _make_media(auth_client.user, filename=f'row-{i}.jpg', kind='image')
            analysis = _make_analysis(auth_client.user, media=media)
            _populate_vehicles(analysis, 2)
            return generate_report_for_analysis(analysis)

        make_report(0)
        with django_assert_num_queries(3):
            one_row_response = auth_client.get(LIST_URL, {'page_size': 50})
        assert one_row_response.status_code == 200
        assert one_row_response.data['count'] == 1

        for i in range(1, 5):
            make_report(i)

        with django_assert_num_queries(3):
            many_rows_response = auth_client.get(LIST_URL, {'page_size': 50})
        assert many_rows_response.status_code == 200
        assert many_rows_response.data['count'] == 5


# ===========================================================================
# report_status — the server saying outright whether a PDF is still coming
# ===========================================================================

@pytest.mark.django_db
class TestReportStatusTransitions:
    """
    ``AnalysisResult.report_status`` as written by this seam.

    The field exists because ``report: null`` on a ``done`` analysis is
    ambiguous: the PDF may be half rendered, or its render may have died in
    the first two seconds.  A client cannot tell those apart from outside, and
    the one it used to assume — "still rendering, wait out the 30-second
    budget" — is wrong in exactly the case that hurts, leaving the user
    watching a spinner for work that was already over.

    Every assertion below reads the column back **out of the database** rather
    than off the in-memory instance: it is the stored row a polling client
    sees, and an instance attribute that agrees with a column that was never
    written would pass while proving nothing.
    """

    @staticmethod
    def _stored(analysis):
        return AnalysisResult.objects.values_list(
            'report_status', flat=True).get(pk=analysis.pk)

    @staticmethod
    def _explode(*_args, **_kwargs):
        raise RuntimeError('reportlab fell over')

    def test_an_analysis_starts_out_promising_nothing_more_than_pending(
            self, auth_client):
        """
        No-change guard (passes with and without the transitions below).

        Pins the column's starting point, which every transition test is
        measured against: 'nothing has been attempted yet' must be the
        default, so an unattempted render can never read as a finished one.
        """
        analysis = _make_analysis(auth_client.user)

        assert self._stored(analysis) == REPORT_PENDING

    def test_generating_is_readable_from_another_connection_mid_render(
            self, auth_client, monkeypatch):
        """
        The in-flight state is announced *before* the expensive call, not
        after it — a client that polls during the render must see
        ``generating``, which is the only value that positively promises a
        PDF is on its way.
        """
        analysis = _make_analysis(auth_client.user)
        real_build = reports_services.build_report
        observed = []

        def spy(analysis_arg, report_id, target):
            observed.append(self._stored(analysis_arg))
            return real_build(analysis_arg, report_id, target)

        monkeypatch.setattr(reports_services, 'build_report', spy)

        generate_report_for_analysis(analysis)

        assert observed == [REPORT_GENERATING], (
            'report_status was not committed as "generating" before the '
            f'render started; a mid-render poll would have read {observed}'
        )
        assert self._stored(analysis) == REPORT_READY

    def test_a_render_that_raises_lands_in_failed_and_is_never_left_generating(
            self, auth_client, monkeypatch):
        """
        The whole reason this field exists.

        A render that dies must say so.  Left on ``generating`` it is
        indistinguishable from one still in progress, and the client — which
        cannot see the exception — would keep a disabled "Preparing report…"
        on screen for the remainder of the server's 30-second budget, for work
        that ended seconds ago.
        """
        analysis = _make_analysis(auth_client.user)
        monkeypatch.setattr(reports_services, 'build_report', self._explode)

        with pytest.raises(RuntimeError, match='reportlab fell over'):
            generate_report_for_analysis(analysis)

        stored = self._stored(analysis)
        assert stored == REPORT_FAILED, (
            f'a failed render left report_status={stored!r}; the one state it '
            'must never be abandoned in is "generating"'
        )
        assert stored != REPORT_GENERATING
        assert not GeneratedReport.objects.filter(analysis=analysis).exists()

    def test_the_exception_still_reaches_the_caller_untouched(
            self, auth_client, monkeypatch):
        """
        Recording the failure must not swallow it, nor replace it.

        The worker's hook catches this so a bad PDF cannot fail a good
        analysis; ``POST /api/analysis/{id}/report`` lets it surface.  Both
        depend on the original exception arriving intact.

        No-change guard (passes with and without the transitions): it exists
        because the obvious way to record a failure — a bare ``except`` that
        does bookkeeping — is one raise away from replacing the exception the
        caller needed with a database error about the exception.
        """
        analysis = _make_analysis(auth_client.user)
        monkeypatch.setattr(reports_services, 'build_report', self._explode)

        with pytest.raises(RuntimeError) as exc_info:
            generate_report_for_analysis(analysis, force=True)

        assert str(exc_info.value) == 'reportlab fell over'
        assert exc_info.value.__class__ is RuntimeError

    def test_a_failed_regeneration_says_failed_beside_a_surviving_report(
            self, auth_client, monkeypatch):
        """
        ``ready`` implies a report exists; the converse does not hold.

        A forced re-render writes to a temporary file and only replaces the
        live PDF on success, so a failure leaves the previous one downloadable
        — but it is still a failure, and saying ``ready`` because an *older*
        PDF happens to be on disk would re-hide precisely what this field was
        added to surface.
        """
        analysis = _make_analysis(auth_client.user)
        report = generate_report_for_analysis(analysis)
        assert self._stored(analysis) == REPORT_READY
        bytes_before = from_media_relative(report.report_path).read_bytes()

        monkeypatch.setattr(reports_services, 'build_report', self._explode)
        with pytest.raises(RuntimeError):
            generate_report_for_analysis(analysis, force=True)

        assert self._stored(analysis) == REPORT_FAILED
        assert from_media_relative(report.report_path).read_bytes() == bytes_before

    def test_an_analysis_that_is_not_done_leaves_the_column_alone(
            self, auth_client):
        """
        ``ReportNotReady`` is a precondition, not a failure.

        Nothing was attempted, so nothing failed: marking this ``failed``
        would tell a client watching a *running* analysis that its report is
        never coming, while the run that will produce it is still going.

        No-change guard (passes with and without the transitions): it is the
        boundary of the new writes, not one of them.
        """
        analysis = _make_analysis(auth_client.user, status=STATUS_RUNNING,
                                  end_time=None)

        with pytest.raises(ReportNotReady):
            generate_report_for_analysis(analysis)

        assert self._stored(analysis) == REPORT_PENDING

    def test_the_fast_path_heals_a_row_written_before_this_field_existed(
            self, auth_client):
        """
        A PDF that demonstrably exists is ``ready``, whatever the column says.

        Rows created by an earlier build carry the ``pending`` default beside
        a perfectly good report; the cheap existing-report path corrects them
        on the way past rather than leaving the API describing a render that
        finished long ago as one that has not started.
        """
        analysis = _make_analysis(auth_client.user)
        generate_report_for_analysis(analysis)
        AnalysisResult.objects.filter(pk=analysis.pk).update(
            report_status=REPORT_PENDING)

        generate_report_for_analysis(analysis)      # force=False: no re-render

        assert self._stored(analysis) == REPORT_READY


# ===========================================================================
# Number plates in the PDF
# ===========================================================================

from analysis.models import IdentifiedVehicle  # noqa: E402
from common.storage import to_media_relative  # noqa: E402


def _plate_images(analysis, name):
    """Real plate + crop JPEGs under the analysis folder; MEDIA_ROOT-relative paths."""
    out = []
    for sub, size in (('plates', (160, 50)), ('crops', (400, 300))):
        path = analysis_artifact_dir(analysis.analysis_id, sub) / f'{name}.jpg'
        Image.new('RGB', size, (200, 200, 200)).save(path, format='JPEG')
        out.append(to_media_relative(path))
    return out[1], out[0]  # crop, plate


def _add_identified(analysis, track, text='LEA1234', smoke=True, images=True, **kw):
    crop, plate = _plate_images(analysis, f'id{track}') if images else (None, None)
    fields = dict(
        analysis=analysis, track_index=track, vehicle_type='car',
        crop_path=crop, plate_image_path=plate, plate_status='read',
        plate_text_auto=text, plate_text=text, plate_year='24',
        plate_confidence=0.91,
    )
    fields.update(kw)
    ident = IdentifiedVehicle.objects.create(**fields)
    vehicle = _add_vehicle(
        analysis, frame_number=track + 1, timestamp=float(track),
        smoke=dict(intensity=0.5, severity='moderate', confidence=0.8,
                   area_ratio=0.1, opacity=0.5, mask_path='') if smoke else None,
    )
    vehicle.identified_vehicle = ident
    vehicle.save()
    return ident


def _report_text(analysis):
    report = generate_report_for_analysis(analysis)
    return extract_pdf_text(from_media_relative(report.report_path).read_bytes())


@pytest.mark.django_db
class TestPlatesInPdf:

    def test_pdf_has_plate_column_and_identified_section(self, auth_client):
        analysis = _make_analysis(auth_client.user, plate_run_status='ran')
        _add_identified(analysis, 0, 'LEA1234')
        text = _report_text(analysis)
        assert 'Plate' in text
        assert 'LEA-1234' in text
        assert 'Identified vehicles' in text
        assert ('Plate readings are automatic and must be checked against the '
                'plate image before any enforcement action.') in text
        assert 'Read automatically' in text
        assert '91%' in text

    def test_pdf_marks_officer_correction(self, auth_client):
        user = auth_client.user
        analysis = _make_analysis(user, plate_run_status='ran')
        _add_identified(
            analysis, 0, 'ABC567', plate_text_auto='LEA1234', plate_source='officer',
            plate_corrected_by=user, plate_corrected_at=timezone.now())
        text = _report_text(analysis)
        assert 'ABC-567' in text
        assert 'officer' in text
        assert 'Corrected by officer' in text
        assert user.get_full_name() in text

    def test_pdf_pre_feature_analysis_renders(self, auth_client):
        analysis = _make_analysis(auth_client.user)  # blank plate_run_status
        _populate_vehicles(analysis, 3)
        text = _report_text(analysis)
        assert 'Plate' in text
        assert 'Plate reading did not run for this analysis.' in text
        assert 'Read automatically' not in text

    def test_pdf_plate_off_explains(self, auth_client):
        from mlcore.pipeline import PLATE_REASON_OFF
        analysis = _make_analysis(
            auth_client.user, plate_run_status='off',
            plate_run_reason=PLATE_REASON_OFF)
        _populate_vehicles(analysis, 2)
        text = _report_text(analysis)
        assert 'Plate reading was switched off for this analysis.' in text
        assert PLATE_REASON_OFF in text
        assert 'Plate readings are automatic' not in text

    def test_pdf_unavailable_shows_friendly_then_technical_reason(self, auth_client):
        from mlcore.plates.runtime import REASON_NO_RUNTIME
        analysis = _make_analysis(
            auth_client.user, plate_run_status='unavailable',
            plate_run_reason=REASON_NO_RUNTIME)
        text = _report_text(analysis)
        assert 'Plate reading was not available for this analysis.' in text
        assert REASON_NO_RUNTIME in text

    def test_pdf_lists_officer_corrections_when_reading_did_not_run(self, auth_client):
        user = auth_client.user
        analysis = _make_analysis(user, plate_run_status='off')
        _add_identified(
            analysis, 0, 'ABC567', plate_text_auto='', plate_source='officer',
            plate_corrected_by=user, plate_corrected_at=timezone.now())
        text = _report_text(analysis)
        assert 'Plate reading was switched off for this analysis.' in text
        assert 'ABC-567' in text
        assert 'Corrected by officer' in text

    def test_pdf_caps_identified_vehicles_at_50(self, auth_client):
        analysis = _make_analysis(auth_client.user, plate_run_status='ran')
        for i in range(report_pdf.MAX_IDENTIFIED_VEHICLES + 1):
            _add_identified(analysis, i, f'AAA{i:04d}')
        text = _report_text(analysis)
        assert text.count('Read automatically') == report_pdf.MAX_IDENTIFIED_VEHICLES
        assert 'first 50 of 51' in text

    def test_missing_or_escaping_plate_image_never_crashes(self, auth_client):
        analysis = _make_analysis(auth_client.user, plate_run_status='ran')
        _add_identified(analysis, 0, 'LEA1234', images=False)
        _add_identified(analysis, 1, 'LEA1235', plate_image_path='../../../etc/passwd',
                        crop_path='/etc/hosts')
        text = _report_text(analysis)
        assert text.count('No plate image') == 2

    def test_unreadable_plate_shows_dash_and_label(self, auth_client):
        analysis = _make_analysis(auth_client.user, plate_run_status='ran')
        _add_identified(analysis, 0, '', plate_status='unreadable',
                        plate_text='', plate_text_auto='', plate_confidence=None)
        text = _report_text(analysis)
        assert 'Unreadable' in text

    def test_uncertain_plate_never_looks_like_a_read_one(self, auth_client):
        analysis = _make_analysis(auth_client.user, plate_run_status='ran')
        _add_identified(analysis, 0, 'LEA1234', plate_status='uncertain')
        text = _report_text(analysis)
        assert '(unverified)' in text
        assert 'Uncertain' in text
        read = _make_analysis(auth_client.user, plate_run_status='ran')
        _add_identified(read, 0, 'LEA1234')
        assert '(unverified)' not in _report_text(read)

    def test_officer_plate_shows_auto_reading_not_confidence(self, auth_client):
        user = auth_client.user
        analysis = _make_analysis(user, plate_run_status='ran')
        _add_identified(
            analysis, 0, 'ABC567', plate_text_auto='LEA1234', plate_source='officer',
            plate_corrected_by=user, plate_corrected_at=timezone.now())
        text = _report_text(analysis)
        assert 'Automatic reading: LEA-1234 (91%)' in text
        assert 'Confidence 91%' not in text

    def test_symlink_escaping_analysis_folder_is_not_embedded(self, auth_client, tmp_path):
        analysis = _make_analysis(auth_client.user, plate_run_status='ran')
        outside = tmp_path / 'outside.jpg'
        Image.new('RGB', (100, 40), (1, 2, 3)).save(outside, format='JPEG')
        link = analysis_artifact_dir(analysis.analysis_id, 'plates') / 'evil.jpg'
        try:
            link.symlink_to(outside)
        except OSError:
            pytest.skip('symlinks are not available here (Windows without privilege)')
        _add_identified(analysis, 0, 'LEA1234', plate_image_path=to_media_relative(link))
        assert 'No plate image' in _report_text(analysis)

    @pytest.mark.parametrize('status,reason,expected', [
        ('unavailable', '', 'Plate reading was not available for this analysis.'),
        ('failed', '', 'Plate reading failed for this analysis.'),
        ('failed', 'Model crashed.', 'Model crashed.'),
    ])
    def test_plate_run_unavailable_and_failed_wording(self, auth_client, status, reason, expected):
        analysis = _make_analysis(auth_client.user, plate_run_status=status,
                                  plate_run_reason=reason)
        assert expected in _report_text(analysis)


# ===========================================================================
# The report names the smoke detector that really ran
# ===========================================================================

EXHAUST_ROI = 'smokeunet_exhaust_roi'


def _in_pdf(phrase, text):
    """The extractor drops the breaks between cells and wrapped lines: compare without whitespace."""
    return ''.join(phrase.split()) in ''.join(text.split())


def _smoke_source_text(user, kind, source, segmenter_mode='unet'):
    analysis = _make_analysis(user, media=_make_media(user, kind=kind))
    runtime = {'device': 'cpu', 'segmenter_mode': segmenter_mode}
    if source is not None:
        runtime['smoke_source'] = source
    analysis.settings_snapshot = {**analysis.settings_snapshot, '_runtime': runtime}
    analysis.save(update_fields=['settings_snapshot'])
    return _report_text(analysis)


@pytest.mark.django_db
class TestSmokeDetectorInPdf:

    def test_video_analysed_with_dbnet(self, auth_client):
        text = _smoke_source_text(auth_client.user, 'video', {
            'status': 'dbnet_confirmed', 'detector': 'dbnet+smokeunet', 'reason': '', 'dbnet_stride': 1})
        assert _in_pdf('Smoke detector DB-Net regions confirmed by SmokeUNet', text)
        assert not _in_pdf('exhaust ROI', text)
        assert _in_pdf('Smoke mask threshold 0.5', text)
        assert _in_pdf('severity score (0-1) is the vehicle detector’s confidence multiplied by', text)

    @pytest.mark.parametrize('kind', ['video', 'image'])
    def test_media_analysed_with_the_smoke_map(self, auth_client, kind):
        text = _smoke_source_text(auth_client.user, kind, {
            'status': 'smoke_map', 'detector': 'dinov3_smoke_map', 'reason': '', 'dbnet_stride': None,
            'smoke_map_stride': 1})
        assert _in_pdf('Smoke detector Smoke map (DINOv3)', text)
        assert not _in_pdf('exhaust ROI', text) and not _in_pdf('DB-Net', text)
        assert _in_pdf('Smoke mask threshold 0.5', text)
        assert _in_pdf('severity score (0-1) says how large the smoke is', text)
        assert not _in_pdf('confidence multiplied by', text)

    def test_what_ran_in_place_of_the_smoke_map_and_why(self, auth_client):
        why = 'smoke map not used: smoke map backbone not found (dinov3_vits16.safetensors)'
        text = _smoke_source_text(auth_client.user, 'video', {
            'status': 'dbnet_confirmed', 'detector': 'dbnet+smokeunet', 'reason': why, 'dbnet_stride': 1})
        assert _in_pdf(f'Smoke detector DB-Net regions confirmed by SmokeUNet ({why})', text)
        text = _smoke_source_text(auth_client.user, 'image', {
            'status': 'still_image', 'detector': EXHAUST_ROI, 'reason': f'single still image: x; {why}',
            'dbnet_stride': None})
        assert _in_pdf(f'Smoke detector SmokeUNet exhaust ROI (still image; {why})', text)

    @pytest.mark.parametrize('kind, note', [
        ('image', 'still image'), ('video', 'video with a single sampled frame')])
    def test_single_frame(self, auth_client, kind, note):
        text = _smoke_source_text(auth_client.user, kind, {
            'status': 'still_image', 'detector': EXHAUST_ROI, 'reason': 'x', 'dbnet_stride': None})
        assert _in_pdf(f'Smoke detector SmokeUNet exhaust ROI ({note})', text)
        assert not _in_pdf('DB-Net', text)

    def test_a_map_that_failed_on_the_way_is_named_too(self, auth_client):
        why = ('smoke map not used: it failed during the run (RuntimeError) at frame 40, twice; the whole file was '
               'analysed again')
        text = _smoke_source_text(auth_client.user, 'video', {
            'status': 'dbnet_confirmed', 'detector': 'dbnet+smokeunet', 'reason': why, 'dbnet_stride': 1})
        assert _in_pdf(f'Smoke detector DB-Net regions confirmed by SmokeUNet ({why})', text)

    def test_fallback_names_the_detector_and_the_whole_reason(self, auth_client):
        reason = ('DB-Net failed during the run (RuntimeError) at frame 40; that frame and the rest used the '
                  'SmokeUNet exhaust-ROI path, the 8 earlier frames DB-Net')
        text = _smoke_source_text(auth_client.user, 'video', {
            'status': 'fallback', 'detector': EXHAUST_ROI, 'reason': reason, 'dbnet_stride': None})
        assert _in_pdf(f'Smoke detector SmokeUNet exhaust ROI (fallback: {reason})', text)

    def test_switched_off(self, auth_client):
        text = _smoke_source_text(auth_client.user, 'video', {
            'status': 'off', 'detector': EXHAUST_ROI, 'reason': 'x', 'dbnet_stride': None})
        assert _in_pdf('Smoke detector SmokeUNet exhaust ROI (DB-Net switched off)', text)

    def test_no_frame_analysed(self, auth_client):
        text = _smoke_source_text(auth_client.user, 'video', {
            'status': 'fallback', 'detector': 'none', 'reason': 'no frame ran', 'dbnet_stride': None})
        assert _in_pdf('Smoke detector None (no frame ran)', text)

    def test_classical_segmenter_is_not_called_smokeunet(self, auth_client):
        text = _smoke_source_text(auth_client.user, 'image', {
            'status': 'still_image', 'detector': EXHAUST_ROI, 'reason': 'x', 'dbnet_stride': None},
            segmenter_mode='classical')
        assert _in_pdf('Smoke detector Classical exhaust ROI (still image)', text)
        assert not _in_pdf('SmokeUNet', text)

    @pytest.mark.parametrize('source', [None, {}, 'text', {'detector': 'something new'}])
    def test_an_analysis_without_the_record_does_not_guess(self, auth_client, source):
        text = _smoke_source_text(auth_client.user, 'video', source)
        assert _in_pdf('Smoke detector Not recorded for this analysis', text)


@pytest.mark.parametrize('motion, name', [
    (None, 'Smoke map (DINOv3)'),                       # an analysis from before the motion reader
    ({'used': True, 'reason': '', 'frames': 8, 'frames_read': 3}, 'Smoke map (DINOv3), with the motion reader'),
    ({'used': False, 'reason': 'a single frame has no motion'}, 'Smoke map (DINOv3)'),
    ('text', 'Smoke map (DINOv3)')])
def test_the_smoke_map_is_named_with_the_motion_reader_and_explained_the_same(motion, name):
    source = {'status': 'smoke_map', 'detector': 'dinov3_smoke_map', 'reason': '',
              **({} if motion is None else {'motion_reader': motion})}
    analysis = SimpleNamespace(settings_snapshot={'_runtime': {'smoke_source': source}})
    assert report_pdf._smoke_detector_name(analysis, 'unet') == name
    text = report_pdf._disclaimer_section(analysis)[-1].text
    assert 'severity score (0-1) says how large the smoke is' in text and 'confidence multiplied by' not in text


_SECOND = 'yolo26l_objects365.pt'


@pytest.mark.parametrize('source, note', [
    ({'second_vehicle_detector': _SECOND, 'second_vehicle_detector_reason': ''},
     'YOLO26-L trained on Objects365 (Ultralytics), adds vehicles the first detector missed'),
    ({'second_vehicle_detector': None,
      'second_vehicle_detector_reason': 'left out on a machine without a GPU (smoke_extras_on_cpu)'},
     'Not used: this machine has no graphics processor (GPU).'),
    ({'second_vehicle_detector': None, 'second_vehicle_detector_reason': 'it failed on sampled frame 3; more'},
     'Stopped during the video because it failed; the first detector did the rest.'),
    ({'second_vehicle_detector': None, 'second_vehicle_detector_reason': 'yolo26l_objects365.pt not found'},
     'Not used: it was not available.'),
    ({}, None),                                          # a photo, or an analysis from before
    ('text', None)])
def test_the_second_vehicle_detector_is_named_or_its_absence_explained(source, note):
    analysis = SimpleNamespace(settings_snapshot={'_runtime': {'smoke_source': source}})
    assert report_pdf._second_vehicle_detector_note(analysis) == note


@pytest.mark.django_db
def test_a_smoke_map_report_names_what_ran_and_not_the_backup(auth_client):
    text = _smoke_source_text(auth_client.user, 'video', {
        'status': 'smoke_map', 'detector': 'dinov3_smoke_map', 'reason': '',
        'second_vehicle_detector': _SECOND, 'second_vehicle_detector_reason': ''})
    assert _in_pdf('Second vehicle detector YOLO26-L trained on Objects365', text)
    assert not _in_pdf('Segmenter mode', text)


@pytest.mark.django_db
class TestHelperBoxesInPdf:
    """A report can list a vehicle below the confidence threshold, typed "Vehicle": it says why."""

    @staticmethod
    def text(user, record):
        analysis = _make_analysis(user, media=_make_media(user, kind='video'))
        analysis.settings_snapshot = {**analysis.settings_snapshot, '_runtime': {'smoke_helper_boxes': record}}
        analysis.save(update_fields=['settings_snapshot'])
        return _report_text(analysis)

    def test_used(self, auth_client):
        text = self.text(auth_client.user, {'used': True, 'failure': None})
        assert _in_pdf('Low-confidence vehicle boxes Used in the smoke check only.', text)
        assert _in_pdf('listed only if its smoke was confirmed, as type “Vehicle” when its kind is not certain.', text)
        assert not _in_pdf('stopped early', text)

    def test_stopped_by_an_error(self, auth_client):
        text = self.text(auth_client.user, {'used': True, 'failure': 'RuntimeError'})
        assert _in_pdf('The step stopped early because of an error (RuntimeError).', text)

    @pytest.mark.parametrize('record', [{'used': False, 'failure': None}, {}, None, 'text'])
    def test_not_used_or_not_recorded_adds_nothing(self, auth_client, record):
        assert not _in_pdf('Low-confidence vehicle boxes', self.text(auth_client.user, record))

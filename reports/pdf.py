"""
Rendering for the "Smoke Analysis Report" PDF (UC-07).

Why ``reportlab.platypus`` rather than an HTML-to-PDF engine
--------------------------------------------------------------
``reportlab`` is already a hard dependency, needs no external binary (no
headless Chromium, no wkhtmltopdf), and its flowable model gives exact control
over the two things this report cannot get wrong: the 200-row cap on the
detections table (a long video must not produce a 400-page PDF) and correct
page numbering (``Page N of M``) before the total page count is known.

This module is intentionally free of Django view/request concerns and of any
database writes — :func:`build_report` takes already-loaded ORM objects
(``analysis.models.AnalysisResult`` plus its related ``DetectedVehicle`` /
``SmokeRegion`` rows) and a destination path, and returns the page count of
the file it just wrote.  All bookkeeping (creating/updating the
``GeneratedReport`` row) lives in :mod:`reports.services`, which is the only
caller.

Visual language mirrors the product UI (ink ``#0a0a0a``, rule ``#d4d4d4``,
muted text ``#6f6f6f``, and the shared low/moderate/high severity palette) so
the PDF reads as part of the same product rather than a generic export. Fixed
chrome (headings, table headers, the disclaimer) uses the built-in Helvetica
faces (regular / bold / oblique): the product's real webfont ships as
``.woff2``, which ``reportlab`` cannot embed, so the report leans on layout,
colour and spacing to carry the brand instead of a matching typeface.

User-supplied free text is different, and Helvetica cannot be used for it.
Helvetica/WinAnsi covers Latin-1 only, so any of the three genuinely
user-supplied fields this report shows -- the source filename and the
analyst's name/email -- would silently render as ``.notdef`` boxes the moment
it contained CJK, Cyrillic, emoji, or Arabic/Urdu script. The last of those is
not a contrived case: this is a Pakistani product, and an uploaded file named
in Urdu is a realistic input. Those three fields are therefore set in an
embedded Unicode TrueType font instead -- DejaVu Sans / DejaVu Sans Bold,
vendored at ``reports/fonts/`` under the permissive Bitstream Vera licence
(``reports/fonts/LICENSE_DEJAVU.txt``) -- so they render correctly on any
machine, independent of whatever fonts happen to be installed on the server.

DejaVu's own coverage stops short of CJK, so runs of Chinese, Japanese or
Korean characters inside those fields switch, per run, to one of
``reportlab``'s built-in CID faces (``STSong-Light`` / ``HeiseiKakuGo-W5`` /
``HYSMyeongJo-Medium``) via ``<font>`` markup -- see :func:`_unicode_markup`.
Those faces ship with ``reportlab`` and need no font file, but unlike DejaVu
they are *referenced*, not embedded: the glyphs come from the viewer, which
substitutes a CJK system font (Acrobat may instead offer its Asian font
pack). The text itself is stored as UTF-16, so search, copy/paste and
``pdftotext`` recover it exactly either way. Any character no available font
can show (most emoji, supplementary-plane ideographs, scripts neither covers)
is swapped for a visible ``�`` marker (never a silent ``.notdef`` box) and
logged by name of the field it came from -- see
:func:`_prepare_unicode_text`.
"""
import logging
import os
import re
import tempfile
from decimal import ROUND_HALF_UP, Decimal
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape as _xml_escape

from django.conf import settings as django_settings
from django.db.models import Exists, OuterRef
from django.utils import timezone

from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import (
    CondPageBreak,
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from analysis.models import (
    PLATE_READ,
    PLATE_SOURCE_OFFICER,
    PLATE_UNCERTAIN,
    VEHICLE_UNIDENTIFIED,
    IdentifiedVehicle,
    SmokeRegion,
    public_severity,
)
from common.storage import analysis_artifact_dir, from_media_relative
from uploads.models import MEDIA_TYPE_IMAGE

from .report_timezone import to_report_time

logger = logging.getLogger('asg.reports')

# ---------------------------------------------------------------------------
# Embedded Unicode font (Fix: non-Latin-1 free text rendering as ``.notdef``
# boxes) -- see the module docstring for the "why".
# ---------------------------------------------------------------------------

#: Vendored alongside this module rather than imported from whatever happens
#: to be installed (e.g. matplotlib's bundled copy, pulled in transitively by
#: ultralytics) so report rendering keeps working even if that package is
#: ever dropped, upgraded, or its internal data layout changes.
_FONT_DIR = Path(__file__).resolve().parent / 'fonts'

#: Registered names for the two faces user-supplied text is set in.
UNICODE_FONT = 'DejaVuSans'
UNICODE_FONT_BOLD = 'DejaVuSans-Bold'

#: reportlab's built-in CJK CID faces, used as a per-character-run fallback
#: for the CJK text DejaVu Sans has no glyphs for (see :func:`_glyph_face`).
#: They ship with reportlab itself -- metrics plus the Adobe ``Uni*-UCS2-H``
#: CMaps -- so no font file is vendored; text is written as UTF-16 code
#: units, so copy/paste and ``pdftotext`` recover it exactly.
CJK_FONT_CHINESE = 'STSong-Light'
CJK_FONT_JAPANESE = 'HeiseiKakuGo-W5'
CJK_FONT_KOREAN = 'HYSMyeongJo-Medium'

#: For each CJK face, a stdlib codec whose repertoire stands in for the
#: face's Adobe character collection: Adobe-GB1 covers GBK, Adobe-Japan1
#: covers cp932 (JIS X 0208 plus the NEC/IBM extensions) and Adobe-Korea1
#: covers cp949 (all 11,172 Hangul syllables plus the KS X 1001 hanja). A
#: character that does not encode is treated as missing from that face, so
#: e.g. a simplified-Chinese-only ideograph is never handed to the Japanese
#: face (which has no glyph for it) and an unencodable character becomes the
#: visible marker instead of a silent box.
_CJK_FACE_CODECS = {
    CJK_FONT_CHINESE: 'gbk',
    CJK_FONT_JAPANESE: 'cp932',
    CJK_FONT_KOREAN: 'cp949',
}

_KANA, _HANGUL, _HAN = 'kana', 'hangul', 'han'

#: ``(first, last, script)`` codepoint ranges routed to a CJK face. ``_HAN``
#: covers ideographs together with the shared CJK punctuation, symbols and
#: fullwidth forms, which take whichever face the surrounding text suggests
#: (see :func:`_han_face`). Only the Basic Multilingual Plane is
#: listed: the faces' ``UCS2`` encodings cannot address anything above
#: U+FFFF, so supplementary-plane ideographs fall through to the marker.
_CJK_RANGES = (
    (0x1100, 0x11FF, _HANGUL),   # Hangul Jamo
    (0x2E80, 0x2FDF, _HAN),      # CJK / Kangxi radicals
    (0x2FF0, 0x303F, _HAN),      # ideographic description, CJK symbols & punctuation
    (0x3040, 0x30FF, _KANA),     # Hiragana, Katakana
    (0x3100, 0x312F, _HAN),      # Bopomofo
    (0x3130, 0x318F, _HANGUL),   # Hangul compatibility jamo
    (0x3190, 0x31EF, _HAN),      # Kanbun, Bopomofo ext., CJK strokes
    (0x31F0, 0x31FF, _KANA),     # Katakana phonetic extensions
    (0x3200, 0x33FF, _HAN),      # enclosed CJK letters, CJK compatibility
    (0x3400, 0x4DBF, _HAN),      # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF, _HAN),      # CJK Unified Ideographs
    (0xA960, 0xA97F, _HANGUL),   # Hangul Jamo Extended-A
    (0xAC00, 0xD7FF, _HANGUL),   # Hangul syllables, Jamo Extended-B
    (0xF900, 0xFAFF, _HAN),      # CJK compatibility ideographs
    (0xFE30, 0xFE4F, _HAN),      # CJK compatibility forms
    (0xFF00, 0xFF64, _HAN),      # fullwidth ASCII, halfwidth CJK punctuation
    (0xFF65, 0xFF9F, _KANA),     # halfwidth Katakana
    (0xFFA0, 0xFFDC, _HANGUL),   # halfwidth Hangul
    (0xFFE0, 0xFFEE, _HAN),      # fullwidth symbols
)

#: Character shown in place of any codepoint the embedded font cannot draw
#: (see :func:`_prepare_unicode_text`) -- visible corruption, signalling that
#: something was lost, rather than an unreadable ``.notdef`` box that reads as
#: "this rendered fine."
_UNSUPPORTED_CHAR_MARKER = '�'


def _register_unicode_fonts():
    """
    Register the embedded DejaVu Sans faces and the built-in CJK CID faces
    with ``reportlab``, once per process.

    Idempotent on purpose: this module can be imported more than once under
    the test runner / autoreload, and there is no reason to re-parse a ~700kB
    TTF on every call. Registering a face does not put it in every PDF --
    ``reportlab`` only writes the fonts a document actually draws with, so a
    report with no CJK text carries no CJK font objects.
    """
    registered = pdfmetrics.getRegisteredFontNames()
    if UNICODE_FONT not in registered:
        pdfmetrics.registerFont(TTFont(UNICODE_FONT, str(_FONT_DIR / 'DejaVuSans.ttf')))
        pdfmetrics.registerFont(TTFont(UNICODE_FONT_BOLD, str(_FONT_DIR / 'DejaVuSans-Bold.ttf')))
        pdfmetrics.registerFontFamily(
            UNICODE_FONT, normal=UNICODE_FONT, bold=UNICODE_FONT_BOLD,
            italic=UNICODE_FONT, boldItalic=UNICODE_FONT_BOLD,
        )
    for face in _CJK_FACE_CODECS:
        if face in registered:
            continue
        pdfmetrics.registerFont(UnicodeCIDFont(face))
        # The CID faces have no bold/italic variants; map the family onto
        # itself so a run inside <b>/<i> markup still resolves to a font.
        pdfmetrics.registerFontFamily(
            face, normal=face, bold=face, italic=face, boldItalic=face,
        )


_register_unicode_fonts()


def _cjk_script(ch):
    """``'kana'`` / ``'hangul'`` / ``'han'`` for a CJK character, else ``None``."""
    code = ord(ch)
    if code < 0x1100 or code > 0xFFEE:
        return None
    for first, last, script in _CJK_RANGES:
        if first <= code <= last:
            return script
    return None


def _han_face(text):
    """
    The preferred face for the ambiguous CJK characters in *text* --
    ideographs and shared punctuation, which on their own could be Chinese,
    Japanese or Korean. The rest of the value decides: any kana means
    Japanese, otherwise any Hangul means Korean, otherwise Chinese, whose
    GBK-sized repertoire is the broadest and so the safest default.
    """
    scripts = {_cjk_script(c) for c in text}
    if _KANA in scripts:
        return CJK_FONT_JAPANESE
    if _HANGUL in scripts:
        return CJK_FONT_KOREAN
    return CJK_FONT_CHINESE


def _cjk_face_covers(face, ch):
    try:
        ch.encode(_CJK_FACE_CODECS[face])
    except UnicodeEncodeError:
        return False
    return True


def _glyph_face(ch, fontname, han_face):
    """
    The font to draw *ch* in: ``None`` for the base font *fontname*, a CJK
    face name, or ``False`` when no available font has the character.

    Kana prefers the Japanese face, Hangul the Korean one, and everything
    else CJK *han_face* (see :func:`_han_face`); the remaining faces follow
    as fallbacks, so e.g. a simplified-Chinese ideograph inside a Japanese
    filename still lands on a face that has it. CJK characters go to a CJK
    face even where DejaVu happens to have a glyph, so a run of CJK text is
    set in one consistent face.
    """
    script = _cjk_script(ch)
    if script is not None:
        if script == _KANA:
            preferred = CJK_FONT_JAPANESE
        elif script == _HANGUL:
            preferred = CJK_FONT_KOREAN
        else:
            preferred = han_face
        for face in [preferred] + [f for f in _CJK_FACE_CODECS if f != preferred]:
            if _cjk_face_covers(face, ch):
                return face
    if ord(ch) in pdfmetrics.getFont(fontname).face.charToGlyph:
        return None
    return False


def _unsupported_chars(text, fontname):
    """
    The subset of characters in *text* that neither the registered font
    *fontname* nor any CJK fallback face can draw.
    """
    han_face = _han_face(text)
    return sorted({ch for ch in text if _glyph_face(ch, fontname, han_face) is False})


def _prepare_unicode_text(text, field_name, fontname=UNICODE_FONT):
    """
    Coerce *text* to ``str`` and make it safe to draw in *fontname*.

    Every character that neither the font nor a CJK fallback face (see
    :func:`_glyph_face`) has a glyph for is replaced with a visible ``�``
    marker -- degrading loudly, never a silent ``.notdef`` box -- and a
    single warning naming *field_name* and the exact characters lost is
    logged. DejaVu Sans covers Latin-1/Latin Extended, Cyrillic, Greek,
    Hebrew and the core Arabic block (so plain-language Arabic/Urdu survives)
    and the CJK faces cover Chinese, Japanese and Korean; what is left for
    the marker is mainly emoji, scripts neither covers, and supplementary-
    plane ideographs.

    Returns plain text: pass it through :func:`_unicode_markup` to get the
    escaped ``Paragraph`` markup that actually switches fonts per run.
    """
    text = str(text) if text is not None else ''
    if not text:
        return text
    bad = _unsupported_chars(text, fontname)
    if not bad:
        return text
    logger.warning(
        "Field %s contains %d character(s) unsupported by the report fonts "
        "(%r plus the CJK fallback faces); rendering them as %r: %r",
        field_name, len(bad), fontname, _UNSUPPORTED_CHAR_MARKER, ''.join(bad),
    )
    unsupported = set(bad)
    return ''.join(
        ch if ch not in unsupported else _UNSUPPORTED_CHAR_MARKER for ch in text
    )


def _font_runs(text, fontname):
    """
    Split *text* into ``[(face, chunk), ...]`` maximal runs sharing a font,
    where *face* is ``None`` for the base font *fontname* or a CJK face name.

    Expects text already passed through :func:`_prepare_unicode_text`; any
    character still unsupported stays in the base font, exactly as before.
    """
    han_face = _han_face(text)
    runs = []
    for ch in text:
        face = _glyph_face(ch, fontname, han_face) or None
        if runs and runs[-1][0] == face:
            runs[-1][1].append(ch)
        else:
            runs.append((face, [ch]))
    return [(face, ''.join(chars)) for face, chars in runs]


def _unicode_markup(text, fontname=UNICODE_FONT):
    """
    ``Paragraph`` markup for already-sanitised user text: every run is
    XML-escaped first, and only then are CJK runs wrapped in a ``<font>`` tag
    naming their fallback face. The tags are the only markup in the result
    and their names come from this module, never from *text*, so a filename
    such as ``</font><font name="Courier">`` is drawn literally.

    The result is already escaped -- do not pass it through :func:`_esc`.
    """
    parts = []
    for face, chunk in _font_runs(text, fontname):
        escaped = _esc(chunk)
        parts.append(escaped if face is None else f'<font name="{face}">{escaped}</font>')
    return ''.join(parts)


#: Filesystem mode the finished PDF is published with. Mirrors Django's
#: ``FILE_UPLOAD_PERMISSIONS`` (default ``0o644``) so a report sits under
#: ``MEDIA_ROOT`` with the same permissions as every uploaded file — see the
#: chmod in :func:`build_report` for why this has to be stated explicitly.
_PUBLISHED_FILE_MODE = (
    getattr(django_settings, 'FILE_UPLOAD_PERMISSIONS', None) or 0o644
)

# ---------------------------------------------------------------------------
# Visual language — mirrors the product UI palette exactly.
# ---------------------------------------------------------------------------

INK = colors.HexColor('#0a0a0a')
RULE = colors.HexColor('#d4d4d4')
MUTED = colors.HexColor('#6f6f6f')
PANEL_BG = colors.HexColor('#fafafa')
ZEBRA_BG = colors.HexColor('#f5f5f5')
CHIP_NEUTRAL = colors.HexColor('#e5e5e5')
#: Border/text colour for a chip whose severity value is *unrecognised*
#: junk -- deliberately not a colour from SEVERITY_COLORS or CHIP_NEUTRAL, so
#: it cannot be mistaken for a real severity band or for the "no smoke" N/A
#: chip (see _chip_drawing).
CHIP_UNKNOWN_ACCENT = colors.HexColor('#dc2626')

SEVERITY_COLORS = {
    'low': colors.HexColor('#4ade80'),
    'moderate': colors.HexColor('#fbbf24'),
    'high': colors.HexColor('#f87171'),
}
SEVERITY_ORDER = {'low': 1, 'moderate': 2, 'high': 3}
#: `''`/`None` and the pipeline's internal `'none'` sentinel are the same
#: user-facing concept -- "no smoke detected" -- and must render identically
#: (see _chip_drawing). Duplicating the literal `'none'` here rather than
#: importing analysis.models keeps this module's only ORM-layer dependency
#: the already-established one on analysis.models proper, not a sentinel
#: string owned by the pipeline (mlcore/pipeline.py, analysis/worker.py).
_CHIP_NONE_VALUES = frozenset({''})

PAGE_SIZE = A4
MARGIN = 18 * mm
CONTENT_WIDTH = PAGE_SIZE[0] - 2 * MARGIN  # usable flowable width

#: "Up to 6 annotated frames" — the evidence section.
MAX_ANNOTATED_FRAMES = 6
#: A long video must never produce a 400-page PDF.
MAX_DETECTION_ROWS = 200
# Identified-vehicle blocks (each carries two images) are capped separately.
MAX_IDENTIFIED_VEHICLES = 50
PLATE_DISCLAIMER = (
    'Plate readings are automatic and must be checked against the plate '
    'image before any enforcement action.'
)
#: Long edge, in pixels, that every embedded frame is downscaled to.
MAX_IMAGE_EDGE_PX = 900

_FRAME_NUMBER_RE = re.compile(r'(\d+)')

#: Characters a long filename may wrap *after* -- its natural word
#: boundaries -- so a value too wide for its cell reads "sample_truck_" /
#: "smoking.mp4" rather than "sample_truck_smoki" / "ng.mp4" (see
#: :func:`_break_lines`).
_FILENAME_BREAK_AFTER = frozenset('_-./\\ ')

#: Left/right padding of the summary key/value grid's cells, in points --
#: shared with the width the source filename is wrapped to.
_KV_CELL_PADDING = 5

#: Detection rows the "Detections" heading must have room to keep below it
#: (plus the table header) before the section is pushed to the next page.
_DETECTION_ROWS_KEPT_WITH_HEADING = 3

#: Reserved key the analysis worker stashes pipeline-run facts (device,
#: segmenter mode, the annotated-frame list) under, inside the frozen
#: ``settings_snapshot`` JSON — mirrors ``analysis.services.RUNTIME_KEY``.
#: Duplicated as a literal (rather than imported) so this module never gains
#: a hard, import-time dependency on the analysis app's *services* layer —
#: only its already-final ``models`` module is depended on elsewhere, per
#: the same lazy-coupling principle used for ``analysis.serializers``.
_RUNTIME_SNAPSHOT_KEY = '_runtime'


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------

def _esc(text):
    """XML-escape arbitrary text before it goes inside a ``Paragraph``."""
    return _xml_escape(str(text if text is not None else ''))


def _break_lines(text, max_width, measure):
    """
    Break *text* into lines no wider than *max_width*, as measured by
    *measure* (``text -> points``), for a ``Paragraph`` to join with
    ``<br/>``.

    ``reportlab`` itself only wraps at whitespace and otherwise splits a long
    word wherever the line happens to run out, mid-word. Filenames rarely
    contain spaces, so breaks are placed here instead, greedily and only
    right after a :data:`_FILENAME_BREAK_AFTER` character. A single segment
    wider than a whole line is the one case split by character, as a last
    resort -- so every line fits and the value can never overflow its cell.
    """
    segments, current = [], ''
    for ch in text:
        current += ch
        if ch in _FILENAME_BREAK_AFTER:
            segments.append(current)
            current = ''
    if current:
        segments.append(current)

    lines, line = [], ''
    for segment in segments:
        if measure(line + segment) <= max_width:
            line += segment
            continue
        if line:
            lines.append(line)
            line = ''
        if measure(segment) <= max_width:
            line = segment
            continue
        for ch in segment:
            if line and measure(line + ch) > max_width:
                lines.append(line)
                line = ''
            line += ch
    if line:
        lines.append(line)
    return lines


def _truncate(text, limit=52, field_name='filename', fontname=UNICODE_FONT_BOLD,
              font_size=None, max_width=None):
    """
    Truncate long filenames with an ellipsis rather than overflow a cell.

    Sanitised through :func:`_prepare_unicode_text` first, against
    *fontname* -- the font this value is actually drawn in (see
    ``kv_value_unicode`` in :func:`_styles`) -- so any character the
    embedded font cannot show becomes a visible marker rather than a silent
    ``.notdef`` box, before the length-based truncation below ever runs.

    Given *max_width* (and the *font_size* it is drawn at), the result is
    also pre-wrapped to that width at the filename's natural break points
    (see :func:`_break_lines`), lines joined with ``<br/>``, each measured
    and marked up with its CJK runs in their fallback face
    (:func:`_unicode_markup`).
    """
    text = _prepare_unicode_text(text, field_name, fontname=fontname)
    if len(text) > limit:
        text = text[:max(0, limit - 1)] + '…'
    if max_width is None:
        return _unicode_markup(text, fontname=fontname)

    def measure(value):
        return sum(
            pdfmetrics.stringWidth(chunk, face or fontname, font_size)
            for face, chunk in _font_runs(value, fontname)
        )

    lines = _break_lines(text, max_width, measure)
    return '<br/>'.join(_unicode_markup(line, fontname=fontname) for line in lines)


def _fmt_dt(value):
    """
    ``Nov 28, 2026, 14:05 PKT`` -- the web page's own shape, in the zone
    :mod:`reports.report_timezone` picks -- or an em dash. The zone is always
    named: a PDF gets passed on to people in other places, who could not tell
    otherwise.
    """
    if not value:
        return '—'
    if timezone.is_naive(value):
        # Only reachable with USE_TZ off, where Django defines a naive value
        # as being in the default time zone.
        value = timezone.make_aware(value, timezone.get_default_timezone())
    local = to_report_time(value)
    return f"{local:%b} {local.day}, {local:%Y, %H:%M} {_zone_label(local)}"


def _zone_label(value):
    """
    ``UTC`` / ``PKT`` -- the zone abbreviation of the aware datetime
    *value* -- or a ``UTC+05:30``-style offset where the zone has no
    alphabetic abbreviation (several IANA zones only have ``+05``).
    """
    name = value.tzname() or ''
    if name.isalpha():
        return name
    minutes = int(value.utcoffset().total_seconds() // 60)
    sign = '+' if minutes >= 0 else '-'
    hours, minutes = divmod(abs(minutes), 60)
    return f'UTC{sign}{hours:02d}:{minutes:02d}'


def _fmt_pct(value):
    """``0.913`` -> ``91%``."""
    try:
        return f'{float(value) * 100:.0f}%'
    except (TypeError, ValueError):
        return '—'


def _fmt_fixed(value, digits):
    """
    *value* with exactly *digits* decimals, or an em dash.

    Rounds exact halves up, as JavaScript's ``toFixed`` does on the web page.
    Python's own formatting picks the even digit, so a detection at 0.25 s
    would read 0.2s here and 0.3s there.
    """
    try:
        number = Decimal(float(value))
    except (TypeError, ValueError):
        return '—'
    if not number.is_finite():
        return '—'
    return str(number.quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def _fmt_seconds(value):
    """``12.4`` -> ``12.4s``, or an em dash for a missing value."""
    text = _fmt_fixed(value, 1)
    return text if text == '—' else f'{text}s'


def _fmt_length(value):
    """A video's length as the web page shows it: ``75.2`` -> ``1:15``."""
    text = _fmt_fixed(value, 0)
    if text == '—':
        return text
    minutes, seconds = divmod(int(text), 60)
    return f'{minutes}:{seconds:02d}'


def _dominant_severity(severities):
    """The worst severity present in *severities*, or ``None`` if empty."""
    best = None
    for severity in severities:
        if best is None or SEVERITY_ORDER.get(severity, 0) > SEVERITY_ORDER.get(best, 0):
            best = severity
    return best


# ---------------------------------------------------------------------------
# Paragraph styles
# ---------------------------------------------------------------------------

def _styles():
    """Fresh ``ParagraphStyle`` set for one render pass (styles are cheap)."""
    return {
        'wordmark': ParagraphStyle(
            'wordmark', fontName='Helvetica-Bold', fontSize=9.5,
            textColor=MUTED, leading=11,
        ),
        'title': ParagraphStyle(
            'title', fontName='Helvetica-Bold', fontSize=20,
            textColor=INK, leading=23, spaceBefore=1,
        ),
        'h2': ParagraphStyle(
            'h2', fontName='Helvetica-Bold', fontSize=12.5,
            textColor=INK, leading=15, spaceBefore=1,
        ),
        'meta': ParagraphStyle(
            'meta', fontName='Helvetica', fontSize=9,
            textColor=MUTED, leading=12.5,
        ),
        #: Same as 'meta', but in the embedded Unicode font -- for the one
        #: line built from user-supplied text (the analyst's name/email).
        'meta_unicode': ParagraphStyle(
            'meta_unicode', fontName=UNICODE_FONT, fontSize=9,
            textColor=MUTED, leading=12.5,
        ),
        'kv_label': ParagraphStyle(
            'kv_label', fontName='Helvetica', fontSize=8.5,
            textColor=MUTED, leading=11,
        ),
        'kv_value': ParagraphStyle(
            'kv_value', fontName='Helvetica-Bold', fontSize=9.5,
            textColor=INK, leading=12,
        ),
        #: Same as 'kv_value', but in the embedded Unicode font -- for the
        #: one cell built from user-supplied text (the source filename).
        'kv_value_unicode': ParagraphStyle(
            'kv_value_unicode', fontName=UNICODE_FONT_BOLD, fontSize=9.5,
            textColor=INK, leading=12,
        ),
        'body': ParagraphStyle(
            'body', fontName='Helvetica', fontSize=9.5,
            textColor=INK, leading=13,
        ),
        'caption': ParagraphStyle(
            'caption', fontName='Helvetica', fontSize=8,
            textColor=MUTED, leading=10.5,
        ),
        'caption_warn': ParagraphStyle(
            'caption_warn', fontName='Helvetica-Bold', fontSize=8,
            textColor=colors.HexColor('#b45309'), leading=10.5,
        ),
        'muted': ParagraphStyle(
            'muted', fontName='Helvetica-Oblique', fontSize=9,
            textColor=MUTED, leading=12.5,
        ),
        'muted_center': ParagraphStyle(
            'muted_center', fontName='Helvetica-Oblique', fontSize=9,
            textColor=MUTED, leading=12.5, alignment=TA_CENTER,
        ),
        'panel': ParagraphStyle(
            'panel', fontName='Helvetica', fontSize=10.5,
            textColor=INK, leading=14, alignment=TA_CENTER,
        ),
        'cell': ParagraphStyle(
            'cell', fontName='Helvetica', fontSize=8.5,
            textColor=INK, leading=11, alignment=TA_CENTER,
        ),
        'cell_left': ParagraphStyle(
            'cell_left', fontName='Helvetica', fontSize=8.5,
            textColor=INK, leading=11,
        ),
        'disclaimer': ParagraphStyle(
            'disclaimer', fontName='Helvetica', fontSize=8,
            textColor=MUTED, leading=11.5,
        ),
    }


# ---------------------------------------------------------------------------
# Small drawn primitives (chips, bars) — real vector shapes, not images.
# ---------------------------------------------------------------------------

def _chip_drawing(severity, width=28 * mm, height=6 * mm, font_size=8):
    """
    A rounded severity "chip", in the product's palette.

    *severity* is expected to be one of ``'low'`` / ``'moderate'`` /
    ``'high'``, or a value meaning "no smoke": ``None``, ``''`` or the
    pipeline's internal ``'none'`` sentinel (``AnalysisResult
    .overall_severity`` genuinely stores that literal string -- see
    ``mlcore/pipeline.py`` / ``analysis/worker.py`` -- distinct from ``''``
    at the database level, though not to a reader of this report). All three
    "no smoke" spellings render identically as the existing neutral ``N/A``
    chip.

    Any *other* value is not a real severity band. Rendering it with
    ``.upper()`` in the same neutral style as the ``N/A`` case would dress up
    a bad value as a legitimate result the reader could mistake for "no
    smoke" or for a fourth severity; instead it renders in a visibly
    distinct "unknown" style (dashed red outline, no fill) and is logged, so
    a bad value is caught rather than silently legitimised.
    """
    if severity == 'none':
        # Completed run, no confirmed smoke: a verdict, not a missing one.
        fill, stroke, label, text_color = CHIP_NEUTRAL, None, 'NONE', INK
    elif severity is None or severity in _CHIP_NONE_VALUES:
        fill, stroke, label, text_color = CHIP_NEUTRAL, None, 'N/A', INK
    elif severity in SEVERITY_COLORS:
        fill, stroke, label, text_color = SEVERITY_COLORS[severity], None, severity.upper(), INK
    else:
        logger.warning(
            'Unrecognised severity value %r passed to the report chip '
            'renderer; rendering as "unknown" rather than a severity band.',
            severity,
        )
        fill, stroke, label, text_color = None, CHIP_UNKNOWN_ACCENT, 'UNKNOWN', CHIP_UNKNOWN_ACCENT

    drawing = Drawing(width, height)
    rect_kwargs = dict(rx=height / 2, ry=height / 2, fillColor=fill, strokeColor=stroke)
    if stroke is not None:
        rect_kwargs.update(strokeWidth=0.9, strokeDashArray=[2, 1.5])
    drawing.add(Rect(0, 0, width, height, **rect_kwargs))
    drawing.add(String(
        width / 2, height / 2 - font_size * 0.35, label,
        fontName='Helvetica-Bold', fontSize=min(font_size, 6.5) if stroke is not None else font_size,
        fillColor=text_color, textAnchor='middle',
    ))
    return drawing


def _severity_bar_drawing(counts, width=CONTENT_WIDTH, height=8 * mm):
    """A horizontal stacked bar: low/moderate/high, proportional to count."""
    total = sum(counts.values())
    drawing = Drawing(width, height)
    if total <= 0:
        drawing.add(Rect(
            0, 0, width, height, fillColor=PANEL_BG,
            strokeColor=RULE, strokeWidth=0.5,
        ))
        return drawing
    x = 0.0
    for key in ('low', 'moderate', 'high'):
        share = width * (counts.get(key, 0) / total)
        if share > 0:
            drawing.add(Rect(x, 0, share, height, fillColor=SEVERITY_COLORS[key], strokeColor=None))
            x += share
    return drawing


# ---------------------------------------------------------------------------
# Image loading — downscale before embedding (NFR: keep the PDF small & fast).
# ---------------------------------------------------------------------------

def _load_scaled_image(absolute_path, max_width_pt, max_edge_px=MAX_IMAGE_EDGE_PX):
    """
    Open *absolute_path* with PIL, downscale so its long edge is at most
    *max_edge_px* pixels, and return a ``reportlab`` ``Image`` flowable sized
    to *max_width_pt* wide with the aspect ratio preserved.

    Raises whatever PIL/``OSError`` raises on a missing or corrupt file —
    every caller decides individually how to degrade (a caption-only note
    beats aborting the whole report).
    """
    from PIL import Image as PILImage

    with PILImage.open(absolute_path) as source:
        source.load()  # force-read now, so a truncated file fails here.
        image = source.convert('RGB')

    width_px, height_px = image.size
    longest = max(width_px, height_px)
    if longest > max_edge_px:
        scale = max_edge_px / float(longest)
        image = image.resize(
            (max(1, round(width_px * scale)), max(1, round(height_px * scale))),
            PILImage.LANCZOS,
        )

    buffer = BytesIO()
    image.save(buffer, format='JPEG', quality=82)
    buffer.seek(0)

    out_width, out_height = image.size
    height_pt = max_width_pt * (out_height / float(out_width))
    return RLImage(buffer, width=max_width_pt, height=height_pt)


# ---------------------------------------------------------------------------
# Section builders — each returns a list of flowables.
# ---------------------------------------------------------------------------

def _heading(title, styles):
    """A section heading plus the gap below it (*title* is markup)."""
    return [Paragraph(title, styles['h2']), Spacer(1, 2 * mm)]


def _kept_with_heading(title, styles, lead, rest=()):
    """
    A section whose heading can never end a page: the heading is kept on
    the same page as *lead* -- the section's opening, unbreakable block(s) --
    moving to the next page together if they do not both fit. *rest* follows
    outside the keep and is free to flow on to later pages.
    """
    return [KeepTogether(_heading(title, styles) + list(lead))] + list(rest)


def _stacked_height(flowables, width=CONTENT_WIDTH):
    """Height *flowables* take stacked in a frame *width* wide, spacing included."""
    total = 0.0
    for flowable in flowables:
        total += flowable.wrap(width, PAGE_SIZE[1])[1]
        total += flowable.getSpaceBefore() + flowable.getSpaceAfter()
    return total


def _cover_thumbnail(analysis, max_width=42 * mm):
    """A small preview thumbnail for the cover, or ``None`` if unavailable."""
    if not analysis.preview_path:
        return None
    try:
        absolute = from_media_relative(analysis.preview_path)
        return _load_scaled_image(absolute, max_width_pt=max_width)
    except Exception:
        logger.warning(
            'Preview image unavailable for analysis %s; omitting from cover.',
            analysis.analysis_id, exc_info=True,
        )
        return None


def _cover_section(analysis, report_id, generated_at):
    styles = _styles()
    user = analysis.user
    # Both fields are user-supplied free text -- sanitised against, and drawn
    # in, the embedded Unicode font (see 'meta_unicode' in _styles()) rather
    # than Helvetica, which would silently render non-Latin-1 characters as
    # ``.notdef`` boxes; CJK runs switch to a CID fallback face. Already
    # escaped by _unicode_markup -- do not _esc() again.
    analyst_name = _unicode_markup(_prepare_unicode_text(
        user.full_name or user.email, 'analyst name', fontname=UNICODE_FONT,
    ), fontname=UNICODE_FONT)
    analyst_email = _unicode_markup(_prepare_unicode_text(
        user.email, 'analyst email', fontname=UNICODE_FONT,
    ), fontname=UNICODE_FONT)

    left = [
        Paragraph('AUTOSMOKEGUARD', styles['wordmark']),
        Paragraph('Smoke Analysis Report', styles['title']),
        Spacer(1, 2.5 * mm),
        Paragraph(f'Report ID: {_esc(str(report_id)[:8])}', styles['meta']),
        Paragraph(f'Generated: {_esc(_fmt_dt(generated_at))}', styles['meta']),
        Paragraph(f'Analyst: {analyst_name} &lt;{analyst_email}&gt;', styles['meta_unicode']),
    ]

    right = [_chip_drawing(public_severity(analysis.status, analysis.overall_severity), width=32 * mm, height=8 * mm, font_size=9.5)]
    thumbnail = _cover_thumbnail(analysis)
    if thumbnail is not None:
        right.append(Spacer(1, 3 * mm))
        right.append(thumbnail)

    table = Table([[left, right]], colWidths=[CONTENT_WIDTH - 44 * mm, 44 * mm])
    table.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('ALIGN', (1, 0), (1, 0), 'RIGHT'),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
        ('RIGHTPADDING', (0, 0), (-1, -1), 0),
        ('TOPPADDING', (0, 0), (-1, -1), 0),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 0),
    ]))
    return [table, Spacer(1, 3 * mm), HRFlowable(width='100%', thickness=0.75, color=RULE)]


def _summary_section(analysis, media):
    styles = _styles()
    resolution = f'{media.width}x{media.height}' if media.width and media.height else '—'
    length = _fmt_length(media.duration_seconds) if media.duration_seconds else '—'
    elapsed = analysis.duration_seconds
    col = CONTENT_WIDTH / 4.0
    filename_style = styles['kv_value_unicode']

    pairs = [
        # 'Source file' is the one user-supplied value here (an uploaded
        # filename), so it alone is drawn in the embedded Unicode font
        # rather than plain 'kv_value' -- see _truncate(). It is also
        # pre-wrapped to its cell at the filename's own break points, since
        # the cell is narrow and reportlab would otherwise split it mid-word.
        ('Source file', _truncate(
            media.filename, fontname=filename_style.fontName,
            font_size=filename_style.fontSize,
            max_width=col - 2 * _KV_CELL_PADDING,
        ), 'kv_value_unicode'),
        ('Media type', _esc((media.media_type or '').title() or '—'), 'kv_value'),
        ('Resolution', resolution, 'kv_value'),
        ('Video length', length, 'kv_value'),
        ('Uploaded', _esc(_fmt_dt(media.upload_timestamp)), 'kv_value'),
        ('Analysis started', _esc(_fmt_dt(analysis.start_time)), 'kv_value'),
        ('Analysis ended', _esc(_fmt_dt(analysis.end_time)), 'kv_value'),
        ('Processing time', _esc(_fmt_seconds(elapsed) if elapsed is not None else '—'), 'kv_value'),
        ('Frames processed', str(analysis.frames_processed), 'kv_value'),
        ('Vehicle detections', str(analysis.total_vehicles), 'kv_value'),
        ('Smoke regions', str(analysis.total_smoke), 'kv_value'),
        ('Avg. confidence', _fmt_fixed(analysis.avg_confidence, 2), 'kv_value'),
    ]

    rows = []
    for i in range(0, len(pairs), 2):
        chunk = pairs[i:i + 2]
        row = []
        for label, value, value_style in chunk:
            row.append(Paragraph(label, styles['kv_label']))
            row.append(Paragraph(str(value), styles[value_style]))
        if len(chunk) == 1:
            row.extend(['', ''])
        rows.append(row)

    table = Table(rows, colWidths=[col, col, col, col], hAlign='LEFT')
    table.setStyle(TableStyle([
        ('GRID', (0, 0), (-1, -1), 0.4, RULE),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), _KV_CELL_PADDING),
        ('RIGHTPADDING', (0, 0), (-1, -1), _KV_CELL_PADDING),
        ('TOPPADDING', (0, 0), (-1, -1), 3.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5),
    ]))

    severity_row = Table(
        [[Paragraph('Overall severity', styles['kv_label']),
          _chip_drawing(public_severity(analysis.status, analysis.overall_severity), width=col - 6, height=6 * mm)]],
        colWidths=[col, col],
    )
    severity_row.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 0),
    ]))

    blocks = [table, Spacer(1, 2 * mm), severity_row]
    if not _is_image(analysis):
        blocks[1:1] = [Spacer(1, 1.5 * mm), Paragraph(
            'Vehicle detections are counted across the sampled frames; they '
            'are not unique vehicles. The same vehicle is usually detected in '
            'more than one frame.', styles['muted'],
        )]
    return _kept_with_heading('Summary', styles, blocks)


def _severity_section(analysis):
    styles = _styles()
    raw_counts = analysis.severity_counts or {}
    counts = {key: int(raw_counts.get(key, 0) or 0) for key in ('low', 'moderate', 'high')}

    bar = _severity_bar_drawing(counts)

    swatch_size = 3.5 * mm
    legend_cells = []
    for key in ('low', 'moderate', 'high'):
        swatch = Drawing(swatch_size, swatch_size)
        swatch.add(Rect(0, 0, swatch_size, swatch_size, fillColor=SEVERITY_COLORS[key], strokeColor=None))
        legend_cells.append(swatch)
        legend_cells.append(Paragraph(key.title(), styles['kv_label']))
        legend_cells.append(Paragraph(str(counts[key]), styles['kv_value']))

    legend_col = CONTENT_WIDTH / 9.0
    legend = Table([legend_cells], colWidths=[legend_col] * 9, hAlign='LEFT')
    legend.setStyle(TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 2),
        ('RIGHTPADDING', (0, 0), (-1, -1), 2),
    ]))

    return _kept_with_heading(
        'Severity Distribution', styles, [bar, Spacer(1, 3 * mm), legend],
    )


def _annotated_frame_paths(analysis, limit):
    """
    Absolute paths of the frames to embed, preferring the worker's own
    ``settings_snapshot['_runtime']['annotated_frames']`` list (the exact
    frames the pipeline judged "interesting", stored MEDIA_ROOT-relative) and
    falling back to a directory listing of ``analyses/<id>/frames/`` when
    that stash is absent — the normal case for a report built straight from
    ORM fixtures (the test suite) rather than a real pipeline run.
    """
    runtime = (analysis.settings_snapshot or {}).get(_RUNTIME_SNAPSHOT_KEY)
    if isinstance(runtime, dict):
        stashed = [f for f in (runtime.get('annotated_frames') or []) if f]
        if stashed:
            return [from_media_relative(relative) for relative in stashed[:limit]]

    frames_dir = analysis_artifact_dir(analysis.analysis_id, 'frames', create=False)
    if not frames_dir.is_dir():
        return []
    return sorted(
        p for p in frames_dir.iterdir()
        if p.is_file() and p.suffix.lower() in ('.jpg', '.jpeg', '.png')
    )[:limit]


def _gather_annotated_frames(analysis, limit=MAX_ANNOTATED_FRAMES):
    """
    Up to *limit* annotated frame images for this analysis, each paired with
    the best metadata we can recover: the frame number (parsed from the
    filename), a timestamp and the worst severity present, both matched via
    any ``DetectedVehicle`` rows that share that frame number.

    Returns ``[]`` when no frames can be found by any means — must not raise.
    """
    files = _annotated_frame_paths(analysis, limit)
    if not files:
        return []

    vehicles_by_frame = {}
    for vehicle in analysis.vehicles.prefetch_related('smoke_regions').all():
        if vehicle.frame_number is not None:
            vehicles_by_frame.setdefault(vehicle.frame_number, []).append(vehicle)

    items = []
    for path in files:
        match = _FRAME_NUMBER_RE.search(path.stem)
        frame_number = int(match.group(1)) if match else None
        vehicles_here = vehicles_by_frame.get(frame_number, [])
        timestamp = next(
            (v.timestamp_seconds for v in vehicles_here if v.timestamp_seconds is not None),
            None,
        )
        severities = [
            region.severity
            for vehicle in vehicles_here
            for region in vehicle.smoke_regions.all()
        ]
        items.append({
            'path': path,
            'frame_number': frame_number,
            'timestamp': timestamp,
            'severity': _dominant_severity(severities),
        })
    return items


def _is_image(analysis):
    """A photo has no timeline, so its detections have no time to show."""
    return analysis.media.media_type == MEDIA_TYPE_IMAGE


def _evidence_section(analysis):
    styles = _styles()
    is_image = _is_image(analysis)

    try:
        frames = _gather_annotated_frames(analysis)
    except Exception:
        logger.warning(
            'Could not list annotated frames for analysis %s.',
            analysis.analysis_id, exc_info=True,
        )
        frames = []

    if not frames:
        return _kept_with_heading('Annotated Evidence', styles, [
            Paragraph('No annotated frames are available for this analysis.', styles['muted']),
        ])

    cell_width = (CONTENT_WIDTH - 4 * mm) / 2.0
    grid_rows = []
    current_row = []
    for item in frames:
        try:
            image = _load_scaled_image(item['path'], max_width_pt=cell_width)
        except Exception:
            logger.warning('Skipping unreadable annotated frame %s.', item['path'], exc_info=True)
            cell = [Paragraph(f"Frame unavailable: {_esc(item['path'].name)}", styles['muted_center'])]
        else:
            bits = []
            if item['frame_number'] is not None:
                bits.append(f"Frame {item['frame_number']}")
            if item['timestamp'] is not None and not is_image:
                bits.append(_fmt_seconds(item['timestamp']))
            bits.append((item['severity'] or 'no smoke').title())
            cell = [image, Spacer(1, 1.5 * mm), Paragraph(_esc(' · '.join(bits)), styles['caption'])]
        current_row.append(cell)
        if len(current_row) == 2:
            grid_rows.append(current_row)
            current_row = []
    if current_row:
        current_row.append('')
        grid_rows.append(current_row)

    # One single-row table per grid row (identical to one table split at
    # its row boundaries, which is all an image grid can do anyway), so the
    # heading can be kept with exactly the first row of frames.
    grid_style = TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('LEFTPADDING', (0, 0), (-1, -1), 2),
        ('RIGHTPADDING', (0, 0), (-1, -1), 2),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 9),
    ])
    row_tables = []
    for grid_row in grid_rows:
        row_table = Table([grid_row], colWidths=[cell_width + 4 * mm, cell_width + 4 * mm], hAlign='LEFT')
        row_table.setStyle(grid_style)
        row_tables.append(row_table)
    return _kept_with_heading('Annotated Evidence', styles, row_tables[:1], row_tables[1:])


def _detections_section(analysis):
    styles = _styles()

    total = analysis.vehicles.count()
    if total == 0:
        panel = Table(
            [[Paragraph('No vehicles were detected in this media.', styles['panel'])]],
            colWidths=[CONTENT_WIDTH],
        )
        panel.setStyle(TableStyle([
            ('BOX', (0, 0), (-1, -1), 0.6, RULE),
            ('BACKGROUND', (0, 0), (-1, -1), PANEL_BG),
            ('TOPPADDING', (0, 0), (-1, -1), 9),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 9),
        ]))
        return _kept_with_heading('Detections', styles, [panel])

    vehicles = list(
        analysis.vehicles.select_related('identified_vehicle')
        .prefetch_related('smoke_regions').all()[:MAX_DETECTION_ROWS]
    )

    header = ['#', 'Vehicle', 'Plate', 'Frame', 'Timestamp', 'Conf.', 'Severity', 'Score', 'Box fill']
    rows = [header]
    for index, vehicle in enumerate(vehicles, start=1):
        smoke_regions = list(vehicle.smoke_regions.all())
        primary = smoke_regions[0] if smoke_regions else None
        unidentified = vehicle.vehicle_type == VEHICLE_UNIDENTIFIED
        rows.append([
            str(index),
            Paragraph(_esc(vehicle.get_vehicle_type_display()), styles['cell']) if unidentified
                else _esc((vehicle.vehicle_type or '').title()),
            Paragraph(_plate_cell(vehicle.identified_vehicle), styles['cell']),
            str(vehicle.frame_number) if vehicle.frame_number is not None else '—',
            _fmt_seconds(vehicle.timestamp_seconds) if vehicle.timestamp_seconds is not None else '—',
            '—' if unidentified else _fmt_fixed(vehicle.confidence, 2),
            _chip_drawing(primary.severity, width=20 * mm, height=5 * mm, font_size=7) if primary
                else Paragraph('none', styles['cell']),
            _fmt_fixed(primary.intensity, 2) if primary else '—',
            _fmt_pct(primary.area_ratio) if primary else '—',
        ])

    col_widths = [
        0.05, 0.12, 0.17, 0.08, 0.10, 0.09, 0.17, 0.10, 0.12,
    ]
    if _is_image(analysis):
        time_column = header.index('Timestamp')
        for row in rows:
            del row[time_column]
        # The freed width goes to the plate, the column that wraps first.
        col_widths[header.index('Plate')] += col_widths.pop(time_column)
    col_widths = [CONTENT_WIDTH * w for w in col_widths]

    base_style = [
        ('BACKGROUND', (0, 0), (-1, 0), INK),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 0), (-1, -1), 8.5),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.3, RULE),
        ('TOPPADDING', (0, 0), (-1, -1), 3.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5),
    ]
    style = list(base_style)
    for row_index in range(1, len(rows)):
        if row_index % 2 == 0:
            style.append(('BACKGROUND', (0, row_index), (-1, row_index), ZEBRA_BG))
    table = Table(rows, colWidths=col_widths, repeatRows=1, hAlign='LEFT')
    table.setStyle(TableStyle(style))

    lead = _heading('Detections', styles)
    if total > MAX_DETECTION_ROWS:
        # Stated up front, before the table, so nobody reads a capped table
        # as the complete result. The cap itself stays: it is what keeps a
        # long video from producing a several-hundred-page PDF.
        lead += [
            Paragraph(
                f'Showing the first {MAX_DETECTION_ROWS} of {total} detections — '
                'full data in the AutoSmokeGuard web app / API.',
                styles['muted'],
            ),
            Spacer(1, 1.5 * mm),
        ]

    # The table is far too long to keep together with its heading, so only
    # demand room for the heading, the header row and the first few rows:
    # less than that left on the page and the section starts on the next.
    probe = Table(rows[:1 + _DETECTION_ROWS_KEPT_WITH_HEADING], colWidths=col_widths)
    probe.setStyle(TableStyle(base_style))
    blocks = [CondPageBreak(_stacked_height(lead + [probe]))] + lead + [table]
    if analysis.total_smoke == 0:
        blocks.append(Spacer(1, 1.5 * mm))
        blocks.append(Paragraph(
            'No smoke was detected on any vehicle in this analysis.', styles['muted'],
        ))
    if any(vehicle.smoke_regions.all() for vehicle in vehicles):
        blocks.append(Spacer(1, 1.5 * mm))
        blocks.append(Paragraph(
            '“Box fill”: how much of the box in which the smoke was measured is '
            'smoke. It does not say how large the smoke is.', styles['muted'],
        ))
    if any(vehicle.vehicle_type == VEHICLE_UNIDENTIFIED for vehicle in vehicles):
        blocks.append(Spacer(1, 1.5 * mm))
        blocks.append(Paragraph(
            '“Vehicle not identified”: smoke that could not be assigned to one of the detected vehicles. '
            'It is not counted as a vehicle detection.', styles['muted'],
        ))
    return blocks


# ---------------------------------------------------------------------------
# Number plates
# ---------------------------------------------------------------------------

def _plate_display(text):
    """``LEA1234`` -> ``LEA-1234`` (imported lazily: mlcore is heavy-ish)."""
    if not text:
        return ''
    try:
        from mlcore.plates.formats import display
        return display(text)
    except Exception:
        return text


def _plate_cell(identified):
    """Plate text + marker for the detections table; ``—`` when nothing usable."""
    if identified is None:
        return '\u2014'
    marker = None
    if identified.plate_source == PLATE_SOURCE_OFFICER and identified.plate_text:
        marker = 'officer'
    elif identified.plate_status == PLATE_READ:
        marker = 'auto'
    elif identified.plate_status == PLATE_UNCERTAIN:
        marker = 'uncertain'
    if marker is None or not identified.plate_text:
        return '\u2014'
    return f'{_esc(_plate_display(identified.plate_text))}<br/>({marker})'


def _plate_status_label(identified):
    if identified.plate_source == PLATE_SOURCE_OFFICER:
        who = ''
        corrector = identified.plate_corrected_by
        if corrector is not None:
            who = f' {corrector.get_full_name()}'
        when = ''
        if identified.plate_corrected_at:
            when = f' on {_fmt_dt(identified.plate_corrected_at)}'
        return f'Corrected by officer{who}{when}'
    return {
        'read': 'Read automatically',
        'uncertain': 'Uncertain \u2014 check the image',
        'unreadable': 'Unreadable',
        'not_found': 'No plate found',
        'skipped': 'Plate reading skipped',
    }.get(identified.plate_status, 'No plate found')


def _artifact_image(analysis, relative_path, max_width_pt, max_edge_px):
    """
    Scaled image for an artifact path, or ``None``.  The path must resolve
    inside this analysis's own folder; anything else (or a missing/corrupt
    file) yields ``None`` -- never an exception.
    """
    if not relative_path:
        return None
    try:
        absolute = from_media_relative(relative_path)
        folder = os.path.realpath(
            str(analysis_artifact_dir(analysis.analysis_id, create=False)))
        if not os.path.realpath(str(absolute)).startswith(folder + os.sep):
            logger.warning('Plate artifact outside analysis folder for analysis %s; skipped.',
                           analysis.analysis_id)
            return None
        return _load_scaled_image(absolute, max_width_pt=max_width_pt,
                                  max_edge_px=max_edge_px)
    except Exception:
        logger.warning('Plate artifact unreadable for analysis %s.',
                       analysis.analysis_id, exc_info=True)
        return None


_PLATE_RUN_DEFAULT_REASONS = {
    'off': 'Plate reading was switched off for this analysis.',
    'unavailable': 'Plate reading was not available for this analysis.',
    'failed': 'Plate reading failed for this analysis.',
}


def _identified_vehicles_section(analysis):
    styles = _styles()
    status = analysis.plate_run_status
    if status != 'ran':
        # Always the friendly sentence; the technical reason (when there is
        # one) follows in caption style.
        line = _PLATE_RUN_DEFAULT_REASONS.get(
            status, 'Plate reading did not run for this analysis.')
        lead = [Paragraph(_esc(line), styles['muted'])]
        if analysis.plate_run_reason:
            lead.append(Paragraph(_esc(analysis.plate_run_reason), styles['caption']))
        # Officer corrections are authoritative whether or not the automatic
        # reader ran, so they are still listed.
        smoking = IdentifiedVehicle.objects.filter(
            analysis=analysis, plate_source=PLATE_SOURCE_OFFICER,
        ).select_related('plate_corrected_by')
        total = smoking.count()
        if total == 0:
            return _kept_with_heading('Identified vehicles', styles, lead)
        lead.append(Spacer(1, 2 * mm))
    else:
        smoking = IdentifiedVehicle.objects.filter(analysis=analysis).filter(
            Exists(SmokeRegion.objects.filter(vehicle__identified_vehicle=OuterRef('pk')))
        ).select_related('plate_corrected_by')
        total = smoking.count()
        lead = [Paragraph(PLATE_DISCLAIMER, styles['muted']), Spacer(1, 2 * mm)]
    if total == 0:
        return _kept_with_heading('Identified vehicles', styles, lead + [
            Paragraph('No identified vehicle had smoke detected.', styles['muted']),
        ])
    if total > MAX_IDENTIFIED_VEHICLES:
        lead += [Paragraph(
            f'Showing the first {MAX_IDENTIFIED_VEHICLES} of {total} identified '
            'vehicles with smoke \u2014 full data in the AutoSmokeGuard web app / API.',
            styles['muted']), Spacer(1, 1.5 * mm)]

    plate_w, crop_w = 52 * mm, 40 * mm
    block_style = TableStyle([
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('BOX', (0, 0), (-1, -1), 0.4, RULE),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ])
    blocks = []
    for ident in smoking.order_by('track_index')[:MAX_IDENTIFIED_VEHICLES]:
        plate_img = _artifact_image(analysis, ident.plate_image_path, plate_w, 400)
        crop_img = _artifact_image(analysis, ident.crop_path, crop_w, 300)
        shown = _esc(_plate_display(ident.plate_text)) if ident.plate_text else '\u2014'
        officer = ident.plate_source == PLATE_SOURCE_OFFICER
        uncertain = ident.plate_status == PLATE_UNCERTAIN and not officer
        if uncertain:
            head = Paragraph(f'{shown} (unverified)', styles['body'])
            caption_style = styles['caption_warn']
        else:
            head = Paragraph(f'<b>{shown}</b>', styles['body'])
            caption_style = styles['caption']
        info = [head, Paragraph(_esc(_plate_status_label(ident)), caption_style)]
        if officer:
            if ident.plate_text_auto:
                conf = (f' ({_fmt_pct(ident.plate_confidence)})'
                        if ident.plate_confidence is not None else '')
                info.append(Paragraph(
                    f'Automatic reading: {_esc(_plate_display(ident.plate_text_auto))}{conf}',
                    styles['caption']))
        elif ident.plate_confidence is not None:
            info.append(Paragraph(f'Confidence {_fmt_pct(ident.plate_confidence)}', styles['caption']))
        info.append(Paragraph(_esc((ident.vehicle_type or '').title()), styles['caption']))
        row = [
            plate_img or Paragraph('No plate image', styles['muted']),
            info,
            crop_img or Paragraph('No vehicle image', styles['muted']),
        ]
        table = Table([row], colWidths=[plate_w + 4 * mm, CONTENT_WIDTH - plate_w - crop_w - 8 * mm, crop_w + 4 * mm],
                      hAlign='LEFT')
        table.setStyle(block_style)
        blocks.append(table)
        blocks.append(Spacer(1, 2 * mm))
    return _kept_with_heading('Identified vehicles', styles, lead + blocks[:1], blocks[1:])


def _runtime_info(analysis):
    """
    ``(device, segmenter_mode)`` for the methodology section.

    Preferred source is the worker's own stash at ``settings_snapshot
    ['_runtime']`` — the exact device and segmenter mode *that analysis run*
    actually used, which is what makes the section reproducible.  When that is
    absent (an ORM-only fixture, or an older row predating the stash), this
    falls back to a best-effort guess of the *current* runtime instead; both
    lookups are wrapped defensively so a broken/absent ``mlcore``/``torch``
    install degrades the methodology section rather than crashing the report.
    """
    runtime = (analysis.settings_snapshot or {}).get(_RUNTIME_SNAPSHOT_KEY)
    if isinstance(runtime, dict):
        device = runtime.get('device') or ''
        segmenter_mode = runtime.get('segmenter_mode') or ''
        if device and segmenter_mode:
            return device, segmenter_mode

    device = 'cpu'
    try:
        from mlcore.config import device_string, get_device
        device = device_string(get_device())
    except Exception:
        logger.warning('Could not resolve the compute device for the report.', exc_info=True)

    segmenter_mode = 'classical'
    try:
        weights = Path(django_settings.ASG['SEGMENTER_WEIGHTS'])
        if weights.is_file() and weights.stat().st_size > 0:
            segmenter_mode = 'unet'
    except Exception:
        logger.warning('Could not resolve the segmenter mode for the report.', exc_info=True)

    return device, segmenter_mode


def _vehicle_detector_name(analysis):
    """
    The vehicle detector *this* analysis used: ``settings_snapshot['model']``, which
    the worker sets to the one that ran, and why the smoke map had to do without its
    own detector, if it did (``mlcore.pipeline``, ``result["vehicle_detector"]``).
    """
    snapshot = analysis.settings_snapshot or {}
    runtime = snapshot.get(_RUNTIME_SNAPSHOT_KEY)
    detector = runtime.get('vehicle_detector') if isinstance(runtime, dict) else None
    reason = detector.get('reason') if isinstance(detector, dict) else ''
    name = re.sub(r'^yolo', 'YOLO', str(snapshot.get('model') or 'YOLO'))
    return f'{name} (Ultralytics)' + (f'; {reason}' if reason else '')


_SMOKE_MAP_NAME = 'Smoke map (DINOv3)'


def _smoke_detector_name(analysis, segmenter_mode):
    """
    The smoke detector *this* analysis used, from the worker's record of the run
    (``settings_snapshot['_runtime']['smoke_source']``; written by
    ``mlcore.pipeline``).  Worded like the launcher and the README.  Rows without
    that record say so: today's configuration does not tell what ran then.
    """
    runtime = (analysis.settings_snapshot or {}).get(_RUNTIME_SNAPSHOT_KEY)
    source = runtime.get('smoke_source') if isinstance(runtime, dict) else None
    source = source if isinstance(source, dict) else {}
    detector = source.get('detector')
    reason = str(source.get('reason') or '')
    # Why the smoke map did not run although it should have: the end of the reason
    # (mlcore.pipeline.SMOKE_REASON_NO_MAP).
    _own, marker, why = reason.partition('smoke map not used: ')
    no_map = marker + why
    if detector == 'dinov3_smoke_map':
        motion = source.get('motion_reader')
        corrected = isinstance(motion, dict) and motion.get('used')
        return _SMOKE_MAP_NAME + (', with the motion reader' if corrected else '')
    if detector == 'dbnet+smokeunet':
        return 'DB-Net regions confirmed by SmokeUNet' + (f' ({no_map})' if no_map else '')
    if detector == 'none':
        return f'None ({reason})' if reason else 'None'
    if detector != 'smokeunet_exhaust_roi':
        return 'Not recorded for this analysis'

    name = ('Classical' if segmenter_mode == 'classical' else 'SmokeUNet') + ' exhaust ROI'
    status = source.get('status')
    if status == 'still_image':
        is_video = analysis.media.media_type == 'video'
        kind = 'video with a single sampled frame' if is_video else 'still image'
        return f"{name} ({'; '.join(filter(None, (kind, no_map)))})"
    if status == 'off':
        return f'{name} (DB-Net switched off)'
    if status == 'fallback':
        return f'{name} (fallback: {reason})' if reason else f'{name} (fallback)'
    return name


def _second_vehicle_detector_note(analysis):
    """
    The second vehicle detector of a video on the smoke map, or why it was left out;
    ``None``: none was wanted, or the analysis is older than the record.
    """
    runtime = (analysis.settings_snapshot or {}).get(_RUNTIME_SNAPSHOT_KEY)
    source = runtime.get('smoke_source') if isinstance(runtime, dict) else None
    if not isinstance(source, dict) or 'second_vehicle_detector' not in source:
        return None
    if source['second_vehicle_detector']:
        return 'YOLO26-L trained on Objects365 (Ultralytics), adds vehicles the first detector missed'
    reason = str(source.get('second_vehicle_detector_reason') or '')
    if 'without a GPU' in reason:
        return 'Not used: this machine has no graphics processor (GPU).'
    if reason.startswith('it failed on sampled frame'):
        return 'Stopped during the video because it failed; the first detector did the rest.'
    return 'Not used: it was not available.'


def _helper_boxes_note(analysis):
    """What helper boxes (``mlcore.smoke_helpers``) added to this report, if the analysis used them, else ``None``."""
    runtime = (analysis.settings_snapshot or {}).get(_RUNTIME_SNAPSHOT_KEY)
    record = runtime.get('smoke_helper_boxes') if isinstance(runtime, dict) else None
    if not isinstance(record, dict) or not record.get('used'):
        return None
    note = ('Used in the smoke check only. A vehicle detected below the confidence threshold is listed only '
            'if its smoke was confirmed, as type “Vehicle” when its kind is not certain.')
    failure = record.get('failure')
    return f'{note} The step stopped early because of an error ({failure}).' if failure else note


def _methodology_section(analysis):
    styles = _styles()
    device, segmenter_mode = _runtime_info(analysis)
    snapshot = analysis.settings_snapshot or {}

    labelled = [
        ('confidence_threshold', 'Detector confidence threshold'),
        ('smoke_mask_threshold', 'Smoke mask threshold'),
        ('severity_low_max', 'Low / moderate boundary'),
        ('severity_moderate_max', 'Moderate / high boundary'),
        ('frame_sample_rate', 'Frame sample rate'),
        ('max_video_seconds', 'Max video length (s)'),
    ]
    smoke_detector = _smoke_detector_name(analysis, segmenter_mode)
    rows = [['Setting', 'Value']]
    for key, label in labelled:
        if key in snapshot:
            rows.append([label, _esc(snapshot[key])])
    # Paragraphs, because a reason can need more than one line.
    rows.append(['Vehicle detector', Paragraph(_esc(_vehicle_detector_name(analysis)), styles['cell_left'])])
    second = _second_vehicle_detector_note(analysis)
    if second:
        rows.append(['Second vehicle detector', Paragraph(_esc(second), styles['cell_left'])])
    rows.append(['Smoke detector', Paragraph(_esc(smoke_detector), styles['cell_left'])])
    helper_boxes = _helper_boxes_note(analysis)
    if helper_boxes:
        rows.append(['Low-confidence vehicle boxes', Paragraph(_esc(helper_boxes), styles['cell_left'])])
    # The segmenter is the backup model: not part of a result of the smoke map.
    if not smoke_detector.startswith((_SMOKE_MAP_NAME, 'None')):
        rows.append(['Segmenter mode', _esc(segmenter_mode)])
    rows.append(['Compute device', _esc(device)])

    table = Table(rows, colWidths=[CONTENT_WIDTH * 0.42, CONTENT_WIDTH * 0.58],
                  repeatRows=1, hAlign='LEFT')
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), INK),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 8.5),
        ('GRID', (0, 0), (-1, -1), 0.3, RULE),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('LEFTPADDING', (0, 0), (-1, -1), 5),
        ('TOPPADDING', (0, 0), (-1, -1), 3.5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 3.5),
    ]))
    return _kept_with_heading('Methodology &amp; Thresholds', styles, [table])


def _disclaimer_section(analysis):
    styles = _styles()
    # The two formulas of mlcore.intensity.
    if _smoke_detector_name(analysis, '').startswith(_SMOKE_MAP_NAME):
        score = ('says how large the smoke is, in the picture and beside its vehicle, and to a small part how '
                 'clearly it can be seen')
    else:
        score = 'is the vehicle detector’s confidence multiplied by the plume’s size and darkness'
    text = (
        'This report was generated automatically by AutoSmokeGuard’s vehicle '
        'detection and smoke segmentation pipeline, without human review. It is '
        'intended as supporting evidence for further investigation, not as a '
        'legal certification of an emissions violation. Each smoke region’s '
        f'severity score (0-1) {score}; the bands (low / moderate / high) '
        'apply the boundaries configured in the system at the time of '
        'analysis, each boundary inclusive — see “Methodology &amp; '
        'Thresholds” above for the exact values used.'
    )
    return [
        Spacer(1, 4 * mm),
        HRFlowable(width='100%', thickness=0.5, color=RULE),
        Spacer(1, 2 * mm),
        Paragraph(text, styles['disclaimer']),
    ]


# ---------------------------------------------------------------------------
# Header / footer — the "standard canvas-counting trick": buffer every page,
# then redraw with the true page count once it is known, on ``save()``.
# ---------------------------------------------------------------------------

class _NumberedCanvas(pdfcanvas.Canvas):
    """A canvas that can print "Page N of M" with a correct M."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages):
        width, height = PAGE_SIZE

        # Header rule, just inside the top margin gutter.
        header_y = height - MARGIN + 6
        self.setStrokeColor(RULE)
        self.setLineWidth(0.75)
        self.line(MARGIN, header_y, width - MARGIN, header_y)
        self.setFont('Helvetica', 7.5)
        self.setFillColor(MUTED)
        self.drawString(MARGIN, header_y + 3, 'AutoSmokeGuard — Smoke Analysis Report')

        # Footer rule plus "Page N of M", just inside the bottom margin gutter.
        footer_y = MARGIN - 10
        self.setStrokeColor(RULE)
        self.setLineWidth(0.5)
        self.line(MARGIN, footer_y + 9, width - MARGIN, footer_y + 9)
        self.setFont('Helvetica', 7.5)
        self.setFillColor(MUTED)
        self.drawString(MARGIN, footer_y, 'Automatically generated — supporting evidence, not a certification.')
        self.drawRightString(width - MARGIN, footer_y, f'Page {self._pageNumber} of {total_pages}')


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def count_pdf_pages(path):
    """
    Count ``/Type /Page`` objects in a raw PDF, minus the one ``/Type
    /Pages`` container object (whose dictionary name is a superstring match).

    Used as the authoritative ``page_count`` because it needs no PDF-parsing
    dependency (none is installed) beyond the bytes ``reportlab`` itself just
    wrote.
    """
    raw = Path(path).read_bytes()
    return max(raw.count(b'/Type /Page') - raw.count(b'/Type /Pages'), 0)


def build_report(analysis, report_id, output_path):
    """
    Render the full "Smoke Analysis Report" PDF for *analysis* to
    *output_path* and return its page count.

    ``report_id`` is accepted separately from *analysis* (rather than read
    off a ``GeneratedReport`` row) because :mod:`reports.services` calls this
    before the row exists for a first-time generation — the id it hands in is
    the one the row will be saved under.

    The write is **atomic** (review finding F11).  ``output_path`` is a
    stable, publicly reachable location: ``GET /api/download-report/{id}``
    streams it, and a forced regeneration reuses the same ``report_id`` and
    therefore the same path on purpose, so a shared link keeps working.
    Handing that path straight to reportlab meant a second renderer — a
    double-clicked Download button against a row whose file had gone
    missing, two gunicorn threads, a cron re-render — truncated the file
    another request was already streaming, and made ``stat().st_size``
    report a half-written length.

    So the story is rendered into a uniquely named temporary file *in the
    same directory* and moved onto ``output_path`` with :func:`os.replace`,
    which is atomic on POSIX and, since Python 3.3, on Windows too.  Same
    directory matters: it guarantees the same filesystem, which is what
    makes the move a rename instead of a copy.  A reader that already has
    the old file open keeps reading it to the end; a reader that opens after
    the move gets a complete new file.  Nobody ever observes a partial one.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    media = analysis.media
    generated_at = timezone.now()

    story = []
    story.extend(_cover_section(analysis, report_id, generated_at))
    story.append(Spacer(1, 4 * mm))
    story.extend(_summary_section(analysis, media))
    story.append(Spacer(1, 4 * mm))
    story.extend(_severity_section(analysis))
    story.append(Spacer(1, 4 * mm))
    story.extend(_evidence_section(analysis))
    story.append(Spacer(1, 4 * mm))
    story.extend(_detections_section(analysis))
    story.append(Spacer(1, 4 * mm))
    story.extend(_identified_vehicles_section(analysis))
    story.append(Spacer(1, 4 * mm))
    story.extend(_methodology_section(analysis))
    story.extend(_disclaimer_section(analysis))

    # mkstemp (not a bare uuid name) so the reservation is made by the
    # kernel with O_EXCL: two renderers can never pick the same scratch
    # name. The descriptor is closed immediately — reportlab wants a path,
    # and on Windows a second open of a still-held handle fails.
    handle, temporary = tempfile.mkstemp(
        dir=str(output_path.parent),
        prefix=f'.{output_path.stem}.',
        suffix='.partial.pdf',
    )
    os.close(handle)

    try:
        doc = SimpleDocTemplate(
            temporary,
            pagesize=PAGE_SIZE,
            leftMargin=MARGIN, rightMargin=MARGIN,
            topMargin=MARGIN, bottomMargin=MARGIN,
            title='Smoke Analysis Report — AutoSmokeGuard',
            author='AutoSmokeGuard',
        )
        doc.build(story, canvasmaker=_NumberedCanvas)

        # Counted off the temporary file: after the replace the name may
        # already belong to a *different* renderer's output.
        page_count = count_pdf_pages(temporary)

        # mkstemp creates 0600, but a rename carries the mode with it, so
        # the published PDF would end up unreadable by anyone but the app
        # user — and in the shipped deployment nginx serves MEDIA_ROOT
        # directly. Restore the mode every other file under MEDIA_ROOT gets,
        # which is what reportlab writing through the umask used to give us.
        os.chmod(temporary, _PUBLISHED_FILE_MODE)

        os.replace(temporary, output_path)
        temporary = None
    finally:
        if temporary is not None:
            # The render blew up part-way; do not leave a .partial.pdf behind.
            try:
                os.unlink(temporary)
            except OSError:                       # pragma: no cover - best effort
                logger.warning('Could not remove the partial render at %s',
                               temporary, exc_info=True)

    return page_count

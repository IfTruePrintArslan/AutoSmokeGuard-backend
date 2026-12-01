"""Measure the number-plate reader on real Pakistani plates; pick its threshold.

Data
    P-LPCD's ``PR-LPCD`` half (Zenodo doi:10.5281/zenodo.17182320): 650 real
    photos of Punjab plates -- mostly two-row motorcycle plates -- each cropped
    to the plate, labelled with one YOLO box per character.  Fetch it with
    ``python tools/fetch_plpcd.py``.  Its images may never be committed
    (CC BY 4.0 on Zenodo, CC BY-NC 4.0 in its README); only the file list,
    hashes and texts in ``plpcd_split.json`` are.

Plate text
    Rebuilt from the character boxes by row (:func:`rebuild_text`): the rows
    are found along the plate's own tilt, each row is read left to right, and
    the 2-digit registration year -- the digits after the letter group on row
    1, or the small digits set beside it -- is split off.  A series letter,
    printed in the year's column (under it, beside it, or level with row 2),
    follows the letter group as in the product's own text rules: both
    ``LEM 16-over-A / 6660`` and ``LEA 16 / 8674 A`` read as core
    ``LEMA6660`` / ``LEAA8674``, year ``16``.  Labels that do not fit a
    Pakistani plate (letters inside the digits, 5 main digits, a 1- or 3-digit
    year...) are excluded, with the reason, rather than guessed.

Split
    ``plpcd_split.json`` is plate-disjoint: files are grouped by plate text,
    texts one edit apart are grouped too (a mislabelled character must not
    leak a plate across the split), and ~30% of the groups go to ``test``.
    The dataset's own train/val split leaks plates and is ignored.  The test
    split is frozen: never train or tune on it.  ``--build-split`` refuses to
    change which files are in it (``--force-new-split`` writes a different
    file instead), and a test pins a digest of its file names.

    **PS-LPCD's ``images/test_150``, ``test_500`` and ``test_650`` folders are
    byte-identical copies of the PR-LPCD photos** (all 650; checked by CRC32
    and size in the archive's central directory).  PS-LPCD's ``train`` and
    ``val`` folders are synthetic and contain none.  Any training or
    pretraining set built from P-LPCD must pass
    :func:`assert_disjoint_from_test` (sha256 against the test split), or the
    test numbers below stop meaning anything.

Evaluation
    The OCR model reads whole plate crops and P-LPCD images *are* plate
    crops, so each image goes straight to :class:`~mlcore.plates.ocr.PlateOCR`
    and then through the product's own rules (layout from the crop's
    height/width, :func:`~mlcore.plates.combine.combine`), exactly as
    :class:`~mlcore.plates.reader.PlateReader` treats a detected plate.
    Reported: exact-match rate and character accuracy of the plate core, year
    accuracy, the read/uncertain/unreadable split and the precision of
    ``read`` at :data:`THRESHOLDS` (0.30-0.99, the range an admin can set),
    and mean OCR time per plate on the CPU.  The default threshold is the
    lowest of those whose ``read`` precision is at least 0.90; if none is,
    the one with the highest measured ``read`` precision, marked provisional.
    The threshold is chosen on the same split it is reported on, so its
    precision is an optimistic figure; and each crop is scored alone, while
    the app averages up to 4 crops per vehicle.

    When ``ml_assets/datasets/pk_plate_det/`` is present (``python
    tools/fetch_plpcd.py --detection-set``: 100 CC0 street photos of
    Pakistani cars with plate boxes), the plate detector's recall and
    precision at IoU >= 0.5 are measured on it too.

Plate text is personal data: this module prints only aggregate numbers.  The
per-plate rows go to the JSON report under ``ml_assets/datasets/`` (git- and
docker-ignored) and nowhere else.

Run::

    python -m mlcore.training.plates_eval --split test
    python -m mlcore.training.plates_eval --build-split    # re-derive plpcd_split.json
    # (refuses to change the test files; --force-new-split writes plpcd_split.new.json)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import platform
import random
import re
import statistics
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from ..config import DATASETS_DIR, MLConfig
from ..plates.combine import FrameReading, combine
from ..plates.reader import plate_layout

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

#: P-LPCD's classes 0-35, in order; class 36 is the "PUNJAB" province word.
CLASS_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
PROVINCE_CLASS = 36

#: A character box shorter than this share of the plate's median character
#: height is a "small" character: the registration year or a series letter
#: printed beside the main rows.
SMALL_CHAR_RATIO = 0.8
#: Two rows when the widest gap across the text direction exceeds this many
#: median character heights.
ROW_GAP_RATIO = 0.6
#: Text direction is searched within +/- this many degrees.
MAX_ROW_ANGLE = 60.0

#: A plate core: 2-4 letters, at most one series letter, 1-4 digits.
CORE_PATTERN = re.compile(r"[A-Z]{2,4}(?:[A-Z]?\d{1,4}|\d{1,4}[A-Z]?)", re.ASCII)
_ROW1 = re.compile(r"([A-Z]{2,4})(\d*)([A-Z]?)", re.ASCII)
_ROW2 = re.compile(r"(\d{1,4})([A-Z]?)", re.ASCII)
_ONE_ROW = re.compile(r"([A-Z]{2,4})(\d{1,4})([A-Z]?)", re.ASCII)

#: Candidate thresholds: the admin range (``PLATE_CONFIDENCE_MIN``..``_MAX``,
#: 0.30-0.99) in 0.1 steps, plus the top of it where precision climbs.
THRESHOLDS: tuple[float, ...] = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95, 0.97, 0.99)
MIN_READ_PRECISION = 0.90
TEST_FRACTION = 0.30
SPLIT_SEED = 20261201
SPLIT_PATH = Path(__file__).with_name("plpcd_split.json")
PLPCD_DIR = DATASETS_DIR / "plpcd"
DETECTION_DIR = DATASETS_DIR / "pk_plate_det"
DETECTION_IOU = 0.5


class EvaluationError(RuntimeError):
    """The dataset or the plate runtime needed for the evaluation is missing."""


class IrregularLabel(ValueError):
    """A label whose characters do not form a Pakistani plate."""


class SplitLeakError(ValueError):
    """A file meant for training is one of the frozen test-split images."""


class SplitChangeError(RuntimeError):
    """A rebuilt split would change which files are in the frozen test split."""


# --------------------------------------------------------------------------- #
# Plate text from character boxes
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class CharBox:
    """One YOLO character box: class and normalised centre/size."""

    cls: int
    x: float
    y: float
    w: float
    h: float

    @property
    def char(self) -> str:
        return CLASS_CHARS[self.cls]


@dataclass(frozen=True)
class PlateText:
    core: str
    year: str | None
    rows: int


def parse_label(text: str) -> list[CharBox]:
    """Character boxes of a P-LPCD label file; malformed lines are skipped."""
    boxes = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            cls = int(parts[0])
            x, y, w, h = (float(v) for v in parts[1:])
        except ValueError:
            continue
        if not 0 <= cls <= PROVINCE_CLASS or not all(map(math.isfinite, (x, y, w, h))):
            continue
        if w <= 0 or h <= 0:
            continue
        boxes.append(CharBox(cls, x, y, w, h))
    return boxes


@dataclass(frozen=True)
class _Char:
    char: str
    along: float     # position along the text direction
    across: float    # position across it (down the plate)
    height: float


def _row_angle(points: Sequence[tuple[float, float]]) -> float:
    """Text direction (radians): median direction to each character's nearest neighbour.

    Neighbouring characters of one row are much closer than the rows are to
    each other, so the nearest-neighbour directions follow the rows even on a
    plate photographed at a steep tilt.
    """
    angles = []
    for i, (x, y) in enumerate(points):
        j = min((k for k in range(len(points)) if k != i),
                key=lambda k: (points[k][0] - x) ** 2 + (points[k][1] - y) ** 2)
        dx, dy = points[j][0] - x, points[j][1] - y
        if dx < 0 or (dx == 0 and dy < 0):
            dx, dy = -dx, -dy
        angles.append(math.atan2(dy, dx))
    limit = math.radians(MAX_ROW_ANGLE)
    return min(max(statistics.median(angles), -limit), limit)


def rebuild_text(boxes: Sequence[CharBox], aspect: float = 1.0) -> PlateText:
    """The plate core and year spelled by *boxes*.

    *aspect* is the image's height / width, so tilt is measured in pixels.
    Raises :class:`IrregularLabel` when the characters do not form a plate.
    """
    raw = [b for b in boxes if b.cls != PROVINCE_CLASS]
    if len(raw) < 3:
        raise IrregularLabel("fewer than 3 characters")
    unit = statistics.median(b.h * aspect for b in raw)
    big_raw = [b for b in raw if b.h * aspect >= SMALL_CHAR_RATIO * unit]
    if len(big_raw) < 2:
        raise IrregularLabel("fewer than 2 full-size characters")
    angle = _row_angle([(b.x, b.y * aspect) for b in (big_raw if len(big_raw) >= 3 else raw)])
    cos, sin = math.cos(angle), math.sin(angle)

    def project(b: CharBox) -> _Char:
        x, y = b.x, b.y * aspect
        return _Char(b.char, x * cos + y * sin, -x * sin + y * cos, b.h * aspect)

    chars = [project(b) for b in raw]
    big = sorted((c for c in chars if c.height >= SMALL_CHAR_RATIO * unit), key=lambda c: c.across)
    small = [c for c in chars if c.height < SMALL_CHAR_RATIO * unit]

    gap, cut = max((big[i + 1].across - big[i].across, i) for i in range(len(big) - 1))
    rows = [big[:cut + 1], big[cut + 1:]] if gap > ROW_GAP_RATIO * unit else [big]
    rows = [sorted(row, key=lambda c: c.along) for row in rows]
    texts = ["".join(c.char for c in row) for row in rows]

    # The year is the digits after the letter group on row 1 plus any small
    # digits beside it; a series letter is the letter after the year (row 1),
    # after the main digits (row 2) or a small letter stacked under the year.
    year_chars = [c for c in small if c.char.isdigit()]
    series = [c.char for c in small if c.char.isalpha()]
    if len(rows) == 2:
        top, bottom = _ROW1.fullmatch(texts[0]), _ROW2.fullmatch(texts[1])
        if not top or not bottom:
            raise IrregularLabel("rows are not letters(+year) over digits")
        start, end = top.span(2)
        year_chars += rows[0][start:end]
        letters, digits = top.group(1), bottom.group(1)
        series += [ch for ch in (top.group(3), bottom.group(2)) if ch]
    else:
        one = _ONE_ROW.fullmatch(texts[0])
        if not one:
            raise IrregularLabel("single row is not letters then digits")
        letters, digits = one.group(1), one.group(2)
        series += [one.group(3)] if one.group(3) else []
    if len(year_chars) not in (0, 2):
        raise IrregularLabel(f"{len(year_chars)}-digit year")
    if len(series) > 1:
        raise IrregularLabel("more than one series letter")
    # Plate-text convention (mlcore.plates.formats): the series letter follows
    # the letter group wherever it is printed -- "LEM 16-over-A / 6660" and
    # "LEA 16 / 8674 A" both put it in the same column beside the year.
    core = letters + "".join(series) + digits
    if not CORE_PATTERN.fullmatch(core):
        raise IrregularLabel("core does not look like a Pakistani plate")
    year = "".join(c.char for c in sorted(year_chars, key=lambda c: c.along)) or None
    return PlateText(core, year, len(rows))


# --------------------------------------------------------------------------- #
# Plate-disjoint split
# --------------------------------------------------------------------------- #

def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def plate_groups(texts: Iterable[str]) -> list[list[str]]:
    """Unique plate texts grouped so that texts one edit apart share a group."""
    unique = sorted(set(texts))
    parent = list(range(len(unique)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(unique):
        for j in range(i + 1, len(unique)):
            b = unique[j]
            if abs(len(a) - len(b)) <= 1 and levenshtein(a, b) <= 1:
                parent[root(j)] = root(i)
    groups: dict[int, list[str]] = {}
    for i, text in enumerate(unique):
        groups.setdefault(root(i), []).append(text)
    return sorted(groups.values())


def make_split(records: Sequence[Mapping[str, Any]], *, test_fraction: float = TEST_FRACTION,
               seed: int = SPLIT_SEED) -> dict[str, list[dict[str, Any]]]:
    """``{"test": [...], "trainable": [...]}``: whole plate groups to each side.

    Deterministic for a given *seed* whatever the order of *records*.
    """
    groups = plate_groups(r["text"] for r in records)
    random.Random(seed).shuffle(groups)
    test_texts = {t for group in groups[:round(test_fraction * len(groups))] for t in group}
    test = sorted((dict(r) for r in records if r["text"] in test_texts), key=lambda r: r["file"])
    trainable = sorted((dict(r) for r in records if r["text"] not in test_texts),
                       key=lambda r: r["file"])
    return {"test": test, "trainable": trainable}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_split(data_dir: Path = PLPCD_DIR) -> dict[str, Any]:
    """Rebuild every label's text and split the usable files by plate."""
    import cv2

    data_dir = Path(data_dir)
    labels = sorted((data_dir / "labels").glob("lp_*.txt"))
    if not labels:
        raise EvaluationError(f"no labels in {data_dir / 'labels'}: run python tools/fetch_plpcd.py")
    records, excluded = [], []
    for label in labels:
        image = data_dir / "images" / f"{label.stem}.jpg"
        decoded = cv2.imread(str(image), cv2.IMREAD_COLOR) if image.is_file() else None
        if decoded is None:
            raise EvaluationError(f"{image.name}: missing or not decodable")
        digest = _sha256(image)
        height, width = decoded.shape[:2]
        try:
            plate = rebuild_text(parse_label(label.read_text(encoding="utf-8", errors="replace")),
                                 aspect=height / width)
        except IrregularLabel as exc:
            excluded.append({"file": image.name, "sha256": digest, "reason": str(exc)})
            continue
        records.append({"file": image.name, "sha256": digest, "text": plate.core,
                        "year": plate.year})
    split = make_split(records)
    test_texts = {r["text"] for r in split["test"]}
    train_texts = {r["text"] for r in split["trainable"]}
    return {
        "dataset": ("P-LPCD, PR-LPCD real plate crops (Zenodo doi:10.5281/zenodo.17182320). "
                    "Images are not in this repository: python tools/fetch_plpcd.py"),
        "licence": ("CC BY 4.0 on Zenodo, CC BY-NC 4.0 in the dataset README: evaluation and "
                    "training only; never commit the images"),
        "text_rule": ("rows read left to right along the plate's tilt; year = the 2 digits after "
                      "the letter group on row 1 or the small digits beside it; core = letter "
                      "group + series letter (if any, wherever printed) + main digits; PUNJAB "
                      "boxes ignored; labels that fit no Pakistani plate are excluded"),
        "split_rule": (f"plate-disjoint: texts grouped (one edit apart = same group), groups "
                       f"shuffled with seed {SPLIT_SEED}, {TEST_FRACTION:.0%} of groups to test; "
                       "the dataset's own train/val split leaks plates and is ignored. Never "
                       "train or tune on test. PS-LPCD's images/test_150, test_500 and test_650 "
                       "are byte-identical copies of these real photos: check any P-LPCD "
                       "training set with plates_eval.assert_disjoint_from_test."),
        "seed": SPLIT_SEED,
        "test_fraction": TEST_FRACTION,
        "counts": {
            "files": len(labels),
            "excluded": len(excluded),
            "usable": len(records),
            "plates": len(test_texts | train_texts),
            "plate_groups": len(plate_groups(test_texts | train_texts)),
            "test_images": len(split["test"]),
            "test_plates": len(test_texts),
            "test_groups": len(plate_groups(test_texts)),
            "trainable_images": len(split["trainable"]),
            "trainable_plates": len(train_texts),
        },
        "test": split["test"],
        "trainable": split["trainable"],
        "excluded": excluded,
    }


# --------------------------------------------------------------------------- #
# Scoring
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class CropRead:
    """The product's reading of one plate crop."""

    text: str
    year: str | None
    confidence: float
    layout: str
    ms: float


def read_crop(ocr, crop: np.ndarray) -> CropRead:
    """OCR one plate crop and apply the pipeline's text rules to it.

    Mirrors :meth:`PlateReader.read_vehicle` for a single crop whose plate box
    is the whole image: layout from its height/width, then ``combine``.
    """
    height, width = crop.shape[:2]
    layout = plate_layout((0, 0, width, height))
    started = time.perf_counter()
    ((raw, confidences),) = ocr.read_many([crop])
    combined = combine([FrameReading(
        raw_text=str(raw),
        char_confidences=tuple(float(c) for c in confidences),
        plate_area=width * height,
        layout=layout,
    )])
    elapsed = (time.perf_counter() - started) * 1000.0
    if not combined.text:
        return CropRead("", None, 0.0, layout, elapsed)
    return CropRead(combined.text, combined.year, float(combined.confidence), layout, elapsed)


@dataclass(frozen=True)
class ScoredRead:
    truth: str
    text: str
    confidence: float
    truth_year: str | None = None
    year: str | None = None

    @property
    def correct(self) -> bool:
        return bool(self.text) and self.text == self.truth


def character_accuracy(pairs: Iterable[tuple[str, str]]) -> float:
    """``1 - total edit distance / total truth characters`` over ``(predicted, truth)``."""
    edits = total = 0
    for predicted, truth in pairs:
        edits += levenshtein(predicted, truth)
        total += len(truth)
    return max(0.0, 1.0 - edits / total) if total else 0.0


def status_table(rows: Sequence[ScoredRead],
                 thresholds: Sequence[float] = THRESHOLDS) -> dict[float, dict[str, Any]]:
    """Per threshold: read / uncertain / unreadable counts and ``read`` precision."""
    table = {}
    for threshold in thresholds:
        read = [r for r in rows if r.text and r.confidence >= threshold]
        correct = sum(r.correct for r in read)
        table[threshold] = {
            "read": len(read),
            "uncertain": sum(1 for r in rows if r.text and r.confidence < threshold),
            "unreadable": sum(1 for r in rows if not r.text),
            "read_correct": correct,
            "read_precision": correct / len(read) if read else None,
        }
    return table


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    provisional: bool
    read_precision: float | None
    reason: str


def select_threshold(table: Mapping[float, Mapping[str, Any]], *,
                     min_precision: float = MIN_READ_PRECISION) -> ThresholdChoice:
    """The lowest threshold whose ``read`` precision is at least *min_precision*.

    None qualifies -> the threshold with the highest measured ``read``
    precision (ties: the lowest such threshold, which reads more plates),
    marked provisional.  A threshold at which nothing is read has no
    precision and is never chosen; with no reading at all, the highest
    threshold tested, provisional.
    """
    for threshold in sorted(table):
        precision = table[threshold]["read_precision"]
        if precision is not None and precision >= min_precision:
            return ThresholdChoice(threshold, False, precision,
                                   f"lowest threshold with read precision >= {min_precision:.2f}")
    measured = [(t, table[t]["read_precision"]) for t in sorted(table)
                if table[t]["read_precision"] is not None]
    if not measured:
        return ThresholdChoice(max(table), True, None, "nothing read at any threshold")
    best = max(p for _, p in measured)
    threshold = min(t for t, p in measured if p == best)
    return ThresholdChoice(threshold, True, best,
                           f"no threshold reached read precision {min_precision:.2f}; "
                           f"highest measured read precision")


def _series_free(core: str) -> tuple[str, str]:
    """``(letters, digits)`` with a series letter counted wherever it sits."""
    m = re.fullmatch(r"([A-Z]*)(\d*)([A-Z]*)", core)
    return (m.group(1) + m.group(3), m.group(2)) if m else (core, "")


def summarise(rows: Sequence[ScoredRead]) -> dict[str, Any]:
    n = len(rows)
    table = status_table(rows)
    choice = select_threshold(table)
    with_year = [r for r in rows if r.truth_year]
    return {
        "images": n,
        "plates": len({r.truth for r in rows}),
        "exact_match": sum(r.correct for r in rows),
        "exact_match_rate": sum(r.correct for r in rows) / n if n else None,
        "character_accuracy": character_accuracy((r.text, r.truth) for r in rows),
        "exact_match_any_series_position": sum(
            bool(r.text) and _series_free(r.text) == _series_free(r.truth) for r in rows),
        "year": {
            "labelled": len(with_year),
            "read": sum(1 for r in with_year if r.year),
            "correct": sum(1 for r in with_year if r.year == r.truth_year),
        },
        "by_threshold": {f"{t:.2f}": v for t, v in table.items()},
        "threshold": asdict(choice),
    }


# --------------------------------------------------------------------------- #
# Plate detection
# --------------------------------------------------------------------------- #

Box = tuple[float, float, float, float]


def yolo_plate_boxes(text: str, *, width: int, height: int, plate_class: int = 0) -> list[Box]:
    """Pixel ``(x1, y1, x2, y2)`` of every *plate_class* box or polygon in a YOLO label."""
    boxes = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 5 or len(parts) % 2 == 0:
            continue
        try:
            cls = int(parts[0])
            values = [float(v) for v in parts[1:]]
        except ValueError:
            continue
        if cls != plate_class or not all(map(math.isfinite, values)):
            continue
        if len(values) == 4:
            x, y, w, h = values
            x1, y1, x2, y2 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        else:
            xs, ys = values[0::2], values[1::2]
            x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
        boxes.append((x1 * width, y1 * height, x2 * width, y2 * height))
    return boxes


def box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_detections(truth: Sequence[Box], predictions: Sequence[Sequence[float]],
                     iou: float = DETECTION_IOU) -> tuple[int, int, int]:
    """``(true positives, false positives, false negatives)``, greedy by score."""
    unmatched = list(range(len(truth)))
    tp = fp = 0
    for pred in sorted(predictions, key=lambda p: -float(p[4])):
        best = max(unmatched, key=lambda i: box_iou(truth[i], pred), default=None)
        if best is not None and box_iou(truth[best], pred) >= iou:
            unmatched.remove(best)
            tp += 1
        else:
            fp += 1
    return tp, fp, len(unmatched)


_SOURCE_KEY = re.compile(r"^(?:[0-9a-f]{8}-)?(?P<source>.+?)(?:\.rf\.[0-9a-f]{32})?$")


def evaluate_detection(det_dir: Path, detector) -> dict[str, Any]:
    """Plate-detector recall/precision on a YOLO-labelled photo set.

    Roboflow exports one source photo several times (``<uuid>-<name>.rf.<hash>``);
    only the first file of each source photo is scored.
    """
    import cv2

    det_dir = Path(det_dir)
    images = sorted((det_dir / "images").glob("*.jpg"))
    chosen: dict[str, Path] = {}
    seen_hashes: set[str] = set()
    for image in images:
        match = _SOURCE_KEY.match(image.stem)
        source = match.group("source") if match else image.stem
        digest = _sha256(image)
        if source in chosen or digest in seen_hashes:
            continue
        chosen[source] = image
        seen_hashes.add(digest)
    tp = fp = fn = plates = unlabelled = 0
    timings = []
    if chosen:
        warm = cv2.imread(str(next(iter(chosen.values()))), cv2.IMREAD_COLOR)
        if warm is not None:
            detector.detect(warm)
    for image in chosen.values():
        label = det_dir / "labels" / f"{image.stem}.txt"
        decoded = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if decoded is None or not label.is_file():
            unlabelled += 1
            continue
        height, width = decoded.shape[:2]
        truth = yolo_plate_boxes(label.read_text(encoding="utf-8", errors="replace"),
                                 width=width, height=height)
        started = time.perf_counter()
        predictions = detector.detect(decoded)
        timings.append((time.perf_counter() - started) * 1000.0)
        a, b, c = match_detections(truth, predictions)
        tp, fp, fn, plates = tp + a, fp + b, fn + c, plates + len(truth)
    return {
        "dataset": ("Kaggle muhammadaizaz1/pakistani-number-plates-yolov11 (CC0): street photos "
                    "of Pakistani cars, 640x640, one box per plate"),
        "files": len(images),
        "images": len(chosen) - unlabelled,
        "skipped_without_label": unlabelled,
        "plates": plates,
        "iou": DETECTION_IOU,
        "conf_threshold": float(getattr(detector, "conf_threshold", float("nan"))),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "recall": tp / (tp + fn) if tp + fn else None,
        "precision": tp / (tp + fp) if tp + fp else None,
        "ms_per_image_mean": statistics.fmean(timings) if timings else None,
        "ms_per_image_median": statistics.median(timings) if timings else None,
    }


# --------------------------------------------------------------------------- #
# Running the evaluation
# --------------------------------------------------------------------------- #

def dump_split(data: Mapping[str, Any]) -> str:
    """*data* as JSON with one record per line, so the committed file diffs well."""
    keys = list(data)
    lines = ["{"]
    for i, key in enumerate(keys):
        comma = "," if i < len(keys) - 1 else ""
        value = data[key]
        if isinstance(value, list):
            lines.append(f" {json.dumps(key)}: [")
            lines += [f"  {json.dumps(item)}{',' if j < len(value) - 1 else ''}"
                      for j, item in enumerate(value)]
            lines.append(f" ]{comma}")
        else:
            lines.append(f" {json.dumps(key)}: {json.dumps(value)}{comma}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def load_split(path: Path = SPLIT_PATH) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def save_split(data: Mapping[str, Any], split_path: Path = SPLIT_PATH, *,
               force_new: bool = False, out: Path | None = None) -> Path:
    """Write a (re)built split; returns the path written.

    The test split is frozen: if *split_path* exists and *data* would change
    which files are in ``test``, this raises :class:`SplitChangeError` --
    unless *force_new*, which writes to *out* or, by default, to
    ``<split_path stem>.new.json`` beside it, leaving the frozen split alone.
    Same membership (e.g. a reworded rule) rewrites *split_path* (or *out*).
    """
    split_path = Path(split_path)
    new_test = {r["file"] for r in data["test"]}
    target = Path(out) if out is not None else split_path
    if split_path.is_file():
        old_test = {r["file"] for r in load_split(split_path)["test"]}
        if old_test != new_test:
            if not force_new:
                raise SplitChangeError(
                    f"{split_path.name}: the rebuilt split would move "
                    f"{len(old_test ^ new_test)} file(s) in or out of the frozen test split; "
                    "every reported number was measured on it. Pass --force-new-split to "
                    "write a new split file instead.")
            if out is None:
                target = split_path.with_name(f"{split_path.stem}.new.json")
    target.write_text(dump_split(data), encoding="utf-8")
    return target


def test_split_sha256s(split_path: Path = SPLIT_PATH) -> frozenset[str]:
    """sha256 of every image in the frozen test split."""
    return frozenset(r["sha256"] for r in load_split(split_path)["test"])


def assert_disjoint_from_test(paths: Iterable[Path | str], *,
                              split_path: Path = SPLIT_PATH) -> int:
    """Refuse a training set that contains a test-split image; returns files checked.

    Directories are walked recursively.  Compares file contents (sha256), so
    renamed or moved copies -- such as PS-LPCD's ``images/test_*`` folders,
    which hold every PR-LPCD photo -- are caught too.
    """
    frozen = test_split_sha256s(split_path)
    checked = 0
    leaks: list[str] = []
    for raw in paths:
        root = Path(raw)
        files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else [root]
        for path in files:
            checked += 1
            if _sha256(path) in frozen:
                leaks.append(str(path))
    if leaks:
        raise SplitLeakError(
            f"{len(leaks)} file(s) are images of the frozen P-LPCD test split and must not be "
            f"used for training, e.g. {leaks[0]}")
    return checked


def evaluate_ocr(records: Sequence[Mapping[str, Any]], data_dir: Path, ocr
                 ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score every record's image; ``(summary, per-plate rows)``."""
    import cv2

    data_dir = Path(data_dir)
    crops = []
    problems = []
    for rec in records:
        path = data_dir / "images" / rec["file"]
        if not path.is_file():
            problems.append(f"{rec['file']}: missing")
            continue
        if _sha256(path) != rec["sha256"]:
            problems.append(f"{rec['file']}: sha256 differs from the split")
            continue
        crop = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if crop is None:
            problems.append(f"{rec['file']}: not decodable")
            continue
        crops.append((rec, crop))
    if problems:
        raise EvaluationError(f"{len(problems)} split image(s) unusable, e.g. {problems[0]}; "
                              "run python tools/fetch_plpcd.py")
    if not crops:
        raise EvaluationError("the split is empty")

    read_crop(ocr, crops[0][1])   # warm-up: session creation is not per-plate time
    rows, scored = [], []
    for rec, crop in crops:
        result = read_crop(ocr, crop)
        scored.append(ScoredRead(rec["text"], result.text, result.confidence,
                                 rec.get("year"), result.year))
        rows.append({"file": rec["file"], "truth": rec["text"], "truth_year": rec.get("year"),
                     **asdict(result)})
    summary = summarise(scored)
    timings = [r["ms"] for r in rows]
    summary["ms_per_plate_mean"] = statistics.fmean(timings)
    summary["ms_per_plate_median"] = statistics.median(timings)
    layouts: dict[str, dict[str, int]] = {}
    for row, s in zip(rows, scored):
        entry = layouts.setdefault(row["layout"], {"images": 0, "exact_match": 0})
        entry["images"] += 1
        entry["exact_match"] += int(s.correct)
    summary["by_layout"] = layouts
    return summary, rows


def _environment() -> dict[str, Any]:
    import onnxruntime

    try:
        load = [round(v, 2) for v in os.getloadavg()]
    except OSError:
        load = None
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "onnxruntime": onnxruntime.__version__,
        "cpu_count": os.cpu_count(),
        "intra_op_threads": max(1, min(4, os.cpu_count() or 1)),
        "load_average": load,
    }


def default_report_path(data_dir: Path, now: _dt.datetime | None = None) -> Path:
    """``<data_dir>/eval_<YYYY-MM-DD>T<HHMMSS>.json``: each run keeps its own report."""
    now = now or _dt.datetime.now()
    return Path(data_dir) / f"eval_{now:%Y-%m-%dT%H%M%S}.json"


def _fmt(value: float | None, pct: bool = False) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1%}" if pct else f"{value:.3f}"


def run(split_name: str, *, data_dir: Path = PLPCD_DIR, split_path: Path = SPLIT_PATH,
        det_dir: Path = DETECTION_DIR, out: Path | None = None) -> dict[str, Any]:
    from ..plates.detector import PlateDetector
    from ..plates.ocr import PlateOCR
    from ..plates.runtime import plate_runtime_status

    cfg = MLConfig().validate()
    status = plate_runtime_status(cfg)
    if not status.available:
        raise EvaluationError(f"plate reading unavailable: {status.reason}")
    split = load_split(split_path)
    ocr = PlateOCR(Path(cfg.plate_ocr_weights), Path(cfg.plate_ocr_config))
    environment = _environment()
    summary, rows = evaluate_ocr(split[split_name], data_dir, ocr)
    report: dict[str, Any] = {
        "date": _dt.date.today().isoformat(),
        "split": split_name,
        "split_file": split_path.name,
        "dataset": split.get("dataset"),
        "caveat": "Punjab-only, mostly motorcycle (two-row) plates",
        "models": {"ocr": Path(cfg.plate_ocr_weights).name,
                   "detector": Path(cfg.plate_detector_weights).name},
        "ocr": summary,
    }
    if (Path(det_dir) / "images").is_dir():
        detector = PlateDetector(Path(cfg.plate_detector_weights), conf_threshold=cfg.plate_det_conf)
        report["detection"] = evaluate_detection(det_dir, detector)
    else:
        report["detection"] = {"status": "not run: python tools/fetch_plpcd.py --detection-set"}
    environment["load_average_after"] = _environment()["load_average"]
    report["environment"] = environment
    report["plates"] = rows
    out = out or default_report_path(data_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    report["written_to"] = str(out)
    return report


def print_report(report: Mapping[str, Any]) -> None:
    ocr = report["ocr"]
    n = ocr["images"]
    print(f"P-LPCD {report['split']} split: {n} images, {ocr['plates']} unique plates "
          f"({report['caveat']})")
    print(f"  exact match            {ocr['exact_match']}/{n} = {_fmt(ocr['exact_match_rate'], True)}")
    print(f"  character accuracy     {_fmt(ocr['character_accuracy'], True)}")
    print(f"  exact, series letter anywhere  {ocr['exact_match_any_series_position']}/{n}")
    year = ocr["year"]
    print(f"  year                   {year['correct']}/{year['labelled']} correct "
          f"({year['read']} read)")
    print(f"  OCR ms/plate (CPU)     mean {ocr['ms_per_plate_mean']:.1f}, "
          f"median {ocr['ms_per_plate_median']:.1f}")
    for layout, entry in sorted(ocr["by_layout"].items()):
        print(f"  {layout:<22} {entry['exact_match']}/{entry['images']} exact")
    print("  threshold  read  uncertain  unreadable  read correct  read precision")
    for t, row in ocr["by_threshold"].items():
        print(f"  {t:>9}  {row['read']:>4}  {row['uncertain']:>9}  {row['unreadable']:>10}  "
              f"{row['read_correct']:>12}  {_fmt(row['read_precision'], True):>14}")
    choice = ocr["threshold"]
    print(f"  threshold -> {choice['threshold']:.2f}"
          f"{' (provisional)' if choice['provisional'] else ''}: {choice['reason']}")
    det = report["detection"]
    if "recall" in det:
        print(f"Plate detection: {det['images']} images, {det['plates']} plates, IoU>={det['iou']}, "
              f"conf>={det['conf_threshold']:.2f}: recall {_fmt(det['recall'], True)} "
              f"({det['true_positives']}/{det['plates']}), precision "
              f"{_fmt(det['precision'], True)} ({det['true_positives']}/"
              f"{det['true_positives'] + det['false_positives']}), "
              f"{det['ms_per_image_mean']:.1f} ms/image")
    else:
        print(f"Plate detection: {det['status']}")
    print(f"Report: {report['written_to']}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", choices=("test", "trainable"), default="test")
    parser.add_argument("--build-split", action="store_true",
                        help="rebuild texts from the labels and rewrite plpcd_split.json "
                             "(refused if the test files would change)")
    parser.add_argument("--force-new-split", action="store_true",
                        help="with --build-split: allow a different test split, written to "
                             "--split-out or plpcd_split.new.json (never over the frozen one)")
    parser.add_argument("--split-out", type=Path, default=None,
                        help="with --build-split: where to write the rebuilt split")
    parser.add_argument("--data-dir", type=Path, default=PLPCD_DIR)
    parser.add_argument("--split-file", type=Path, default=SPLIT_PATH)
    parser.add_argument("--detection-dir", type=Path, default=DETECTION_DIR)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    try:
        if args.build_split:
            data = build_split(args.data_dir)
            written = save_split(data, args.split_file, force_new=args.force_new_split,
                                 out=args.split_out)
            counts = data["counts"]
            print(f"{written}: {counts['usable']} usable of {counts['files']} files "
                  f"({counts['excluded']} excluded), {counts['plates']} plates in "
                  f"{counts['plate_groups']} groups; test {counts['test_images']} images / "
                  f"{counts['test_plates']} plates, trainable {counts['trainable_images']} / "
                  f"{counts['trainable_plates']}")
            return 0
        print_report(run(args.split, data_dir=args.data_dir, split_path=args.split_file,
                         det_dir=args.detection_dir, out=args.out))
    except (EvaluationError, SplitChangeError) as exc:
        print(f"plates_eval: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

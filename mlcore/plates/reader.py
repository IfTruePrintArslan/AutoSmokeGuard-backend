"""Read one vehicle's number plate from a few crops of it.

:class:`PlateReader` runs the plate detector on every crop, OCRs the best
plate box of each in one batch, and combines the readings across crops
(:func:`mlcore.plates.combine.combine`: agreement, character confidence and
Pakistani-format plausibility) into one :class:`PlateResult`.

Status rules, in order:

* ``not_found``  -- no plate box on any crop (or no crops at all);
* ``unreadable`` -- plate boxes, but no usable text in any of them;
* ``read``       -- combined confidence >= ``MLConfig.plate_confidence_threshold``;
* ``uncertain``  -- text found, confidence below the threshold.

The pipeline turns ``read`` into ``uncertain`` when the plate box reaches the
edge of the picture (``mlcore.pipeline._check_cut_off_plate``): this module
sees vehicle crops and cannot tell where the picture ends.

``skipped`` is never produced here: it is the pipeline's status for vehicles
it does not read.

Coordinates: ``PlateResult.box`` is ``(x1, y1, x2, y2)`` in pixels of the
crop the plate was found on (``crop_index`` into the crops passed).  In the
pipeline that is a raw vehicle crop -- origin at the top-left of that
detection's vehicle box -- downscaled only if its longest side exceeded
``mlcore.plates.crops.MAX_CROP_SIDE``.

Plate text is personal data: nothing in this module logs it.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from ..config import MLConfig
from .combine import FrameReading, combine
from .detector import PlateDetector
from .ocr import PlateOCR

__all__ = ["PlateReader", "PlateResult", "plate_layout", "TWO_ROW_MIN_ASPECT"]

#: Plate boxes at least this tall for their width (height / width) are read as
#: two-row plates.  Pakistani motorcycle plates are near-square two-row plates;
#: car plates are long single rows.
TWO_ROW_MIN_ASPECT = 0.45


@dataclass
class PlateResult:
    status: str
    text: str
    year: str | None
    confidence: float
    frames_read: int
    plate_image: np.ndarray | None
    box: tuple[int, int, int, int] | None
    crop_index: int | None


def plate_layout(box: Sequence[float]) -> str:
    """``"two_row"`` when the box's height/width is at least 0.45, else ``"one_row"``."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        return "one_row"
    return "two_row" if height / width >= TWO_ROW_MIN_ASPECT else "one_row"


@dataclass(frozen=True)
class _Found:
    crop_index: int
    box: tuple[int, int, int, int]
    score: float
    plate: np.ndarray

    @property
    def area(self) -> int:
        return (self.box[2] - self.box[0]) * (self.box[3] - self.box[1])


# One detector + OCR pair per (model files, detector threshold), shared by
# every run in the process like the vehicle detector and segmenter caches.
# The wrappers' sessions are thread-safe; callers inside analyze_media are
# additionally serialised by the worker's _INFERENCE_LOCK.  A pair whose
# session creation fails is not cached, so the next run tries again.
_WRAPPERS: dict[tuple[str, float, str, str], tuple[PlateDetector, PlateOCR]] = {}
_WRAPPERS_LOCK = threading.Lock()


def _wrappers(cfg: MLConfig) -> tuple[PlateDetector, PlateOCR]:
    key = (
        str(Path(cfg.plate_detector_weights).resolve()), float(cfg.plate_det_conf),
        str(Path(cfg.plate_ocr_weights).resolve()), str(Path(cfg.plate_ocr_config).resolve()),
    )
    with _WRAPPERS_LOCK:
        pair = _WRAPPERS.get(key)
        if pair is None:
            detector = PlateDetector(Path(key[0]), conf_threshold=key[1])
            ocr = PlateOCR(Path(key[2]), Path(key[3]))
            # Create both sessions now, so a model that cannot load fails at
            # construction (before any plate is in hand) rather than mid-read.
            detector._ensure_session()
            ocr._ensure_session()
            pair = _WRAPPERS[key] = (detector, ocr)
        return pair


class PlateReader:
    """Reads the plate of one vehicle from a few crops of it.

    Args:
        cfg: Supplies the model paths, ``plate_det_conf`` and
            ``plate_confidence_threshold``.
        detector, ocr: Injected stand-ins (tests); by default the process-wide
            ONNX wrappers for *cfg*'s model files, created -- and their
            sessions loaded -- here, so a broken model raises from the
            constructor.
    """

    def __init__(self, cfg: MLConfig, detector=None, ocr=None) -> None:
        self.threshold = float(cfg.plate_confidence_threshold)
        if detector is None or ocr is None:
            default_detector, default_ocr = _wrappers(cfg)
            detector = detector if detector is not None else default_detector
            ocr = ocr if ocr is not None else default_ocr
        self._detector = detector
        self._ocr = ocr

    def read_vehicle(self, crops: Sequence[np.ndarray]) -> PlateResult:
        """Read the plate of the vehicle shown in *crops* (best appearance first)."""
        found: list[_Found] = []
        for index, crop in enumerate(crops):
            boxes = self._detector.detect(crop)
            if not boxes:
                continue
            # Highest score only: a vehicle crop can include the edge of a
            # neighbour, whose plate is the weaker, partial detection.
            x1, y1, x2, y2, score = boxes[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            plate = crop[y1:y2, x1:x2]
            if plate.size == 0:
                continue
            found.append(_Found(index, (x1, y1, x2, y2), float(score), plate))

        if not found:
            return PlateResult("not_found", "", None, 0.0, 0, None, None, None)

        texts = self._ocr.read_many([f.plate for f in found])
        readings = [
            FrameReading(
                raw_text=str(text),
                char_confidences=tuple(float(c) for c in confidences),
                plate_area=f.area,
                layout=plate_layout(f.box),
            )
            for f, (text, confidences) in zip(found, texts, strict=True)
        ]
        combined = combine(readings)

        if not combined.text or combined.best_index is None:
            # Nothing legible, but the plate image still helps an officer.
            best = max(found, key=lambda f: (f.score, f.area))
            return PlateResult("unreadable", "", None, 0.0, 0,
                               np.array(best.plate, copy=True), best.box, best.crop_index)

        best = found[combined.best_index]
        status = "read" if combined.confidence >= self.threshold else "uncertain"
        return PlateResult(
            status=status,
            text=combined.text,
            year=combined.year,
            confidence=float(combined.confidence),
            frames_read=int(combined.frames_read),
            plate_image=np.array(best.plate, copy=True),
            box=best.box,
            crop_index=best.crop_index,
        )

"""A bounded bank of raw vehicle crops, kept per tracked vehicle for plate reading.

The frame loop cannot know which vehicles will end up flagged until the
persistence decision after the scan, and no frame is retained once it has
been processed.  So while the scan runs, every detection that shows a smoke
response offers a crop of its vehicle -- cut from the **raw** frame, not the
enhanced one the detector saw, because CLAHE and the bilateral filter that
help find smoke smear plate characters -- and the bank keeps only the best
``per_track`` appearances of each vehicle.

"Best" is :func:`crop_quality`: pixel area times the variance of the
Laplacian.  Bigger is closer, and Laplacian variance is the standard
cheap sharpness measure, so the product prefers the large, sharp appearances
a plate is most likely to be legible on.  Memory is bounded by
``per_track`` crops per vehicle that ever showed a smoke response, each
downscaled (INTER_AREA) so its longest side is at most ``MAX_CROP_SIDE``
pixels -- a vehicle filling a 4K frame would otherwise bank ~25 MB a crop.
At 1280 px a plate still spans far more pixels than the plate detector
(512 px input) or the OCR (a few hundred px wide) ever look at.

Each crop may carry its *whole area* (:func:`whole_plate_area`): where, in the
stored crop's pixels, a plate lies clear of the picture's own edge.  A plate
reaching outside it is cut off by the picture, so its text may be incomplete
however sure the OCR is of the characters it can see.
"""

from __future__ import annotations

import heapq
import itertools
import math
from typing import Sequence

import cv2
import numpy as np

__all__ = ["CropBank", "MAX_CROP_SIDE", "crop_quality", "touches_image_edge", "whole_plate_area"]

Area = tuple[float, float, float, float]

#: Longest side, in pixels, of a crop as stored in the bank.
MAX_CROP_SIDE = 1280

#: How close to the picture's edge a plate box counts as touching it: a share
#: of the picture's longest side, and at least this many pixels.  Both the
#: vehicle box and the plate box are rounded inwards from detectors that work
#: at 512-640 px, so a plate that runs out of the picture ends a few pixels
#: short of the edge rather than exactly on it.
IMAGE_EDGE_SHARE = 0.005
IMAGE_EDGE_MIN_PIXELS = 3


def crop_quality(crop: np.ndarray) -> float:
    """``area x variance of the Laplacian`` of *crop*; ``0.0`` for an empty crop."""
    if not isinstance(crop, np.ndarray) or crop.size == 0 or crop.ndim < 2:
        return 0.0
    gray = crop
    if crop.ndim == 3:
        channels = crop.shape[2]
        if channels == 1:
            gray = crop[:, :, 0]
        elif channels == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        elif channels == 4:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGRA2GRAY)
        else:
            return 0.0
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if not math.isfinite(sharpness):
        return 0.0
    return float(crop.shape[0] * crop.shape[1]) * sharpness


def whole_plate_area(image_hw: tuple[int, int], x: int, y: int) -> Area:
    """``(x1, y1, x2, y2)`` of the picture minus its edge margin, in the pixels
    of a crop whose top-left corner is at ``(x, y)`` of that picture."""
    height, width = image_hw
    margin = max(IMAGE_EDGE_MIN_PIXELS, IMAGE_EDGE_SHARE * max(height, width))
    return (margin - x, margin - y, width - margin - x, height - margin - y)


def touches_image_edge(box: Sequence[float], whole_area: Area | None) -> bool:
    """Does the plate *box* reach the picture's edge?  ``False`` if *whole_area* is unknown."""
    if whole_area is None:
        return False
    return (box[0] <= whole_area[0] or box[1] <= whole_area[1]
            or box[2] >= whole_area[2] or box[3] >= whole_area[3])


class CropBank:
    """Keeps the ``per_track`` highest-quality crops offered for each track.

    Crops are copied when kept (and downscaled to ``max_side``), so the
    caller may hand in a view of a frame buffer that the decoder will reuse.
    Ties keep the earlier crop.  Quality is the caller's measure of the crop
    as offered, before any downscale.
    """

    def __init__(self, per_track: int, max_side: int = MAX_CROP_SIDE) -> None:
        self.per_track = max(1, int(per_track))
        self.max_side = max(1, int(max_side))
        # track -> min-heap of (quality, sequence, crop, whole area): the root
        # is the weakest kept crop, the one a better offer replaces.
        self._heaps: dict[int, list[tuple[float, int, np.ndarray, Area | None]]] = {}
        self._sequence = itertools.count()

    def offer(self, track_index: int, crop_bgr: np.ndarray, quality: float,
              whole_area: Area | None = None) -> None:
        """Keep *crop_bgr* for *track_index* if it is among its best ``per_track``.

        *whole_area* is :func:`whole_plate_area` in *crop_bgr*'s pixels.
        """
        if not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
            return
        quality = float(quality)
        if not math.isfinite(quality):
            quality = 0.0
        heap = self._heaps.setdefault(int(track_index), [])
        if len(heap) < self.per_track:
            heapq.heappush(heap, (quality, next(self._sequence), *self._stored(crop_bgr, whole_area)))
        elif quality > heap[0][0]:
            heapq.heapreplace(heap, (quality, next(self._sequence), *self._stored(crop_bgr, whole_area)))

    def _stored(self, crop: np.ndarray, whole_area: Area | None) -> tuple[np.ndarray, Area | None]:
        """An owned copy of *crop*, its longest side at most ``max_side``, and its whole area."""
        height, width = crop.shape[:2]
        longest = max(height, width)
        if longest <= self.max_side:
            return np.array(crop, copy=True), whole_area
        scale = self.max_side / float(longest)
        size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
        if whole_area is not None:
            x1, y1, x2, y2 = whole_area
            whole_area = (x1 * scale, y1 * scale, x2 * scale, y2 * scale)
        return cv2.resize(crop, size, interpolation=cv2.INTER_AREA), whole_area

    def take(self, bank: "CropBank", track_index: int, into: int) -> None:
        """Offer the crops *bank* (which may be this one) keeps for *track_index* to track *into*."""
        for quality, _sequence, crop, whole_area in bank._ranked(track_index):
            self.offer(into, crop, quality, whole_area)

    def crops(self, track_index: int) -> list[np.ndarray]:
        """The kept crops of *track_index*, best first (earlier first on ties)."""
        return [item[2] for item in self._ranked(track_index)]

    def whole_areas(self, track_index: int) -> list[Area | None]:
        """The whole area of each of :meth:`crops`, in the same order."""
        return [item[3] for item in self._ranked(track_index)]

    def _ranked(self, track_index: int) -> list[tuple[float, int, np.ndarray, Area | None]]:
        return sorted(self._heaps.get(int(track_index), []), key=lambda item: (-item[0], item[1]))

    def drop(self, track_index: int) -> None:
        """Forget *track_index*'s crops (frees their memory)."""
        self._heaps.pop(int(track_index), None)

    def __len__(self) -> int:
        """Number of tracks holding at least one crop."""
        return len(self._heaps)

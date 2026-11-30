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
``per_track`` crops per vehicle that ever showed a smoke response.
"""

from __future__ import annotations

import heapq
import itertools
import math

import cv2
import numpy as np

__all__ = ["CropBank", "crop_quality"]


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


class CropBank:
    """Keeps the ``per_track`` highest-quality crops offered for each track.

    Crops are copied when kept, so the caller may hand in a view of a frame
    buffer that the decoder will reuse.  Ties keep the earlier crop.
    """

    def __init__(self, per_track: int) -> None:
        self.per_track = max(1, int(per_track))
        # track -> min-heap of (quality, sequence, crop): the root is the
        # weakest kept crop, the one a better offer replaces.
        self._heaps: dict[int, list[tuple[float, int, np.ndarray]]] = {}
        self._sequence = itertools.count()

    def offer(self, track_index: int, crop_bgr: np.ndarray, quality: float) -> None:
        """Keep *crop_bgr* for *track_index* if it is among its best ``per_track``."""
        if not isinstance(crop_bgr, np.ndarray) or crop_bgr.size == 0:
            return
        quality = float(quality)
        if not math.isfinite(quality):
            quality = 0.0
        heap = self._heaps.setdefault(int(track_index), [])
        if len(heap) < self.per_track:
            heapq.heappush(heap, (quality, next(self._sequence), np.array(crop_bgr, copy=True)))
        elif quality > heap[0][0]:
            heapq.heapreplace(heap, (quality, next(self._sequence), np.array(crop_bgr, copy=True)))

    def crops(self, track_index: int) -> list[np.ndarray]:
        """The kept crops of *track_index*, best first (earlier first on ties)."""
        heap = self._heaps.get(int(track_index), [])
        return [crop for _quality, _seq, crop in sorted(heap, key=lambda item: (-item[0], item[1]))]

    def drop(self, track_index: int) -> None:
        """Forget *track_index*'s crops (frees their memory)."""
        self._heaps.pop(int(track_index), None)

    def __len__(self) -> int:
        """Number of tracks holding at least one crop."""
        return len(self._heaps)

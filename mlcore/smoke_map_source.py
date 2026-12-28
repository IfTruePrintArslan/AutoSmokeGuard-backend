"""Smoke source for photos and videos: regions of the smoke map, assigned to vehicles.

:mod:`mlcore.smoke_map` gives P(smoke from a vehicle) for every 16x16 patch of the raw
frame.  Per frame:

1. Regions are the 8-connected components of patches with P >= the region threshold,
   at least ``min_blocks`` of them.
2. Each region goes to at most one vehicle, by the rule of
   :func:`mlcore.smoke_cver.assign_regions`.
3. A region's strength is its highest patch, or the mean of its five highest.  An owned
   region is smoke when that reaches the confirm threshold; at 0 every owned region is.
4. A vehicle with such a region gets a smoke record.

The map judges its own regions; no second network runs.  In a **video** no region decides
alone: every one from the region threshold on counts, however faint, and the persistence
rule asks for a minimum strength of the vehicle over its strongest frames
(``smoke_map_min_strength``) next to the number of frames.  In a **photo**, or a video with
a single sampled frame, one look decides, by the confirm threshold.  The settings of the
two are separate (:meth:`mlcore.config.MLConfig.smoke_map_regions`).

Record: with several regions the largest is drawn and measured.  ``mask`` is the map
itself, interpolated to the frame's pixels inside the region's crop box and zero outside
the region, so the overlay and the mask PNG show what fired.  Patches count from the
region threshold on, not from the segmenter's ``mask_threshold``, for the measurements and
for the overlay (``mask_threshold`` in the record).  ``strength``, and rounded
``confidence``, is that of the vehicle's strongest region on the frame.

Stride, carry-over on skipped frames and helper boxes are those of
:class:`mlcore.smoke_cver.RegionSource`.

A photo can show smoke whose vehicle the detector missed.  When no vehicle and no helper
box in it has smoke, :meth:`MapSource.unidentified` reports the strong regions that belong
to no box, as one finding of a vehicle type of its own.  Videos never do.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import cv2
import numpy as np

from .config import UNIDENTIFIED_VEHICLE_TYPE
from .intensity import map_severity_score
from .smoke_cver import GridFn, RegionSource, _region_crop


def region_strength(values: np.ndarray, how: str) -> float:
    """Strength of a region from its patches: the highest (``"max"``) or the mean of the five highest."""
    highest = np.sort(values)[::-1]
    return float(highest[0] if how == "max" else highest[:5].mean())


class MapSource(RegionSource):
    """Per-media smoke analyser on the smoke map."""

    label = "the smoke map"
    score = staticmethod(map_severity_score)

    def __init__(self, config: Any, grid_fn: GridFn, stride: int, one_frame: bool = False) -> None:
        self.rule = config.smoke_map_regions(one_frame)
        super().__init__(config, grid_fn, stride, self.rule.threshold, self.rule.min_blocks)

    def _confirm_owned(self, regions, owners, working, detections) -> dict[int, dict[str, Any]]:
        largest: dict[int, dict[str, Any]] = {}
        strongest: dict[int, float] = {}
        for region, owner in zip(regions, owners):
            strength = region_strength(region["values"], self.rule.score)
            if owner < 0 or strength < self.rule.confirm_threshold:
                continue
            strongest[owner] = max(strength, strongest.get(owner, 0.0))
            if owner not in largest or len(region["values"]) > len(largest[owner]["values"]):
                largest[owner] = region
        if not largest:
            return {}
        pixels = self._pixels(working)
        return {owner: self._map_record(region, strongest[owner], pixels, detections[owner], working)
                for owner, region in largest.items()}

    def unidentified(self, raw: np.ndarray, working: np.ndarray) -> dict[str, Any] | None:
        """The smoke of a photo that belongs to no box, as one record like a detection's, or ``None``.

        For a photo in which :meth:`analyze` and :meth:`analyze_helpers` found no smoke;
        call it after them.  All regions no box owns that reach the unowned threshold are
        one finding: one mask, the box around them, the strength of the strongest.
        """
        if self.rule.unowned_threshold <= 0:
            return None
        if self.unowned is None:        # a photo without any box: the map has not run yet
            self.unowned = self._regions(raw, working)
        strengths = [region_strength(region["values"], self.rule.score) for region in self.unowned]
        regions = [region for region, strength in zip(self.unowned, strengths)
                   if strength >= self.rule.unowned_threshold]
        if not regions:
            return None
        whole = {side: np.concatenate([region[side] for region in regions]) for side in ("x0", "y0", "x1", "y1")}
        x, y = int(whole["x0"].min()), int(whole["y0"].min())
        return {
            "bbox": {"x": x, "y": y, "w": math.ceil(whole["x1"].max()) - x, "h": math.ceil(whole["y1"].max()) - y},
            "vehicle_type": UNIDENTIFIED_VEHICLE_TYPE,
            "confidence": None,
            "smoke": self._map_record(whole, max(strengths), self._pixels(working), None, working),
        }

    def _pixels(self, working: np.ndarray) -> np.ndarray:
        """The map of the frame in hand, one value per pixel."""
        h, w = working.shape[:2]
        return cv2.resize(self._grid, (w, h), interpolation=cv2.INTER_LINEAR)

    def _map_record(self, region: Mapping[str, np.ndarray], strength: float, pixels: np.ndarray,
                    detection: Mapping[str, Any] | None, working: np.ndarray) -> dict[str, Any]:
        """The smoke record of *region* on *detection*, with the map itself (*pixels*) as its mask."""
        box, inside = _region_crop(region, *working.shape[:2])
        mask = np.where(inside, pixels[box[1]:box[3], box[0]:box[2]], 0.0).astype(np.float32)
        return {
            **self._record(box, mask, self.block_threshold, strength, "smoke_map", detection, working),
            "mask_threshold": self.block_threshold,
            "strength": strength,
        }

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

The detector can miss a vehicle that smokes.  When no vehicle and no helper box in a photo
has smoke, :meth:`MapSource.unidentified` reports the strong regions that belong to no box, as
one finding of a vehicle type of its own.  In a video :meth:`MapSource.free_regions` hands over
the regions of every frame without a vehicle, and :mod:`mlcore.smoke_unowned` decides after the
scan.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .config import UNIDENTIFIED_VEHICLE_TYPE
from .intensity import map_severity_score
from .smoke_cver import Box, GridFn, RegionSource, _region_crop
from .smoke_unowned import FreeRegion


def region_strength(values: np.ndarray, how: str) -> float:
    """Strength of a region from its patches: the highest (``"max"``) or the mean of the five highest."""
    highest = np.sort(values)[::-1]
    return float(highest[0] if how == "max" else highest[:5].mean())


def _at_pixels(grid: np.ndarray, shape: Sequence[int]) -> np.ndarray:
    """The map *grid*, one value per pixel of a frame of *shape*."""
    return cv2.resize(grid, (int(shape[1]), int(shape[0])), interpolation=cv2.INTER_LINEAR)


def _region_mask(region: Mapping[str, np.ndarray], pixels: np.ndarray) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """The crop box of *region*, and in it the map (*pixels*), zero outside the region."""
    box, inside = _region_crop(region, *pixels.shape[:2])
    return box, np.where(inside, pixels[box[1]:box[3], box[0]:box[2]], 0.0).astype(np.float32)


def _outline(region: Mapping[str, np.ndarray]) -> Box:
    return (float(region["x0"].min()), float(region["y0"].min()),
            float(region["x1"].max()), float(region["y1"].max()))


class MapSource(RegionSource):
    """Per-media smoke analyser on the smoke map."""

    label = "the smoke map"
    score = staticmethod(map_severity_score)

    def __init__(self, config: Any, grid_fn: GridFn, stride: int, one_frame: bool = False) -> None:
        self.rule = config.smoke_map_regions(one_frame)
        super().__init__(config, grid_fn, stride, self.rule.threshold, self.rule.min_blocks)
        #: Whether this media has a use for :meth:`free_regions`, and what they last were:
        #: (index of the frame, regions).
        self._collects_free = not one_frame and config.smoke_map_unowned_min_strength > 0
        self._free: tuple[int, list[FreeRegion]] = (-1, [])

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
        pixels = _at_pixels(self._grid, working.shape)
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
        x0, y0, x1, y1 = _outline(whole)
        x, y = int(x0), int(y0)
        return {
            "bbox": {"x": x, "y": y, "w": math.ceil(x1) - x, "h": math.ceil(y1) - y},
            "vehicle_type": UNIDENTIFIED_VEHICLE_TYPE,
            "confidence": None,
            "smoke": self._map_record(whole, max(strengths), _at_pixels(self._grid, working.shape), None, working),
        }

    def free_regions(self, raw: np.ndarray, working: np.ndarray, detections: Sequence[Mapping[str, Any]],
                     index: int) -> list[FreeRegion]:
        """The regions no helper box owns on a video frame without a vehicle; none on any other frame.

        Call it after :meth:`analyze` and :meth:`analyze_helpers`.  They have no use for the map
        on a frame without any box, so there it runs here.  A skipped frame (stride 2) takes over
        the regions of the frame before, unchanged, if that had no vehicle either.
        """
        if detections or not self._collects_free:
            return []
        if self.stride > 1 and index % self.stride:
            at, regions = self._free
            return regions if at == index - 1 else []
        if self.unowned is None:
            self.unowned = self._regions(raw, working)
        grid, shape = self._grid, working.shape[:2]
        pixels = _at_pixels(grid, shape) if self.unowned else None
        regions = []
        for region in self.unowned:
            strength = region_strength(region["values"], self.rule.score)
            smoke = self._map_record(region, strength, pixels, None, working)
            del smoke["mask"]           # up to the size of the picture: made again for the few that are reported
            regions.append(FreeRegion(_outline(region), strength, smoke, shape,
                                      lambda region=region: _region_mask(region, _at_pixels(grid, shape))[1]))
        self._free = (index, regions)
        return regions

    def _map_record(self, region: Mapping[str, np.ndarray], strength: float, pixels: np.ndarray,
                    detection: Mapping[str, Any] | None, working: np.ndarray) -> dict[str, Any]:
        """The smoke record of *region* on *detection*, with the map itself (*pixels*) as its mask."""
        box, mask = _region_mask(region, pixels)
        return {
            **self._record(box, mask, self.block_threshold, strength, "smoke_map", detection, working),
            "mask_threshold": self.block_threshold,
            "strength": strength,
        }

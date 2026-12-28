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

Record: all regions of a vehicle on the frame are one record, drawn and measured
together; ``strength``, and rounded ``confidence``, is that of the strongest.  The numbers
are measured on the map, interpolated to the frame's pixels, on the regions' own patches.
``mask`` is the same map as far out as it falls through the region threshold, which is up
to half a patch further (:func:`_drawn_mask`), so the overlay and the mask PNG have its
smooth outline and not the steps of the patches.  Patches count from the region threshold
on, not from the segmenter's ``mask_threshold``, for the measurements and for the overlay
(``mask_threshold`` in the record).  ``intensity`` has the two decimals people see
(:func:`mlcore.intensity.cut_score`), so every place that prints it or bands it agrees.

Stride, carry-over on skipped frames and helper boxes are those of
:class:`mlcore.smoke_cver.RegionSource`.

A photo can show smoke whose vehicle the detector missed.  When no vehicle and no helper
box in it has smoke, :meth:`MapSource.unidentified` reports the strong regions that belong
to no box, as one finding of a vehicle type of its own.  Videos never do.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .config import UNIDENTIFIED_VEHICLE_TYPE
from .intensity import cut_score, map_severity_score
from .smoke_cver import GridFn, RegionSource, _region_crop


def region_strength(values: np.ndarray, how: str) -> float:
    """Strength of a region from its patches: the highest (``"max"``) or the mean of the five highest."""
    highest = np.sort(values)[::-1]
    return float(highest[0] if how == "max" else highest[:5].mean())


def _together(regions: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """The patches of all *regions* as those of one."""
    return {side: np.concatenate([region[side] for region in regions]) for side in ("x0", "y0", "x1", "y1")}


def _drawn_mask(region: Mapping[str, np.ndarray], pixels: np.ndarray,
                grid_shape: Sequence[int]) -> tuple[tuple[int, int, int, int], np.ndarray]:
    """``(box, mask)``: the map (*pixels*) around *region* until it is below the region threshold.

    Between the centres of four patches the map is interpolated from those four, so it can
    reach the threshold only where one of them does: on the squares that have a patch of the
    region at a corner, half a patch further out than the region's own patches.  *box* is
    their outline.  Other regions have no part in these squares: patches that touch are one
    region.
    """
    (rows, cols), (h, w) = grid_shape, pixels.shape
    own = np.zeros((rows + 2, cols + 2), bool)          # with a rim: the map goes on flat to the picture's edge
    own[np.rint(region["y0"] * rows / h).astype(int) + 1, np.rint(region["x0"] * cols / w).astype(int) + 1] = True
    squares = own[1:, 1:] | own[1:, :-1] | own[:-1, 1:] | own[:-1, :-1]
    # The square of each pixel, by the coordinates cv2.resize gives its centre.
    y = np.floor((np.arange(h) + 0.5) * rows / h + 0.5).astype(int)
    x = np.floor((np.arange(w) + 0.5) * cols / w + 0.5).astype(int)
    down, across = np.flatnonzero(squares.any(axis=1)[y]), np.flatnonzero(squares.any(axis=0)[x])
    box = (int(across[0]), int(down[0]), int(across[-1]) + 1, int(down[-1]) + 1)
    inside = squares[np.ix_(y[box[1]:box[3]], x[box[0]:box[2]])]
    return box, np.where(inside, pixels[box[1]:box[3], box[0]:box[2]], 0.0).astype(np.float32)


class MapSource(RegionSource):
    """Per-media smoke analyser on the smoke map."""

    label = "the smoke map"
    score = staticmethod(map_severity_score)

    def __init__(self, config: Any, grid_fn: GridFn, stride: int, one_frame: bool = False) -> None:
        self.rule = config.smoke_map_regions(one_frame)
        super().__init__(config, grid_fn, stride, self.rule.threshold, self.rule.min_blocks)

    def _confirm_owned(self, regions, owners, working, detections) -> dict[int, dict[str, Any]]:
        owned: dict[int, list[Mapping[str, np.ndarray]]] = {}
        strongest: dict[int, float] = {}        # of the vehicles with a region that is smoke
        for region, owner in zip(regions, owners):
            if owner < 0:
                continue
            owned.setdefault(owner, []).append(region)
            strength = region_strength(region["values"], self.rule.score)
            if strength >= self.rule.confirm_threshold:
                strongest[owner] = max(strength, strongest.get(owner, 0.0))
        if not strongest:
            return {}
        pixels = self._pixels(working)
        return {owner: self._map_record(_together(owned[owner]), strength, pixels, detections[owner], working)
                for owner, strength in strongest.items()}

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
        whole = _together(regions)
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

    def _severity(self, features: Mapping[str, float], detection: Mapping[str, Any] | None, shape) -> dict[str, Any]:
        found = super()._severity(features, detection, shape)
        return {**found, "intensity": cut_score(found["intensity"], self.config.severity_low_max,
                                                self.config.severity_moderate_max)}

    def _map_record(self, region: Mapping[str, np.ndarray], strength: float, pixels: np.ndarray,
                    detection: Mapping[str, Any] | None, working: np.ndarray) -> dict[str, Any]:
        """The smoke record of *region* on *detection*, with the map itself (*pixels*) as its mask."""
        box, inside = _region_crop(region, *working.shape[:2])
        measured = np.where(inside, pixels[box[1]:box[3], box[0]:box[2]], 0.0).astype(np.float32)
        record = self._record(box, measured, self.block_threshold, strength, "smoke_map", detection, working)
        box, mask = _drawn_mask(region, pixels, self._grid.shape)
        return {
            **record,
            "mask": mask,
            "roi": {"x": box[0], "y": box[1], "w": box[2] - box[0], "h": box[3] - box[1]},
            "mask_threshold": self.block_threshold,
            "strength": strength,
        }

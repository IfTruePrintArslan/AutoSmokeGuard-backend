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
(:meth:`mlcore.config.MLConfig.smoke_map_lines`) next to the number of frames.  In a **photo**, or a video with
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

The detector can miss a vehicle that smokes.  When no vehicle and no helper box in a photo
has smoke, :meth:`MapSource.unidentified` reports the strong regions that belong to no box, as
one finding of a vehicle type of its own.  In a video :meth:`MapSource.free_regions` hands over
the regions of every frame that no box owns, and :mod:`mlcore.smoke_unowned` decides after the
scan.  So does :mod:`mlcore.plumes` with what :meth:`MapSource.plume_regions` says of every map: which
of several vehicles with smoke is the one that makes it.  That one also gets what the others had of it, so
in a video the record keeps its ``regions`` apart (:class:`SmokeRegion`, added up again by
:meth:`MapSource.together`), and ``mask_of`` draws some of them without the others.
"""

from __future__ import annotations

from functools import cache, partial
from itertools import count
from typing import Any, Collection, Mapping, NamedTuple, Sequence

import cv2
import numpy as np

from .config import UNIDENTIFIED_VEHICLE_TYPE
from .intensity import cut_score, map_severity_score
from .plumes import PlumeRegion
from .smoke_cver import Box, GridFn, RegionSource, _box, _crop_box, _region_crop
from .smoke_helpers import MAX_VEHICLE_THRESHOLD
from .smoke_unowned import FreeFrame, FreeRegion, box_around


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
    if not down.size or not across.size:    # a picture of a few pixels: none of them has its centre there
        return _region_mask(region, pixels)
    box = (int(across[0]), int(down[0]), int(across[-1]) + 1, int(down[-1]) + 1)
    inside = squares[np.ix_(y[box[1]:box[3]], x[box[0]:box[2]])]
    return box, np.where(inside, pixels[box[1]:box[3], box[0]:box[2]], 0.0).astype(np.float32)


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


def _mask_of(regions: Sequence[Mapping[str, Any]], grid: np.ndarray, shape: Sequence[int],
             numbers: Collection[int]) -> tuple[int, int, np.ndarray]:
    """``(right, down, mask)``: the mask of those *regions* of a vehicle's smoke that have one of the *numbers*, and
    how far it lies from the top left corner of the mask of all."""
    pixels = _at_pixels(grid, shape)
    whole = _drawn_mask(_together(regions), pixels, grid.shape)[0]
    box, mask = _drawn_mask(_together([r for r in regions if r["number"] in numbers]), pixels, grid.shape)
    return box[0] - whole[0], box[1] - whole[1], mask


class SmokeRegion(NamedTuple):
    """One region of a vehicle's smoke, as far as it matters for the numbers of the whole."""

    #: That of its :class:`mlcore.plumes.PlumeRegion`.
    number: int
    box: Box
    strength: float
    #: Its pixels that are smoke, and P(smoke) summed over them.
    pixels: int
    total: float


class MapSource(RegionSource):
    """Per-media smoke analyser on the smoke map."""

    label = "the smoke map"
    ends_the_pass = True
    score = staticmethod(map_severity_score)

    def __init__(self, config: Any, grid_fn: GridFn, stride: int, one_frame: bool = False,
                 corrected: bool = False) -> None:
        """*corrected*: what *grid_fn* gives has gone through the motion reader."""
        self.rule = config.smoke_map_regions(one_frame)
        super().__init__(config, grid_fn, stride, self.rule.threshold, self.rule.min_blocks)
        #: Whether this media has a use for :meth:`free_regions`, and what that last gave:
        #: (index of the frame, its regions).
        self._collects_free = not one_frame and config.smoke_map_lines(corrected)[1] > 0
        self._free: tuple[int, FreeFrame | None] = (-1, None)
        #: The same for :meth:`all_regions`, which only the corrected map of a video has a use for.
        self._collects_all = corrected and not one_frame and config.smoke_motion_any_owner_min_strength > 0
        self._all: tuple[int, FreeFrame | None] = (-1, None)
        #: Whether :meth:`free_regions` is asked on frames with a vehicle in view as well.
        self.free_on_every_frame = self._collects_free and config.smoke_map_unowned_every_frame
        #: From which P(smoke) on touching patches are one plume (:meth:`plume_regions`); 0: nobody asks.
        self._part_threshold = 0.0 if one_frame else config.smoke_map_part_threshold
        #: The frame :meth:`has_regions` looked at, its map and regions, until the step that needs them.
        self._looked: tuple[np.ndarray, np.ndarray, list[dict[str, Any]]] | None = None
        #: Whether it found a region on the last map.
        self._found = False
        #: Numbers for the regions of the run.
        self._numbers = count()
        #: Set when the vehicle threshold is above the default: a box from this confidence on is not listed
        #: then, but there is a vehicle in the picture all the same, and loose smoke is as a rule that vehicle's.
        self.in_view_conf = (MAX_VEHICLE_THRESHOLD
                             if self._collects_free and not self.free_on_every_frame
                             and config.conf_threshold > MAX_VEHICLE_THRESHOLD else None)

    def has_regions(self, raw: np.ndarray, working: np.ndarray, index: int) -> bool:
        """Whether this video frame has a region of the map: somewhere smoke that could be a vehicle's.

        Call before :meth:`analyze`; the map runs here then, and the steps that follow use it.
        On a frame the map skips (stride 2) the answer is that of the frame before, whose regions it takes over.
        """
        self._looked = None
        if self.stride == 1 or index % self.stride == 0:
            regions = self._regions(raw, working)
            self._looked, self._found = (raw, self._grid, regions), bool(regions)
        return self._found

    def _regions(self, raw: np.ndarray, working: np.ndarray) -> list[dict[str, Any]]:
        looked, self._looked = self._looked, None
        if looked is not None and looked[0] is raw:
            self._grid, self.regions = looked[1], looked[2]
            return self.regions
        regions = super()._regions(raw, working)
        for region in regions:
            region["number"] = next(self._numbers)
        return regions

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
        pixels = _at_pixels(self._grid, working.shape)
        out = {}
        for owner, strength in strongest.items():
            out[owner] = self._map_record(_together(owned[owner]), strength, pixels, self._grid.shape,
                                          detections[owner], working)
            if self._part_threshold > 0:        # after the scan they can turn out to be another vehicle's
                out[owner]["regions"] = tuple(self._measured(region, pixels) for region in owned[owner])
                out[owner]["mask_of"] = partial(_mask_of, owned[owner], self._grid, working.shape[:2])
        return out

    def _measured(self, region: Mapping[str, Any], pixels: np.ndarray) -> SmokeRegion:
        values = _region_mask(region, pixels)[1]
        smoke = values[values >= self.block_threshold]
        return SmokeRegion(region["number"], _outline(region), region_strength(region["values"], self.rule.score),
                           smoke.size, float(smoke.sum(dtype=np.float64)))

    def together(self, regions: Sequence[SmokeRegion], detection: Mapping[str, Any],
                 shape: Sequence[int]) -> dict[str, Any]:
        """What a result says of the smoke of *detection* if it is these *regions* of one frame.

        The same numbers as if the map had given them to it: they have no pixel in common, so they add up.
        """
        pixels = sum(region.pixels for region in regions)
        mean = round(sum(region.total for region in regions) / pixels, 6) if pixels else 0.0
        x0, y0, x1, y1 = zip(*(region.box for region in regions))
        left, top, right, bottom = _crop_box((min(x0), min(y0), max(x1), max(y1)), *shape[:2])
        return {
            **self._severity({"mask_pixels": pixels, "mean_opacity": mean}, detection, shape),
            "confidence": round(max(region.strength for region in regions), 6),
            "area_ratio": round(pixels / ((right - left) * (bottom - top)), 6),
            "opacity": mean,
        }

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
        return {
            "bbox": box_around(map(_outline, regions)),
            "vehicle_type": UNIDENTIFIED_VEHICLE_TYPE,
            "confidence": None,
            "smoke": self._map_record(_together(regions), max(strengths), _at_pixels(self._grid, working.shape),
                                      self._grid.shape, None, working),
        }

    def free_regions(self, raw: np.ndarray, working: np.ndarray, index: int) -> FreeFrame | None:
        """The regions no box owns on a video frame; ``None``: there are none.

        Call after :meth:`analyze` and :meth:`analyze_helpers`; without :attr:`free_on_every_frame`
        only for a frame without a vehicle in view.  Those two have no use for the map on a frame
        without any box, so there it runs here.  A skipped frame (stride 2) takes over the regions of
        the frame before, unchanged, if this was called for that one.
        """
        if not self._collects_free:
            return None
        if self.stride > 1 and index % self.stride:
            at, free = self._free
            return free if at == index - 1 else None
        if self.unowned is None:
            self.unowned = self._regions(raw, working)
        self._free = (index, self._free_frame(self.unowned, working.shape[:2]) if self.unowned else None)
        return self._free[1]

    def all_regions(self, raw: np.ndarray, working: np.ndarray, index: int) -> FreeFrame | None:
        """All regions of a video frame, whoever owns them; ``None``: there are none, or nobody asks.

        Call after everything else on the frame.  A skipped frame (stride 2) takes over the regions of the
        frame before, as :meth:`free_regions` does.
        """
        if not self._collects_all:
            return None
        if self.stride > 1 and index % self.stride:
            at, frame = self._all
            return frame if at == index - 1 else None
        regions = self._regions(raw, working) if self.regions is None else self.regions
        self._all = (index, self._free_frame(regions, working.shape[:2]) if regions else None)
        return self._all[1]

    def plume_regions(self, boxes: Sequence[Mapping[str, Any]]) -> list[PlumeRegion] | None:
        """All regions of a video frame, for :mod:`mlcore.plumes`; ``None``: it has none, or the map did not run.

        *boxes*: the frame's vehicles, then its helper boxes.  Call it after everything else.
        """
        if not self.regions or self._part_threshold <= 0:
            return None
        whole = (np.asarray(self._grid, np.float32) >= self._part_threshold).astype(np.uint8)
        parts = cv2.connectedComponents(whole, connectivity=8)[1]
        x0, y0, x1, y1 = np.array([_box(box) for box in boxes], np.float64).reshape(-1, 4).T
        found = []
        for region in self.regions:
            left, top, right, bottom = (region[side][:, None] for side in ("x0", "y0", "x1", "y1"))
            touches = ((np.minimum(right, x1) > np.maximum(left, x0)) & (np.minimum(bottom, y1) > np.maximum(top, y0)))
            found.append(PlumeRegion(region["number"], _outline(region), int(parts[region["block"]]),
                                     region.get("owner"), tuple(np.flatnonzero(touches.any(axis=0)).tolist())))
        return found

    def _free_frame(self, regions: Sequence[Mapping[str, np.ndarray]], shape: tuple[int, int]) -> FreeFrame:
        """*regions* of the map in hand, with what it takes to measure them later: the map, not the picture."""
        grid = self._grid
        strengths = [region_strength(region["values"], self.rule.score) for region in regions]
        # The numbers that come from the picture (edges, darkness) are not reported.
        blank = np.broadcast_to(np.uint8(0), shape)

        def whole(places: tuple[int, ...]) -> dict[str, np.ndarray]:
            return _together([regions[place] for place in places])

        @cache
        def measure(places: tuple[int, ...]) -> dict[str, Any]:
            record = self._map_record(whole(places), max(strengths[place] for place in places),
                                      _at_pixels(grid, shape), grid.shape, None, blank)
            del record["mask"]
            return record

        def mask(places: tuple[int, ...]) -> np.ndarray:
            return _drawn_mask(whole(places), _at_pixels(grid, shape), grid.shape)[1]

        return FreeFrame(tuple(map(FreeRegion, map(_outline, regions), strengths)), shape, measure, mask)

    def _severity(self, features: Mapping[str, float], detection: Mapping[str, Any] | None, shape) -> dict[str, Any]:
        found = super()._severity(features, detection, shape)
        return {**found, "intensity": cut_score(found["intensity"], self.config.severity_low_max,
                                                self.config.severity_moderate_max)}

    def _map_record(self, region: Mapping[str, np.ndarray], strength: float, pixels: np.ndarray,
                    grid_shape: Sequence[int], detection: Mapping[str, Any] | None,
                    working: np.ndarray) -> dict[str, Any]:
        """The smoke record of *region* on *detection*, with the map itself (*pixels*) as its mask."""
        box, measured = _region_mask(region, pixels)
        record = self._record(box, measured, self.block_threshold, strength, "smoke_map", detection, working)
        box, mask = _drawn_mask(region, pixels, grid_shape)
        return {
            **record,
            "mask": mask,
            "roi": {"x": box[0], "y": box[1], "w": box[2] - box[0], "h": box[3] - box[1]},
            "mask_threshold": self.block_threshold,
            "strength": strength,
        }

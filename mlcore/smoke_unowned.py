"""Smoke without a vehicle in a video: regions of the smoke map on frames without a vehicle, joined over time.

Why
---
The detector misses some vehicles altogether: one behind its own smoke, one cut off by the
picture's edge, a machine it has no class for.  Their smoke belongs to no box, so the video
stayed silent however plain it was.

Rule
----
* A sampled frame is *free* when the detector kept no vehicle box on it; helper boxes do not
  matter.  On a free frame every region of the smoke map that no helper box owns counts, on
  any other frame none: there it is as a rule the smoke of the vehicle in the picture.
* Regions are joined into *chains*, frame by frame.  A chain takes a region when its own newest
  one is at most :data:`MAX_GAP` sampled frames without it back, and the two boxes overlap (IoU
  over :data:`MIN_IOU`) or lie close (their centres less than :data:`MAX_DISTANCE` of the
  longest side of the two apart).  The best overlap is served first, then the smallest distance;
  a region and a chain are used once a frame.  A region that is left over starts a chain.
* A chain is smoke when it has the hits and the run a vehicle needs, and over its strongest
  regions at least ``smoke_map_unowned_min_strength``: more than a vehicle, because no vehicle
  supports it.
* It is reported only when no vehicle and no helper box of the video smokes.  Next to one it is
  nearly always the same smoke, before or after the detector had its vehicle.

However many chains pass, they are **one finding** of the type ``UNIDENTIFIED_VEHICLE_TYPE``, as
in a photo, with one row for every sampled frame on which one of them has a region (the strongest
if several have).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from .tracking import PersistenceRule, Track, mean_strength, track_is_persistent

__all__ = ["FreeRegion", "UnownedSmoke"]

#: Sampled frames without a region a chain may bridge.
MAX_GAP = 2
#: What makes a region the next one of a chain: either is enough.
MIN_IOU = 0.15
MAX_DISTANCE = 0.5
#: Regions are made of patches, so boxes at exactly those values do occur.  They do not join,
#: whatever the last digit of the division says.
_TIE = 1e-6

#: ``(x0, y0, x1, y1)`` in pixels of the frame.
Box = tuple[float, float, float, float]


@dataclass(frozen=True, eq=False)
class FreeRegion:
    """One region of the smoke map on a free frame."""

    box: Box
    strength: float
    #: Its smoke record without the mask.
    smoke: Mapping[str, Any]
    #: Height and width of the frame.
    shape: tuple[int, int]
    #: Makes the mask.
    mask: Callable[[], np.ndarray]

    @property
    def bbox(self) -> dict[str, int]:
        x, y = int(self.box[0]), int(self.box[1])
        return {"x": x, "y": y, "w": math.ceil(self.box[2]) - x, "h": math.ceil(self.box[3]) - y}


@dataclass(frozen=True, eq=False)
class Sighting:
    """A region at its place in the video; *step* counts the sampled frames."""

    step: int
    frame_index: int
    timestamp: float
    region: FreeRegion
    #: Its place among the regions of the frame; of two equally strong ones the first is taken.
    order: int = 0

    @property
    def rank(self) -> tuple[float, int]:
        return self.region.strength, -self.order


@dataclass(eq=False)
class _Chain:
    track: Track
    sightings: list[Sighting] = field(default_factory=list)
    peak: float = 0.0

    @property
    def last(self) -> Sighting:
        return self.sightings[-1]

    def add(self, seen: Sighting) -> None:
        strength = seen.region.strength
        self.track.add(seen.step, seen.frame_index, (float(seen.region.smoke["intensity"]), strength))
        self.sightings.append(seen)
        self.peak = max(self.peak, strength)


class UnownedSmoke:
    """Collects the free frames of one video and decides, after the scan, whether they show smoke."""

    def __init__(self, rule: PersistenceRule, max_frames: int) -> None:
        #: What a chain needs.  No share: with gaps of two frames it is always above 30 %.
        self.rule = rule._replace(min_fraction=0.0, window_rows=0)
        self.max_frames = max_frames
        self.chains: list[_Chain] = []
        #: The frames to draw it on: step -> (frame, {chain: strength of its region there}).
        self._frames: dict[int, tuple[np.ndarray, dict[int, float]]] = {}

    def add(self, step: int, frame_index: int, timestamp: float, regions: Sequence[FreeRegion],
            working: np.ndarray) -> None:
        """The regions of one free frame; frames in time order."""
        if not regions:
            return
        joined = self._join(step, [region.box for region in regions])
        for order, (region, k) in enumerate(zip(regions, joined)):
            self.chains[k].add(Sighting(step, frame_index, timestamp, region, order))
        self._frames[step] = (working, {k: r.strength for r, k in zip(regions, joined)})
        self._drop_frames(step)
        if step in self._frames:        # a copy: the decoder may use the picture's memory again
            self._frames[step] = (working.copy(), self._frames[step][1])

    def _join(self, step: int, boxes: Sequence[Box]) -> list[int]:
        """The chain of each region of a frame, new ones made where none fits."""
        pairs = []
        for k, chain in enumerate(self.chains):
            if step - chain.last.step - 1 > MAX_GAP:
                continue
            for i, box in enumerate(boxes):
                overlap, distance = _compare(box, chain.last.region.box)
                if overlap > MIN_IOU + _TIE or distance < MAX_DISTANCE - _TIE:
                    pairs.append((-round(overlap, 6), round(distance, 6), i, k))
        taken: dict[int, int] = {}
        for _overlap, _distance, i, k in sorted(pairs):
            if i not in taken and k not in taken.values():
                taken[i] = k
        for i in range(len(boxes)):
            if i not in taken:
                taken[i] = len(self.chains)
                self.chains.append(_Chain(Track(track_id=taken[i])))
        return [taken[i] for i in range(len(boxes))]

    def _drop_frames(self, step: int) -> None:
        """Keep the *max_frames* frames most worth drawing: the strongest of each chain, then the strongest of all.

        A region below the strength the rule asks for is never its chain's strongest if the
        chain passes, and a chain that has ended without passing never will.
        """
        worth = {}
        for at, (_frame, strengths) in self._frames.items():
            here = [(value == self.chains[k].peak, value) for k, value in strengths.items()
                    if value >= self.rule.min_strength
                    and (step - self.chains[k].last.step <= MAX_GAP or self._passes(self.chains[k]))]
            if here:
                worth[at] = (*max(here), -at)
        best = sorted(worth, key=worth.__getitem__, reverse=True)[:self.max_frames]
        self._frames = {at: self._frames[at] for at in best}

    # -- after the scan ----------------------------------------------------- #
    def _passes(self, chain: _Chain) -> bool:
        return track_is_persistent(chain.track, *self.rule)

    def strength(self) -> float | None:
        """That of the strongest chain with enough hits, whether it passes or not; ``None``: there is none."""
        counts = self.rule._replace(min_strength=0.0)
        return max((mean_strength(c.track.strengths, self.rule.strength_frames) for c in self.chains
                    if track_is_persistent(c.track, *counts)), default=None)

    def report(self, rows: int) -> dict[str, Any]:
        """``result["smoke_persistence"]["unidentified"]``, given the number of *rows* that were reported."""
        strength = self.strength()
        return {"min_strength": self.rule.min_strength,
                "strength": None if strength is None else round(strength, 6), "rows_reported": rows}

    def rows(self) -> list[Sighting]:
        """The finding, one row a frame in time order; empty: no chain passes."""
        out: dict[int, Sighting] = {}
        for chain in filter(self._passes, self.chains):
            for seen in chain.sightings:
                if seen.step not in out or seen.rank > out[seen.step].rank:
                    out[seen.step] = seen
        return [out[step] for step in sorted(out)]

    def frame(self, seen: Sighting) -> np.ndarray | None:
        """The picture of *seen*, if it was kept."""
        return self._frames.get(seen.step, (None,))[0]


def _compare(a: Box, b: Box) -> tuple[float, float]:
    """IoU of two boxes, and the distance of their centres in units of the longest side of the two."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = w * h if w > 0 and h > 0 else 0.0
    overlap = inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    apart = math.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / 2.0
    return overlap, apart / max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])

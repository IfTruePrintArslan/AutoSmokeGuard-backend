"""Smoke without a vehicle in a video: regions of the smoke map that no box owns, joined over time.

Why
---
The detector misses some vehicles altogether: one behind its own smoke, one cut off by the
picture's edge, a machine it has no class for.  Their smoke belongs to no box, so the video
stayed silent however plain it was, also while other vehicles were in view.

Rule
----
* On every sampled frame the regions of the smoke map that neither a vehicle box nor a helper
  box owns count.  With ``smoke_map_unowned_every_frame`` off, only those of a frame without a
  vehicle box do; helper boxes do not matter there, except those a vehicle threshold above the
  default has made of vehicle boxes.
* Regions are joined into *chains*, frame by frame.  A chain takes a region when its own newest
  one is at most :data:`MAX_GAP` sampled frames without it back, and the two boxes overlap (IoU
  over :data:`MIN_IOU`) or lie close (their centres less than :data:`MAX_DISTANCE` of the
  longest side of the two apart).  The best overlap is served first, then the smallest distance;
  a region and a chain are used once a frame.  A region that is left over starts a chain.
* A chain is smoke when it has the hits and the run a vehicle needs (the puff way of a vehicle
  is not for it), and over its strongest
  regions at least ``smoke_map_unowned_min_strength`` (behind the motion reader
  ``smoke_motion_unowned_min_strength``).  Their number grows with the frame rate
  (:func:`mlcore.tracking.frames_per_third`), where a vehicle's is the same at every one.  Where
  only every other sampled frame has a map, both are twice as many: the same number of maps.
* It is reported only when no vehicle and no helper box of the video smokes.  Next to one it is
  nearly always the same smoke, before or after the detector had its vehicle.

However many chains pass, they are **one finding** of the type ``UNIDENTIFIED_VEHICLE_TYPE``, as
in a photo, with one row for every sampled frame on which one of them has a region.  If several
have one there, they are measured and drawn together, and the row has the strength of the strongest.

Smoke whose owner changes
-------------------------
A shaking camera can move the boxes so far between two sampled frames that every frame starts a
new vehicle, and several cars can drive through smoke that hangs at one place.  Every region then
has an owner, but no vehicle has it often enough.  So behind the motion reader, and only when
nothing else raised an alarm, chains of **all** regions are judged, whoever owns them
(:class:`AnyOwnerSmoke`): joined, counted and reported as above, with a much higher line of their
own (``smoke_motion_any_owner_min_strength``).  There is none on the plain map.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

import numpy as np

from .pictures import smoke_interest
from .tracking import PersistenceRule, Track, mean_strength, track_is_persistent

__all__ = ["AnyOwnerSmoke", "FreeFrame", "FreeRegion", "RegionChains", "UnownedSmoke", "box_around"]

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


def box_around(boxes: Iterable[Box]) -> dict[str, int]:
    """The ``bbox`` around all *boxes*, in whole pixels."""
    x0, y0, x1, y1 = zip(*boxes)
    x, y = int(min(x0)), int(min(y0))
    return {"x": x, "y": y, "w": math.ceil(max(x1)) - x, "h": math.ceil(max(y1)) - y}


class RegionChains:
    """Joins the regions of a video into chains, frame by frame; the rule is in the module docstring."""

    def __init__(self) -> None:
        self.count = 0
        #: Step and box of the newest region of every chain that can still go on.
        self._newest: dict[int, tuple[int, Box]] = {}

    def join(self, step: int, boxes: Sequence[Box]) -> list[int]:
        """The chain of each region of a frame, by number; new ones where none fits.  Frames in time order."""
        self._newest = {k: seen for k, seen in self._newest.items() if step - seen[0] - 1 <= MAX_GAP}
        pairs = []
        for k, (_step, last_box) in self._newest.items():
            for i, box in enumerate(boxes):
                overlap, distance = _compare(box, last_box)
                if overlap > MIN_IOU + _TIE or distance < MAX_DISTANCE - _TIE:
                    pairs.append((-round(overlap, 6), round(distance, 6), i, k))
        taken: dict[int, int] = {}
        for _overlap, _distance, i, k in sorted(pairs):
            if i not in taken and k not in taken.values():
                taken[i] = k
        for i, box in enumerate(boxes):
            if i not in taken:
                taken[i] = self.count
                self.count += 1
            self._newest[taken[i]] = (step, box)
        return [taken[i] for i in range(len(boxes))]


class FreeRegion(NamedTuple):
    """One region of the smoke map."""

    box: Box
    strength: float


@dataclass(frozen=True, eq=False)
class FreeFrame:
    """The regions of the smoke map on one free frame."""

    regions: tuple[FreeRegion, ...]
    #: Height and width of the frame.
    shape: tuple[int, int]
    #: The smoke record of the regions at the given places in *regions*, all together, without its mask;
    #: and that mask.  Neither is made ahead: which regions belong to the finding is known after the scan,
    #: and a mask can be as large as the picture.
    measure: Callable[[tuple[int, ...]], Mapping[str, Any]]
    mask: Callable[[tuple[int, ...]], np.ndarray]


@dataclass(frozen=True, eq=False)
class Sighting:
    """What a chain has on a frame, or the whole finding: the regions at *places* of *frame*.

    *step* counts the sampled frames.
    """

    step: int
    frame_index: int
    timestamp: float
    frame: FreeFrame
    places: tuple[int, ...]

    @property
    def regions(self) -> list[FreeRegion]:
        return [self.frame.regions[place] for place in self.places]

    @property
    def bbox(self) -> dict[str, int]:
        return box_around(region.box for region in self.regions)

    @property
    def smoke(self) -> Mapping[str, Any]:
        return self.frame.measure(self.places)

    def mask(self) -> np.ndarray:
        return self.frame.mask(self.places)


@dataclass(eq=False)
class _Chain:
    track: Track
    #: One region each.
    sightings: list[Sighting] = field(default_factory=list)

    @property
    def last(self) -> Sighting:
        return self.sightings[-1]

    def add(self, seen: Sighting) -> None:
        (region,) = seen.regions
        self.track.add(seen.step, seen.frame_index, (0.0, region.strength))     # 0: the rule asks for no severity
        self.sightings.append(seen)


@dataclass(eq=False)
class _Picture:
    """A frame that may be drawn."""

    image: np.ndarray
    frame: FreeFrame
    #: The chain of each region of the frame.
    chains: list[int]


class UnownedSmoke:
    """Collects the free frames of one video and decides, after the scan, whether they show smoke."""

    def __init__(self, rule: PersistenceRule, max_pictures: int) -> None:
        #: What a chain needs.  No share: with gaps of two frames it is always above 30 %.
        self.rule = rule._replace(min_fraction=0.0, window_rows=0, puff_hits=0, puff_run=0)
        self.max_pictures = max_pictures
        self.chains: list[_Chain] = []
        self._joiner = RegionChains()
        #: The frames to draw it on, by step.
        self._pictures: dict[int, _Picture] = {}

    def add(self, step: int, frame_index: int, timestamp: float, frame: FreeFrame, working: np.ndarray) -> None:
        """One free frame with regions, and its picture *working*; frames in time order."""
        joined = self._joiner.join(step, [region.box for region in frame.regions])
        for place, k in enumerate(joined):
            if k == len(self.chains):
                self.chains.append(_Chain(Track(track_id=k)))
            self.chains[k].add(Sighting(step, frame_index, timestamp, frame, (place,)))
        self._pictures[step] = _Picture(working, frame, joined)
        self._drop_pictures(step)
        if step in self._pictures:      # a copy: the decoder may use the picture's memory again
            self._pictures[step].image = working.copy()

    def _drop_pictures(self, step: int) -> None:
        """Keep the *max_pictures* pictures most worth showing.

        Two must stay for the result: that with the highest severity, its main picture, and that
        with the strongest region.  Which chains pass is known only after the scan; one that has
        ended without passing is out already.  So the two are taken from the chains that are sure
        to pass, and every other chain keeps a picture that would take their place if it passed
        too.  The rest go by severity, first those with a chain that passes so far.
        """
        there = {at: {k: place for place, k in enumerate(picture.chains) if self._can_pass(self.chains[k], step)}
                 for at, picture in self._pictures.items()}
        stay = [at for at in there if there[at]]
        if len(stay) > self.max_pictures:
            chains = {k for at in stay for k in there[at]}
            passing = {k for k in chains if self._passes(self.chains[k])}
            sure = {k for k in passing if self._is_sure(self.chains[k], step)}

            def places(at: int, among: set[int]) -> tuple[int, ...]:
                """The regions of the chains *among* on a picture."""
                return tuple(place for k, place in there[at].items() if k in among)

            def severity(at: int, among: set[int]) -> tuple[Any, int]:
                smoke = self._pictures[at].frame.measure(places(at, among))
                return smoke_interest([{"smoke": smoke}]), -at              # of equal ones the earlier

            def strength(at: int, among: set[int]) -> tuple[float, int]:
                regions = self._pictures[at].frame.regions
                return max(regions[place].strength for place in places(at, among)), -at

            needed, hoped = set(), set()
            for value in (severity, strength):
                best = max(((value(at, sure), at) for at in stay if not sure.isdisjoint(there[at])), default=None)
                if best is not None:
                    needed.add(best[1])
                for k in chains - sure:
                    own = max((value(at, sure | {k}), at) for at in stay if k in there[at])
                    if best is None or own > best:
                        hoped.add(own[1])

            def rank(at: int) -> tuple[Any, ...]:
                so_far = passing.intersection(there[at])
                return at in needed, at in hoped, bool(so_far), severity(at, so_far or chains)

            stay.sort(key=rank, reverse=True)
            del stay[self.max_pictures:]
        self._pictures = {at: self._pictures[at] for at in stay}

    def _can_pass(self, chain: _Chain, step: int) -> bool:
        """Whether *chain* passes or can still go on after *step*."""
        return step - chain.last.step <= MAX_GAP or self._passes(chain)

    def _is_sure(self, chain: _Chain, step: int) -> bool:
        """Whether *chain* passes whatever comes after *step*.

        Until it has all the regions its strength is taken over, a weak one can still lower it.
        """
        ended = step - chain.last.step > MAX_GAP
        return self._passes(chain) and (ended or len(chain.track.strengths) >= self.rule.strength_frames)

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
        found: dict[int, list[Sighting]] = {}
        for chain in filter(self._passes, self.chains):
            for seen in chain.sightings:
                found.setdefault(seen.step, []).append(seen)
        return [replace(seen[0], places=tuple(sorted(place for one in seen for place in one.places)))
                for _step, seen in sorted(found.items())]

    def picture(self, row: Sighting) -> np.ndarray | None:
        """The picture of *row*, if it was kept."""
        kept = self._pictures.get(row.step)
        return None if kept is None else kept.image


class AnyOwnerSmoke(UnownedSmoke):
    """:class:`UnownedSmoke` for all regions of every frame, whoever owns them.

    It is fed on every frame with smoke, also in the many videos in which a vehicle smokes, so it
    must cost next to nothing: it keeps few pictures and chooses them by the regions' sizes and
    strengths, which it has, and not by their severity, which would have to be measured.
    """

    stopped = False

    def __init__(self, rule: PersistenceRule, max_pictures: int) -> None:
        super().__init__(rule, max_pictures)
        #: Verdict of each chain, by how many sightings it was reached with.
        self._verdicts: dict[int, tuple[int, bool]] = {}

    def _passes(self, chain: _Chain) -> bool:
        """As for :class:`UnownedSmoke`, judged once until the chain grows: the pictures ask on every frame."""
        known = self._verdicts.get(chain.track.track_id)
        if known is None or known[0] != len(chain.sightings):
            known = self._verdicts[chain.track.track_id] = len(chain.sightings), super()._passes(chain)
        return known[1]

    def stop(self) -> None:
        """Forget everything: another alarm is certain, so this finding will not be asked for."""
        self.stopped = True
        self.chains, self._pictures = [], {}

    def _drop_pictures(self, step: int) -> None:
        """Keep *max_pictures*: that with the strongest region, and those with the largest ones.

        Of the chains that can still pass, and those that pass so far come first.
        """
        worth: dict[int, tuple[bool, float, float]] = {}          # step -> passes, size, strength
        for at, picture in self._pictures.items():
            alive = [(self._passes(self.chains[k]), region)
                     for region, k in zip(picture.frame.regions, picture.chains) if self._can_pass(self.chains[k], step)]
            if alive:
                passes = any(passing for passing, _region in alive)
                regions = [region for passing, region in alive if passing or not passes]
                size = sum((r.box[2] - r.box[0]) * (r.box[3] - r.box[1]) for r in regions)
                worth[at] = passes, size, max(r.strength for r in regions)
        stay = sorted(worth, key=lambda at: (worth[at][0], worth[at][1], -at), reverse=True)
        if len(stay) > self.max_pictures:
            strongest = max(worth, key=lambda at: (worth[at][0], worth[at][2], -at))
            stay.remove(strongest)
            stay = [strongest, *stay[:self.max_pictures - 1]]
        self._pictures = {at: self._pictures[at] for at in stay}


def _compare(a: Box, b: Box) -> tuple[float, float]:
    """IoU of two boxes, and the distance of their centres in units of the longest side of the two."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = w * h if w > 0 and h > 0 else 0.0
    overlap = inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    apart = math.hypot(a[0] + a[2] - b[0] - b[2], a[1] + a[3] - b[1] - b[3]) / 2.0
    return overlap, apart / max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])

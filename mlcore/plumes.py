"""One owner for one plume: which of the vehicles with smoke in a video are listed for it.

Why
---
A region of the smoke map goes to one vehicle a frame, as a rule the one it overlaps most
(:func:`mlcore.smoke_cver.assign_regions`).  So a truck that drives through the smoke of another, a
car parked beside it or a trailer gets the smoke on some frames, and a few of them are enough to be
listed as smoking, with its number plate.

Rule
----
* The regions of all frames, whoever they were given to, are joined over time into chains as those
  without a vehicle are (:class:`mlcore.smoke_unowned.RegionChains`); a step is a frame the map ran on.
* Regions of one frame that are one *part* of the map, connected by touching patches of at least
  ``smoke_map_part_threshold``, are pieces of one plume, and so are their chains.
* A plume belongs to the vehicle with smoke whose boxes its regions overlap on the most frames.
  Between equal ones it is the one that was given a region of it on more frames, then the one with the
  stronger smoke, then the one seen first.
* A vehicle keeps its smoke if on as many sampled frames as an alarm needs (``smoke_map_min_hits``) a
  region of a plume of its own overlaps it or was given to it.  If no vehicle does, the strongest one
  keeps its smoke.

The vehicles are those of the list, so several tracks of one vehicle count as one
(:func:`mlcore.listing.joined_tracks`).  A photo has nothing to follow and keeps all of them.

Whether there is an alarm was decided before and does not change.  A vehicle that loses its smoke here
is a clean one from then on: in the numbers, the pictures and the list, and its plate is not read.  Like
those of every clean vehicle its helper boxes are not reported, so one known only from them is not there.

What it had of a plume goes to the owner, on every sampled frame on which that has a box
(:func:`handed_over`): it counts as smoke of the owner's, in the numbers and in the pictures.  On a frame
without the owner it is not reported.  Test numbers: backend README, "One owner for one plume".
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Callable, Mapping, NamedTuple, Sequence

from .smoke_unowned import Box, RegionChains

__all__ = ["BoxTrack", "HandOver", "PlumeRegion", "Plumes", "handed_over"]

#: The track of a box: ``(True, joint track)`` of a helper box, ``(False, track)`` of any other.
BoxTrack = tuple[bool, int]


class PlumeRegion(NamedTuple):
    """One region of the smoke map on a frame.  The frame's boxes have numbers, the vehicles before the helper boxes."""

    #: No other region of the video has it.
    number: int
    box: Box
    #: The same number for all regions of the frame that are one part of the map.
    part: int
    #: The box the region was given to, and those that one of its patches overlaps.
    owner: int | None
    touches: tuple[int, ...]


class Plumes:
    """Follows the plumes of one video, and says after the scan whose they are."""

    def __init__(self, min_frames: int, frames_per_map: int = 1) -> None:
        #: Sampled frames a vehicle needs in plumes of its own, and for how many of them a map stands.
        self.min_frames = min_frames
        self.frames_per_map = frames_per_map
        self._joiner = RegionChains()
        #: Chain -> a chain of the same plume; the first of a plume leads to itself.
        self._same_plume: list[int] = []
        #: Every region: its number, step and chain, and the tracks of its owner and of the boxes it touches.
        self._regions: list[tuple[int, int, int, BoxTrack | None, tuple[BoxTrack, ...]]] = []

    def add(self, step: int, regions: Sequence[PlumeRegion], tracks: Sequence[BoxTrack]) -> None:
        """The *regions* of one map, and whose the boxes of its frame are.  *step* counts the maps; in time order.

        Without *tracks* for the helper boxes, when the helper step has failed, they are nobody's.
        """
        chains = self._joiner.join(step, [region.box for region in regions])
        self._same_plume.extend(range(len(self._same_plume), self._joiner.count))
        parts: dict[int, int] = {}
        for region, chain in zip(regions, chains):
            first, other = self._plume(parts.setdefault(region.part, chain)), self._plume(chain)
            self._same_plume[max(first, other)] = min(first, other)
            owner = tracks[region.owner] if region.owner is not None and region.owner < len(tracks) else None
            touches = tuple(tracks[number] for number in region.touches if number < len(tracks))
            self._regions.append((region.number, step, chain, owner, touches))

    def _plume(self, chain: int) -> int:
        while self._same_plume[chain] != chain:
            chain = self._same_plume[chain]
        return chain

    def smoking(self, vehicles: Mapping[int, float],
                vehicle_of: Callable[[BoxTrack], int | None]) -> dict[int, set[int]]:
        """The *vehicles* that keep their smoke, each with the numbers of all regions of its plumes.

        Args:
            vehicles: The listed vehicles with smoke, and how strong it is.
            vehicle_of: The listed vehicle a track belongs to; any answer that is not one of
                *vehicles* means none.
        """
        touched, given = (defaultdict(lambda: defaultdict(set)) for _ in range(2))      # plume -> vehicle -> steps
        regions: defaultdict[int, set[int]] = defaultdict(set)                          # plume -> its regions
        for number, step, chain, owner, touches in self._regions:
            plume = self._plume(chain)
            regions[plume].add(number)
            for found, tracks in ((touched, touches), (given, () if owner is None else (owner,))):
                for vehicle in {vehicle_of(track) for track in tracks} & vehicles.keys():
                    found[plume][vehicle].add(step)

        own: dict[int, set[int]] = {vehicle: set() for vehicle in vehicles}             # steps in plumes of its own
        belongs: dict[int, set[int]] = {vehicle: set() for vehicle in vehicles}         # and the regions of these
        for plume in touched.keys() | given.keys():
            on, by = touched[plume], given[plume]
            owner = max(on.keys() | by.keys(), key=lambda v: (len(on.get(v, ())), len(by.get(v, ())), vehicles[v], -v))
            own[owner] |= on.get(owner, set()) | by.get(owner, set())
            belongs[owner] |= regions[plume]
        keep = [vehicle for vehicle, steps in own.items() if len(steps) * self.frames_per_map >= self.min_frames]
        return {vehicle: belongs[vehicle]
                for vehicle in keep or [max(vehicles, key=lambda v: (vehicles[v], -v))]}        # the alarm needs one


class HandOver(NamedTuple):
    """Regions of one frame that go to the vehicle their plume belongs to."""

    #: The rows of the vehicle that had them and of the one that gets them.
    loses: dict[str, Any]
    gets: dict[str, Any]
    regions: list[Any]


def handed_over(rows: Sequence[dict[str, Any]], vehicle_of: Mapping[int, int],
                smoking: Mapping[int, set[int]]) -> list[HandOver]:
    """What the vehicles that keep their smoke get of the others.

    Args:
        rows: The result's rows; a smoke has its regions under ``"_regions"``, each with its ``number``.
        vehicle_of: The listed vehicle of every ``track_index``.
        smoking: The answer of :meth:`Plumes.smoking`.

    If the owner has two boxes on the frame, the one with the most smoke gets the region, else the one the
    detector was surest of.  No row gets a region twice: on a frame without a map (stride 2) several boxes
    can have taken over the same one.
    """
    owner_of = {number: vehicle for vehicle, numbers in smoking.items() for number in numbers}
    there: dict[tuple[int, int | None], dict[str, Any]] = {}
    for row in rows:
        place = (row["frame_number"], vehicle_of[row["track_index"]])
        if place not in there or _claim(row) > _claim(there[place]):
            there[place] = row
    has = {id(row): {region.number for region in row["smoke"]["_regions"]} for row in rows if row["smoke"]}
    out: list[HandOver] = []
    for row in rows:
        if not row["smoke"] or vehicle_of[row["track_index"]] in smoking:
            continue
        going: dict[int, HandOver] = {}
        for region in row["smoke"]["_regions"]:
            gets = there.get((row["frame_number"], owner_of.get(region.number)))
            if gets is not None and region.number not in has.setdefault(id(gets), set()):
                has[id(gets)].add(region.number)
                going.setdefault(id(gets), HandOver(row, gets, [])).regions.append(region)
        out += going.values()
    return out


def _claim(row: Mapping[str, Any]) -> tuple[float, float]:
    return row["smoke"]["intensity"] if row["smoke"] else -1.0, float(row["confidence"])

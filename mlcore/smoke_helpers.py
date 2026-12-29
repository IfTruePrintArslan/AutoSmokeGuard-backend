"""Helper boxes: low-confidence vehicle boxes that exist only inside the smoke step.

Why
---
A close or cropped vehicle, or one the detector has no class for (a tractor), often
gets a box, but below ``conf_threshold``.  Its smoke then has no vehicle to belong
to and the clip stays silent.  Lowering the threshold for the whole app to the
helpers' 0.15 would show twice as many boxes on clean traffic (5.35 against 2.69 per
frame, on 4,199 frames) and six times as many vehicles boxed twice.

Where
-----
* With the smoke map: photos and videos, on every device.
* On the DB-Net path: videos, and only on an Apple GPU (mps), the one device its
  final test covered (:func:`resolve_helper_boxes`).  In such a run the SmokeUNet
  confirms every region, a normal vehicle's too, at
  ``smoke_helper_confirm_min_prob`` instead of ``cver_confirm_min_prob``.

``MLConfig.smoke_helper_boxes`` can say otherwise.  Above a vehicle threshold of
:data:`MAX_VEHICLE_THRESHOLD` the DB-Net path has none; the smoke map keeps them, so a
stricter threshold leaves clean vehicles out of the list but none that smokes.  Test
numbers: backend README, "Helper boxes".

Rule
----
* A helper box has confidence from ``smoke_helper_min_conf`` up to
  ``conf_threshold`` and does not lie on a kept box
  (:meth:`mlcore.detector.VehicleDetector.detect_with_helpers`).
* It can only own a smoke region that no normal vehicle got
  (:meth:`mlcore.smoke_cver.RegionSource.analyze_helpers`).
* Normal vehicles keep their own tracker, which never sees a helper.  A second
  tracker follows normal and helper boxes together; its tracks (*joint tracks*) only
  say which boxes are one vehicle.
* A normal track is linked to the helper boxes of a joint track when at least
  :data:`MIN_SHARED_ROWS` of its rows lie in that joint track and they are half of the
  normal track's rows or half of the joint track's.  A stray box is not enough.
* Linked tracks are one vehicle, unless two of them have a box in the same frame: a
  vehicle is not in two places at once.  Then the link with more shared rows holds and
  the other does not.
* A vehicle is confirmed by the run's persistence rule, applied to all its rows: its
  helper boxes and every row of its normal tracks.  At least one helper box must have
  smoke of its own.  So a vehicle whose box flickers around the threshold can be
  confirmed although its normal boxes alone fall short.  That is intended, and it takes
  real responses: a row without smoke counts against the smoking share.  In a photo, or a
  video with a single sampled frame, its one row with smoke is enough, as for the normal
  boxes.
* A confirmed vehicle is reported in one of two ways:

  - it has normal boxes: all its rows get the id of its first normal track;
  - otherwise it is a new vehicle: an id after the last normal one.

  The helper rows get the type the detector gave most often where it was sure, if that is
  half of the rows; else :data:`HELPER_VEHICLE_TYPE`, because its label is a guess there.
  It is sure of a normal box, and of a helper box from ``sure_conf`` on: at a stricter
  vehicle threshold those the default would have kept.

  Helper boxes linked to a normal vehicle that is reported without them add nothing.
* Every other helper box is dropped, with its files.  What is left is the result of
  the normal boxes alone, at the same confirmation threshold.
* In a video on the smoke map a confirmed vehicle can still turn out to have the smoke of
  another one (:mod:`mlcore.plumes`).  Its helper boxes are dropped then as well.

Severity is the score of the run's smoke source.  On the DB-Net path that is multiplied
by the box confidence, so a helper row can never leave the "low" band at the default
settings.  The smoke map's does not use the confidence; there it can reach any band.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import copy
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .plates.crops import CropBank
from .tracking import PersistenceRule, Track, VehicleTracker, track_is_persistent

__all__ = ["HELPER_VEHICLE_TYPE", "HelperTrack", "HelperVehicles", "resolve_helper_boxes"]

#: Rows a normal track must have in a joint track to be linked to its helper boxes.
MIN_SHARED_ROWS = 2

#: Rows with smoke the persistence rule asks for (``pipeline.MIN_SMOKE_TRACK_HITS``).  Before
#: the verdict, a joint track with that many is as good a candidate as one with more.
LIKELY_HITS = 4

#: The app's default vehicle threshold, and the one of the final test of the DB-Net path.  That
#: path has no helper boxes above it: a stricter one would turn the boxes it leaves out into helper
#: boxes and bring their alarms back.  With the smoke map it can raise one (backend README), and boxes
#: from here on say that a vehicle is in view, and what kind, also when they are not listed.
MAX_VEHICLE_THRESHOLD = 0.35

#: ``vehicle_type`` of a vehicle known only from helper boxes.
HELPER_VEHICLE_TYPE = "vehicle"

#: What the persistence rule needs of a box with smoke: intensity, and strength where the source states one.
Hit = tuple[float, float | None]


def _hit(box: Mapping[str, Any]) -> Hit | None:
    smoke = box.get("smoke")
    return (float(smoke["intensity"]), smoke.get("strength")) if isinstance(smoke, Mapping) else None


def resolve_helper_boxes(setting: str, device: Any) -> bool:
    """Whether the *setting* allows them on the DB-Net path: ``"auto"`` -> on mps only; ``"on"`` -> on any *device*."""
    if setting in {"on", "off"}:
        return setting == "on"
    return str(device).split(":")[0] == "mps"


@dataclass
class HelperTrack:
    """One vehicle confirmed with the help of helper boxes, as it is reported."""

    #: The evidence it was confirmed on.
    track: Track
    #: Its joint tracks.
    joints: frozenset[int]
    #: ``track_index`` in the result.
    index: int
    vehicle_type: str
    #: Its normal tracks (empty: a new vehicle).  Their rows belong under ``index`` too.
    vehicle_tracks: frozenset[int]
    #: Its helper boxes' result rows.
    records: list[dict[str, Any]]

    def as_dict(self) -> dict[str, Any]:
        return {**self.track.as_dict(), "track_id": self.index, "vehicle_type": self.vehicle_type}


#: One track's boxes: step -> (frame, its smoke or ``None``).  A tracker gives a track at most
#: one box per frame.
Seen = dict[int, tuple[int, Hit | None]]


@dataclass(eq=False)
class _Vehicle:
    """The tracks taken to be one vehicle."""

    joints: set[int]
    normal: set[int]
    seen: Seen
    #: Every normal track its joint tracks are linked to, also those that are another vehicle.
    linked: set[int] = field(default_factory=set)

    def evidence(self) -> Track:
        """Its rows counted as the tracker counts those of one track."""
        track = Track(track_id=min(self.joints))
        for step, (frame_index, hit) in sorted(self.seen.items()):
            track.add(step, frame_index, hit)
        return track


class HelperVehicles:
    """Collects one run's helper boxes and decides, after the scan, which are reported."""

    def __init__(self, budget: Any, plate_crops: int = 0, sure_conf: float | None = None) -> None:
        #: The pipeline's artifact counters, a copy of *budget* for every joint track: the many
        #: stray boxes cannot use up the files of a vehicle that is reported in the end.
        self.budgets: defaultdict[int, Any] = defaultdict(lambda: copy(budget))
        #: Confidence from which on a helper box's type is no guess; ``None``: it always is.
        self.sure_conf = sure_conf
        self.row_count = 0
        self._tracker = VehicleTracker()
        self._step = -1
        self._rows: dict[int, list[dict[str, Any]]] = {}          # joint track -> helper rows
        self._helper_seen: dict[int, Seen] = {}                   # joint track -> its helper boxes
        self._vehicle_seen: dict[int, Seen] = {}                  # normal track -> its boxes
        self._vehicle_types: dict[int, Counter[str]] = {}         # normal track -> types
        self._shared: dict[int, Counter[int]] = {}                # joint track -> normal track -> rows
        self._hits: Counter[int] = Counter()                      # joint track -> rows with smoke so far
        #: Plate crops per joint track (``None``: plates are not read).
        self.plates = CropBank(plate_crops) if plate_crops > 0 else None
        self._frames: list[tuple[Any, ...]] = []                  # shortlist, as the pipeline's best_frames
        self._drawables: dict[int, list[dict[str, Any]]] = {}     # frame -> helper boxes to draw

    def records(self) -> Iterable[dict[str, Any]]:
        return [r for rows in self._rows.values() for r in rows]

    def add(self, frame_index: int, timestamp: float, vehicles: Sequence[Mapping[str, Any]],
            track_ids: Sequence[int], rows: Sequence[tuple[Mapping[str, Any], dict[str, Any]]],
            working: np.ndarray, drawable: Callable[..., list[dict[str, Any]]],
            interest: Callable[..., Any], shortlisted: set[int], max_frames: int) -> list[int]:
        """One processed frame: its normal vehicles with their ids, and ``(helper box, result row)`` pairs.

        Returns the joint track of each helper box, the key of :attr:`plates` and :attr:`budgets`.
        """
        helpers = [h for h, _r in rows]
        joint = self._tracker.update(frame_index, [*vehicles, *helpers])
        ids = joint[len(vehicles):]
        self._step += bool(joint)
        for vehicle, track, own in zip(vehicles, joint, map(int, track_ids)):
            self._vehicle_seen.setdefault(own, {})[self._step] = (frame_index, _hit(vehicle))
            self._vehicle_types.setdefault(own, Counter())[str(vehicle.get("vehicle_type"))] += 1
            self._shared.setdefault(track, Counter())[own] += 1
        for (helper, record), track in zip(rows, ids):
            self._helper_seen.setdefault(track, {})[self._step] = (frame_index, _hit(helper))
            self._rows.setdefault(track, []).append(record)
        self._hits.update(track for box, track in zip([*vehicles, *helpers], joint) if _hit(box) is not None)
        self.row_count += len(rows)

        if helpers:
            self._drawables[frame_index] = [
                {**d, "helper": True, "joint": track} for d, track in zip(drawable(helpers), ids)]
        if any(_hit(h) is not None for h in helpers):
            normal = [{**d, "track_index": int(own)} for d, own in zip(drawable(vehicles), track_ids)]
            self._frames.append((interest(helpers), frame_index, timestamp, working.copy(), normal))
            if len(self._frames) > max_frames:
                del self._frames[self._least_useful_frame()]
        wanted = shortlisted | {entry[1] for entry in self._frames}
        for frame in [f for f in self._drawables if f not in wanted]:
            del self._drawables[frame]
        return ids

    def _least_useful_frame(self) -> int:
        """Position in the shortlist of the frame to give up.

        Most boxes that fire are strays, and which track will be reported is not known yet.  So a
        frame is worth as much as the best track firing on it: one with more rows with smoke so far
        (up to :data:`LIKELY_HITS`), then one with fewer frames in the list.  Then the usual interest
        decides, and the earlier frame.
        """
        firing = [{d["joint"] for d in self._drawables[entry[1]] if d["smoke"]} for entry in self._frames]
        kept = Counter(track for tracks in firing for track in tracks)
        return min(range(len(self._frames)), key=lambda i: (
            max((min(self._hits[track], LIKELY_HITS), -kept[track]) for track in firing[i]),
            self._frames[i][0], -self._frames[i][1]))

    # -- after the scan ----------------------------------------------------- #
    def confirm(self, tracks: Sequence[Track], confirmed: Sequence[Track],
                rule: PersistenceRule) -> list[HelperTrack]:
        """The vehicles to report, given the normal *tracks* and the *confirmed* ones among them."""
        reported = {t.track_id for t in confirmed}
        out: list[HelperTrack] = []
        new_index = len(tracks)
        # Vehicles with normal boxes first: a helper box that is only linked to one of them must
        # not be listed beside it.
        for vehicle in sorted(self._vehicles(tracks), key=lambda v: (not v.normal, min(v.joints))):
            records = [r for joint in sorted(vehicle.joints) for r in self._rows[joint]]
            if reported & vehicle.linked or not any(isinstance(r["smoke"], Mapping) for r in records):
                continue
            track = vehicle.evidence()
            if not track_is_persistent(track, *rule):
                continue
            # The detector's type counts when it was sure of it on half of the rows.
            sure = [r["vehicle_type"] for r in records
                    if self.sure_conf is not None and r["confidence"] >= self.sure_conf]
            types = sum((self._vehicle_types[own] for own in sorted(vehicle.normal)), Counter())
            types.update(sure)
            kind = (types.most_common(1)[0][0] if types and 2 * (len(records) - len(sure)) <= track.observations
                    else HELPER_VEHICLE_TYPE)
            if vehicle.normal:
                index = min(vehicle.normal)
                reported |= vehicle.normal
            else:
                index = new_index
                new_index += 1
            for record in records:
                record["track_index"], record["vehicle_type"] = index, kind
            out.append(HelperTrack(track, frozenset(vehicle.joints), index, kind, frozenset(vehicle.normal), records))
        return out

    def _vehicles(self, tracks: Sequence[Track]) -> list[_Vehicle]:
        """The joint tracks with helper boxes, joined with the normal tracks that are the same vehicle."""
        observations = {t.track_id: t.observations for t in tracks}
        by_joint = {joint: _Vehicle({joint}, set(), dict(seen)) for joint, seen in self._helper_seen.items()}
        by_normal: dict[int, _Vehicle] = {}
        links: list[tuple[int, int, int]] = []
        for joint, vehicle in by_joint.items():
            shared = self._shared.get(joint, Counter())
            total = len(vehicle.seen) + sum(shared.values())
            for own, n in shared.items():
                if n >= MIN_SHARED_ROWS and (2 * n >= observations[own] or 2 * n >= total):
                    links.append((-n, joint, own))
                    vehicle.linked.add(own)
                    by_normal[own] = _Vehicle(set(), {own}, dict(self._vehicle_seen[own]))
        for _shared_rows, joint, own in sorted(links):               # the best supported link first
            vehicle, other = by_joint[joint], by_normal[own]
            if other is vehicle or vehicle.seen.keys() & other.seen.keys():
                continue                                             # joined already, or two vehicles
            vehicle.joints |= other.joints
            vehicle.normal |= other.normal
            vehicle.linked |= other.linked
            vehicle.seen.update(other.seen)
            by_joint.update(dict.fromkeys(other.joints, vehicle))
            by_normal.update(dict.fromkeys(other.normal, vehicle))
        return list(dict.fromkeys(by_joint.values()))

    def annotate(self, best_frames: Sequence[tuple[Any, ...]], tracks: Sequence[HelperTrack]) -> list[tuple[Any, ...]]:
        """The frames to choose the annotated ones from, with the reported helper boxes added."""
        kinds = {joint: t.vehicle_type for t in tracks for joint in t.joints}
        frames = {entry[1]: entry for entry in best_frames}
        for entry in self._frames:
            frames.setdefault(entry[1], entry)
        out = []
        for index, (key, frame_index, timestamp, frame, vehicles) in frames.items():
            shown = [dict(v) for v in vehicles]
            shown += [{**d, "vehicle_type": kinds[d["joint"]]} for d in self._drawables.get(index, ())
                      if d["joint"] in kinds]
            out.append((key, frame_index, timestamp, frame, shown))
        return out

    def hand_over_plate_crops(self, bank: CropBank, tracks: Sequence[HelperTrack]) -> None:
        """Put all plate crops of each reported vehicle into the run's *bank*, under its id in the result."""
        for t in tracks:
            for own in sorted(t.vehicle_tracks - {t.index}):
                bank.take(bank, own, t.index)
                bank.drop(own)
            if self.plates is not None:
                for joint in sorted(t.joints):
                    bank.take(self.plates, joint, t.index)

    def report(self, min_conf: float, tracks: Sequence[HelperTrack], failure: str | None) -> dict[str, Any]:
        """``result["smoke_persistence"]["helper_boxes"]``."""
        return {"min_confidence": min_conf, "boxes_considered": self.row_count,
                "confirmed_vehicles": len(tracks),
                "boxes_reported": sum(len(t.records) for t in tracks), "failure": failure}

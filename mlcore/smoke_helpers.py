"""Helper boxes: low-confidence vehicle boxes that exist only inside the smoke step.

Why
---
A close or cropped vehicle, or one the detector has no class for (a tractor), often
gets a box, but below ``conf_threshold``.  Its smoke then has no vehicle to belong
to and the clip stays silent.  Lowering the threshold for the whole app would show
a third more boxes on clean traffic, with more than twice the duplicates.

Where
-----
* With the smoke map: photos and videos, on every device.
* On the DB-Net path: videos, and only on an Apple GPU (mps), the one device its
  final test covered (:func:`resolve_helper_boxes`).  In such a run the SmokeUNet
  confirms every region, a normal vehicle's too, at
  ``smoke_helper_confirm_min_prob`` instead of ``cver_confirm_min_prob``.

``MLConfig.smoke_helper_boxes`` can say otherwise, and above a vehicle threshold of
:data:`MAX_VEHICLE_THRESHOLD` they are off.  Test numbers: backend README, "Helper
boxes".

Rule
----
* A helper box has confidence from ``smoke_helper_min_conf`` up to
  ``conf_threshold`` and does not lie on a kept box
  (:meth:`mlcore.detector.VehicleDetector.detect_with_helpers`).
* It can only own a smoke region that no normal vehicle got
  (:meth:`mlcore.smoke_cver.RegionSource.analyze_helpers`).
* Normal vehicles keep their own tracker, which never sees a helper.  A second
  tracker follows normal and helper boxes together; its tracks only say which boxes
  are one vehicle.
* A normal vehicle is *the same vehicle* as a helper track when at least
  :data:`MIN_SHARED_ROWS` of its rows lie in that track and they are half of the
  vehicle's rows or half of the track's.  A stray box is not enough.
* A helper track is confirmed by the run's persistence rule applied to its evidence:
  its helper rows, plus the rows of an *unconfirmed* normal vehicle that is the same
  vehicle.  Rows of any other vehicle in the track do not count, and at least one
  helper row must have smoke of its own.  So a vehicle whose box flickers around the
  threshold can be confirmed although its normal boxes alone fall short.  That is
  intended, and it takes real responses: a helper row without smoke counts against
  the smoking share like any clean observation.  In a photo, or a video with a single
  sampled frame, its one row with smoke is enough, as for the normal boxes.
* A confirmed helper track is reported in one of two ways:

  - it is an unconfirmed normal vehicle: the helper rows join it, under its id, and
    under its type if normal boxes make up half of the rows;
  - otherwise it is a new vehicle: an id after the last normal one, type
    :data:`HELPER_VEHICLE_TYPE`, because the detector's label is a guess there.

  If it is a normal vehicle that is already confirmed, nothing is added.
* Every other helper box is dropped, with its files.  What is left is the result of
  the normal boxes alone, at the same confirmation threshold.

Severity is the score of the run's smoke source.  On the DB-Net path that is multiplied
by the box confidence, so a helper row can never leave the "low" band at the default
settings.  The smoke map's does not use the confidence; there it can reach any band.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .plates.crops import CropBank, crop_quality
from .tracking import PersistenceRule, Track, VehicleTracker, track_is_persistent

__all__ = ["HELPER_VEHICLE_TYPE", "HelperTrack", "HelperVehicles", "resolve_helper_boxes"]

#: Rows a normal vehicle and a helper track must share to be the same vehicle.
MIN_SHARED_ROWS = 2

#: Helper boxes are off above this vehicle threshold, the app's default and the one the
#: final test used.  A stricter one would turn the boxes it leaves out into helper boxes
#: and bring their alarms back.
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
    """One confirmed helper track, as it is reported."""

    #: The evidence it was confirmed on.
    track: Track
    #: The joint track.
    joint: int
    #: ``track_index`` in the result.
    index: int
    vehicle_type: str
    #: Ids of the normal vehicle this is (empty: a new vehicle).
    vehicle_tracks: frozenset[int]
    #: Its helper boxes' result rows.
    records: list[dict[str, Any]]

    def as_dict(self) -> dict[str, Any]:
        return {**self.track.as_dict(), "track_id": self.index, "vehicle_type": self.vehicle_type}


class HelperVehicles:
    """Collects one run's helper boxes and decides, after the scan, which are reported."""

    def __init__(self, budget: Any, plate_crops: int = 0) -> None:
        #: The pipeline's artifact counters, a separate set for helper files.
        self.budget = budget
        self.row_count = 0
        self._tracker = VehicleTracker()
        self._rows: dict[int, list[dict[str, Any]]] = {}          # joint track -> helper rows
        self._vehicle_rows: dict[int, Counter[int]] = {}          # joint track -> normal track -> rows
        # joint track -> (step, frame, normal track or None for a helper, (intensity, strength) or None)
        self._observations: dict[int, list[tuple[int, int, int | None, Hit | None]]] = {}
        self._step = -1
        self._vehicle_types: dict[int, Counter[str]] = {}         # normal track -> types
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

        Returns the joint track of each helper box, the key of :attr:`plates`.
        """
        helpers = [h for h, _r in rows]
        joint = self._tracker.update(frame_index, [*vehicles, *helpers])
        self._step += bool(joint)
        for box, track, own in zip([*vehicles, *helpers], joint, [*track_ids, *(None for _ in helpers)]):
            self._observations.setdefault(track, []).append((self._step, frame_index, own, _hit(box)))
        for vehicle, track, own in zip(vehicles, joint, track_ids):
            self._vehicle_rows.setdefault(track, Counter())[int(own)] += 1
            self._vehicle_types.setdefault(int(own), Counter())[str(vehicle.get("vehicle_type"))] += 1
        ids = joint[len(vehicles):]
        for (_helper, record), track in zip(rows, ids):
            self._rows.setdefault(track, []).append(record)
        self.row_count += len(rows)

        if helpers:
            self._drawables[frame_index] = [
                {**d, "helper": True, "joint": track} for d, track in zip(drawable(helpers), ids)]
        if any(isinstance(h.get("smoke"), Mapping) for h in helpers):
            key = interest(helpers)
            if len(self._frames) < max_frames or key > self._frames[-1][0]:
                normal = [{**d, "track_index": int(own)} for d, own in zip(drawable(vehicles), track_ids)]
                self._frames.append((key, frame_index, timestamp, working.copy(), normal))
                self._frames.sort(key=lambda item: (item[0], -item[1]), reverse=True)
                del self._frames[max_frames:]
        wanted = shortlisted | {entry[1] for entry in self._frames}
        for frame in [f for f in self._drawables if f not in wanted]:
            del self._drawables[frame]
        return ids

    # -- after the scan ----------------------------------------------------- #
    def confirm(self, tracks: Sequence[Track], confirmed: Sequence[Track],
                rule: PersistenceRule) -> list[HelperTrack]:
        """The helper tracks to report, given the normal *tracks* and the *confirmed* ones among them."""
        observations = {t.track_id: t.observations for t in tracks}
        already = {t.track_id for t in confirmed}
        out: list[HelperTrack] = []
        new_index = len(tracks)
        for joint, records in sorted(self._rows.items()):
            shared = self._vehicle_rows.get(joint, Counter())
            total = len(records) + sum(shared.values())
            same = {own: n for own, n in shared.items()
                    if n >= MIN_SHARED_ROWS and (2 * n >= observations[own] or 2 * n >= total)}
            if already & set(same) or not any(isinstance(r["smoke"], Mapping) for r in records):
                continue
            track = self._evidence(joint, set(same))
            if not track_is_persistent(track, *rule):
                continue
            if same:
                index = min(same, key=lambda own: (-same[own], own))
                # The detector's type counts when it was sure of it on half of the rows.
                sure = 2 * sum(same.values()) >= track.observations
                kind = self._vehicle_types[index].most_common(1)[0][0] if sure else HELPER_VEHICLE_TYPE
            else:
                index, kind = new_index, HELPER_VEHICLE_TYPE
                new_index += 1
            for record in records:
                record["track_index"], record["vehicle_type"] = index, kind
            out.append(HelperTrack(track, joint, index, kind, frozenset(same), records))
        return out

    def _evidence(self, joint: int, same: set[int]) -> Track:
        """The joint track's helper rows and the rows of the normal vehicles in *same*, counted as one track."""
        track = Track(track_id=joint)
        last, run = None, 0
        for step, frame_index, own, hit in self._observations[joint]:
            if own is not None and own not in same:
                continue
            track.observations += 1
            track.first_frame = frame_index if track.first_frame is None else track.first_frame
            track.last_frame = frame_index
            if hit is None:
                run = 0
            else:
                intensity, strength = hit
                run = run + 1 if last == step - 1 else 1
                track.hits += 1
                track.longest_run = max(track.longest_run, run)
                track.peak_intensity = max(track.peak_intensity, intensity)
                if strength is not None:
                    track.strengths.append(strength)
            last = step
        return track

    def annotate(self, best_frames: Sequence[tuple[Any, ...]], tracks: Sequence[HelperTrack]) -> list[tuple[Any, ...]]:
        """The frames to choose the annotated ones from, with the reported helper boxes added."""
        kinds = {t.joint: t.vehicle_type for t in tracks}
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
        """Move the reported helper tracks' plate crops into the run's *bank*, under their result ids."""
        if self.plates is None:
            return
        for t in tracks:
            for patch, whole_area in zip(self.plates.crops(t.joint), self.plates.whole_areas(t.joint)):
                bank.offer(t.index, patch, crop_quality(patch), whole_area)

    def report(self, min_conf: float, tracks: Sequence[HelperTrack], failure: str | None) -> dict[str, Any]:
        """``result["smoke_persistence"]["helper_boxes"]``."""
        return {"min_confidence": min_conf, "boxes_considered": self.row_count,
                "confirmed_vehicles": len({t.index for t in tracks}),
                "boxes_reported": sum(len(t.records) for t in tracks), "failure": failure}

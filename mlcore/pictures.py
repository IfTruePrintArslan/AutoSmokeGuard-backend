"""The pictures of a run on the smoke map: which frames they show, and what is said on them.

Nothing here has a part in the verdict.  :func:`mlcore.annotate.draw_findings` does the drawing.

The first picture is the main one of the result: the frame with the highest severity value
of the media, and between equal ones the frame with more smoke.  After it comes the best
frame of every other smoking vehicle, then the rest by the same order.  Where there is smoke, no
frame without it is shown, even if that means fewer pictures.

Which vehicles smoke is known only after the scan, when the frames are gone.  So
:func:`shortlist` keeps candidates during the scan, as many as :func:`candidates` has room for,
among them the best frame of each vehicle that looks most like passing, and :func:`chosen` takes
the pictures from them afterwards.
Frames without a vehicle come from :mod:`mlcore.smoke_unowned`, which keeps its own.

An *entry* is one candidate, as :mod:`mlcore.pipeline` and :mod:`mlcore.smoke_helpers` keep
them: ``(interest, frame number, timestamp, picture, vehicles)``.  The vehicles are the
frame's detections as ``pipeline._drawable`` makes them, each with its ``track_index``.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Iterable, Mapping, Sequence

from .config import UNIDENTIFIED_VEHICLE_TYPE

__all__ = ["candidates", "chosen", "findings", "show_strongest", "shortlist", "smoke_interest", "vehicle_names"]

Entry = tuple[Any, ...]

#: Memory for the pictures of the candidates, without their masks: what 24 frames of 1920x1088 take.
CANDIDATE_BYTES = 24 * 1920 * 1088 * 3
#: ... and no more candidates than this, however small they are: each frame is compared with all.
MAX_CANDIDATES = 120


def smoke_interest(vehicles: Iterable[Mapping[str, Any]]) -> tuple[float, int, int, int, float]:
    """Sort key of a frame: its highest severity value, its smoke in pixels, then what else there is to see."""
    vehicles = list(vehicles)
    values = [_value(vehicle["smoke"]) for vehicle in vehicles if vehicle.get("smoke")]
    return (max((value for value, _pixels in values), default=-1.0), sum(pixels for _value, pixels in values),
            len(values), len(vehicles), round(sum(float(v.get("confidence") or 0.0) for v in vehicles), 4))


def _value(smoke: Mapping[str, Any]) -> tuple[float, int]:
    """How strong one vehicle's smoke is on a frame: its severity value, then its pixels."""
    pixels = smoke.get("pixels") or (smoke.get("features") or {}).get("mask_pixels")
    return float(smoke.get("intensity") or 0.0), int(pixels or 0)


def _order(entry: Entry) -> tuple[Any, int]:
    return entry[0], -entry[1]              # between equal ones the earlier frame


def _best_entries(entries: Sequence[Entry]) -> dict[Any, int]:
    """``{track: position of the entry with its strongest smoke}``; smoke without a vehicle counts as one track."""
    best: dict[Any, tuple[Any, int]] = {}
    for position, entry in enumerate(entries):
        for vehicle in entry[4]:
            if vehicle.get("smoke"):
                strength = (_value(vehicle["smoke"]), -entry[1])
                track = vehicle.get("track_index")
                if track not in best or strength > best[track][0]:
                    best[track] = (strength, position)
    return {track: position for track, (_strength, position) in best.items()}


def candidates(pictures: int, frame_bytes: int) -> int:
    """How many frames of this size to keep during the scan for a result with *pictures* of them.

    Where many show only smoke that is not reported in the end, one for each picture would leave
    pictures out although the video has frames for them.  So it is as many as there is memory for,
    and one for each if even these take more.
    """
    return max(pictures, min(MAX_CANDIDATES, CANDIDATE_BYTES // max(1, frame_bytes)))


def shortlist(entries: Sequence[Entry], new: Entry, pictures: int, evidence: Callable[[int], Any]) -> list[Entry]:
    """Which of *entries* and *new* stay candidates for *pictures* pictures, the most interesting first.

    The largest frame among them says how many can stay (:func:`candidates`), so several leave at
    once when a video goes on in a larger size.

    A vehicle that is not reported in the end can have the most interesting frames, so interest
    alone would leave nothing of one that is.  Half of the places are therefore safe: each holds
    the best frame of one of the vehicles with the best *evidence* so far (a sort key by track).
    The picture of *new* is copied, and only if it stays: the decoder may use its memory again.
    """
    kept = sorted([*entries, new], key=_order, reverse=True)
    places = candidates(pictures, max(entry[3].nbytes for entry in kept))
    if len(kept) > places:
        best = _best_entries(kept)
        tracks = sorted((track for track in best if track is not None), key=evidence, reverse=True)
        safe = {best[track] for track in tracks[:places // 2]}
        others = [position for position in range(len(kept)) if position not in safe]
        gone = set(others[places - len(safe):])
        kept = [entry for position, entry in enumerate(kept) if position not in gone]
    return [(*entry[:3], entry[3].copy(), *entry[4:]) if entry is new else entry for entry in kept]


def chosen(entries: Iterable[Entry], size: int) -> list[Entry]:
    """At most *size* entries to draw, in the order of the module docstring, once verdict and list are known."""
    entries = list(entries)
    smoky = [entry for entry in entries if any(vehicle.get("smoke") for vehicle in entry[4])]
    ranked = sorted(((smoke_interest(entry[4]), *entry[1:]) for entry in smoky or entries), key=_order, reverse=True)
    if not ranked:
        return []
    order = dict.fromkeys([0, *sorted(_best_entries(ranked).values()), *range(len(ranked))])
    return [ranked[position] for position in list(order)[:size]]


def vehicle_names(identified: Iterable[Mapping[str, Any]], records: Iterable[Mapping[str, Any]]) -> dict[int, str]:
    """``{track_index: name}`` of the smoking vehicles, as the result page counts them: "Truck 1", "Truck 2", "Bus 1".

    The page (``IdentifiedVehicles.jsx``) numbers the listed vehicles with smoke within their
    type, in the order of ``track_index``.
    """
    smoking = {record.get("track_index") for record in records if record.get("smoke")}
    counts: Counter[str] = Counter()
    names = {}
    for entry in sorted(identified, key=lambda entry: entry["track_index"]):
        if entry["track_index"] in smoking:
            kind = str(entry["vehicle_type"])
            counts[kind] += 1
            names[entry["track_index"]] = f"{kind[:1].upper()}{kind[1:]} {counts[kind]}"
    return names


def show_strongest(identified: Iterable[dict[str, Any]], records: Sequence[Mapping[str, Any]]) -> None:
    """Give every listed vehicle with smoke the crop of its strongest frame as its picture."""
    rows: dict[Any, list[int]] = {}
    for row, record in enumerate(records):
        if record.get("smoke") and record.get("crop_path"):
            rows.setdefault(record.get("track_index"), []).append(row)
    for entry in identified:
        own = rows.get(entry["track_index"])
        if own:
            best = max(own, key=lambda row: (float(records[row]["smoke"]["intensity"]),
                                             float(records[row].get("confidence") or 0.0), -row))
            entry["representative"], entry["crop_path"] = best, records[best]["crop_path"]


def findings(vehicles: Iterable[Mapping[str, Any]], names: Mapping[int, str]) -> list[dict[str, Any]]:
    """What :func:`mlcore.annotate.draw_findings` shows of one frame: one entry a vehicle.

    ``track_index`` has to be that of the list by now.  A vehicle with two boxes gets the one
    the detector was surer of, and the smoke of both.
    """
    groups: dict[Any, list[Mapping[str, Any]]] = {}
    for number, vehicle in enumerate(vehicles):
        track = vehicle.get("track_index")
        groups.setdefault(("no track", number) if track is None else track, []).append(vehicle)
    out = []
    for track, boxes in groups.items():
        surest = max(boxes, key=lambda vehicle: float(vehicle.get("confidence") or 0.0))
        kind = str(surest.get("vehicle_type") or "vehicle")
        lone = kind == UNIDENTIFIED_VEHICLE_TYPE
        out.append({
            "bbox": None if lone else surest.get("bbox"),
            "name": None if lone else names.get(track, f"{kind[:1].upper()}{kind[1:]}"),
            "smoke": [vehicle["smoke"] for vehicle in boxes if vehicle.get("smoke")],
        })
    return out

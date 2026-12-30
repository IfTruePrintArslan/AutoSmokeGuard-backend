"""Listing one vehicle once, although the detector boxed it as two.

A detector that suppresses overlapping boxes per class only can put a "car" and
a "truck" box on the same pickup in the same frame.  The tracker uses each box
once per frame, so it follows them as separate tracks, and the vehicle would be
listed once per track.  :class:`mlcore.detector.VehicleDetector` keeps one of two
boxes that overlap by ``VEHICLE_DUPLICATE_IOU``; this module sees to what is left,
such as a vehicle whose two boxes agree less than that on some frame.

:func:`duplicate_tracks` finds those tracks *after* the smoke decision.  It only
decides which tracks are listed together: the alarm, the per-frame smoke, the
severities and the tracker never see its answer.

The rule
--------
Two smoking tracks are the same vehicle when their boxes overlap by at least
:data:`DUPLICATE_IOU` in **every** frame that has both, and there are at least
:data:`DUPLICATE_MIN_SHARED_FRAMES` such frames.

* *90%*: double boxes on one vehicle measured 96-99% on the demo footage.
  Partial boxes of one truck measured 57-67%, but so can two vehicles, one
  partly behind the other, so the cutoff must not be lowered to catch them.
* *Every shared frame*: vehicles passing each other coincide only for a moment;
  a single frame in which they are apart keeps them separate.
* *Two frames*: one frame can be a coincidence.  More than two would miss real
  duplicates, because the second box flickers: tracks of the same pickup share
  only two or three sampled frames.
* A single picture has one frame, so that frame decides.  All 18 same-frame
  pairs over 90% in the demo photos and videos were one vehicle, checked by eye.

Chains merge (A = B and B = C lists A, B and C once, even if A and C never
share a frame), unless two of the tracks were seen apart in any frame.  Two
different plates with status ``read`` are never merged; an ``uncertain`` reading
does not block a merge, and :func:`best_plate` picks the one that is listed.

With the smoke map
------------------
There a vehicle can smoke in several tracks: every one that passes the persistence rule
by itself, helper boxes included.  :func:`joined_tracks` therefore looks for more than
double boxes, and for clean tracks of a smoking vehicle too.  Two tracks of a video, at
least one of them smoking, are one vehicle when

=================  ================================  ===================================
pair               on a frame they share             one after the other, a gap of at
                                                     most 5 sampled frames
=================  ================================  ===================================
both smoke         IoU >= 0.4, or >= 0.2 with 90 %   IoU >= 0.3, or >= 0.25 with 90 %
                   of the smaller box inside         of the smaller box inside
one of them clean  IoU >= 0.5                        IoU >= 0.5
=================  ================================  ===================================

"One after the other" compares the last box of the first track with the first box of the
second.  At the left or right edge of the picture vehicles follow each other into the same
place, so two boxes at the same edge need 0.6.

What keeps two tracks apart: a shared frame on which their boxes have next to nothing in
common (IoU < 0.1, less than 30 % of the smaller box inside); two different plates that
were read; a motorcycle and a car, truck or bus, unless the two boxes are the same one
(IoU >= 0.9, :data:`DUPLICATE_IOU`).  Chains merge, but only if all their tracks that share
a frame belong together by themselves.

In a photo one look decides: IoU >= 0.5, whoever smokes.  A smaller box inside a larger one
says nothing there: it can be the car behind.

Checked by eye on the pairs the rule joins in 226 smoking development clips and 1,147 photos.
Looser ones joined different vehicles: "70 % of the smaller box inside" is reached by a car
behind another, and at one place in the picture the trucks of a queue come and go.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Collection, Iterable, Mapping, Sequence

from .smoke_helpers import HELPER_VEHICLE_TYPE
from .tracking import iou

__all__ = ["DUPLICATE_IOU", "DUPLICATE_MIN_SHARED_FRAMES", "best_plate", "duplicate_tracks", "joined_tracks"]

#: Box overlap (IoU) two tracks need in every frame they share.
DUPLICATE_IOU = 0.90
#: Sampled frames they must share (a single picture: its one frame).
DUPLICATE_MIN_SHARED_FRAMES = 2

# joined_tracks.  ``(IoU, share of the smaller box inside the larger one)``: enough if any
# of the pairs is reached.
#: Two smoking tracks on a frame they share.
TOGETHER = ((0.40, 0.0), (0.20, 0.90))
#: Two smoking tracks, one after the other.
IN_TURN = ((0.30, 0.0), (0.25, 0.90))
#: A smoking and a clean track, either way; two boxes in a photo.
SURE = ((0.50, 0.0),)
#: One after the other at the same edge of the picture.
IN_TURN_AT_EDGE = ((0.60, 0.0),)
#: Below both on a shared frame: two vehicles.
APART = (0.10, 0.30)
#: Sampled frames from the last one of a track to the first one of the next.
MAX_GAP = 5
#: Part of the picture's width within which a box is at its edge.
EDGE = 0.01

#: Most useful plate reading first.
_PLATE_ORDER = ("read", "uncertain", "unreadable", "not_found", "skipped")


def duplicate_tracks(
    records: Iterable[Mapping[str, Any]],
    plates: Mapping[int, Mapping[str, Any]],
    *,
    single_frame: bool,
) -> dict[int, int]:
    """``{merged track: track it is listed under}``; empty when nothing is a duplicate.

    Args:
        records: The result's vehicle rows, after the smoke decision.
        plates: The ``plate`` mapping of each track.
        single_frame: The media yielded one frame only (a photo).

    The survivor is the lowest track index, i.e. the track seen first.
    """
    boxes: dict[int, dict[Any, Mapping[str, Any]]] = {}
    smoking: set[int] = set()
    for record in records:
        track, box = record.get("track_index"), record.get("bounding_box")
        if track is None or not isinstance(box, Mapping):
            continue
        boxes.setdefault(int(track), {})[record.get("frame_number")] = box
        if isinstance(record.get("smoke"), Mapping):
            smoking.add(int(track))

    needed = 1 if single_frame else DUPLICATE_MIN_SHARED_FRAMES
    tracks = sorted(smoking)
    apart: set[tuple[int, int]] = set()
    matches: list[tuple[int, float, int, int]] = []
    for position, a in enumerate(tracks):
        for b in tracks[position + 1:]:
            overlaps = [iou(boxes[a][frame], boxes[b][frame]) for frame in boxes[a].keys() & boxes[b].keys()]
            if not overlaps:
                continue
            if min(overlaps) < DUPLICATE_IOU:
                apart.add((a, b))
            elif len(overlaps) >= needed:
                matches.append((-len(overlaps), -min(overlaps), a, b))

    # Best supported pair first, so a chain that cannot merge completely keeps
    # its strongest link and the answer does not depend on row order.
    group = {track: [track] for track in tracks}
    for _shared, _overlap, a, b in sorted(matches):
        first, second = group[a], group[b]
        if first is second:
            continue
        if any((min(i, j), max(i, j)) in apart for i in first for j in second):
            continue
        if len(_read_texts(first + second, plates)) > 1:
            continue
        joined = sorted(first + second)
        for track in joined:
            group[track] = joined
    return {track: members[0] for track, members in group.items() if track != members[0]}


@dataclass
class _Seen:
    """What the list needs to know of one track."""

    #: Sampled frame -> its boxes there.
    boxes: dict[int, list[Mapping[str, Any]]] = field(default_factory=dict)
    kinds: Counter[str] = field(default_factory=Counter)
    smokes: bool = False

    @property
    def kind(self) -> str:
        return self.kinds.most_common(1)[0][0]


def joined_tracks(
    records: Iterable[Mapping[str, Any]],
    plates: Mapping[int, Mapping[str, Any]],
    *,
    single_frame: bool,
    frame_step: int,
    frame_width: int,
    smoking: Collection[int] | None = None,
    present: Collection[int] | None = None,
) -> dict[int, int]:
    """``{joined track: track it is listed under}`` for media on the smoke map (see the module docstring).

    Args:
        records: The result's vehicle rows, after the smoke decision.
        plates: The ``plate`` mapping of each track.
        single_frame: The media yielded one frame only (a photo).
        frame_step: Frames of the video from one sampled frame to the next.
        frame_width: Width of a frame in pixels.
        smoking: The tracks that count as smoking; ``None``: those with smoke on a row.
        present: The tracks that can be listed; ``None``: all.  One that has left the result can still
            show that two others are one vehicle, but nobody is listed under it.

    As in :func:`duplicate_tracks` the survivor is the track seen first, and every group has
    at least one smoking track.
    """
    tracks: dict[int, _Seen] = {}
    for record in records:
        track, box = record.get("track_index"), record.get("bounding_box")
        if track is None or not isinstance(box, Mapping):
            continue
        seen = tracks.setdefault(int(track), _Seen())
        seen.boxes.setdefault(int(record["frame_number"]) // max(1, int(frame_step)), []).append(box)
        seen.kinds[str(record.get("vehicle_type"))] += 1
        seen.smokes |= isinstance(record.get("smoke"), Mapping) if smoking is None else int(track) in smoking

    order = sorted(tracks)
    links: list[tuple[bool, float, int, int]] = []
    for position, a in enumerate(order):
        for b in order[position + 1:]:
            if tracks[a].smokes or tracks[b].smokes:
                overlap = _one_vehicle(tracks[a], tracks[b], single_frame, float(frame_width))
                if overlap is not None:
                    # Two smoking tracks first: a clean one must not come between them.
                    links.append((not (tracks[a].smokes and tracks[b].smokes), -overlap, a, b))

    linked = {(a, b) for _clean, _overlap, a, b in links}
    group = {track: [track] for track in order}
    for _clean, _overlap, a, b in sorted(links):
        first, second = group[a], group[b]
        if first is second or len(_read_texts(first + second, plates)) > 1:
            continue
        if any(tracks[i].boxes.keys() & tracks[j].boxes.keys() and (min(i, j), max(i, j)) not in linked
               for i in first for j in second):
            continue
        joined = sorted(first + second)
        for track in joined:
            group[track] = joined
    listed = {track: [member for member in group[track] if present is None or member in present] for track in order}
    return {track: members[0] for track, members in listed.items() if track in members[1:]}


def _one_vehicle(a: _Seen, b: _Seen, single_frame: bool, width: float) -> float | None:
    """The overlap (IoU) by which two tracks are one vehicle; ``None``: they are not, or nothing says so."""
    both, same_kind = a.smokes and b.smokes, _same_kind(a.kind, b.kind)
    shared = a.boxes.keys() & b.boxes.keys()
    if shared:
        overlaps = [max(_overlap(x, y) for x in a.boxes[frame] for y in b.boxes[frame]) for frame in shared]
        if any(iou_ < APART[0] and inside < APART[1] for iou_, inside in overlaps):
            return None
        best = max(overlaps)[0]
        enough = TOGETHER if both and not single_frame else SURE
        if best >= DUPLICATE_IOU or same_kind and any(_reaches(overlap, enough) for overlap in overlaps):
            return best
        return None

    first, second = (a, b) if max(a.boxes) < min(b.boxes) else (b, a)
    last_frame, next_frame = max(first.boxes), min(second.boxes)
    if not (same_kind and 0 < next_frame - last_frame <= MAX_GAP):
        return None
    before, after = first.boxes[last_frame][0], second.boxes[next_frame][0]
    overlap = _overlap(before, after)
    enough = IN_TURN if both else SURE
    if _edges(before, width) & _edges(after, width):
        enough = IN_TURN_AT_EDGE
    return overlap[0] if _reaches(overlap, enough) else None


def _reaches(overlap: tuple[float, float], enough: Iterable[tuple[float, float]]) -> bool:
    return any(overlap[0] >= least_iou and overlap[1] >= least_inside for least_iou, least_inside in enough)


def _same_kind(a: str, b: str) -> bool:
    """Whether the types leave it open that two tracks are one vehicle: only a motorcycle is told apart for sure."""
    return a == b or "motorcycle" not in (a, b) or HELPER_VEHICLE_TYPE in (a, b)


def _overlap(a: Mapping[str, Any], b: Mapping[str, Any]) -> tuple[float, float]:
    """``(IoU, share of the smaller box that lies in the other one)``."""
    iou_ = iou(a, b)
    smaller, larger = sorted((float(a["w"]) * float(a["h"]), float(b["w"]) * float(b["h"])))
    # intersection = IoU * union, and union = both areas - intersection
    return iou_, min(1.0, iou_ * (smaller + larger) / (1.0 + iou_) / smaller) if iou_ > 0 else 0.0


def _edges(box: Mapping[str, Any], width: float) -> set[str]:
    """Which side edges of the picture *box* lies at."""
    left, right = float(box["x"]), float(box["x"]) + float(box["w"])
    return {side for side, there in (("left", left <= EDGE * width), ("right", right >= (1.0 - EDGE) * width)) if there}


def best_plate(plates: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The reading to list: best status, then confidence, then frames read; first on ties."""
    return min(plates, key=lambda plate: (
        _PLATE_ORDER.index(plate["status"]),
        -float(plate.get("confidence") or 0.0),
        -int(plate.get("frames_read") or 0),
    ))


def _read_texts(tracks: Iterable[int], plates: Mapping[int, Mapping[str, Any]]) -> set[str]:
    found = (plates.get(track) or {} for track in tracks)
    return {str(plate.get("text")) for plate in found if plate.get("status") == "read"}

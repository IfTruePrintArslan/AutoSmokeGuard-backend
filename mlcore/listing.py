"""Listing one vehicle once, although the detector boxed it as two.

The detector suppresses overlapping boxes per class, so it can put a "car" and
a "truck" box on the same pickup in the same frame.  The tracker uses each box
once per frame, so it follows them as separate tracks, and the vehicle would be
listed once per track.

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
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

from .tracking import iou

__all__ = ["DUPLICATE_IOU", "DUPLICATE_MIN_SHARED_FRAMES", "best_plate", "duplicate_tracks"]

#: Box overlap (IoU) two tracks need in every frame they share.
DUPLICATE_IOU = 0.90
#: Sampled frames they must share (a single picture: its one frame).
DUPLICATE_MIN_SHARED_FRAMES = 2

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

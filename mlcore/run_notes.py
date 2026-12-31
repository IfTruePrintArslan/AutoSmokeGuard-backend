"""What the reader of a result is told when it was not made the normal way.

``result["smoke_detector"]`` says which smoke detector made the result, whether something stood in for
a better part or did not work (``backup``) and, in one plain sentence, what and why (``note``).  A step
that only makes the smoke map better is no such part: without it there is a note, but no ``backup``.  It goes
to the web page as it is, so it names no file and no error; those are in ``result["smoke_source"]``,
``result["vehicle_detector"]`` and the log.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

__all__ = ["DETECTOR_NAMES", "NO_FRAMES", "NO_MOTION", "NO_VEHICLES", "SMALLER_VEHICLE_DETECTOR", "smoke_detector"]

#: The values of ``source``, best first, and what a sentence calls them.
DETECTOR_NAMES = {
    "smoke_map": "the smoke map",
    "dbnet": "DB-Net",
    "exhaust_roi": "the SmokeUNet",
    "classical": "a simple image filter",
}

NO_FRAMES = "No frame of this file could be processed, so nothing was checked for smoke."
NO_VEHICLES = "The vehicle detector did not work, so no vehicle could be found in this file."
FEWER_VEHICLES = ("The vehicle detector did not work on {failed} of the {asked} frames, so vehicles may be missing "
                  "from this result.")
SMALLER_VEHICLE_DETECTOR = "The larger vehicle detector was not available, so the smaller one looked for the vehicles."
#: The motion reader (mlcore.smoke_motion).
NO_MOTION = "The step that looks at movement did not run, so faint smoke may be missed."

#: Share of the frames without an answer of the vehicle detector from which on the reader is told.  One lost
#: frame of many changes nothing, the tracker bridges it.
MISSED_SHARE = 0.1


def _listed(names: Sequence[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def _stand_in(source: str, better: Mapping[str, bool]) -> str:
    """Why *source* ran: *better* are the detectors before it, ``True``: it failed during the analysis."""
    causes = []
    absent = [DETECTOR_NAMES[name] for name, failed in better.items() if not failed]
    broken = [DETECTOR_NAMES[name] for name, failed in better.items() if failed]
    if absent:
        causes.append(f"{_listed(absent)} {'was' if len(absent) == 1 else 'were'} not available")
    if broken:
        causes.append(f"{_listed(broken)} failed during the analysis")
    if better.get("dbnet"):
        outcome = f"{DETECTOR_NAMES[source]} took over"
    elif better.get("smoke_map"):
        outcome = f"the whole file was analysed again with {DETECTOR_NAMES[source]}"
    else:
        outcome = f"{DETECTOR_NAMES[source]} was used instead"
    sentence = f"{' and '.join(causes)}, so {outcome}."
    return sentence[0].upper() + sentence[1:]


def smoke_detector(source: str, better: Mapping[str, bool] | None = None, *, frames: int = 1,
                   vehicle_failures: tuple[int, int] = (0, 0),
                   smaller_vehicle_detector: bool = False,
                   motion_reader_missing: bool = False) -> dict[str, Any]:
    """``result["smoke_detector"]``: ``{"source", "backup", "note"}``.

    *source* is a key of :data:`DETECTOR_NAMES`.  *better* are the detectors that should have run in its
    place, best first, each with whether it failed during the analysis (else it was not available); a
    detector that a setting switched off is not among them.  *vehicle_failures*: on how many frames the
    vehicle detector gave no answer, and how many it was asked about.  *smaller_vehicle_detector*: it stood
    in for the one of the smoke map.  *motion_reader_missing*: the smoke map of a video should have been
    corrected by it, and was not.
    """
    failed, asked = vehicle_failures
    if frames <= 0:
        notes = [NO_FRAMES]
    else:
        notes = [_stand_in(source, better)] if better else []
        if 0 < asked == failed:
            notes.append(NO_VEHICLES)
        else:
            if smaller_vehicle_detector:
                notes.append(SMALLER_VEHICLE_DETECTOR)
            if failed and failed >= MISSED_SHARE * asked:
                notes.append(FEWER_VEHICLES.format(failed=failed, asked=asked))
    backup = bool(notes)
    if motion_reader_missing and frames > 0:
        notes.append(NO_MOTION)
    return {"source": source, "backup": backup, "note": " ".join(notes)}

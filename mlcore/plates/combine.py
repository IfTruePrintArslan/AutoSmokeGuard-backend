"""Combine per-frame plate readings into one best plate. Pure Python."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Sequence

from .formats import fix_confusions, normalise, plausibility, split_year


@dataclass(frozen=True)
class FrameReading:
    raw_text: str
    char_confidences: tuple[float, ...]
    plate_area: int
    layout: str | None = None


@dataclass(frozen=True)
class CombinedPlate:
    text: str
    year: str | None
    confidence: float
    frames_read: int
    best_index: int | None


_UNREAD = CombinedPlate("", None, 0.0, 0, None)


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def combine(readings: Sequence[FrameReading]) -> CombinedPlate:
    # core -> list of (index, year, mean_conf, area)
    groups: dict[str, list[tuple[int, str | None, float, int]]] = {}
    for i, r in enumerate(readings):
        core, year = split_year(normalise(r.raw_text), r.layout)
        core = fix_confusions(core)
        if not 2 <= len(core) <= 10:
            continue
        groups.setdefault(core, []).append((i, year, _mean(r.char_confidences), r.plate_area))
    if not groups:
        return _UNREAD

    def weight(core: str) -> float:
        return 0.5 + 0.5 * plausibility(core)

    def score(core: str) -> tuple[float, int]:
        members = groups[core]
        return (sum(m[2] * weight(core) for m in members), sum(m[3] for m in members))

    winner = max(groups, key=score)
    members = groups[winner]
    years = Counter(m[1] for m in members if m[1] is not None)
    return CombinedPlate(
        text=winner,
        year=years.most_common(1)[0][0] if years else None,
        confidence=_mean([m[2] for m in members]) * weight(winner),
        frames_read=len(members),
        best_index=max(members, key=lambda m: m[2])[0],
    )

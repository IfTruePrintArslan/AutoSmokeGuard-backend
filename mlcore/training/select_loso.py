"""Leave-one-scene-out selection: choose a configuration without ever scoring a scene you chose on.

For every tuning scene *s*, the configuration with the best objective on all the
*other* tuning scenes is picked, and *s*'s items are scored under that pick.  The
resulting per-item alarms are an honest estimate of what the selection
procedure achieves on unseen scenes -- unlike "the best configuration's score",
which is optimistic by construction.  The final-test scenes never enter.

The objective is fixed in advance (:func:`objective`): the scene-macro alarm
rate on in-envelope smoky scenes minus ``lam`` times the alarm rate on clean
items.  Scene-macro, so the 45-clip ``src_ia_smoketypes`` source counts as one
scene, not 45 votes.  It scores *alarms*; whether an alarm's evidence is on the
plume is reviewed afterwards, on the alarms this procedure produces.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any, Mapping, Sequence

import numpy as np


def objective(items: Sequence[Mapping[str, Any]], alarms: Mapping[str, bool], lam: float = 1.0) -> float:
    smoky_by_scene: dict[str, list[bool]] = defaultdict(list)
    clean = []
    for it in items:
        a = bool(alarms[it["id"]])
        if it["label"] == "pos" and it["in_envelope"]:
            smoky_by_scene[it["scene"]].append(a)
        elif it["label"] == "neg":
            clean.append(a)
    recall = float(np.mean([np.mean(v) for v in smoky_by_scene.values()])) if smoky_by_scene else 0.0
    fa = float(np.mean(clean)) if clean else 0.0
    return recall - lam * fa


def loso(items: Sequence[Mapping[str, Any]], results: Mapping[str, Mapping[str, bool]],
         lam: float = 1.0, order: Sequence[str] | None = None) -> dict[str, Any]:
    """``results[config][item_id] -> alarm``; returns per-scene picks and honest per-item alarms.

    ``order`` is the tie-break preference (earlier wins), fixed before scoring;
    by default the sorted config names.
    """
    tune = [i for i in items if i["role"] == "tune"]
    scenes = sorted({i["scene"] for i in tune})
    configs = list(order) if order is not None else sorted(results)
    if sorted(configs) != sorted(results):
        raise ValueError("order must list every config exactly once")
    # Configs with the same alarms on the tuning pool are interchangeable for
    # selection: score each distinct pattern once, represented by its most
    # preferred config (exact -- the objective only sees these alarms).
    rank = {c: k for k, c in enumerate(configs)}
    rep: dict[tuple, str] = {}
    for c in configs:
        rep.setdefault(tuple(bool(results[c][i["id"]]) for i in tune), c)
    reps = sorted(rep.values(), key=rank.__getitem__)
    picks: dict[str, str] = {}
    honest: dict[str, bool] = {}
    for s in scenes:
        rest = [i for i in tune if i["scene"] != s]
        best = max(reps, key=lambda c: (objective(rest, results[c], lam), -rank[c]))
        picks[s] = best
        for i in tune:
            if i["scene"] == s:
                honest[i["id"]] = bool(results[best][i["id"]])
    full_best = max(reps, key=lambda c: (objective(tune, results[c], lam), -rank[c]))
    return {"picks": picks, "pick_counts": dict(Counter(picks.values())), "honest_alarms": honest,
            "full_pool_best": full_best,
            "full_pool_objective": {c: round(objective(tune, results[c], lam), 4) for c in configs}}

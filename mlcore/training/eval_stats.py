"""Statistics shared by the evaluation harnesses.

Each function is a port of the routine that produced a published number, kept
arithmetic-identical (same estimator, same resampling unit, same seeds) so the
ported harness reproduces those numbers exactly:

* :func:`auc`, :func:`winrate`, :func:`cluster_boot`, :func:`perm_p` --
  ``uni-out/round3/code/plc_stats.py`` (the placebo table in HANDOFF section 6).
* :func:`source_bootstrap` -- ``MLOP/holdout_ship.py`` (5/18, 4/20, 3/8 and
  their CIs): resample whole **source videos**, never clips or frames.
* :func:`sign_test`, :func:`mean_boot` -- ``round3/code/pov_analyse.py``
  (PoVSSeg paired comparisons).
"""

from __future__ import annotations

from math import comb
from typing import Callable, Mapping, Sequence

import numpy as np

#: Bootstrap draws and seeds of the published runs.
PLACEBO_BOOT = 10_000
PLACEBO_BOOT_SEED = 20260926
PLACEBO_PERM_SEED = 7
CLIP_BOOT = 5_000
CLIP_BOOT_SEED = 20261129
POV_BOOT = 10_000
POV_BOOT_SEED = 7


def auc(e: Sequence[float], p: Sequence[float]) -> float:
    """Tie-corrected Mann-Whitney ``P(e > p)`` (``plc_stats.auc``)."""
    e = np.asarray(e, float)
    p = np.asarray(p, float)
    n1, n0 = len(e), len(p)
    if n1 == 0 or n0 == 0:
        return float("nan")
    v = np.concatenate([e, p])
    sorter = np.argsort(v, kind="mergesort")
    sv = v[sorter]
    obs = np.r_[True, sv[1:] != sv[:-1]]
    dense = obs.cumsum()
    cnt = np.r_[np.nonzero(obs)[0], len(v)]
    ravg = 0.5 * (cnt[dense - 1] + cnt[dense] + 1)
    ranks = np.empty(len(v))
    ranks[sorter] = ravg
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def winrate(e: np.ndarray, p: np.ndarray) -> float:
    """Paired win rate ``mean(1[e>p] + 0.5*1[e==p])``."""
    return float(np.mean((e > p) + 0.5 * (e == p)))


def cluster_boot(e: np.ndarray, p: np.ndarray, clips: np.ndarray, stat: Callable, rng: np.random.Generator,
                 b: int = PLACEBO_BOOT) -> tuple[float, float]:
    """95% CI of ``stat`` with whole clips resampled (``plc_stats.cluster_boot``)."""
    uq = np.unique(clips)
    idx = {c: np.where(clips == c)[0] for c in uq}
    out = np.empty(b)
    for i in range(b):
        pick = rng.choice(uq, size=len(uq), replace=True)
        sel = np.concatenate([idx[c] for c in pick])
        out[i] = stat(e[sel], p[sel])
    return float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))


def perm_p(e: np.ndarray, p: np.ndarray, clips: np.ndarray, stat: Callable, rng: np.random.Generator,
           level: str = "row", b: int = PLACEBO_BOOT) -> tuple[float, float]:
    """Paired permutation p (one-sided ``> 0.5``, two-sided); ``level="clip"`` flips whole clips."""
    obs = stat(e, p)
    n = len(e)
    uq = np.unique(clips)
    cnt_lo = cnt_ex = 0
    for _ in range(b):
        if level == "row":
            f = rng.random(n) < 0.5
        else:
            fl = {c: (rng.random() < 0.5) for c in uq}
            f = np.array([fl[c] for c in clips])
        ee = np.where(f, p, e)
        pp = np.where(f, e, p)
        s = stat(ee, pp)
        cnt_lo += (s >= obs)
        cnt_ex += (abs(s - 0.5) >= abs(obs - 0.5))
    return (cnt_lo + 1) / (b + 1), (cnt_ex + 1) / (b + 1)


def placebo_cell(e: Sequence[float], p: Sequence[float], clips: Sequence[str], boot: int = PLACEBO_BOOT) -> dict:
    """One placebo table cell, computed exactly as ``plc_stats.main`` did."""
    e = np.asarray(e, float)
    p = np.asarray(p, float)
    cl = np.asarray(clips)
    rng = np.random.default_rng(PLACEBO_BOOT_SEED)
    a = auc(e, p)
    w = winrate(e, p)
    alo, ahi = cluster_boot(e, p, cl, auc, rng, boot)
    rng = np.random.default_rng(PLACEBO_BOOT_SEED)
    wlo, whi = cluster_boot(e, p, cl, winrate, rng, boot)
    rng = np.random.default_rng(PLACEBO_PERM_SEED)
    p_row, _ = perm_p(e, p, cl, winrate, rng, "row", boot)
    rng = np.random.default_rng(PLACEBO_PERM_SEED)
    p_clip, _ = perm_p(e, p, cl, winrate, rng, "clip", boot)
    return {
        "n": int(len(e)), "clips": int(len(set(cl.tolist()))), "auc": round(a, 4),
        "auc_ci95": [round(alo, 4), round(ahi, 4)], "winrate": round(w, 4),
        "w_ci95": [round(wlo, 4), round(whi, 4)], "p_onesided_row": round(p_row, 5),
        "p_onesided_clip": round(p_clip, 5), "tie_frac": round(float(np.mean(e == p)), 4),
    }


def source_bootstrap(
    groups: Mapping[str, np.ndarray],
    sources: np.ndarray,
    alarms: Mapping[str, np.ndarray],
    reference: str | None = None,
    nb: int = CLIP_BOOT,
    seed: int = CLIP_BOOT_SEED,
) -> dict[str, dict[str, dict]]:
    """Alarm rate per group with a source-clustered 95% CI (``holdout_ship.py`` block A).

    Args:
        groups: ``name -> bool mask`` over items, processed in insertion order
            (the order consumes the shared RNG, as the original did).
        sources: Source video of every item.
        alarms: ``model -> bool array`` over items.
        reference: Model whose bootstrap draws the paired deltas subtract.
    """
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, dict]] = {}
    for g, gm in groups.items():
        srcs = np.unique(sources[gm])
        by = [np.flatnonzero(gm & (sources == s)) for s in srcs]
        d = {k: np.zeros(nb) for k in alarms}
        for b in range(nb):
            ii = np.concatenate([by[j] for j in rng.integers(0, len(srcs), len(srcs))])
            for k, a in alarms.items():
                d[k][b] = a[ii].mean()
        out[g] = {}
        for k, a in alarms.items():
            cell = {"n": f"{int(a[gm].sum())}/{int(gm.sum())}", "caught": int(a[gm].sum()), "of": int(gm.sum()),
                    "sources": int(len(srcs)), "point": float(a[gm].mean()) if gm.any() else 0.0,
                    "ci": np.percentile(d[k], [2.5, 97.5]).tolist()}
            if reference is not None and reference in alarms:
                cell["delta_vs_" + reference] = cell["point"] - float(alarms[reference][gm].mean())
                cell["delta_ci"] = np.percentile(d[k] - d[reference], [2.5, 97.5]).tolist()
            out[g][k] = cell
    return out


def sign_test(d: Sequence[float]) -> tuple[float, int, int]:
    """Two-sided exact sign test on paired differences (``pov_analyse.sign_test``)."""
    pos = sum(1 for x in d if x > 1e-12)
    neg = sum(1 for x in d if x < -1e-12)
    n = pos + neg
    if n == 0:
        return 1.0, pos, neg
    k = min(pos, neg)
    return min(1.0, sum(comb(n, i) for i in range(k + 1)) / 2 ** n * 2), pos, neg


def mean_boot(d: Sequence[float], b: int = POV_BOOT, seed: int = POV_BOOT_SEED) -> tuple[float, float]:
    """95% bootstrap CI of a mean (``pov_analyse.boot``)."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(d)
    m = np.array([rng.choice(arr, len(arr), replace=True).mean() for _ in range(b)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))

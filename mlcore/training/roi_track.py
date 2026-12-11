"""The ROI-geometry track: score a grid of stack-region configurations from the cache, select LOSO.

``v1`` is the first grid (above-the-cab region x vehicle classes x a multiplier on
the stack region's four rule thresholds).  Its evidence review showed what the
region fires on besides plumes -- stadium lamps and sky above the cab, and the
road behind small vehicles seen from elevated cameras -- so ``v2`` adds three
guards, each with a "guard off" setting so the selection can also decline them:

* ``light``: measure the stack features without saturated pixels (``core``) or
  without lamp discs (``disc2``) -- see :mod:`mlcore.training.roi_cache`;
* ``max_gap``: the largest blob must start within this many box heights of the
  box top (a stack plume starts at the cab; a lamp floats free of it);
* ``min_box_frac``: the vehicle must be at least this share of the frame height
  for its stack region to count.

Every grid value was fixed before any v2 result was seen.  Selection is
:func:`mlcore.training.select_loso.loso` with the objective fixed in advance;
ties go to the configuration with the fewest active guards, then by name, so a
guard is only used when it strictly helps on the other scenes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import roi_cache as RC

V1_MULTS = (1.0, 1.5, 2.0)
V2_MULTS = (1.0, 1.5)
V2_LIGHT = RC.LIGHT_VARIANTS
V2_MAX_GAP = (None, 0.5, 0.25, 0.1)
V2_MIN_BOX = (0.0, 0.1, 0.15, 0.2, 0.3)
CLASSES = {"tb": ["truck", "bus"], "all": None}
#: Operating-point grid for the shipped exhaust-only decision: mask threshold,
#: a multiplier on each of the four rule thresholds (area, blob ratio, blob
#: floor, density) and the three persistence parameters.
OP_THRS = RC.THRS
OP_MULTS = (0.75, 1.0, 1.25, 1.5)
OP_HITS = (3, 4, 5)
OP_RUN = (2, 3, 4)
OP_FRAC = (0.2, 0.3, 0.4)


def _stack_cfg(geom: str, cls: str, mult: float, **guards: Any) -> dict[str, Any]:
    c = RC.product_config()
    c.update(stack_geom=geom, stack_classes=CLASSES[cls], **guards)
    c["mult"] = {"exhaust": [1.0, 1.0, 1.0, 1.0], "stack": [mult, mult, 1.0, 1.0]}
    return c


def grid_v1() -> dict[str, dict[str, Any]]:
    out = {"a_product": RC.product_config()}
    for g, *_ in RC.STACK_GEOMS:
        for cls in CLASSES:
            for m in V1_MULTS:
                out[f"{g}_{cls}_m{m}"] = _stack_cfg(g, cls, m)
    return out


def grid_v2() -> dict[str, dict[str, Any]]:
    out = {"a_product": RC.product_config()}
    for g, *_ in RC.STACK_GEOMS:
        for cls in CLASSES:
            for m in V2_MULTS:
                for light in V2_LIGHT:
                    for gap in V2_MAX_GAP:
                        for mb in V2_MIN_BOX:
                            name = f"{g}_{cls}_m{m}_L{light}_g{gap}_b{mb}"
                            out[name] = _stack_cfg(g, cls, m, light=light, max_gap=gap, min_box_frac=mb)
    return out


def grid_op() -> dict[str, dict[str, Any]]:
    """Exhaust ROI only; every combination of :data:`OP_THRS`, ``OP_MULTS``^4 and persistence."""
    import itertools  # noqa: PLC0415

    out = {"a_product": RC.product_config()}
    for t in OP_THRS:
        for ma, mb, mf, md in itertools.product(OP_MULTS, repeat=4):
            for h, r, f in itertools.product(OP_HITS, OP_RUN, OP_FRAC):
                c = RC.product_config()
                c.update(thr=t, hits=h, run=r, frac=f)
                c["mult"] = {"exhaust": [ma, mb, mf, md], "stack": [1.0, 1.0, 1.0, 1.0]}
                out[f"op_t{t}_a{ma}_b{mb}_f{mf}_d{md}_h{h}_r{r}_q{f}"] = c
    return out


def op_distance(cfg: Mapping[str, Any]) -> float:
    """How far an operating point is from the shipped one (tie-break: nearer wins)."""
    p = RC.product_config()
    d = abs(cfg["thr"] - p["thr"]) / 0.1 + sum(abs(m - 1.0) / 0.25 for m in cfg["mult"]["exhaust"])
    return d + abs(cfg["hits"] - p["hits"]) + abs(cfg["run"] - p["run"]) + abs(cfg["frac"] - p["frac"]) / 0.1


def n_guards(cfg: Mapping[str, Any]) -> int:
    if not cfg.get("stack_geom"):
        return -1
    return int(cfg.get("light", "none") != "none") + int(cfg.get("max_gap") is not None) + \
        int(bool(cfg.get("min_box_frac")))


def preference(configs: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """Tie-break order: product first, then fewest active guards, then nearest the shipped point, then name."""
    return sorted(configs, key=lambda c: (n_guards(configs[c]), op_distance(configs[c]), c))


def score_grid(cache_dir: Path, item_ids: Sequence[str], configs: Mapping[str, Mapping[str, Any]]
               ) -> dict[str, dict[str, bool]]:
    names = list(configs)
    cl = [configs[n] for n in names]
    out: dict[str, dict[str, bool]] = {n: {} for n in names}
    for iid in item_ids:
        it = RC.load_item(Path(cache_dir) / f"{iid.replace(':', '_')}.npz")
        al = RC.alarms_many(it, cl)
        for n, a in zip(names, al):
            out[n][iid] = bool(a)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import argparse  # noqa: PLC0415

    from . import protocol as PR  # noqa: PLC0415
    from . import select_loso as SL  # noqa: PLC0415

    ap = argparse.ArgumentParser(prog="python -m mlcore.training.roi_track", description=__doc__.split("\n")[0])
    ap.add_argument("--cache", required=True)
    ap.add_argument("--grid", choices=("v1", "v2", "op"), default="v2")
    ap.add_argument("--protocol", default=str(PR.DEFAULT_PROTOCOL_PATH))
    ap.add_argument("--out-results", required=True)
    ap.add_argument("--out-loso", required=True)
    ap.add_argument("--keep-results", choices=("all", "picked"), default="all",
                    help="'picked': store per-item alarms only for the product, the picks and the full-pool best")
    args = ap.parse_args(argv)
    items = PR.load_protocol(Path(args.protocol))["items"]
    configs = {"v1": grid_v1, "v2": grid_v2, "op": grid_op}[args.grid]()
    t0 = time.time()
    res = score_grid(Path(args.cache), [i["id"] for i in items], configs)
    out = SL.loso(items, res, order=preference(configs))
    keep = list(configs) if args.keep_results == "all" else \
        sorted({"a_product", out["full_pool_best"], *out["picks"].values()})
    Path(args.out_results).write_text(json.dumps({"grid": args.grid, "n_configs": len(configs), "kept": args.keep_results,
                                                  "configs": {c: configs[c] for c in keep},
                                                  "results": {c: res[c] for c in keep}}))
    Path(args.out_loso).write_text(json.dumps(out, indent=1))
    print(f"{len(configs)} configs scored in {time.time() - t0:.0f}s; picks {out['pick_counts']}; "
          f"full-pool best {out['full_pool_best']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Clip-level acceptance: does a segmenter catch held-out smoky clips without false alarms?

This is the maintained port of the MLOP operating-point lane that produced the
shipped model's **5/18 smoky caught, 4/20 clean false alarms, 3/8 busy-traffic
false alarms** (``uni-out/finetune/mlop/MLOP/holdout_ship.py``, block A,
``R1_scaled``).  That lane replayed the product's decision offline from a
feature cache, then proved the replay equal to the live pipeline on all 109
items it checked (``parity_live.py`` -> ``live_ship.json``).

The port skips the replay entirely: every clip goes through
:func:`mlcore.pipeline.analyze_media` -- the function the web worker calls --
with an :class:`~mlcore.config.MLConfig` whose fields are the product's
defaults (identical to ``analysis.services.build_ml_config`` on the default
SystemSetting) except the segmenter weights and the device.  So the
four-condition acceptance rule, the resolution-scaled blob floor
(:func:`mlcore.pipeline.smoke_blob_floor`), the ROI measurability floor and the
persistence gate (:mod:`mlcore.tracking`) are the product's own code, not a
restatement, and cannot drift from it.  A clip *alarms* when the product
reports ``total_smoke > 0`` -- after persistence for video, per-ROI for a
single frame -- which is exactly what a user sees.

The clip list, split and source of every clip come from the committed
``finetune_splits.json`` (``eval_clips``); the media live under the corpus
root (``--data-root`` / ``ASG_ML_DATA_ROOT``).  Confidence intervals resample
whole **source videos** with the original lane's seed and draw order, so the
shipped model's intervals reproduce too.

Usage::

    python -m mlcore.training.eval_clips run --name shipped --weights ml_assets/smoke_unet.pt \\
        --out ml_assets/runs/clips_shipped.json --device cpu
    python -m mlcore.training.eval_clips score --results shipped=ml_assets/runs/clips_shipped.json \\
        cand=ml_assets/runs/clips_cand.json --reference shipped --expect-shipped shipped --out ml_assets/runs/clips_table.json
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import tempfile
import time
from dataclasses import fields
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .. import pipeline as P
from ..config import MLConfig
from ..pipeline import analyze_media
from . import eval_stats as ES
from . import finetune_data as FD

logger = logging.getLogger("asg.ml")

SCHEMA = "asg.eval_clips/1"
#: The shipped model's published holdout counts (``holdout_ship.json``,
#: ``A.<group>.R1_scaled.n``) -- the parity target and the bar a candidate must clear.
SHIPPED_REFERENCE: dict[str, tuple[int, int]] = {"smoky": (5, 18), "clean": (4, 20), "traffic": (3, 8)}
#: Group order matters: the groups share one RNG, consumed in this order.
GROUPS = ("smoky", "clean", "traffic", "closeup")


def product_rules() -> dict[str, Any]:
    """The product constants a result was produced under (read live, recorded with it)."""
    names = ("MIN_SMOKE_AREA_RATIO", "MIN_SMOKE_BLOB_RATIO", "MIN_SMOKE_BLOB_PIXELS", "SMOKE_BLOB_FLOOR_PIXELS",
             "REFERENCE_FRAME_AREA", "MIN_SMOKE_DENSITY", "MIN_MEASURABLE_ROI_SIDE", "MIN_SMOKE_TRACK_HITS",
             "MIN_SMOKE_TRACK_RUN", "MIN_SMOKE_TRACK_FRACTION")
    # getattr without a default: a renamed or removed product constant must
    # fail loudly here, not silently drop out of the recorded rules.
    return {n: getattr(P, n) for n in names}


#: ``MLConfig`` fields the harness overrides away from the product default:
#: the segmenter under test, the device, and plate reading (OCR has no bearing on
#: smoke scoring and only costs time; the field exists once plates are merged).
OVERRIDDEN_FIELDS = ("segmenter_weights", "device", "plate_enabled")


def product_config(weights: Path | str, device: str = "cpu", yolo: Path | str | None = None) -> MLConfig:
    """The product's configuration with only the segmenter (and device) swapped."""
    extra = {"plate_enabled": False} if "plate_enabled" in {f.name for f in fields(MLConfig)} else {}
    cfg = MLConfig(segmenter_weights=str(weights), device=device, **extra)
    if yolo:
        cfg.yolo_weights = str(yolo)
        cfg.smoke_map_yolo_weights = ""      # with the smoke map as well
    return cfg.validate()


def clip_items(splits: Mapping[str, Any], split: str = "holdout") -> list[dict[str, Any]]:
    """Evaluation clips in the lane's item order (sorted id)."""
    items = [dict(c) for c in splits["eval_clips"] if split == "all" or c["split"] == split]
    return sorted(items, key=lambda c: c["id"])


def run(
    weights: Path | str,
    items: Sequence[Mapping[str, Any]],
    data_root: Path | str,
    out: Path | str,
    name: str,
    device: str = "cpu",
    yolo: Path | str | None = None,
) -> dict[str, Any]:
    """Analyse every clip with the product pipeline; resumable, written after each clip."""
    weights = Path(weights)
    out = Path(out)
    sha = FD.sha256_file(weights)
    payload: dict[str, Any] = {}
    if out.is_file():
        payload = json.loads(out.read_text())
        if payload.get("weights_sha256") != sha or payload.get("rules") != _plain(product_rules()):
            raise ValueError(f"{out} was produced by different weights or rules; use another --out")
    cfg = product_config(weights, device, yolo)
    payload.update({
        "schema": SCHEMA, "name": name, "weights": str(weights), "weights_sha256": sha,
        "device": device, "config": _plain(cfg.to_dict()), "rules": _plain(product_rules()),
    })
    done = payload.setdefault("items", {})
    root = Path(data_root)
    for k, it in enumerate(items, 1):
        if it["id"] in done:
            continue
        t0 = time.time()
        with tempfile.TemporaryDirectory() as tmp:
            r = analyze_media(str(root / it["path"]), tmp, cfg)
        if r.get("segmenter_mode") != "unet":
            raise RuntimeError(f"segmenter fell back to {r.get('segmenter_mode')!r}: {weights} did not load")
        sp = r.get("smoke_persistence", {})
        done[it["id"]] = {
            "alarm": bool(r["total_smoke"] > 0), "total_smoke": int(r["total_smoke"]),
            "total_vehicles": int(r["total_vehicles"]), "frames_processed": int(r["frames_processed"]),
            "confirmed_vehicles": int(sp.get("confirmed_vehicles", 0)),
            "tracked_vehicles": int(sp.get("tracked_vehicles", 0)),
            "persistence_applied": bool(sp.get("applied", False)),
            "overall_severity": r.get("overall_severity"), "seconds": round(time.time() - t0, 2),
        }
        tmp_out = out.with_suffix(out.suffix + ".tmp")
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp_out.write_text(json.dumps(payload, indent=1))
        tmp_out.replace(out)
        d = done[it["id"]]
        logger.info("[%d/%d] %-52s alarm=%s smoke=%d veh=%d frames=%d (%.1fs)", k, len(items), it["id"],
                    d["alarm"], d["total_smoke"], d["total_vehicles"], d["frames_processed"], d["seconds"])
    return payload


def score(
    results: Mapping[str, Mapping[str, Any]],
    splits: Mapping[str, Any],
    reference: str | None = None,
) -> dict[str, Any]:
    """Holdout table: smoky caught, clean / busy-traffic / close-up false alarms, with CIs."""
    rules = {n: _plain(r.get("rules")) for n, r in results.items()}
    if len({json.dumps(v, sort_keys=True) for v in rules.values()}) > 1:
        raise ValueError(f"results were produced under different product rules: {rules}")
    items = clip_items(splits, "holdout")
    ids = [c["id"] for c in items]
    for n, r in results.items():
        missing = [i for i in ids if i not in r["items"]]
        if missing:
            raise ValueError(f"{n}: {len(missing)} holdout clips not analysed, e.g. {missing[:3]}")
    kind = np.array([c["kind"] for c in items])
    label = np.array([c["label"] for c in items])
    src = np.array([c["source"] for c in items])
    groups = {
        "smoky": label == "pos",
        "clean": np.isin(kind, ["traffic", "closeup"]),
        "traffic": kind == "traffic",
        "closeup": kind == "closeup",
    }
    alarms = {n: np.array([bool(r["items"][i]["alarm"]) for i in ids]) for n, r in results.items()}
    table = ES.source_bootstrap({g: groups[g] for g in GROUPS}, src, alarms, reference)
    hard = kind == "hard"
    gates = {}
    for n, a in alarms.items():
        caught, fa_clean, fa_traffic = int(a[groups["smoky"]].sum()), int(a[groups["clean"]].sum()), \
            int(a[groups["traffic"]].sum())
        gates[n] = {
            "smoky_more_than_shipped": caught > SHIPPED_REFERENCE["smoky"][0],
            "clean_not_more_than_shipped": fa_clean <= SHIPPED_REFERENCE["clean"][0],
            "traffic_not_more_than_shipped": fa_traffic <= SHIPPED_REFERENCE["traffic"][0],
        }
        gates[n]["pass"] = all(gates[n].values())
    return {
        "schema": SCHEMA + "#score", "rules": next(iter(rules.values())),
        "groups": {g: int(groups[g].sum()) for g in GROUPS},
        "table": table,
        "hard_negatives": {n: f"{int(a[hard].sum())}/{int(hard.sum())}" for n, a in alarms.items()},
        "per_clip": {i: {n: bool(alarms[n][j]) for n in alarms} for j, i in enumerate(ids)},
        "gate_a": gates,
        "shipped_reference": {g: f"{a}/{b}" for g, (a, b) in SHIPPED_REFERENCE.items()},
    }


def parity_errors(table: Mapping[str, Any], name: str) -> list[str]:
    """Differences between ``name``'s counts and :data:`SHIPPED_REFERENCE` (empty = exact)."""
    errs = []
    for g, (a, b) in SHIPPED_REFERENCE.items():
        cell = table["table"][g][name]
        if (cell["caught"], cell["of"]) != (a, b):
            errs.append(f"{g}: got {cell['caught']}/{cell['of']}, published {a}/{b}")
    return errs


def _plain(obj: Any) -> Any:
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def _print_table(res: Mapping[str, Any], reference: str | None = None) -> None:
    names = list(next(iter(res["table"].values())))
    print(f"{'group':<9}" + "".join(f"{n:>34}" for n in names))
    for g in GROUPS:
        cells = res["table"][g]
        row = []
        for n in names:
            c = cells[n]
            s = f"{c['n']} ({c['point']:.3f}) [{c['ci'][0]:.3f},{c['ci'][1]:.3f}]"
            if reference is not None and n != reference and "delta_ci" in c:
                s += f" d[{c['delta_ci'][0]:+.2f},{c['delta_ci'][1]:+.2f}]"
            row.append(f"{s:>34}")
        print(f"{g:<9}" + "".join(row))
    print("hard negatives:", res["hard_negatives"])
    print("gate (a):", {n: g["pass"] for n, g in res["gate_a"].items()})


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(prog="python -m mlcore.training.eval_clips", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="analyse the holdout clips with one segmenter")
    r.add_argument("--weights", required=True)
    r.add_argument("--name", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--split", choices=("holdout", "all"), default="holdout")
    r.add_argument("--device", default="cpu")
    r.add_argument("--yolo", default=None, help="detector weights (default: the product's)")
    r.add_argument("--splits", default=str(FD.DEFAULT_SPLITS_PATH))
    r.add_argument("--data-root", default=str(FD.DEFAULT_DATA_ROOT))
    s = sub.add_parser("score", help="holdout table with source-clustered CIs")
    s.add_argument("--results", nargs="+", required=True, help="name=results.json")
    s.add_argument("--reference", default=None, help="name to compute paired deltas against")
    s.add_argument("--expect-shipped", default=None, help="name that must reproduce 5/18, 4/20, 3/8 exactly")
    s.add_argument("--splits", default=str(FD.DEFAULT_SPLITS_PATH))
    s.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    splits = FD.load_splits(Path(args.splits))
    if args.cmd == "run":
        items = clip_items(splits, args.split)
        run(args.weights, items, args.data_root, args.out, args.name, args.device, args.yolo)
        return 0
    results = {}
    for spec in args.results:
        n, _, p = spec.partition("=")
        results[n] = json.loads(Path(p).read_text())
    res = score(results, splits, args.reference)
    _print_table(res, args.reference)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
    if args.expect_shipped:
        errs = parity_errors(res, args.expect_shipped)
        print("PARITY:", "EXACT" if not errs else "MISMATCH " + "; ".join(errs))
        return 3 if errs else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

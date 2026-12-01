"""Placebo control: does the segmenter rank a real plume above the patch next to it?

The maintained port of ``uni-out/round3/code/placebo2.py`` + ``plc_stats.py``,
which produced HANDOFF section 6's result that the shipped model *passes*:
vertical-down AUC **0.8203** (n=81 pairs, 6 clips, clip-clustered one-sided
p **0.0161**; ``round3/placebo_step1.json`` cell ``pd|squash|area``).

For every vehicle the product's detector finds in the first 16 sampled frames
of each positive clip, the exhaust ROI (the product's own
:meth:`~mlcore.detector.VehicleDetector.exhaust_roi` on the enhanced frame) is
paired with the same window moved one ROI height down (``pd``), up (``pu``) or
sideways without overlap (``p2``).  The statistic is ``P(exhaust > control)``
(tie-corrected Mann-Whitney); its CI resamples whole clips and its p-value
flips whole clips.  A model passes when the vertical-down p_clip < 0.05.

Two readouts are scored for every pair:

``squash``  the round-3 harness's (``msinfer.prep_squash``): the ROI resized to
            256x256 with ``INTER_AREA``, area = share of the 256x256
            probability map >= 0.5.  This is the published number's readout
            and the parity target.
``product`` :meth:`~mlcore.segmenter.SmokeSegmenter.segment_many` exactly as the
            pipeline calls it (its own interpolation, map resized back to the
            ROI), area at the product's mask threshold.

Detections do not depend on the segmenter, so they are computed once per frame
and every model is scored on the identical pairs -- a candidate and the shipped
model are always compared on the same ROIs.

Subsets: ``untouched`` is HANDOFF's published population (positives minus the
round-1 self-labelled clips); ``source_clean`` drops every clip whose source
video a fine-tuned candidate may train on (``finetune_data.TRAIN_ALLOWED_SOURCES``)
-- the subset candidates must be judged on.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import torch

from ..config import MLConfig
from ..detector import VehicleDetector
from ..preprocess import enhance, iter_frames
from ..segmenter import IMAGENET_MEAN, IMAGENET_STD, SmokeSegmenter
from . import eval_stats as ES
from . import finetune_data as FD

logger = logging.getLogger("asg.ml")

SCHEMA = "asg.eval_placebo/1"
MAX_FRAMES = 16
MAX_DETS = 6
MIN_CROP_SIDE = 8
SQUASH_INPUT = 256
SQUASH_THR = 0.5
CONTROLS = ("pd", "pu", "p2")
CONTROL_OK = {"pd": "pld_ok", "pu": "plu_ok", "p2": "pl2_ok"}
READOUTS = (("squash", "area"), ("squash", "mean"), ("product", "area"), ("product", "mean"))
#: HANDOFF section 6 / ``placebo_step1.json``: the shipped model's published pass.
PUBLISHED_SHIPPED = {"key": "pd|squash|area", "n": 81, "clips": 6, "auc": 0.8203,
                     "auc_ci95": [0.6883, 0.9645], "p_onesided_clip": 0.0161}
PASS_KEY = "pd|squash|area"
PASS_P = 0.05


def vertical_placebo(roi: Mapping[str, int], shape: Sequence[int], direction: str) -> tuple[dict, dict]:
    """The ROI moved exactly one ROI height up (``"U"``) or down (``"D"``) -- disjoint by construction."""
    fh, fw = int(shape[0]), int(shape[1])
    w, h = int(roi["w"]), int(roi["h"])
    x0, y0 = int(roi["x"]), int(roi["y"])
    y = y0 - h if direction == "U" else y0 + h
    ok = 0 <= y <= max(0, fh - h)
    return ({"x": int(np.clip(x0, 0, max(0, fw - w))), "y": int(np.clip(y, 0, max(0, fh - h))), "w": w, "h": h},
            {"ok": bool(ok)})


def lateral_placebo(bbox: Mapping[str, int], roi: Mapping[str, int], shape: Sequence[int],
                    mult: float = 1.5) -> tuple[dict, dict]:
    """The ROI moved sideways ``max(1.5*vehicle width, ROI width)``, never overlapping it."""
    fh, fw = int(shape[0]), int(shape[1])
    vw = max(1, int(bbox["w"]))
    w, h = int(roi["w"]), int(roi["h"])
    x0, y0 = int(roi["x"]), int(roi["y"])
    want = max(int(round(mult * vw)), w)
    xmax = max(0, fw - w)
    room_r, room_l = max(0, xmax - x0), max(0, x0)
    fits_r, fits_l = room_r >= want, room_l >= want
    side = ("R" if room_r >= room_l else "L") if (fits_r and fits_l) else ("R" if fits_r else ("L" if fits_l else None))
    if side is None:
        return {"x": x0, "y": y0, "w": w, "h": h}, {"ok": False}
    x = int(np.clip(x0 + want if side == "R" else x0 - want, 0, xmax))
    y = int(np.clip(y0, 0, max(0, fh - h)))
    return {"x": x, "y": y, "w": w, "h": h}, {"ok": True}


@torch.no_grad()
def squash_probs(net: torch.nn.Module, device: torch.device, crops: Sequence[np.ndarray]) -> list[np.ndarray]:
    """Round-3 ``prep_squash`` + ``run_batch``: 256x256 probability maps."""
    out: list[np.ndarray] = []
    for i in range(0, len(crops), 16):
        batch = []
        for c in crops[i:i + 16]:
            rgb = cv2.cvtColor(cv2.resize(c, (SQUASH_INPUT, SQUASH_INPUT), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            batch.append(np.ascontiguousarray(((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)))
        xb = torch.from_numpy(np.stack(batch)).to(device)
        out += list(torch.sigmoid(net(xb))[:, 0].float().cpu().numpy())
    return out


def collect(models: Mapping[str, Path | str], clips: Sequence[Mapping[str, Any]], data_root: Path | str,
            device: str = "cpu") -> dict[str, Any]:
    """Score every exhaust/control pair of every positive clip for every model."""
    cfg = MLConfig(device=device).validate()
    det = VehicleDetector(cfg)
    if not det.available:
        raise RuntimeError("VehicleDetector loaded no YOLO model")
    segs: dict[str, SmokeSegmenter] = {}
    for name, path in models.items():
        seg = SmokeSegmenter(MLConfig(segmenter_weights=str(path), device=device).validate())
        if seg.resolved_mode() != "unet":
            raise RuntimeError(f"{name}: {path} did not load as a U-Net")
        segs[name] = seg
    rows: dict[str, list[dict[str, Any]]] = {n: [] for n in models}
    root = Path(data_root)
    for clip in clips:
        t0, n, seen = time.time(), 0, 0
        for fi, _ts, raw in iter_frames(root / clip["path"], sample_rate=cfg.frame_sample_rate,
                                        max_frames=cfg.max_frames, max_seconds=float(cfg.max_video_seconds)):
            if seen >= MAX_FRAMES:
                break
            seen += 1
            work = enhance(raw) if cfg.enhance else raw
            for di, d in enumerate(det.detect(work)[:MAX_DETS]):
                eb = det.exhaust_roi(d["bbox"], work.shape)
                p2, m2 = lateral_placebo(d["bbox"], eb, work.shape)
                pu, mu = vertical_placebo(eb, work.shape, "U")
                pd, md = vertical_placebo(eb, work.shape, "D")
                crops: dict[str, np.ndarray | None] = {}
                for tag, bx in (("e", eb), ("p2", p2), ("pu", pu), ("pd", pd)):
                    c = work[bx["y"]:bx["y"] + bx["h"], bx["x"]:bx["x"] + bx["w"]]
                    crops[tag] = c if (c.size and min(c.shape[:2]) >= MIN_CROP_SIDE) else None
                if crops["e"] is None:
                    continue
                base = {"clip": clip["clip"], "bucket": clip["bucket"], "source": clip["source"],
                        "selflab_touched": bool(clip["selflab_touched"]), "frame_i": int(fi), "det_i": di,
                        "roi_w": int(eb["w"]), "roi_h": int(eb["h"]),
                        "pl2_ok": m2["ok"] and crops["p2"] is not None,
                        "plu_ok": mu["ok"] and crops["pu"] is not None,
                        "pld_ok": md["ok"] and crops["pd"] is not None}
                tags = [t for t, c in crops.items() if c is not None]
                for name, seg in segs.items():
                    row = dict(base)
                    sq = squash_probs(seg._ensure_net(), seg.device, [crops[t] for t in tags])
                    pr = seg.segment_many([crops[t] for t in tags])
                    for t, s, (m, _conf) in zip(tags, sq, pr):
                        row[f"squash_area__{t}"] = float((s >= SQUASH_THR).mean())
                        row[f"squash_mean__{t}"] = float(s.mean())
                        row[f"product_area__{t}"] = float((m >= seg.config.mask_threshold).mean())
                        row[f"product_mean__{t}"] = float(m.mean())
                    rows[name].append(row)
                n += 1
            del work
        logger.info("  %-40s %-15s %4d ROIs  %5.1fs", clip["clip"], clip["bucket"], n, time.time() - t0)
    return {
        "schema": SCHEMA, "device": device,
        "models": {n: {"weights": str(p), "sha256": FD.sha256_file(Path(p))} for n, p in models.items()},
        "geometry": {"max_frames": MAX_FRAMES, "max_dets": MAX_DETS, "min_crop_side": MIN_CROP_SIDE,
                     "frame_sample_rate": cfg.frame_sample_rate, "enhance": cfg.enhance},
        "rows": rows,
    }


def select(rows: Sequence[Mapping[str, Any]], subset: str, allowed_sources: Sequence[str] = ()) -> list[dict]:
    """``untouched`` (HANDOFF's published population), ``source_clean`` or ``all``."""
    if subset == "untouched":
        return [r for r in rows if not r["selflab_touched"]]
    if subset == "source_clean":
        banned = set(allowed_sources)
        return [r for r in rows if r["source"] not in banned]
    if subset == "all":
        return list(rows)
    raise ValueError(f"unknown subset {subset!r}")


def summarise(rows: Sequence[Mapping[str, Any]], boot: int = ES.PLACEBO_BOOT) -> dict[str, Any]:
    """Every control x readout cell, computed as ``plc_stats.main`` did."""
    cells: dict[str, Any] = {}
    for ck in CONTROLS:
        sel = [r for r in rows if r.get(CONTROL_OK[ck])]
        for scheme, readout in READOUTS:
            ek, pk = f"{scheme}_{readout}__e", f"{scheme}_{readout}__{ck}"
            q = [r for r in sel if ek in r and pk in r]
            if len(q) < 8:
                continue
            cells[f"{ck}|{scheme}|{readout}"] = ES.placebo_cell(
                [r[ek] for r in q], [r[pk] for r in q], [r["clip"] for r in q], boot)
    passed = PASS_KEY in cells and cells[PASS_KEY]["auc"] > 0.5 and cells[PASS_KEY]["p_onesided_clip"] < PASS_P
    return {"n_rows": len(rows), "n_clips": len({r["clip"] for r in rows}), "cells": cells, "pass": bool(passed)}


def score(collected: Mapping[str, Any], subset: str, allowed_sources: Sequence[str] = (),
          boot: int = ES.PLACEBO_BOOT) -> dict[str, Any]:
    """Per-model placebo tables on one subset."""
    return {"subset": subset, "pass_rule": f"{PASS_KEY}: AUC > 0.5 and p_clip < {PASS_P}",
            "models": {n: summarise(select(rs, subset, allowed_sources), boot)
                       for n, rs in collected["rows"].items()}}


def parity_errors(table: Mapping[str, Any], name: str) -> list[str]:
    """Differences between ``name``'s ``pd|squash|area`` cell and the published one."""
    cell = table["models"][name]["cells"].get(PUBLISHED_SHIPPED["key"])
    if cell is None:
        return [f"{PUBLISHED_SHIPPED['key']} missing"]
    return [f"{k}: got {cell[k]}, published {PUBLISHED_SHIPPED[k]}"
            for k in ("n", "clips", "auc", "auc_ci95", "p_onesided_clip") if cell[k] != PUBLISHED_SHIPPED[k]]


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(prog="python -m mlcore.training.eval_placebo", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="collect exhaust/control pairs for one or more models")
    r.add_argument("--models", nargs="+", required=True, help="name=weights.pt")
    r.add_argument("--out", required=True)
    r.add_argument("--device", default="cpu")
    r.add_argument("--splits", default=str(FD.DEFAULT_SPLITS_PATH))
    r.add_argument("--data-root", default=str(FD.DEFAULT_DATA_ROOT))
    s = sub.add_parser("score", help="placebo table")
    s.add_argument("--rows", required=True)
    s.add_argument("--subset", choices=("untouched", "source_clean", "all"), default="source_clean")
    s.add_argument("--expect-published", default=None,
                   help="model that must reproduce HANDOFF's cell exactly (requires --subset untouched)")
    s.add_argument("--splits", default=str(FD.DEFAULT_SPLITS_PATH))
    s.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    splits = FD.load_splits(Path(args.splits))
    if args.cmd == "run":
        models = dict(spec.split("=", 1) for spec in args.models)
        res = collect(models, splits["placebo_clips"], args.data_root, args.device)
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res))
        return 0
    if args.expect_published and args.subset != "untouched":
        ap.error("--expect-published compares against HANDOFF's published population: use --subset untouched")
    collected = json.loads(Path(args.rows).read_text())
    table = score(collected, args.subset, sorted(FD.possibly_trained_sources(splits)))
    for n, m in table["models"].items():
        print(f"{n}: subset={args.subset} rows={m['n_rows']} clips={m['n_clips']} pass={m['pass']}")
        for k, c in m["cells"].items():
            print(f"   {k:<22} n={c['n']:<4} clips={c['clips']:<3} AUC {c['auc']:.4f} {c['auc_ci95']} "
                  f"p_clip {c['p_onesided_clip']:.4f}")
    if args.out:
        Path(args.out).write_text(json.dumps(table, indent=1))
    if args.expect_published:
        errs = parity_errors(table, args.expect_published)
        print("PARITY:", "EXACT" if not errs else "MISMATCH " + "; ".join(errs))
        return 3 if errs else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

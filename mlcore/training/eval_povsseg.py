"""PoVSSeg 5-fold scores: block-16 smoke IoU, cross-fitted threshold, paired CIs.

The maintained port of ``uni-out/round3/code/pov_cache.py`` + ``pov_analyse.py``
(the numbers in ``round3/POVSSEG.md``; shipped: macro block-16 IoU **0.0457**
at 960x540 and **0.0445** native, with a held-out threshold).

* Readout ``ms-mean`` (``uni-code/msinfer.predict_ms``): sliding 256x256 tiles
  at 0.25, 0.5 and 1.0 of the short side, 30% overlap, ``INTER_AREA`` into the
  network, probabilities averaged across scales.
* Block-16 any-pixel pooling (``code/kfold/metrics.blockify``) of the mask and
  per-block maximum of the prediction, so every threshold is re-analysis.
* Threshold **cross-fitted** over the 5 scene-grouped folds: fold *k* is scored
  at the threshold that maximises macro IoU on the other folds.
* Paired comparison per image: mean delta, bootstrap CI, exact sign test.

A fine-tuned fold model (``--cv``) scores **only its own test fold**; the
script refuses a checkpoint whose embedded manifest says it trained on any of
those images.  This number is reported, never used to select a model
(HANDOFF section 6: block-16 IoU rewards blob painting).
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
from ..segmenter import IMAGENET_MEAN, IMAGENET_STD, SmokeSegmenter
from . import eval_stats as ES
from . import finetune_data as FD

logger = logging.getLogger("asg.ml")

SCHEMA = "asg.eval_povsseg/1"
FRACS = (0.25, 0.50, 1.0)
OVERLAP = 0.30
INPUT = 256
BATCH = 16
BLOCK = 16
PAPER_WH = (960, 540)
GRID = np.arange(0.05, 0.96, 0.025)
T_LEGACY = 0.425
#: ``round3/POVSSEG.md``: the shipped model's macro block-16 IoU at held-out t.
PUBLISHED_SHIPPED = {"960": 0.0457, "native": 0.0445}


def grid(h: int, w: int, tile_frac: float, overlap: float = OVERLAP) -> tuple[list[tuple[int, int]], int]:
    """Tile origins and side (``code/kfold/tiles.grid``)."""
    t = max(64, int(round(min(h, w) * tile_frac)))
    step = max(16, int(round(t * (1.0 - overlap))))
    ys = list(range(0, max(1, h - t + 1), step)) or [0]
    xs = list(range(0, max(1, w - t + 1), step)) or [0]
    if ys[-1] + t < h:
        ys.append(max(0, h - t))
    if xs[-1] + t < w:
        xs.append(max(0, w - t))
    return [(y, x) for y in ys for x in xs], t


def _to_tensor(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(((rgb - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1))


@torch.no_grad()
def predict_scale(net: torch.nn.Module, device: torch.device, img: np.ndarray, tile_frac: float) -> np.ndarray:
    """One scale of sliding-window prediction (``msinfer._run_tiles``)."""
    h, w = img.shape[:2]
    cells, t = grid(h, w, tile_frac)
    acc = np.zeros((h, w), np.float32)
    cnt = np.zeros((h, w), np.float32)
    buf: list[np.ndarray] = []
    pos: list[tuple[int, int, int, int]] = []
    for cell in list(cells) + [None]:
        if cell is not None:
            y, x = cell
            sub = img[y:y + t, x:x + t]
            if sub.size == 0:
                continue
            buf.append(_to_tensor(cv2.resize(sub, (INPUT, INPUT), interpolation=cv2.INTER_AREA)))
            pos.append((y, x, sub.shape[0], sub.shape[1]))
        if len(buf) >= BATCH or (cell is None and buf):
            pb = torch.sigmoid(net(torch.from_numpy(np.stack(buf)).to(device)))[:, 0].float().cpu().numpy()
            for k, (yy, xx, hh, ww) in enumerate(pos):
                acc[yy:yy + hh, xx:xx + ww] += cv2.resize(pb[k], (ww, hh), interpolation=cv2.INTER_LINEAR)
                cnt[yy:yy + hh, xx:xx + ww] += 1.0
            buf, pos = [], []
    return acc / np.maximum(cnt, 1e-6)


def predict_ms(net: torch.nn.Module, device: torch.device, img: np.ndarray) -> np.ndarray:
    """``ms-mean``: the mean of the three scales."""
    return np.stack([predict_scale(net, device, img, f) for f in FRACS]).mean(axis=0)


def block_max(prob: np.ndarray, k: int = BLOCK) -> np.ndarray:
    h, w = prob.shape
    H, W = (h + k - 1) // k * k, (w + k - 1) // k * k
    pad = np.zeros((H, W), np.float32)
    pad[:h, :w] = prob
    return pad.reshape(H // k, k, W // k, k).max(axis=(1, 3))


def blockify(m: np.ndarray, k: int = BLOCK) -> np.ndarray:
    h, w = m.shape
    H, W = (h + k - 1) // k * k, (w + k - 1) // k * k
    pad = np.zeros((H, W), bool)
    pad[:h, :w] = m.astype(bool)
    return pad.reshape(H // k, k, W // k, k).any(axis=(1, 3))


def image_row(net: torch.nn.Module, device: torch.device, image: Path, mask: Path) -> dict[str, Any]:
    img = cv2.imread(str(image), cv2.IMREAD_COLOR)
    gt = FD.read_mask(mask, "palette01") > 0
    if gt.shape != img.shape[:2]:
        gt = cv2.resize(gt.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    prob = predict_ms(net, device, img).astype(np.float32)
    pr = cv2.resize(prob, PAPER_WH, interpolation=cv2.INTER_LINEAR)
    gr = cv2.resize(gt.astype(np.uint8), PAPER_WH, interpolation=cv2.INTER_NEAREST) > 0
    return {"frac": float(gt.mean()), "pb": block_max(prob).astype(np.float16), "gb": blockify(gt),
            "pb960": block_max(pr).astype(np.float16), "gb960": blockify(gr)}


def _net(weights: Path | str, device: str) -> tuple[torch.nn.Module, torch.device]:
    seg = SmokeSegmenter(MLConfig(segmenter_weights=str(weights), device=device).validate())
    net = seg._ensure_net()
    if net is None:
        raise RuntimeError(f"{weights} did not load as a U-Net")
    return net, seg.device


def collect(jobs: Sequence[tuple[Path, Sequence[str]]], splits: Mapping[str, Any], data_root: Path | str,
            device: str = "cpu") -> list[dict[str, Any]]:
    """``jobs`` = ``[(checkpoint, image ids it may score)]``."""
    by_id = {r["id"]: r for r in splits["povsseg"]["images"]}
    base = Path(data_root) / splits["data_roots"]["povsseg"]
    rows = []
    for ckpt, sids in jobs:
        net, dev = _net(ckpt, device)
        t0 = time.time()
        for sid in sids:
            r = by_id[sid]
            rows.append({"sid": sid, "fold": int(r["fold"]), "checkpoint": str(ckpt),
                         **image_row(net, dev, base / r["image"], base / r["mask"])})
        logger.info("  %s: %d images (%.0fs)", Path(ckpt).name, len(sids), time.time() - t0)
    return rows


def _seen_ids(ckpt: Path) -> tuple[set[str], dict[str, Any]]:
    """PoVSSeg ids a checkpoint trained or selected on, from its embedded manifest."""
    blob = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    real = ((blob.get("dataset_manifest") or {}).get("finetune") or {}).get("real") or {}
    return set(real.get("povsseg_train_ids", [])) | set(real.get("povsseg_innerval_ids", [])), real


def single_job(ckpt: Path | str, splits: Mapping[str, Any]) -> tuple[Path, list[str], int]:
    """``(checkpoint, ids to score, n excluded)`` for ``--single``.

    A model that never trained on PoVSSeg (the shipped one) scores all 150.  A
    fine-tuned one is scored only on images it neither trained nor selected on
    -- its manifest's ``povsseg_train_ids`` and ``povsseg_innerval_ids`` are
    excluded -- so ``--single`` can never report a contaminated number.
    """
    ckpt = Path(ckpt)
    seen, _ = _seen_ids(ckpt)
    every = sorted((r["id"] for r in splits["povsseg"]["images"]), key=int)
    ids = [i for i in every if i not in seen]
    if not ids:
        raise ValueError(f"{ckpt} trained or selected on every PoVSSeg image; nothing left to score")
    return ckpt, ids, len(every) - len(ids)


def cv_jobs(pattern: str, splits: Mapping[str, Any]) -> list[tuple[Path, list[str]]]:
    """One job per fold; refuses a checkpoint that trained or selected on its test images."""
    jobs = []
    for k in range(FD.K_FOLDS):
        ckpt = Path(pattern.format(fold=k))
        test = FD.povsseg_ids(splits, k, "test")
        seen, real = _seen_ids(ckpt)
        if str(real.get("fold")) != str(k) or seen & set(test):
            raise ValueError(f"{ckpt} is not a fold-{k} model, or it saw fold-{k} test images")
        jobs.append((ckpt, test))
    return jobs


def save_rows(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    arrays: dict[str, np.ndarray] = {"meta": np.array(json.dumps(
        [{k: r[k] for k in ("sid", "fold", "frac", "checkpoint")} for r in rows]))}
    for r in rows:
        for k in ("pb", "gb", "pb960", "gb960"):
            arrays[f"{k}__{r['sid']}"] = r[k]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_rows(path: Path) -> list[dict[str, Any]]:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return [{**m, **{k: z[f"{k}__{m['sid']}"] for k in ("pb", "gb", "pb960", "gb960")}} for m in meta]


def iou_img(r: Mapping[str, Any], t: float, proto: str) -> float:
    pk, gk = ("pb", "gb") if proto == "native" else ("pb960", "gb960")
    p = r[pk].astype(np.float32) >= t
    g = r[gk]
    a = np.count_nonzero(p & g)
    u = a + np.count_nonzero(p & ~g) + np.count_nonzero(~p & g)
    return 1.0 if u == 0 else a / u


def macro(rows: Sequence[Mapping[str, Any]], t: float, proto: str) -> float:
    return float(np.mean([iou_img(r, t, proto) for r in rows]))


def crossfit(rows: Sequence[Mapping[str, Any]], proto: str) -> tuple[dict[str, float], dict[int, float]]:
    """Per-image IoU with the threshold chosen on the other folds (``pov_analyse.crossfit``)."""
    per, ts = {}, {}
    for k in sorted({r["fold"] for r in rows}):
        tr = [r for r in rows if r["fold"] != k]
        te = [r for r in rows if r["fold"] == k]
        best = max(GRID, key=lambda t: macro(tr, t, proto))
        ts[k] = float(best)
        for r in te:
            per[r["sid"]] = iou_img(r, best, proto)
    return per, ts


def score(models: Mapping[str, Sequence[Mapping[str, Any]]], reference: str | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {"models": {}, "paired": {}}
    for name, rows in models.items():
        out["models"][name] = {}
        for proto in ("960", "native"):
            per, ts = crossfit(rows, proto)
            out["models"][name][proto] = {
                "n": len(rows), "macro_legacy_t0425": round(macro(rows, T_LEGACY, proto), 4),
                "macro_t05": round(macro(rows, 0.5, proto), 4),
                "macro_heldout_t": round(float(np.mean(list(per.values()))), 4),
                "t_per_fold": ts, "per_image_heldout": {k: round(v, 5) for k, v in per.items()},
            }
    if reference is not None:
        for name in models:
            if name == reference:
                continue
            for proto in ("960", "native"):
                pa = out["models"][name][proto]["per_image_heldout"]
                pb = out["models"][reference][proto]["per_image_heldout"]
                sids = sorted(set(pa) & set(pb), key=int)
                d = [pa[s] - pb[s] for s in sids]
                lo, hi = ES.mean_boot(d)
                p, w, lose = ES.sign_test(d)
                out["paired"][f"{proto}|{name}-{reference}"] = {
                    "n": len(d), "delta": round(float(np.mean(d)), 4), "ci95": [round(lo, 4), round(hi, 4)],
                    "sign_p": round(p, 4), "W": w, "L": lose, "T": len(d) - w - lose}
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    ap = argparse.ArgumentParser(prog="python -m mlcore.training.eval_povsseg", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="cache block maxima for one model")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--single", help="weights scored on all 150 images (a model that never trained on PoVSSeg)")
    g.add_argument("--cv", help="fold checkpoint pattern with {fold}, e.g. ml_assets/smoke_unet.candidate_ft_r1_f{fold}_s7.pt")
    r.add_argument("--out", required=True)
    r.add_argument("--device", default="cpu")
    r.add_argument("--limit", type=int, default=None, help="score only the first N images (smoke test)")
    r.add_argument("--splits", default=str(FD.DEFAULT_SPLITS_PATH))
    r.add_argument("--data-root", default=str(FD.DEFAULT_DATA_ROOT))
    s = sub.add_parser("score", help="macro IoU at held-out t, paired CIs")
    s.add_argument("--rows", nargs="+", required=True, help="name=rows.npz")
    s.add_argument("--reference", default=None)
    s.add_argument("--expect-published", default=None, help="name that must reproduce POVSSEG.md's shipped row")
    s.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    if args.cmd == "run":
        splits = FD.load_splits(Path(args.splits))
        if args.single:
            ckpt, ids, excluded = single_job(args.single, splits)
            print(f"--single {ckpt.name}: scoring {len(ids[: args.limit])} image(s); "
                  f"{excluded} excluded as trained/selected on by this checkpoint")
            jobs = [(ckpt, ids[: args.limit])]
        else:
            jobs = [(c, ids[: args.limit]) for c, ids in cv_jobs(args.cv, splits)]
        save_rows(collect(jobs, splits, args.data_root, args.device), Path(args.out))
        return 0
    models = {}
    for spec in args.rows:
        n, _, p = spec.partition("=")
        models[n] = load_rows(Path(p))
    res = score(models, args.reference)
    for n, m in res["models"].items():
        print(f"{n}: " + "  ".join(f"{p}: held-out-t {m[p]['macro_heldout_t']:.4f} (n={m[p]['n']}, "
                                   f"t/fold {[round(t, 3) for t in m[p]['t_per_fold'].values()]})" for p in m))
    for k, v in res["paired"].items():
        print(f"  {k}: delta {v['delta']:+.4f} CI95 {v['ci95']} sign p={v['sign_p']} W/L/T {v['W']}/{v['L']}/{v['T']}")
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    if args.expect_published:
        m = res["models"][args.expect_published]
        errs = [f"{p}: got {m[p]['macro_heldout_t']}, published {v}" for p, v in PUBLISHED_SHIPPED.items()
                if m[p]["macro_heldout_t"] != v]
        print("PARITY:", "EXACT" if not errs else "MISMATCH " + "; ".join(errs))
        return 3 if errs else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())

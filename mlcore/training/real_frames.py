"""Round 7 (ruling 80): real vehicle-exhaust frames for the confirmer fine-tune (p7).

Synthetic smoke failed realism (round 4), and the matte extraction of real plumes failed its own fail-fast rule
(round 5: the plume signal is the size of the background-fill error).  p7 trains the confirmer on the real frames
themselves.  The pixel label comes from evidence that does not involve the SmokeUNet being trained, and graders
check it before training.

1. **Pool and boxes** (:mod:`mlcore.training.real_plumes`): every frame graded ``exhaust`` (conf >= 2,
   ``real_photo`` not false, no vapour / condensation; any emitter, any cut-out grade), boxed on the 12 x 8
   plume-box grid (``plume_cells``, ``vehicle_cells``, ``exhaust_cell``, ``status``).
2. **Pseudo-label** (:func:`pseudo_label`, rule ``LABEL_RULE``) inside the graders' plume cells:
   * 255 (smoke core): DB-Net Coarse2fine (:mod:`mlcore.dbnet`, an independent model, the product's proposer) has
     P(smoke) >= ``DB_TAU``, AND local evidence agrees -- the pixel (Gaussian-smoothed luminance) differs from the
     ring of cells around the plume in the plume's own polarity by at least ``CONTRAST_MIN`` (L*, 0-255 scale),
     where the polarity is the sign of the DB-Net-weighted mean difference over the plume cells.  Core
     components smaller than one DB-Net block are dropped.  The block grid is mapped to pixels with each block's
     value centred where its evidence is (``DBNET_ANCHOR_BLOCKS``, labels schema /2);
   * ignore (``MASK_IGNORE``): the rest of the plume cells, the 1-cell ring around them, and the vehicle cells
     inside the plume cells that are not core;
   * 0: everything else (vehicle bodies outside the plume cells included: real hard negatives).
3. **Label QA** (:func:`make_label_qa`): one panel per frame (the frame; the frame with green = core, yellow =
   ignore).  Two graders answer ``OK | OVER | NONE | UNDER``; a frame is kept only when both say OK or UNDER
   (:func:`qa_kept`), and only for the mask its sheet showed (the key holds the mask's sha256).
   Ruling 82 / 82b: ``EXCLUDED_PIDS`` and frames a plume-box grader noted as burnout / tyre smoke / steam are
   never labelled.

Calibration of the rule (on the 204 frames of round 5's plume-box answers with an ``ok`` region; the plume cells
against their ring of neighbouring cells, the vehicle cells left out; see ``CALIBRATION``): DB-Net alone separates
the plume cells from the ring at a median per-frame AUC of 0.80; the contrast gate raises the share of core pixels
that fall inside the plume cells (core in plume / core in plume and ring) from 0.81 to 0.94 (median frame).
``DB_TAU`` is the product's block threshold (``MLConfig.cver_block_threshold``); ``CONTRAST_MIN`` is the smallest
step of (0, 2, 4, 6, 8, 12) at which the pooled share reaches 0.875 at that threshold.  The smoothing is not
sensitive (sigma 2, 4 and 8 px give the same within 0.005).

Downloaded frames are untrusted: anything that reads them runs under ``python -I`` and only decodes them as images.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from . import real_plumes as RP
from .composite_dataset import MASK_IGNORE, MASK_SMOKE

logger = logging.getLogger("asg.ml")

LABEL_RULE = "r7-1"
LABEL_SCHEMA = "asg.r7_labels/2"   # /2: DB-Net anchor fix (ruling 82 check)
QA_KEY_SCHEMA = "asg.r7_labelqa_key/2"   # /2: items carry the mask's sha256 (kept_list checks it)
#: DB-Net P(smoke) floor of a core pixel: the product's block threshold (``MLConfig.cver_block_threshold``).
DB_TAU = 0.4
#: Local evidence: smoothed L* (OpenCV 0-255 scale) beyond the ring's median in the plume's polarity.
CONTRAST_MIN = 4.0
#: Smoothing of the luminance, in px at a 960-px long side (scaled with the frame).
CONTRAST_SIGMA_960 = 4.0
#: Ring of grid cells around the plume cells that is ignored (not scored).
RING_CELLS = 1
#: Fewer ring pixels than this share of the frame: the reference is everything outside the plume cells.
MIN_RING_SHARE = 0.01
#: Ruling 82: frames out of the positives whatever their region -- by id, and by a plume-box grader's note.
EXCLUDED_PIDS: dict[str, str] = {
    "p_0614": "tractor-pull tractor, not a road vehicle (ruling 82)",
    **{f"p_{i:04d}": "auto-rickshaw clip rotated 90 deg and washed out by glare: white puffs not told from glare or "
                     "clothing (ruling 82b)" for i in range(420, 446)},
    "p_0397": "smoke source unclear (ruling 82b)", "p_0398": "smoke source unclear (ruling 82b)",
    "p_0400": "detached puffs only (ruling 82b)", "p_0406": "detached puffs only (ruling 82b)",
    **{f"p_{i:04d}": "car burnout clip yt:TowI2O2IjGI, identified by label-QA grader A (ruling 82c)"
       for i in range(147, 150)},
}


def usable(pid: str, doc: Mapping[str, Any]) -> bool:
    """A labelled frame p7 may use: it has a core and is not excluded (``EXCLUDED_PIDS``, or recorded under
    ``excluded`` in labels.json) -- an exclusion made after the labels and their QA sheets drops the frame here."""
    it = doc["items"].get(pid)
    return bool(it and it["core_px"] > 0 and pid not in EXCLUDED_PIDS and pid not in doc.get("excluded", {}))
PLUMEBOX_NOTE_DROP = re.compile(r"burn[- ]?outs?|\b(?:tyre|tire)s?\s+smoke|\bsteam", re.I)
QA_VERDICTS = ("OK", "OVER", "NONE", "UNDER")
QA_KEEP = ("OK", "UNDER")
#: The calibration the constants were pinned on (round 5's plume-box answers, 204 ok regions).
CALIBRATION = {
    "frames": 204,
    "measure": "core pixels in the plume cells / core pixels in the plume cells and their 1-cell ring "
               "(vehicle cells excluded from neither); coverage = core / plume-cell pixels",
    "db_only_tau0.4": {"pooled": 0.807, "median_frame": 0.825, "median_coverage": 0.251, "zero_core": 19},
    "rule_tau0.4_contrast4": {"pooled": 0.878, "median_frame": 0.941, "median_coverage": 0.191, "zero_core": 19},
    # the same, with this module's code (native resolution, small components dropped)
    "rule_r7-1": {"pooled": 0.886, "median_frame": 0.946, "median_coverage": 0.19, "zero_core": 24},
    "auc_plume_vs_ring_median": {"dbnet": 0.801, "contrast": 0.645, "contrast_where_dbnet>=0.4": 0.771,
                                 "achromatic": 0.564, "smooth": 0.569},
    # Ruling 82 check: the same frames and measure (rule_r7-1) plus DB-Net's pixel AUC plume cells vs ring
    # (2000 pixels a side per frame), with the block -> pixel anchor of the numbers above (0) and the fixed one
    # (DBNET_ANCHOR_BLOCKS, from the architecture, not fitted).  The rule's thresholds are unchanged.
    "anchor_fix": {"anchor_0": {"pooled": 0.886, "median_frame": 0.946, "median_coverage": 0.19, "zero_core": 24,
                                "dbnet_pixel_auc": 0.7436},
                   "anchor_fixed": {"pooled": 0.894, "median_frame": 0.953, "median_coverage": 0.195,
                                    "zero_core": 25, "dbnet_pixel_auc": 0.7549}},
}


# --------------------------------------------------------------------------- #
# DB-Net evidence
# --------------------------------------------------------------------------- #

def _key_name(ref: str) -> str:
    return str(ref).replace(":", "__").replace("/", "_")


def dbnet_grids(frames: Sequence[Mapping[str, Any]], out_dir: str | Path, *, device: str | None = None,
                weights: str | Path | None = None) -> dict[str, Any]:
    """DB-Net Coarse2fine P(smoke) per 16 x 16 block (the product's :func:`mlcore.dbnet.predict_grid` on the raw
    frame) for every frame (``{"ref", "path"}``) not yet in *out_dir* (``<ref>.npz``: ``grid``, ``shape``).  The
    weights are the product's (``MLConfig.dbnet_weights``), verified against ``DBNET_SHA256``."""
    import torch  # noqa: PLC0415

    from .. import config as CFG  # noqa: PLC0415
    from .. import dbnet as D  # noqa: PLC0415

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    todo = [f for f in frames if not (out / f"{_key_name(f['ref'])}.npz").is_file()]
    if not todo:
        return {"new": 0, "dir": str(out)}
    dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
    cfg = CFG.MLConfig().validate()
    net, why = D.load_dbnet(weights or cfg.dbnet_weights, CFG.DBNET_SHA256, dev)
    if net is None:
        raise RuntimeError(why)
    for f in todo:
        img = cv2.imread(str(f["path"]), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"{f['ref']} unreadable")
        g = D.predict_grid(net, img, dev)
        np.savez_compressed(out / f"{_key_name(f['ref'])}.npz", grid=g.astype(np.float32),
                            shape=np.array(img.shape[:2]))
    return {"new": len(todo), "dir": str(out)}


def load_grid(grids_dir: str | Path, ref: str, shape: Sequence[int]) -> np.ndarray:
    z = np.load(Path(grids_dir) / f"{_key_name(ref)}.npz")
    if tuple(int(v) for v in z["shape"]) != (int(shape[0]), int(shape[1])):
        raise ValueError(f"{ref}: DB-Net grid made on a {tuple(z['shape'])} frame, not {tuple(shape)}")
    return np.asarray(z["grid"], np.float32)


#: Where DB-Net's evidence for block ``j`` sits, in blocks from the block's centre (both axes).  ResNet-50's
#: stride-2 layers (conv1 7x7/2 pad 3, maxpool 3x3/2 pad 1, the 3x3/2 and 1x1/2 convs of layer2 and layer3) and the
#: nearest-neighbour score fusion all anchor output ``j`` on input pixel ``16 j`` -- the block's top-left pixel, not
#: its centre ``16 j + 7.5`` -- so a plain block -> pixel resize puts every response half a block right of and below
#: its evidence.  Measured (ruling 82 check, gradient of the block logit w.r.t. the input, 120 blocks on 5 frames):
#: centroid -7.6 px vertically, -4.8 px horizontally at the network's scale; architecture: -7.5 px both.
DBNET_ANCHOR_BLOCKS = -(16 / 2 - 0.5) / 16


def block_edges(idx: Any, scale: float, limit: float, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Frame-pixel span ``[lo, hi]`` of DB-Net block(s) *idx* along one axis (*scale* frame px per block, *limit*
    the frame's size on that axis): block ``i`` covers ``[(i + shift) * scale, (i + 1 + shift) * scale]``, clipped to
    ``[0, limit]``.  ``shift=0`` is the geometry the product (``smoke_cver.block_regions``) and the c_ver evaluation
    use today, to the bit; ``shift=DBNET_ANCHOR_BLOCKS`` moves every block's span onto its evidence (p9 prereg)."""
    i = np.asarray(idx)
    lo = np.clip((i + shift) * scale, 0.0, limit)
    hi = np.clip((i + 1 + shift) * scale, 0.0, limit)
    return lo, hi


def frame_prob(grid: np.ndarray, shape: Sequence[int], anchor: float = DBNET_ANCHOR_BLOCKS) -> np.ndarray:
    """The block grid at frame resolution (bilinear), in [0, 1], each block's value centred where its evidence is
    (*anchor* blocks from the block's centre; ``anchor=0`` is the plain resize the product's ``block_regions``
    geometry assumes)."""
    h, w = int(shape[0]), int(shape[1])
    g = np.asarray(grid, np.float32)
    sx, sy = w / float(g.shape[1]), h / float(g.shape[0])
    # frame pixel p (centre p + 0.5) <- grid index (p + 0.5) / s - 0.5 - anchor
    m = np.array([[1.0 / sx, 0.0, 0.5 / sx - 0.5 - anchor], [0.0, 1.0 / sy, 0.5 / sy - 0.5 - anchor]], np.float64)
    out = cv2.warpAffine(g, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_REPLICATE)
    return np.clip(out, 0.0, 1.0)


# --------------------------------------------------------------------------- #
# pseudo-label (rule r7-1)
# --------------------------------------------------------------------------- #

def dilate_cells(cells: Iterable[tuple[int, int]], n: int = 1, cols: int = RP.GRID_COLS,
                 rows: int = RP.GRID_ROWS) -> set[tuple[int, int]]:
    """*cells* and every cell within *n* cells of one (8-neighbourhood), inside the grid."""
    out = set()
    for c, r in cells:
        for dc in range(-n, n + 1):
            for dr in range(-n, n + 1):
                if 0 <= c + dc < cols and 0 <= r + dr < rows:
                    out.add((c + dc, r + dr))
    return out


def block_px(shape: Sequence[int]) -> float:
    """The frame area of one DB-Net block (16 x 16 at the network's 960 x 540 pixel area)."""
    from ..dbnet import BLOCK, REF_H, REF_W  # noqa: PLC0415

    h, w = int(shape[0]), int(shape[1])
    side = BLOCK * math.sqrt(h * w / float(REF_W * REF_H))
    return side * side


def smoke_evidence(img: np.ndarray, grid: np.ndarray, plume: np.ndarray, near: np.ndarray,
                   within: np.ndarray | None = None) -> tuple[np.ndarray, dict[str, Any]]:
    """The rule's core (DB-Net AND local contrast, small components dropped) inside *within* (default: the plume
    cells *plume*), with the reference luminance from the ring ``near & ~plume`` (or everything outside the plume
    cells when the ring is under ``MIN_RING_SHARE`` of the frame) and the polarity from the plume cells.  *within*
    = *near* gives the calibration's view (how much of the core lands on the ring)."""
    h, w = img.shape[:2]
    shape = (h, w)
    within = plume if within is None else within
    ring = near & ~plume
    P = frame_prob(grid, shape)
    ref, ref_name = ring, "ring"
    if ring.sum() < MIN_RING_SHARE * h * w:
        ref, ref_name = ~plume, "outside"
    info: dict[str, Any] = {"reference": ref_name,
                            "db_mean": round(float(P[plume].mean()), 4) if plume.any() else 0.0,
                            "polarity": None, "ring_l": None, "plume_minus_ring": None}
    core = np.zeros(shape, bool)
    if not (plume.any() and ref.any()):
        return core, info
    L = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
    Ls = cv2.GaussianBlur(L, (0, 0), CONTRAST_SIGMA_960 * max(h, w) / 960.0)
    ring_l = float(np.median(L[ref]))
    diff = float(np.average(L[plume] - ring_l, weights=P[plume] + 1e-6))
    pol = 1.0 if diff >= 0 else -1.0
    core = within & (P >= DB_TAU) & (pol * (Ls - ring_l) >= CONTRAST_MIN)
    n, lab, stats, _c = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
    small = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] < block_px(shape)]
    if small:
        core[np.isin(lab, small)] = False
    info.update(polarity="light" if pol > 0 else "dark", ring_l=round(ring_l, 2), plume_minus_ring=round(diff, 2))
    return core, info


def pseudo_label(img: np.ndarray, grid: np.ndarray, region: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """Rule ``LABEL_RULE`` (module docstring) for one frame: ``(mask, info)``; *mask* uint8 of the frame's size with
    ``MASK_SMOKE`` (core), ``MASK_IGNORE`` and 0.  *region*: :func:`real_plumes.region_of` (``plume`` and
    ``vehicle`` cell sets).  *info*: ``coverage`` (core / plume-cell pixels), ``core_px``, ``plume_px``,
    ``ignore_px``, ``polarity``, ``db_mean`` (mean DB-Net P over the plume cells), ``ring_l``, ``reference``."""
    shape = img.shape[:2]
    plume_cells = set(region["plume"])
    plume = RP.cells_mask(plume_cells, shape)
    near = RP.cells_mask(dilate_cells(plume_cells, RING_CELLS), shape)
    vehicle = RP.cells_mask(region.get("vehicle") or (), shape)
    core, info = smoke_evidence(img, grid, plume, near)
    mask = np.zeros(shape, np.uint8)
    mask[near | (vehicle & plume)] = MASK_IGNORE
    mask[core] = MASK_SMOKE
    info.update(rule=LABEL_RULE, plume_px=int(plume.sum()), core_px=int(core.sum()),
                coverage=round(float(core.sum()) / max(1, int(plume.sum())), 4),
                ignore_px=int((mask == MASK_IGNORE).sum()))
    return mask, info


def build_labels(key_path: str | Path, answer_paths: Sequence[str | Path], grids_dir: str | Path,
                 out_dir: str | Path, *, min_conf: int = 2) -> dict[str, Any]:
    """Pseudo-labels for every frame of a plume-box key whose answers give an ``ok`` region
    (:func:`real_plumes.region_of`, any emitter, any background): ``<out_dir>/masks/<pid>.png`` and
    ``<out_dir>/labels.json`` (per frame: the source, the region, the rule's ``info``).  An existing labels.json is
    extended (a second plume-box batch), never overwritten frame by frame."""
    key = json.loads(Path(key_path).read_text())["items"]
    answers = RP.load_plumebox_answers(answer_paths, key)
    out = Path(out_dir)
    (out / "masks").mkdir(parents=True, exist_ok=True)
    lp = out / "labels.json"
    doc = json.loads(lp.read_text()) if lp.is_file() else {
        "schema": LABEL_SCHEMA, "rule": LABEL_RULE,
        "constants": {"db_tau": DB_TAU, "contrast_min": CONTRAST_MIN, "contrast_sigma_960": CONTRAST_SIGMA_960,
                      "ring_cells": RING_CELLS, "min_ring_share": MIN_RING_SHARE, "mask_smoke": MASK_SMOKE,
                      "mask_ignore": MASK_IGNORE},
        "dbnet_anchor_blocks": DBNET_ANCHOR_BLOCKS, "calibration": CALIBRATION, "batches": [], "items": {}}
    if doc.get("rule") != LABEL_RULE:
        raise ValueError(f"{lp} was made by rule {doc.get('rule')}, not {LABEL_RULE}")
    if doc.get("schema") != LABEL_SCHEMA or doc.get("dbnet_anchor_blocks", 0.0) != DBNET_ANCHOR_BLOCKS:
        raise ValueError(f"{lp} was made with another DB-Net block anchor ({doc.get('schema')}): rebuild it from "
                         "scratch, not frame by frame")
    counts: Counter = Counter()
    doc.setdefault("excluded", {})
    for pid in sorted(key):
        it = key[pid]
        notes = " ".join(a.get("note", "") for a in answers.get(pid, []))
        why = EXCLUDED_PIDS.get(pid) or (f"plume-box note: {notes.strip()[:120]} (ruling 82)"
                                         if PLUMEBOX_NOTE_DROP.search(notes) else None)
        if why:
            gone = doc["items"].pop(pid, None)
            if gone is not None:   # labelled before the exclusion: its mask goes too
                (out / gone["mask"]).unlink(missing_ok=True)
            doc["excluded"][pid] = why
            counts["excluded"] += 1
            continue
        if pid in doc["items"]:
            counts["already"] += 1
            continue
        reg = RP.region_of(answers.get(pid, []), min_conf)
        if reg is None:
            counts["no_region"] += 1
            continue
        path = Path(it["path"])
        if it.get("sha256") and RP._sha256(path) != it["sha256"]:
            raise ValueError(f"{it['ref']} differs from its recorded sha256")
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"{it['ref']} unreadable")
        mask, info = pseudo_label(img, load_grid(grids_dir, it["ref"], img.shape[:2]), reg)
        cv2.imwrite(str(out / "masks" / f"{pid}.png"), mask)
        doc["items"][pid] = {
            "ref": it["ref"], "screen": it.get("screen"), "source": it.get("source"), "path": str(path),
            "sha256": it.get("sha256"), "shape": [int(img.shape[0]), int(img.shape[1])], "mask": f"masks/{pid}.png",
            "plume_cells": sorted(list(c) for c in reg["plume"]), "vehicle_cells": sorted(list(c) for c in reg["vehicle"]),
            "exhaust_cell": list(reg["exhaust"]), "emitter": reg.get("emitter"), "behind": reg.get("behind"), **info}
        counts["labelled"] += 1
        counts["zero_core"] += int(info["core_px"] == 0)
    doc["batches"].append({"key": Path(key_path).name, "answers": [Path(p).name for p in answer_paths],
                           **dict(counts)})
    lp.write_text(json.dumps(doc, indent=1))
    cov = [v["coverage"] for v in doc["items"].values()]
    return {"counts": dict(counts), "frames": len(cov),
            "coverage": {q: round(float(np.quantile(cov, q)), 4) for q in (0.1, 0.25, 0.5, 0.75, 0.9)} if cov else {}}


# --------------------------------------------------------------------------- #
# label QA
# --------------------------------------------------------------------------- #

QA_W = 1200
README_QA = """{name}: {n} frames l_{first}-l_{last}, one sheet each (l_NNNN.jpg), ids only.

Each sheet shows one real photo or video frame of vehicle exhaust smoke twice: on top as it is; below with the
training label drawn over it:
  GREEN  = pixels the model will be taught are smoke;
  YELLOW = pixels the model is not scored on (left out of training: unsure, plume edges, the vehicle);
  no colour = pixels the model will be taught are NOT smoke.
Look at the top frame to see the smoke, then judge the GREEN area only:
  "OK"     green lies on smoke (small slips at its edges are fine) and covers a fair part of the plume;
  "UNDER"  green lies on smoke but covers only a small part of a clearly visible plume (the rest is yellow);
  "OVER"   a noticeable part of the green is NOT smoke (vehicle body, road, shadow, wall, sky with no smoke, sign,
           text), or smoke is in a no-colour area;
  "NONE"   there is no smoke under the green at all (or no smoke in the frame).
Answer file(s): _grader/{answer_dir}/{stem}_<grader>.json, every id once, e.g.
  {{"grader": "A", "items": {{"l_{first}": {{"verdict": "OK", "note": ""}}, ...}}}}
note: optional, short (e.g. "second plume on the left is unmarked", "green on the bumper").
Two graders answer every id independently; do not compare answers.
"""


def _tint(img: np.ndarray, m: np.ndarray, colour: Sequence[int], alpha: float) -> None:
    if m.any():
        img[m] = (img[m].astype(np.float32) * (1 - alpha) + np.asarray(colour, np.float32) * alpha).astype(np.uint8)


def qa_panel(img: np.ndarray, mask: np.ndarray, lid: str) -> np.ndarray:
    """One QA sheet: the frame on top, the frame with the label below (green core, yellow ignore, outlines)."""
    h, w = img.shape[:2]
    s = QA_W / float(w)
    dw, dh = QA_W, max(1, int(round(h * s)))
    view = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    m = cv2.resize(mask, (dw, dh), interpolation=cv2.INTER_NEAREST)
    over = view.copy()
    core, ign = m == MASK_SMOKE, m == MASK_IGNORE
    _tint(over, ign, (0, 220, 255), 0.30)
    _tint(over, core, (0, 230, 0), 0.45)
    for sel, col in ((ign, (0, 200, 255)), (core, (0, 255, 0))):
        cs, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(over, cs, -1, col, 2)
    bar, gap = 30, 12
    sheet = np.full((bar + dh + gap + dh + 8, dw + 16, 3), 24, np.uint8)
    RP._label(sheet, f"{lid}   top: frame   below: GREEN = smoke label, YELLOW = not scored", (8, bar - 9), 0.65)
    sheet[bar:bar + dh, 8:8 + dw] = view
    sheet[bar + dh + gap:bar + 2 * dh + gap, 8:8 + dw] = over
    return sheet


def make_label_qa(labels_dir: str | Path, sheets_dir: str | Path, key_path: str | Path, *,
                  pids: Sequence[str] | None = None, first: int = 0, name: str = "label QA r7",
                  answer_dir: str = "r7", stem: str = "labelqa") -> dict[str, Any]:
    """QA sheets ``l_<first + n>.jpg`` for the labelled frames *pids* (default: every frame of labels.json with a
    core, in plume-box id order) and their key (``l_NNNN`` -> plume-box id, frame, mask).  Frames with no core
    are not shown (they hold no smoke label; reported as ``zero_core``).  A frame already in the key is refused."""
    labels_dir, sheets_dir, key_path = Path(labels_dir), Path(sheets_dir), Path(key_path)
    doc = json.loads((labels_dir / "labels.json").read_text())
    key = json.loads(key_path.read_text()) if key_path.is_file() else {
        "schema": QA_KEY_SCHEMA, "what": f"{name}: id -> labelled frame.  Builder key; never shown to the "
                                         "grader.", "rule": doc["rule"], "label_schema": doc.get("schema"),
        "dbnet_anchor_blocks": doc.get("dbnet_anchor_blocks", 0.0), "batches": [], "items": {}}
    if (key.get("label_schema"), key.get("dbnet_anchor_blocks", 0.0)) != (doc.get("schema"),
                                                                           doc.get("dbnet_anchor_blocks", 0.0)):
        raise ValueError(f"{key_path.name} holds sheets of labels made otherwise ({key.get('label_schema')}): "
                         "start a new key")
    shown = {v["pid"] for v in key["items"].values()}
    pids = sorted(doc["items"]) if pids is None else list(pids)
    if shown & set(pids):
        raise ValueError(f"already in {key_path.name}: {sorted(shown & set(pids))[:5]}")
    taken = {int(k[2:]) for k in key["items"]}
    if taken and first <= max(taken):
        raise ValueError(f"ids from l_{first:04d} overlap {key_path.name} (last l_{max(taken):04d})")
    sheets_dir.mkdir(parents=True, exist_ok=True)
    zero, n = [], 0
    for pid in pids:
        it = doc["items"][pid]
        if it["core_px"] == 0:
            zero.append(pid)
            continue
        img = cv2.imread(it["path"], cv2.IMREAD_COLOR)
        mask = cv2.imread(str(labels_dir / it["mask"]), cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None or mask.shape != img.shape[:2]:
            raise OSError(f"{pid}: frame or mask unreadable or of another size")
        lid = f"l_{first + n:04d}"
        cv2.imwrite(str(sheets_dir / f"{lid}.jpg"), qa_panel(img, mask, lid), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        key["items"][lid] = {"pid": pid, "ref": it["ref"], "source": it.get("source"), "screen": it.get("screen"),
                             "mask": it["mask"], "mask_sha256": RP._sha256(labels_dir / it["mask"]),
                             "coverage": it["coverage"], "sheet": f"{lid}.jpg"}
        n += 1
    if n:
        last = f"{first + n - 1:04d}"
        batch = {"first": f"l_{first:04d}", "last": f"l_{last}", "n": n, "zero_core_not_shown": len(zero)}
        key["batches"].append(batch)
        (sheets_dir / f"README_l_{first:04d}.txt").write_text(README_QA.format(
            name=name, n=n, first=f"{first:04d}", last=last, answer_dir=answer_dir, stem=stem))
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, indent=1))
    return {"sheets": n, "first": f"l_{first:04d}", "last": f"l_{first + n - 1:04d}" if n else None,
            "zero_core": zero, "dir": str(sheets_dir)}


def _grader_of(path: Path, doc: Mapping[str, Any]) -> str:
    return str(doc.get("grader") or Path(path).stem.rsplit("_", 1)[-1])


def load_qa(paths: Sequence[str | Path], ids: Iterable[str]) -> dict[str, list[str]]:
    """``{l id: [verdict per grader]}`` over every answer file (a QA batch may come in several files per grader); an
    unknown id or verdict, or one grader answering an id twice, raises."""
    known = set(ids)
    out: dict[str, dict[str, str]] = {}
    for p in paths:
        d = json.loads(Path(p).read_text())
        grader = _grader_of(Path(p), d)
        for lid, a in d.get("items", {}).items():
            if lid not in known:
                raise ValueError(f"{Path(p).name}: id {lid} is not in the key")
            v = str(a.get("verdict", "")).strip().upper()
            if v not in QA_VERDICTS:
                raise ValueError(f"{Path(p).name}: {lid} verdict {a.get('verdict')!r} not in {QA_VERDICTS}")
            if grader in out.setdefault(lid, {}):
                raise ValueError(f"{Path(p).name}: grader {grader} answers {lid} twice")
            out[lid][grader] = v
    return {lid: list(g.values()) for lid, g in out.items()}


def qa_kept(verdicts: Mapping[str, Sequence[str]], graders: int = 2) -> set[str]:
    """The prereg's keep rule: every one of (at least) *graders* answers is OK or UNDER."""
    return {lid for lid, vs in verdicts.items() if len(vs) >= graders and all(v in QA_KEEP for v in vs)}


#: The prereg: fewer than this share of the labelled frames kept -> stop and go to the owner.
MIN_KEPT_SHARE = 0.5
KEPT_SCHEMA = "asg.p7_kept/1"


class KeptListError(RuntimeError):
    """The label QA is incomplete, or keeps too few frames to train on (the prereg's stop)."""


def kept_list(labels_dir: str | Path, qa_key_path: str | Path, answer_paths: Sequence[str | Path],
              out_path: str | Path, *, toy_all: bool = False) -> dict[str, Any]:
    """The positives p7 may train on (prereg, ruling 81): every labelled frame with a core must be on a QA sheet and
    answered by two graders, and is kept when both say OK or UNDER; fewer than ``MIN_KEPT_SHARE`` kept is the
    prereg's stop.  Raises :class:`KeptListError` (nothing written) otherwise.  *toy_all* (a toy run's plumbing
    only): every labelled frame, no answers needed, marked ``"toy": true`` -- training refuses it without a limit."""
    doc = json.loads((Path(labels_dir) / "labels.json").read_text())
    labelled = sorted(pid for pid in doc["items"] if usable(pid, doc))
    res: dict[str, Any] = {"schema": KEPT_SCHEMA, "rule": "both graders OK or UNDER (prereg p7)",
                           "label_rule": doc["rule"], "n_labelled": len(labelled), "toy": bool(toy_all),
                           "excluded_dropped": sorted(pid for pid, it in doc["items"].items()
                                                      if it["core_px"] > 0 and not usable(pid, doc))}
    if toy_all:
        kept = labelled
    else:
        key = json.loads(Path(qa_key_path).read_text())["items"]
        lid_of = {v["pid"]: lid for lid, v in key.items()}
        unsheeted = [pid for pid in labelled if pid not in lid_of]
        if unsheeted:
            raise KeptListError(f"{len(unsheeted)} labelled frames have no QA sheet yet (e.g. {unsheeted[:3]})")
        stale = [lid_of[pid] for pid in labelled
                 if key[lid_of[pid]].get("mask_sha256") != RP._sha256(Path(labels_dir) / doc["items"][pid]["mask"])]
        if stale:
            raise KeptListError(f"{len(stale)} labels changed since their QA sheet was made (e.g. {stale[:3]}): the "
                                "answers judged another mask -- new sheets and answers are needed")
        verdicts = load_qa(answer_paths, key)
        lacking = [lid_of[pid] for pid in labelled if len(verdicts.get(lid_of[pid], [])) < 2]
        if lacking:
            raise KeptListError(f"{len(lacking)} labelled frames lack two graders' QA answers (e.g. {lacking[:3]})")
        ok = qa_kept({lid_of[pid]: verdicts[lid_of[pid]] for pid in labelled})
        kept = [pid for pid in labelled if lid_of[pid] in ok]
        res.update(answers=[{"file": Path(a).name, "sha256": RP._sha256(Path(a))} for a in answer_paths],
                   verdicts=dict(Counter(v for pid in labelled for v in verdicts[lid_of[pid]])))
        share = len(kept) / max(1, len(labelled))
        if share < MIN_KEPT_SHARE:
            raise KeptListError(f"only {len(kept)} of {len(labelled)} labelled frames kept ({share:.0%} < "
                                f"{MIN_KEPT_SHARE:.0%}): the prereg's stop -- go to the owner")
    res.update(n_kept=len(kept), share=round(len(kept) / max(1, len(labelled)), 4),
               kept_sources=dict(sorted(Counter(str(doc["items"][p].get("source")) for p in kept).items())),
               kept=kept)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=1))
    return {k: v for k, v in res.items() if k != "kept"}


# --------------------------------------------------------------------------- #
# p7 training tiles (ruling 81)
# --------------------------------------------------------------------------- #

P7_INDEX_SCHEMA = "asg.p7_index/1"
#: Ruling 81: (tag, DB-Net block threshold, share of draws).  0.7 is the eval's c_ver threshold (cver_fold rows),
#: 0.4 the product default.
GEOMETRY: tuple[tuple[str, float, float], ...] = (("0.7", 0.7, 0.75), ("0.4", 0.4, 0.25))
#: Each side of a crop moves by U(-CROP_JITTER, CROP_JITTER) of the crop's size.
CROP_JITTER = 0.10
MIN_CROP_PX = 8
#: Regions of at least this many blocks (the product's ``cver_min_blocks``; the eval's ``n >= 2``).
MIN_BLOCKS = 2
P7_TILE = 256
SPLIT_NAMESPACE, VAL_FRACTION, SPLIT_SEED = "p7", 0.20, 20261211
#: n8 / n8r: p8's same-domain clean-vehicle negatives, DB-Net-region and rear-zone tiles (last: p7's draws unchanged);
#: r6c / r6cc: p18's 3D synthetic plumes and their clean background frames (after them: p7's and p8's draws unchanged);
#: p20 b' (BPRIME_DESIGN §8 T4): r6l / r6lc (light-polarity fakes, their clean twins), r6x / r6xc (close-range fakes,
#: their clean twins) and anc (unlabelled anchors, KD only) -- appended, so p7's, p8's and p18's draws are unchanged
KINDS = ("pos", "bgx", "mined", "n8", "n8r", "r6c", "r6cc", "r6l", "r6lc", "r6x", "r6xc", "anc")
#: The kinds before b': a manifest lists the others only when the index holds them (p18 manifests unchanged).
P18_KINDS = KINDS[:7]
#: b': the 3D fakes (mid, mid light, close) and their clean twins (the same real frame and boxes, no plume).
R6_POS = frozenset({"r6c", "r6l", "r6x"})
R6_TWIN = frozenset({"r6cc", "r6lc", "r6xc"})
TWIN_OF = {"r6c": "r6cc", "r6l": "r6lc", "r6x": "r6xc"}
#: b' tile groups (BPRIME_DESIGN §3.1): GT positives, GT clean, unlabelled anchors (``__getitem__``'s third value).
GROUP_POS, GROUP_CLEAN, GROUP_ANC = 0, 1, 2
GROUP_NAMES = {GROUP_POS: "POS", GROUP_CLEAN: "CLEAN", GROUP_ANC: "ANC"}
KIND_GROUP: dict[str, int] = {"pos": GROUP_POS, **{k: GROUP_POS for k in sorted(R6_POS)},
                              **{k: GROUP_CLEAN for k in ("bgx", "mined", "n8", "n8r", *sorted(R6_TWIN))},
                              "anc": GROUP_ANC}
#: The prereg's arms: share of each epoch's tiles (v2 = shipped's original training data, smoke_synth).
P7_MIXES: dict[str, dict[str, float]] = {
    "p7A": {"pos": 0.50, "bgx": 0.25, "mined": 0.25},
    "p7B": {"pos": 0.35, "v2": 0.15, "bgx": 0.25, "mined": 0.25},
    # p8 prereg (2026-12-12) + amendment 1: p7B plus N8 = N8-region (n8) + N8-rear (n8r), 50 / 50 of the N8 share
    "p8A": {"pos": 0.35, "v2": 0.15, "n8": 0.125, "n8r": 0.125, "bgx": 0.125, "mined": 0.125},
    "p8B": {"pos": 0.30, "v2": 0.10, "n8": 0.175, "n8r": 0.175, "bgx": 0.125, "mined": 0.125},
    # p18 prereg (2026-12-13): p8B's sources with v2 removed (share 0: --synth-mix 0) plus the r6c fakes and their
    # paired clean background tiles (r6cc); the prereg table's columns, in its order
    "p18A": {"pos": 0.30, "r6c": 0.10, "r6cc": 0.05, "n8": 0.15, "n8r": 0.15, "bgx": 0.125, "mined": 0.125},
    "p18B": {"pos": 0.20, "r6c": 0.20, "r6cc": 0.10, "n8": 0.125, "n8r": 0.125, "bgx": 0.125, "mined": 0.125},
}
#: p20 b' (design 2026-12-13), v2 share 0.  bpD: 4,000 GT tiles a epoch.  bpKD: 5,000 tiles a epoch = the same
#: 4,000 GT tiles at bpD's shares (x 0.8) + 1,000 anchor tiles (KD only).  r6c / r6l / r6x: 3D fakes (mid, mid light,
#: close); r6cc / r6lc / r6xc: their clean twins (pair-exact or twin-proposal box, 50 / 50); anc: unlabelled anchors.
BPRIME_MIXES: dict[str, dict[str, float]] = {
    "bpD":  {"pos": 0.20, "r6c": 0.08, "r6cc": 0.05, "r6l": 0.05, "r6lc": 0.03, "r6x": 0.10, "r6xc": 0.10,
             "n8": 0.06, "n8r": 0.12, "bgx": 0.10, "mined": 0.11},
    "bpKD": {"pos": 0.16, "r6c": 0.064, "r6cc": 0.04, "r6l": 0.04, "r6lc": 0.024, "r6x": 0.08, "r6xc": 0.08,
             "n8": 0.048, "n8r": 0.096, "bgx": 0.08, "mined": 0.088, "anc": 0.20},
}
P7_MIXES.update(BPRIME_MIXES)
#: p21 (P21_PLAN §3-§4, amendment A1): real YouTube train-side frames.  ``ytr``: a cell-sheet frame of a window the
#: screeners called smoky (255 inside the graders' smoke cells where 2 of 3 teachers agree, 0 / ignore elsewhere);
#: ``ytc``: a screening-sheet frame of a clean window (all 0).  Their source -- and ``group`` (the tile index's
#: frame field) -- is the channel, ``yt:<channel_id>``.  They stay out of ``KINDS`` and ``KIND_GROUP``, and their mix
#: out of ``P7_MIXES``, so every earlier index, draw, manifest and golden digest is unchanged; :class:`RealFrameTiles`
#: iterates ``TILE_KINDS`` (the p21 kinds last).
P21_KINDS = ("ytr", "ytc")
#: p22a: ``ccn`` = a QA-kept close-up clean frame (all-0 mask), treated exactly as a ``ytc`` frame in every draw.
P22_KINDS = ("ccn", "ccr")   # ccr (p22b): one product-proposer region crop of a clean close-up clip frame, no flip
#: p23 (P23_PLAN A6): ``phr`` = a smoky photo, labelled and drawn as ytr; ``hcn`` = a targeted clean frame or photo, as
#: ytc.  Last in the loader's order, so every earlier mix keeps its draws.
P23_KINDS = ("phr", "hcn")
YT_LIKE = P21_KINDS + P22_KINDS + P23_KINDS
TILE_KINDS = KINDS + P21_KINDS
#: what :class:`RealFrameTiles` iterates (TILE_KINDS is pinned by p21's tests): the p22 kinds last, with 0 draws unless
#: a mix gives them a share, so every earlier draw is unchanged.
ALL_TILE_KINDS = TILE_KINDS + P22_KINDS + P23_KINDS
#: A1.6: a GT positive whose ignore pixels never enter the up-only KD term (ytr: its ignore band holds teacher false
#: alarms) -- POS in every count and for L_gt; ``train_unet.DistillLoss`` takes only its label-255 pixels for L_pos.
GROUP_POS_STRICT = 3
#: The tile groups' families (POS / CLEAN / ANC): what counts, manifests and the darkness audit report.
GROUP_FAMILY: dict[int, int] = {GROUP_POS: GROUP_POS, GROUP_CLEAN: GROUP_CLEAN, GROUP_ANC: GROUP_ANC,
                                GROUP_POS_STRICT: GROUP_POS}
P21_KIND_GROUP: dict[str, int] = {"ytr": GROUP_POS_STRICT, "ytc": GROUP_CLEAN}
TILE_KIND_GROUP: dict[str, int] = {**KIND_GROUP, **P21_KIND_GROUP, "ccn": GROUP_CLEAN, "ccr": GROUP_CLEAN,
                                   "phr": GROUP_POS_STRICT, "hcn": GROUP_CLEAN}
#: P21_PLAN §4: ytc 0.25 and ytr 0.20; the other 0.55 goes to bpKD's kinds in bpKD's proportions.
P21_YT_SHARES: dict[str, float] = {"ytr": 0.20, "ytc": 0.25}
P21_MIXES: dict[str, dict[str, float]] = {
    "p21KD": {**{k: round(v * (1.0 - sum(P21_YT_SHARES.values())), 10) for k, v in BPRIME_MIXES["bpKD"].items()},
              **P21_YT_SHARES},
}
#: P21_PLAN amendment A4 (p21KDa): the p21 round on the p18 index (no b' fakes) plus unlabelled anchors.  Its GT
#: tiles: ytc 0.25, ytr 0.20 and the other 0.55 in the proportions of one existing base mix; the epoch is those GT
#: shares x (1 - P21A_ANCHOR_SHARE) plus the anchors (5,000 tiles = 4,000 GT + 1,000 anchors, as bpKD = bpD x 0.8
#: + anc 0.20), so the val GT mix is exactly ytc 0.25 / ytr 0.20 / base 0.55.
P21A_MIX = "p21KDa"
P21A_ANCHOR_SHARE = 0.20
#: A4: the base mixes the 0.55 may take its proportions from, in a fixed order of preference -- p18A, then the
#: earlier P7 mix with no v2 share (p7B / p8A / p8B carry a v2 share the anti-churn trainer never draws: b' keeps v2
#: at 0); each is audited (BPRIME_DESIGN §4.8) on its own train draw of the p18 index, at these lengths.
P21A_BASE_CANDIDATES: tuple[str, ...] = ("p18A", "p7A")
P21A_BASE_AUDIT_TILES: dict[str, int] = {"p18A": 4000, "p7A": 4000}
#: A4: fixed before any training by the base audit (``real_frames p21a base-audit``: train-side p18-index data only,
#: the first candidate whose darkness AUC is inside DARKNESS_BAR).  Run 18 Dec 2026 (p18 index sha f9e31d3d..., 2,000
#: tiles of each epoch-1 train draw): p18A darkness AUC 0.505101 (smoothness 0.540849), p7A 0.590098 (0.434690);
#: both inside [0.40, 0.60], so p18A, the first in order.  :func:`p21a_gates` re-checks the record.
P21A_BASE_MIX = "p18A"


def p21a_shares(base_mix: str) -> dict[str, float]:
    """A4: p21KDa's shares on *base_mix* -- GT ``{base kinds: 0.55 x the base's share, ytr 0.20, ytc 0.25}`` scaled by
    ``1 - P21A_ANCHOR_SHARE``, then ``anc`` at P21A_ANCHOR_SHARE.  Refuses a mix with a v2 share or a non-base kind."""
    base = P7_MIXES[base_mix]
    if base.get("v2") or not set(base) <= set(P18_KINDS):
        raise ValueError(f"{base_mix} is not a base mix of the p18 index (v2 share 0, kinds {P18_KINDS})")
    keep, scale = 1.0 - sum(P21_YT_SHARES.values()), 1.0 - P21A_ANCHOR_SHARE
    gt = {**{k: v * keep for k, v in base.items()}, **P21_YT_SHARES}
    return {**{k: round(v * scale, 10) for k, v in gt.items()}, "anc": P21A_ANCHOR_SHARE}


P21_MIXES[P21A_MIX] = p21a_shares(P21A_BASE_MIX)
#: p22a (P22_NOTES "Quick arm"): p21KDa's shares with ytc 0.20 -> 0.12 and ccn 0.08 (final shares, anchors included).
P22A_MIX = "p22aKD"
P22A_YTC, P22A_CCN = 0.12, 0.08
P22_MIXES: dict[str, dict[str, float]] = {   # kept out of P21_MIXES: p21a's tests pin its keys
    P22A_MIX: {**P21_MIXES[P21A_MIX], "ytc": P22A_YTC, "ccn": P22A_CCN}}
#: p22b (P21_PLAN A9): the final shares, anchors included (they sum to 1.000).
P22B_MIX = "p22bKD"
P22_MIXES[P22B_MIX] = {"pos": 0.132, "r6c": 0.044, "r6cc": 0.022, "n8": 0.066, "n8r": 0.066, "bgx": 0.025,
                       "mined": 0.025, "ytr": 0.16, "ytc": 0.10, "ccn": 0.02, "ccr": 0.14, "anc": 0.20}
#: p22c (P21_PLAN A10): the p22bKD data and shares (the p22b index); the extra loss term is train_unet's.
P22C_MIX = "p22cKD"
P22_MIXES[P22C_MIX] = dict(P22_MIXES[P22B_MIX])
#: p22e (P21_PLAN A12): p22c's objective on p22b's data plus the gated light fakes r6l / r6lc.
P22E_MIX = "p22eKD"
P22_MIXES[P22E_MIX] = {"pos": 0.132, "r6c": 0.044, "r6cc": 0.022, "r6l": 0.06, "r6lc": 0.03, "n8": 0.066, "n8r": 0.066,
                       "bgx": 0.025, "mined": 0.025, "ytr": 0.16, "ytc": 0.07, "ccn": 0.02, "ccr": 0.08, "anc": 0.20}
#: p22f (P21_PLAN A13): p22e plus the round-2 light fakes (more r6l) and close fakes r6x / r6xc.
P22F_MIX = "p22fKD"
P22_MIXES[P22F_MIX] = {"pos": 0.132, "r6c": 0.044, "r6cc": 0.022, "r6l": 0.08, "r6lc": 0.03, "r6x": 0.05,
                       "r6xc": 0.04, "n8": 0.046, "n8r": 0.046, "bgx": 0.025, "mined": 0.025, "ytr": 0.13,
                       "ytc": 0.05, "ccn": 0.02, "ccr": 0.06, "anc": 0.20}
#: A13's fallback when the close pool is not usable (no r6x / r6xc).
P22FL_MIX = "p22fLKD"
P22_MIXES[P22FL_MIX] = {"pos": 0.132, "r6c": 0.044, "r6cc": 0.022, "r6l": 0.08, "r6lc": 0.03, "n8": 0.066,
                        "n8r": 0.066, "bgx": 0.025, "mined": 0.025, "ytr": 0.16, "ytc": 0.05, "ccn": 0.02,
                        "ccr": 0.08, "anc": 0.20}
P22F_MIXES = (P22F_MIX, P22FL_MIX)
#: p23 (P23_PLAN A6): the arm's mix, its final shares (anchors included) and the fewest new train sources per kind that
#: allow training.  The only place these numbers are set: index, gates and trainer all read them here.
P23_ARM: dict[str, Any] = {
    "mix": "p23KD",
    "shares": {"pos": 0.100, "r6c": 0.044, "r6l": 0.060, "ytr": 0.180, "phr": 0.032, "r6cc": 0.022, "r6lc": 0.022,
               "n8": 0.050, "n8r": 0.066, "bgx": 0.025, "mined": 0.025, "ytc": 0.050, "ccn": 0.020, "ccr": 0.044,
               "hcn": 0.060, "anc": 0.200},
    "min_new_train": {"ytr": 30, "hcn": 50}}
P22_MIXES[P23_ARM["mix"]] = P23_ARM["shares"]


def p7_split(source: str) -> str:
    """80 / 20 by source (seeded sha256 of the source key): ``"train"`` or ``"val"``."""
    import hashlib  # noqa: PLC0415

    h = hashlib.sha256(f"{SPLIT_SEED}:{SPLIT_NAMESPACE}:{source}".encode()).digest()
    return "val" if int.from_bytes(h[:8], "big") / float(1 << 64) < VAL_FRACTION else "train"


def negative_source(group: str) -> str:
    """A background row's source in the positives' terms: ``bg:<dataset>:<source>`` -> :func:`real_plumes.source_key`
    of ``<source>``."""
    g = str(group)
    if g.startswith("bg:") and g.count(":") >= 2:
        g = g.split(":", 2)[2]
    return RP.source_key(g)


def _box_list(boxes: Iterable[Sequence[float]]) -> list[list[int]]:
    return [[int(v) for v in b] for b in boxes]


def frame_regions(grid: np.ndarray, shape: Sequence[int], threshold: float) -> list[tuple[tuple[int, int, int, int],
                                                                                          np.ndarray, dict]]:
    """``[(crop box, block mask in the box, region)]``: the product's c_ver regions (``smoke_cver.block_regions``,
    ``MIN_BLOCKS``) and crops (``_region_crop``: bbox + 10 % each side)."""
    from ..smoke_cver import _region_crop, block_regions  # noqa: PLC0415

    h, w = int(shape[0]), int(shape[1])
    out = []
    for r in block_regions(grid, threshold, MIN_BLOCKS, h, w):
        box, inside = _region_crop(r, h, w)
        out.append((tuple(int(v) for v in box), inside, r))
    return out


def vehicle_boxes(detections: Sequence[Mapping[str, Any]]) -> list[tuple[float, float, float, float]]:
    return [(float(d["bbox"]["x"]), float(d["bbox"]["y"]), float(d["bbox"]["x"] + d["bbox"]["w"]),
             float(d["bbox"]["y"] + d["bbox"]["h"])) for d in detections]


def kept_regions(grid: np.ndarray, shape: Sequence[int], threshold: float,
                 detections: Sequence[Mapping[str, Any]]) -> list[list[int]]:
    """A negative frame's crop boxes at *threshold*: the regions the product would assign to a vehicle
    (``smoke_cver.assign_regions`` with ``MLConfig``'s c_ver distances) -- the regions c_ver confirms or not."""
    from ..config import MLConfig  # noqa: PLC0415
    from ..dbnet import REF_H, REF_W  # noqa: PLC0415
    from ..smoke_cver import assign_regions  # noqa: PLC0415

    regs = frame_regions(grid, shape, threshold)
    boxes = vehicle_boxes(detections)
    if not regs or not boxes:
        return []
    cfg = MLConfig()
    scale = math.sqrt(int(shape[0]) * int(shape[1]) / float(REF_W * REF_H))
    owners = assign_regions([r for _b, _m, r in regs], boxes, cfg.cver_match_distance_px * scale,
                            cfg.cver_above_rise, cfg.cver_above_side)
    return _box_list(b for (b, _m, _r), o in zip(regs, owners) if o >= 0)


def rear_boxes(detections: Sequence[Mapping[str, Any]], shape: Sequence[int]) -> list[list[int]]:
    """Vehicle-rear crops (ruling 81, a negative frame with no region): the product's exhaust ROI
    (``VehicleDetector.exhaust_roi``) of every detection whose most likely view is the rear (every detection when
    none has a view)."""
    from ..detector import VehicleDetector  # noqa: PLC0415

    rear = [d for d in detections if d.get("p_view") and int(np.argmax(d["p_view"])) == 0]
    out = []
    for d in rear or [d for d in detections if not d.get("p_view")]:
        r = VehicleDetector.exhaust_roi(d["bbox"], tuple(shape))
        if r["w"] >= MIN_CROP_PX and r["h"] >= MIN_CROP_PX:
            out.append([r["x"], r["y"], r["x"] + r["w"], r["y"] + r["h"]])
    return out


#: p8 amendment 1, N8-rear: crop side = scale x the vehicle's width, at c_ver's region-crop scale range -- the 20th,
#: 50th and 80th percentiles of (crop side / owning vehicle's width) over the 11,131 DB-Net 0.7 regions the product
#: assigns to a vehicle in the p7/p8 negative frames (bgx, mined, N8; r8/rear_scales.json) -- and its median aspect.
REAR_SCALES: tuple[float, ...] = (0.19, 0.53, 1.49)
REAR_ASPECT = 1.5


def rear_zone_boxes(bbox: Mapping[str, Any], shape: Sequence[int]) -> dict[str, list[list[int]]]:
    """N8-rear crops of one vehicle (p8 amendment 1): per ``REAR_SCALES`` scale, boxes of side ``scale x width``
    (aspect ``REAR_ASPECT``) centred on the product's exhaust ROI (``VehicleDetector.exhaust_roi``: the bumper,
    tailpipe area and the road just behind); a crop narrower than the vehicle also at its left and right end.
    Boxes are moved inside the frame; one under ``MIN_CROP_PX`` is left out."""
    from ..detector import VehicleDetector  # noqa: PLC0415

    h, w = int(shape[0]), int(shape[1])
    vx, vw = float(bbox["x"]), max(1.0, float(bbox["w"]))
    roi = VehicleDetector.exhaust_roi(bbox, (h, w))
    cy = roi["y"] + roi["h"] / 2.0
    out: dict[str, list[list[int]]] = {}
    for sc in REAR_SCALES:
        side = sc * vw
        cw, ch = min(float(w), side * math.sqrt(REAR_ASPECT)), min(float(h), side / math.sqrt(REAR_ASPECT))
        if cw < MIN_CROP_PX or ch < MIN_CROP_PX:
            continue
        xs = [vx + vw / 2.0] + ([vx + cw / 2.0, vx + vw - cw / 2.0] if cw < vw else [])
        boxes = []
        for cx in xs:
            x0 = int(round(min(max(0.0, cx - cw / 2.0), w - cw)))
            y0 = int(round(min(max(0.0, cy - ch / 2.0), h - ch)))
            boxes.append([x0, y0, min(w, x0 + int(round(cw))), min(h, y0 + int(round(ch)))])
        out[f"s{sc:g}"] = boxes
    return out


def build_index(labels_dir: str | Path, cache_dir: str | Path, assets_root: str | Path, grids_dir: str | Path,
                out_path: str | Path, *, frame_limit: int | None = None, verify_sha: bool = True,
                n8_path: str | Path | None = None, n8_drops_path: str | Path | None = None) -> dict[str, Any]:
    """The p7 tile index (ruling 81): per frame its kind (``pos``, ``bgx``, ``mined``), source, split
    (:func:`p7_split`) and crop boxes per geometry.

    * ``pos``: every labelled frame with a core (labels.json; the kept list is applied at training; ruling 82's exclusions
      are not in it); boxes = the
      DB-Net regions at each threshold that overlap the plume cells, and ``core_box`` (the core's bbox + 10 %).
    * ``bgx``: the cache's bgx background rows (ruling 70 / 74 / 77 drops already applied by the integration;
      ``bgx_frame_drops.json`` checked again); ``mined``: the frames of ``mined_negatives.jsonl`` still in the cache.
      Boxes = the regions the product would assign to a vehicle (:func:`kept_regions`); ``rear`` = vehicle-rear
      crops (:func:`rear_boxes`).  A frame with neither is left out (counted).
    * ``n8`` (p8, with *n8_path*, an annotated :func:`select_n8` file): the same-domain clean-vehicle frames, cut as
      the other negatives (regions c_ver would assign to a vehicle, else a vehicle-rear crop, else left out); the
      frames and sources of *n8_drops_path* (:func:`n8_drops`, the QA's smoke rule and amendment 3's rulings)
      are left out -- of N8-region, N8-rear and (ruling 83b) the bgx kind.
    * ``n8r`` (p8 amendment 1, with *n8_path*): one entry per vehicle -- every rear-view vehicle (most likely view
      ``r``) of the N8 frames and every bgx vehicle graded ``r`` (``view_label``), among the vehicles c_ver considers
      (``eligible_vehicles(roi=False)``: not ego, above the size floor, not cut by the bottom edge); boxes per
      scale (:func:`rear_zone_boxes`); source and split as its frame's.  Crops stay inside the frame
      (:func:`_jitter`), so a negative's label is all 0 (no outside-the-frame pixels to ignore).
    DB-Net grids missing from *grids_dir* are computed (:func:`dbnet_grids`).  *frame_limit*: at most that many
    frames per kind (toy runs)."""
    labels_dir, cache_dir, assets_root = Path(labels_dir), Path(cache_dir), Path(assets_root)
    doc = json.loads((labels_dir / "labels.json").read_text())
    rows = {}
    for line in (cache_dir / "backgrounds.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            rows[r["key"]] = r
    drops_path = cache_dir / "bgx_frame_drops.json"
    drops = set(json.loads(drops_path.read_text())["frames"]) if drops_path.is_file() else set()
    mined_keys = []
    for line in (cache_dir / "mined_negatives.jsonl").read_text().splitlines():
        if line.strip():
            mined_keys.append(json.loads(line)["key"])
    counts: Counter = Counter()
    pos = sorted(pid for pid in doc["items"] if usable(pid, doc))
    bgx = sorted(k for k, r in rows.items() if r["dataset"] == "bgx" and k not in drops)
    counts["bgx_dropped_by_hand"] = sum(1 for k, r in rows.items() if r["dataset"] == "bgx" and k in drops)
    mined = sorted(k for k in set(mined_keys) if k in rows and k not in drops and rows[k]["dataset"] != "bgx")
    counts["mined_not_in_cache"] = len(set(mined_keys) - set(rows))
    n8: list[dict[str, Any]] = []
    n8_meta: dict[str, Any] | None = None
    if n8_path:
        nd = json.loads(Path(n8_path).read_text())
        if nd.get("schema") != N8_SCHEMA or "annotation" not in nd:
            raise ValueError(f"{n8_path}: not an annotated N8 file (run `real_frames n8 annotate`)")
        dropped: set[str] = set()
        dropped_src: set[str] = set()
        if n8_drops_path:
            dd = json.loads(Path(n8_drops_path).read_text())
            if dd.get("n8_sha256") != RP._sha256(Path(n8_path)):
                raise ValueError(f"{n8_drops_path} was made for another N8 file")
            dropped, dropped_src = set(dd["frames"]), set(dd.get("sources", []))
        n8 = [f for f in nd["frames"] if f["id"] not in dropped and f["source"] not in dropped_src]
        counts["n8_dropped_by_qa"] = len(nd["frames"]) - len(n8)
        # ruling 83b: a bgx frame the N8 QA drops (smoke / near-vehicle unsure) is never trained as clean anywhere
        out_bgx = {k for k in bgx if k in dropped or negative_source(rows[k].get("group") or k) in dropped_src}
        counts["bgx_dropped_by_n8_qa"] = len(out_bgx)
        bgx = [k for k in bgx if k not in out_bgx]
        n8_meta = {"file": str(Path(n8_path).resolve()), "sha256": RP._sha256(Path(n8_path)),
                   "drops": str(Path(n8_drops_path).resolve()) if n8_drops_path else None,
                   "drops_sha256": RP._sha256(Path(n8_drops_path)) if n8_drops_path else None,
                   "drops_status": dd.get("status") if n8_drops_path else None,
                   "n_dropped": len(nd["frames"]) - len(n8), "sources_dropped": sorted(dropped_src)}
    if frame_limit:  # evenly spaced over the sorted ids: many sources, both splits
        pos, bgx, mined, n8 = (v[::max(1, len(v) // int(frame_limit))][:int(frame_limit)]
                               for v in (pos, bgx, mined, n8))
    todo = [{"ref": doc["items"][p]["ref"], "path": doc["items"][p]["path"]} for p in pos]
    todo += [{"ref": k, "path": str(assets_root / rows[k]["rel"])} for k in bgx + mined]
    todo += [{"ref": f["ref"], "path": f["path"]} for f in n8]
    dbnet_grids(todo, grids_dir)
    frames: list[dict[str, Any]] = []
    for pid in pos:
        it = doc["items"][pid]
        path = Path(it["path"])
        if verify_sha and it.get("sha256") and RP._sha256(path) != it["sha256"]:
            raise ValueError(f"{it['ref']} differs from its recorded sha256")
        shape = tuple(it["shape"])
        grid = load_grid(grids_dir, it["ref"], shape)
        plume = RP.cells_mask({tuple(c) for c in it["plume_cells"]}, shape)
        boxes = {}
        for tag, thr, _share in GEOMETRY:
            boxes[tag] = _box_list(b for b, inside, _r in frame_regions(grid, shape, thr)
                                   if plume[b[1]:b[3], b[0]:b[2]][inside].any())
        m = cv2.imread(str(labels_dir / it["mask"]), cv2.IMREAD_GRAYSCALE)
        if m is None or m.shape != shape:
            raise OSError(f"{pid}: mask unreadable or of another size")
        ys, xs = np.nonzero(m == MASK_SMOKE)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        px, py = int(0.1 * (x1 - x0)), int(0.1 * (y1 - y0))
        core_box = [max(0, x0 - px), max(0, y0 - py), min(shape[1], x1 + px), min(shape[0], y1 + py)]
        src = str(it.get("source") or it["ref"])
        frames.append({"kind": "pos", "id": pid, "ref": it["ref"], "path": str(path), "shape": list(shape),
                       "source": src, "split": p7_split(src), "mask": str((labels_dir / it["mask"]).resolve()),
                       "boxes": boxes, "core_box": core_box, "coverage": it["coverage"]})
        counts["pos"] += 1
        counts["pos_no_region"] += int(not any(boxes.values()))
    for kind, keys in (("bgx", bgx), ("mined", mined)):
        for k in keys:
            r = rows[k]
            path = assets_root / r["rel"]
            if verify_sha and r.get("sha256") and RP._sha256(path) != r["sha256"]:
                raise ValueError(f"{k} differs from its recorded sha256")
            shape = tuple(int(v) for v in r["shape"])
            grid = load_grid(grids_dir, k, shape)
            dets = r.get("detections") or []
            boxes = {tag: kept_regions(grid, shape, thr, dets) for tag, thr, _share in GEOMETRY}
            rear = rear_boxes(dets, shape)
            if not any(boxes.values()) and not rear:
                counts[f"{kind}_no_crop"] += 1
                continue
            src = negative_source(r.get("group") or k)
            frames.append({"kind": kind, "id": k, "ref": k, "path": str(path), "shape": list(shape), "source": src,
                           "split": p7_split(src), "boxes": boxes, "rear": rear})
            counts[kind] += 1
            counts[f"{kind}_rear_only"] += int(not any(boxes.values()))
    for f in n8:
        if verify_sha and f.get("sha256") and RP._sha256(Path(f["path"])) != f["sha256"]:
            raise ValueError(f"{f['ref']} differs from its recorded sha256")
        shape = tuple(int(v) for v in f["shape"])
        grid = load_grid(grids_dir, f["ref"], shape)
        dets = f.get("detections") or []
        boxes = {tag: kept_regions(grid, shape, thr, dets) for tag, thr, _share in GEOMETRY}
        rear = rear_boxes(dets, shape)
        if not any(boxes.values()) and not rear:
            counts["n8_no_crop"] += 1
            counts["n8_no_crop_with_vehicles"] += int(bool(dets))
            continue
        frames.append({"kind": "n8", "id": f["id"], "ref": f["ref"], "path": f["path"], "shape": list(shape),
                       "source": f["source"], "split": p7_split(f["source"]), "t": f["t"], "boxes": boxes,
                       "rear": rear})
        counts["n8"] += 1
        counts["n8_rear_only"] += int(not any(boxes.values()))
    if n8_path:
        from .composite_dataset import eligible_vehicles  # noqa: PLC0415

        rear_src = [("n8", f["id"], f["ref"], f["path"], f["source"], f.get("t"), f["shape"],
                     [(i, d) for i, d in enumerate(f.get("detections") or [])
                      if d.get("p_view") and int(np.argmax(d["p_view"])) == 0])
                    for f in n8]
        bgx_r = bgx[::max(1, len(bgx) // int(frame_limit))][:int(frame_limit)] if frame_limit else bgx
        rear_src += [("bgx", k, k, str(assets_root / rows[k]["rel"]), negative_source(rows[k].get("group") or k),
                      None, rows[k]["shape"],
                      [(i, d) for i, d in enumerate(rows[k].get("detections") or []) if d.get("view_label") == "r"])
                     for k in bgx_r]
        for origin, fid, ref, path, src, t, shape, dets in rear_src:
            for di, d in dets:
                if not eligible_vehicles([d], shape, roi=False):
                    counts[f"n8r_{origin}_not_eligible"] += 1
                    continue
                boxes = rear_zone_boxes(d["bbox"], shape)
                if not boxes:
                    counts[f"n8r_{origin}_too_small"] += 1
                    continue
                frames.append({"kind": "n8r", "id": f"{fid}#{di}", "ref": ref, "path": path,
                               "shape": [int(v) for v in shape], "source": src, "split": p7_split(src), "t": t,
                               "origin": origin, "vehicle": dict(d["bbox"]), "boxes": boxes, "rear": []})
                counts["n8r"] += 1
                counts[f"n8r_{origin}"] += 1
    by = Counter((f["kind"], f["split"]) for f in frames)
    res = {"schema": P7_INDEX_SCHEMA, "label_rule": doc["rule"], "labels": str(labels_dir.resolve()),
           "cache": str(cache_dir.resolve()), "geometry": [list(g) for g in GEOMETRY], "crop_jitter": CROP_JITTER,
           "split": {"namespace": SPLIT_NAMESPACE, "val_fraction": VAL_FRACTION, "seed": SPLIT_SEED},
           "frame_limit": frame_limit, "n8": n8_meta, "counts": dict(counts),
           "by_kind_split": {f"{k}:{s}": n for (k, s), n in sorted(by.items())},
           "sources": {f"{k}:{s}": len({f['source'] for f in frames if f['kind'] == k and f['split'] == s})
                       for k, s in sorted(by)},
           "frames": frames}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res))
    return {k: v for k, v in res.items() if k != "frames"}


def _jitter(rng: np.random.Generator, box: Sequence[int], shape: Sequence[int], amount: float) -> tuple[int, ...]:
    x0, y0, x1, y1 = (float(v) for v in box)
    bw, bh = x1 - x0, y1 - y0
    j = rng.uniform(-amount, amount, 4) if amount > 0 else np.zeros(4)
    h, w = int(shape[0]), int(shape[1])
    nx0 = int(round(min(max(0.0, x0 + j[0] * bw), w - MIN_CROP_PX)))
    ny0 = int(round(min(max(0.0, y0 + j[1] * bh), h - MIN_CROP_PX)))
    nx1 = int(round(min(max(nx0 + MIN_CROP_PX, x1 + j[2] * bw), w)))
    ny1 = int(round(min(max(ny0 + MIN_CROP_PX, y1 + j[3] * bh), h)))
    return nx0, ny0, nx1, ny1


def to_tile(crop: np.ndarray, size: int = P7_TILE) -> np.ndarray:
    """A crop as the confirmer sees it: ``SmokeSegmenter._to_tensor``'s resize (area when shrinking, else linear)."""
    h, w = crop.shape[:2]
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interp)


class RealFrameTiles:
    """p7 training tiles (ruling 81) from a :func:`build_index` index: each tile is a crop of a real frame as c_ver
    cuts it (a DB-Net region's bbox + 10 %, from the ``enhance()``d frame, resized to 256 as the segmenter does),
    with crop jitter and a horizontal flip.

    *shares* (over ``KINDS``, renormalised) split *length* tiles between the kinds; an N8-rear tile's vehicle is
    drawn by origin first (the exhaust videos' clean frames or bgx, 50 / 50: p8 amendment 2), then uniformly; another
    negative tile's
    frame is drawn uniformly from its kind's frames of *split*, a positive's (only the frames in *kept*) by SOURCE
    first, then by frame inside the source (ruling 82: some sources hold 25-32 near-duplicate frames); its geometry
    from
    ``GEOMETRY`` (0.7 regions 75 %, 0.4 regions 25 %).  A positive frame with no region at the drawn threshold uses
    the other threshold's, then its core box; a negative frame with none uses a vehicle-rear crop.  The draws of an
    epoch are a function of ``(seed, epoch)`` (``resample=False``: always epoch 0), made in the main process
    (:meth:`set_epoch`), so the tiles do not depend on the DataLoader's workers.  Labels: a positive's mask
    (255 / ``MASK_IGNORE`` / 0) cut and resized (nearest) with the crop; a negative's is all 0.

    p18 (:func:`build_p18_index`): an ``r6c`` tile (a 3D synthetic plume composited on a real frame) and an ``r6cc``
    tile (that fake's clean background frame, the same boxes) are drawn uniformly over the fakes of *split*, their
    geometry as a positive's; a fake with no DB-Net region holding smoke uses its plume-centred crops (a scale
    uniformly, ``plume_s<scale>``).  An r6c label is :func:`alpha_label` of the fake's alpha, cut and resized as a
    positive's mask; an r6cc label is all 0.

    b' (:func:`build_bprime_index`, BPRIME_DESIGN §8 T4): ``r6l`` / ``r6x`` tiles are cut as r6c's (regions, else the
    plume-centred fallback; label from the alpha).  A clean twin (``r6cc`` / ``r6lc`` / ``r6xc`` of a b' index, which
    carries ``proposals``) draws a twin-proposal box (the DB-Net regions c_ver would give the host vehicle on the
    clean frame) or the pair-exact box, ``TWIN_PROPOSAL_SHARE`` / the rest; a twin with no proposal takes the
    pair-exact box.  An ``anc`` tile (an unlabelled anchor) is drawn by origin first (``ANCHOR_ORIGIN_SHARES``,
    A1 : A2 = 2 : 1), then a frame, then one of its crops, with the same jitter and flip; its label is all
    ``MASK_IGNORE`` (the target is the teacher's output, never a label).  *return_group*: ``__getitem__`` returns
    ``(x, y, group)`` (``KIND_GROUP``: POS / CLEAN / ANC = 0 / 1 / 2).

    p21 (:func:`build_p21_index`, P21_PLAN §3-§4): a ``ytr`` / ``ytc`` tile (a real YouTube train-side frame of a
    smoky / clean window) is drawn by channel first (its ``source``, ``yt:<channel_id>``), then a frame of it; its
    geometry as a positive's (the DB-Net regions per ``GEOMETRY``, the other threshold's, then ``p21_fallback``: ytr's
    core box, ytc's crops around the teacher-max peak); its label is its mask (255 / ``MASK_IGNORE`` / 0, all 0 for
    ytc) cut and resized as a positive's.  Groups: ytr ``GROUP_POS_STRICT`` (a POS whose ignore pixels stay out of
    the up-only KD term), ytc CLEAN (``P21_KIND_GROUP``).
    """

    ignore_value = MASK_IGNORE

    def __init__(self, index_path: str | Path, split: str, shares: Mapping[str, float], length: int, seed: int,
                 kept: Iterable[str] | None = None, resample: bool = True, jitter: float = CROP_JITTER,
                 enhance: bool = True, return_group: bool = False) -> None:
        self.index_path = Path(index_path)
        idx = json.loads(self.index_path.read_text())
        if idx.get("schema") != P7_INDEX_SCHEMA:
            raise ValueError(f"{index_path}: not a p7 index ({idx.get('schema')})")
        self.split, self.seed, self.resample, self.jitter = split, int(seed), bool(resample), float(jitter)
        self.do_enhance = bool(enhance)
        self.return_group = bool(return_group)
        self.augment = False
        self.kept = None if kept is None else set(kept)
        self.frames: dict[str, list[dict[str, Any]]] = {k: [] for k in ALL_TILE_KINDS}
        for f in idx["frames"]:
            if (split != "all" and f["split"] != split) or (f["kind"] == "pos" and self.kept is not None
                                                             and f["id"] not in self.kept):
                continue
            self.frames[f["kind"]].append(f)
        sh = {k: float(v) for k, v in shares.items() if k in ALL_TILE_KINDS and v > 0}
        total = sum(sh.values())
        if not sh or total <= 0:
            raise ValueError(f"no tile kind in {dict(shares)}")
        for k in sh:
            if not self.frames[k]:
                raise ValueError(f"{index_path}: no {k} frames in the {split} split")
        self.pos_by_source: dict[str, list[int]] = {}
        for i, f in enumerate(self.frames["pos"]):
            self.pos_by_source.setdefault(str(f["source"]), []).append(i)
        self.pos_sources = sorted(self.pos_by_source)
        self.n8r_by_origin: dict[str, list[int]] = {}
        for i, f in enumerate(self.frames["n8r"]):
            self.n8r_by_origin.setdefault(str(f.get("origin")), []).append(i)
        self.n8r_origins = sorted(self.n8r_by_origin)
        self.anc_by_origin: dict[str, list[int]] = {}
        for i, f in enumerate(self.frames["anc"]):
            self.anc_by_origin.setdefault(str(f.get("origin")), []).append(i)
        self.anc_origins = sorted(self.anc_by_origin)
        self.yt_by_source: dict[str, dict[str, list[int]]] = {k: {} for k in YT_LIKE}
        for k in YT_LIKE:
            for i, f in enumerate(self.frames[k]):
                self.yt_by_source[k].setdefault(str(f["source"]), []).append(i)
        self.yt_sources = {k: sorted(v) for k, v in self.yt_by_source.items()}
        if "anc" in sh and not any(ANCHOR_ORIGIN_SHARES.get(o, 0.0) > 0 for o in self.anc_origins):
            raise ValueError(f"{index_path}: no anchor origin with a draw share ({self.anc_origins})")
        self.length = int(length)
        alloc = {k: int(math.floor(self.length * v / total)) for k, v in sh.items()}
        first = next(iter(sh))
        alloc[first] += self.length - sum(alloc.values())
        self.alloc = alloc
        self.shares = {k: v / total for k, v in sh.items()}
        self.epoch = 0
        self._plan = self.plan(0)

    # -- the draws -------------------------------------------------------- #

    def plan(self, epoch: int) -> list[tuple]:
        rng = np.random.default_rng([self.seed, 0x7E7, int(epoch) if self.resample else 0])
        tags = [g[0] for g in GEOMETRY]
        cum = np.cumsum([g[2] for g in GEOMETRY])
        out = []
        for kind in ALL_TILE_KINDS:
            for _ in range(self.alloc.get(kind, 0)):
                if kind == "anc":   # b': the origin first (A1 : A2 = 2 : 1), then a frame, then one of its crops
                    out.append(self._draw_anchor(rng))
                    continue
                if kind == "pos":   # ruling 82: the source first, then a frame of it
                    cands = self.pos_by_source[self.pos_sources[int(rng.integers(len(self.pos_sources)))]]
                    fi = cands[int(rng.integers(len(cands)))]
                elif kind == "n8r":   # p8 amendment 2: the origin first (exhaust videos / bgx, 50 / 50), then a vehicle
                    cands = self.n8r_by_origin[self.n8r_origins[int(rng.integers(len(self.n8r_origins)))]]
                    fi = cands[int(rng.integers(len(cands)))]
                elif kind in YT_LIKE:   # p21: the channel first, then a frame of it
                    srcs = self.yt_sources[kind]
                    cands = self.yt_by_source[kind][srcs[int(rng.integers(len(srcs)))]]
                    fi = cands[int(rng.integers(len(cands)))]
                else:
                    fi = int(rng.integers(len(self.frames[kind])))
                f = self.frames[kind][fi]
                if kind == "ccr":   # p22b: the region's +10 % crop box as mined, no jitter, no flip
                    out.append((kind, fi, tuple(f["crop"]), False, "ccr"))
                    continue
                if kind == "n8r":   # p8 amendment 1: a scale uniformly, then one of its boxes
                    scales = sorted(f["boxes"])
                    sc = scales[int(rng.integers(len(scales)))]
                    box = f["boxes"][sc][int(rng.integers(len(f["boxes"][sc])))]
                    crop = _jitter(rng, box, f["shape"], self.jitter)
                    out.append((kind, fi, crop, bool(rng.random() < 0.5), f"rear_{sc}"))
                    continue
                if kind in R6_TWIN and "proposals" in f:   # b' twin: a twin-proposal box or the pair-exact one
                    if rng.random() < TWIN_PROPOSAL_SHARE and any(f["proposals"].values()):
                        t = tags[int(np.searchsorted(cum / cum[-1], rng.random(), side="right"))]
                        boxes, geom = f["proposals"].get(t) or [], f"prop_{t}"
                        if not boxes:
                            o = next(g for g in tags if g != t and f["proposals"].get(g))
                            boxes, geom = f["proposals"][o], f"prop_{o}_for_{t}"
                        box = boxes[int(rng.integers(len(boxes)))]
                        crop = _jitter(rng, box, f["shape"], self.jitter)
                        out.append((kind, fi, crop, bool(rng.random() < 0.5), geom))
                        continue
                t = tags[int(np.searchsorted(cum / cum[-1], rng.random(), side="right"))]
                boxes, geom = f["boxes"].get(t) or [], t
                if not boxes:
                    other = [g for g in tags if g != t and f["boxes"].get(g)]
                    if other:
                        boxes, geom = f["boxes"][other[0]], f"{other[0]}_for_{t}"
                    elif kind == "pos":
                        boxes, geom = [f["core_box"]], "core_box"
                    elif kind in R6_POS or kind in R6_TWIN:   # p18: no region holds smoke -> a plume-centred scale
                        scales = sorted(f["fallback"])
                        sc = scales[int(rng.integers(len(scales)))]
                        boxes, geom = f["fallback"][sc], f"plume_{sc}"
                    elif kind in YT_LIKE:   # p21: no DB-Net region -> ytr's core box, ytc's teacher-peak crops
                        boxes, geom = f["p21_fallback"], "p21_fallback"
                    else:
                        boxes, geom = f["rear"], "rear"
                box = boxes[int(rng.integers(len(boxes)))]
                crop = _jitter(rng, box, f["shape"], self.jitter)
                out.append((kind, fi, crop, bool(rng.random() < 0.5), geom))
        order = rng.permutation(len(out))
        return [out[i] for i in order]

    def _draw_anchor(self, rng: np.random.Generator) -> tuple:
        w = np.cumsum([ANCHOR_ORIGIN_SHARES.get(o, 0.0) for o in self.anc_origins])
        o = self.anc_origins[int(np.searchsorted(w / w[-1], rng.random(), side="right"))]
        cands = self.anc_by_origin[o]
        fi = cands[int(rng.integers(len(cands)))]
        f = self.frames["anc"][fi]
        box = f["crops"][int(rng.integers(len(f["crops"])))]
        crop = _jitter(rng, box, f["shape"], self.jitter)
        return ("anc", fi, crop, bool(rng.random() < 0.5), f"anc_{o}")

    def group_of(self, index: int) -> int:
        """The tile's group (``TILE_KIND_GROUP``: POS / CLEAN / ANC / POS_STRICT = 0 / 1 / 2 / 3) in the current
        epoch's draws."""
        return TILE_KIND_GROUP[self._plan[int(index)][0]]

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._plan = self.plan(self.epoch)

    def geometry_counts(self) -> dict[str, dict[str, int]]:
        """``{kind: {geometry tag: tiles}}`` of the current epoch's draws (ruling 81: recorded in the checkpoint)."""
        out: dict[str, Counter] = {}
        for kind, _fi, _crop, _flip, geom in self._plan:
            out.setdefault(kind, Counter())[geom] += 1
        return {k: dict(sorted(v.items())) for k, v in out.items()}

    def source_counts(self) -> dict[str, int]:
        """Positive tiles per source in the current epoch's draws (ruling 82: recorded in the run's manifest)."""
        c = Counter(str(self.frames["pos"][fi]["source"]) for kind, fi, *_r in self._plan if kind == "pos")
        return dict(sorted(c.items()))

    def origin_counts(self) -> dict[str, int]:
        """N8-rear tiles per origin (``n8``: the exhaust videos' clean frames, ``bgx``) in the current epoch's draws
        (p8 amendment 2: recorded in the run's manifest)."""
        c = Counter(str(self.frames["n8r"][fi].get("origin")) for kind, fi, *_r in self._plan if kind == "n8r")
        return dict(sorted(c.items()))

    def anchor_origin_counts(self) -> dict[str, int]:
        """b': anchor tiles per origin (``a1``: real stills, ``a2``: smoke_synth v2) in the current epoch's draws."""
        c = Counter(str(self.frames["anc"][fi].get("origin")) for kind, fi, *_r in self._plan if kind == "anc")
        return dict(sorted(c.items()))

    def twin_draw_counts(self) -> dict[str, dict[str, int]]:
        """b': twin tiles per kind cut from a twin-proposal box or the pair-exact box, in the current epoch's draws."""
        out: dict[str, Counter] = {}
        for kind, fi, _crop, _flip, geom in self._plan:
            if kind in R6_TWIN and "proposals" in self.frames[kind][fi]:
                out.setdefault(kind, Counter())["proposal" if geom.startswith("prop_") else "pair"] += 1
        return {k: dict(sorted(v.items())) for k, v in sorted(out.items())}

    def polarity_counts(self) -> dict[str, dict[str, dict[str, int]]]:
        """b': fakes and twins per polarity (``frames`` of the split, ``tiles`` of the current epoch's draws)."""
        kinds = [k for k in KINDS if (k in R6_POS or k in R6_TWIN) and self.frames[k]]
        frames = {k: dict(sorted(Counter(str(f.get("polarity", "unknown")) for f in self.frames[k]).items()))
                  for k in kinds}
        tiles: dict[str, Counter] = {}
        for kind, fi, *_r in self._plan:
            if kind in R6_POS or kind in R6_TWIN:
                tiles.setdefault(kind, Counter())[str(self.frames[kind][fi].get("polarity", "unknown"))] += 1
        return {"frames": frames, "tiles": {k: dict(sorted(tiles[k].items())) for k in KINDS if k in tiles}}

    def group_counts(self) -> dict[str, int]:
        """b': tiles per group (POS / CLEAN / ANC) in the current epoch's draws."""
        c = Counter(GROUP_FAMILY[TILE_KIND_GROUP[kind]] for kind, *_r in self._plan)
        return {GROUP_NAMES[g]: int(c.get(g, 0)) for g in sorted(GROUP_NAMES)}

    def yt_channel_counts(self) -> dict[str, dict[str, int]]:
        """p21: ytr / ytc tiles per channel (``yt:<channel_id>``) in the current epoch's draws."""
        out: dict[str, Counter] = {}
        for kind, fi, *_r in self._plan:
            if kind in YT_LIKE:
                out.setdefault(kind, Counter())[str(self.frames[kind][fi]["source"])] += 1
        return {k: dict(sorted(out[k].items())) for k in YT_LIKE if k in out}

    def __len__(self) -> int:
        return self.length

    def _read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        kind, fi, (x0, y0, x1, y1), flip, _geom = self._plan[int(index)]
        f = self.frames[kind][fi]
        img = cv2.imread(f["path"], cv2.IMREAD_COLOR)
        if img is None or list(img.shape[:2]) != list(f["shape"]):
            raise OSError(f"{f['id']}: unreadable or not {f['shape']}")
        if self.do_enhance:
            from ..preprocess import enhance  # noqa: PLC0415

            img = enhance(img)
        tile = to_tile(img[y0:y1, x0:x1])
        if kind == "anc":   # b': an unlabelled anchor -- every pixel out of the GT terms (its target is the teacher)
            mask = np.full((P7_TILE, P7_TILE), MASK_IGNORE, np.uint8)
        elif kind == "pos" or kind in YT_LIKE:   # p21: ytr / ytc carry a frame-size mask as the positives do
            m = cv2.imread(f["mask"], cv2.IMREAD_GRAYSCALE)
            if m is None or list(m.shape) != list(f["shape"]):
                raise OSError(f"{f['id']}: mask unreadable or not {f['shape']}")
            mask = cv2.resize(m[y0:y1, x0:x1], (P7_TILE, P7_TILE), interpolation=cv2.INTER_NEAREST)
        elif kind in R6_POS:   # p18 / b': the label from the fake's visible plume alpha (frame-aligned)
            m = alpha_label(read_alpha(f["alpha"], f["shape"]))
            mask = cv2.resize(m[y0:y1, x0:x1], (P7_TILE, P7_TILE), interpolation=cv2.INTER_NEAREST)
        else:
            mask = np.zeros((P7_TILE, P7_TILE), np.uint8)
        if flip:
            tile, mask = np.ascontiguousarray(tile[:, ::-1]), np.ascontiguousarray(mask[:, ::-1])
        return tile, mask

    def __getitem__(self, index: int, return_group: bool | None = None):
        """``(x, y)`` tensors exactly as every training dataset makes them (``SmokeSegDataset.__getitem__``:
        ImageNet standardisation, the ignore band as ``IGNORE_INDEX``); ``(x, y, group)`` with *return_group* (the
        dataset's ``return_group`` when ``None``)."""
        from .train_unet import SmokeSegDataset  # noqa: PLC0415

        x, y = SmokeSegDataset.__getitem__(self, index)
        if self.return_group if return_group is None else return_group:
            return x, y, self.group_of(index)
        return x, y

    def manifest(self) -> dict[str, Any]:
        idx = json.loads(self.index_path.read_text())
        kinds = [k for k in ALL_TILE_KINDS if k in P18_KINDS or self.frames[k]]
        out = {"index": str(self.index_path), "index_sha256": RP._sha256(self.index_path),
               "label_rule": idx.get("label_rule"), "split": self.split, "split_rule": idx.get("split"),
               "n8": idx.get("n8"),
               "kept": None if self.kept is None else len(self.kept),
               "frames": {k: len(self.frames[k]) for k in kinds},
               "sources": {k: len({f["source"] for f in self.frames[k]}) for k in kinds},
               "tiles": self.length, "alloc": self.alloc, "shares": self.shares, "resample": self.resample,
               "geometry": {"planned": [list(g) for g in GEOMETRY], "crop_jitter": self.jitter,
                            "epoch": self.epoch, "drawn": self.geometry_counts()},
               "pos_sampling": "source first (uniform over the sources), then frame (uniform inside the source)",
               "pos_source_frames": {s: len(v) for s, v in sorted(self.pos_by_source.items())},
               "pos_source_tiles": self.source_counts(),
               "pos_source_shares": {s: round(n / max(1, self.alloc.get("pos", 0)), 4)
                                     for s, n in self.source_counts().items()},
               "draws_per_frame": {k: round(n / max(1, len(self.frames[k])), 2)
                                   for k, n in self.alloc.items() if n},
               "n8r_draws_per_vehicle": {o: round(n / max(1, len(self.n8r_by_origin[o])), 2)
                                         for o, n in self.origin_counts().items()},
               "n8r_sampling": "origin first (uniform over the origins present), then vehicle (uniform inside)",
               "n8r_origin_vehicles": {o: len(v) for o, v in sorted(self.n8r_by_origin.items())},
               "n8r_origin_tiles": self.origin_counts(),
               "n8r_origin_shares": {o: round(n / max(1, self.alloc.get("n8r", 0)), 4)
                                     for o, n in self.origin_counts().items()},
               "base_index": idx.get("base_index"), "r6c": idx.get("r6c"),
               "r6c_sampling": "uniform over the fakes of the split (r6c and r6cc alike)",
               "enhance": self.do_enhance, "tile": P7_TILE}
        if idx.get("bprime") is not None or self.return_group:   # b' only: p7 / p8 / p18 manifests are unchanged
            out.update({
                "bprime": idx.get("bprime"), "p18_index": idx.get("p18_index"), "return_group": self.return_group,
                "groups": {"kinds": {GROUP_NAMES[g]: [k for k in KINDS if KIND_GROUP[k] == g]
                                     + [k for k in YT_LIKE if GROUP_FAMILY[TILE_KIND_GROUP[k]] == g and self.frames[k]]
                                     for g in GROUP_NAMES},
                           "tiles": self.group_counts()},
                "polarity": self.polarity_counts(),
                "twin_sampling": f"uniform over the twins of the split, then a twin-proposal box with p "
                                 f"{TWIN_PROPOSAL_SHARE} (the pair-exact box when the twin has none), else the "
                                 f"pair-exact box",
                "twin_draws": self.twin_draw_counts(),
                "anc_sampling": f"origin first ({ANCHOR_ORIGIN_SHARES}, renormalised over the origins present), then "
                                f"frame (uniform), then one of its crops (uniform)",
                "anc_origin_frames": {o: len(v) for o, v in sorted(self.anc_by_origin.items())},
                "anc_origin_tiles": self.anchor_origin_counts()})
        if idx.get("p21") is not None:   # p21 only: every earlier manifest is unchanged
            out.update({
                "p21": idx["p21"],
                "bprime_index": idx.get("bprime_index"),
                "yt_sampling": "channel first (uniform over the channels of the split), then frame (uniform inside "
                               "the channel); boxes: the DB-Net regions per GEOMETRY, else p21_fallback",
                "yt_channel_frames": {k: {s: len(v) for s, v in sorted(self.yt_by_source[k].items())}
                                      for k in YT_LIKE if k in P21_KINDS or self.frames[k]},
                "yt_channel_tiles": self.yt_channel_counts(),
                "up_only_kd_strict": [k for k in YT_LIKE if TILE_KIND_GROUP[k] == GROUP_POS_STRICT
                                      and (k in P21_KINDS or self.frames[k])]})
        if idx.get("p21a") is not None:   # A4 (p21KDa) only: the base choice, the anchors, the shares
            out["p21a"] = idx["p21a"]
        if idx.get("p22a") is not None:   # p22a only
            out["p22a"] = idx["p22a"]
        if idx.get("p22b") is not None:   # p22b only
            out["p22b"] = idx["p22b"]
        if idx.get("p22f") is not None:   # p22f only
            out["p22f"] = idx["p22f"]
        if idx.get("p23") is not None:   # p23 only
            out["p23"] = idx["p23"]
        return out

    @property
    def r6c_fakes(self) -> int:
        """Consensus fakes in the whole index (both splits; p18's minimum is on this number)."""
        return int((json.loads(self.index_path.read_text()).get("r6c") or {}).get("n_fakes", 0))


# --------------------------------------------------------------------------- #
# p8: N8, same-domain clean-vehicle hard negatives (prereg 2026-12-12-p8)
# --------------------------------------------------------------------------- #

N8_SCHEMA = "asg.p8_n8/1"
#: A clean frame within this many seconds of a smoke frame of the same video is out (both sides inclusive).
N8_WINDOW_S = 3.0
N8_MIN_CONF = 2
N8_SMOKE_VERDICTS = ("exhaust", "maybe", "other_smoke")
N8_QA_SCHEMA = "asg.p8_n8qa_key/1"
N8_QA_VERDICTS = ("clean", "smoke", "unsure")
N8_QA_TILES = 200
#: The prereg: more than this share of the QA tiles ``smoke`` -> drop their frames (+- N8_WINDOW_S), resample once.
N8_QA_MAX_SMOKE = 0.02
N8_DROPS_SCHEMA = "asg.p8_n8_drops/1"
N8_QA_SEED = 20261212


def screen_rows(spec: Mapping[str, Any], base: str | Path) -> list[dict[str, Any]]:
    """Every graded frame of one screen (the pool spec's format, :func:`real_plumes.pool_candidates`): ``screen``,
    ``sid``, ``ref`` (``<screen>:<sid>``), ``path``, ``sha256``, ``source`` (:func:`real_plumes.source_key` of the
    first set ``source_fields``), ``t`` (``time_field``, s; None when unset) and per grader ``verdicts``,
    ``confs``, ``real_photo``."""
    base = Path(base)
    name = str(spec["name"])
    key = RP._load_items(RP._resolve(base, spec["map"]))
    grades: dict[str, list[Mapping[str, Any]]] = {}
    for gp in spec.get("grades", []):
        for sid, g in RP._load_items(RP._resolve(base, gp)).items():
            grades.setdefault(sid, []).append(g)
    manifest: dict[str, Mapping[str, Any]] = {}
    if spec.get("manifest"):
        mk = spec.get("manifest_key", "id")
        for line in RP._resolve(base, spec["manifest"]).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                manifest[str(r[mk])] = r
    root = RP._resolve(base, spec.get("root", "."))
    first = next(iter(key.values()), {})
    rel_field = spec.get("rel_field") or ("file" if "file" in first else ("rel" if "rel" in first else None))
    template = spec.get("frame_template")
    fields = list(spec.get("source_fields") or ["source_id"])
    tfield = spec.get("time_field", "frame_time")
    out = []
    for sid in sorted(grades):
        if sid not in key:
            raise ValueError(f"{name}: graded id {sid} is not in the screen's map")
        it = key[sid]
        rec = {**manifest.get(str(it.get("id")), {}), **it}
        src = next((RP.source_key(rec[f]) for f in fields if rec.get(f)), None)
        t = rec.get(tfield)
        path = root / template.format(sid=sid) if template else root / str(rec[rel_field])
        gs = grades[sid]
        out.append({"screen": name, "sid": sid, "ref": f"{name}:{sid}", "path": str(path),
                    "sha256": it.get("sha256"), "source": src, "t": None if t is None else float(t),
                    "verdicts": [str(g.get("verdict") or "") for g in gs],
                    "confs": [int(g.get("conf") or 0) for g in gs], "real_photo": [g.get("real_photo") for g in gs]})
    return out


def select_n8(spec_path: str | Path, out_path: str | Path) -> dict[str, Any]:
    """N8 (p8 prereg + amendment 1): the frames of ``spec["screen"]`` (xscreen) every grader graded ``none`` at
    conf >= ``min_conf`` and not ``real_photo`` false, except (a) a frame within ``window_s`` (both sides inclusive) of a frame graded ``exhaust`` /
    ``maybe`` / ``other_smoke`` by any grader of the same video, in this screen or a ``context_screens`` one (s2
    frames of the same videos), and (b) every frame of a source excluded by rulings 82 / 82b / 82c (the plume-box
    frames of ``EXCLUDED_PIDS`` and of labels.json's ``excluded``, their sources from ``plumebox_keys``).  The
    split is :func:`p7_split` of the source (the p7 positives' split).  Written once (refuses an existing file:
    :func:`annotate_n8` adds to it)."""
    spec_path, out_path = Path(spec_path), Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists (it may hold annotations): write a new file")
    spec = json.loads(spec_path.read_text())
    base = spec_path.parent
    window = float(spec.get("window_s", N8_WINDOW_S))
    min_conf = int(spec.get("min_conf", N8_MIN_CONF))
    screen = screen_rows(spec["screen"], base)
    context = list(screen)
    for cs in spec.get("context_screens", []):
        context += screen_rows(cs, base)
    smoke: dict[str, list[tuple[float, str]]] = {}
    for r in context:
        if r["source"] and r["t"] is not None and any(v in N8_SMOKE_VERDICTS for v in r["verdicts"]):
            smoke.setdefault(r["source"], []).append((r["t"], r["ref"]))
    keys: dict[str, Mapping[str, Any]] = {}
    for kp in spec.get("plumebox_keys", []):
        keys.update(json.loads(RP._resolve(base, kp).read_text())["items"])
    excluded = dict(EXCLUDED_PIDS)
    if spec.get("labels"):
        excluded.update(json.loads((RP._resolve(base, spec["labels"]) / "labels.json").read_text())
                        .get("excluded", {}))
    ex_src: dict[str, list[str]] = {}
    for pid in sorted(excluded):
        if pid not in keys:
            raise ValueError(f"excluded {pid} is in none of the plume-box keys")
        ex_src.setdefault(str(keys[pid]["source"]), []).append(pid)
    counts: Counter = Counter()
    frames = []
    for r in screen:
        if not r["verdicts"] or any(v != "none" for v in r["verdicts"]):
            counts["not_none"] += 1
            continue
        if min(r["confs"]) < min_conf:
            counts["conf_under_min"] += 1
            continue
        if r["source"] is None or r["t"] is None:
            raise ValueError(f"{r['ref']}: no source or time")
        if r["source"] in ex_src:
            counts["excluded_source"] += 1
            continue
        if any(v is False for v in r["real_photo"]):   # amendment 1
            counts["real_photo_false"] += 1
            continue
        near = [ref for t, ref in smoke.get(r["source"], []) if abs(t - r["t"]) <= window]
        if near:
            counts["near_smoke"] += 1
            counts["near_smoke_only_other_screens"] += int(all(not n.startswith(f"{r['screen']}:") for n in near))
            continue
        if r["sha256"] and RP._sha256(Path(r["path"])) != r["sha256"]:
            raise ValueError(f"{r['ref']} differs from its recorded sha256")
        counts["n8"] += 1
        frames.append({"id": r["ref"], "ref": r["ref"], "path": r["path"], "sha256": r["sha256"],
                       "source": r["source"], "t": r["t"], "split": p7_split(r["source"]), "conf": min(r["confs"])})
    by_source: dict[str, dict[str, Any]] = {}
    for f in frames:
        b = by_source.setdefault(f["source"], {"split": f["split"], "frames": 0})
        b["frames"] += 1
    by_split = {sp: {"frames": sum(b["frames"] for b in by_source.values() if b["split"] == sp),
                     "sources": sum(1 for b in by_source.values() if b["split"] == sp)} for sp in ("train", "val")}
    doc = {"schema": N8_SCHEMA, "spec": str(spec_path.resolve()), "spec_sha256": RP._sha256(spec_path),
           "rule": {"verdict": "none (every grader)", "min_conf": min_conf, "window_s": window,
                    "real_photo": "not false (amendment 1)",
                    "smoke_verdicts": list(N8_SMOKE_VERDICTS),
                    "context_screens": [str(c["name"]) for c in spec.get("context_screens", [])],
                    "split": "p7_split(source)"},
           "excluded_sources": ex_src, "counts": dict(counts), "by_split": by_split,
           "by_source": dict(sorted(by_source.items(), key=lambda kv: -kv[1]["frames"])), "frames": frames}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=1))
    return {k: v for k, v in doc.items() if k not in ("frames", "by_source")}


def annotate_n8(n8_path: str | Path, probe_path: str | Path, grids_dir: str | Path, *, device: str | None = None,
                detect_fn: Any = None, view_fn: Any = None) -> dict[str, Any]:
    """Vehicle detections (the product's VehicleDetector on the ``enhance()``d frame, as the composite cache's
    rows) with each detection's view probabilities (``VehicleViewProbe``, the cache's ``vehicle_probe.npz``), and
    the DB-Net grids, for every N8 frame not yet annotated; written into the N8 file."""
    n8_path = Path(n8_path)
    doc = json.loads(n8_path.read_text())
    if doc.get("schema") != N8_SCHEMA:
        raise ValueError(f"{n8_path}: not an N8 file")
    todo = [f for f in doc["frames"] if "detections" not in f]
    if todo:
        if detect_fn is None:
            from .composite_dataset import _product_detect_fn  # noqa: PLC0415

            detect_fn = _product_detect_fn(device)
        if view_fn is None:
            from .composite_dataset import VehicleViewProbe  # noqa: PLC0415

            view_fn = VehicleViewProbe(probe_path, device)
    for f in todo:
        img = cv2.imread(f["path"], cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"{f['ref']} unreadable")
        dets = [dict(d) for d in detect_fn(img)]
        if dets:
            for d, pv in zip(dets, view_fn(img, [d["bbox"] for d in dets])):
                d["p_view"] = [float(v) for v in pv]
        f["detections"], f["shape"] = dets, [int(img.shape[0]), int(img.shape[1])]
    doc["annotation"] = {"detector": "product VehicleDetector on enhance(frame) (composite cache rows)",
                         "view_probe": str(Path(probe_path).resolve()),
                         "view_probe_sha256": RP._sha256(Path(probe_path))}
    n8_path.write_text(json.dumps(doc, indent=1))
    grids = dbnet_grids(doc["frames"], grids_dir, device=device)
    views = Counter(int(np.argmax(d["p_view"])) if d.get("p_view") else -1
                    for f in doc["frames"] for d in f["detections"])
    return {"frames": len(doc["frames"]), "annotated_now": len(todo),
            "with_vehicles": sum(1 for f in doc["frames"] if f["detections"]),
            "detections_by_view": {("r", "L", "R", "n")[k] if k >= 0 else "none": n for k, n in sorted(views.items())},
            "grids": grids}


N8_README = """{name}: {n} tiles {first}-{last}, 20 per sheet (sheet_NN.jpg), ids only.  Sheet set: {sheet_set}

Every tile is a crop of a real frame that a screen grader marked as having NO smoke: either where the smoke detector
proposes a region near a vehicle, or the rear of a vehicle (bumper, tailpipe area, the road just behind) at several
zoom levels.  The model will be taught these crops are NOT smoke.  Each id shows the same crop twice: LEFT as it is
in the frame; RIGHT as the model sees it (contrast-enhanced, squeezed to a square).  Judge what is inside the crop:
  "clean"   no smoke, exhaust plume, vapour or haze coming from a vehicle anywhere in the crop;
  "smoke"   some smoke / exhaust / vapour is visible in the crop, even faint or small;
  "unsure"  cannot tell (too dark, too blurred, too small).
For every "unsure" also say whether the doubtful patch is on or next to a vehicle (its body, wheels, bumper, the road
just behind it): "near_vehicle": true or false (left out = true).
Answer file: _grader/{answer_dir}/{stem}_<grader>.json, every id once, with this sheet set, e.g.
  {{"grader": "A", "sheet_set": "{sheet_set}", "items": {{"{first}": {{"verdict": "clean", "note": ""}},
    "<id>": {{"verdict": "unsure", "near_vehicle": true, "note": "grey patch under the bumper"}}, ...}}}}
note: optional, short (e.g. "grey haze top left", "dust, not exhaust").
"""


def _qa_cell(raw: np.ndarray, tile: np.ndarray, nid: str, side: int = 224) -> np.ndarray:
    h, w = raw.shape[:2]
    s = side / float(max(h, w))
    r = cv2.resize(raw, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    left = np.full((side, side, 3), 96, np.uint8)
    oy, ox = (side - r.shape[0]) // 2, (side - r.shape[1]) // 2
    left[oy:oy + r.shape[0], ox:ox + r.shape[1]] = r
    right = cv2.resize(tile, (side, side), interpolation=cv2.INTER_AREA)
    cell = np.full((side + 26, 2 * side + 6, 3), 255, np.uint8)
    cell[26:, :side], cell[26:, side + 6:] = left, right
    cv2.putText(cell, nid, (4, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return cell


#: Amendment 1: the QA sample is half N8-region, half N8-rear tiles.
N8_QA_SHARES = {"n8": 0.5, "n8r": 0.5}


def make_n8_qa(index_path: str | Path, sheets_dir: str | Path, key_path: str | Path, *, n: int = N8_QA_TILES,
               first: int = 0, seed: int = N8_QA_SEED, answer_dir: str = "r8", stem: str = "n8qa",
               name: str = "N8 QA round 1", shares: Mapping[str, float] = N8_QA_SHARES) -> dict[str, Any]:
    """Contact sheets of *n* random N8 tiles of an index (both splits; *shares* of N8-region and N8-rear; drawn as
    training draws them, crop jitter, no flip shown) and their key (``n_NNN`` -> kind, frame, source, time, crop).
    Each round gets a ``sheet_set`` token (a hash of its tiles) that its answers must carry, so answers to other
    sheets never match.  A second round (the prereg's resample) continues the ids in the same key from an index
    built with the first round's drops."""
    sheets_dir, key_path = Path(sheets_dir), Path(key_path)
    ds = RealFrameTiles(index_path, "all", shares, n, seed + first, resample=False)
    key = json.loads(key_path.read_text()) if key_path.is_file() else {
        "schema": N8_QA_SCHEMA, "what": "N8 tile QA (p8 prereg): id -> tile.  Builder key; never shown to the grader.",
        "rounds": [], "items": {}}
    if key.get("schema") != N8_QA_SCHEMA:
        raise ValueError(f"{key_path} is not an N8 QA key ({key.get('schema')})")
    taken = {int(k[2:]) for k in key["items"]}
    if taken and first <= max(taken):
        raise ValueError(f"ids from n_{first:03d} overlap {key_path.name} (last n_{max(taken):03d})")
    sheets_dir.mkdir(parents=True, exist_ok=True)
    cells, ids = [], []
    for i in range(n):
        kind, fi, (x0, y0, x1, y1), _flip, geom = ds._plan[i]
        f = ds.frames[kind][fi]
        img = cv2.imread(f["path"], cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"{f['id']} unreadable")
        from ..preprocess import enhance  # noqa: PLC0415

        nid = f"n_{first + i:03d}"
        cells.append(_qa_cell(img[y0:y1, x0:x1], to_tile(enhance(img)[y0:y1, x0:x1]), nid))
        ids.append(nid)
        key["items"][nid] = {"kind": kind, "frame": str(f["id"]).split("#")[0], "entry": f["id"],
                             "origin": f.get("origin", "n8"), "source": f["source"], "t": f.get("t"),
                             "split": f["split"], "crop": [x0, y0, x1, y1], "geometry": geom,
                             "round": len(key["rounds"]) + 1, "sheet": f"sheet_{(first + i) // 20:02d}.jpg"}
    token = hashlib.sha256(json.dumps({k: key["items"][k] for k in ids}, sort_keys=True).encode()).hexdigest()[:12]
    for s0 in range(0, n, 20):
        rows = []
        for r0 in range(s0, min(n, s0 + 20), 4):
            row = cells[r0:r0 + 4]
            row += [np.full_like(cells[0], 255)] * (4 - len(row))
            rows.append(np.hstack([np.pad(c, ((0, 8), (0, 12), (0, 0)), constant_values=255) for c in row]))
        sheet = np.vstack(rows)
        head = np.full((34, sheet.shape[1], 3), 255, np.uint8)
        cv2.putText(head, f"{name}   sheet set {token}   {ids[s0]}-{ids[min(n, s0 + 20) - 1]}", (6, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        sheet = np.vstack([head, sheet])
        cv2.imwrite(str(sheets_dir / f"sheet_{(first + s0) // 20:02d}.jpg"), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    idx = json.loads(Path(index_path).read_text())
    key["rounds"].append({"first": ids[0], "last": ids[-1], "n": n, "seed": seed + first, "sheet_set": token,
                          "shares": dict(shares),
                          "index": str(Path(index_path).resolve()), "index_sha256": RP._sha256(Path(index_path)),
                          "n8": idx.get("n8"), "answers": f"_grader/{answer_dir}/{stem}_<grader>.json"})
    (sheets_dir / f"README_{ids[0]}.txt").write_text(N8_README.format(
        name=name, n=n, first=ids[0], last=ids[-1], answer_dir=answer_dir, stem=stem, sheet_set=token))
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(key, indent=1))
    cur = [key["items"][i] for i in ids]
    return {"tiles": n, "first": ids[0], "last": ids[-1], "dir": str(sheets_dir), "sheet_set": token,
            "kinds": dict(Counter(v["kind"] for v in cur)),
            "geometry": dict(Counter(v["geometry"] for v in cur)),
            "origin": dict(Counter(v["origin"] for v in cur)),
            "split": dict(Counter(f"{v['kind']}:{v['split']}" for v in cur)),
            "frames": len({key["items"][i]["frame"] for i in ids}), "sources": len({key["items"][i]["source"] for i in ids})}


class N8QAError(RuntimeError):
    """The N8 QA is incomplete, or its smoke rule stops the run."""


#: p8 amendment 3: a rulings file (gate side) lists QA tiles whose frames are dropped before round 2, per rule, with
#: a scope: ``frame`` (the tile's frame), ``frame_window`` (a video frame: its video's N8 frames within
#: ``N8_WINDOW_S``; a bgx frame: itself), ``source`` (every N8 frame and N8-rear vehicle of the tile's source).
N8_RULINGS_SCHEMA = "asg.p8_n8_rulings/1"
N8_DROP_SCOPES = ("frame", "frame_window", "source")


def _n8_tile_drop(item: Mapping[str, Any], scope: str, n8_frames: Sequence[Mapping[str, Any]]
                  ) -> tuple[set[str], set[str]]:
    """(frames, sources) a QA tile drops under *scope*.  A bgx frame (an N8-rear tile's frame outside the N8 file)
    has no video time: ``frame_window`` drops the frame itself.  Dropped frames and sources leave N8-region, N8-rear
    and the bgx kind (ruling 83b)."""
    if scope not in N8_DROP_SCOPES:
        raise ValueError(f"drop scope {scope!r} not in {N8_DROP_SCOPES}")
    if scope == "source":
        return set(), {str(item["source"])}
    fid = str(item["frame"])
    f = next((g for g in n8_frames if g["id"] == fid), None)
    if f is None or scope == "frame":
        return {fid}, set()
    return {g["id"] for g in n8_frames
            if g["source"] == f["source"] and abs(float(g["t"]) - float(f["t"])) <= N8_WINDOW_S}, set()


def n8_drops(qa_key_path: str | Path, answer_paths: Sequence[str | Path], n8_path: str | Path,
             out_path: str | Path, rulings_path: str | Path | None = None) -> dict[str, Any]:
    """The prereg's N8 smoke rule over the QA answers (every tile of every round answered by at least one grader;
    a tile is ``smoke`` when any grader says so).  Round 1 at most ``N8_QA_MAX_SMOKE`` smoke: ``pass``, nothing
    dropped.  Over it: every smoke tile's frame and the N8 frames of its video within ``N8_WINDOW_S`` are dropped
    (a bgx frame: itself), with the drops of *rulings_path* (amendment 3: per rule, tiles and a scope -- see
    :data:`N8_DROP_SCOPES`; its ``round1_smoke`` must equal the answers' smoke tiles), and the prereg resamples
    once -- ``resample`` (a round-2 sheet from an index without the drops is needed; :class:`N8QAError`) until
    round 2 is answered in full: ``pass_after_resample`` when its smoke share is at most the limit (its smoke tiles
    are dropped as round 1's, its ``unsure`` tiles near a vehicle -- ``near_vehicle`` not false -- at frame level),
    else ``fail_after_resample`` (stop p8).  The drops file is written in every case (it is the input of the
    round-2 index); raises :class:`N8QAError` unless the status passes."""
    key = json.loads(Path(qa_key_path).read_text())
    items, rounds = key["items"], key["rounds"]
    verdicts: dict[str, list[str]] = {}
    near: dict[str, bool] = {}
    sets = {rd["sheet_set"]: r for r, rd in enumerate(rounds, 1)}
    for p in answer_paths:
        d = json.loads(Path(p).read_text())
        if d.get("sheet_set") not in sets:
            raise ValueError(f"{Path(p).name}: sheet_set {d.get('sheet_set')!r} is not a round of {Path(qa_key_path).name}"
                             " (answers to other sheets)")
        for nid, a in d.get("items", {}).items():
            if nid not in items or items[nid]["round"] != sets[d["sheet_set"]]:
                raise ValueError(f"{Path(p).name}: id {nid} is not in its sheet set")
            v = str(a.get("verdict", "")).strip().lower()
            if v not in N8_QA_VERDICTS:
                raise ValueError(f"{Path(p).name}: {nid} verdict {a.get('verdict')!r} not in {N8_QA_VERDICTS}")
            nv = a.get("near_vehicle", True)
            if not isinstance(nv, bool):
                raise ValueError(f"{Path(p).name}: {nid} near_vehicle {nv!r} is not true / false")
            verdicts.setdefault(nid, []).append(v)
            if v == "unsure":
                near[nid] = near.get(nid, False) or nv
    rulings = json.loads(Path(rulings_path).read_text()) if rulings_path else None
    if rulings is not None:
        if rulings.get("schema") != N8_RULINGS_SCHEMA:
            raise ValueError(f"{rulings_path}: not an N8 rulings file ({rulings.get('schema')})")
        for rule in rulings["drops"]:
            bad = [t for t in rule["tiles"] if t not in items]
            if bad or rule["scope"] not in N8_DROP_SCOPES:
                raise ValueError(f"{rulings_path}: rule {rule['rule']}: tiles {bad} not in the key or scope "
                                 f"{rule['scope']!r} unknown")
    n8 = json.loads(Path(n8_path).read_text())
    res: dict[str, Any] = {"schema": N8_DROPS_SCHEMA, "rule": f"smoke share > {N8_QA_MAX_SMOKE}: drop each smoke "
                           f"tile's frame and its video's N8 frames within {N8_WINDOW_S} s, resample once",
                           "n8_sha256": RP._sha256(Path(n8_path)),
                           "answers": [{"file": Path(a).name, "sha256": RP._sha256(Path(a))} for a in answer_paths],
                           "rulings": ({"file": Path(rulings_path).name, "sha256": RP._sha256(Path(rulings_path)),
                                        "what": rulings.get("what")} if rulings is not None else None),
                           "rounds": [], "by_rule": [], "frames": [], "sources": []}
    drops: set[str] = set()
    sources: set[str] = set()

    def drop(rule: str, scope: str, tiles: Sequence[str]) -> None:
        fr, so = set(), set()
        for t in tiles:
            a, b = _n8_tile_drop(items[t], scope, n8["frames"])
            fr |= a
            so |= b
        drops.update(fr)
        sources.update(so)
        res["by_rule"].append({"rule": rule, "scope": scope, "tiles": sorted(tiles), "frames": sorted(fr),
                               "sources": sorted(so)})

    status = "pass"
    for r, rd in enumerate(rounds, 1):
        ids = [k for k, v in items.items() if v["round"] == r]
        missing = [k for k in ids if not verdicts.get(k)]
        if missing and r == 1:
            raise N8QAError(f"{len(missing)} round-1 N8 QA tiles have no answer (e.g. {sorted(missing)[:3]})")
        if missing:
            status = "resample"
            res["rounds"].append({"round": r, "tiles": len(ids), "answered": len(ids) - len(missing)})
            break
        smoke_ids = sorted(k for k in ids if "smoke" in verdicts[k])
        share = len(smoke_ids) / max(1, len(ids))
        res["rounds"].append({"round": r, "tiles": len(ids), "smoke": len(smoke_ids), "share": round(share, 4),
                              "verdicts": dict(Counter(v for k in ids for v in verdicts[k])), "smoke_tiles": smoke_ids})
        if r == 1:
            if share <= N8_QA_MAX_SMOKE:
                break
            drop("round 1 smoke", "frame_window", smoke_ids)
            if rulings is not None:
                listed = sorted(rulings.get("round1_smoke", []))
                if listed != smoke_ids:
                    raise ValueError(f"{rulings_path}: round1_smoke {listed} differs from the answers' {smoke_ids}")
                for rule in rulings["drops"]:
                    drop(rule["rule"], rule["scope"], rule["tiles"])
            status = "resample"
        else:
            status = "pass_after_resample" if share <= N8_QA_MAX_SMOKE else "fail_after_resample"
            if status == "pass_after_resample":
                drop(f"round {r} smoke", "frame_window", smoke_ids)
                drop(f"round {r} unsure near a vehicle", "frame",
                     sorted(k for k in ids if "smoke" not in verdicts[k] and near.get(k, False)))
            break
    res.update(status=status, frames=sorted(drops), sources=sorted(sources), n_dropped=len(drops),
               n_sources=len(sources))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=1))
    out = {k: v for k, v in res.items() if k not in ("frames", "answers", "by_rule")}
    out["by_rule"] = [{k: (len(v) if isinstance(v, list) else v) for k, v in b.items()} for b in res["by_rule"]]
    if status not in ("pass", "pass_after_resample"):
        raise N8QAError(f"N8 QA status {status}: " + ("answer the round-2 (resample) sheet in full"
                                                       if status == "resample"
                                                       else "round 2 is still over the smoke limit -- stop p8"))
    return out


# --------------------------------------------------------------------------- #
# p18: r6c 3D synthetic plumes and their clean backgrounds (prereg 2026-12-13-p18)
# --------------------------------------------------------------------------- #

#: Labels from a fake's visible plume alpha (``fakes/alpha/<id>.png``: uint8 = round(alpha x 255), aligned to the
#: fake's frame): smoke where alpha >= R6C_SMOKE_ALPHA; ignored (out of the loss) where R6C_IGNORE_ALPHA <= alpha <
#: R6C_SMOKE_ALPHA; 0 elsewhere.
R6C_SMOKE_ALPHA = 0.10
R6C_IGNORE_ALPHA = 0.03
#: The prereg's minimum: train only with at least this many consensus fakes (no exception but train_unet's
#: --p18-test-mode, which refuses to write under a p18/models folder).
P18_MIN_FAKES = 100
#: The prereg's alignment check before any training: the labels of this many random fakes over their frames.
R6C_QA_FAKES, R6C_QA_SEED = 20, 20261213
R6C_SCHEMA = "asg.p18_r6c/1"
R6C_VEHICLE_FIELDS = ("vid", "key", "rel", "path", "group", "dataset", "sha256", "shape", "box", "view",
                      "vehicle_type")
#: In a grids folder: the sha256 of the fake frame every r6c grid was computed on (a grid of another frame of the
#: same id -- e.g. a dry run's -- is refused).  The final run uses a fresh grids folder (p18/data/dbnet).
R6C_GRID_RECORD = "r6c_grid_frames.json"
#: Prereg amendment 1 (A1.2, A1.3): the gates a p18 training run needs, in its index's folder, made for that index
#: (their ``index_sha256``): G7 with 0 hits (p18.py g7), G7b with 0 matches (p18.py g7b, after any rebuild with
#: --drop-ids) and the 20-fake label-overlay sheet (``real_frames r6c qa``, its json beside it).
P18_GATE_FILES = {"g7": "g7_r6c.json", "g7b": "g7b_sealed.json", "qa": "qa_overlay.jpg"}


class P18GateError(RuntimeError):
    """A p18 pre-training gate (G7, G7b, the QA sheet) is missing, failed, or was made for another index."""


def alpha_label(alpha: np.ndarray) -> np.ndarray:
    """p18's label of a fake (uint8: ``MASK_SMOKE`` / ``MASK_IGNORE`` / 0) from its visible plume alpha: a uint8
    array is alpha x 255 (as the fakes store it), any other dtype alpha in [0, 1]."""
    a = np.asarray(alpha)
    a = a.astype(np.float32) / 255.0 if a.dtype == np.uint8 else a.astype(np.float32)
    out = np.zeros(a.shape, np.uint8)
    out[a >= R6C_IGNORE_ALPHA] = MASK_IGNORE
    out[a >= R6C_SMOKE_ALPHA] = MASK_SMOKE
    return out


def read_alpha(path: str | Path, shape: Sequence[int] | None = None) -> np.ndarray:
    """A fake's stored alpha (single-channel uint8), checked against the frame's *shape*."""
    a = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if a is None or a.ndim != 2 or a.dtype != np.uint8:
        raise OSError(f"{path}: not a single-channel uint8 alpha")
    if shape is not None and list(a.shape) != [int(shape[0]), int(shape[1])]:
        raise OSError(f"{path}: alpha {list(a.shape)} is not aligned to a {list(shape)} frame")
    return a


def plume_boxes(smoke: np.ndarray, vehicle_w: float) -> dict[str, list[list[int]]]:
    """p18's fallback crops of a fake with no DB-Net region holding smoke: per N8-rear scale (``REAR_SCALES``) one
    box of side ``scale x the vehicle's width`` and aspect ``REAR_ASPECT`` (as :func:`rear_zone_boxes`), centred on
    the plume -- the centre of the bounding box of its smoke-labelled pixels; moved inside the frame; a box under
    ``MIN_CROP_PX`` is left out.  ``{}`` when *smoke* is empty."""
    h, w = smoke.shape[:2]
    ys, xs = np.nonzero(smoke)
    if not len(xs):
        return {}
    cx, cy = (int(xs.min()) + int(xs.max()) + 1) / 2.0, (int(ys.min()) + int(ys.max()) + 1) / 2.0
    vw = max(1.0, float(vehicle_w))
    out: dict[str, list[list[int]]] = {}
    for sc in REAR_SCALES:
        side = sc * vw
        cw, ch = min(float(w), side * math.sqrt(REAR_ASPECT)), min(float(h), side / math.sqrt(REAR_ASPECT))
        if cw < MIN_CROP_PX or ch < MIN_CROP_PX:
            continue
        x0 = int(round(min(max(0.0, cx - cw / 2.0), w - cw)))
        y0 = int(round(min(max(0.0, cy - ch / 2.0), h - ch)))
        out[f"s{sc:g}"] = [[x0, y0, min(w, x0 + int(round(cw))), min(h, y0 + int(round(ch)))]]
    return out


def r6c_regions(grid: np.ndarray, shape: Sequence[int], smoke: np.ndarray) -> dict[str, list[list[int]]]:
    """A fake's crop boxes per geometry: the DB-Net regions (:func:`frame_regions`, ``MIN_BLOCKS``) on the fake
    frame whose blocks hold at least one smoke-labelled pixel (as p7's positives: regions over the plume)."""
    return {tag: _box_list(b for b, inside, _r in frame_regions(grid, shape, thr)
                           if smoke[b[1]:b[3], b[0]:b[2]][inside].any())
            for tag, thr, _share in GEOMETRY}


def _pass_ids(path: str | Path) -> list[str]:
    d = json.loads(Path(path).read_text())
    ids = (d.get("ids") if "ids" in d else d.get("kept")) if isinstance(d, dict) else d   # p22: kept.json
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError(f"{path}: not a list of fake ids (or {{\"ids\": [...]}})")
    return ids


def load_r6c(fakes_paths: Sequence[str | Path], pass_paths: Sequence[str | Path]
             ) -> tuple[dict[str, tuple[dict[str, Any], Path]], list[str], dict[str, Any]]:
    """The fakes of every manifest (``{id: (record, the manifest's folder)}``; frames and alphas are
    ``<folder>/frames/<id>.jpg`` and ``<folder>/alpha/<id>.png``), the consensus-pass ids (sorted, every one in a
    manifest) and the files' provenance.  An id in two manifests raises."""
    fakes: dict[str, tuple[dict[str, Any], Path]] = {}
    meta: dict[str, Any] = {"manifests": [], "passed": []}
    for p in fakes_paths:
        p = Path(p)
        rows = json.loads(p.read_text())["fakes"]
        for r in rows:
            if r["id"] in fakes:
                raise ValueError(f"fake {r['id']} is in two manifests ({p.name})")
            fakes[r["id"]] = (r, p.resolve().parent)
        meta["manifests"].append({"file": str(p.resolve()), "sha256": RP._sha256(p), "fakes": len(rows)})
    passed: set[str] = set()
    for p in pass_paths:
        ids = _pass_ids(p)
        passed |= set(ids)
        meta["passed"].append({"file": str(Path(p).resolve()), "sha256": RP._sha256(Path(p)), "ids": len(ids)})
    unknown = sorted(passed - set(fakes))
    if unknown:
        raise ValueError(f"{len(unknown)} consensus-pass ids are in no fakes manifest (e.g. {unknown[:3]})")
    return fakes, sorted(passed), meta


def load_drop_ids(path: str | Path) -> dict[str, Any]:
    """Fakes to leave out of a p18 index (A1.2: matched to a sealed item): a G7b result (``drop_ids``, ``matched``)
    or a list of ids; with the file's provenance."""
    d = json.loads(Path(path).read_text())
    ids = d.get("drop_ids") if isinstance(d, dict) else d
    if not isinstance(ids, list) or not all(isinstance(i, str) for i in ids):
        raise ValueError(f"{path}: not a G7b result (drop_ids) or a list of fake ids")
    return {"file": str(Path(path).resolve()), "sha256": RP._sha256(Path(path)), "ids": sorted(set(ids)),
            "index_sha256": d.get("index_sha256") if isinstance(d, dict) else None,
            "reasons": {i: (d.get("matched") or {}).get(i) for i in sorted(set(ids))} if isinstance(d, dict) else {}}


def _grid_provenance(grids_dir: Path, frames: Mapping[str, Path]) -> dict[str, str]:
    """``{ref: frame sha256}`` of *frames* (ref -> fake frame); refuses a grid already in *grids_dir* that was not
    recorded for this very frame (``R6C_GRID_RECORD``)."""
    rec_p = Path(grids_dir) / R6C_GRID_RECORD
    rec = json.loads(rec_p.read_text()) if rec_p.is_file() else {}
    shas = {ref: RP._sha256(p) for ref, p in frames.items()}
    stale = [ref for ref in frames
             if (Path(grids_dir) / f"{_key_name(ref)}.npz").is_file() and rec.get(ref) != shas[ref]]
    if stale:
        raise ValueError(f"{len(stale)} DB-Net grids in {grids_dir} were not made on these fake frames (e.g. "
                         f"{stale[:3]}): use a fresh grids folder")
    return shas


def p18_gates(index_path: str | Path) -> dict[str, Any]:
    """Prereg amendment 1: the pre-training gates of a p18 index, from its folder (``P18_GATE_FILES``) -- each made
    for this index (its ``index_sha256``): G7 passed with 0 hits; G7b with 0 matches (sealed-item matches dropped and
    the check rerun on the rebuilt index); the label-overlay sheet of ``min(R6C_QA_FAKES, fakes)`` fakes whose json
    records the sheet's sha256.  Raises :class:`P18GateError`; returns the gates' provenance."""
    ip = Path(index_path)
    sha = RP._sha256(ip)
    d = ip.parent
    n_fakes = int((json.loads(ip.read_text()).get("r6c") or {}).get("n_fakes", 0))
    errs: list[str] = []
    out: dict[str, Any] = {"index_sha256": sha}

    def load(name: str) -> dict[str, Any] | None:
        p = d / name
        if not p.is_file():
            errs.append(f"{name} missing")
            return None
        doc = json.loads(p.read_text())
        if doc.get("index_sha256") != sha:
            errs.append(f"{name} was made for another index ({str(doc.get('index_sha256'))[:12]})")
        out[name] = {"file": str(p.resolve()), "sha256": RP._sha256(p)}
        return doc

    g7 = load(P18_GATE_FILES["g7"])
    if g7 is not None and not (g7.get("pass") is True and g7.get("matches") == 0):
        errs.append(f"G7 did not pass with 0 hits ({g7.get('matches')} hits)")
    g7b = load(P18_GATE_FILES["g7b"])
    if g7b is not None and not (g7b.get("pass") is True and g7b.get("matches") == 0):
        errs.append(f"G7b found {g7b.get('matches')} fakes matching sealed items: rebuild the index with "
                    "--drop-ids and rerun G7 / G7b / QA")
    sheet = d / P18_GATE_FILES["qa"]
    qa = load(P18_GATE_FILES["qa"] + ".json")
    if qa is not None:
        if not sheet.is_file() or RP._sha256(sheet) != qa.get("sheet_sha256"):
            errs.append("the QA sheet is missing or differs from its json")
        elif qa.get("n") != min(R6C_QA_FAKES, n_fakes):
            errs.append(f"the QA sheet shows {qa.get('n')} fakes, not {min(R6C_QA_FAKES, n_fakes)}")
        else:
            out["qa_sheet"] = {"file": str(sheet.resolve()), "sha256": RP._sha256(sheet)}
    if errs:
        raise P18GateError(f"{ip.name}: " + "; ".join(errs))
    return out


def build_p18_index(base_index: str | Path, fakes_paths: Sequence[str | Path], pass_paths: Sequence[str | Path],
                    grids_dir: str | Path, out_path: str | Path, *, device: str | None = None,
                    verify_sha: bool = True, drop_path: str | Path | None = None) -> dict[str, Any]:
    """The p18 tile index (prereg 2026-12-13-p18): every frame of *base_index* (p8's index: pos, bgx, mined, n8, n8r
    exactly as p8B trained on them) plus, per consensus-pass fake (*pass_paths*, ids of *fakes_paths*):

    * ``r6c``: the fake frame; boxes = :func:`r6c_regions` per geometry (DB-Net Coarse2fine grids of the fake frames,
      computed into *grids_dir* as every index's grids are, :func:`dbnet_grids`); ``fallback`` = :func:`plume_boxes`
      when no region at either threshold holds smoke (else ``{}``); label = :func:`alpha_label` of its alpha;
    * ``r6cc``: the fake's background frame (``vehicle.path``, read as ``plume3d_kit.make_fake`` reads it: the frame
      as stored, the fake has its shape), the same ``boxes`` and ``fallback``; label all 0.

    Both carry the background's source key (:func:`negative_source` of ``vehicle.group``: the YouTube id, or the bgx
    source -- the key the base index's bgx negatives carry) and its :func:`p7_split`.  The fake, its alpha and its
    background must have one shape (and the background its recorded sha256).  A fake with no smoke-labelled pixel,
    or no crop, is left out (counted).  *drop_path* (prereg A1.2, :func:`load_drop_ids`): fakes matched to a sealed
    item, left out with their r6cc pair (ids and reasons recorded under ``r6c.dropped_sealed``).  Grids already in
    *grids_dir* must have been made on these very frames (``R6C_GRID_RECORD``)."""
    base_path = Path(base_index)
    base = json.loads(base_path.read_text())
    if base.get("schema") != P7_INDEX_SCHEMA:
        raise ValueError(f"{base_index}: not a p7 index ({base.get('schema')})")
    if base.get("r6c") or any(f["kind"] in ("r6c", "r6cc") for f in base["frames"]):
        raise ValueError(f"{base_index} already holds r6c tiles: give the p8 index")
    missing = [f["id"] for f in base["frames"]
               if not Path(f["path"]).is_file() or (f["kind"] == "pos" and not Path(f["mask"]).is_file())]
    if missing:
        raise OSError(f"{len(missing)} frames (or masks) of {base_path.name} are missing (e.g. {missing[:3]})")
    fakes, use, meta = load_r6c(fakes_paths, pass_paths)
    counts: Counter = Counter(r6c_manifest_fakes=len(fakes), r6c_pass_ids=len(use),
                              r6c_not_passed=len(fakes) - len(use))
    sealed = load_drop_ids(drop_path) if drop_path else None
    if sealed is not None:
        unknown = sorted(set(sealed["ids"]) - set(use))
        if unknown:
            raise ValueError(f"drop ids not among the consensus fakes: {unknown[:5]}")
        use = [fid for fid in use if fid not in set(sealed["ids"])]
        counts["r6c_dropped_sealed"] = len(sealed["ids"])
    frames_of = {f"r6c:{fid}": fakes[fid][1] / "frames" / f"{fid}.jpg" for fid in use}
    shas = _grid_provenance(Path(grids_dir), frames_of)
    dbnet_grids([{"ref": ref, "path": str(p)} for ref, p in frames_of.items()], grids_dir, device=device)
    rec_p = Path(grids_dir) / R6C_GRID_RECORD
    rec = json.loads(rec_p.read_text()) if rec_p.is_file() else {}
    rec.update(shas)
    rec_p.write_text(json.dumps(rec, indent=1, sort_keys=True))
    new: list[dict[str, Any]] = []
    dropped: dict[str, str] = {}
    fallback_ids: list[str] = []
    for fid in use:
        rec, folder = fakes[fid]
        v = rec["vehicle"]
        frame_p, alpha_p, bg_p = folder / "frames" / f"{fid}.jpg", folder / "alpha" / f"{fid}.png", Path(v["path"])
        img = cv2.imread(str(frame_p), cv2.IMREAD_COLOR)
        bg = cv2.imread(str(bg_p), cv2.IMREAD_COLOR)
        if img is None or bg is None:
            raise OSError(f"{fid}: fake frame or background unreadable")
        shape = tuple(int(s) for s in img.shape[:2])
        if tuple(bg.shape[:2]) != shape or (v.get("shape") and tuple(int(s) for s in v["shape"]) != shape):
            raise ValueError(f"{fid}: fake {shape} and background {tuple(bg.shape[:2])} / {v.get('shape')} differ")
        if verify_sha and v.get("sha256") and RP._sha256(bg_p) != v["sha256"]:
            raise ValueError(f"{fid}: background {v.get('key')} differs from its recorded sha256")
        lab = alpha_label(read_alpha(alpha_p, shape))
        smoke = lab == MASK_SMOKE
        if not smoke.any():
            dropped[fid] = "no pixel with alpha >= 0.10"
            counts["r6c_no_smoke_px"] += 1
            continue
        boxes = r6c_regions(load_grid(grids_dir, f"r6c:{fid}", shape), shape, smoke)
        fallback = {} if any(boxes.values()) else plume_boxes(smoke, float(v["box"][2]))
        if not any(boxes.values()) and not fallback:
            dropped[fid] = "no region with smoke and every plume-centred crop under MIN_CROP_PX"
            counts["r6c_no_crop"] += 1
            continue
        if fallback:
            fallback_ids.append(fid)
        src = negative_source(v.get("group") or v["key"])
        split = p7_split(src)
        veh = {k: v.get(k) for k in R6C_VEHICLE_FIELDS}

        def common() -> dict[str, Any]:   # one copy per entry: the same boxes, no shared lists
            return {"shape": list(shape), "source": src, "split": split,
                    "boxes": {t: [list(b) for b in bs] for t, bs in boxes.items()},
                    "fallback": {s: [list(b) for b in bs] for s, bs in fallback.items()}, "rear": []}

        new.append({"kind": "r6c", "id": fid, "ref": f"r6c:{fid}", "path": str(frame_p),
                    "sha256": shas[f"r6c:{fid}"], "alpha": str(alpha_p), "alpha_sha256": RP._sha256(alpha_p),
                    **common(), "background": str(bg_p), "vehicle": veh, "sim_id": rec.get("sim_id"),
                    "manifest": folder.name, "smoke_px": int(smoke.sum()),
                    "ignore_px": int((lab == MASK_IGNORE).sum())})
        new.append({"kind": "r6cc", "id": fid, "ref": str(v.get("key") or bg_p), "path": str(bg_p),
                    "sha256": v.get("sha256") or RP._sha256(bg_p), **common(), "fake": f"r6c:{fid}",
                    "vehicle": veh})
        counts["r6c"] += 1
        counts["r6cc"] += 1
        counts["r6c_fallback"] += int(bool(fallback))
        counts["r6c_no_0.7_region"] += int(not boxes["0.7"])
    frames = list(base["frames"]) + new
    by = Counter((f["kind"], f["split"]) for f in frames)
    r6 = [f for f in new if f["kind"] == "r6c"]
    meta.update(schema=R6C_SCHEMA, prereg="r4gates/plans/2026-12-13-p18-prereg.md", n_fakes=len(r6),
                label={"smoke_alpha": R6C_SMOKE_ALPHA, "ignore_alpha": R6C_IGNORE_ALPHA, "mask_smoke": MASK_SMOKE,
                       "mask_ignore": MASK_IGNORE, "alpha_encoding": "uint8 = round(alpha x 255)"},
                regions="DB-Net Coarse2fine regions (GEOMETRY, MIN_BLOCKS) on the fake frame with >= 1 smoke px "
                        "in their blocks",
                fallback={"scales": list(REAR_SCALES), "aspect": REAR_ASPECT, "side": "scale x vehicle box width",
                          "centre": "bbox centre of the fake's smoke-labelled pixels", "fakes": fallback_ids},
                split_key="negative_source(vehicle.group): the YouTube id, or the bgx source",
                dropped=dropped, grids=str(Path(grids_dir).resolve()),
                dropped_sealed=sealed, fakes_by_split=dict(Counter(f["split"] for f in r6)),
                sources_by_split={s: len({f["source"] for f in r6 if f["split"] == s}) for s in ("train", "val")},
                sims=len({f["sim_id"] for f in r6}))
    res = {k: v for k, v in base.items() if k not in ("frames", "counts", "by_kind_split", "sources")}
    res.update(base_index={"file": str(base_path.resolve()), "sha256": RP._sha256(base_path),
                           "frames": len(base["frames"]), "by_kind_split": base.get("by_kind_split")},
               r6c=meta, counts={**base.get("counts", {}), **dict(counts)},
               by_kind_split={f"{k}:{s}": n for (k, s), n in sorted(by.items())},
               sources={f"{k}:{s}": len({f['source'] for f in frames if f['kind'] == k and f['split'] == s})
                        for k, s in sorted(by)},
               frames=frames)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res))
    return {k: v for k, v in res.items() if k != "frames"}


def _first_box(f: Mapping[str, Any]) -> tuple[list[int], str]:
    for tag, _thr, _share in GEOMETRY:
        if f["boxes"].get(tag):
            return list(f["boxes"][tag][0]), tag
    sc = sorted(f["fallback"])[len(f["fallback"]) // 2]
    return list(f["fallback"][sc][0]), f"plume_{sc}"


def r6c_alignment(f: Mapping[str, Any]) -> dict[str, float]:
    """How the label sits on the fake: mean |L*(fake) - L*(background)| (OpenCV 0-255 scale) on the smoke-labelled
    pixels and on the pixels labelled 0 -- the plume changes the frame where the label says, and nowhere else but
    for JPEG noise, when the alpha is aligned."""
    img = cv2.imread(f["path"], cv2.IMREAD_COLOR)
    bg = cv2.imread(f["background"], cv2.IMREAD_COLOR)
    lab = alpha_label(read_alpha(f["alpha"], f["shape"]))
    d = np.abs(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
               - cv2.cvtColor(bg, cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32))
    smoke, clean = lab == MASK_SMOKE, lab == 0
    return {"dL_smoke": round(float(d[smoke].mean()), 2) if smoke.any() else 0.0,
            "dL_clean": round(float(d[clean].mean()), 2) if clean.any() else 0.0}


def make_r6c_qa(index_path: str | Path, out_path: str | Path, *, n: int = R6C_QA_FAKES,
                seed: int = R6C_QA_SEED, kind: str = "r6c") -> dict[str, Any]:
    """The prereg's alignment check before any training: *n* random fakes of a p18 index (seeded), one row each --
    the fake frame with its label's contours (GREEN smoke, YELLOW the ignore band's outer edge) and its first crop
    box (MAGENTA), that crop's r6c tile with the same contours, and the paired r6cc tile (the background, the same
    box).  Writes *out_path* (jpg) and ``<out_path>.json`` (the fakes shown, their boxes and :func:`r6c_alignment`
    over every fake of the index).  b': *kind* ``r6l`` / ``r6x`` makes the same sheet for that batch's fakes and
    their twins (its json records ``kind``); ``r6c`` (the default) is p18's sheet, unchanged."""
    if kind not in R6_POS:
        raise ValueError(f"kind must be one of {sorted(R6_POS)}, got {kind!r}")
    twin = TWIN_OF[kind]
    idx = json.loads(Path(index_path).read_text())
    r6 = sorted((f for f in idx["frames"] if f["kind"] == kind), key=lambda f: f["id"])
    pair = {f["id"]: f for f in idx["frames"] if f["kind"] == twin}
    if not r6:
        raise ValueError(f"{index_path}: no {kind} fakes")
    rng = np.random.default_rng(int(seed))
    pick = sorted(int(i) for i in rng.choice(len(r6), size=min(int(n), len(r6)), replace=False))
    vh, tile, gap, bar = 288, 256, 8, 24
    rows, shown = [], []
    for i in pick:
        f, c = r6[i], pair[r6[i]["id"]]
        if c["boxes"] != f["boxes"] or c["fallback"] != f["fallback"]:
            raise ValueError(f"{f['id']}: {kind} and {twin} boxes differ")
        img = cv2.imread(f["path"], cv2.IMREAD_COLOR)
        bg = cv2.imread(c["path"], cv2.IMREAD_COLOR)
        lab = alpha_label(read_alpha(f["alpha"], f["shape"]))
        (x0, y0, x1, y1), geom = _first_box(f)

        def contours(view: np.ndarray, m: np.ndarray, thick: int) -> np.ndarray:
            for sel, col in (((m > 0), (0, 220, 255)), ((m == MASK_SMOKE), (0, 255, 0))):
                cs, _ = cv2.findContours(sel.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(view, cs, -1, col, thick)
            return view

        s = vh / float(f["shape"][0])
        vw = int(round(f["shape"][1] * s))
        view = cv2.resize(img, (vw, vh), interpolation=cv2.INTER_AREA)
        contours(view, cv2.resize(lab, (vw, vh), interpolation=cv2.INTER_NEAREST), 1)
        cv2.rectangle(view, (int(x0 * s), int(y0 * s)), (int(x1 * s), int(y1 * s)), (255, 0, 255), 1)
        t6 = contours(to_tile(img[y0:y1, x0:x1], tile),
                      cv2.resize(lab[y0:y1, x0:x1], (tile, tile), interpolation=cv2.INTER_NEAREST), 2)
        tc = to_tile(bg[y0:y1, x0:x1], tile)
        al = r6c_alignment(f)
        row = np.full((bar + max(vh, tile), vw + tile * 2 + gap * 2, 3), 24, np.uint8)
        RP._label(row, f"{f['id']} {f['split']} {f['source'][:22]}  {geom}  dL smoke {al['dL_smoke']:.1f} / "
                       f"clean {al['dL_clean']:.1f}   | {kind} tile | {twin} tile", (4, bar - 7), 0.5)
        row[bar:bar + vh, :vw] = view
        row[bar:bar + tile, vw + gap:vw + gap + tile] = t6
        row[bar:bar + tile, vw + 2 * gap + tile:vw + 2 * gap + 2 * tile] = tc
        rows.append(row)
        shown.append({"id": f["id"], "box": [x0, y0, x1, y1], "geometry": geom, **al})
    cw = max(r.shape[1] for r in rows)
    cells = [np.pad(r, ((0, gap), (0, cw - r.shape[1] + gap), (0, 0)), constant_values=24) for r in rows]
    half = (len(cells) + 1) // 2
    cols = [np.vstack(cells[:half]), np.vstack(cells[half:]) if cells[half:] else None]
    if cols[1] is not None and cols[1].shape[0] < cols[0].shape[0]:
        cols[1] = np.pad(cols[1], ((0, cols[0].shape[0] - cols[1].shape[0]), (0, 0), (0, 0)), constant_values=24)
    sheet = np.hstack([c for c in cols if c is not None])
    head = np.full((34, sheet.shape[1], 3), 24, np.uint8)
    title = "p18" if kind == "r6c" else "b'"
    RP._label(head, f"{title} {kind} label alignment: {len(rows)} random fakes (seed {seed}) of {len(r6)}.  "
                    f"GREEN = smoke (alpha >= {R6C_SMOKE_ALPHA}), YELLOW = edge of the ignore band (alpha >= {R6C_IGNORE_ALPHA}), "
                    "MAGENTA = the crop", (6, 23), 0.6)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([head, sheet]), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    every = {f["id"]: r6c_alignment(f) for f in r6}
    doc = {"index": str(Path(index_path).resolve()), "index_sha256": RP._sha256(Path(index_path)),
           "sheet_sha256": RP._sha256(out), "n_fakes": len(r6), "seed": int(seed), "n": len(rows), "shown": shown,
           "alignment_all": every,
           "alignment_summary": {k: round(float(np.median([a[k] for a in every.values()])), 2)
                                 for k in ("dL_smoke", "dL_clean")},
           "smoke_le_clean": sorted(i for i, a in every.items() if a["dL_smoke"] <= a["dL_clean"])}
    if kind != "r6c":   # b' batches; p18's json is unchanged
        doc["kind"] = kind
    Path(str(out) + ".json").write_text(json.dumps(doc, indent=1))
    return {k: v for k, v in doc.items() if k not in ("alignment_all", "shown")} | {"sheet": str(out)}


# --------------------------------------------------------------------------- #
# p20 b': twins, anchors, the b' index, the darkness audit, the gates (BPRIME_DESIGN §4, §8 T4)
# --------------------------------------------------------------------------- #

BPRIME_SCHEMA = "asg.p20_bprime/1"
BPRIME_DESIGN_DOC = "p20/BPRIME_DESIGN.md"
#: §4.3: a twin tile's box is a twin-proposal box with this probability (else the pair-exact box).
TWIN_PROPOSAL_SHARE = 0.5
#: The clean twin frames' DB-Net grids are keyed ``twin:<vehicle key>`` (one grid per background frame).
TWIN_GRID_PREFIX = "twin:"
#: §4.7, A1: seeded sample of real stills; boxes = every DB-Net region (``MIN_BLOCKS``) at 0.7 and 0.4 as a c_ver
#: crop, at most ``ANCHOR_MAX_BOXES`` per frame (the largest crops first).
ANCHOR_A1_N, ANCHOR_A1_SEED = 4000, 20261220
ANCHOR_MAX_BOXES = 4
#: §4.7: anchor tiles are drawn origin first -- A1 (real stills) : A2 (smoke_synth v2 train / val images) = 2 : 1.
ANCHOR_ORIGIN_SHARES = {"a1": 2.0 / 3.0, "a2": 1.0 / 3.0}
ANCHOR_A2_SOURCE = "smoke_synth_v2"
ANCHOR_LABEL = "teacher"
#: §3.4: the frozen anchor-val tiles every b' run scores (anchor drift; bpKD's val objective).
ANCHOR_VAL_TILES = 250
#: §4.8: darkness AUC bar, enforced only if p18A's own mix fails it; 2,000 seeded GT tiles of a mix's epoch-1 train
#: draw (the train tiles of the stage-A seed 1337); smoothness = negated local std of the Laplacian (window in tile px).
DARKNESS_BAR = (0.40, 0.60)
DARKNESS_AUDIT_N, DARKNESS_AUDIT_SEED, DARKNESS_AUDIT_EPOCH, DARKNESS_TILES_SEED = 2000, 20261221, 1, 1337
DARKNESS_AUDIT_TILES = {"p18A": 4000, "bpD": 4000, "bpKD": 5000}
SMOOTH_WINDOW, SMOOTH_BIN, SMOOTH_BINS = 15, 0.25, 4096
#: §4.6: a realism gate passes iff each grader passes >= REALISM_GATE_MIN of REALISM_GATE_N fakes (realism and
#: placement); the new batches it covers (a kind absent from the index needs none).
REALISM_GATE_N, REALISM_GATE_MIN = 40, 38
REALISM_GATED = ("r6l", "r6x")
#: §7.3: the gate files a b' training run needs, in its index's folder, made for that index (``index_sha256``).
BPRIME_GATE_FILES = {"g7": "g7_bprime.json", "g7b": "g7b_sealed.json", "g7d": "g7d_dev.json", "g7e": "g7e_e2.json",
                     "realism": "realism_gates.json", "audit": "darkness_audit.json"}
#: The label-overlay sheet of each fake kind in the index (``real_frames bprime qa``), its json beside it.
BPRIME_QA_SHEET = "qa_overlay_{kind}.jpg"


class BPrimeGateError(RuntimeError):
    """A b' pre-training gate (G7, G7b, G7d, G7e, a QA sheet, a realism gate, the darkness audit) is missing,
    failed, or was made for another index."""


def _xyxy(box: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, w, h = (float(v) for v in box)
    return x, y, x + w, y + h


def twin_proposals(grid_clean: np.ndarray, shape: Sequence[int], host_box: Sequence[float],
                   other_boxes: Iterable[Sequence[float]] = ()) -> dict[str, list[list[int]]]:
    """§4.3: a clean twin's twin-proposal boxes per geometry -- the DB-Net regions (:func:`frame_regions`,
    ``MIN_BLOCKS``) of the clean frame that ``smoke_cver.assign_regions`` (``MLConfig``'s c_ver distances) gives to
    the host vehicle, as c_ver crops.  Boxes are ``(x0, y0, x1, y1)``; *other_boxes* (the frame's other vehicles)
    take part in the assignment, so a region they own is not the host's."""
    from ..config import MLConfig  # noqa: PLC0415
    from ..dbnet import REF_H, REF_W  # noqa: PLC0415
    from ..smoke_cver import assign_regions  # noqa: PLC0415

    boxes = [tuple(float(v) for v in host_box)] + [tuple(float(v) for v in b) for b in other_boxes]
    cfg = MLConfig()
    scale = math.sqrt(int(shape[0]) * int(shape[1]) / float(REF_W * REF_H))
    out: dict[str, list[list[int]]] = {}
    for tag, thr, _share in GEOMETRY:
        regs = frame_regions(grid_clean, shape, thr)
        owners = assign_regions([r for _b, _m, r in regs], boxes, cfg.cver_match_distance_px * scale,
                                cfg.cver_above_rise, cfg.cver_above_side) if regs else []
        out[tag] = _box_list(b for (b, _m, _r), o in zip(regs, owners) if o == 0)
    return out


def anchor_boxes(grid: np.ndarray, shape: Sequence[int]) -> list[list[int]]:
    """§4.7, an A1 anchor's crops: every DB-Net region (``MIN_BLOCKS``) at 0.7 and at 0.4 as a c_ver crop (bbox +
    10 %), duplicates once, crops under ``MIN_CROP_PX`` left out; the ``ANCHOR_MAX_BOXES`` largest (ties: 0.7 first,
    then in region order).  No vehicle detector is involved."""
    seen: list[list[int]] = []
    for _tag, thr, _share in GEOMETRY:
        for b, _inside, _r in frame_regions(grid, shape, thr):
            box = [int(v) for v in b]
            if box not in seen and box[2] - box[0] >= MIN_CROP_PX and box[3] - box[1] >= MIN_CROP_PX:
                seen.append(box)
    order = sorted(range(len(seen)), key=lambda i: (-(seen[i][2] - seen[i][0]) * (seen[i][3] - seen[i][1]), i))
    return [seen[i] for i in order[:ANCHOR_MAX_BOXES]]


def _still_source(s: Mapping[str, Any]) -> str:
    if s.get("source"):
        return RP.source_key(str(s["source"]))
    if s.get("group"):
        return negative_source(str(s["group"]))
    raise ValueError(f"still {s.get('ref')}: neither source nor group")


def _norm_path(p: str | Path) -> str:
    import os  # noqa: PLC0415

    return os.path.normpath(str(p))


def anchor_frames(stills: Sequence[Mapping[str, Any]], exclusions: Mapping[str, Iterable[str]] | None = None,
                  n: int = ANCHOR_A1_N, seed: int = ANCHOR_A1_SEED) -> dict[str, Any]:
    """§4.7, A1: a seeded sample of *n* stills (``{"ref", "path", "source" or "group", ...}``; every one when fewer
    are eligible) after *exclusions* -- ``refs``, ``paths``, ``sources`` (source keys) and ``sha256`` (any match
    drops the still; the b' index adds every frame of the p18 index; DEV, sealed and E2 matches come in as refs or
    sources).  The draw does not depend on the stills' order (sorted by ref).  Each frame carries its source and
    :func:`p7_split` (A1 is split by video).  Returns the sample with its counts."""
    ex = {k: set(str(v) for v in (exclusions or {}).get(k) or []) for k in ("refs", "paths", "sources", "sha256")}
    ex["paths"] = {_norm_path(p) for p in ex["paths"]}
    ex["sources"] = {RP.source_key(s) for s in ex["sources"]}
    rows = sorted(stills, key=lambda s: str(s["ref"]))
    dup = sorted({str(a["ref"]) for a, b in zip(rows, rows[1:]) if str(a["ref"]) == str(b["ref"])})
    if dup:
        raise ValueError(f"{len(dup)} stills are listed twice (e.g. {dup[:3]})")
    counts: Counter = Counter()
    keep = []
    for s in rows:
        src = _still_source(s)
        if str(s["ref"]) in ex["refs"]:
            counts["excluded_ref"] += 1
        elif _norm_path(s["path"]) in ex["paths"]:
            counts["excluded_path"] += 1
        elif src in ex["sources"]:
            counts["excluded_source"] += 1
        elif s.get("sha256") and str(s["sha256"]) in ex["sha256"]:
            counts["excluded_sha256"] += 1
        else:
            keep.append({**{k: s[k] for k in s if k in ("ref", "path", "shape", "sha256", "group", "dataset")},
                         "source": src, "split": p7_split(src)})
    rng = np.random.default_rng(int(seed))
    k = min(int(n), len(keep))
    pick = sorted(int(i) for i in rng.choice(len(keep), size=k, replace=False)) if k else []
    return {"seed": int(seed), "requested": int(n), "pool": len(rows), "eligible": len(keep),
            "exclusions": {k_: len(v) for k_, v in ex.items()}, "counts": dict(counts),
            "frames": [keep[i] for i in pick]}


def _load_json_arg(value: Any) -> Any:
    """A mapping / list as given, or the json file it names."""
    if isinstance(value, (str, Path)):
        return json.loads(Path(value).read_text())
    return value


def _grid_shape(grids_dir: str | Path, ref: str) -> tuple[int, int]:
    z = np.load(Path(grids_dir) / f"{_key_name(ref)}.npz")
    return int(z["shape"][0]), int(z["shape"][1])


def _fresh_grids(grids_dir: str | Path, frames: Mapping[str, Path], device: str | None) -> dict[str, str]:
    """p18's grid custody for any frames keyed by ref (fakes, twins): refuse a grid not recorded for this very frame
    (``R6C_GRID_RECORD``), compute the missing ones, record them; ``{ref: frame sha256}``."""
    shas = _grid_provenance(Path(grids_dir), frames)
    dbnet_grids([{"ref": ref, "path": str(p)} for ref, p in frames.items()], grids_dir, device=device)
    rec_p = Path(grids_dir) / R6C_GRID_RECORD
    rec = json.loads(rec_p.read_text()) if rec_p.is_file() else {}
    rec.update(shas)
    rec_p.write_text(json.dumps(rec, indent=1, sort_keys=True))
    return shas


def _twin_ref(v: Mapping[str, Any]) -> str:
    return f"{TWIN_GRID_PREFIX}{v.get('key') or v['path']}"


def _build_anchors(spec: Mapping[str, Any] | str | Path | None, exclude_frames: Sequence[Mapping[str, Any]],
                   drop_ids: set[str], device: str | None,
                   verify_sha: bool) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The ``anc`` entries of a b' index (§4.7) from *spec*: ``a1`` = ``{"stills": [...] or a json file (a list, or
    ``{"stills" | "frames": [...]}``), "exclusions": {...} or a file, "n", "seed", "grids": dir}``; ``a2`` =
    ``{"root": smoke_synth root}`` (``<root>/{train,val}/images/*.png``, used whole, split by folder)."""
    spec = dict(_load_json_arg(spec) or {})
    unknown_spec = sorted(set(spec) - {"a1", "a2"})
    if unknown_spec:
        raise ValueError(f"unknown anchor origins {unknown_spec} (a1, a2)")
    out: list[dict[str, Any]] = []
    counts: Counter = Counter()
    meta: dict[str, Any] = {"origin_shares": dict(ANCHOR_ORIGIN_SHARES), "label": ANCHOR_LABEL,
                            "max_boxes": ANCHOR_MAX_BOXES}
    drop_a1 = {i[3:] for i in drop_ids if i.startswith("a1:")}
    drop_a2 = {i for i in drop_ids if i.startswith("a2:")}
    if spec.get("a1"):
        a1 = dict(spec["a1"])
        stills = _load_json_arg(a1["stills"])
        if isinstance(stills, dict):
            stills = stills.get("stills") or stills.get("frames") or []
        unknown = sorted(drop_a1 - {str(s["ref"]) for s in stills})
        if unknown:
            raise ValueError(f"drop ids not among the anchors: {['a1:' + u for u in unknown][:5]}")
        ex = {k: list(v) for k, v in (_load_json_arg(a1.get("exclusions")) or {}).items()}
        ex["refs"] = list(ex.get("refs") or []) + [str(f["ref"]) for f in exclude_frames] + sorted(drop_a1)
        ex["paths"] = list(ex.get("paths") or []) + [str(f["path"]) for f in exclude_frames]
        sample = anchor_frames(stills, ex, int(a1.get("n", ANCHOR_A1_N)), int(a1.get("seed", ANCHOR_A1_SEED)))
        grids = Path(a1["grids"])
        dbnet_grids([{"ref": f["ref"], "path": f["path"]} for f in sample["frames"]], grids, device=device)
        for f in sample["frames"]:
            shape = _grid_shape(grids, f["ref"])
            if f.get("shape") and tuple(int(v) for v in f["shape"]) != shape:
                raise ValueError(f"{f['ref']}: still {f['shape']} but its DB-Net grid was made on {list(shape)}")
            crops = anchor_boxes(load_grid(grids, f["ref"], shape), shape)
            if not crops:
                counts["a1_no_region"] += 1
                continue
            sha = RP._sha256(Path(f["path"]))
            if verify_sha and f.get("sha256") and sha != f["sha256"]:
                raise ValueError(f"{f['ref']} differs from its recorded sha256")
            out.append({"kind": "anc", "id": f"a1:{f['ref']}", "origin": "a1", "ref": f["ref"], "path": f["path"],
                        "sha256": sha, "shape": list(shape), "source": f["source"], "split": f["split"],
                        "crops": crops, "label": ANCHOR_LABEL})
            counts["a1"] += 1
        from_file = isinstance(a1["stills"], (str, Path))
        meta["a1"] = {k: sample[k] for k in ("seed", "requested", "pool", "eligible", "exclusions", "counts")} | {
            "sampled": len(sample["frames"]), "grids": str(grids.resolve()), "split_rule": "p7_split(source)",
            "stills_file": str(Path(a1["stills"]).resolve()) if from_file else None,
            "stills_sha256": RP._sha256(Path(a1["stills"])) if from_file else None}
    elif drop_a1:
        raise ValueError(f"drop ids not among the anchors: {sorted(drop_a1)[:5]}")
    if spec.get("a2"):
        root = Path(spec["a2"]["root"])
        seen_a2 = set()
        for split in ("train", "val"):
            for p in sorted((root / split / "images").glob("*.png")):
                aid = f"a2:{split}/{p.name}"
                seen_a2.add(aid)
                if aid in drop_a2:
                    counts["a2_dropped_sealed"] += 1
                    continue
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img is None:
                    raise OSError(f"{p} unreadable")
                h, w = img.shape[:2]
                out.append({"kind": "anc", "id": aid, "origin": "a2", "ref": f"{ANCHOR_A2_SOURCE}:{split}/{p.name}",
                            "path": str(p), "sha256": RP._sha256(p), "shape": [h, w], "source": ANCHOR_A2_SOURCE,
                            "split": split, "crops": [[0, 0, w, h]], "label": ANCHOR_LABEL})
                counts[f"a2_{split}"] += 1
        unknown = sorted(drop_a2 - seen_a2)
        if unknown:
            raise ValueError(f"drop ids not among the anchors: {unknown[:5]}")
        meta["a2"] = {"root": str(root.resolve()), "split_rule": "the smoke_synth folder (train / val)",
                      "use": "the whole image, as a 256 tile"}
    elif drop_a2:
        raise ValueError(f"drop ids not among the anchors: {sorted(drop_a2)[:5]}")
    meta["counts"] = dict(counts)
    meta["frames_by_origin_split"] = dict(sorted(Counter(f"{f['origin']}:{f['split']}" for f in out).items()))
    return out, meta


def build_bprime_index(p18_index: str | Path, fakes_paths_by_kind: Mapping[str, Sequence[str | Path]],
                       pass_paths_by_kind: Mapping[str, Sequence[str | Path]], bg_grids_dir: str | Path,
                       fake_grids_dir: str | Path, anchor_spec: Mapping[str, Any] | str | Path | None,
                       out_path: str | Path, drop_path: str | Path | None = None, *, device: str | None = None,
                       verify_sha: bool = True) -> dict[str, Any]:
    """The b' tile index (BPRIME_DESIGN §4, §8 T4): the p18 index's non-r6 frames (pos, bgx, mined, n8, n8r) as they
    are, plus per fake kind of *fakes_paths_by_kind* (``r6c``, ``r6l``, ``r6x``: manifests; consensus-pass ids in
    *pass_paths_by_kind*):

    * the fake (``r6c`` / ``r6l`` / ``r6x``), cut as p18's r6c: boxes = :func:`r6c_regions` on its DB-Net grid (in
      *fake_grids_dir*, keyed ``<kind>:<id>``), else the plume-centred ``fallback``; label from its alpha;
      ``polarity`` from its ``spec_soot`` (the render variant's);
    * its clean twin (``r6cc`` / ``r6lc`` / ``r6xc``): the background frame, the fake's ``boxes`` and ``fallback``
      (pair-exact) plus ``proposals`` = :func:`twin_proposals` on the clean frame's DB-Net grid (in *bg_grids_dir*,
      keyed ``twin:<vehicle key>``; the host vehicle's ``box`` and, when the record has them, the frame's
      ``other_boxes`` (``[x, y, w, h]``, e.g. every VehicleDetector box of a stock frame)); label all 0.

    Both carry the background's source (:func:`negative_source` of ``vehicle.group``) and its :func:`p7_split`.  r6c
    and r6cc are rebuilt from the r6c manifests (the p18 index's r6 entries are not copied).  Grids in either folder
    must have been made on these very frames (``R6C_GRID_RECORD``); missing ones are computed.  The anchors
    (``anc``, ``label: "teacher"``) come from *anchor_spec* (:func:`_build_anchors`); A1 never draws a frame of the
    p18 index or a fake's background.  *drop_path* (:func:`load_drop_ids`, a G7b result): fakes (with their twins)
    and anchors (``a1:<ref>``, ``a2:<split>/<name>``) left out."""
    p18_path = Path(p18_index)
    base = json.loads(p18_path.read_text())
    if base.get("schema") != P7_INDEX_SCHEMA:
        raise ValueError(f"{p18_index}: not a p7 index ({base.get('schema')})")
    if base.get("bprime") is not None or any(f["kind"] not in P18_KINDS for f in base["frames"]):
        raise ValueError(f"{p18_index} already holds b' tiles: give the p18 index")
    if not base.get("r6c"):
        raise ValueError(f"{p18_index}: not a p18 index (no r6c fakes)")
    unknown = sorted((set(fakes_paths_by_kind) | set(pass_paths_by_kind)) - R6_POS)
    if unknown:
        raise ValueError(f"unknown fake kind(s) {unknown} (one of {sorted(R6_POS)})")
    if set(fakes_paths_by_kind) != set(pass_paths_by_kind):
        raise ValueError(f"fakes for {sorted(fakes_paths_by_kind)} but passed ids for {sorted(pass_paths_by_kind)}")
    keep = [f for f in base["frames"] if f["kind"] not in R6_POS | R6_TWIN]
    missing = [f["id"] for f in keep
               if not Path(f["path"]).is_file() or (f["kind"] == "pos" and not Path(f["mask"]).is_file())]
    if missing:
        raise OSError(f"{len(missing)} frames (or masks) of {p18_path.name} are missing (e.g. {missing[:3]})")
    kinds = [k for k in KINDS if k in fakes_paths_by_kind]
    loaded: dict[str, tuple[dict[str, tuple[dict[str, Any], Path]], list[str], dict[str, Any]]] = {}
    owner: dict[str, str] = {}
    for kind in kinds:
        fakes, use, meta = load_r6c(fakes_paths_by_kind[kind], pass_paths_by_kind[kind])
        for fid in fakes:
            if fid in owner:
                raise ValueError(f"fake {fid} is in two manifests ({owner[fid]} and {kind})")
            owner[fid] = kind
        loaded[kind] = (fakes, use, meta)
    counts: Counter = Counter()
    sealed = load_drop_ids(drop_path) if drop_path else None
    drop_ids = set(sealed["ids"]) if sealed else set()
    drop_fakes = {i for i in drop_ids if not i.startswith(("a1:", "a2:"))}
    unknown = sorted(i for i in drop_fakes if not any(i in loaded[k][1] for k in kinds))
    if unknown:
        raise ValueError(f"drop ids not among the consensus fakes: {unknown[:5]}")
    use_by_kind = {k: [fid for fid in loaded[k][1] if fid not in drop_fakes] for k in kinds}
    for k in kinds:
        counts[f"{k}_manifest_fakes"] = len(loaded[k][0])
        counts[f"{k}_pass_ids"] = len(loaded[k][1])
        counts[f"{k}_dropped_sealed"] = len(loaded[k][1]) - len(use_by_kind[k])
    fake_frames = {f"{k}:{fid}": loaded[k][0][fid][1] / "frames" / f"{fid}.jpg"
                   for k in kinds for fid in use_by_kind[k]}
    shas = _fresh_grids(fake_grids_dir, fake_frames, device)
    twin_frames = {_twin_ref(loaded[k][0][fid][0]["vehicle"]): Path(loaded[k][0][fid][0]["vehicle"]["path"])
                   for k in kinds for fid in use_by_kind[k]}
    twin_shas = _fresh_grids(bg_grids_dir, twin_frames, device)
    new: list[dict[str, Any]] = []
    kind_meta: dict[str, Any] = {}
    for kind in kinds:
        fakes, _use, meta = loaded[kind]
        twin = TWIN_OF[kind]
        dropped: dict[str, str] = {}
        fallback_ids: list[str] = []
        for fid in use_by_kind[kind]:
            rec, folder = fakes[fid]
            v = rec["vehicle"]
            frame_p, alpha_p, bg_p = folder / "frames" / f"{fid}.jpg", folder / "alpha" / f"{fid}.png", Path(v["path"])
            img = cv2.imread(str(frame_p), cv2.IMREAD_COLOR)
            bg = cv2.imread(str(bg_p), cv2.IMREAD_COLOR)
            if img is None or bg is None:
                raise OSError(f"{fid}: fake frame or background unreadable")
            shape = tuple(int(s) for s in img.shape[:2])
            if tuple(bg.shape[:2]) != shape or (v.get("shape") and tuple(int(s) for s in v["shape"]) != shape):
                raise ValueError(f"{fid}: fake {shape} and background {tuple(bg.shape[:2])} / {v.get('shape')} differ")
            if verify_sha and v.get("sha256") and twin_shas[_twin_ref(v)] != v["sha256"]:
                raise ValueError(f"{fid}: background {v.get('key')} differs from its recorded sha256")
            lab = alpha_label(read_alpha(alpha_p, shape))
            smoke = lab == MASK_SMOKE
            if not smoke.any():
                dropped[fid] = "no pixel with alpha >= 0.10"
                counts[f"{kind}_no_smoke_px"] += 1
                continue
            boxes = r6c_regions(load_grid(fake_grids_dir, f"{kind}:{fid}", shape), shape, smoke)
            fallback = {} if any(boxes.values()) else plume_boxes(smoke, float(v["box"][2]))
            if not any(boxes.values()) and not fallback:
                dropped[fid] = "no region with smoke and every plume-centred crop under MIN_CROP_PX"
                counts[f"{kind}_no_crop"] += 1
                continue
            if fallback:
                fallback_ids.append(fid)
            others = [_xyxy(b) for b in v.get("other_boxes") or []]
            props = twin_proposals(load_grid(bg_grids_dir, _twin_ref(v), shape), shape, _xyxy(v["box"]), others)
            src = negative_source(v.get("group") or v["key"])
            split = p7_split(src)
            veh = {k: v.get(k) for k in R6C_VEHICLE_FIELDS}
            if "other_boxes" in v:
                veh["other_boxes"] = [list(b) for b in v["other_boxes"]]
            polarity = str((rec.get("spec_soot") or {}).get("polarity") or "unknown")

            def common() -> dict[str, Any]:   # one copy per entry: the same boxes, no shared lists
                return {"shape": list(shape), "source": src, "split": split,
                        "boxes": {t: [list(b) for b in bs] for t, bs in boxes.items()},
                        "fallback": {s: [list(b) for b in bs] for s, bs in fallback.items()}, "rear": []}

            new.append({"kind": kind, "id": fid, "ref": f"{kind}:{fid}", "path": str(frame_p),
                        "sha256": shas[f"{kind}:{fid}"], "alpha": str(alpha_p), "alpha_sha256": RP._sha256(alpha_p),
                        **common(), "background": str(bg_p), "vehicle": veh, "sim_id": rec.get("sim_id"),
                        "manifest": folder.name, "smoke_px": int(smoke.sum()),
                        "ignore_px": int((lab == MASK_IGNORE).sum()), "polarity": polarity})
            new.append({"kind": twin, "id": fid, "ref": str(v.get("key") or bg_p), "path": str(bg_p),
                        "sha256": twin_shas[_twin_ref(v)], **common(),
                        "proposals": {t: [list(b) for b in bs] for t, bs in props.items()},
                        "twin_grid": _twin_ref(v), "fake": f"{kind}:{fid}", "vehicle": veh, "polarity": polarity})
            counts[kind] += 1
            counts[twin] += 1
            counts[f"{kind}_fallback"] += int(bool(fallback))
            counts[f"{kind}_no_0.7_region"] += int(not boxes["0.7"])
            counts[f"{twin}_no_proposal"] += int(not any(props.values()))
        made = [f for f in new if f["kind"] == kind]
        meta.update(n_fakes=len(made), dropped=dropped, fallback_fakes=fallback_ids,
                    polarity=dict(sorted(Counter(f["polarity"] for f in made).items())),
                    fakes_by_split=dict(Counter(f["split"] for f in made)),
                    sources_by_split={s: len({f["source"] for f in made if f["split"] == s}) for s in ("train", "val")},
                    sims=len({f["sim_id"] for f in made}),
                    twins_with_proposals=sum(1 for f in new if f["kind"] == twin and any(f["proposals"].values())))
        kind_meta[kind] = meta
    anchors, anc_meta = _build_anchors(anchor_spec, list(base["frames"]) + new, drop_ids, device, verify_sha)
    frames = keep + new + anchors
    by = Counter((f["kind"], f["split"]) for f in frames)
    bprime = {"schema": BPRIME_SCHEMA, "design": BPRIME_DESIGN_DOC,
              "n_fakes": {k: kind_meta[k]["n_fakes"] for k in kinds},
              "polarity": {k: kind_meta[k]["polarity"] for k in kinds},
              "kinds": kind_meta,
              "label": {"smoke_alpha": R6C_SMOKE_ALPHA, "ignore_alpha": R6C_IGNORE_ALPHA, "mask_smoke": MASK_SMOKE,
                        "mask_ignore": MASK_IGNORE, "alpha_encoding": "uint8 = round(alpha x 255)",
                        "twins": "all 0", "anchors": "all MASK_IGNORE (the target is the teacher's output)"},
              "fake_grids": str(Path(fake_grids_dir).resolve()),
              "twins": {"proposal_share": TWIN_PROPOSAL_SHARE, "grids": str(Path(bg_grids_dir).resolve()),
                        "grid_key": f"{TWIN_GRID_PREFIX}<vehicle key>",
                        "proposals": "DB-Net regions (GEOMETRY, MIN_BLOCKS) of the clean frame that "
                                     "smoke_cver.assign_regions gives to the host vehicle (vehicle.box; "
                                     "vehicle.other_boxes take part when present)",
                        "with_proposals": {TWIN_OF[k]: kind_meta[k]["twins_with_proposals"] for k in kinds}},
              "anchors": anc_meta, "dropped_sealed": sealed,
              "split_key": "negative_source(vehicle.group) for fakes and twins; p7_split(source) for A1 anchors; "
                           "the folder for A2 anchors"}
    res = {k: v for k, v in base.items() if k not in ("frames", "counts", "by_kind_split", "sources", "r6c")}
    res.update(p18_index={"file": str(p18_path.resolve()), "sha256": RP._sha256(p18_path),
                          "frames": len(base["frames"]), "by_kind_split": base.get("by_kind_split")},
               bprime=bprime, counts={**base.get("counts", {}), **dict(counts)},
               by_kind_split={f"{k}:{s}": n for (k, s), n in sorted(by.items())},
               sources={f"{k}:{s}": len({f['source'] for f in frames if f['kind'] == k and f['split'] == s})
                        for k, s in sorted(by)},
               frames=frames)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res))
    return {k: v for k, v in res.items() if k != "frames"}


def _hist_auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """P(score of a positive > score of a negative) + 0.5 P(tie), from histograms over the same ordered bins."""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    n_pos, n_neg = pos.sum(), neg.sum()
    if n_pos <= 0 or n_neg <= 0:
        return None
    below = np.concatenate([[0.0], np.cumsum(neg)[:-1]])
    return float((pos * (below + 0.5 * neg)).sum() / (n_pos * n_neg))


def _smoothness_bins(img: np.ndarray) -> np.ndarray:
    """Per pixel, the bin of the negated local std of the Laplacian (``SMOOTH_WINDOW`` px; higher bin = smoother)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(g, cv2.CV_32F, ksize=3)
    m = cv2.blur(lap, (SMOOTH_WINDOW, SMOOTH_WINDOW))
    m2 = cv2.blur(lap * lap, (SMOOTH_WINDOW, SMOOTH_WINDOW))
    std = np.sqrt(np.maximum(m2 - m * m, 0.0))
    return (SMOOTH_BINS - 1) - np.clip(np.round(std / SMOOTH_BIN), 0, SMOOTH_BINS - 1).astype(np.int64)


def darkness_audit(tiles: Any, n: int = DARKNESS_AUDIT_N, seed: int = DARKNESS_AUDIT_SEED, *,
                   epoch: int = DARKNESS_AUDIT_EPOCH) -> dict[str, Any]:
    """§4.8: over *n* seeded GT tiles of *tiles*' draw of *epoch* (anchors left out; every GT tile when fewer), the
    pixel AUC of darkness (255 - L*, OpenCV's 0-255 L*) and of smoothness (the negated local std of the Laplacian) as
    predictors of smoke (label > 127) against clean (label 0; ignored pixels out).  *tiles*: a
    :class:`RealFrameTiles` (or anything with ``__len__``, ``_read`` and optionally ``group_of`` / ``set_epoch``).
    Exact on the 256 darkness levels; the smoothness is binned (``SMOOTH_BIN``)."""
    if hasattr(tiles, "set_epoch"):
        tiles.set_epoch(int(epoch))
    group_of = getattr(tiles, "group_of", None)
    cands = [i for i in range(len(tiles)) if group_of is None or group_of(i) != GROUP_ANC]
    rng = np.random.default_rng(int(seed))
    k = min(int(n), len(cands))
    pick = sorted(int(cands[i]) for i in rng.choice(len(cands), size=k, replace=False)) if k else []
    d_pos, d_neg = np.zeros(256, np.int64), np.zeros(256, np.int64)
    s_pos, s_neg = np.zeros(SMOOTH_BINS, np.int64), np.zeros(SMOOTH_BINS, np.int64)
    for i in pick:
        img, mask = tiles._read(i)
        dark = 255 - cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[..., 0].astype(np.int64)
        smooth = _smoothness_bins(img)
        pos = mask > 127
        neg = ~pos & (mask != MASK_IGNORE)
        d_pos += np.bincount(dark[pos], minlength=256)
        d_neg += np.bincount(dark[neg], minlength=256)
        s_pos += np.bincount(smooth[pos], minlength=SMOOTH_BINS)
        s_neg += np.bincount(smooth[neg], minlength=SMOOTH_BINS)
    auc_d, auc_s = _hist_auc(d_pos, d_neg), _hist_auc(s_pos, s_neg)
    return {"darkness_auc": None if auc_d is None else round(auc_d, 6),
            "smoothness_auc": None if auc_s is None else round(auc_s, 6), "tiles": k, "seed": int(seed),
            "epoch": int(epoch), "pixels": {"smoke": int(d_pos.sum()), "clean": int(d_neg.sum())},
            "smoothness": {"window": SMOOTH_WINDOW, "bin": SMOOTH_BIN}}


def darkness_audit_record(index_path: str | Path, p18_index: str | Path, kept_path: str | Path,
                          out_path: str | Path, *, n: int = DARKNESS_AUDIT_N, seed: int = DARKNESS_AUDIT_SEED,
                          tiles_seed: int = DARKNESS_TILES_SEED) -> dict[str, Any]:
    """§4.8's record (the gate file ``darkness_audit.json``): :func:`darkness_audit` of p18A's mix on *p18_index*
    first, then of bpD and bpKD on the b' index -- each on its train split's epoch-1 draw of
    ``DARKNESS_AUDIT_TILES`` tiles (seed *tiles_seed*, the positives of *kept_path*).  The bar is enforced only if
    p18A's own mix fails it."""
    kept = json.loads(Path(kept_path).read_text())["kept"]
    results: dict[str, Any] = {}
    for name, ip, mix in (("p18A", p18_index, P7_MIXES["p18A"]), ("bpD", index_path, BPRIME_MIXES["bpD"]),
                          ("bpKD", index_path, BPRIME_MIXES["bpKD"])):
        shares = {k: v for k, v in mix.items() if k != "v2"}
        tiles = RealFrameTiles(ip, "train", shares, DARKNESS_AUDIT_TILES[name], int(tiles_seed), kept=kept)
        results[name] = {**darkness_audit(tiles, n, seed), "shares": dict(mix), "length": DARKNESS_AUDIT_TILES[name],
                         "index_sha256": RP._sha256(Path(ip))}
    lo, hi = DARKNESS_BAR
    p18 = results["p18A"]["darkness_auc"]
    enforced = p18 is None or not lo <= p18 <= hi
    ok = (not enforced) or all(results[m]["darkness_auc"] is not None and lo <= results[m]["darkness_auc"] <= hi
                               for m in ("bpD", "bpKD"))
    doc = {"schema": "asg.p20_darkness_audit/1", "index": str(Path(index_path).resolve()),
           "index_sha256": RP._sha256(Path(index_path)),
           "p18_index": {"file": str(Path(p18_index).resolve()), "sha256": RP._sha256(Path(p18_index))},
           "kept": {"file": str(Path(kept_path).resolve()), "sha256": RP._sha256(Path(kept_path))},
           "n": int(n), "seed": int(seed), "tiles_seed": int(tiles_seed), "epoch": DARKNESS_AUDIT_EPOCH,
           "bar": list(DARKNESS_BAR), "results": results, "enforced": bool(enforced), "pass": bool(ok),
           "rule": "the bar is enforced only if p18A's own mix fails it (the audit then discriminates)"}
    doc = json.loads(json.dumps(doc))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(doc, indent=1))
    return doc


def _realism_failures(rec: Any) -> list[str]:
    if not isinstance(rec, dict):
        return ["no record"]
    errs = [] if rec.get("pass") is True else ["not recorded as passed"]
    graders = rec.get("graders") or {}
    if len(graders) < 2:
        errs.append(f"{len(graders)} graders, not 2")
    for g, v in sorted(graders.items()):
        v = v or {}
        if v.get("n") != REALISM_GATE_N:
            errs.append(f"{g} graded {v.get('n')} fakes, not {REALISM_GATE_N}")
        for field in ("realism_pass", "placement_ok"):
            if not isinstance(v.get(field), int) or v[field] < REALISM_GATE_MIN:
                errs.append(f"{g} {field} {v.get(field)} < {REALISM_GATE_MIN}")
    return errs


def bprime_gates(index_path: str | Path) -> dict[str, Any]:
    """§7.3, the pre-training gates of a b' index, from its folder (``BPRIME_GATE_FILES``) -- each made for this
    index (its ``index_sha256``): G7, G7b (sealed), G7d (the DEV pool) and G7e (E2_EXCLUDE; its file records
    ``e2_exclude: null`` when E2_EXCLUDE did not exist) passed with 0 matches; the label-overlay sheet of every fake
    kind in the index (``BPRIME_QA_SHEET``, ``min(R6C_QA_FAKES, fakes)`` fakes, the sheet's sha256 in its json); the
    §4.6 realism gate of every new batch in the index (``REALISM_GATED``: each grader >= ``REALISM_GATE_MIN`` of
    ``REALISM_GATE_N`` on realism and placement); the §4.8 darkness audit (p18A, bpD, bpKD at the current shares; if
    p18A's mix fails ``DARKNESS_BAR``, both b' mixes must meet it).  Raises :class:`BPrimeGateError`; returns the
    gates' provenance."""
    ip = Path(index_path)
    sha = RP._sha256(ip)
    d = ip.parent
    idx = json.loads(ip.read_text())
    if idx.get("bprime") is None:
        raise BPrimeGateError(f"{ip.name}: not a b' index")
    errs: list[str] = []
    out: dict[str, Any] = {"index_sha256": sha}

    def load(name: str) -> dict[str, Any] | None:
        p = d / name
        if not p.is_file():
            errs.append(f"{name} missing")
            return None
        doc = json.loads(p.read_text())
        if doc.get("index_sha256") != sha:
            errs.append(f"{name} was made for another index ({str(doc.get('index_sha256'))[:12]})")
        out[name] = {"file": str(p.resolve()), "sha256": RP._sha256(p)}
        return doc

    for key, label in (("g7", "G7"), ("g7b", "G7b"), ("g7d", "G7d"), ("g7e", "G7e")):
        doc = load(BPRIME_GATE_FILES[key])
        if doc is not None and not (doc.get("pass") is True and doc.get("matches") == 0):
            errs.append(f"{label} did not pass with 0 matches ({doc.get('matches')} matches)")
        if key == "g7e" and doc is not None:
            out["g7e_e2_exclude"] = "absent at gate time" if doc.get("e2_exclude") is None else doc["e2_exclude"]
    present = [k for k in KINDS if k in R6_POS and any(f["kind"] == k for f in idx["frames"])]
    n_fakes = idx["bprime"].get("n_fakes") or {}
    out["qa_sheets"] = {}
    for k in present:
        sheet = d / BPRIME_QA_SHEET.format(kind=k)
        qa = load(sheet.name + ".json")
        want = min(R6C_QA_FAKES, int(n_fakes.get(k, 0)))
        if qa is None:
            continue
        if qa.get("kind", "r6c") != k:
            errs.append(f"{sheet.name}.json is a {qa.get('kind', 'r6c')} sheet")
        elif not sheet.is_file() or RP._sha256(sheet) != qa.get("sheet_sha256"):
            errs.append(f"the {k} QA sheet ({sheet.name}) is missing or differs from its json")
        elif qa.get("n") != want:
            errs.append(f"the {k} QA sheet shows {qa.get('n')} fakes, not {want}")
        else:
            out["qa_sheets"][k] = {"file": str(sheet.resolve()), "sha256": RP._sha256(sheet)}
    gated = [k for k in present if k in REALISM_GATED]
    if gated:
        rg = load(BPRIME_GATE_FILES["realism"])
        if rg is not None:
            for k in gated:
                fails = _realism_failures((rg.get("batches") or {}).get(k))
                if fails:
                    errs.append(f"the {k} realism gate did not pass ({'; '.join(fails)})")
            out["realism"] = {k: (rg.get("batches") or {}).get(k) for k in gated}
    au = load(BPRIME_GATE_FILES["audit"])
    if au is not None:
        res = au.get("results") or {}
        lacking = [m for m in ("p18A", "bpD", "bpKD")
                   if not isinstance(res.get(m), dict) or res[m].get("darkness_auc") is None]
        if lacking:
            errs.append(f"the darkness audit lacks {lacking}")
        else:
            lo, hi = DARKNESS_BAR
            enforced = not lo <= res["p18A"]["darkness_auc"] <= hi
            if bool(au.get("enforced")) != enforced:
                errs.append("the darkness audit's enforced flag contradicts p18A's AUC")
            for m in ("bpD", "bpKD"):
                if res[m].get("shares") != BPRIME_MIXES[m]:
                    errs.append(f"the darkness audit of {m} was made on other shares than BPRIME_MIXES")
            bad = [m for m in ("bpD", "bpKD") if not lo <= res[m]["darkness_auc"] <= hi]
            if enforced and bad:
                errs.append(f"the darkness AUC of {bad} is outside {list(DARKNESS_BAR)}, enforced because p18A's mix "
                            f"fails it ({res['p18A']['darkness_auc']})")
            out["darkness"] = {"enforced": enforced, **{m: res[m]["darkness_auc"] for m in ("p18A", "bpD", "bpKD")}}
    if errs:
        raise BPrimeGateError(f"{ip.name}: " + "; ".join(errs))
    return out


# --------------------------------------------------------------------------- #
# p21: real YouTube train-side frames (P21_PLAN §3-§4)
# --------------------------------------------------------------------------- #

P21_SCHEMA = "asg.p21_index/1"
P21_LABELS_SCHEMA = "asg.p21_labels/2"          # A2: product-path teachers, A2.4 negatives
P21_QA_SCHEMA = "asg.p21_label_qa/1"
#: A1.4: the append-only log of every label-QA merge (``p21/_tools/sheets.py merge qa``): ``{"schema", "events":
#: [{"round", "labels_sha256", "pass", "file" (a qa_r<N>.json beside the log), "sha256"}]}``.
P21_QA_ROUNDS_SCHEMA = "asg.p21_label_qa_rounds/1"
P21_PLAN_DOC = "p21/P21_PLAN.md"
#: A ytc frame with no DB-Net region at either threshold is cut around its teacher-max peak (the spot the teachers
#: like most on a frame graders called clean): square crops of side scale x the frame height, moved inside the frame.
P21_PEAK_SCALES: tuple[float, ...] = (0.15, 0.3, 0.5)
#: A ytr frame's fallback: the bbox of its 255 pixels + this share of its size each side (as ``pos``'s core box).
P21_CORE_PAD = 0.10
#: A1.3: §4.8's darkness audit on p21KD (its 5,000-tile epoch-1 train draw), after p18A's mix on the p18 index.
P21_DARKNESS_TILES = 5000
#: The gate files a p21 training run needs beside its index, made for that index (``index_sha256``).
P21_GATE_FILES = {"audit": "darkness_audit_p21.json"}
#: A1.5: the leak check's reference -- the only file under p19/E2 a training tool opens.
E2_EXCLUDE_NAME = "E2_EXCLUDE.json"
#: A1.5 extends E2_EXCLUDE.json (E2_DESIGN §7.3 lists ids, channels, clip sha256 and pHashes, no format) with a
#: ``frame_phash`` section: ``{"scheme": E2X_PHASH_SCHEME, "frames": [{"ref": <id>, "ph": [hex x V], "dh": [hex x
#: V]}]}`` -- r4gates hashlib2's 64-bit pHash and dHash (16 hex digits) of each variant of ``variants(gray, True)``
#: (full, 0.8 and 0.6 centre crops, h-flip; :func:`hash_variants`) of every frame E2 screened or cut on the test and
#: cal sides.  Every other string in the file is an id (video, channel, uploader) and is matched as one.
E2X_PHASH_KEY = "frame_phash"
E2X_PHASH_SCHEME = "hashlib2.variants(gray, flip=True)/v1"
#: E2_DESIGN §7.2 (G7's thresholds): a match is pHash <= 10 and dHash <= 12 for one variant pair; the training side
#: hashes ``variants(gray, False)``.
LEAK_PH_MAX, LEAK_DH_MAX = 10, 12
_YT_VIDEO_SOURCE = re.compile(r"^yt:([A-Za-z0-9_-]{11})$")
_HASH_BITS = (np.uint64(1) << np.arange(63, -1, -1, dtype=np.uint64)).astype(np.uint64)


class P21GateError(BPrimeGateError):
    """The p21 index's pre-training gates failed (its b' base, its labels or their QA, the leak check, the darkness
    audit)."""


# -- pHash (r4gates/audit_code/hashlib2.py, ported verbatim) ------------------------------------------------- #

def _pack64(bits: np.ndarray) -> int:
    return int((bits.ravel().astype(np.uint64) * _HASH_BITS).sum())


def phash64(gray: np.ndarray) -> int:
    """hashlib2.ph: the 64-bit DCT pHash (32 x 32 area resize, top-left 8 x 8, > the median without DC)."""
    s = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    d = cv2.dct(s)[:8, :8]
    return _pack64(d > np.median(d.ravel()[1:]))


def dhash64(gray: np.ndarray) -> int:
    """hashlib2.dh: the 64-bit difference hash (9 x 8 area resize, left < right)."""
    s = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.float32)
    return _pack64(s[:, 1:] > s[:, :-1])


def hash_variants(gray: np.ndarray, flip: bool = False) -> list[tuple[int, int]]:
    """hashlib2.variants: ``[(pHash, dHash)]`` of the frame, its 0.8 and 0.6 centre crops (and its h-flip)."""
    def crop(f: float) -> np.ndarray:
        h, w = gray.shape
        ch, cw = int(h * f), int(w * f)
        y, x = (h - ch) // 2, (w - cw) // 2
        return gray[y:y + ch, x:x + cw]
    vs = [gray, crop(0.8), crop(0.6)] + ([gray[:, ::-1].copy()] if flip else [])
    return [(phash64(v), dhash64(v)) for v in vs]


def _popcount64(x: np.ndarray) -> np.ndarray:
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    b = np.unpackbits(np.ascontiguousarray(x).view(np.uint8).reshape(-1, 8), axis=1)
    return b.sum(axis=1).reshape(x.shape)


def _strings(o: Any) -> Iterable[str]:
    if isinstance(o, str):
        yield o
    elif isinstance(o, Mapping):
        for k, v in o.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(o, (list, tuple)):
        for v in o:
            yield from _strings(v)


def load_e2_exclude(path: str | Path) -> dict[str, Any]:
    """E2_EXCLUDE.json for the A1.5 leak check: its ids (every string outside ``frame_phash``, lower-cased) and its
    frame hashes (``ph`` / ``dh``: one entry per variant, ``row``: the frame).  Raises :class:`P21GateError` when the
    file is missing or has no ``frame_phash`` section (the check cannot run)."""
    p = Path(path)
    if p.name != E2_EXCLUDE_NAME:
        raise ValueError(f"{p}: the leak check reads {E2_EXCLUDE_NAME} only")
    if not p.is_file():
        raise P21GateError(f"{p} is missing: the leak check cannot run")
    doc = json.loads(p.read_text())
    sec = doc.get(E2X_PHASH_KEY)
    if not isinstance(sec, dict) or sec.get("scheme") != E2X_PHASH_SCHEME or not isinstance(sec.get("frames"), list):
        raise P21GateError(f"{p.name} has no {E2X_PHASH_KEY} section ({E2X_PHASH_SCHEME}): the pHash check cannot "
                           "run")
    refs: list[str] = []
    ph: list[int] = []
    dh: list[int] = []
    row: list[int] = []
    for i, fr in enumerate(sec["frames"]):
        a, b = list(fr.get("ph") or []), list(fr.get("dh") or [])
        if not a or len(a) != len(b):
            raise ValueError(f"{p.name}: {E2X_PHASH_KEY} frame {i} has {len(a)} pHashes and {len(b)} dHashes")
        refs.append(str(fr.get("ref")))
        ph += [int(str(x), 16) for x in a]
        dh += [int(str(x), 16) for x in b]
        row += [i] * len(a)
    ids = frozenset(s.strip().lower() for s in _strings({k: v for k, v in doc.items() if k != E2X_PHASH_KEY})
                    if s.strip())
    return {"file": str(p.resolve()), "sha256": RP._sha256(p), "refs": refs, "ph": np.array(ph, np.uint64),
            "dh": np.array(dh, np.uint64), "row": np.array(row, np.int64), "ids": ids}


def _leak_rows(hashes: Sequence[tuple[int, int]], ex: Mapping[str, Any]) -> list[int]:
    """The E2_EXCLUDE frames one image matches (any variant pair: pHash <= LEAK_PH_MAX and dHash <= LEAK_DH_MAX)."""
    if not len(ex["ph"]):
        return []
    hit = np.zeros(len(ex["ph"]), bool)
    for a, b in hashes:
        hit |= ((_popcount64(ex["ph"] ^ np.uint64(a)) <= LEAK_PH_MAX)
                & (_popcount64(ex["dh"] ^ np.uint64(b)) <= LEAK_DH_MAX))
    return sorted({int(r) for r in ex["row"][hit]})


def _image_hashes(path: str | Path) -> list[tuple[int, int]]:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise OSError(f"unreadable {path}")
    return hash_variants(g, False)


def _known_youtube_ids(path: str | Path) -> tuple[frozenset, str]:
    """p19's known-id sweep (``ids.youtube``; or a plain list of ids) and the file's sha256."""
    p = Path(path)
    d = json.loads(p.read_text())
    ids = d if isinstance(d, list) else (d.get("ids") or {}).get("youtube")
    if ids is None:
        raise ValueError(f"{p}: no ids.youtube")
    return frozenset(str(i) for i in ids), RP._sha256(p)


def _p21_ref(fr: Mapping[str, Any]) -> str:
    return f"yt:{fr['video_id']}/w{int(fr['k'])}_f{int(fr['j'])}"


def p21_peak_boxes(xy: Sequence[float], shape: Sequence[int]) -> list[list[int]]:
    """ytc's fallback crops: per ``P21_PEAK_SCALES`` a square of side scale x H centred on *xy*, inside the frame."""
    h, w = int(shape[0]), int(shape[1])
    out = []
    for sc in P21_PEAK_SCALES:
        side = min(max(MIN_CROP_PX, int(round(sc * h))), h, w)
        x0 = int(round(min(max(0.0, float(xy[0]) - side / 2.0), w - side)))
        y0 = int(round(min(max(0.0, float(xy[1]) - side / 2.0), h - side)))
        out.append([x0, y0, x0 + side, y0 + side])
    return out


def _p21_label_qa(labels_path: Path, qa_path: Path, schema: str = P21_LABELS_SCHEMA
                  ) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """The labels and their label-QA record (A1.4): ``(labels, labels sha256, QA provenance)``.  *qa_path* is the
    QA rounds log (``qa_rounds.json``): its rounds are 1..N with no gap, every round file beside it is in it and
    unchanged, and the rounds made on these very labels all passed (at least one; a failed round is never outvoted
    by a later pass).  Raises :class:`P21GateError` (``ValueError`` for wrong mask values)."""
    labels = json.loads(labels_path.read_text())
    if labels.get("schema") != schema:
        raise ValueError(f"{labels_path}: not p21 labels ({labels.get('schema')})")
    if (labels.get("mask_smoke"), labels.get("mask_ignore"), labels.get("mask_zero")) != (MASK_SMOKE, MASK_IGNORE, 0):
        raise ValueError(f"{labels_path} was made with other mask values ({labels.get('mask_smoke')}, "
                         f"{labels.get('mask_ignore')}, {labels.get('mask_zero')})")
    sha = RP._sha256(labels_path)
    log = json.loads(qa_path.read_text())
    if log.get("schema") != P21_QA_ROUNDS_SCHEMA:
        raise P21GateError(f"{qa_path.name}: not a label-QA rounds log ({log.get('schema')})")
    events = list(log.get("events") or [])
    rounds = sorted({int(e["round"]) for e in events})
    if rounds != list(range(1, len(rounds) + 1)):
        raise P21GateError(f"{qa_path.name}: QA rounds {rounds} have a gap")
    for e in events:
        f = qa_path.parent / str(e["file"])
        if not f.is_file() or RP._sha256(f) != e.get("sha256"):
            raise P21GateError(f"{qa_path.name}: round {e['round']}'s {f.name} is missing or changed")
        r = json.loads(f.read_text())
        if (r.get("schema"), r.get("round"), r.get("labels_sha256"), r.get("pass")) != (
                P21_QA_SCHEMA, e["round"], e.get("labels_sha256"), e.get("pass")):
            raise P21GateError(f"{qa_path.name}: round {e['round']} disagrees with {f.name}")
    listed = {str(e["file"]) for e in events}
    unlisted = sorted(f.name for f in qa_path.parent.glob("qa_r*.json")
                      if re.fullmatch(r"qa_r\d+\.json", f.name) and f.name not in listed)
    if unlisted:
        raise P21GateError(f"{qa_path.name} does not list the QA rounds {unlisted}")
    mine = [e for e in events if e.get("labels_sha256") == sha]
    if not mine:
        raise P21GateError(f"no label-QA round was made on these labels ({sha[:12]})")
    failed = sorted({int(e["round"]) for e in mine if e.get("pass") is not True})
    if failed:
        raise P21GateError(f"the label QA failed on these labels ({sha[:12]}) in round(s) {failed}: fix them, then "
                           "sample a fresh round (P21_PLAN A1.4)")
    return labels, sha, {"file": str(qa_path.resolve()), "sha256": RP._sha256(qa_path),
                         "rounds": sorted({int(e["round"]) for e in mine})}


def _p21_extend(base_frames: Sequence[Mapping[str, Any]], labels: Mapping[str, Any], labels_path: Path,
                labels_sha: str, qa_info: Mapping[str, Any], grids_dir: str | Path, *, e2_exclude: str | Path,
                known_ids: str | Path, device: str | None, verify_sha: bool, base_name: str
                ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], Counter]:
    """The yt part of a p21 index (:func:`build_p21_index`; A4's :func:`build_p21a_index`): the A1.5 leak check of
    the labelled yt frames and of every frame of *base_frames* (*base_name* names the base in the record), then the
    ytr / ytc entries.  Returns ``(frames, kept base frames, p21 record, counts)``."""
    labels_path = Path(labels_path)
    ex = load_e2_exclude(e2_exclude)
    known, known_sha = _known_youtube_ids(known_ids)
    items = sorted((fid, fr) for fid, fr in labels["frames"].items() if fr.get("status") == "labelled")
    unknown = sorted({fr.get("kind") for _fid, fr in items} - set(P21_KINDS))
    if unknown:
        raise ValueError(f"{labels_path}: unknown kinds {unknown}")
    # -- A1.5 leakage: known ids, then E2_EXCLUDE's ids and frame pHashes (test wins) -------------------------
    base_vids = {m.group(1) for f in base_frames for m in [_YT_VIDEO_SOURCE.match(str(f.get("source", "")))] if m}
    video_drop: dict[str, str] = {}
    e2_refs: dict[str, list[str]] = {}
    for _fid, fr in items:
        v, ch = str(fr["video_id"]), str(fr["channel_id"])
        why = ("base_index" if v in base_vids else "known_id" if v in known else "e2_id" if v.lower() in ex["ids"]
               else "e2_channel" if ch.lower() in ex["ids"] else None)
        if why and v not in video_drop:
            video_drop[v] = why
    for fid, fr in items:
        if str(fr["video_id"]) in video_drop:
            continue
        rows = _leak_rows(_image_hashes(fr["path"]), ex)
        if rows:
            video_drop[str(fr["video_id"])] = "e2_phash"
            e2_refs[fid] = [ex["refs"][r] for r in rows]
    img_hit: dict[str, list[str]] = {}
    images = sorted({str(p) for f in base_frames for p in (f.get("path"), f.get("background")) if p})
    for pth in images:
        rows = _leak_rows(_image_hashes(pth), ex)
        if rows:
            img_hit[pth] = [ex["refs"][r] for r in rows]
    kept_base: list[dict[str, Any]] = []
    base_drop: dict[str, str] = {}
    for f in base_frames:
        m = _YT_VIDEO_SOURCE.match(str(f.get("source", "")))
        why = ("e2_id" if m and m.group(1).lower() in ex["ids"]
               else "e2_phash" if str(f.get("path")) in img_hit or (f.get("background") and str(f["background"])
                                                                    in img_hit) else None)
        if why:
            base_drop[f"{f['kind']}:{f['id']}"] = why
        else:
            kept_base.append(f)
    p21_drop = {fid: video_drop[str(fr["video_id"])] for fid, fr in items if str(fr["video_id"]) in video_drop}
    items = [(fid, fr) for fid, fr in items if fid not in p21_drop]
    # -- the yt frames ------------------------------------------------------------------------------------------
    shas = _fresh_grids(grids_dir, {_p21_ref(fr): Path(fr["path"]) for _fid, fr in items}, device)
    counts: Counter = Counter()
    new: list[dict[str, Any]] = []
    for fid, fr in items:
        ref = _p21_ref(fr)
        if verify_sha and shas[ref] != fr["sha256"]:
            raise ValueError(f"{fid}: the frame differs from its labelled sha256")
        mp = Path(fr["mask"])
        if verify_sha and RP._sha256(mp) != fr["mask_sha256"]:
            raise ValueError(f"{fid}: the mask differs from its labelled sha256")
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise OSError(f"{fid}: mask unreadable")
        shape = tuple(int(v) for v in m.shape)
        grid = load_grid(grids_dir, ref, shape)
        smoke = m == MASK_SMOKE
        kind = fr["kind"]
        if kind == "ytr":
            if not smoke.any():
                counts["ytr_no_core"] += 1
                continue
            boxes = {tag: _box_list(b for b, inside, _r in frame_regions(grid, shape, thr)
                                    if smoke[b[1]:b[3], b[0]:b[2]][inside].any()) for tag, thr, _s in GEOMETRY}
            ys, xs = np.nonzero(smoke)
            x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
            px, py = int(P21_CORE_PAD * (x1 - x0)), int(P21_CORE_PAD * (y1 - y0))
            fallback = [[max(0, x0 - px), max(0, y0 - py), min(shape[1], x1 + px), min(shape[0], y1 + py)]]
        else:
            if smoke.any():
                raise ValueError(f"{fid}: a ytc mask holds smoke pixels")
            boxes = {tag: _box_list(b for b, _i, _r in frame_regions(grid, shape, thr)) for tag, thr, _s in GEOMETRY}
            fallback = p21_peak_boxes(fr["teacher_peak_xy"], shape)
        src = f"yt:{fr['channel_id']}"
        new.append({"kind": kind, "id": fid, "ref": ref, "path": str(fr["path"]), "sha256": shas[ref],
                    "shape": list(shape), "source": src, "group": src, "split": p7_split(src),
                    "mask": str(mp.resolve()), "mask_sha256": fr["mask_sha256"], "boxes": boxes,
                    "p21_fallback": fallback, "rear": [], "video": fr["video_id"], "window": fr["wid"],
                    "smoke_px": int(smoke.sum()), "ignore_px": int((m == MASK_IGNORE).sum())})
        counts[kind] += 1
        counts[f"{kind}_fallback_only"] += int(not any(boxes.values()))
    empty = [k for k in P21_KINDS if not counts[k]]
    if empty:
        raise ValueError(f"no {empty} frame is left after the leak check and the labels")
    frames = kept_base + new
    by = Counter((f["kind"], f["split"]) for f in frames)
    leak = {"rule": f"P21_PLAN A1.5: yt videos in the {base_name} index or known_ids out; every yt and {base_name} "
                    f"frame pHashed against E2_EXCLUDE (variants(gray, False) vs its stored variants; a yt video "
                    f"with a match, or an id / channel in it, out whole; a matching {base_name} frame out) -- test "
                    "wins",
            "e2_exclude": {"file": ex["file"], "sha256": ex["sha256"], "frames": len(ex["refs"]),
                           "hashes": int(len(ex["ph"])), "ids": len(ex["ids"]), "scheme": E2X_PHASH_SCHEME},
            "known_ids": {"file": str(Path(known_ids).resolve()), "sha256": known_sha, "youtube": len(known)},
            "base_video_ids": len(base_vids), "match": {"ph_max": LEAK_PH_MAX, "dh_max": LEAK_DH_MAX},
            "checked": {"yt_frames": len(items) + len(p21_drop), "base_frames": len(base_frames),
                        "base_images": len(images)},
            "dropped": {"yt_videos": dict(Counter(video_drop.values())), "yt_frames": dict(Counter(p21_drop.values())),
                        "base_frames": dict(Counter(base_drop.values()))},
            "dropped_ids": {"yt_videos": dict(sorted(video_drop.items())),
                            "base_frames": dict(sorted(base_drop.items())),
                            "e2_refs": {**e2_refs, **dict(sorted(img_hit.items()))}},
            "frames_after": len(frames)}
    p21 = {"schema": P21_SCHEMA, "plan": P21_PLAN_DOC, "kinds": list(P21_KINDS),
           "labels": {"file": str(labels_path.resolve()), "sha256": labels_sha, "rule": labels.get("rule"),
                      "thresholds": labels.get("thresholds")},
           "label_qa": qa_info, "leak": leak,
           "grids": str(Path(grids_dir).resolve()), "grid_key": "yt:<video_id>/w<k>_f<j>",
           "split_key": "p7_split(yt:<channel_id>): by channel", "group": "yt:<channel_id>",
           "fallback": {"ytr": f"the 255 pixels' bbox + {P21_CORE_PAD:g} each side",
                        "ytc": f"squares of side {list(P21_PEAK_SCALES)} x H around the teacher-max peak"},
           "counts": dict(counts),
           "by_split": {f"{k}:{s}": n for (k, s), n in sorted(by.items()) if k in P21_KINDS},
           "channels": {f"{k}:{s}": len({f['source'] for f in new if f['kind'] == k and f['split'] == s})
                        for k, s in sorted(by) if k in P21_KINDS}}
    return frames, kept_base, p21, counts


def build_p21_index(bprime_index: str | Path, labels_path: str | Path, qa_path: str | Path, grids_dir: str | Path,
                    out_path: str | Path, *, e2_exclude: str | Path, known_ids: str | Path, device: str | None = None,
                    verify_sha: bool = True) -> dict[str, Any]:
    """The p21 tile index (P21_PLAN §3-§4, amendment A1): a b' index's frames plus every ``labelled`` frame of the
    p21 labels (``p21/_tools/labels.py``: ``kind`` ytr / ytc, frame, mask, channel), whose label QA (*qa_path*, the
    rounds log of ``sheets.py merge qa``) passed on these very labels and never failed on them.

    * source and ``group`` = ``yt:<channel_id>``; split = :func:`p7_split` of it (by channel);
    * ``boxes``: ytr -- the DB-Net regions (``GEOMETRY``, ``MIN_BLOCKS``) holding a 255 pixel; ytc -- every DB-Net
      region (the proposals c_ver would put to the confirmer on that clean frame);
    * ``p21_fallback``: ytr -- the 255 pixels' bbox + 10 %; ytc -- :func:`p21_peak_boxes` around the teacher-max peak;
    * a ytr frame with no 255 pixel is left out (counted); a ytc mask with a 255 pixel is refused.
    Leakage (A1.5), recorded in ``p21.leak``: a yt video already in the b' index or in *known_ids* (p19's sweep) is
    left out; every yt frame and every b' frame (its image, and a fake's background) is pHashed against
    *e2_exclude* (:func:`load_e2_exclude`) -- a yt video with a matching frame or an id / channel in it is left out
    whole, a b' frame matching (or whose ``yt:`` source is in it) is left out.  Test always wins.
    DB-Net grids (``yt:<video_id>/w<k>_f<j>``) in *grids_dir* must have been made on these very frames
    (``R6C_GRID_RECORD``); missing ones are computed."""
    base_path, labels_path, qa_path = Path(bprime_index), Path(labels_path), Path(qa_path)
    base = json.loads(base_path.read_text())
    if base.get("schema") != P7_INDEX_SCHEMA:
        raise ValueError(f"{bprime_index}: not a p7 index ({base.get('schema')})")
    if base.get("bprime") is None:
        raise ValueError(f"{bprime_index}: not a b' index (p21 builds on the b' index)")
    if base.get("p21") is not None or any(f["kind"] in P21_KINDS for f in base["frames"]):
        raise ValueError(f"{bprime_index} already holds p21 frames: give the b' index")
    labels, labels_sha, qa_info = _p21_label_qa(labels_path, qa_path)
    frames, kept_base, p21, counts = _p21_extend(base["frames"], labels, labels_path, labels_sha, qa_info, grids_dir,
                                                 e2_exclude=e2_exclude, known_ids=known_ids, device=device,
                                                 verify_sha=verify_sha, base_name="b'")
    by = Counter((f["kind"], f["split"]) for f in frames)
    res = {k: v for k, v in base.items() if k not in ("frames", "counts", "by_kind_split", "sources")}
    res.update(bprime_index={"file": str(base_path.resolve()), "sha256": RP._sha256(base_path),
                             "frames": len(base["frames"]), "frames_kept": len(kept_base)},
               p21=p21, counts={**base.get("counts", {}), **dict(counts)},
               by_kind_split={f"{k}:{s}": n for (k, s), n in sorted(by.items())},
               sources={f"{k}:{s}": len({f['source'] for f in frames if f['kind'] == k and f['split'] == s})
                        for k, s in sorted(by)},
               frames=frames)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res))
    return {k: v for k, v in res.items() if k != "frames"}


def _paired_audit_record(index_path: str | Path, p18_index: str | Path, kept_path: str | Path, mix_name: str,
                         out_path: Path, *, n: int, seed: int, tiles_seed: int, schema: str,
                         rule: str) -> dict[str, Any]:
    """§4.8's :func:`darkness_audit` of p18A's mix on *p18_index*, then of *mix_name* (``P21_MIXES``) on *index_path*
    -- each on its train split's epoch-1 draw (p18A ``DARKNESS_AUDIT_TILES``, the p21 mixes ``P21_DARKNESS_TILES``
    tiles, seed *tiles_seed*, the positives of *kept_path*); the bar is enforced only if p18A's own mix fails it."""
    kept = json.loads(Path(kept_path).read_text())["kept"]
    results: dict[str, Any] = {}
    for name, ip, mix, length in (("p18A", p18_index, P7_MIXES["p18A"], DARKNESS_AUDIT_TILES["p18A"]),
                                  (mix_name, index_path, {**P21_MIXES, **P22_MIXES}[mix_name], P21_DARKNESS_TILES)):
        shares = {k: v for k, v in mix.items() if k != "v2"}
        tiles = RealFrameTiles(ip, "train", shares, length, int(tiles_seed), kept=kept)
        results[name] = {**darkness_audit(tiles, n, seed), "shares": dict(mix), "length": length,
                         "index_sha256": RP._sha256(Path(ip))}
    lo, hi = DARKNESS_BAR
    p18 = results["p18A"]["darkness_auc"]
    enforced = p18 is None or not lo <= p18 <= hi
    auc = results[mix_name]["darkness_auc"]
    ok = (not enforced) or (auc is not None and lo <= auc <= hi)
    doc = {"schema": schema, "index": str(Path(index_path).resolve()),
           "index_sha256": RP._sha256(Path(index_path)),
           "p18_index": {"file": str(Path(p18_index).resolve()), "sha256": RP._sha256(Path(p18_index))},
           "kept": {"file": str(Path(kept_path).resolve()), "sha256": RP._sha256(Path(kept_path))},
           "n": int(n), "seed": int(seed), "tiles_seed": int(tiles_seed), "epoch": DARKNESS_AUDIT_EPOCH,
           "bar": list(DARKNESS_BAR), "results": results, "enforced": bool(enforced), "pass": bool(ok),
           "rule": rule}
    doc = json.loads(json.dumps(doc))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(doc, indent=1))
    return doc


def p21_darkness_audit_record(index_path: str | Path, p18_index: str | Path, kept_path: str | Path,
                              out_path: str | Path | None = None, *, n: int = DARKNESS_AUDIT_N,
                              seed: int = DARKNESS_AUDIT_SEED, tiles_seed: int = DARKNESS_TILES_SEED) -> dict[str, Any]:
    """A1.3, the p21 gate file ``darkness_audit_p21.json`` (default: beside the index): §4.8's :func:`darkness_audit`
    of p18A's mix on *p18_index* first, then of p21KD on the p21 index -- each on its train split's epoch-1 draw
    (p18A ``DARKNESS_AUDIT_TILES``, p21KD ``P21_DARKNESS_TILES`` tiles, seed *tiles_seed*, the positives of
    *kept_path*).  The bar is enforced only if p18A's own mix fails it (§4.8)."""
    out = Path(out_path) if out_path else Path(index_path).parent / P21_GATE_FILES["audit"]
    return _paired_audit_record(index_path, p18_index, kept_path, "p21KD", out, n=n, seed=seed, tiles_seed=tiles_seed,
                                schema="asg.p21_darkness_audit/1",
                                rule="BPRIME_DESIGN 4.8 on p21KD (P21_PLAN A1.3): the bar is enforced only if p18A's "
                                     "own mix fails it")


def _gate_p21_labels(p: Mapping[str, Any], errs: list[str], out: dict[str, Any]) -> None:
    """A1.4 (p21_gates, p21a_gates): the labels unchanged; the label QA, as the rounds log is now, passed on them
    and never failed on them."""
    lp, qp = Path(p["labels"]["file"]), Path(p["label_qa"]["file"])
    if not lp.is_file() or RP._sha256(lp) != p["labels"]["sha256"]:
        errs.append(f"the labels {lp.name} are missing or changed since the index was built")
    elif not qp.is_file():
        errs.append(f"the label-QA rounds log {qp.name} is missing")
    else:
        try:
            out["label_qa"] = _p21_label_qa(lp, qp)[2]
        except (P21GateError, ValueError) as exc:
            errs.append(str(exc))


def _gate_p21_leak(idx: Mapping[str, Any], p: Mapping[str, Any], errs: list[str], out: dict[str, Any]) -> None:
    """A1.5 (p21_gates, p21a_gates): the leak check ran on this index against the E2_EXCLUDE.json that exists now."""
    lk = p.get("leak")
    if not isinstance(lk, dict):
        errs.append("the leak check (A1.5) has not run on this index: rebuild it with --e2-exclude / --known-ids")
    else:
        ef = Path(lk["e2_exclude"]["file"])
        if ef.name != E2_EXCLUDE_NAME or not ef.is_file() or RP._sha256(ef) != lk["e2_exclude"]["sha256"]:
            errs.append(f"{ef.name} is missing or changed since the leak check: rebuild the index")
        elif lk.get("frames_after") != len(idx["frames"]):
            errs.append("the index's frames are not the ones the leak check kept")
        else:
            out["leak"] = {"e2_exclude": lk["e2_exclude"], "dropped": lk["dropped"]}


def _gate_p21_audit(ip: Path, sha: str, mix_name: str, file_name: str, cli: str, errs: list[str],
                    out: dict[str, Any]) -> dict[str, Any] | None:
    """A1.3 (p21_gates, p21a_gates): the darkness audit *file_name* beside the index was made for it, on
    ``P21_MIXES[mix_name]``, and passes (its bar enforced iff p18A's own mix fails it).  Returns the record."""
    ap_ = ip.parent / file_name
    if not ap_.is_file():
        errs.append(f"{ap_.name} missing ({cli})")
        return None
    au = json.loads(ap_.read_text())
    res = au.get("results") or {}
    if au.get("index_sha256") != sha:
        errs.append(f"{ap_.name} was made for another index ({str(au.get('index_sha256'))[:12]})")
    elif any(not isinstance(res.get(m), dict) or res[m].get("darkness_auc") is None for m in ("p18A", mix_name)):
        errs.append(f"{ap_.name} lacks p18A or {mix_name}")
    elif res[mix_name].get("shares") != {**P21_MIXES, **P22_MIXES}[mix_name]:
        errs.append(f"{ap_.name}: {mix_name} was audited on other shares than P21_MIXES")
    else:
        lo, hi = DARKNESS_BAR
        enforced = not lo <= res["p18A"]["darkness_auc"] <= hi
        if bool(au.get("enforced")) != enforced:
            errs.append(f"{ap_.name}: the enforced flag contradicts p18A's AUC")
        elif enforced and not lo <= res[mix_name]["darkness_auc"] <= hi:
            errs.append(f"the darkness AUC of {mix_name} ({res[mix_name]['darkness_auc']}) is outside "
                        f"{list(DARKNESS_BAR)}, enforced because p18A's mix fails it")
        elif au.get("pass") is not True:
            errs.append(f"{ap_.name} is not recorded as passed")
        else:
            out["darkness"] = {"file": str(ap_.resolve()), "sha256": RP._sha256(ap_), "enforced": enforced,
                               **{m: res[m]["darkness_auc"] for m in ("p18A", mix_name)}}
    return au


def p21_gates(index_path: str | Path) -> dict[str, Any]:
    """The p21 index's pre-training gates: its b' base index is the very file it was built on and passes every b'
    gate (:func:`bprime_gates`); its labels are unchanged and the label QA, read from the QA rounds log as it is now,
    passed on them and never failed on them (A1.4); the leak check ran on this index (its ``p21.leak`` record holds
    exactly these frames) against the E2_EXCLUDE.json that exists now (A1.5); the darkness audit
    (``darkness_audit_p21.json``) was made for this index and passes (A1.3).  Raises :class:`P21GateError`; returns
    the gates' provenance."""
    ip = Path(index_path)
    sha = RP._sha256(ip)
    idx = json.loads(ip.read_text())
    p = idx.get("p21")
    if p is None:
        raise P21GateError(f"{ip.name}: not a p21 index")
    errs: list[str] = []
    out: dict[str, Any] = {"index_sha256": sha}
    bp = Path((idx.get("bprime_index") or {}).get("file") or "")
    if not bp.is_file() or RP._sha256(bp) != idx["bprime_index"].get("sha256"):
        errs.append(f"the b' index {bp} is missing or differs from the one the p21 index was built on")
    else:
        try:
            out["bprime"] = bprime_gates(bp)
        except BPrimeGateError as exc:
            errs.append(f"the b' index's gates: {exc}")
    _gate_p21_labels(p, errs, out)
    _gate_p21_leak(idx, p, errs, out)
    _gate_p21_audit(ip, sha, "p21KD", P21_GATE_FILES["audit"], "real_frames p21 audit", errs, out)
    if errs:
        raise P21GateError(f"{ip.name}: " + "; ".join(errs))
    return out


# --------------------------------------------------------------------------- #
# p21KDa (P21_PLAN amendment A4): the p21 round on the p18 index -- no b' fakes
# --------------------------------------------------------------------------- #

P21A_SCHEMA = "asg.p21a_index/1"
P21A_BASE_AUDIT_SCHEMA = "asg.p21a_base_audit/1"
P21A_ANCHORS_SCHEMA = "asg.p21a_anchors/1"
#: The gate file a p21KDa run needs beside its index, made for that index (``index_sha256``).
P21A_GATE_FILES = {"audit": "darkness_audit_p21a.json"}
P21A_RULE = ("P21_PLAN A4: p21KDa = the p21 kinds (ytr / ytc) on the p18 index plus unlabelled anchors; no b' fakes, "
             "so the b' fake-data gates (G7d, G7e, realism, fake QA sheets) do not apply; the p18 base's own gates "
             "(G7, G7b, its QA sheet), the label QA (A1.4), the leak check of every base, anchor, ytr and ytc frame "
             "(A1.5) and the darkness audit (A1.3) do")


def _p18_base(p18_index: str | Path) -> tuple[Path, dict[str, Any]]:
    """A4's base: the p18 index (a p7 index with r6c fakes, nothing of b' or p21)."""
    p = Path(p18_index)
    base = json.loads(p.read_text())
    if base.get("schema") != P7_INDEX_SCHEMA:
        raise ValueError(f"{p18_index}: not a p7 index ({base.get('schema')})")
    if any(base.get(k) is not None for k in ("bprime", "p21", "p21a")) or any(f["kind"] not in P18_KINDS
                                                                         for f in base["frames"]):
        raise ValueError(f"{p18_index} holds more than the p18 kinds: give the p18 index")
    if not base.get("r6c"):
        raise ValueError(f"{p18_index}: not a p18 index (no r6c fakes)")
    return p, base


def p21a_base_audit(p18_index: str | Path, kept_path: str | Path, out_path: str | Path, *,
                    n: int = DARKNESS_AUDIT_N, seed: int = DARKNESS_AUDIT_SEED,
                    tiles_seed: int = DARKNESS_TILES_SEED) -> dict[str, Any]:
    """A4, the base-mix choice (made once, before any training; train-side data only): §4.8's
    :func:`darkness_audit` of every ``P21A_BASE_CANDIDATES`` mix on its own train draw of *p18_index* (epoch 1,
    ``P21A_BASE_AUDIT_TILES`` tiles, seed *tiles_seed*, the positives of *kept_path*).  ``chosen`` = the first
    candidate, in that fixed order, whose darkness AUC is inside ``DARKNESS_BAR``; ``None`` when none is (p21KDa
    then does not train: no new proportions are made up).  Refuses an existing *out_path*."""
    out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"{out} exists: the base choice is made once (move it away to redo it)")
    p, _base = _p18_base(p18_index)
    kept = json.loads(Path(kept_path).read_text())["kept"]
    lo, hi = DARKNESS_BAR
    results: dict[str, Any] = {}
    for name in P21A_BASE_CANDIDATES:
        p21a_shares(name)   # refuses a mix the p21KDa trainer could not draw
        length = P21A_BASE_AUDIT_TILES[name]
        tiles = RealFrameTiles(p, "train", P7_MIXES[name], length, int(tiles_seed), kept=kept)
        r = darkness_audit(tiles, n, seed)
        results[name] = {**r, "shares": dict(P7_MIXES[name]), "length": length,
                         "pass": r["darkness_auc"] is not None and lo <= r["darkness_auc"] <= hi}
    chosen = next((m for m in P21A_BASE_CANDIDATES if results[m]["pass"]), None)
    doc = {"schema": P21A_BASE_AUDIT_SCHEMA, "plan": f"{P21_PLAN_DOC} A4",
           "p18_index": {"file": str(p.resolve()), "sha256": RP._sha256(p)},
           "kept": {"file": str(Path(kept_path).resolve()), "sha256": RP._sha256(Path(kept_path))},
           "n": int(n), "seed": int(seed), "tiles_seed": int(tiles_seed), "epoch": DARKNESS_AUDIT_EPOCH,
           "split": "train", "bar": list(DARKNESS_BAR), "candidates": list(P21A_BASE_CANDIDATES), "results": results,
           "chosen": chosen, "pass": chosen is not None,
           "rule": "the first candidate (fixed order) whose darkness AUC on its own p18-index train draw is inside "
                   "the bar; none passing: p21KDa does not train"}
    doc = json.loads(json.dumps(doc))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1))
    return doc


def _p21a_base_choice(audit_path: str | Path, p18_path: Path, expect_sha: str | None = None) -> dict[str, Any]:
    """The base audit (:func:`p21a_base_audit`) as a gate: made on this very p18 index, every candidate audited,
    its ``chosen`` the first candidate inside the bar and equal to ``P21A_BASE_MIX`` (the mix the code fixed).
    Raises :class:`P21GateError`."""
    ap_ = Path(audit_path)
    if not ap_.is_file():
        raise P21GateError(f"the base audit {ap_.name} is missing (real_frames p21a base-audit)")
    sha = RP._sha256(ap_)
    if expect_sha is not None and sha != expect_sha:
        raise P21GateError(f"the base audit {ap_.name} changed since the index was built")
    doc = json.loads(ap_.read_text())
    if doc.get("schema") != P21A_BASE_AUDIT_SCHEMA:
        raise P21GateError(f"{ap_.name}: not a p21KDa base audit ({doc.get('schema')})")
    if (doc.get("p18_index") or {}).get("sha256") != RP._sha256(p18_path):
        raise P21GateError(f"{ap_.name} was made on another p18 index")
    if doc.get("candidates") != list(P21A_BASE_CANDIDATES) or doc.get("bar") != list(DARKNESS_BAR):
        raise P21GateError(f"{ap_.name} audited other candidates or another bar than A4's")
    res = doc.get("results") or {}
    lo, hi = DARKNESS_BAR
    missing = [m for m in P21A_BASE_CANDIDATES
               if not isinstance(res.get(m), dict) or res[m].get("shares") != P7_MIXES[m]
               or res[m].get("length") != P21A_BASE_AUDIT_TILES[m]]
    if missing:
        raise P21GateError(f"{ap_.name}: {missing} not audited at A4's shares and length")
    first = next((m for m in P21A_BASE_CANDIDATES
                  if res[m].get("darkness_auc") is not None and lo <= res[m]["darkness_auc"] <= hi), None)
    if doc.get("chosen") != first:
        raise P21GateError(f"{ap_.name}: the recorded choice {doc.get('chosen')} is not the first candidate inside "
                           f"the bar ({first})")
    if first is None:
        raise P21GateError(f"{ap_.name}: no existing base mix passes the darkness audit -- p21KDa does not train (A4)")
    if first != P21A_BASE_MIX:
        raise P21GateError(f"{ap_.name} chose {first}, but the code's P21A_BASE_MIX is {P21A_BASE_MIX}")
    return {"file": str(ap_.resolve()), "sha256": sha, "chosen": first, "kept_sha256": doc["kept"]["sha256"],
            "darkness_auc": {m: res[m]["darkness_auc"] for m in P21A_BASE_CANDIDATES}}


def _anchor_spec_record(spec: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for origin, sp in spec.items():
        sp = dict(sp)
        if origin == "a1" and not isinstance(sp.get("stills"), (str, Path)):
            sp["stills"] = f"{len(sp.get('stills') or [])} stills given inline"
        out[origin] = sp
    return json.loads(json.dumps(out, default=str))


def build_p21a_anchors(p18_index: str | Path, anchor_spec: Mapping[str, Any] | str | Path, out_path: str | Path, *,
                       device: str | None = None, verify_sha: bool = True) -> dict[str, Any]:
    """A4, the anchor pool (``anc``, BPRIME_DESIGN §4.7) of a p21KDa index from existing data, with the b' anchor code
    (:func:`_build_anchors`): ``{"a2": {"root": smoke_synth}}`` (train / val folders, whole images) and / or ``a1``
    (real stills; never a frame of the p18 index).  Needs anchors in both splits (the anchor stream and the frozen
    anchor-val tiles).  The leak check against E2_EXCLUDE runs when the index is built.  Refuses an existing
    *out_path*."""
    out = Path(out_path)
    if out.exists():
        raise FileExistsError(f"{out} exists: refusing to overwrite it")
    p, base = _p18_base(p18_index)
    spec = dict(_load_json_arg(anchor_spec) or {})
    if not spec:
        raise ValueError("an anchor spec (a2 and / or a1) is required")
    anchors, meta = _build_anchors(spec, list(base["frames"]), set(), device, verify_sha)
    splits = Counter(f["split"] for f in anchors)
    if not splits.get("train") or not splits.get("val"):
        raise ValueError(f"the anchors need train and val frames, got {dict(splits)}")
    doc = {"schema": P21A_ANCHORS_SCHEMA, "plan": f"{P21_PLAN_DOC} A4",
           "p18_index": {"file": str(p.resolve()), "sha256": RP._sha256(p)}, "spec": _anchor_spec_record(spec),
           "meta": meta, "by_split": dict(sorted(splits.items())), "frames": anchors}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc))
    return {k: v for k, v in doc.items() if k != "frames"} | {"frames": len(anchors)}


def build_p21a_index(p18_index: str | Path, anchors_path: str | Path, base_audit: str | Path,
                     labels_path: str | Path, qa_path: str | Path, grids_dir: str | Path, out_path: str | Path, *,
                     e2_exclude: str | Path, known_ids: str | Path, device: str | None = None,
                     verify_sha: bool = True) -> dict[str, Any]:
    """The p21KDa tile index (P21_PLAN amendment A4): every frame of the p18 index as it is (pos, bgx, mined, n8,
    n8r, r6c, r6cc), the anchors of *anchors_path* (:func:`build_p21a_anchors`, made on this p18 index) and every
    ``labelled`` ytr / ytc frame -- as :func:`build_p21_index` adds them, the label QA passed on these labels and
    never failed on them (A1.4).  The leak check (A1.5) covers every p18, anchor, ytr and ytc frame: yt videos in the
    base or in *known_ids* out; a frame matching E2_EXCLUDE (pHash, or a ``yt:`` id / channel in it) out.  The base
    audit (*base_audit*, :func:`p21a_base_audit`) must have chosen ``P21A_BASE_MIX`` on this p18 index.  No b' fake
    is used; the index records ``p21a`` (mix, shares, base choice, anchors) and ``p21`` (labels, QA, leak)."""
    p18_path, base = _p18_base(p18_index)
    labels_path, qa_path, anchors_path = Path(labels_path), Path(qa_path), Path(anchors_path)
    choice = _p21a_base_choice(base_audit, p18_path)
    missing = [f["id"] for f in base["frames"]
               if not Path(f["path"]).is_file() or (f["kind"] == "pos" and not Path(f["mask"]).is_file())
               or (f["kind"] in R6_POS and not Path(f["alpha"]).is_file())]
    if missing:
        raise OSError(f"{len(missing)} frames (or masks / alphas) of {p18_path.name} are missing (e.g. {missing[:3]})")
    an = json.loads(anchors_path.read_text())
    if an.get("schema") != P21A_ANCHORS_SCHEMA:
        raise ValueError(f"{anchors_path}: not a p21KDa anchor pool ({an.get('schema')})")
    if (an.get("p18_index") or {}).get("sha256") != RP._sha256(p18_path):
        raise ValueError(f"{anchors_path} was made for another p18 index")
    anchors = list(an["frames"])
    if verify_sha:
        bad = [f["id"] for f in anchors if RP._sha256(Path(f["path"])) != f["sha256"]]
        if bad:
            raise ValueError(f"{len(bad)} anchor frames differ from their recorded sha256 (e.g. {bad[:3]})")
    labels, labels_sha, qa_info = _p21_label_qa(labels_path, qa_path)
    frames, kept_base, p21, counts = _p21_extend(list(base["frames"]) + anchors, labels, labels_path, labels_sha,
                                                 qa_info, grids_dir, e2_exclude=e2_exclude, known_ids=known_ids,
                                                 device=device, verify_sha=verify_sha, base_name="base")
    kept_anc = [f for f in kept_base if f["kind"] == "anc"]
    anc_splits = Counter(f["split"] for f in kept_anc)
    if not anc_splits.get("train") or not anc_splits.get("val"):
        raise ValueError(f"the leak check leaves anchors in {dict(anc_splits)} only: train and val are needed")
    by = Counter((f["kind"], f["split"]) for f in frames)
    p21a = {"schema": P21A_SCHEMA, "plan": f"{P21_PLAN_DOC} A4", "mix": P21A_MIX, "shares": P21_MIXES[P21A_MIX],
            "base_mix": P21A_BASE_MIX, "base_shares": P7_MIXES[P21A_BASE_MIX], "anchor_share": P21A_ANCHOR_SHARE,
            "base_audit": choice,
            "anchors": {"file": str(anchors_path.resolve()), "sha256": RP._sha256(anchors_path),
                        "spec": an.get("spec"), "meta": an.get("meta"), "frames": len(anchors),
                        "kept": len(kept_anc), "dropped_e2": len(anchors) - len(kept_anc),
                        "by_split": dict(sorted(anc_splits.items()))},
            "frames_kept": {"p18": len(kept_base) - len(kept_anc), "anc": len(kept_anc)},
            "no_bprime_fakes": True, "rule": P21A_RULE}
    res = {k: v for k, v in base.items() if k not in ("frames", "counts", "by_kind_split", "sources")}
    res.update(p18_index={"file": str(p18_path.resolve()), "sha256": RP._sha256(p18_path),
                          "frames": len(base["frames"]), "by_kind_split": base.get("by_kind_split")},
               p21a=p21a, p21=p21, counts={**base.get("counts", {}), **dict(counts), "anc": len(kept_anc)},
               by_kind_split={f"{k}:{s}": n for (k, s), n in sorted(by.items())},
               sources={f"{k}:{s}": len({f['source'] for f in frames if f['kind'] == k and f['split'] == s})
                        for k, s in sorted(by)},
               frames=frames)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res))
    return {k: v for k, v in res.items() if k != "frames"}


def p21a_darkness_audit_record(index_path: str | Path, p18_index: str | Path, kept_path: str | Path,
                               out_path: str | Path | None = None, *, n: int = DARKNESS_AUDIT_N,
                               seed: int = DARKNESS_AUDIT_SEED,
                               tiles_seed: int = DARKNESS_TILES_SEED) -> dict[str, Any]:
    """A4 + A1.3, the p21KDa gate file ``darkness_audit_p21a.json`` (default: beside the index): p18A's mix on the
    p18 index first (the very draw the base audit made), then p21KDa on the p21KDa index, as
    :func:`p21_darkness_audit_record`; the bar is enforced only if p18A's own mix fails it (§4.8)."""
    idx = json.loads(Path(index_path).read_text())
    if (idx.get("p21a") or {}).get("schema") != P21A_SCHEMA:
        raise ValueError(f"{index_path}: not a p21KDa index")
    if RP._sha256(Path(p18_index)) != idx["p18_index"]["sha256"]:
        raise ValueError(f"{p18_index} is not the p18 index the p21KDa index was built on")
    out = Path(out_path) if out_path else Path(index_path).parent / P21A_GATE_FILES["audit"]
    return _paired_audit_record(index_path, p18_index, kept_path, P21A_MIX, out, n=n, seed=seed,
                                tiles_seed=tiles_seed, schema="asg.p21a_darkness_audit/1",
                                rule="BPRIME_DESIGN 4.8 on p21KDa (P21_PLAN A1.3, A4): the bar is enforced only if "
                                     "p18A's own mix fails it")


def p21a_gates(index_path: str | Path) -> dict[str, Any]:
    """The p21KDa index's pre-training gates (P21_PLAN A4) -- a separate path: no b' fake is in the index, so no b'
    fake-data gate applies (G7d, G7e, realism, fake QA sheets) and :func:`bprime_gates` is not called.  Checked: the
    index holds the code's p21KDa shares and base mix; its p18 base is the very file it was built on and passes its
    own gates (:func:`p18_gates`: G7, G7b, the r6c QA sheet); the base audit chose ``P21A_BASE_MIX`` on that p18 index
    and is unchanged; anchors are left in train and val; the labels are unchanged and their QA passed and never
    failed (A1.4); the leak check ran on this index against the E2_EXCLUDE.json that exists now (A1.5); the darkness
    audit (``darkness_audit_p21a.json``) was made for this index and passes (A1.3), its p18A draw scoring as in the
    base audit, on the same kept list.  Raises :class:`P21GateError`; returns the gates' provenance."""
    ip = Path(index_path)
    sha = RP._sha256(ip)
    idx = json.loads(ip.read_text())
    a, p = idx.get("p21a"), idx.get("p21")
    if not isinstance(a, dict) or a.get("schema") != P21A_SCHEMA or not isinstance(p, dict):
        raise P21GateError(f"{ip.name}: not a p21KDa index")
    errs: list[str] = []
    out: dict[str, Any] = {"index_sha256": sha, "mix": P21A_MIX, "rule": P21A_RULE}
    if (a.get("mix"), a.get("shares"), a.get("base_mix")) != (P21A_MIX, P21_MIXES[P21A_MIX], P21A_BASE_MIX):
        errs.append(f"the index was built for other p21KDa shares or another base mix ({a.get('base_mix')})")
    if any(f["kind"] in R6_TWIN - {"r6cc"} or f["kind"] in R6_POS - {"r6c"} for f in idx["frames"]):
        errs.append("the index holds b' fakes or twins (r6l / r6x): p21KDa trains on the p18 base only")
    choice = None
    bp = Path((idx.get("p18_index") or {}).get("file") or "")
    if not bp.is_file() or RP._sha256(bp) != idx["p18_index"].get("sha256"):
        errs.append(f"the p18 index {bp} is missing or differs from the one the p21KDa index was built on")
    else:
        try:
            out["p18"] = p18_gates(bp)
        except P18GateError as exc:
            errs.append(f"the p18 base's gates: {exc}")
        try:
            choice = _p21a_base_choice((a.get("base_audit") or {}).get("file") or "", bp,
                                       (a.get("base_audit") or {}).get("sha256"))
            out["base_choice"] = choice
        except P21GateError as exc:
            errs.append(str(exc))
    anc = Counter(f["split"] for f in idx["frames"] if f["kind"] == "anc")
    if not anc.get("train") or not anc.get("val"):
        errs.append(f"anchors are needed in train and val, the index has {dict(anc)}")
    _gate_p21_labels(p, errs, out)
    _gate_p21_leak(idx, p, errs, out)
    au = _gate_p21_audit(ip, sha, P21A_MIX, P21A_GATE_FILES["audit"], "real_frames p21a audit", errs, out)
    if au is not None and choice is not None and "darkness" in out:
        base_p18 = choice["darkness_auc"].get("p18A")
        if base_p18 is not None and au["results"]["p18A"]["darkness_auc"] != base_p18:
            errs.append(f"the audit's p18A AUC ({au['results']['p18A']['darkness_auc']}) is not the base audit's "
                        f"({base_p18}): another draw")
        if (au.get("kept") or {}).get("sha256") != choice["kept_sha256"]:
            errs.append("the darkness audit and the base audit used different kept lists")
    if errs:
        raise P21GateError(f"{ip.name}: " + "; ".join(errs))
    return out


# --------------------------------------------------------------------------- #
# p22a (P22_NOTES "Quick arm"): p21KDa plus ccn -- QA-kept close-up clean frames
# --------------------------------------------------------------------------- #

P22A_SCHEMA = "asg.p22a_index/1"
P22A_RULE = ("P22 quick arm: the p21KDa index unchanged plus ccn frames (the bg-QA kits' keep == true frames, all-0 "
             "masks, treated as ytc), after the same leak check as ytc (known ids, E2_EXCLUDE ids and pHash); p21KDa's "
             "own gates (G7, G7b, QA sheet, labels, leak, darkness) run on the parent index")


def ccn_clip_id(path: str | Path) -> str:
    """A ccn frame's clip / video id from its file name: ``pexels_<id>_f<n>`` -> ``pexels_<id>``, ``<video>_<frame>``
    -> ``<video>``."""
    stem = Path(path).stem
    return stem.rsplit("_f", 1)[0] if stem.startswith("pexels_") else stem.rsplit("_", 1)[0]


def ccn_kept_frames(merged: Sequence[str | Path]) -> list[str]:
    """The frame paths with ``keep is True`` in the QA kits' merged.json files (sorted, unique)."""
    out: set[str] = set()
    for m in merged:
        doc = json.loads(Path(m).read_text())
        out |= {str(p) for p, v in doc.items() if isinstance(v, Mapping) and v.get("keep") is True}
    return sorted(out)


def _ccn_leaks(paths: Sequence[str], ex: Mapping[str, Any], known: frozenset, base_vids: set[str]) -> dict[str, str]:
    """``{path: why}`` for the ccn frames the ytc leak check would drop (video in the base / known ids, an id in
    E2_EXCLUDE, a pHash match)."""
    out: dict[str, str] = {}
    for p in paths:
        c = ccn_clip_id(p)
        num = c.split("_", 1)[1] if c.startswith("pexels_") else c
        if c in base_vids or c in known:
            out[p] = "known_id"
        elif c.lower() in ex["ids"] or num.lower() in ex["ids"]:
            out[p] = "e2_id"
        elif _leak_rows(_image_hashes(p), ex):
            out[p] = "e2_phash"
    return out


def build_p22a_index(p21a_index: str | Path, merged: Sequence[str | Path], grids_dir: str | Path,
                     out_path: str | Path, *, e2_exclude: str | Path, known_ids: str | Path,
                     device: str | None = None) -> dict[str, Any]:
    """The p22a tile index: every frame of the p21KDa index *p21a_index* as it is, plus one ``ccn`` frame per kept
    frame of *merged* (:func:`ccn_kept_frames`) that survives the leak check -- an entry as a ytc frame's (DB-Net
    boxes per ``GEOMETRY``, else crops round the grid's peak; an all-0 mask written beside the index; source and
    group ``ccn:<clip id>``)."""
    parent = Path(p21a_index)
    pidx = json.loads(parent.read_text())
    if (pidx.get("p21a") or {}).get("schema") != P21A_SCHEMA or pidx.get("p22a") is not None:
        raise ValueError(f"{parent}: give the p21KDa index (real_frames p21a index)")
    ex = load_e2_exclude(e2_exclude)
    known, known_sha = _known_youtube_ids(known_ids)
    base_vids = {m.group(1) for f in pidx["frames"] for m in [_YT_VIDEO_SOURCE.match(str(f.get("source", "")))] if m}
    paths = ccn_kept_frames(merged)
    dropped = _ccn_leaks(paths, ex, known, base_vids)
    paths = [p for p in paths if p not in dropped]
    out_dir = Path(out_path).parent
    mdir = out_dir / "ccn_masks"
    mdir.mkdir(parents=True, exist_ok=True)
    refs = {f"ccn:{Path(p).stem}": Path(p) for p in paths}
    shas = _fresh_grids(grids_dir, refs, device)
    new: list[dict[str, Any]] = []
    for ref, pth in refs.items():
        img = cv2.imread(str(pth), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"{pth} unreadable")
        shape = tuple(int(v) for v in img.shape[:2])
        mp = mdir / f"{pth.stem}.png"
        cv2.imwrite(str(mp), np.zeros(shape, np.uint8))
        grid = load_grid(grids_dir, ref, shape)
        boxes = {tag: _box_list(b for b, _i, _r in frame_regions(grid, shape, thr)) for tag, thr, _s in GEOMETRY}
        gy, gx = np.unravel_index(int(np.argmax(grid)), grid.shape[:2])
        peak = [(gx + 0.5) * shape[1] / grid.shape[1], (gy + 0.5) * shape[0] / grid.shape[0]]
        src = f"ccn:{ccn_clip_id(pth)}"
        new.append({"kind": "ccn", "id": ref, "ref": ref, "path": str(pth), "sha256": shas[ref],
                    "shape": list(shape), "source": src, "group": src, "split": p7_split(src),
                    "mask": str(mp.resolve()), "mask_sha256": RP._sha256(mp), "boxes": boxes,
                    "p21_fallback": p21_peak_boxes(peak, shape), "rear": [], "video": ccn_clip_id(pth), "window": "",
                    "smoke_px": 0, "ignore_px": 0})
    by = Counter(f["split"] for f in new)
    if not by.get("train") or not by.get("val"):
        raise ValueError(f"ccn frames are in {dict(by)} only after the leak check: train and val are needed")
    rec = {"schema": P22A_SCHEMA, "mix": P22A_MIX, "shares": P22_MIXES[P22A_MIX], "rule": P22A_RULE,
           "parent": {"file": str(parent.resolve()), "sha256": RP._sha256(parent), "frames": len(pidx["frames"])},
           "kits": [{"file": str(Path(m).resolve()), "sha256": RP._sha256(Path(m))} for m in merged],
           "ccn": {"frames": len(new), "sources": len({f["source"] for f in new}), "by_split": dict(by),
                   "dropped": dropped},
           "leak": {"e2_exclude": {"file": ex["file"], "sha256": ex["sha256"], "frames": len(ex["refs"]),
                                   "ids": len(ex["ids"]), "scheme": E2X_PHASH_SCHEME},
                    "known_ids": {"file": str(Path(known_ids).resolve()), "sha256": known_sha},
                    "match": {"ph_max": LEAK_PH_MAX, "dh_max": LEAK_DH_MAX}},
           "frames_after": len(pidx["frames"]) + len(new)}
    res = {k: v for k, v in pidx.items() if k != "frames"}
    res.update(p22a=rec, frames=pidx["frames"] + new,
               counts={**pidx.get("counts", {}), "ccn": len(new)},
               by_kind_split={**pidx.get("by_kind_split", {}), **{f"ccn:{s}": n for s, n in sorted(by.items())}})
    Path(out_path).write_text(json.dumps(res))
    return {k: v for k, v in res.items() if k != "frames"}


def p22a_gates(index_path: str | Path) -> dict[str, Any]:
    """The p22a index's pre-training gates: its p21KDa parent is the very file it was built on and passes every
    p21KDa gate (:func:`p21a_gates`: the p18 base's G7 / G7b / QA sheet, the labels, the leak check, the darkness
    audit); the shares are the code's; every ccn frame is unchanged, a kept frame of the kits (unchanged), has an
    all-0 mask, and passes the leak check again against the E2_EXCLUDE.json that exists now (known ids, ids, pHash);
    ccn is in train and val.  Raises :class:`P21GateError`."""
    ip = Path(index_path)
    idx = json.loads(ip.read_text())
    a = idx.get("p22a")
    if not isinstance(a, dict) or a.get("schema") != P22A_SCHEMA:
        raise P21GateError(f"{ip.name}: not a p22a index")
    errs: list[str] = []
    out: dict[str, Any] = {"index_sha256": RP._sha256(ip), "mix": P22A_MIX, "rule": P22A_RULE}
    if (a.get("mix"), a.get("shares")) != (P22A_MIX, P22_MIXES[P22A_MIX]):
        errs.append("the index was built for other p22a shares")
    pp = Path(a["parent"]["file"])
    parent = None
    if not pp.is_file() or RP._sha256(pp) != a["parent"]["sha256"]:
        errs.append(f"the p21KDa index {pp.name} is missing or changed since the p22a index was built")
    else:
        try:
            out["p21a"] = p21a_gates(pp)
        except P21GateError as exc:
            errs.append(f"the p21KDa parent's gates: {exc}")
        parent = json.loads(pp.read_text())
    ccn = [f for f in idx["frames"] if f["kind"] == "ccn"]
    if parent is not None and idx["frames"][:len(parent["frames"])] != parent["frames"]:
        errs.append("the index's non-ccn frames are not the parent's")
    if a.get("frames_after") != len(idx["frames"]) or len(ccn) != a["ccn"]["frames"]:
        errs.append("the index's frames are not the ones recorded")
    by = Counter(f["split"] for f in ccn)
    if not by.get("train") or not by.get("val"):
        errs.append(f"ccn is needed in train and val, the index has {dict(by)}")
    kept: set[str] = set()
    for k in a["kits"]:
        kp = Path(k["file"])
        if not kp.is_file() or RP._sha256(kp) != k["sha256"]:
            errs.append(f"the QA kit {kp.parent.name}/{kp.name} is missing or changed")
        else:
            kept |= set(ccn_kept_frames([kp]))
    ef = Path(a["leak"]["e2_exclude"]["file"])
    kf = Path(a["leak"]["known_ids"]["file"])
    if ef.name != E2_EXCLUDE_NAME or not ef.is_file() or RP._sha256(ef) != a["leak"]["e2_exclude"]["sha256"]:
        errs.append(f"{ef.name} is missing or changed since the leak check: rebuild the index")
    elif not kf.is_file() or RP._sha256(kf) != a["leak"]["known_ids"]["sha256"]:
        errs.append(f"{kf.name} is missing or changed since the leak check: rebuild the index")
    else:
        ex, (known, _s) = load_e2_exclude(ef), _known_youtube_ids(kf)
        bv = {m.group(1) for f in idx["frames"] if f["kind"] != "ccn"
              for m in [_YT_VIDEO_SOURCE.match(str(f.get("source", "")))] if m}
        leaks = _ccn_leaks([f["path"] for f in ccn], ex, known, bv)
        if leaks:
            errs.append(f"{len(leaks)} ccn frames fail the leak check (e.g. {sorted(leaks.items())[:2]})")
        out["leak"] = {"checked": len(ccn), "failed": len(leaks)}
    for f in ccn:
        if f["path"] not in kept:
            errs.append(f"{f['id']} is not a keep == true frame of the kits")
        elif not Path(f["path"]).is_file() or RP._sha256(Path(f["path"])) != f["sha256"]:
            errs.append(f"{f['id']}: the frame is missing or changed")
        else:
            m = cv2.imread(f["mask"], cv2.IMREAD_GRAYSCALE)
            if (m is None or list(m.shape) != list(f["shape"]) or m.any()
                    or RP._sha256(Path(f["mask"])) != f["mask_sha256"]):
                errs.append(f"{f['id']}: the mask is not an unchanged all-0 frame-size mask")
        if len(errs) > 8:
            break
    if errs:
        raise P21GateError(f"{ip.name}: " + "; ".join(errs[:9]))
    out["ccn"] = {"frames": len(ccn), "by_split": dict(by)}
    return out


# --------------------------------------------------------------------------- #
# p22b (P21_PLAN A9): p22a plus ccr -- product-proposer regions of clean close-up clips (negative crops)
# --------------------------------------------------------------------------- #

P22B_SCHEMA = "asg.p22b_index/1"
P22B_RULE = ("P21_PLAN A9: the p22a index unchanged plus ccr items (one DB-Net / assign_regions region +10% crop of a "
             "QA-window clean close-up clip frame, all-0 mask, no flip, <= CCR_PER_CLIP per clip, seeded), after the "
             "same leak check as ccn / ytc; p22a's gates run on the parent index")
CCR_PER_CLIP = 40
CCR_SEED = 20261231


def _ccr_name(row: Mapping[str, Any], rec: Mapping[str, Any]) -> str:
    """The extracted frame's file stem, so :func:`ccn_clip_id` gives the clip's source id (``pexels_<id>`` / video id)."""
    t0 = int(round(float(rec["t0"]) * 1000))
    tail = f"{t0:07d}x{int(row['frame']):05d}"
    return f"pexels_{rec['id']}_f{tail}" if rec["source"] == "pexels" else f"{rec['id']}_{tail}"


def ccr_select(clips: Mapping[str, Any], rows: Sequence[Mapping[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """``{clip: <= CCR_PER_CLIP rows}``: the rows of QA-window clips (``kind == "qa"``, ``status == "ok"``), a seeded
    choice per clip (the order of regions.jsonl is kept inside the choice)."""
    import hashlib  # noqa: PLC0415

    by: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        c = clips.get(r["clip"])
        if c and c.get("kind") == "qa" and c.get("status") == "ok":
            by.setdefault(r["clip"], []).append(dict(r))
    out: dict[str, list[dict[str, Any]]] = {}
    for clip, rs in sorted(by.items()):
        if len(rs) > CCR_PER_CLIP:
            h = int.from_bytes(hashlib.sha256(clip.encode()).digest()[:4], "big")
            pick = sorted(np.random.default_rng([CCR_SEED, h]).choice(len(rs), CCR_PER_CLIP, replace=False).tolist())
            rs = [rs[i] for i in pick]
        out[clip] = rs
    return out


def _ccr_inputs(ccr_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    led = json.loads((ccr_dir / "clips.json").read_text())["clips"]
    rows = [json.loads(ln) for ln in (ccr_dir / "regions.jsonl").read_text().splitlines() if ln.strip()]
    return led, rows


def build_p22b_index(p22a_index: str | Path, ccr_dir: str | Path, out_path: str | Path, *, e2_exclude: str | Path,
                     known_ids: str | Path) -> dict[str, Any]:
    """The p22b tile index: every frame of the p22a index as it is, plus one ``ccr`` item per selected region
    (:func:`ccr_select`) whose frame survives the leak check.  The frame is decoded from its clip (sequentially, as
    the miner read it), written beside the index as a PNG; the item's crop is the region's +10 % box."""
    parent, ccr_dir = Path(p22a_index), Path(ccr_dir)
    pidx = json.loads(parent.read_text())
    if (pidx.get("p22a") or {}).get("schema") != P22A_SCHEMA or pidx.get("p22b") is not None:
        raise ValueError(f"{parent}: give the p22a index (real_frames p22a index)")
    led, rows = _ccr_inputs(ccr_dir)
    sel = ccr_select(led, rows)
    ex = load_e2_exclude(e2_exclude)
    known, known_sha = _known_youtube_ids(known_ids)
    base_vids = {m.group(1) for f in pidx["frames"] for m in [_YT_VIDEO_SOURCE.match(str(f.get("source", "")))] if m}
    out_dir = Path(out_path).parent
    fdir, mdir = out_dir / "ccr_frames", out_dir / "ccr_masks"
    fdir.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)
    new: list[dict[str, Any]] = []
    dropped: Counter = Counter()
    for clip, rs in sel.items():
        rec = led[clip]
        mp4 = ccr_dir / "clips" / f"{clip}.mp4"
        if RP._sha256(mp4) != rec["sha256"]:
            raise ValueError(f"{clip}: the clip differs from its ledger sha256")
        want = {int(r["frame"]) for r in rs}
        got: dict[int, Path] = {}
        cap = cv2.VideoCapture(str(mp4))
        try:
            i = 0
            while want - set(got):
                ok, fr = cap.read()
                if not ok:
                    break
                if i in want:
                    p = fdir / f"{_ccr_name(rs[0] | {'frame': i}, rec)}.png"
                    cv2.imwrite(str(p), fr)
                    got[i] = p
                i += 1
        finally:
            cap.release()
        if set(got) != want:
            raise ValueError(f"{clip}: frames {sorted(want - set(got))} could not be decoded")
        leaks = _ccn_leaks([str(p) for p in got.values()], ex, known, base_vids)
        cid = ccn_clip_id(next(iter(got.values())))
        src = f"ccr:{cid}"
        for k, r in enumerate(rs):
            p = got[int(r["frame"])]
            if str(p) in leaks:
                dropped[leaks[str(p)]] += 1
                continue
            shape = [int(v) for v in r["shape"]]
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if list(img.shape[:2]) != shape:
                raise ValueError(f"{clip}: decoded frame {img.shape[:2]} != row shape {shape}")
            zm = mdir / f"zeros_{shape[0]}x{shape[1]}.png"
            if not zm.is_file():
                cv2.imwrite(str(zm), np.zeros(shape, np.uint8))
            ref = f"ccr:{clip}:{int(r['frame'])}:{k}"
            new.append({"kind": "ccr", "id": ref, "ref": ref, "path": str(p), "sha256": RP._sha256(p), "shape": shape,
                        "source": src, "group": src, "split": p7_split(f"ccn:{cid}"), "mask": str(zm.resolve()),
                        "mask_sha256": RP._sha256(zm), "boxes": {}, "p21_fallback": [], "rear": [],
                        "crop": [int(v) for v in r["crop"]], "bbox": r["bbox"], "vehicle": r["vehicle"],
                        "clip": clip, "frame": int(r["frame"]), "video": cid, "window": "", "smoke_px": 0,
                        "ignore_px": 0})
    by = Counter(f["split"] for f in new)
    if not by.get("train") or not by.get("val"):
        raise ValueError(f"ccr items are in {dict(by)} only after the leak check: train and val are needed")
    rec_out = {"schema": P22B_SCHEMA, "mix": P22B_MIX, "shares": P22_MIXES[P22B_MIX], "rule": P22B_RULE,
               "parent": {"file": str(parent.resolve()), "sha256": RP._sha256(parent), "frames": len(pidx["frames"])},
               "ccr": {"dir": str(ccr_dir.resolve()),
                       "clips_sha256": RP._sha256(ccr_dir / "clips.json"),
                       "regions_sha256": RP._sha256(ccr_dir / "regions.jsonl"), "per_clip_cap": CCR_PER_CLIP,
                       "seed": CCR_SEED, "items": len(new), "clips": len({f["clip"] for f in new}),
                       "sources": len({f["source"] for f in new}), "by_split": dict(by), "dropped": dict(dropped)},
               "leak": {"e2_exclude": {"file": ex["file"], "sha256": ex["sha256"], "frames": len(ex["refs"]),
                                       "ids": len(ex["ids"]), "scheme": E2X_PHASH_SCHEME},
                        "known_ids": {"file": str(Path(known_ids).resolve()), "sha256": known_sha},
                        "match": {"ph_max": LEAK_PH_MAX, "dh_max": LEAK_DH_MAX}},
               "frames_after": len(pidx["frames"]) + len(new)}
    res = {k: v for k, v in pidx.items() if k != "frames"}
    res.update(p22b=rec_out, frames=pidx["frames"] + new, counts={**pidx.get("counts", {}), "ccr": len(new)},
               by_kind_split={**pidx.get("by_kind_split", {}), **{f"ccr:{s}": n for s, n in sorted(by.items())}})
    Path(out_path).write_text(json.dumps(res))
    return {k: v for k, v in res.items() if k != "frames"}


def p22b_gates(index_path: str | Path) -> dict[str, Any]:
    """The p22b index's pre-training gates: its p22a parent is the very file it was built on and passes every p22a gate
    (which runs p21KDa's: G7, G7b, QA sheet, labels, leak, darkness); the shares are the code's; the ccr inputs are
    unchanged; every ccr item is a region of the inputs on a QA-window clip (ok in the ledger, clip unchanged), at most
    CCR_PER_CLIP per clip, with an unchanged frame, an unchanged all-0 mask, and passes the leak check again against
    the E2_EXCLUDE.json that exists now; ccr is in train and val.  Raises :class:`P21GateError`."""
    ip = Path(index_path)
    idx = json.loads(ip.read_text())
    a = idx.get("p22b")
    if not isinstance(a, dict) or a.get("schema") != P22B_SCHEMA:
        raise P21GateError(f"{ip.name}: not a p22b index")
    errs: list[str] = []
    out: dict[str, Any] = {"index_sha256": RP._sha256(ip), "mix": P22B_MIX, "rule": P22B_RULE}
    if (a.get("mix"), a.get("shares")) != (P22B_MIX, P22_MIXES[P22B_MIX]):
        errs.append("the index was built for other p22b shares")
    pp = Path(a["parent"]["file"])
    if not pp.is_file() or RP._sha256(pp) != a["parent"]["sha256"]:
        errs.append(f"the p22a index {pp.name} is missing or changed since the p22b index was built")
    else:
        try:
            out["p22a"] = p22a_gates(pp)
        except P21GateError as exc:
            errs.append(f"the p22a parent's gates: {exc}")
        parent = json.loads(pp.read_text())
        if idx["frames"][:len(parent["frames"])] != parent["frames"]:
            errs.append("the index's non-ccr frames are not the parent's")
    ccr = [f for f in idx["frames"] if f["kind"] == "ccr"]
    if a.get("frames_after") != len(idx["frames"]) or len(ccr) != a["ccr"]["items"]:
        errs.append("the index's frames are not the ones recorded")
    by = Counter(f["split"] for f in ccr)
    if not by.get("train") or not by.get("val"):
        errs.append(f"ccr is needed in train and val, the index has {dict(by)}")
    per = Counter(f["clip"] for f in ccr)
    if per and max(per.values()) > CCR_PER_CLIP:
        errs.append(f"a clip has more than {CCR_PER_CLIP} ccr items")
    cd = Path(a["ccr"]["dir"])
    try:
        if RP._sha256(cd / "clips.json") != a["ccr"]["clips_sha256"] or RP._sha256(cd / "regions.jsonl") != a["ccr"]["regions_sha256"]:
            errs.append("the ccr clips.json / regions.jsonl changed since the index was built")
        led, rows = _ccr_inputs(cd)
        have = {(r["clip"], int(r["frame"]), tuple(r["crop"])) for r in rows}
        for clip in sorted(per):
            c = led.get(clip) or {}
            if c.get("kind") != "qa" or c.get("status") != "ok":
                errs.append(f"{clip} is not an ok QA-window clip of the ledger")
            elif RP._sha256(cd / "clips" / f"{clip}.mp4") != c["sha256"]:
                errs.append(f"{clip}: the clip changed")
        miss = [f["id"] for f in ccr if (f["clip"], f["frame"], tuple(f["crop"])) not in have]
        if miss:
            errs.append(f"{len(miss)} ccr items are not rows of regions.jsonl (e.g. {miss[:2]})")
    except (OSError, KeyError, ValueError) as exc:
        errs.append(f"the ccr inputs are unreadable: {exc}")
    ef, kf = Path(a["leak"]["e2_exclude"]["file"]), Path(a["leak"]["known_ids"]["file"])
    if ef.name != E2_EXCLUDE_NAME or not ef.is_file() or RP._sha256(ef) != a["leak"]["e2_exclude"]["sha256"]:
        errs.append(f"{ef.name} is missing or changed since the leak check: rebuild the index")
    elif not kf.is_file() or RP._sha256(kf) != a["leak"]["known_ids"]["sha256"]:
        errs.append(f"{kf.name} is missing or changed since the leak check: rebuild the index")
    else:
        ex, (known, _s) = load_e2_exclude(ef), _known_youtube_ids(kf)
        bv = {m.group(1) for f in idx["frames"] if f["kind"] != "ccr"
              for m in [_YT_VIDEO_SOURCE.match(str(f.get("source", "")))] if m}
        paths = sorted({f["path"] for f in ccr})
        leaks = _ccn_leaks(paths, ex, known, bv)
        if leaks:
            errs.append(f"{len(leaks)} ccr frames fail the leak check (e.g. {sorted(leaks.items())[:2]})")
        out["leak"] = {"checked": len(paths), "failed": len(leaks)}
    checked: set[str] = set()
    for f in ccr:
        if len(errs) > 8:
            break
        if f["path"] not in checked:
            checked.add(f["path"])
            if not Path(f["path"]).is_file() or RP._sha256(Path(f["path"])) != f["sha256"]:
                errs.append(f"{f['id']}: the frame is missing or changed")
                continue
        x0, y0, x1, y1 = f["crop"]
        if not (0 <= x0 < x1 <= f["shape"][1] and 0 <= y0 < y1 <= f["shape"][0]):
            errs.append(f"{f['id']}: the crop is outside the frame")
        m = cv2.imread(f["mask"], cv2.IMREAD_GRAYSCALE)
        if m is None or list(m.shape) != list(f["shape"]) or m.any() or RP._sha256(Path(f["mask"])) != f["mask_sha256"]:
            errs.append(f"{f['id']}: the mask is not an unchanged all-0 frame-size mask")
    if errs:
        raise P21GateError(f"{ip.name}: " + "; ".join(errs[:9]))
    out["ccr"] = {"items": len(ccr), "clips": len(per), "by_split": dict(by)}
    return out


# --------------------------------------------------------------------------- #
# p22e (P21_PLAN A12): p22b plus the gated b' light fakes r6l / r6lc (p22 run)
# --------------------------------------------------------------------------- #

P22E_SCHEMA = "asg.p22e_index/1"
P22E_RULE = ("P21_PLAN A12: the p22b index unchanged plus r6l (the gated light fakes of kept.json) and r6lc (their "
             "pair-exact clean twins), cut as b' cuts them (build_bprime_index), after the E2_EXCLUDE pHash / id check of "
             "every fake frame and background; p22b's gates run on the parent index")
R6L_KINDS = ("r6l", "r6lc")


def _r6l_leaks(new: Sequence[Mapping[str, Any]], ex: Mapping[str, Any], kind: str = "r6l") -> dict[str, str]:
    """``{fake id: why}`` for the r6l fakes whose frame or background (the twin's frame) the E2 check would drop."""
    out: dict[str, str] = {}
    for f in new:
        if f["kind"] != kind:
            continue
        src = str(f.get("source", "")).lower()
        if any(part and part in ex["ids"] for part in (src, src.split(":", 1)[-1])):
            out[f["id"]] = "e2_id"
        elif any(_leak_rows(_image_hashes(p), ex) for p in (f["path"], f["background"])):
            out[f["id"]] = "e2_phash"
    return out


def build_p22e_index(p22b_index: str | Path, fakes_manifest: str | Path, kept_path: str | Path,
                     bg_grids: str | Path, fake_grids: str | Path, out_path: str | Path, *, e2_exclude: str | Path,
                     device: str | None = None) -> dict[str, Any]:
    """The p22e tile index: every frame of the p22b index as it is, plus the r6l / r6lc entries that
    :func:`build_bprime_index` makes from *fakes_manifest* restricted to the ids of *kept_path* (written beside the
    index as ``r6l_bprime.json``, its provenance), minus the pairs that fail the E2 leak check."""
    parent, out_path = Path(p22b_index), Path(out_path)
    pidx = json.loads(parent.read_text())
    if (pidx.get("p22b") or {}).get("schema") != P22B_SCHEMA or pidx.get("p22e") is not None:
        raise ValueError(f"{parent}: give the p22b index (real_frames p22b index)")
    ex = load_e2_exclude(e2_exclude)
    tmp = out_path.parent / "r6l_bprime.json"
    build_bprime_index(pidx["p18_index"]["file"], {"r6l": [fakes_manifest]}, {"r6l": [kept_path]}, bg_grids,
                       fake_grids, None, tmp, None, device=device)
    new = [f for f in json.loads(tmp.read_text())["frames"] if f["kind"] in R6L_KINDS]
    leaks = _r6l_leaks(new, ex)
    new = [f for f in new if f["id"] not in leaks]
    by = Counter((f["kind"], f["split"]) for f in new)
    if any(not by.get((k, s)) for k in R6L_KINDS for s in ("train", "val")):
        raise ValueError(f"r6l / r6lc are in {dict(by)} only: train and val are needed")
    kept = json.loads(Path(kept_path).read_text())["kept"]
    rec = {"schema": P22E_SCHEMA, "mix": P22E_MIX, "shares": P22_MIXES[P22E_MIX], "rule": P22E_RULE,
           "parent": {"file": str(parent.resolve()), "sha256": RP._sha256(parent), "frames": len(pidx["frames"])},
           "fakes": {"manifest": str(Path(fakes_manifest).resolve()), "sha256": RP._sha256(Path(fakes_manifest)),
                     "kept": str(Path(kept_path).resolve()), "kept_sha256": RP._sha256(Path(kept_path)),
                     "kept_ids": len(kept), "r6l": sum(1 for f in new if f["kind"] == "r6l"),
                     "r6lc": sum(1 for f in new if f["kind"] == "r6lc"),
                     "by_split": {f"{k}:{s}": n for (k, s), n in sorted(by.items())}, "dropped_leak": leaks,
                     "bprime_tmp": {"file": str(tmp.resolve()), "sha256": RP._sha256(tmp)}},
           "leak": {"e2_exclude": {"file": ex["file"], "sha256": ex["sha256"], "frames": len(ex["refs"]),
                                   "ids": len(ex["ids"]), "scheme": E2X_PHASH_SCHEME},
                    "match": {"ph_max": LEAK_PH_MAX, "dh_max": LEAK_DH_MAX}},
           "frames_after": len(pidx["frames"]) + len(new)}
    res = {k: v for k, v in pidx.items() if k != "frames"}
    res.update(p22e=rec, frames=pidx["frames"] + new,
               counts={**pidx.get("counts", {}), "r6l": rec["fakes"]["r6l"], "r6lc": rec["fakes"]["r6lc"]},
               by_kind_split={**pidx.get("by_kind_split", {}), **{f"{k}:{s}": n for (k, s), n in sorted(by.items())}})
    out_path.write_text(json.dumps(res))
    return {k: v for k, v in res.items() if k != "frames"}


def p22e_gates(index_path: str | Path) -> dict[str, Any]:
    """The p22e index's pre-training gates: its p22b parent is the very file it was built on and passes every p22b gate;
    the shares are the code's; the fakes manifest and kept list are unchanged and every r6l id is in the kept list; each
    r6l / r6lc entry's frame, alpha and background are unchanged, every r6l has its twin; the E2_EXCLUDE check passes
    again on every fake frame and background; r6l and r6lc are in train and val.  Raises :class:`P21GateError`."""
    ip = Path(index_path)
    idx = json.loads(ip.read_text())
    a = idx.get("p22e")
    if not isinstance(a, dict) or a.get("schema") != P22E_SCHEMA:
        raise P21GateError(f"{ip.name}: not a p22e index")
    errs: list[str] = []
    out: dict[str, Any] = {"index_sha256": RP._sha256(ip), "mix": P22E_MIX, "rule": P22E_RULE}
    if (a.get("mix"), a.get("shares")) != (P22E_MIX, P22_MIXES[P22E_MIX]):
        errs.append("the index was built for other p22e shares")
    pp = Path(a["parent"]["file"])
    if not pp.is_file() or RP._sha256(pp) != a["parent"]["sha256"]:
        errs.append(f"the p22b index {pp.name} is missing or changed since the p22e index was built")
    else:
        try:
            out["p22b"] = p22b_gates(pp)
        except P21GateError as exc:
            errs.append(f"the p22b parent's gates: {exc}")
        if idx["frames"][:a["parent"]["frames"]] != json.loads(pp.read_text())["frames"]:
            errs.append("the index's non-r6l frames are not the parent's")
    fk = a["fakes"]
    kept: set[str] = set()
    for key, sk in (("manifest", "sha256"), ("kept", "kept_sha256")):
        p = Path(fk[key])
        if not p.is_file() or RP._sha256(p) != fk[sk]:
            errs.append(f"{p.name} is missing or changed since the index was built")
    if not errs:
        kept = set(json.loads(Path(fk["kept"]).read_text())["kept"])
    fakes = [f for f in idx["frames"] if f["kind"] == "r6l"]
    twins = [f for f in idx["frames"] if f["kind"] == "r6lc"]
    if a.get("frames_after") != len(idx["frames"]) or (len(fakes), len(twins)) != (fk["r6l"], fk["r6lc"]) \
            or {f["id"] for f in fakes} != {f["id"] for f in twins}:
        errs.append("the index's r6l / r6lc entries are not the ones recorded, or not paired")
    if {f["id"] for f in fakes} - kept:
        errs.append("an r6l fake is not in kept.json")
    by = Counter((f["kind"], f["split"]) for f in fakes + twins)
    if any(not by.get((k, s)) for k in R6L_KINDS for s in ("train", "val")):
        errs.append(f"r6l / r6lc are needed in train and val, the index has {dict(by)}")
    ef = Path(a["leak"]["e2_exclude"]["file"])
    if ef.name != E2_EXCLUDE_NAME or not ef.is_file() or RP._sha256(ef) != a["leak"]["e2_exclude"]["sha256"]:
        errs.append(f"{ef.name} is missing or changed since the leak check: rebuild the index")
    else:
        leaks = _r6l_leaks(fakes, load_e2_exclude(ef))
        if leaks:
            errs.append(f"{len(leaks)} r6l fakes fail the leak check (e.g. {sorted(leaks.items())[:2]})")
        out["leak"] = {"checked": len(fakes), "failed": len(leaks)}
    for f in fakes + twins:
        if len(errs) > 8:
            break
        for key, shak in (("path", "sha256"), ("alpha", "alpha_sha256")):
            if key in f and (not Path(f[key]).is_file() or RP._sha256(Path(f[key])) != f[shak]):
                errs.append(f"{f['kind']}:{f['id']}: {key} is missing or changed")
    if errs:
        raise P21GateError(f"{ip.name}: " + "; ".join(errs[:9]))
    out["fakes"] = {"r6l": len(fakes), "r6lc": len(twins), "by_split": {f"{k}:{s}": n for (k, s), n in sorted(by.items())}}
    return out


# --------------------------------------------------------------------------- #
# p22f (P21_PLAN A13): p22b plus r6l / r6lc (round 1 + round 2 light) and r6x / r6xc (round 2 close)
# --------------------------------------------------------------------------- #

P22F_SCHEMA = "asg.p22f_index/1"
P22F_RULE = ("P21_PLAN A13: the p22b index unchanged plus r6l / r6lc (p22e's gated light fakes and, when its pool "
             "passes, fakes_light2's) and r6x / r6xc (fakes_close2's, when its pool passes), cut as b' cuts them, after "
             "the E2_EXCLUDE check; a clip that the parent already holds as ccn / ccr keeps that split")
P22F_MIN_KEPT = 40
#: round 1's close fakes (mirrored geometry): the folder and its sims s100-s115.
P22F_REFUSED_DIR = "fakes_close"
_P22F_ROUND1_SIM = re.compile(r"^s1(0\d|1[0-5])$")
P22F_KINDS = ("r6l", "r6lc", "r6x", "r6xc")


def _p22f_pool(folder: str | Path, kind: str, gated: bool) -> dict[str, Any]:
    """One pool folder's manifest and kept list; refuses round 1's close fakes and, for a round-2 pool (*gated*), a
    missing or failed gate.json, a kept list other than the gated one, or fewer than P22F_MIN_KEPT kept."""
    d = Path(folder).resolve()
    if d.name == P22F_REFUSED_DIR:
        raise ValueError(f"{d.name}: round 1's close fakes have mirrored geometry and are excluded (A13)")
    manifest, kept = d / "fakes" / "fakes.json", d / "kept.json"
    rows = {r["id"]: r for r in json.loads(manifest.read_text())["fakes"]}
    ids = _pass_ids(kept)
    if kind == "r6x":
        bad = sorted(i for i in ids if _P22F_ROUND1_SIM.match(str((rows.get(i) or {}).get("sim_id", ""))))
        if bad:
            raise ValueError(f"{d.name}: {bad[:3]} come from round 1's close sims (excluded, A13)")
    out = {"dir": str(d), "kind": kind, "manifest": str(manifest), "sha256": RP._sha256(manifest),
           "kept": str(kept), "kept_sha256": RP._sha256(kept), "kept_ids": len(ids), "ids": sorted(ids)}
    if gated:
        gate = d / "gate.json"
        if not gate.is_file():
            raise ValueError(f"{d.name}: no gate.json")
        g = json.loads(gate.read_text())
        if g.get("pass") is not True or g.get("kept_sha256") != out["kept_sha256"] or len(ids) < P22F_MIN_KEPT:
            raise ValueError(f"{d.name}: the pool is not usable (gate pass {g.get('pass')}, kept {len(ids)}, or "
                             f"gate.json was made for another kept list)")
        out.update(gate=str(gate), gate_sha256=RP._sha256(gate))
    return out


def _clip_key(group: str) -> str:
    """A stock background's group (``pexels:<id>`` or a video id) as ccn / ccr's clip id."""
    return str(group).replace("pexels:", "pexels_", 1)


def _parent_clip_splits(frames: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    return {str(f["video"]): f["split"] for f in frames if f["kind"] in P22_KINDS and f.get("video")}


def build_p22f_index(p22b_index: str | Path, light_dir: str | Path, out_path: str | Path, bg_grids: str | Path,
                     fake_grids: str | Path, *, light2_dir: str | Path | None = None,
                     close2_dir: str | Path | None = None, e2_exclude: str | Path,
                     device: str | None = None) -> dict[str, Any]:
    """The p22f tile index: every frame of the p22b index as it is, plus r6l / r6lc from *light_dir* (and
    *light2_dir*) and r6x / r6xc from *close2_dir*.  The mix is p22fKD with a close pool, else p22fLKD."""
    parent, out_path = Path(p22b_index), Path(out_path)
    pidx = json.loads(parent.read_text())
    if (pidx.get("p22b") or {}).get("schema") != P22B_SCHEMA or pidx.get("p22e") is not None \
            or pidx.get("p22f") is not None:
        raise ValueError(f"{parent}: give the p22b index (real_frames p22b index)")
    pools = {"light": _p22f_pool(light_dir, "r6l", False)}
    if light2_dir is not None:
        pools["light2"] = _p22f_pool(light2_dir, "r6l", True)
    if close2_dir is not None:
        pools["close2"] = _p22f_pool(close2_dir, "r6x", True)
    mix = P22F_MIX if "close2" in pools else P22FL_MIX
    kinds = sorted({p["kind"] for p in pools.values()})
    seen: Counter = Counter(i for p in pools.values()
                            for i in (r["id"] for r in json.loads(Path(p["manifest"]).read_text())["fakes"]))
    seen.update({f["id"] for f in pidx["frames"] if f["kind"] == "r6c"})
    twice = sorted(i for i, n in seen.items() if n > 1)
    if twice:
        raise ValueError(f"fake ids collide across pools (or with r6c): {twice[:5]}")
    ex = load_e2_exclude(e2_exclude)
    tmp = out_path.parent / "r6_bprime.json"
    build_bprime_index(pidx["p18_index"]["file"],
                       {k: [p["manifest"] for p in pools.values() if p["kind"] == k] for k in kinds},
                       {k: [p["kept"] for p in pools.values() if p["kind"] == k] for k in kinds},
                       bg_grids, fake_grids, None, tmp, None, device=device)
    want = {k for f in kinds for k in (f, TWIN_OF[f])}
    new = [f for f in json.loads(tmp.read_text())["frames"] if f["kind"] in want]
    leaks: dict[str, str] = {}
    for k in kinds:
        leaks.update(_r6l_leaks(new, ex, k))
    new = [f for f in new if f["id"] not in leaks]
    clips, moved = _parent_clip_splits(pidx["frames"]), {}
    for f in new:
        if f["kind"] in ("r6x", "r6xc"):
            split = clips.get(_clip_key(f["source"]))
            if split and split != f["split"]:
                moved[f["id"]] = f"{f['split']}->{split}"
                f["split"] = split
    by = Counter((f["kind"], f["split"]) for f in new)
    if any(not by.get((k, s)) for k in want for s in ("train", "val")):
        raise ValueError(f"{sorted(want)} are in {dict(by)} only: train and val are needed")
    n = Counter(f["kind"] for f in new)
    rec = {"schema": P22F_SCHEMA, "mix": mix, "shares": P22_MIXES[mix], "rule": P22F_RULE,
           "parent": {"file": str(parent.resolve()), "sha256": RP._sha256(parent), "frames": len(pidx["frames"])},
           "pools": pools, "n": dict(n), "by_split": {f"{k}:{s}": v for (k, s), v in sorted(by.items())},
           "dropped_leak": leaks, "split_aligned_to_clip": moved,
           "bprime_tmp": {"file": str(tmp.resolve()), "sha256": RP._sha256(tmp)},
           "leak": {"e2_exclude": {"file": ex["file"], "sha256": ex["sha256"], "frames": len(ex["refs"]),
                                   "ids": len(ex["ids"]), "scheme": E2X_PHASH_SCHEME},
                    "match": {"ph_max": LEAK_PH_MAX, "dh_max": LEAK_DH_MAX}},
           "frames_after": len(pidx["frames"]) + len(new)}
    res = {k: v for k, v in pidx.items() if k != "frames"}
    res.update(p22f=rec, frames=pidx["frames"] + new, counts={**pidx.get("counts", {}), **dict(n)},
               by_kind_split={**pidx.get("by_kind_split", {}), **rec["by_split"]})
    out_path.write_text(json.dumps(res))
    return {k: v for k, v in res.items() if k != "frames"}


def p22f_gates(index_path: str | Path) -> dict[str, Any]:
    """The p22f index's pre-training gates: the unchanged p22b parent passes every p22b gate; mix and shares are the
    code's; every pool's manifest, kept list and gate.json are unchanged (and the round-2 gates passed); the fakes are
    kept ids, paired with their twins, unchanged on disk; every source (vehicle / clip) is on one split, matching the
    parent's ccn / ccr split of the clip; the E2 check passes again.  Raises :class:`P21GateError`."""
    ip = Path(index_path)
    idx = json.loads(ip.read_text())
    a = idx.get("p22f")
    if not isinstance(a, dict) or a.get("schema") != P22F_SCHEMA:
        raise P21GateError(f"{ip.name}: not a p22f index")
    errs: list[str] = []
    mix = a.get("mix")
    out: dict[str, Any] = {"index_sha256": RP._sha256(ip), "mix": mix, "rule": P22F_RULE}
    pools = a["pools"]
    want_mix = P22F_MIX if "close2" in pools else P22FL_MIX
    if mix != want_mix or a.get("shares") != P22_MIXES[want_mix]:
        errs.append("the index was built for other p22f shares")
    pp = Path(a["parent"]["file"])
    n_parent = a["parent"]["frames"]
    if not pp.is_file() or RP._sha256(pp) != a["parent"]["sha256"]:
        errs.append(f"the p22b index {pp.name} is missing or changed since the p22f index was built")
    else:
        try:
            out["p22b"] = p22b_gates(pp)
        except P21GateError as exc:
            errs.append(f"the p22b parent's gates: {exc}")
        if idx["frames"][:n_parent] != json.loads(pp.read_text())["frames"]:
            errs.append("the index's parent frames are not the parent's")
    kept: dict[str, set[str]] = {}
    for name, p in pools.items():
        try:
            now = _p22f_pool(p["dir"], p["kind"], name != "light")
        except (OSError, ValueError, KeyError) as exc:
            errs.append(f"pool {name}: {exc}")
            continue
        if now != p:
            errs.append(f"pool {name}: manifest, kept list or gate changed since the index was built")
        kept.setdefault(p["kind"], set()).update(now["ids"])
    new = idx["frames"][n_parent:]
    if a.get("frames_after") != len(idx["frames"]) or dict(Counter(f["kind"] for f in new)) != a["n"] \
            or any(f["kind"] not in P22F_KINDS for f in new):
        errs.append("the index's fake entries are not the ones recorded")
    clips = _parent_clip_splits(idx["frames"][:n_parent])
    by_source: dict[str, set[str]] = {}
    for f in new:
        by_source.setdefault(f["source"], set()).add(f["split"])
        if f["kind"] in ("r6x", "r6xc") and clips.get(_clip_key(f["source"]), f["split"]) != f["split"]:
            errs.append(f"{f['kind']}:{f['id']}: its clip is on the other split in ccn / ccr")
    if any(len(v) > 1 for v in by_source.values()):
        errs.append("a background vehicle / clip has fakes on both splits")
    by = Counter((f["kind"], f["split"]) for f in new)
    for kind in ("r6l", "r6x"):
        fakes = [f for f in new if f["kind"] == kind]
        if {f["id"] for f in fakes} != {f["id"] for f in new if f["kind"] == TWIN_OF[kind]}:
            errs.append(f"{kind} and {TWIN_OF[kind]} are not paired")
        if {f["id"] for f in fakes} - kept.get(kind, set()):
            errs.append(f"a {kind} fake is in no kept.json")
        if (kind == "r6l" or "close2" in pools) and any(not by.get((k, s)) for k in (kind, TWIN_OF[kind])
                                                         for s in ("train", "val")):
            errs.append(f"{kind} / {TWIN_OF[kind]} are needed in train and val, the index has {dict(by)}")
    ef = Path(a["leak"]["e2_exclude"]["file"])
    if ef.name != E2_EXCLUDE_NAME or not ef.is_file() or RP._sha256(ef) != a["leak"]["e2_exclude"]["sha256"]:
        errs.append(f"{ef.name} is missing or changed since the leak check: rebuild the index")
    else:
        ex = load_e2_exclude(ef)
        leaks = {**_r6l_leaks(new, ex, "r6l"), **_r6l_leaks(new, ex, "r6x")}
        if leaks:
            errs.append(f"{len(leaks)} fakes fail the leak check (e.g. {sorted(leaks.items())[:2]})")
        out["leak"] = {"checked": sum(f["kind"] in ("r6l", "r6x") for f in new), "failed": len(leaks)}
    for f in new:
        if len(errs) > 8:
            break
        for key, shak in (("path", "sha256"), ("alpha", "alpha_sha256")):
            if key in f and (not Path(f[key]).is_file() or RP._sha256(Path(f[key])) != f[shak]):
                errs.append(f"{f['kind']}:{f['id']}: {key} is missing or changed")
    if errs:
        raise P21GateError(f"{ip.name}: " + "; ".join(errs[:9]))
    out["fakes"] = {**a["n"], "by_split": a["by_split"], "pools": sorted(pools)}
    return out


# --------------------------------------------------------------------------- #
# p23 (P23_PLAN A6): p22f plus new YouTube frames (ytr / ytc / hcn) and photos (phr / hcn)
# --------------------------------------------------------------------------- #

P23_SCHEMA = "asg.p23_index/1"
P23_PHOTO_SCHEMA = "asg.p23_photo_labels/1"
P23_LEAK_SCHEMA = "asg.p23_leak/1"
P23_RULE = ("P23_PLAN A6: the p22f index unchanged plus the p23 labels -- YouTube smoky windows ytr, clean windows of "
            "smoky-intent videos ytc, clean windows of clean-intent videos and clean photos hcn, smoky photos phr -- "
            "after the E2_EXCLUDE check, the known-id check (YouTube frames only) and the near-duplicate check; a "
            "YouTube video or a photo source with one leaking frame is out whole")
#: Beside the index, made for it: G7 (DEV scoring, calibration and G7 lists), G7b (the sealed reserve), the audit.
P23_GATE_FILES = {"g7": "g7_p23.json", "g7b": "g7b_p23.json", "audit": "darkness_audit_p23.json"}
P23_NEW_KINDS = P21_KINDS + P23_KINDS
#: P21_PLAN section 3: a YouTube label-QA round samples at least this many frames (or all of them).
P23_QA_MIN = 60


def _p23_labels(labels_path: str | Path, qa_path: str | Path, photos: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    """The labelled frames ``{id: record}`` of one label set and its provenance.  Its own QA log must pass
    (:func:`_p21_label_qa`) with every photo, or at least P23_QA_MIN YouTube frames, in the sample."""
    lp, qp = Path(labels_path), Path(qa_path)
    doc, sha, qa = _p21_label_qa(lp, qp, P23_PHOTO_SCHEMA if photos else P21_LABELS_SCHEMA)
    items = {i: r for i, r in doc["frames"].items() if r.get("status") == "labelled"}
    unknown = sorted({str(r.get("kind")) for r in items.values()} - set(P23_KINDS if photos else P21_KINDS))
    if unknown:
        raise ValueError(f"{lp.name}: unknown kinds {unknown}")
    need = len(items) if photos else min(P23_QA_MIN, len(items))
    for n in qa["rounds"]:
        if int(json.loads((qp.parent / f"qa_r{n}.json").read_text())["n"]) < need:
            raise P21GateError(f"{lp.name}: QA round {n} sampled fewer than {need} frames")
    return items, {"labels": {"file": str(lp.resolve()), "sha256": sha}, "label_qa": qa}


def _p23_unit(item: Mapping[str, Any]) -> str:
    """What a leak drops whole: a YouTube video, or a photo's source."""
    return str(item["source"]) if item["photo"] else f"yt:{item['video_id']}"


def _frame_video(f: Mapping[str, Any]) -> str | None:
    m = _YT_VIDEO_SOURCE.match(str(f.get("source", "")))
    return m.group(1) if m else (str(f["video"]) if f.get("video") else None)


def _p23_leaks(items: Sequence[Mapping[str, Any]], ex: Mapping[str, Any], known: frozenset,
               parent_videos: Iterable[str]) -> dict[str, str]:
    """``{unit: why}``: a YouTube video the parent or the known ids hold; any video, channel or page in E2_EXCLUDE;
    any frame matching one of its frame hashes."""
    out: dict[str, str] = {}
    held = set(parent_videos)
    for it in items:
        u, v, ch = _p23_unit(it), it.get("video_id"), it.get("channel_id")
        why = None
        if not it["photo"]:
            why = "base_index" if v in held else "known_id" if v in known else None
        if why is None and (str(v).lower() in ex["ids"] or str(it["source"]).lower() in ex["ids"]):
            why = "e2_id"
        if why is None and ch and {str(ch).lower(), f"yt:{ch}".lower()} & ex["ids"]:
            why = "e2_channel"
        if why:
            out.setdefault(u, why)
    for it in items:
        if _p23_unit(it) not in out and _leak_rows(_image_hashes(it["path"]), ex):
            out[_p23_unit(it)] = "e2_phash"
    return out


def _hash_table(paths: Sequence[str]) -> dict[str, Any]:
    """The flipped-variant hashes of *paths* in :func:`_leak_rows`'s form (row = position in *paths*)."""
    from concurrent.futures import ThreadPoolExecutor  # noqa: PLC0415

    def one(p: str) -> list[tuple[int, int]]:
        g = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise OSError(f"unreadable {p}")
        return hash_variants(g, True)
    with ThreadPoolExecutor(6) as pool:
        hs = list(pool.map(one, paths))
    return {"ph": np.array([a for h in hs for a, _b in h], np.uint64),
            "dh": np.array([b for h in hs for _a, b in h], np.uint64),
            "row": np.array([i for i, h in enumerate(hs) for _ in h], np.int64)}


def _p23_near_duplicates(items: Sequence[Mapping[str, Any]], parent_frames: Sequence[Mapping[str, Any]]
                         ) -> dict[str, str]:
    """``{unit: why}``: units with a frame matching a parent frame (anchors aside), then units matching a unit kept
    before them (smoky before clean, then by id).  Frames of one unit may look alike."""
    out: dict[str, str] = {}
    hashes = {it["id"]: _image_hashes(it["path"]) for it in items}
    table = _hash_table(sorted({str(f["path"]) for f in parent_frames if f["kind"] != "anc"}))
    for it in items:
        if _p23_unit(it) not in out and _leak_rows(hashes[it["id"]], table):
            out[_p23_unit(it)] = "near_duplicate_index"
    order = {"ytr": 0, "phr": 1, "hcn": 2, "ytc": 3}
    units: dict[str, list[Mapping[str, Any]]] = {}
    for it in sorted(items, key=lambda i: (order[i["kind"]], i["id"])):
        units.setdefault(_p23_unit(it), []).append(it)
    left = [i for u, its in units.items() if u not in out for i in its]
    own = _hash_table([str(i["path"]) for i in left])
    kept: set[str] = set()
    for u, its in units.items():
        if u in out:
            continue
        if any(_p23_unit(left[r]) in kept for i in its for r in _leak_rows(hashes[i["id"]], own)):
            out[u] = "near_duplicate_new"
        else:
            kept.add(u)
    return out


def _p23_photo_splits(items: Sequence[Mapping[str, Any]], frames: Sequence[Mapping[str, Any]],
                      channels: Mapping[str, Any]) -> dict[str, str | None]:
    """``{photo source: split}``: the split its video, else its channel, already has in *frames* (the parent's and the
    new YouTube frames) or among the photos before it, else :func:`p7_split` of the source.  None: the index holds
    that video or channel on both sides (the photo is left out)."""
    video: dict[str, set[str]] = {}
    channel: dict[str, set[str]] = {}
    for f in frames:
        v = _frame_video(f)
        src = str(f.get("source", ""))
        ch = src[3:] if f["kind"] in P23_NEW_KINDS and src.startswith("yt:UC") else (channels.get(v) or {}).get("channel_id")
        if v:
            video.setdefault(v, set()).add(f["split"])
        if ch:
            channel.setdefault(str(ch), set()).add(f["split"])
    out: dict[str, str | None] = {}
    for it in sorted(items, key=lambda i: i["id"]):
        src = str(it["source"])
        if src in out:
            continue
        held = video.get(str(it.get("video_id"))) or channel.get(str(it.get("channel_id"))) or {p7_split(src)}
        out[src] = next(iter(held)) if len(held) == 1 else None
        if it.get("channel_id") and out[src]:
            channel.setdefault(str(it["channel_id"]), set()).add(str(out[src]))
    return out


def _p23_entry(it: Mapping[str, Any], split: str, sha: str, grids_dir: str | Path) -> dict[str, Any] | None:
    """One index entry, boxes and fallback as :func:`_p21_extend` makes them (phr as ytr, hcn as ytc); None for a
    smoky frame with no 255 pixel."""
    smoky = it["kind"] in ("ytr", "phr")
    mp = Path(it["mask"])
    if sha != it["sha256"] or RP._sha256(mp) != it["mask_sha256"]:
        raise ValueError(f"{it['id']}: the frame or its mask differs from its labelled sha256")
    m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise OSError(f"{it['id']}: mask unreadable")
    shape = tuple(int(v) for v in m.shape)
    smoke = m == MASK_SMOKE
    if smoky and not smoke.any():
        return None
    if not smoky and m.any():
        raise ValueError(f"{it['id']}: a clean mask is not all 0")
    grid = load_grid(grids_dir, it["ref"], shape)
    boxes = {tag: _box_list(b for b, inside, _r in frame_regions(grid, shape, thr)
                            if not smoky or smoke[b[1]:b[3], b[0]:b[2]][inside].any()) for tag, thr, _s in GEOMETRY}
    if smoky:
        ys, xs = np.nonzero(smoke)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        px, py = int(P21_CORE_PAD * (x1 - x0)), int(P21_CORE_PAD * (y1 - y0))
        fallback = [[max(0, x0 - px), max(0, y0 - py), min(shape[1], x1 + px), min(shape[0], y1 + py)]]
    else:
        fallback = p21_peak_boxes(it["teacher_peak_xy"], shape)
    return {"kind": it["kind"], "id": it["id"], "ref": it["ref"], "path": str(it["path"]), "sha256": sha,
            "shape": list(shape), "source": it["source"], "group": it["source"], "split": split,
            "mask": str(mp.resolve()), "mask_sha256": it["mask_sha256"], "boxes": boxes, "p21_fallback": fallback,
            "rear": [], "video": it.get("video_id") or "", "window": it.get("wid") or "", "photo": it["photo"],
            "channel": it.get("channel_id") or "", "smoke_px": int(smoke.sum()),
            "ignore_px": int((m == MASK_IGNORE).sum())}


def p23_minimums(parent_frames: Sequence[Mapping[str, Any]], new: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The arm's bars (``P23_ARM["min_new_train"]``): per kind, the train sources the parent does not hold in that
    kind.  ``{"new_train_sources", "need", "pass"}``."""
    def srcs(fs: Sequence[Mapping[str, Any]], k: str) -> set[str]:
        return {str(f["source"]) for f in fs if f["kind"] == k and f["split"] == "train"}
    need = dict(P23_ARM["min_new_train"])
    got = {k: len(srcs(new, k) - srcs(parent_frames, k)) for k in need}
    return {"new_train_sources": got, "need": need, "pass": all(got[k] >= n for k, n in need.items())}


def build_p23_index(p22f_index: str | Path, yt_labels: str | Path, yt_qa: str | Path, candidates: str | Path,
                    photo_labels: str | Path, photo_qa: str | Path, grids_dir: str | Path, out_path: str | Path, *,
                    e2_exclude: str | Path, known_ids: str | Path, channel_map: str | Path,
                    drop_ids: Sequence[str | Path] = (), device: str | None = None) -> dict[str, Any]:
    """The p23 tile index (``P23_RULE``).  *candidates*: the frozen p23 video list (``id``, ``want`` = the search
    intent, which sends a clean window to ytc or hcn).  *drop_ids*: G7 / G7b results whose matches are left out.
    The minimums are recorded here and enforced by :func:`p23_gates`."""
    parent, out_path = Path(p22f_index), Path(out_path)
    pidx = json.loads(parent.read_text())
    if (pidx.get("p22f") or {}).get("schema") != P22F_SCHEMA or pidx.get("p23") is not None:
        raise ValueError(f"{parent}: give the p22f index (real_frames p22f index)")
    want = {str(r["id"]): r["want"] for r in json.loads(Path(candidates).read_text())}
    yt, yt_rec = _p23_labels(yt_labels, yt_qa, False)
    ph, ph_rec = _p23_labels(photo_labels, photo_qa, True)
    items: list[dict[str, Any]] = []
    for fid, r in sorted(yt.items()):
        if want.get(str(r["video_id"])) not in ("smoky", "clean"):
            raise ValueError(f"{fid}: its video is not in {Path(candidates).name}")
        kind = "hcn" if r["kind"] == "ytc" and want[str(r["video_id"])] == "clean" else r["kind"]
        items.append({**r, "id": fid, "ref": _p21_ref(r), "kind": kind, "photo": False,
                      "source": f"yt:{r['channel_id']}"})
    items += [{**r, "id": fid, "ref": fid, "photo": True} for fid, r in sorted(ph.items())]
    ex = load_e2_exclude(e2_exclude)
    known, known_sha = _known_youtube_ids(known_ids)
    vids = {v for f in pidx["frames"] for v in [_frame_video(f)] if v}
    drops = [load_drop_ids(p) for p in drop_ids]
    listed = {i for d in drops for i in d["ids"]}
    unknown = listed - {i["id"] for i in items}
    if unknown:
        raise ValueError(f"--drop-ids names frames the labels do not hold: {sorted(unknown)[:3]}")
    dropped = {_p23_unit(i): "drop_ids" for i in items if i["id"] in listed}
    dropped.update({u: w for u, w in _p23_leaks(items, ex, known, vids).items() if u not in dropped})
    left = [i for i in items if _p23_unit(i) not in dropped]
    dropped.update(_p23_near_duplicates(left, pidx["frames"]))
    left = [i for i in left if _p23_unit(i) not in dropped]
    shas = _fresh_grids(grids_dir, {i["ref"]: Path(i["path"]) for i in left}, device)
    new: list[dict[str, Any]] = []
    no_core: list[str] = []

    def add(it: Mapping[str, Any], split: str) -> None:
        e = _p23_entry(it, split, shas[it["ref"]], grids_dir)
        if e is None:
            no_core.append(it["id"])
        else:
            new.append(e)
    for it in left:
        if not it["photo"]:
            add(it, p7_split(it["source"]))
    photos = [i for i in left if i["photo"]]
    splits = _p23_photo_splits(photos, pidx["frames"] + new, json.loads(Path(channel_map).read_text()))
    for it in photos:
        sp = splits[it["source"]]
        if sp is None:
            dropped[_p23_unit(it)] = "split_conflict"
        else:
            add(it, sp)
    by = Counter((f["kind"], f["split"]) for f in new)
    if any(not by.get((k, s)) for k in P23_KINDS for s in ("train", "val")):
        raise ValueError(f"{P23_KINDS} are in {dict(by)} only: train and val are needed")
    n = Counter(f["kind"] for f in new)
    files = {"candidates": candidates, "known_ids": known_ids, "channel_map": channel_map}
    rec = {"schema": P23_SCHEMA, **P23_ARM, "rule": P23_RULE,
           "parent": {"file": str(parent.resolve()), "sha256": RP._sha256(parent), "frames": len(pidx["frames"])},
           "youtube": yt_rec, "photos": ph_rec,
           "inputs": {k: {"file": str(Path(p).resolve()), "sha256": RP._sha256(Path(p))} for k, p in files.items()},
           "n": dict(n), "by_split": {f"{k}:{s}": v for (k, s), v in sorted(by.items())},
           "sources": {f"{k}:{s}": len({f["source"] for f in new if (f["kind"], f["split"]) == (k, s)})
                       for k, s in sorted(by)},
           "minimums": p23_minimums(pidx["frames"], new), "no_core": sorted(no_core),
           "leak": {"e2_exclude": {"file": ex["file"], "sha256": ex["sha256"], "frames": len(ex["refs"]),
                                   "ids": len(ex["ids"]), "scheme": E2X_PHASH_SCHEME},
                    "known_ids_sha256": known_sha, "match": {"ph_max": LEAK_PH_MAX, "dh_max": LEAK_DH_MAX},
                    "checked": len(items), "drop_ids": drops, "dropped": dict(sorted(dropped.items()))},
           "frames_after": len(pidx["frames"]) + len(new)}
    res = {k: v for k, v in pidx.items() if k != "frames"}
    tot = Counter((f["kind"], f["split"]) for f in pidx["frames"] + new)
    res.update(p23=rec, frames=pidx["frames"] + new,
               counts={**pidx.get("counts", {}), **{k: tot[(k, "train")] + tot[(k, "val")] for k in n}},
               by_kind_split={**pidx.get("by_kind_split", {}), **{f"{k}:{s}": v for (k, s), v in sorted(tot.items())
                                                                  if k in n}})
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res))
    return {k: v for k, v in res.items() if k != "frames"}


def p23_darkness_audit_record(index_path: str | Path, kept_path: str | Path) -> dict[str, Any]:
    """P21_PLAN A4.7 on p23KD: ``darkness_audit_p23.json`` beside the index (the bar binds only if p18A fails it)."""
    ip = Path(index_path)
    p18 = json.loads(ip.read_text())["p18_index"]["file"]
    return _paired_audit_record(ip, p18, kept_path, P23_ARM["mix"], ip.parent / P23_GATE_FILES["audit"],
                                n=DARKNESS_AUDIT_N, seed=DARKNESS_AUDIT_SEED, tiles_seed=DARKNESS_TILES_SEED,
                                schema="asg.p23_darkness_audit/1", rule="BPRIME_DESIGN 4.8 on p23KD (P21_PLAN A4.7)")


def _gate_p23_leak_file(ip: Path, sha: str, gate: str, n_new: int, errs: list[str], out: dict[str, Any]) -> None:
    p = ip.parent / P23_GATE_FILES[gate]
    if not p.is_file():
        errs.append(f"{p.name} missing")
        return
    d = json.loads(p.read_text())
    if (d.get("schema"), d.get("gate"), d.get("index_sha256")) != (P23_LEAK_SCHEMA, gate, sha):
        errs.append(f"{p.name} was made for another gate or index")
    elif d.get("checked") != n_new:
        errs.append(f"{p.name} checked {d.get('checked')} frames, the index has {n_new} new ones")
    elif d.get("pass") is not True or d.get("matches") != 0:
        errs.append(f"{p.name}: {d.get('matches')} matches: rebuild the index with --drop-ids and rerun G7 / G7b")
    else:
        out[gate] = {"file": str(p.resolve()), "sha256": RP._sha256(p)}


def p23_gates(index_path: str | Path) -> dict[str, Any]:
    """The p23 index's pre-training gates: the unchanged p22f parent passes every p22f gate; mix, shares and minimums
    are ``P23_ARM``'s and the minimums are met; both label sets are unchanged and each passed its own QA; the new
    frames are the recorded ones, unchanged, with valid masks, every source and photo video on one split; the E2 and
    known-id check passes again; G7, G7b and the darkness audit were made for this index and pass.  Raises
    :class:`P21GateError`."""
    ip = Path(index_path)
    idx = json.loads(ip.read_text())
    a = idx.get("p23")
    if not isinstance(a, dict) or a.get("schema") != P23_SCHEMA:
        raise P21GateError(f"{ip.name}: not a p23 index")
    errs: list[str] = []
    sha = RP._sha256(ip)
    out: dict[str, Any] = {"index_sha256": sha, "mix": P23_ARM["mix"], "rule": P23_RULE}
    if {k: a.get(k) for k in P23_ARM} != P23_ARM:
        errs.append("the index was built for another p23 mix or other minimums")
    pp, n_parent = Path(a["parent"]["file"]), a["parent"]["frames"]
    if not pp.is_file() or RP._sha256(pp) != a["parent"]["sha256"]:
        errs.append(f"the p22f index {pp.name} is missing or changed since the p23 index was built")
    else:
        try:
            out["p22f"] = p22f_gates(pp)
        except P21GateError as exc:
            errs.append(f"the p22f parent's gates: {exc}")
        if idx["frames"][:n_parent] != json.loads(pp.read_text())["frames"]:
            errs.append("the index's parent frames are not the parent's")
    for name in ("youtube", "photos"):
        try:
            now = _p23_labels(a[name]["labels"]["file"], a[name]["label_qa"]["file"], name == "photos")[1]
            if now["labels"] != a[name]["labels"]:
                errs.append(f"the {name} labels changed since the index was built")
            out[f"{name}_qa"] = now["label_qa"]
        except (OSError, ValueError, KeyError, P21GateError) as exc:
            errs.append(f"the {name} labels: {exc}")
    for name, r in a["inputs"].items():
        if not Path(r["file"]).is_file() or RP._sha256(Path(r["file"])) != r["sha256"]:
            errs.append(f"{name} is missing or changed since the index was built")
    new = idx["frames"][n_parent:]
    if a.get("frames_after") != len(idx["frames"]) or dict(Counter(f["kind"] for f in new)) != a["n"] \
            or any(f["kind"] not in P23_NEW_KINDS for f in new):
        errs.append("the index's new frames are not the ones recorded")
    by = Counter((f["kind"], f["split"]) for f in new)
    if any(not by.get((k, s)) for k in P23_KINDS for s in ("train", "val")):
        errs.append(f"{P23_KINDS} are needed in train and val, the index has {dict(by)}")
    mins = p23_minimums(idx["frames"][:n_parent], new)
    if not mins["pass"]:
        errs.append(f"too few new train sources: {mins['new_train_sources']}, needed {mins['need']}")
    sides: dict[str, set[str]] = {}
    held: dict[str, set[str]] = {}
    for f in idx["frames"][:n_parent]:
        if _frame_video(f):
            held.setdefault(str(_frame_video(f)), set()).add(f["split"])
    for f in new:
        sides.setdefault(f["source"], set()).add(f["split"])
        if f["photo"] and held.get(f["video"], {f["split"]}) != {f["split"]}:
            errs.append(f"{f['id']}: its video is on the other split in the parent")
    if any(len(v) > 1 for v in sides.values()):
        errs.append("a new source is on both splits")
    ef, kf = Path(a["leak"]["e2_exclude"]["file"]), Path(a["inputs"]["known_ids"]["file"])
    if ef.name != E2_EXCLUDE_NAME or not ef.is_file() or RP._sha256(ef) != a["leak"]["e2_exclude"]["sha256"]:
        errs.append(f"{ef.name} is missing or changed since the leak check: rebuild the index")
    elif kf.is_file():
        items = [{"id": f["id"], "path": f["path"], "photo": f["photo"], "source": f["source"],
                  "video_id": f["video"] or None, "channel_id": f["channel"] or None} for f in new]
        leaks = _p23_leaks(items, load_e2_exclude(ef), _known_youtube_ids(kf)[0], held)
        if leaks:
            errs.append(f"{len(leaks)} new sources fail the leak check (e.g. {sorted(leaks.items())[:2]})")
        out["leak"] = {"checked": len(items), "failed": len(leaks)}
    for f in new:
        if len(errs) > 8:
            break
        if any(not Path(f[k]).is_file() or RP._sha256(Path(f[k])) != f[s]
               for k, s in (("path", "sha256"), ("mask", "mask_sha256"))):
            errs.append(f"{f['id']}: the frame or its mask is missing or changed")
            continue
        m = cv2.imread(f["mask"], cv2.IMREAD_GRAYSCALE)
        ok = list(m.shape) == list(f["shape"]) and (
            set(np.unique(m).tolist()) <= {MASK_SMOKE, MASK_IGNORE} and bool((m == MASK_SMOKE).any())
            if f["kind"] in ("ytr", "phr") else not m.any())
        if not ok:
            errs.append(f"{f['id']}: not a valid {f['kind']} mask")
    for gate in ("g7", "g7b"):
        _gate_p23_leak_file(ip, sha, gate, len(new), errs, out)
    _gate_p21_audit(ip, sha, P23_ARM["mix"], P23_GATE_FILES["audit"], "real_frames p23 audit", errs, out)
    if errs:
        raise P21GateError(f"{ip.name}: " + "; ".join(errs[:9]))
    out.update(minimums=mins, frames={**a["n"], "by_split": a["by_split"]})
    return out


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("grids", help="DB-Net Coarse2fine grids for every frame of a pool or plume-box key")
    g.add_argument("--frames", required=True, help="a pool file (frames) or a plume-box key (items)")
    g.add_argument("--out", required=True)
    g.add_argument("--device", default=None)
    lb = sub.add_parser("labels", help=f"pseudo-labels (rule {LABEL_RULE}) for a plume-box key's ok regions")
    lb.add_argument("--key", required=True)
    lb.add_argument("--answers", nargs="+", required=True)
    lb.add_argument("--grids", required=True)
    lb.add_argument("--out", required=True)
    q = sub.add_parser("qa", help="label-QA sheets and key")
    q.add_argument("--labels", required=True, help="the labels directory (labels.json, masks/)")
    q.add_argument("--sheets", required=True)
    q.add_argument("--key", required=True)
    q.add_argument("--pids-from-key", default=None, help="only the frames of this plume-box key")
    q.add_argument("--first", type=int, default=0)
    q.add_argument("--answer-dir", default="r7")
    q.add_argument("--stem", default="labelqa", help="answer file stem (_grader/<answer-dir>/<stem>_<grader>.json)")
    q.add_argument("--name", default="label QA r7", help="the batch's name on its README")
    k = sub.add_parser("kept", help="the QA-kept positives (prereg p7); exit 3 when QA is incomplete or too few kept")
    k.add_argument("--labels", required=True)
    k.add_argument("--key", required=True, help="the label-QA key")
    k.add_argument("--answers", nargs="*", default=[])
    k.add_argument("--out", required=True)
    k.add_argument("--toy-all", action="store_true", help="toy runs only: every labelled frame, no answers")
    ix = sub.add_parser("index", help="the p7 tile index (ruling 81)")
    ix.add_argument("--labels", required=True)
    ix.add_argument("--cache", required=True, help="composite_cache_r4 (backgrounds, bgx rows, mined negatives)")
    ix.add_argument("--assets", required=True, help="the root the cache's rel paths are under")
    ix.add_argument("--grids", required=True)
    ix.add_argument("--out", required=True)
    ix.add_argument("--frame-limit", type=int, default=None, help="toy runs: at most N frames per kind")
    ix.add_argument("--n8", default=None, help="p8: an annotated N8 file (`n8 select` + `n8 annotate`)")
    ix.add_argument("--n8-drops", default=None, help="p8: the N8 QA drops (`n8 drops`)")
    n8p = sub.add_parser("n8", help="p8: same-domain clean-vehicle negatives (N8)")
    n8s = n8p.add_subparsers(dest="n8cmd", required=True)
    a = n8s.add_parser("select", help="the N8 frames of a spec (prereg rules); refuses an existing --out")
    a.add_argument("--spec", required=True)
    a.add_argument("--out", required=True)
    a = n8s.add_parser("annotate", help="vehicle detections + views and DB-Net grids for an N8 file")
    a.add_argument("--n8", required=True)
    a.add_argument("--probe", required=True, help="the composite cache's vehicle_probe.npz")
    a.add_argument("--grids", required=True)
    a.add_argument("--device", default=None)
    a = n8s.add_parser("qa", help="N8 QA contact sheets (a round of random tiles) and key")
    a.add_argument("--index", required=True)
    a.add_argument("--sheets", required=True)
    a.add_argument("--key", required=True)
    a.add_argument("--n", type=int, default=N8_QA_TILES)
    a.add_argument("--first", type=int, default=0)
    a.add_argument("--answer-dir", default="r8")
    a.add_argument("--stem", default="n8qa")
    a.add_argument("--name", default="N8 QA round 1")
    a = n8s.add_parser("drops", help="the N8 QA smoke rule; exit 3 unless it passes (the drops file is written)")
    a.add_argument("--key", required=True)
    a.add_argument("--answers", nargs="*", default=[])
    a.add_argument("--n8", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--rulings", default=None, help="amendment 3: the gate's N8 QA rulings (drops before round 2)")
    r6p = sub.add_parser("r6c", help="p18: r6c 3D synthetic plumes (r6c) and their clean backgrounds (r6cc)")
    r6s = r6p.add_subparsers(dest="r6ccmd", required=True)
    a = r6s.add_parser("index", help="the p18 tile index: the base (p8) index plus the consensus fakes' r6c / r6cc")
    a.add_argument("--base", required=True, help="the p8 tile index (its frames are kept as they are)")
    a.add_argument("--fakes", nargs="+", required=True, help="fakes manifests (fakes.json, fakes_b2.json, ...)")
    a.add_argument("--passed", nargs="+", required=True, help="consensus-pass id files (one per batch)")
    a.add_argument("--grids", required=True, help="DB-Net grids of the fake frames (missing ones are computed); the "
                                                  "final run uses a fresh folder (p18/data/dbnet)")
    a.add_argument("--out", required=True)
    a.add_argument("--device", default=None)
    a.add_argument("--drop-ids", default=None, help="A1.2: a G7b result (or a list of ids): fakes left out with "
                                                    "their pairs")
    a = r6s.add_parser("qa", help="the prereg's label-overlay sheet (random fakes, seeded) + <out>.json")
    a.add_argument("--index", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--n", type=int, default=R6C_QA_FAKES)
    a.add_argument("--seed", type=int, default=R6C_QA_SEED)
    bpp = sub.add_parser("bprime", help="p20 b': the b' tile index, its label-overlay sheets and the darkness audit")
    bps = bpp.add_subparsers(dest="bpcmd", required=True)
    a = bps.add_parser("index", help="the b' tile index: the p18 index's non-r6 frames, the fakes with their clean "
                                     "twins, and the anchors")
    a.add_argument("--p18", required=True, help="the p18 tile index")
    a.add_argument("--fakes", nargs="+", action="append", required=True, metavar="KIND_OR_PATH",
                   help="a fake kind (r6c, r6l, r6x) then its fakes manifests; once per kind")
    a.add_argument("--passed", nargs="+", action="append", required=True, metavar="KIND_OR_PATH",
                   help="a fake kind then its consensus-pass id files; once per kind")
    a.add_argument("--bg-grids", required=True, help="DB-Net grids of the clean twin frames (twin:<vehicle key>)")
    a.add_argument("--fake-grids", required=True, help="DB-Net grids of the fake frames (<kind>:<id>)")
    a.add_argument("--anchors", required=True, help="the anchor spec (json: a1 {stills, exclusions, n, seed, grids}, "
                                                    "a2 {root})")
    a.add_argument("--out", required=True)
    a.add_argument("--device", default=None)
    a.add_argument("--drop-ids", default=None, help="a G7b result (or a list of ids): fakes (with their twins) and "
                                                    "anchors left out")
    a = bps.add_parser("qa", help="the label-overlay sheet of one fake kind of a b' index (+ <out>.json)")
    a.add_argument("--index", required=True)
    a.add_argument("--kind", required=True, choices=sorted(R6_POS))
    a.add_argument("--out", default=None, help=f"default: the index's folder / {BPRIME_QA_SHEET}")
    a.add_argument("--n", type=int, default=R6C_QA_FAKES)
    a.add_argument("--seed", type=int, default=R6C_QA_SEED)
    a = bps.add_parser("audit", help="the darkness audit (p18A on the p18 index, then bpD and bpKD)")
    a.add_argument("--index", required=True, help="the b' tile index")
    a.add_argument("--p18-index", required=True)
    a.add_argument("--kept", required=True, help="the QA-kept positives (real_frames kept)")
    a.add_argument("--out", default=None, help=f"default: the index's folder / {BPRIME_GATE_FILES['audit']}")
    a.add_argument("--n", type=int, default=DARKNESS_AUDIT_N)
    a.add_argument("--seed", type=int, default=DARKNESS_AUDIT_SEED)
    a.add_argument("--tiles-seed", type=int, default=DARKNESS_TILES_SEED)
    p21p = sub.add_parser("p21", help="p21: the p21 tile index (a b' index plus the YouTube train-side ytr / ytc "
                                      "frames)")
    p21s = p21p.add_subparsers(dest="p21cmd", required=True)
    a = p21s.add_parser("index", help="the p21 tile index: the b' index's frames plus the labelled ytr / ytc frames")
    a.add_argument("--bprime", required=True, help="the b' tile index (its frames are kept as they are)")
    a.add_argument("--labels", required=True, help="p21 labels.json (p21/_tools/labels.py build)")
    a.add_argument("--qa", required=True, help="the label-QA rounds log, qa_rounds.json (p21/_tools/sheets.py merge "
                                                "qa): these labels passed and never failed")
    a.add_argument("--grids", required=True, help="DB-Net grids of the yt frames (yt:<video_id>/w<k>_f<j>)")
    a.add_argument("--e2-exclude", required=True, help=f"p19/E2/{E2_EXCLUDE_NAME} (A1.5 leak check; read only)")
    a.add_argument("--known-ids", required=True, help="p19/dedup/known_ids.json (A1.5: yt videos already held)")
    a.add_argument("--out", required=True)
    a.add_argument("--device", default=None)
    a = p21s.add_parser("audit", help="A1.3: the darkness audit of p21KD (after p18A's mix), beside the p21 index")
    a.add_argument("--index", required=True, help="the p21 tile index")
    a.add_argument("--p18-index", required=True)
    a.add_argument("--kept", required=True, help="the QA-kept positives (real_frames kept)")
    a.add_argument("--out", default=None, help=f"default: the index's folder / {P21_GATE_FILES['audit']}")
    a.add_argument("--n", type=int, default=DARKNESS_AUDIT_N)
    a.add_argument("--seed", type=int, default=DARKNESS_AUDIT_SEED)
    a.add_argument("--tiles-seed", type=int, default=DARKNESS_TILES_SEED)
    p21ap = sub.add_parser("p21a", help="P21_PLAN A4, p21KDa: the p21 kinds on the p18 index plus anchors (no b' "
                                        "fakes)")
    p21as = p21ap.add_subparsers(dest="p21acmd", required=True)
    a = p21as.add_parser("base-audit", help="the base-mix choice: the darkness audit of each candidate on its own "
                                            "p18-index train draw; exit 3 when none passes (the record is written)")
    a.add_argument("--p18-index", required=True)
    a.add_argument("--kept", required=True, help="the QA-kept positives (real_frames kept)")
    a.add_argument("--out", required=True, help="refused when it exists (the choice is made once)")
    a.add_argument("--n", type=int, default=DARKNESS_AUDIT_N)
    a.add_argument("--seed", type=int, default=DARKNESS_AUDIT_SEED)
    a.add_argument("--tiles-seed", type=int, default=DARKNESS_TILES_SEED)
    a = p21as.add_parser("anchors", help="the anchor pool (anc) from existing data with the b' anchor code")
    a.add_argument("--p18-index", required=True)
    g = a.add_mutually_exclusive_group(required=True)
    g.add_argument("--a2-root", default=None, help="smoke_synth root (train / val images): the A2 anchors")
    g.add_argument("--spec", default=None, help="an anchor spec json (a1 {stills, exclusions, n, seed, grids}, "
                                                "a2 {root})")
    a.add_argument("--out", required=True, help="refused when it exists")
    a.add_argument("--device", default=None)
    a = p21as.add_parser("index", help="the p21KDa tile index: the p18 frames, the anchors and the labelled ytr / ytc "
                                       "frames, after the leak check")
    a.add_argument("--p18-index", required=True)
    a.add_argument("--anchors", required=True, help="the anchor pool (real_frames p21a anchors)")
    a.add_argument("--base-audit", required=True, help="the base-mix choice (real_frames p21a base-audit)")
    a.add_argument("--labels", required=True, help="p21 labels.json (p21/_tools/labels.py build)")
    a.add_argument("--qa", required=True, help="the label-QA rounds log, qa_rounds.json")
    a.add_argument("--grids", required=True, help="DB-Net grids of the yt frames (yt:<video_id>/w<k>_f<j>)")
    a.add_argument("--e2-exclude", required=True, help=f"p19/E2/{E2_EXCLUDE_NAME} (A1.5 leak check; read only)")
    a.add_argument("--known-ids", required=True, help="p19/dedup/known_ids.json (A1.5: yt videos already held)")
    a.add_argument("--out", required=True)
    a.add_argument("--device", default=None)
    a = p21as.add_parser("audit", help="A1.3: the darkness audit of p21KDa (after p18A's mix), beside the index")
    a.add_argument("--index", required=True, help="the p21KDa tile index")
    a.add_argument("--p18-index", required=True)
    a.add_argument("--kept", required=True, help="the QA-kept positives (real_frames kept)")
    a.add_argument("--out", default=None, help=f"default: the index's folder / {P21A_GATE_FILES['audit']}")
    a.add_argument("--n", type=int, default=DARKNESS_AUDIT_N)
    a.add_argument("--seed", type=int, default=DARKNESS_AUDIT_SEED)
    a.add_argument("--tiles-seed", type=int, default=DARKNESS_TILES_SEED)
    a = p21as.add_parser("gates", help="every p21KDa pre-training gate (p21a_gates); exit 3 when one fails")
    a.add_argument("--index", required=True, help="the p21KDa tile index")
    p22ap = sub.add_parser("p22a", help="p22a: the p21KDa index plus ccn (QA-kept close-up clean frames)")
    p22as = p22ap.add_subparsers(dest="p22acmd", required=True)
    a = p22as.add_parser("index", help="the p22a tile index, after the ccn leak check")
    a.add_argument("--p21a-index", required=True)
    a.add_argument("--merged", nargs="+", required=True, help="the QA kits' merged.json files (keep == true used)")
    a.add_argument("--grids", required=True, help="DB-Net grids of the ccn frames (ccn:<frame>)")
    a.add_argument("--e2-exclude", required=True, help=f"p19/E2/{E2_EXCLUDE_NAME} (read only)")
    a.add_argument("--known-ids", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--device", default=None)
    a = p22as.add_parser("gates", help="every p22a pre-training gate (p22a_gates); exit 3 when one fails")
    a.add_argument("--index", required=True)
    p22bp = sub.add_parser("p22b", help="p22b (P21_PLAN A9): the p22a index plus ccr region crops")
    p22bs = p22bp.add_subparsers(dest="p22bcmd", required=True)
    a = p22bs.add_parser("index", help="the p22b tile index, after the ccr leak check")
    a.add_argument("--p22a-index", required=True)
    a.add_argument("--ccr-dir", required=True, help="p22/ccr (clips.json, regions.jsonl, clips/)")
    a.add_argument("--e2-exclude", required=True, help=f"p19/E2/{E2_EXCLUDE_NAME} (read only)")
    a.add_argument("--known-ids", required=True)
    a.add_argument("--out", required=True)
    p22ep = sub.add_parser("p22e", help="p22e (P21_PLAN A12): the p22b index plus the gated light fakes r6l / r6lc")
    p22es = p22ep.add_subparsers(dest="p22ecmd", required=True)
    a = p22es.add_parser("index", help="the p22e tile index")
    a.add_argument("--p22b-index", required=True)
    a.add_argument("--fakes", required=True, help="the light fakes manifest (fakes.json)")
    a.add_argument("--kept", required=True, help="kept.json (the gated ids)")
    a.add_argument("--bg-grids", required=True)
    a.add_argument("--fake-grids", required=True)
    a.add_argument("--e2-exclude", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--device", default=None)
    a = p22es.add_parser("gates", help="every p22e pre-training gate (p22e_gates); exit 3 when one fails")
    a.add_argument("--index", required=True)
    a = p22bs.add_parser("gates", help="every p22b pre-training gate (p22b_gates); exit 3 when one fails")
    a.add_argument("--index", required=True)
    p22fp = sub.add_parser("p22f", help="p22f (P21_PLAN A13): the p22b index plus light and close fakes")
    p22fs = p22fp.add_subparsers(dest="p22fcmd", required=True)
    a = p22fs.add_parser("index", help="the p22f tile index")
    a.add_argument("--p22b-index", required=True)
    a.add_argument("--light", required=True, help="p22/fakes_light (fakes/fakes.json, kept.json)")
    a.add_argument("--light2", default=None, help="p22/fakes_light2, only when its gate.json passed")
    a.add_argument("--close2", default=None, help="p22/fakes_close2, only when its gate.json passed")
    a.add_argument("--bg-grids", required=True)
    a.add_argument("--fake-grids", required=True)
    a.add_argument("--e2-exclude", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--device", default=None)
    a = p22fs.add_parser("gates", help="every p22f pre-training gate (p22f_gates); exit 3 when one fails")
    a.add_argument("--index", required=True)
    p23p = sub.add_parser("p23", help="p23 (P23_PLAN A6): the p22f index plus new YouTube frames and photos")
    p23s = p23p.add_subparsers(dest="p23cmd", required=True)
    a = p23s.add_parser("index", help="the p23 tile index, after the leak and near-duplicate checks")
    a.add_argument("--p22f-index", required=True)
    a.add_argument("--labels", required=True, help="the p23 YouTube labels.json (p21 labels.py)")
    a.add_argument("--qa", required=True, help="their label-QA rounds log")
    a.add_argument("--candidates", required=True, help="p23/train_candidates.json (id, want)")
    a.add_argument("--photo-labels", required=True, help="p23/photo_labels/labels.json")
    a.add_argument("--photo-qa", required=True, help="the photos' own label-QA rounds log")
    a.add_argument("--grids", required=True)
    a.add_argument("--e2-exclude", required=True, help=f"p19/E2/{E2_EXCLUDE_NAME} (read only)")
    a.add_argument("--known-ids", required=True)
    a.add_argument("--channel-map", required=True, help="p19/dedup/channel_map.json")
    a.add_argument("--drop-ids", nargs="*", default=[], help="G7 / G7b results whose matches are left out")
    a.add_argument("--out", required=True)
    a.add_argument("--device", default=None)
    a = p23s.add_parser("audit", help="the darkness audit of p23KD, beside the index")
    a.add_argument("--index", required=True)
    a.add_argument("--kept", required=True)
    a = p23s.add_parser("gates", help="every p23 pre-training gate (p23_gates); exit 3 when one fails")
    a.add_argument("--index", required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.cmd == "grids":
        d = json.loads(Path(args.frames).read_text())
        frames = d["frames"] if "frames" in d else list(d["items"].values())
        res = dbnet_grids(frames, args.out, device=args.device)
    elif args.cmd == "labels":
        res = build_labels(args.key, args.answers, args.grids, args.out)
    elif args.cmd == "kept":
        try:
            res = kept_list(args.labels, args.key, args.answers, args.out, toy_all=args.toy_all)
        except KeptListError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 3
    elif args.cmd == "index":
        res = build_index(args.labels, args.cache, args.assets, args.grids, args.out, frame_limit=args.frame_limit,
                          n8_path=args.n8, n8_drops_path=args.n8_drops)
    elif args.cmd == "r6c":
        if args.r6ccmd == "index":
            res = build_p18_index(args.base, args.fakes, args.passed, args.grids, args.out, device=args.device,
                                  drop_path=args.drop_ids)
        else:
            res = make_r6c_qa(args.index, args.out, n=args.n, seed=args.seed)
    elif args.cmd == "p21":
        try:
            if args.p21cmd == "index":
                res = build_p21_index(args.bprime, args.labels, args.qa, args.grids, args.out,
                                      e2_exclude=args.e2_exclude, known_ids=args.known_ids, device=args.device)
            else:
                res = p21_darkness_audit_record(args.index, args.p18_index, args.kept, args.out, n=args.n,
                                                seed=args.seed, tiles_seed=args.tiles_seed)
                res = {k: v for k, v in res.items() if k != "results"} | {
                    "darkness_auc": {m: r["darkness_auc"] for m, r in res["results"].items()}}
        except P21GateError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 3
    elif args.cmd == "p22a":
        try:
            if args.p22acmd == "index":
                res = build_p22a_index(args.p21a_index, args.merged, args.grids, args.out,
                                       e2_exclude=args.e2_exclude, known_ids=args.known_ids, device=args.device)
            else:
                res = p22a_gates(args.index)
        except (P21GateError, FileExistsError) as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 3
    elif args.cmd == "p22e":
        try:
            if args.p22ecmd == "index":
                res = build_p22e_index(args.p22b_index, args.fakes, args.kept, args.bg_grids, args.fake_grids, args.out,
                                       e2_exclude=args.e2_exclude, device=args.device)
            else:
                res = p22e_gates(args.index)
        except (P21GateError, FileExistsError) as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 3
    elif args.cmd == "p22f":
        try:
            if args.p22fcmd == "index":
                res = build_p22f_index(args.p22b_index, args.light, args.out, args.bg_grids, args.fake_grids,
                                       light2_dir=args.light2, close2_dir=args.close2, e2_exclude=args.e2_exclude,
                                       device=args.device)
            else:
                res = p22f_gates(args.index)
        except (P21GateError, FileExistsError) as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 3
    elif args.cmd == "p23":
        try:
            if args.p23cmd == "index":
                res = build_p23_index(args.p22f_index, args.labels, args.qa, args.candidates, args.photo_labels,
                                      args.photo_qa, args.grids, args.out, e2_exclude=args.e2_exclude,
                                      known_ids=args.known_ids, channel_map=args.channel_map, drop_ids=args.drop_ids,
                                      device=args.device)
            elif args.p23cmd == "audit":
                res = p23_darkness_audit_record(args.index, args.kept)
            else:
                res = p23_gates(args.index)
        except P21GateError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 3
    elif args.cmd == "p22b":
        try:
            if args.p22bcmd == "index":
                res = build_p22b_index(args.p22a_index, args.ccr_dir, args.out, e2_exclude=args.e2_exclude,
                                       known_ids=args.known_ids)
            else:
                res = p22b_gates(args.index)
        except (P21GateError, FileExistsError) as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 3
    elif args.cmd == "p21a":
        try:
            if args.p21acmd == "base-audit":
                res = p21a_base_audit(args.p18_index, args.kept, args.out, n=args.n, seed=args.seed,
                                      tiles_seed=args.tiles_seed)
                print(json.dumps(res, indent=1))
                if not res["pass"]:
                    print("refused: no existing base mix passes the darkness audit (A4: p21KDa does not train)",
                          file=sys.stderr)
                    return 3
                return 0
            if args.p21acmd == "anchors":
                spec = {"a2": {"root": args.a2_root}} if args.a2_root else args.spec
                res = build_p21a_anchors(args.p18_index, spec, args.out, device=args.device)
            elif args.p21acmd == "index":
                res = build_p21a_index(args.p18_index, args.anchors, args.base_audit, args.labels, args.qa, args.grids,
                                       args.out, e2_exclude=args.e2_exclude, known_ids=args.known_ids,
                                       device=args.device)
            elif args.p21acmd == "audit":
                res = p21a_darkness_audit_record(args.index, args.p18_index, args.kept, args.out, n=args.n,
                                                 seed=args.seed, tiles_seed=args.tiles_seed)
                res = {k: v for k, v in res.items() if k != "results"} | {
                    "darkness_auc": {m: r["darkness_auc"] for m, r in res["results"].items()},
                    "smoothness_auc": {m: r["smoothness_auc"] for m, r in res["results"].items()}}
            else:
                res = p21a_gates(args.index)
        except (P21GateError, FileExistsError) as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 3
    elif args.cmd == "bprime":
        if args.bpcmd == "index":
            def by_kind(groups: Sequence[Sequence[str]], flag: str) -> dict[str, list[str]]:
                out: dict[str, list[str]] = {}
                for grp in groups:
                    if len(grp) < 2 or grp[0] in out:
                        raise SystemExit(f"{flag}: give KIND PATH [PATH ...] once per kind, got {list(grp)}")
                    out[grp[0]] = list(grp[1:])
                return out

            res = build_bprime_index(args.p18, by_kind(args.fakes, "--fakes"), by_kind(args.passed, "--passed"),
                                     args.bg_grids, args.fake_grids, args.anchors, args.out, args.drop_ids,
                                     device=args.device)
        elif args.bpcmd == "qa":
            out = args.out or str(Path(args.index).parent / BPRIME_QA_SHEET.format(kind=args.kind))
            res = make_r6c_qa(args.index, out, n=args.n, seed=args.seed, kind=args.kind)
        else:
            out = args.out or str(Path(args.index).parent / BPRIME_GATE_FILES["audit"])
            res = darkness_audit_record(args.index, args.p18_index, args.kept, out, n=args.n, seed=args.seed,
                                        tiles_seed=args.tiles_seed)
    elif args.cmd == "n8":
        if args.n8cmd == "select":
            res = select_n8(args.spec, args.out)
        elif args.n8cmd == "annotate":
            res = annotate_n8(args.n8, args.probe, args.grids, device=args.device)
        elif args.n8cmd == "qa":
            res = make_n8_qa(args.index, args.sheets, args.key, n=args.n, first=args.first,
                             answer_dir=args.answer_dir, stem=args.stem, name=args.name)
        else:
            try:
                res = n8_drops(args.key, args.answers, args.n8, args.out, rulings_path=args.rulings)
            except N8QAError as exc:
                print(f"refused: {exc}", file=sys.stderr)
                return 3
    else:
        pids = None
        if args.pids_from_key:
            want = set(json.loads(Path(args.pids_from_key).read_text())["items"])
            pids = sorted(p for p in json.loads((Path(args.labels) / "labels.json").read_text())["items"]
                          if p in want)
        res = make_label_qa(args.labels, args.sheets, args.key, pids=pids, first=args.first,
                            answer_dir=args.answer_dir, stem=args.stem, name=args.name)
        res["zero_core"] = len(res["zero_core"])
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

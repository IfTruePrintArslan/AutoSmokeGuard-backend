"""In-domain training material from the corpus's tuning scenes: plume masks and hard negatives.

Phase 4 trains one segmenter per protocol fold on the *other* folds' scenes.  This
module produces the material, once per item; :mod:`mlcore.training.finetune_data`
decides per fold what may be used (never the held-out fold, never the final test,
never a never-train photo).

Plume masks (smoky clips)
    1. Box proposals: connected DB-Net smoke regions on the product's own sampled
       frames (the DB-Net track's block cache, read-only), at least
       :data:`MIN_BLOCKS` blocks.  Proposals only say *where to look*.
    2. SAM ViT-B (CPU; the checkpoint is loaded with ``weights_only=True`` into
       ultralytics' architecture) prompted with each box.  Of SAM's three masks
       the one agreeing best with the DB-Net blocks inside the box is kept --
       SAM's own IoU head prefers solid objects (bodywork) over a translucent
       plume.
    3. Automatic gate per box (:func:`gate_box`): the mask must fill a sane share
       of its box, stay inside it, and agree with the blocks.
    4. Human visual QA of contact sheets, per frame: a frame is accepted only if
       its mask lies on smoke **and** no visible plume in the frame is left
       unmasked (an unmasked plume would be taught as background).  Verdicts are
       stored in the QA file with a note; nothing reaches training without one.

Hard negatives (clean clips)
    Product-shaped windows -- the exhaust ROI and the above-the-cab stack region --
    of detections in clean clips, chosen where the shipped model comes closest to
    firing (from the ROI cache), plus some ordinary ones.  The crop gets an
    all-zero mask.  Every item's windows are QA'd on a contact sheet too.

Frames are decoded exactly as the product decodes them (``diag_stages._frames``)
and stored raw (PNG); training enhances the whole frame and crops, as the
product does.  Media never enters git: frames, masks and sheets live under
``<data root>/datasets/corpus_masks``; the committed manifest holds relative
paths, sha256s and provenance only.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from .. import pipeline as P
from ..config import MLConfig
from . import finetune_data as FD
from . import protocol as PR
from . import roi_cache as RC
from .diag_stages import _frames

logger = logging.getLogger("asg.ml")

SCHEMA = "asg.corpus_masks/1"
DEFAULT_MANIFEST_PATH: Path = Path(__file__).resolve().with_name("corpus_masks.json")
OUT_SUBDIR = "datasets/corpus_masks"
SAM_CHECKPOINT = "checkpoints/sam_vit_b_01ec64.pth"
SAM_SHA256 = "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912"
DBNET_CACHE = "uni-out/smoke-improve/dbnet/cache/Coarse2fine"

#: DB-Net proposal settings.
BLOCK_THR = 0.5
MIN_BLOCKS = 4
FRAMES_PER_CLIP = 8
MIN_SEQ_GAP = 2
#: Per-box gate.
GATE_FILL = (0.08, 0.92)
GATE_OUTSIDE = 0.05
GATE_AGREE = 0.30
#: Hard negatives per clean item.
NEG_NEAR = 8
NEG_PLAIN = 4
NEG_GEOMS = ("exhaust", "stack_u10_s3")
#: Smoky sources whose plume masks already exist in ``datasets/realvid_masks``
#: (temporal background subtraction + visual review; 112 + 38 frames).  They are
#: not re-masked with SAM; :mod:`finetune_data` serves them under the same fold rule.
PLUME_FROM_REALVID = frozenset({"src_ia_smoketypes", "src_px_exhaust_pipe_closeup"})


# --------------------------------------------------------------------------- #
# SAM, box-prompted, CPU
# --------------------------------------------------------------------------- #

class SamBox:
    """Minimal box-prompted SAM ViT-B predictor (the SamPredictor recipe)."""

    def __init__(self, checkpoint: Path, expected_sha256: str | None = SAM_SHA256) -> None:
        import torch  # noqa: PLC0415
        from ultralytics.models.sam.build import build_sam_vit_b  # noqa: PLC0415

        checkpoint = Path(checkpoint)
        if expected_sha256 and FD.sha256_file(checkpoint) != expected_sha256:
            raise ValueError(f"{checkpoint}: sha256 mismatch")
        self.torch = torch
        self.model = build_sam_vit_b(checkpoint=None)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.size = 1024
        self.mean = np.array([123.675, 116.28, 103.53], np.float32)
        self.std = np.array([58.395, 57.12, 57.375], np.float32)
        self._emb = None

    def set_image(self, bgr: np.ndarray) -> None:
        torch = self.torch
        h, w = bgr.shape[:2]
        s = self.size / float(max(h, w))
        nh, nw = int(h * s + 0.5), int(w * s + 0.5)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = (cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) - self.mean) / self.std
        pad = np.zeros((self.size, self.size, 3), np.float32)
        pad[:nh, :nw] = x
        with torch.no_grad():
            t = torch.from_numpy(pad).permute(2, 0, 1)[None]
            self._emb = self.model.image_encoder(t)
        self._shape, self._scale, self._new = (h, w), s, (nh, nw)

    def predict_box(self, box: Sequence[float], pos: Sequence[Sequence[float]] = (),
                    neg: Sequence[Sequence[float]] = ()) -> tuple[np.ndarray, np.ndarray]:
        """Three candidate masks (bool, frame size) and SAM's IoU predictions for an xyxy box (+ points)."""
        torch = self.torch
        b = torch.tensor([[float(v) * self._scale for v in box]], dtype=torch.float32)
        pts = None
        if pos or neg:
            xy = torch.tensor([[[float(x) * self._scale, float(y) * self._scale] for x, y in list(pos) + list(neg)]],
                              dtype=torch.float32)
            lab = torch.tensor([[1] * len(pos) + [0] * len(neg)], dtype=torch.int32)
            pts = (xy, lab)
        with torch.no_grad():
            sparse, dense = self.model.prompt_encoder(points=pts, boxes=b, masks=None)
            low, iou = self.model.mask_decoder(image_embeddings=self._emb,
                                               image_pe=self.model.prompt_encoder.get_dense_pe(),
                                               sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                               multimask_output=True)
            up = torch.nn.functional.interpolate(low, (self.size, self.size), mode="bilinear", align_corners=False)
            nh, nw = self._new
            up = up[..., :nh, :nw]
            up = torch.nn.functional.interpolate(up, self._shape, mode="bilinear", align_corners=False)
        return (up[0] > 0.0).numpy(), iou[0].numpy()


# --------------------------------------------------------------------------- #
# Proposals and the gate
# --------------------------------------------------------------------------- #

def block_mask(grid: np.ndarray, shape: Sequence[int], thr: float = BLOCK_THR) -> np.ndarray:
    """DB-Net block grid -> boolean frame-size mask (nearest)."""
    return cv2.resize((np.asarray(grid, np.float32) >= thr).astype(np.uint8), (int(shape[1]), int(shape[0])),
                      interpolation=cv2.INTER_NEAREST).astype(bool)


def proposals(grid: np.ndarray, shape: Sequence[int], thr: float = BLOCK_THR,
              min_blocks: int = MIN_BLOCKS) -> list[tuple[int, int, int, int]]:
    """xyxy boxes of connected block regions with at least ``min_blocks`` blocks, half a block of margin."""
    g = (np.asarray(grid, np.float32) >= thr).astype(np.uint8)
    n, _lab, st, _c = cv2.connectedComponentsWithStats(g, connectivity=8)
    gh, gw = g.shape
    sy, sx = shape[0] / float(gh), shape[1] / float(gw)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < min_blocks:
            continue
        x, y, w, h = st[i, :4]
        out.append((max(0, int((x - 0.5) * sx)), max(0, int((y - 0.5) * sy)),
                    min(int(shape[1]), int((x + w + 0.5) * sx)), min(int(shape[0]), int((y + h + 0.5) * sy))))
    return out


def gate_box(mask: np.ndarray, box: Sequence[int], blocks: np.ndarray) -> tuple[bool, dict[str, float]]:
    """Is one SAM mask a plausible plume for its box?  Returns (ok, stats)."""
    x0, y0, x1, y1 = (int(v) for v in box)
    inside = np.zeros(mask.shape, bool)
    inside[y0:y1, x0:x1] = True
    tot = float(mask.sum())
    area = float(max(1, (x1 - x0) * (y1 - y0)))
    fill = float((mask & inside).sum()) / area
    outside = float((mask & ~inside).sum()) / tot if tot else 1.0
    b = blocks & inside
    inter = float((mask & b).sum())
    union = float(((mask & inside) | b).sum())
    agree = inter / union if union else 0.0
    st = {"fill": round(fill, 4), "outside": round(outside, 4), "agree": round(agree, 4)}
    ok = GATE_FILL[0] <= fill <= GATE_FILL[1] and outside <= GATE_OUTSIDE and agree >= GATE_AGREE
    return ok, st


def pick_frames(n_props: Sequence[float], k: int = FRAMES_PER_CLIP, gap: int = MIN_SEQ_GAP) -> list[int]:
    """Up to ``k`` frame indices with the most proposal area, at least ``gap`` apart."""
    order = sorted(range(len(n_props)), key=lambda s: (-n_props[s], s))
    out: list[int] = []
    for s in order:
        if n_props[s] <= 0 or len(out) >= k:
            break
        if all(abs(s - t) >= gap for t in out):
            out.append(s)
    return sorted(out)


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #

def _png_sha(path: Path, img: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), img):
        raise OSError(f"could not write {path}")
    return FD.sha256_file(path)


def _vehicle_for(dets: Sequence[Sequence[Any]], seq: int, mask: np.ndarray) -> dict[str, int] | None:
    """The detection on frame ``seq`` most plausibly emitting the plume: nearest box to the mask's mass."""
    ds = [d for d in dets if d[0] == seq]
    if not ds or not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    cx, cy = float(xs.mean()), float(ys.mean())

    def dist(d: Sequence[Any]) -> float:
        x, y, w, h = d[2], d[3], d[4], d[5]
        dx = max(x - cx, 0.0, cx - (x + w))
        dy = max(y - cy, 0.0, cy - (y + h))
        return float(np.hypot(dx, dy)) / max(1.0, float(np.sqrt(w * h)))

    d = min(ds, key=dist)
    return {"x": int(d[2]), "y": int(d[3]), "w": int(d[4]), "h": int(d[5])}


def build_plume_item(item: Mapping[str, Any], data_root: Path, sam: SamBox, cache_item: Mapping[str, Any],
                     grids: np.ndarray, cfg: MLConfig) -> list[dict[str, Any]]:
    """SAM masks on up to FRAMES_PER_CLIP frames of one smoky clip; returns proposal records (pre-QA)."""
    out_root = Path(data_root) / OUT_SUBDIR
    frames = [f[2] for f in _frames(Path(data_root) / item["path"], cfg)]
    if len(frames) != len(grids):
        raise ValueError(f"{item['id']}: {len(frames)} frames but {len(grids)} DB-Net grids")
    shape = frames[0].shape[:2]
    props = [proposals(g, shape) for g in grids]
    area = [sum((b[2] - b[0]) * (b[3] - b[1]) for b in p) for p in props]
    recs = []
    for seq in pick_frames(area):
        frame = frames[seq]
        blocks = block_mask(grids[seq], shape)
        sam.set_image(frame)
        union = np.zeros(shape, bool)
        boxes = []
        for box in props[seq]:
            cands, ious = sam.predict_box(box)
            best = max(range(len(cands)), key=lambda j: (gate_box(cands[j], box, blocks)[1]["agree"], j))
            ok, st = gate_box(cands[best], box, blocks)
            boxes.append({"box": list(map(int, box)), "gate": ok, "sam_iou": round(float(ious[best]), 4),
                          "choice": int(best), **st})
            if ok:
                union |= cands[best]
        if not union.any():
            recs.append({"item": item["id"], "seq": int(seq), "kind": "plume", "auto": "rejected", "boxes": boxes})
            continue
        stem = f"{item['id'].replace(':', '_')}__s{seq:03d}"
        img_rel = f"{OUT_SUBDIR}/frames/{stem}.png"
        msk_rel = f"{OUT_SUBDIR}/masks/{stem}.png"
        img_sha = _png_sha(out_root / "frames" / f"{stem}.png", frame)
        msk_sha = _png_sha(out_root / "masks" / f"{stem}.png", union.astype(np.uint8) * 255)
        recs.append({"item": item["id"], "seq": int(seq), "kind": "plume", "auto": "passed", "boxes": boxes,
                     "image": img_rel, "image_sha256": img_sha, "mask": msk_rel, "mask_sha256": msk_sha,
                     "mask_frac": round(float(union.mean()), 6),
                     "vehicle_box": _vehicle_for(cache_item["dets"], seq, union)})
    return recs


def build_manual_item(item: Mapping[str, Any], data_root: Path, sam: SamBox, cache_item: Mapping[str, Any],
                      spec: Mapping[str, Sequence[Mapping[str, Any]]], cfg: MLConfig) -> list[dict[str, Any]]:
    """SAM masks from boxes (and points) placed by hand on frames where DB-Net proposals failed.

    ``spec[str(seq)] = [{"box": [x0,y0,x1,y1], "pos": [[x,y],...], "neg": [[x,y],...]}, ...]``.  The
    gate is fill/outside only (there are no blocks to agree with); of SAM's three
    masks the gate-passing one with the highest predicted IoU is kept.
    """
    out_root = Path(data_root) / OUT_SUBDIR
    frames = [f[2] for f in _frames(Path(data_root) / item["path"], cfg)]
    recs = []
    for seq_s, prompts in sorted(spec.items(), key=lambda kv: int(kv[0])):
        seq = int(seq_s)
        frame = frames[seq]
        shape = frame.shape[:2]
        sam.set_image(frame)
        union = np.zeros(shape, bool)
        boxes = []
        everything = np.ones(shape, bool)
        for pr in prompts:
            box = [int(v) for v in pr["box"]]
            cands, ious = sam.predict_box(box, pr.get("pos", ()), pr.get("neg", ()))
            passing = [j for j in range(len(cands)) if gate_box(cands[j], box, everything)[1]["fill"] >= GATE_FILL[0]
                       and gate_box(cands[j], box, everything)[1]["fill"] <= GATE_FILL[1]
                       and gate_box(cands[j], box, everything)[1]["outside"] <= GATE_OUTSIDE]
            best = max(passing, key=lambda j: (float(ious[j]), -j)) if passing else int(np.argmax(ious))
            st = gate_box(cands[best], box, everything)[1]
            boxes.append({"box": box, "pos": pr.get("pos", []), "neg": pr.get("neg", []), "source": "manual",
                          "gate": bool(passing), "sam_iou": round(float(ious[best]), 4), "choice": int(best),
                          "fill": st["fill"], "outside": st["outside"]})
            if passing:
                union |= cands[best]
        if not union.any():
            recs.append({"item": item["id"], "seq": seq, "kind": "plume", "auto": "rejected", "boxes": boxes,
                         "prompt": "manual"})
            continue
        stem = f"{item['id'].replace(':', '_')}__s{seq:03d}_m"
        img_sha = _png_sha(out_root / "frames" / f"{stem}.png", frame)
        msk_sha = _png_sha(out_root / "masks" / f"{stem}.png", union.astype(np.uint8) * 255)
        recs.append({"item": item["id"], "seq": seq, "kind": "plume", "auto": "passed", "boxes": boxes,
                     "prompt": "manual", "image": f"{OUT_SUBDIR}/frames/{stem}.png", "image_sha256": img_sha,
                     "mask": f"{OUT_SUBDIR}/masks/{stem}.png", "mask_sha256": msk_sha,
                     "mask_frac": round(float(union.mean()), 6),
                     "vehicle_box": _vehicle_for(cache_item["dets"], seq, union)})
    return recs


def build_region_item(item: Mapping[str, Any], data_root: Path, sam: SamBox, cache_item: Mapping[str, Any],
                      spec: Mapping[str, Sequence[Mapping[str, Any]]], cfg: MLConfig, max_frames: int,
                      prompt: str = "cver") -> list[dict[str, Any]]:
    """SAM masks prompted by externally supplied smoke regions (e.g. confirmed DB-Net c_ver evidence).

    ``spec[str(seq)] = [{"box": [x0,y0,x1,y1], "blocks": [[x0,y0,x1,y1], ...]}, ...]``; up to
    ``max_frames`` evenly spaced frames are used.  The gate is :func:`gate_box` against the
    region's own blocks, exactly as for DB-Net proposals.
    """
    out_root = Path(data_root) / OUT_SUBDIR
    frames = [f[2] for f in _frames(Path(data_root) / item["path"], cfg)]
    seqs = sorted(int(k) for k in spec)
    if len(seqs) > max_frames:
        seqs = [seqs[int(round(i))] for i in np.linspace(0, len(seqs) - 1, max_frames)]
    recs = []
    for seq in seqs:
        frame = frames[seq]
        shape = frame.shape[:2]
        sam.set_image(frame)
        union = np.zeros(shape, bool)
        boxes = []
        for reg in spec[str(seq)]:
            blocks = np.zeros(shape, bool)
            for x0, y0, x1, y1 in reg["blocks"]:
                blocks[y0:y1, x0:x1] = True
            box = [int(v) for v in reg["box"]]
            cands, ious = sam.predict_box(box)
            best = max(range(len(cands)), key=lambda j: (gate_box(cands[j], box, blocks)[1]["agree"], j))
            ok, st = gate_box(cands[best], box, blocks)
            boxes.append({"box": box, "gate": ok, "sam_iou": round(float(ious[best]), 4), "choice": int(best),
                          "source": prompt, **st})
            if ok:
                union |= cands[best]
        if not union.any():
            recs.append({"item": item["id"], "seq": int(seq), "kind": "plume", "auto": "rejected", "boxes": boxes,
                         "prompt": prompt})
            continue
        stem = f"{item['id'].replace(':', '_')}__s{seq:03d}_{prompt[0]}"
        img_sha = _png_sha(out_root / "frames" / f"{stem}.png", frame)
        msk_sha = _png_sha(out_root / "masks" / f"{stem}.png", union.astype(np.uint8) * 255)
        recs.append({"item": item["id"], "seq": int(seq), "kind": "plume", "auto": "passed", "boxes": boxes,
                     "prompt": prompt, "image": f"{OUT_SUBDIR}/frames/{stem}.png", "image_sha256": img_sha,
                     "mask": f"{OUT_SUBDIR}/masks/{stem}.png", "mask_sha256": msk_sha,
                     "mask_frac": round(float(union.mean()), 6),
                     "vehicle_box": _vehicle_for(cache_item["dets"], seq, union)})
    return recs


def _closeness(feats: np.ndarray, floor: float) -> np.ndarray:
    th = np.array([P.MIN_SMOKE_AREA_RATIO, P.MIN_SMOKE_BLOB_RATIO, floor, P.MIN_SMOKE_DENSITY], np.float32)
    return (feats / th).min(axis=-1)


def build_negative_item(item: Mapping[str, Any], data_root: Path, cache_item: Mapping[str, Any],
                        cfg: MLConfig, seed: int = 20261201) -> list[dict[str, Any]]:
    """Hard-negative windows for one clean item: the nearest-to-firing ROIs plus a few plain ones."""
    out_root = Path(data_root) / OUT_SUBDIR
    rng = np.random.default_rng([seed, int(hashlib.sha256(item["id"].encode()).hexdigest()[:8], 16)])
    geoms = list(cache_item["geoms"])
    ti = list(cache_item["thrs"]).index(0.5)
    floor = P.smoke_blob_floor(cache_item["shape"])
    cand = []
    for j, d in enumerate(cache_item["dets"]):
        for g in NEG_GEOMS:
            gi = geoms.index(g)
            x, y, w, h, meas = (int(v) for v in cache_item["rois"][j, gi])
            if not meas:
                continue
            c = float(_closeness(cache_item["feats"][j, gi, ti], floor))
            cand.append((c, j, g, (x, y, w, h), int(d[0])))
    if not cand:
        return []
    picked: list[tuple] = []
    used_seq: dict[int, int] = {}
    for c in sorted(cand, key=lambda t: -t[0]):
        if len([p for p in picked if p[0] >= 0.5]) >= NEG_NEAR or c[0] < 0.5:
            break
        if used_seq.get(c[4], 0) >= 2:
            continue
        picked.append(c)
        used_seq[c[4]] = used_seq.get(c[4], 0) + 1
    rest = [c for c in cand if c not in picked]
    for k in rng.permutation(len(rest))[:NEG_PLAIN]:
        picked.append(rest[int(k)])
    seqs = sorted({p[4] for p in picked})
    frames = {}
    for s, f in enumerate(_frames(Path(data_root) / item["path"], cfg)):
        if s in seqs:
            frames[s] = f[2]
    recs = []
    for c, j, g, (x, y, w, h), seq in sorted(picked, key=lambda t: (t[4], t[1], t[2])):
        stem = f"{item['id'].replace(':', '_')}__s{seq:03d}"
        img_path = out_root / "frames" / f"{stem}.png"
        img_sha = FD.sha256_file(img_path) if img_path.is_file() else _png_sha(img_path, frames[seq])
        d = cache_item["dets"][j]
        recs.append({"item": item["id"], "seq": int(seq), "kind": "negative", "auto": "passed",
                     "image": f"{OUT_SUBDIR}/frames/{stem}.png", "image_sha256": img_sha,
                     "window": {"x": x, "y": y, "w": w, "h": h}, "geom": g, "closeness": round(c, 4),
                     "vehicle_box": {"x": int(d[2]), "y": int(d[3]), "w": int(d[4]), "h": int(d[5])},
                     "vehicle_type": str(d[7])})
    return recs


# --------------------------------------------------------------------------- #
# Contact sheets for QA
# --------------------------------------------------------------------------- #

def plume_sheet(recs: Sequence[Mapping[str, Any]], data_root: Path, out: Path, width: int = 400) -> None:
    """Per frame: raw frame | frame with the mask outlined (yellow), proposal boxes (green ok / red gated)."""
    tiles = []
    for r in recs:
        if r.get("auto") != "passed":
            continue
        img = cv2.imread(str(Path(data_root) / r["image"]))
        m = cv2.imread(str(Path(data_root) / r["mask"]), cv2.IMREAD_GRAYSCALE) > 127
        ov = img.copy()
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(ov, cs, -1, (0, 255, 255), 2)
        for b in r["boxes"]:
            cv2.rectangle(ov, tuple(b["box"][:2]), tuple(b["box"][2:]), (0, 200, 0) if b["gate"] else (0, 0, 255), 1)
        s = width / float(img.shape[1])
        a = cv2.resize(img, (width, int(img.shape[0] * s)))
        b = cv2.resize(ov, (width, int(img.shape[0] * s)))
        t = np.hstack([a, np.full((a.shape[0], 4, 3), 255, np.uint8), b])
        t = cv2.copyMakeBorder(t, 18, 4, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(t, f"{r['item']} s{r['seq']} frac {r['mask_frac']:.3f}", (3, 13), cv2.FONT_HERSHEY_SIMPLEX,
                    0.42, (255, 255, 255), 1)
        tiles.append(t)
    _grid(tiles, out, cols=2)


def negative_sheet(recs: Sequence[Mapping[str, Any]], data_root: Path, out: Path, cell: int = 220) -> None:
    """Every negative window as the product would crop it (raw, unenhanced), with its context."""
    tiles = []
    for r in recs:
        img = cv2.imread(str(Path(data_root) / r["image"]))
        w = r["window"]
        crop = img[w["y"]:w["y"] + w["h"], w["x"]:w["x"] + w["w"]]
        if crop.size == 0:
            continue
        s = cell / float(max(crop.shape[:2]))
        crop = cv2.resize(crop, (max(1, int(crop.shape[1] * s)), max(1, int(crop.shape[0] * s))))
        ctx = img.copy()
        cv2.rectangle(ctx, (w["x"], w["y"]), (w["x"] + w["w"], w["y"] + w["h"]), (0, 0, 255), 2)
        ctx = cv2.resize(ctx, (int(cell * 1.4), int(cell * 1.4 * img.shape[0] / img.shape[1])))
        hh = max(crop.shape[0], ctx.shape[0])
        t = np.hstack([cv2.copyMakeBorder(crop, 0, hh - crop.shape[0], 0, cell - crop.shape[1], cv2.BORDER_CONSTANT),
                       np.full((hh, 3, 3), 255, np.uint8),
                       cv2.copyMakeBorder(ctx, 0, hh - ctx.shape[0], 0, 0, cv2.BORDER_CONSTANT)])
        t = cv2.copyMakeBorder(t, 16, 3, 0, 0, cv2.BORDER_CONSTANT)
        cv2.putText(t, f"{r['item'][:30]} s{r['seq']} {r['geom'][:7]} c{r['closeness']:.2f}", (3, 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        tiles.append(t)
    _grid(tiles, out, cols=3)


def _grid(tiles: list[np.ndarray], out: Path, cols: int) -> None:
    if not tiles:
        return
    w = max(t.shape[1] for t in tiles)
    h = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, h - t.shape[0], 0, w - t.shape[1], cv2.BORDER_CONSTANT) for t in tiles]
    rows = [np.hstack(tiles[i:i + cols] + [np.zeros_like(tiles[0])] * (cols - len(tiles[i:i + cols])))
            for i in range(0, len(tiles), cols)]
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])


# --------------------------------------------------------------------------- #
# Manifest
# --------------------------------------------------------------------------- #

def eligible_items(protocol: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Tuning-pool clips only: never a final-test item, never an eval_extra photo (all never-train)."""
    return [i for i in protocol["items"] if i["role"] == "tune" and i["media"] == "clip"]


def finalize(records: Iterable[Mapping[str, Any]], qa: Mapping[str, Mapping[str, Any]],
             protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Join records with QA verdicts into the committed manifest (only QA-accepted records train)."""
    by_id = {i["id"]: i for i in protocol["items"]}
    out = []
    seen: set[str] = set()
    for r in records:
        if r.get("auto") != "passed":
            continue
        key = record_key(r)
        if key in seen:  # two detections with the identical window: one record
            continue
        seen.add(key)
        v = qa.get(key)
        if v is None:
            raise ValueError(f"{key}: no QA verdict")
        it = by_id[r["item"]]
        if it["role"] != "tune" or it["media"] != "clip":
            raise FD.ContaminationError(f"{key}: item {r['item']} is not a tuning-pool clip")
        out.append({**{k: v2 for k, v2 in r.items() if k != "auto"}, "key": key, "qa": v["verdict"],
                    "qa_note": v.get("note", ""), "scene": it["scene"], "fold": it["fold"],
                    "source": it["source"], "clip_sha256": it["sha256"]})
    return {"schema": SCHEMA, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "protocol_seed": protocol["seed"], "sam_checkpoint": SAM_CHECKPOINT, "sam_sha256": SAM_SHA256,
            "gate": {"block_thr": BLOCK_THR, "min_blocks": MIN_BLOCKS, "fill": GATE_FILL, "outside": GATE_OUTSIDE,
                     "agree": GATE_AGREE},
            "records": out}


def record_key(r: Mapping[str, Any]) -> str:
    if r["kind"] == "plume":
        return f"plume:{r['item']}:s{r['seq']}" + {"manual": ":m", "cver": ":c"}.get(r.get("prompt"), "")
    w = r["window"]
    return f"neg:{r['item']}:s{r['seq']}:{r['geom']}:{w['x']},{w['y']},{w['w']},{w['h']}"


def load_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> dict[str, Any]:
    data = json.loads(Path(path).read_text())
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {data.get('schema')!r}, expected {SCHEMA!r}")
    return data


def main(argv: Sequence[str] | None = None) -> int:
    import argparse  # noqa: PLC0415

    ap = argparse.ArgumentParser(prog="python -m mlcore.training.corpus_masks", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="SAM plume masks + hard-negative windows (pre-QA) and contact sheets")
    g.add_argument("--data-root", default=str(FD.DEFAULT_DATA_ROOT))
    g.add_argument("--roi-cache", required=True)
    g.add_argument("--work", required=True, help="JSONL of pre-QA records + sheets go here")
    g.add_argument("--only", default="")
    g.add_argument("--kinds", default="plume,negative")
    m = sub.add_parser("manual", help="SAM masks from hand-placed boxes (spec JSON: item -> seq -> prompts)")
    m.add_argument("--data-root", default=str(FD.DEFAULT_DATA_ROOT))
    m.add_argument("--roi-cache", required=True)
    m.add_argument("--work", required=True)
    m.add_argument("--spec", required=True)
    rg = sub.add_parser("regions", help="SAM masks prompted by supplied smoke regions (spec: item -> seq -> regions)")
    rg.add_argument("--data-root", default=str(FD.DEFAULT_DATA_ROOT))
    rg.add_argument("--roi-cache", required=True)
    rg.add_argument("--work", required=True)
    rg.add_argument("--spec", required=True)
    rg.add_argument("--prompt", default="cver")
    rg.add_argument("--max-frames", default="6", help="N, or N,source=M,... per source")
    rg.add_argument("--skip", default="", help="comma list of items to leave out")
    rg.add_argument("--threads", type=int, default=2)
    f = sub.add_parser("finalize", help="join pre-QA records with QA verdicts into the committed manifest")
    f.add_argument("--work", required=True)
    f.add_argument("--qa", required=True)
    f.add_argument("--out", default=str(DEFAULT_MANIFEST_PATH))
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    proto = PR.load_protocol()
    if args.cmd == "finalize":
        work = Path(args.work)
        recs = [json.loads(line) for line in (work / "records.jsonl").read_text().splitlines() if line.strip()]
        qa = json.loads(Path(args.qa).read_text())
        man = finalize(recs, qa, proto)
        FD.write_splits(man, Path(args.out))
        logger.info("%d records (%d accepted)", len(man["records"]),
                    sum(r["qa"] == "accept" for r in man["records"]))
        return 0
    data_root = Path(args.data_root)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    cfg = MLConfig(device="cpu").validate()
    if args.cmd == "regions":
        import torch  # noqa: PLC0415

        torch.set_num_threads(args.threads)
        spec = json.loads(Path(args.spec).read_text())
        by_id = {i["id"]: i for i in eligible_items(proto)}
        parts = args.max_frames.split(",")
        default_n = int(parts[0])
        per_src = {k: int(v) for k, v in (x.split("=") for x in parts[1:])}
        skip = set(filter(None, args.skip.split(",")))
        sam = SamBox(data_root / SAM_CHECKPOINT)
        jl = work / "records.jsonl"
        have = {record_key(json.loads(x)) for x in jl.read_text().splitlines() if x.strip()} if jl.is_file() else set()
        for iid, per_seq in spec.items():
            if iid in skip:
                continue
            it = by_id[iid]  # KeyError: not a tuning-pool clip
            if it["label"] != "pos":
                raise ValueError(f"{iid}: plume regions on a clean item")
            if any(k.startswith(f"plume:{iid}:") and k.endswith(":c") for k in have):
                continue
            ci = RC.load_item(Path(args.roi_cache) / f"{iid.replace(':', '_')}.npz")
            recs = build_region_item(it, data_root, sam, ci, per_seq, cfg, per_src.get(it["source"], default_n),
                                     args.prompt)
            plume_sheet(recs, data_root, work / "sheets" / f"{args.prompt}_{iid}.jpg")
            with jl.open("a") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
            logger.info("%s: %d region records (%d passed)", iid, len(recs), sum(r["auto"] == "passed" for r in recs))
        return 0
    if args.cmd == "manual":
        spec = json.loads(Path(args.spec).read_text())
        by_id = {i["id"]: i for i in eligible_items(proto)}
        sam = SamBox(data_root / SAM_CHECKPOINT)
        jl = work / "records.jsonl"
        have = {record_key(json.loads(x)) for x in jl.read_text().splitlines() if x.strip()
                and json.loads(x).get("auto") == "passed"} if jl.is_file() else set()
        for iid, per_seq in spec.items():
            it = by_id[iid]  # KeyError: not a tuning-pool clip
            if it["label"] != "pos":
                raise ValueError(f"{iid}: manual plume boxes on a clean item")
            ci = RC.load_item(Path(args.roi_cache) / f"{iid.replace(':', '_')}.npz")
            recs = build_manual_item(it, data_root, sam, ci, per_seq, cfg)
            clash = [record_key(r) for r in recs if r.get("auto") == "passed" and record_key(r) in have]
            if clash:
                raise ValueError(f"manual records clash with existing ones: {clash}")
            plume_sheet(recs, data_root, work / "sheets" / f"manual_{iid}.jpg")
            with jl.open("a") as fh:
                for r in recs:
                    fh.write(json.dumps(r) + "\n")
            logger.info("%s: %d manual records (%d passed)", iid, len(recs), sum(r["auto"] == "passed" for r in recs))
        return 0
    kinds = set(args.kinds.split(","))
    items = eligible_items(proto)
    if args.only:
        items = [i for i in items if i["id"] in set(args.only.split(","))]
    sam = SamBox(data_root / SAM_CHECKPOINT) if "plume" in kinds else None
    done = set()
    jl = work / "records.jsonl"
    if jl.is_file():
        done = {(json.loads(x)["item"], json.loads(x)["kind"]) for x in jl.read_text().splitlines() if x.strip()}
    t0 = time.time()
    for n, it in enumerate(items, 1):
        kind = "plume" if it["label"] == "pos" else "negative"
        if kind not in kinds or (it["id"], kind) in done:
            continue
        if kind == "plume" and it["source"] in PLUME_FROM_REALVID:
            continue
        ci = RC.load_item(Path(args.roi_cache) / f"{it['id'].replace(':', '_')}.npz")
        t = time.time()
        if kind == "plume":
            gp = data_root / DBNET_CACHE / f"{it['id']}.npz"
            grids = np.load(gp, allow_pickle=False)["grids"]
            recs = build_plume_item(it, data_root, sam, ci, grids, cfg)
            plume_sheet(recs, data_root, work / "sheets" / f"plume_{it['id']}.jpg")
        else:
            recs = build_negative_item(it, data_root, ci, cfg)
            negative_sheet(recs, data_root, work / "sheets" / f"neg_{it['id']}.jpg")
        with jl.open("a") as fh:
            for r in recs or [{"item": it["id"], "kind": kind, "auto": "none"}]:
                fh.write(json.dumps(r) + "\n")
        logger.info("[%d/%d] %-44s %-8s %d records (%d passed) %.1fs (total %.0fs)", n, len(items), it["id"], kind,
                    len(recs), sum(r.get("auto") == "passed" for r in recs), time.time() - t, time.time() - t0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

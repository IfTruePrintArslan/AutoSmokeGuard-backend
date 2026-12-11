"""Cache the expensive stages once; replay the product decision for many ROI / rule configurations.

Phase 1 showed that most real smoky clips are lost because the plume is outside
the exhaust ROI -- vertical-stack plumes rise above the cab.  Testing a second,
above-the-cab search region honestly needs many configurations scored
leave-one-source-out, so the expensive part is done once per item:

* frames decoded exactly as :func:`mlcore.pipeline.analyze_media` decodes them,
  enhanced, and run through the product's own ``VehicleDetector.detect``;
* every detection segmented by the product's ``SmokeSegmenter.segment_many`` under
  each geometry in :data:`GEOMS` -- the product's exhaust ROI plus "stack" regions
  above the box -- and the four acceptance features computed at each mask
  threshold in :data:`THRS`.

:func:`score` then replays the decision for any configuration: which geometries
may fire, the mask threshold, multipliers on the four rule thresholds, and the
persistence parameters, through the real :class:`~mlcore.tracking.VehicleTracker`.
With the product configuration it must reproduce the product's alarms
(:func:`product_config`; checked against the clip harness).

For evidence review, a thumbnail of every frame with a near-firing ROI and the
probability map of every near-firing ROI are kept (small), so the frames an
alarm rests on can be drawn without re-running anything.

Schema 2 adds ``xfeats`` for the stack-region guards (ROI v2), computed at full
resolution on the enhanced frame, per detection x geometry x threshold x
light variant (:data:`LIGHT_VARIANTS`):

* the four rule features after removing *light* pixels from the mask --
  ``core``: saturated pixels (max channel >= :data:`SAT_LEVEL`); ``disc2``: those
  plus a disc of :data:`LIGHT_DISC_K` x the equivalent radius around every
  compact saturated component (a lamp and its glow; components larger than
  :data:`LIGHT_MAX_FRAC` of the frame, e.g. blown-out sky, get no disc);
* ``gap``: how far the bottom of the largest blob sits above the vehicle box top,
  in box heights (negative = it reaches into the box) -- a stack plume starts at
  the cab, a lamp or a patch of sky floats free of it;
* ``xover``: share of that blob's width inside the box's horizontal extent.

The ``none`` variant's four features equal ``feats`` exactly (asserted).
"""

from __future__ import annotations

import io
import json
import logging
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from .. import pipeline as P
from ..config import MLConfig
from ..detector import VehicleDetector
from ..intensity import _as_prob_mask, extract_features, smoke_density
from ..preprocess import crop as crop_region
from ..preprocess import enhance
from ..segmenter import SmokeSegmenter
from ..tracking import VehicleTracker, persistent_tracks
from .diag_stages import CONDITIONS, _frames

logger = logging.getLogger("asg.ml")

SCHEMA = "asg.roi_cache/2"
THRS = (0.4, 0.5, 0.6)
#: (name, up, side, overlap): a region from ``up`` box-heights above the box top
#: down to ``overlap`` box-heights below it, widened by ``side`` box-widths each side.
STACK_GEOMS = (
    ("stack_u06_s0", 0.6, 0.0, 0.35), ("stack_u10_s0", 1.0, 0.0, 0.35), ("stack_u15_s0", 1.5, 0.0, 0.35),
    ("stack_u06_s3", 0.6, 0.3, 0.35), ("stack_u10_s3", 1.0, 0.3, 0.35), ("stack_u15_s3", 1.5, 0.3, 0.35),
)
GEOMS = ("exhaust",) + tuple(g[0] for g in STACK_GEOMS)
#: Keep a probability thumbnail for ROIs at least this close to firing (any threshold).
KEEP_CLOSENESS = 0.5
MASK_THUMB = 48
#: Light handling for the stack region (fixed before any data was scored).
LIGHT_VARIANTS = ("none", "core", "disc2")
SAT_LEVEL = 250
LIGHT_MIN_PX = 4
LIGHT_MAX_FRAC = 0.005
LIGHT_DISC_K = 2.0
#: Per (det, geom, thr, light variant): the four rule features, then gap and xover.
XFEATS = ("area", "blobr", "blobpx", "density", "gap", "xover")
NO_BLOB_GAP = 99.0


def stack_roi(bbox: Mapping[str, int], shape: Sequence[int], up: float, side: float, overlap: float) -> dict:
    """A region above the vehicle box (where a vertical-stack plume goes), clamped to the frame."""
    fh, fw = int(shape[0]), int(shape[1])
    x, y, w, h = int(bbox["x"]), int(bbox["y"]), max(1, int(bbox["w"])), max(1, int(bbox["h"]))
    x0 = max(0, int(round(x - side * w)))
    x1 = min(fw, int(round(x + w + side * w)))
    y0 = max(0, int(round(y - up * h)))
    y1 = min(fh, int(round(y + overlap * h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return {"x": x0, "y": y0, "w": 0, "h": 0}
    return {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}


def geom_roi(name: str, bbox: Mapping[str, int], shape: Sequence[int]) -> dict:
    if name == "exhaust":
        return VehicleDetector.exhaust_roi(bbox, shape)
    for g, up, side, ov in STACK_GEOMS:
        if g == name:
            return stack_roi(bbox, shape, up, side, ov)
    raise KeyError(name)


def _features(mask: np.ndarray, roi: np.ndarray) -> np.ndarray:
    """(len(THRS), 4) = area, blob ratio, blob pixels, density at each threshold."""
    out = np.zeros((len(THRS), 4), np.float32)
    for ti, t in enumerate(THRS):
        f = extract_features(mask, roi, binarise_at=t)
        out[ti] = (f["area_ratio"], f["largest_blob_ratio"], f["largest_blob_pixels"], smoke_density(f))
    return out


def light_exclusions(frame: np.ndarray) -> list[np.ndarray | None]:
    """Full-frame boolean masks of pixels to ignore, one per :data:`LIGHT_VARIANTS` entry."""
    core = (frame.max(axis=2) >= SAT_LEVEL).astype(np.uint8)
    disc = core.copy()
    n, _lab, st, cen = cv2.connectedComponentsWithStats(core, connectivity=8)
    lim = LIGHT_MAX_FRAC * frame.shape[0] * frame.shape[1]
    for i in range(1, n):
        a = float(st[i, cv2.CC_STAT_AREA])
        if LIGHT_MIN_PX <= a <= lim:
            r = max(1, int(round(LIGHT_DISC_K * np.sqrt(a / np.pi))))
            cv2.circle(disc, (int(round(cen[i][0])), int(round(cen[i][1]))), r, 1, -1)
    return [None, core.astype(bool), disc.astype(bool)]


def _crop_box(shape: Sequence[int], box: Mapping[str, int]) -> tuple[int, int, int, int]:
    """The exact slice :func:`mlcore.preprocess.crop` takes."""
    h, w = int(shape[0]), int(shape[1])
    x0 = max(0, min(int(box["x"]), w - 1))
    y0 = max(0, min(int(box["y"]), h - 1))
    x1 = max(x0 + 1, min(int(box["x"]) + int(box["w"]), w))
    y1 = max(y0 + 1, min(int(box["y"]) + int(box["h"]), h))
    return x0, y0, x1, y1


def blob_anchor(binary: np.ndarray, origin: tuple[int, int], vbox: Mapping[str, int]) -> tuple[float, float]:
    """(gap, xover) of the largest 8-connected blob of ``binary`` relative to vehicle box ``vbox``."""
    n, _lab, st, _cen = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    if n <= 1:
        return NO_BLOB_GAP, 0.0
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    bx0 = origin[0] + int(st[k, cv2.CC_STAT_LEFT])
    bx1 = bx0 + int(st[k, cv2.CC_STAT_WIDTH])
    bottom = origin[1] + int(st[k, cv2.CC_STAT_TOP]) + int(st[k, cv2.CC_STAT_HEIGHT]) - 1
    vh = max(1, int(vbox["h"]))
    gap = (int(vbox["y"]) - bottom) / float(vh)
    ov = max(0, min(bx1, int(vbox["x"]) + int(vbox["w"])) - max(bx0, int(vbox["x"])))
    return float(gap), float(ov / max(1, bx1 - bx0))


def _xfeatures(mask: np.ndarray, roi: np.ndarray, base: np.ndarray, excl: Sequence[np.ndarray | None],
               origin: tuple[int, int], vbox: Mapping[str, int]) -> np.ndarray:
    """(len(THRS), len(LIGHT_VARIANTS), 6); ``base`` is :func:`_features` of the untouched mask."""
    prob = _as_prob_mask(mask)
    if prob.shape[:2] != roi.shape[:2]:
        prob = cv2.resize(prob, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_LINEAR)
    out = np.zeros((len(THRS), len(LIGHT_VARIANTS), len(XFEATS)), np.float32)
    for vi, ex in enumerate(excl):
        p = prob if ex is None or not ex.any() else np.where(ex, 0.0, prob).astype(np.float32)
        for ti, t in enumerate(THRS):
            if p is prob:
                out[ti, vi, :4] = base[ti]
            else:
                f = extract_features(p, roi, binarise_at=t)
                out[ti, vi, :4] = (f["area_ratio"], f["largest_blob_ratio"], f["largest_blob_pixels"],
                                   smoke_density(f))
            out[ti, vi, 4:] = blob_anchor(p >= t, origin, vbox)
    return out


def build_item(path: Path, cfg: MLConfig, detector: Any, segmenter: Any) -> dict[str, Any]:
    """Decode, detect and segment one item under every geometry; return arrays + evidence thumbs."""
    dets, feats, xfeats, rois, frames_meta = [], [], [], [], []
    thumbs: dict[int, bytes] = {}
    masks: dict[str, np.ndarray] = {}
    shape = None
    for seq, (fi, _ts, raw) in enumerate(_frames(Path(path), cfg)):
        work = enhance(raw) if cfg.enhance else raw
        shape = work.shape
        floor = P.smoke_blob_floor(work.shape)
        ds = detector.detect(work)
        frames_meta.append((seq, int(fi), len(ds)))
        lights = light_exclusions(work) if ds else []
        crops, owners = [], []
        for di, d in enumerate(ds):
            for gi, g in enumerate(GEOMS):
                b = geom_roi(g, d["bbox"], work.shape)
                c = crop_region(work, b) if b["w"] > 0 and b["h"] > 0 else np.zeros((0, 0, 3), np.uint8)
                crops.append(c)
                owners.append((di, gi, b))
        seg = segmenter.segment_many(crops) if crops else []
        near_frame = False
        base = len(dets)
        for di, d in enumerate(ds):
            dets.append((seq, int(fi), d["bbox"]["x"], d["bbox"]["y"], d["bbox"]["w"], d["bbox"]["h"],
                         float(d.get("confidence", 0.0)), str(d.get("vehicle_type", "?"))))
            feats.append(np.zeros((len(GEOMS), len(THRS), 4), np.float32))
            xf = np.zeros((len(GEOMS), len(THRS), len(LIGHT_VARIANTS), len(XFEATS)), np.float32)
            xf[..., 4] = NO_BLOB_GAP
            xfeats.append(xf)
            rois.append(np.zeros((len(GEOMS), 5), np.int32))  # x, y, w, h, measurable
        for (di, gi, b), c, (m, _conf) in zip(owners, crops, seg):
            k = base + di
            measurable = bool(c.size) and min(c.shape[:2]) >= P.MIN_MEASURABLE_ROI_SIDE
            rois[k][gi] = (b["x"], b["y"], b["w"], b["h"], int(measurable))
            if not measurable:
                continue
            f = _features(m, c)
            feats[k][gi] = f
            x0, y0, x1, y1 = _crop_box(work.shape, b)
            assert (y1 - y0, x1 - x0) == c.shape[:2]
            xfeats[k][gi] = _xfeatures(m, c, f, [None if e is None else e[y0:y1, x0:x1] for e in lights],
                                       (x0, y0), ds[di]["bbox"])
            th = np.array([P.MIN_SMOKE_AREA_RATIO, P.MIN_SMOKE_BLOB_RATIO, floor, P.MIN_SMOKE_DENSITY], np.float32)
            close = float((f / th).min(axis=1).max())
            if close >= KEEP_CLOSENESS:
                near_frame = True
                masks[f"{k}:{gi}"] = cv2.resize(np.asarray(m, np.float32), (MASK_THUMB, MASK_THUMB),
                                                interpolation=cv2.INTER_AREA).astype(np.float16)
        if near_frame:
            s = 480.0 / work.shape[1]
            ok, buf = cv2.imencode(".jpg", cv2.resize(work, (480, max(1, int(work.shape[0] * s)))),
                                   [cv2.IMWRITE_JPEG_QUALITY, 70])
            if ok:
                thumbs[seq] = buf.tobytes()
    empty_x = np.zeros((0, len(GEOMS), len(THRS), len(LIGHT_VARIANTS), len(XFEATS)), np.float32)
    return {"dets": dets, "feats": np.stack(feats) if feats else np.zeros((0, len(GEOMS), len(THRS), 4), np.float32),
            "xfeats": np.stack(xfeats) if xfeats else empty_x,
            "rois": np.stack(rois) if rois else np.zeros((0, len(GEOMS), 5), np.int32),
            "frames": frames_meta, "shape": list(shape[:2]) if shape is not None else [0, 0],
            "thumbs": thumbs, "masks": masks}


def save_item(entry: Mapping[str, Any], path: Path) -> None:
    arrays = {"feats": entry["feats"], "rois": entry["rois"],
              "meta": np.array(json.dumps({"dets": entry["dets"], "frames": entry["frames"], "shape": entry["shape"],
                                           "geoms": list(GEOMS), "thrs": list(THRS), "schema": SCHEMA,
                                           "light_variants": list(LIGHT_VARIANTS), "xfeats": list(XFEATS)}))}
    if "xfeats" in entry:
        arrays["xfeats"] = entry["xfeats"]
    for seq, b in entry["thumbs"].items():
        arrays[f"thumb__{seq}"] = np.frombuffer(b, np.uint8)
    for key, m in entry["masks"].items():
        arrays[f"mask__{key.replace(':', '_')}"] = m
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_item(path: Path) -> dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    thumbs = {int(k.split("__")[1]): z[k] for k in z.files if k.startswith("thumb__")}
    masks = {k.split("__")[1].replace("_", ":"): z[k] for k in z.files if k.startswith("mask__")}
    out = {**meta, "feats": z["feats"], "rois": z["rois"], "thumbs": thumbs, "masks": masks}
    if "xfeats" in z.files:
        out["xfeats"] = z["xfeats"]
    return out


# --------------------------------------------------------------------------- #
# Replaying the decision
# --------------------------------------------------------------------------- #

def product_config() -> dict[str, Any]:
    """The shipped decision: exhaust ROI only, threshold 0.5, product rule and persistence.

    Stack-region guards (only read when ``stack_geom`` is set): ``light`` -- which
    :data:`LIGHT_VARIANTS` mask the stack features are measured on; ``max_gap`` --
    the largest blob must start at most this many box heights above the box top
    (``None`` = no anchor); ``min_box_frac`` -- the vehicle box must be at least
    this share of the frame height for its stack region to count.
    """
    return {"geoms": ["exhaust"], "stack_geom": None, "stack_classes": None, "thr": 0.5,
            "mult": {"exhaust": [1.0, 1.0, 1.0, 1.0], "stack": [1.0, 1.0, 1.0, 1.0]},
            "light": "none", "max_gap": None, "min_box_frac": 0.0,
            "hits": P.MIN_SMOKE_TRACK_HITS, "run": P.MIN_SMOKE_TRACK_RUN, "frac": P.MIN_SMOKE_TRACK_FRACTION}


def fired_matrix(item: Mapping[str, Any], cfg: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Per detection: fired (any allowed geometry) and which geometry index fired first (-1 none)."""
    feats, rois = item["feats"], item["rois"]
    n = feats.shape[0]
    if n == 0:
        return np.zeros(0, bool), np.zeros(0, np.int64)
    ti = list(item["thrs"]).index(cfg["thr"])
    floor = P.smoke_blob_floor(item["shape"])
    base = np.array([P.MIN_SMOKE_AREA_RATIO, P.MIN_SMOKE_BLOB_RATIO, floor, P.MIN_SMOKE_DENSITY], np.float32)
    geoms = list(item["geoms"])
    classes = cfg.get("stack_classes")
    cls = np.array([d[7] for d in item["dets"]])
    fired = np.zeros(n, bool)
    which = np.full(n, -1, np.int64)
    plan = [("exhaust", "exhaust")] + ([(cfg["stack_geom"], "stack")] if cfg.get("stack_geom") else [])
    for gname, role in plan:
        gi = geoms.index(gname)
        th = base * np.array(cfg["mult"][role], np.float32)
        light, max_gap = cfg.get("light", "none"), cfg.get("max_gap")
        if role == "stack" and (light != "none" or max_gap is not None):
            xf = item["xfeats"][:, gi, ti, LIGHT_VARIANTS.index(light), :]
            ok = (rois[:, gi, 4] == 1) & np.all(xf[:, :4] >= th[None, :], axis=1)
            if max_gap is not None:
                ok &= xf[:, 4] <= float(max_gap)
        else:
            ok = (rois[:, gi, 4] == 1) & np.all(feats[:, gi, ti, :] >= th[None, :], axis=1)
        if role == "stack" and classes:
            ok &= np.isin(cls, list(classes))
        if role == "stack" and cfg.get("min_box_frac"):
            bh = np.array([d[5] for d in item["dets"]], np.float32)
            ok &= bh >= float(cfg["min_box_frac"]) * float(item["shape"][0])
        which = np.where(~fired & ok, gi, which)
        fired |= ok
    return fired, which


def score_item(item: Mapping[str, Any], cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Alarm for one item under ``cfg`` (replaying the real tracker and persistence)."""
    fired, which = fired_matrix(item, cfg)
    dets = item["dets"]
    tracker = VehicleTracker()
    track_of = np.full(len(dets), -1, np.int64)
    i = 0
    for seq, fi, nd in item["frames"]:
        frame_dets = []
        for j in range(i, i + nd):
            d = dets[j]
            frame_dets.append({"bbox": {"x": d[2], "y": d[3], "w": d[4], "h": d[5]}, "vehicle_type": d[7],
                               "smoke": {"intensity": 0.0} if fired[j] else None})
        ids = tracker.update(fi, frame_dets) if frame_dets else []
        track_of[i:i + nd] = ids
        i += nd
    single = len(item["frames"]) <= 1
    if single:
        alarm = bool(fired.any())
        alarming = sorted({int(track_of[j]) for j in np.flatnonzero(fired)})
    else:
        pers = persistent_tracks(tracker.tracks, cfg["hits"], cfg["run"], cfg["frac"])
        alarm = bool(pers)
        alarming = [t.track_id for t in pers]
    evid = [int(j) for j in np.flatnonzero(fired) if int(track_of[j]) in set(alarming)]
    return {"alarm": alarm, "alarming_tracks": alarming, "evidence_dets": evid,
            "evidence_geoms": sorted({item["geoms"][int(which[j])] for j in evid})}


def track_layout(item: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """(track id, tracker step) per detection.  Association never looks at smoke, so it is config-free."""
    dets = item["dets"]
    tracker = VehicleTracker()
    track_of = np.full(len(dets), -1, np.int64)
    step_of = np.full(len(dets), -1, np.int64)
    i, step = 0, -1
    for _seq, fi, nd in item["frames"]:
        if nd:
            step += 1
            fd = [{"bbox": {"x": d[2], "y": d[3], "w": d[4], "h": d[5]}, "vehicle_type": d[7]} for d in dets[i:i + nd]]
            track_of[i:i + nd] = tracker.update(fi, fd)
            step_of[i:i + nd] = step
        i += nd
    return track_of, step_of


def alarms_many(item: Mapping[str, Any], cfgs: Sequence[Mapping[str, Any]],
                layout: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """Alarm per config, identical to ``score_item(item, cfg)["alarm"]`` but vectorised over configs."""
    fired = np.stack([fired_matrix(item, c)[0] for c in cfgs]) if len(item["dets"]) else \
        np.zeros((len(cfgs), 0), bool)
    if len(item["frames"]) <= 1:
        return fired.any(axis=1)
    track_of, step_of = layout if layout is not None else track_layout(item)
    hits_req = np.array([c["hits"] for c in cfgs]); run_req = np.array([c["run"] for c in cfgs])
    frac_req = np.array([c["frac"] for c in cfgs], np.float64)
    alarm = np.zeros(len(cfgs), bool)
    for t in np.unique(track_of):
        idx = np.flatnonzero(track_of == t)
        f = fired[:, idx]
        hits = f.sum(axis=1)
        run = np.zeros(len(cfgs), np.int64)
        longest = np.zeros(len(cfgs), np.int64)
        for k, j in enumerate(idx):
            contiguous = k > 0 and step_of[j] == step_of[idx[k - 1]] + 1
            run = np.where(f[:, k], run + 1 if contiguous else 1, 0)
            longest = np.maximum(longest, run)
        alarm |= (hits >= hits_req) & (longest >= run_req) & (hits / float(len(idx)) >= frac_req)
    return alarm


def main(argv: Sequence[str] | None = None) -> int:
    import argparse  # noqa: PLC0415

    from . import finetune_data as FD  # noqa: PLC0415
    from . import protocol as PR  # noqa: PLC0415

    ap = argparse.ArgumentParser(prog="python -m mlcore.training.roi_cache", description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--weights", default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--protocol", default=str(PR.DEFAULT_PROTOCOL_PATH))
    ap.add_argument("--data-root", default=str(FD.DEFAULT_DATA_ROOT))
    ap.add_argument("--only", default="")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    cfg = MLConfig(device=args.device, **({"segmenter_weights": args.weights} if args.weights else {})).validate()
    det, seg = VehicleDetector(cfg), SmokeSegmenter(cfg)
    if seg.resolved_mode() != "unet":
        raise SystemExit("segmenter did not load")
    items = PR.load_protocol(Path(args.protocol))["items"]
    if args.only:
        items = [i for i in items if i["id"] in set(args.only.split(","))]
    out = Path(args.out_dir)
    t0 = time.time()
    for n, it in enumerate(items, 1):
        p = out / f"{it['id'].replace(':', '_')}.npz"
        if p.is_file():
            continue
        t = time.time()
        save_item(build_item(Path(args.data_root) / it["path"], cfg, det, seg), p)
        logger.info("[%d/%d] %-48s %.1fs (total %.0fs)", n, len(items), it["id"], time.time() - t, time.time() - t0)
    (out / "meta.json").write_text(json.dumps({"schema": SCHEMA, "geoms": list(GEOMS), "thrs": list(THRS),
                                               "stack_geoms": STACK_GEOMS, "device": args.device,
                                               "light_variants": list(LIGHT_VARIANTS), "sat_level": SAT_LEVEL,
                                               "light_max_frac": LIGHT_MAX_FRAC, "light_disc_k": LIGHT_DISC_K,
                                               "weights": str(cfg.segmenter_weights)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

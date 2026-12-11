"""Calibration / validation sheets + key (round 4g; v2 of cal_sheets.py).  Reads a composite_render output; writes
  r4gates/r4g/<name>/{c4,c5,c6}/  id-only sheets (c4: raw | outlined + legend; c5: frame context; c6: negatives)
  r4gates/_key/<name>_features.jsonl, r4gates/_key/<name>_map.json  (features + id -> generator; never shown)
    python cal_sheets_v2.py <code> <render_dir> <name> <id_seed> <pos_prefix> <neg_prefix> <n_pos> <n_neg> [workers]
v2 (r4g phase 3): captions sit in a bar above each panel (never over the frame's bottom rows: c_080's crop box
and label were hidden under the old in-image caption); every c5 panel is letterboxed into one fixed cell (fixed
row pitch on every sheet); c5 frames are drawn in the tile's own orientation (mirrored when the tile is).
r4g phase 3g: c5 shows the label as a translucent green fill (no outline), and a source box under INSET_SHARE of the
frame gets a zoomed inset (at least INSET_MIN_ZOOM x the frame's scale) of the area around its blue and yellow boxes
in a panel to the right of the frame (ruling 18); the panel is empty otherwise.  Env CAL_SHEETS_OUT / CAL_SHEETS_KEY
redirect the sheets / key (a scratch pre-check).
r4g phase 3h: the c5 fill is lighter (FILL 0.22: the grader found the 0.45 fill hid faint smoke) with a thin
(~1 px on the sheet) green outline on top; a row re-rendered by the render's frame cap (ruling 21) is regenerated
with its recorded exclude_frames.
r4g phase 3n (ruling 67): a dual-arm render (composite_render --arms S,R) gets one c4 folder per label arm, c4S/ and
c4R/ (c4S_labels_NN.jpg, c4R_labels_NN.jpg: the same tiles under the same ids, each with its arm's label); c5 draws
the R arm's label (R is all the physically present smoke; S is a subset of it or ignore-only); every arm's mask on
disk is checked against the regenerated tile.  R4G_GATES must be set (the gates folder)."""
import json, sys, os
from multiprocessing import get_context
from pathlib import Path
import numpy as np
if not os.environ.get("R4G_GATES"):
    raise SystemExit("set R4G_GATES to the r4gates folder")
GATES = Path(os.environ["R4G_GATES"])
sys.path.insert(0, str(GATES))
code, rdir, name = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
id_seed, ppre, npre = int(sys.argv[4]), sys.argv[5], sys.argv[6]
n_pos, n_neg = int(sys.argv[7]), int(sys.argv[8])
workers = int(sys.argv[9]) if len(sys.argv) > 9 else 6
os.environ["R4G_R4_CODE"] = code
import gate_common as G
import sheets as S
sys.path.insert(0, str(GATES / "r4e"))
from sheets_r4e import legend
sys.path.insert(0, code)
import cv2
cv2.setNumThreads(1)
from mlcore.training import composite_dataset as CD
from mlcore.training import composite_render as R

OUT = Path(os.environ["CAL_SHEETS_OUT"]) if os.environ.get("CAL_SHEETS_OUT") else GATES / "r4g" / name
KEY = Path(os.environ["CAL_SHEETS_KEY"]) if os.environ.get("CAL_SHEETS_KEY") else GATES / "_key"
man = json.loads((rdir / R.MANIFEST).read_text())
spec = man["spec"]
# P3m (ruling 58): a 4.5.0 render records its label variant (no acceptance rule); an older one its rule
_GKW = {"label_variant": spec["label_variant"]} if "label_variant" in spec else {"accept_rule": spec.get("rule")}
ARMS = list(spec.get("arms") or [])  # P3n (ruling 67): a dual-arm render
C5_ARM = "R"
if ARMS:
    _GKW["dual_labels"] = True
GEN = CD.CompositeGenerator(spec["cache"], spec["split"], seed=spec["seed"], **_GKW)
rows = R.read_rows(rdir)
pos = sorted(i for i, r in rows.items() if not r.get("skipped") and r["kind"] == "positive")[:n_pos]
neg = sorted(i for i, r in rows.items() if not r.get("skipped") and r["kind"] != "positive")[:n_neg]
assert len(pos) == n_pos and len(neg) == n_neg, (len(pos), len(neg))
perm = np.random.default_rng(id_seed).permutation
pid = {i: f"{ppre}_{k:03d}" for k, i in enumerate(np.array(pos)[perm(len(pos))].tolist())}
nid = {i: f"{npre}_{k:03d}" for k, i in enumerate(np.array(neg)[perm(len(neg))].tolist())}
CW, CH, BAR = 320, 240, 18  # c5 cell: frame letterboxed into CW x CH, caption bar above
IW = 240  # c5 inset panel: IW x CH, right of the frame
INSET_SHARE, INSET_MIN_ZOOM, INSET_MAX_ZOOM, INSET_PAD = 0.03, 3.0, 8.0, 0.15
FILL = 0.22  # c5 label: green at this opacity over the frame (r4g 3h: was 0.45), a thin outline on top


def bar(img, text):
    top = np.zeros((BAR, img.shape[1], 3), np.uint8)
    cv2.putText(top, text, (3, BAR - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([top, img])


def letterbox(img):
    s = min(CW / img.shape[1], CH / img.shape[0])
    t = cv2.resize(img, (max(1, int(round(img.shape[1] * s))), max(1, int(round(img.shape[0] * s)))),
                   interpolation=cv2.INTER_AREA)
    out = np.full((CH, CW, 3), 30, np.uint8)
    oy, ox = (CH - t.shape[0]) // 2, (CW - t.shape[1]) // 2
    out[oy:oy + t.shape[0], ox:ox + t.shape[1]] = t
    return out


def fill(img, lab, th=1):
    """The label as a light translucent green fill (FILL) with a thin green outline (*th* px) on top."""
    out = img.copy()
    out[lab] = np.clip((1.0 - FILL) * out[lab].astype(np.float32) + FILL * np.array([0, 255, 0], np.float32),
                       0, 255).astype(np.uint8)
    cs, _ = cv2.findContours(lab.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cs, -1, (0, 255, 0), int(th), cv2.LINE_8)
    return out


def inset(fr, lab, box, crop, s):
    """Ruling 18: the area around the blue (source) and yellow (crop) boxes, zoomed at least INSET_MIN_ZOOM x the
    frame's letterbox scale *s* (at most INSET_MAX_ZOOM x), in an IW x CH panel, overlays drawn at panel scale."""
    fh, fw = fr.shape[:2]
    bx, by, bw, bh = box
    x0, y0, x1, y1 = crop
    ux0, uy0, ux1, uy1 = min(bx, x0), min(by, y0), max(bx + bw, x1), max(by + bh, y1)
    pw, ph = (ux1 - ux0) * (1 + 2 * INSET_PAD), (uy1 - uy0) * (1 + 2 * INSET_PAD)
    z_fit = min(IW / max(pw, 1.0), CH / max(ph, 1.0)) / s  # the zoom at which the padded union fills the panel
    z = float(np.clip(z_fit, INSET_MIN_ZOOM, INSET_MAX_ZOOM))
    k = z * s  # panel px per frame px
    ww, wh = IW / k, CH / k  # the window, frame px
    cx, cy = 0.5 * (ux0 + ux1), 0.5 * (uy0 + uy1)
    wx0 = float(np.clip(cx - 0.5 * ww, 0, max(0.0, fw - ww)))
    wy0 = float(np.clip(cy - 0.5 * wh, 0, max(0.0, fh - wh)))
    m = np.array([[k, 0, -k * wx0], [0, k, -k * wy0]], np.float32)
    pan = cv2.warpAffine(fr, m, (IW, CH), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(30, 30, 30))
    lab_p = cv2.warpAffine(lab.astype(np.uint8), m, (IW, CH), flags=cv2.INTER_NEAREST) > 0
    pan = fill(pan, lab_p)
    def pt(x, y):
        return int(round(k * (x - wx0))), int(round(k * (y - wy0)))
    cv2.rectangle(pan, pt(bx, by), pt(bx + bw, by + bh), (255, 200, 0), 2)
    cv2.rectangle(pan, pt(x0, y0), pt(x1 - 1, y1 - 1), (0, 255, 255), 2)
    cv2.putText(pan, f"inset {z:.1f}x", (4, CH - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)
    return pan, z


def ctx(i):
    m = rows[i]
    kw = {"exclude_frames": m["exclude_frames"]} if m.get("exclude_frames") else {}
    img, mask, meta = GEN.sample(i, 0, debug=True, fallback=spec["fallback"], **kw)
    disk = cv2.imread(str(rdir / m["mask"]), cv2.IMREAD_GRAYSCALE)
    same = bool(np.array_equal(disk, mask))
    if ARMS:  # every arm's mask on disk is the regenerated tile's; c5 shows the R arm's label
        same = same and all(np.array_equal(cv2.imread(str(rdir / m["masks"][a]), cv2.IMREAD_GRAYSCALE),
                                           meta["arm_masks"][a]) for a in ARMS)
        mask = meta["arm_masks"][C5_ARM]
    f = bool(meta.get("flipped"))
    un = (lambda a: np.ascontiguousarray(a[:, ::-1])) if f else (lambda a: a)
    fr = meta["debug_frame"]["cam_final"]
    lab = G.tile_label_to_frame(un(mask == 255), meta["crop"], fr.shape)
    s = CW / fr.shape[1] if fr.shape[1] / fr.shape[0] >= CW / CH else CH / fr.shape[0]
    th = max(2, int(round(2 / max(s, 1e-3))))  # ~2 px lines after the letterbox resize
    t = fill(fr, lab, max(1, int(round(1.0 / max(s, 1e-3)))))
    bx, by, bw, bh = (int(round(v)) for v in meta["box"])
    cv2.rectangle(t, (bx, by), (bx + bw, by + bh), (255, 200, 0), th)
    x0, y0, x1, y1 = (int(v) for v in meta["crop"])
    cv2.rectangle(t, (x0, y0), (x1 - 1, y1 - 1), (0, 255, 255), th)
    share = bw * bh / float(fr.shape[0] * fr.shape[1])
    zoom = None
    if share < INSET_SHARE:
        pan, zoom = inset(fr, lab, (bx, by, bw, bh), (x0, y0, x1, y1), s)
    else:
        pan = np.full((CH, IW, 3), 30, np.uint8)
    if f:  # the tile's own orientation
        t = np.ascontiguousarray(t[:, ::-1])
        pan = np.ascontiguousarray(pan[:, ::-1]) if zoom is not None else pan
        if zoom is not None:  # the caption un-mirrored
            pan[CH - 18:] = 30
            cv2.putText(pan, f"inset {zoom:.1f}x", (4, CH - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                        cv2.LINE_AA)
    cell = np.hstack([letterbox(t), np.full((CH, 3, 3), 60, np.uint8), pan])
    return i, cell, same, f, zoom


if __name__ == "__main__":
    with get_context("fork").Pool(workers) as p:
        ctxs = {i: (t, same, f, z) for i, t, same, f, z in p.imap(ctx, pos, chunksize=2)}
    print("reproduced masks", sum(v[1] for v in ctxs.values()), "/", len(ctxs), "mirrored", sum(v[2] for v in ctxs.values()),
          "insets", sum(v[3] is not None for v in ctxs.values()))
    order = sorted(pos, key=lambda i: pid[i])
    for arm in (ARMS or [None]):
        c4 = []
        for i in order:
            tile = cv2.imread(str(rdir / rows[i]["tile"]))
            mpath = rows[i]["masks"][arm] if arm else rows[i]["mask"]
            mask = cv2.imread(str(rdir / mpath), cv2.IMREAD_GRAYSCALE)
            pair = np.hstack([tile, np.full((tile.shape[0], 3, 3), 30, np.uint8), S.outline(tile, mask)])
            c4.append(bar(pair, pid[i]))
        tag = f"c4{arm}" if arm else "c4"
        folder = OUT / tag
        folder.mkdir(parents=True, exist_ok=True)
        for f in folder.glob(f"{tag}_labels_*.jpg"):
            f.unlink()
        for k in range(0, len(c4), S.PER_SHEET):
            sheet = S.grid(c4[k:k + S.PER_SHEET], 5)
            sheet = np.vstack([legend(sheet.shape[1]), sheet])
            cv2.imwrite(str(folder / f"{tag}_labels_{k // S.PER_SHEET + 1:02d}.jpg"), sheet,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
    S.write_sheets(OUT / "c5", [bar(ctxs[i][0], pid[i]) for i in order], 5, "c5_context")
    S.write_sheets(OUT / "c6", [bar(cv2.imread(str(rdir / rows[i]["tile"])), nid[i])
                                for i in sorted(neg, key=lambda i: nid[i])], 5, "c6_negatives")
    lo_p, hi_p, lo_n, hi_n = pid[order[0]], pid[order[-1]], *(nid[i] for i in (min(neg, key=lambda i: nid[i]), max(neg, key=lambda i: nid[i])))
    c4_text = ("c4/: each panel is the tile | the same tile with its label outlined (legend on every sheet: green = "
               "labelled smoke, yellow = ignore band, rest = background).\n")
    if ARMS:
        c4_text = (f"{', '.join(f'c4{a}/' for a in ARMS)}: the same {len(pos)} positives under the same ids, in "
                   "the same order, once per label arm ("
                   + ", ".join(ARMS) + "): each panel is the tile | the same tile with that arm's label outlined "
                   "(legend on every sheet: green = labelled smoke, yellow = ignore band, rest = background).  "
                   "The tiles are identical in every folder; only the outlines differ.  Grade each folder on "
                   "its own.\n")
    (OUT / "README.txt").write_text(
        f"{name}: {len(pos)} composite positives {lo_p}-{hi_p} and {len(neg)} negatives {lo_n}-{hi_n}, ids only.\n"
        + c4_text +
        "c5/: the same positives in their frame (a light translucent green fill with a thin green outline: the "
        "tile's smoke label" + (f" (the {C5_ARM} arm's)" if ARMS else "") + ", drawn over the frame so the plume "
        "shows through it; blue box: the source vehicle; "
        "yellow box: the tile's crop).  When the "
        f"source box covers under {INSET_SHARE:.0%} of the frame, the panel to the right of the frame is a zoomed "
        f"inset (at least {INSET_MIN_ZOOM:.0f}x the frame's scale, its zoom written in it) of the area around the "
        "blue and yellow boxes, with the same fill and boxes; otherwise that panel is empty.  Every panel has the "
        f"same size (fixed row pitch: the frame is scaled to fit {CW}x{CH} px, the inset is {IW}x{CH} px, the id in "
        "a bar above them).  Each frame is drawn in its tile's orientation: when the tile is mirrored, so are its "
        "frame and inset.  A crop that is not square is squashed to the square tile, as the product does with its "
        "regions, so plume shapes in c4 can look stretched against c5.\nc6/: negatives.\n")
    KEY.mkdir(exist_ok=True)
    with open(KEY / f"{name}_features.jsonl", "w") as fh:
        for i in order:
            fh.write(json.dumps({"id": pid[i], "index": i, "features": rows[i]["features"]}) + "\n")
    mp = {"what": f"{name} (round 4g): id -> generator.  Builder key; never shown to the grader.",
          "render": str(rdir), "spec": {k: spec.get(k) for k in ("cache", "split", "seed", "label_variant", "rule", "rule_sha256",
                                                                  "fallback", "generator_version", "arms") if k in spec},
          "c5_label_arm": C5_ARM if ARMS else spec.get("label_variant"),
          "positives": {pid[i]: {"index": i, "flipped": bool(ctxs[i][2]), "c5_inset_zoom": ctxs[i][3],
                                 **{k: rows[i]["meta"].get(k) for k in (
              "background", "background_group", "background_dataset", "element", "element_dataset", "element_kind",
              "colour_kind", "tile_mode", "crop_kind", "crop", "box", "crop_upscale", "box_share", "zoom", "source_view",
              "vehicle_type", "candidates", "reserve_draws", "rejects", "on_cast_shadow", "distractor", "label_variant",
              "label_mode", "s_core_area", "label_modes", "arm_coverage")},
                                 "s_core": {k: rows[i]["features"].get(k) for k in (
                                     "s_core_share", "s_parts", "s_min_area_px", "de00_core_p50", "de00_core_p90",
                                     "s_core_over_foot")}} for i in order},
          "negatives": {nid[i]: {"index": i, "kind": rows[i]["kind"], "background": rows[i]["meta"].get("background")}
                        for i in sorted(neg, key=lambda i: nid[i])}}
    (KEY / f"{name}_map.json").write_text(json.dumps(mp, indent=1))
    print("sheets", OUT)

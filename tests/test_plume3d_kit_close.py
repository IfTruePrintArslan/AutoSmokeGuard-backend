"""
p20 b' (T3): the 3D-plume kit's close range, light-polarity plumes and polarity pairs.

* stock close-up vehicles: the acceptance table (box share, bottom margin, edges allowed, luma), the vehicles.json rows
  built from QA'd stock frames (detector boxes, the graders' view);
* the distance class ``close`` and the renders it takes (``*_close`` of the vehicle's view and class), the physical
  CLOSE_RANGES, the placement of a render on a box cut by the frame's edges;
* render variants expanded into their own records (albedo, tint, polarity);
* two fakes per vehicle of opposite polarities, the sim cap per (sim, variant), the f200 / f300 batches' ids;
* faint light plumes (OPACITY_TARGET_LIGHT, ``--min-dl-light``), the close specs, the close rubric, the close decoys;
* regression: the mid path writes the same fakes as before, byte for byte (``fixtures/plume3d/kit_mid_regression.json``
  was recorded with the kit before these changes).
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest

from mlcore.training import plume3d as P3
from mlcore.training import plume3d_kit as K

FIXTURES = Path(__file__).parent / "fixtures" / "plume3d"


# --------------------------------------------------------------------------- #
# synthetic scenes (no rule stubbed)
# --------------------------------------------------------------------------- #

def _plume_alpha(hw, cx, cy, sx, sy, peak, seed):
    yy, xx = np.mgrid[0:hw[0], 0:hw[1]].astype(np.float32)
    g = np.exp(-((xx - cx) ** 2 / (2 * sx * sx) + (yy - cy) ** 2 / (2 * sy * sy)))
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.random(hw).astype(np.float32), (0, 0), 4.0)
    tex = (tex - tex.mean()) / max(float(tex.std()), 1e-6)
    return np.clip(peak * g * (0.75 + 0.35 * tex), 0.0, 0.93).astype(np.float32)


def _write_render(path, alpha, colour):
    bgra = np.zeros(alpha.shape + (4,), np.float32)
    bgra[..., 2], bgra[..., 1], bgra[..., 0] = colour     # R sky, G road, B sun (straight)
    bgra[..., 3] = alpha
    cv2.imwrite(str(path), np.round(np.clip(bgra, 0, 1) * 65535).astype(np.uint16))


def _frame(seed, box, hw=(480, 640), road=(95, 70)):
    rng = np.random.default_rng(seed)
    yy = np.linspace(0, 1, hw[0], dtype=np.float32)[:, None]
    base = road[0] + road[1] * yy + np.zeros((1, hw[1]), np.float32)
    tex = cv2.GaussianBlur(rng.standard_normal(hw).astype(np.float32), (0, 0), 1.2) * 6
    img = np.repeat((base + tex)[..., None], 3, axis=2)
    x, y, w, h = box
    img[y:y + h, x:x + w] = 45 + 10 * rng.random((h, w, 1))
    img[y + int(0.6 * h):y + int(0.7 * h), x + 10:x + w - 10] = 160     # a lit stripe (edges for the blur probe)
    return np.clip(img, 0, 255).astype(np.uint8)


def _mid_scene(root: Path):
    """An ``--out`` with 2 sims (dark and light, car, r_near at two frames), 5 vehicles (one vetted out, one qL with no
    qL render) on their own frames and groups, masks, and a wide real-stats file."""
    out = root / "r6"
    (out / "frames").mkdir(parents=True)
    (out / "masks").mkdir()
    rw_box = [280.0, 200.0, 160.0, 130.0]               # the render's vehicle box (render px, 720 x 640)
    for sid, kind, pol, tint, col in (("s000", "diesel_black", "dark", [1.0, 1.0, 1.0], (0.1, 0.05, 0.05)),
                                      ("s001", "twostroke_bluewhite", "light", [1.08, 1.0, 0.95], (1.0, 0.5, 0.8))):
        d = out / "sims" / sid
        d.mkdir(parents=True)
        spec = {"sim_id": sid, "vehicle_class": "car", "vehicle": {"width": 1.8}, "wind": 2.5, "puff": None,
                "soot": {"kind": kind, "albedo": 0.3, "tint": tint, "polarity": pol},
                "pipes": [{"x": 0.4, "y": -0.06, "z": 0.26}]}
        recs = []
        for k, fr in enumerate((27, 36)):
            seed = 100 * int(sid[1:]) + k
            full = _plume_alpha((640, 720), 335 + 10 * k, 380, 110, 60, 0.75, seed)
            near = full.copy()
            near[:330] *= 0.5                           # above the box bottom: half of it behind the rear plane
            base = f"{sid}_r_near_f{fr:03d}"
            _write_render(d / f"{base}.png", full, col)
            _write_render(d / f"{base}_near.png", near, col)
            recs.append({"file": f"{base}.png", "near_file": f"{base}_near.png", "density_factor": 1.0,
                         "variants": {}, "sim_id": sid, "frame": fr, "t_s": round((fr - 1) / 25.0, 3),
                         "view_name": "r_near", "vehicle_box": rw_box,
                         "rear_face": [[280.0, 330.0], [440.0, 330.0], [440.0, 200.0], [280.0, 200.0]],
                         "bumper_line": [[280.0, 300.0], [440.0, 300.0]],
                         "pipes": [{"px": [335.0, 318.0], "depth": 6.0, "travel_dir": [0.0, -1.0],
                                    "trail_dir": [0.0, 1.0], "side": "near"}],
                         "view": "r", "height_profile": {"trail": {"centroid_z": 0.5, "p90_z": 0.8}}})
        (d / f"{sid}_renders.json").write_text(json.dumps({"spec": spec, "renders": recs}))
    vehicles, masks = [], {}
    boxes = [(240, 170, 160, 130), (250, 160, 160, 130), (230, 175, 160, 130), (245, 165, 160, 130),
             (235, 172, 160, 130)]
    for i, box in enumerate(boxes):
        fp = out / "frames" / f"bg{i}.jpg"
        cv2.imwrite(str(fp), _frame(i, box), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        m = np.zeros((480, 640), np.uint8)
        x, y, w, h = box
        m[y:y + h, x:x + w] = 255
        mp = out / "masks" / f"m{i:03d}.png"
        cv2.imwrite(str(mp), m)
        vid = f"k{i}#0"
        masks[vid] = str(mp)
        vehicles.append({"vid": vid, "key": f"k{i}", "detection": 0, "path": str(fp), "group": f"g{i}",
                         "shape": [480, 640], "box": [float(v) for v in box], "view": "qL" if i == 3 else "r",
                         "vehicle_type": "car", "ego_line": None})
    (out / "vehicles.json").write_text(json.dumps({"vehicles": vehicles, "masks": masks,
                                                   "vetted_out": {"k4#0": "ego bonnet"}}))
    stats = {"stats": {k: {"item_weighted": {"p10": -5.0, "p90": 50.0}}
                       for k in ("width_over_box", "area_over_box", "bottom_rel", "inside_box_share")}}
    (root / "real_stats.json").write_text(json.dumps(stats))
    return out, root / "real_stats.json"


#: The close scene: a 640 x 480 stock close-up, the vehicle's box 380 x 300 (37 % of the frame) with room below it; a
#: 960 x 720 render whose vehicle box maps onto it at about 1:1.
CLOSE_BOX = (130, 70, 380, 300)
CLOSE_RENDER_BOX = [290.0, 160.0, 380.0, 300.0]


def _close_scene(root: Path, n_vehicles=3, light_sim=True):
    """An ``--out`` with a diesel close sim (each render with its lightgrey variant) and, unless *light_sim* is off,
    a two-stroke close sim; *n_vehicles* close vehicles (stock rows), their masks."""
    out = root / "r6x"
    (out / "frames").mkdir(parents=True)
    (out / "masks").mkdir()
    rx, ry, rw, rh = CLOSE_RENDER_BOX
    sims = [("s100", "diesel_black", "dark", [1.0, 1.0, 1.0], (0.04, 0.02, 0.02))]
    if light_sim:
        sims.append(("s101", "twostroke_bluewhite", "light", [1.08, 1.0, 0.95], (1.0, 0.55, 0.85)))
    for sid, kind, pol, tint, col in sims:
        d = out / "sims" / sid
        d.mkdir(parents=True)
        spec = {"sim_id": sid, "range": "close", "vehicle_class": "car", "vehicle": {"width": 1.8}, "wind": 0.2,
                "puff": None, "soot": {"kind": kind, "albedo": 0.3, "tint": tint, "polarity": pol},
                "pipes": [{"x": 0.4, "y": -0.06, "z": 0.26}],
                "render": {"w": 960, "h": 720, "variants": [dict(P3.CLOSE_LIGHT_VARIANT)] if pol == "dark" else []}}
        recs = []
        for k, fr in enumerate((52, 68)):
            full = _plume_alpha((720, 960), 400 + 15 * k, 545, 150, 70, 0.8, 1000 * int(sid[1:]) + k)
            near = full.copy()
            near[:int(ry + rh)] *= 0.5
            base = f"{sid}_r_close_f{fr:03d}"
            _write_render(d / f"{base}.png", full, col)
            _write_render(d / f"{base}_near.png", near, col)
            variants = {}
            if pol == "dark":
                _write_render(d / f"{base}_lightgrey.png", full, (1.0, 0.55, 0.85))
                _write_render(d / f"{base}_lightgrey_near.png", near, (1.0, 0.55, 0.85))
                variants["lightgrey"] = {"file": f"{base}_lightgrey.png", "near_file": f"{base}_lightgrey_near.png",
                                         "albedo": 0.72, "tint": [1.03, 1.0, 0.97], "polarity": "light"}
            recs.append({"file": f"{base}.png", "near_file": f"{base}_near.png", "density_factor": 1.0,
                         "variants": variants, "sim_id": sid, "frame": fr, "t_s": round((fr - 1) / 25.0, 3),
                         "view_name": "r_close", "vehicle_box": list(CLOSE_RENDER_BOX),
                         "rear_face": [[rx, ry + rh], [rx + rw, ry + rh], [rx + rw, ry], [rx, ry]],
                         "bumper_line": [[rx, ry + 0.8 * rh], [rx + rw, ry + 0.8 * rh]],
                         "pipes": [{"px": [rx + 0.3 * rw, ry + 0.88 * rh], "depth": 2.4, "travel_dir": [0.0, -1.0],
                                    "trail_dir": [0.0, 1.0], "side": "near"}],
                         "view": "r", "camera": {"dof": {"fstop": 4.0, "focus_z": 0.75}}})
        (d / f"{sid}_renders.json").write_text(json.dumps({"spec": spec, "renders": recs}))
    vehicles, masks = [], {}
    for i in range(n_vehicles):
        x, y, w, h = CLOSE_BOX
        box = (x + 6 * i, y + 3 * i, w, h)
        fp = out / "frames" / f"bg{i}.jpg"
        cv2.imwrite(str(fp), _frame(50 + i, box, road=(80, 35)), [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        m = np.zeros((480, 640), np.uint8)
        m[box[1]:box[1] + h, box[0]:box[0] + w] = 255
        mp = out / "masks" / f"m{i:03d}.png"
        cv2.imwrite(str(mp), m)
        vid = f"pexels:{i}#0"
        masks[vid] = str(mp)
        vehicles.append({"vid": vid, "key": f"pexels:{i}", "detection": 0, "path": str(fp), "group": f"clip{i}",
                         "dataset": "stock", "shape": [480, 640], "box": [float(v) for v in box], "view": "r",
                         "vehicle_type": "car", "ego_line": None, "range": "close"})
    (out / "vehicles.json").write_text(json.dumps({"vehicles": vehicles, "masks": masks}))
    return out


def _tree(d):
    return sorted(str(p.relative_to(d)) for p in d.rglob("*")) if d.exists() else []


# --------------------------------------------------------------------------- #
# regression: the mid path
# --------------------------------------------------------------------------- #

def test_mid_path_gives_unchanged_fakes(tmp_path):
    """The r6c path (defaults: one fake per vehicle, no pairing, mid range) writes the fakes the kit wrote before the
    b' changes: the same manifest and the same bytes in every frame, tile and alpha file."""
    root = tmp_path.resolve()
    out, rs = _mid_scene(root)
    K.cmd_fakes(out, 6, 2026123, rs)
    want = json.loads((FIXTURES / "kit_mid_regression.json").read_text())
    got = (out / "fakes" / "fakes.json").read_text().replace(str(root), "<ROOT>")
    assert got == want["manifest"]
    files = {str(p.relative_to(out / "fakes")): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted((out / "fakes").rglob("*")) if p.is_file() and p.name != "fakes.json"}
    assert files == want["files"]


# --------------------------------------------------------------------------- #
# stock close-up vehicles
# --------------------------------------------------------------------------- #

FH, FW = 480, 640


@pytest.mark.parametrize("box,luma,why", [
    ((100, 60, 400, 300), 90.0, None),                      # 39 % of the frame, room below
    ((0, 0, 640, 300), 90.0, None),                         # left, right and top edges touch: allowed
    ((0, 100, 300, 360), 90.0, None),                       # the left edge touches
    ((100, 100, 320, 288), 90.0, None),                     # exactly 30 %
    ((100, 100, 320, 287), 90.0, "small_box"),              # just under 30 %
    ((100, 60, 400, 415.2), 90.0, None),                    # the bottom edge exactly 1 % (4.8 px) above the bottom
    ((100, 61, 400, 415.2), 90.0, "bottom_margin"),         # under 1 %: the exhaust area is out of view
    ((100, 80, 400, 400), 90.0, "bottom_margin"),           # on the frame's bottom
    ((100, 60, 400, 300), 40.0, None),                      # dusk / garage / indoor: luma 40 is enough
    ((100, 60, 400, 300), 39.9, "dark_frame"),
    ((-5, 60, 650, 300), 90.0, "box_wider_than_frame"),
])
def test_stock_vehicle_acceptance_table(box, luma, why):
    got = K.stock_reject(box, (FH, FW), luma)
    assert (got.split("(")[0] if got else None) == why
    assert K.CLOSE_MIN_BOX_SHARE == 0.30 and K.CLOSE_MIN_LUMA == 40 and K.CLOSE_BOTTOM_MARGIN == 0.01
    assert K.CLOSE_MAX_BOX_W_SHARE == 1.0 and K.CLOSE_ROOM_BELOW == 0.0


def _det(box, vtype="car", conf=0.9):
    return {"bbox": dict(zip("xywh", (float(v) for v in box))), "vehicle_type": vtype, "confidence": conf}


def test_vehicles_stock_builds_rows_from_qa_frames(tmp_path):
    """Rows from the QA-kept frames: the largest road-vehicle detection as the host, the graders' view, every
    detection kept for the twin proposals, ego line none; the rest rejected with their reason."""
    bg = tmp_path / "bg"
    bg.mkdir()
    frames, dets = [], {}
    specs = [("a", (100, 60, 400, 300), 120, "r", True, None),
             ("b", (100, 60, 400, 300), 30, "qL", True, "dark_frame"),
             ("c", (100, 100, 200, 150), 120, "r", True, "small_box"),
             ("d", (100, 60, 400, 300), 120, "qR", False, "not_kept"),
             ("e", (100, 60, 400, 300), 120, "side", True, "view"),
             ("f", None, 120, "r", True, "no_vehicle"),
             ("g", (0, 0, 640, 300), 120, "qR", True, None)]
    for i, (key, box, luma, view, kept, _why) in enumerate(specs):
        img = np.full((FH, FW, 3), luma, np.uint8)
        img[0, 0] = i                                       # a marker for the stub detector
        cv2.imwrite(str(bg / f"{key}.png"), img)
        frames.append({"key": f"pexels:{key}", "path": f"{key}.png", "clip": f"clip_{key}",
                       "uploader": "pexels:someone", "sha256": "0" * 64, "view": view, "kept": kept})
        dets[i] = ([_det(box), _det((10, 10, 40, 30)), _det((5, 5, 600, 450), "person")] if box else [])
    (bg / "backgrounds.json").write_text(json.dumps({"frames": frames}))
    seen = []

    def detect(img):
        seen.append(int(img[0, 0, 0]))
        return dets[int(img[0, 0, 0])]

    out = tmp_path / "r6x"
    rows = K.cmd_vehicles_stock(out, bg / "backgrounds.json", None, detect_fn=detect)
    assert [r["key"] for r in rows] == ["pexels:a", "pexels:g"]
    a = rows[0]
    assert a["box"] == [100.0, 60.0, 400.0, 300.0] and a["view"] == "r" and a["vehicle_type"] == "car"
    assert a["ego_line"] is None and a["range"] == "close" and a["group"] == "clip_a"
    assert a["path"] == str(bg / "a.png") and a["shape"] == [FH, FW] and a["vid"] == "pexels:a#0"
    assert seen == [0, 1, 2, 5, 6]                         # frames the QA dropped are never looked at
    assert len(a["detections"]) == 2                          # every vehicle detection (the person is not one)
    assert rows[1]["view"] == "qR"
    doc = json.loads((out / "vehicles.json").read_text())
    assert doc["vehicles"] == rows and "masks" not in doc     # no SAM checkpoint: the masks step is left
    why = {r["key"]: r["reject"].split("(")[0].split(":")[0] for r in doc["rejects"]}
    assert why == {f"pexels:{k}": w for k, _b, _l, _v, _kept, w in specs if w}


# --------------------------------------------------------------------------- #
# distance class, renders for a vehicle, ranges, placement on a cut box
# --------------------------------------------------------------------------- #

def test_distance_class_boundaries():
    # 30 % of a 640 x 480 frame is 92160 px
    assert K.distance_class(320, 640, 1.8, 288, 480) == "close"           # exactly 30 %
    assert K.distance_class(320, 640, 1.8, 287, 480) == "near"            # just under: the distance decides
    assert K.distance_class(640, 640, 1.8, 480, 480) == "close"
    assert K.distance_class(60, 640, 1.8, 287, 480) == "far"              # a narrow, tall box is far, not close
    assert K.distance_class(320, 640, 1.8) == "near"                      # no heights: the old two classes
    assert K.distance_class(300, 1280, 1.8) == "near" and K.distance_class(80, 1280, 1.8) == "far"


def test_close_vehicles_take_close_renders_of_their_view_and_class_only():
    spec = {"vehicle_class": "car", "vehicle": {"width": 1.8}}
    v = {"vehicle_type": "suv", "view": "qL", "box": [0, 0, 400, 300], "shape": [480, 640]}   # 39 %: close
    rec = {"spec": spec, "view": "qL", "view_name": "qL_close"}
    assert K._render_ok_for(rec, v)
    assert not K._render_ok_for({**rec, "view_name": "qL_near"}, v)
    assert not K._render_ok_for({**rec, "view": "r", "view_name": "r_close"}, v)
    assert not K._render_ok_for(rec, {**v, "vehicle_type": "truck"})
    mid = {**v, "box": [0, 0, 160, 120]}                                    # 6 %: a mid vehicle never takes them
    assert not K._render_ok_for(rec, mid) and K._render_ok_for({**rec, "view_name": "qL_near"}, mid)


def test_close_ranges_are_physical_and_need_no_real_stats(tmp_path):
    assert K.CLOSE_RANGES == {"width_over_box": (0.05, 1.5), "area_over_box": (0.01, 1.2)}   # bottom_rel free
    assert K.kit_ranges(None, "close") == K.CLOSE_RANGES
    stats = {"stats": {k: {"item_weighted": {"p10": 0.1, "p90": 0.9}} for k in P3.STAT_KEYS}}
    (tmp_path / "rs.json").write_text(json.dumps(stats))
    assert K.kit_ranges(tmp_path / "rs.json") == K.kit_ranges(tmp_path / "rs.json", "mid")
    assert set(K.kit_ranges(tmp_path / "rs.json")) == set(K.KIT_STAT_KEYS)


def test_fit_close_scales_from_the_edges_the_frame_did_not_cut():
    shape = (480, 640)
    rb = [100.0, 100.0, 200.0, 150.0]                       # render box aspect 4:3
    whole = (120.0, 80.0, 400.0, 300.0)
    assert K.fit_close(rb, whole, shape) == (P3.fit_render(rb, whole), None)
    # the top cut: the scale from the width, the bottom kept; the box is the lower part of the vehicle
    fit, why = K.fit_close(rb, (120.0, 0.0, 400.0, 250.0), shape)
    assert why is None and fit[0] == fit[1] == pytest.approx(2.0)
    assert P3.map_point((100.0, 250.0), fit) == pytest.approx((120.0, 250.0))   # bottom-left onto bottom-left
    # the left side cut: the scale from the height, the right edge kept
    fit, why = K.fit_close(rb, (0.0, 100.0, 380.0, 300.0), shape)
    assert why is None and fit[0] == fit[1] == pytest.approx(2.0)
    assert P3.map_point((300.0, 250.0), fit) == pytest.approx((380.0, 400.0))
    # both sides cut (the vehicle wider than the frame): the scale from the height, the centres aligned
    fit, why = K.fit_close(rb, (0.0, 100.0, 640.0, 360.0), shape)
    assert why is None and fit[0] == pytest.approx(2.4) and P3.map_point((200.0, 175.0), fit)[0] == pytest.approx(320.0)
    # the top and a side cut: no scale left to trust
    assert K.fit_close(rb, (0.0, 0.0, 400.0, 300.0), shape) == (None, "truncated_box")
    # a visible part larger than the scaled vehicle allows: the render does not fit
    assert K.fit_close(rb, (120.0, 0.0, 200.0, 400.0), shape)[1] == "aspect_mismatch"


# --------------------------------------------------------------------------- #
# render variants
# --------------------------------------------------------------------------- #

def test_load_renders_expands_variants_into_their_own_records(tmp_path):
    d = tmp_path / "sims" / "s100"
    d.mkdir(parents=True)
    (d / "s100_renders.json").write_text((FIXTURES / "renders_close_variants.json").read_text())
    recs = K.load_renders(tmp_path)
    assert [(r["file"], r.get("variant")) for r in recs] == [
        ("s100_r_close_f052.png", None), ("s100_r_close_f052_lightgrey.png", "lightgrey"),
        ("s100_r_close_f052_h1.png", "h1"), ("s100_qL_close_f068.png", None),
        ("s100_qL_close_f068_lightgrey.png", "lightgrey")]
    base, lg, h1 = recs[0], recs[1], recs[2]
    assert base["spec"]["soot"] == {"kind": "diesel_black", "albedo": 0.31, "anisotropy": 0.2, "density_scale": 4.0,
                                    "tint": [1.0, 1.0, 1.0], "polarity": "dark"}
    assert lg["path"] == str(d / "s100_r_close_f052_lightgrey.png")
    assert lg["near_path"] == str(d / "s100_r_close_f052_lightgrey_near.png")
    assert lg["spec"]["soot"] == {**base["spec"]["soot"], "albedo": 0.72, "tint": [1.03, 1.0, 0.97],
                                  "polarity": "light", "variant": "lightgrey"}
    assert h1["spec"]["soot"]["polarity"] == "dark" and h1["spec"]["soot"]["albedo"] == 0.5   # an old-style variant
    for k in ("vehicle_box", "pipes", "view", "view_name", "frame", "sim_id", "density_factor"):
        assert lg[k] == base[k]
    assert lg["variants"] == {} and lg["spec"]["views"] == base["spec"]["views"]
    assert recs[0]["spec"]["soot"]["polarity"] == "dark"                # the base record's spec is not touched


# --------------------------------------------------------------------------- #
# polarity pairs, the cap per (sim, variant), the batches' ids
# --------------------------------------------------------------------------- #

def _pair_scene(tmp_path, monkeypatch, n_vehicles=4, reject=None):
    """Every rule but the pairing, the caps and the ids stubbed: renders of a dark sim (with a light variant) and a
    light sim; ``make_fake`` accepts every candidate (unless *reject*) and logs what it is given."""
    out = tmp_path / "r6x"
    (out / "masks").mkdir(parents=True)
    vehicles, masks = [], {}
    for i in range(n_vehicles):
        vid = f"v{i}"
        cv2.imwrite(str(out / "masks" / f"{vid}.png"), np.full((30, 40), 255, np.uint8))
        cv2.imwrite(str(out / "masks" / f"{vid}.jpg"), np.full((30, 40, 3), 90, np.uint8))
        masks[vid] = str(out / "masks" / f"{vid}.png")
        vehicles.append({"vid": vid, "group": f"g{i}", "path": str(out / "masks" / f"{vid}.jpg"), "view": "r",
                         "vehicle_type": "car", "box": [5, 5, 30, 20], "shape": [30, 40]})
    (out / "vehicles.json").write_text(json.dumps({"vehicles": vehicles, "masks": masks}))

    def soot(pol, variant=None):
        s = {"kind": "diesel_black" if pol == "dark" or variant else "lightgrey", "polarity": pol}
        return {**s, "variant": variant} if variant else s

    recs = []
    for view, fr in (("r_close", 52), ("r_close", 68)):
        recs.append({"file": f"s100_{fr}.png", "sim_id": "s100", "view_name": view, "frame": fr, "t_s": 2.0,
                     "spec": {"soot": soot("dark"), "wind": 0.2, "puff": None}})
        recs.append({"file": f"s100_{fr}_lightgrey.png", "sim_id": "s100", "view_name": view, "frame": fr,
                     "t_s": 2.0, "variant": "lightgrey",
                     "spec": {"soot": soot("light", "lightgrey"), "wind": 0.2, "puff": None}})
        recs.append({"file": f"s101_{fr}.png", "sim_id": "s101", "view_name": view, "frame": fr, "t_s": 2.0,
                     "spec": {"soot": soot("light"), "wind": 0.2, "puff": None}})
    for r in recs:
        r["near_file"] = r["file"].replace(".png", "_near.png")
    tried: dict = {}

    def make_fake(v, mask, rec, rng, ranges, frame=None, **kw):
        tried.setdefault(v["vid"], []).append((rec["sim_id"], rec.get("variant"), rec["frame"], kw))
        info = {"render": rec["file"], "render_near": rec["near_file"], "sim_id": rec["sim_id"]}
        if reject is not None and reject(v, rec):
            return None, {**info, "reject": "stub"}
        return {"frame_jpg": b"jpg:" + rec["file"].encode(), "tile": np.full((8, 8, 3), 7, np.uint8),
                "alpha": np.full((30, 40), 0.5, np.float32)}, info

    monkeypatch.setattr(K, "load_renders", lambda o, only=None: [json.loads(json.dumps(r)) for r in recs])
    monkeypatch.setattr(K, "kit_ranges", lambda p, range_="mid": dict(K.CLOSE_RANGES) if range_ == "close"
                        else {"width_over_box": (0.0, 1.0)})
    monkeypatch.setattr(K, "_render_ok_for", lambda r, v: True)
    monkeypatch.setattr(K, "_check_disk", lambda *a, **k: None)
    monkeypatch.setattr(K, "make_fake", make_fake)
    return out, tried


def _pol(row):
    return row["spec_soot"]["polarity"]


def test_polarity_pairs_give_two_polarities_per_vehicle_deterministically(tmp_path, monkeypatch):
    out, tried = _pair_scene(tmp_path / "a", monkeypatch)
    rows = K.cmd_fakes(out, 8, 11, None, per_vehicle=2, polarity_pair=True, range_="close", id_offset=300,
                       fakes_json="fakes_close.json")
    assert [r["id"] for r in rows] == [f"f{300 + i}" for i in range(8)]
    by_v: dict = {}
    for r in rows:
        by_v.setdefault(r["vehicle"]["vid"], []).append(_pol(r))
    assert {v: sorted(p) for v, p in by_v.items()} == {f"v{i}": ["dark", "light"] for i in range(4)}
    assert Counter(_pol(r) for r in rows) == {"dark": 4, "light": 4}
    assert [p[0] for p in by_v.values()] == ["dark", "light", "dark", "light"]   # the first polarity balances
    assert any(r.get("variant") == "lightgrey" for r in rows)           # a variant record is a light fake
    doc = json.loads((out / "fakes" / "fakes_close.json").read_text())
    assert doc["per_vehicle"] == 2 and doc["polarity_pair"] is True and doc["range"] == "close"
    assert doc["polarity_counts"] == {"dark": 4, "light": 4} and doc["ranges"] == {
        "width_over_box": [0.05, 1.5], "area_over_box": [0.01, 1.2]}
    assert doc["sim_cap"] == K.SIM_CAP_PAIR == 8
    # deterministic: the same run elsewhere gives the same fakes
    out2, _ = _pair_scene(tmp_path / "b", monkeypatch)
    rows2 = K.cmd_fakes(out2, 8, 11, None, per_vehicle=2, polarity_pair=True, range_="close", id_offset=300,
                        fakes_json="fakes_close.json")
    strip = lambda rr: [{k: v for k, v in r.items() if k not in ("vehicle", "mask")} for r in rr]  # noqa: E731
    assert strip(rows) == strip(rows2)
    with pytest.raises(ValueError):
        K.cmd_fakes(out2, 2, 11, None, per_vehicle=1, polarity_pair=True, fakes_json="x.json")


def test_a_vehicle_without_a_light_fake_keeps_its_dark_one(tmp_path, monkeypatch):
    out, tried = _pair_scene(tmp_path, monkeypatch, n_vehicles=2,
                             reject=lambda v, rec: rec["spec"]["soot"]["polarity"] == "light")
    rows = K.cmd_fakes(out, 4, 3, None, per_vehicle=2, polarity_pair=True, range_="close")
    assert [(_pol(r), r["vehicle"]["vid"]) for r in rows] == [("dark", "v0"), ("dark", "v1")]
    doc = json.loads((out / "fakes" / "fakes.json").read_text())
    assert doc["polarity_counts"] == {"dark": 2}
    assert all(t[3] == {} for ts in tried.values() for t in ts)   # make_fake's defaults: no extra arguments


def test_the_sim_cap_counts_each_variant_on_its_own(tmp_path, monkeypatch):
    """The cap is per (sim, variant): s100's base renders and its lightgrey renders are capped apart."""
    out, _ = _pair_scene(tmp_path, monkeypatch, n_vehicles=6)
    rows = K.cmd_fakes(out, 12, 5, None, per_vehicle=2, polarity_pair=True, range_="close", sim_cap=2)
    uses = Counter(f"{r['sim_id']}:{r['variant']}" if r.get("variant") else r["sim_id"] for r in rows)
    assert uses == {"s100": 2, "s100:lightgrey": 2, "s101": 2}
    doc = json.loads((out / "fakes" / "fakes.json").read_text())
    assert doc["sim_uses"] == {"s100": 2, "s100:lightgrey": 2, "s101": 2}


def test_f300_and_f200_batches_neither_overwrite_nor_overlap(tmp_path, monkeypatch):
    out, _ = _pair_scene(tmp_path, monkeypatch, n_vehicles=4)
    close = K.cmd_fakes(out, 4, 1, None, per_vehicle=2, polarity_pair=True, range_="close", id_offset=300,
                        fakes_json="fakes_close.json")
    assert [r["id"] for r in close] == ["f300", "f301", "f302", "f303"]
    light = K.cmd_fakes(out, 3, 1, None, id_offset=200, fakes_json="fakes_light.json",
                        exclude_from=[out / "fakes" / "fakes_close.json"])
    assert [r["id"] for r in light] == ["f200", "f201", "f202"]
    made = {(r["sim_id"], r["view_name"], r["frame_no"], r["vehicle"]["vid"], r.get("variant")) for r in close}
    assert not made & {(r["sim_id"], r["view_name"], r["frame_no"], r["vehicle"]["vid"], r.get("variant"))
                       for r in light}                                   # no combination made twice
    before = {p: p.read_bytes() for p in (out / "fakes").rglob("*") if p.is_file()}
    with pytest.raises(FileExistsError):                                 # the close batch again
        K.cmd_fakes(out, 4, 1, None, per_vehicle=2, polarity_pair=True, id_offset=300, fakes_json="fakes_c2.json")
    with pytest.raises(FileExistsError):                                 # a light batch running into f300
        K.cmd_fakes(out, 101, 1, None, id_offset=203, fakes_json="fakes_l2.json")
    assert {p: p.read_bytes() for p in (out / "fakes").rglob("*") if p.is_file()} == before
    rc = K.main(["fakes", "--out", str(out), "--n", "2", "--id-offset", "300", "--fakes-json", "fakes_c3.json",
                 "--per-vehicle", "2", "--polarity-pair", "--range", "close"])
    assert rc == 2


# --------------------------------------------------------------------------- #
# the close path end to end (no rule stubbed)
# --------------------------------------------------------------------------- #

def test_close_fakes_end_to_end_pair_a_dark_and_a_light_plume(tmp_path):
    out = _close_scene(tmp_path, n_vehicles=2, light_sim=False)
    rows = K.cmd_fakes(out, 4, 2026124, None, per_vehicle=2, polarity_pair=True, range_="close", id_offset=300,
                       fakes_json="fakes_close.json")
    doc = json.loads((out / "fakes" / "fakes_close.json").read_text())
    assert len(rows) == 4, doc["rejects"]
    for vid in ("pexels:0#0", "pexels:1#0"):
        mine = [r for r in rows if r["vehicle"]["vid"] == vid]
        assert sorted(_pol(r) for r in mine) == ["dark", "light"]
    light = [r for r in rows if _pol(r) == "light"]
    assert all(r["variant"] == "lightgrey" and r["spec_soot"]["tint"] == [1.03, 1.0, 0.97] for r in light)
    assert all(r["sim_id"] == "s100" for r in rows) and doc["sim_uses"] == {"s100": 2, "s100:lightgrey": 2}
    for r in rows:
        assert (out / "fakes" / "frames" / f"{r['id']}.jpg").is_file()
        assert r["fit"][0] == pytest.approx(1.0, abs=0.05)


def test_light_opacity_and_min_dl_light_pass_faint_light_plumes(tmp_path):
    """The mid scene's light plumes fail ``faint`` at the r6c floor (dL* 10); with ``--min-dl-light 6`` they pass,
    and ``--light-opacity`` draws their opacity target from OPACITY_TARGET_LIGHT (dark plumes keep theirs)."""
    assert K.OPACITY_TARGET_LIGHT == (0.20, 0.40) and K.MIN_DL_BY_POLARITY["light"] == 10.0
    out, rs = _mid_scene(tmp_path / "a")
    rows = K.cmd_fakes(out, 6, 2026123, rs)
    assert {_pol(r) for r in rows} == {"dark"}
    out, rs = _mid_scene(tmp_path / "b")
    rows = K.cmd_fakes(out, 6, 2026123, rs, min_dl_light=6.0, light_opacity=True, sim_cap=1)
    pols = {r["sim_id"]: _pol(r) for r in rows}
    assert pols == {"s000": "dark", "s001": "light"}
    for r in rows:
        lo, hi = K.OPACITY_TARGET_LIGHT if _pol(r) == "light" else K.OPACITY_TARGET
        assert lo <= r["opacity_target"] <= hi
    doc = json.loads((out / "fakes" / "fakes.json").read_text())
    assert doc["min_dl_light"] == 6.0 and doc["light_opacity"] is True
    q = {"crop_upscale": 1.5, "mean_abs_dL": 7.0, "saturated_share": 0.05, "rear_face_iou": 0.1, "flank_min": 0.0,
         "core_bandpass": 0.02}
    assert K.quality_fails(q, "light") == ["faint"] and K.quality_fails(q, "light", min_dl_light=6.0) == []
    assert K.quality_fails({**q, "mean_abs_dL": 5.0}, "dark", min_dl_light=4.0) == ["faint"]   # dark unchanged


# --------------------------------------------------------------------------- #
# specs, the close rubric, the close decoys, the CLI
# --------------------------------------------------------------------------- #

def test_specs_take_a_range_a_soot_mix_and_a_start(tmp_path):
    K.cmd_specs(tmp_path, 16, 2026124, start=100, range_="close", soot_mix="close")
    K.cmd_specs(tmp_path, 12, 2026124, start=60, soot_mix="light")
    close = [json.loads((tmp_path / "specs" / f"s{i:03d}.json").read_text()) for i in range(100, 116)]
    light = [json.loads((tmp_path / "specs" / f"s{i:03d}.json").read_text()) for i in range(60, 72)]
    assert all(s["range"] == "close" and s["views"][0]["name"] == "r_close" for s in close)
    assert [(s["soot_kind"], s["vehicle_class"]) for s in close] == [P3.SOOT_MIXES["close"][i % 8]
                                                                    for i in range(100, 116)]
    assert all("range" not in s and s["views"][0]["name"] == "r_near" for s in light)
    assert {s["soot"]["polarity"] for s in light} == {"light"}
    assert [(s["soot_kind"], s["vehicle_class"]) for s in light] == [P3.SOOT_MIXES["light"][i % 8]
                                                                    for i in range(60, 72)]
    assert close[0] == P3.draw_sim_spec(100, 2026124, soot=close[0]["soot_kind"],
                                        vehicle_class=close[0]["vehicle_class"], range_="close")
    # a spec of other content is never overwritten
    with pytest.raises(FileExistsError):
        K.cmd_specs(tmp_path, 2, 2026124, start=100, soot_mix="light")
    K.cmd_specs(tmp_path, 16, 2026124, start=100, range_="close", soot_mix="close")   # the same specs: fine


CLOSE_RUBRIC_LINES = (
    "texture at full resolution: filaments and turbulent wisps, not a soft smear",
    "the smoke starts at a visible tailpipe outlet",
    "focus consistent with the bumper (smoke at the pipe as sharp as the bumper, smoke near the camera softer, never "
    "sharper than the frame)",
    "lighting consistent with the paint (sun side, shade side)",
    "in front of the body where it trails toward the camera, never seen through it",
    "no edge where the render ends",
)


def test_close_readme_holds_every_close_rubric_line_on_top_of_the_r6c_rubric():
    flat = " ".join(K.KIT_README_CLOSE.format(n=80).split())
    for line in CLOSE_RUBRIC_LINES:
        assert line in flat, line
    for line in K.KIT_README.format(n=80).splitlines():                  # the r6c rubric, unchanged, all of it
        assert " ".join(line.split()) in flat


def _kit_out(tmp_path, decoys="reals_close"):
    out = tmp_path
    for kind, ids in (("fakes", [f"f{300 + i}" for i in range(4)]), (decoys, [f"r{i:03d}" for i in range(3)])):
        for sub in ("tiles", "frames"):
            (out / kind / sub).mkdir(parents=True)
        for i in ids:
            cv2.imwrite(str(out / kind / "tiles" / f"{i}.png"), np.zeros((256, 256, 3), np.uint8))
            cv2.imwrite(str(out / kind / "frames" / f"{i}.jpg"), np.zeros((120, 160, 3), np.uint8))
    fakes = [{"id": f"f{300 + i}", "sim_id": "s100", "render": "x.png", "spec_soot": {"kind": "diesel_black"},
              "vehicle": {"view": "r", "vehicle_type": "car", "key": "k", "group": "g"}, "crop": [0, 0, 1, 1],
              "crop_upscale": 1.0} for i in range(4)]
    reals = [{"id": f"r{i:03d}", "ref": "x", "source": "y", "crop": [0, 0, 1, 1], "crop_from": "z",
              "crop_upscale": 1.0} for i in range(3)]
    (out / "fakes" / "fakes_close.json").write_text(json.dumps({"fakes": fakes}))
    (out / decoys / "reals.json").write_text(json.dumps({"reals": reals}))
    return out


def test_close_kit_takes_the_close_rubric_and_the_close_decoys(tmp_path):
    out = _kit_out(tmp_path)
    key = K.cmd_kit(out, 3, fakes_json="fakes_close.json", rubric="close", decoys="reals_close",
                    name="filter_kit_close", key_name="filter_key_close.json")
    assert Counter(v["kind"] for v in key.values()) == {"fake": 4, "real": 3}
    readme = (out / "filter_kit_close" / "README.md").read_text()
    assert readme == K.KIT_README_CLOSE.format(n=7)
    doc = json.loads((out / "_key" / "filter_key_close.json").read_text())
    assert doc["rubric"] == "close" and doc["decoys"] == "reals_close"
    with pytest.raises(ValueError):
        K.cmd_kit(out, 3, fakes_json="fakes_close.json", rubric="far", decoys="reals_close")
    assert K.main(["kit", "--out", str(out), "--seed", "3", "--fakes-json", "fakes_close.json", "--rubric", "close",
                   "--decoys", "reals_close", "--kit-name", "k2", "--key-name", "k2"]) == 0
    assert (out / "k2" / "README.md").read_text() == K.KIT_README_CLOSE.format(n=7)


def test_close_decoys_come_from_kept_close_positives_then_the_listed_dev_items(tmp_path):
    """Decoys: the p7 kept positives whose largest vehicle box covers >= 30 % of the frame (one a source, sources
    spread), then the given DEV close-up rows in their order, up to *n*; written as ``reals`` are."""
    rows, dets = [], {}
    for i, (share_box, kept) in enumerate([((0, 0, 400, 300), True), ((0, 0, 100, 80), True),
                                          ((0, 0, 500, 400), False), ((10, 20, 420, 330), True)]):
        p = tmp_path / f"p{i}.png"
        cv2.imwrite(str(p), np.full((FH, FW, 3), 100 + i, np.uint8))
        rows.append({"rid": f"pos{i}", "ref": f"p8:{i}", "path": str(p), "source": f"src{i}", "shape": [FH, FW],
                     "crop": [10, 10, 200, 200], "crop_from": "dbnet_region@0.4", "label_qa_kept": kept})
        dets[str(p)] = [_det(share_box), _det((0, 0, 20, 20))]
    dev = []
    for i, item in enumerate(("A_pexels_tailpipe_whitesmoke", "C100", "C101")):
        p = tmp_path / f"d{i}.png"
        cv2.imwrite(str(p), np.full((FH, FW, 3), 50 + i, np.uint8))
        dev.append({"rid": item, "ref": f"dev:{item}", "path": str(p), "source": f"dev_{item}", "shape": [FH, FW],
                    "crop": [20, 20, 220, 220], "crop_from": "by_eye"})
    order = []

    def detect(img):
        order.append(int(img[0, 0, 0]))
        return dets[str(tmp_path / f"p{int(img[0, 0, 0]) - 100}.png")]

    res = K.cmd_reals_close(tmp_path / "out", rows, dev, n=4, seed=5, detect_fn=detect)
    assert [r["origin"] for r in res] == ["p7_kept", "p7_kept", "dev", "dev"]
    assert {r["rid"] for r in res[:2]} == {"pos0", "pos3"} and [r["rid"] for r in res[2:]] == ["A_pexels_tailpipe_"
                                                                                               "whitesmoke", "C100"]
    assert sorted(order) == [100, 101, 103]                           # the unkept positive is not even looked at
    doc = json.loads((tmp_path / "out" / "reals_close" / "reals.json").read_text())
    assert [r["id"] for r in doc["reals"]] == ["r000", "r001", "r002", "r003"]
    assert doc["origins"] == {"p7_kept": 2, "dev": 2}
    assert all((tmp_path / "out" / "reals_close" / sub / f"r00{i}.{e}").is_file()
               for sub, e in (("tiles", "png"), ("frames", "jpg")) for i in range(4))
    assert res[0]["box_share"] >= 0.30


def test_parser_has_the_new_steps_and_keeps_the_old_defaults():
    p = K._parser()
    for step in ("vehicles_stock", "reals_close"):
        assert p.parse_args([step, "--out", "x"]).step == step
    a = p.parse_args(["fakes", "--out", "x"])
    assert (a.per_vehicle, a.polarity_pair, a.range, a.min_dl_light, a.light_opacity) == (1, False, "mid", None, False)
    a = p.parse_args(["specs", "--out", "x"])
    assert (a.range, a.soot_mix, a.start) == ("mid", "r6c", 0)
    a = p.parse_args(["kit", "--out", "x"])
    assert (a.rubric, a.decoys) == ("mid", "reals")

"""
Round 6: 3D volumetric smoke (Mantaflow + Cycles) placed on real vehicles -- the pure-Python parts.

* placement geometry: the render's vehicle box onto the detected box (width onto width, ground contact onto the
  box's bottom), points mapped through the same fit, and the render warped into the frame at that fit;
* depth-aware occlusion: the smoke in front of the rear plane is drawn over the body (at every height), the smoke
  behind it hidden by the body's mask only; the halo rule on the far smoke only;
* scale: the plume-vs-box statistics, the real stats' ranges they must fall in, and the render-border check;
* the sim specs are a function of (seed, index) alone; the kit's crop helpers clamp to the frame.
"""
import math

import numpy as np
import pytest

from mlcore.training import plume3d as P3
from mlcore.training import plume3d_kit as K
from mlcore.training import plume_library as PL


# --------------------------------------------------------------------------- #
# placement geometry
# --------------------------------------------------------------------------- #

def test_fit_render_maps_the_box_onto_the_box():
    render_box = (200.0, 150.0, 160.0, 120.0)      # x, y, w, h in render px
    box = (400.0, 300.0, 80.0, 70.0)               # the detected box, a slightly taller aspect
    fit = P3.fit_render(render_box, box)
    assert fit[:2] == pytest.approx((0.5, 70.0 / 120.0))
    # left / right edges onto the box's, the ground contact (bottom) onto its bottom, the top onto its top
    assert P3.map_point((200.0, 270.0), fit) == pytest.approx((400.0, 370.0))
    assert P3.map_point((360.0, 150.0), fit) == pytest.approx((480.0, 300.0))
    # a tailpipe at 81 % of the render box's height stays at 81 % of the detected box's
    q = P3.map_point((280.0, 150.0 + 0.81 * 120.0), fit)
    assert (q[1] - 300.0) / 70.0 == pytest.approx(0.81)


def test_fit_render_refuses_a_large_aspect_change():
    assert P3.fit_render((0, 0, 100, 100), (0, 0, 100, 60)) is None          # 1.67x squash
    assert P3.fit_render((0, 0, 100, 100), (0, 0, 100, 80)) is not None      # 1.25x
    assert P3.fit_render((0, 0, 100, 100), (0, 0, 100, 60), max_stretch=2.0) is not None


def test_map_point_accepts_a_uniform_fit():
    assert P3.map_point((10.0, 20.0), (2.0, 1.0, -1.0)) == pytest.approx((21.0, 39.0))


def test_warp_window_puts_a_point_where_map_point_says():
    h, w = 120, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32) + 0.5
    a = np.exp(-((xx - 40.5) ** 2 + (yy - 60.5) ** 2) / (2 * 3.0 ** 2)).astype(np.float32)   # centred on (40.5, 60.5)
    a /= a.sum()
    # enlarging, same size, the area pre-shrink path, anisotropic
    for fit in ((1.6, 1.6, 33.0, 21.0), (1.0, 1.0, 33.0, 21.0), (0.45, 0.45, 33.0, 21.0), (1.2, 0.9, 7.0, 3.0),
                (0.5, 0.62, 7.0, 3.0)):
        win = P3.warp_window([a], fit, (400, 500))
        assert win is not None
        (out,), (x0, y0) = win
        ys, xs = np.nonzero(out > 1e-6)
        wts = out[ys, xs]
        cx = float((xs * wts).sum() / wts.sum()) + x0 + 0.5
        cy = float((ys * wts).sum() / wts.sum()) + y0 + 0.5
        ex, ey = P3.map_point((40.5, 60.5), fit)
        assert cx == pytest.approx(ex, abs=0.35)
        assert cy == pytest.approx(ey, abs=0.35)
        # the alpha's mass scales with the area (no smoke made or lost by the resampling)
        assert float(out.sum()) == pytest.approx(fit[0] * fit[1], rel=0.05)


def test_warp_window_clips_to_the_frame_and_none_when_off_it():
    a = np.ones((50, 50), np.float32)
    (out,), (x0, y0) = P3.warp_window([a], (1.0, 1.0, -20.0, -10.0), (30, 30))
    assert (x0, y0) == (0, 0) and out.shape == (30, 30)
    assert P3.warp_window([a], (1.0, 1.0, 500.0, 500.0), (30, 30)) is None


def test_warp_window_keeps_channels_and_window_origin():
    light = np.ones((40, 60, 3), np.float32) * np.array([0.2, 0.5, 0.8], np.float32)
    alpha = np.ones((40, 60), np.float32)
    (a_w, l_w), xy = P3.warp_window([alpha, light], (2.0, 2.0, 10.0, 5.0), (200, 300))
    assert xy == (10, 5)
    assert l_w.shape == a_w.shape + (3,)
    assert l_w[20, 30] == pytest.approx([0.2, 0.5, 0.8], abs=1e-5)


def test_anchor_line_uses_the_higher_of_box_line_and_render_bumper():
    box = (100.0, 100.0, 200.0, 100.0)
    fit = (1.0, 1.0, 0.0, 0.0)
    # rear view: the render's bumper sits below the box line -> the box line (car: 0.80)
    rec = {"bumper_line": [[110.0, 190.0], [290.0, 190.0]]}
    assert K.anchor_line(rec, fit, box, "car", 200.0) == pytest.approx(180.0)
    # three-quarter view: the bumper's far end projects higher; the line follows it there
    rec = {"bumper_line": [[110.0, 190.0], [210.0, 150.0]]}
    assert K.anchor_line(rec, fit, box, "car", 210.0) == pytest.approx(150.0)
    assert K.anchor_line(rec, fit, box, "car", 110.0) == pytest.approx(180.0)
    assert K.anchor_line({}, fit, box, "truck", 0.0) == pytest.approx(185.0)


def test_side_shares_flag_a_ring_not_a_one_sided_plume():
    box = (100.0, 100.0, 100.0, 100.0)
    vis = np.zeros((300, 400), bool)
    vis[140:180, 75:100] = True                        # left flank, above the bumper line (car: 180)
    hl, hr = K.side_shares(vis, box, 0.80)
    assert hl > 0.4 and hr == 0.0                      # one-sided: kept
    vis[140:180, 200:225] = True                       # and the right flank: a ring once the body is clipped
    assert min(K.side_shares(vis, box, 0.80)) > K.HALO_SIDE_SHARE
    low = np.zeros((300, 400), bool)
    low[185:230, 60:240] = True                        # below the bumper line only
    assert K.side_shares(low, box, 0.80) == (0.0, 0.0)


# --------------------------------------------------------------------------- #
# depth-aware occlusion
# --------------------------------------------------------------------------- #

def _vehicle(frame_hw=(300, 400), box=(100.0, 80.0, 160.0, 140.0)):
    mask = np.zeros(frame_hw, np.uint8)
    bx, by, bw, bh = (int(v) for v in box)
    mask[by:by + bh, bx:bx + bw] = 255                # the body fills its box
    return mask, box


def _layers(near_a, far_a, near_c=0.2, far_c=0.6):
    """Premultiplied (light, alpha) of a near and a full layer: full = near over far (Beer-Lambert)."""
    near_a = np.asarray(near_a, np.float32)
    far_a = np.asarray(far_a, np.float32)
    full_a = near_a + (1.0 - near_a) * far_a
    near_l = np.repeat((near_c * near_a)[..., None], 3, axis=-1)
    full_l = near_l + np.repeat(((1.0 - near_a) * far_c * far_a)[..., None], 3, axis=-1)
    return near_l, near_a, full_l, full_a


@pytest.mark.parametrize("vtype", ["car", "van", "truck", "bus", None])
def test_near_smoke_is_drawn_over_the_body_at_every_height(vtype):
    """Smoke in front of the rear plane (trailing towards the camera) covers the bumper and the boot: no smoke is
    removed from the body when all of it is near -- above the bumper line too (the old 2D rule's road stain)."""
    mask, box = _vehicle()
    near_l, near_a, full_l, full_a = _layers(np.full((300, 400), 0.6), np.zeros((300, 400)))
    m = P3.mask_window(mask, (0, 0), (300, 400))
    light, alpha, far = P3.depth_composite(near_l, near_a, full_l, full_a, m)
    bx, by, bw, bh = (int(v) for v in box)
    line = int(by + PL.bumper_line(vtype) * bh)
    assert float(alpha[by + 2:line - 2, bx + 2:bx + bw - 2].min()) == pytest.approx(0.6, abs=1e-5)   # on the body
    assert np.allclose(alpha, 0.6, atol=1e-5) and np.allclose(light, near_l, atol=1e-5)
    assert float(np.abs(far).max()) < 1e-6


def test_far_smoke_is_hidden_by_the_body_only():
    """Smoke behind the rear plane is hidden where the body is (at every height, below the bumper too) and shows
    everywhere else -- beside, above and below the vehicle."""
    mask, box = _vehicle()
    near_l, near_a, full_l, full_a = _layers(np.zeros((300, 400)), np.full((300, 400), 0.5))
    m = P3.mask_window(mask, (0, 0), (300, 400))
    light, alpha, far = P3.depth_composite(near_l, near_a, full_l, full_a, m)
    bx, by, bw, bh = (int(v) for v in box)
    assert float(alpha[by + 3:by + bh - 3, bx + 3:bx + bw - 3].max()) < 1e-4                   # behind the body
    assert float(alpha[:, :bx - 3].min()) == pytest.approx(0.5) and float(alpha[:by - 3].min()) == pytest.approx(0.5)
    assert np.allclose(far, alpha, atol=1e-6)        # all of what shows is far smoke
    assert np.allclose(light[..., 0], 0.6 * alpha, atol=1e-5)


def test_depth_composite_is_near_over_far():
    """Mixed layers: on the body the near smoke alone (its own alpha, its own colour); off it the full smoke, the
    far part seen through the near one; ``far`` is the far smoke's share of the visible alpha."""
    mask, box = _vehicle()
    near_l, near_a, full_l, full_a = _layers(np.full((300, 400), 0.5), np.full((300, 400), 0.4))
    m = P3.mask_window(mask, (0, 0), (300, 400))
    light, alpha, far = P3.depth_composite(near_l, near_a, full_l, full_a, m)
    bx, by, bw, bh = (int(v) for v in box)
    on, off = (by + bh // 2, bx + bw // 2), (20, 20)
    assert alpha[on] == pytest.approx(0.5) and light[on][0] == pytest.approx(0.1)
    assert alpha[off] == pytest.approx(0.7) and light[off][0] == pytest.approx(0.1 + 0.5 * 0.6 * 0.4)
    assert far[on] == pytest.approx(0.0, abs=1e-6) and far[off] == pytest.approx(0.2)


def test_depth_composite_clamps_the_near_layer_to_the_full_one():
    m = np.ones((4, 4), np.float32)
    near_a = np.full((4, 4), 0.6, np.float32)
    full_a = np.full((4, 4), 0.5, np.float32)                # Monte Carlo noise: near over full
    near_l = np.full((4, 4, 3), 0.3, np.float32)
    light, alpha, far = P3.depth_composite(near_l, near_a, near_l.copy(), full_a, m)
    assert np.allclose(alpha, 0.5) and np.allclose(light, 0.3 * 0.5 / 0.6) and np.allclose(far, 0.0)


def test_occlusion_follows_the_mask_not_the_box():
    """In a three-quarter view a box corner the body does not cover keeps its far smoke."""
    mask, box = _vehicle()
    bx, by, bw, bh = (int(v) for v in box)
    mask[by:by + bh // 2, bx:bx + 30] = 0             # the box's top-left corner is background (the slanted side)
    near_l, near_a, full_l, full_a = _layers(np.zeros((300, 400)), np.ones((300, 400)))
    _l, alpha, _f = P3.depth_composite(near_l, near_a, full_l, full_a, P3.mask_window(mask, (0, 0), (300, 400)))
    assert float(alpha[by + 5:by + bh // 2 - 3, bx + 2:bx + 26].min()) == pytest.approx(1.0)
    assert float(alpha[by + 5:by + bh // 2 - 3, bx + 40:bx + 100].max()) < 1e-4


def test_mask_window_uses_frame_coordinates_and_clips():
    mask, box = _vehicle()
    w = P3.mask_window(mask, (120, 90), (60, 80), soften=0)        # on the body
    assert w.shape == (60, 80) and float(w.min()) == 1.0
    w = P3.mask_window(mask, (380, 280), (50, 50), soften=0)       # only 20 x 20 of it overlaps the mask array
    assert w.shape == (50, 50) and float(w.max()) == 0.0
    w = P3.mask_window(mask, (-10, 70), (30, 120), soften=0)       # off the frame's left edge
    assert w.shape == (30, 120) and float(w[:, :10].max()) == 0.0 and float(w[15, 115]) == 1.0
    assert float(P3.mask_window(mask > 0, (120, 90), (10, 10), soften=0).min()) == 1.0   # bool masks too
    soft = P3.mask_window(mask, (90, 90), (20, 20))                # the body's left edge (x = 100) softened
    assert 0.0 < float(soft[10, 9]) < 1.0 and float(soft[10, 0]) < 1e-3 and float(soft[10, 19]) > 0.999


def _synthetic_scene(tmp_path, near_a, far_a, colour=0.05):
    """A grey road with a dark vehicle (box (100, 80, 160, 140), mask = box), its JPEG, and a two-layer render in
    the frame's own pixels (the fit is the identity) with a pipe under the bumper."""
    import cv2
    frame = np.full((300, 400, 3), 140, np.uint8)
    frame[80:220, 100:260] = 60
    jpg = tmp_path / "frame.jpg"
    cv2.imwrite(str(jpg), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    frame = cv2.imread(str(jpg), cv2.IMREAD_COLOR)
    mask, box = _vehicle()
    near_l, near_a, full_l, full_a = _layers(near_a, far_a, colour, colour)
    paths = {}
    for name, l, a in (("full", full_l, full_a), ("near", near_l, near_a)):
        straight = np.where(a[..., None] > 1e-6, l / np.maximum(a[..., None], 1e-6), 0.0)
        bgra = np.dstack([straight[..., 2], straight[..., 1], straight[..., 0], a])
        paths[name] = tmp_path / f"r_{name}.png"
        cv2.imwrite(str(paths[name]), np.round(np.clip(bgra, 0, 1) * 65535).astype(np.uint16))
    spec = {"soot": {"tint": [1.0, 1.0, 1.0]}, "vehicle": {"width": 1.8}, "wind": 3.0}
    rec = {"file": "r_full.png", "near_file": "r_near.png", "path": str(paths["full"]),
           "near_path": str(paths["near"]), "sim_id": "s000", "spec": spec,
           "vehicle_box": list(box), "bumper_line": [[100.0, 192.0], [260.0, 192.0]],
           "pipes": [{"px": [210.0, 205.0], "depth": 6.0, "travel_dir": [0.0, -1.0], "trail_dir": [0.0, 1.0],
                      "side": "near"}]}
    v = {"vid": "v0", "box": list(box), "vehicle_type": "car", "path": str(jpg), "shape": [300, 400]}
    ranges = {"width_over_box": (0.0, 99.0), "area_over_box": (0.0, 99.0), "bottom_rel": (-9.0, 99.0)}
    return frame, mask, v, rec, ranges


def _blob(cx, cy, sx, sy, peak, hw=(300, 400)):
    yy, xx = np.mgrid[0:hw[0], 0:hw[1]].astype(np.float32)
    return (peak * np.exp(-((xx - cx) ** 2 / (2 * sx * sx) + (yy - cy) ** 2 / (2 * sy * sy)))).astype(np.float32)


def test_make_fake_draws_the_near_plume_over_the_body(tmp_path, monkeypatch):
    """End to end: a plume in front of the rear plane rising from the pipe over the bumper and the boot is composited
    over the body above the bumper line (not cut to a road stain), and the far smoke behind the body is hidden."""
    monkeypatch.setattr(K, "quality_fails", lambda q, pol: [])  # the occlusion, not round 6b's quality rules
    near = _blob(210, 185, 30, 35, 0.8)                        # from the pipe (y 205) up over the bumper (y 192)
    far = _blob(180, 130, 25, 25, 0.9)                         # behind the body, inside its silhouette
    frame, mask, v, rec, ranges = _synthetic_scene(tmp_path, near, far)
    res, info = K.make_fake(v, mask, rec, np.random.default_rng(0), ranges, frame=frame)
    assert res is not None, info.get("reject")
    a = res["alpha"]
    assert float(a[150:180, 195:225].mean()) > 0.2           # on the body, above the bumper line (y 192)
    assert float(a[115:145, 165:195].mean()) < 0.5 * float(_blob(180, 130, 25, 25, 1.0)[115:145, 165:195].mean())
    assert info["on_body_alpha_share"] > 0.3 and info["hidden_far_alpha_share"] > 0.05
    assert info["stats"]["inside_box_share"] > 0.3          # the physics, not a cap, decides the box overlap


def test_make_fake_halo_rule_applies_to_far_smoke_only(tmp_path, monkeypatch):
    """Smoke beside both flanks above the bumper: near (in front of the rear plane) it is drawn over the body as well,
    no ring -- kept; far (behind it) it rings the body the mask hides -- rejected."""
    monkeypatch.setattr(K, "quality_fails", lambda q, pol: [])  # the occlusion, not round 6b's quality rules
    flanks = _blob(85, 160, 14, 22, 0.9) + _blob(275, 160, 14, 22, 0.9)
    pipe = _blob(210, 205, 18, 12, 0.8)
    near_both = np.clip(pipe + flanks + _blob(180, 160, 60, 25, 0.5), 0, 0.95)
    frame, mask, v, rec, ranges = _synthetic_scene(tmp_path, near_both, np.zeros((300, 400)))
    res, info = K.make_fake(v, mask, rec, np.random.default_rng(1), ranges, frame=frame)
    assert res is not None, info.get("reject")
    assert max(info["side_shares_far"]) == 0.0
    frame, mask, v, rec, ranges = _synthetic_scene(tmp_path, pipe, np.clip(flanks, 0, 0.95))
    res, info = K.make_fake(v, mask, rec, np.random.default_rng(1), ranges, frame=frame)
    assert res is None and info["reject"].startswith("halo_far")


# --------------------------------------------------------------------------- #
# scale
# --------------------------------------------------------------------------- #

def test_plume_stats_against_the_box():
    vis = np.zeros((300, 400), bool)
    vis[200:240, 80:280] = True                       # 200 wide, rows 200-239
    box = (100.0, 100.0, 100.0, 100.0)
    st = P3.plume_stats(vis, box)
    assert st["width_over_box"] == pytest.approx(2.0)
    assert st["area_over_box"] == pytest.approx(200 * 40 / 1e4)
    assert st["top_rel"] == pytest.approx(1.0)
    assert st["bottom_rel"] == pytest.approx(1.4)
    assert st["inside_box_share"] == pytest.approx(0.0)
    vis[150:200, 120:170] = True                      # a part inside the box
    st = P3.plume_stats(vis, box)
    assert st["inside_box_share"] == pytest.approx(50 * 50 / (200 * 40 + 50 * 50))
    assert P3.plume_stats(np.zeros((10, 10), bool), box) is None


def test_outside_box_measures_the_plume_as_the_real_masks_did():
    """The real stats' masks were cut to exclude the vehicle box: a fake's ranged statistics skip its inside too."""
    vis = np.zeros((300, 400), bool)
    vis[150:240, 120:280] = True                      # over the box's lower part and out past its right and bottom
    box = (100.0, 100.0, 100.0, 100.0)
    out = P3.outside_box(vis, box)
    assert not out[100:200, 100:200].any() and out[150:200, 200:280].all() and out[200:240, 120:280].all()
    full, outside = P3.plume_stats(vis, box), P3.plume_stats(out, box)
    assert full["inside_box_share"] == pytest.approx(50 * 80 / (90 * 160)) and outside["inside_box_share"] == 0.0
    assert outside["area_over_box"] == pytest.approx(full["area_over_box"] * (1 - full["inside_box_share"]))
    assert outside["bottom_rel"] == full["bottom_rel"]
    assert not P3.outside_box(vis, (0.0, 0.0, 400.0, 300.0)).any()


def test_real_ranges_take_the_item_weighted_percentiles():
    stats = {"stats": {k: {"p10": 0.0, "p90": 9.0, "item_weighted": {"p10": 0.5 + i, "p90": 2.0 + i}}
                       for i, k in enumerate(P3.STAT_KEYS)}}
    r = P3.real_ranges(stats)
    assert r["width_over_box"] == (0.5, 2.0)
    assert r["inside_box_share"] == (3.5, 5.0)


def test_stats_in_range_with_slack():
    ranges = {"width_over_box": (1.0, 2.0)}
    assert P3.stats_in_range({"width_over_box": 1.5}, ranges) == (True, [])
    ok, miss = P3.stats_in_range({"width_over_box": 2.05}, ranges)
    assert not ok and miss == ["width_over_box=2.050"]
    assert P3.stats_in_range({"width_over_box": 2.05}, ranges, slack=0.10)[0]
    assert not P3.stats_in_range({"width_over_box": 2.15}, ranges, slack=0.10)[0]
    assert P3.stats_in_range(None, ranges) == (False, ["no_plume"])


def test_kit_ranges_leave_the_inside_box_share_to_the_physics(tmp_path):
    """The real stats' inside-box share is no range for the fakes (its masks exclude the vehicle box): the near smoke
    over the body is not capped; only the far smoke's box overlap is (INSIDE_MAX, in make_fake)."""
    import json
    stats = {"stats": {k: {"item_weighted": {"p10": 0.1, "p90": 0.9}} for k in P3.STAT_KEYS}}
    p = tmp_path / "real_stats.json"
    p.write_text(json.dumps(stats))
    r = K.kit_ranges(p)
    assert "inside_box_share" not in r and set(r) == set(K.KIT_STAT_KEYS)
    assert r["width_over_box"] == (0.1, 0.9)


def test_border_mass_flags_a_plume_cut_by_the_render_edge():
    a = np.zeros((200, 300), np.float32)
    a[80:120, 100:200] = 1.0
    assert P3.border_mass(a) == pytest.approx(0.0)
    a[80:120, 0:40] = 1.0                             # runs into the left edge
    assert P3.border_mass(a) > 0.04
    f = P3.border_fade((200, 300))
    assert f[100, 150] == pytest.approx(1.0) and f[0, 0] < 0.05 and f[100, 0] < 0.2


def test_distance_class_and_render_choice():
    # a 1.8 m wide car 300 px wide in a 1280 px frame (75 deg HFOV): about 5 m away -> near
    assert K.distance_class(300, 1280, 1.8) == "near"
    assert K.distance_class(80, 1280, 1.8) == "far"
    spec = {"vehicle_class": "car", "vehicle": {"width": 1.8}}
    rec = {"spec": spec, "view": "qL", "view_name": "qL_near"}
    v = {"vehicle_type": "suv", "view": "qL", "box": [0, 0, 300, 200], "shape": [720, 1280]}
    assert K._render_ok_for(rec, v)
    assert not K._render_ok_for({**rec, "view": "r", "view_name": "r_near"}, v)
    assert not K._render_ok_for(rec, {**v, "vehicle_type": "truck"})
    assert not K._render_ok_for(rec, {**v, "box": [0, 0, 80, 60]})


# --------------------------------------------------------------------------- #
# specs and crops
# --------------------------------------------------------------------------- #

def test_sim_specs_are_seeded_and_reproducible():
    a, b = P3.draw_sim_spec(3, 2026121), P3.draw_sim_spec(3, 2026121)
    assert a == b and P3.spec_sha256(a) == P3.spec_sha256(b)
    assert P3.draw_sim_spec(4, 2026121) != a
    assert P3.draw_sim_spec(3, 7) != a


@pytest.mark.parametrize("i", range(12))
def test_sim_spec_ranges(i):
    s = P3.draw_sim_spec(i, 11)
    assert s["soot_kind"] in P3.SOOT_KINDS and s["vehicle_class"] in P3.VEHICLE_CLASSES
    assert P3.WIND_SLOW[0] <= s["wind"] <= P3.WIND_FAST[1]          # a moving vehicle
    assert all(1 <= f <= s["frames"] for f in s["render_frames"])
    assert {v["name"] for v in s["views"]} == {f"{n}_{d}" for n in ("r", "qL", "qR") for d in ("near", "far")}
    assert 1 <= len(s["pipes"]) <= 2
    for p in s["pipes"]:
        assert p["dir"][1] == -1.0 and p["dir"][2] <= 0.0             # backwards, level or down
        assert 0.0 < p["z"] < s["vehicle"]["bumper_z"]                # under the bumper
    assert s["domain"]["res"] <= P3.MAX_RES
    assert s["render"]["volume_biased"] is False


def test_soot_kind_and_class_overrides():
    s = P3.draw_sim_spec(0, 1, soot="twostroke_bluewhite", vehicle_class="van", wind=4.0)
    assert s["soot"]["kind"] == "twostroke_bluewhite" and s["soot"]["polarity"] == "light"
    assert s["vehicle_class"] == "van" and s["wind"] == 4.0


def test_load_render_channels_premultiplied_and_despeckled(tmp_path):
    import cv2
    rng = np.random.default_rng(0)
    h, w = 64, 80
    a = np.clip(0.3 + rng.normal(0.0, 0.1, (h, w)), 0.0, 1.0)            # speckled alpha
    rgba = np.zeros((h, w, 4), np.float64)
    rgba[..., 0], rgba[..., 1], rgba[..., 2], rgba[..., 3] = 0.6, 0.2, 0.9, a   # R sky, G road, B sun (straight)
    png = tmp_path / "r.png"
    cv2.imwrite(str(png), np.round(rgba[..., [2, 1, 0, 3]] * 65535).astype(np.uint16))  # OpenCV writes BGRA
    light, alpha = P3.load_render(png, denoise_sigma=0)
    assert alpha == pytest.approx(a, abs=1e-4)
    assert light[..., 0] == pytest.approx(0.6 * a, abs=1e-4)                # sky, premultiplied
    assert light[..., 1] == pytest.approx(0.2 * a, abs=1e-4)
    assert light[..., 2] == pytest.approx(0.9 * a, abs=1e-4)
    light_d, alpha_d = P3.load_render(png)
    inner = (slice(8, -8), slice(8, -8))
    assert float(alpha_d[inner].std()) < 0.4 * float(alpha[inner].std())     # the speckle is gone
    assert float(alpha_d[inner].mean()) == pytest.approx(float(alpha[inner].mean()), abs=0.01)
    # the smoke's colour is kept: premultiplied light over alpha stays the straight colour
    assert (light_d[..., 2] / alpha_d)[inner] == pytest.approx(0.9, abs=1e-3)


def test_opacity_gain_reaches_the_target_and_keeps_colour():
    yy, xx = np.mgrid[0:100, 0:100].astype(np.float32)
    a = (0.8 * np.exp(-((xx - 50) ** 2 + (yy - 50) ** 2) / (2 * 15.0 ** 2))).astype(np.float32)
    k = P3.opacity_gain(a, 0.45)
    assert 1.0 < k < 4.0
    light = np.stack([a * 0.2, a * 0.5, a * 0.8], axis=-1)
    lk, ak = P3.apply_gain(light, a, k)
    vis = ak >= 0.10
    assert float(ak[vis].mean()) == pytest.approx(0.45, abs=0.01)
    assert float(ak.max()) <= 1.0 and np.all(ak >= a - 1e-6)                   # denser everywhere, never above 1
    assert (lk[..., 2][vis] / ak[vis]) == pytest.approx(0.8, abs=1e-4)          # the colour is kept
    assert P3.opacity_gain(a, 0.01) == pytest.approx(0.35)                      # clamped
    assert P3.opacity_gain(np.zeros((4, 4), np.float32), 0.4) == 1.0


def test_plus10_grows_and_clamps():
    assert K.plus10((100, 100, 200, 150), (400, 600)) == (90, 95, 210, 155)
    assert K.plus10((0, 0, 100, 100), (90, 90)) == (0, 0, 90, 90)


def test_best_region_picks_the_most_core():
    core = np.zeros((100, 100), bool)
    core[60:90, 60:90] = True
    boxes = {"0.4": [[0, 0, 50, 50], [50, 50, 100, 100]], "0.6": [[55, 55, 80, 80]]}
    assert K.best_region(boxes, core) == ([50, 50, 100, 100], "0.4")
    assert K.best_region({}, core) is None


def test_crop_upscale_and_tile():
    assert P3.crop_upscale((0, 0, 128, 128)) == pytest.approx(2.0)
    frame = np.zeros((300, 400, 3), np.uint8)
    frame[50:150, 100:300] = 200
    t = P3.tile_of(frame, (100, 50, 300, 150))
    assert t.shape == (256, 256, 3) and int(t.min()) == 200


# --------------------------------------------------------------------------- #
# the blind kit
# --------------------------------------------------------------------------- #

def _fake_out(tmp_path, n=6):
    import json

    import cv2
    out = tmp_path / "r6"
    fakes, reals = [], []
    for kind, rows in (("fakes", fakes), ("reals", reals)):
        for sub in ("tiles", "frames"):
            (out / kind / sub).mkdir(parents=True)
        for i in range(n):
            iid = f"{kind[0]}{i:03d}"
            tile = np.full((256, 256, 3), 10 * i + (100 if kind == "fakes" else 0), np.uint8)
            cv2.imwrite(str(out / kind / "tiles" / f"{iid}.png"), tile)
            cv2.imwrite(str(out / kind / "frames" / f"{iid}.jpg"), np.full((90, 160, 3), 50, np.uint8))
            if kind == "fakes":
                rows.append({"id": iid, "sim_id": f"s{i % 3:03d}", "render": "x.png",
                             "spec_soot": {"kind": "diesel_black"}, "crop": [0, 0, 10, 10], "crop_upscale": 1.0,
                             "vehicle": {"view": "r", "vehicle_type": "car", "key": f"k{i}", "group": f"g{i}"}})
            else:
                rows.append({"id": iid, "ref": f"s2:s_{i}", "source": "src", "family": "other",
                             "crop": [0, 0, 10, 10], "crop_from": "dbnet_region@0.4", "crop_upscale": 1.0})
    (out / "fakes" / "fakes.json").write_text(json.dumps({"fakes": fakes}))
    (out / "reals" / "reals.json").write_text(json.dumps({"reals": reals}))
    return out


def test_kit_is_blind_shuffled_and_keyed_outside(tmp_path):
    import json
    out = _fake_out(tmp_path)
    key = K.cmd_kit(out, seed=5)
    kit = out / "pilot_kit"
    ids = [f"t{k:03d}" for k in range(1, 13)]
    assert sorted(key) == ids
    for sub, ext in (("tiles", "png"), ("frames", "jpg"), ("panels", "jpg")):
        assert sorted(p.stem for p in (kit / sub).glob(f"*.{ext}")) == ids
    assert not list(kit.rglob("*key*"))                                   # the key is outside the kit
    doc = json.loads((out / "_key" / "pilot_key.json").read_text())
    assert doc["counts"] == {"fake": 6, "real": 6} and doc["gate"]["real_or_fake"] == "diagnostic only"
    tmpl = json.loads((kit / "answers_template.json").read_text())
    assert sorted(tmpl) == ids and set(tmpl["t001"]) == {"real_or_fake", "realism", "placement", "shape", "note"}
    readme = (kit / "README.md").read_text()
    assert "tube" in readme and "inkblot" in readme and "fake" in readme
    # shuffled (not fakes-then-reals) and reproducible
    kinds = [key[t]["kind"] for t in ids]
    assert kinds != ["fake"] * 6 + ["real"] * 6
    assert K.cmd_kit(out, seed=5) == key


def test_owner_preview_spreads_sims(tmp_path):
    import json

    import cv2
    out = _fake_out(tmp_path)
    p = K.cmd_owner_preview(out, n=4, seed=1)
    img = cv2.imread(str(p))
    assert img is not None and img.shape[1] == 4 * 640 + 3 * 8
    sims = json.loads((out / "_key" / "owner_preview_key.json").read_text())["sims"]
    assert len(set(sims[:3])) == 3                                        # distinct sims first


# --------------------------------------------------------------------------- #
# sims: disk and memory
# --------------------------------------------------------------------------- #

def test_prune_cache_keeps_the_frames_a_forward_step_reads(tmp_path):
    from mlcore.training import plume3d_blender as B
    for sub in ("data", "noise", "config"):
        (tmp_path / sub).mkdir()
    for f in range(1, 8):
        (tmp_path / "data" / f"fluid_data_{f:04d}.vdb").write_bytes(b"x" * 100)
        (tmp_path / "noise" / f"fluid_noise_{f:04d}.vdb").write_bytes(b"x" * 10)
        (tmp_path / "config" / f"config_{f:04d}.uni").write_bytes(b"c")
    freed = B.prune_cache(str(tmp_path), 6)                   # at frame 7: keep 6 and 7
    assert freed == 5 * 110
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == ["fluid_data_0006.vdb", "fluid_data_0007.vdb"]
    assert len(list((tmp_path / "noise").iterdir())) == 2
    assert len(list((tmp_path / "config").iterdir())) == 7   # config is kept
    assert B.dir_mb(str(tmp_path)) == pytest.approx((2 * 110 + 7) / 1e6)
    assert B.prune_cache(str(tmp_path / "missing"), 3) == 0


def _fake_blender(tmp_path, body):
    import stat
    import sys
    exe = tmp_path / "fake_blender"
    exe.write_text(f"#!{sys.executable}\n" + body)
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return str(exe)


_FAKE_OK = """
import json, os, sys
a = sys.argv
assert a[a.index("-t") + 1] == "3"
spec = json.load(open(a[a.index("--spec") + 1]))
cache = a[a.index("--cache") + 1]
os.makedirs(cache, exist_ok=True)
open(os.path.join(cache, "fluid_data_0001.vdb"), "w").write("x")
out = a[a.index("--out") + 1]
json.dump({"spec": spec, "renders": [], "timing": {"total_s": 0.1}},
          open(os.path.join(out, spec["sim_id"] + "_renders.json"), "w"))
"""


def test_run_sim_caps_threads_records_memory_and_drops_the_cache(tmp_path):
    import json
    out = tmp_path / "r6"
    (out / "specs").mkdir(parents=True)
    spec = {"sim_id": "s000", "x": 1}
    (out / "specs" / "s000.json").write_text(json.dumps(spec))
    exe = _fake_blender(tmp_path, _FAKE_OK)
    doc = K.run_sim(out / "specs" / "s000.json", out, exe, out / "_simcache", threads=3, min_free_gb=0.0)
    assert doc["timing"]["threads"] == 3 and "peak_rss_mb" in doc["timing"]
    assert not (out / "_simcache" / "_cache_s000").exists()
    # a finished sim of the same spec is not run again
    assert K.run_sim(out / "specs" / "s000.json", out, "/nonexistent", out / "_simcache", min_free_gb=0.0) == \
        json.loads((out / "sims" / "s000" / "s000_renders.json").read_text())


def test_run_sim_stops_a_sim_past_the_memory_cap(tmp_path, monkeypatch):
    import json
    import time
    out = tmp_path / "r6"
    (out / "specs").mkdir(parents=True)
    (out / "specs" / "s001.json").write_text(json.dumps({"sim_id": "s001"}))
    exe = _fake_blender(tmp_path, "import time\nblob = bytearray(64 * 1024 * 1024)\ntime.sleep(30)\n")
    monkeypatch.setattr(K, "WATCH_S", 0.2)
    t0 = time.time()
    with pytest.raises(RuntimeError, match="memory"):
        K.run_sim(out / "specs" / "s001.json", out, exe, out / "_simcache", mem_cap_gb=0.01, min_free_gb=0.0)
    assert time.time() - t0 < 20


def test_run_sim_stops_at_the_disk_floor(tmp_path, monkeypatch):
    import json
    out = tmp_path / "r6"
    (out / "specs").mkdir(parents=True)
    (out / "specs" / "s002.json").write_text(json.dumps({"sim_id": "s002"}))
    with pytest.raises(SystemExit, match="free disk"):
        K.run_sim(out / "specs" / "s002.json", out, "/nonexistent", out / "_simcache", min_free_gb=1e9)
    exe = _fake_blender(tmp_path, "import time\ntime.sleep(30)\n")
    monkeypatch.setattr(K, "WATCH_S", 0.2)
    calls = iter([100.0] + [0.0] * 1000)                        # fine at the start, then the disk fills
    monkeypatch.setattr(K, "free_gb", lambda _p: next(calls))
    with pytest.raises(SystemExit, match="stopped: free disk"):
        K.run_sim(out / "specs" / "s002.json", out, exe, out / "_simcache", min_free_gb=5.0)


# --------------------------------------------------------------------------- #
# round 6b: render-time density, channel-share despeckle, quality rules
# --------------------------------------------------------------------------- #

def _gauss_tau(peak, s=20.0, hw=(120, 160)):
    yy, xx = np.mgrid[0:hw[0], 0:hw[1]].astype(np.float64)
    return peak * np.exp(-((xx - hw[1] / 2) ** 2 + (yy - hw[0] / 2) ** 2) / (2 * s * s))


@pytest.mark.parametrize("peak", [0.2, 2.0, 12.0])
def test_density_factor_hits_the_target_without_saturating(peak):
    from mlcore.training import plume3d_blender as B
    a = 1.0 - np.exp(-_gauss_tau(peak))
    c = B.density_factor(a, target=0.42, sat_max=0.10)
    mean_vis, sat = B._vis_stats(np.clip(a, 0.0, 1.0 - 1e-5), c)
    assert sat <= 0.10 + 1e-6
    assert mean_vis == pytest.approx(0.42, abs=0.01) or sat == pytest.approx(0.10, abs=0.01)


def test_density_factor_without_smoke_is_one():
    from mlcore.training import plume3d_blender as B
    assert B.density_factor(np.zeros((40, 40))) == 1.0


def test_despeckle_filters_the_shares_wider_and_keeps_the_total():
    rng = np.random.default_rng(0)
    a = np.full((64, 64), 0.6, np.float32)
    share = np.array([0.5, 0.3, 0.2], np.float32)
    tot = np.full((64, 64), 0.6, np.float32) * (1.0 + 0.05 * rng.standard_normal((64, 64)).astype(np.float32))
    noisy = share[None, None, :] + 0.08 * rng.standard_normal((64, 64, 3)).astype(np.float32)
    noisy = np.clip(noisy, 0.01, None)
    noisy /= noisy.sum(-1, keepdims=True)
    light = noisy * tot[..., None]
    old, _ = P3.despeckle(light, a, 1.6, 0.0)
    new, a_new = P3.despeckle(light, a, 1.6, 4.5)
    s_old = old / old.sum(-1, keepdims=True)
    s_new = new / new.sum(-1, keepdims=True)
    inner = (slice(12, -12), slice(12, -12))
    assert s_new[inner].std(axis=(0, 1)).max() < 0.5 * s_old[inner].std(axis=(0, 1)).max()   # chroma noise down
    assert np.allclose(new.sum(-1), old.sum(-1), atol=1e-5)                                    # total light as before
    assert np.allclose(a_new, a, atol=1e-6)


def test_despeckle_keeps_a_flat_plume_exact():
    a = np.full((32, 32), 0.5, np.float32)
    light = np.broadcast_to(np.array([0.2, 0.2, 0.1], np.float32), (32, 32, 3)).copy()
    out, a_out = P3.despeckle(light, a)
    assert np.allclose(out, light, atol=1e-5) and np.allclose(a_out, a, atol=1e-6)


def test_saturation_cap_limits_the_saturated_share():
    a = (1.0 - np.exp(-_gauss_tau(3.0))).astype(np.float32)
    k = P3.saturation_cap(a, 0.15)
    _l, ak = P3.apply_gain(np.zeros(a.shape + (3,), np.float32), a, k)
    assert P3.saturated_share(ak) <= 0.15 + 1e-3
    _l, ak2 = P3.apply_gain(np.zeros(a.shape + (3,), np.float32), a, k * 1.2)
    assert P3.saturated_share(ak2) > 0.15


def test_structure_stats_tell_a_textured_plume_from_a_smooth_one():
    import cv2
    smooth = _gauss_tau(0.9, 50.0, (256, 256))                # a smooth round blob, peak alpha 0.9
    rng = np.random.default_rng(1)
    tex = cv2.GaussianBlur(rng.random((256, 256)).astype(np.float32), (0, 0), 3.0)
    textured = np.clip(smooth * (0.6 + 1.6 * (tex - tex.mean()) / tex.std() * 0.25), 0, 1)
    s0, s1 = P3.structure_stats(smooth.astype(np.float32)), P3.structure_stats(textured.astype(np.float32))
    assert s0["core_bandpass"] < 0.011 < s1["core_bandpass"]
    assert s0["solidity"] > 0.95


def test_polygon_iou_finds_a_rear_face_shaped_plume():
    a = np.zeros((200, 300), np.float32)
    a[60:140, 100:200] = 0.8
    face = [(100, 60), (200, 60), (200, 140), (100, 140)]
    assert P3.polygon_iou(a, face) > 0.9
    assert P3.polygon_iou(a, [(0, 0), (50, 0), (50, 40), (0, 40)]) == 0.0


def test_lift_stats_against_the_bumper_line():
    vis = np.zeros((300, 400), bool)
    vis[190:260, 120:220] = True          # 10 px above the line at 200, the rest below
    st = P3.lift_stats(vis, (100.0, 100.0, 160.0, 100.0), 200.0)
    assert st["rise"] == pytest.approx(0.10) and st["below_share"] > 0.8 and st["extent"] == pytest.approx(0.70)


def test_dispersion_tells_a_fan_from_a_column():
    yy, xx = np.mgrid[0:300, 0:300]
    fan = (yy > 50) & (np.abs(xx - 150) < 5 + 0.5 * (yy - 50))
    column = (yy > 50) & (np.abs(xx - 150) < 20)
    assert P3.dispersion(fan, (150, 50), (0, 1)) > 2.0
    assert P3.dispersion(column, (150, 50), (0, 1)) == pytest.approx(1.0, abs=0.1)


def test_frame_side():
    box = (100.0, 0.0, 90.0, 50.0)
    assert [P3.frame_side(x, box) for x in (110, 145, 180)] == ["left", "centre", "right"]


def test_grain_sigma_sees_coarse_noise():
    import cv2
    rng = np.random.default_rng(3)
    white = 128 + 8 * rng.standard_normal((240, 320)).astype(np.float32)
    coarse = 128 + 30 * cv2.GaussianBlur(rng.standard_normal((240, 320)).astype(np.float32), (0, 0), 0.6)
    assert P3.grain_sigma(white) < 0.1 < P3.grain_sigma(coarse)
    assert P3.grain_sigma(np.full((64, 64), 100, np.float32)) == 0.0


def test_composite_grain_keeps_the_noise_level():
    rng = np.random.default_rng(4)
    frame = np.full((120, 160, 3), 120, np.uint8)
    a = np.full((120, 160), 0.99, np.float32)
    smoke = np.full((120, 160, 3), 0.2 * 0.99, np.float32)
    for g in (0.0, 0.6):
        out, _ = P3.composite(frame, a, smoke, (0, 0), blur=0.0, motion=None, noise=6.0, rng=rng, grain=g)
        assert P3.noise_sigma(out[..., 1].astype(np.float32)) == pytest.approx(6.0, rel=0.3)


def _q(**kw):
    q = {"crop_upscale": 1.5, "mean_abs_dL": 12.0, "saturated_share": 0.05, "rear_face_iou": 0.1, "flank_min": 0.0,
         "core_bandpass": 0.02, "below_share": 0.6, "rise": 0.5}
    q.update(kw)
    return q


@pytest.mark.parametrize("kw,pol,rule", [
    ({}, "dark", None),
    ({"crop_upscale": 2.6}, "dark", "upscale"),
    ({"mean_abs_dL": 9.0}, "light", "faint"),
    ({"mean_abs_dL": 9.0}, "dark", None),
    ({"mean_abs_dL": 6.5}, "dark", "faint"),
    ({"saturated_share": 0.2}, "dark", "saturated"),
    ({"rear_face_iou": 0.25}, "dark", "wake_rectangle"),
    ({"flank_min": 0.6}, "dark", "aura"),
    ({"core_bandpass": 0.009}, "dark", "no_structure"),
    ({"rise": 0.2}, "dark", None),                 # the 2D lift is a diagnostic since r6c
    ({"lift3d_p90": -0.5}, "dark", "no_lift3d"),
    ({"lift3d_p90": -0.5}, "light", None),         # the 3D lift rule is for diesel (dark) smoke
    ({"lift3d_p90": None}, "dark", None),          # renders without a height profile (before r6c)
])
def test_quality_rules(kw, pol, rule):
    fails = K.quality_fails(_q(**kw), pol)
    assert fails == ([rule] if rule else [])


def test_lift3d_from_the_render_profile():
    rec = {"spec": {"pipes": [{"z": 0.3}, {"z": 0.25}]},
           "height_profile": {"trail": {"centroid_z": 0.9, "p90_z": 1.6}}}
    got = K.lift3d(rec)
    assert got["lift3d_p90"] == pytest.approx(1.35) and got["lift3d_centroid"] == pytest.approx(0.65)
    assert K.lift3d({"spec": {"pipes": [{"z": 0.3}]}}) == {"lift3d_centroid": None, "lift3d_p90": None}


def test_filter_stats_counts_first_and_any_failures():
    rejects = [{"reject": "stats:width_over_box"}, {"reject": "q:faint", "quality_fails": ["faint", "no_lift3d"]},
               {"reject": "halo_far(0.30,0.40)"}, {"reject": "q:aura", "quality_fails": ["aura"]}]
    rows = [{"quality_fails": []}]
    fs = K.filter_stats(rejects, rows)
    assert fs["attempts"] == 5 and fs["accepted"] == 1 and fs["quality_reached"] == 3
    assert fs["by_first_rule"]["halo_far"] == 1 and fs["by_first_rule"]["q:faint"] == 1
    assert fs["quality_any"]["no_lift3d"] == 1 and fs["quality_any"]["upscale"] == 0


# --------------------------------------------------------------------------- #
# round 6c: diesel physics profile, height profile, mask quality, kit allow-list
# --------------------------------------------------------------------------- #

def test_r6b_profile_reproduces_the_old_draw_and_r6c_changes_diesel_albedo_only():
    for i, soot in enumerate(("diesel_black", "diesel_grey", "twostroke_bluewhite")):
        old = P3.draw_sim_spec(i, 5, soot=soot, profile="r6b")
        new = P3.draw_sim_spec(i, 5, soot=soot, profile="r6c")
        h2 = P3.draw_sim_spec(i, 5, soot=soot, profile="r6c_h2")
        assert old["wind"] == new["wind"] == h2["wind"] and old["views"] == new["views"]   # paired: the same draw
        strip = lambda d: {k: v for k, v in d.items() if k not in ("profile", "soot")}  # noqa: E731
        if soot == "twostroke_bluewhite":
            assert {k: v for k, v in old.items() if k != "profile"} == {k: v for k, v in new.items() if k != "profile"}
            assert strip(h2) == strip(old)
            continue
        lo, hi = P3.R6C_ALBEDO[soot]
        assert lo <= new["soot"]["albedo"] <= hi and new["soot"]["albedo"] > old["soot"]["albedo"]
        assert new["soot"]["tint"] == old["soot"]["tint"]
        assert strip(new) == strip(old)                     # r6c: the physics are r6b's
        assert h2["soot"] == new["soot"]                    # r6c_h2 (rejected): the same albedo, and the physics
        assert h2["temperature"] > old["temperature"] and h2["beta"] > old["beta"]
        assert h2["vorticity"] > old["vorticity"] and h2["pipes"][0]["radius"] > old["pipes"][0]["radius"]
        assert h2["domain"]["height"] == pytest.approx(old["domain"]["height"] + P3.R6C_EXTRA_HEIGHT)
        if old["puff"] is not None:
            assert h2["puff"] is not None


def test_r6c_h2_diesel_puffs_more_often():
    n = 200
    puffs = sum(P3.draw_sim_spec(i, 9, soot="diesel_black", profile="r6c_h2")["puff"] is not None for i in range(n))
    assert puffs / n == pytest.approx(P3.R6C_PUFF_P, abs=0.07)


def test_height_profile_centroid_and_percentiles():
    from mlcore.training import plume3d_blender as B
    nz, ny, nx = 20, 10, 4
    d = np.zeros((nz, ny, nx))
    d[2, 0:5, :] = 1.0                 # behind the rear face (y < 5): a layer at z cell 2
    d[10, 0:5, :] = 1.0                # and one at cell 10, as much
    d[15, 6:, :] = 5.0                 # ahead of the rear face: not in the trail
    z_edges = np.linspace(0.0, 2.0, nz + 1)
    y_c = np.arange(ny) + 0.5
    hp = B.height_profile(d, z_edges, y_c, rear_y=5.0, trail_m=6.0)
    assert hp["trail"]["centroid_z"] == pytest.approx(0.5 * (0.25 + 1.05))
    assert hp["trail"]["p90_z"] == pytest.approx(1.08, abs=0.02)
    assert hp["all"]["centroid_z"] > hp["trail"]["centroid_z"]
    assert sum(hp["trail"]["profile"]) == pytest.approx(1.0, abs=1e-3)


def test_mask_quality_flags_a_mask_cut_mid_body():
    box = (100.0, 50.0, 100.0, 80.0)
    whole = np.zeros((200, 300), np.uint8)
    whole[52:130, 104:198] = 255
    q = K.mask_quality(whole, box)
    assert q["fill"] > 0.85 and q["straight_edge"] < 0.1 and K.mask_ok(q)
    half = np.zeros((200, 300), np.uint8)
    half[52:130, 104:150] = 255        # stops halfway across the body with a straight edge
    q = K.mask_quality(half, box)
    assert q["straight_edge"] > 0.9 and not K.mask_ok(q)
    sliver = np.zeros((200, 300), np.uint8)
    sliver[100:130, 104:198] = 255     # the bumper only
    assert not K.mask_ok(K.mask_quality(sliver, box))


def test_allow_list_formats_and_seeded_sample(tmp_path):
    (tmp_path / "a.json").write_text('{"pass": ["f002", "f001"]}')
    (tmp_path / "b.txt").write_text("f003\n# comment\nf004\n")
    assert K.load_allow(tmp_path / "a.json") == ["f002", "f001"]
    assert K.load_allow(tmp_path / "b.txt") == ["f003", "f004"]
    assert K.load_allow("f1, f2") == ["f1", "f2"] and K.load_allow(None) is None
    ids = [f"f{i:03d}" for i in range(120)]
    s1, s2 = K.sample_fakes(ids, 40, 7), K.sample_fakes(list(reversed(ids)), 40, 7)
    assert s1 == s2 and len(s1) == 40 and len(set(s1)) == 40
    assert K.sample_fakes(ids, 40, 8) != s1 and K.sample_fakes(ids[:30], 40, 7) == sorted(ids[:30])


def test_kit_takes_an_allow_list_and_a_sample(tmp_path):
    import cv2
    import json as _json
    out = tmp_path
    for kind, ids in (("fakes", [f"f{i:03d}" for i in range(10)]), ("reals", [f"r{i:03d}" for i in range(4)])):
        for sub in ("tiles", "frames"):
            (out / kind / sub).mkdir(parents=True)
        for i in ids:
            cv2.imwrite(str(out / kind / "tiles" / f"{i}.png"), np.zeros((256, 256, 3), np.uint8))
            cv2.imwrite(str(out / kind / "frames" / f"{i}.jpg"), np.zeros((120, 160, 3), np.uint8))
    fakes = [{"id": f"f{i:03d}", "sim_id": "s000", "render": "x.png", "spec_soot": {"kind": "diesel_black"},
              "vehicle": {"view": "r", "vehicle_type": "car", "key": "k", "group": "g"}, "crop": [0, 0, 1, 1],
              "crop_upscale": 1.0} for i in range(10)]
    reals = [{"id": f"r{i:03d}", "ref": "x", "source": "y", "crop": [0, 0, 1, 1], "crop_from": "z",
              "crop_upscale": 1.0} for i in range(4)]
    (out / "fakes" / "fakes.json").write_text(_json.dumps({"fakes": fakes}))
    (out / "reals" / "reals.json").write_text(_json.dumps({"reals": reals}))
    allow = ["f001", "f003", "f005", "f007", "f009"]
    key = K.cmd_kit(out, 1, allow=allow, n_fakes=3, sample_seed=11, name="gate_kit", key_name="gate_key.json")
    got = sorted(v["id"] for v in key.values() if v["kind"] == "fake")
    assert got == K.sample_fakes(allow, 3, 11) and set(got) <= set(allow)
    assert sum(v["kind"] == "real" for v in key.values()) == 4
    assert (out / "gate_kit" / "tiles").is_dir() and (out / "_key" / "gate_key.json").is_file()
    with pytest.raises(ValueError):
        K.cmd_kit(out, 1, allow=["f999"])


def test_fakes_spread_over_a_sims_renders_and_sources():
    from collections import Counter
    a = {"sim_id": "s000", "view_name": "r_near", "frame": 53}
    b = {"sim_id": "s000", "view_name": "r_near", "frame": 69}
    c = {"sim_id": "s001", "view_name": "r_near", "frame": 53}
    v1, v2, v3 = {"group": "g1"}, {"group": "g2"}, {"group": "g3"}
    uses: Counter = Counter()

    def use(r, v):
        for k in K._use_keys(r, v):
            uses[k] += 1

    def first(v):
        return min((a, b, c), key=lambda r: K._spread_key(r, v, uses))

    use(a, v1)
    assert first(v2) is c                    # the least-used sim first
    use(c, v2)
    assert first(v3) is b                    # both sims used once: s000's unused render, not a again
    assert K._spread_key(b, v1, uses) > K._spread_key(b, v3, uses)   # a source video not yet on the sim
    assert K.SIM_CAP == 6


def test_load_renders_reads_only_the_batch(tmp_path):
    import json as _json
    for sid in ("s000", "s001", "s014"):
        d = tmp_path / "sims" / sid
        d.mkdir(parents=True)
        (d / f"{sid}_renders.json").write_text(_json.dumps(
            {"spec": {"sim_id": sid}, "renders": [{"file": "a.png", "near_file": "a_near.png", "sim_id": sid}]}))
    assert {r["sim_id"] for r in K.load_renders(tmp_path)} == {"s000", "s001", "s014"}
    assert {r["sim_id"] for r in K.load_renders(tmp_path, ["s000", "s001"])} == {"s000", "s001"}


# --------------------------------------------------------------------------- #
# fakes: a later batch beside the first (id offset, own manifest, exclusions, cap, no overwrite)
# --------------------------------------------------------------------------- #

def _batch_scene(tmp_path, monkeypatch, n_vehicles=4, sims=("s000", "s001"), renders=(("r_near", 10), ("r_far", 20)),
                 reject=None):
    """An ``--out`` with *n_vehicles* vehicles (each its own source video) and the sims' renders, every rule but the
    cap and the exclusions stubbed: ``make_fake`` accepts each candidate (unless *reject* says so) and logs the
    candidates it is given (``tried``: per vehicle, the render combos in the order tried)."""
    import json as _json

    import cv2
    out = tmp_path / "r6"
    (out / "masks").mkdir(parents=True)
    vehicles, masks = [], {}
    for i in range(n_vehicles):
        vid = f"v{i}"
        cv2.imwrite(str(out / "masks" / f"{vid}.png"), np.full((30, 40), 255, np.uint8))
        cv2.imwrite(str(out / "masks" / f"{vid}.jpg"), np.full((30, 40, 3), 90, np.uint8))
        masks[vid] = str(out / "masks" / f"{vid}.png")
        vehicles.append({"vid": vid, "group": f"g{i}", "path": str(out / "masks" / f"{vid}.jpg"), "view": "r",
                         "vehicle_type": "car", "box": [5, 5, 20, 15], "shape": [30, 40]})
    (out / "vehicles.json").write_text(_json.dumps({"vehicles": vehicles, "masks": masks}))
    recs = [{"file": f"{sid}_{view}_f{fr:03d}.png", "near_file": f"{sid}_{view}_f{fr:03d}_near.png", "sim_id": sid,
             "view_name": view, "frame": fr, "t_s": fr / 24.0,
             "spec": {"soot": {"kind": "diesel_black"}, "wind": 2.0, "puff": False}}
            for sid in sims for view, fr in renders]
    tried: dict = {}

    def make_fake(v, mask, rec, rng, ranges, frame=None):
        tried.setdefault(v["vid"], []).append((rec["sim_id"], rec["view_name"], rec["frame"]))
        info = {"render": rec["file"], "render_near": rec["near_file"], "sim_id": rec["sim_id"]}
        if reject is not None and reject(v, rec):
            return None, {**info, "reject": "stub"}
        return {"frame_jpg": b"jpg:" + rec["file"].encode(), "tile": np.full((8, 8, 3), 7, np.uint8),
                "alpha": np.full((30, 40), 0.5, np.float32)}, info

    monkeypatch.setattr(K, "load_renders", lambda o, only=None: [dict(r) for r in recs
                                                                  if only is None or r["sim_id"] in only])
    monkeypatch.setattr(K, "kit_ranges", lambda p: {"width_over_box": (0.0, 1.0)})
    monkeypatch.setattr(K, "_render_ok_for", lambda r, v: True)
    monkeypatch.setattr(K, "_check_disk", lambda *a, **k: None)
    monkeypatch.setattr(K, "make_fake", make_fake)
    return out, tried


def _tree(d):
    return sorted(str(p.relative_to(d)) for p in d.rglob("*")) if d.exists() else []


def test_fakes_defaults_keep_the_old_ids_and_manifest(tmp_path, monkeypatch):
    import json as _json
    out, _ = _batch_scene(tmp_path / "a", monkeypatch)
    assert K.main(["fakes", "--out", str(out), "--n", "3", "--seed", "4", "--real-stats", str(tmp_path / "x")]) == 0
    doc = _json.loads((out / "fakes" / "fakes.json").read_text())
    assert [f["id"] for f in doc["fakes"]] == ["f000", "f001", "f002"]
    assert _tree(out / "fakes") == sorted(["alpha", "frames", "tiles", "fakes.json"]
                                          + [f"{s}/f00{i}.{e}" for s, e in (("alpha", "png"), ("frames", "jpg"),
                                                                            ("tiles", "png")) for i in range(3)])
    assert doc["sim_cap"] == K.SIM_CAP and doc["id_offset"] == 0 and doc["exclude_from"] == []
    # the explicit defaults give the same fakes, byte for byte
    out2, _ = _batch_scene(tmp_path / "b", monkeypatch)
    K.cmd_fakes(out2, 3, 4, tmp_path / "x", sim_cap=K.SIM_CAP, id_offset=0, fakes_json="fakes.json", exclude_from=())
    doc2 = _json.loads((out2 / "fakes" / "fakes.json").read_text())
    strip = [{k: v for k, v in f.items() if k not in ("vehicle", "mask")} for f in doc["fakes"]]
    assert strip == [{k: v for k, v in f.items() if k not in ("vehicle", "mask")} for f in doc2["fakes"]]
    for p in (out / "fakes").rglob("f0*"):
        assert p.read_bytes() == (out2 / "fakes" / p.relative_to(out / "fakes")).read_bytes()


def test_fakes_id_offset_names_the_files_and_ids(tmp_path, monkeypatch):
    import json as _json
    out, _ = _batch_scene(tmp_path, monkeypatch)
    rows = K.cmd_fakes(out, 3, 4, tmp_path / "x", id_offset=83, fakes_json="fakes_b2.json")
    assert [r["id"] for r in rows] == ["f083", "f084", "f085"]
    assert sorted(p.name for p in (out / "fakes" / "frames").iterdir()) == ["f083.jpg", "f084.jpg", "f085.jpg"]
    assert (out / "fakes" / "tiles" / "f085.png").is_file() and (out / "fakes" / "alpha" / "f083.png").is_file()
    assert not (out / "fakes" / "fakes.json").exists()
    doc = _json.loads((out / "fakes" / "fakes_b2.json").read_text())
    assert [f["id"] for f in doc["fakes"]] == ["f083", "f084", "f085"] and doc["id_offset"] == 83
    with pytest.raises(ValueError):
        K.cmd_fakes(out, 3, 4, tmp_path / "x", id_offset=90, fakes_json="../fakes_b3.json")


def test_fakes_sim_cap_is_honoured(tmp_path, monkeypatch):
    import json as _json
    from collections import Counter
    out, _ = _batch_scene(tmp_path, monkeypatch, n_vehicles=7)
    rows = K.cmd_fakes(out, 7, 4, tmp_path / "x", sim_cap=2)
    assert Counter(r["sim_id"] for r in rows) == {"s000": 2, "s001": 2}
    doc = _json.loads((out / "fakes" / "fakes.json").read_text())
    assert doc["sim_cap"] == 2 and doc["sim_uses"] == {"s000": 2, "s001": 2}
    assert [r["reject"] for r in doc["rejects"]] == ["no_render_for_view"] * 3


def test_fakes_exclude_prior_combos_and_spread_on_prior_uses_but_cap_on_this_run(tmp_path, monkeypatch):
    import json as _json
    # (a) the exact combo: v0 on (s000, r_near, 10) was made in batch 1, so v0 cannot have it again; v1 can
    out, tried = _batch_scene(tmp_path / "a", monkeypatch, n_vehicles=2, sims=("s000",), renders=(("r_near", 10),))
    K.cmd_fakes(out, 1, 4, tmp_path / "x")
    assert (out / "fakes" / "fakes.json").is_file()
    rows = K.cmd_fakes(out, 2, 4, tmp_path / "x", id_offset=1, fakes_json="fakes_b2.json",
                       exclude_from=[out / "fakes" / "fakes.json"])
    assert [(r["id"], r["vehicle"]["vid"]) for r in rows] == [("f001", "v1")]
    doc = _json.loads((out / "fakes" / "fakes_b2.json").read_text())
    assert doc["rejects"][0] == {"vid": "v0", "reject": "no_render_for_view"} and doc["exclude_from"] == ["fakes.json"]
    # (b) the spread: batch 1 used s000's r_near render, so batch 2 tries s000's other render first, whatever the seed
    # (without the earlier manifest the seeded order puts r_near first for some seeds)
    firsts = {True: set(), False: set()}
    for seed in range(12):
        for use_prior in (True, False):
            out, tried = _batch_scene(tmp_path / f"b{seed}{use_prior}", monkeypatch, n_vehicles=1, sims=("s000",))
            prior = out / "b1.json"
            prior.write_text(_json.dumps({"fakes": [{"sim_id": "s000", "view_name": "r_near", "frame_no": 10,
                                                     "vehicle": {"vid": "x9", "group": "g9"}}]}))
            K.cmd_fakes(out, 1, seed, tmp_path / "x", exclude_from=[prior] if use_prior else ())
            firsts[use_prior].add(tried["v0"][0])
    assert firsts[True] == {("s000", "r_far", 20)} and ("s000", "r_near", 10) in firsts[False]
    # (c) the earlier batch's uses do not count toward this run's cap: 6 prior fakes on s000, still 3 more here
    out, _ = _batch_scene(tmp_path / "c", monkeypatch, n_vehicles=3, sims=("s000",))
    prior = out / "b1.json"
    prior.write_text(_json.dumps({"fakes": [{"sim_id": "s000", "view_name": "r_near", "frame_no": 10,
                                             "vehicle": {"vid": f"x{i}", "group": f"h{i}"}} for i in range(6)]}))
    rows = K.cmd_fakes(out, 3, 4, tmp_path / "x", sim_cap=6, exclude_from=[prior])
    assert len(rows) == 3 and {r["sim_id"] for r in rows} == {"s000"}
    assert _json.loads((out / "fakes" / "fakes.json").read_text())["sim_uses"] == {"s000": 3}


def test_fakes_refuse_to_overwrite_and_write_nothing(tmp_path, monkeypatch, capsys):
    out, _ = _batch_scene(tmp_path, monkeypatch)
    (out / "fakes" / "tiles").mkdir(parents=True)
    (out / "fakes" / "tiles" / "f085.png").write_bytes(b"batch 1")         # an id this run (f083-f086) would write
    before = _tree(out / "fakes")
    with pytest.raises(FileExistsError, match="f085.png"):
        K.cmd_fakes(out, 4, 4, tmp_path / "x", id_offset=83, fakes_json="fakes_b2.json")
    assert _tree(out / "fakes") == before and (out / "fakes" / "tiles" / "f085.png").read_bytes() == b"batch 1"
    (out / "fakes" / "fakes_b2.json").write_text("{}")                     # the manifest's name taken
    before = _tree(out / "fakes")
    with pytest.raises(FileExistsError, match="fakes_b2.json"):
        K.cmd_fakes(out, 2, 4, tmp_path / "x", id_offset=90, fakes_json="fakes_b2.json")
    assert _tree(out / "fakes") == before and (out / "fakes" / "fakes_b2.json").read_text() == "{}"
    # the CLI: a clear message and a non-zero exit
    rc = K.main(["fakes", "--out", str(out), "--n", "2", "--real-stats", str(tmp_path / "x"), "--id-offset", "90",
                 "--fakes-json", "fakes_b2.json"])
    assert rc != 0 and "already exist" in capsys.readouterr().err and _tree(out / "fakes") == before
    # past the taken ids and under a free name it runs
    assert len(K.cmd_fakes(out, 2, 4, tmp_path / "x", id_offset=90, fakes_json="fakes_b3.json")) == 2


def test_kit_reads_an_alternate_manifest(tmp_path):
    import json as _json
    out = _fake_out(tmp_path)
    doc = _json.loads((out / "fakes" / "fakes.json").read_text())
    (out / "fakes" / "fakes_b2.json").write_text(_json.dumps({"fakes": doc["fakes"][3:]}))
    assert K.main(["kit", "--out", str(out), "--seed", "5", "--fakes-json", "fakes_b2.json",
                   "--kit-name", "filter_kit_b2", "--key-name", "filter_key_b2"]) == 0
    key = _json.loads((out / "_key" / "filter_key_b2.json").read_text())["items"]
    assert sorted(v["id"] for v in key.values() if v["kind"] == "fake") == ["f003", "f004", "f005"]
    assert sum(v["kind"] == "real" for v in key.values()) == 6
    assert len(list((out / "filter_kit_b2" / "tiles").iterdir())) == 9
    assert {v["id"] for v in K.cmd_kit(out, 5).values() if v["kind"] == "fake"} == {f"f{i:03d}" for i in range(6)}


# --------------------------------------------------------------------------- #
# p20 b' (T1): close-range specs, the lightgrey kind, named mixes, render variants
# --------------------------------------------------------------------------- #

FIXTURES = __import__("pathlib").Path(__file__).parent / "fixtures" / "plume3d"


def test_mid_specs_reproduce_the_stored_r6c_specs_byte_for_byte(tmp_path):
    """``range_="mid"`` (the default) and the ``r6c`` mix give r6c's specs s000-s023 (seed 2026123) exactly: three
    stored files byte for byte, and the sha256 of all 24 stored files."""
    import hashlib
    import json
    a, b = tmp_path / "a", tmp_path / "b"
    K.cmd_specs(a, 24, 2026123)
    K.cmd_specs(b, 24, 2026123, range_="mid", soot_mix="r6c")
    for sid in ("s000", "s009", "s023"):
        want = (FIXTURES / f"r6c_spec_{sid}.json").read_bytes()
        assert (a / "specs" / f"{sid}.json").read_bytes() == want
        assert (b / "specs" / f"{sid}.json").read_bytes() == want
    shas = json.loads((FIXTURES / "r6c_specs_sha256.json").read_text())["specs"]
    assert len(shas) == 24
    for name, sha in shas.items():
        assert hashlib.sha256((a / "specs" / name).read_bytes()).hexdigest() == sha, name
        assert (b / "specs" / name).read_bytes() == (a / "specs" / name).read_bytes()
    for i in (0, 5, 17):
        assert P3.draw_sim_spec(i, 2026123, range_="mid") == P3.draw_sim_spec(i, 2026123)


def test_named_soot_mixes():
    assert set(P3.SOOT_MIXES) == {"r6c", "light", "close"}
    assert P3.SOOT_MIXES["r6c"] == K.PILOT_MIX                      # the cycle r6c's specs were drawn with
    light, close = P3.SOOT_MIXES["light"], P3.SOOT_MIXES["close"]
    assert len(light) == len(close) == 8
    assert [k for k, _ in light] == ["twostroke_bluewhite", "lightgrey"] * 4
    assert [k for k, _ in close] == ["diesel_black", "lightgrey", "diesel_grey", "twostroke_bluewhite"] * 2
    for mix in (light, close):
        assert [c for _, c in mix].count("car") == 5 and [c for _, c in mix].count("van") == 3
    for kind in P3.DIESEL_KINDS:                                    # each diesel kind (and its variant) in both classes
        assert {c for k, c in close if k == kind} == {"car", "van"}
    for mix in P3.SOOT_MIXES.values():
        assert all(k in P3.SOOT_KINDS and c in P3.VEHICLE_CLASSES for k, c in mix)


def test_lightgrey_kind_is_light_polarity():
    k = P3.SOOT_KINDS["lightgrey"]
    assert k["polarity"] == "light" and tuple(k["tint"]) == (1.03, 1.0, 0.97)
    assert tuple(k["albedo"]) == (0.62, 0.82) and tuple(k["anisotropy"]) == (0.30, 0.55)
    assert tuple(k["density_scale"]) == (1.2, 3.0)
    for i in range(6):
        for range_ in ("mid", "close"):
            s = P3.draw_sim_spec(i, 3, soot="lightgrey", range_=range_)
            assert s["soot"]["polarity"] == "light" and s["soot"]["tint"] == [1.03, 1.0, 0.97]
            assert 0.62 <= s["soot"]["albedo"] <= 0.82 and 1.2 <= s["soot"]["density_scale"] <= 3.0
            assert s["soot"]["albedo"] == P3.draw_sim_spec(i, 3, soot="lightgrey", range_=range_,
                                                           profile="r6b")["soot"]["albedo"]   # not a diesel kind


@pytest.mark.parametrize("i", range(100, 116))
def test_close_views_lie_inside_their_ranges(i):
    s = P3.draw_sim_spec(i, 2026124, range_="close")
    assert s["range"] == "close"
    W = s["vehicle"]["width"]
    zp = min(p["z"] for p in s["pipes"])
    views = {v["name"]: v for v in s["views"]}
    assert set(views) == {"r_close", "qL_close", "qR_close"}
    assert -6.0 <= views["r_close"]["az"] <= 6.0
    assert 18.0 <= views["qL_close"]["az"] <= 35.0 and -35.0 <= views["qR_close"]["az"] <= -18.0
    for v in views.values():
        assert P3.CLOSE_DIST[0] <= v["dist"] <= P3.CLOSE_DIST[1] == 3.5 and P3.CLOSE_DIST[0] == 1.8
        assert P3.CLOSE_CAM_H[0] <= v["height"] <= P3.CLOSE_CAM_H[1] and P3.CLOSE_CAM_H == (0.35, 1.0)
        assert v["aim_back"] == 0.4
        assert 0.05 - 1e-3 <= v["aim_z"] - zp <= 0.25 + 1e-3
        assert 0.45 - 1e-3 <= W / v["span"] <= 0.85 + 1e-3            # the vehicle fills 45-85 % of the width
        assert 2.8 <= v["dof"]["fstop"] <= 8.0                          # depth of field on the rear face
        assert v["dof"]["focus_z"] == pytest.approx(s["vehicle"]["height"] / 2.0, abs=1e-3)
    assert (s["render"]["w"], s["render"]["h"]) == P3.CLOSE_RENDER == (960, 720)
    assert P3.CELL_M_CLOSE == 0.03 and s["domain"]["cell_m"] == 0.03
    assert P3.CLOSE_PLUME_M == 2.5


@pytest.mark.parametrize("i", range(100, 132))
def test_close_domain_keeps_the_smoke_off_the_lens(i):
    """The domain is fixed on the ground and the vehicle drives through it: its extent behind the rear face at a
    render frame is ``behind + wind t``.  At every render frame that is under the nearest camera's distance - 0.5 m
    (measured along the vehicle's axis too), at most the close plume length, and not less than 0.6 of its last-frame
    value (no render of a plume cut just behind the bumper); the emitter is inside the domain by the first one."""
    s = P3.draw_sim_spec(i, 2026124, range_="close")
    dom, wind, fps = s["domain"], s["wind"], s["fps"]
    near = min(v["dist"] for v in s["views"])
    near_axis = min(v["dist"] * math.cos(math.radians(v["az"])) for v in s["views"])
    ext = [dom["behind"] + wind * (f - 1) / fps for f in s["render_frames"]]
    assert max(ext) == pytest.approx(dom["rear_extent"], abs=0.02)
    assert max(ext) < near - 0.5 and max(ext) <= near_axis - 0.5 + 0.02
    assert max(ext) <= P3.CLOSE_PLUME_M + 0.02
    assert min(ext) >= 0.6 * max(ext) - 0.05
    assert min(ext) > max(p["radius"] for p in s["pipes"]) + 0.06
    t_last = (s["frames"] - 1) / fps
    longest = max(dom["rear_extent"] + dom["ahead"], 2 * dom["half_width"] + abs(s["crosswind"]) * t_last,
                  dom["height"])
    assert dom["res"] == min(P3.MAX_RES, math.ceil(longest / P3.CELL_M_CLOSE - 1e-6))   # cells of 0.03 m
    assert dom["half_width"] <= s["vehicle"]["width"] / 2 + P3.CLOSE_SIDE_M + P3.CLOSE_IDLE_SIDE_M + 0.01
    assert all(1 <= f <= s["frames"] for f in s["render_frames"]) and len(set(s["render_frames"])) == 3


def test_close_cells_are_0_03_m_but_in_the_rarest_draws():
    """The domain's longest side passes MAX_RES cells of 0.03 m (the cell then grows) in under 1 % of draws."""
    capped = sum(P3.draw_sim_spec(i, 2026124, range_="close")["domain"]["res"] == P3.MAX_RES for i in range(400))
    assert capped / 400 < 0.01


def test_close_wind_exit_speed_and_breeze():
    specs = [P3.draw_sim_spec(i, 2026124, range_="close") for i in range(200)]
    winds = np.array([s["wind"] for s in specs])
    assert winds.min() >= 0.0 and winds.max() <= 2.0
    assert np.mean(winds < 0.3) == pytest.approx(0.5, abs=0.1)        # idling half the time, else creeping
    assert all(2.0 <= s["exit_speed"] <= 8.0 for s in specs)           # revving
    cross = np.array([s["crosswind"] for s in specs])
    assert abs(cross.std() - 0.4) < 0.08                               # an ambient breeze


def test_close_variants_carry_albedo_tint_and_polarity():
    for i, (kind, vc) in enumerate(P3.SOOT_MIXES["close"]):
        s = P3.draw_sim_spec(100 + i, 2026124, soot=kind, vehicle_class=vc, range_="close")
        var = s["render"]["variants"]
        for v in var:
            assert {"name", "albedo", "tint", "polarity"} <= set(v)
        if kind in P3.DIESEL_KINDS:      # every diesel sim also renders the same smoke as light grey
            assert var == [{"name": "lightgrey", "albedo": 0.72, "tint": [1.03, 1.0, 0.97], "polarity": "light"}]
            assert s["soot"]["polarity"] == "dark"
        else:
            assert var == []
    assert "variants" not in P3.draw_sim_spec(0, 2026123, soot="diesel_black")["render"]   # mid: none


def test_close_draws_are_deterministic_for_seed_and_index():
    a, b = P3.draw_sim_spec(103, 2026124, range_="close"), P3.draw_sim_spec(103, 2026124, range_="close")
    assert a == b and P3.spec_sha256(a) == P3.spec_sha256(b)
    assert P3.draw_sim_spec(104, 2026124, range_="close") != a
    assert P3.draw_sim_spec(103, 7, range_="close") != a
    assert P3.draw_sim_spec(103, 2026124) != a and "range" not in P3.draw_sim_spec(103, 2026124)
    with pytest.raises(ValueError):
        P3.draw_sim_spec(0, 1, range_="far")


def test_close_profile_r6c_remaps_the_diesel_albedo_only():
    old = P3.draw_sim_spec(100, 2026124, soot="diesel_grey", range_="close", profile="r6b")
    new = P3.draw_sim_spec(100, 2026124, soot="diesel_grey", range_="close", profile="r6c")
    lo, hi = P3.R6C_ALBEDO["diesel_grey"]
    assert lo <= new["soot"]["albedo"] <= hi
    assert new["views"] == old["views"] and new["domain"] == old["domain"]
    assert new["render"]["variants"] == old["render"]["variants"]


# --------------------------------------------------------------------------- #
# p20 b' (T2): the Blender side's pure helpers (depth of field, variant material)
# --------------------------------------------------------------------------- #

def test_view_dof_focuses_on_the_rear_face_centre():
    from mlcore.training import plume3d_blender as B
    s = P3.draw_sim_spec(100, 2026124, range_="close")
    for v in s["views"]:
        d = B.view_dof(v)
        want = math.sqrt(v["dist"] ** 2 + (v["height"] - v["dof"]["focus_z"]) ** 2)
        assert d == {"use_dof": True, "focus_distance": pytest.approx(want), "aperture_fstop": v["dof"]["fstop"]}
    for v in P3.draw_sim_spec(0, 2026123)["views"]:                    # mid views: no depth of field
        assert B.view_dof(v) is None
    assert B.view_dof({"name": "x", "az": 0.0, "dist": 2.0, "height": 0.5, "dof": None}) is None


def test_variant_material_keeps_the_volume_grey_and_records_tint_and_polarity():
    """The volume's colour stays grey (the render's R/G/B are the sky / road / sun components, so a tint in the
    material would mix them); the variant's tint and polarity are recorded for the composite (relight)."""
    from mlcore.training import plume3d_blender as B
    s = P3.draw_sim_spec(100, 2026124, soot="diesel_black", range_="close")
    m = B.variant_material(s, s["render"]["variants"][0])
    assert m == {"name": "lightgrey", "albedo": 0.72, "color": (0.72, 0.72, 0.72, 1.0), "tint": [1.03, 1.0, 0.97],
                 "polarity": "light"}
    old = B.variant_material(s, {"name": "h1", "albedo": 0.3121})       # an r6c-spike variant: the spec's soot
    assert old["tint"] == s["soot"]["tint"] and old["polarity"] == "dark" and old["color"] == (0.3121,) * 3 + (1.0,)

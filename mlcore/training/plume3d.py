"""Round 6: 3D volumetric exhaust plumes composited at a vehicle's tailpipe -- the pure-Python side.

Why: the round-4g plumes came from a 2D image-plane fluid (:mod:`.plume_sim`), whose vortex sheets read as tubes,
worms, blobs and ink blots (val786: 31-54% pass), and were placed on vehicles whose rear was not visible and over
their bodies.  Round 6 changes the shape source to a real 3D gas simulation (Mantaflow, driven headless by
:mod:`.plume3d_blender`) rendered as a lit volume (Cycles), so the alpha is exact and no matting is needed, and
places it with the render's own geometry on vehicles seen from the rear or rear three-quarter only.

This module holds what does not need Blender:

* **sim specs** (:func:`draw_sim_spec`): the seeded physical parameters of one sim -- exhaust exit velocity and
  direction, temperature (heat buoyancy), vehicle speed (the relative wind, 0-10 m/s) and crosswind, puffing or
  steady flow, density, soot kind (black / grey diesel absorption-dominated, blue-white two-stroke
  scattering-dominated), turbulence (vorticity, noise upres), the road floor, views and timesteps;
* **render I/O and relighting** (:func:`load_render`, :func:`scene_light`, :func:`relight`): a render's three
  lighting components (sky, road, sun; see :mod:`.plume3d_blender`) recombined with the target scene's measured
  light, white balance included;
* **placement** (:func:`fit_render`, :func:`warp_window`): the render's vehicle box onto the detected box (scale by
  width, ground contact on the box bottom), so the plume's size relative to the vehicle is the sim's physical one and
  its tailpipe lands where the render's geometry puts it, under the bumper;
* **depth-aware occlusion** (:func:`depth_composite`): the render's two layers (all the smoke; only the smoke in
  front of the rear plane) against the real vehicle's instance mask -- the smoke trailing towards the camera is drawn
  over the bumper and the lower rear, attenuated only by its own alpha; only the smoke behind the rear plane is
  hidden by the body;
* **scale against the real stats** (:func:`plume_stats`, :func:`real_ranges`, :func:`stats_in_range`):
  ``p6diag/real_stats.json``'s plume-vs-vehicle-box statistics (width, area, extent below the box, share inside it);
* **camera matching** (:func:`blur_sigma`, :func:`noise_sigma`, :func:`jpeg_quality`, :func:`composite`): the
  frame's optical blur, motion blur along the plume's travel, sensor noise, and the source JPEG quality;
* **the c_ver tile** (:func:`cver_region`): the crop the product's c_ver path would cut (DB-Net blocks over the
  visible plume, their bbox + 10 %).

Pure numpy / OpenCV; nothing here imports Blender.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np


SPEC_SCHEMA = "asg.r6_sim_spec/1"
RENDERS_SCHEMA = "asg.r6_renders/1"
GAMMA = 2.2

# --------------------------------------------------------------------------- #
# sim specs
# --------------------------------------------------------------------------- #

#: Soot kinds: the Principled Volume's single-scattering albedo (``Color``; absorption takes the rest), its
#: Henyey-Greenstein anisotropy and the density scale (extinction per metre at grid density 1); ``tint`` is the
#: scattered light's colour (BGR, luminance 1) -- the two-stroke oil mist's fine droplets scatter blue more.
SOOT_KINDS: dict[str, dict[str, Any]] = {
    "diesel_black": {"albedo": (0.06, 0.14), "anisotropy": (0.10, 0.30), "density_scale": (3.0, 7.0),
                     "tint": (1.0, 1.0, 1.0), "polarity": "dark"},
    "diesel_grey": {"albedo": (0.18, 0.35), "anisotropy": (0.20, 0.40), "density_scale": (2.5, 5.5),
                    "tint": (1.0, 1.0, 1.0), "polarity": "dark"},
    "twostroke_bluewhite": {"albedo": (0.82, 0.94), "anisotropy": (0.40, 0.65), "density_scale": (1.8, 4.0),
                            "tint": (1.08, 1.0, 0.95), "polarity": "light"},
    # p20 b': light grey oil smoke, the faint light plumes the fine-tunes lost (a faint blue cast)
    "lightgrey": {"albedo": (0.62, 0.82), "anisotropy": (0.30, 0.55), "density_scale": (1.2, 3.0),
                  "tint": (1.03, 1.0, 0.97), "polarity": "light"},
}
SOOT_MIX = (("diesel_black", 0.40), ("diesel_grey", 0.30), ("twostroke_bluewhite", 0.30))
#: Named spec mixes: cycles of ``(soot kind, vehicle class)`` over the sim index (``plume3d_kit.cmd_specs``; index
#: ``i`` takes entry ``i % 8``).  ``r6c``: the cycle r6c's specs were drawn with (the kit's PILOT_MIX); ``light``
#: (p20 b', the r6l batch): two-stroke and lightgrey alternating; ``close`` (p20 b', the r6x batch): black, lightgrey,
#: grey, two-stroke, twice.  Car : van is 5 : 3 in each.  (SOOT_MIX, the weights above, is the draw of a spec
#: without a soot override.)
SOOT_MIXES: dict[str, tuple[tuple[str, str], ...]] = {
    "r6c": (("diesel_black", "car"), ("twostroke_bluewhite", "car"), ("diesel_grey", "van"),
            ("diesel_black", "van"), ("diesel_grey", "car"), ("twostroke_bluewhite", "car"),
            ("diesel_black", "car"), ("diesel_grey", "van")),
    "light": (("twostroke_bluewhite", "car"), ("lightgrey", "car"), ("twostroke_bluewhite", "van"),
              ("lightgrey", "car"), ("twostroke_bluewhite", "car"), ("lightgrey", "van"),
              ("twostroke_bluewhite", "car"), ("lightgrey", "van")),
    "close": (("diesel_black", "car"), ("lightgrey", "car"), ("diesel_grey", "van"), ("twostroke_bluewhite", "car"),
              ("diesel_black", "van"), ("lightgrey", "car"), ("diesel_grey", "car"), ("twostroke_bluewhite", "van")),
}
#: Vehicle classes the sims are built around (m): body width / height / length, ground clearance, the bumper's
#: lower edge, the tailpipe's height range.  ``car`` serves cars, SUVs and rickshaws; ``van`` vans, trucks, buses.
VEHICLE_CLASSES: dict[str, dict[str, Any]] = {
    "car": {"width": (1.70, 1.85), "height": (1.40, 1.60), "length": 4.4, "clearance": 0.18, "bumper_z": 0.38,
            "pipe_z": (0.22, 0.30), "wheel_radius": 0.31},
    "van": {"width": (1.90, 2.30), "height": (1.95, 2.60), "length": 5.5, "clearance": 0.30, "bumper_z": 0.62,
            "pipe_z": (0.32, 0.48), "wheel_radius": 0.40},
}
#: Which sim class a detected vehicle type takes.
CLASS_OF_TYPE = {"car": "car", "suv": "car", "rickshaw": "car", "van": "van", "truck": "van", "bus": "van"}
FPS = 25
#: Vehicle speed (the relative wind, m/s): slow traffic (half the sims), and urban to faster traffic.
WIND_SLOW = (1.5, 4.0)
WIND_FAST = (4.0, 9.0)
P_SLOW = 0.5
#: Visible-plume length (m) the domain and the timesteps are sized for, and the domain's margins.
PLUME_LENGTH_M = 7.0
#: The sim's cell (m) and the most cells along the domain's longest side (Mantaflow's ``resolution_max``).
CELL_M = 0.065
MAX_RES = 256

#: Spec ranges: ``mid`` (r6c: rear / three-quarter views at 5.5-14 m) and ``close`` (p20 b': 1.8-3.5 m, the stock
#: close-up rears the fine-tunes false-alarmed on).
RANGES = ("mid", "close")
#: close: the camera's distance from the rear face's centre (m) and its height; three views, rear (az within
#: CLOSE_AZ_R deg) and both rear three-quarters (az within CLOSE_AZ_Q, either side), each aimed CLOSE_AIM_BACK m
#: behind the rear face at the tailpipe's height + CLOSE_AIM_DZ, its field spanning the vehicle's width over a fill
#: of CLOSE_FILL (the vehicle fills 45-85 % of the render's width); Cycles' depth of field focused on the rear face's
#: centre at an f-stop in CLOSE_FSTOP (the smoke near the camera blurs as in a stock close-up).
CLOSE_DIST = (1.8, 3.5)
CLOSE_CAM_H = (0.35, 1.0)
CLOSE_AZ_R = (-6.0, 6.0)
CLOSE_AZ_Q = (18.0, 35.0)
CLOSE_AIM_BACK = 0.4
CLOSE_AIM_DZ = (0.05, 0.25)
CLOSE_FILL = (0.45, 0.85)
CLOSE_FSTOP = (2.8, 8.0)
#: close: the vehicle idles (speed in CLOSE_IDLE m/s) with probability CLOSE_P_IDLE, else creeps (CLOSE_CREEP); an
#: ambient breeze (crosswind sd CLOSE_CROSS_SD m/s); a revving exit speed (CLOSE_EXIT m/s).
CLOSE_IDLE = (0.0, 0.3)
CLOSE_CREEP = (0.3, 2.0)
CLOSE_P_IDLE = 0.5
CLOSE_CROSS_SD = 0.4
CLOSE_EXIT = (2.0, 8.0)
#: close: the plume length (m) the timesteps are sized for, the sim's cell (m; noise upres 2 -> 0.015 m), the render
#: size, and the clearance (m) the smoke keeps from the nearest camera: the domain (fixed on the ground; the vehicle
#: drives through it) reaches at most CLOSE_PLUME_M, and at most the nearest camera's distance behind the rear face
#: less CLOSE_LENS_CLEAR, behind the rear face at the last render frame -- so the smoke never reaches the lens.
CLOSE_PLUME_M = 2.5
CELL_M_CLOSE = 0.03
CLOSE_RENDER = (960, 720)
CLOSE_LENS_CLEAR = 0.5
#: close: the render frames spread over the developed part as mid's (CLOSE_RENDER_Q of the sim's length), but none
#: before the domain's rear wall stands at CLOSE_WALL_SHARE of its last-frame distance behind the rear face (a
#: creeping vehicle leaves the wall behind: earlier, the plume would be cut just behind the bumper).
CLOSE_RENDER_Q = (0.62, 0.81, 1.0)
CLOSE_WALL_SHARE = (0.6, 0.8, 1.0)
#: close: the domain's margin (m) beside the body (more when idling: the smoke pools) -- a 2.5 m plume spreads less
#: than mid's 7 m one (mid: 1.2 + 0.4).  Its height is mid's (room for the plume to lift above the view).
CLOSE_SIDE_M = 0.7
CLOSE_IDLE_SIDE_M = 0.3
#: close: every diesel sim also renders its smoke as light grey (the same sim, another material: dark sims give light
#: renders cheaply).
CLOSE_LIGHT_VARIANT = {"name": "lightgrey", "albedo": 0.72, "tint": list(SOOT_KINDS["lightgrey"]["tint"]),
                       "polarity": "light"}


def _u(rng: np.random.Generator, lo_hi: Sequence[float]) -> float:
    return float(rng.uniform(float(lo_hi[0]), float(lo_hi[1])))


def _pick(rng: np.random.Generator, mix: Sequence[tuple[str, float]]) -> str:
    names = [m[0] for m in mix]
    p = np.asarray([m[1] for m in mix], np.float64)
    return names[int(rng.choice(len(names), p=p / p.sum()))]


#: Physics profiles.  ``r6b``: every soot kind drawn alike (rounds 6 and 6b).  ``r6c``: the diesel kinds' soot
#: scatters as fresh-to-aged soot does (single-scattering albedo about 0.2-0.3 fresh, more once coated): round 6b's
#: dark plumes (albedo 0.06-0.14) composited as ``bg (1 - a)`` -- a pure darkening, what a shadow does to the road --
#: and were read as shadows; with the r6c albedo the smoke puts back in-scattered light (grey-black smoke, not ink).
#: ``r6c_h2``: r6c plus diesel physics for acceleration bursts (puffing with probability R6C_PUFF_P, hotter, more
#: buoyant, a larger and faster emitter, more vorticity and noise, a taller domain) -- tried in the r6c spike and
#: rejected: the plume rose in the near wake, in front of the rear face, and fogged the whole car (``r6c/_spike``).
#: Each changed value is the r6b draw mapped to the new range at the same relative place (an r6b spec and its r6c
#: twin are paired); the puff of a spec that did not puff in r6b is drawn from a separate stream.
PROFILES = ("r6b", "r6c", "r6c_h2")
DIESEL_KINDS = ("diesel_black", "diesel_grey")
R6C_ALBEDO = {"diesel_black": (0.20, 0.35), "diesel_grey": (0.35, 0.60)}
R6C_DIESEL = {  # key: ((r6b range), (r6c range))
    "temperature": ((2.0, 3.5), (3.3, 4.8)),
    "beta": ((2.0, 4.0), (3.5, 5.5)),
    "vorticity": ((0.2, 0.35), (0.35, 0.55)),
    "exit_speed": ((1.5, 7.0), (4.0, 9.0)),
    "noise_strength": ((0.8, 2.2), (2.0, 3.0)),
    "pipe_radius": ((0.10, 0.14), (0.15, 0.21)),
}
R6C_PUFF_P = 0.85
R6C_EXTRA_HEIGHT = 0.8


def _remap(x: float, src: Sequence[float], dst: Sequence[float]) -> float:
    t = (float(x) - float(src[0])) / max(float(src[1]) - float(src[0]), 1e-12)
    return float(dst[0]) + float(np.clip(t, 0.0, 1.0)) * (float(dst[1]) - float(dst[0]))


def r6c_albedo(kind: str, albedo: float) -> float:
    """A diesel kind's r6b albedo mapped to its r6c range (other kinds unchanged)."""
    if kind not in R6C_ALBEDO:
        return float(albedo)
    return _remap(albedo, SOOT_KINDS[kind]["albedo"], R6C_ALBEDO[kind])


def apply_profile(spec: Mapping[str, Any], profile: str, index: int, seed: int) -> dict[str, Any]:
    """*spec* (drawn with the r6b profile) under *profile*: ``r6c`` changes a diesel spec's albedo; ``r6c_h2`` its
    albedo and its physics (see :data:`PROFILES`); a two-stroke spec, and any spec under ``r6b``, is returned as it
    is."""
    if profile not in PROFILES:
        raise ValueError(f"profile {profile!r}: not one of {PROFILES}")
    out = json.loads(json.dumps(spec))
    out["profile"] = profile
    if profile == "r6b" or out["soot_kind"] not in DIESEL_KINDS:
        return out
    kind = out["soot_kind"]
    out["soot"]["albedo"] = round(r6c_albedo(kind, out["soot"]["albedo"]), 4)
    if profile == "r6c_h2":
        m = R6C_DIESEL
        out["temperature"] = round(_remap(out["temperature"], *m["temperature"]), 3)
        out["beta"] = round(_remap(out["beta"], *m["beta"]), 3)
        out["vorticity"] = round(_remap(out["vorticity"], *m["vorticity"]), 3)
        out["exit_speed"] = round(_remap(out["exit_speed"], *m["exit_speed"]), 3)
        out["noise"]["strength"] = round(_remap(out["noise"]["strength"], *m["noise_strength"]), 3)
        for pp in out["pipes"]:
            pp["radius"] = round(_remap(pp["radius"], *m["pipe_radius"]), 3)
        out["domain"]["height"] = round(float(out["domain"]["height"]) + R6C_EXTRA_HEIGHT, 2)  # room to rise
        rng = np.random.default_rng([int(seed), 0x9F, int(index)])
        u_puff = float(rng.random())
        if out["puff"] is None and u_puff < (R6C_PUFF_P - 0.60) / 0.40:  # P(puff) = 0.60 + 0.40 * that = R6C_PUFF_P
            out["puff"] = {"period_s": round(_u(rng, (0.5, 1.2)), 3), "duty": round(_u(rng, (0.25, 0.50)), 3),
                           "base": round(_u(rng, (0.05, 0.25)), 3),
                           "peaks": [round(_u(rng, (0.9, 1.5)), 3) for _ in range(8)],
                           "phase": round(float(rng.random()), 3)}
        elif out["puff"] is not None:  # bursts: a lower base between puffs, stronger peaks
            out["puff"]["base"] = round(_remap(out["puff"]["base"], (0.08, 0.40), (0.05, 0.25)), 3)
            out["puff"]["peaks"] = [round(_remap(x, (0.7, 1.35), (0.9, 1.5)), 3) for x in out["puff"]["peaks"]]
    return out


def draw_sim_spec(index: int, seed: int, *, soot: str | None = None, vehicle_class: str | None = None,
                  wind: float | None = None, profile: str = "r6c", range_: str = "mid") -> dict[str, Any]:
    """The seeded spec of sim *index* (a function of ``(seed, index)``, the overrides, the *profile* and the
    *range_* only; the r6b profile reproduces rounds 6 and 6b).  ``range_="mid"``: r6c's specs, unchanged;
    ``"close"``: p20 b''s close-range specs (:data:`RANGES`; views, wind, exit speed, domain, cell, render size and
    variants as the CLOSE_* constants say)."""
    return apply_profile(_draw_sim_spec_r6b(index, seed, soot=soot, vehicle_class=vehicle_class, wind=wind,
                                            range_=range_), profile, index, seed)


def _close_views(rng: np.random.Generator, W: float, pipe_z: float, H: float) -> list[dict[str, Any]]:
    """The close range's three views (rear, rear three-quarter left and right), each with its own distance, height,
    aim, field and depth of field (CLOSE_* constants); the focus is the rear face's centre (height *H* / 2)."""
    views = []
    for name, sign, az_range in (("r", 1.0, CLOSE_AZ_R), ("qL", 1.0, CLOSE_AZ_Q), ("qR", -1.0, CLOSE_AZ_Q)):
        az = sign * _u(rng, az_range)
        dist = _u(rng, CLOSE_DIST)
        cam_h = _u(rng, CLOSE_CAM_H)
        aim_z = pipe_z + _u(rng, CLOSE_AIM_DZ)
        fill = _u(rng, CLOSE_FILL)
        fstop = _u(rng, CLOSE_FSTOP)
        views.append({"name": f"{name}_close", "az": round(az, 2), "dist": round(dist, 2), "height": round(cam_h, 3),
                      "span": round(W / fill, 3), "aim_back": CLOSE_AIM_BACK, "aim_z": round(aim_z, 3),
                      "dof": {"fstop": round(fstop, 2), "focus_z": round(H / 2.0, 3)}})
    return views


def _close_domain(views: Sequence[Mapping[str, Any]], wind: float, cross: float, frames: int, vc: str,
                  W: float) -> tuple[dict[str, Any], list[int]]:
    """The close range's domain and render frames.

    The domain is fixed on the ground and the vehicle drives through it at *wind* m/s, so its extent behind the rear
    face grows as ``behind + wind t``.  At the last frame that is ``rear_extent`` = the smaller of CLOSE_PLUME_M and
    the nearest camera's distance behind the rear face (along the vehicle's axis, ``dist cos az``) less
    CLOSE_LENS_CLEAR; ``behind`` follows (negative for a creeping vehicle: the domain then starts ahead of its start
    and the plume is younger).  The render frames are mid's spread (CLOSE_RENDER_Q), each moved no earlier than where
    the rear wall stands at CLOSE_WALL_SHARE of ``rear_extent``.  Cells of CELL_M_CLOSE m (unless the longest side
    would pass MAX_RES cells)."""
    t_last = (frames - 1) / float(FPS)
    d_axis = min(float(v["dist"]) * math.cos(math.radians(float(v["az"]))) for v in views)
    rear = min(CLOSE_PLUME_M, d_axis - CLOSE_LENS_CLEAR)
    behind = math.floor((rear - wind * t_last) * 1000.0 - 1.0) / 1000.0   # inside the cap, at mm steps
    rear_ext = round(behind + wind * t_last, 3)
    fr = []
    for q, share in zip(CLOSE_RENDER_Q, CLOSE_WALL_SHARE):
        t = q * t_last
        if wind > 1e-6:
            t = max(t, t_last - (1.0 - share) * rear_ext / wind)
        fr.append(int(min(frames, 1 + math.ceil(t * FPS - 1e-9))))
    for j in range(len(fr) - 2, -1, -1):  # three distinct frames
        fr[j] = min(fr[j], fr[j + 1] - 1)
    height = round((2.8 if vc == "car" else 3.6) + (0.5 if wind < 1.0 else 0.0), 2)
    hw = round(W / 2 + CLOSE_SIDE_M + (CLOSE_IDLE_SIDE_M if wind < 1.0 else 0.0), 2)
    ahead = 1.4
    # the domain Blender builds from these (rounded) values: its longest side in cells of CELL_M_CLOSE
    longest = max(rear_ext + ahead, 2.0 * hw + abs(cross) * t_last, height)
    dom = {"res": int(min(MAX_RES, math.ceil(longest / CELL_M_CLOSE - 1e-6))), "behind": behind, "ahead": ahead,
           "half_width": hw, "height": height, "rear_extent": rear_ext, "cell_m": CELL_M_CLOSE}
    return dom, fr


def _draw_sim_spec_r6b(index: int, seed: int, *, soot: str | None = None, vehicle_class: str | None = None,
                       wind: float | None = None, range_: str = "mid") -> dict[str, Any]:
    if range_ not in RANGES:
        raise ValueError(f"range {range_!r}: not one of {RANGES}")
    close = range_ == "close"
    rng = np.random.default_rng([int(seed), 0x3D, int(index)])
    kind = soot or _pick(rng, SOOT_MIX)
    vc = vehicle_class or ("car" if rng.random() < 0.6 else "van")
    k, c = SOOT_KINDS[kind], VEHICLE_CLASSES[vc]
    W, H = _u(rng, c["width"]), _u(rng, c["height"])
    # vehicle speed = the relative wind: crawling / urban / faster traffic (a standing vehicle's plume pools round
    # its rear -- inside its box, where no real plume of p6diag lies -- so the pilot leaves idling out); close range:
    # idling or creeping (a parked or barely moving car filmed from close by)
    if wind is None:
        if close:
            wind = _u(rng, CLOSE_IDLE) if rng.random() < CLOSE_P_IDLE else _u(rng, CLOSE_CREEP)
        else:
            wind = _u(rng, WIND_SLOW) if rng.random() < P_SLOW else _u(rng, WIND_FAST)
    wind = float(wind)
    cross = float(rng.normal(0.0, CLOSE_CROSS_SD if close else 0.5))
    # the tailpipe(s): one at a side (most), dual (some), central (few); under the bumper, just behind the rear face
    r = rng.random()
    side = 1.0 if rng.random() < 0.5 else -1.0
    off = _u(rng, (0.22, 0.36)) * W
    xs = [side * off] if r < 0.78 else ([off, -off] if r < 0.93 else [_u(rng, (-0.08, 0.08)) * W])
    down = _u(rng, (0.0, 0.20))  # most tailpipes point back about level; a downturned one would pin the plume
    sideways = float(rng.normal(0.0, 0.15))
    zp = _u(rng, c["pipe_z"])
    # the emitter: the pipe's mouth plus the turbulent mixing right behind it (a 0.06-0.09 m one left too little
    # smoke to billow at 0.065 m cells)
    pipes = [{"x": round(x, 3), "y": -0.06, "z": round(zp, 3), "radius": round(_u(rng, (0.10, 0.14)), 3),
              "dir": [round(sideways * (1.0 if x >= 0 else -1.0), 3), -1.0, round(-down, 3)]} for x in xs]
    puffing = rng.random() < 0.60
    puff = None
    if puffing:
        n_peaks = 8
        puff = {"period_s": round(_u(rng, (0.45, 1.3)), 3), "duty": round(_u(rng, (0.30, 0.60)), 3),
                "base": round(_u(rng, (0.08, 0.40)), 3),
                "peaks": [round(_u(rng, (0.7, 1.35)), 3) for _ in range(n_peaks)],
                "phase": round(float(rng.random()), 3)}
    # timesteps: long enough for the plume to reach PLUME_LENGTH_M at this speed (idling: a rising, spreading
    # cloud), three render times spread over the developed part (close range: CLOSE_PLUME_M, the jet carrying it)
    if close:
        t_dev = CLOSE_PLUME_M / max(wind, 1.0)
    else:
        t_dev = PLUME_LENGTH_M / max(wind, 1.0) if wind > 0.3 else 2.6
    t_end = float(np.clip(t_dev + _u(rng, (0.4, 1.0)), 1.6, 4.4))
    frames = int(round(t_end * FPS)) + 1
    rf = sorted({int(round(frames * q)) for q in (0.62, 0.81, 1.0)})
    # dissolve: the plume dilutes as it ages; at speed the age maps to distance behind the vehicle
    dissolve = int(round(_u(rng, (22, 60)) if wind > 3.0 else _u(rng, (35, 80))))
    if close:  # the domain and the render frames follow the views (the smoke must not reach the nearest camera)
        views = _close_views(rng, W, zp, H)
        dom, rf = _close_domain(views, round(wind, 3), round(cross, 3), frames, vc, W)
    else:
        height = (2.8 if vc == "car" else 3.6) + (0.5 if wind < 1.0 else 0.0)  # room for the plume to lift
        behind = 2.0 if wind > 0.3 else 4.5
        hw = W / 2 + 1.2 + (0.4 if wind < 1.0 else 0.0)
        t_last = (frames - 1) / float(FPS)
        longest = max(behind + 1.4 + wind * t_last, 2.0 * hw + abs(cross) * t_last, height)
        dom = {"res": int(min(MAX_RES, math.ceil(longest / CELL_M))), "behind": behind, "ahead": 1.4,
               "half_width": round(hw, 2), "height": round(height, 2)}
        cam_h = _u(rng, (1.15, 1.55))
        views = []
        for name, az in (("r", _u(rng, (-5.0, 5.0))), ("qL", _u(rng, (22.0, 38.0))),
                         ("qR", -_u(rng, (22.0, 38.0)))):
            for dname, dist in (("near", _u(rng, (5.5, 7.5))), ("far", _u(rng, (10.0, 14.0)))):
                span = 2.9 * W + (1.5 if dname == "near" else 2.5)
                views.append({"name": f"{name}_{dname}", "az": round(az, 2), "dist": round(dist, 2),
                              "height": round(cam_h, 3), "span": round(span, 2), "aim_back": round(0.25 * dist, 2),
                              "aim_z": 0.35})
    spec = {
        "schema": SPEC_SCHEMA, "sim_id": f"s{int(index):03d}", "seed": int(seed) * 1000 + int(index),
        "soot_kind": kind, "vehicle_class": vc, "fps": FPS, "frames": frames, "render_frames": rf,
        "vehicle": {"class": vc, "width": round(W, 3), "height": round(H, 3), "length": c["length"],
                    "clearance": c["clearance"], "bumper_z": c["bumper_z"], "wheel_radius": c["wheel_radius"]},
        "pipes": pipes, "exit_speed": round(_u(rng, CLOSE_EXIT if close else (1.5, 7.0)), 3), "wind": round(wind, 3),
        "crosswind": round(cross, 3), "temperature": round(_u(rng, (2.0, 3.5)), 3),
        "density": round(_u(rng, (0.7, 1.4)), 3), "puff": puff,
        "soot": {"kind": kind, "albedo": round(_u(rng, k["albedo"]), 4),
                 "anisotropy": round(_u(rng, k["anisotropy"]), 3),
                 "density_scale": round(_u(rng, k["density_scale"]), 3), "tint": list(k["tint"]),
                 "polarity": k["polarity"]},
        # buoyancy and swirl: hot exhaust lifts and rolls into billows behind the vehicle.  Round 6's first sims
        # (beta 0.15-0.55, temperature 0.6-2.2, small emitters) lay flat along the road like a stain or a shadow;
        # low-resolution probes with a side camera showed lift only from about this much heat buoyancy up
        "domain": dom, "alpha": round(_u(rng, (0.2, 0.5)), 3), "beta": round(_u(rng, (2.0, 4.0)), 3),
        "vorticity": round(_u(rng, (0.2, 0.35)), 3),
        "noise": {"scale": 2, "strength": round(_u(rng, (0.8, 2.2)), 3), "pos_scale": round(_u(rng, (1.5, 3.0)), 3),
                  "time_anim": round(_u(rng, (0.08, 0.3)), 3)},
        "emit_noise_scale": round(_u(rng, (0.08, 0.25)), 3), "emit_noise_size": round(_u(rng, (0.6, 1.6)), 3),
        "dissolve": {"speed": dissolve, "log": True},
        "light": {"sun_elev": round(_u(rng, (25.0, 70.0)), 1), "sun_az": round(_u(rng, (0.0, 360.0)), 1),
                  "sun_angle": 6.0},
        "views": views,
        # 96 adaptive samples, Cycles' unbiased volumes (its biased ray marching took twice as long for no less
        # noise; 256 samples cut it by only a third): the speckle left in thin smoke is filtered out on loading
        # (load_render).  640 high: room below the vehicle for a plume coming towards the camera.  Two layers per
        # output (full, and near: only the smoke in front of the rear plane) for depth-aware occlusion
        # (depth_composite).
        "render": {"w": 720, "h": 640, "samples": 96, "device": "METAL", "volume_step_rate": 1.0,
                   "volume_biased": False, "layers": ["full", "near"],
                   # the density set per view and frame at render time from low-resolution probes: the visible
                   # plume's mean opacity at the real plumes' (alpha_mean p25-p75 midpoint), at most 10 % of it
                   # saturated (round 6's saturated cores read as flat smudges no later gain could texture)
                   "density_probe": {"target": 0.42, "sat_max": 0.10, "res_pct": 25, "samples": 16,
                                     "iterations": 3}},
    }
    if close:  # 960 x 720 (the render-to-frame upscale stays <= 1.5 on 854 x 480 close-ups); the variants
        spec["range"] = "close"
        spec["render"]["w"], spec["render"]["h"] = CLOSE_RENDER
        spec["render"]["variants"] = [json.loads(json.dumps(CLOSE_LIGHT_VARIANT))] if kind in DIESEL_KINDS else []
    return spec


def spec_sha256(spec: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------- #
# render I/O and light
# --------------------------------------------------------------------------- #

#: The render's Monte Carlo speckle is filtered out with a Gaussian of this sigma (render px): the sim's finest real
#: structure (a 0.065 m cell, halved by the noise upres) spans 3-4 render px in every view, the speckle one.
RENDER_DENOISE_SIGMA = 1.6
#: The lighting components' *shares* (sky : road : sun) are filtered wider than their total: the path tracer's noise
#: is independent in each component, and relit with three different colours it turns into colour speckle (round 6:
#: f009, f010, f015), while the shares of a real plume's light vary only slowly.
RENDER_CHROMA_SIGMA = 4.5


def despeckle(light: np.ndarray, alpha: np.ndarray, sigma: float = RENDER_DENOISE_SIGMA,
              chroma_sigma: float = RENDER_CHROMA_SIGMA) -> tuple[np.ndarray, np.ndarray]:
    """Filter a render's premultiplied *light* ``(H, W, 3)`` and *alpha*: the alpha and the total light at *sigma*,
    the components' shares of it at *chroma_sigma* (light-weighted: ``G(light_c) / G(total)``, so the shares sum to
    1 and the total is kept).  ``sigma`` 0 leaves both unfiltered; ``chroma_sigma`` 0 filters the shares as the
    total."""
    L = np.asarray(light, np.float32)
    a = np.asarray(alpha, np.float32)
    if sigma <= 0:
        return L, a
    a_f = cv2.GaussianBlur(a, (0, 0), float(sigma))
    if chroma_sigma <= 0 or chroma_sigma <= sigma:
        return cv2.GaussianBlur(L, (0, 0), float(sigma)), a_f
    tot = L.sum(axis=-1)
    tot_f = cv2.GaussianBlur(tot, (0, 0), float(sigma))
    num = cv2.GaussianBlur(L, (0, 0), float(chroma_sigma))
    den = num.sum(axis=-1)
    mean_share = L.reshape(-1, 3).sum(axis=0) / max(float(tot.sum()), 1e-12) if float(tot.sum()) > 0 else \
        np.full(3, 1.0 / 3.0, np.float32)
    share = np.where(den[..., None] > 1e-6, num / np.maximum(den, 1e-12)[..., None],
                     np.asarray(mean_share, np.float32)[None, None, :])
    return (share * tot_f[..., None]).astype(np.float32), a_f


def load_render(path: str | Path, denoise_sigma: float = RENDER_DENOISE_SIGMA,
                chroma_sigma: float = RENDER_CHROMA_SIGMA) -> tuple[np.ndarray, np.ndarray]:
    """A render's premultiplied lighting components ``(H, W, 3)`` -- ``[..., 0]`` sky, ``1`` road, ``2`` sun -- and
    its alpha ``(H, W)``, linear float32, the path tracer's speckle filtered (:func:`despeckle`: *denoise_sigma* on
    the alpha and the total light, *chroma_sigma* on the components' shares; 0 = raw).  The PNG is 16-bit RGBA,
    straight alpha, R sky / G road / B sun (OpenCV reads it as BGRA)."""
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None or raw.ndim != 3 or raw.shape[2] != 4:
        raise OSError(f"{path}: not an RGBA render")
    x = raw.astype(np.float32) / (65535.0 if raw.dtype == np.uint16 else 255.0)
    a = x[..., 3]
    light = np.stack([x[..., 2], x[..., 1], x[..., 0]], axis=-1) * a[..., None]
    # premultiplied: filtering alpha and light alike keeps the colour of every pixel's smoke
    return despeckle(light, a, denoise_sigma, chroma_sigma)


def opacity_gain(alpha: np.ndarray, target: float, lo: float = 0.35, hi: float = 4.0, floor: float = 0.10,
                 ) -> float:
    """The optical-depth gain *k* (``alpha' = 1 - (1 - alpha) ** k``: the same smoke, *k* times as dense) giving the
    plume's visible part (``alpha' >= floor``) the mean opacity *target* -- the real plumes' ``alpha_mean`` of
    ``p6diag/real_stats.json``.  Clamped to ``[lo, hi]``; bisection."""
    a = np.clip(alpha[alpha > 1e-3].astype(np.float64), 0.0, 0.9999)
    if a.size == 0:
        return 1.0

    def mean_vis(k: float) -> float:
        ak = 1.0 - (1.0 - a) ** k
        v = ak[ak >= floor]
        return float(v.mean()) if v.size else 0.0

    if mean_vis(lo) >= target:
        return lo
    if mean_vis(hi) <= target:
        return hi
    a_lo, a_hi = lo, hi
    for _ in range(30):
        mid = 0.5 * (a_lo + a_hi)
        if mean_vis(mid) < target:
            a_lo = mid
        else:
            a_hi = mid
    return 0.5 * (a_lo + a_hi)


def apply_gain(light: np.ndarray, alpha: np.ndarray, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Premultiplied *light* and *alpha* of the smoke made *k* times as dense (its colour kept)."""
    ak = (1.0 - (1.0 - np.clip(alpha, 0.0, 1.0)) ** float(k)).astype(np.float32)
    ratio = np.where(alpha > 1e-6, ak / np.maximum(alpha, 1e-6), 0.0).astype(np.float32)
    return light * ratio[..., None], ak


def to_linear(img: np.ndarray) -> np.ndarray:
    return np.power(np.clip(img.astype(np.float32), 0.0, 255.0) / 255.0, GAMMA).astype(np.float32)


def to_srgb(lin: np.ndarray) -> np.ndarray:
    return (255.0 * np.power(np.clip(lin, 0.0, 1.0), 1.0 / GAMMA)).astype(np.float32)


def _ylin(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, np.float32)
    return 0.114 * c[..., 0] + 0.587 * c[..., 1] + 0.299 * c[..., 2]


#: White reference: this quantile of the frame's luminance below its top fifth (the brightest diffuse surfaces --
#: road markings, white cars, walls: white-patch / Retinex lightness), at most WHITE_MAX.
WHITE_Q = 0.985
WHITE_MAX = 0.95
#: The sun's share of a white surface's light: from the ground's contrast (sunlit vs shaded road), 0 .. SUN_MAX.
SUN_MAX = 0.55


def scene_light(frame: np.ndarray, box: Sequence[float], ego_y: float | None = None) -> dict[str, Any]:
    """The light a plume behind the vehicle *box* (``x, y, w, h``) in-scatters, linear BGR.

    ``white``: a white Lambertian surface's colour in the scene (the WHITE_Q quantile of the frame below its top
    fifth, per channel at those pixels -- the scene's white balance); ``ground``: the road's mean colour in a band
    under and around the box (what the plume sees below it); ``sun_share``: the sun's share of ``white`` (the road's
    p90 / p25 luminance contrast: overcast roads are flat, sunlit roads with shadows are not); ``sky`` / ``sun``:
    ``white`` split by it."""
    fh, fw = frame.shape[:2]
    lin = to_linear(frame)
    y = _ylin(lin)
    lo = int(0.2 * fh)
    hi = int(min(fh, ego_y)) if ego_y else fh
    ys = y[lo:hi].reshape(-1)
    cs = lin[lo:hi].reshape(-1, 3)
    thr = float(np.quantile(ys, WHITE_Q))
    sel = ys >= thr
    white = cs[sel].mean(0) if sel.any() else cs.mean(0)
    wy = float(_ylin(white))
    if wy > WHITE_MAX:
        white = white * (WHITE_MAX / wy)
    bx, by, bw, bh = (float(v) for v in box)
    gx0, gx1 = int(max(0, bx - 1.0 * bw)), int(min(fw, bx + 2.0 * bw))
    gy0, gy1 = int(min(fh - 1, by + 0.95 * bh)), int(min(hi, by + bh + 1.2 * bh))
    if gy1 - gy0 < 3 or gx1 - gx0 < 3:
        gy0, gy1, gx0, gx1 = int(0.6 * fh), hi, 0, fw
    g = lin[gy0:gy1, gx0:gx1].reshape(-1, 3)
    gy = _ylin(g)
    ground = g.mean(0)
    p90, p25 = float(np.quantile(gy, 0.90)), float(np.quantile(gy, 0.25))
    contrast = p90 / max(p25, 1e-4)
    sun_share = float(np.clip((contrast - 1.6) / 3.0, 0.0, 1.0)) * SUN_MAX
    return {"white": white.astype(np.float32), "ground": ground.astype(np.float32),
            "sky": (white * (1.0 - sun_share)).astype(np.float32), "sun": (white * sun_share).astype(np.float32),
            "sun_share": round(sun_share, 3), "white_y": round(float(_ylin(white)), 4),
            "ground_y": round(float(_ylin(ground)), 4), "ground_contrast": round(contrast, 2)}


def relight(light: np.ndarray, sky: Sequence[float], ground: Sequence[float], sun: Sequence[float],
            tint: Sequence[float] = (1.0, 1.0, 1.0)) -> np.ndarray:
    """The smoke's premultiplied colour (linear BGR) in the scene: ``sky_c * sky + road_c * ground + sun_c * sun``
    (the render's three components, :func:`load_render`), times the soot kind's *tint* (BGR, luminance 1)."""
    L = np.asarray(light, np.float32)
    out = (L[..., 0:1] * np.asarray(sky, np.float32) + L[..., 1:2] * np.asarray(ground, np.float32)
           + L[..., 2:3] * np.asarray(sun, np.float32))
    t = np.asarray(tint, np.float32)
    t = t / max(float(_ylin(t)), 1e-6)
    return (out * t).astype(np.float32)


# --------------------------------------------------------------------------- #
# placement
# --------------------------------------------------------------------------- #

#: The render's vehicle box may be stretched by at most this factor (either way) to the detected box's aspect: real
#: bodies differ from the render's cuboid, and some sources' frames are resampled anisotropically.
MAX_ASPECT_STRETCH = 1.35


def fit_render(render_box: Sequence[float], box: Sequence[float],
               max_stretch: float = MAX_ASPECT_STRETCH) -> tuple[float, float, float, float] | None:
    """``(sx, sy, tx, ty)`` taking render pixels to frame pixels (``q = (sx p_x + tx, sy p_y + ty)``): the render's
    vehicle box (``x, y, w, h``) onto the detected *box* -- left and right edges onto the box's, the ground contact
    (bottom edge) onto the box's bottom and the top onto its top, so the tailpipe keeps its place under the bumper.
    ``None`` when the two aspects differ by more than *max_stretch* (the render does not fit that vehicle)."""
    rx, ry, rw, rh = (float(v) for v in render_box)
    bx, by, bw, bh = (float(v) for v in box)
    sx, sy = bw / max(rw, 1e-6), bh / max(rh, 1e-6)
    if max(sx / sy, sy / sx) > float(max_stretch):
        return None
    return sx, sy, bx - sx * rx, (by + bh) - sy * (ry + rh)


def _fit4(fit: Sequence[float]) -> tuple[float, float, float, float]:
    f = [float(v) for v in fit]
    return (f[0], f[0], f[1], f[2]) if len(f) == 3 else (f[0], f[1], f[2], f[3])


def map_point(p: Sequence[float], fit: Sequence[float]) -> tuple[float, float]:
    """A render point in frame px under *fit* (``(sx, sy, tx, ty)``, or the uniform ``(s, tx, ty)``)."""
    sx, sy, tx, ty = _fit4(fit)
    return sx * float(p[0]) + tx, sy * float(p[1]) + ty


def warp_window(arrays: Sequence[np.ndarray], fit: Sequence[float], frame_hw: Sequence[int],
                ) -> tuple[list[np.ndarray], tuple[int, int]] | None:
    """*arrays* (render-sized, ``(H, W)`` or ``(H, W, C)``) scaled and moved by *fit* into the frame, clipped to it:
    ``([window arrays], (x0, y0))`` or ``None`` when nothing lands in the frame.  Area filter when shrinking."""
    fx, fy, tx, ty = _fit4(fit)
    fh, fw = int(frame_hw[0]), int(frame_hw[1])
    h, w = arrays[0].shape[:2]
    x0 = int(max(0, math.floor(tx)))
    y0 = int(max(0, math.floor(ty)))
    x1 = int(min(fw, math.ceil(tx + fx * w)))
    y1 = int(min(fh, math.ceil(ty + fy * h)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    out = []
    for a in arrays:
        arr = np.ascontiguousarray(a, np.float32)
        if min(fx, fy) < 0.7:  # pre-shrink with an area filter (warpAffine alone aliases the volume's fine detail)
            size = (max(2, int(round(w * min(1.0, fx / 0.7)))), max(2, int(round(h * min(1.0, fy / 0.7)))))
            arr = cv2.resize(arr, size, interpolation=cv2.INTER_AREA)
        # continuous coordinates (pixel centres at i + 0.5): q = s p + t; index j = sx i + (sx / 2 + t - x0 - 1/2)
        sx, sy = fx * w / float(arr.shape[1]), fy * h / float(arr.shape[0])
        m = np.array([[sx, 0.0, 0.5 * sx + tx - x0 - 0.5], [0.0, sy, 0.5 * sy + ty - y0 - 0.5]], np.float32)
        out.append(cv2.warpAffine(arr, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0))
    return out, (x0, y0)


BORDER_FADE = 0.05


def border_fade(shape_hw: Sequence[int], share: float = BORDER_FADE) -> np.ndarray:
    h, w = int(shape_hw[0]), int(shape_hw[1])
    r = max(1.0, share * min(h, w))
    yy = np.minimum(np.arange(h, dtype=np.float32) + 0.5, h - np.arange(h, dtype=np.float32) - 0.5) / r
    xx = np.minimum(np.arange(w, dtype=np.float32) + 0.5, w - np.arange(w, dtype=np.float32) - 0.5) / r
    f = np.clip(np.minimum(yy[:, None], xx[None, :]), 0.0, 1.0)
    return (f * f * (3.0 - 2.0 * f)).astype(np.float32)


def border_mass(alpha: np.ndarray, share: float = BORDER_FADE) -> float:
    """The share of a render's alpha inside its fading border (a plume cut by the render's edge has some)."""
    f = border_fade(alpha.shape, share)
    tot = float(alpha.sum())
    return float((alpha * (f < 1.0)).sum()) / tot if tot > 1e-6 else 0.0


def mask_window(vehicle_mask: np.ndarray, xy: Sequence[int], shape_hw: Sequence[int], soften: float = 0.7,
                ) -> np.ndarray:
    """The frame's vehicle instance mask (bool, 0-1 or 0-255) cut to a window (top-left *xy*, *shape_hw*; zero
    where the window leaves the mask array), 0-1 float32, its edge softened by a Gaussian of *soften* px."""
    hh, ww = int(shape_hw[0]), int(shape_hw[1])
    x0, y0 = int(xy[0]), int(xy[1])
    out = np.zeros((hh, ww), np.float32)
    m = np.asarray(vehicle_mask)[max(0, y0):max(0, y0 + hh), max(0, x0):max(0, x0 + ww)].astype(np.float32)
    if m.size:
        if m.max() > 1.0:
            m = m / 255.0
        oy, ox = max(0, -y0), max(0, -x0)
        out[oy:oy + m.shape[0], ox:ox + m.shape[1]] = m[:hh - oy, :ww - ox]
    if soften > 0:
        out = cv2.GaussianBlur(out, (0, 0), float(soften))
    return np.clip(out, 0.0, 1.0)


def depth_composite(near_light: np.ndarray, near_alpha: np.ndarray, full_light: np.ndarray, full_alpha: np.ndarray,
                    m: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Depth-aware occlusion of the smoke by the real vehicle (its window mask *m*, 0-1: :func:`mask_window`).

    The render's two layers (:mod:`.plume3d_blender`): ``full`` holds all the smoke, ``near`` only the smoke in
    front of the vehicle's rear plane.  A camera ray behind the vehicle crosses that plane once, so along it all the
    near smoke lies in front of all the far smoke and ``full = near over far``.  Where the vehicle's body is (*m*),
    the far smoke is behind it and hidden, the near smoke drawn over it, attenuated only by its own alpha (the plume
    trailing towards the camera covers the bumper and the lower rear); elsewhere nothing hides any of it::

        alpha = m * near + (1 - m) * full          (premultiplied light alike)

    Returns ``(light, alpha, far)``: premultiplied light, alpha, and the far smoke's share of that alpha (``full -
    near`` outside the body: what shows of the smoke behind the rear plane -- the halo and body-overlap rules'
    input).  The near layer is clamped to the full one (Monte Carlo noise can push it over)."""
    m = np.clip(np.asarray(m, np.float32), 0.0, 1.0)
    fa = np.clip(np.asarray(full_alpha, np.float32), 0.0, 1.0)
    na = np.clip(np.asarray(near_alpha, np.float32), 0.0, 1.0)
    over = na > fa
    if over.any():  # keep the near layer's colour, at the full layer's opacity
        r = np.where(over, fa / np.maximum(na, 1e-6), 1.0).astype(np.float32)
        na = np.minimum(na, fa)
        near_light = np.asarray(near_light, np.float32) * r[..., None]
    alpha = m * na + (1.0 - m) * fa
    mc = m[..., None]
    light = mc * np.asarray(near_light, np.float32) + (1.0 - mc) * np.asarray(full_light, np.float32)
    far = (1.0 - m) * (fa - na)
    return light.astype(np.float32), alpha.astype(np.float32), far.astype(np.float32)


# --------------------------------------------------------------------------- #
# scale: the plume against its vehicle box, as p6diag measured real plumes
# --------------------------------------------------------------------------- #

#: A pixel is part of the visible plume (the real stats' "dense core + clearly visible body") at this alpha and a
#: luminance change of at least VISIBLE_DL (L*, 0-100) against the clean frame.
VISIBLE_ALPHA = 0.10
VISIBLE_DL = 2.5
STAT_KEYS = ("width_over_box", "area_over_box", "bottom_rel", "inside_box_share")


def visible_mask(alpha: np.ndarray, before: np.ndarray, after: np.ndarray) -> np.ndarray:
    lb = cv2.cvtColor(before.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[..., 0]
    la = cv2.cvtColor(after.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[..., 0]
    return (alpha >= VISIBLE_ALPHA) & (np.abs(la - lb) >= VISIBLE_DL)


def plume_stats(vis: np.ndarray, box: Sequence[float]) -> dict[str, float] | None:
    """p6diag's plume-vs-box statistics of a frame-sized visible mask: ``width_over_box`` (bbox width / box width),
    ``area_over_box``, ``top_rel`` / ``bottom_rel`` / ``cy_rel`` (box-relative, 0 = the box top, 1 = its bottom),
    ``cx_rel`` and ``inside_box_share``; ``None`` without a plume."""
    ys, xs = np.nonzero(vis)
    if len(xs) < 4:
        return None
    bx, by, bw, bh = (float(v) for v in box)
    inside = (xs >= bx) & (xs < bx + bw) & (ys >= by) & (ys < by + bh)
    return {"width_over_box": float(xs.max() - xs.min() + 1) / bw, "area_over_box": float(len(xs)) / (bw * bh),
            "top_rel": (float(ys.min()) - by) / bh, "bottom_rel": (float(ys.max() + 1) - by) / bh,
            "cy_rel": (float(ys.mean()) - by) / bh, "cx_rel": (float(xs.mean()) - bx) / bw,
            "inside_box_share": float(inside.mean()), "area_px": int(len(xs))}


def outside_box(vis: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """*vis* with the vehicle *box* (``x, y, w, h``; the pixels :func:`plume_stats` counts as inside) cleared: the
    plume as ``p6diag/real_stats.json``'s realvid masks saw it -- they were cut to exclude the vehicle box, so the
    real width / area / extent statistics describe the plume outside it, and a fake is measured the same way."""
    bx, by, bw, bh = (float(v) for v in box)
    h, w = vis.shape[:2]
    xs, ys = np.arange(w), np.arange(h)
    inx = (xs >= bx) & (xs < bx + bw)
    iny = (ys >= by) & (ys < by + bh)
    return vis & ~(iny[:, None] & inx[None, :])


def real_ranges(real_stats: Mapping[str, Any], keys: Sequence[str] = STAT_KEYS, lo: str = "p10",
                hi: str = "p90") -> dict[str, tuple[float, float]]:
    """``{key: (lo, hi)}`` -- the item-weighted percentiles of ``p6diag/real_stats.json`` (one source video family
    holds most of its plumes: its own bias warning)."""
    out = {}
    for k in keys:
        s = real_stats["stats"][k]
        w = s.get("item_weighted") or s
        out[k] = (float(w[lo]), float(w[hi]))
    return out


def stats_in_range(stats: Mapping[str, float] | None, ranges: Mapping[str, tuple[float, float]],
                   slack: float = 0.0) -> tuple[bool, list[str]]:
    """Whether every ranged statistic lies within its range (widened by *slack* of its width); the misses."""
    if stats is None:
        return False, ["no_plume"]
    miss = []
    for k, (lo, hi) in ranges.items():
        pad = slack * (hi - lo)
        v = float(stats[k])
        if v < lo - pad or v > hi + pad:
            miss.append(f"{k}={v:.3f}")
    return not miss, miss


# --------------------------------------------------------------------------- #
# camera matching
# --------------------------------------------------------------------------- #

def blur_sigma(gray: np.ndarray, probe: float = 1.5, top: float = 0.02) -> float:
    """The optical blur (Gaussian sigma, px) of an image region: at its strongest edges (the *top* share of the
    gradient magnitude), blurring by *probe* scales the gradient by ``s / sqrt(s^2 + probe^2)`` for an edge of blur
    ``s`` -- solved for ``s`` from the median ratio."""
    g = gray.astype(np.float32)
    if min(g.shape) < 8:
        return 1.0

    def grad(x: np.ndarray) -> np.ndarray:
        gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize=3)
        return np.sqrt(gx * gx + gy * gy)

    g0 = grad(g)
    g1 = grad(cv2.GaussianBlur(g, (0, 0), probe))
    thr = float(np.quantile(g0, 1.0 - top))
    sel = g0 >= max(thr, 1e-3)
    if int(sel.sum()) < 10:
        return 1.0
    r = float(np.clip(np.median(g1[sel] / np.maximum(g0[sel], 1e-6)), 0.05, 0.98))
    return float(np.clip(probe * r / math.sqrt(1.0 - r * r), 0.3, 6.0))


def noise_sigma(gray: np.ndarray) -> float:
    """Sensor noise sigma (0-255) of an image region: the robust (MAD) spread of its Laplacian residual over its
    flattest half (Immerkaer's operator)."""
    g = gray.astype(np.float32)
    if min(g.shape) < 8:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    r = cv2.filter2D(g, cv2.CV_32F, k)[1:-1, 1:-1]
    grad = cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1.5), cv2.CV_32F)[1:-1, 1:-1]
    flat = np.abs(grad) <= np.quantile(np.abs(grad), 0.5)
    v = np.abs(r[flat])
    if v.size < 16:
        return 0.0
    return float(1.4826 * np.median(v) / 6.0)


#: (fine-to-half-scale noise ratio, the blur that gives white noise that ratio): :func:`noise_sigma` at half scale
#: over full scale is 0.49 for white noise and grows as the noise coarsens (measured, 640x480 fields).
_GRAIN_TABLE = ((0.49, 0.0), (0.82, 0.5), (1.90, 0.7), (4.39, 1.0))


def grain_sigma(gray: np.ndarray) -> float:
    """The blur (px) that gives white noise the region's noise grain: :func:`noise_sigma` at half scale over full
    scale, mapped through :data:`_GRAIN_TABLE`; 0 when the region has no measurable noise."""
    g = np.asarray(gray, np.float32)
    n1 = noise_sigma(g)
    if n1 < 0.5 or min(g.shape) < 32:
        return 0.0
    n2 = noise_sigma(cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    r = n2 / n1
    xs, ys = zip(*_GRAIN_TABLE)
    return float(np.interp(r, xs, ys))


def jpeg_quality(path: str | Path) -> int | None:
    """The IJG quality a JPEG was written at, estimated from its luminance quantisation table (the standard
    table's scaling inverted); ``None`` when it is not a JPEG."""
    from PIL import Image  # noqa: PLC0415

    std = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
                    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
                    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99], np.float64)
    with Image.open(path) as im:
        q = getattr(im, "quantization", None)
        if not q:
            return None
        t = np.asarray(q.get(0), np.float64)
    if t.size != 64:
        return None
    # tables are stored in zig-zag order by PIL >= 9; the standard table above is in natural order -- compare sums
    scale = float(np.sum(t)) / float(np.sum(std)) * 100.0
    qual = (200.0 - scale) / 2.0 if scale <= 100.0 else 5000.0 / scale
    return int(np.clip(round(qual), 1, 100))


def motion_kernel(direction: Sequence[float], length: float) -> np.ndarray | None:
    """A normalised line kernel *length* px long along *direction* (``None`` under 1.5 px)."""
    if length < 1.5:
        return None
    n = int(math.ceil(length)) | 1
    k = np.zeros((n, n), np.float32)
    c = (n - 1) / 2.0
    dx, dy = (float(v) for v in direction)
    norm = math.hypot(dx, dy) or 1.0
    dx, dy = dx / norm, dy / norm
    for t in np.linspace(-length / 2.0, length / 2.0, 4 * n):
        x, y = c + t * dx, c + t * dy
        xi, yi = int(math.floor(x)), int(math.floor(y))
        fx, fy = x - xi, y - yi
        for ox, oy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            if 0 <= xi + ox < n and 0 <= yi + oy < n:
                k[yi + oy, xi + ox] += w
    return k / max(float(k.sum()), 1e-6)


def composite(frame: np.ndarray, alpha: np.ndarray, smoke: np.ndarray, xy: Sequence[int], *, blur: float,
              motion: tuple[Sequence[float], float] | None, noise: float, rng: np.random.Generator,
              grain: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """The frame with the smoke window (*alpha*, premultiplied linear *smoke*, top-left *xy*) composited in linear
    light after the camera's optics: a Gaussian of *blur* px, the *motion* blur ``(direction, length px)``, then
    the sensor noise the smoke hid re-added (``noise * sqrt(1 - (1 - alpha)^2)``, so the smoke keeps the frame's
    noise level) with the frame's *grain* (the noise field blurred by that many px and rescaled to the same
    :func:`noise_sigma`: :func:`grain_sigma`; white noise in a frame whose own noise is coarser reads as speckle).
    Returns ``(frame uint8, the frame-sized alpha as composited)``."""
    fh, fw = frame.shape[:2]
    x0, y0 = int(xy[0]), int(xy[1])
    hh, ww = alpha.shape[:2]
    pad = int(math.ceil(3 * blur + (motion[1] if motion else 0.0))) + 2
    X0, Y0, X1, Y1 = max(0, x0 - pad), max(0, y0 - pad), min(fw, x0 + ww + pad), min(fh, y0 + hh + pad)
    A = np.zeros((Y1 - Y0, X1 - X0), np.float32)
    S = np.zeros((Y1 - Y0, X1 - X0, 3), np.float32)
    A[y0 - Y0:y0 - Y0 + hh, x0 - X0:x0 - X0 + ww] = alpha
    S[y0 - Y0:y0 - Y0 + hh, x0 - X0:x0 - X0 + ww] = smoke
    if blur > 0.25:
        A = cv2.GaussianBlur(A, (0, 0), blur)
        S = cv2.GaussianBlur(S, (0, 0), blur)
    if motion is not None:
        k = motion_kernel(motion[0], float(motion[1]))
        if k is not None:
            A = cv2.filter2D(A, -1, k, borderType=cv2.BORDER_CONSTANT)
            S = cv2.filter2D(S, -1, k, borderType=cv2.BORDER_CONSTANT)
    A = np.clip(A, 0.0, 1.0)
    bg = to_linear(frame[Y0:Y1, X0:X1])
    out_lin = bg * (1.0 - A[..., None]) + S
    out = to_srgb(out_lin)
    if noise > 0.05:
        amp = noise * np.sqrt(np.clip(1.0 - (1.0 - A) ** 2, 0.0, 1.0))
        field = rng.standard_normal(out.shape[:2]).astype(np.float32)
        if grain > 0.05 and min(field.shape) >= 16:
            field = cv2.GaussianBlur(field, (0, 0), float(grain))
            field /= max(noise_sigma(field * 32.0 + 128.0) / 32.0, 1e-3)
        out = out + field[..., None] * amp[..., None]
    res = frame.copy()
    res[Y0:Y1, X0:X1] = np.clip(np.round(out), 0, 255).astype(np.uint8)
    full = np.zeros((fh, fw), np.float32)
    full[Y0:Y1, X0:X1] = A
    return res, full


def encode_jpeg(img: np.ndarray, quality: int) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise OSError("jpeg encode failed")
    return buf.tobytes()


# --------------------------------------------------------------------------- #
# the c_ver tile
# --------------------------------------------------------------------------- #

#: DB-Net fires on a block whose mean visible alpha reaches this (the generator's simulated sensitivity range).
CVER_TAU = (0.08, 0.25)


def cver_region(visible_alpha: np.ndarray, rng: np.random.Generator, perturb: bool = True,
                ) -> tuple[int, int, int, int] | None:
    """The crop the product's c_ver path would cut around this plume: DB-Net blocks (``dbnet_grid``) whose mean
    visible alpha reaches a drawn sensitivity, their strongest component's bbox + 10 % each side (the generator's
    :func:`~.composite_dataset.simulate_dbnet_region`, its DB-Net imprecision included)."""
    from .composite_dataset import simulate_dbnet_region  # noqa: PLC0415

    return simulate_dbnet_region(visible_alpha, rng, tau=CVER_TAU, perturb=perturb)


def tile_of(frame: np.ndarray, crop: Sequence[int], size: int = 256) -> np.ndarray:
    """A crop as the confirmer sees it (``SmokeSegmenter._to_tensor``'s resize: area when shrinking, else
    linear)."""
    x0, y0, x1, y1 = (int(v) for v in crop)
    c = frame[y0:y1, x0:x1]
    interp = cv2.INTER_AREA if (c.shape[0] > size or c.shape[1] > size) else cv2.INTER_LINEAR
    return cv2.resize(c, (size, size), interpolation=interp)


def crop_upscale(crop: Sequence[int], size: int = 256) -> float:
    x0, y0, x1, y1 = (float(v) for v in crop)
    return float(size) / math.sqrt(max((x1 - x0) * (y1 - y0), 1.0))


# --------------------------------------------------------------------------- #
# plume quality: the round-6 defect classes, measured (calibrated on r6's 40 graded-by-eye fakes)
# --------------------------------------------------------------------------- #

#: Saturation: alpha above SAT_ALPHA has no texture left (a flat dark core); the share of the visible plume there.
SAT_ALPHA = 0.95
#: Structure is measured on the alpha at tile scale (the c_ver crop resized to TILE px): a difference of Gaussians
#: (DOG_SIGMAS tile px) and the silhouette at SIL_THRESHOLDS.
TILE = 256
DOG_SIGMAS = (1.5, 6.0)
SIL_THRESHOLDS = (0.3, 0.4, 0.5)
CORE_ALPHA = 0.5


def saturated_share(alpha: np.ndarray, vis: float = VISIBLE_ALPHA, sat: float = SAT_ALPHA) -> float:
    """The share of the visible plume (``alpha >= vis``) above *sat*."""
    a = np.asarray(alpha, np.float32)
    v = a[a >= vis]
    return float((v > sat).mean()) if v.size else 0.0


def saturation_cap(alpha: np.ndarray, max_share: float, vis: float = VISIBLE_ALPHA, sat: float = SAT_ALPHA,
                   lo: float = 0.05, hi: float = 20.0) -> float:
    """The largest optical-depth gain *k* (``1 - (1 - alpha) ** k``) keeping at most *max_share* of the visible
    plume above *sat*; bisection in log *k*."""
    a = np.clip(np.asarray(alpha, np.float64)[np.asarray(alpha) > 1e-3], 0.0, 1.0 - 1e-5)
    if a.size == 0:
        return hi

    def ok(k: float) -> bool:
        ak = 1.0 - (1.0 - a) ** k
        v = ak[ak >= vis]
        return (not v.size) or float((v > sat).mean()) <= max_share

    if ok(hi):
        return hi
    if not ok(lo):
        return lo
    x0, x1 = math.log(lo), math.log(hi)
    for _ in range(40):
        mid = 0.5 * (x0 + x1)
        if ok(math.exp(mid)):
            x0 = mid
        else:
            x1 = mid
    return math.exp(x0)


def tile_alpha(alpha_frame: np.ndarray, crop: Sequence[int], size: int = TILE) -> np.ndarray:
    """The frame alpha cut to the c_ver crop and resized as the tile is (:func:`tile_of`)."""
    x0, y0, x1, y1 = (int(v) for v in crop)
    c = np.ascontiguousarray(alpha_frame[y0:y1, x0:x1], np.float32)
    interp = cv2.INTER_AREA if (c.shape[0] > size or c.shape[1] > size) else cv2.INTER_LINEAR
    return cv2.resize(c, (size, size), interpolation=interp)


def structure_stats(alpha_tile: np.ndarray, vis: float = VISIBLE_ALPHA) -> dict[str, float]:
    """Internal structure of a plume at tile scale.

    ``bandpass``: the mean absolute difference of Gaussians (:data:`DOG_SIGMAS` px) over the visible plume, divided by
    its mean alpha -- billows and wisps have it, a smooth blob or a flat saturated core does not.
    ``core_bandpass``: the same over the plume's core (``alpha >= CORE_ALPHA``; 0 without one) -- the dense part is
    where a smooth smear shows (round 6's f034, f037, f015 lowest; no good fake below 0.0115).
    ``solidity``: the silhouette's largest component's area over its convex hull's (mean over
    :data:`SIL_THRESHOLDS`) -- a smudge is a convex blob (near 1), a plume is ragged.
    ``edge_irregularity``: that component's perimeter over its hull's (1 = convex and smooth)."""
    a = np.asarray(alpha_tile, np.float32)
    m = a >= vis
    out = {"bandpass": 0.0, "core_bandpass": 0.0, "solidity": 1.0, "edge_irregularity": 1.0}
    if int(m.sum()) < 16:
        return out
    dog = np.abs(cv2.GaussianBlur(a, (0, 0), DOG_SIGMAS[0]) - cv2.GaussianBlur(a, (0, 0), DOG_SIGMAS[1]))
    out["bandpass"] = float(dog[m].mean() / max(float(a[m].mean()), 1e-6))
    core = a >= CORE_ALPHA
    if int(core.sum()) >= 16:
        out["core_bandpass"] = float(dog[core].mean() / max(float(a[core].mean()), 1e-6))
    sols, irrs = [], []
    for t in SIL_THRESHOLDS:
        b = (a >= t).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
        if n < 2:
            continue
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[k, cv2.CC_STAT_AREA] < 16:
            continue
        comp = (lab == k).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        hull = cv2.convexHull(c)
        ha = float(cv2.contourArea(hull))
        if ha <= 0:
            continue
        sols.append(float(st[k, cv2.CC_STAT_AREA]) / ha)
        irrs.append(float(cv2.arcLength(c, True)) / max(float(cv2.arcLength(hull, True)), 1e-6))
    if sols:
        out["solidity"] = float(np.mean(sols))
        out["edge_irregularity"] = float(np.mean(irrs))
    return out


def polygon_iou(alpha_frame: np.ndarray, polygon: Sequence[Sequence[float]], thr: float = 0.5) -> float:
    """IoU of the ``alpha >= thr`` silhouette with a filled *polygon* (frame px) -- a plume shaped like the vehicle's
    rear face is smoke trapped in its wake, a rectangle no real plume shows."""
    sil = np.asarray(alpha_frame) >= thr
    poly = np.zeros(sil.shape, np.uint8)
    cv2.fillPoly(poly, [np.round(np.asarray(polygon, np.float64)).astype(np.int32)], 1)
    p = poly.astype(bool)
    union = int((sil | p).sum())
    return float((sil & p).sum()) / union if union else 0.0


def lift_stats(vis: np.ndarray, box: Sequence[float], line_y: float) -> dict[str, float]:
    """How the visible plume sits against the bumper line (frame row *line_y*): ``below_share`` (its pixels below
    the line), ``extent`` (its height over the box height) and ``rise`` (how far it reaches above the line, in box
    heights; 0 when it stays under it)."""
    ys, _xs = np.nonzero(vis)
    bh = float(box[3])
    if len(ys) == 0:
        return {"below_share": 1.0, "extent": 0.0, "rise": 0.0}
    return {"below_share": float((ys + 0.5 > line_y).mean()), "extent": float(ys.max() - ys.min() + 1) / bh,
            "rise": max(0.0, (float(line_y) - float(ys.min())) / bh)}


def dispersion(vis: np.ndarray, anchor: Sequence[float], trail: Sequence[float]) -> float:
    """How the visible plume widens along its trail: its width across *trail* (5-95 % spread) in the far quarter of
    its length over the near quarter (from *anchor*; the length is the 2-98 % spread along *trail*).  0 when too
    small to say.  Diagnostic: on round 6 it did not separate the columns the grader failed from the good plumes
    (in rear views the trail runs into the frame's bottom and the ego line)."""
    ys, xs = np.nonzero(vis)
    if len(xs) < 40:
        return 0.0
    t = np.asarray(trail, np.float64)
    t = t / max(float(np.linalg.norm(t)), 1e-9)
    dx, dy = xs - float(anchor[0]), ys - float(anchor[1])
    u, w = dx * t[0] + dy * t[1], -dx * t[1] + dy * t[0]
    lo, hi = np.percentile(u, 2), np.percentile(u, 98)
    q = (hi - lo) / 4.0

    def width(a: float, b: float) -> float:
        m = (u >= a) & (u < b)
        return float(np.percentile(w[m], 95) - np.percentile(w[m], 5)) if int(m.sum()) >= 10 else 0.0

    return width(hi - q, hi + 1e-6) / max(width(lo, lo + q), 1.0)


def frame_side(x: float, box: Sequence[float]) -> str:
    """Where frame column *x* lies on the box: ``left`` / ``centre`` / ``right`` (thirds)."""
    r = (float(x) - float(box[0])) / max(float(box[2]), 1e-6)
    return "left" if r < 1.0 / 3.0 else ("right" if r > 2.0 / 3.0 else "centre")

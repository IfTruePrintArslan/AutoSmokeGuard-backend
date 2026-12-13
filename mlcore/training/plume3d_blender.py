"""Round 6: the Blender side of the 3D exhaust-plume source (:mod:`.plume3d` writes its spec, reads its output).

Run headless, one sim per call::

    blender -b --factory-startup --python mlcore/training/plume3d_blender.py -- --spec SPEC.json --out DIR

What it builds, in the GROUND frame (metres; +Y the vehicle's heading, +X its right, +Z up, the road at Z=0; the rear
face starts at Y=0):

* still air in a fixed Mantaflow GAS domain with a closed floor (the road: the plume spreads along it and never
  sinks below it) and open sides;
* a keyframed rig driving forward through it at the vehicle's speed (the relative wind, 1.5-10 m/s) and crabbing at
  the crosswind, carrying the body and wheels (collision effectors, with subframes: their wake is simulated), the
  tailpipe emitters and the cameras -- the plume is what a moving vehicle leaves behind, not a shape imposed on it
  (an inflow "wind" through a vehicle-frame domain does not move the air: its zero density sets no velocity);
* one or two tailpipe emitters under the rear bumper with an exit velocity (backward, level or down, a little
  sideways), a temperature (heat buoyancy), a density, and a per-frame emission schedule (steady or puffing),
  keyframed so the cache is never invalidated; the emitted density is broken up by a moving cloud texture;
* Cycles renders the volume (Principled Volume: soot absorption-dominated, two-stroke mist scattering-dominated)
  with a transparent film, so the alpha is exact (1 - transmittance) and no matting is needed;
* two layers per output, for depth-aware occlusion by the REAL vehicle (:func:`.plume3d.depth_composite`): ``full``
  (every bit of smoke; the body hides nothing from the camera) and ``near`` (only the smoke in front of the rear
  plane: a camera-only holdout plane at the rear face, riding on the rig).  A camera ray behind the vehicle crosses
  that plane once, so all of its near smoke lies in front of all of its far smoke: inside the real vehicle's
  silhouette the composite takes ``near`` (smoke trailing towards the camera is drawn over the bumper and boot,
  attenuated only by its own alpha), outside it ``full``.

Disk: the REPLAY cache keeps only the frames a forward step can still read (the previous one); the rest are deleted
as the sim advances and the whole cache when its renders are written (``--keep-cache`` / ``--reuse-cache`` keep it).

Channel-separated lighting: the smoke is grey, so light transport is linear per colour channel and one render holds
three lighting components -- R: the sky dome (radiance 1 from above the horizon), G: the road (an emitting,
non-reflecting floor of radiance 1, invisible to the camera), B: the sun (a white Lambertian surface facing it has
radiance 1).  :mod:`.plume3d` relights a render to a scene as ``R * sky + G * ground + B * sun``.  The vehicle body
is invisible to camera rays (the real vehicle's mask does the hiding, in the composite) and a dark diffuse body for
every other ray (it shades the smoke in its wake and in its shadow).

Outputs, per (view, frame): ``<sim>_<view>_f<frame>.png`` (the full layer) and ``<sim>_<view>_f<frame>_near.png``
(the near layer), 16-bit RGBA, linear, straight alpha, and one ``<sim>_renders.json`` with, per output, both files,
the emitter pixel(s), the travel direction in the image, the vehicle box and rear-face polygon in render pixels, the
bumper line, the camera and the spec.  Everything is a function of the
spec (seeded) -- up to Mantaflow's threaded solver, which is not bitwise deterministic (a rerun reproduces the
parameters and the statistics, not the pixels; keep the renders).
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import time

import numpy as np

try:
    import bpy  # type: ignore[import-not-found]
    from bpy_extras.object_utils import world_to_camera_view  # type: ignore[import-not-found]
    from mathutils import Vector  # type: ignore[import-not-found]
except ImportError:  # imported outside Blender (the tests): only the file helpers work
    bpy = world_to_camera_view = Vector = None

RENDERS_SCHEMA = "asg.r6_renders/2"
#: The layers rendered per (view, frame): every bit of smoke, and only the smoke in front of the rear plane.
LAYERS = ("full", "near")


def _args() -> dict:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    out = {"spec": None, "out": None, "cache": None, "keep_cache": False, "reuse_cache": False, "prune": True}
    i = 0
    while i < len(argv):
        k = argv[i]
        if k in ("--spec", "--out", "--cache"):
            out[k[2:]] = argv[i + 1]
            i += 2
        elif k == "--keep-cache":
            out["keep_cache"] = True
            i += 1
        elif k == "--reuse-cache":  # replay a kept cache of the same spec (a render-settings change only)
            out["reuse_cache"] = out["keep_cache"] = True
            i += 1
        elif k == "--no-prune":  # keep every cached frame while simulating (more disk)
            out["prune"] = False
            i += 1
        else:
            raise SystemExit(f"unknown argument {k}")
    if not out["spec"] or not out["out"]:
        raise SystemExit("usage: ... -- --spec SPEC.json --out DIR [--cache DIR] [--keep-cache] [--reuse-cache] "
                         "[--no-prune]")
    return out


#: A cache file's frame number: Mantaflow names them ``fluid_<kind>_<frame:04d>.<ext>``.
_CACHE_FRAME = re.compile(r"_(\d{4})\.[A-Za-z0-9.]+$")
#: The cache subfolders holding per-frame grids (``config`` is tiny and kept).
_CACHE_FRAME_DIRS = ("data", "noise")


def prune_cache(cache_dir: str, keep_from: int) -> int:
    """Delete the cached frames before *keep_from* (grids and noise); the bytes freed.  A forward REPLAY step reads
    only the previous frame, so ``keep_from = frame - 1`` keeps everything the sim can still need."""
    freed = 0
    for sub in _CACHE_FRAME_DIRS:
        d = os.path.join(cache_dir, sub)
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            m = _CACHE_FRAME.search(fn)
            if m and int(m.group(1)) < int(keep_from):
                p = os.path.join(d, fn)
                try:
                    freed += os.path.getsize(p)
                    os.remove(p)
                except OSError:
                    pass
    return freed


def dir_mb(path: str) -> float:
    return sum(os.path.getsize(os.path.join(dp, fn)) for dp, _d, fns in os.walk(path) for fn in fns) / 1e6


#: The density probe (per view and render frame, before the real renders): the visible plume's target mean opacity
#: (the real plumes' alpha_mean, item-weighted p25-p75 midpoint), the most of it allowed above SAT_ALPHA, and the
#: visibility floor -- the same definitions as plume3d.opacity_gain.
PROBE_TARGET = 0.42
PROBE_SAT_MAX = 0.10
SAT_ALPHA = 0.95
VIS_ALPHA = 0.10


def _vis_stats(a: np.ndarray, c: float) -> tuple[float, float]:
    ac = 1.0 - (1.0 - a) ** c
    v = ac[ac >= VIS_ALPHA]
    if v.size == 0:
        return 0.0, 0.0
    return float(v.mean()), float((v > SAT_ALPHA).mean())


def height_profile(density: np.ndarray, z_edges: np.ndarray, y_centres: np.ndarray, rear_y: float,
                   trail_m: float = 6.0, n_bins: int = 24) -> dict:
    """The smoke's height profile: its density-weighted centroid height, the 50th and 90th percentile heights (the
    height below which that share of its mass lies) and a binned mass profile -- over the smoke from the rear face
    (*rear_y*, ground frame) back *trail_m* m (the part a rear view shows), and over all of it.
    *density* is ``(nz, ny, nx)``; *z_edges* the cells' heights (``nz + 1``); *y_centres* the rows' Y (``ny``)."""
    d = np.clip(np.asarray(density, np.float64), 0.0, None)
    zc = 0.5 * (z_edges[:-1] + z_edges[1:])
    out = {}
    for name, ysel in (("trail", (y_centres <= rear_y) & (y_centres >= rear_y - trail_m)),
                       ("all", np.ones_like(y_centres, bool))):
        m = d[:, ysel, :].sum(axis=(1, 2)) if ysel.any() else np.zeros(len(zc))
        tot = float(m.sum())
        if tot <= 0:
            out[name] = {"mass": 0.0, "centroid_z": None, "p50_z": None, "p90_z": None}
            continue
        cdf = np.cumsum(m) / tot
        zq = lambda q: float(np.interp(q, np.concatenate([[0.0], cdf]), z_edges))  # noqa: E731
        hb = np.linspace(float(z_edges[0]), float(z_edges[-1]), n_bins + 1)
        prof = np.histogram(zc, bins=hb, weights=m)[0] / tot
        out[name] = {"mass": round(tot, 3), "centroid_z": round(float((zc * m).sum() / tot), 4),
                     "p50_z": round(zq(0.5), 4), "p90_z": round(zq(0.9), 4),
                     "bins_z": [round(float(x), 3) for x in hb], "profile": [round(float(x), 4) for x in prof]}
    return out


def density_factor(alpha: np.ndarray, target: float = PROBE_TARGET, sat_max: float = PROBE_SAT_MAX,
                   lo: float = 0.03, hi: float = 30.0) -> float:
    """The factor *c* on the smoke's extinction (``alpha' = 1 - (1 - alpha) ** c``, exact: transmittance is
    ``exp(-c tau)``) that gives the probe's visible plume (``alpha' >= VIS_ALPHA``) the mean opacity *target*, lowered
    until at most *sat_max* of it is above SAT_ALPHA (a saturated core has no texture left to show).  Bisection in
    log *c*; clamped to ``[lo, hi]``; 1 without smoke."""
    a = np.clip(np.asarray(alpha, np.float64), 0.0, 1.0 - 1e-5)
    a = a[a > 1e-3]
    if a.size < 16:
        return 1.0

    def largest(ok) -> float:  # the largest c in [lo, hi] with ok(c) (ok holds for small c, fails for large)
        x0, x1 = math.log(lo), math.log(hi)
        if ok(hi):
            return hi
        if not ok(lo):
            return lo
        for _ in range(40):
            mid = 0.5 * (x0 + x1)
            if ok(math.exp(mid)):
                x0 = mid
            else:
                x1 = mid
        return math.exp(x0)

    c_target = largest(lambda c: _vis_stats(a, c)[0] <= target)
    c_sat = largest(lambda c: _vis_stats(a, c)[1] <= sat_max)
    return float(np.clip(min(c_target, c_sat), lo, hi))


def _box(name: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> bpy.types.Object:
    mesh = bpy.data.meshes.new(name)
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    f = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    mesh.from_pydata(v, [], f)
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _rear_quad(name: str, half_w: float, z0: float, z1: float) -> bpy.types.Object:
    """A vertical quad in the plane Y = 0, facing -Y (the camera side)."""
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(-half_w, 0.0, z0), (half_w, 0.0, z0), (half_w, 0.0, z1), (-half_w, 0.0, z1)], [],
                     [(0, 1, 2, 3)])
    mesh.update()
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def _hide_from_render(ob: bpy.types.Object) -> None:
    for attr in ("visible_camera", "visible_diffuse", "visible_glossy", "visible_transmission",
                 "visible_volume_scatter", "visible_shadow"):
        setattr(ob, attr, False)


def _emitter(name: str, centre: tuple, radius: float) -> bpy.types.Object:
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, location=centre, segments=16, ring_count=8)
    ob = bpy.context.object
    ob.name = name
    _hide_from_render(ob)
    return ob


def _materials(spec: dict) -> dict:
    soot = spec["soot"]
    # the smoke: Principled Volume on the domain's density grid
    smoke = bpy.data.materials.new("smoke")
    smoke.use_nodes = True
    nt = smoke.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    pv = nt.nodes.new("ShaderNodeVolumePrincipled")
    alb = float(soot["albedo"])
    pv.inputs["Color"].default_value = (alb, alb, alb, 1.0)
    pv.inputs["Absorption Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    pv.inputs["Density"].default_value = float(soot["density_scale"])
    pv.inputs["Anisotropy"].default_value = float(soot["anisotropy"])
    pv.inputs["Density Attribute"].default_value = "density"
    nt.links.new(pv.outputs["Volume"], out.inputs["Volume"])
    # the body: a holdout for camera rays, a dark grey diffuse for every other ray
    body = bpy.data.materials.new("body")
    body.use_nodes = True
    nt = body.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lp = nt.nodes.new("ShaderNodeLightPath")
    hold = nt.nodes.new("ShaderNodeHoldout")
    dif = nt.nodes.new("ShaderNodeBsdfDiffuse")
    g = float(spec.get("body_albedo", 0.12))
    dif.inputs["Color"].default_value = (g, g, g, 1.0)
    mix = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs["Fac"])
    nt.links.new(dif.outputs["BSDF"], mix.inputs[1])
    nt.links.new(hold.outputs["Holdout"], mix.inputs[2])
    nt.links.new(mix.outputs["Shader"], out.inputs["Surface"])
    # the road: emits G = 1, reflects nothing
    road = bpy.data.materials.new("road")
    road.use_nodes = True
    nt = road.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (0.0, 1.0, 0.0, 1.0)
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    # the rear plane, for the near layer: a holdout (camera rays only: it ends them, the film stays transparent)
    plane = bpy.data.materials.new("rear_plane_holdout")
    plane.use_nodes = True
    nt = plane.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    hold = nt.nodes.new("ShaderNodeHoldout")
    nt.links.new(hold.outputs["Holdout"], out.inputs["Surface"])
    return {"smoke": smoke, "smoke_volume": pv, "body": body, "road": road, "rear_plane": plane}


def _world() -> None:
    world = bpy.data.worlds.new("sky")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background") or nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (1.0, 0.0, 0.0, 1.0)
    bg.inputs["Strength"].default_value = 1.0
    out = nt.nodes.get("World Output") or nt.nodes.new("ShaderNodeOutputWorld")
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def _sun(light: dict) -> None:
    sun_data = bpy.data.lights.new("sun", type="SUN")
    sun_data.color = (0.0, 0.0, 1.0)
    sun_data.energy = math.pi          # a white Lambertian surface facing it: radiance 1
    sun_data.angle = math.radians(float(light.get("sun_angle", 6.0)))
    sun = bpy.data.objects.new("sun", sun_data)
    bpy.context.scene.collection.objects.link(sun)
    el, az = math.radians(float(light["sun_elev"])), math.radians(float(light["sun_az"]))
    # direction the light travels: from the sun (elevation el, azimuth az from +Y towards +X) down to the scene
    d = Vector((-math.cos(el) * math.sin(az), -math.cos(el) * math.cos(az), -math.sin(el)))
    sun.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def _schedule(spec: dict, n_frames: int) -> list[float]:
    """The emission multiplier per frame (1-based): steady (1), or puffing -- pulses of ``duty`` x ``period_s``
    at 1 over a ``base`` level, each pulse's peak jittered by ``jitter`` (deterministic: the spec carries the
    per-pulse peaks)."""
    fps = float(spec["fps"])
    puff = spec.get("puff")
    if not puff:
        return [1.0] * (n_frames + 1)
    period, duty, base = float(puff["period_s"]), float(puff["duty"]), float(puff["base"])
    peaks = list(puff.get("peaks") or [1.0])
    phase = float(puff.get("phase", 0.0))
    out = [0.0]
    for f in range(1, n_frames + 1):
        t = f / fps + phase * period
        k = int(t // period)
        u = (t - k * period) / period
        pk = float(peaks[k % len(peaks)])
        if u < duty:  # a smooth pulse: rise over its first third, fall over the rest
            s = math.sin(math.pi * u / duty) ** 2
            out.append(base + (pk - base) * s)
        else:
            out.append(base)
    return out


def _rig_track(spec: dict) -> tuple[list[float], list[float]]:
    """The rig's ground position (x, y) per frame (1-based; index 0 unused): it moves at the vehicle's speed
    (``wind``, m/s) along +Y and crabs at ``-crosswind`` along X -- in the air's frame a crosswind is the vehicle
    drifting the other way, so the plume drifts to ``+crosswind`` side of it."""
    fps, n = float(spec["fps"]), int(spec["frames"])
    v, c = float(spec["wind"]), float(spec.get("crosswind", 0.0))
    xs, ys = [0.0], [0.0]
    for f in range(1, n + 1):
        t = (f - 1) / fps
        xs.append(-c * t)
        ys.append(v * t)
    return xs, ys


def build(spec: dict, cache_dir: str) -> dict:
    """The scene in the GROUND frame: still air, the vehicle (a rig with its body, wheels, tailpipes and cameras)
    driving through it at the relative-wind speed, so its wake and the plume it leaves behind are simulated, not
    imposed."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    fps = int(spec["fps"])
    n_frames = int(spec["frames"])
    scene.render.fps = fps
    scene.frame_start, scene.frame_end = 1, n_frames
    scene.unit_settings.system = "METRIC"
    scene.gravity = (0.0, 0.0, -9.81)
    mats = _materials(spec)
    _world()
    _sun(spec["light"])

    veh = spec["vehicle"]
    W, H, L = float(veh["width"]), float(veh["height"]), float(veh["length"])
    clr = float(veh["clearance"])
    dom = spec["domain"]
    behind, ahead = float(dom["behind"]), float(dom["ahead"])
    hw, top = float(dom["half_width"]), float(dom["height"])
    xs, ys = _rig_track(spec)

    rig = bpy.data.objects.new("rig", None)
    scene.collection.objects.link(rig)
    for f in range(1, n_frames + 1):
        rig.location = (xs[f], ys[f], 0.0)
        rig.keyframe_insert(data_path="location", frame=f)
    for fc in _fcurves(rig.animation_data.action):
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
        fc.extrapolation = "LINEAR"

    def attach(ob: bpy.types.Object) -> None:
        ob.parent = rig

    # the road (lighting only, fixed) and the vehicle body (moving collision effector + render holdout)
    road = _box("road", -60.0, 60.0, -80.0, 120.0, -0.02, 0.0)
    road.data.materials.append(mats["road"])
    road.visible_camera = False
    cell = (behind + ahead + max(ys)) / float(dom["res"])
    step = max(abs(float(spec["wind"])), abs(float(spec.get("crosswind", 0.0)))) / fps
    sub = int(min(12, max(1, math.ceil(step / max(cell, 1e-3)))))
    body = _box("body", -W / 2, W / 2, 0.0, L, clr, H)
    body.data.materials.append(mats["body"])
    attach(body)
    effectors = [body]
    wr = float(veh.get("wheel_radius", 0.32))
    for sx in (-1, 1):
        xc = (W / 2 - 0.14) * sx   # the tyre's centre line, 0.14 m in from the body side; 0.24 m wide
        wb = _box(f"wheel_{sx}", xc - 0.12, xc + 0.12, 0.55, 0.55 + 2 * wr, 0.0, clr + 0.02)
        wb.data.materials.append(mats["body"])
        attach(wb)
        effectors.append(wb)
    for ob in effectors:
        ob.visible_camera = False  # the real vehicle's mask hides the far smoke (plume3d.depth_composite)
        m = ob.modifiers.new("Fluid", "FLUID")
        m.fluid_type = "EFFECTOR"
        es = m.effector_settings
        es.effector_type = "COLLISION"
        es.use_effector = True
        es.subframes = sub
        if hasattr(es, "use_plane_init"):
            es.use_plane_init = False

    # the rear plane (Y = 0 on the rig, the rear face's plane, far wider and taller than anything in view): seen
    # by camera rays only, and only for the near layer (hidden from the render otherwise); not a fluid object
    rp = _rear_quad("rear_plane", 60.0, -5.0, 60.0)
    rp.data.materials.append(mats["rear_plane"])
    for attr in ("visible_diffuse", "visible_glossy", "visible_transmission", "visible_volume_scatter",
                 "visible_shadow"):
        setattr(rp, attr, False)
    rp.hide_render = True
    attach(rp)

    # the domain: fixed in the ground frame, from behind the rear face's start to past its end
    y0, y1 = -behind, max(ys) + ahead
    x_lo = min(xs) - hw
    x_hi = max(xs) + hw
    domo = _box("domain", x_lo, x_hi, y0, y1, 0.0, top)
    domo.data.materials.append(mats["smoke"])
    md = domo.modifiers.new("Fluid", "FLUID")
    md.fluid_type = "DOMAIN"
    ds = md.domain_settings
    ds.domain_type = "GAS"
    ds.resolution_max = int(dom["res"])
    ds.use_adaptive_domain = False
    for side in ("front", "back", "right", "left", "top"):
        setattr(ds, f"use_collision_border_{side}", False)
    ds.use_collision_border_bottom = True
    ds.alpha = float(spec["alpha"])
    ds.beta = float(spec["beta"])
    ds.vorticity = float(spec["vorticity"])
    ds.use_dissolve_smoke = bool(spec["dissolve"]["speed"] > 0)
    if ds.use_dissolve_smoke:
        ds.dissolve_speed = int(spec["dissolve"]["speed"])
        ds.use_dissolve_smoke_log = bool(spec["dissolve"].get("log", True))
    nz = spec.get("noise")
    ds.use_noise = bool(nz)
    if nz:
        ds.noise_scale = int(nz["scale"])
        ds.noise_strength = float(nz["strength"])
        ds.noise_pos_scale = float(nz["pos_scale"])
        ds.noise_time_anim = float(nz["time_anim"])
    ds.cfl_condition = float(spec.get("cfl", 3.0))
    ds.use_adaptive_timesteps = True
    ds.timesteps_max = int(spec.get("timesteps_max", 8))
    ds.timesteps_min = 1
    ds.cache_directory = cache_dir
    ds.cache_type = "REPLAY"
    ds.cache_frame_start, ds.cache_frame_end = 1, n_frames
    ds.cache_data_format = "OPENVDB"
    ds.cache_noise_format = "OPENVDB"
    ds.openvdb_data_depth = "16"
    ds.openvdb_cache_compress_type = "BLOSC"

    # the tailpipes: inflow emitters riding on the rig; the exhaust leaves with the pipe's own (ground) velocity
    # plus its exit velocity relative to the pipe
    sched = _schedule(spec, n_frames)
    tex = bpy.data.textures.new("emit_noise", type="CLOUDS")
    tex.noise_scale = float(spec.get("emit_noise_scale", 0.15))
    tex.noise_depth = 2
    emitters = []
    for i, p in enumerate(spec["pipes"]):
        c = (float(p["x"]), float(p["y"]), float(p["z"]))
        em = _emitter(f"pipe_{i}", c, float(p["radius"]))
        attach(em)
        fm = em.modifiers.new("Fluid", "FLUID")
        fm.fluid_type = "FLOW"
        fs = fm.flow_settings
        fs.flow_type = "SMOKE"
        fs.flow_behavior = "INFLOW"
        fs.flow_source = "MESH"
        fs.volume_density = 1.0
        fs.surface_distance = float(p.get("surface_distance", 0.6))
        fs.smoke_color = (1.0, 1.0, 1.0)
        fs.subframes = sub
        fs.use_initial_velocity = True
        fs.velocity_factor = 1.0
        fs.velocity_normal = 0.0
        d = Vector(p["dir"]).normalized()
        fs.use_texture = True
        fs.noise_texture = tex
        fs.texture_map_type = "AUTO"
        fs.texture_size = float(spec.get("emit_noise_size", 1.0))
        dens, temp, v = float(spec["density"]), float(spec["temperature"]), float(spec["exit_speed"])
        path = 'modifiers["Fluid"].flow_settings'
        for f in range(1, n_frames + 1):
            k = sched[f]
            fs.density = dens * k
            fs.temperature = temp * (0.4 + 0.6 * k)
            fs.velocity_coord = tuple(float(x) for x in (d * (v * (0.35 + 0.65 * k))))
            fs.texture_offset = 0.37 * f
            for prop in ("density", "temperature", "velocity_coord", "texture_offset"):
                em.keyframe_insert(data_path=f"{path}.{prop}", frame=f)
        if em.animation_data and em.animation_data.action:
            for fc in _fcurves(em.animation_data.action):
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
        emitters.append(em.name)
    return {"domain": domo.name, "rig": rig.name, "rear_plane": rp.name, "smoke_volume": mats["smoke_volume"].name,
            "emitters": emitters, "schedule": sched[1:], "subframes": sub,
            "cell_m": round(cell, 4), "domain_box": [x_lo, x_hi, y0, y1, 0.0, top]}


def _fcurves(action):
    """The F-curves of an action (Blender 4.4+ layered actions, else the legacy list)."""
    if hasattr(action, "fcurves") and len(getattr(action, "fcurves", [])):
        return list(action.fcurves)
    out = []
    for layer in getattr(action, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out.extend(bag.fcurves)
    return out


def _setup_render(spec: dict) -> None:
    scene = bpy.context.scene
    r = spec["render"]
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    dev = r.get("device", "METAL")
    try:
        prefs.compute_device_type = dev
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == dev
        scene.cycles.device = "GPU" if dev != "NONE" else "CPU"
    except Exception:  # noqa: BLE001
        scene.cycles.device = "CPU"
    scene.cycles.samples = int(r["samples"])
    scene.cycles.use_adaptive_sampling = bool(r.get("adaptive", True))
    scene.cycles.adaptive_threshold = float(r.get("adaptive_threshold", 0.01))
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = int(r.get("bounces", 6))
    scene.cycles.volume_bounces = int(r.get("volume_bounces", 4))
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.volume_step_rate = float(r.get("volume_step_rate", 1.0))
    if hasattr(scene.cycles, "volume_biased"):  # Blender 5: ray marching instead of null-scattering tracking
        scene.cycles.volume_biased = bool(r.get("volume_biased", False))
    scene.cycles.seed = int(spec["seed"]) % 100000
    if hasattr(scene.cycles, "filter_width"):
        scene.cycles.filter_width = 1.2
    scene.render.film_transparent = True
    scene.render.resolution_x, scene.render.resolution_y = int(r["w"]), int(r["h"])
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "16"
    scene.view_settings.view_transform = "Raw"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.render.use_motion_blur = False


def view_dof(view: dict) -> dict | None:
    """The camera's depth of field for a *view* (pure Python; ``None`` when the view has no ``dof``, as mid views
    have none): focused on the rear face's centre -- the point ``(0, 0, dof.focus_z)`` of the rig, the camera
    standing *dist* m from the rear face's centre at azimuth *az* and *height* m up -- at f-stop ``dof.fstop``."""
    dof = view.get("dof")
    if not dof:
        return None
    az = math.radians(float(view["az"]))
    d, h = float(view["dist"]), float(view["height"])
    cam = (d * math.sin(az), -d * math.cos(az), h)
    focus = (0.0, 0.0, float(dof["focus_z"]))
    return {"use_dof": True, "focus_distance": math.dist(cam, focus), "aperture_fstop": float(dof["fstop"])}


def variant_material(spec: dict, var: dict) -> dict:
    """A render variant's material (pure Python): the same smoke with another single-scattering albedo, so the
    volume's colour is grey (``color``) -- the render's R / G / B are the sky / road / sun components (channel-
    separated light), and a coloured volume would mix them.  The variant's ``tint`` and ``polarity`` (the spec's
    soot's when the variant has none, as r6c-spike variants) are recorded for the composite, which applies the tint
    when it relights the render (:func:`.plume3d.relight`), as it does the soot's own tint."""
    soot = spec["soot"]
    alb = float(var["albedo"])
    return {"name": var["name"], "albedo": alb, "color": (alb, alb, alb, 1.0),
            "tint": [float(t) for t in var.get("tint", soot["tint"])],
            "polarity": str(var.get("polarity", soot.get("polarity", "dark")))}


def _camera(view: dict, rig: bpy.types.Object) -> bpy.types.Object:
    """A camera on the rig (it follows the vehicle, as a dashcam following it does): *dist* m behind the rear face's
    centre at azimuth *az* (deg; + = to the vehicle's right), *height* m up, aimed at a point *aim_back* m behind the
    rear face at *aim_z* m; its horizontal field spans *span* m at the aim point.  Depth of field when the view
    carries ``dof`` (:func:`view_dof`)."""
    az = math.radians(float(view["az"]))
    d, h = float(view["dist"]), float(view["height"])
    pos = Vector((d * math.sin(az), -d * math.cos(az), h))
    aim = Vector((0.0, -float(view.get("aim_back", 1.0)), float(view.get("aim_z", 0.45))))
    cam_data = bpy.data.cameras.new(f"cam_{view['name']}")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    span = float(view["span"])
    dist_aim = (aim - pos).length
    cam_data.lens = cam_data.sensor_width * dist_aim / span
    cam_data.clip_start = 0.5
    cam_data.clip_end = 200.0
    dof = view_dof(view)
    if dof is not None:  # p20 close range: focused on the rear face, the smoke near the camera blurred
        cam_data.dof.use_dof = True
        cam_data.dof.focus_distance = dof["focus_distance"]
        cam_data.dof.aperture_fstop = dof["aperture_fstop"]
    cam = bpy.data.objects.new(f"cam_{view['name']}", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    cam.parent = rig
    cam.location = pos
    cam.rotation_euler = (aim - pos).to_track_quat("-Z", "Y").to_euler()
    return cam


def _px(scene, cam, rig, co) -> list[float]:
    """Pixel (x, y from the top-left) and depth of a point given in the rig's (vehicle's) frame."""
    v = world_to_camera_view(scene, cam, rig.matrix_world @ Vector(co))
    return [float(v.x) * scene.render.resolution_x, (1.0 - float(v.y)) * scene.render.resolution_y, float(v.z)]


def _geometry(scene, cam, rig, spec: dict, view: dict) -> dict:
    veh = spec["vehicle"]
    W, H, L = float(veh["width"]), float(veh["height"]), float(veh["length"])
    corners = [(x, y, z) for x in (-W / 2, W / 2) for y in (0.0, L) for z in (0.0, H)]
    pts = [_px(scene, cam, rig, c) for c in corners]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    rear = [_px(scene, cam, rig, c) for c in ((-W / 2, 0.0, 0.0), (W / 2, 0.0, 0.0), (W / 2, 0.0, H),
                                               (-W / 2, 0.0, H))]
    bz = float(veh["bumper_z"])
    bumper = [_px(scene, cam, rig, (-W / 2, 0.0, bz)), _px(scene, cam, rig, (W / 2, 0.0, bz))]
    pipes = []
    for p in spec["pipes"]:
        e = _px(scene, cam, rig, (p["x"], p["y"], p["z"]))
        f = _px(scene, cam, rig, (p["x"], p["y"] + 1.0, p["z"]))
        b = _px(scene, cam, rig, (p["x"], p["y"] - 1.0, p["z"]))
        dx, dy = f[0] - e[0], f[1] - e[1]
        n = math.hypot(dx, dy) or 1.0
        bx, by = b[0] - e[0], b[1] - e[1]
        nb = math.hypot(bx, by) or 1.0
        pipes.append({"px": e[:2], "depth": e[2], "travel_dir": [dx / n, dy / n], "trail_dir": [bx / nb, by / nb],
                      "side": "near" if (float(view["az"]) * float(p["x"]) > 0) else
                      ("far" if float(view["az"]) * float(p["x"]) < 0 else "centre")})
    rc = sum(p[0] for p in rear) / 4.0
    bx0, bx1 = min(xs), max(xs)
    rel = (rc - bx0) / max(bx1 - bx0, 1e-6)
    label = "r" if abs(float(view["az"])) < 12.0 else ("qL" if rel < 0.5 else "qR")
    return {"vehicle_box": [bx0, min(ys), bx1 - bx0, max(ys) - min(ys)], "rear_face": [p[:2] for p in rear],
            "bumper_line": [p[:2] for p in bumper], "pipes": pipes, "view": label, "rear_centre_rel": rel,
            "ground_contact_y": max(ys)}


def domain_height_profile(domo, rig, trail_m: float = 6.0) -> dict:
    """:func:`height_profile` of the domain's smoke density at the current frame (Mantaflow's grid, x fastest; the
    noise upres grid when there is one), the rear face at the rig's current Y."""
    ev = domo.evaluated_get(bpy.context.evaluated_depsgraph_get())  # the grids live on the evaluated object
    ds = ev.modifiers["Fluid"].domain_settings
    res = [int(r) for r in ds.domain_resolution]
    grid = np.asarray(ds.density_grid[:], np.float32)
    n = res[0] * res[1] * res[2]
    if grid.size == 0 or n == 0:
        return {"error": "no density grid"}
    scale = int(round((grid.size / n) ** (1.0 / 3.0)))
    rx, ry, rz = (r * scale for r in res)
    if rx * ry * rz != grid.size:
        return {"error": f"grid size {grid.size} vs res {res}"}
    d = grid.reshape(rz, ry, rx)
    corners = [domo.matrix_world @ Vector(c) for c in domo.bound_box]
    lo = [min(c[i] for c in corners) for i in range(3)]
    hi = [max(c[i] for c in corners) for i in range(3)]
    z_edges = np.linspace(lo[2], hi[2], rz + 1)
    y_edges = np.linspace(lo[1], hi[1], ry + 1)
    out = height_profile(d, z_edges, 0.5 * (y_edges[:-1] + y_edges[1:]), float(rig.matrix_world.translation[1]),
                         trail_m)
    out["grid"] = [rx, ry, rz]
    return out


def _render_alpha(path: str) -> np.ndarray:
    """Render the current camera to *path* and return its alpha (rows top-down)."""
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size
    px = np.empty(w * h * 4, np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    return px.reshape(h, w, 4)[::-1, :, 3]


def probe_density(spec: dict, pv, base: float, probe_path: str) -> tuple[float, dict]:
    """Set the smoke's density for the current camera and frame from cheap low-resolution probes of the full
    layer (spec ``render.density_probe``: resolution %, samples, iterations): the factor on *base* that brings the
    visible plume to the target opacity with at most PROBE_SAT_MAX of it saturated (:func:`density_factor`).  A
    saturated probe hides the core's true optical depth, so it is probed again at the new density until the
    correction is under 10 %.  Returns the factor and the last probe's statistics."""
    cfg = spec["render"].get("density_probe") or {}
    scene = bpy.context.scene
    keep = (scene.render.resolution_percentage, scene.cycles.samples, scene.cycles.use_adaptive_sampling)
    scene.render.resolution_percentage = int(cfg.get("res_pct", 25))
    scene.cycles.samples = int(cfg.get("samples", 16))
    scene.cycles.use_adaptive_sampling = False
    target, sat_max = float(cfg.get("target", PROBE_TARGET)), float(cfg.get("sat_max", PROBE_SAT_MAX))
    c_tot, stats = 1.0, {}
    try:
        for it in range(int(cfg.get("iterations", 3))):
            pv.inputs["Density"].default_value = base * c_tot
            a = np.clip(_render_alpha(probe_path), 0.0, 1.0)
            m, sat = _vis_stats(np.clip(a, 0.0, 1.0 - 1e-5), 1.0)
            stats = {"iterations": it + 1, "mean_visible": round(m, 4), "saturated_share": round(sat, 4)}
            c = density_factor(a, target, sat_max)
            if abs(math.log(c)) < 0.1:
                break
            c_tot *= c
        pv.inputs["Density"].default_value = base * c_tot
    finally:
        scene.render.resolution_percentage, scene.cycles.samples, scene.cycles.use_adaptive_sampling = keep
        if os.path.exists(probe_path):
            os.remove(probe_path)
    return c_tot, stats


def main() -> int:
    a = _args()
    spec = json.loads(open(a["spec"]).read())
    out_dir = a["out"]
    os.makedirs(out_dir, exist_ok=True)
    cache_dir = a["cache"] or os.path.join(out_dir, f"_cache_{spec['sim_id']}")
    if os.path.isdir(cache_dir) and not a["reuse_cache"]:
        shutil.rmtree(cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    t0 = time.time()
    info = build(spec, cache_dir)
    _setup_render(spec)
    scene = bpy.context.scene
    rig = bpy.data.objects[info["rig"]]
    rear_plane = bpy.data.objects[info["rear_plane"]]
    pv = bpy.data.materials["smoke"].node_tree.nodes[info["smoke_volume"]]
    base_density = float(pv.inputs["Density"].default_value)
    probing = bool(spec["render"].get("density_probe"))
    cams = {v["name"]: _camera(v, rig) for v in spec["views"]}
    render_frames = sorted(set(int(f) for f in spec["render_frames"]))
    records = []
    heights: dict = {}
    t_sim, t_render = 0.0, 0.0
    t_step = time.time()
    prune = a["prune"] and not a["keep_cache"]
    cache_peak = 0.0
    for f in range(1, int(spec["frames"]) + 1):
        scene.frame_set(f)
        cache_peak = max(cache_peak, dir_mb(cache_dir))
        if prune:
            prune_cache(cache_dir, f - 1)
        if f not in render_frames:
            continue
        t_sim += time.time() - t_step
        hp = domain_height_profile(bpy.data.objects[info["domain"]], rig)
        heights[str(f)] = hp
        for v in spec["views"]:
            cam = cams[v["name"]]
            scene.camera = cam
            base = f"{spec['sim_id']}_{v['name']}_f{f:03d}"
            names, times = {}, {}
            factor, probe = 1.0, None
            if probing:  # the density at render time, so the plume is neither saturated nor faint (no gain later)
                rear_plane.hide_render = True
                tp = time.time()
                factor, probe = probe_density(spec, pv, base_density, os.path.join(cache_dir, f"_probe_{base}.png"))
                times["probe"] = time.time() - tp
                t_render += times["probe"]
            for layer in LAYERS:  # full: no rear plane; near: the rear plane holds out everything behind it
                rear_plane.hide_render = layer != "near"
                names[layer] = f"{base}.png" if layer == "full" else f"{base}_{layer}.png"
                scene.render.filepath = os.path.join(out_dir, names[layer])
                tr = time.time()
                bpy.ops.render.render(write_still=True)
                times[layer] = time.time() - tr
                t_render += times[layer]
            # variants: the same smoke (the same sim, the same density) rendered with another material -- an A/B
            # of the soot's albedo without a second, not bitwise-equal sim; p20: each with its own tint and
            # polarity (recorded: the composite applies the tint, :func:`variant_material`)
            variants = {}
            for var in spec["render"].get("variants") or []:
                keep_col = tuple(pv.inputs["Color"].default_value)
                vm = variant_material(spec, var)
                alb = vm["albedo"]
                pv.inputs["Color"].default_value = vm["color"]
                vn = {}
                for layer in LAYERS:
                    rear_plane.hide_render = layer != "near"
                    vn[layer] = f"{base}_{var['name']}.png" if layer == "full" else f"{base}_{var['name']}_{layer}.png"
                    scene.render.filepath = os.path.join(out_dir, vn[layer])
                    tr = time.time()
                    bpy.ops.render.render(write_still=True)
                    times[f"{var['name']}_{layer}"] = time.time() - tr
                    t_render += times[f"{var['name']}_{layer}"]
                pv.inputs["Color"].default_value = keep_col
                variants[var["name"]] = {"file": vn["full"], "near_file": vn["near"], "albedo": alb,
                                         "tint": vm["tint"], "polarity": vm["polarity"]}
            rear_plane.hide_render = True
            pv.inputs["Density"].default_value = base_density
            geo = _geometry(scene, cam, rig, spec, v)
            camera = {**v, "lens_mm": cam.data.lens, "sensor_mm": cam.data.sensor_width,
                      "resolution": [scene.render.resolution_x, scene.render.resolution_y]}
            if cam.data.dof.use_dof:  # as set on the camera (view_dof)
                camera["dof_applied"] = {"focus_distance": round(float(cam.data.dof.focus_distance), 4),
                                         "aperture_fstop": round(float(cam.data.dof.aperture_fstop), 3)}
            records.append({"file": names["full"], "near_file": names["near"], "density_factor": round(factor, 4),
                            "density_probe": probe, "variants": variants, "height_profile": hp,
                            "sim_id": spec["sim_id"], "frame": f,
                            "t_s": round((f - 1) / float(spec["fps"]), 3),
                            "view_name": v["name"], "camera": camera,
                            "render_s": round(sum(times.values()), 2), **geo})
            print(f"[plume3d] {base} " + " ".join(f"{k} {t:.1f}s" for k, t in times.items()), flush=True)
        t_step = time.time()
    t_sim += time.time() - t_step
    cache_mb = max(cache_peak, dir_mb(cache_dir))  # the peak the cache reached on disk
    if not a["keep_cache"]:  # the renders are written: the cache goes now, before the JSON and the next sim
        shutil.rmtree(cache_dir, ignore_errors=True)
    doc = {"schema": RENDERS_SCHEMA, "blender": bpy.app.version_string, "spec": spec,
           "channels": {"R": "sky dome, radiance 1", "G": "road, radiance 1", "B": "sun, white-surface radiance 1",
                        "A": "1 - transmittance (straight alpha)", "encoding": "linear, 16-bit PNG"},
           "layers": {"full": "file: all the smoke, the body invisible to the camera",
                      "near": "near_file: only the smoke in front of the rear plane (rig Y < 0)"},
           "sim": {k: info[k] for k in ("subframes", "cell_m", "domain_box")},
           "emission_schedule": info["schedule"], "height_profiles": heights, "renders": records,
           "timing": {"total_s": round(time.time() - t0, 1), "sim_s": round(t_sim, 1),
                      "render_s": round(t_render, 1), "cache_peak_mb": round(cache_mb, 1),
                      "cache_pruned": bool(prune)}}
    with open(os.path.join(out_dir, f"{spec['sim_id']}_renders.json"), "w") as fh:
        json.dump(doc, fh, indent=1)
    print(f"[plume3d] done {spec['sim_id']}: {doc['timing']}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        rc = main()
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        rc = 1
    sys.stdout.flush()
    os._exit(rc)

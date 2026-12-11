"""Round 4g P3i (ruling 27): plume densities from an offline 2D smoke simulation.

The composite generator's plume density (generator 4.4.0) is no longer a procedural envelope with noise: it is a
snapshot of a small smoke simulation, made offline once and stored as a library under the composite cache
(:data:`SIM_LIBRARY_DIR`).  Buoyant rise, puffing, roll-up, fragmentation and dispersal then come from the flow
itself.

Each sim is a 2D incompressible flow in the image plane (x right, y down; :data:`SIM_GRID` cells, periodic, with a
sponge band at the border that removes what leaves the view):

* a **pulsed jet** at the exhaust (a smooth disc of radius ``source_r`` cells) injecting smoke density, heat and
  momentum along ``jet_deg`` (counter-clockwise from +x), its strength modulated by a sine or by discrete puffs
  (``pulse_*``) plus an AR(1) flutter, its direction wobbling (``jet_wobble``);
* **buoyancy** (``buoyancy`` x heat, upwards) and the soot's weight (``weight`` x density, downwards);
* a **crosswind with shear** -- the velocity relaxed (``wind_relax`` per step) towards ``wind`` x (1 + ``shear`` x
  the height above the source / the rows above it): the air a moving vehicle leaves behind, faster aloft;
* **vorticity confinement** (``vorticity``; Fedkiw et al. 2001) keeping the small rolls the coarse grid would
  smear out, and a weak large-scale ambient turbulence (``ambient``);
* **semi-Lagrangian advection** (RK2 back-trace; velocity and heat first order, the density MacCormack with a
  min / max limiter) and an exact spectral projection (central differences, FFT) after each step;
* **dissipation** of density (``dissipation``) and heat (``cooling``) per step, and a free-slip **floor**
  ``floor`` cells below the exhaust (the road: the flow never sinks through it).

After ``warmup`` steps, :data:`SIM_SNAPSHOTS` snapshots ``interval`` steps apart are kept -- each a different
instant of the same flow.  A snapshot is stored as the 8-bit square root of its density over its peak (fine levels
at the faint end), cropped to its support, with the exhaust's position in it.  Everything is a function of the
library seed and the sim's index (:func:`sim_seed`, :func:`draw_sim_params`): rebuilding gives the same bytes.

CLI::

    python -m mlcore.training.plume_sim build --cache <composite cache> --sims 2400 --workers 6 --seed 27 \\
        --filtered --usable-sims 2400 [--reuse <cache>/plume_sims_v1]
    python -m mlcore.training.plume_sim sheet --cache <composite cache> --out sheet.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

SIM_SCHEMA = "asg.plume_sims/1"
#: The library's folder under the composite cache.  Round 4g P3j (ruling 35): ``plume_sims_v2`` -- the same sims
#: as 4.4.0's ``plume_sims_v1`` (seed 27), filtered at build time by the generator's snapshot verdict
#: (``composite_dataset.sim_snapshot_verdict``) and run on until :data:`SIM_USABLE_SIMS` sims hold a usable snapshot.
#: Round 4g P3l: ``plume_sims_v3`` -- the same sims (seed 27), filtered by the verdict on the column density with
#: its depth spread (``composite_dataset.SIM_DEPTH_SPREAD``); v2 stays in the cache for comparison.
SIM_LIBRARY_DIR = "plume_sims_v3"
SIM_LIBRARY_V1 = "plume_sims_v1"
SIM_USABLE_SIMS = 2400
#: Grid ``(rows, cols)`` of one sim: cells are frame-px-like units (a close-range plume maps about 1:1).
SIM_GRID = (224, 352)
#: Border band (cells) where density and heat are removed and the velocity is relaxed to the wind.
SIM_SPONGE = 14
#: The exhaust's position, as a share of the grid's (cols, rows).
SIM_SOURCE = (0.14, 0.66)
#: Snapshots kept per sim.
SIM_SNAPSHOTS = 5
#: A snapshot's support: density >= this x its peak (the crop it is stored at).
SIM_SUPPORT_REL = 0.004
#: Library seed of plume_sims_v1 (recorded in its manifest).
SIM_LIBRARY_SEED = 27
SIM_STREAM = 0x5A1E


def sim_seed(library_seed: int, index: int) -> int:
    """The seed of sim *index* in a library built with *library_seed*."""
    return int(np.random.SeedSequence([int(library_seed), SIM_STREAM, int(index)]).generate_state(1)[0])


def draw_sim_params(rng: np.random.Generator) -> dict[str, Any]:
    """One sim's parameters, drawn wide.  Three regimes of the air around the exhaust:

    * ``trail`` (50%): a moving vehicle -- a crosswind of 0.6-2.0 cells / step, the jet along it or across;
    * ``drift`` (32%): slow traffic -- 0.2-0.7 cells / step, more buoyant rise;
    * ``still`` (18%): idling -- under 0.2 cells / step, a rising, mushrooming column.
    """
    u = float(rng.random())
    regime = "trail" if u < 0.50 else ("drift" if u < 0.82 else "still")
    wind = {"trail": (0.6, 2.0), "drift": (0.2, 0.7), "still": (0.0, 0.2)}[regime]
    p: dict[str, Any] = {"regime": regime, "wind": float(rng.uniform(*wind))}
    p["shear"] = float(rng.uniform(0.0, 1.2))
    p["wind_relax"] = float(math.exp(rng.uniform(math.log(0.006), math.log(0.04))))
    if regime == "trail" or rng.random() < 0.5:
        p["jet_deg"] = float(rng.uniform(-30.0, 40.0))  # along the trail, a little down / up
        p["jet_speed"] = float(rng.uniform(0.6, 2.6))
    else:
        p["jet_deg"] = float(rng.uniform(-90.0, 270.0))  # an exhaust seen end-on: any in-plane direction, weak
        p["jet_speed"] = float(rng.uniform(0.2, 1.0))
    p["jet_wobble"] = float(rng.uniform(5.0, 35.0))
    p["source_r"] = float(rng.uniform(3.5, 10.0))
    p["pulse_mode"] = "puffs" if rng.random() < 0.4 else "sine"
    p["pulse_period"] = float(rng.uniform(10.0, 80.0))
    p["pulse_amp"] = float(rng.uniform(0.0, 1.0))
    p["pulse_duty"] = float(rng.uniform(0.25, 0.75))
    p["pulse_base"] = float(rng.uniform(0.0, 0.4))
    p["flutter"] = float(rng.uniform(0.05, 0.4))
    p["heat"] = float(rng.uniform(0.5, 1.0))
    p["buoyancy"] = float(math.exp(rng.uniform(math.log(0.015), math.log(0.09))))
    p["weight"] = float(rng.uniform(0.0, 0.01))
    p["vorticity"] = float(math.exp(rng.uniform(math.log(0.1), math.log(1.2))))
    p["turbulence"] = float(math.exp(rng.uniform(math.log(0.012 if regime == "trail" else 0.006), math.log(0.06 if regime == "trail" else 0.035))))
    p["turb_scale"] = float(rng.uniform(12.0, 36.0))
    p["turb_time"] = int(rng.integers(8, 30))
    p["diffusion"] = float(rng.uniform(0.35, 0.9))
    p["dissipation"] = float(math.exp(rng.uniform(math.log(0.003), math.log(0.016))))
    p["cooling"] = float(math.exp(rng.uniform(math.log(0.004), math.log(0.025))))
    p["floor"] = float(rng.uniform(3.0, 36.0))
    reach = max(p["wind"], 0.3)
    p["warmup"] = int(np.clip(round(rng.uniform(0.35, 1.0) * 250.0 / reach), 50, 260))
    p["interval"] = int(rng.integers(18, 45))
    return p


class _Grid:
    """Precomputed coordinates, spectral symbols and masks of a :data:`SIM_GRID` grid."""

    def __init__(self, shape: Sequence[int] = SIM_GRID, sponge: int = SIM_SPONGE) -> None:
        h, w = int(shape[0]), int(shape[1])
        self.h, self.w = h, w
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        self.xx, self.yy = xx, yy
        kx = np.sin(2.0 * np.pi * np.fft.rfftfreq(w)).astype(np.float64)[None, :]
        ky = np.sin(2.0 * np.pi * np.fft.fftfreq(h)).astype(np.float64)[:, None]
        k2 = kx * kx + ky * ky
        self.kx, self.ky = kx, ky
        self.inv_k2 = np.where(k2 > 1e-12, 1.0 / np.maximum(k2, 1e-12), 0.0)
        # the grid-scale (checkerboard) modes central differences cannot see, damped every projection
        f2 = (np.fft.rfftfreq(w)[None, :] / 0.5) ** 2 + (np.fft.fftfreq(h)[:, None] / 0.5) ** 2
        self.filt = np.exp(-8.0 * np.maximum(f2 - 0.35, 0.0) ** 2).astype(np.float64)
        d = np.minimum(np.minimum(xx, w - 1 - xx), np.minimum(yy, h - 1 - yy))
        self.keep = np.clip(d / float(max(sponge, 1)), 0.0, 1.0).astype(np.float32) ** 2  # 0 at the border
        self.sponge = (1.0 - self.keep).astype(np.float32)


def _project(u: np.ndarray, v: np.ndarray, g: _Grid) -> tuple[np.ndarray, np.ndarray]:
    """The divergence-free part of ``(u, v)`` (central differences, periodic; exact in Fourier space)."""
    fu, fv = np.fft.rfft2(u) * g.filt, np.fft.rfft2(v) * g.filt
    dot = (g.kx * fu + g.ky * fv) * g.inv_k2
    fu -= g.kx * dot
    fv -= g.ky * dot
    return (np.fft.irfft2(fu, s=u.shape).astype(np.float32), np.fft.irfft2(fv, s=v.shape).astype(np.float32))


def _remap(f: np.ndarray, mx: np.ndarray, my: np.ndarray, border: int = cv2.BORDER_WRAP) -> np.ndarray:
    return cv2.remap(f, mx, my, cv2.INTER_LINEAR, borderMode=border)


def _smooth_noise(rng: np.random.Generator, shape: Sequence[int], scale: float) -> np.ndarray:
    h, w = int(shape[0]), int(shape[1])
    k = max(1, int(scale // 4))
    n = rng.standard_normal((max(2, h // k + 2), max(2, w // k + 2))).astype(np.float32)
    n = cv2.GaussianBlur(n, (0, 0), max(0.7, scale / (2.0 * k)), borderType=cv2.BORDER_REFLECT)
    n = cv2.resize(n, (w + 2 * k, h + 2 * k), interpolation=cv2.INTER_CUBIC)[k:k + h, k:k + w]
    return (n - float(n.mean())) / max(float(n.std()), 1e-6)


def _curl(psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The velocity of streamfunction *psi* (divergence-free): ``(d psi / dy, -d psi / dx)``."""
    return (0.5 * (np.roll(psi, -1, 0) - np.roll(psi, 1, 0)), -0.5 * (np.roll(psi, -1, 1) - np.roll(psi, 1, 1)))


def simulate(params: Mapping[str, Any], seed: int, *, grid: _Grid | None = None,
             snapshots: int = SIM_SNAPSHOTS) -> list[np.ndarray]:
    """Run one sim (see the module docstring); returns *snapshots* float32 density fields of :data:`SIM_GRID`
    (the exhaust at :func:`source_cell`), deterministic in (*params*, *seed*)."""
    g = grid or _Grid()
    rng = np.random.default_rng(int(seed))
    h, w = g.h, g.w
    p = dict(params)
    sx, sy = source_cell((h, w))
    r_s = float(p["source_r"])
    dsq = (g.xx - sx) ** 2 + (g.yy - sy) ** 2
    src = np.clip(1.5 - np.sqrt(dsq) / r_s, 0.0, 1.0).astype(np.float32)  # a smooth disc
    src = src * src * (3.0 - 2.0 * src)
    up_rows = max(sy - SIM_SPONGE, 1.0)
    height = np.clip((sy - g.yy) / up_rows, -0.5, 1.0)
    wind_u = (float(p["wind"]) * (1.0 + float(p["shear"]) * np.maximum(height, 0.0))).astype(np.float32)
    floor_y = sy + float(p["floor"])
    below = np.clip((g.yy - floor_y) / 3.0, 0.0, 1.0).astype(np.float32)
    above = (1.0 - np.clip((g.yy - floor_y - 1.0) / 4.0, 0.0, 1.0)).astype(np.float32)
    # the wake's turbulence: a curl-noise force at turb_scale, blended between two draws over turb_time steps
    ts, tt, ta = float(p["turb_scale"]), int(p["turb_time"]), float(p["turbulence"])

    def stir() -> tuple[np.ndarray, np.ndarray]:
        return _curl(_smooth_noise(rng, (h, w), ts) * ts)
    f_a, f_b = stir(), stir()
    u0, v0 = stir()
    u, v = _project((wind_u + 0.3 * ta * u0 / max(ts * 0.1, 1.0)).astype(np.float32),
                    (0.3 * ta * v0 / max(ts * 0.1, 1.0)).astype(np.float32), g)
    rho = np.zeros((h, w), np.float32)
    heat = np.zeros((h, w), np.float32)
    total = int(p["warmup"]) + (snapshots - 1) * int(p["interval"]) + 1
    keep_at = {int(p["warmup"]) + k * int(p["interval"]) for k in range(snapshots)}
    out: list[np.ndarray] = []
    phase = float(rng.uniform(0.0, 1.0))
    fl = 0.0
    wob = 0.0
    th0 = math.radians(float(p["jet_deg"]))
    k3 = np.ones((3, 3), np.uint8)
    diff = float(p["diffusion"])
    for t in range(total):
        # the pulsed jet
        fl = 0.85 * fl + math.sqrt(1.0 - 0.85 ** 2) * float(rng.standard_normal()) * float(p["flutter"])
        wob = 0.9 * wob + math.sqrt(1.0 - 0.9 ** 2) * float(rng.standard_normal())
        cyc = (t / float(p["pulse_period"]) + phase) % 1.0
        if p["pulse_mode"] == "puffs":  # discrete puffs over a base flow
            pulse = 1.0 if cyc < float(p["pulse_duty"]) else float(p["pulse_base"])
        else:
            pulse = 0.5 * (1.0 + float(p["pulse_amp"]) * math.sin(2.0 * math.pi * cyc)) + 0.25
        pulse = max(0.0, pulse * (1.0 + fl))
        th = th0 + math.radians(float(p["jet_wobble"])) * wob
        js = float(p["jet_speed"]) * min(pulse, 1.5)
        ju, jv = js * math.cos(th), -js * math.sin(th)
        rho = np.maximum(rho, src * min(pulse, 1.0))
        heat = np.maximum(heat, src * float(p["heat"]) * min(pulse, 1.0))
        u = u + src * (ju - u)
        v = v + src * (jv - v)
        # forces: buoyancy, weight, the crosswind (with shear), the wake's turbulence, the sponge
        v = v - float(p["buoyancy"]) * heat + float(p["weight"]) * rho
        relax = float(p["wind_relax"])
        u = u + (relax + g.sponge * 0.3) * (wind_u - u)
        v = v - (0.25 * relax + g.sponge * 0.3) * v
        if t % tt == 0 and t > 0:
            f_a, f_b = f_b, stir()
        c = (t % tt) / float(tt)
        u = u + ta * ((1.0 - c) * f_a[0] + c * f_b[0])
        v = v + ta * ((1.0 - c) * f_a[1] + c * f_b[1])
        # vorticity confinement
        eps = float(p["vorticity"])
        if eps > 0:
            wz = 0.5 * ((np.roll(v, -1, 1) - np.roll(v, 1, 1)) - (np.roll(u, -1, 0) - np.roll(u, 1, 0)))
            aw = np.abs(wz)
            gx = 0.5 * (np.roll(aw, -1, 1) - np.roll(aw, 1, 1))
            gy = 0.5 * (np.roll(aw, -1, 0) - np.roll(aw, 1, 0))
            gn = np.sqrt(gx * gx + gy * gy) + 1e-5
            u = u + eps * 0.1 * (gy / gn) * wz
            v = v - eps * 0.1 * (gx / gn) * wz
        # the floor: free slip, nothing sinks through it
        v = v * (1.0 - below) + np.minimum(v, 0.0) * below
        u, v = _project(u.astype(np.float32), v.astype(np.float32), g)
        # semi-Lagrangian advection (RK2 back-trace)
        mx1 = g.xx - 0.5 * u
        my1 = g.yy - 0.5 * v
        um = _remap(u, mx1, my1)
        vm = _remap(v, mx1, my1)
        mx = (g.xx - um).astype(np.float32)
        my = (g.yy - vm).astype(np.float32)
        u = _remap(u, mx, my)
        v = _remap(v, mx, my)
        heat = _remap(heat, mx, my)
        # density: MacCormack with a min / max limiter, then the eddy diffusion
        fwd = _remap(rho, mx, my)
        back = _remap(fwd, (2.0 * g.xx - mx).astype(np.float32), (2.0 * g.yy - my).astype(np.float32))
        mc = fwd + 0.5 * (rho - back)
        lo = _remap(cv2.erode(rho, k3, borderType=cv2.BORDER_REFLECT), mx, my)
        hi = _remap(cv2.dilate(rho, k3, borderType=cv2.BORDER_REFLECT), mx, my)
        rho = np.clip(mc, lo, hi)
        if diff > 0.05:
            rho = cv2.GaussianBlur(rho, (0, 0), diff)
        rho = rho * (1.0 - float(p["dissipation"])) * g.keep * above
        heat = heat * (1.0 - float(p["cooling"])) * g.keep * above
        if t in keep_at:
            out.append(np.maximum(rho, 0.0).astype(np.float32).copy())
    return out


def source_cell(shape: Sequence[int] = SIM_GRID) -> tuple[float, float]:
    """The exhaust's cell ``(x, y)`` in a grid of *shape* (rows, cols)."""
    return float(SIM_SOURCE[0] * shape[1]), float(SIM_SOURCE[1] * shape[0])


def encode_snapshot(rho: np.ndarray) -> tuple[np.ndarray, dict[str, Any]] | None:
    """A snapshot as stored: ``(uint8 sqrt(density / peak) cropped to its support, meta)`` or None (empty)."""
    peak = float(np.percentile(rho[rho > 1e-6], 99.9)) if (rho > 1e-6).any() else 0.0
    if peak <= 1e-4:
        return None
    a = np.clip(rho / peak, 0.0, 1.0)
    sup = a >= SIM_SUPPORT_REL
    if int(sup.sum()) < 50:
        return None
    ys, xs = np.nonzero(sup)
    x0, x1 = max(0, int(xs.min()) - 2), min(a.shape[1], int(xs.max()) + 3)
    y0, y1 = max(0, int(ys.min()) - 2), min(a.shape[0], int(ys.max()) + 3)
    q = np.clip(np.round(np.sqrt(a[y0:y1, x0:x1]) * 255.0), 0, 255).astype(np.uint8)
    sx, sy = source_cell(rho.shape)
    return q, {"crop": [x0, y0, x1, y1], "source": [round(sx - x0, 2), round(sy - y0, 2)], "peak": peak}


def decode_snapshot(q: np.ndarray) -> np.ndarray:
    """The stored uint8 back to density over peak (float32, 0..1)."""
    a = q.astype(np.float32) / 255.0
    return a * a


def snapshot_extent(dens: np.ndarray, source: Sequence[float], rel: float = 0.12) -> dict[str, float]:
    """A snapshot's visible extent around its exhaust, cells: where density >= *rel* x its 99th percentile --
    ``right`` (along the wind, +x), ``left``, ``up`` (above the exhaust), ``down``, and the aspect
    ``(up + down) / (left + right)``."""
    v = dens[dens > 1e-4]
    thr = rel * float(np.percentile(v, 99)) if v.size else 1.0
    ys, xs = np.nonzero(dens >= thr)
    if len(xs) == 0:
        return {"right": 0.0, "left": 0.0, "up": 0.0, "down": 0.0, "aspect": 1.0}
    sx, sy = float(source[0]), float(source[1])
    right, left = max(0.0, float(xs.max()) + 1 - sx), max(0.0, sx - float(xs.min()))
    up, down = max(0.0, sy - float(ys.min())), max(0.0, float(ys.max()) + 1 - sy)
    return {"right": right, "left": left, "up": up, "down": down,
            "aspect": (up + down) / max(left + right, 1.0)}


def _build_one(task: tuple[Any, ...]) -> dict[str, Any]:
    """One sim of a library build: ``(index, library seed, out dir, keep, reuse dir, reuse rows, grid, sponge)``.
    With *reuse rows* (an earlier build of the same sim, same seed: its stored snapshots) the sim is not run again --
    its bytes are what :func:`simulate` gives.  With *keep* (``keep(density over peak, row, grid, sponge)`` -> why
    it is not used, or None) only the kept snapshots are written."""
    index, lib_seed, out_dir, keep, reuse_dir, reuse_rows, grid, sponge = task
    cv2.setNumThreads(1)
    seed = sim_seed(lib_seed, index)
    rng = np.random.default_rng(seed)
    params = draw_sim_params(rng)
    t0 = time.perf_counter()
    encoded: list[tuple[int, np.ndarray, dict[str, Any], bytes]] = []
    if reuse_rows is not None:
        for r in sorted(reuse_rows, key=lambda r_: int(r_["snap"])):
            buf = (Path(reuse_dir) / r["file"]).read_bytes()
            if hashlib.sha256(buf).hexdigest() != r["sha256"]:
                raise OSError(f"reused snapshot {r['file']} does not match its index")
            q = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_GRAYSCALE)
            encoded.append((int(r["snap"]), q, {k: r[k] for k in ("crop", "source", "peak")}, buf))
    else:
        for k, rho in enumerate(simulate(params, int(rng.integers(2 ** 62)))):
            enc = encode_snapshot(rho)
            if enc is None:
                continue
            q, meta = enc
            ok, buf = cv2.imencode(".png", q, [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
            if ok:
                encoded.append((k, q, meta, buf.tobytes()))
    rows: list[dict[str, Any]] = []
    dropped: dict[str, int] = {}
    for k, q, meta, buf in encoded:
        name = f"s{index:05d}_{k}.png"
        dens = decode_snapshot(q)
        ext = snapshot_extent(dens, meta["source"])
        row = {"id": f"s{index:05d}_{k}", "sim": index, "snap": k, "file": f"snaps/{name}",
               "shape": [int(q.shape[0]), int(q.shape[1])], **meta,
               "extent": {k_: round(v_, 2) for k_, v_ in ext.items()},
               "sha256": hashlib.sha256(buf).hexdigest()}
        if keep is not None:
            why = keep(dens, row, grid, sponge)
            if why is not None:
                dropped[why] = dropped.get(why, 0) + 1
                continue
        (Path(out_dir) / "snaps" / name).write_bytes(buf)
        rows.append(row)
    return {"sim": index, "seed": seed, "params": params, "rows": rows, "dropped": dropped,
            "seconds": round(time.perf_counter() - t0, 3)}


def build_library(cache_dir: str | Path, n_sims: int, *, seed: int = SIM_LIBRARY_SEED, workers: int = 1,
                  start: int = 0, library: str = SIM_LIBRARY_DIR, keep: Any = None,
                  filter_spec: Mapping[str, Any] | None = None, reuse: str | Path | None = None,
                  usable_sims: int | None = None) -> dict[str, Any]:
    """Run sims ``start .. n_sims - 1`` into ``<cache_dir>/<library>`` (``snaps/`` PNGs, ``index.jsonl``,
    ``sims.jsonl``, ``manifest.json``).  Resumable: sims already in ``sims.jsonl`` are kept.

    Round 4g P3j (ruling 35): with *keep* (a picklable ``keep(density over peak, row, grid, sponge)`` -> why a
    snapshot is not used, or None; *filter_spec* recorded in the manifest) only usable snapshots are stored, so a
    generator's picks never re-pick; with *usable_sims* the build runs on past *n_sims* until that many sims hold a
    usable snapshot and keeps the smallest such prefix ``0 .. N - 1`` (deterministic from the seed, whatever the
    batches).  *reuse*: an earlier library of the same seed and grid whose stored snapshots stand in for running a
    sim again (each checked against its index's SHA256).  The index and sims files are written sorted by sim."""
    out = Path(cache_dir) / library
    (out / "snaps").mkdir(parents=True, exist_ok=True)
    sims_path, index_path = out / "sims.jsonl", out / "index.jsonl"
    reuse_rows: dict[int, list[dict[str, Any]]] = {}
    reuse_sims: set[int] = set()
    if reuse is not None:
        rman = json.loads((Path(reuse) / "manifest.json").read_text())
        if int(rman["seed"]) != int(seed) or list(rman.get("grid", SIM_GRID)) != list(SIM_GRID):
            raise ValueError(f"{reuse} was built with another seed or grid")
        for line in (Path(reuse) / "index.jsonl").read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                reuse_rows.setdefault(int(r["sim"]), []).append(r)
        for line in (Path(reuse) / "sims.jsonl").read_text().splitlines():
            if line.strip():
                reuse_sims.add(int(json.loads(line)["sim"]))
    t0 = time.time()
    n = int(n_sims)
    while True:
        done: set[int] = set()
        if sims_path.is_file():
            for line in sims_path.read_text().splitlines():
                if line.strip():
                    done.add(int(json.loads(line)["sim"]))
        tasks = [(i, int(seed), str(out), keep, None if reuse is None else str(reuse),
                  (reuse_rows.get(i, []) if i in reuse_sims else None), list(SIM_GRID), SIM_SPONGE)
                 for i in range(int(start), n) if i not in done]
        if workers > 1 and tasks:
            from multiprocessing import get_context
            with get_context("spawn").Pool(int(workers)) as pool:
                _write_results(pool.imap_unordered(_build_one, tasks, chunksize=2), sims_path, index_path)
        elif tasks:
            _write_results(map(_build_one, tasks), sims_path, index_path)
        if usable_sims is None:
            break
        sims = _read_jsonl(sims_path)
        have = sum(1 for r in sims if r.get("kept", 1) > 0)
        if have >= int(usable_sims):
            break
        rate = max(have / max(len(sims), 1), 0.05)
        n += int(math.ceil(1.05 * (int(usable_sims) - have) / rate)) + 6
    sims = sorted(_read_jsonl(sims_path), key=lambda r: int(r["sim"]))
    rows = sorted(_read_jsonl(index_path), key=lambda r: (int(r["sim"]), int(r["snap"])))
    if usable_sims is not None:  # the smallest prefix 0 .. N - 1 holding *usable_sims* usable sims
        have, n_keep = 0, len(sims)
        for j, r in enumerate(sims):
            have += r.get("kept", 1) > 0
            if have >= int(usable_sims):
                n_keep = int(r["sim"]) + 1
                break
        for r in rows:
            if int(r["sim"]) >= n_keep:
                (out / r["file"]).unlink(missing_ok=True)
        sims = [r for r in sims if int(r["sim"]) < n_keep]
        rows = [r for r in rows if int(r["sim"]) < n_keep]
        n = n_keep
    sims_path.write_text("".join(json.dumps(r) + "\n" for r in sims))
    index_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    code_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    dropped: dict[str, int] = {}
    for r in sims:
        for k, v in (r.get("dropped") or {}).items():
            dropped[k] = dropped.get(k, 0) + int(v)
    manifest = {"schema": SIM_SCHEMA, "library": library, "seed": int(seed), "sims": int(n),
                "snapshots": len(rows), "grid": list(SIM_GRID), "source": list(SIM_SOURCE),
                "code_sha256": code_sha, "build_seconds": round(time.time() - t0, 1),
                "bytes": int(sum((out / r["file"]).stat().st_size for r in rows))}
    if filter_spec is not None:
        manifest.update(filter=dict(filter_spec), dropped=dropped,
                        usable_sims=len({int(r["sim"]) for r in rows}))
    if reuse is not None:
        manifest["reused_from"] = Path(reuse).name
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


def _write_results(results: Any, sims_path: Path, index_path: Path) -> None:
    with open(sims_path, "a") as fs, open(index_path, "a") as fi:
        for res in results:
            for r in res["rows"]:
                fi.write(json.dumps(r) + "\n")
            fs.write(json.dumps({**{k: v for k, v in res.items() if k != "rows"}, "kept": len(res["rows"])}) + "\n")
            fs.flush()
            fi.flush()


class SimLibrary:
    """A built library (read-only): its snapshot rows sorted by aspect, and snapshots decoded on demand."""

    def __init__(self, cache_dir: str | Path, library: str = SIM_LIBRARY_DIR) -> None:
        self.dir = Path(cache_dir) / library
        self.manifest = json.loads((self.dir / "manifest.json").read_text())
        rows = [json.loads(line) for line in (self.dir / "index.jsonl").read_text().splitlines() if line.strip()]
        rows = [r for r in rows if r["extent"]["right"] + r["extent"]["left"] >= 8.0]
        rows.sort(key=lambda r: (r["extent"]["aspect"], r["id"]))
        self.rows = rows
        self.log_aspect = np.log(np.array([max(r["extent"]["aspect"], 1e-3) for r in rows], np.float64))
        self.length = np.array([r["extent"]["right"] for r in rows], np.float64)

    def __len__(self) -> int:
        return len(self.rows)

    def pick(self, rng: np.random.Generator, aspect: float, k: int = 24, length: float | None = None,
             ) -> dict[str, Any]:
        """A snapshot row whose aspect is among the *k* nearest to *aspect*; with *length* (cells wanted along the
        drift) those at least that long are preferred (never enlarged more than needed)."""
        la = math.log(max(float(aspect), 1e-3))
        i = int(np.searchsorted(self.log_aspect, la))
        lo, hi = max(0, i - k), min(len(self.rows), i + k)
        cand = np.arange(lo, hi)
        d = np.abs(self.log_aspect[cand] - la)
        cand = cand[np.argsort(d, kind="stable")[:k]]
        if length is not None:
            long_ = cand[self.length[cand] >= float(length)]
            if len(long_) >= max(3, k // 4):
                cand = long_
        return self.rows[int(cand[int(rng.integers(len(cand)))])]

    def load(self, row: Mapping[str, Any]) -> np.ndarray:
        """A snapshot's density over its peak (float32, 0..1)."""
        q = cv2.imread(str(self.dir / row["file"]), cv2.IMREAD_GRAYSCALE)
        if q is None:
            raise OSError(f"plume sim snapshot {row['file']} unreadable")
        return decode_snapshot(q)


def _sheet(cache_dir: str | Path, out: str | Path, n: int = 48, seed: int = 0) -> None:
    lib = SimLibrary(cache_dir)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(lib), size=min(n, len(lib)), replace=False)
    cells = []
    for i in pick:
        d = lib.load(lib.rows[int(i)])
        a = 1.0 - np.exp(-3.0 * d / max(float(np.percentile(d[d > 0.01], 95)) if (d > 0.01).any() else 1.0, 1e-3))
        img = np.full(d.shape + (3,), 110, np.float32)
        img = img * (1.0 - a[..., None]) + 30.0 * a[..., None]
        c = np.full((160, 240, 3), 60, np.uint8)
        s = min(240.0 / img.shape[1], 160.0 / img.shape[0])
        r = cv2.resize(img.astype(np.uint8), (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))),
                       interpolation=cv2.INTER_AREA)
        c[:r.shape[0], :r.shape[1]] = r
        cells.append(c)
    while len(cells) % 8:
        cells.append(np.zeros_like(cells[0]))
    rows = [np.hstack(cells[i:i + 8]) for i in range(0, len(cells), 8)]
    cv2.imwrite(str(out), np.vstack(rows))


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--cache", required=True)
    b.add_argument("--sims", type=int, required=True)
    b.add_argument("--seed", type=int, default=SIM_LIBRARY_SEED)
    b.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    b.add_argument("--start", type=int, default=0)
    b.add_argument("--library", default=SIM_LIBRARY_DIR)
    b.add_argument("--filtered", action="store_true",
                   help="store usable snapshots only (the composite generator's verdict; ruling 35)")
    b.add_argument("--usable-sims", type=int, default=None, help="run on until this many sims hold a usable snapshot")
    b.add_argument("--reuse", default=None, help="an earlier library of the same seed: its snapshots, not re-run")
    s = sub.add_parser("sheet")
    s.add_argument("--cache", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--n", type=int, default=48)
    args = ap.parse_args(argv)
    if args.cmd == "build":
        keep = spec = None
        if args.filtered:
            from . import composite_dataset as CD  # the generator's own verdict (imported here: no cycle)
            keep, spec = CD.sim_snapshot_verdict, CD.sim_filter_spec()
        print(json.dumps(build_library(args.cache, args.sims, seed=args.seed, workers=args.workers,
                                       start=args.start, library=args.library, keep=keep, filter_spec=spec,
                                       reuse=args.reuse, usable_sims=args.usable_sims), indent=1))
    else:
        _sheet(args.cache, args.out, args.n)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

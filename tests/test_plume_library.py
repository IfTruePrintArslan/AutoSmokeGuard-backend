"""
Round 5 (rulings 73, 78 and 79): generator 5.0.0 -- the plume density is a REAL plume from the element library.

* the library (:class:`plume_library.PlumeLibrary`) keeps the selected, automatically accepted tailpipe elements,
  splits them by source with the generator's seeded group hash, samples a source first and then one of its elements
  (within the drawn polarity when it can), and checks every alpha file against its recorded sha256;
* placement: the element's source vehicle width onto the box, flipped to the drawn side, turned at most
  ROTATION_DEG about its exhaust anchor, which lands on the tailpipe point just below the bumper line; inside the
  box's x-range no smoke above the bumper line (ruling 79);
* the colour is the element's albedo relit to the scene; the alpha keeps its own density;
* the c_ver window sits on the plume's visible body and is never anchored inside the source box (the R-arm root fix);
* every library element is checked against the evaluation exclusion list; the version is 5.0.0, a round-4 cache
  index still loads.
"""
import json
import math
import shutil
from collections import Counter

import cv2
import numpy as np
import pytest

from mlcore.training import composite_dataset as C
from mlcore.training import plume_library as PL
from mlcore.training import real_plumes as RP
from mlcore.training.finetune_data import ContaminationError

from .test_composite_dataset import TILE, _gen, _lenient_core, cache, corpus  # noqa: F401  (fixtures)


def _meta(alpha, anchor, direction=(1.0, 0.0), vehicle_w=None, polarity="dark", s=0.05, amb_y=0.25):
    return {"anchor": list(anchor), "direction": list(direction), "polarity": polarity,
            "s_rgb": [s, s, s], "s_field": np.full((8, 8, 3), s, np.float32).tolist(), "ambient_y": amb_y,
            "vehicle_rect": None if vehicle_w is None else [0, 0, vehicle_w, int(0.8 * vehicle_w)]}


def test_split_is_the_generators_group_hash_in_the_plume_namespace():
    for src in ("yt:5I92SMqmBeo", "bgx:kv_7682537", "standin:1:0003", "s2:page:example"):
        assert PL.element_split(src) == C._split_of("plume", src)
    splits = Counter(PL.element_split(f"yt:{i:08d}") for i in range(2000))
    assert abs(splits["val"] / 2000.0 - PL.VAL_FRACTION) < 0.04


def test_bumper_line_holds_no_smoke_above_it_inside_the_box_only():
    box = (100.0, 50.0, 200.0, 160.0)
    f = PL.bumper_line("car")
    assert f == 0.80 and PL.bumper_line("bus") == 0.88 and PL.bumper_line("motorcycle") == 0.70
    assert PL.bumper_line("unknown") == PL.BUMPER_LINE_DEFAULT
    w = PL.bumper_weight((300, 400), (0, 0), box, f)
    line = 50 + f * 160
    inner = slice(100 + 8, 300 - 8)                                    # past the side ramp (3% of 200 = 6 px)
    assert w[:int(line) - 1, inner].max() == 0.0                       # above the line, over the vehicle: none
    assert w[int(line + PL.BUMPER_RAMP * 160) + 1:, :].min() == 1.0    # below the ramp: all of it
    assert w[:, :99].min() == 1.0 and w[:, 301:].min() == 1.0          # beside the box: free (it may rise there)
    col = w[:, 200]
    assert np.all(np.diff(col) >= -1e-6)                               # the ramp rises downwards
    assert 0.0 < w[int(line + 0.5 * PL.BUMPER_RAMP * 160), 200] < 1.0
    # a window elsewhere in the frame gives the same factor at the same frame pixels
    sub = PL.bumper_weight((100, 120), (150, 150), box, f)
    np.testing.assert_allclose(sub, w[150:250, 150:270], atol=1e-6)


def test_tailpipe_target_is_below_the_bumper_line_on_the_trailing_side():
    rng = np.random.default_rng(0)
    box = (100.0, 50.0, 200.0, 160.0)
    for _ in range(200):
        for vt in ("car", "truck", "bus", "motorcycle"):
            side = 1.0 if rng.random() < 0.5 else -1.0
            x, y = PL.tailpipe_target(box, "r", side, vt, rng)
            u, v = (x - 100.0) / 200.0, (y - 50.0) / 160.0
            lo = PL.bumper_line(vt) + PL.BUMPER_RAMP
            assert lo - 1e-9 <= v <= min(lo + PL.TAILPIPE_BAND, 0.995) + 1e-9
            xs = PL.TAILPIPE_X_MOTORCYCLE if vt == "motorcycle" else PL.TAILPIPE_X
            assert abs(u - xs[1 if side > 0 else 0]) <= PL.TAILPIPE_X_JITTER + 1e-9
        x, _y = PL.tailpipe_target(box, "L", -1.0, "car", rng)
        assert PL.REAR_END_X[0] <= (x - 100.0) / 200.0 <= PL.REAR_END_X[1]
        x, _y = PL.tailpipe_target(box, "R", 1.0, "car", rng)
        assert PL.REAR_END_X[0] <= 1.0 - (x - 100.0) / 200.0 <= PL.REAR_END_X[1]


def test_placement_puts_the_anchor_on_the_target_and_keeps_the_density():
    a = np.zeros((60, 100), np.float32)
    a[20:40, 10:90] = 0.6                                              # a bar trailing right from x = 10
    a[28:32, 10:14] = 0.9                                              # the exhaust, at (11.5, 29.5)
    meta = _meta(a, (11.5, 29.5), (1.0, 0.0), vehicle_w=200)
    scale, by = PL.element_scale(meta, a.shape, 100.0)
    assert by == "vehicle" and abs(scale - 0.5) < 1e-9
    assert PL.element_scale(dict(meta, vehicle_rect=None), a.shape, 100.0) == (1.0, "plume_width")
    for flip in (False, True):
        out, s_w, (x0, y0), d = PL.place_element(a, meta, (300, 400), (200.0, 150.0), 1.0, flip, 0.0)
        assert out.shape == s_w.shape[:2]
        assert out[150 - y0, 200 - x0] > 0.85                          # the exhaust on the target
        assert abs(float(out.sum()) - float(a.sum())) < 0.02 * float(a.sum())    # its own density, no rescale
        assert (d[0] < 0) == flip and abs(d[1]) < 1e-9                 # mirrored: it trails the other way
        cols = np.nonzero(out.max(0) > 0.3)[0] + x0
        assert (cols.min() >= 198) if not flip else (cols.max() <= 202)
    out, _s, (x0, y0), d = PL.place_element(a, meta, (300, 400), (200.0, 150.0), 0.5, False, 8.0)
    assert out[150 - y0, 200 - x0] > 0.5 and abs(float(out.sum()) - 0.25 * float(a.sum())) < 0.05 * float(a.sum())
    assert abs(math.degrees(math.atan2(-d[1], d[0])) - 8.0) < 1e-6    # turned counter-clockwise (y down)
    assert PL.place_element(a, meta, (300, 400), (-500.0, -500.0), 1.0, False, 0.0) is None   # off the frame


def test_relit_colour_is_the_albedo_times_the_targets_light():
    s = np.full((4, 4, 3), 0.04, np.float32)
    grey = np.array([0.3, 0.3, 0.3], np.float32)
    soot = PL.relit_field(s, 0.2, "dark", grey, 0.3, 0.6)
    np.testing.assert_allclose(soot, 0.2 * 0.3, rtol=1e-5)            # albedo 0.2 x the target's ambient
    soot = PL.relit_field(np.full((1, 3), 0.5, np.float32), 0.2, "dark", grey, 0.3, 0.6)
    np.testing.assert_allclose(soot, PL.SOOT_ALBEDO_MAX * 0.3, rtol=1e-5)
    mist = PL.relit_field(np.full((1, 3), 0.19, np.float32), 0.2, "light", grey, 0.3, 0.6, shade=0.5)
    np.testing.assert_allclose(mist, 0.95 * 0.3 * 0.5, rtol=1e-5)    # the light where it is
    mist = PL.relit_field(np.full((1, 3), 0.9, np.float32), 0.2, "light", grey, 0.3, 0.6)
    np.testing.assert_allclose(mist, 0.99 * 0.6, rtol=1e-5)          # never brighter than the brightest light
    warm = np.array([0.2, 0.3, 0.45], np.float32)
    y = float(PL._y(warm))
    tinted = PL.relit_field(np.full((1, 3), 0.04, np.float32), 0.2, "dark", warm, y, y)
    assert abs(float(PL._y(tinted)[0]) - 0.2 * y) < 1e-5 and tinted[0, 2] > tinted[0, 0]   # its luminance, tinted


def _library(tmp_path, n=10, seed=5, **kw):
    root = tmp_path / "lib"
    RP.make_standin_library(root, n=n, seed=seed, extract=False, **kw)
    return root


def test_library_keeps_selected_ok_tailpipe_elements_and_samples_sources_first(tmp_path):
    root = _library(tmp_path, n=8, per_source=1)
    lib = json.loads((root / "library.json").read_text())
    ids = lib["selected"]
    # one source with five elements, the others with one: a source is drawn first
    big = json.loads((root / "elements" / f"{ids[0]}.json").read_text())["source"]["source"]
    for eid in ids[1:5]:
        p = root / "elements" / f"{eid}.json"
        m = json.loads(p.read_text())
        m["source"]["source"] = big
        p.write_text(json.dumps(m))
    # one rejected, one stack, one not selected
    p = root / "elements" / f"{ids[5]}.json"
    p.write_text(json.dumps(dict(json.loads(p.read_text()), ok=False)))
    p = root / "elements" / f"{ids[6]}.json"
    p.write_text(json.dumps(dict(json.loads(p.read_text()), emitter="stack")))
    lib["selected"] = ids[:7]
    (root / "library.json").write_text(json.dumps(lib))
    L = PL.PlumeLibrary(root)
    assert sorted(r["key"] for r in L.records) == sorted(ids[:5])
    assert L.dropped == {"rejected": 1, "emitter": 1}
    groups = {r["group"] for r in L.records}
    assert len(groups) == 1 + 0 and L.sources == [big]                 # ids[1:5] moved to ids[0]'s source
    lib["selected"] = ids[:5] + ids[7:]
    (root / "library.json").write_text(json.dumps(lib))
    L = PL.PlumeLibrary(root)
    rng = np.random.default_rng(1)
    picks = Counter(L.pick(rng)[0]["group"] for _ in range(3000))
    assert abs(picks[big] / 3000.0 - 0.5) < 0.05                       # 1 of 2 sources, though 5 of its 6 elements
    for sp in ("train", "val"):
        assert all(r["split"] == sp == PL.element_split(r["group"]) for r in PL.PlumeLibrary(root, sp).records)


def test_library_picks_the_drawn_polarity_and_flags_a_fallback(tmp_path):
    root = _library(tmp_path, n=10, light_share=0.0)
    L = PL.PlumeLibrary(root)
    assert set(L.polarities()) == {"dark"}
    rng = np.random.default_rng(2)
    rec, fb = L.pick(rng, "dark")
    assert rec["meta"]["polarity"] == "dark" and not fb
    rec, fb = L.pick(rng, "light")
    assert fb                                                          # none of that polarity: any, flagged


def test_library_checks_alpha_files_and_schemas(tmp_path):
    root = _library(tmp_path, n=4)
    L = PL.PlumeLibrary(root)
    rec = L.records[0]
    a = L.alpha(rec)
    assert a.dtype == np.float32 and 0.0 <= float(a.min()) and float(a.max()) <= 1.0
    path = root / "elements" / rec["meta"]["alpha_file"]
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    raw[0, 0] = 65535 - raw[0, 0]
    cv2.imwrite(str(path), raw)
    with pytest.raises(ValueError, match="sha256"):
        PL.PlumeLibrary(root).alpha(rec)
    lib = json.loads((root / "library.json").read_text())
    (root / "library.json").write_text(json.dumps(dict(lib, schema="asg.r5_library/0")))
    with pytest.raises(ValueError, match="schema"):
        PL.PlumeLibrary(root)


def test_resolve_library_order(tmp_path):
    (tmp_path / "c" / PL.LIBRARY_DIR).mkdir(parents=True)
    (tmp_path / "c" / PL.LIBRARY_DIR / "library.json").write_text("{}")
    assert PL.resolve_library("/x/y", {PL.LIBRARY_ENV: "/e"}, [tmp_path / "c"]) == PL.Path("/x/y")
    assert PL.resolve_library(None, {PL.LIBRARY_ENV: "/e"}, [tmp_path / "c"]) == PL.Path("/e")
    assert PL.resolve_library(None, {}, [tmp_path / "d", tmp_path / "c"]) == tmp_path / "c" / PL.LIBRARY_DIR
    with pytest.raises(FileNotFoundError):
        PL.resolve_library(None, {}, [tmp_path / "d"])


# --------------------------------------------------------------------------- #
# the generator
# --------------------------------------------------------------------------- #

def test_generator_is_5_0_0_with_the_library_density_and_reads_a_round_4_index(cache, corpus, tmp_path):  # noqa: F811
    assert C.GENERATOR_VERSION == "5.0.0" and C.PLUME_DENSITY == "library" and C.CACHE_INDEX_MAJOR == 4
    old = tmp_path / "cache_r4"
    shutil.copytree(cache, old)
    man = json.loads((old / "cache_manifest.json").read_text())
    (old / "cache_manifest.json").write_text(json.dumps(dict(man, generator_version="4.6.0")))
    gen = C.CompositeGenerator(old, "train", size=TILE, data_root=corpus)
    d = gen.manifest()["plume_density"]
    assert d["kind"] == "library" and d["library"]["elements"] == len(gen._plumes) > 0
    assert d["placement"]["bumper_line"]["car"] == 0.80
    (old / "cache_manifest.json").write_text(json.dumps(dict(man, generator_version="3.2.0")))
    with pytest.raises(ValueError, match="derive"):
        C.CompositeGenerator(old, "train", size=TILE, data_root=corpus)
    shutil.rmtree(old / PL.LIBRARY_DIR)
    (old / "cache_manifest.json").write_text(json.dumps(man))
    with pytest.raises(FileNotFoundError, match="real-plume library"):
        C.CompositeGenerator(old, "train", size=TILE, data_root=corpus)


def test_library_elements_from_evaluation_media_are_refused(cache, corpus, tmp_path):  # noqa: F811
    lib = tmp_path / "lib"
    shutil.copytree(cache / PL.LIBRARY_DIR, lib)
    sha = json.loads(next((lib / "elements").glob("z_*.json")).read_text())["source"]["sha256"]
    ex = tmp_path / "EXCLUDE.json"
    ex.write_text(json.dumps({"sources": [], "item_ids": [], "sha256": [sha], "paths": []}))
    with pytest.raises(ContaminationError, match="real-plume"):
        C.CompositeGenerator(cache, "train", size=TILE, data_root=corpus, exclude=ex, plume_library=lib)


def test_real_plume_positives_place_the_element_below_the_bumper_line(cache, corpus, monkeypatch):  # noqa: F811
    _lenient_core(monkeypatch)
    gen = _gen(cache, corpus, negative_fraction=0.0)
    allowed = {r["key"] for r in gen._plumes.records}
    seen, n_pos = set(), 0
    for i in range(16):
        _img, mask, meta = gen.sample(i, debug=True)
        if meta["label"] != "positive" or meta.get("fallback"):
            continue
        n_pos += 1
        rp = meta["real_plume"]
        assert meta["plume_density"] == "library" and rp["id"] in allowed and meta["element"] == rp["id"]
        assert meta["element_kind"] == "real_plume" and meta["strength_steps"] == 0 and meta["albedo_thins"] == 0
        assert meta["ambient"]["relit"] and meta["tile_reached"] is None
        assert abs(rp["rotation_deg"]) <= PL.ROTATION_DEG and rp["bumper_line"] == PL.bumper_line(meta["vehicle_type"])
        seen.add(rp["id"])
        # no smoke above the bumper line over the vehicle (the frame alpha, after the camera's optics: a margin)
        bx, by, bw, bh = meta["box"]
        a = meta["debug_frame"]["alpha"]
        top = int(by + rp["bumper_line"] * bh - max(4.0, 0.05 * bh))
        x0, x1 = int(bx + 0.1 * bw), int(bx + 0.9 * bw)
        zone = a[max(0, int(by)):max(0, top), x0:x1]
        assert zone.size == 0 or float(zone.max()) < 0.15, (i, float(zone.max()))
    assert n_pos >= 6 and len(seen) >= 2


def test_real_plume_positives_are_deterministic(cache, corpus, monkeypatch):  # noqa: F811
    _lenient_core(monkeypatch)
    a = _gen(cache, corpus, negative_fraction=0.0, seed=77)
    b = _gen(cache, corpus, negative_fraction=0.0, seed=77)
    for i in range(4):
        ra, rb = a.sample(i), b.sample(i)
        assert np.array_equal(ra[0], rb[0]) and np.array_equal(ra[1], rb[1])
        assert (ra[2].get("real_plume") or {}).get("id") == (rb[2].get("real_plume") or {}).get("id")


def test_target_crop_on_the_visible_body_never_anchors_inside_the_source_box(cache, corpus):  # noqa: F811
    gen = _gen(cache, corpus)
    rng = np.random.default_rng(3)
    h, w = 240, 320
    box = (100.0, 80.0, 120.0, 96.0)                                   # bottom at y = 176
    origin = (196.0, 166.0)                                            # the tailpipe, inside the box's bottom band
    a = np.zeros((100, 160), np.float32)                               # window at (100, 100)
    a[60:76, 60:110] = 0.9                                             # dense, all of it inside the box (y < 176)
    a[76:100, 96:160] = 0.4                                            # the visible plume below / beside it
    vis = np.zeros_like(a, bool)
    vis[76:100, 96:160] = True                                         # only the part over the road shows
    scene = {"upscale": 3.0, "aspect": 1.0}
    side = float(TILE) / 3.0
    wh = (side, side)
    for _ in range(20):
        crop = gen._target_crop(rng, scene, a, (100, 100), origin, 96.0, (h, w), wh, 0.2, visible=vis, box=box)
        assert not isinstance(crop, str), crop
        cx0, cy0, cx1, cy1 = crop
        assert cx0 < 196 + 64 and cx1 > 196 and cy1 > 176                # the window holds the road part
    # nothing visible outside the box near the source: no anchor (the old, alpha-only window would anchor there)
    vis2 = np.zeros_like(a, bool)
    vis2[60:76, 60:110] = True
    assert gen._target_crop(rng, scene, a, (100, 100), origin, 96.0, (h, w), wh, 0.2, visible=vis2,
                            box=box) == "tile_detached"
    assert not isinstance(gen._target_crop(rng, scene, a, (100, 100), origin, 96.0, (h, w), wh, 0.2), str)


def test_a_real_plume_and_its_colour_never_depend_on_the_crop(cache, corpus, monkeypatch):  # noqa: F811
    """The element, its placement and its relit colour are made at frame scale before the window is chosen: a
    different crop (another zoom and position) leaves them unchanged."""
    _lenient_core(monkeypatch)
    monkeypatch.setattr(C, "POSITIVE_DISTRACTOR_FRACTION", 0.0)
    orig_crop, orig_measure = C.CompositeGenerator._target_crop, C.CompositeGenerator._library_measure

    def run(variant, seed):
        calls = []

        def target_crop(self, rng, scene, a_eff, xy, origin, bh, hw, wh, share, **kw):
            crop = orig_crop(self, rng, scene, a_eff, xy, origin, bh, hw, wh, share, **kw)
            if isinstance(crop, str) or not variant:
                return crop
            rng.random(3)
            x0, y0, x1, y1 = crop
            s = int(0.25 * (x1 - x0))
            return (max(0, x0 - s), max(0, y0 - s), min(hw[1], x1 + s), min(hw[0], y1 + s))

        def measure(self, frame, a, col, win_after, xy, crop, *args):
            calls.append((a.copy(), col.copy(), tuple(xy), tuple(crop) if crop is not None else None))
            return orig_measure(self, frame, a, col, win_after, xy, crop, *args)
        monkeypatch.setattr(C.CompositeGenerator, "_target_crop", target_crop)
        monkeypatch.setattr(C.CompositeGenerator, "_library_measure", measure)
        gen = _gen(cache, corpus, seed=seed)
        gen.sample([i for i in range(60) if gen.kind_of(i, 0) == "positive"][0], 0)
        return calls[0] if calls else None
    same = 0
    for seed in range(21, 27):
        a, b = run(False, seed), run(True, seed)
        assert (a is None) == (b is None)
        if a is None:
            continue
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]
        same += int(a[3] != b[3])
    assert same >= 2

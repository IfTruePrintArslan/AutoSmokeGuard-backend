"""
smoke_synth v3 (``mlcore.training.composite_dataset``): real smoke composited onto real vehicles.

These tests pin the properties that make the generator safe to train on:

* matte extraction recovers a known alpha, both for smoke filmed on a plain
  backdrop and for masked smoke over a textured background;
* plumes start in the tailpipe zone and every tile is cut inside the frame,
  with the exhaust-ROI or c_ver region geometry the product uses;
* round 4: the label is visible smoke (alpha >= 0.10 and dE >= 5) with an
  ignore band over the rest of the plume; positives and negatives share one
  c_ver upscale distribution (1-12x) and one box-share distribution (up to the
  whole frame); close-range negative kinds; interior crops; darker-than-ground
  smoke in most positives;
* v2's label rule is still reproduced bit for bit by ``label_from_alpha``;
* nothing on the evaluation exclusion list can be indexed or generated from;
* a sample is a pure function of (seed, split, epoch, index), and train / val
  never share a background group or a smoke source;
* negatives have all-zero masks and include the ``paste_control`` kind;
* the trainers' defaults are unchanged and a composite run never writes the
  shipped weights.

Everything runs on CPU with small synthetic fixtures -- no corpus, no detector,
no network.
"""
import atexit
import json
import math
import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from mlcore.config import DEFAULT_SEGMENTER_WEIGHTS, TRAINING_CURVE_PATH
from mlcore.training import composite_dataset as C
from mlcore.training import plume_library as PL
from mlcore.training import plume_sim as PS
from mlcore.training import real_plumes as RP
from mlcore.training import synth_dataset as S
from mlcore.training.finetune_data import ContaminationError

TILE = 64


# --------------------------------------------------------------------------- #
# Synthetic fixtures
# --------------------------------------------------------------------------- #

def _blob_alpha(h, w, rng, peak=0.9):
    """A soft, textured, fully contained smoke-like alpha."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.zeros((h, w), np.float32)
    for _ in range(4):
        cx, cy = rng.uniform(0.35, 0.65) * w, rng.uniform(0.35, 0.65) * h
        sx, sy = rng.uniform(0.06, 0.12) * w, rng.uniform(0.06, 0.12) * h
        a += rng.uniform(0.6, 1.0) * np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
    tex = S.fbm(rng, max(h, w), octaves=3, base_freq=4)[:h, :w]
    a = a * (0.75 + 0.25 * tex)
    return np.clip(a / a.max() * peak, 0.0, 1.0).astype(np.float32)


def _render(bg_u8, alpha, colour, rng, noise=1.5):
    img = C.composite_linear(bg_u8, alpha, np.array(colour, np.float32)).astype(np.float32)
    img += rng.normal(0.0, noise, img.shape)
    return np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8)).copy()


def _normalised(a, support):
    return np.clip(a / np.percentile(a[support], 99.5), 0.0, 1.0)


def _ids(namespace, prefix, n_train, n_val):
    """Group ids that land in both splits (the split is a seeded hash)."""
    train, val, i = [], [], 0
    while len(train) < n_train or len(val) < n_val:
        vid = f"{prefix}{i:08d}x"
        group = f"bg:c1_pakistan:yt:{vid}" if namespace == "bg" else f"smoke:s1:yt:{vid}"
        (val if C._split_of(namespace, group) == "val" else train).append(vid)
        i += 1
    return train[:n_train] + val[:n_val]


def _road(rng, h=240, w=320):
    return cv2.resize(S.procedural_background(rng, 256), (w, h), interpolation=cv2.INTER_LINEAR)


def _smoke_frame(rng, h=240, w=320):
    alpha = _blob_alpha(h, w, rng)
    bg = np.full((h, w, 3), 6, np.uint8)
    return _render(bg, alpha, (226, 224, 222), rng)


def fake_detect(frame):
    h, w = frame.shape[:2]
    return [
        {"bbox": {"x": int(0.30 * w), "y": int(0.30 * h), "w": int(0.38 * w), "h": int(0.40 * h)},
         "vehicle_type": "car", "confidence": 0.9, "view_label": "r"},
        {"bbox": {"x": int(0.05 * w), "y": int(0.20 * h), "w": int(0.22 * w), "h": int(0.30 * h)},
         "vehicle_type": "truck", "confidence": 0.8, "view_label": "sL"},
    ]


def fake_score(renders):
    """Stand-in for the CLIP smoke-likeness scorer (open_clip lives in the extraction venv only)."""
    return [0.9] * len(renders)


try:
    import pymatting  # noqa: F401
    HAVE_MATTING = True
except ImportError:  # the backend venv: masked sources need the extraction venv
    HAVE_MATTING = False
SMOKE_SETS = ["s1_alpha_ready", "IJmond"] if HAVE_MATTING else ["s1_alpha_ready"]


_SIM_LIBRARY: dict[str, Path] = {}
#: Round 4g P3k (ruling 42): render seeds searched for the frame-cap test's precondition (a tile re-rendered for its
#: frame); the search stops at the first seed that holds it.
CAP_TEST_SEEDS = 12


def _sim_library_into(cache):
    """Round 4g P3i: the generator's plume density source -- a tiny smoke-simulation library (6 sims, built once
    per session and copied into every test cache)."""
    src = _SIM_LIBRARY.get("dir")
    if src is None:
        src = Path(tempfile.mkdtemp(prefix="plume_sims_"))
        atexit.register(shutil.rmtree, src, True)
        PS.build_library(src, 6, seed=3, workers=1)
        _SIM_LIBRARY["dir"] = src
    shutil.copytree(src / PS.SIM_LIBRARY_DIR, Path(cache) / PS.SIM_LIBRARY_DIR, dirs_exist_ok=True)


_PLUME_LIBRARY: dict[str, Path] = {}


def _plume_library_into(cache):
    """Round 5 (generator 5.0.0): the generator's plume density source -- a stand-in real-plume library (synthetic
    composites' true alphas, real_plumes.make_standin_library; built once per session, copied into every cache)."""
    src = _PLUME_LIBRARY.get("dir")
    if src is None:
        src = Path(tempfile.mkdtemp(prefix="plume_library_"))
        atexit.register(shutil.rmtree, src, True)
        # plumes 0.8 x their vehicle's width (the real cuts' q10-q25): the fixture's 240 x 320 frames hold close cars
        RP.make_standin_library(src / PL.LIBRARY_DIR, n=20, seed=5, per_source=2, light_share=0.35, extract=False,
                                min_val_sources=3, plume_scale=0.8)
        _PLUME_LIBRARY["dir"] = src
    shutil.copytree(src / PL.LIBRARY_DIR, Path(cache) / PL.LIBRARY_DIR, dirs_exist_ok=True)


def _build(root, cache, exclusion, **kw):
    kw.setdefault("detect_fn", fake_detect)
    kw.setdefault("element_scorer", fake_score)
    kw.setdefault("smoke_datasets", SMOKE_SETS)
    out = C.build_cache(root, cache, exclusion, workers=0, **kw)
    _sim_library_into(cache)
    _plume_library_into(cache)
    return out


@pytest.fixture(scope="module")
def corpus(tmp_path_factory):
    """A tiny data root: road frames from 6 'videos', smoke frames from 6 'videos', one masked set."""
    root = tmp_path_factory.mktemp("composite_root")
    rng = np.random.default_rng(7)
    cars = root / "datasets" / "scraped_cars" / "c1_pakistan"
    cars.mkdir(parents=True)
    for vid in _ids("bg", "car", 4, 2):
        for k in range(2):
            cv2.imwrite(str(cars / f"{vid}_{k:05d}.jpg"), _road(rng))
    (root / "datasets" / "scraped_cars" / "smoky").mkdir()
    cv2.imwrite(str(root / "datasets" / "scraped_cars" / "smoky" / "never_0001.jpg"), _road(rng))
    s1 = root / "datasets" / "scraped_smoke" / "s1_alpha_ready"
    s1.mkdir(parents=True)
    for vid in _ids("smoke", "smk", 4, 2):
        cv2.imwrite(str(s1 / f"yt_{vid}_0000.jpg"), _smoke_frame(rng))
    ij = root / "datasets" / "scraped_smoke" / "s3_masked" / "IJmond"
    (ij / "img").mkdir(parents=True)
    (ij / "mask").mkdir(parents=True)
    for k in range(2):
        bg = _road(rng)
        alpha = _blob_alpha(240, 320, rng)
        img = _render(bg, alpha, (230, 230, 230), rng)
        cv2.imwrite(str(ij / "img" / f"cam_{k}__2024_frame_{k}.jpg"), img)
        mask = np.where(alpha > 0.45, 255, np.where(alpha > 0.05, 155, 0)).astype(np.uint8)
        cv2.imwrite(str(ij / "mask" / f"cam_{k}__2024_frame_{k}.png"), mask)
    exclude = root / "EXCLUDE.json"
    exclude.write_text(json.dumps({"sources": ["src_unrelated_eval_source"], "item_ids": [],
                                   "sha256": ["0" * 64], "paths": []}))
    return root


@pytest.fixture(scope="module")
def cache(corpus, tmp_path_factory):
    out = tmp_path_factory.mktemp("composite_cache")
    exclusion = C.ExclusionList.load(corpus / "EXCLUDE.json", corpus)
    manifest = _build(corpus, out, exclusion)
    assert manifest["counts"]["splits"]["elements"].get("train") and manifest["counts"]["splits"]["elements"].get("val")
    return out


def _gen(cache, corpus, split="train", **kw):
    return C.CompositeGenerator(cache, split, size=TILE, data_root=corpus, **kw)


def _lenient_core(monkeypatch):
    """Round 4f (R1) floors made negligible for control-flow tests.  Round 4g: the generator accepts with the
    configured VisibilityRule (default: the LOOSE floor) and no longer calls visible_core; the patch is kept so
    tests written against round 4f stay meaningful if visible_core is used again.  Round 4g: one candidate per
    call (no placement / strength loops), so the fixture's synthetic roads -- filed under an on-board dataset but
    with no hood -- drop the on-board hood band (ONBOARD_VIDEO_DATASETS; the band has its own tests)."""
    monkeypatch.setattr(C, "ACCEPT_MIN", {k: 1e-6 for k in C.ACCEPT_MIN})
    monkeypatch.setattr(C, "ONBOARD_VIDEO_DATASETS", frozenset())
    # Round 4g P3b: the tile-contrast reach (a visibility floor, TILE_REACH_MIN) has its own tests; the fixture's
    # flat synthetic roads leave dense targets out of reach often enough to send a slot to the anchor
    monkeypatch.setattr(C, "TILE_REACH_MIN", 0.0)
    # ... and the ground preference (round 4g P3c, ground_preferred: its own tests): the fixture's mid-grey synthetic
    # roads would re-place most candidates before their features are computed
    monkeypatch.setattr(C, "TILE_GROUND_LIGHT_BELOW", (101.0, 101.0))
    monkeypatch.setattr(C, "TILE_GROUND_DARK_ABOVE", (0.0, 0.0))
    _fixture_inside_caps(monkeypatch)


def _sim_density(monkeypatch):
    """Round 5 (generator 5.0.0): the plume density is a real plume from the library (PLUME_DENSITY "library");
    tests of the 4.x simulated density (its snapshot, its fit, its colour solve) pin it back."""
    monkeypatch.setattr(C, "PLUME_DENSITY", "hybrid")


def _fixture_inside_caps(monkeypatch):
    """Round 4g P3i: the fixture's source is a close car (a 121 x 96 box, 15% of a 240 x 320 frame, 72 rows of road
    under it), and a sim plume (generator 4.4.0) rising from its bumper keeps over the inside-box caps: 7,550
    geo:inside_box rejects in 16 slots, 7 of them ending in the anchor.  Control-flow tests use looser caps (the
    caps have their own tests; placement is measured on the real cache)."""
    monkeypatch.setattr(C, "INSIDE_BOX_CAP", (0.5, 0.7))
    monkeypatch.setattr(C, "REAR_END_INSIDE_MAX", 0.7)
    # Round 4g P3j: generator 4.4.1 carries a close source's plume outward beside its box (ruling 34: the fixture's
    # car, 15% of its frame, is a close source; its trucks stand 16 px from the frame's left edge, so their plumes
    # run off it) and gives a candidate 8 geometry draws: with both, 4 of these tests found too few structural passes
    # (the drift and the tries have their own tests and are measured on the real cache).  Round 4g P3k: the drift is
    # off in generator 4.4.2's geometry ("fitted"); kept off here for tests that switch to the "occluded" one
    monkeypatch.setattr(C, "CLOSE_LATERAL_SHARE", (10.0, 20.0))
    monkeypatch.setattr(C, "GEOMETRY_TRIES", 12)
    # Round 5 (generator 5.0.0): a real plume is placed at its vehicle's scale, never fitted; the fixture's close car
    # (15% of a 240 x 320 frame, zoomed) sends most of them past the frame's edge band.  Control-flow tests let the
    # placement shrink one to fit (plume_library.FIT_SCALES; off in the generator, measured on the real cache)
    monkeypatch.setattr(PL, "FIT_SCALES", (1.0, 0.8, 0.64, 0.5, 0.4))


# --------------------------------------------------------------------------- #
# Matte extraction
# --------------------------------------------------------------------------- #

def test_alpha_ready_matte_recovers_known_alpha_over_black():
    rng = np.random.default_rng(1)
    h, w = 240, 320
    truth = _blob_alpha(h, w, rng)
    img = _render(np.full((h, w, 3), 5, np.uint8), truth, (228, 226, 224), rng)
    mattes, rejects = C.extract_alpha_ready(img)
    assert len(mattes) == 1, rejects
    m = mattes[0]
    x, y, bw, bh = m.stats["src_box"]
    t = truth[y:y + bh, x:x + bw]
    support = (t > 0.02) | (m.alpha > 0.02)
    err = np.abs(_normalised(t, t > 0.05) - m.alpha)[support]
    assert err.mean() < 0.04, err.mean()
    assert m.stats["kind"] == "white" and m.stats["polarity"] == "dark_bg"


def test_alpha_ready_black_smoke_on_white_backdrop():
    rng = np.random.default_rng(2)
    h, w = 240, 320
    truth = _blob_alpha(h, w, rng, peak=0.98)  # dense black smoke is (nearly) opaque at its core
    img = _render(np.full((h, w, 3), 246, np.uint8), truth, (28, 28, 30), rng)
    mattes, rejects = C.extract_alpha_ready(img)
    assert len(mattes) == 1, rejects
    m = mattes[0]
    x, y, bw, bh = m.stats["src_box"]
    t = truth[y:y + bh, x:x + bw]
    err = np.abs(_normalised(t, t > 0.05) - m.alpha)[(t > 0.02) | (m.alpha > 0.02)]
    assert err.mean() < 0.05, err.mean()
    assert m.stats["kind"] == "black" and m.stats["polarity"] == "bright_bg"


def test_masked_matte_recovers_known_alpha_over_textured_background():
    pytest.importorskip("pymatting")      # extraction venv only
    rng = np.random.default_rng(3)
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    bg = 95 + 22 * np.sin(xx / 23.0) + 18 * np.cos(yy / 31.0) + 0.08 * xx
    bg = np.clip(np.stack([bg * 0.95, bg, bg * 1.05], axis=2), 0, 255).astype(np.uint8)
    truth = _blob_alpha(h, w, rng)
    img = _render(bg, truth, (222, 222, 222), rng)
    mattes, rejects = C.extract_masked(img, truth > 0.04)
    assert len(mattes) == 1, rejects
    m = mattes[0]
    x, y, bw, bh = m.stats["src_box"]
    t = truth[y:y + bh, x:x + bw]
    err = np.abs(_normalised(t, t > 0.05) - m.alpha)[(t > 0.05)]
    # The background behind the smoke is inpainted, not known: over this
    # texture that costs 0.06-0.095 MAE across seeds (0.004 of it from the
    # closed-form extent versus a geometric feather).
    assert err.mean() < 0.10, err.mean()


def test_textured_background_is_not_alpha_ready():
    rng = np.random.default_rng(4)
    img = _render(_road(rng), _blob_alpha(240, 320, rng), (230, 230, 230), rng)
    mattes, rejects = C.extract_alpha_ready(img)
    assert not mattes
    assert rejects[0][0] == "background_not_plain"


def test_coloured_smoke_is_rejected():
    rng = np.random.default_rng(5)
    h, w = 240, 320
    img = _render(np.full((h, w, 3), 5, np.uint8), _blob_alpha(h, w, rng), (40, 200, 230), rng)  # yellow ink
    mattes, rejects = C.extract_alpha_ready(img)
    assert not mattes and "coloured" in [r for r, _ in rejects]


def test_static_overlay_is_found_across_frames(tmp_path):
    """A watermark burnt into every frame of a video is found; the moving smoke is not."""
    rng = np.random.default_rng(6)
    paths = []
    for k in range(5):
        alpha = np.roll(_blob_alpha(240, 320, rng), (k * 47 - 90, k * 61 - 120), axis=(0, 1))  # the smoke drifts
        img = _render(np.full((240, 320, 3), 6, np.uint8), alpha, (226, 224, 222), rng)
        cv2.putText(img, "PREVIEW", (60, 130), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (90, 90, 90), 4)
        path = tmp_path / f"f{k}.jpg"
        cv2.imwrite(str(path), img)
        paths.append(str(path))
    ov = C.static_overlay(paths)
    assert ov is not None
    text = cv2.resize((ov >= C.STATIC_OVERLAY_SHARE).astype(np.uint8), (320, 240), interpolation=cv2.INTER_NEAREST)
    assert text[100:135, 70:250].mean() > 0.2       # the watermark band
    assert text[:60].mean() < 0.02                    # not the moving smoke


# --------------------------------------------------------------------------- #
# Geometry
# --------------------------------------------------------------------------- #

def test_tailpipe_origin_inside_zone_and_crops_inside_frame():
    rng = np.random.default_rng(11)
    for _ in range(400):
        h, w = int(rng.integers(200, 1100)), int(rng.integers(200, 1100))
        bw, bh = rng.uniform(40, 0.6 * w), rng.uniform(30, 0.6 * h)
        box = (rng.uniform(0, w - bw), rng.uniform(0, h - bh), bw, bh)
        origin = C.tailpipe_origin(box, rng)
        assert C.in_tailpipe_zone(origin, box)
        for crop in (C.jittered_exhaust_roi(box, (h, w), rng), C.random_rear_region(box, (h, w), rng)):
            x0, y0, x1, y1 = crop
            assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
        ev = np.zeros((h, w), np.float32)
        ox, oy = int(min(origin[0], w - 1)), int(min(origin[1], h - 1))
        ev[max(0, oy - 40):oy + 5, max(0, ox - 30):ox + 30] = 0.8
        region = C.simulate_dbnet_region(ev, rng)
        assert region is not None
        x0, y0, x1, y1 = region
        assert 0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h


def test_exhaust_roi_crop_is_the_products_geometry_without_jitter():
    from mlcore.detector import VehicleDetector

    rng = np.random.default_rng(0)
    box = (100.0, 80.0, 200.0, 120.0)
    roi = VehicleDetector.exhaust_roi({"x": 100, "y": 80, "w": 200, "h": 120}, (480, 640))
    assert C.jittered_exhaust_roi(box, (480, 640), rng, jitter=0.0) == (
        roi["x"], roi["y"], roi["x"] + roi["w"], roi["y"] + roi["h"])


def test_region_crop_is_bbox_plus_ten_percent_of_dbnet_blocks():
    h, w = 540, 960                    # DB-Net's own resolution: 16 px blocks
    gw, gh, sx, sy = C.dbnet_grid(h, w)
    assert (gw, gh, sx, sy) == (60, 34, 16.0, 540 / 34)
    xs, ys = np.array([10, 11, 12]), np.array([5, 5, 6])
    x0, y0, x1, y1 = C.region_crop_box(xs, ys, sx, sy, h, w)
    bx0, bx1 = 160, 208
    by0, by1 = int(5 * sy), int(np.ceil(7 * sy))
    assert (x0, x1) == (bx0 - int(0.1 * (bx1 - bx0)), bx1 + int(0.1 * (bx1 - bx0)))
    assert (y0, y1) == (by0 - int(0.1 * (by1 - by0)), by1 + int(0.1 * (by1 - by0)))


def test_region_crop_matches_smoke_cver_when_available():
    cver = pytest.importorskip("mlcore.smoke_cver")
    dbnet = pytest.importorskip("mlcore.dbnet")
    rng = np.random.default_rng(3)
    for h, w in ((480, 854), (1080, 1920), (720, 1280)):
        assert C.dbnet_input_size(h, w) == dbnet.input_size(h, w)
        gw, gh, sx, sy = C.dbnet_grid(h, w)
        grid = (rng.random((gh, gw)) > 0.93).astype(np.float32)
        for region in cver.block_regions(grid, 0.5, 2, h, w):
            box, _ = cver._region_crop(region, h, w)
            xs_ = np.round(region["x0"] / sx).astype(int)
            ys_ = np.round(region["y0"] / sy).astype(int)
            assert C.region_crop_box(xs_, ys_, sx, sy, h, w) == box


# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_label_rule_identical_to_v2(seed):
    rng = np.random.default_rng(seed)
    alpha, label, _params = S.make_plume_alpha(rng, 256, (128.0, 160.0), target_coverage=0.12)
    ours = C.label_from_alpha(alpha, 256)
    assert int((ours != label).sum()) <= 2       # float rounding at the iso-contour only
    assert ours.sum() > 0


def test_opacity_needed_reaches_min_coverage():
    rng = np.random.default_rng(9)
    a = _blob_alpha(256, 256, rng, peak=1.0) * 0.6
    need = C._opacity_needed(a, 256)
    assert C.label_from_alpha(a * need * 1.001, 256).mean() >= C.MIN_LABEL_COVERAGE - 1e-4


# --------------------------------------------------------------------------- #
# Exclusion
# --------------------------------------------------------------------------- #

def test_build_refuses_without_an_exclusion_list(tmp_path, monkeypatch):
    monkeypatch.delenv(C.EXCLUDE_ENV, raising=False)
    with pytest.raises(ContaminationError):
        C.resolve_exclusion(None, tmp_path)


def test_item_on_the_exclusion_list_by_sha256_raises(corpus, tmp_path):
    victim = sorted((corpus / "datasets" / "scraped_cars" / "c1_pakistan").glob("*.jpg"))[0]
    ex = tmp_path / "EXCLUDE.json"
    ex.write_text(json.dumps({"sources": [], "item_ids": [], "paths": [],
                              "sha256": [C.sha256_file(victim)]}))
    with pytest.raises(ContaminationError, match=victim.name):
        _build(corpus, tmp_path / "cache", C.ExclusionList.load(ex, corpus))
    assert not (tmp_path / "cache" / "backgrounds.jsonl").exists()


def test_item_from_an_excluded_source_raises(corpus, tmp_path):
    """A manifest record naming an evaluation source (URL id or source token) is refused."""
    root = tmp_path / "root"
    cars = root / "datasets" / "scraped_cars" / "c1_pakistan"
    cars.mkdir(parents=True)
    rng = np.random.default_rng(0)
    cv2.imwrite(str(cars / "abcdefghijk_00001.jpg"), _road(rng))
    (root / "datasets" / "scraped_cars" / "manifest.jsonl").write_text(json.dumps({
        "id": "yt_abcdefghijk_1", "file": "c1_pakistan/abcdefghijk_00001.jpg",
        "source_url": "https://www.youtube.com/watch?v=EVALVIDEO01", "from_video": "EVALVIDEO01"}) + "\n")
    for exclusion in (
        {"sources": [], "item_ids": [], "sha256": [], "paths": [], "urls": ["https://youtu.be/EVALVIDEO01"]},
        {"sources": ["src_EVALVIDEO01"], "item_ids": [], "sha256": [], "paths": []},
    ):
        ex = tmp_path / "EXCLUDE.json"
        ex.write_text(json.dumps(exclusion))
        with pytest.raises(ContaminationError, match="abcdefghijk"):
            _build(root, tmp_path / "cache", C.ExclusionList.load(ex, root))


def test_manifest_naming_an_eval_source_after_the_build_is_caught(tmp_path):
    """Scrapers keep writing manifests: a source named as evaluation media *after* indexing is still refused."""
    root = tmp_path / "root"
    cars = root / "datasets" / "scraped_cars" / "c1_pakistan"
    cars.mkdir(parents=True)
    s1 = root / "datasets" / "scraped_smoke" / "s1_alpha_ready"
    s1.mkdir(parents=True)
    rng = np.random.default_rng(1)
    for k in range(2):
        cv2.imwrite(str(cars / f"vidAAAAAAAA_{k:05d}.jpg"), _road(rng))
    cv2.imwrite(str(s1 / "yt_smkBBBBBBBB_0000.jpg"), _smoke_frame(rng))
    ex = tmp_path / "EXCLUDE.json"
    ex.write_text(json.dumps({"sources": [], "item_ids": [], "sha256": [], "paths": [],
                              "urls": ["https://commons.wikimedia.org/wiki/File:Eval_photo.jpg"]}))
    exclusion = C.ExclusionList.load(ex, root)
    cache = tmp_path / "cache"
    _build(root, cache, exclusion)
    (root / "datasets" / "scraped_cars" / "manifest.jsonl").write_text(json.dumps({
        "file": "c1_pakistan/vidAAAAAAAA_00001.jpg",
        "page_url": "https://commons.wikimedia.org/wiki/File:Eval_photo.jpg"}) + "\n")
    with pytest.raises(ContaminationError, match="vidAAAAAAAA_00001"):
        C.CompositeGenerator(cache, "train", size=TILE, data_root=root)
    with pytest.raises(ContaminationError, match="vidAAAAAAAA_00001"):
        _build(root, cache, exclusion)


def test_file_quarantined_in_its_manifest_but_still_on_disk_raises(tmp_path):
    root = tmp_path / "root"
    cars = root / "datasets" / "scraped_cars" / "c3_photos"
    cars.mkdir(parents=True)
    cv2.imwrite(str(cars / "wp_photo.jpg"), _road(np.random.default_rng(0)))
    (root / "datasets" / "scraped_cars" / "manifest_wp.jsonl").write_text(json.dumps({
        "id": "wp_photo", "file": "c3_photos/wp_photo.jpg", "status": "excluded"}) + "\n")
    ex = tmp_path / "EXCLUDE.json"
    ex.write_text(json.dumps({"sources": [], "item_ids": [], "sha256": [], "paths": []}))
    with pytest.raises(ContaminationError, match="status=excluded"):
        _build(root, tmp_path / "cache", C.ExclusionList.load(ex, root))


def test_generator_rechecks_the_exclusion_list(cache, corpus, tmp_path):
    row = json.loads((cache / "backgrounds.jsonl").read_text().splitlines()[0])
    ex = tmp_path / "EXCLUDE.json"
    ex.write_text(json.dumps({"sources": [], "item_ids": [], "paths": [], "sha256": [row["sha256"]]}))
    with pytest.raises(ContaminationError):
        _gen(cache, corpus, exclude=ex)


def test_smoky_folder_and_synthetic_smoke5k_are_never_sources(corpus, tmp_path):
    assert not any("smoky" in b.rel for b in C.inventory_backgrounds(corpus))
    s5 = tmp_path / "datasets" / "scraped_smoke" / "s3_masked" / "SMOKE5K"
    (s5 / "img").mkdir(parents=True)
    (s5 / "mask").mkdir(parents=True)
    for name in ("train_1_2", "train_ckabc123"):
        cv2.imwrite(str(s5 / "img" / f"{name}.jpg"), np.zeros((32, 32, 3), np.uint8))
        cv2.imwrite(str(s5 / "mask" / f"{name}.png"), np.zeros((32, 32), np.uint8))
    items, skipped = C.inventory_smoke(tmp_path)
    assert [i.key for i in items] == ["SMOKE5K:train_ckabc123.jpg"]
    assert skipped["SMOKE5K:synthetic_excluded"] == 1


def test_povsseg_and_roboflow_are_never_smoke_sources(tmp_path):
    """PoVSSeg stays an independent benchmark; roboflow_smoke contains augmented evaluation frames."""
    d = tmp_path / "datasets"
    (d / "PoVSSeg" / "extracted" / "test_set" / "image").mkdir(parents=True)
    (d / "PoVSSeg" / "extracted" / "test_set" / "lable").mkdir(parents=True)
    cv2.imwrite(str(d / "PoVSSeg/extracted/test_set/image/img1.png"), np.zeros((32, 32, 3), np.uint8))
    cv2.imwrite(str(d / "PoVSSeg/extracted/test_set/lable/label1.png"), np.ones((32, 32), np.uint8))
    rb = d / "roboflow_smoke_masks"
    (rb / "images").mkdir(parents=True)
    (rb / "masks").mkdir(parents=True)
    cv2.imwrite(str(rb / "images" / "a.jpg"), np.zeros((32, 32, 3), np.uint8))
    cv2.imwrite(str(rb / "masks" / "a.png"), np.full((32, 32), 255, np.uint8))
    (rb / "index.json").write_text(json.dumps([{"img": "a.jpg", "file": "a.jpg", "gid": "roboflow:a", "rep": True}]))
    items, _ = C.inventory_smoke(tmp_path)
    assert items == []
    assert "povsseg" not in C.ELEMENT_WEIGHTS and "roboflow" not in C.ELEMENT_WEIGHTS


def test_dbnet_screen_layouts_are_understood(tmp_path):
    rel = "datasets/scraped_cars/c1_pakistan/x_00001.jpg"
    layouts = [
        [{"rel": rel, "flagged": True}],
        {"items": {rel: {"smoke": True}}},
        {"flagged": ["scraped_cars/c1_pakistan/x_00001.jpg"], "clean": []},
        {rel: {"status": "flagged", "max_prob": 0.8}},
    ]
    for k, layout in enumerate(layouts):
        f = tmp_path / f"s{k}.json"
        f.write_text(json.dumps(layout))
        assert C.screen_verdict({"rel": rel, "key": "c1_pakistan:x_00001.jpg", "sha256": "ab" * 32},
                                C.load_dbnet_screen(f)) is True, layout
    f = tmp_path / "clean.json"
    f.write_text(json.dumps([{"path": rel, "flagged": False}]))
    assert C.screen_verdict({"rel": rel}, C.load_dbnet_screen(f)) is False
    assert C.screen_verdict({"rel": "datasets/other.jpg"}, C.load_dbnet_screen(f)) is None


def test_dbnet_screen_is_opt_in_and_recorded(corpus, tmp_path):
    """Ruling: DB-Net's flags are ~97% false positives, so the screen filters only when asked."""
    bgs = C.inventory_backgrounds(corpus)
    flagged = bgs[0].rel
    exclusion = C.ExclusionList.load(corpus / "EXCLUDE.json", corpus)
    cache = tmp_path / "cache"
    cache.mkdir()
    screen = cache / "dbnet_screen.json"
    screen.write_text(json.dumps({"items": {b.rel.split("datasets/", 1)[1]: {"flag": b.rel == flagged} for b in bgs}}))
    # Default: recorded as an artifact, not applied.
    man = _build(corpus, cache, exclusion)
    rows = [json.loads(l) for l in (cache / "backgrounds.jsonl").read_text().splitlines()]
    assert flagged in {r["rel"] for r in rows} and len(rows) == len(bgs)
    assert man["dbnet_screen"] == {**man["dbnet_screen"], "applied": False, "flagged": 1}
    gen = C.CompositeGenerator(cache, C._split_of("bg", next(b.group for b in bgs if b.rel == flagged)),
                               size=TILE, data_root=corpus)
    assert flagged in {b["rel"] for b in gen.backgrounds}
    # Opt-in: the flagged background is gone, and so is any background the screen does not name.
    man = _build(corpus, tmp_path / "cache_screened", exclusion, dbnet_screen=screen)
    rows = [json.loads(l) for l in (tmp_path / "cache_screened" / "backgrounds.jsonl").read_text().splitlines()]
    assert flagged not in {r["rel"] for r in rows} and len(rows) == len(bgs) - 1
    assert man["dbnet_screen"]["applied"] is True
    partial = tmp_path / "partial.json"
    partial.write_text(json.dumps([{"rel": bgs[0].rel, "flagged": False}]))
    with pytest.raises(ValueError, match="does not name"):
        _build(corpus, tmp_path / "cache_partial", exclusion, dbnet_screen=partial)
    gen = C.CompositeGenerator(cache, C._split_of("bg", next(b.group for b in bgs if b.rel == flagged)),
                               size=TILE, data_root=corpus, apply_dbnet_screen=True)
    assert flagged not in {b["rel"] for b in gen.backgrounds}


def test_s2_vehicle_exhaust_frames_are_never_read(corpus, tmp_path):
    """s2 frames contain real, unlabelled smoke: never a background, never an element source."""
    root = tmp_path / "root"
    s2 = root / "datasets" / "scraped_smoke" / "s2_vehicle_exhaust"
    s2.mkdir(parents=True)
    cv2.imwrite(str(s2 / "yt_abc_0001.jpg"), _road(np.random.default_rng(0)))
    (root / "datasets" / "scraped_cars").mkdir(parents=True)
    smoke, _ = C.inventory_smoke(root)
    assert smoke == [] and C.inventory_backgrounds(root) == []


def test_elements_failing_the_smoke_filter_are_never_used(corpus, tmp_path):
    exclusion = C.ExclusionList.load(corpus / "EXCLUDE.json", corpus)
    man = _build(corpus, tmp_path / "cache", exclusion, element_scorer=lambda r: [0.1] * len(r))
    assert (tmp_path / "cache" / "elements.jsonl").read_text() == ""
    assert any(k.endswith("clip_not_smoke") for k in man["counts"]["elements"])
    man = _build(corpus, tmp_path / "cache_unscored", exclusion, element_scorer=None)
    assert (tmp_path / "cache_unscored" / "elements.jsonl").read_text() == ""
    assert any(k.endswith("unscored") for k in man["counts"]["elements"])


def test_structure_check_flags_straight_edges_and_interior_text():
    rng = np.random.default_rng(12)
    blob = _blob_alpha(200, 200, rng, peak=1.0)
    white = np.full((200, 200, 3), 230, np.float32)
    soft = C.structure_stats(blob, white)
    assert soft["line_frac"] <= C.MAX_LINE_FRACTION and soft["interior_edges"] <= C.MAX_INTERIOR_EDGES
    box = np.zeros((200, 200), np.float32)
    box[30:170, 40:160] = 1.0
    assert C.structure_stats(box, white)["line_frac"] > C.MAX_LINE_FRACTION
    yy, xx = np.mgrid[0:200, 0:200].astype(np.float32)
    cloud = np.clip(1.3 * np.exp(-((xx - 100) / 85) ** 2 - ((yy - 100) / 60) ** 2), 0, 1)
    cloud = (cloud * (0.85 + 0.15 * S.fbm(rng, 200, octaves=3))).astype(np.float32)
    ink = np.zeros((200, 200), np.uint8)
    for y in (62, 90, 118, 146):       # a stock-footage watermark tiled across the plume
        cv2.putText(ink, "PREVIEW", (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 255, 2)
    text = np.clip(cloud - 0.3 * (ink > 0), 0.0, 1.0).astype(np.float32)   # a faint watermark in dense smoke
    assert C.structure_stats(cloud, white)["interior_edges"] <= C.MAX_INTERIOR_EDGES
    assert C.structure_stats(text, white)["interior_edges"] > C.MAX_INTERIOR_EDGES


def test_upscale_cap_on_vehicles_and_crops(cache, corpus):
    tiny = {"bbox": {"x": 100, "y": 100, "w": 50, "h": 34}, "vehicle_type": "car", "confidence": 0.9}   # ROI ~6.5x
    small = {"bbox": {"x": 100, "y": 100, "w": 100, "h": 70}, "vehicle_type": "car", "confidence": 0.9}  # ROI ~3.2x
    big = {"bbox": {"x": 100, "y": 100, "w": 300, "h": 220}, "vehicle_type": "car", "confidence": 0.9}
    kept = C.eligible_vehicles([tiny, small, big], (720, 1280), size=256)
    assert [d["bbox"]["w"] for d in kept] == [100, 300]            # exhaust-ROI tiles: <= MAX_CROP_UPSCALE
    assert len(C.eligible_vehicles([tiny, small, big], (720, 1280), size=256, roi=False)) == 3   # c_ver: any box
    gen = _gen(cache, corpus)
    modes = set()
    for i in range(40):
        _img, _mask, meta = gen.sample(i)
        x0, y0, x1, y1 = meta["crop"]
        cap = C.MAX_CVER_UPSCALE if meta["tile_mode"] == "cver" else C.MAX_CROP_UPSCALE * 1.06
        assert C.crop_upscale(x1 - x0, y1 - y0, TILE) <= cap, meta["tile_mode"]
        modes.add(meta["tile_mode"])
    assert modes == {"roi", "cver"}


def test_visible_label_marks_only_visible_smoke():
    rng = np.random.default_rng(3)
    before = np.full((64, 64, 3), 120, np.uint8)
    alpha = _blob_alpha(64, 64, rng, peak=0.9)
    same = C.composite_linear(before, alpha, np.array([120, 120, 120], np.float32))   # smoke the colour of the road
    assert not C.visible_label(before, same, alpha, 64).any()
    seen = C.composite_linear(before, alpha, np.array([20, 20, 22], np.float32))       # black smoke on grey
    label = C.visible_label(before, seen, alpha, 64)
    assert label.mean() > C.VISIBLE_MIN_AREA
    assert not label[alpha < C.VISIBLE_MIN_ALPHA].any()


def _plume_vs_ring(frame, alpha, camera):
    """Mean Lab over the alpha >= 0.10 plume minus the mean over a ring around it, in the camera's colours."""
    m = alpha >= C.LABEL_MIN_ALPHA
    r = int(np.clip(round(0.25 * np.sqrt(m.sum())), 4, 40))
    ring = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    ring = ring.astype(bool) & ~m
    lab = cv2.cvtColor(C.camera_colour(frame, camera).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    return lab[m].mean(0) - lab[ring].mean(0), lab[m].mean(0)


def test_smoke_colour_is_solved_against_its_surroundings(cache, corpus):
    """C4: the plume's contrast with the ring around it -- dL, and the a*/b* offsets -- is the drawn target,
    through the sample's camera colours; the smoke tint itself stays near-neutral."""
    assert 0.65 <= C.DARKER_SHARE <= 0.85
    gen = _gen(cache, corpus)
    rng = np.random.default_rng(0)
    errs, tints, signs = [], [], []
    for i in range(90):  # round 4e: stronger dark targets -- more are out of reach (black smoke) on this ground
        ground = np.clip(rng.normal(rng.uniform(70, 170), 6, (140, 140, 3)), 0, 255).astype(np.uint8)
        ground = cv2.GaussianBlur(ground, (0, 0), 2.0)
        a = _blob_alpha(60, 60, rng, peak=float(rng.uniform(0.7, 1.0)))
        c = np.full((60, 60, 3), 128, np.uint8)
        polarity = "dark" if i % 3 else "light"
        camera = C.draw_camera(rng)["colour"]
        col, a_out, info = gen._colour(rng, ground, a, c, (40, 40), polarity, camera)
        assert col.shape == (60, 60, 3) and a_out.shape == (60, 60) and np.isfinite(col).all()
        # round 4c (W3): the colour is solved at the plume's own alpha -- never thickened (no alpha gain), only
        # capped (no opaque "ink blots"); round 4e (E2): a light plume is thinned to LIGHT_ALPHA_P95_MAX
        capped = np.minimum(a, C.ALPHA_CAP).astype(np.float32)
        f = C.light_alpha_factor(capped) if polarity == "light" else 1.0
        assert info["light_thin"] == round(f, 3) and f <= 1.0
        assert np.allclose(a_out, 1.0 - (1.0 - capped) ** f, atol=1e-5) and float(a_out.max()) <= C.ALPHA_CAP + 1e-6
        assert np.all(a_out <= capped + 1e-6)                                    # thinned, never thickened
        frame = ground.copy()
        frame[40:100, 40:100] = C.composite_linear(ground[40:100, 40:100], a_out, col)
        alpha = np.zeros(ground.shape[:2], np.float32)
        alpha[40:100, 40:100] = a_out
        d_lab, _ = _plume_vs_ring(frame, alpha, camera)
        target = np.array(info["target_d_lab"])
        if (polarity == "dark" and info["smoke_lab"][0] > info["smoke_l_floor"] + 1.0) or (polarity == "light" and info["smoke_lab"][0] < 99.0):
            errs.append(abs(d_lab[0] - target[0]))                              # reachable: the target is met
        signs.append(np.sign(d_lab[0]) == (-1 if polarity == "dark" else 1))
        l_s, a_s, b_s = info["smoke_lab"]
        tints.append((a_s, b_s))
        assert C.SMOKE_TINT_LIMIT[0][0] <= a_s <= C.SMOKE_TINT_LIMIT[0][1]
        assert C.SMOKE_TINT_LIMIT[1][0] <= b_s <= C.SMOKE_TINT_LIMIT[1][1]
    # (the solver's plume is the visible label, this check's the alpha >= 0.10 matte: a few units apart)
    # (round 4c, W3: no alpha gain at all, so more targets are out of reach -- black / white smoke)
    # (round 4g P3: dark smoke keeps in-scattered light -- DARK_SMOKE_L_FLOOR -- so more dark targets are out of reach)
    assert len(errs) >= 12 and float(np.median(errs)) < 3.5
    assert float(np.mean(signs)) >= 0.9
    assert float(np.std([t[1] for t in tints])) > 1.0                           # a spread of tints


def test_plume_contrast_targets_match_the_real_spread():
    rng = np.random.default_rng(1)
    dark = np.array([C._quantile_draw(rng, C.SMOKE_CONTRAST["dark"]) for _ in range(4000)])
    light = np.array([C._quantile_draw(rng, C.SMOKE_CONTRAST["light"]) for _ in range(4000)])
    # round 4e: the dark targets sit above the real spread -- the measured plume (faint fringe included, through
    # the camera and the product's enhance) lands well short of its target (G1 dL / dE on the gate positives)
    assert 13.0 <= np.median(dark) <= 17.0 and np.percentile(dark, 90) >= 22.0     # real: 11.0, p90 22.6
    assert 19.0 <= np.median(light) <= 26.0 and np.percentile(light, 90) >= 32.0  # real: 23.1, p90 32.8
    assert C.SMOKE_DB["dark"][0] < 0 and max(sd for _m, sd in C.SMOKE_DB.values()) >= 3.0


def test_polarity_share_of_emitted_positives(cache, corpus, monkeypatch):
    _lenient_core(monkeypatch)
    gen = _gen(cache, corpus, negative_fraction=0.0)
    kinds = [m["colour_kind"] for m in (gen.sample(i)[2] for i in range(40)) if m["label"] == "positive"]
    assert len(kinds) >= 20 and set(kinds) <= set(C.SMOKE_KINDS)
    assert 0.55 <= kinds.count("dark") / len(kinds) <= 0.95


def test_polarity_follows_the_ring_luminance(cache, corpus):
    """C4 (round 4c): with no polarity given, a plume is dark when its uniform draw falls below
    DARK_SHARE_BY_RING_L at its ring's mean L* -- the same draw gives light smoke over dark ground and
    dark smoke over road grey."""
    gen = _gen(cache, corpus)
    rng = np.random.default_rng(3)
    a = _blob_alpha(60, 60, rng, peak=0.9)
    c = np.full((60, 60, 3), 128, np.uint8)
    knots_l, knots_p = zip(*C.DARK_SHARE_BY_RING_L)
    p_low, p_mid = float(np.interp(11.0, knots_l, knots_p)), float(np.interp(42.0, knots_l, knots_p))
    assert p_low < p_mid and min(knots_p) >= 0.3                       # loose: never only light on dark ground
    u = 0.5 * (p_low + p_mid)
    for grey, want in ((30, "light"), (100, "dark")):                  # sRGB 30 ~ L* 11, 100 ~ L* 42
        ground = np.full((140, 140, 3), grey, np.uint8)
        _col, _a, info = gen._colour(rng, ground, a, c, (40, 40), None, None, u_polarity=u)
        assert info["polarity"] == want
        assert (info["target_d_lab"][0] < 0) == (want == "dark")


def test_thickness_rejects_strands_but_keeps_elongated_haze():
    strands = np.zeros((300, 300), np.float32)
    for x in (60, 120, 180):
        cv2.line(strands, (x, 10), (x + 40, 290), 1.0, 6)
    haze = np.zeros((300, 600), np.float32)
    cv2.ellipse(haze, (300, 150), (280, 40), 0, 0, 360, 1.0, -1)           # 7:1 horizontal haze
    blob = _blob_alpha(300, 300, np.random.default_rng(1), peak=1.0)
    assert C.thickness_ratio(strands) < C.MIN_THICKNESS_RATIO
    assert C.thickness_ratio(haze) >= C.MIN_THICKNESS_RATIO
    assert C.thickness_ratio(blob) >= C.MIN_THICKNESS_RATIO


def test_body_overlap_measures_smoke_on_the_bodywork():
    box = (100.0, 100.0, 200.0, 100.0)
    a = np.zeros((300, 400), np.float32)
    a[120:150, 150:250] = 1.0                       # on the side panels
    assert C.body_overlap(a, (0, 0), box) > 0.9
    b = np.zeros((300, 400), np.float32)
    b[185:240, 60:180] = 1.0                        # low, behind the rear
    assert C.body_overlap(b, (0, 0), box) < C.MAX_BODY_OVERLAP


def test_by_eye_review_is_honoured(corpus, tmp_path):
    exclusion = C.ExclusionList.load(corpus / "EXCLUDE.json", corpus)
    cache = tmp_path / "cache"
    _build(corpus, cache, exclusion)
    keys = [json.loads(l)["key"] for l in (cache / "elements.jsonl").read_text().splitlines()]
    assert len(keys) >= 2
    (cache / C.REVIEW_FILE).write_text(json.dumps({"reviewed": keys[:-1], "rejected": {keys[0]: "watermark"}}))
    man = _build(corpus, cache, exclusion)
    kept = [json.loads(l)["key"] for l in (cache / "elements.jsonl").read_text().splitlines()]
    assert keys[0] not in kept and keys[-1] not in kept and set(kept) == set(keys[1:-1])
    counts = man["counts"]["elements"]
    assert sum(v for k, v in counts.items() if k.endswith("by_eye_reject")) == 1
    assert sum(v for k, v in counts.items() if k.endswith("unreviewed")) == 1


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #

def test_same_seed_and_index_give_identical_tiles(cache, corpus, monkeypatch):
    _lenient_core(monkeypatch)
    g1, g2 = _gen(cache, corpus), _gen(cache, corpus)
    for i in range(12):
        a_img, a_mask, a_meta = g1.sample(i)
        b_img, b_mask, b_meta = g2.sample(i)
        assert np.array_equal(a_img, b_img) and np.array_equal(a_mask, b_mask)
        assert a_meta == b_meta
        assert a_img.shape == (TILE, TILE, 3) and a_mask.shape == (TILE, TILE)
    assert not np.array_equal(g1.sample(0)[0], g1.sample(1)[0])
    assert not np.array_equal(g1.sample(0, epoch=0)[0], g1.sample(0, epoch=1)[0])


def test_train_and_val_are_disjoint_by_background_and_smoke_source(cache, corpus):
    tr, va = _gen(cache, corpus, "train"), _gen(cache, corpus, "val")
    assert {b["group"] for b in tr.backgrounds}.isdisjoint({b["group"] for b in va.backgrounds})
    assert {b["sha256"] for b in tr.backgrounds}.isdisjoint({b["sha256"] for b in va.backgrounds})
    assert {e["group"] for e in tr.elements}.isdisjoint({e["group"] for e in va.elements})
    assert {e["source_key"] for e in tr.elements}.isdisjoint({e["source_key"] for e in va.elements})
    used = {va.sample(i)[2].get("element") for i in range(20)} - {None}
    if C.PLUME_DENSITY == "library":  # round 5: the plume is a real-plume library element, split by its source
        assert {r["group"] for r in tr._plumes.records}.isdisjoint({r["group"] for r in va._plumes.records})
        assert used <= {r["key"] for r in va._plumes.records}
    else:
        assert used <= {e["key"] for e in va.elements}


def test_negatives_have_all_zero_masks_and_no_retired_kinds(cache, corpus):
    gen = _gen(cache, corpus, negative_fraction=1.0)
    kinds = set()
    for i in range(90):
        _img, mask, meta = gen.sample(i)
        assert meta["label"] == "negative"
        assert not mask.any()
        kinds.add(meta["negative_kind"])
    # round 4e (E3, G6): road dust and the pasted ground shapes read as smoke or haze -- no longer drawn
    # round 4f (G6): the mined DB-Net regions too
    # round 4g P3e (G6): the soft under-vehicle ellipse ("shadow") too -- a blurred dark blob at the bumper line
    # round 4g P3l (G6): the synthetic cast shadow too (CAST_SHADOWS off: a soft dark gradient by the wheels)
    assert set(C.RETIRED_NEGATIVE_KINDS) == {"dust", "paste_control", "mined_dbnet", "shadow", "cast_shadow"}
    assert kinds.isdisjoint(C.RETIRED_NEGATIVE_KINDS)
    assert {"mined_real", "plain"} <= kinds
    assert set(C.CLOSE_RANGE_KINDS) <= kinds                      # ground_texture, exhaust_hardware, partial_vehicle
    # motion blur is no longer a kind: every tile, positive or negative, goes through the same camera stage
    assert set(C.NEGATIVE_KINDS) == (set(S.NEGATIVE_KINDS) - {"motion_blur", "dust", "shadow", "cast_shadow"}) | set(
        C.CLOSE_RANGE_KINDS) | {"mined_dbnet"}
    assert abs(sum(C.NEGATIVE_KINDS.values()) - 1.0) < 1e-6
    # round 4d (D6): mined DB-Net proposals take a configurable share; the synthetic kinds keep their ratios
    for m in (0.0, 0.2, 0.5):
        k = C.negative_kind_weights(m)
        assert abs(sum(k.values()) - 1.0) < 1e-6 and abs(k["mined_dbnet"] - m) < 1e-9
        assert set(k).isdisjoint(set(C.RETIRED_NEGATIVE_KINDS) - {"mined_dbnet"})  # r4f: retired, share 0 by default
        assert abs(k["mined_real"] / k["plain"] - C.SYNTHETIC_NEGATIVE_KINDS["mined_real"]
                   / C.SYNTHETIC_NEGATIVE_KINDS["plain"]) < 1e-9
    assert "mined_dbnet" not in kinds                             # the fixture cache has no mined regions


def test_close_range_negatives_are_cut_where_their_kind_says(cache, corpus):
    rng = np.random.default_rng(4)
    box = (100.0, 60.0, 120.0, 80.0)
    for _ in range(200):
        cx, cy = C.CompositeGenerator._negative_center(rng, "exhaust_hardware", box, (240, 320))
        assert 100 + 0.08 * 120 - 1e-6 <= cx <= 100 + 0.92 * 120 + 1e-6 and 60 + 0.72 * 80 - 1e-6 <= cy <= 140
        cx, cy = C.CompositeGenerator._negative_center(rng, "ground_texture", box, (240, 320))
        assert cy >= 60 + 0.95 * 80 - 1e-6                        # on the floor at or below the rear
        cx, cy = C.CompositeGenerator._negative_center(rng, "partial_vehicle", box, (240, 320))
        assert 100 <= cx <= 220 and 60 + 0.15 * 80 - 1e-6 <= cy <= 60 + 0.95 * 80 + 1e-6
    gen = _gen(cache, corpus, negative_fraction=1.0)
    cams = []
    for i in range(60):
        meta = gen.sample(i)[2]
        cams.append(meta["camera"])
    assert any(c["defocus"] for c in cams) and any(c["motion"] for c in cams)   # defocused / motion-blurred variants


def _assert_source_zone(meta):
    """Round 4c (F1): where a plume starts follows its source's view; L / R plumes trail behind."""
    bx, by, bw, bh = meta["box"]
    ox, oy = meta["origin"]
    assert meta["source_view"] in C.SOURCE_VIEWS
    if meta.get("real_plume") and not meta["stack"]:
        # Round 5 (generator 5.0.0): a real plume's anchor is the tailpipe point just below the bumper line
        rp = meta["real_plume"]
        u, v = (ox - bx) / bw, (oy - by) / bh
        lo = PL.bumper_line(meta["vehicle_type"]) + PL.BUMPER_RAMP
        assert lo - 1e-3 <= v <= min(lo + PL.TAILPIPE_BAND, 0.995) + 1e-3
        if meta["source_view"] == "r":
            xs = PL.TAILPIPE_X_MOTORCYCLE if meta["vehicle_type"] == "motorcycle" else PL.TAILPIPE_X
            assert abs(u - xs[1 if rp["side"] > 0 else 0]) <= PL.TAILPIPE_X_JITTER + 1e-3
        else:
            u = u if meta["source_view"] == "L" else 1.0 - u
            assert PL.REAR_END_X[0] - 1e-3 <= u <= PL.REAR_END_X[1] + 1e-3
            assert rp["side"] == (-1 if meta["source_view"] == "L" else 1)   # trailing behind the vehicle
        return
    if meta["stack"]:
        assert meta["vehicle_type"] in C.STACK_TYPES
    elif meta["source_view"] == "r":                                 # seen from the rear: under the bumper
        assert C.in_tailpipe_zone(meta["origin"], meta["box"], tol=1e-3)
    else:                                                            # rear end at the box's left / right
        lo, hi, vb = C.REAR_END_ZONE
        u, v = (ox - bx) / bw, 1.0 - (oy - by) / bh
        u = u if meta["source_view"] == "L" else 1.0 - u
        assert lo - 1e-3 <= u <= hi + 1e-3 and -1e-3 <= v <= vb + 1e-3
        drift = math.radians(meta["drift_deg"])
        assert (math.cos(drift) < 0) == (meta["source_view"] == "L")     # trailing away behind the vehicle


def test_positives_start_in_the_tailpipe_zone_and_carry_a_visible_label(cache, corpus, monkeypatch):
    _lenient_core(monkeypatch)
    gen = _gen(cache, corpus, negative_fraction=0.0)
    modes = set()
    for i in range(30):
        _img, mask, meta = gen.sample(i)
        assert meta["label"] == "positive" and not meta["weak"]            # a drawn positive stays one
        modes.add(meta["tile_mode"])
        _assert_source_zone(meta)
        # R1 (round 4f) / ruling 3 (round 4g): the label is the masked-difference core the tile was accepted on
        assert meta["visible_area"] > 0.0 and set(meta["visibility"]) >= {"ctx_share", "core_share", "n_p50"}
        assert meta["features"]["core_share"] >= C.LOOSE_RULE["min"]["core_share"]
        assert meta["features"]["ctx_share"] >= C.STRUCT_CTX_MIN
        assert meta["candidates"] >= 1 and isinstance(meta["rejects"], dict)
        assert set(np.unique(mask).tolist()) <= {0, C.MASK_IGNORE, C.MASK_SMOKE}
        assert abs((mask == C.MASK_SMOKE).mean() - meta["visible_area"]) < 1e-3
        assert meta["colour_kind"] in C.SMOKE_KINDS
        x0, y0, x1, y1 = meta["crop"]
        fh, fw = meta["frame_shape"]
        assert fh == C.FRAME_MIN_H                                # 320x240 backgrounds upsampled, never down
        assert fw == 640 or (meta["zoom"] > 1.0 and abs(fw / fh - 4.0 / 3.0) < 0.01)  # (W6: a zoom window's rounding)
        assert 0 <= x0 < x1 <= fw and 0 <= y0 < y1 <= fh
    assert modes == {"roi", "cver"}


def test_dataset_tensors_and_kinds(cache, corpus):
    ds = C.CompositeDataset(cache, "train", length=6, seed=5, size=TILE, data_root=corpus)
    from mlcore.training.train_unet import IGNORE_INDEX

    x, y = ds[0]
    assert x.shape == (3, TILE, TILE) and y.shape == (1, TILE, TILE)
    assert ds.ignore_value == C.MASK_IGNORE
    for i in range(len(ds)):
        _x, y = ds[i]
        assert set(torch.unique(y).tolist()) <= {0.0, 1.0, IGNORE_INDEX}
    kinds = ds.kinds()
    for i, k in enumerate(kinds):
        meta = ds.sample(i)[2]
        assert k == (meta["negative_kind"] or "positive")
    ds.set_epoch(3)
    assert ds.epoch == 0          # fixed unless resample_each_epoch
    tr = C.CompositeDataset(cache, "train", length=6, seed=5, size=TILE, data_root=corpus, resample_each_epoch=True)
    tr.set_epoch(3)
    assert tr.epoch == 3


# --------------------------------------------------------------------------- #
# Trainers
# --------------------------------------------------------------------------- #

def test_trainer_defaults_are_unchanged():
    from mlcore.training import finetune_unet as FT
    from mlcore.training import train_unet as T

    args = T._build_arg_parser().parse_args([])
    assert args.dataset == "synth" and args.out is None
    ft = FT._build_arg_parser().parse_args(["train", "--tag", "x"])
    assert ft.synth_source == "smoke_synth"
    assert FT.FinetuneConfig(tag="x").synth_source == "smoke_synth"
    with pytest.raises(ValueError):
        FT.FinetuneConfig(tag="x", synth_source="composite")      # needs a cache


def test_composite_training_never_writes_the_shipped_weights(cache, corpus, tmp_path, monkeypatch):
    from mlcore.training import train_unet as T

    monkeypatch.setattr(T, "get_device", lambda *a, **k: torch.device("cpu"))
    # Round 4g P3k-2 (ruling 51): train() renders in-process (num_workers=0), so the fixture's caps apply; under
    # generator 4.4.2's default caps the fixture's val split (one close car) holds no positive in the anchor search
    _fixture_inside_caps(monkeypatch)
    shipped_before = DEFAULT_SEGMENTER_WEIGHTS.stat().st_mtime_ns if DEFAULT_SEGMENTER_WEIGHTS.exists() else None
    curve_before = Path(TRAINING_CURVE_PATH).stat().st_mtime_ns if Path(TRAINING_CURVE_PATH).exists() else None
    opts = {"cache": str(cache), "train": 8, "val": 4, "size": TILE, "data_root": corpus}
    with pytest.raises(ValueError, match="shipped"):
        T.train(out_path=DEFAULT_SEGMENTER_WEIGHTS, epochs=1, data_source="composite", composite=opts)
    out = tmp_path / "smoke_unet.candidate_composite_test.pt"
    summary = T.train(out_path=out, epochs=1, batch_size=4, data_source="composite", composite=opts, patience=1)
    assert out.is_file() and summary["epochs_run"] == 1
    blob = torch.load(str(out), map_location="cpu", weights_only=True)
    assert blob["dataset_manifest"]["train"]["name"] == C.GENERATOR_NAME
    assert out.with_suffix(".curve.png").is_file()
    if shipped_before is not None:
        assert DEFAULT_SEGMENTER_WEIGHTS.stat().st_mtime_ns == shipped_before
    if curve_before is not None:
        assert Path(TRAINING_CURVE_PATH).stat().st_mtime_ns == curve_before


def _synth_root(root, n=5):
    """A tiny on-disk v2 smoke_synth set (train/val images + masks) at the composite tile size."""
    rng = np.random.default_rng(3)
    for split in ("train", "val"):
        (root / split / "images").mkdir(parents=True)
        (root / split / "masks").mkdir(parents=True)
        for k in range(n):
            img = rng.integers(0, 255, (TILE, TILE, 3), dtype=np.uint8)
            mask = np.zeros((TILE, TILE), np.uint8)
            mask[10:30, 10 + k:30 + k] = 255
            cv2.imwrite(str(root / split / "images" / f"s{k:03d}.png"), img)
            cv2.imwrite(str(root / split / "masks" / f"s{k:03d}.png"), mask)
    (root / "manifest.json").write_text(json.dumps({"generator_version": "2.0.0", "background_source": "coco128"}))
    return root


def test_trainer_new_options_default_off():
    from mlcore.training import train_unet as T

    args = T._build_arg_parser().parse_args([])
    assert args.init is None and args.select == "dice" and args.synth_mix == 0.0
    with pytest.raises(ValueError, match="composite"):
        T.train(epochs=1, init_weights=Path("x.pt"))
    with pytest.raises(ValueError, match="composite"):
        T.train(epochs=1, synth_mix=0.3)


def test_mixed_stream_share_permutation_and_worker_independent_augmentation(cache, corpus, tmp_path):
    from mlcore.training import train_unet as T

    synth = T.SmokeSegDataset(_synth_root(tmp_path / "synth"), "train", augment=True, cache=False, seed=1)
    comp = C.CompositeDataset(cache, "train", length=7, seed=5, size=TILE, data_root=corpus, resample_each_epoch=True)
    mix = T.MixedStream(comp, synth, n_secondary=3, seed=11)
    assert len(mix) == 10 and [mix.source_of(i) for i in range(10)].count("synth") == 3
    mix.set_epoch(1)
    assert comp.epoch == 1
    a = mix.secondary_order().copy()
    assert len(set(a.tolist())) == 3                      # no repeats within a pass over the set
    x1 = mix[8][0].clone()
    _ = mix[9], mix[7]                                    # other items in between (another worker's order)
    assert torch.equal(mix[8][0], x1)                     # augmentation keyed on (seed, epoch, slot)
    mix.set_epoch(2)
    assert not np.array_equal(mix.secondary_order(), a) or not torch.equal(mix[8][0], x1)
    big = T.MixedStream(comp, synth, n_secondary=12, seed=11)
    big.set_epoch(1)
    counts = np.bincount(big.secondary_order(), minlength=5)
    assert counts.max() - counts.min() <= 1               # 12 draws over 5 pairs: even use


def test_frozen_validation_tiles_are_exact_and_hashed(cache, corpus, monkeypatch):
    from mlcore.training import train_unet as T

    # Round 4g P3l: as the training tests (ruling 51) -- under generator 4.4.3's depth-spread plumes the fixture's val
    # split (one close car) holds no positive in the anchor search under the default inside-box caps
    _fixture_inside_caps(monkeypatch)
    ds = C.CompositeDataset(cache, "val", length=4, seed=9, size=TILE, data_root=corpus)
    frozen = T.freeze_tiles(ds, TILE, num_workers=0, batch_size=3)
    assert len(frozen) == 4
    for i in range(4):
        image, mask = ds._read(i)
        fi, fm = frozen._read(i)
        assert np.array_equal(fi, image) and np.array_equal(fm, mask)      # smoke and ignore band, exactly
        assert torch.equal(frozen[i][0], ds[i][0]) and torch.equal(frozen[i][1], ds[i][1])
    again = T.freeze_tiles(C.CompositeDataset(cache, "val", length=4, seed=9, size=TILE, data_root=corpus), TILE)
    assert again.digest() == frozen.digest()
    # A tile set with an ignore band gets its own digest; one without keeps the round-3 digest.
    if frozen.ignore_packed.any():
        plain = T.FrozenTiles(frozen.images, frozen.masks_packed, TILE)
        assert plain.digest() != frozen.digest()


def test_composite_mix_run_with_init_and_val_loss_selection(cache, corpus, tmp_path, monkeypatch):
    from mlcore.training import train_unet as T

    monkeypatch.setattr(T, "get_device", lambda *a, **k: torch.device("cpu"))
    _fixture_inside_caps(monkeypatch)  # P3k-2 (ruling 51): as in the test above, the fixture's caps apply in-process
    synth_root = _synth_root(tmp_path / "synth")
    opts = {"cache": str(cache), "train": 8, "val": 4, "size": TILE, "data_root": corpus}
    first = tmp_path / "smoke_unet.candidate_mix.pt"
    s1 = T.train(dataset_root=synth_root, out_path=first, epochs=2, batch_size=4, data_source="composite",
                 composite=opts, synth_mix=0.25, select="val_loss", patience=99, warmup_epochs=1)
    blob = torch.load(str(first), map_location="cpu", weights_only=True)
    man = blob["dataset_manifest"]
    assert man["mix"]["composite_tiles"] == 6 and man["mix"]["synth_tiles"] == 2 and man["select"] == "val_loss"
    assert man["init"]["path"] is None and len(man["val"]["frozen_sha256"]) == 64
    losses = [h["val_loss"] for h in s1["history"]]
    assert s1["epochs_run"] == 2 and blob["epoch"] == 1 + int(np.argmin(losses))
    assert json.loads(first.with_suffix(".summary.json").read_text())["val_sha256"] == man["val"]["frozen_sha256"]

    # Init from that checkpoint (read only): provenance recorded, starting weights loaded, init never overwritten.
    first_bytes = first.read_bytes()
    second = tmp_path / "smoke_unet.candidate_init.pt"
    s2 = T.train(out_path=second, epochs=1, batch_size=4, lr=1e-12, data_source="composite", composite=opts,
                 init_weights=first, select="val_loss", patience=99)
    init = torch.load(str(second), map_location="cpu", weights_only=True)
    assert init["dataset_manifest"]["init"]["path"] == str(first)
    assert init["dataset_manifest"]["val"]["frozen_sha256"] == man["val"]["frozen_sha256"]   # same val tiles
    for k, v in blob["state_dict"].items():
        if v.dtype.is_floating_point and "running" not in k and "num_batches" not in k:
            assert torch.allclose(v, init["state_dict"][k], atol=1e-6), k
    assert first.read_bytes() == first_bytes and s2["epochs_run"] == 1
    with pytest.raises(ValueError, match="init checkpoint"):
        T.train(out_path=first, epochs=1, data_source="composite", composite=opts, init_weights=first)
    with pytest.raises(ValueError, match="shipped"):
        T.train(out_path=tmp_path / "smoke_unet.pt", epochs=1, data_source="composite", composite=opts)


# --------------------------------------------------------------------------- #
# Round 4: labels with an ignore band, shared scene draws, close range, interior crops
# --------------------------------------------------------------------------- #

def _disc(h, w, cx, cy, r):
    yy, xx = np.mgrid[0:h, 0:w]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= r * r


def test_label_tile_smoke_ignore_band_and_delta_e_five():
    h = w = 64
    before = np.full((h, w, 3), 128, np.uint8)
    alpha = np.zeros((h, w), np.float32)
    ring = _disc(h, w, 16, 20, 12) & ~_disc(h, w, 16, 20, 8)
    alpha[ring] = 0.04                                   # faint fringe: below the 0.10 smoke floor
    alpha[_disc(h, w, 16, 20, 8)] = 0.6                  # dense, dark: smoke
    alpha[_disc(h, w, 48, 20, 8)] = 0.6                  # dense, the colour of the road: not visible
    alpha[_disc(h, w, 32, 48, 8)] = 0.6                  # dense, faintly darker: dE between 5 and 12
    colour = np.zeros((h, w, 3), np.float32) + 128.0
    colour[_disc(h, w, 16, 20, 12)] = 20.0
    faint = None
    for v in range(127, 60, -1):                         # a grey whose composite lands at dE ~7
        test = C.composite_linear(before[:1, :1], np.array([[0.6]], np.float32), np.array([v, v, v], np.float32))
        de = float(np.linalg.norm(cv2.cvtColor(test.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[0, 0]
                                  - cv2.cvtColor(before[:1, :1].astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[0, 0]))
        if 6.5 <= de <= 9.0:
            faint = v
            break
    assert faint is not None
    colour[_disc(h, w, 32, 48, 8)] = float(faint)
    after = C.composite_linear(before, alpha, colour)
    mask, smoke, mean_de = C.label_tile(before, after, alpha, w)
    assert mask.dtype == np.uint8 and set(np.unique(mask).tolist()) <= {0, C.MASK_IGNORE, C.MASK_SMOKE}
    assert (mask[_disc(h, w, 16, 20, 6)] == C.MASK_SMOKE).all()          # dense dark smoke
    assert (mask[_disc(h, w, 32, 48, 6)] == C.MASK_SMOKE).all()          # dE >= 5 is smoke (round 3 needed 12)
    assert (mask[_disc(h, w, 48, 20, 6)] == C.MASK_IGNORE).all()         # alpha >= 0.10 but invisible: no loss
    assert (mask[ring & ~_disc(h, w, 16, 20, 9)] == C.MASK_IGNORE).mean() > 0.9   # faint fringe: no loss
    assert (mask[alpha < C.IGNORE_MIN_ALPHA] == 0).all()                 # no smoke at all: background
    assert np.array_equal(smoke, mask == C.MASK_SMOKE) and mean_de > 5.0
    assert C.MASK_IGNORE <= 127 < C.MASK_SMOKE                           # unaware readers see the r3 label


def test_one_shared_c_ver_upscale_distribution_from_1x_to_12x():
    rng = np.random.default_rng(0)
    ups = np.array([C.draw_cver_geometry(rng)[0] for _ in range(20000)])
    assert ups.min() >= 1.0 and ups.max() <= 12.0
    assert 3.3 <= float(np.median(ups)) <= 4.0 and 9.0 <= float(np.percentile(ups, 90)) <= 11.0
    shape = (360, 640)
    for _ in range(300):
        up, asp = C.draw_cver_geometry(rng)
        crop = C.region_for((rng.uniform(0, 640), rng.uniform(0, 360)), up, asp, shape, 256)
        x0, y0, x1, y1 = crop
        assert 0 <= x0 < x1 <= 640 and 0 <= y0 < y1 <= 360
        got = C.crop_upscale(x1 - x0, y1 - y0, 256)
        assert got <= C.MAX_CVER_UPSCALE + 1e-6
        if up < 10:
            assert 0.5 * up <= got <= 1.6 * up                   # whole DB-Net blocks: close to the draw


def test_positives_and_negatives_draw_the_same_scene(cache, corpus, monkeypatch):
    """Upscale, box share and camera are drawn before the label-specific draws, from one distribution."""
    # The R1 visible-core floors are calibrated on 256 px tiles of real footage (see _lenient_core).  This test
    # is about scene sharing; the rule has its own tests.
    _lenient_core(monkeypatch)
    gen = _gen(cache, corpus)
    calls = []
    real_scene = gen._scene

    def spy(rng):
        out = real_scene(rng)
        calls.append(out)
        return out
    gen._scene = spy
    labels, shared = [], 0
    for i in range(30):
        n0 = len(calls)
        meta = gen.sample(i)[2]
        labels.append(meta["label"])
        if meta.get("anchor"):
            # The last resort of on-the-fly training (every slot and reserve draw failed): the generator's fixed
            # anchor positive, which has no slot scene to share.  Round 4g P3g: generator 4.3.2's envelope places
            # less easily on this fixture's 12 frames (2 of 20 positives here; none at 4.3.1) -- on the real cache
            # it skips fewer slots than 4.3.1 did.
            continue
        shared += 1
        # the slot's own scene, then one fresh scene from the same distribution per reserve draw
        assert len(calls) - n0 == 1 + meta.get("reserve_draws", 0)
        assert meta["camera"] == calls[-1]["camera"] and meta["box_share_target"] == calls[-1]["box_share_target"]
        if meta["tile_mode"] == "cver":
            x0, y0, x1, y1 = meta["crop"]
            assert C.crop_upscale(x1 - x0, y1 - y0, TILE) <= C.MAX_CVER_UPSCALE
    assert shared >= 25 and {"positive", "negative"} <= set(labels)


def test_box_share_up_to_the_whole_frame_and_the_cameras_own_vehicle_is_never_used():
    rng = np.random.default_rng(1)
    shares = np.array([C.draw_box_share(rng) for _ in range(20000)])
    assert shares.max() <= 1.0 and shares.min() > 0.0
    assert 0.10 <= float((shares > 0.5).mean()) <= 0.20                 # close range: up to the whole frame
    assert 0.20 <= float(np.median(shares)) <= 0.35
    huge = {"bbox": {"x": 5, "y": 5, "w": 620, "h": 340}, "vehicle_type": "bus", "confidence": 0.9}
    assert C.eligible_vehicles([huge], (360, 640), roi=False)
    assert not C.eligible_vehicles([{**huge, "ego": True}], (360, 640), roi=False)
    # a box at the same place in most frames of a video is the camera's own vehicle (or an overlay)
    rows = []
    for k in range(6):
        dets = [{"bbox": {"x": 200, "y": 250, "w": 240, "h": 110}, "vehicle_type": "motorcycle", "confidence": 0.8},
                {"bbox": {"x": 40 + 60 * k, "y": 100, "w": 80, "h": 60}, "vehicle_type": "car", "confidence": 0.9}]
        rows.append({"key": f"k{k}", "group": "bg:c1_pakistan:yt:abc", "dataset": "c1_pakistan",
                     "shape": [360, 640], "detections": dets})
    assert C.flag_ego_detections(rows) == 6
    assert all(r["detections"][0].get("ego") and not r["detections"][1].get("ego") for r in rows)
    pov = [{"key": "p", "group": "bg:c2_south_asia:yt:x", "dataset": "c2_south_asia", "shape": [360, 640],
            "detections": [{"bbox": {"x": 180, "y": 220, "w": 280, "h": 140}, "vehicle_type": "motorcycle",
                            "confidence": 0.8}]}]
    assert C.flag_ego_detections(pov) == 1                             # POV handlebars at the bottom centre


def test_interior_and_edge_crops_by_coverage():
    """C2: an interior c_ver crop is mostly plume; an edge crop takes the plume's edge and surroundings.
    Interior crops are drawn from none at <= 5x to all at >= 11.5x (real DB-Net plume regions: none below 4x,
    all at >= 8x)."""
    h, w = 360, 640
    occ = np.zeros((h, w), np.float32)
    occ[_disc(h, w, 320, 200, 120)] = 1.0
    rng = np.random.default_rng(2)
    for interior in (True, False):
        for up in (2.0, 4.0, 8.0):
            side = 256 / up
            wh = (side * 1.2, side / 1.2)
            got = []
            for _ in range(25):
                center = C.coverage_center(occ, wh, interior, rng)
                if center is None:
                    continue
                x0, y0, x1, y1 = C.region_for(center, up, 1.44, (h, w), 256)
                got.append(float(occ[y0:y1, x0:x1].mean()))
            if interior and up >= 4.0:
                assert len(got) >= 20 and float(np.mean(np.array(got) > 0.5)) >= 0.9
            if not interior:
                assert len(got) >= 20 and float(np.mean(np.array(got) <= 0.6)) >= 0.8
                assert min(got) > 0.0                                          # the plume is in the crop
    tiny = np.zeros((h, w), np.float32)
    tiny[100:104, 100:104] = 1.0
    assert C.coverage_center(tiny, (200.0, 200.0), True, rng) is None          # cannot be interior
    assert C.interior_probability(2.0) == 0.0 and C.interior_probability(12.0) == 1.0
    assert 0.0 < C.interior_probability(7.5) < 0.5 < C.interior_probability(10.0)


def test_camera_stage_on_a_region_equals_the_whole_frame():
    rng = np.random.default_rng(5)
    bad = 0
    for t in range(40):
        h, w = 480, int(rng.choice([640, 854]))
        f = cv2.GaussianBlur(rng.integers(0, 256, (h, w, 3), dtype=np.uint8), (0, 0), 1.5)
        cam = C.draw_camera(rng)
        cam.update(jpeg=int(rng.integers(85, 96)) if t % 2 else 0, motion=None,
                   defocus=float(rng.uniform(0.6, 2.2)) if t % 3 == 0 else 0.0)
        noise = rng.standard_normal((h, w, 3), dtype=np.float32) * 2.0
        cw, ch = int(rng.integers(20, 400)), int(rng.integers(20, 300))
        x0, y0 = int(rng.integers(0, w - cw)), int(rng.integers(0, h - ch))
        whole = C.CompositeGenerator._camera(f, cam, noise)[y0:y0 + ch, x0:x0 + cw]
        rx0, ry0, rx1, ry1 = reg = C.camera_region((x0, y0, x0 + cw, y0 + ch), (h, w))
        assert rx0 % C.CAMERA_ALIGN == 0 and ry0 % C.CAMERA_ALIGN == 0
        part = C.CompositeGenerator._camera(f, cam, noise, reg)[y0 - ry0:y0 - ry0 + ch, x0 - rx0:x0 - rx0 + cw]
        bad += int(np.abs(whole.astype(int) - part.astype(int)).max() > 1)
    assert bad == 0


def test_deferred_colour_warp_matches_the_immediate_one():
    rng = np.random.default_rng(4)
    alpha = _blob_alpha(90, 120, rng, peak=0.9)
    colour = rng.integers(0, 256, (90, 120, 3), dtype=np.uint8)
    for size in (60.0, 400.0):
        a1, c1, xy1, _ = C.render_element(alpha, colour, (480, 854), (400, 300), size, (1.0, 0.2),
                                          np.random.default_rng(7), anchor="upstream", stretch=2.0)
        a2, c2, xy2, info = C.render_element(alpha, colour, (480, 854), (400, 300), size, (1.0, 0.2),
                                             np.random.default_rng(7), anchor="upstream", stretch=2.0,
                                             colour_now=False)
        assert c2 is None and xy1 == xy2 and np.array_equal(a1, a2)
        assert np.array_equal(c1, C.render_colour(colour, info["warp"]))


def test_derive_writes_a_new_index_and_never_touches_the_source(cache, corpus, tmp_path):
    before = {p.name: p.read_bytes() for p in cache.iterdir() if p.is_file()}
    out = tmp_path / "r4"
    rows = [json.loads(l) for l in (cache / "backgrounds.jsonl").read_text().splitlines()]
    els = [json.loads(l) for l in (cache / "elements.jsonl").read_text().splitlines()]
    drop = {rows[0]["key"]: "test", els[0]["key"]: "test"}
    man = C.derive_cache(cache, out, drops=drop, data_root=corpus)
    assert {p.name: p.read_bytes() for p in cache.iterdir() if p.is_file()} == before
    assert man["elements_dir"] == str(cache.resolve()) and man["derived_from"]["cache"] == str(cache.resolve())
    assert man["drops"]["dropped"] == {"backgrounds": 1, "elements": 1}
    kept = {json.loads(l)["key"] for l in (out / "backgrounds.jsonl").read_text().splitlines()}
    assert rows[0]["key"] not in kept and len(kept) == len(rows) - 1
    gen = C.CompositeGenerator(out, "train", size=TILE, data_root=corpus)
    assert els[0]["key"] not in {e["key"] for e in gen.elements}
    img, _mask, _meta = gen.sample(0)
    assert img.shape == (TILE, TILE, 3)
    with pytest.raises(ValueError):
        C.derive_cache(cache, cache)


def test_derive_merges_later_element_rejections_and_a_rederive_keeps_them(cache, corpus, tmp_path):
    """Round 4d: by-eye element rejections live in the derived cache's annotations and survive every re-derive."""
    out = tmp_path / "r4"
    out.mkdir()
    els = [json.loads(l) for l in (cache / "elements.jsonl").read_text().splitlines()]
    (out / C.REVIEW_EXTRA_FILE).write_text(json.dumps({"rejected": {els[-1]["key"]: "r4d_shape:tent"}, "method": "eye"}))
    for _ in range(2):
        C.derive_cache(cache, out, data_root=corpus)
        _rev, rej = C.load_element_review(out)
        assert rej.get(els[-1]["key"]) == "r4d_shape:tent"
    src_rev = cache / C.REVIEW_FILE                                     # the source cache is never written
    assert not src_rev.is_file() or els[-1]["key"] not in json.loads(src_rev.read_text()).get("rejected", {})


def test_a_round_3_index_is_refused(cache, corpus, tmp_path):
    old = tmp_path / "r3"
    old.mkdir()
    for name in ("backgrounds.jsonl", "elements.jsonl"):
        (old / name).write_bytes((cache / name).read_bytes())
    man = json.loads((cache / "cache_manifest.json").read_text())
    man["generator_version"] = "3.0.0"
    (old / "cache_manifest.json").write_text(json.dumps(man))
    with pytest.raises(ValueError, match="derive"):
        C.CompositeGenerator(old, "train", size=TILE, data_root=corpus)


# --------------------------------------------------------------------------- #
# Round 4 defect fixes (F1-F5)
# --------------------------------------------------------------------------- #

def _det(w, h, vt="car", **p):
    return {"bbox": {"x": 20, "y": 30, "w": w, "h": h}, "vehicle_type": vt, "confidence": 0.9, **p}


def test_source_view_follows_labels_then_the_probe_and_never_guesses():
    """F1 (round 4c): rear, rear three-quarter and side views emit; front, front three-quarter, junk,
    unsure and unknown views never do; a by-eye label beats the probe."""
    shape = (360, 640)
    assert C.source_view(_det(100, 90, view_label="r"), shape) == "r"
    assert C.source_view(_det(100, 90, view_label="qL"), shape) == "L"
    assert C.source_view(_det(250, 90, view_label="sR"), shape) == "R"
    for lab in ("f", "g", "x", "u"):
        assert C.source_view(_det(100, 90, view_label=lab, p_view=[0.99, 0, 0, 0.01]), shape) is None
    assert C.source_view(_det(100, 90, view_label="r", p_view=[0.0, 0.0, 0.0, 1.0]), shape) == "r"
    assert C.source_view(_det(100, 90), shape) is None                         # unannotated: never a source
    assert C.source_view(_det(100, 90, p_view=[0.985, 0.005, 0.005, 0.005]), shape) == "r"
    assert C.source_view(_det(100, 90, p_view=[0.005, 0.005, 0.985, 0.005]), shape) == "R"
    assert C.source_view(_det(100, 90, p_view=[0.90, 0.05, 0.0, 0.05]), shape) is None   # below VIEW_MIN_P
    assert C.source_view(_det(100, 90, p_view=[0.1, 0.1, 0.1, 0.7]), shape) is None
    top_cut = {**_det(100, 90, view_label="r"), "bbox": {"x": 20, "y": 2, "w": 100, "h": 90}}
    assert C.source_view(top_cut, shape) is None          # own vehicle from inside / storefront / too close


def test_view_origins_and_the_probe_mirror_average():
    """F1 (round 4c): L / R plumes start under the rear end; the probe averages a crop with its mirror
    image (L and R swapped back), so a mirrored vehicle gets the mirrored view."""
    rng = np.random.default_rng(4)
    box = (100.0, 50.0, 200.0, 80.0)
    for view in ("r", "L", "R"):
        for _ in range(50):
            ox, oy = C.view_origin(view, box, rng)
            u, v = (ox - 100.0) / 200.0, 1.0 - (oy - 50.0) / 80.0
            if view == "r":
                assert C.in_tailpipe_zone((ox, oy), box, tol=1e-6)
            else:
                u = u if view == "L" else 1.0 - u
                assert C.REAR_END_ZONE[0] <= u <= C.REAR_END_ZONE[1] and 0.0 <= v <= C.REAR_END_ZONE[2]

    class Fake(C.VehicleViewProbe):
        def __init__(self):
            self.layers = [0]
            dims = 6 * 4 * 4 + 6 + 6 + 12 + 7
            w = np.zeros((dims, 4), np.float32)
            w[-4, 1], w[-3, 2] = 8.0, 8.0            # left-edge contact -> L, right-edge contact -> R
            self.view = (np.zeros(dims, np.float32), np.ones(dims, np.float32), w, np.zeros(4, np.float32))

        def _backbone(self, crops):
            return np.zeros((len(crops), 6 * 4 * 4 + 6 + 6), np.float32)

    img = np.zeros((120, 200, 3), np.uint8)
    left = Fake()(img, [{"x": 0, "y": 20, "w": 60, "h": 50}])[0]
    right = Fake()(img, [{"x": 140, "y": 20, "w": 60, "h": 50}])[0]
    assert abs(sum(left) - 1.0) < 1e-3 and np.allclose(left, [right[0], right[2], right[1], right[3]], atol=1e-4)


def test_boxes_cut_by_the_bottom_edge_are_never_vehicles():
    """F1: POV handlebars / hoods / dashboards reach the frame's bottom edge."""
    fh = 360
    cut = {"bbox": {"x": 100, "y": fh - 150, "w": 200, "h": 150}, "vehicle_type": "car", "confidence": 0.9}
    ok = {"bbox": {"x": 100, "y": fh - 170, "w": 200, "h": 150}, "vehicle_type": "car", "confidence": 0.9}
    assert not C.eligible_vehicles([cut], (fh, 640), roi=False)
    assert C.eligible_vehicles([ok], (fh, 640), roi=False)


def test_placement_rules_keep_plumes_off_bodies_people_and_the_cameras_vehicle():
    """F1: body, roof, rise, reach, extent, other vehicles, people (with their feet and bike), the ego line
    and the frame's edges."""
    box = (100.0, 100.0, 100.0, 80.0)
    beside = np.full((30, 60), 0.5, np.float32)                     # right of the box, at ground level
    assert C.placement_problem(beside, (200, 150), box, stack=False) is None
    assert C.placement_problem(beside, (110, 135), box, stack=False) == "body"
    assert C.placement_problem(beside, (200, 110), box, stack=False) == "rise"      # climbs up the body
    assert C.placement_problem(np.full((100, 60), 0.5, np.float32), (200, 150), box, stack=False) == "reach"
    high = np.full((20, 40), 0.5, np.float32)
    assert C.placement_problem(high, (200, 60), box, stack=False) == "roof"
    assert C.placement_problem(high, (200, 60), box, stack=True) is None     # a stack plume rises
    assert C.placement_problem(np.full((30, 300), 0.5, np.float32), (200, 150), box, stack=False) == "extent"
    assert C.placement_problem(beside, (200, 150), box, stack=False, others=[(210, 120, 80, 60)]) == "other_body"
    assert C.placement_problem(beside, (200, 150), box, stack=False, others=[(99, 99, 102, 82)]) is None  # itself
    assert C.placement_problem(beside, (200, 150), box, stack=False, people=[(220, 100, 30, 80)]) == "people"
    assert C.placement_problem(beside, (200, 150), box, stack=False, people=[(220, 60, 30, 93)]) == "people"  # feet
    assert C.placement_problem(beside, (200, 150), box, stack=False, people=[(220, 20, 30, 80)]) is None   # above
    assert C.placement_problem(beside, (200, 150), box, stack=False, frame_hw=(400, 640)) is None
    assert C.placement_problem(beside, (200, 150), box, stack=False, frame_hw=(176, 640)) == "frame_edge"  # a band
    assert C.placement_problem(beside, (0, 150), box, stack=False, frame_hw=(400, 640)) == "frame_edge"   # a strip
    assert C.placement_problem(beside, (200, 150), box, stack=False, ego_y=170.0) == "ego"
    assert C.placement_problem(beside, (200, 150), box, stack=False, ego_y=185.0) is None


def test_a_plume_is_one_body_from_its_source():
    """F1: an element's far blob (round 4: smoke on a dashboard) is dropped; a speck by the origin never wins."""
    a = np.zeros((100, 200), np.float32)
    a[10:40, 10:60] = 0.6                                   # the plume at the source
    a[70:95, 150:195] = 0.8                                 # a far blob of the same element
    a[5:7, 5:7] = 0.3                                       # a speck right at the origin
    out = C.keep_source_body(a, (4.0, 4.0))
    assert out[20, 30] == pytest.approx(0.6) and not out[70:95, 150:195].any() and not out[5:7, 5:7].any()
    one = np.zeros((50, 50), np.float32)
    one[10:30, 10:30] = 0.5
    assert C.keep_source_body(one, (0.0, 0.0)) is one


def _regenerate_pools(gen, view, heavy=False, **bg_fields):
    for bg in gen.backgrounds:
        bg.update(bg_fields)
        for d in bg["detections"]:
            d["view"] = view(d) if callable(view) else view
            d["heavy"] = heavy(d) if callable(heavy) else heavy
    gen._build_pools(C.BACKGROUND_WEIGHTS)


def test_positive_sources_follow_the_view(cache, corpus, monkeypatch):
    """F1 (round 4c): rear plumes under the bumper, L / R plumes under the rear end trailing behind;
    vehicles with no source view never emit (and negatives share the source pool, C6)."""
    assert not C.STACK_PLUMES
    _lenient_core(monkeypatch)   # round 4g: one candidate per call; the synthetic roads have no hood
    # ... and the fixture's trucks stand 16 px from the frame's left edge, so an "L" plume (trailing left) runs off
    # it: round 4g's frame-edge limit (0.20) rejects nearly all of them, as it should; this test is about views.
    monkeypatch.setattr(C, "FRAME_EDGE_MAX_SHARE", 0.40)
    # both views emit.  Round 4g P3k (ruling 42): the precondition built directly -- one pool per view, so which view
    # a mixed pool's draws reach first (it moves with any change to the random stream: P3j's close-range draw left
    # the fixture's "L" trucks unreached in 40 samples) cannot decide the outcome
    seen = set()
    for view in ("L", "R"):
        gen = _gen(cache, corpus, negative_fraction=0.0)
        _regenerate_pools(gen, view)
        for i in range(8):
            meta = gen.sample(i)[2]
            _assert_source_zone(meta)
            assert not meta["stack"] and meta["peak_alpha"] <= C.ALPHA_CAP + 1e-6    # F2: never opaque
            assert meta["source_view"] == view
            seen.add(meta["source_view"])
    assert seen == {"L", "R"}
    gen = _gen(cache, corpus, negative_fraction=0.0)
    _regenerate_pools(gen, lambda d: "r" if d["vehicle_type"] == "truck" else None)
    metas = [gen.sample(i)[2] for i in range(10)]
    assert all(m["vehicle_type"] == "truck" and m["source_view"] == "r" for m in metas)
    gen = _gen(cache, corpus, negative_fraction=1.0)
    _regenerate_pools(gen, lambda d: "r" if d["vehicle_type"] == "truck" else None)
    assert {gen.sample(i)[2]["vehicle_type"] for i in range(16)} == {"truck"}   # negatives share the pool (C6)
    with pytest.raises(ValueError, match="no train source vehicle"):
        _regenerate_pools(gen, None)                                     # no source view anywhere: refused
    gen = _gen(cache, corpus, negative_fraction=0.0)
    _regenerate_pools(gen, "r", ego_line=0.30)                          # every vehicle reaches below the ego line
    with pytest.raises(RuntimeError, match="no visible positive"):     # never a source: no positive at all
        gen.sample(0)
    assert gen.rejections["ego_source"] > 0


def test_turbulence_gives_plumes_internal_structure_and_flat_tiles_are_caught():
    """F2 / F3: density turbulence keeps the mean but breaks a flat interior; the flat-tile statistics."""
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[0:200, 0:200].astype(np.float32)
    flat = np.clip(1.4 - np.hypot(xx - 100, yy - 100) / 60.0, 0, 1).astype(np.float32)
    turb = C.apply_turbulence(flat, rng)
    core = flat >= 0.99
    assert turb.shape == flat.shape and turb.min() >= 0.0
    assert float(turb[core].std()) > 0.05 and abs(float(turb.mean()) / float(flat.mean()) - 1.0) < 0.2
    grey = np.full((256, 256, 3), 128, np.uint8)
    st = C.tile_structure(grey)
    assert st["L_std"] < C.FLAT_MIN_L_STD and st["mid"] < C.FLAT_MIN_MID
    road = cv2.resize(S.procedural_background(rng, 256), (256, 256))
    st = C.tile_structure(road)
    assert st["L_std"] >= C.FLAT_MIN_L_STD and st["mid"] >= C.FLAT_MIN_MID
    assert max(v for _p, v in C.ALPHA_P95_QUANTILES) <= C.ALPHA_CAP < 1.0


def test_depth_model_meets_its_density_target_and_never_goes_opaque():
    """W3 (round 4c): alpha = 1 - exp(-k depth), k solved so the plume's alpha p95 is the drawn target (real:
    semi-transparent plumes, median p95 0.64); capped below 1, monotone in depth, fine octaves present."""
    rng = np.random.default_rng(5)
    yy, xx = np.mgrid[0:200, 0:200].astype(np.float32)
    blob = np.clip(1.4 - np.hypot(xx - 100, yy - 100) / 60.0, 0, 1).astype(np.float32)
    dens = C.apply_turbulence(blob, rng)
    assert dens.max() > 1.0                                              # density, not an opacity: no clip at 1
    for q in (0.40, 0.64, 0.90):
        k = C.depth_scale(dens, q)
        a = C.depth_alpha(dens, k)
        plume = a >= C.LABEL_MIN_ALPHA
        assert abs(float(np.percentile(a[plume], 95)) - q) < 0.02
        assert float(a.max()) <= C.ALPHA_CAP + 1e-6 and float((a >= 0.9).mean()) < 0.05 + (q > 0.85)
        order = np.argsort(dens.ravel())
        assert (np.diff(a.ravel()[order]) >= -1e-6).all()                # monotone in depth
    fine = dens - cv2.GaussianBlur(dens, (0, 0), 1.5)
    smooth = blob - cv2.GaussianBlur(blob, (0, 0), 1.5)
    core = blob >= 0.99
    assert float(fine[core].std()) > 4.0 * float(smooth[core].std()) + 0.01  # structure at 1-2 px scales
    quants = [v for _p, v in C.ALPHA_P95_QUANTILES]
    assert quants == sorted(quants) and 0.55 <= C._quantile_at(0.5, C.ALPHA_P95_QUANTILES) <= 0.72


def test_scatter_composite_blurs_and_fades_the_background_with_depth():
    """W3 (round 4c): light scattered in the smoke blurs and fades what is behind it in proportion to the
    alpha; with no scattering it is the plain linear-light composite."""
    rng = np.random.default_rng(8)
    bg = np.clip(rng.normal(120, 30, (120, 160, 3)), 0, 255).astype(np.uint8)
    col = np.full((80, 100, 3), 150.0, np.float32)

    def hf(img):
        L = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[..., 0]
        return float(np.sqrt(np.mean((L - cv2.GaussianBlur(L, (0, 0), 1.5))[10:-10, 10:-10] ** 2)))

    win = bg[20:100, 30:130]
    base = hf(win)
    prev = base
    for a_v in (0.2, 0.5, 0.8):
        a = np.full((80, 100), a_v, np.float32)
        plain = C.scatter_composite(bg, a, col, (30, 20), 0.0)
        assert np.abs(plain.astype(np.int16) - C.composite_linear(win, a, col).astype(np.int16)).max() <= 1
        out = C.scatter_composite(bg, a, col, (30, 20), 2.0)
        assert out.shape == win.shape and out.dtype == np.uint8
        t = hf(out)
        assert t < hf(plain) and t < prev                                # blurred, and more so where denser
        prev = t
    assert prev < 0.25 * base
    zero = C.scatter_composite(bg, np.zeros((80, 100), np.float32), col, (30, 20), 2.0)
    assert np.array_equal(zero, win)                                     # no smoke: the background untouched


def test_ground_mask_and_plume_room_follow_the_road():
    """W2 / W9 (round 4c): the ground mask is the road connected to the vehicle's footing -- not the sky,
    a vegetation bank or a building -- and a plume's area is drawn within the room it has there."""
    h, w = 240, 320
    frame = np.zeros((h, w, 3), np.uint8)
    frame[:100] = (235, 200, 150)                                        # sky (BGR)
    frame[100:, :] = (95, 95, 95)                                        # grey road
    frame[100:, 250:] = (40, 140, 50)                                    # green bank on the right
    rng = np.random.default_rng(1)
    frame = np.clip(frame.astype(np.float32) + rng.normal(0, 2, frame.shape), 0, 255).astype(np.uint8)
    box = (100.0, 90.0, 80.0, 70.0)
    g = C.ground_mask(frame, box)
    assert g.shape == (h, w) and g.dtype == bool
    assert g[170:230, 40:220].mean() > 0.9                                # the road around and below the vehicle
    assert g[:80].mean() < 0.05 and g[120:, 265:].mean() < 0.1            # not the sky, not the bank
    room = C.plume_room(g, box)
    assert room > C.PLUME_AREA_RANGE[0]
    none = C.plume_room(np.zeros_like(g), box)
    assert none == 0.0
    left = C.plume_room(g, box, behind=-1.0)
    assert 0.0 < left < room                                             # one side only for a trailing plume


def test_zoom_windows_keep_the_ground_below_the_vehicle():
    """W6 / W9 (round 4c): a zoom window keeps ZOOM_ROOM of the vehicle's surroundings when its frame has
    them, so a zoomed source still has road for its plume."""
    shape = (480, 854)
    box = (300.0, 200.0, 200.0, 150.0)
    z = C.zoom_cap(box, shape)
    below, left, right = C.zoom_room(box, shape)
    assert below == pytest.approx(C.ZOOM_ROOM[0] * 150.0) and left == right == pytest.approx(C.ZOOM_ROOM[1] * 200.0)
    assert 1.0 <= z <= C.ZOOM_MAX and 480.0 / z >= 150.0 + below - 1e-6
    tight = (0.0, 100.0, 854.0, 380.0)                                    # fills the frame: no zoom at all
    assert C.zoom_cap(tight, shape) == 1.0
    on_edge = (300.0, 200.0, 200.0, 280.0)                               # nothing below it to keep
    assert C.zoom_room(on_edge, shape)[0] == 0.0


def test_paste_controls_lie_on_the_ground_beside_the_vehicle_never_at_its_tailpipe(cache, corpus):
    """W7 (round 4c): paste-control shapes are flat ground shapes beside the vehicle (off its tailpipe zone
    and its body); a dust negative's tile is never filled with dust like haze."""
    gen = _gen(cache, corpus)
    rng = np.random.default_rng(4)
    frame = np.full((240, 320, 3), 110, np.uint8)
    box = (110.0, 70.0, 100.0, 80.0)
    bx, by, bw, bh = box
    n = 0
    for _ in range(60):
        placed = gen._ground_shape(rng, frame, box)
        if placed is None:
            continue
        n += 1
        a, (x0, y0) = placed
        full = np.zeros(frame.shape[:2], np.float32)
        full[y0:y0 + a.shape[0], x0:x0 + a.shape[1]] = a
        mass = float(full.sum())
        in_box = float(full[int(by):int(by + bh), int(bx):int(bx + bw)].sum())
        assert in_box <= 0.05 * mass                                     # beside the vehicle, not under its bumper
        cy = float((full * np.arange(240)[:, None]).sum() / mass)
        assert cy >= by + 0.85 * bh                                      # on the ground, at wheel level or below
        ys, xs = np.nonzero(full >= 0.5)
        assert xs.max() - xs.min() >= 0.9 * (ys.max() - ys.min())         # flat, not a rising smoke-shaped column
    assert n >= 40
    neg = _gen(cache, corpus, negative_fraction=1.0)
    neg._neg_names, neg._neg_probs = ["dust"], np.array([1.0])
    for i in range(12):
        _img, mask, meta = neg.sample(i, debug=True)
        if meta["tile_mode"] != "cver" or meta.get("dust_off_tile"):
            continue
        x0, y0, x1, y1 = meta["crop"]
        before, after = meta["debug_frame"]["cam_before"], meta["debug_frame"]["cam_final"]
        diff = np.abs(after.astype(np.int16) - before.astype(np.int16)).max(axis=2)[y0:y1, x0:x1]
        assert float((diff >= 6).mean()) <= C.DUST_TILE_MAX + 0.15        # never a tile filled with haze


def test_background_curation_flags_grayscale_sepia_dark_and_overlays():
    """F4: frames excluded from both positive and negative backgrounds."""
    rng = np.random.default_rng(11)
    yy, xx = np.mgrid[0:240, 0:320].astype(np.float32)
    colour = np.stack([90 + 60 * np.sin(xx / 23.0), 120 + 50 * np.cos(yy / 17.0), 150 + 40 * np.sin((xx + yy) / 31.0)],
                      -1)
    colour = np.clip(colour + rng.normal(0, 6, colour.shape), 0, 255).astype(np.uint8)
    assert C.frame_curation_reason(C.frame_curation_stats(colour)) is None
    gray = cv2.cvtColor(cv2.cvtColor(colour, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert C.frame_curation_reason(C.frame_curation_stats(gray)) == "grayscale"
    g = gray[..., 0].astype(np.float32)
    sepia = np.clip(np.stack([0.78 * g, 0.92 * g, 1.08 * g], -1), 0, 255).astype(np.uint8)
    assert C.frame_curation_reason(C.frame_curation_stats(sepia)) == "sepia"
    dark = (colour // 12).astype(np.uint8)
    assert C.frame_curation_reason(C.frame_curation_stats(dark)) == "dark_frame"
    pip = colour.copy()
    pip[30:130, 170:300] = 255                                       # a picture-in-picture panel
    pip[34:126, 174:296] = cv2.resize(gray, (122, 92))
    assert C.frame_curation_reason(C.frame_curation_stats(pip)) == "overlay"


def test_group_static_stats_find_the_cameras_own_vehicle():
    """F4: in an on-board video the static region joined to the bottom edge is the camera's own vehicle."""
    rng = np.random.default_rng(5)
    hood = np.clip(rng.normal(60, 25, (72, 320, 3)), 0, 255).astype(np.uint8)
    frames = []
    for _ in range(8):
        f = np.clip(rng.normal(128, 50, (240, 320, 3)), 0, 255).astype(np.uint8)
        f[168:] = hood                                                # bottom 30%: identical in every frame
        frames.append(f)
    st = C.group_static_stats(frames)
    assert 0.25 <= st["ego_share"] <= 0.35 and abs(st["ego_line"] - 0.70) < 0.03
    assert C.group_static_stats(frames[:5]) is None


def test_derive_merges_curation_people_and_vehicle_annotations(cache, corpus, tmp_path):
    """F1 / F4: annotations written next to the derived index are merged into it."""
    rows = [json.loads(l) for l in (cache / "backgrounds.jsonl").read_text().splitlines()]
    out = tmp_path / "r4ann"
    out.mkdir()
    (out / C.CURATION_FILE).write_text(json.dumps({"frames": {rows[0]["key"]: "grayscale"},
                                                   "ego_line": {rows[1]["group"]: 0.8}, "reasons": {}}))
    (out / C.PEOPLE_FILE).write_text(json.dumps({"key": rows[1]["key"], "read": True, "people": [
        {"bbox": {"x": 1, "y": 2, "w": 30, "h": 60}, "confidence": 0.7}]}) + "\n")
    n_det = len(rows[1]["detections"])
    (out / C.VEHICLE_ANNOTATIONS_FILE).write_text(json.dumps({"key": rows[1]["key"],
                                                              "probs": [[0.9, 0.05, 0.03, 0.02]] * n_det}) + "\n")
    (out / C.VIEW_LABELS_FILE).write_text(json.dumps({"key": rows[1]["key"], "detection": 0, "label": "g"}) + "\n")
    (out / C.CURATION_REVIEW_FILE).write_text(json.dumps({"frames": {rows[2]["key"]: "by_eye:logo"},
                                                          "groups": {rows[3]["group"]: "by_eye:interior"},
                                                          "datasets": {}}))
    man = C.derive_cache(cache, out, data_root=corpus)
    assert man["drops"]["dropped"].get("curation:grayscale") == 1
    assert man["drops"]["dropped"].get("review:by_eye") >= 2
    got = {json.loads(l)["key"]: json.loads(l) for l in (out / "backgrounds.jsonl").read_text().splitlines()}
    assert rows[0]["key"] not in got and rows[2]["key"] not in got
    assert not any(r["group"] == rows[3]["group"] for r in got.values())
    r1 = got[rows[1]["key"]]
    assert r1["people"] == [[1, 2, 30, 60]] and r1["ego_line"] == 0.8
    assert all(d["p_view"] == [0.9, 0.05, 0.03, 0.02] for d in r1["detections"])
    assert r1["detections"][0]["view_label"] == "g" and C.source_view(r1["detections"][0], r1["shape"]) is None


def test_dust_is_low_wide_and_at_road_level(cache, corpus):
    """F5: dust negatives never rise from the exhaust: a low, wide cloud at wheel / road level."""
    gen = _gen(cache, corpus)
    rng = np.random.default_rng(2)
    box = (100.0, 60.0, 120.0, 80.0)
    for _ in range(20):
        frame = np.full((240, 320, 3), 120, np.uint8)
        a = gen._dust(rng, frame, box)
        ys, xs = np.nonzero(a >= 0.05 * float(a.max()))
        cy = float((a * np.arange(240)[:, None]).sum() / a.sum())
        assert cy >= 60 + 0.95 * 80                                    # centred at or below the vehicle's bottom
        assert float(a[: int(60 + (1.0 - C.BODY_LINE) * 80)].sum()) <= 0.02 * float(a.sum())   # not on the body
        assert xs.max() - xs.min() >= 1.5 * (ys.max() - ys.min())      # wide and low, not a rising plume


# --------------------------------------------------------------------------- #
# Every (epoch, index) yields a tile (the round-3 crash: sample 11373, epoch 26)
# --------------------------------------------------------------------------- #

def test_a_failed_last_attempt_never_drops_the_tile(cache, corpus, monkeypatch):
    """Round 4g (ruling 2): a drawn positive is the first of POSITIVE_ATTEMPTS candidates of its scene that
    passes; then (fallback "anchor", the on-the-fly default) the reserve candidates on fresh scenes, then the
    generator's anchor positive -- always a visible positive.  The offline renderer's fallbacks ("reserve",
    "none") return None instead, and the index is skipped; a negative's last attempt always returns a tile."""
    # control flow only: the synthetic scenes' large boxes rarely keep a plume off the body at the round-4c
    # inside-box caps (placement is tested elsewhere), so the real draws here use the round-4 caps
    monkeypatch.setattr(C, "INSIDE_BOX_CAP", (0.08, 0.45))
    _lenient_core(monkeypatch)
    gen = _gen(cache, corpus, negative_fraction=0.0)
    real = gen._positive

    def failing(n_fail):
        calls = {"n": 0}

        def flaky(rng, scene, polarity, debug, last=False, **kw):
            calls["n"] += 1
            if calls["n"] <= n_fail:
                return gen._reject("test")
            return real(rng, scene, polarity, debug, **kw)
        return flaky

    def check(meta, mask):
        assert meta["label"] == "positive" and not meta["weak"] and (mask == C.MASK_SMOKE).any()

    gen._positive = failing(2)                                       # the third candidate of the scene
    _img, mask, meta = gen.sample(0)
    check(meta, mask)
    assert meta["candidates"] >= 3 and meta["rejects"].get("test") == 2
    for idx in range(1, 9):                                          # then on a fresh scene (round 5: the
        gen._positive = failing(C.POSITIVE_ATTEMPTS + 2)             # first slot whose reserve passes -- a real
        _img, mask, meta = gen.sample(idx)                           # plume can leave a slot to the anchor)
        if not meta.get("anchor"):
            break
    check(meta, mask)
    assert meta["reserve_draws"] >= 3 and meta["candidates"] == C.POSITIVE_ATTEMPTS + meta["reserve_draws"]
    gen._positive = failing(C.POSITIVE_ATTEMPTS)                     # the renderer without fallback: skipped
    assert gen.sample(1, fallback="none") is None and gen.last_rejects["test"] == C.POSITIVE_ATTEMPTS
    every = C.POSITIVE_ATTEMPTS + C.RESERVE_DRAWS
    gen._positive = failing(every)                                   # the reserve fails too: skipped ...
    assert gen.sample(2, fallback="reserve") is None
    gen._positive = failing(every)                                   # ... or (on the fly) the anchor
    _img, mask, meta = gen.sample(2)
    check(meta, mask)
    assert meta["anchor"] and gen._anchor is not None
    gen._positive = failing(every)                                   # deterministic: the same anchor tile,
    again = gen.sample(3)[0]                                         # also from a fresh generator
    fresh = _gen(cache, corpus, negative_fraction=0.0)
    fresh_real = fresh._positive
    calls = {"n": 0}

    def fresh_flaky(rng, scene, polarity, debug, last=False, **kw):
        calls["n"] += 1
        return None if calls["n"] <= every else fresh_real(rng, scene, polarity, debug, **kw)
    fresh._positive = fresh_flaky
    assert fresh.sample(2)[2]["anchor"] and fresh._anchor == gen._anchor
    assert np.array_equal(fresh._strict_positive(fresh._anchor_rng(fresh._anchor), False)[0],
                          gen._strict_positive(gen._anchor_rng(gen._anchor), False)[0])
    assert again.shape == _img.shape
    gen._positive = lambda *a, **k: None                              # a cache that never yields a positive
    gen._anchor = None
    with pytest.raises(RuntimeError, match="no visible positive"):    # loud, never a silent drop
        gen.sample(4)
    with pytest.raises(ValueError, match="fallback"):
        gen.sample(4, fallback="best")
    neg = _gen(cache, corpus, negative_fraction=1.0)
    neg._ground_shape = lambda *a, **k: None                          # paste_control can never place its shape
    monkeypatch.setitem(C.PASTE_CONTROL_VARIANTS, "dust_shape", 0.0)
    neg._neg_names, neg._neg_probs = ["paste_control"], np.array([1.0])
    for i in range(3):
        _img, mask, meta = neg.sample(i, fallback="none")
        assert meta["label"] == "negative" and meta["paste_variant"] == "none_placed" and not mask.any()


def test_sweep_every_epoch_and_index_yields_a_tile_of_its_class(cache, corpus, monkeypatch):
    _lenient_core(monkeypatch)
    res = C.sweep_samples(cache, "train", seed=1337, epochs=range(3), indices=range(80), data_root=corpus)
    assert res["samples"] == 240 and res["failures"] == []
    assert res["emitted_positive"] == res["drawn_positive"] > 0


@pytest.mark.skipif(not os.environ.get("COMPOSITE_SWEEP_CACHE"), reason="set COMPOSITE_SWEEP_CACHE to a real cache")
def test_sweep_a_real_cache():
    """Opt-in: e.g. 30 epochs x 2,000 indices of the round-4 cache, plus round 3's crashing pair."""
    cache = os.environ["COMPOSITE_SWEEP_CACHE"]
    epochs = int(os.environ.get("COMPOSITE_SWEEP_EPOCHS", "30"))
    n = int(os.environ.get("COMPOSITE_SWEEP_INDICES", "2000"))
    workers = int(os.environ.get("COMPOSITE_SWEEP_WORKERS", "1"))
    gen = C.CompositeGenerator(cache, "train", seed=1337)
    _img, mask, meta = gen.sample(11373, epoch=26)
    assert meta["label"] == gen.kind_of(11373, 26) or meta["negative_kind"] == gen.kind_of(11373, 26)
    assert (meta["label"] == "positive") == bool((mask == C.MASK_SMOKE).any())
    res = C.sweep_samples(cache, "train", seed=1337, epochs=range(epochs), indices=range(n), workers=workers)
    assert res["samples"] == epochs * n and res["failures"] == [], res["failures"][:20]


# --------------------------------------------------------------------------- #
# Round 4d: visibility, placement, camera parity, mined negatives, feasibility
# --------------------------------------------------------------------------- #

def _textured(rng, size=TILE, level=110.0):
    base = rng.normal(level, 9.0, (size, size, 1)).astype(np.float32)
    base = cv2.GaussianBlur(base, (0, 0), 0.8)[..., None]
    return np.clip(np.repeat(base, 3, axis=2), 0, 255).astype(np.uint8)


def test_tile_visibility_scores_seen_smoke_above_faint_smoke():
    """D1: the tile-scale score is high for a structured plume with a visible edge, low for a faint veil."""
    rng = np.random.default_rng(3)
    size = 256
    before = _textured(rng, size)
    mask = np.zeros((size, size), np.uint8)
    cv2.circle(mask, (128, 150), 60, int(C.MASK_SMOKE), -1)
    soft = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 3.0)
    puff = soft * np.clip(0.55 + 0.35 * cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 5)
                          * 4.0, 0.1, 0.95)
    dark = (before.astype(np.float32) * (1 - puff[..., None]) + 30.0 * puff[..., None]).astype(np.uint8)
    faint = np.clip(before.astype(np.float32) + 1.5 * soft[..., None], 0, 255).astype(np.uint8)
    seen, hidden = C.tile_visibility(before, dark, mask), C.tile_visibility(before, faint, mask)
    assert set(seen) == {"struct", "sharp", "band", "cover", "p"}
    assert 0.0 <= hidden["p"] < C.VISIBILITY_MIN_P < seen["p"] <= 1.0
    assert abs(seen["cover"] - (mask == C.MASK_SMOKE).mean()) < 1e-9
    assert C.tile_visibility(before, dark, np.zeros_like(mask))["p"] == 0.0     # no label, nothing seen


def test_unseen_positives_are_replaced_and_still_emitted(cache, corpus, monkeypatch):
    """Ruling 2 (round 4g; replaces R1's stronger re-draws): a candidate whose tile, as the network sees it, fails
    the acceptance rule is dropped and the NEXT candidate drawn -- never a stronger copy of it; a drawn positive
    is still emitted, labelled with the core of the candidate that passed."""
    _lenient_core(monkeypatch)
    real = C.smoke_features
    calls = {"n": 0}

    def flaky(before, after, alpha):
        f, core = real(before, after, alpha)
        calls["n"] += 1
        if int(f["n_p90"] * 1000) % 2 == 1:          # about every other candidate (the same one every time): no change
            calls["rejected"] = calls.get("rejected", 0) + 1
            return dict(f, core_share=0.0), np.zeros_like(core)
        return f, core
    monkeypatch.setattr(C, "smoke_features", flaky)
    gen = _gen(cache, corpus, negative_fraction=0.0)
    rejected = 0
    for i in range(4):
        _img, mask, meta = gen.sample(i)
        assert meta["label"] == "positive" and (mask == C.MASK_SMOKE).any()
        assert abs((mask == C.MASK_SMOKE).mean() - meta["visible_area"]) < 1e-3
        rejected += meta["rejects"].get("floor:min:core_share", 0)  # round 4g P3e: the loose floor is "floor:"
    assert rejected >= 2 and calls["n"] >= 6      # failed candidates were replaced, not emitted


def test_ground_mask_refuses_a_verge_and_seeds_beside_a_box_on_the_bottom_edge():
    """D2: a vehicle standing on grass gets no ground (no plume over a verge); a box cut by the frame's bottom
    edge is seeded from the road beside its bottom, never from its own bodywork."""
    h, w = 240, 320
    rng = np.random.default_rng(2)
    frame = np.zeros((h, w, 3), np.uint8)
    frame[:100] = (235, 200, 150)
    frame[100:] = (95, 95, 95)
    frame[150:, 60:240] = (40, 140, 50)                                  # a grass verge under the vehicle
    frame = np.clip(frame.astype(np.float32) + rng.normal(0, 2, frame.shape), 0, 255).astype(np.uint8)
    assert not C.ground_mask(frame, (100.0, 90.0, 80.0, 70.0)).any()
    road = np.zeros((h, w, 3), np.uint8)
    road[:80] = (235, 200, 150)
    road[80:] = (95, 95, 95)
    road[150:, 120:200] = (30, 30, 160)                                  # the van's red body down to the edge
    road = np.clip(road.astype(np.float32) + rng.normal(0, 2, road.shape), 0, 255).astype(np.uint8)
    box = (120.0, 150.0, 80.0, 90.0)                                     # bottom at the frame's edge
    g = C.ground_mask(road, box)
    assert g[225:, 60:110].mean() > 0.8 and g[225:, 210:260].mean() > 0.8   # the road beside its bottom
    assert g[170:, 130:190].mean() < 0.1                                 # not the van's body


def test_a_plume_never_runs_under_a_neighbour_and_the_precheck_is_looser():
    """D2: the ground just under another vehicle counts as that vehicle; D7: the pre-turbulence precheck
    (slack) only rejects clear failures."""
    box = (100.0, 100.0, 100.0, 80.0)
    beside = np.full((30, 60), 0.5, np.float32)
    neighbour = (200.0, 60.0, 80.0, 85.0)                                # bottom at 145, the plume starts at 150
    assert C.placement_problem(beside, (200, 150), box, stack=False, others=[neighbour]) == "other_body"
    far = (200.0, 40.0, 80.0, 60.0)                                      # bottom at 100: well above the plume
    assert C.placement_problem(beside, (200, 150), box, stack=False, others=[far]) is None
    long = np.full((30, 330), 0.5, np.float32)                           # 10% over the extent limit
    long = long[:, :int(1.1 * C.PLUME_MAX_EXTENT[0] * box[2])]
    assert C.placement_problem(long, (200, 150), box, stack=False) == "extent"
    assert C.placement_problem(long, (200, 150), box, stack=False, slack=C.PRECHECK_SLACK) is None


def test_positives_and_negatives_go_through_one_camera_stage(cache, corpus, monkeypatch):
    """D4 (C6): every emitted tile, positive or negative of any kind, is the image of the sample's last
    ``_render`` call with the scene's camera -- no class has a camera path of its own."""
    calls = []
    real = C.CompositeGenerator._render

    def spy(self, rng, frames, crop, cam, debug=False):
        out = real(self, rng, frames, crop, cam, debug)
        calls.append((dict(cam), out, len(frames)))
        return out
    monkeypatch.setattr(C.CompositeGenerator, "_render", spy)
    gen = _gen(cache, corpus, negative_fraction=0.5)
    seen = {}
    for i in range(40):
        calls.clear()
        img, _mask, meta = gen.sample(i, debug=i % 2 == 0)
        cam, out, n_frames = calls[-1]
        assert cam == meta["camera"]
        flipped = bool(meta.get("flipped")) if "flipped" in meta else None
        image = out["image"]
        assert np.array_equal(img, image) or np.array_equal(img[:, ::-1], image)
        if flipped is not None:
            assert np.array_equal(img[:, ::-1] if flipped else img, image)
        if meta["label"] == "positive" or i % 2 == 0:
            assert n_frames >= 2                                         # the label's twins, one noise field
        seen.setdefault(meta["label"], set()).update(cam)
    assert seen["positive"] == seen["negative"]                          # one camera parameter set


def _with_annotations(cache, tmp_path, name, rows):
    import shutil
    out = tmp_path / "cache"
    shutil.copytree(cache, out)
    with open(out / name, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    return out


def _source_vehicles(cache, corpus, split="train"):
    gen = _gen(cache, corpus, split)
    return [(bg, d) for bg in gen.backgrounds for d in bg["detections"] if d.get("view") in C.SOURCE_VIEWS]


def test_mined_negatives_are_cut_around_a_proposal_and_rejected_regions_never_used(cache, corpus, tmp_path):
    """D6: a mined_dbnet negative is cut around a real DB-Net region of a curated clean frame, with the scene's
    c_ver geometry (C6); regions rejected by eye are never used; boxes and metadata only (no pixels in the file)."""
    rows, kept, rejected = {}, set(), set()
    for bg, d in _source_vehicles(cache, corpus):
        b = d["bbox"]
        fh, fw = bg["shape"]
        crop = [int(max(0, b["x"] + 0.1 * b["w"])), int(max(0, b["y"] + 0.4 * b["h"])),
                int(min(fw, b["x"] + 0.9 * b["w"])), int(min(fh, b["y"] + 1.05 * b["h"]))]
        bad = [crop[0], crop[1], crop[2] - 2, crop[3] - 2]
        veh = [[0, "source", [b["x"], b["y"], b["w"], b["h"]]]]
        row = rows.setdefault(bg["key"], {"key": bg["key"], "split": "train", "shape": list(bg["shape"]),
                                          "regions": []})
        row["regions"] += [{"crop": crop, "n_blocks": 3, "p_max": 0.9, "p_mean": 0.8, "vehicles": veh},
                           {"crop": bad, "n_blocks": 2, "p_max": 0.8, "p_mean": 0.75, "vehicles": veh,
                            "rejected": "by_eye:smoke"}]
        kept.add((bg["key"], tuple(crop)))
        rejected.add((bg["key"], tuple(bad)))
    assert rows
    out = _with_annotations(cache, tmp_path, C.MINED_FILE, rows.values())
    gen = _gen(out, corpus, negative_fraction=1.0, mined_share=1.0)
    assert gen.negative_kinds["mined_dbnet"] == 1.0 and gen._mined
    cut, real_cut = [], gen._cver_crop

    def spy(rng, scene, shape, center):
        cut.append(tuple(real_cut(rng, scene, shape, center)))
        return cut[-1]
    gen._cver_crop = spy
    modes = set()
    for i in range(30):
        cut.clear()
        _img, mask, meta = gen.sample(i)
        assert meta["label"] == "negative" and meta["negative_kind"] == "mined_dbnet" and not mask.any()
        modes.add(meta["mined"])
        if meta["mined"] == "region":
            assert meta["tile_mode"] == "cver"
            key = (meta["background"], tuple(meta["mined_crop"]))
            assert key in kept and key not in rejected
            assert cut and tuple(meta["crop"]) == cut[-1]                 # the scene's c_ver geometry (C6)
    assert "region" in modes
    assert _gen(cache, corpus, mined_share=0.5).mined_share == 0.0     # no mined file: the kind is off


def test_feasibility_screen_takes_infeasible_vehicles_out_of_the_pools(cache, corpus, tmp_path):
    """D3: a (vehicle, box-share bin) the feasibility screen found no plume for is never drawn as a source."""
    base = _gen(cache, corpus)
    bg, d = _source_vehicles(cache, corpus)[0]
    b = d["bbox"]
    bins = {str(k): [0, 4] for k in range(len(C.BOX_SHARE_BIN_EDGES) - 1)}
    row = {"key": bg["key"], "bbox": [b["x"], b["y"], b["w"], b["h"]], "bins": bins}
    stale = _with_annotations(cache, tmp_path / "stale", C.FEASIBILITY_FILE, [row])   # round 4g: no rule version
    assert _gen(stale, corpus).vehicle_counts["infeasible:cver"] == 0
    assert _gen(stale, corpus).feasibility_status["stale_rows"] == 1
    out = _with_annotations(cache, tmp_path, C.FEASIBILITY_FILE, [dict(row, rule=C.FEASIBILITY_RULE)])
    gen = _gen(out, corpus)
    assert gen.vehicle_counts["infeasible:cver"] > 0 and base.vehicle_counts["infeasible:cver"] == 0
    bi = [x["key"] for x in gen.backgrounds].index(bg["key"])
    di = bg["detections"].index(d)
    for pool in ("pos:cver", "pos:roi"):
        for cell in gen._pools[pool]:
            if cell:
                assert di not in cell["veh"].get(bi, [])
    assert _gen(out, corpus, use_feasibility=False).vehicle_counts["infeasible:cver"] == 0



# --------------------------------------------------------------------------- #
# Round 4e (E1 C3b candidate, E2 placement, E3 negative purity)
# --------------------------------------------------------------------------- #

def test_positive_distractors_are_never_dust(cache, corpus):
    """E3 (round 4e): an unlabelled dust haze beside the plume is smoke a viewer sees unlabelled."""
    gen = _gen(cache, corpus, negative_fraction=0.0)
    seen = set()
    for i in range(40):
        _img, _mask, meta = gen.sample(i)
        if meta["label"] == "positive" and meta.get("distractor"):
            seen.add(meta["distractor"])
    assert "dust" not in seen and seen <= {"cast_shadow"}  # round 4g P3e: no ellipse distractor either


def test_source_view_needs_ground_below_the_source():
    """E2 (round 4e): a vehicle whose wheels sit on the frame's bottom edge (or the camera's hood band) is no
    source -- the plume has no road to lie on.  Both classes draw from these sources (C6)."""
    shape = (360, 640)

    def room(y, h):
        return {"bbox": {"x": 20, "y": y, "w": 100, "h": h}, "vehicle_type": "car", "view_label": "r"}

    assert C.source_view(room(200, 100), shape) == "r"                   # 60 rows below a 100-row box
    assert C.source_view(room(250, 100), shape) == "r"                   # exactly SOURCE_ROOM_BELOW x h below
    assert C.source_view(room(251, 100), shape) is None                  # 9 rows: no ground below
    assert C.source_view({**room(255, 100), "view_label": "qL"}, shape) is None
    assert C.SOURCE_ROOM_BELOW == 0.10


def test_light_plumes_are_thinned_to_the_light_alpha_cap():
    """E2 (round 4e, G5): near-white opaque smoke reads as paint; a light plume's alpha p95 is held at
    LIGHT_ALPHA_P95_MAX by scaling its optical depth (alpha -> 1 - (1 - alpha) ** f), never thickened."""
    rng = np.random.default_rng(3)
    a = np.clip(_blob_alpha(80, 80, rng, peak=0.95), 0, C.ALPHA_CAP).astype(np.float32)
    on = a >= C.LABEL_MIN_ALPHA
    assert np.quantile(a[on], 0.95) > C.LIGHT_ALPHA_P95_MAX
    f = C.light_alpha_factor(a)
    assert 0.0 < f < 1.0
    thin = 1.0 - (1.0 - a) ** f
    assert abs(float(np.quantile(thin[on], 0.95)) - C.LIGHT_ALPHA_P95_MAX) < 0.02
    assert np.all(thin <= a + 1e-7)
    faint = (0.5 * a).astype(np.float32)
    assert C.light_alpha_factor(faint) == 1.0                            # already translucent: unchanged
    assert C.light_alpha_factor(np.zeros((8, 8), np.float32)) == 1.0


def _twins(size=128, tint=None, disk=None, ground=110.0, seed=0):
    rng = np.random.default_rng(seed)
    before = np.clip(rng.normal(ground, 1.5, (size, size, 3)), 0, 255).astype(np.float32)
    before = cv2.GaussianBlur(before, (0, 0), 1.0)
    after = before.copy()
    alpha = np.zeros((size, size), np.float32)
    if tint is not None:                       # a uniform tint over the whole tile: no edge, no structure
        alpha[:] = 0.5
        after = before * 0.5 + 0.5 * tint
    if disk is not None:                       # a dark disk with a crisp boundary on flat ground
        yy, xx = np.mgrid[:size, :size]
        m = (yy - size / 2) ** 2 + (xx - size / 2) ** 2 <= disk ** 2
        alpha[m] = 0.8
        after[m] = before[m] * 0.2 + 0.8 * 20.0
    return before.astype(np.uint8), np.clip(after, 0, 255).astype(np.uint8), alpha


def test_c3b_split_keeps_seen_smoke_and_ignores_a_uniform_tint():
    """E1 (round 4e, C3b candidate): the seen smoke is part of C3; a crisp plume is seen whole, a uniform
    tint with no visible edge is not seen (it would join the ignore band) and leaves no smoke label."""
    b, a, al = _twins(disk=30)
    mask, smoke, seen, _de = C.label_tile_seen(b, a, al, 128)
    assert seen.sum() > 0 and not (seen & ~smoke).any()
    assert seen.sum() >= 0.9 * smoke.sum()                               # the crisp disk is seen whole
    assert set(np.unique(mask)) <= {0, C.MASK_IGNORE, C.MASK_SMOKE}
    assert (mask[seen] == C.MASK_SMOKE).all() and (mask[smoke & ~seen] == C.MASK_IGNORE).all()
    q = C.seen_quality(seen)
    assert q["area"] >= C.C3B_MIN_AREA and q["depth"] >= C.C3B_MIN_DEPTH * 128
    b, a, al = _twins(tint=np.array([60.0, 60.0, 60.0]))
    mask, smoke, seen, _de = C.label_tile_seen(b, a, al, 128)
    assert smoke.mean() > 0.9 and not seen.any()                        # C3 says smoke; no viewer sees it
    assert not (mask == C.MASK_SMOKE).any() and (mask[smoke] == C.MASK_IGNORE).all()
    assert C.seen_quality(seen) == {"area": 0.0, "depth": 0.0}         # such a tile is never a positive
    # a stricter evidence ratio never labels more
    b, a, al = _twins(disk=30, seed=2)
    _m, smoke, _de = C.label_tile(b, a, al, 128)
    r = C.seen_ratio(b, a)
    lo = C.seen_smoke(b, a, smoke, tau=1.0, ratio=r)
    hi = C.seen_smoke(b, a, smoke, tau=4.0, ratio=r)
    assert hi.sum() <= lo.sum()


def test_c3b_ignore_band_reaches_training_as_ignore():
    """E1 (round 4e): the C3b mask's ignore band decodes to the trainer's ignore index and takes no part in
    the loss (``train_unet``: MASK_IGNORE -> IGNORE_INDEX; ignored pixels give no loss and no gradient)."""
    torch = pytest.importorskip("torch")
    T = pytest.importorskip("mlcore.training.train_unet")
    assert C.MASK_IGNORE == T.MASK_IGNORE
    b, a, al = _twins(disk=30)
    mask, smoke, seen, _de = C.label_tile_seen(b, a, al, 128)
    mask = mask.copy()
    mask[:8] = C.MASK_IGNORE                                             # some ignore band for certain
    target = (mask > 127).astype(np.float32)
    target[mask == T.MASK_IGNORE] = T.IGNORE_INDEX                       # what an ignore-aware dataset decodes
    y = torch.from_numpy(target)[None, None]
    logits = torch.randn(1, 1, 128, 128, generator=torch.Generator().manual_seed(0))
    crit = T.BCEDiceLoss()
    ign = torch.from_numpy(mask == T.MASK_IGNORE)[None, None]
    other = logits.clone()
    other[ign] = 25.0
    assert torch.allclose(crit(other, y), crit(logits, y), atol=1e-6)
    x = logits.clone().requires_grad_(True)
    crit(x, y).backward()
    assert float(x.grad[ign].abs().max()) == 0.0


# --------------------------------------------------------------------------- #
# Round 4f: visible by construction (R1), cost (R2), sources and kinds (R3)
# --------------------------------------------------------------------------- #

def _plume_twins(blob_alpha: float, blur: float, size: int = 256, seed: int = 0):
    """A textured road-like tile and the same tile with a dark, structured plume over its left 60%."""
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur((rng.random((size, size, 3)) * 60 + 100).astype(np.float32), (0, 0), 1.5)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    shape = np.exp(-(((xx - 0.3 * size) / (0.22 * size)) ** 2 + ((yy - 0.5 * size) / (0.3 * size)) ** 2))
    shape = np.clip((shape - 0.25) / 0.15, 0.0, 1.0)  # a bounded plume: clean ground around it
    wisps = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 3.0)
    wisps = (wisps - wisps.min()) / max(float(np.ptp(wisps)), 1e-6)
    alpha = np.clip(shape * 1.6 * wisps, 0.0, 1.0) * blob_alpha
    if blur > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), blur)
    after = base * (1.0 - alpha[..., None]) + 25.0 * alpha[..., None]
    return base.astype(np.uint8), np.clip(after, 0, 255).astype(np.uint8), alpha.astype(np.float32)


def test_visible_core_keeps_a_structured_plume_and_rejects_faint_or_whole_tile_smoke():
    """R1 (round 4f): a positive is emitted only with a visible core (contrast, structure, a boundary) and clean
    context; a faint tint or smoke filling the whole tile is never a positive."""
    b, a, al = _plume_twins(0.9, 1.0)
    v = C.visible_core(b, a, al)
    assert v["accept"], v["why"]
    assert 0.02 <= v["core"] <= 0.8 and v["ctx"] >= C.ACCEPT_MIN["ctx"]
    b, a, al = _plume_twins(0.12, 6.0)                       # faint and soft
    assert not C.visible_core(b, a, al)["accept"]
    b = np.full((256, 256, 3), 120, np.uint8)          # the whole tile under smoke: no clean context
    al = np.full((256, 256), 0.6, np.float32)
    a = (b * 0.4 + 25 * 0.6).astype(np.uint8)
    assert C.visible_core(b, a, al)["why"] in {"whole_tile", "no_context", "no_core"}


def test_core_label_is_smoke_on_the_core_only_and_ignore_on_the_rest_of_the_footprint():
    """R1 (a): 255 on the visible core, 100 on the rest of the footprint (alpha >= 0.02) and a thin band
    around the core, 0 elsewhere; the train loader reads 100 as ignore."""
    b, a, al = _plume_twins(0.9, 1.0)
    v = C.visible_core(b, a, al)
    m = C.core_label(v["core_mask"], al)
    assert set(np.unique(m)) <= {0, C.MASK_IGNORE, C.MASK_SMOKE}
    assert np.array_equal(m == C.MASK_SMOKE, v["core_mask"])
    assert ((m == C.MASK_IGNORE) | (m == C.MASK_SMOKE))[al >= C.IGNORE_MIN_ALPHA].all()
    assert (m[(al < C.IGNORE_MIN_ALPHA) & ~(cv2.dilate(v["core_mask"].astype(np.uint8), np.ones((15, 15))) > 0)] == 0).all()
    assert C.MASK_IGNORE == C.TRAIN_MASK_IGNORE


def test_enhance_crop_matches_the_products_enhance_on_the_whole_frame():
    """R2 (round 4f): the enhance on the crop's CLAHE window equals the product's whole-frame enhance there (up
    to the CLAHE's float rounding: at most 2 levels on a few pixels in 10^4)."""
    from mlcore.preprocess import enhance  # noqa: PLC0415
    rng = np.random.default_rng(5)
    for (h, w) in ((480, 854), (481, 857), (720, 1280)):
        f = cv2.GaussianBlur((rng.random((h, w, 3)) * 255).astype(np.uint8), (0, 0), 3.0)
        whole = enhance(f)
        for crop in ((10, 20, 200, 180), (w - 150, h - 90, w, h), (300, 100, 420, 200)):
            win = C.enhance_window(crop, (h, w))
            got = C.enhance_crop(f[win[1]:win[3], win[0]:win[2]], win[:2], crop, (h, w)).astype(int)
            ref = whole[crop[1]:crop[3], crop[0]:crop[2]].astype(int)
            assert np.abs(got - ref).max() <= 2 and (got != ref).mean() < 1e-3


def test_zoom_couplings_keep_the_marginals():
    """R1 (c): the box share and the strength are rank-coupled to the crop upscale (Gaussian copula): the
    upscale's quantiles stay CVER_UPSCALE_QUANTILES."""
    rng = np.random.default_rng(11)
    ups = np.array([C.draw_cver_geometry(rng, C.draw_box_share(rng))[0] for _ in range(20000)])
    for q, v in C.CVER_UPSCALE_QUANTILES[1:-1]:
        assert abs(float(np.quantile(ups, q)) / v - 1.0) < 0.08
    rs = [C.box_share_rank(s) for s in (0.004, 0.05, 0.3, 0.9)]
    assert rs == sorted(rs)
    z = np.array([C.upscale_rank(u) for u in ups[:4000]])
    assert abs(float(z.mean())) < 0.08 and abs(float(z.std()) - 1.0) < 0.08


def test_side_on_trucks_and_buses_are_no_source():
    """R3 (round 4f, G5 wrong end): a truck or bus seen from the side / rear three-quarter is no source; cars are."""
    def det(vt, lab):
        return {"bbox": {"x": 20, "y": 100, "w": 100, "h": 60}, "vehicle_type": vt, "view_label": lab}
    shape = (360, 640)
    assert C.source_view(det("car", "sL"), shape) == "L"
    assert C.source_view(det("truck", "sL"), shape) is None
    assert C.source_view(det("bus", "qR"), shape) is None
    assert C.source_view(det("truck", "r"), shape) == "r"


def test_plume_body_problem_flags_fragments_detached_parts_and_ribbons():
    """R3 (round 4f, G5): one plume body from the source -- never scattered fragments, a part detached from the
    origin, or a needle / ribbon."""
    box = (100.0, 100.0, 100.0, 80.0)
    a = np.zeros((120, 200), np.float32)
    cv2.ellipse(a, (60, 40), (40, 25), 0, 0, 360, 0.6, -1)
    assert C.plume_body_problem(a, (100, 150), (130.0, 175.0), box) is None
    frag = a.copy()
    cv2.circle(frag, (170, 100), 18, 0.6, -1)
    assert C.plume_body_problem(frag, (100, 150), (130.0, 175.0), box) == "fragments"
    assert C.plume_body_problem(a, (100, 150), (400.0, 400.0), box) == "detached"
    rib = np.zeros((120, 200), np.float32)
    rib[50:54, 5:195] = 0.6
    assert C.plume_body_problem(rib, (100, 150), (105.0, 202.0), box) == "ribbon"


def test_mined_dbnet_negatives_are_retired():
    """R3 (round 4f, G6): mined DB-Net negatives made 4 of the 5 negatives graded smoke; the kind is retired."""
    assert "mined_dbnet" in C.RETIRED_NEGATIVE_KINDS
    assert C.NEGATIVE_KINDS.get("mined_dbnet", 0.0) == 0.0
    assert abs(sum(C.NEGATIVE_KINDS.values()) - 1.0) < 1e-9


# --------------------------------------------------------------------------- #
# Round 4g: features (ruling 3), acceptance rule (ruling 2), offline render (ruling 1), G5 fixes
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("seed", [0, 1, 2])
def test_texture_never_raises_the_smoke_features(seed):
    """Ruling 3: the same smoke over a textured background scores no higher than over a flat one of the same
    mean (the features are masked by the clean tile's local texture)."""
    rng = np.random.default_rng(seed)
    s = 256
    yy, xx = np.mgrid[0:s, 0:s]
    alpha = (np.exp(-(((xx - 128) / 40.0) ** 2 + ((yy - 140) / 30.0) ** 2)) * rng.uniform(0.4, 0.8)).astype(np.float32)
    flat = np.full((s, s, 3), 120.0, np.float32)
    tex = flat + np.repeat(rng.standard_normal((s, s, 1)).astype(np.float32) * 25.0, 3, axis=2)
    for colour in ((50.0, 50.0, 50.0), (200.0, 200.0, 200.0)):
        out = {}
        for name, bg in (("flat", flat), ("tex", tex)):
            before = np.clip(bg, 0, 255).astype(np.uint8)
            after = np.clip(bg * (1 - alpha[..., None]) + np.float32(colour) * alpha[..., None], 0, 255)
            out[name] = C.smoke_features(before, after.astype(np.uint8), alpha)[0]
        for k in ("n_p50", "n_p90", "nl_p50", "nl_p90", "diff_contrast", "diff_struct", "diff_edge", "core_share"):
            assert out["tex"][k] <= out["flat"][k] + 1e-6, (k, colour, out["tex"][k], out["flat"][k])
        # Round 4g P3l: T is band-matched to the smoke's change (masking_texture) -- the noise masks this smooth
        # blob only through its coarse bands, so T rises above the flat tile's but by less than the noise's own
        # (2 px) T, which still registers the texture
        assert out["flat"]["core_share"] > 0.01 and out["tex"]["tex_tile"] > out["flat"]["tex_tile"]
        l_of = {n: cv2.cvtColor(np.clip(b, 0, 255).astype(np.uint8), cv2.COLOR_BGR2Lab)[..., 0].astype(np.float32)
                * (100.0 / 255.0) for n, b in (("flat", flat), ("tex", tex))}
        assert float(np.median(C.masking_texture(l_of["tex"]))) > float(np.median(C.masking_texture(l_of["flat"]))) + 1.0
        assert C.VisibilityRule.load(None).accept(out["flat"])


def test_smoke_features_core_is_the_label_and_no_change_has_no_core():
    s = 128
    yy, xx = np.mgrid[0:s, 0:s]
    alpha = (np.exp(-(((xx - 64) / 20.0) ** 2 + ((yy - 64) / 16.0) ** 2)) * 0.7).astype(np.float32)
    before = np.full((s, s, 3), 110, np.uint8)
    after = np.clip(before * (1 - alpha[..., None]) + 40 * alpha[..., None], 0, 255).astype(np.uint8)
    f, core = C.smoke_features(before, after, alpha)
    assert core.dtype == bool and abs(core.mean() - f["core_share"]) < 1e-9 and f["n_components"] == 1
    assert f["core_border_share"] < 0.2 and f["largest_share"] == 1.0 and f["dl_mean"] < 0
    mask = C.core_label(core, alpha)
    assert (mask == C.MASK_SMOKE).sum() == core.sum() and (mask == C.MASK_IGNORE).any()
    f0, core0 = C.smoke_features(before, before, alpha)                  # the smoke changes nothing
    assert not core0.any() and f0["core_share"] == 0.0 and not C.VisibilityRule.load(None).accept(f0)


def test_visibility_rule_kinds_loose_floor_and_json_round_trip(tmp_path):
    """Ruling 2: the acceptance rule is data (thresholds or logistic weights), loaded from JSON; the generator
    always applies the loose floor AND the configured rule."""
    loose = C.VisibilityRule.load(None)
    assert loose.to_dict() == C.LOOSE_RULE
    assert loose.accept({"core_share": 0.02}) and loose.why({"core_share": 0.0}) == "min:core_share"
    assert loose.why({}) == "missing:core_share"
    thr = C.VisibilityRule({"kind": "thresholds", "min": {"n_p90": 3.0}, "max": {"core_border_share": 0.5}})
    assert thr.accept({"n_p90": 3.0, "core_border_share": 0.5})
    assert thr.why({"n_p90": 3.0, "core_border_share": 0.6}) == "max:core_border_share"
    assert thr.why({"n_p90": float("nan"), "core_border_share": 0.1}) == "missing:n_p90"
    lg = {"kind": "logistic", "bias": -1.0, "threshold": 0.5,
          "features": [{"name": "n_p90", "weight": 2.0, "transform": "log", "center": 1.0, "scale": 1.0}],
          "categorical": {"colour_class": {"dark": 0.5}}}
    r = C.VisibilityRule(lg)
    z = -1.0 + 2.0 * (math.log(3.0) - 1.0) + 0.5
    assert abs(r.score({"n_p90": 3.0, "colour_class": "dark"}) - 1.0 / (1.0 + math.exp(-z))) < 1e-9
    assert r.why({"n_p90": 3.0, "colour_class": "light"}) == "logistic"
    assert r.accept({"n_p90": 9.0, "colour_class": "light"})
    assert r.why({"colour_class": "dark"}) == "missing:logistic"
    path = tmp_path / "rule.json"
    path.write_text(json.dumps(lg))
    g = C.generator_rule(path)
    assert g.to_dict() == {"kind": "all", "rules": [C.LOOSE_RULE, lg]}
    assert C.generator_rule(g.to_dict()).sha256 == g.sha256               # never nested twice
    assert g.why({"core_share": 0.0, "n_p90": 99.0, "colour_class": "dark"}) == "min:core_share"
    assert C.generator_rule(None).to_dict() == C.LOOSE_RULE
    with pytest.raises(ValueError):
        C.VisibilityRule({"kind": "argmax"})
    with pytest.raises(ValueError):
        C.VisibilityRule({"kind": "logistic", "features": [{"name": "x", "weight": 1.0, "transform": "cube"}]})


def test_the_first_passing_candidate_is_emitted_and_none_is_drawn_after_it(cache, corpus, monkeypatch):
    """Ruling 2 (no argmax): candidates are drawn one by one and the first that passes is emitted; nothing is
    drawn after it and nothing is compared.  Round 4g P3m (ruling 58, generator 4.5.0): "passes" is the structural
    rules and the loose floor (LOOSE_RULE) at every upscale -- there is no acceptance rule (the 4.4.x test of the
    rule-bound search is retired with it); the manifest records none."""
    _lenient_core(monkeypatch)
    gen = _gen(cache, corpus, negative_fraction=0.0)
    real = gen._positive
    log = []

    def spy(rng, scene, pol, debug, last=False, **kw):
        r = real(rng, scene, pol, debug, **kw)
        log.append(None if r is None else (r[2]["label_mode"], r[2]["crop_upscale"]))
        return r
    gen._positive = spy
    emitted = 0
    for i in range(8):
        log.clear()
        res = gen.sample(i, fallback="none")
        if res is None:
            assert len(log) == C.POSITIVE_ATTEMPTS and not any(log)
            continue
        meta = res[2]
        emitted += 1
        assert meta["candidates"] == len(log)
        assert log[-1] is not None and all(e is None for e in log[:-1])  # the first pass ends the search
        assert meta["features"]["core_share"] >= 0.01                     # the loose floor holds
        want = "core"                                                     # R: every pass keeps its core (ruling 67)
        assert meta["label_mode"] == want == meta["features"]["label_mode"] and "rule_why" not in meta
        assert meta["label_variant"] == C.LABEL_VARIANT == "R"
        n_struct = sum(1 for e in log if e is None)
        assert sum(meta["rejects"].values()) == n_struct and not any(k.startswith("rule:") for k in meta["rejects"])
    assert emitted >= 3
    m = gen.manifest()["acceptance"]
    assert m["rule"] is None and "58" in m["retired"]


def test_offline_render_is_deterministic_resumable_and_trains(cache, corpus, tmp_path, monkeypatch):
    """Ruling 1: tiles rendered offline (JPEG + 0/100/255 PNG + a features row), deterministic per (seed, index)
    on any number of workers, resumable, stopping on low disk; train_unet trains on them (flip only)."""
    from mlcore.training import composite_render as R
    from mlcore.training import train_unet as T

    kw = dict(data_root=corpus, size=TILE, shard_size=4)
    out = tmp_path / "shards" / "train"
    run = R.render(cache, "train", 11, out, n=8, workers=1, **kw)
    rows = R.read_rows(out)
    assert sorted(rows) == list(range(8)) and run["rendered"] + run["skipped"] == 8 and run["stopped"] is None
    files = {}
    for i, r in rows.items():
        if r.get("skipped"):
            assert r["rejects"]
            continue
        img = cv2.imread(str(out / r["tile"]))
        mask = cv2.imread(str(out / r["mask"]), cv2.IMREAD_GRAYSCALE)
        assert img.shape == (TILE, TILE, 3) and set(np.unique(mask).tolist()) <= {0, C.MASK_IGNORE, C.MASK_SMOKE}
        assert (r["kind"] == "positive") == bool((mask == C.MASK_SMOKE).any())
        if r["kind"] == "positive":
            assert r["features"]["core_share"] > 0 and "crop_upscale" in r["features"]
        files[i] = ((out / r["tile"]).read_bytes(), (out / r["mask"]).read_bytes())
    assert files
    again = R.render(cache, "train", 11, out, n=8, workers=1, **kw)
    assert again["rendered"] == 0 and again["skipped"] == 0                # resumable: nothing redone
    victim = next(iter(files))
    (out / rows[victim]["tile"]).unlink()
    third = R.render(cache, "train", 11, out, n=8, workers=1, **kw)
    assert third["rendered"] == 1 and (out / rows[victim]["tile"]).read_bytes() == files[victim][0]
    par = tmp_path / "par"
    R.render(cache, "train", 11, par, n=8, workers=2, **kw)                # the same bytes on two workers
    for i, (tile, mask) in files.items():
        assert (par / rows[i]["tile"]).read_bytes() == tile and (par / rows[i]["mask"]).read_bytes() == mask
    with pytest.raises(SystemExit, match="seed"):
        R.render(cache, "train", 12, out, n=8, workers=1, **kw)            # never mixes two renders
    q = R.render(cache, "train", 11, tmp_path / "quota", positives=3, negatives=2, workers=1, **kw)
    assert q["totals"].get("positive") == 3 and q["totals"].get("negative") == 2
    low = R.render(cache, "train", 11, tmp_path / "low", n=4, workers=1, min_free_gb=1e9, **kw)
    assert low["stopped"] and low["rendered"] == 0
    # train_unet: the shard dataset (flip only, ignore band) and a one-epoch run
    R.render(cache, "val", 12, tmp_path / "shards" / "val", n=4, workers=1, **kw)
    ds = T.ShardTiles(out, augment=True, seed=0)
    assert len(ds) == run["rendered"] and ds.ignore_value == C.MASK_IGNORE
    img, mask = ds._read(0)
    for s in range(6):
        ds._rng = np.random.default_rng(s)
        a, m = ds._augment(img, mask)
        assert (np.array_equal(a, img) and np.array_equal(m, mask)) or \
            (np.array_equal(a, img[:, ::-1]) and np.array_equal(m, mask[:, ::-1]))
    x, y = ds[0]
    assert x.shape == (3, TILE, TILE) and set(torch.unique(y).tolist()) <= {0.0, 1.0, T.IGNORE_INDEX}
    monkeypatch.setattr(T, "get_device", lambda *a, **k: torch.device("cpu"))
    opts = {"shards": str(tmp_path / "shards")}
    with pytest.raises(ValueError, match="shipped"):
        T.train(out_path=DEFAULT_SEGMENTER_WEIGHTS, epochs=1, data_source="composite_shards", composite=opts)
    cand = tmp_path / "smoke_unet.candidate_shards_test.pt"
    summary = T.train(out_path=cand, epochs=1, batch_size=4, data_source="composite_shards", composite=opts,
                      patience=1)
    assert cand.is_file() and summary["epochs_run"] == 1
    blob = torch.load(str(cand), map_location="cpu", weights_only=True)
    assert blob["dataset_manifest"]["data_source"] == "composite_shards"
    assert blob["dataset_manifest"]["train"]["tiles"] == len(ds)


def test_hood_review_drops_groups_and_lowers_the_ego_line(cache, corpus, tmp_path):
    """G5 (round 4g): the by-eye hood review -- a dropped group is no background; a guard lowers the ego line and
    sources under it stop being sources (for positives and negatives alike)."""
    import shutil

    base = _gen(cache, corpus)
    src = [b for b in base.backgrounds if any(d["view"] in C.SOURCE_VIEWS for d in b["detections"])]
    keep = src[0]
    g_drop = next(b["group"] for b in src if b["group"] != keep["group"])
    bottom = max((d["bbox"]["y"] + d["bbox"]["h"]) / keep["shape"][0] for d in keep["detections"]
                 if d["view"] in C.SOURCE_VIEWS)
    guard = bottom - 0.05
    out = tmp_path / "cache"
    shutil.copytree(cache, out)
    (out / C.HOOD_REVIEW_FILE).write_text(json.dumps({"groups": {g_drop: {"drop": "test"},
                                                                  keep["group"]: {"guard": guard}}}))
    gen = _gen(out, corpus)
    assert g_drop not in {b["group"] for b in gen.backgrounds} and gen.hood_counts["dropped_frames"] > 0
    row = next(b for b in gen.backgrounds if b["key"] == keep["key"])
    assert row["ego_line"] == pytest.approx(min(keep["ego_line"], guard))
    below = [d for d in row["detections"]
             if (d["bbox"]["y"] + d["bbox"]["h"]) / row["shape"][0] > guard + C.EGO_SOURCE_MARGIN]
    assert below and all(d["view"] is None for d in below)
    assert gen.manifest()["hood_review"]["dropped_frames"] == gen.hood_counts["dropped_frames"]


def test_zoom_windows_keep_room_above_the_vehicle(cache, corpus):
    """G5 (round 4g): a zoom window keeps ZOOM_TOP_ROOM x the box height above the vehicle where the frame has it
    (r4f: a box on the window's top edge, a cut-off vehicle under its plume)."""
    assert C.zoom_top((200.0, 60.0, 160.0, 120.0)) == pytest.approx(C.ZOOM_TOP_ROOM * 120.0)
    assert C.zoom_top((200.0, 5.0, 160.0, 120.0)) == 5.0
    gen = _gen(cache, corpus)
    rng = np.random.default_rng(0)
    zoomed = 0
    for bi, bg in enumerate(gen.backgrounds):
        for di, d in enumerate(bg["detections"]):
            if d["view"] not in C.SOURCE_VIEWS:
                continue
            b = d["bbox"]
            box = (b["x"], b["y"], b["w"], b["h"])
            scene = {"box_share_target": 1.0}
            gen._zoom_window(rng, scene, bi, di)
            if scene["zoom"] > 1.0:
                zoomed += 1
                assert box[1] - scene["window"][1] >= C.zoom_top(box) - 1.0
    assert zoomed


def test_rear_view_plumes_stay_near_their_vehicle_across_the_road():
    box = (100.0, 100.0, 100.0, 80.0)
    reach = C.REAR_SIDE_REACH * 100.0
    x0 = 180
    wide = np.full((50, int(20 + reach + 60)), 0.5, np.float32)    # well past the box's right side
    assert C.placement_problem(wide, (x0, 165), box, stack=False, rear=True) == "side"
    assert C.placement_problem(wide, (x0, 165), box, stack=False) is None    # side views trail behind
    near = np.full((50, int(20 + reach - 10)), 0.5, np.float32)
    assert C.placement_problem(near, (x0, 165), box, stack=False, rear=True) is None


def test_the_visible_plume_is_one_body_from_its_source():
    h, w = 120, 200
    before = np.full((h, w, 3), 110, np.uint8)
    box, origin = (40.0, 10.0, 80.0, 60.0), (60.0, 70.0)

    def comp(alpha):
        return np.clip(before * (1 - alpha[..., None]) + 40 * alpha[..., None], 0, 255).astype(np.uint8)
    a = np.zeros((h, w), np.float32)
    a[70:100, 50:120] = 0.6
    assert C.visible_body_problem(before, comp(a), a, (0, 0), origin, box) is None
    two = a.copy()
    two[70:100, 150:190] = 0.6
    assert C.visible_body_problem(before, comp(two), two, (0, 0), origin, box) == "vis_fragments"
    far = np.zeros((h, w), np.float32)
    far[95:118, 140:195] = 0.6
    assert C.visible_body_problem(before, comp(far), far, (0, 0), origin, box) == "vis_detached"
    faint = np.full((h, w), 0.03, np.float32)
    assert C.visible_body_problem(before, comp(faint), faint, (0, 0), origin, box) == "vis_none"


# --------------------------------------------------------------------------- #
# Round 4g phase 3: structural G5 fixes, the G4 generator change, the rule file
# --------------------------------------------------------------------------- #

def test_vehicle_cast_shadow_is_soft_uncut_and_has_no_contact_band():
    """G5 (cal779: hard-edged dark bands, c_019 ... n_028): the cast shadow is drawn in the frame around the
    vehicle -- no edge sharper than its minimum penumbra (v2's contact band on the exhaust canvas reached 4x
    that), zero at its window's border unless the frame cuts it, its lateral ends faded, never a plateau."""
    shape = (360, 640)
    for seed in range(60):
        rng = np.random.default_rng(seed)
        box = (rng.uniform(60, 400), rng.uniform(40, 160), rng.uniform(60, 200), rng.uniform(40, 140))
        f, (x0, y0), params = C.vehicle_shadow_field(rng, box, shape)
        peak = float(f.max())
        assert 0.2 < peak <= 1.0 and "contact_band" not in params
        pen = max(1.0, C.CAST_SHADOW_PENUMBRA[0] * box[3])
        assert float(np.hypot(*np.gradient(f)).max()) * pen <= 0.45          # a Gaussian edge: 1/sqrt(2 pi)
        h, w = f.shape
        for cut, edge in ((x0 > 0, f[:, 0]), (x0 + w < shape[1], f[:, -1]), (y0 > 0, f[0]), (y0 + h < shape[0], f[-1])):
            if cut:
                assert float(edge.max()) < 0.01 * peak                       # never cut by its own window
        cols = np.nonzero(f.max(0) >= 0.05 * peak)[0]
        assert len(cols) <= 1.5 * box[2] + 0.4 * box[3] + 6 * pen            # about the vehicle's width
        assert float((f >= 0.98 * peak).mean()) < 0.05                       # no flat near-opaque band
    # ... and the under-vehicle ellipse
    for seed in range(20):
        rng = np.random.default_rng(100 + seed)
        box = (200.0, 100.0, 140.0, 90.0)
        d, (x0, y0) = C.vehicle_ellipse_field(rng, box, shape)
        assert 0.0 < float(d.max()) <= 0.72 * 0.65 + 1e-6
        assert max(float(d[:, 0].max()), float(d[:, -1].max()), float(d[0].max()), float(d[-1].max())) < 0.02 * float(d.max())


def test_shadows_of_negatives_positives_and_distractors_are_the_frame_shadow(cache, corpus):
    """C6: negatives, positives on a shadow and distractors draw the same frame-domain shadow (no v2 field)."""
    gen = _gen(cache, corpus)
    rng = np.random.default_rng(5)
    seen = 0
    for _ in range(12):
        scene = gen._scene(rng)
        res = gen._negative(rng, "cast_shadow", scene, False, last=True)
        if res is None:
            continue
        meta = res[2]
        assert "shadow_contact_band" not in meta and {"shadow_end_taper", "shadow_width"} <= set(meta)
        seen += 1
    assert seen >= 6
    frame = np.full((240, 320, 3), 140, np.uint8)
    full, params = gen._cast_shadow(rng, frame, (100.0, 60.0, 120.0, 90.0), positive=True)
    assert full.shape == frame.shape[:2] and float(full.max()) > 0.2 and "contact_band" not in params
    assert int(frame.min()) < 140 and int(frame[0].min()) == 140                 # darkened under the car only


def test_dark_smoke_keeps_in_scattered_light_and_is_no_multiplicative_shadow(cache, corpus, monkeypatch):
    """G4 (cal779 dark tiles read as shadows / objects): the dark smoke's own L* is at least
    DARK_SMOKE_L_FLOOR x its ring's (lower for a stronger contrast draw), never solved to black."""
    gen = _gen(cache, corpus)
    rng = np.random.default_rng(3)
    ground = np.clip(rng.normal(120, 6, (140, 140, 3)), 0, 255).astype(np.uint8)
    a = _blob_alpha(60, 60, rng, peak=0.6)
    c = np.full((60, 60, 3), 128, np.uint8)
    lo, hi = C.DARK_SMOKE_L_FLOOR
    for u in (0.0, 0.5, 1.0):
        _col, _a, info = gen._colour(np.random.default_rng(1), ground, a, c, (40, 40), "dark", None, u_contrast=u)
        ring_l = info["ring_lab"][0]
        floor = ring_l * (hi - (hi - lo) * u)
        assert abs(info["smoke_l_floor"] - floor) < 0.2
        assert info["smoke_lab"][0] >= floor - 0.1
    monkeypatch.setattr(C, "DARK_SMOKE_L_FLOOR", (0.0, 0.0))                  # the r4g P1 solver: black smoke
    _col, _a, info = gen._colour(np.random.default_rng(1), ground, a, c, (40, 40), "dark", None, u_contrast=1.0)
    assert info["smoke_lab"][0] < 1.0


def test_coverage_center_keeps_the_anchor_inside_the_window():
    """G5 far_from_source: with an anchor (visible plume near the source) the c_ver window's inner part holds
    an anchor pixel; with none reachable it returns None."""
    occ = np.zeros((240, 320), np.float32)
    occ[60:200, 40:300] = 1.0
    anchor = np.zeros_like(occ)
    anchor[150:156, 50:56] = 1.0
    rng = np.random.default_rng(0)
    for _ in range(50):
        c = C.coverage_center(occ, (60.0, 60.0), False, rng, cover=(0.0, 1.0), anchor=anchor,
                              anchor_inner=C.TILE_ANCHOR_INNER)
        assert c is not None
        half = 0.5 * 60.0 * C.TILE_ANCHOR_INNER + 60.0 / 6.0 + 1.0         # inner half-side + one grid cell
        assert abs(c[0] - 53.0) <= half and abs(c[1] - 153.0) <= half
    far = np.zeros_like(occ)
    assert C.coverage_center(occ, (60.0, 60.0), False, rng, cover=(0.0, 1.0), anchor=far) is None


def test_c_ver_positives_are_cut_where_the_plume_meets_its_source(cache, corpus, monkeypatch):
    """G5 far_from_source (cal779: crops on a plume's far tail read as detached patches): every c_ver positive's
    label core reaches within TILE_SOURCE_GAP source heights of the plume's origin."""
    _lenient_core(monkeypatch)
    gen = _gen(cache, corpus, negative_fraction=0.0)
    n = 0
    for i in range(30):
        _img, _mask, meta = gen.sample(i)
        if meta["tile_mode"] != "cver":
            continue
        n += 1
        assert meta["features"]["core_src_dist_bh"] <= C.TILE_SOURCE_GAP
    assert n >= 10


def test_an_accept_rule_file_with_its_fit_record_loads_and_the_generator_takes_none(cache, corpus, tmp_path):
    """Step 2 / ruling 2: a fitted rule file (a logistic spec plus its fit record: status, CV numbers) loads as
    data and scores as written.  Round 4g P3m (ruling 58): the generator no longer applies one (no accept_rule
    argument; the 4.4.x assertion that it did is retired with the rule)."""
    spec = {"kind": "logistic", "bias": -2.0, "threshold": 0.9,
            "features": [{"name": "crop_upscale", "weight": -1.5, "transform": "log", "center": 1.0, "scale": 0.8},
                         {"name": "n_peak", "weight": 1.2, "transform": "log", "center": 3.0, "scale": 0.7},
                         {"name": "diff_struct", "weight": 0.6, "transform": "none", "center": 0.8, "scale": 0.5}],
            "categorical": {"colour_class": {"light": 0.4, "dark": -0.2}},
            "status": "candidate", "fit": {"data": "calibration grades", "nested_cv": {"precision": 0.97}}}
    path = tmp_path / "accept_rule.json"
    path.write_text(json.dumps(spec))
    r = C.VisibilityRule.load(path)
    f = {"crop_upscale": 1.2, "n_peak": 40.0, "diff_struct": 1.4, "colour_class": "light", "core_share": 0.2}
    z = (-2.0 - 1.5 * (math.log(1.2) - 1.0) / 0.8 + 1.2 * (math.log(40.0) - 3.0) / 0.7 + 0.6 * (1.4 - 0.8) / 0.5 + 0.4)
    assert abs(r.score(f) - 1.0 / (1.0 + math.exp(-z))) < 1e-12
    assert r.accept(f) == (1.0 / (1.0 + math.exp(-z)) >= 0.9)
    assert r.why({**f, "crop_upscale": 11.0}) == "logistic"                    # monotone in the upscale
    with pytest.raises(TypeError):
        _gen(cache, corpus, accept_rule=path)
    gen = _gen(cache, corpus)
    assert not hasattr(gen, "rule") and gen.manifest()["acceptance"]["rule"] is None


@pytest.mark.skipif(not os.environ.get("ASG_ACCEPT_RULE"), reason="set ASG_ACCEPT_RULE to a fitted rule file")
def test_the_fitted_accept_rule_file_loads():
    r = C.VisibilityRule.load(os.environ["ASG_ACCEPT_RULE"])
    assert r.kind in {"logistic", "thresholds", "all"} and len(r.sha256) == 64
    assert C.generator_rule(r).to_dict()["rules"][0] == C.LOOSE_RULE


# --------------------------------------------------------------------------- #
# Round 4g P3b: tile-scale targets per crop-upscale bin, the plume's edge, the boundary rule
# --------------------------------------------------------------------------- #

def _rank_corr(x, y):
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def test_draw_tile_target_follows_the_bin_of_the_upscale():
    """Each crop upscale draws from its own bin's real distribution: the bin index, the relative contrast above
    the visible floor and within the bin's knots, the absolute |dL*| above TILE_VISIBLE_DL, the share capped at
    TILE_SHARE_MAX, the contrast and share rank-correlated, and the medians those of the truncated knots."""
    edges = C.TILE_TARGET_EDGES
    ups = [0.8, 0.5 * (edges[0] + edges[1]), 0.5 * (edges[1] + edges[2]), 0.5 * (edges[2] + edges[3]), 14.0]
    meds = []
    for b, up in enumerate(ups):
        assert C.tile_target_bin(up) == b
        rng = np.random.default_rng(10 + b)
        ts = [C.draw_tile_target(rng, up) for _ in range(3000)]
        rel = np.array([t["rel"] for t in ts])
        dl = np.array([t["dl"] for t in ts])
        share = np.array([t["share"] for t in ts])
        assert all(t["bin"] == b for t in ts)
        ck = C.TILE_CONTRAST_KNOTS[b]
        assert rel.min() >= C.TILE_VISIBLE_REL - 1e-9 and rel.max() <= ck[-1][1] + 1e-9
        assert dl.min() >= C.TILE_VISIBLE_DL - 1e-9
        assert share.max() <= C.TILE_SHARE_MAX + 1e-9 and share.min() > 0.0
        if float(np.mean(share >= C.TILE_SHARE_MAX - 1e-9)) < 0.5:   # 10x+: the real shares are all over the cap
            assert _rank_corr(rel, share) > 0.15
        lo = C._quantile_cdf(C.TILE_VISIBLE_REL, ck)
        assert abs(float(np.median(rel)) - C._quantile_at(lo + 0.5 * (1.0 - lo), ck)) < 0.02
        meds.append(float(np.median(dl)))
    assert meds[2] > meds[0] + 5.0 and meds[3] > meds[1] + 5.0  # real tile contrast rises with the zoom


def test_draw_tile_target_with_given_scores_ignores_the_rng():
    """A positive slot's scores fix its target (TILE_TARGET_SLOT_MIN_UP): the same z gives the same target
    whatever the rng, and a higher contrast score a higher target."""
    a = C.draw_tile_target(np.random.default_rng(1), 4.0, (0.3, -0.2))
    b = C.draw_tile_target(np.random.default_rng(99), 4.0, (0.3, -0.2))
    c = C.draw_tile_target(np.random.default_rng(1), 4.0, (1.5, -0.2))
    assert a == b
    assert c["rel"] > a["rel"] and c["dl"] > a["dl"]


def test_tile_target_dl_scales_with_the_room_and_keeps_the_floor():
    """Dark smoke's target is the relative contrast x the ring's L*, light smoke's x 100 - L*, the absolute
    target when larger, never under TILE_VISIBLE_DL."""
    assert C.tile_target_dl(0.3, 60.0, True) == pytest.approx(18.0)
    assert C.tile_target_dl(0.3, 60.0, False) == pytest.approx(12.0)
    assert C.tile_target_dl(0.3, 60.0, False, 20.0) == pytest.approx(20.0)
    assert C.tile_target_dl(0.1, 20.0, True) == pytest.approx(C.TILE_VISIBLE_DL)


def test_edge_ramp_cuts_the_faint_wings_and_keeps_the_body():
    """Outside the body (alpha >= CORE_PROXY_REL x p99) the matte falls to zero within the ramp's width; inside
    it is untouched; a hole in the body narrower than the ramp is kept as smoke."""
    yy, xx = np.mgrid[0:200, 0:200].astype(np.float32)
    a = (0.8 * np.exp(-((xx - 100) ** 2 + (yy - 100) ** 2) / (2 * 30.0 ** 2))).astype(np.float32)
    out = C.edge_ramp(a, 6.0)
    thr = max(C.LABEL_MIN_ALPHA, C.CORE_PROXY_REL * float(np.percentile(a[a >= C.LABEL_MIN_ALPHA], 99)))
    body = a >= thr
    assert np.allclose(out[body], a[body])
    d = cv2.distanceTransform((~body).astype(np.uint8), cv2.DIST_L2, 3)
    assert float(out[d > 6.5].max()) == 0.0
    assert float(a[(d > 6.5) & (d < 30)].max()) > 0.03          # the wing that was there
    assert np.all(out <= a + 1e-6)
    holed = a.copy()
    holed[98:102, 98:102] = 0.05
    assert float(C.edge_ramp(holed, 6.0)[100, 100]) == pytest.approx(0.05)
    assert C.edge_ramp(np.zeros((10, 10), np.float32), 6.0).max() == 0.0


def test_boundary_stats_tells_an_edge_from_a_veil():
    """The boundary rule: a core with clean ground around it passes; a core inside a uniform veil (smoke all
    around it) does not -- unless the veil's change is under BOUNDARY_CLEAN_REL of the core's (no visible
    smoke); a core that fills the tile has no edge in it."""
    n = 256
    yy, xx = np.mgrid[0:n, 0:n]
    core = (xx - 128) ** 2 + (yy - 128) ** 2 <= 50 ** 2
    clean_alpha = np.where(core, 0.6, 0.0).astype(np.float32)
    st = C.boundary_stats(core, clean_alpha)
    assert st["clean"] == pytest.approx(1.0) and st["length"] >= C.BOUNDARY_LEN_MIN
    veil = np.where(core, 0.6, 0.3).astype(np.float32)
    assert C.boundary_stats(core, veil)["clean"] < C.BOUNDARY_CLEAN_MIN
    de_strong = np.where(core, 30.0, 12.0).astype(np.float32)
    de_faint = np.where(core, 30.0, 3.0).astype(np.float32)
    assert C.boundary_stats(core, veil, de_strong)["clean"] < C.BOUNDARY_CLEAN_MIN
    assert C.boundary_stats(core, veil, de_faint)["clean"] == pytest.approx(1.0)
    full = np.ones((n, n), bool)
    assert C.boundary_stats(full, np.full((n, n), 0.6, np.float32))["length"] < C.BOUNDARY_LEN_MIN


def test_boundary_rule_rejects_a_core_in_a_veil(cache, corpus, monkeypatch):
    """No c_ver positive is emitted whose core fails the boundary rule (the reject is counted as no_boundary)."""
    _lenient_core(monkeypatch)
    gen = _gen(cache, corpus)
    seen = 0
    for i in range(40):
        res = gen.sample(i, fallback="none")
        if res is None or res[2]["label"] != "positive" or res[2]["tile_mode"] != "cver":
            continue
        f = res[2]["features"]
        if f["core_share"] > 0:
            seen += 1
            assert f["boundary_clean"] >= C.BOUNDARY_CLEAN_MIN and f["boundary_len"] >= C.BOUNDARY_LEN_MIN
    assert seen >= 3
    monkeypatch.setattr(C, "BOUNDARY_CLEAN_MIN", 1.01)              # no ground is ever clean enough
    gen2 = _gen(cache, corpus)
    for i in range(12):
        res = gen2.sample(i, fallback="none")
        assert res is None or res[2]["label"] != "positive" or res[2]["tile_mode"] != "cver" \
            or res[2]["features"]["core_share"] == 0
    assert gen2.rejections["no_boundary"] > 0


# --------------------------------------------------------------------------- #
# Round 4g P3c (ruling 8): the real light / dark mix, the ground as a placement preference, close-range zoom
# --------------------------------------------------------------------------- #

def test_tile_light_share_rises_with_the_upscale_and_draws_the_polarity():
    """TILE_LIGHT_SHARE: the real regions' light share per crop-upscale bin (2/23, 3/14, 4/15 below 6x), monotone,
    a minority everywhere (G1: 23% brighter); tile_polarity is light exactly under the bin's share."""
    sh = C.TILE_LIGHT_SHARE
    assert len(sh) == len(C.TILE_TARGET_EDGES) + 1
    assert all(0.0 < v < 0.5 for v in sh) and list(sh) == sorted(sh)
    assert abs(sh[0] - 2 / 23) < 0.03 and abs(sh[1] - 3 / 14) < 0.03 and abs(sh[2] - 4 / 15) < 0.03
    ups = (1.0, 2.0, 4.0, 8.0, 11.0)
    for b, up in enumerate(ups):
        assert C.tile_target_bin(up) == b
        assert C.tile_polarity(sh[b] - 1e-6, up) == "light" and C.tile_polarity(sh[b] + 1e-6, up) == "dark"
    # the same draw turns light only where the bin's share passes it
    u = 0.5 * (sh[0] + sh[-1])
    assert C.tile_polarity(u, 1.0) == "dark" and C.tile_polarity(u, 11.0) == "light"


def test_ground_preference_loosens_with_each_miss():
    """ground_preferred: light under TILE_GROUND_LIGHT_BELOW, dark at or over TILE_GROUND_DARK_ABOVE (each below /
    from 3x: the stricter bar at the higher zooms), each loosened by its TILE_GROUND_STEP (dark, light) L* per miss --
    a scene with no preferred ground still holds its smoke."""
    l_low, l_high = C.TILE_GROUND_LIGHT_BELOW
    d_low, d_high = C.TILE_GROUND_DARK_ABOVE
    s_dark, s_light = C.TILE_GROUND_STEP
    assert 10.0 <= l_high <= l_low < d_low < d_high <= 70.0 and s_dark > 0 and s_light > 0
    for up, lo_l in ((2.0, l_low), (4.0, l_high)):
        assert C.ground_preferred("light", lo_l - 1, up) and not C.ground_preferred("light", lo_l + 1, up)
        assert C.ground_preferred("light", lo_l + 1, up, misses=1) == (s_light > 1.0)
        assert C.ground_preferred("light", lo_l + s_light - 0.5, up, misses=1)
    assert C.ground_preferred("light", l_high + 1, 2.0) == (l_high + 1 < l_low)  # below 3x the looser bar
    assert C.ground_preferred("dark", d_high, 4.0) and not C.ground_preferred("dark", d_high - 1, 4.0)
    assert C.ground_preferred("dark", d_high - 1, 2.0)                       # below 3x the lower bar
    assert not C.ground_preferred("dark", d_low - 1, 2.0)
    mid = 0.5 * (l_low + d_low)
    lit = min(mid, C.TILE_GROUND_LIMIT[1][1]) - 0.5          # P3h: loosened up to TILE_GROUND_LIMIT, never past it
    drk = max(mid, C.TILE_GROUND_LIMIT[0][1]) + 0.5
    for pol, ring, step, gap in (("light", lit, s_light, lit - l_high), ("dark", drk, s_dark, d_high - drk)):
        n = next(k for k in range(100) if C.ground_preferred(pol, ring, 4.0, misses=k))
        assert 0 < n <= math.ceil(gap / step) + 1


def test_colour_keeps_the_given_polarity_and_re_places_on_other_ground(cache, corpus):
    """_colour (round 4g P3c): the polarity given is the polarity solved (no flip, whatever the ground); with the
    slot's ground misses a plume over other ground is not solved (ground_gap: the caller re-places it), without them
    it is solved and reports its ground."""
    gen = _gen(cache, corpus)
    rng = np.random.default_rng(5)
    a = _blob_alpha(60, 60, rng, peak=0.9)
    c = np.full((60, 60, 3), 128, np.uint8)

    def solve(grey, pol, misses):
        ground = np.full((140, 140, 3), grey, np.uint8)
        return gen._colour(rng, ground, a, c, (40, 40), pol, None, tile=(20, 20, 120, 120), target_rel=0.3,
                           ground_up=4.0, ground_misses=misses)[2]
    # sRGB 30 ~ L* 11 (dark ground), 170 ~ L* 70 (bright ground)
    for grey, pol in ((30, "light"), (170, "dark")):
        info = solve(grey, pol, 0)
        assert info["polarity"] == pol and "ground_gap" not in info and info["ground_match"]
    for grey, pol in ((170, "light"), (30, "dark")):
        gap = solve(grey, pol, 0)
        assert gap["polarity"] == pol and gap["ground_gap"] == gap["ground_l"]
        info = solve(grey, pol, None)                                       # no preference: solved as drawn
        assert info["polarity"] == pol and not info["ground_match"] and "ground_gap" not in info
        assert (info["target_d_lab"][0] < 0) == (pol == "dark")


def test_a_slot_keeps_its_polarity_draw_and_ground_count_through_the_reserve(cache, corpus, monkeypatch):
    """Every candidate of a positive slot -- in its scene and on the reserve's fresh scenes -- gets the slot's ONE
    polarity draw and one ground-miss counter: the emitted mix is the drawn mix (G1 brighter share)."""
    _lenient_core(monkeypatch)
    gen = _gen(cache, corpus, negative_fraction=0.0)
    real = gen._positive
    seen = []

    def spy(rng, scene, u_pol, debug, last=False, **kw):
        seen.append((u_pol, id(kw.get("ground_strict"))))
        if len(seen) <= C.POSITIVE_ATTEMPTS + 2:
            return gen._reject("test")
        return real(rng, scene, u_pol, debug, **kw)
    gen._positive = spy
    for idx in range(8):  # round 5: the first slot whose reserve passes (a real plume can leave a slot empty)
        seen.clear()
        res = gen.sample(idx, fallback="reserve")
        if res is not None:
            break
    _img, _mask, meta = res
    assert meta["reserve_draws"] >= 3 and len(seen) == meta["candidates"]
    assert len({u for u, _g in seen}) == 1 and len({g for _u, g in seen}) == 1
    assert meta["colour_kind"] == C.tile_polarity(seen[0][0], meta["crop_upscale"])


def test_emitted_polarity_is_the_drawn_polarity(cache, corpus, monkeypatch):
    """With every bin's light share at 1 (0) every emitted positive is light (dark): no ground, reserve or
    contrast path changes a slot's polarity."""
    _lenient_core(monkeypatch)
    monkeypatch.setattr(C, "INSIDE_BOX_CAP", (0.08, 0.45))
    for share, want in ((1.0, "light"), (0.0, "dark")):
        monkeypatch.setattr(C, "TILE_LIGHT_SHARE", (share,) * (len(C.TILE_TARGET_EDGES) + 1))
        gen = _gen(cache, corpus, negative_fraction=0.0)
        kinds = [r[2]["colour_kind"] for r in (gen.sample(i, fallback="reserve") for i in range(6)) if r is not None]
        assert kinds and set(kinds) == {want}
        assert all(not r[2]["polarity_flipped"] for r in (gen.sample(i, fallback="reserve") for i in range(2)) if r)


def test_close_range_zoom_windows_keep_less_room():
    """G1 box_over_frame (round 4g P3c): a zoom window for a close-range box-share target keeps ZOOM_ROOM_CLOSE
    around the box (real close-range plumes sit beside its lower half), log-linear between ZOOM_CLOSE_SHARES, so a
    zoom can reach box shares the full room never allowed (~0.32)."""
    lo, hi = C.ZOOM_CLOSE_SHARES
    assert C.zoom_room_factors(None) == C.ZOOM_ROOM == C.zoom_room_factors(lo) == C.zoom_room_factors(0.01)
    assert C.zoom_room_factors(hi) == pytest.approx(C.ZOOM_ROOM_CLOSE) == C.zoom_room_factors(1.0)
    mid = C.zoom_room_factors(math.sqrt(lo * hi))
    assert all(min(a, b) < m < max(a, b) for a, b, m in zip(C.ZOOM_ROOM, C.ZOOM_ROOM_CLOSE, mid))
    shape, box = (480, 854), (300.0, 100.0, 280.0, 220.0)                     # a mid-range rear view
    z_far, z_close = C.zoom_cap(box, shape), C.zoom_cap(box, shape, 1.0)
    share = box[2] * box[3] / (shape[0] * shape[1])
    assert z_close > z_far and share * z_far ** 2 < 0.33 < share * z_close ** 2


def test_box_share_draw_keeps_the_real_mid_range_gap():
    """G1 box_over_frame (round 4g P3c): real plume vehicles are distant (a quarter under 1.7% of the frame) or near
    (from 14%), almost none between; BOX_SHARE_QUANTILES has a knot on each side of the gap, so the draws leave it
    nearly empty (log-linear between 0.0167 and 0.26 put ~12% of them in 0.03-0.14), and the median stays mid-range."""
    rng = np.random.default_rng(3)
    shares = np.array([C.draw_box_share(rng) for _ in range(20000)])
    assert float(((shares > 0.03) & (shares < 0.14)).mean()) < 0.06
    assert 0.18 <= float((shares < 0.0167).mean()) <= 0.26
    assert 0.20 <= float(np.median(shares)) <= 0.35
    ps = [p for p, _v in C.BOX_SHARE_QUANTILES]
    vs = [v for _p, v in C.BOX_SHARE_QUANTILES]
    assert ps == sorted(ps) and vs == sorted(vs) and ps[0] == 0.0 and ps[-1] == 1.0


def test_target_crop_scales_the_share_by_its_bins_gain(cache, corpus, monkeypatch):
    """G1 >50% share (round 4g P3c): the label core comes out smaller than the alpha body the window is placed on,
    the more so at high zoom -- the share target is scaled by its crop-upscale bin's TILE_SHARE_GAIN (rising past
    3x), never past 1 - TILE_CLEAN_MIN (clean context)."""
    g = C.TILE_SHARE_GAIN
    assert len(g) == len(C.TILE_TARGET_EDGES) + 1 and list(g) == sorted(g) and g[0] >= 1.0
    assert C.TILE_SHARE_MAX <= 1.0 - C.TILE_CLEAN_MIN
    gen = _gen(cache, corpus)
    seen = []

    def spy(body, wh, interior, rng, cover=None, **kw):
        seen.append(cover)
        return None
    monkeypatch.setattr(C, "coverage_center", spy)
    a = np.zeros((80, 120), np.float32)
    a[20:60, 10:110] = 0.6
    for up, share in ((2.0, 0.3), (4.0, 0.3), (8.0, 0.3), (12.0, 0.3), (12.0, 0.7)):
        seen.clear()
        out = gen._target_crop(np.random.default_rng(0), {"upscale": up, "aspect": 1.0}, a, (100, 100),
                               (110.0, 130.0), 40.0, (360, 640), (64, 64), share)
        assert out == "no_window" and len(seen) == 2
        t = min(share * g[C.tile_target_bin(up)], 1.0 - C.TILE_CLEAN_MIN)
        assert seen[0][0] == pytest.approx(t * (1.0 - C.TILE_SHARE_TOL))
        assert seen[1][0] == pytest.approx(t * (1.0 - 2.0 * C.TILE_SHARE_TOL))


# --- round 4g P3e: label by rule (ruling 11), artifact fixes, plume room by box share ------------------------ #
_NEVER = {"kind": "thresholds", "min": {"n_p90": 1e9}}


def _fixed_upscale(monkeypatch, lo, hi):
    monkeypatch.setattr(C, "CVER_UPSCALE_QUANTILES", ((0.0, lo), (1.0, hi)))


def _spy_positive(gen):
    real, log = gen._positive, []

    def spy(rng, scene, pol, debug, last=False, **kw):
        r = real(rng, scene, pol, debug, **kw)
        log.append(r)
        return r
    gen._positive = spy
    return log


def test_label_for_turns_the_core_to_ignore_and_keeps_the_clean_context():
    core = np.zeros((64, 64), bool)
    core[20:40, 20:40] = True
    alpha = np.zeros((64, 64), np.float32)
    alpha[14:46, 14:46] = 0.3
    acc = C.label_for(core, alpha, "rule_accept")
    ign = C.label_for(core, alpha, "ignore_fallback")
    assert (acc == C.MASK_SMOKE).any() and not (ign == C.MASK_SMOKE).any()
    assert np.array_equal(ign == C.MASK_IGNORE, acc > 0)          # the whole footprint, band included, is ignore
    assert np.array_equal(ign == 0, acc == 0) and (ign == 0).any()  # the clean context stays background
    with pytest.raises(ValueError):
        C.label_for(core, alpha, "reserve")


@pytest.mark.parametrize("variant", ["S", "R"])
def test_at_high_upscale_the_first_pass_is_kept_with_an_all_ignore_footprint(cache, corpus, monkeypatch, variant):
    """Ruling 11 (kept by ruling 58 for both variants): at U_IGNORE and up the first structural pass is emitted and
    its whole smoke footprint is ignore (100), the clean context 0 (round 4g P3m: label_mode ``ignore_upscale``;
    4.4.x reached it through a rejecting rule, now through the upscale alone).  Round 4g P3n (ruling 67): in S only --
    R keeps its core 255 there (label_mode ``core``)."""
    _lenient_core(monkeypatch)
    _fixed_upscale(monkeypatch, 3.0, 3.2)
    monkeypatch.setattr(C, "U_IGNORE", 2.5)        # the fixture's small frames give c_ver tiles of ~3x at most
    gen = _gen(cache, corpus, negative_fraction=0.0, cver_share=1.0, label_variant=variant)
    log = _spy_positive(gen)
    seen = 0
    for i in range(6):
        log.clear()
        res = gen.sample(i, fallback="none")
        if res is None:
            continue
        _img, mask, meta = res
        if meta["crop_upscale"] < C.U_IGNORE:
            continue
        seen += 1
        assert log[-1] is not None and all(r is None for r in log[:-1])  # the first structural pass, no search
        want = "ignore_upscale" if variant == "S" else "core"
        assert meta["label_mode"] == want and meta["features"]["label_mode"] == want
        assert meta["label_modes"] == {"S": "ignore_upscale", "R": "core"}
        assert (mask == C.MASK_SMOKE).any() == (variant == "R")
        assert (mask == C.MASK_IGNORE).any() and (mask == 0).any()
        assert not meta.get("reserve_draws") and meta["label_variant"] == variant
    assert seen >= 2


def test_below_u_ignore_the_first_pass_is_the_positive_and_the_reserve_is_not_drawn(cache, corpus, monkeypatch):
    """Round 4g P3m (ruling 58; replaces 4.4.x's "an exhausted slot falls back to ignore", whose search for a
    rule-accepted candidate is retired): below U_IGNORE a slot's first structural pass is its positive, with its
    R core (255) -- the reserve is never drawn for a slot that has one."""
    _lenient_core(monkeypatch)
    _fixed_upscale(monkeypatch, 2.0, 2.4)
    monkeypatch.setattr(C, "U_IGNORE", 50.0)       # every tile below it
    gen = _gen(cache, corpus, negative_fraction=0.0, cver_share=1.0, label_variant="R")
    log = _spy_positive(gen)
    called = []
    real_reserve = gen._reserve_positive
    gen._reserve_positive = lambda *a, **k: called.append(1) or real_reserve(*a, **k)
    seen = 0
    for i in range(6):
        log.clear()
        called.clear()
        res = gen.sample(i, fallback="reserve")
        passes = [r for r in log[:C.POSITIVE_ATTEMPTS] if r is not None]
        if not passes:
            continue                               # no structural pass in the slot: the reserve's turn
        seen += 1
        _img, mask, meta = res
        assert not called and not meta.get("reserve_draws")
        assert log[-1] is passes[0] and meta["candidates"] == len(log) and meta is passes[0][2]
        assert meta["label_mode"] == "core" and (mask == C.MASK_SMOKE).any()
    assert seen >= 2


def test_a_tile_keeps_its_smoke_core_and_the_label_variant_and_mode_are_recorded(cache, corpus, monkeypatch):
    """Ruling 11 / round 4g P3m (ruling 58): an R tile keeps its 255 core; label_variant, label_mode and the S core's
    area are in the meta, the features and the render's rows (ROW_META); the retired rule's reason is not."""
    from mlcore.training import composite_render as R
    _lenient_core(monkeypatch)
    gen = _gen(cache, corpus, negative_fraction=0.0)
    modes = []
    # round 5: a real plume's window never anchors inside its source's box, so on this fixture a slot and its reserve
    # can come up empty (None); the first four that do not
    results = [r for r in (gen.sample(i, fallback="reserve") for i in range(12)) if r is not None][:4]
    assert len(results) == 4
    for res in results:
        _img, mask, meta = res
        modes.append(meta["label_mode"])
        assert meta["label_mode"] == meta["features"]["label_mode"] == "core" and "rule_why" not in meta
        assert meta["label_variant"] == meta["features"]["label_variant"] == "R"
        assert 0.0 <= meta["s_core_area"] <= meta["features"]["core_share"] + 1e-5
        assert (mask == C.MASK_SMOKE).any()
    assert set(modes) == {"core"} and set(C.LABEL_MODES) == {"core", "ignore_upscale", "ignore_no_s_core"}
    assert {"label_mode", "label_variant", "s_core_area"} <= set(R.ROW_META) and "rule_why" not in R.ROW_META


def test_turbulence_has_no_popcorn_octaves():
    """Round 4g P3e (cotton-ball puffs, speckle): no octave finer than TURBULENCE_MIN_PX -- the log-modulation of a
    flat matte has little energy under a 1.5 px blur (it had 2.5x as much with the 1.2 / 2.2 px octaves)."""
    assert C.TURBULENCE_FINE_PX == () and C.TURBULENCE_MIN_PX >= 2.0 and C.TURBULENCE_AMP[1] <= 0.7

    def fine():
        out = []
        for s in range(6):
            a = np.full((120, 120), 0.5, np.float32)
            m = np.log(C.apply_turbulence(a, np.random.default_rng(s)) / 0.5)
            out.append(float((m - cv2.GaussianBlur(m, (0, 0), 1.5)).std()))
        return float(np.median(out))
    now = fine()
    assert now < 0.06
    import unittest.mock as um
    with um.patch.multiple(C, TURBULENCE_FINE_PX=(1.2, 2.2), TURBULENCE_MIN_PX=1.2, TURBULENCE_AMP=(0.4, 0.9)):
        assert fine() > 2.0 * now


def test_smoke_chroma_is_near_neutral_at_both_ends_of_lightness():
    """Round 4g P3e: near-black and near-white smoke get a quarter of the tint range; mid-grey the full range."""
    assert C.smoke_chroma_scale(5.0) == pytest.approx(C.SMOKE_CHROMA_MIN_SCALE)
    assert C.smoke_chroma_scale(99.0) == pytest.approx(C.SMOKE_CHROMA_MIN_SCALE)
    assert C.smoke_chroma_scale(55.0) == pytest.approx(1.0)
    assert C.smoke_chroma_scale(85.0) == pytest.approx(0.5)
    assert C.smoke_chroma_scale(85.0) < C.smoke_chroma_scale(70.0)


def test_a_dark_frame_line_is_replaced_by_the_picture_never_black():
    """Round 4g P3e (cal782 c_227): a thin dark line along a photo's edge is replaced by the first clean line inside
    it; a frame that is dark to its edge is kept as it is."""
    img = np.full((200, 300, 3), 120, np.uint8)
    img[:, :, 0] = np.arange(300, dtype=np.uint8)[None, :] // 3 + 60
    bad = img.copy()
    bad[-1] = 8
    bad[-2] = 70
    bad[:, 0] = 10
    out = C.repair_dark_border(bad)
    assert out is not bad and np.array_equal(out[-1], out[-3]) and np.array_equal(out[-2], out[-3])
    assert np.array_equal(out[:, 0], out[:, 1]) and np.array_equal(out[3:-3, 3:-3], bad[3:-3, 3:-3])
    assert out[-1].mean() > 60
    assert C.repair_dark_border(img) is img
    night = np.full((200, 300, 3), 12, np.uint8)
    assert C.repair_dark_border(night) is night
    deep = img.copy()
    deep[-30:] = 5                                                  # dark well inside: content, kept
    assert C.repair_dark_border(deep) is deep


def test_dark_plumes_are_never_drawn_on_a_cast_shadow(cache, corpus, monkeypatch):
    """Round 4g P3e (cal782 c_111 / c_139: the label on the car's shadow): a darker-than-ground veil over a cast
    shadow is the shadow's own cue -- only light plumes are put on one (POSITIVE_ON_SHADOW_FRACTION)."""
    _lenient_core(monkeypatch)
    monkeypatch.setattr(C, "CAST_SHADOWS", True)  # round 4g P3l: off by default (its own test); the rule still holds
    monkeypatch.setattr(C, "POSITIVE_ON_SHADOW_FRACTION", 1.0)
    monkeypatch.setattr(C, "POSITIVE_DISTRACTOR_FRACTION", 0.0)
    for share, want in ((0.0, False), (1.0, True)):
        monkeypatch.setattr(C, "TILE_LIGHT_SHARE", (share,) * (len(C.TILE_TARGET_EDGES) + 1))
        gen = _gen(cache, corpus, negative_fraction=0.0)
        metas = [r[2] for r in (gen.sample(i, fallback="reserve") for i in range(5)) if r is not None]
        assert metas
        on = [bool(m.get("on_cast_shadow")) for m in metas if not m.get("stack")]
        assert (any(on) if want else not any(on))


def test_steep_stripes_are_ribbons_and_level_trails_are_not():
    """Round 4g P3e (cal782 c_233): a dense matte aimed down the frame is held to PLUME_MAX_ELONGATION_STEEP, one
    along the road to PLUME_MAX_ELONGATION."""
    box = (100.0, 100.0, 100.0, 80.0)
    level = np.zeros((120, 260), np.float32)
    cv2.ellipse(level, (130, 60), (110, 22), 0, 0, 360, 0.6, -1)          # 5:1, horizontal
    assert C.plume_body_problem(level, (60, 150), (70.0, 210.0), box) is None
    steep = np.zeros((260, 260), np.float32)
    cv2.ellipse(steep, (130, 130), (110, 22), 50, 0, 360, 0.6, -1)        # 5:1, 50 degrees down
    assert C.plume_body_problem(steep, (60, 150), (122.0, 197.0), box) == "ribbon"
    wide = np.zeros((260, 260), np.float32)
    cv2.ellipse(wide, (130, 130), (80, 40), 50, 0, 360, 0.6, -1)          # 2:1, steep: a plume
    assert C.plume_body_problem(wide, (60, 150), (140.0, 230.0), box) is None


def test_a_faint_wing_touching_a_rider_is_rejected():
    """Round 4g P3e (cal782 c_286): the person box is padded by PERSON_PAD; a faint wing over 1% of it is "people"."""
    box = (100.0, 100.0, 100.0, 80.0)
    person = (330.0, 140.0, 40.0, 80.0)                           # padded: x 320-380 (0.10: 326-374)
    a = np.zeros((50, 224), np.float32)
    a[:, :120] = 0.4
    a[15:40, 120:] = 0.05                                          # a faint wing reaching x = 324
    assert C.placement_problem(a, (100, 170), box, stack=False, people=[person]) == "people"
    assert C.placement_problem(a[:, :200], (100, 170), box, stack=False, people=[person]) is None
    import unittest.mock as um
    with um.patch.multiple(C, PERSON_PAD=0.10, PEOPLE_MAX_SHARE=0.03):  # the round-4g limits let it through
        assert C.placement_problem(a, (100, 170), box, stack=False, people=[person]) is None


def test_plume_room_follows_the_box_share():
    """Ruling 9 (round 4g P3e): distant sources get more side reach, extent and vertical room than close ones;
    without the frame size the fixed round-4g values hold."""
    far, near = C.plume_spread_knots(0.004), C.plume_spread_knots(0.3)
    # more reach, extent, depth; a top at least as high (round 4g P3i: the rise top is 0.10 at every share)
    assert all(far[k] >= near[k] for k in (0, 1, 2, 4)) and far[3] <= near[3]
    assert C.plume_spread_knots(None) == (C.REAR_SIDE_REACH, C.PLUME_MAX_EXTENT[0], C.PLUME_MAX_EXTENT[1],
                                          C.PLUME_RISE_TOP, C.PLUME_BELOW_MAX)
    box = (300.0, 200.0, 20.0, 16.0)                               # 0.13% of a 400 x 640 frame: distant
    wide = np.full((10, 50), 0.5, np.float32)                     # 1.5 box widths past the box's right side
    assert C.placement_problem(wide, (300, 214), box, stack=False, rear=True, frame_hw=(400, 640)) is None
    assert C.placement_problem(wide, (300, 214), box, stack=False, rear=True) == "side"
    low = np.full((26, 20), 0.5, np.float32)                       # down to 1.75 box heights under the box bottom
    assert C.placement_problem(low, (300, 214), box, stack=False, frame_hw=(400, 640)) is None
    assert C.placement_problem(low, (300, 214), box, stack=False) == "reach"


def test_the_reserve_keeps_the_slots_box_share(cache, corpus, monkeypatch):
    """Ruling 9 (round 4g P3e): the reserve's first RESERVE_KEEP_DRAWS keep the slot's box-share target too -- the
    hard (distant) sources are no longer traded for easy ones."""
    _lenient_core(monkeypatch)
    gen = _gen(cache, corpus, negative_fraction=0.0)
    real, scenes = gen._positive, []

    def spy(rng, scene, u_pol, debug, last=False, **kw):
        scenes.append(dict(scene))
        if len(scenes) <= C.POSITIVE_ATTEMPTS + 2:
            return gen._reject("test")
        return real(rng, scene, u_pol, debug, **kw)
    gen._positive = spy
    for idx in range(8):  # round 5: the first slot whose reserve passes (a real plume can leave a slot empty)
        scenes.clear()
        res = gen.sample(idx, fallback="reserve")
        if res is not None:
            break
    _img, _mask, meta = res
    assert meta["reserve_draws"] >= 3
    assert {"box_share_target", "bin"} <= set(C.RESERVE_KEEP_KEYS)
    slot = scenes[0]
    # the first RESERVE_KEEP_DRAWS keep it all (later draws keep the mode and box share, P3h); 4.3.2 can need more draws
    # than that on this fixture before a candidate passes
    kept = scenes[C.POSITIVE_ATTEMPTS:C.POSITIVE_ATTEMPTS + C.RESERVE_KEEP_DRAWS]
    assert len(kept) >= 2
    for sc in kept:
        assert all(sc[k] == slot[k] for k in C.RESERVE_KEEP_KEYS)
    late = scenes[C.POSITIVE_ATTEMPTS + C.RESERVE_KEEP_DRAWS:C.POSITIVE_ATTEMPTS + C.RESERVE_FREE_DRAWS]
    for sc in late:  # P3h: the later draws keep the box share too ...
        assert all(sc[k] == slot[k] for k in C.RESERVE_LATE_KEEP_KEYS)
    for sc in scenes[C.POSITIVE_ATTEMPTS + C.RESERVE_FREE_DRAWS:]:  # ... and the last ones the mode only
        assert sc["mode"] == slot["mode"]
    assert set(C.RESERVE_LATE_KEEP_KEYS) == {"mode", "box_share_target", "bin"}
    assert C.RESERVE_KEEP_DRAWS < C.RESERVE_FREE_DRAWS < C.RESERVE_DRAWS


def test_a_c_ver_tile_never_reaches_past_the_ego_line():
    """Round 4g P3e (cal782 c_048 / c_061): the faint plume keeps EGO_CLEARANCE clear of the ego line and a c_ver
    tile reaches at most EGO_CROP_SLACK of its height past it."""
    assert 0.0 < C.EGO_CLEARANCE <= 0.05 and 0.0 <= C.EGO_CROP_SLACK <= 0.1



def _column_rows(body, col):
    rows = np.flatnonzero(body[:, col])
    return rows


def test_plume_envelope_is_one_widening_rising_body_without_holes():
    """Round 4g P3g (ruling 16, generator 4.3.2): the envelope is one connected body without holes (the billow
    never splits it), its visible height grows along the drift (width from widening, not thinning), its far end
    rises above the source, and the cross-section is lopsided upward (PLUME_CONE_ASYM)."""
    ox, oy, length = 160.0, 300.0, 320.0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        env = C.plume_envelope((480, 640), (ox, oy), (1.0, 0.0), length, 4.0, 48.0, 50.0, 0.9, 0.35, 0.40, rng,
                               order=1.1, asym=C.PLUME_CONE_ASYM)
        assert env is not None
        dens, (x0, y0, _x1, _y1), sp = env
        assert float(dens.max()) <= 1.0 + 1e-5
        alpha = 1.0 - np.exp(-C.depth_scale(dens, 0.64) * dens)          # the visible plume at a real alpha p95
        body = (alpha >= C.LABEL_MIN_ALPHA).astype(np.uint8)
        n, _lab = cv2.connectedComponents(body, connectivity=8)
        assert n == 2                                                   # the background and one body
        n_bg, _ = cv2.connectedComponents(np.pad(1 - body, 1, constant_values=1), connectivity=4)
        assert n_bg == 2                                                # no holes: all background reaches the border
        near_c, far_c = (int((ox + f * length - x0) * sp) for f in (0.15, 0.85))
        near, far = _column_rows(body, near_c), _column_rows(body, far_c)
        assert len(near) and len(far) and len(far) > 1.8 * len(near)    # the cone widens
        far_mid = y0 + (0.5 * (far[0] + far[-1]) + 0.5) / sp
        assert far_mid < oy - 0.2 * 50.0                                # ... and rises (buoyancy)
    # lopsided upward (no billow, so the centre line is exact): more of the far section above it than below
    dens, (x0, y0, _x1, _y1), sp = C.plume_envelope((480, 640), (ox, oy), (1.0, 0.0), length, 4.0, 48.0, 50.0, 0.9,
                                                     0.35, 0.0, np.random.default_rng(0), asym=C.PLUME_CONE_ASYM)
    far = np.flatnonzero(dens[:, int((ox + 0.85 * length - x0) * sp)] >= 0.02)
    centre = (oy - 50.0 * 0.85 ** 1.5 - y0) * sp - 0.5
    assert centre - far[0] > 1.3 * (far[-1] - centre)
    # straight down the frame there is no "up" across the drift: no lopsidedness
    full = []
    for asym in (C.PLUME_CONE_ASYM, 0.0):
        prox, win, _sp = C.plume_envelope((480, 640), (320.0, 100.0), (0.0, 1.0), 300.0, 4.0, 40.0, 0.0, 0.9, 0.35,
                                          0.0, np.random.default_rng(0), asym=asym)
        d, (fx, fy) = C.envelope_window(prox, win)
        f = np.zeros((480, 640), np.float32)
        f[fy:fy + d.shape[0], fx:fx + d.shape[1]] = d
        full.append(f)
    assert float(np.abs(full[0] - full[1]).max()) < 0.05


def test_envelope_fit_keeps_the_cone_spread():
    """Round 4g P3g pre-check: a cone widens at least PLUME_CONE_SPREAD_MIN-fold (never a tube of even thickness);
    a squeezed one starts thinner, down to PLUME_CONE_SOURCE_SHRINK of its drawn source (never a worm)."""
    assert C.PLUME_CONE_SPREAD_MIN >= 2.0 and 0.0 < C.PLUME_CONE_SOURCE_SHRINK < 1.0
    assert 0.0 < C.PLUME_CONE_ASYM < 0.5
    assert C.PLUME_CONE_RISE[0] > 0.0 and C.PLUME_CONE_DECAY[0] > 0.0  # it rises; it thins as it spreads


def test_turbulence_and_texture_hold_a_floor_inside_the_envelope():
    """Round 4g P3g (ruling 16, (b)): the modulation of the envelope is clipped to ENVELOPE_MOD_CLIP -- it can thin
    the smoke, never cut it into islands -- at low amplitude."""
    lo, hi = C.ENVELOPE_MOD_CLIP
    assert 0.5 <= lo < 1.0 < hi
    assert max(C.ENVELOPE_TURB_AMP) <= 0.3 and max(C.ENVELOPE_TURB_AMP_LIGHT) <= 0.3


class _FakeGen:
    pass


def _fake_cells(n_thin=12, n_wide=300):
    nb = len(C.BOX_SHARE_BIN_EDGES) - 1
    g = _FakeGen()
    g._pools = {"pos:cver": [None] * nb, "pos:cver:nearest": [5 if b < 10 else 15 for b in range(nb)]}
    g.backgrounds = [{"shape": (360, 640), "dataset": "a" if k < 2 else "b", "group": f"g{k}"}
                     for k in range(n_wide + n_thin)]
    g._pools["pos:cver"][5] = {"names": ["a", "b"], "frames": [np.arange(0, 2), np.arange(2, n_wide)]}
    g._pools["pos:cver"][15] = {"names": ["b"], "frames": [np.arange(n_wide, n_wide + n_thin)]}
    g._cell_demand = {("pos:cver", 5): 0.5, ("pos:cver", 15): 0.5}
    return g


def test_frame_cap_flattens_each_cells_frames_and_spills_a_thin_cell():
    """Round 4g P3g (ruling 17): within a cell the frames are weighted by their dataset's frame count
    (FRAME_COUNT_REF) and each frame's expected share of the positives is capped (FRAME_CAP_SHARE x
    FRAME_CAP_MARGIN); a cell with too few frames for its demand spills up to FRAME_SPILL_MAX of its scenes to
    the cell below."""
    g = _fake_cells()
    C.CompositeGenerator._flatten_frames(g, {"a": 1.0, "b": 1.0}, 1.0)
    cap = C.FRAME_CAP_SHARE * C.FRAME_CAP_MARGIN
    frs, q = g._frame_p[("pos:cver", 5)]
    assert abs(float(q.sum()) - 1.0) < 1e-9
    s_c, tb = g._spill[("pos:cver", 15)]
    assert 0.0 < s_c <= C.FRAME_SPILL_MAX + 1e-9 and g._pools["pos:cver:nearest"][tb] == 5
    dem5 = 0.5 + 0.5 * s_c
    assert float((dem5 * q).max()) <= cap * 1.01                       # the 2-frame dataset no longer dominates
    assert g.frame_cap["cap"] == round(cap, 4)
    # a wide cell alone needs no spill and holds every frame under the cap
    g2 = _fake_cells(n_thin=300)
    C.CompositeGenerator._flatten_frames(g2, {"a": 1.0, "b": 1.0}, 1.0)
    assert not g2._spill and g2.frame_cap["expected_max_share"] <= cap * 1.01
    # the spill moves that share of the scenes into the top third of the target bin
    rng = np.random.default_rng(0)
    edges = C.BOX_SHARE_BIN_EDGES
    moved = 0
    for _ in range(400):
        share, b = C.CompositeGenerator._spill_scene(g, rng, "pos:cver", 0.4, 15)
        if b != 15:
            moved += 1
            assert b == tb and edges[tb] ** (1 / 3) * edges[tb + 1] ** (2 / 3) <= share * 1.0001 and share <= edges[tb + 1]
    assert abs(moved / 400.0 - s_c) < 0.08


def test_dark_smoke_is_never_bluer_than_its_ground(cache, corpus):
    """Round 4g P3g (cal783 c_288 / c_299 "bluish tint"; pre-check blue / teal liquid): a dark plume's own b* is
    at least min(its ring's b*, 0) - DARK_TINT_SLACK."""
    gen = _gen(cache, corpus)
    rng = np.random.default_rng(5)
    a = _blob_alpha(60, 60, rng, peak=0.6)
    c = np.full((60, 60, 3), 128, np.uint8)
    for bgr in ((70, 40, 35), (60, 60, 60), (150, 120, 110), (40, 45, 70)):  # bluish dark / grey / bluish / warm
        ground = np.clip(rng.normal(0, 3, (140, 140, 3)) + np.array(bgr, np.float64), 0, 255).astype(np.uint8)
        for u in (0.2, 0.9):
            _col, _a, info = gen._colour(np.random.default_rng(1), ground, a, c, (40, 40), "dark", None, u_contrast=u)
            floor = min(info["ring_lab"][2], 0.0) - C.DARK_TINT_SLACK
            assert info["smoke_b_floor"] is not None and abs(info["smoke_b_floor"] - floor) < 0.2
            assert info["smoke_lab"][2] >= floor - 0.15


def test_shoulder_profile_is_crisp_where_crisp_and_gaussian_elsewhere():
    """Round 4g P3h (ruling 20): the cross-section is the cone's Gaussian, cut to zero over a narrow band past its
    shoulder ``u_c`` where the outline is crisp, and the crispness varies along the outline (a field driven by the
    billows): parts of the edge are crisp, parts are soft, the body one."""
    u = np.linspace(-4.0, 4.0, 801).astype(np.float32)
    gauss = np.exp(-0.5 * u * u)
    u_c, wu = 1.8, np.full_like(u, 0.1)
    soft = C.envelope_profile(u, 1.0, np.zeros_like(u), wu, u_c)
    crisp = C.envelope_profile(u, 1.0, np.ones_like(u), wu, u_c)
    assert np.allclose(soft, gauss, atol=1e-6)                                   # not crisp: the Gaussian
    inside, outside = np.abs(u) <= u_c - 0.05, np.abs(u) >= u_c + 0.05
    assert np.allclose(crisp[inside], gauss[inside], atol=1e-6)                  # crisp: the same body ...
    assert float(crisp[outside].max()) == 0.0                                    # ... cut past the shoulder
    assert float(np.exp(-0.5 * (u_c - 0.05) ** 2)) > 0.15                        # at a visible density
    # the envelope: crispness varies along the outline, the cut is about PLUME_SHOULDER_W_PX frame px wide
    lo, hi = C.PLUME_SHOULDER_U
    assert 1.0 < lo <= hi < 3.0 and 0.0 < C.PLUME_SHOULDER_W_PX <= 2.0
    shares = []
    for seed in range(4):
        out = {}
        env = C.plume_envelope((480, 640), (160.0, 300.0), (1.0, 0.0), 320.0, 4.0, 48.0, 50.0, 0.9, 0.35, 0.40,
                               np.random.default_rng(seed), asym=C.PLUME_CONE_ASYM,
                               shoulder=(1.8, C.PLUME_SHOULDER_W, 0.5), out=out)
        assert env is not None and out.get("crisp") is not None
        dens, crisp_map, (x0, y0) = C.envelope_frame(out, env[1])
        assert dens.shape == crisp_map.shape and float(dens.max()) <= 1.0 + 1e-5
        uu = cv2.resize(out["u"], dens.shape[::-1], interpolation=cv2.INTER_LINEAR)
        band = (np.abs(np.abs(uu) - 1.8) < 0.3) & (cv2.resize(out["base"], dens.shape[::-1]) > 0.05)
        c = crisp_map[band]
        shares.append((float((c > 0.8).mean()), float((c < 0.2).mean())))
    assert all(a > 0.05 and b > 0.05 for a, b in shares), shares                  # crisp and soft parts both


def test_frame_cap_pass_keeps_each_frames_first_positives():
    """Round 4g P3h (ruling 21): each frame keeps its first max(1, floor(2% x n)) positives by index; the rest go
    back to be rendered with the frames at the cap closed."""
    rows = [(i, "a") for i in range(0, 20)] + [(i, "b") for i in range(20, 23)] + [(100 + i, f"f{i}") for i in range(277)]
    over, closed, cap = C.frame_cap_pass(rows, 300)
    assert cap == 6 and over == list(range(6, 20)) and closed == {"a"}
    over2, closed2, cap2 = C.frame_cap_pass([(3, "x"), (1, "x"), (2, "y")], 10)
    assert cap2 == 1 and over2 == [3] and closed2 == {"x", "y"}


def test_closed_frames_are_never_drawn_for_a_positive_including_the_reserve(cache, corpus, monkeypatch):
    """Round 4g P3h (ruling 21): every vehicle draw of a positive -- the slot walk, the later tries and the
    reserve's (one choke point, _vehicle_draw) -- skips the frames the render's cap has closed; a cell with none
    open gives its candidate up; sample(exclude_frames=...) never emits on a closed frame."""
    _lenient_core(monkeypatch)
    gen = _gen(cache, corpus, negative_fraction=0.0)
    key = next(k for k, v in gen._frame_p.items() if len(v[0]) >= 2)
    frs = [int(f) for f in gen._frame_p[key][0].tolist()]
    pool, c_idx = key
    b = next(bb for bb in range(len(C.BOX_SHARE_BIN_EDGES) - 1) if gen._pools[pool + ":nearest"][bb] == c_idx)
    rng = np.random.default_rng(0)
    gen._exclude = frozenset(frs[1:])
    for _ in range(30):                                           # the reserve / later-try path: random over the cell
        scene = {"mode": pool.split(":")[1], "bin": b}
        assert gen._vehicle_draw(rng, scene)[0] == frs[0] and not scene["frame_capped"]
    gen._exclude = frozenset(frs)
    scene = {"mode": pool.split(":")[1], "bin": b}
    gen._vehicle_draw(rng, scene)
    assert scene["frame_capped"]                                  # every frame closed: the candidate is given up
    gen._exclude = frozenset()
    seen = {}
    for i in range(6):
        res = gen.sample(i, fallback="reserve")
        if res is not None:
            seen[i] = res[2]["background"]
    assert seen
    for i, bg in seen.items():
        res = gen.sample(i, fallback="reserve", exclude_frames=[bg])
        assert res is None or res[2]["background"] != bg
        assert gen._exclude == frozenset()                        # never left set after a sample
    i0, bg0 = next(iter(seen.items()))
    again = gen.sample(i0, fallback="reserve")                    # no exclusion: the same tile as before
    assert again is not None and again[2]["background"] == bg0


def test_rear_and_rear_three_quarter_plumes_may_overlap_the_lower_body():
    """Round 4g P3h (ruling 22), P3i (ruling 29): a rear / rear three-quarter source's plume may cover the bottom
    BODY_LINE_NEAR (60%) of its box (smoke between the camera and the car, veiling it); above it, and for side
    views or stacks, the body rule holds."""
    assert C.BODY_LINE < C.BODY_LINE_NEAR == 0.60
    assert set(C.NEAR_BODY_VIEW_LABELS) == {"r", "qL", "qR"}
    box = (100.0, 100.0, 100.0, 80.0)                             # body above y = 162.4 (BODY_LINE), 132 (NEAR)
    low = np.full((26, 60), 0.5, np.float32)
    xy = (120, 134)                                               # rows 134-159: within the bottom 60%
    assert C.placement_problem(low, xy, box, stack=False) == "body"
    assert C.placement_problem(low, xy, box, stack=False, body_line=C.BODY_LINE_NEAR) is None
    higher = np.full((26, 60), 0.5, np.float32)
    assert C.placement_problem(higher, (120, 122), box, stack=False, body_line=C.BODY_LINE_NEAR) == "body"
    # ... for rear sources only
    assert C.source_body_line("r", None, False) == C.BODY_LINE_NEAR
    assert C.source_body_line("L", "qL", False) == C.source_body_line("R", "qR", False) == C.BODY_LINE_NEAR
    assert C.source_body_line("L", "L", False) == C.source_body_line("R", None, False) == C.BODY_LINE
    assert C.source_body_line("r", None, True) == C.BODY_LINE


def test_rule_bound_never_rules_out_a_tile_the_rule_could_accept():
    """Round 4g P3h (ruling 23, the pre-score): could_accept(known) is False only when no value of the other
    features (within RULE_FEATURE_RANGES) passes the rule; unknown features never rule a candidate out."""
    spec = {"kind": "logistic", "bias": 0.76, "threshold": 0.88,
            "features": [{"name": "crop_upscale", "weight": -1.37, "transform": "log", "center": 1.07, "scale": 0.76},
                         {"name": "core_border_share", "weight": -0.63, "transform": "none", "center": 0.21,
                          "scale": 0.12},
                         {"name": "core_over_foot", "weight": 0.90, "transform": "none", "center": 0.66,
                          "scale": 0.17}]}
    rule = C.generator_rule(spec)
    assert rule.could_accept({"crop_upscale": 1.2}) and not rule.could_accept({"crop_upscale": 9.0})
    rng = np.random.default_rng(0)
    for up in np.exp(rng.uniform(math.log(0.8), math.log(12.0), 60)):
        best = rule.accept({"crop_upscale": float(up), "core_border_share": 0.0, "core_over_foot": 1.0,
                            "core_share": 0.5})
        assert rule.could_accept({"crop_upscale": float(up)}) == best
        for _ in range(5):
            f = {"crop_upscale": float(up), "core_border_share": float(rng.random()),
                 "core_over_foot": float(rng.random()), "core_share": float(rng.uniform(0.02, 1.0))}
            assert not rule.accept(f) or rule.could_accept({"crop_upscale": float(up)})
    assert C.VisibilityRule({"kind": "logistic", "bias": 0.0, "threshold": 0.9,
                             "features": [{"name": "tile_de", "weight": 1.0}]}).could_accept({})
    assert not C.generator_rule(None).could_accept({"core_share": 0.0}) and C.generator_rule(None).could_accept({})


def test_the_ground_preference_never_loosens_past_its_limit():
    """Round 4g P3h: dark smoke never on a ring under TILE_GROUND_LIMIT's floor, light never over its ceiling,
    however many plumes of the slot were re-placed for their ground."""
    for up, hi in ((2.0, 0), (5.0, 1)):
        floor, ceil = C.TILE_GROUND_LIMIT[0][hi], C.TILE_GROUND_LIMIT[1][hi]
        assert not C.ground_preferred("dark", floor - 0.5, up, misses=1000)
        assert C.ground_preferred("dark", floor + 0.5, up, misses=1000)
        assert not C.ground_preferred("light", ceil + 0.5, up, misses=1000)
        assert C.ground_preferred("light", ceil - 0.5, up, misses=1000)
        assert C.ground_preferred("dark", C.TILE_GROUND_DARK_ABOVE[hi], up) and C.ground_preferred(
            "light", C.TILE_GROUND_LIGHT_BELOW[hi] - 0.5, up)


def test_the_render_caps_each_frame_and_resumes_a_capped_tile_as_made(cache, corpus, tmp_path, monkeypatch):
    """Round 4g P3h (ruling 21): after the render's cap passes no frame holds more than its cap of the positives
    (reserve tiles included); a re-rendered row records the frames it excluded, counts once in the run, and a lost
    capped tile renders again byte-identical with those frames excluded."""
    from collections import Counter

    from mlcore.training import composite_render as R

    _fixture_inside_caps(monkeypatch)  # P3i: one worker renders in-process, so the fixture's caps apply
    kw = dict(data_root=corpus, size=TILE, shard_size=4)
    # Round 4g P3k (ruling 42): the precondition -- a render whose cap re-renders a tile for its frame -- searched
    # over the render's seed (a fixed seed's 8 tiles hold one only as the random stream happens to fall: P3j's
    # close-range draw took it away from seed 11); every render tried keeps the cap
    capped: list[int] = []
    for seed in range(11, 11 + CAP_TEST_SEEDS):
        out = tmp_path / f"cap{seed}"
        run = R.render(cache, "train", seed, out, n=8, workers=1, **kw)
        rows = R.read_rows(out)
        assert run["rendered"] + run["skipped"] == 8 and run["frame_cap"]["over_left"] == 0
        pos = [(i, r["meta"]["background"]) for i, r in rows.items() if not r.get("skipped") and r["kind"] == "positive"]
        over, _closed, cap = C.frame_cap_pass(pos, len(pos))
        assert not over and max(Counter(k for _, k in pos).values()) <= cap
        capped = [i for i, r in rows.items() if r.get("cap_pass") and not r.get("skipped")]
        if capped:
            break
    assert capped, f"no fixture render of seeds 11..{10 + CAP_TEST_SEEDS} re-renders a tile for its frame"
    assert run["frame_cap"]["rendered"] + run["frame_cap"]["skipped"] >= len(capped)
    for i in capped:
        assert rows[i]["meta"]["background"] not in rows[i]["exclude_frames"]
    victim = capped[0]
    assert R._resume_task(rows, victim) == (victim, rows[victim]["exclude_frames"], rows[victim]["cap_pass"])
    before = (out / rows[victim]["tile"]).read_bytes()
    (out / rows[victim]["tile"]).unlink()
    again = R.render(cache, "train", seed, out, n=8, workers=1, **kw)
    assert again["rendered"] == 1 and (out / rows[victim]["tile"]).read_bytes() == before
    assert R.read_rows(out)[victim]["exclude_frames"] == rows[victim]["exclude_frames"]


# --------------------------------------------------------------------------- #
# Round 4g P3i (ruling 27): the physically based plume density, generator 4.4.0
# --------------------------------------------------------------------------- #

def test_plume_sim_library_is_deterministic_from_its_seed(tmp_path):
    """Round 4g P3i (ruling 27): a sim's parameters and snapshots follow from (library seed, sim index) alone -- a
    rebuild is bit-identical (index rows with each snapshot's SHA256), another seed differs; the library records
    its seed.  The generator records the snapshot it drew (meta ``sim``) and redraws the same one for the same
    seed and index."""
    p1 = PS.draw_sim_params(np.random.default_rng(PS.sim_seed(5, 1)))
    assert p1 == PS.draw_sim_params(np.random.default_rng(PS.sim_seed(5, 1)))
    assert p1 != PS.draw_sim_params(np.random.default_rng(PS.sim_seed(5, 2)))
    man = PS.build_library(tmp_path / "a", 1, seed=5, workers=1)
    PS.build_library(tmp_path / "b", 1, seed=5, workers=1)
    PS.build_library(tmp_path / "c", 1, seed=6, workers=1)
    idx = {k: (tmp_path / k / PS.SIM_LIBRARY_DIR / "index.jsonl").read_text() for k in "abc"}
    assert idx["a"] == idx["b"] and idx["a"] != idx["c"] and man["seed"] == 5 and man["snapshots"] >= 1
    rows = [json.loads(line) for line in idx["a"].splitlines()]
    lib = PS.SimLibrary(tmp_path / "a")
    d = lib.load(rows[0])
    assert d.dtype == np.float32 and 0.0 <= float(d.min()) and float(d.max()) <= 1.0 and float(d.max()) > 0.5
    # a real element's fine texture is laid at one texture px per frame px (never enlarged)
    tex = np.random.default_rng(0).standard_normal((40, 50)).astype(np.float32)
    tw, _ = C.tile_texture(tex, (120, 90), np.random.default_rng(1))
    assert tw.shape == (120, 90) and np.isin(tw, tex).all()


def test_sim_snapshots_never_end_in_a_box_a_veil_or_a_chain():
    """Round 4g P3i: a snapshot is faded out towards the sim's sponge band (never cut there) and one whose smoke
    reaches into it is not used ("boxed"); the column density drops the snapshot's faint far field (no veil filling
    the stored crop) and is zero at the crop's edges; a thin chain of puffs measures under SIM_THICK_MIN, a billow
    over it."""
    grid, sponge = (120, 160), 14
    d, edge = C.sim_sponge_fade(np.ones((120, 160), np.float32), (0, 0, 160, 120), grid, sponge)
    assert edge == 1.0 and float(d[:sponge].max()) == 0.0 and float(d[:, -sponge:].max()) == 0.0
    inner = d[sponge + C.SIM_SPONGE_FADE:-(sponge + C.SIM_SPONGE_FADE), sponge + C.SIM_SPONGE_FADE:-(sponge + C.SIM_SPONGE_FADE)]
    assert np.allclose(inner, 1.0)
    col = d[60, :sponge + C.SIM_SPONGE_FADE + 1]
    assert np.all(np.diff(col) >= 0.0) and float(np.diff(col).max()) < 0.2   # a ramp, not a step
    _, edge = C.sim_sponge_fade(np.ones((40, 40), np.float32), (60, 40, 100, 80), grid, sponge)
    assert edge == 0.0                                    # smoke well inside the domain: usable
    yy, xx = np.mgrid[:80, :100]
    blob = np.exp(-((xx - 50.0) ** 2 + (yy - 40.0) ** 2) / (2 * 12.0 ** 2)).astype(np.float32)
    far = np.maximum(blob, 0.002).astype(np.float32)      # a faint far field over the whole crop
    out = C.sim_column_density(far, {"up": 30.0, "down": 30.0})
    assert max(float(out[0].max()), float(out[-1].max()), float(out[:, 0].max()), float(out[:, -1].max())) == 0.0
    assert float(out[5:10, 5:10].max()) == 0.0            # no veil where only the far field was
    assert float(out[40, 50]) > 0.9
    chain = np.zeros((60, 200), np.float32)
    for x0 in range(20, 180, 24):
        chain += np.exp(-((np.mgrid[:60, :200][1] - x0) ** 2 + (np.mgrid[:60, :200][0] - 30.0) ** 2) / 18.0)
    assert C.sim_thickness(chain) < C.SIM_THICK_MIN < C.sim_thickness(blob)


def test_generator_records_and_redraws_its_sim_snapshot(cache, corpus, monkeypatch):
    """Round 4g P3i: the same seed and index give the same sim snapshot and the same tile."""
    _sim_density(monkeypatch)  # round 5: a test of the 4.x sim density (generator 5.0.0 places real plumes)
    _lenient_core(monkeypatch)
    assert C.PLUME_DENSITY in ("sim", "hybrid")
    a, b = _gen(cache, corpus, seed=11), _gen(cache, corpus, seed=11)
    idx = [i for i in range(40) if a.kind_of(i, 0) == "positive"][:3]
    seen = 0
    for i in idx:
        ra, rb = a.sample(i, 0), b.sample(i, 0)
        assert (ra is None) == (rb is None)
        if ra is None:
            continue
        assert np.array_equal(ra[0], rb[0]) and np.array_equal(ra[1], rb[1])
        if ra[2].get("sim"):
            assert ra[2]["sim"]["id"] == rb[2]["sim"]["id"] and ra[2]["plume_density"] == C.PLUME_DENSITY
            seen += 1
    assert seen >= 1


def test_smoke_veils_the_background_by_beer_lambert():
    """Round 4g P3i (ruling 27): alpha = 1 - exp(-k rho); the background's texture shows through the smoke
    attenuated by its transmittance (in linear light, a little blurred by forward scattering) -- faintly even under
    the densest core (ALPHA_CAP)."""
    rho = np.linspace(0.0, 3.0, 50, dtype=np.float32)
    a = C.depth_alpha(rho, 1.0)
    assert np.allclose(a[a < C.ALPHA_CAP], (1.0 - np.exp(-rho))[a < C.ALPHA_CAP], atol=1e-6)
    assert float(a.max()) <= C.ALPHA_CAP
    xx = np.arange(160)
    stripes = np.where((xx // 8) % 2 == 0, 70, 170).astype(np.uint8)
    frame = np.repeat(np.repeat(stripes[None, :, None], 120, 0), 3, 2)
    grey = np.full((120, 160, 3), 128.0, np.float32)
    amp0 = float(C.to_linear(frame)[..., 1].std())
    for alpha in (0.3, 0.6, C.ALPHA_CAP):
        out = C.scatter_composite(frame, np.full((120, 160), alpha, np.float32), grey, (0, 0), sigma=1.0)
        amp = float(C.to_linear(out)[20:100, 20:140, 1].std())
        assert 0.5 * (1.0 - alpha) * amp0 < amp <= 1.05 * (1.0 - alpha) * amp0, (alpha, amp / amp0)


def test_the_plume_never_depends_on_the_crop_its_tile_takes(cache, corpus, monkeypatch):
    """Round 4g P3i (ruling 27): all structure is made at frame resolution before the camera stage -- the plume's
    density, shading, edge and colour draws are the same whichever crop (position and zoom) the tile takes; no
    crop-window texture remains (4.3.3's wisps).  Ruling 63 (round 4g P3m): a candidate re-placed for its tile's
    ground (P3c, a placement preference judged inside the tile, so by design crop-dependent) is not skipped
    silently -- whichever crop moved it, the move must be the ground rule's (its ring is not the preferred ground
    after the slot's misses), and a candidate that is not moved must be on its preferred ground."""
    _sim_density(monkeypatch)  # round 5: a test of the 4.x sim density (generator 5.0.0 places real plumes)
    for name in ("crop_texture", "crop_texture_field", "apply_crop_texture", "wisp_field", "crop_turbulence_amp"):
        assert not hasattr(C, name)
    _lenient_core(monkeypatch)
    monkeypatch.setattr(C, "POSITIVE_DISTRACTOR_FRACTION", 0.0)
    orig_crop, orig_colour = C.CompositeGenerator._target_crop, C.CompositeGenerator._colour
    orig_pref = C.ground_preferred
    pref_calls = []

    def preferred(polarity, ring_l, upscale, misses=0):
        out = orig_pref(polarity, ring_l, upscale, misses)
        pref_calls.append((polarity, float(ring_l), float(upscale), misses, out))
        return out
    monkeypatch.setattr(C, "ground_preferred", preferred)

    def run(variant, seed):
        calls = []

        def target_crop(self, rng, scene, a_eff, xy, origin, bh, hw, wh, share, **kw):
            crop = orig_crop(self, rng, scene, a_eff, xy, origin, bh, hw, wh, share, **kw)
            if isinstance(crop, str) or not variant:
                return crop
            rng.random(3)  # a different search: the generator's draws move on
            x0, y0, x1, y1 = crop
            s = int(0.25 * (x1 - x0))  # a larger, shifted crop: another zoom and position
            return (max(0, x0 - s), max(0, y0 - s), min(hw[1], x1 + s), min(hw[0], y1 + s))

        def colour(self, rng, frame, a, c, xy, *args, **kw):
            pref_calls.clear()
            out = orig_colour(self, rng, frame, a, c, xy, *args, **kw)
            # the ground rule's decision: the call with the slot's misses (None: no ground preference on this call)
            rule = [q for q in pref_calls if q[3] == kw.get("ground_misses")] if kw.get("ground_misses") is not None \
                else []
            calls.append((a.copy(), np.asarray(c).copy(), tuple(xy), out[2].get("ambient"), "ground_gap" in out[2],
                          rule[-1] if rule else None, out[2]))
            return out
        monkeypatch.setattr(C.CompositeGenerator, "_target_crop", target_crop)
        monkeypatch.setattr(C.CompositeGenerator, "_colour", colour)
        gen = _gen(cache, corpus, seed=seed)
        gen.sample([i for i in range(60) if gen.kind_of(i, 0) == "positive"][0], 0)
        return calls[0] if calls else None  # the first candidate: everything before its crop is the same
    solved = moved = 0
    for seed in range(21, 31):
        a, b = run(False, seed), run(True, seed)
        assert (a is None) == (b is None)
        if a is None:
            continue
        assert a[2] == b[2] and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        for x in (a, b):  # ruling 63: moved exactly when its tile's ground breaks the ground rule
            if x[5] is None:
                assert not x[4]
                continue
            pol, ring_l, _up, _misses, ok = x[5]
            assert x[4] == (not ok) and pol == x[6]["polarity"]
            if x[4]:
                assert x[6]["ground_gap"] == round(ring_l, 1)
        if a[4] or b[4]:
            moved += 1   # a re-placed candidate solves no colour: its ground rule is asserted above
            continue
        # the same ambient light and desaturation draw (the albedo is the visibility solve's, for the tile's target
        # contrast -- kept from 4.3.x, ruling 27; a strength, not a structure)
        drop = ("albedo",)
        assert (a[3] is None) == (b[3] is None)
        if a[3] is not None:
            assert {k: v for k, v in a[3].items() if k not in drop} == {k: v for k, v in b[3].items() if k not in drop}
        solved += a[3] is not None
        if solved >= 2:
            break
    assert solved >= 1


def test_a_light_plume_is_never_whiter_than_its_ambient_light(cache, corpus):
    """Round 4g P3i (ruling 27): the smoke's colour is the scene's ambient light in-scattered (desaturated, scaled
    by its albedo): a light plume's L* is at most ambient_whiteness_l (MIST_ALBEDO [1] of the sky's luminance, P3j),
    its optical depth held translucent (LIGHT_ALPHA_P95_MAX) -- no opaque white cotton in a dim scene."""
    gen = _gen(cache, corpus)
    rng = np.random.default_rng(4)
    a = _blob_alpha(60, 60, rng, peak=0.95)
    c = np.full((60, 60, 3), 128.0, np.float32)
    lims = []
    for sky, road in ((95, 60), (175, 120)):
        frame = np.full((160, 200, 3), road, np.uint8)
        frame[:60] = sky
        frame = np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
        amb = C.ambient_light(frame)
        lim = C.ambient_whiteness_l(amb)
        assert lim < amb["sky_l"]
        _col, a_out, info = gen._colour(np.random.default_rng(1), frame, a, c, (70, 80), "light", None,
                                        u_contrast=1.0, ambient=amb, colour_rng=np.random.default_rng(2))
        assert info["smoke_lab"][0] <= lim + 0.5
        assert C.AMBIENT_DESAT[0] <= info["ambient"]["desat"] <= C.AMBIENT_DESAT[1]
        dense = a_out[a >= C.LABEL_MIN_ALPHA]           # thinned monotonically: the plume's p95 is the cap
        assert float(np.percentile(dense, 95)) <= C.LIGHT_ALPHA_P95_MAX + 0.01
        lims.append(info["smoke_lab"][0])
    assert lims[0] < lims[1]                          # the bound follows the scene's light


# --------------------------------------------------------------------------- #
# Round 4g P3j (rulings 33-35): albedo, close-range drift, the filtered sim library -- generator 4.4.1
# --------------------------------------------------------------------------- #

def test_soot_is_darker_than_its_ambient_light_and_a_mist_never_whiter_than_its_sky(cache, corpus, monkeypatch):
    """Round 4g P3j (ruling 33): a smoke's lightness is its albedo x the light on it.  Soot (SOOT_ALBEDO of the
    ambient: the mean over every direction, sky and ground at equal weight) is darker than the ambient grey -- with
    SOOT_SELF_SHADOW (off in 4.4.1; tested on) its dense core darker still (soot_inscatter: a thick layer is lit
    through itself); a mist (MIST_ALBEDO) is at most 0.99 of the sky / sun's luminance whatever the ground, at least
    0.90 of the ambient."""
    monkeypatch.setattr(C, "SOOT_SELF_SHADOW", True)
    g = C.soot_inscatter(np.array([0.0, 0.5, 0.86, 0.9997], np.float32))
    assert g[0] == pytest.approx(1.0) and g[1] == pytest.approx(0.48, abs=0.01)
    assert g[2] == pytest.approx(0.25, abs=0.01) and g[3] == pytest.approx((1.0 - math.log(2.0)) / 2.0, abs=0.005)
    assert np.all(np.diff(C.soot_inscatter(np.linspace(0.0, 0.999, 200, dtype=np.float32))) <= 1e-6)
    gen = _gen(cache, corpus)
    rng = np.random.default_rng(7)
    a = _blob_alpha(60, 60, rng, peak=0.95)
    c = np.full((60, 60, 3), 128.0, np.float32)
    whitest = []
    for sky, road in ((95, 60), (200, 60), (200, 140)):
        frame = np.full((160, 200, 3), road, np.uint8)
        frame[:60] = sky
        frame = np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
        amb = C.ambient_light(frame)
        lo, hi = C.albedo_bounds_l(amb, "dark")
        assert lo < hi < amb["l"] and hi == pytest.approx(C._l_of_y(C.SOOT_ALBEDO[1] * amb["y"]))
        m_lo, m_hi = C.albedo_bounds_l(amb, "light")
        assert m_hi == C.ambient_whiteness_l(amb) < amb["sky_l"]
        assert m_lo == pytest.approx(C._l_of_y(C.MIST_ALBEDO[0] * amb["y"])) and hi < m_lo
        whitest.append(m_hi)
        for u in (0.05, 0.95):  # a faint and a strong target: the solved albedo stays in the soot range
            col, a_out, info = gen._colour(np.random.default_rng(1), frame, a, c, (70, 80), "dark", None,
                                           u_contrast=u, ambient=amb, colour_rng=np.random.default_rng(2))
            assert lo - 0.5 <= info["smoke_lab"][0] <= hi + 0.5
            assert C.SOOT_ALBEDO[0] - 0.005 <= info["ambient"]["albedo"] <= C.SOOT_ALBEDO[1] + 0.005
            core, rim = a_out >= 0.8, (a_out > 0.05) & (a_out < 0.2)
            assert core.any() and rim.any()
            assert float(col[core].mean()) < 0.6 * float(col[rim].mean())  # the dense core in-scatters less
    assert whitest[0] < whitest[1] and whitest[1] == pytest.approx(whitest[2], abs=0.5)  # the sky, not the ground


def test_close_sources_drift_their_plume_sideways_within_the_inside_cap(cache, corpus, monkeypatch):
    """Round 4g P3j (ruling 34): a close source's plume (box share from CLOSE_LATERAL_SHARE) rises beside its box --
    the dense body's centre at a lateral position drawn from the real close plumes (CLOSE_LATERAL, box widths from
    the box's centre), its start carried outward at most CLOSE_LATERAL_GAP of the source gap; the inside-box
    measure and cap are unchanged."""
    _sim_density(monkeypatch)  # round 5: a test of the 4.x sim density (generator 5.0.0 places real plumes)
    assert C.close_lateral_weight(0.03) == 0.0 and C.close_lateral_weight(0.2) == 1.0
    assert 0.0 < C.close_lateral_weight(0.08) < 1.0
    assert C._quantile_at(0.5, C.CLOSE_LATERAL) == pytest.approx(0.80)
    draws = np.array([C._quantile_at(float(u), C.CLOSE_LATERAL) for u in np.random.default_rng(0).random(4000)])
    assert np.median(draws) == pytest.approx(0.80, abs=0.05) and 0.07 <= draws.min() and draws.max() <= 1.48
    # the fixture's car covers 15% of its frame: a close source.  One cap for every plume (the caps' range and
    # the close-vehicle allowance have their own tests)
    share = C.CLOSE_LATERAL_SHARE
    _lenient_core(monkeypatch)
    monkeypatch.setattr(C, "CLOSE_LATERAL_SHARE", share)  # the drift under test (_lenient_core turns it off)
    # Round 4g P3k (ruling 38): the drift lives in the "occluded" geometry (variant B), off in generator 4.4.2
    monkeypatch.setattr(C, "PLUME_GEOMETRY", "occluded")
    cap = 0.2
    monkeypatch.setattr(C, "INSIDE_BOX_CAP", (cap, cap))
    monkeypatch.setattr(C, "INSIDE_CLOSE", (C.INSIDE_CLOSE[0], 0.0))
    monkeypatch.setattr(C, "REAR_END_INSIDE_MAX", cap)
    gen = _gen(cache, corpus, seed=5)
    seen = 0
    for i in [i for i in range(80) if gen.kind_of(i, 0) == "positive"][:8]:
        r = gen.sample(i, 0)
        if r is None or not r[2].get("sim"):
            continue
        meta = r[2]
        assert meta["features"]["inside_box"] <= cap + 1e-6
        lat = meta["sim"]["lateral"]
        assert lat is not None and 0.07 - 1e-3 <= lat["target_bw"] <= 1.48 + 1e-3
        bw, bh = meta["box"][2:4]
        assert 0.0 <= lat["offset_bw"] <= C.CLOSE_LATERAL_GAP * C.PLUME_SOURCE_GAP * bh / bw + 1e-3
        seen += 1
    assert seen >= 2


def test_the_hood_and_the_frame_edge_hide_a_plume_without_shrinking_it(cache, corpus, monkeypatch):
    """Round 4g P3k (ruling 38, variant B): in the "occluded" geometry the camera's hood line and the frame's edges
    are occluders -- the plume is fitted at its drawn size whatever room they leave, and only what lies below the
    hood line or outside the frame is hidden (its alpha, so its label too); in the "fitted" geometry (variant A,
    generator 4.4.0) the same lines shrink it."""
    _sim_density(monkeypatch)  # round 5: a test of the 4.x sim density (generator 5.0.0 places real plumes)
    _lenient_core(monkeypatch)
    monkeypatch.setattr(C, "PLUME_GEOMETRY", "occluded")
    gen = _gen(cache, corpus, seed=3)
    lib = gen._sim_library()
    fh, fw = 240, 320
    box = (40.0, 90.0, 130.0, 100.0)                                       # 17% of the frame: a close source
    spread = C.plume_spread_knots(box[2] * box[3] / float(fh * fw))
    assert C.close_size_source(box[2] * box[3] / float(fh * fw))

    def fit(row, ox, ego, occluded):
        oy = box[1] + 0.95 * box[3]
        room = {"up": oy - (box[1] + spread[3] * box[3]) - 4.0, "down": box[1] + (1.0 + spread[4]) * box[3] - 4.0 - oy,
                "ego": ego, "frame": fh * (1.0 - C.FRAME_EDGE_BAND) - oy}
        return gen._sim_fit(row, 0.64, 1.2 * box[2], 0.5 * box[3], 0.0, 1.0, (ox, oy), box, (fh, fw), spread, room,
                            occluded=occluded)
    checked = 0
    for row in lib.rows[:40]:
        free = fit(row, 140.0, math.inf, True)
        if not isinstance(free, dict):
            continue
        # by the frame's right edge (the plume runs off it) with the hood right under the exhaust: the same fit
        tight = fit(row, fw - 12.0, 0.5, True)
        assert isinstance(tight, dict) and (tight["mx"], tight["my"]) == (free["mx"], free["my"])
        assert not {"frame", "ego"} & set(tight["fit"])
        squeezed = fit(row, fw - 12.0, 0.5, False)                        # variant A: the lines shrink it
        assert isinstance(squeezed, str) or squeezed["mx"] * squeezed["my"] < free["mx"] * free["my"]
        checked += 1
    assert checked >= 3
    # rendered: the same draws with and without the hood -- the same fit, the plume above the line unchanged, nothing
    # at or below it; and by the frame's edge the render window ends at the frame (the plume runs into the edge)
    frame = np.full((fh, fw, 3), 110, np.uint8)
    hood_line = box[1] + box[3] + 6.0
    found = 0
    for seed in range(60):                       # draws whose plume reaches below the hood line (searched)
        placed = {}
        for hood in (None, hood_line):
            placed[hood] = gen._place(np.random.default_rng(seed), frame, box, (box[0] + 0.9 * box[2], box[1] + box[3]),
                                      False, soften=False, behind=1.0, hood=hood)
        if not all(isinstance(p, tuple) for p in placed.values()):
            continue
        a_n, _c, xy_n, _el, info_n = placed[None]
        a_h, _c, xy_h, _el, info_h = placed[hood_line]
        for k in ("drawn", "fit", "fit_scale", "length_bw", "height_bh", "id"):
            assert info_h["sim"][k] == info_n["sim"][k]
        assert xy_h == xy_n and a_h.shape == a_n.shape and info_h["sim"]["hood"] == round(hood_line, 1)
        r = int(math.ceil(hood_line - xy_h[1]))
        assert 0 < r and float(a_h[r:].max(initial=0.0)) == 0.0          # hidden at and below the hood line
        keep = a_h > 0
        assert np.array_equal(a_h[keep], a_n[keep]) and bool(np.all(a_h <= a_n))   # never more, never other smoke
        # ... where the unhidden plume was, the rest of it unchanged (a draw whose body the line cuts in two keeps
        # only the part at its source, F1 keep_source_body: not counted)
        if float(a_n[r:].max(initial=0.0)) > 0.05 and np.array_equal(a_h[:r], a_n[:r]):
            found += 1
        x0, y0 = xy_h
        assert x0 >= 0 and y0 >= 0 and x0 + a_h.shape[1] <= fw and y0 + a_h.shape[0] <= fh
        if found >= 2:
            break
    assert found >= 2
    edge_box = (fw - 150.0, box[1], box[2], box[3])                     # trailing right, off the frame's edge
    for seed in range(60):
        p = gen._place(np.random.default_rng(seed), frame, edge_box, (edge_box[0] + 0.9 * edge_box[2], box[1] + box[3]),
                       False, soften=False, behind=1.0)
        if not isinstance(p, tuple):
            continue
        a, _c, (x0, _y0), _el, info = p
        assert x0 + a.shape[1] <= fw
        if info["sim"]["drawn"][0] * edge_box[2] > 150.0 and float(a[:, -1].max()) > 0.0:
            assert "frame" not in info["sim"]["fit"]                    # cut by the edge, never shrunk to it
            break
    else:
        pytest.fail("no draw ran off the frame's edge")


def test_the_on_board_hood_band_is_no_occluder_where_the_review_saw_no_hood(cache, corpus, monkeypatch):
    """Round 4g P3k (ruling 38, variant B): the on-board hood band (ONBOARD_HOOD_BAND, round 4f) guarded frames whose
    ego line was not found; the by-eye hood review (every source group) lists each group with a hood, so where it
    lists none there is nothing to hide the smoke -- in the "occluded" geometry no band is drawn (no hood_guard, no
    hood line); in the "fitted" geometry (4.4.0) it still is."""
    _lenient_core(monkeypatch)
    monkeypatch.setattr(C, "ONBOARD_VIDEO_DATASETS", frozenset({"c1_pakistan", "c2_south_asia"}))  # the fixture's
    seen = {"occluded": 0, "fitted": 0}
    for geom in seen:
        monkeypatch.setattr(C, "PLUME_GEOMETRY", geom)
        gen = _gen(cache, corpus, negative_fraction=0.0)
        assert all(b["dataset"] == "c1_pakistan" and b["ego_line"] >= 1.0 for b in gen.backgrounds)
        for i in range(12):
            r = gen.sample(i, fallback="none")
            if r is None:
                continue
            meta = r[2]
            assert ("hood_guard" in meta) == (geom == "fitted")
            if geom == "occluded" and meta.get("sim"):
                assert meta["sim"]["hood"] is None
            seen[geom] += 1
            if seen[geom] >= 2:
                break
    assert min(seen.values()) >= 1


def test_close_sources_draw_their_plume_size_from_the_real_close_plumes(monkeypatch):
    """Round 4g P3k (ruling 38, variant B): a close source's dense width / box and area / box follow the real close
    plumes' quantiles (CLOSE_SIZE_WIDTH / CLOSE_SIZE_AREA, normal scores correlated CLOSE_SIZE_RHO); its height is
    the area over SIM_FILL x the width.  Only in the "occluded" geometry and the CLOSE_SIZE_SHARE band."""
    rng = np.random.default_rng(0)
    z = rng.standard_normal((4000, 2))
    wh = np.array([C.close_size_draw(a, b) for a, b in z])
    area = C.SIM_FILL * wh[:, 0] * wh[:, 1]
    for knots, v in ((C.CLOSE_SIZE_WIDTH, wh[:, 0]), (C.CLOSE_SIZE_AREA, area)):
        for q, ref in knots[1:-1]:
            assert float(np.quantile(v, q)) == pytest.approx(ref, rel=0.08)
        assert knots[0][1] - 1e-9 <= float(v.min()) and float(v.max()) <= knots[-1][1] + 1e-9
    zs = np.array([[C._normal_ppf(float(np.mean(v <= x))) for x in v[:400]] for v in (wh[:, 0], area)])
    zs = np.clip(zs, -3.5, 3.5)
    assert float(np.corrcoef(zs)[0, 1]) == pytest.approx(C.CLOSE_SIZE_RHO, abs=0.1)
    monkeypatch.setattr(C, "PLUME_GEOMETRY", "occluded")
    assert C.close_size_source(0.15) and C.close_size_source(0.45) and not C.close_size_source(0.10)
    monkeypatch.setattr(C, "PLUME_GEOMETRY", "fitted")
    assert not C.close_size_source(0.25)
    monkeypatch.setattr(C, "PLUME_GEOMETRY", "bogus")
    with pytest.raises(ValueError, match="PLUME_GEOMETRY"):
        C.plume_geometry()


def test_a_filtered_sim_library_holds_only_usable_snapshots_and_rebuilds_bit_identical(tmp_path):
    """Round 4g P3j (ruling 35): a library filtered at build time (sim_snapshot_verdict; its definition,
    sim_filter_spec, in the manifest) stores only usable snapshots, runs on until *usable_sims* sims hold one and
    keeps the smallest such prefix -- the same bytes whether its sims are run again or reused from an earlier build
    of the same seed; a generator reading it never re-picks."""
    spec = C.sim_filter_spec()
    kw = dict(seed=5, workers=1, keep=C.sim_snapshot_verdict, filter_spec=spec, usable_sims=2)
    man = PS.build_library(tmp_path / "a", 2, **kw)
    assert man["filter"] == spec and man["usable_sims"] == 2 and man["sims"] >= 2
    PS.build_library(tmp_path / "b", man["sims"], seed=5, workers=1)                 # unfiltered, all snapshots
    PS.build_library(tmp_path / "c", 2, reuse=tmp_path / "b" / PS.SIM_LIBRARY_DIR, **kw)
    idx = {k: (tmp_path / k / PS.SIM_LIBRARY_DIR / "index.jsonl").read_text() for k in "abc"}
    assert idx["a"] == idx["c"] and len(idx["a"]) < len(idx["b"])
    lib = PS.SimLibrary(tmp_path / "a")
    rows = [json.loads(line) for line in idx["a"].splitlines()]
    assert {r["sim"] for r in rows} <= set(range(man["sims"])) and len({r["sim"] for r in rows}) == 2
    for r in rows:
        assert C.sim_snapshot_verdict(lib.load(r), r, PS.SIM_GRID, PS.SIM_SPONGE) is None
    files = sorted(p.name for p in (tmp_path / "a" / PS.SIM_LIBRARY_DIR / "snaps").iterdir())
    assert files == sorted(Path(r["file"]).name for r in rows)
    on_disk = json.loads((tmp_path / "a" / PS.SIM_LIBRARY_DIR / "manifest.json").read_text())
    assert on_disk["filter"] == spec  # read back from JSON: the generator's equality check holds


# --------------------------------------------------------------------------- #
# Round 4g P3l (cal785: wrong_end views, worm / tube plumes, labels on the body, smoke-like cast shadows)
# --------------------------------------------------------------------------- #

def _rear_face(h: int = 90, w: int = 150) -> np.ndarray:
    """A mirror-symmetric rear face: body, rear window, two lamps, the plate, the bumper line."""
    img = np.full((h, w), 120, np.uint8)
    cv2.rectangle(img, (8, 8), (w - 9, h - 12), 90, -1)
    cv2.rectangle(img, (int(0.2 * w), 14), (int(0.8 * w), 40), 40, -1)
    for x in (int(0.1 * w), int(0.78 * w)):
        cv2.rectangle(img, (x, 46), (x + int(0.12 * w), 56), 210, -1)
    cv2.rectangle(img, (int(0.4 * w), 58), (int(0.6 * w), 68), 235, -1)
    cv2.line(img, (8, h - 18), (w - 9, h - 18), 30, 2)
    return img


def _three_quarter(h: int = 90, w: int = 150) -> np.ndarray:
    """A rear three-quarter view: the rear face squeezed into the left 60%, a side panel (window line, door gap,
    wheel) on the right -- the rear end at the box's left (by-eye ``qL``)."""
    q = np.full((h, w), 120, np.uint8)
    q[:, :int(0.6 * w)] = _rear_face(h, int(0.6 * w))
    cv2.rectangle(q, (int(0.6 * w), 12), (w - 2, h - 12), 100, -1)
    cv2.line(q, (int(0.61 * w), 16), (w - 3, 24), 40, 3)
    cv2.line(q, (int(0.79 * w), 20), (int(0.8 * w), h - 16), 45, 2)
    cv2.circle(q, (int(0.85 * w), h - 10), 13, 20, -1)
    return q


def test_rear_view_audit_puts_a_three_quarter_view_labelled_rear_first(tmp_path):
    """Round 4g P3l (G5 class 4, cal785 wrong_end): a rear face is bilaterally symmetric, a rear three-quarter view
    is not (either way round); the audit of the 'r' sources ranks the mislabelled three-quarter view first, and a
    source relabelled ``qL`` leaves the audit and draws its origin under its rear end only."""
    rear, q = _rear_face(), _three_quarter()
    noise = np.random.default_rng(0).normal(0.0, 6.0, rear.shape)
    s_rear = C.rear_face_symmetry(np.clip(rear + noise, 0, 255).astype(np.uint8))
    s_q = C.rear_face_symmetry(np.clip(q + noise, 0, 255).astype(np.uint8))
    assert s_rear > 0.9 and s_q < 0.5
    assert abs(C.rear_face_symmetry(q[:, ::-1]) - C.rear_face_symmetry(q)) < 1e-3   # mirror-invariant
    # a two-frame cache: the same wide box, a rear face in one and a three-quarter view in the other, both 'r'
    (tmp_path / "frames").mkdir()
    rows = []
    for name, car in (("rear", rear), ("quarter", q)):
        frame = np.full((360, 640, 3), 128, np.uint8)
        frame[100:190, 200:350] = car[..., None]
        cv2.imwrite(str(tmp_path / "frames" / f"{name}.png"), frame)
        rows.append({"key": f"t:{name}", "rel": f"frames/{name}.png", "split": "train", "shape": [360, 640],
                     "detections": [{"bbox": {"x": 200, "y": 100, "w": 150, "h": 90}, "vehicle_type": "car",
                                     "confidence": 0.9, "view_label": "r"}]})
    (tmp_path / "cache").mkdir()
    (tmp_path / "cache" / "cache_manifest.json").write_text(json.dumps({"schema": C.CACHE_SCHEMA,
                                                                        "data_root": str(tmp_path)}))
    (tmp_path / "cache" / "backgrounds.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    audit = C.rear_view_audit(tmp_path / "cache")
    assert [a["key"] for a in audit] == ["t:quarter", "t:rear"] and audit[0]["sym"] < audit[1]["sym"]
    d = dict(rows[1]["detections"][0], view_label="qL")
    assert C.source_view(d, (360, 640)) == "L"
    rng = np.random.default_rng(3)
    box = (200.0, 100.0, 150.0, 90.0)
    xs = [C.view_origin("L", box, rng)[0] for _ in range(200)]
    assert max(xs) <= 200.0 + C.REAR_END_ZONE[1] * 150.0 + 1e-6      # never under the side panel's front wheel
    xs_r = [C.view_origin("r", box, rng)[0] for _ in range(400)]
    assert max(xs_r) > 200.0 + 0.75 * 150.0                           # what an 'r' label drew there


def test_sim_column_depth_spread_widens_the_far_plume_and_keeps_the_near_field(monkeypatch):
    """Round 4g P3l (G5 classes 1-2, worms / tubes / S-curls): a constant-width tube from the exhaust is seen
    through a 3D plume's depth, which grows with the distance (SIM_DEPTH_SPREAD): the column widens and thins far
    from the exhaust while the near field keeps its width; without a source there is no spread."""
    h, w = 80, 260
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    src = (20.0, 40.0)
    tube = (np.exp(-((yy - 40.0) ** 2) / (2 * 3.0 ** 2)) * (xx >= 20) * (xx <= 230)).astype(np.float32)
    ext = {"up": 10.0, "down": 10.0}

    def width(col: np.ndarray, x: int) -> float:
        c = col[:, x]
        return float((c >= 0.5 * c.max()).sum())
    new = C.sim_column_density(tube, ext, src)
    monkeypatch.setattr(C, "SIM_DEPTH_SPREAD", 0.0)
    old = C.sim_column_density(tube, ext, src)
    assert abs(width(new, 40) - width(old, 40)) <= 2.0              # the near field keeps its width
    assert width(new, 200) >= width(old, 200) + 6.0                 # the far field widens ...
    assert float(new[:, 200].max()) < 0.8 * float(new[:, 40].max())  # ... and thins
    assert width(old, 200) <= width(old, 40) + 1.0                  # where a 2D tube kept its width
    no_source_off = C.sim_column_density(tube, ext)
    monkeypatch.setattr(C, "SIM_DEPTH_SPREAD", 0.10)
    assert np.allclose(C.sim_column_density(tube, ext), no_source_off)   # no exhaust cell: no depth spread
    sig = np.full((h, w), 3.0, np.float32)
    assert np.allclose(C.depth_spread_blur(tube, sig, 3.0), cv2.GaussianBlur(tube, (0, 0), 3.0), atol=1e-5)


def test_band_matched_masking_hides_a_smooth_change_over_coarse_structure_only():
    """Round 4g P3l (G5 class 3, labels on the body at the c_ver upscales): masking is band-matched -- a smooth
    darkening over a flat road keeps its core (T stays 0: 4.4.2's N), the same darkening over a smooth bright /
    dark edge (a bumper over its shadow, upscaled: no 2 px detail) loses most of it; a fine change is still masked
    by fine texture."""
    size = 256
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    alpha = np.clip(1.2 * np.exp(-((xx - 128) ** 2 + (yy - 150) ** 2) / (2 * 45.0 ** 2)), 0, 1).astype(np.float32)

    def tiles(bg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        before = np.repeat(bg[..., None], 3, 2).astype(np.float32)
        after = before * (1.0 - 0.35 * alpha[..., None])
        return before.astype(np.uint8), np.clip(after, 0, 255).astype(np.uint8)
    flat = np.full((size, size), 150.0, np.float32)
    edge = cv2.GaussianBlur(np.where(yy < 150, 210.0, 40.0).astype(np.float32), (0, 0), 10.0)
    edge = edge + 40.0 * cv2.GaussianBlur((((xx // 40) % 2) * 1.0).astype(np.float32), (0, 0), 8.0)
    f_flat, c_flat = C.smoke_features(*tiles(flat), alpha)
    f_edge, c_edge = C.smoke_features(*tiles(edge), alpha)
    lb = cv2.cvtColor(tiles(flat)[0].astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    la = cv2.cvtColor(tiles(flat)[1].astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    assert np.allclose(C.masking_texture(lb[..., 0], size, la - lb), 0.0, atol=1e-3)   # flat: no masker
    assert f_flat["core_share"] > 0.05
    assert f_edge["core_share"] < 0.5 * f_flat["core_share"]
    assert float(np.median(C.masking_texture(cv2.cvtColor(tiles(edge)[0].astype(np.float32) / 255.0,
                                                          cv2.COLOR_BGR2Lab)[..., 0], size))) < 1.0  # no 2 px detail


def test_no_synthetic_cast_shadow_is_drawn(cache, corpus, monkeypatch):
    """Round 4g P3l (G6, cal785: 5 of 23 cast-shadow negatives called smoke or doubtful): CAST_SHADOWS is off --
    no cast-shadow negative, no positive on a cast shadow, no cast-shadow distractor (C6: all three together)."""
    _lenient_core(monkeypatch)
    assert not C.CAST_SHADOWS and "cast_shadow" not in C.NEGATIVE_KINDS
    monkeypatch.setattr(C, "POSITIVE_ON_SHADOW_FRACTION", 1.0)
    monkeypatch.setattr(C, "POSITIVE_DISTRACTOR_FRACTION", 1.0)
    monkeypatch.setattr(C, "TILE_LIGHT_SHARE", (1.0,) * (len(C.TILE_TARGET_EDGES) + 1))
    gen = _gen(cache, corpus, negative_fraction=0.0)
    metas = [r[2] for r in (gen.sample(i, fallback="reserve") for i in range(6)) if r is not None]
    assert metas and not any(m.get("on_cast_shadow") or m.get("distractor") for m in metas)
    neg = _gen(cache, corpus, negative_fraction=1.0)
    assert all(neg.sample(i)[2]["negative_kind"] != "cast_shadow" for i in range(30))


# --------------------------------------------------------------------------- #
# Round 4g P3m (rulings 58-63): label variants, the background exclusion, side views, the masking pyramid, the
# local light of mists -- generator 4.5.0
# --------------------------------------------------------------------------- #

def test_ciede2000_matches_the_published_test_pairs():
    """Round 4g P3m (ruling 58): the S core's colour difference is CIEDE2000 (CIE 142-2001) -- checked against the
    test data of Sharma, Wu & Dalal (2005), including the hue-angle edge cases (pairs 1, 7, 13, 17, 25, 34)."""
    pairs = [((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485), 2.0425),
             ((50.0, 0.0, 0.0), (50.0, -1.0, 2.0), 2.3669),
             ((50.0, 2.4900, -0.0010), (50.0, -2.4900, 0.0009), 7.1792),
             ((50.0, 2.5, 0.0), (73.0, 25.0, -18.0), 27.1492),
             ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
             ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082)]
    a = np.array([p[0] for p in pairs]); b = np.array([p[1] for p in pairs])
    want = np.array([p[2] for p in pairs])
    assert np.allclose(C.ciede2000(a, b), want, atol=1e-4)
    assert np.allclose(C.ciede2000(b, a), want, atol=1e-4)            # symmetric
    assert float(C.ciede2000(a[:1], a[:1])[0]) == pytest.approx(0.0, abs=1e-9)


def test_the_s_core_is_the_clearly_contrasted_part_of_the_r_core():
    """Round 4g P3m (ruling 58): S keeps the R core pixels whose smoothed twins differ by at least S_DE00_MIN
    (CIEDE2000; a-priori: Mokrzycki & Tatol 2011, "an observer notices two different colours" above 5) in connected
    parts of at least (S_RECOGNITION_PX x the source upscale)^2 tile px (Johnson 1958 recognition) -- a faint part
    and a small strong speck are not S."""
    assert C.S_DE00_MIN == 5.0 and C.S_RECOGNITION_PX == 8.0
    before = np.full((256, 256, 3), 110, np.uint8)
    after = before.copy()
    after[40:120, 40:120] = 160                  # strong: dE00 >> 5, 80x80 px
    after[150:230, 40:120] = 113                 # faint: dE00 ~ 2
    after[40:48, 180:188] = 170                  # strong but 8x8 px: under (8 x 2)^2 at a 2x source upscale
    core = np.zeros((256, 256), bool)
    core[36:124, 36:124] = core[146:234, 36:124] = core[36:52, 176:192] = True
    s, info = C.s_core(before, after, core, 2.0)
    assert s.dtype == bool and not (s & ~core).any()                      # inside the R core
    assert s[60:100, 60:100].all() and not s[150:230, 40:120].any() and not s[40:48, 180:188].any()
    assert info["s_min_area_px"] == pytest.approx(256.0) and info["s_parts"] == 1.0
    assert info["s_core_share"] == pytest.approx(float(s.mean()))
    s1, _ = C.s_core(before, after, core, 0.5)                            # at 0.5x the speck is recognisable
    assert s1[40:48, 180:188].any()
    s0, info0 = C.s_core(before, before, core, 1.0)
    assert not s0.any() and info0["s_core_share"] == 0.0


def test_the_label_variants_differ_only_in_what_is_smoke():
    """Round 4g P3m (ruling 58): R labels the loose core 255; S only its S core, the rest of the footprint ignore;
    an empty S core is ignore-only; at U_IGNORE and up S is all-ignore (ruling 11) and R keeps its core 255 (round 4g
    P3n, ruling 67).  The clean context is 0 in both; an unknown variant is refused."""
    core = np.zeros((64, 64), bool)
    core[20:40, 20:40] = True
    alpha = np.zeros((64, 64), np.float32)
    alpha[14:46, 14:46] = 0.3
    s = np.zeros_like(core)
    s[24:32, 24:32] = True
    r_mask, r_mode = C.variant_label(core, s, alpha, "R", 1.0)
    s_mask, s_mode = C.variant_label(core, s, alpha, "S", 1.0)
    e_mask, e_mode = C.variant_label(core, np.zeros_like(core), alpha, "S", 1.0)
    assert (r_mode, s_mode, e_mode) == ("core", "core", "ignore_no_s_core")
    assert np.array_equal(r_mask, C.core_label(core, alpha))
    assert np.array_equal(s_mask == C.MASK_SMOKE, s & core)
    assert np.array_equal(r_mask > 0, s_mask > 0) and np.array_equal(e_mask > 0, r_mask > 0)
    assert not (e_mask == C.MASK_SMOKE).any() and (r_mask == 0).any()
    for up in (C.U_IGNORE, 12.0):
        m, mode = C.variant_label(core, s, alpha, "S", up)
        assert mode == "ignore_upscale" and not (m == C.MASK_SMOKE).any() and np.array_equal(m > 0, r_mask > 0)
        m, mode = C.variant_label(core, s, alpha, "R", up)
        assert mode == "core" and np.array_equal(m, r_mask)          # ruling 67: R is 255 at every upscale
    with pytest.raises(ValueError):
        C.variant_label(core, s, alpha, "X", 1.0)


def test_s_and_r_render_the_same_tile_and_s_smoke_is_inside_r_smoke(cache, corpus, monkeypatch):
    """Round 4g P3m (ruling 58): the variant is a label switch -- the same seed gives the same image and the same
    clean context in S and R, S's smoke is R's core restricted to the S core, and both record their variant, label
    mode and S core area in the meta and the features."""
    _lenient_core(monkeypatch)
    with pytest.raises(ValueError):
        _gen(cache, corpus, label_variant="X")
    gens = {v: _gen(cache, corpus, negative_fraction=0.0, label_variant=v) for v in ("S", "R")}
    n = with_s = 0
    for i in range(12):
        rs, rr = (gens[v].sample(i, debug=True, fallback="none") for v in ("S", "R"))
        assert (rs is None) == (rr is None)
        if rs is None:
            continue
        n += 1
        (img_s, m_s, meta_s), (img_r, m_r, meta_r) = rs, rr
        assert np.array_equal(img_s, img_r) and np.array_equal(m_s == 0, m_r == 0)
        assert not ((m_s == C.MASK_SMOKE) & (m_r != C.MASK_SMOKE)).any()
        assert meta_s["label_variant"] == meta_s["features"]["label_variant"] == "S" and meta_r["label_variant"] == "R"
        assert meta_s["s_core_area"] == meta_r["s_core_area"]
        if meta_r["crop_upscale"] < C.U_IGNORE:
            s_core = meta_s["debug"]["s_core"]
            assert np.array_equal(m_s == C.MASK_SMOKE, s_core & (m_r == C.MASK_SMOKE))
            assert meta_s["label_mode"] == ("core" if s_core.any() else "ignore_no_s_core")
            with_s += int(s_core.any())
    assert n >= 3 and with_s >= 1


def test_the_render_path_has_no_acceptance_rule_and_records_the_label_variant(cache, corpus, tmp_path):
    """Round 4g P3m (ruling 58): the offline render takes a label variant, not a rule (no --rule); its spec and its
    rows record the variant; an unknown variant is refused."""
    from mlcore.training import composite_render as R
    opts = {o for a in R._parser()._actions for o in a.option_strings}
    assert "--label-variant" in opts and "--rule" not in opts
    with pytest.raises(ValueError):
        R.render(cache, "train", 11, tmp_path / "bad", n=2, workers=1, data_root=corpus, size=TILE,
                 label_variant="X")
    out = tmp_path / "s"
    R.render(cache, "train", 11, out, n=4, workers=1, data_root=corpus, size=TILE, shard_size=4, label_variant="S")
    rows = [r for r in R.read_rows(out).values() if not r.get("skipped")]
    assert rows and all(r["meta"]["label_variant"] == "S" for r in rows if r["kind"] == "positive")
    spec = json.loads((out / R.MANIFEST).read_text())["spec"]
    assert spec["label_variant"] == "S" and "rule" not in spec and "rule_sha256" not in spec
    with pytest.raises(SystemExit):                        # one render directory, one variant
        R.render(cache, "train", 11, out, n=4, workers=1, data_root=corpus, size=TILE, shard_size=4,
                 label_variant="R")


def test_background_frames_with_real_smoke_are_excluded_from_both_pools(cache, corpus, tmp_path):
    """Round 4g P3m (ruling 59): the cache's background exclusion (BACKGROUND_EXCLUSION_FILE, versioned) drops its
    frames and every frame of its videos (groups) from the generator's backgrounds -- positives and negatives draw
    from the same list -- and a direct load of an excluded frame is refused; the manifest records it; another
    version of the file is refused."""
    cc = tmp_path / "cache"
    shutil.copytree(cache, cc)
    base = _gen(cc, corpus)
    assert base.background_exclusion == {"used": False, "why": "no file"} or not base.background_exclusion["used"]
    rows = list(base.backgrounds)
    groups = sorted({r["group"] for r in rows})
    assert len(groups) >= 2
    one_key = next(r["key"] for r in rows if r["group"] != groups[0])
    (cc / C.BACKGROUND_EXCLUSION_FILE).write_text(json.dumps(
        {"version": C.BACKGROUND_EXCLUSION_VERSION, "rule": "test", "frames": [one_key], "groups": [groups[0]]}))
    gen = _gen(cc, corpus)
    keys = {r["key"] for r in gen.backgrounds}
    assert one_key not in keys and not any(r["group"] == groups[0] for r in gen.backgrounds)
    assert keys == {r["key"] for r in rows if r["key"] != one_key and r["group"] != groups[0]}
    st = gen.manifest()["background_exclusion"]
    assert st["used"] and st["frames"] == 1 and st["groups"] == 1 and len(st["sha256"]) == 64
    assert sum(st["dropped_rows"].values()) == len(rows) - len(keys)
    victim = next(r for r in rows if r["key"] == one_key)
    with pytest.raises(ValueError, match="exclusion"):
        gen._load_bg(victim)
    neg = _gen(cc, corpus, negative_fraction=1.0)
    for i in range(8):
        assert neg.sample(i)[2]["background"] in keys
    (cc / C.BACKGROUND_EXCLUSION_FILE).write_text(json.dumps({"version": 99, "frames": [], "groups": []}))
    with pytest.raises(ValueError):
        _gen(cc, corpus)
    (cc / C.BACKGROUND_EXCLUSION_FILE).unlink()
    (cc / "background_exclusion_v0.json").write_text("{}")
    with pytest.raises(ValueError):
        _gen(cc, corpus)


def test_a_side_view_plume_is_not_cut_at_the_frame_side_it_trails_out_of():
    """Round 4g P3m (ruling 60): a side source's plume trailing out of the frame is hidden there, not cut short --
    the frame's edge band is no limit on that open side (SIDE_FRAME_OCCLUDES), and still one on the other side and
    at the bottom."""
    assert C.SIDE_FRAME_OCCLUDES
    a = np.zeros((20, 70), np.float32)
    a[2:18, 0:66] = 0.6                                    # a plume beside its box, reaching the frame's left edge
    box = (60.0, 100.0, 80.0, 60.0)
    kw = dict(stack=False, frame_hw=(200, 400))
    assert C.placement_problem(a, (0, 140), box, **kw) == "frame_edge"
    assert C.placement_problem(a, (0, 140), box, open_side=-1, **kw) is None
    assert C.placement_problem(a, (0, 140), box, open_side=+1, **kw) == "frame_edge"
    b = a[:, ::-1].copy()                                  # mirrored: out of the right edge
    mbox = (400.0 - 60.0 - 80.0, 100.0, 80.0, 60.0)
    assert C.placement_problem(b, (330, 140), mbox, **kw) == "frame_edge"
    assert C.placement_problem(b, (330, 140), mbox, open_side=+1, **kw) is None
    low = np.zeros((70, 70), np.float32)
    low[30:68, 20:66] = 0.6                                # into the bottom band: still a limit
    assert C.placement_problem(low, (0, 134), box, open_side=-1, **kw) == "frame_edge"


def test_the_masking_pyramid_matches_the_direct_blur():
    """Round 4g P3m (ruling 61): the band-matched masking blurs a large sigma on a downsampled copy (_blur_pyr) --
    the same Gaussian within a small error (below MASK_PYR_MIN_SIGMA it is the direct blur)."""
    rng = np.random.default_rng(3)
    x = cv2.GaussianBlur(rng.normal(0, 10, (256, 256)).astype(np.float32), (0, 0), 1.5) + 50.0
    x[100:160, 60:200] += 30.0
    assert np.array_equal(C._blur_pyr(x, C.MASK_PYR_MIN_SIGMA - 0.5),
                          cv2.GaussianBlur(x, (0, 0), C.MASK_PYR_MIN_SIGMA - 0.5))
    for sigma in (4.0, 6.0, 12.0, 24.0, 40.0):
        ref = cv2.GaussianBlur(x, (0, 0), sigma)
        got = C._blur_pyr(x, sigma)
        inner = (slice(int(2 * sigma), 256 - int(2 * sigma)),) * 2
        err = np.abs(got - ref)[inner]
        assert got.shape == x.shape and float(err.mean()) < 0.02 * float(ref[inner].std() + 1.0)
        assert float(err.max()) < 0.1 * float(np.ptp(ref[inner]) + 1.0)


def test_a_mist_in_shade_is_lit_by_the_light_where_it_is(cache, corpus):
    """Round 4g P3m (ruling 62, class 6): local_shade -- the brightest surfaces around a plume against the frame's
    ground (LOCAL_LIGHT_Q) -- is 1 in open light and below 1 in shade; a mist's albedo range scales with it (soot's
    does not) and the solved light plume stays under the shaded ceiling."""
    rng = np.random.default_rng(5)
    frame = np.full((240, 320, 3), 150, np.uint8)
    frame[:80] = 230                                          # a bright sky
    frame[140:240, 180:320] = 40                              # a shaded underpass, right
    frame = np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
    amb = C.ambient_light(frame)
    assert amb["ground_q"] > 0
    open_s = C.local_shade(frame, (40, 160, 80, 200), amb)
    shade = C.local_shade(frame, (250, 190, 280, 220), amb)
    assert open_s == 1.0 and C.LOCAL_SHADE_MIN <= shade < 0.6
    assert C.albedo_bounds_l(amb, "dark", shade) == C.albedo_bounds_l(amb, "dark")
    lo, hi = C.albedo_bounds_l(amb, "light", shade)
    lo1, hi1 = C.albedo_bounds_l(amb, "light")
    assert hi < hi1 - 5.0 and lo < lo1 and hi == pytest.approx(C._l_of_y(
        C.MIST_ALBEDO[1] * shade * max(amb["sky_y"], amb["y"])))
    gen = _gen(cache, corpus)
    a = _blob_alpha(24, 24, rng, peak=0.95)
    c = np.full((24, 24, 3), 128.0, np.float32)
    for xy, ceil in (((253, 193), hi), ((48, 168), hi1)):
        _col, _a, info = gen._colour(np.random.default_rng(1), frame, a, c, xy, "light", None, u_contrast=1.0,
                                     ambient=amb, colour_rng=np.random.default_rng(2))
        assert info["smoke_lab"][0] <= ceil + 0.5
        assert (info["ambient"]["shade"] < 0.6) == (ceil == hi)


def test_the_sim_density_memo_never_changes_a_tile(cache, corpus, monkeypatch):
    """Round 4g P3m (throughput): the snapshots' density cache (SIM_CACHE_SIZE) is a memo -- a generator that keeps
    one snapshot renders the same tiles as one that keeps SIM_CACHE_SIZE."""
    _sim_density(monkeypatch)  # round 5: a test of the 4.x sim density (generator 5.0.0 places real plumes)
    _lenient_core(monkeypatch)
    assert C.SIM_CACHE_SIZE >= 1024
    big = _gen(cache, corpus, negative_fraction=0.0)
    assert big._sim_cache.capacity == C.SIM_CACHE_SIZE
    monkeypatch.setattr(C, "SIM_CACHE_SIZE", 1)
    small = _gen(cache, corpus, negative_fraction=0.0)
    assert small._sim_cache.capacity == 1
    for i in range(3):
        a, b = big.sample(i, fallback="reserve"), small.sample(i, fallback="reserve")
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_frame_cap_pass_caps_each_bgx_source_too():
    """Ruling 77: a capped source keeps its first max(1, floor(3% x n)) positives over all of its frames; at the cap
    every frame of it is closed, and frames of other sources are untouched."""
    rows = [(i, f"bgx:s/{i % 5}.jpg") for i in range(12)] + [(100 + i, f"c1:{i}") for i in range(188)]
    groups = {f"bgx:s/{k}.jpg": "bg:bgx:s" for k in range(7)}
    over, closed, cap = C.frame_cap_pass(rows, 200, groups=groups)
    assert cap == 4 and over == [6, 7, 8, 9, 10, 11]                      # 3% of 200 = 6 for the source
    assert closed == set(groups)                                          # its unused frames 5, 6 are closed too
    over2, closed2, _ = C.frame_cap_pass(rows, 200)
    assert over2 == [] and not closed2


def test_frame_cap_flatten_holds_each_bgx_source_under_its_cap():
    """Ruling 77: the flattened weights hold a bgx source's expected share under BGX_SOURCE_CAP_SHARE x
    FRAME_CAP_MARGIN, the frames of other datasets taking the rest."""
    g = _fake_cells(n_thin=300)
    for k in range(2, 42):                                                # 40 frames of one bgx source
        g.backgrounds[k].update(key=f"bgx:s/{k}.jpg", group="bg:bgx:s", dataset="bgx")
    g._pools["pos:cver"][5] = {"names": ["a", "bgx", "b"], "frames": [np.arange(0, 2), np.arange(2, 42),
                                                                      np.arange(42, 300)]}
    C.CompositeGenerator._flatten_frames(g, {"a": 1.0, "b": 1.0, "bgx": 5.0}, 1.0)
    gcap = C.BGX_SOURCE_CAP_SHARE * C.FRAME_CAP_MARGIN
    assert g.frame_cap["bgx_source_expected_max_share"] <= gcap * 1.01
    assert g.frame_cap["expected_max_share"] <= C.FRAME_CAP_SHARE * C.FRAME_CAP_MARGIN * 1.01
    frs, q = g._frame_p[("pos:cver", 5)]
    assert abs(float(q.sum()) - 1.0) < 1e-9
    share = float(0.5 * q[(frs >= 2) & (frs < 42)].sum())
    assert share <= gcap * 1.01

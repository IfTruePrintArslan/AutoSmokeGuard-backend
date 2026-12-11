"""Round 7 (ruling 80): the real-frame pool, the pseudo-label rule r7-1 and the label-QA sheets."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from mlcore.training import real_frames as RF
from mlcore.training import real_plumes as RP

H, W = 240, 360            # 12 x 8 cells of 30 x 30 px


def _cells(spec):
    return RP.parse_cells(spec)


def _frame(dark_rect=(90, 90, 180, 150), bright_rect=(180, 90, 210, 120), level=150, smoke=110):
    """A grey frame (L ~ level) with a dark smoke patch and, beside it, a brighter-than-ring patch."""
    img = np.full((H, W, 3), level, np.uint8)
    x0, y0, x1, y1 = dark_rect
    img[y0:y1, x0:x1] = smoke
    bx0, by0, bx1, by1 = bright_rect
    img[by0:by1, bx0:bx1] = 220
    return img


def _grid(hot):
    """A DB-Net-like block grid (the frame's 16-px blocks at its own 960 x 540 area scale) hot on *hot* (x0, y0, x1,
    y1 in frame px)."""
    from mlcore.dbnet import input_size

    iw, ih = input_size(H, W)
    g = np.zeros((ih // 16, iw // 16), np.float32)
    sx, sy = g.shape[1] / W, g.shape[0] / H
    for x0, y0, x1, y1, p in hot:
        g[int(y0 * sy):int(np.ceil(y1 * sy)), int(x0 * sx):int(np.ceil(x1 * sx))] = p
    return g


def test_any_cutout_pool_and_a_second_plumebox_batch_continue_the_ids(tmp_path):
    """Ruling 80: the pool takes every cut-out grade (``"cutout": "any"``); a second plume-box batch numbers its
    sheets on from the first and names its own answer folder."""
    g = {"verdict": "exhaust", "real_photo": True, "conf": 2}
    assert not RP.grade_eligible({**g, "cutout": "poor"}) and RP.grade_eligible({**g, "cutout": "poor"}, cutout=None)
    assert RP.grade_eligible({**g, "cutout": ""}, cutout=None) and not RP.grade_eligible({**g, "conf": 1}, cutout=None)
    (tmp_path / "data").mkdir()
    key, grades = {}, {}
    for n, cut in enumerate(("good", "poor", "", "poor")):
        sid = f"s_{n:04d}"
        cv2.imwrite(str(tmp_path / "data" / f"{sid}.png"), np.full((48, 64, 3), 30 * n, np.uint8))
        key[sid] = {"id": sid, "file": f"{sid}.png", "src": f"v{n % 2}"}
        grades[sid] = {**g, "cutout": cut, "note": "vapour trail" if n == 3 else ""}
    (tmp_path / "map.json").write_text(json.dumps(key))
    (tmp_path / "g.json").write_text(json.dumps({"items": grades}))
    spec = {"name": "s2", "map": "map.json", "grades": ["g.json"], "root": "data", "source_fields": ["src"]}
    assert [c["screen_id"] for c in RP.pool_candidates(spec, tmp_path)[0]] == ["s_0000"]
    pool = RP.select_pool([dict(spec, cutout="any")], tmp_path, box_cap=0)
    assert sorted(f["screen_id"] for f in pool["frames"]) == ["s_0000", "s_0001", "s_0002"]   # the vapour note out
    out = RP.make_plumebox_sheets(pool["frames"], None, tmp_path / "sheets", tmp_path / "key.json", by_source=True,
                                  first=254, answer_dir="r7", what="round 7, ruling 80")
    k = json.loads((tmp_path / "key.json").read_text())
    assert sorted(k["items"]) == ["p_0254", "p_0255", "p_0256"] and k["first"] == 254 and "round 7" in k["what"]
    assert out["halves"][0]["first"] == "p_0254" and out["halves"][-1]["last"] == "p_0256"
    readme = (tmp_path / "sheets" / "README.txt").read_text()
    assert "_grader/r7/plumebox_<grader>.json" in readme and "p_0254-p_0256" in readme and '"p_0254"' in readme


def test_the_core_is_dbnet_and_contrast_inside_the_plume_cells_only():
    """Rule r7-1: 255 where DB-Net >= DB_TAU and the smoothed luminance departs from the ring in the plume's
    polarity, inside the plume cells; ignore on the rest of the plume cells and the 1-cell ring; 0 elsewhere --
    DB-Net firing outside the plume cells, or on the opposite polarity, never makes a core."""
    img = _frame()
    region = {"plume": _cells(["D4:F5"]), "vehicle": _cells(["F3:G5", "K1:L2"])}   # plume x 90-180, y 90-150
    grid = _grid([(90, 90, 210, 150, 0.9), (300, 0, 360, 60, 0.95)])          # also hot far away, over the frame
    mask, info = RF.pseudo_label(img, grid, region)
    plume = RP.cells_mask(region["plume"], (H, W))
    near = RP.cells_mask(RF.dilate_cells(region["plume"]), (H, W))
    core = mask == RF.MASK_SMOKE
    assert set(np.unique(mask)) <= {0, RF.MASK_IGNORE, RF.MASK_SMOKE}
    assert core.any() and not (core & ~plume).any()                           # inside the plume cells only
    assert info["polarity"] == "dark" and info["rule"] == RF.LABEL_RULE
    assert core[100:140, 100:170].mean() > 0.9                                # the dark patch, away from its edges
    assert not core[90:120, 180:210].any()                                    # brighter than the ring: not core
    assert (mask[near & ~core] == RF.MASK_IGNORE).all() and (mask[~near] == 0).all()
    assert (mask[0:60, 300:360] == 0).all()                                   # DB-Net hot, a vehicle cell: 0
    assert info["coverage"] == pytest.approx(core.sum() / plume.sum(), abs=1e-4)
    assert info["core_px"] == int(core.sum()) and info["plume_px"] == int(plume.sum())
    # a light plume over a darker ring: the polarity follows the plume
    light = np.full((H, W, 3), 90, np.uint8)
    light[90:150, 90:180] = 160
    m2, i2 = RF.pseudo_label(light, _grid([(90, 90, 180, 150, 0.9)]), region)
    assert i2["polarity"] == "light" and (m2[100:140, 100:170] == RF.MASK_SMOKE).mean() > 0.9


def test_the_core_needs_dbnet_contrast_and_more_than_one_block():
    region = {"plume": _cells(["D4:F5"]), "vehicle": set()}
    img = _frame()
    low = RF.pseudo_label(img, _grid([(90, 90, 180, 150, RF.DB_TAU - 0.05)]), region)[0]
    assert not (low == RF.MASK_SMOKE).any()                                   # DB-Net below DB_TAU
    flat = RF.pseudo_label(np.full((H, W, 3), 150, np.uint8), _grid([(90, 90, 180, 150, 0.9)]), region)[0]
    assert not (flat == RF.MASK_SMOKE).any()                                  # no contrast with the ring
    speck = np.full((H, W, 3), 150, np.uint8)
    speck[118:121, 128:131] = 110                                             # 3 x 3 px: under one block
    m, info = RF.pseudo_label(speck, _grid([(90, 90, 180, 150, 0.9)]), region)
    assert RF.block_px((H, W)) > 25 and info["core_px"] == 0 and info["coverage"] == 0.0
    assert RF.dilate_cells({(0, 0)}) == {(0, 0), (1, 0), (0, 1), (1, 1)}


def _write_case(tmp_path, n=3):
    """A plume-box key and answers for *n* frames (the last one skipped), and their DB-Net grids."""
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "grids").mkdir(exist_ok=True)
    items, ans = {}, {}
    for k in range(n):
        pid, ref = f"p_{k:04d}", f"s2:s_{k:04d}"
        path = tmp_path / "data" / f"s_{k:04d}.png"
        img = _frame() if k != 1 else np.full((H, W, 3), 150, np.uint8)      # frame 1: no contrast -> no core
        cv2.imwrite(str(path), img)
        items[pid] = {"ref": ref, "path": str(path), "sha256": RP._sha256(path), "screen": "s2", "source": f"v{k}"}
        np.savez_compressed(tmp_path / "grids" / f"s2__s_{k:04d}.npz", grid=_grid([(90, 90, 180, 150, 0.9)]),
                            shape=np.array([H, W]))
        ans[pid] = {"status": "ok" if k < n - 1 else "skip", "plume_cells": ["D4:F5"], "exhaust_cell": "D5",
                    "vehicle_cells": ["G4:H5"], "emitter": "tailpipe", "behind": "plain", "conf": 3}
    (tmp_path / "key.json").write_text(json.dumps({"items": items}))
    (tmp_path / "a.json").write_text(json.dumps({"grader": "A", "items": ans}))
    return items


def test_labels_and_label_qa_sheets_end_to_end(tmp_path):
    """Plume-box key + answers + DB-Net grids -> masks and labels.json (rule, constants, per-frame coverage); QA
    sheets for the frames with a core (ids from ``first``; a frame with no core is not shown), a key that refuses
    a frame or an id twice; the prereg's keep rule on the answers."""
    _write_case(tmp_path)
    res = RF.build_labels(tmp_path / "key.json", [tmp_path / "a.json"], tmp_path / "grids", tmp_path / "lab")
    assert res["counts"] == {"labelled": 2, "zero_core": 1, "no_region": 1} and res["frames"] == 2
    doc = json.loads((tmp_path / "lab" / "labels.json").read_text())
    assert doc["rule"] == RF.LABEL_RULE and doc["constants"]["db_tau"] == RF.DB_TAU
    assert doc["items"]["p_0000"]["coverage"] > 0.3 and doc["items"]["p_0001"]["core_px"] == 0
    m = cv2.imread(str(tmp_path / "lab" / doc["items"]["p_0000"]["mask"]), cv2.IMREAD_GRAYSCALE)
    assert m.shape == (H, W) and (m == RF.MASK_SMOKE).any() and (m == RF.MASK_IGNORE).any()
    again = RF.build_labels(tmp_path / "key.json", [tmp_path / "a.json"], tmp_path / "grids", tmp_path / "lab")
    assert again["counts"]["already"] == 2                                    # extended, never redone
    qa = RF.make_label_qa(tmp_path / "lab", tmp_path / "qa", tmp_path / "qakey.json", first=0)
    assert qa["sheets"] == 1 and qa["first"] == "l_0000" and qa["zero_core"] == ["p_0001"]
    key = json.loads((tmp_path / "qakey.json").read_text())
    assert key["items"]["l_0000"]["pid"] == "p_0000" and key["batches"][0]["zero_core_not_shown"] == 1
    sheet = cv2.imread(str(tmp_path / "qa" / "l_0000.jpg"))
    assert sheet is not None and sheet.shape[1] == RF.QA_W + 16
    readme = (tmp_path / "qa" / "README_l_0000.txt").read_text()
    assert all(v in readme for v in RF.QA_VERDICTS) and "_grader/r7/labelqa_<grader>.json" in readme
    with pytest.raises(ValueError):
        RF.make_label_qa(tmp_path / "lab", tmp_path / "qa", tmp_path / "qakey.json", pids=["p_0000"], first=5)
    with pytest.raises(ValueError):
        RF.make_label_qa(tmp_path / "lab", tmp_path / "qa", tmp_path / "qakey.json", pids=[], first=0)
    for g, v in (("A", "OK"), ("B", "UNDER")):
        (tmp_path / f"qa_{g}.json").write_text(json.dumps({"grader": g, "items": {"l_0000": {"verdict": v}}}))
    verdicts = RF.load_qa([tmp_path / "qa_A.json", tmp_path / "qa_B.json"], key["items"])
    assert RF.qa_kept(verdicts) == {"l_0000"}
    assert RF.qa_kept({"l_0000": ["OK", "OVER"], "l_0001": ["OK"], "l_0002": ["UNDER", "UNDER"]}) == {"l_0002"}
    (tmp_path / "bad.json").write_text(json.dumps({"items": {"l_0000": {"verdict": "maybe"}}}))
    with pytest.raises(ValueError):
        RF.load_qa([tmp_path / "bad.json"], key["items"])


def test_a_grid_of_another_frame_size_is_refused(tmp_path):
    np.savez_compressed(tmp_path / "s2__s_0000.npz", grid=np.zeros((4, 4), np.float32), shape=np.array([10, 20]))
    with pytest.raises(ValueError):
        RF.load_grid(tmp_path, "s2:s_0000", (240, 360))
    assert RF.load_grid(tmp_path, "s2:s_0000", (10, 20)).shape == (4, 4)


# --------------------------------------------------------------------------- #
# p7: the kept list, the tile index and the tiles (ruling 81)
# --------------------------------------------------------------------------- #

def _labelled(tmp_path, sources=("v0", "v1", "v2", "v3", "v7", "v8")):
    """labels.json + masks for one frame per source (every one with a core), and their QA key (l ids in order)."""
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "grids").mkdir(exist_ok=True)
    items, ans = {}, {}
    for k, src in enumerate(sources):
        pid, ref = f"p_{k:04d}", f"s2:s_{k:04d}"
        path = tmp_path / "data" / f"s_{k:04d}.png"
        cv2.imwrite(str(path), _frame())
        items[pid] = {"ref": ref, "path": str(path), "sha256": RP._sha256(path), "screen": "s2", "source": src}
        np.savez_compressed(tmp_path / "grids" / f"s2__s_{k:04d}.npz", grid=_grid([(90, 90, 180, 150, 0.9)]),
                            shape=np.array([H, W]))
        ans[pid] = {"status": "ok", "plume_cells": ["D4:F5"], "exhaust_cell": "D5", "vehicle_cells": ["G4:H5"],
                    "emitter": "tailpipe", "behind": "plain", "conf": 3}
    (tmp_path / "key.json").write_text(json.dumps({"items": items}))
    (tmp_path / "a.json").write_text(json.dumps({"grader": "A", "items": ans}))
    RF.build_labels(tmp_path / "key.json", [tmp_path / "a.json"], tmp_path / "grids", tmp_path / "lab")
    RF.make_label_qa(tmp_path / "lab", tmp_path / "qa", tmp_path / "qakey.json")
    return json.loads((tmp_path / "qakey.json").read_text())["items"]


def _answers(tmp_path, key, verdicts, grader):
    p = tmp_path / f"labelqa_{grader}.json"
    p.write_text(json.dumps({"grader": grader, "items": {lid: {"verdict": v} for lid, v in zip(sorted(key), verdicts)
                                                         if v}}))
    return p


def test_the_kept_list_needs_every_labelled_frame_answered_twice_and_half_kept(tmp_path):
    key = _labelled(tmp_path)
    n = len(key)
    a = _answers(tmp_path, key, ["OK"] * n, "A")
    b_part = _answers(tmp_path, key, ["UNDER"] * (n - 1) + [None], "B")
    with pytest.raises(RF.KeptListError, match="lack two"):
        RF.kept_list(tmp_path / "lab", tmp_path / "qakey.json", [a, b_part], tmp_path / "kept.json")
    assert not (tmp_path / "kept.json").exists()
    b = _answers(tmp_path, key, ["UNDER", "OVER", "OK", "NONE", "OK", "OK"], "B")
    res = RF.kept_list(tmp_path / "lab", tmp_path / "qakey.json", [a, b], tmp_path / "kept.json")
    kept = json.loads((tmp_path / "kept.json").read_text())
    assert res["n_labelled"] == 6 and res["n_kept"] == 4 and not kept["toy"]
    assert kept["kept"] == ["p_0000", "p_0002", "p_0004", "p_0005"] and kept["verdicts"]["OK"] == 9
    low = _answers(tmp_path, key, ["OVER", "OVER", "NONE", "OK", "OK", "OVER"], "C")
    with pytest.raises(RF.KeptListError, match="prereg's stop"):
        RF.kept_list(tmp_path / "lab", tmp_path / "qakey.json", [a, low], tmp_path / "kept2.json")
    with pytest.raises(ValueError, match="twice"):
        RF.load_qa([a, a], key)
    toy = RF.kept_list(tmp_path / "lab", tmp_path / "qakey.json", [], tmp_path / "toy.json", toy_all=True)
    assert toy["toy"] and toy["n_kept"] == 6
    assert kept["kept_sources"] == {"v0": 1, "v2": 1, "v7": 1, "v8": 1} and kept["excluded_dropped"] == []
    assert RF.main(["kept", "--labels", str(tmp_path / "lab"), "--key", str(tmp_path / "qakey.json"),
                    "--answers", str(a), "--out", str(tmp_path / "k3.json")]) == 3


def test_an_exclusion_after_the_qa_sheets_drops_the_frame_from_the_kept_list_and_the_index(tmp_path, monkeypatch):
    """Ruling 82c: a frame excluded after its labels and QA sheets exist is neither required nor kept nor indexed;
    its answers stay valid input."""
    key = _labelled(tmp_path)
    cache, assets = _negatives(tmp_path)
    a = _answers(tmp_path, key, ["OK"] * len(key), "A")
    b = _answers(tmp_path, key, ["OK"] * (len(key) - 1) + [None], "B")      # p_0005 unanswered by B
    with pytest.raises(RF.KeptListError, match="lack two"):
        RF.kept_list(tmp_path / "lab", tmp_path / "qakey.json", [a, b], tmp_path / "kept.json")
    monkeypatch.setitem(RF.EXCLUDED_PIDS, "p_0005", "burnout (test)")
    res = RF.kept_list(tmp_path / "lab", tmp_path / "qakey.json", [a, b], tmp_path / "kept.json")
    kept = json.loads((tmp_path / "kept.json").read_text())
    assert res["n_labelled"] == 5 and kept["excluded_dropped"] == ["p_0005"] and "p_0005" not in kept["kept"]
    RF.build_index(tmp_path / "lab", cache, assets, tmp_path / "grids", tmp_path / "index.json")
    idx = json.loads((tmp_path / "index.json").read_text())
    assert "p_0005" not in {f["id"] for f in idx["frames"]} and sum(f["kind"] == "pos" for f in idx["frames"]) == 5


def _negatives(tmp_path):
    """A composite-like cache: bgx and mined background rows (one mined frame no longer in the cache), their frames
    and DB-Net grids (hot under the vehicle on even frames, cold on odd ones)."""
    cache, assets = tmp_path / "cache", tmp_path / "assets"
    (assets / "f").mkdir(parents=True)
    cache.mkdir()
    rows, mined = [], []
    det = {"bbox": {"x": 150, "y": 60, "w": 80, "h": 60}, "vehicle_type": "car", "confidence": 0.9,
           "p_view": [0.9, 0.03, 0.03, 0.04]}
    for k in range(8):
        kind = "bgx" if k < 4 else "c1_pakistan"
        key = f"{kind}:f{k}.jpg"
        path = assets / "f" / f"f{k}.jpg"
        cv2.imwrite(str(path), np.full((H, W, 3), 60 + 10 * k, np.uint8))
        group = f"bg:bgx:g{k}" if kind == "bgx" else f"bg:c1_pakistan:yt:m{k}"
        rows.append({"key": key, "dataset": kind, "rel": f"f/f{k}.jpg", "group": group, "sha256": RP._sha256(path),
                     "shape": [H, W], "detections": [det]})
        hot = [(160, 125, 220, 150, 0.95)] if k % 2 == 0 else []
        np.savez_compressed(tmp_path / "grids" / f"{RF._key_name(key)}.npz", grid=_grid(hot), shape=np.array([H, W]))
        if kind != "bgx":
            mined.append({"key": key, "split": "train", "shape": [H, W], "regions": []})
    mined.append({"key": "c1_pakistan:gone.jpg", "split": "train", "shape": [H, W], "regions": []})
    (cache / "backgrounds.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (cache / "mined_negatives.jsonl").write_text("\n".join(json.dumps(r) for r in mined) + "\n")
    return cache, assets


def test_the_index_holds_c_ver_crops_per_geometry_split_by_source(tmp_path):
    _labelled(tmp_path)
    cache, assets = _negatives(tmp_path)
    res = RF.build_index(tmp_path / "lab", cache, assets, tmp_path / "grids", tmp_path / "index.json")
    c = res["counts"]
    assert c["pos"] == 6 and c["bgx"] == 4 and c["mined"] == 4 and c["mined_not_in_cache"] == 1
    assert c["bgx_rear_only"] == 2 and c["mined_rear_only"] == 2 and c.get("pos_no_region", 0) == 0
    idx = json.loads((tmp_path / "index.json").read_text())
    frames = {f["id"]: f for f in idx["frames"]}
    pos = frames["p_0000"]
    for tag, _thr, _share in RF.GEOMETRY:
        (x0, y0, x1, y1), = pos["boxes"][tag]                 # one region over the plume, bbox + 10 %
        assert x0 < 90 <= 180 < x1 and y0 < 90 <= 150 < y1 and x1 - x0 < 140
    assert pos["core_box"][0] <= 100 and pos["mask"].endswith("p_0000.png")
    hot, cold = frames["bgx:f0.jpg"], frames["bgx:f1.jpg"]
    assert hot["boxes"]["0.7"] and not cold["boxes"]["0.7"] and cold["rear"]
    rx0, ry0, rx1, ry1 = cold["rear"][0]
    assert rx0 < 150 and rx1 > 230 and ry0 >= 60 and ry1 > 120       # the product's exhaust ROI of the rear view
    assert {f["split"] for f in idx["frames"]} == {"train", "val"}
    assert all(f["split"] == RF.p7_split(f["source"]) for f in idx["frames"])
    assert frames["c1_pakistan:f4.jpg"]["source"] == "yt:m4" and RF.p7_split("v1") == "val"


def test_tiles_follow_the_mix_the_geometry_and_the_kept_list(tmp_path):
    """Allocation by the mix, draws fixed by (seed, epoch), the geometry fallbacks, positives only from the kept
    frames, the masks cut with the crop; the tensors as every dataset makes them."""
    _labelled(tmp_path)
    cache, assets = _negatives(tmp_path)
    RF.build_index(tmp_path / "lab", cache, assets, tmp_path / "grids", tmp_path / "index.json")
    idx = json.loads((tmp_path / "index.json").read_text())
    for f in idx["frames"]:
        if f["id"] == "p_0002":
            f["boxes"] = {"0.7": [], "0.4": f["boxes"]["0.4"]}       # 0.4 only
        if f["id"] == "p_0003":
            f["boxes"] = {"0.7": [], "0.4": []}                      # no region: its core box
    (tmp_path / "index.json").write_text(json.dumps(idx))
    train_pos = {f["id"] for f in idx["frames"] if f["kind"] == "pos" and f["split"] == "train"}
    kept = sorted(train_pos - {"p_0000"})
    ds = RF.RealFrameTiles(tmp_path / "index.json", "train", RF.P7_MIXES["p7A"], 200, 7, kept=kept)
    assert ds.alloc == {"pos": 100, "bgx": 50, "mined": 50} and len(ds) == 200
    assert {f["id"] for f in ds.frames["pos"]} == set(kept)
    g = ds.geometry_counts()
    assert set(g) == set(RF.KINDS) and sum(g["pos"].values()) == 100
    assert set(g["pos"]) == {"0.7", "0.4", "0.4_for_0.7", "core_box"} and "rear" in g["bgx"]
    drew_07 = g["pos"]["0.7"] + g["pos"]["0.4_for_0.7"]                 # the frames with a region: 75 % at 0.7
    assert 0.6 < drew_07 / (100 - g["pos"]["core_box"]) < 0.9
    again = RF.RealFrameTiles(tmp_path / "index.json", "train", RF.P7_MIXES["p7A"], 200, 7, kept=kept)
    assert again._plan == ds._plan
    ds.set_epoch(1)
    assert ds._plan != again._plan and ds.manifest()["geometry"]["epoch"] == 1
    fixed = RF.RealFrameTiles(tmp_path / "index.json", "val", RF.P7_MIXES["p7A"], 20, 8, resample=False)
    before = list(fixed._plan)
    fixed.set_epoch(3)
    assert fixed._plan == before
    seen = set()
    for i in range(len(ds)):
        kind = ds._plan[i][0]
        if kind in seen:
            continue
        tile, mask = ds._read(i)
        assert tile.shape == (RF.P7_TILE, RF.P7_TILE, 3) and mask.shape == (RF.P7_TILE, RF.P7_TILE)
        assert (mask == RF.MASK_SMOKE).any() if kind == "pos" else not mask.any()
        seen.add(kind)
    assert seen == set(RF.KINDS)
    x, y = ds[0]
    assert tuple(x.shape) == (3, RF.P7_TILE, RF.P7_TILE) and tuple(y.shape) == (1, RF.P7_TILE, RF.P7_TILE)
    with pytest.raises(ValueError, match="no pos frames"):
        RF.RealFrameTiles(tmp_path / "index.json", "train", RF.P7_MIXES["p7A"], 10, 1, kept=[])
    assert RF.to_tile(np.zeros((40, 600, 3), np.uint8)).shape == (RF.P7_TILE, RF.P7_TILE, 3)


def test_train_unet_real_frames_mode_end_to_end(tmp_path, monkeypatch):
    """--dataset real_frames: a toy kept list needs --limit; p7B draws its v2 share from smoke_synth; the checkpoint
    records the mix, the kept list, the val tiles' digest and every epoch's geometry draws."""
    from mlcore.training import train_unet as T

    _labelled(tmp_path)
    cache, assets = _negatives(tmp_path)
    RF.build_index(tmp_path / "lab", cache, assets, tmp_path / "grids", tmp_path / "index.json")
    RF.kept_list(tmp_path / "lab", None, [], tmp_path / "kept.json", toy_all=True)
    synth = tmp_path / "synth"
    for split in ("train", "val"):
        (synth / split / "images").mkdir(parents=True)
        (synth / split / "masks").mkdir(parents=True)
        for k in range(6):
            cv2.imwrite(str(synth / split / "images" / f"{k:06d}.png"), np.full((256, 256, 3), 40 * k, np.uint8))
            cv2.imwrite(str(synth / split / "masks" / f"{k:06d}.png"), np.full((256, 256), 255 * (k % 2), np.uint8))
    monkeypatch.setattr(T, "get_device", lambda: __import__("torch").device("cpu"))
    opts = {"index": str(tmp_path / "index.json"), "kept": str(tmp_path / "kept.json"), "mix": "p7B",
            "train": 4000, "val": 1000}
    with pytest.raises(ValueError, match="toy"):
        T.train(dataset_root=synth, out_path=tmp_path / "m.pt", epochs=1, data_source="real_frames", composite=opts)
    with pytest.raises(ValueError, match="contradicts"):
        T.train(dataset_root=synth, out_path=tmp_path / "m.pt", epochs=1, limit=20, data_source="real_frames",
                composite=opts, synth_mix=0.3)
    with pytest.raises(ValueError, match="shipped"):
        T.train(dataset_root=synth, out_path=tmp_path / "smoke_unet.pt", epochs=1, limit=20,
                data_source="real_frames", composite=opts)
    out = tmp_path / "cand.pt"
    summary = T.train(dataset_root=synth, out_path=out, epochs=2, batch_size=4, limit=20, warmup_epochs=1,
                      data_source="real_frames", composite=opts, select="val_loss", patience=100, base=8)
    assert summary["train_tiles_per_epoch"] == 20 and summary["val_tiles"] == 5 and summary["best_epoch"] >= 1
    blob = __import__("torch").load(str(out), map_location="cpu", weights_only=False)
    man = blob["dataset_manifest"]
    assert man["data_source"] == "real_frames" and man["train"]["mix"] == "p7B" and man["train"]["kept_file"]["toy"]
    assert man["mix"]["synth_tiles"] == 3 and man["train"]["tiles"] == 17
    assert man["val"]["v2_tiles"] == 1 and man["val"]["frozen_sha256"] == summary["val_sha256"]
    assert all(set(h["geometry"]) <= set(RF.KINDS) for h in blob["history"])
    assert man["train"]["geometry"]["planned"] == [list(g) for g in RF.GEOMETRY]
    assert all(sum(h["pos_source_tiles"].values()) == man["train"]["alloc"]["pos"] for h in blob["history"])
    assert man["train"]["pos_sampling"].startswith("source first") and man["train"]["pos_source_shares"]


# --------------------------------------------------------------------------- #
# ruling 82: exclusions, source-first sampling, the DB-Net anchor and stale QA
# --------------------------------------------------------------------------- #

def test_excluded_frames_never_become_positives(tmp_path, monkeypatch):
    """Ruling 82/82b: listed ids, and frames a plume-box grader noted as burnout / tyre smoke / steam, are left out
    -- also when they were labelled before (their mask goes); a tyre merely in view is not a reason."""
    assert {"p_0614", "p_0397", "p_0398", "p_0400", "p_0406"} <= set(RF.EXCLUDED_PIDS)
    assert {f"p_{i:04d}" for i in range(420, 446)} <= set(RF.EXCLUDED_PIDS)
    assert {"p_0147", "p_0148", "p_0149"} <= set(RF.EXCLUDED_PIDS) and len(RF.EXCLUDED_PIDS) == 34    # 82c
    assert "p_0235" not in RF.EXCLUDED_PIDS and "p_0236" not in RF.EXCLUDED_PIDS
    _write_case(tmp_path, n=4)
    ans = json.loads((tmp_path / "a.json").read_text())
    ans["items"]["p_0000"]["note"] = "thin bluish smoke at the tip; seen against tyre and bumper"
    ans["items"]["p_0002"]["note"] = "Burnout: white tyre smoke at the rear wheels"
    (tmp_path / "a.json").write_text(json.dumps(ans))
    res = RF.build_labels(tmp_path / "key.json", [tmp_path / "a.json"], tmp_path / "grids", tmp_path / "lab")
    doc = json.loads((tmp_path / "lab" / "labels.json").read_text())
    assert res["counts"]["excluded"] == 1 and "p_0002" in doc["excluded"] and "p_0002" not in doc["items"]
    assert "p_0000" in doc["items"] and "tyre smoke" in doc["excluded"]["p_0002"]
    mask = tmp_path / "lab" / doc["items"]["p_0000"]["mask"]
    assert mask.is_file()
    monkeypatch.setitem(RF.EXCLUDED_PIDS, "p_0000", "not a road vehicle (test)")
    RF.build_labels(tmp_path / "key.json", [tmp_path / "a.json"], tmp_path / "grids", tmp_path / "lab")
    doc = json.loads((tmp_path / "lab" / "labels.json").read_text())
    assert "p_0000" not in doc["items"] and doc["excluded"]["p_0000"] == "not a road vehicle (test)"
    assert not mask.exists()
    for note, out in (("steam from the radiator", True), ("tire smoke", True), ("burn-out", True),
                      ("black smoke over the tyre", False), ("steamroller", True)):
        assert bool(RF.PLUMEBOX_NOTE_DROP.search(note)) is out, note


def test_positives_are_drawn_by_source_first_in_train_and_val(tmp_path):
    """Ruling 82: a source with many near-duplicate frames gets no more positive tiles than a one-frame source;
    the same rule for the fixed val mix; per-source tiles recorded in the manifest."""
    srcs = ("v0",) + ("v2",) * 12 + ("v3",) + ("v1",) + ("v7",) * 8      # v1, v7: val
    _labelled(tmp_path, sources=srcs)
    cache, assets = _negatives(tmp_path)
    RF.build_index(tmp_path / "lab", cache, assets, tmp_path / "grids", tmp_path / "index.json")
    ds = RF.RealFrameTiles(tmp_path / "index.json", "train", RF.P7_MIXES["p7A"], 600, 3)
    tiles = ds.source_counts()
    assert set(tiles) == {"v0", "v2", "v3"} and sum(tiles.values()) == ds.alloc["pos"] == 300
    assert all(60 < n < 140 for n in tiles.values()), tiles            # frame-uniform would give v2 ~ 257
    man = ds.manifest()
    assert man["pos_source_frames"] == {"v0": 1, "v2": 12, "v3": 1} and man["pos_source_tiles"] == tiles
    assert sum(man["pos_source_shares"].values()) == pytest.approx(1.0, abs=1e-3)
    used = {fi for kind, fi, *_r in ds._plan if kind == "pos" and ds.frames["pos"][fi]["source"] == "v2"}
    assert len(used) >= 10                                              # inside the source: every frame in turn
    val = RF.RealFrameTiles(tmp_path / "index.json", "val", RF.P7_MIXES["p7A"], 200, 4, resample=False)
    vt = val.source_counts()
    assert set(vt) == {"v1", "v7"} and abs(vt["v1"] - vt["v7"]) < 0.3 * sum(vt.values())


def test_the_dbnet_block_anchor_and_labels_changed_after_their_qa(tmp_path):
    """DB-Net's block j answers for the input around pixel 16 j (its stride-2 layers), so the block -> pixel map
    centres each block's value there (anchor 0 is the plain resize); labels made with another anchor are not
    extended; a QA key binds each sheet to its mask's sha256, and the kept list refuses answers to a changed mask."""
    g = np.zeros((34, 60), np.float32)
    g[10, 20] = 1.0
    ys, xs = np.mgrid[0:544, 0:960]
    for anchor, (cy, cx) in ((0.0, (167.5, 327.5)), (RF.DBNET_ANCHOR_BLOCKS, (160.0, 320.0))):
        P = RF.frame_prob(g, (544, 960), anchor=anchor)
        assert (P * ys).sum() / P.sum() == pytest.approx(cy, abs=0.05)
        assert (P * xs).sum() / P.sum() == pytest.approx(cx, abs=0.05)
    r = np.random.default_rng(0).random((21, 31)).astype(np.float32)
    assert np.abs(RF.frame_prob(r, (334, 499), anchor=0.0) - cv2.resize(r, (499, 334))).max() < 1e-4
    assert RF.frame_prob(r, (334, 499)).shape == (334, 499)
    key = _labelled(tmp_path)
    assert all(len(v["mask_sha256"]) == 64 for v in key.values())
    a = _answers(tmp_path, key, ["OK"] * len(key), "A")
    b = _answers(tmp_path, key, ["OK"] * len(key), "B")
    assert RF.kept_list(tmp_path / "lab", tmp_path / "qakey.json", [a, b], tmp_path / "k.json")["n_kept"] == 6
    doc = json.loads((tmp_path / "lab" / "labels.json").read_text())
    assert doc["dbnet_anchor_blocks"] == RF.DBNET_ANCHOR_BLOCKS and doc["schema"] == RF.LABEL_SCHEMA
    m = tmp_path / "lab" / doc["items"]["p_0003"]["mask"]
    mk = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE)
    mk[0, 0] = RF.MASK_SMOKE
    cv2.imwrite(str(m), mk)
    with pytest.raises(RF.KeptListError, match="changed since"):
        RF.kept_list(tmp_path / "lab", tmp_path / "qakey.json", [a, b], tmp_path / "k2.json")
    old = {**doc, "schema": "asg.r7_labels/1"}
    old.pop("dbnet_anchor_blocks")
    (tmp_path / "lab" / "labels.json").write_text(json.dumps(old))
    with pytest.raises(ValueError, match="anchor"):
        RF.build_labels(tmp_path / "key.json", [tmp_path / "a.json"], tmp_path / "grids", tmp_path / "lab")
    with pytest.raises(ValueError, match="start a new key"):
        RF.make_label_qa(tmp_path / "lab", tmp_path / "qa", tmp_path / "qakey.json", pids=[], first=99)

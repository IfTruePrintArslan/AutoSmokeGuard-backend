"""p18 (prereg 2026-12-13): r6c 3D synthetic plumes and their paired clean backgrounds (r6cc) in the p7 tile index,
the p18 mixes and the trainer's p18 arms."""

from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pytest

from mlcore.training import real_frames as RF
from mlcore.training import real_plumes as RP

H, W = 240, 360
VEHICLE = [150.0, 60.0, 80.0, 60.0]          # x, y, w, h
CORE = (150, 120, 230, 170)                  # alpha 200 / 255: smoke
BAND = (140, 110, 240, 180)                  # alpha 15 / 255 = 0.059: ignored
FAINT = (130, 100, 250, 190)                 # alpha 5 / 255 = 0.020: 0


def _grid(hot):
    from mlcore.dbnet import input_size

    iw, ih = input_size(H, W)
    g = np.zeros((ih // 16, iw // 16), np.float32)
    sx, sy = g.shape[1] / W, g.shape[0] / H
    for x0, y0, x1, y1, p in hot:
        g[int(y0 * sy):int(np.ceil(y1 * sy)), int(x0 * sx):int(np.ceil(x1 * sx))] = p
    return g


def _src(split, prefix):
    """A source name that :func:`p7_split` sends to *split*."""
    return next(f"{prefix}{i}" for i in range(1000) if RF.p7_split(f"{prefix}{i}") == split)


def _alpha():
    a = np.zeros((H, W), np.uint8)
    for (x0, y0, x1, y1), v in ((FAINT, 5), (BAND, 15), (CORE, 200)):
        a[y0:y1, x0:x1] = v
    return a


def _base(tmp_path, bgx_val_source):
    """A p8-like base index: pos, bgx, mined, n8, n8r in both splits (one bgx source is *bgx_val_source*)."""
    d = tmp_path / "base"
    d.mkdir()
    neg = d / "neg.jpg"
    cv2.imwrite(str(neg), np.full((H, W, 3), 90, np.uint8))
    pos, mask = d / "pos.jpg", d / "pos_mask.png"
    cv2.imwrite(str(pos), np.full((H, W, 3), 120, np.uint8))
    m = np.zeros((H, W), np.uint8)
    m[90:150, 90:180] = RF.MASK_SMOKE
    cv2.imwrite(str(mask), m)
    frames = []
    for split in ("train", "val"):
        s = _src(split, "v")
        frames.append({"kind": "pos", "id": f"p_{split}", "ref": f"s2:{split}", "path": str(pos), "shape": [H, W],
                       "source": s, "split": split, "mask": str(mask), "boxes": {"0.7": [[80, 80, 200, 160]],
                                                                                  "0.4": []},
                       "core_box": [90, 90, 180, 150], "coverage": 0.3})
        for kind in ("bgx", "mined", "n8"):
            src = bgx_val_source if (kind == "bgx" and split == "val") else _src(split, f"{kind}_")
            frames.append({"kind": kind, "id": f"{kind}_{split}", "ref": f"{kind}_{split}", "path": str(neg),
                           "shape": [H, W], "source": src, "split": split,
                           "boxes": {"0.7": [[100, 100, 200, 200]], "0.4": []}, "rear": [[150, 120, 230, 150]]})
        frames.append({"kind": "n8r", "id": f"n8r_{split}#0", "ref": f"n8r_{split}", "path": str(neg),
                       "shape": [H, W], "source": _src(split, "r_"), "split": split, "origin": "bgx",
                       "vehicle": {"x": 150, "y": 60, "w": 80, "h": 60}, "boxes": {"s0.53": [[150, 110, 230, 160]]},
                       "rear": []})
    doc = {"schema": RF.P7_INDEX_SCHEMA, "label_rule": "r7-1", "n8": {"sha256": "x"}, "counts": {"pos": 2},
           "by_kind_split": {}, "sources": {}, "frames": frames}
    (d / "index.json").write_text(json.dumps(doc))
    return d / "index.json", doc


def _fakes(tmp_path, bgx_val_source):
    """Fakes f000-f004 (f003 not passed); f000 on a bgx background of *bgx_val_source*; f001 and f004 share one
    YouTube background; f002's DB-Net region misses the plume (-> plume-centred crops).  Grids precomputed."""
    fk = tmp_path / "r6c" / "fakes"
    for sub in ("frames", "alpha"):
        (fk / sub).mkdir(parents=True)
    (tmp_path / "bg").mkdir()
    (tmp_path / "grids").mkdir()
    rows = []
    yt = "yt:Ab3_dE5-gH7"
    specs = [("f000", f"bg:bgx:{bgx_val_source}", "bgx", "b0", True),
             ("f001", f"bg:c1_pakistan:{yt}", "c1_pakistan", "b1", True),
             ("f002", "bg:c2_south_asia:yt:Zz9_yY8-xX7", "c2_south_asia", "b2", False),
             ("f003", "bg:c1_pakistan:yt:Qq1_wW2-eE3", "c1_pakistan", "b3", True),
             ("f004", f"bg:c1_pakistan:{yt}", "c1_pakistan", "b1", True)]
    alpha = _alpha()
    for fid, group, ds, bgname, hot in specs:
        bgp = tmp_path / "bg" / f"{bgname}.jpg"
        if not bgp.is_file():
            bg = np.full((H, W, 3), 100 + 10 * int(bgname[1]), np.uint8)
            cv2.rectangle(bg, (150, 60), (230, 120), (40, 40, 40), -1)      # the vehicle
            cv2.imwrite(str(bgp), bg)
        bg = cv2.imread(str(bgp), cv2.IMREAD_COLOR)
        a = alpha.astype(np.float32)[..., None] / 255.0
        fake = (bg.astype(np.float32) * (1 - a) + 230.0 * a).round().astype(np.uint8)
        cv2.imwrite(str(fk / "frames" / f"{fid}.jpg"), fake)
        cv2.imwrite(str(fk / "alpha" / f"{fid}.png"), alpha)
        g = _grid([(*CORE, 0.95)] if hot else [(20, 20, 80, 60, 0.95)])
        np.savez_compressed(tmp_path / "grids" / f"{RF._key_name('r6c:' + fid)}.npz", grid=g,
                            shape=np.array([H, W]))
        rows.append({"id": fid, "sim_id": f"s00{fid[-1]}",
                     "vehicle": {"vid": f"{ds}:{bgname}.jpg#0", "key": f"{ds}:{bgname}.jpg", "path": str(bgp),
                                 "group": group, "dataset": ds, "sha256": RP._sha256(bgp), "shape": [H, W],
                                 "box": list(VEHICLE), "view": "r", "vehicle_type": "car"}})
    (fk / "fakes.json").write_text(json.dumps({"n": len(rows), "fakes": rows}))
    (tmp_path / "grids" / RF.R6C_GRID_RECORD).write_text(json.dumps(   # the grids were made on these frames
        {f"r6c:{r['id']}": RP._sha256(fk / "frames" / f"{r['id']}.jpg") for r in rows}))
    (tmp_path / "r6c" / "pass.json").write_text(json.dumps(["f000", "f001", "f002", "f004"]))
    return fk / "fakes.json", tmp_path / "r6c" / "pass.json"


def _gates(index, g7_hits=0, g7b_matches=0, qa=True):
    """The A1.2 / A1.3 gate files beside *index*, made for it."""
    sha = RP._sha256(index)
    (index.parent / "g7_r6c.json").write_text(json.dumps({"index_sha256": sha, "matches": g7_hits,
                                                          "pass": g7_hits == 0}))
    (index.parent / "g7b_sealed.json").write_text(json.dumps({"index_sha256": sha, "matches": g7b_matches,
                                                             "pass": g7b_matches == 0}))
    if qa:
        RF.make_r6c_qa(index, index.parent / "qa_overlay.jpg")


def _case(tmp_path):
    bgx_val = _src("val", "kv_")
    base, base_doc = _base(tmp_path, bgx_val)
    fakes, passed = _fakes(tmp_path, bgx_val)
    res = RF.build_p18_index(base, [fakes], [passed], tmp_path / "grids", tmp_path / "p18" / "index.json")
    return res, json.loads((tmp_path / "p18" / "index.json").read_text()), base_doc, bgx_val


def test_alpha_label_thresholds_and_the_ignore_band():
    """Smoke at alpha >= 0.10, ignored at 0.03 <= alpha < 0.10, 0 below (uint8 = alpha x 255, or float alpha)."""
    a8 = np.array([[0, 7, 8, 25, 26, 255]], np.uint8)      # 7/255 = .027, 8/255 = .031, 25/255 = .098, 26/255 = .102
    assert RF.alpha_label(a8).tolist() == [[0, 0, RF.MASK_IGNORE, RF.MASK_IGNORE, RF.MASK_SMOKE, RF.MASK_SMOKE]]
    af = np.array([0.0, 0.0299, 0.03, 0.0999, 0.10, 1.0], np.float32)
    assert RF.alpha_label(af).tolist() == [0, 0, RF.MASK_IGNORE, RF.MASK_IGNORE, RF.MASK_SMOKE, RF.MASK_SMOKE]
    assert (RF.R6C_SMOKE_ALPHA, RF.R6C_IGNORE_ALPHA) == (0.10, 0.03)
    lab = RF.alpha_label(_alpha())
    assert (lab[CORE[1]:CORE[3], CORE[0]:CORE[2]] == RF.MASK_SMOKE).all()
    assert lab[BAND[1], BAND[0]] == RF.MASK_IGNORE and lab[FAINT[1], FAINT[0]] == 0 and lab[0, 0] == 0
    assert RF.MASK_IGNORE not in (0, RF.MASK_SMOKE)


def test_p18_mixes_are_the_prereg_table_and_sum_to_one():
    want = {"p18A": {"pos": .30, "r6c": .10, "r6cc": .05, "n8": .15, "n8r": .15, "bgx": .125, "mined": .125},
            "p18B": {"pos": .20, "r6c": .20, "r6cc": .10, "n8": .125, "n8r": .125, "bgx": .125, "mined": .125}}
    for name, mix in want.items():
        got = RF.P7_MIXES[name]
        assert got == mix and math.isclose(sum(got.values()), 1.0, abs_tol=1e-12)
        assert got.get("v2", 0.0) == 0.0 and set(got) <= set(RF.KINDS)
        # all other sources are p8B's (v2 removed)
        assert {k for k in got if k not in ("r6c", "r6cc")} == {k for k in RF.P7_MIXES["p8B"] if k != "v2"}
    assert RF.KINDS[:5] == ("pos", "bgx", "mined", "n8", "n8r")              # p7 / p8 draws unchanged


def test_r6c_and_r6cc_tiles_are_paired_box_for_box(tmp_path):
    res, idx, base_doc, _bgx = _case(tmp_path)
    c = res["counts"]
    assert c["r6c"] == c["r6cc"] == 4 and c["r6c_not_passed"] == 1 and c["r6c_fallback"] == 1
    assert res["r6c"]["n_fakes"] == 4 and res["r6c"]["fallback"]["fakes"] == ["f002"]
    assert idx["frames"][:len(base_doc["frames"])] == base_doc["frames"]       # the base (p8) frames as they are
    assert idx["schema"] == RF.P7_INDEX_SCHEMA and idx["base_index"]["frames"] == len(base_doc["frames"])
    r6 = {f["id"]: f for f in idx["frames"] if f["kind"] == "r6c"}
    cc = {f["id"]: f for f in idx["frames"] if f["kind"] == "r6cc"}
    assert set(r6) == set(cc) == {"f000", "f001", "f002", "f004"}              # f003 failed the consensus filter
    fakes = {r["id"]: r for r in json.loads((tmp_path / "r6c" / "fakes" / "fakes.json").read_text())["fakes"]}
    for fid, f in r6.items():
        p = cc[fid]
        assert p["boxes"] == f["boxes"] and p["fallback"] == f["fallback"]
        assert (p["shape"], p["source"], p["split"]) == (f["shape"], f["source"], f["split"])
        assert p["path"] == fakes[fid]["vehicle"]["path"] == f["background"] and p["fake"] == f"r6c:{fid}"
    assert cc["f001"]["path"] == cc["f004"]["path"]                            # one background, once per fake
    smoke = RF.alpha_label(_alpha()) == RF.MASK_SMOKE
    for fid in ("f000", "f001", "f004"):
        assert r6[fid]["boxes"]["0.7"] and not r6[fid]["fallback"]
        (x0, y0, x1, y1), = r6[fid]["boxes"]["0.7"]
        assert x0 <= CORE[0] and y0 <= CORE[1] and x1 >= CORE[2] and y1 >= CORE[3]
    f2 = r6["f002"]                                     # its only region misses the plume: plume-centred crops
    assert f2["boxes"] == {"0.7": [], "0.4": []}
    assert sorted(f2["fallback"]) == sorted(f"s{s:g}" for s in RF.REAR_SCALES)
    for sc in RF.REAR_SCALES:
        (x0, y0, x1, y1), = f2["fallback"][f"s{sc:g}"]
        assert abs((x0 + x1) / 2 - 190) <= 1 and abs((y0 + y1) / 2 - 145) <= 1      # the smoke bbox's centre
        assert math.sqrt((x1 - x0) * (y1 - y0)) == pytest.approx(sc * VEHICLE[2], rel=0.08)
    assert smoke[145, 190]
    ds = RF.RealFrameTiles(tmp_path / "p18" / "index.json", "all", RF.P7_MIXES["p18B"], 400, 3)
    assert ds.alloc["r6c"] == 80 and ds.alloc["r6cc"] == 40 and ds.r6c_fakes == 4
    g = ds.geometry_counts()
    assert {k for k in g["r6c"] if k.startswith("plume_")} and set(g["r6cc"]) <= set(g["r6c"]) | {
        f"plume_s{s:g}" for s in RF.REAR_SCALES} | {"0.4_for_0.7", "0.7_for_0.4", "0.7", "0.4"}
    seen = set()
    for i, (kind, _fi, _crop, _flip, geom) in enumerate(ds._plan):
        if kind not in ("r6c", "r6cc") or (kind, geom[:5]) in seen:
            continue
        seen.add((kind, geom[:5]))
        tile, mask = ds._read(i)
        assert tile.shape == (RF.P7_TILE, RF.P7_TILE, 3) and mask.shape == (RF.P7_TILE, RF.P7_TILE)
        if kind == "r6cc":
            assert not mask.any()
        else:
            assert (mask == RF.MASK_SMOKE).any()
    assert {k for k, _g in seen} == {"r6c", "r6cc"}
    lab = cv2.resize(RF.alpha_label(_alpha())[90:200, 120:260], (RF.P7_TILE, RF.P7_TILE),
                     interpolation=cv2.INTER_NEAREST)
    assert (lab == RF.MASK_IGNORE).any() and (lab == RF.MASK_SMOKE).any()      # the band reaches the tiles


def test_p18_split_follows_the_background_source(tmp_path):
    """p7_split on the background source key: a bgx-backed pair lands with that source's bgx negatives."""
    _res, idx, _base_doc, bgx_val = _case(tmp_path)
    r6 = {f["id"]: f for f in idx["frames"] if f["kind"] in ("r6c",)}
    assert r6["f000"]["source"] == bgx_val == RF.negative_source(f"bg:bgx:{bgx_val}")
    bgx_split = {f["split"] for f in idx["frames"] if f["kind"] == "bgx" and f["source"] == bgx_val}
    assert bgx_split == {"val"} and r6["f000"]["split"] == "val"
    assert r6["f001"]["source"] == r6["f004"]["source"] == "yt:Ab3_dE5-gH7"
    for f in idx["frames"]:
        if f["kind"] in ("r6c", "r6cc"):
            assert f["split"] == RF.p7_split(f["source"]) == RF.p7_split(RF.negative_source(f["vehicle"]["group"]))
    assert idx["r6c"]["fakes_by_split"] == dict(__import__("collections").Counter(f["split"] for f in r6.values()))


def test_the_p18_index_refuses_bad_inputs(tmp_path):
    bgx_val = _src("val", "kv_")
    base, base_doc = _base(tmp_path, bgx_val)
    fakes, passed = _fakes(tmp_path, bgx_val)
    stale = tmp_path / "stale.json"
    stale.write_text(json.dumps(["f000", "f999"]))
    with pytest.raises(ValueError, match="in no fakes manifest"):
        RF.build_p18_index(base, [fakes], [stale], tmp_path / "grids", tmp_path / "x.json")
    with pytest.raises(ValueError, match="two manifests"):
        RF.build_p18_index(base, [fakes, fakes], [passed], tmp_path / "grids", tmp_path / "x.json")
    RF.build_p18_index(base, [fakes], [passed], tmp_path / "grids", tmp_path / "p18.json")
    with pytest.raises(ValueError, match="already holds r6c"):
        RF.build_p18_index(tmp_path / "p18.json", [fakes], [passed], tmp_path / "grids", tmp_path / "x.json")
    cv2.imwrite(str(tmp_path / "r6c" / "fakes" / "alpha" / "f001.png"), np.zeros((H - 2, W), np.uint8))
    with pytest.raises(OSError, match="not aligned"):
        RF.build_p18_index(base, [fakes], [passed], tmp_path / "grids", tmp_path / "x.json")


def test_r6c_label_overlay_sheet(tmp_path):
    _case(tmp_path)
    res = RF.make_r6c_qa(tmp_path / "p18" / "index.json", tmp_path / "qa.jpg", n=3, seed=1)
    img = cv2.imread(str(tmp_path / "qa.jpg"))
    doc = json.loads((tmp_path / "qa.jpg.json").read_text())
    assert img is not None and res["n"] == 3 and len(doc["shown"]) == 3 and len(doc["alignment_all"]) == 4
    assert not doc["smoke_le_clean"] and all(a["dL_smoke"] > a["dL_clean"] for a in doc["alignment_all"].values())


def test_the_p18_index_drops_sealed_matches_with_their_pairs(tmp_path):
    """A1.2: --drop-ids (a G7b result) leaves the matched fakes and their r6cc pairs out and records them."""
    bgx_val = _src("val", "kv_")
    base, _doc = _base(tmp_path, bgx_val)
    fakes, passed = _fakes(tmp_path, bgx_val)
    g7b = tmp_path / "g7b.json"
    g7b.write_text(json.dumps({"index_sha256": "x", "matches": 1, "pass": False, "drop_ids": ["f001"],
                               "matched": {"f001": ["r6cc:video_id:Ab3_dE5-gH7"]}}))
    res = RF.build_p18_index(base, [fakes], [passed], tmp_path / "grids", tmp_path / "i.json", drop_path=g7b)
    idx = json.loads((tmp_path / "i.json").read_text())
    ids = {(f["kind"], f["id"]) for f in idx["frames"] if f["kind"] in ("r6c", "r6cc")}
    assert ids == {(k, i) for k in ("r6c", "r6cc") for i in ("f000", "f002", "f004")}
    assert res["r6c"]["n_fakes"] == 3 and res["counts"]["r6c_dropped_sealed"] == 1
    d = res["r6c"]["dropped_sealed"]
    assert d["ids"] == ["f001"] and d["sha256"] == RP._sha256(g7b) and d["reasons"]["f001"]
    g7b.write_text(json.dumps(["f003"]))                                     # f003 is not a consensus fake
    with pytest.raises(ValueError, match="not among the consensus fakes"):
        RF.build_p18_index(base, [fakes], [passed], tmp_path / "grids", tmp_path / "i.json", drop_path=g7b)


def test_a_grid_made_on_another_frame_is_refused(tmp_path):
    bgx_val = _src("val", "kv_")
    base, _doc = _base(tmp_path, bgx_val)
    fakes, passed = _fakes(tmp_path, bgx_val)
    frame = tmp_path / "r6c" / "fakes" / "frames" / "f002.jpg"
    cv2.imwrite(str(frame), np.full((H, W, 3), 33, np.uint8))                 # f002 re-rendered after its grid
    with pytest.raises(ValueError, match="fresh grids folder"):
        RF.build_p18_index(base, [fakes], [passed], tmp_path / "grids", tmp_path / "i.json")
    (tmp_path / "grids" / RF.R6C_GRID_RECORD).unlink()                        # grids of unknown provenance
    with pytest.raises(ValueError, match="fresh grids folder"):
        RF.build_p18_index(base, [fakes], [passed], tmp_path / "grids", tmp_path / "i.json")


def _train(T, tmp_path, opts, **kw):
    args = dict(dataset_root=tmp_path, out_path=tmp_path / "cand.pt", epochs=1, batch_size=4, limit=40,
                warmup_epochs=1, data_source="real_frames", composite=opts, select="val_loss", patience=100, base=8,
                synth_mix=0.0)
    args.update(kw)
    return T.train(**args)


def test_train_unet_p18_arm(tmp_path, monkeypatch):
    """p18A trains with --synth-mix 0 (v2 share 0) and refuses another v2 share; fewer than P18_MIN_FAKES fakes are
    refused even with --limit (only --p18-test-mode waives it, and it refuses an --out under p18/models); the
    G7 / G7b / QA gates of that very index are never waived; the checkpoint records the r6c provenance."""
    from mlcore.training import train_unet as T

    _case(tmp_path)
    index = tmp_path / "p18" / "index.json"
    kept = tmp_path / "kept.json"
    kept.write_text(json.dumps({"kept": ["p_train", "p_val"], "toy": False}))
    monkeypatch.setattr(T, "get_device", lambda: __import__("torch").device("cpu"))
    opts = {"index": str(index), "kept": str(kept), "mix": "p18A", "train": 4000, "val": 1000}
    with pytest.raises(ValueError, match="contradicts"):
        _train(T, tmp_path, opts, synth_mix=0.1)
    with pytest.raises(RF.P18GateError, match="g7_r6c.json missing"):
        _train(T, tmp_path, opts, p18_test_mode=True)
    _gates(index, g7_hits=1)
    with pytest.raises(RF.P18GateError, match="G7 did not pass"):
        _train(T, tmp_path, opts, p18_test_mode=True)
    _gates(index, g7b_matches=2)
    with pytest.raises(RF.P18GateError, match="G7b found 2"):
        _train(T, tmp_path, opts, p18_test_mode=True)
    _gates(index)
    (index.parent / "qa_overlay.jpg").write_bytes(b"not the sheet")
    with pytest.raises(RF.P18GateError, match="QA sheet"):
        _train(T, tmp_path, opts, p18_test_mode=True)
    _gates(index)
    with pytest.raises(ValueError, match=f"at least {RF.P18_MIN_FAKES}"):      # --limit is no bypass
        _train(T, tmp_path, opts)
    with pytest.raises(ValueError, match="refuses to write a p18 candidate"):
        _train(T, tmp_path, opts, p18_test_mode=True, out_path=tmp_path / "p18" / "models" / "x.pt")
    with pytest.raises(ValueError, match="refuses to write a p18 candidate"):
        _train(T, tmp_path, opts, p18_test_mode=True, out_path=tmp_path / "smoke_unet.candidate_p18A.pt")
    with pytest.raises(ValueError, match="p18 mixes only"):
        _train(T, tmp_path, {**opts, "mix": "p7A"}, p18_test_mode=True)
    out = tmp_path / "cand.pt"
    _train(T, tmp_path, opts, p18_test_mode=True, out_path=out)
    blob = __import__("torch").load(str(out), map_location="cpu", weights_only=False)
    man = blob["dataset_manifest"]
    assert man["train"]["mix"] == "p18A" and man["train"]["mix_shares"] == RF.P7_MIXES["p18A"]
    assert "mix" not in man and man["val"]["v2_tiles"] == 0                       # no v2 stream at all
    assert man["train"]["alloc"] == {"pos": 12, "r6c": 4, "r6cc": 2, "n8": 6, "n8r": 6, "bgx": 5, "mined": 5}
    assert man["train"]["r6c"]["n_fakes"] == 4 and man["train"]["base_index"]["frames"] == 10
    p18 = man["train"]["p18"]
    assert p18["test_mode"] and p18["gates"]["index_sha256"] == man["train"]["index_sha256"] == RP._sha256(index)
    assert set(blob["history"][0]["geometry"]) == {"pos", "r6c", "r6cc", "n8", "n8r", "bgx", "mined"}
    (index.parent / "g7b_sealed.json").write_text("{}")
    index.write_text(index.read_text() + " ")                                   # the index changed after its gates
    with pytest.raises(RF.P18GateError, match="another index"):
        _train(T, tmp_path, opts, p18_test_mode=True)
    args = T._build_arg_parser().parse_args(["--dataset", "real_frames", "--real-index", "i", "--real-kept", "k",
                                             "--real-mix", "p18B", "--p18-test-mode"])
    assert args.real_mix == "p18B" and args.synth_mix == 0.0 and args.p18_test_mode

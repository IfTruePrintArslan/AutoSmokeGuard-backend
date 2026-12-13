"""p20 b' (BPRIME_DESIGN §4.3, §4.7-§4.9, §8 T4): the b' tile index (r6c / r6l / r6x fakes, their clean twins with
pair-exact and twin-proposal boxes, unlabelled anchors), the b' mixes, the tile groups, the darkness audit and the
pre-training gates -- and the regression that p7 / p8 / p18 draws are byte-identical."""

from __future__ import annotations

import hashlib
import json
import math

import cv2
import numpy as np
import pytest

from mlcore.training import real_frames as RF
from mlcore.training import real_plumes as RP
from tests.test_real_frames_p18 import CORE, H, VEHICLE, W, _alpha, _case, _grid, _src

HOST = (VEHICLE[0], VEHICLE[1], VEHICLE[0] + VEHICLE[2], VEHICLE[1] + VEHICLE[3])     # x0, y0, x1, y1
OTHER = [90.0, 125.0, 50.0, 40.0]          # a second vehicle (x, y, w, h) in one stock frame, left of the host
NEAR_HOST = (160, 125, 220, 160)           # a clean region just under the host: c_ver gives it to the host
ON_OTHER = (95, 130, 135, 160)             # on the other vehicle (the host's when it is alone)
FAR = (300, 10, 350, 40)                   # nobody's region
A1_HOT = [(10, 10, 40, 40, 0.95), (60, 10, 100, 40, 0.95), (120, 10, 170, 50, 0.95), (200, 10, 260, 60, 0.95),
          (280, 150, 350, 230, 0.5)]       # five regions (one only at 0.4): four crops are kept


# --------------------------------------------------------------------------- #
# the toy b' case
# --------------------------------------------------------------------------- #

def _record_grids(grids, frames):
    """Record *frames* (``{ref: path}``) as the frames these grids were made on (``R6C_GRID_RECORD``)."""
    rp = grids / RF.R6C_GRID_RECORD
    rec = json.loads(rp.read_text()) if rp.is_file() else {}
    rec.update({ref: RP._sha256(p) for ref, p in frames.items()})
    rp.write_text(json.dumps(rec))


def _save_grid(grids, ref, hot):
    grids.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(grids / f"{RF._key_name(ref)}.npz", grid=_grid(hot), shape=np.array([H, W]))


def _background(tmp_path, name, others=()):
    p = tmp_path / "bg" / f"{name}.jpg"
    if not p.is_file():
        bg = np.full((H, W, 3), 100 + 7 * (sum(map(ord, name)) % 9), np.uint8)
        cv2.rectangle(bg, (150, 60), (230, 120), (40, 40, 40), -1)
        for x, y, w, h in others:
            cv2.rectangle(bg, (int(x), int(y)), (int(x + w), int(y + h)), (60, 50, 40), -1)
        cv2.imwrite(str(p), bg)
    return p


def _batch(tmp_path, kind, specs):
    """One b' batch's fakes manifest and pass file (every fake passed); fake grids hot on the plume."""
    fk = tmp_path / kind / "fakes"
    for sub in ("frames", "alpha"):
        (fk / sub).mkdir(parents=True)
    alpha = _alpha()
    rows, frames = [], {}
    for fid, group, ds, bgname, polarity, others in specs:
        bgp = _background(tmp_path, bgname, others)
        bg = cv2.imread(str(bgp), cv2.IMREAD_COLOR)
        a = alpha.astype(np.float32)[..., None] / 255.0
        ink = 230.0 if polarity == "light" else 25.0
        cv2.imwrite(str(fk / "frames" / f"{fid}.jpg"), (bg * (1 - a) + ink * a).round().astype(np.uint8))
        cv2.imwrite(str(fk / "alpha" / f"{fid}.png"), alpha)
        _save_grid(tmp_path / "grids", f"{kind}:{fid}", [(*CORE, 0.95)])
        frames[f"{kind}:{fid}"] = fk / "frames" / f"{fid}.jpg"
        veh = {"vid": f"{ds}:{bgname}.jpg#0", "key": f"{ds}:{bgname}.jpg", "path": str(bgp), "group": group,
               "dataset": ds, "sha256": RP._sha256(bgp), "shape": [H, W], "box": list(VEHICLE), "view": "r",
               "vehicle_type": "car"}
        if others:
            veh["other_boxes"] = [list(o) for o in others]
        rows.append({"id": fid, "sim_id": f"s{fid[1:]}", "vehicle": veh,
                     "spec_soot": {"kind": "lightgrey" if polarity == "light" else "diesel_black",
                                   "polarity": polarity}})
    (fk / "fakes.json").write_text(json.dumps({"n": len(rows), "fakes": rows}))
    (tmp_path / kind / "pass.json").write_text(json.dumps([r["id"] for r in rows]))
    _record_grids(tmp_path / "grids", frames)
    return fk / "fakes.json", tmp_path / kind / "pass.json"


def _anchors(tmp_path):
    """A1 stills (both splits; one excluded by source, one by ref, one no-region still, one a p18 frame) and an A2
    root (smoke_synth-like train / val images)."""
    d = tmp_path / "anc"
    (d / "a1").mkdir(parents=True)
    stills = []
    srcs = [_src("train", "yt:tr"), _src("train", "yt:tq"), _src("val", "yt:va"), _src("val", "yt:vb")]
    for i, src in enumerate(srcs + ["yt:excluded_src", "yt:blank"]):
        p = d / "a1" / f"a{i}.jpg"
        img = np.full((H, W, 3), 60 + 20 * i, np.uint8)
        cv2.circle(img, (180, 120), 40, (200, 200, 200), -1)
        cv2.imwrite(str(p), img)
        ref = f"c1_pakistan:a{i}.jpg"
        stills.append({"ref": ref, "path": str(p), "source": src})
        _save_grid(d / "grids", ref, [] if src == "yt:blank" else A1_HOT)
    stills.append({"ref": "c1_pakistan:by_ref.jpg", "path": str(d / "a1" / "a0.jpg"), "source": srcs[0]})
    base_neg = tmp_path / "base" / "neg.jpg"
    stills.append({"ref": "c1_pakistan:in_p18.jpg", "path": str(base_neg), "source": srcs[1]})
    _save_grid(d / "grids", "c1_pakistan:by_ref.jpg", A1_HOT)
    _save_grid(d / "grids", "c1_pakistan:in_p18.jpg", A1_HOT)
    for split, n in (("train", 3), ("val", 2)):
        (d / "v2" / split / "images").mkdir(parents=True)
        for k in range(n):
            img = np.full((256, 256, 3), 90 + 30 * k, np.uint8)
            cv2.rectangle(img, (60, 60), (190, 200), (30, 30, 30), -1)
            cv2.imwrite(str(d / "v2" / split / "images" / f"{k:04d}.png"), img)
    return {"a1": {"stills": stills, "exclusions": {"sources": ["yt:excluded_src"],
                                                    "refs": ["c1_pakistan:by_ref.jpg"]},
                   "n": 50, "seed": 7, "grids": str(d / "grids")},
            "a2": {"root": str(d / "v2")}}


def _twin_grids(tmp_path, keys):
    """The clean twins' DB-Net grids (``twin:<vehicle key>``): a region under the host, one far away, one on the
    other vehicle when there is one; b2 has none at all (its twin falls back to pair-exact boxes)."""
    frames = {}
    for key, path, others in keys:
        hot = [] if key.endswith("b2.jpg") else [(*NEAR_HOST, 0.95), (*FAR, 0.95)] + (
            [(*ON_OTHER, 0.95)] if others else [])
        _save_grid(tmp_path / "bggrids", f"twin:{key}", hot)
        frames[f"twin:{key}"] = path
    _record_grids(tmp_path / "bggrids", frames)


def _bprime_case(tmp_path, *, drop=None, build=True):
    _res, _idx, _base_doc, bgx_val = _case(tmp_path)       # p18's toy case: base (p8-like) index + r6c fakes
    stock_tr, stock_va = _src("train", "pexels:u"), _src("val", "pexels:w")
    r6l = _batch(tmp_path, "r6l", [
        ("f200", f"bg:bgx:{bgx_val}", "bgx", "b0", "light", ()),
        ("f201", "bg:c2_south_asia:yt:Zz9_yY8-xX7", "c2_south_asia", "b2", "light", ())])
    r6x = _batch(tmp_path, "r6x", [
        ("f300", f"bg:stock:{stock_tr}", "stock", "s0", "dark", ()),
        ("f301", f"bg:stock:{stock_tr}", "stock", "s0", "light", ()),
        ("f302", f"bg:stock:{stock_va}", "stock", "s1", "dark", (OTHER,)),
        ("f303", f"bg:stock:{stock_va}", "stock", "s1", "light", (OTHER,))])
    keys = [(f"{ds}:{b}.jpg", tmp_path / "bg" / f"{b}.jpg", b == "s1")
            for ds, b in (("bgx", "b0"), ("c1_pakistan", "b1"), ("c2_south_asia", "b2"), ("stock", "s0"),
                          ("stock", "s1"))]
    _twin_grids(tmp_path, keys)
    fakes = {"r6c": [tmp_path / "r6c" / "fakes" / "fakes.json"], "r6l": [r6l[0]], "r6x": [r6x[0]]}
    passed = {"r6c": [tmp_path / "r6c" / "pass.json"], "r6l": [r6l[1]], "r6x": [r6x[1]]}
    args = (tmp_path / "p18" / "index.json", fakes, passed, tmp_path / "bggrids", tmp_path / "grids",
            _anchors(tmp_path), tmp_path / "p20" / "index.json")
    if not build:
        return args
    res = RF.build_bprime_index(*args, drop_path=drop)
    return res, json.loads((tmp_path / "p20" / "index.json").read_text()), args


def _gate_files(index, *, skip=(), g7d=0, g7e=0, realism=38, enforced_bad=False, audit_ok=True):
    """Every b' gate file beside *index*, made for it (the darkness record written directly)."""
    sha = RP._sha256(index)
    d = index.parent
    for key, name in RF.BPRIME_GATE_FILES.items():
        if key in ("realism", "audit") or key in skip:
            continue
        hits = {"g7d": g7d, "g7e": g7e}.get(key, 0)
        doc = {"index_sha256": sha, "matches": hits, "pass": hits == 0}
        if key == "g7e":
            doc["e2_exclude"] = None
        (d / name).write_text(json.dumps(doc))
    kinds = sorted({f["kind"] for f in json.loads(index.read_text())["frames"]} & RF.R6_POS)
    for k in kinds:
        if f"qa_{k}" not in skip:
            RF.make_r6c_qa(index, d / RF.BPRIME_QA_SHEET.format(kind=k), kind=k)
    if "realism" not in skip:
        g = {"n": RF.REALISM_GATE_N, "realism_pass": realism, "placement_ok": 40}
        (d / RF.BPRIME_GATE_FILES["realism"]).write_text(json.dumps(
            {"index_sha256": sha, "batches": {b: {"pass": realism >= RF.REALISM_GATE_MIN,
                                                   "graders": {"G1": dict(g), "G2": dict(g)}}
                                               for b in ("r6l", "r6x")}}))
    if "audit" not in skip:
        p18 = 0.75 if enforced_bad else 0.55
        bp = 0.5 if audit_ok else 0.7
        res = {"p18A": {"darkness_auc": p18, "smoothness_auc": 0.5, "shares": RF.P7_MIXES["p18A"]},
               "bpD": {"darkness_auc": bp, "smoothness_auc": 0.5, "shares": RF.BPRIME_MIXES["bpD"]},
               "bpKD": {"darkness_auc": bp, "smoothness_auc": 0.5, "shares": RF.BPRIME_MIXES["bpKD"]}}
        enforced = not (RF.DARKNESS_BAR[0] <= p18 <= RF.DARKNESS_BAR[1])
        (d / RF.BPRIME_GATE_FILES["audit"]).write_text(json.dumps(
            {"index_sha256": sha, "results": res, "enforced": enforced, "bar": list(RF.DARKNESS_BAR)}))


# --------------------------------------------------------------------------- #
# kinds, mixes, groups
# --------------------------------------------------------------------------- #

LEGACY_MIXES = {
    "p7A": {"pos": 0.50, "bgx": 0.25, "mined": 0.25},
    "p7B": {"pos": 0.35, "v2": 0.15, "bgx": 0.25, "mined": 0.25},
    "p8A": {"pos": 0.35, "v2": 0.15, "n8": 0.125, "n8r": 0.125, "bgx": 0.125, "mined": 0.125},
    "p8B": {"pos": 0.30, "v2": 0.10, "n8": 0.175, "n8r": 0.175, "bgx": 0.125, "mined": 0.125},
    "p18A": {"pos": 0.30, "r6c": 0.10, "r6cc": 0.05, "n8": 0.15, "n8r": 0.15, "bgx": 0.125, "mined": 0.125},
    "p18B": {"pos": 0.20, "r6c": 0.20, "r6cc": 0.10, "n8": 0.125, "n8r": 0.125, "bgx": 0.125, "mined": 0.125},
}


def test_kinds_mixes_and_groups():
    assert RF.KINDS[:7] == ("pos", "bgx", "mined", "n8", "n8r", "r6c", "r6cc")      # p7 / p8 / p18 draws unchanged
    assert RF.KINDS[7:] == ("r6l", "r6lc", "r6x", "r6xc", "anc")
    assert RF.R6_POS == {"r6c", "r6l", "r6x"} and RF.R6_TWIN == {"r6cc", "r6lc", "r6xc"}
    assert RF.BPRIME_MIXES == {
        "bpD": {"pos": 0.20, "r6c": 0.08, "r6cc": 0.05, "r6l": 0.05, "r6lc": 0.03, "r6x": 0.10, "r6xc": 0.10,
                "n8": 0.06, "n8r": 0.12, "bgx": 0.10, "mined": 0.11},
        "bpKD": {"pos": 0.16, "r6c": 0.064, "r6cc": 0.04, "r6l": 0.04, "r6lc": 0.024, "r6x": 0.08, "r6xc": 0.08,
                 "n8": 0.048, "n8r": 0.096, "bgx": 0.08, "mined": 0.088, "anc": 0.20}}
    for name, mix in RF.BPRIME_MIXES.items():
        assert math.isclose(sum(mix.values()), 1.0, abs_tol=1e-12) and set(mix) <= set(RF.KINDS)
        assert RF.P7_MIXES[name] == mix and "v2" not in mix
    kd, d = RF.BPRIME_MIXES["bpKD"], RF.BPRIME_MIXES["bpD"]
    assert all(math.isclose(kd[k], 0.8 * v, abs_tol=1e-12) for k, v in d.items())   # bpD's GT shares x 0.8
    for name, mix in LEGACY_MIXES.items():                                            # p7A-p18B unchanged
        assert RF.P7_MIXES[name] == mix
    assert set(RF.P7_MIXES) == set(LEGACY_MIXES) | {"bpD", "bpKD"}
    assert (RF.GROUP_POS, RF.GROUP_CLEAN, RF.GROUP_ANC) == (0, 1, 2)
    assert {k for k, g in RF.KIND_GROUP.items() if g == RF.GROUP_POS} == {"pos"} | RF.R6_POS
    assert {k for k, g in RF.KIND_GROUP.items() if g == RF.GROUP_CLEAN} == {"n8", "n8r", "bgx", "mined"} | RF.R6_TWIN
    assert {k for k, g in RF.KIND_GROUP.items() if g == RF.GROUP_ANC} == {"anc"}
    assert set(RF.KIND_GROUP) == set(RF.KINDS)


def test_allocations_give_4000_gt_tiles_in_both_arms(tmp_path):
    _res, _idx, args = _bprime_case(tmp_path)
    table = {"pos": 800, "r6c": 320, "r6cc": 200, "r6l": 200, "r6lc": 120, "r6x": 400, "r6xc": 400, "n8": 240,
             "n8r": 480, "bgx": 400, "mined": 440}
    d = RF.RealFrameTiles(args[6], "train", RF.BPRIME_MIXES["bpD"], 4000, 1337)
    kd = RF.RealFrameTiles(args[6], "train", RF.BPRIME_MIXES["bpKD"], 5000, 1337)
    assert d.alloc == table and sum(d.alloc.values()) == 4000
    assert kd.alloc == {**table, "anc": 1000}
    assert sum(n for k, n in kd.alloc.items() if k != "anc") == 4000
    groups = [kd.group_of(i) for i in range(len(kd))]
    assert groups.count(RF.GROUP_ANC) == 1000 and groups.count(RF.GROUP_POS) == 800 + 320 + 200 + 400
    assert sum(n for k, n in table.items() if RF.KIND_GROUP[k] == RF.GROUP_POS) / 4000 == pytest.approx(0.43)


# --------------------------------------------------------------------------- #
# the index: fakes, twins, anchors
# --------------------------------------------------------------------------- #

def test_every_fake_has_one_twin_with_its_boxes(tmp_path):
    res, idx, args = _bprime_case(tmp_path)
    p18 = json.loads(args[0].read_text())
    legacy = [f for f in p18["frames"] if f["kind"] not in RF.R6_POS | RF.R6_TWIN]
    assert idx["frames"][:len(legacy)] == legacy                       # the p18 index's non-r6 frames as they are
    assert idx["schema"] == RF.P7_INDEX_SCHEMA and idx["p18_index"]["sha256"] == RP._sha256(args[0])
    fakes = {(f["kind"], f["id"]): f for f in idx["frames"] if f["kind"] in RF.R6_POS}
    twins = {(f["kind"], f["id"]): f for f in idx["frames"] if f["kind"] in RF.R6_TWIN}
    assert {k for k, _i in fakes} == RF.R6_POS
    assert len(fakes) == len(twins) == 4 + 2 + 4
    assert res["bprime"]["n_fakes"] == {"r6c": 4, "r6l": 2, "r6x": 4}
    for (kind, fid), f in fakes.items():
        tw = twins[(RF.TWIN_OF[kind], fid)]
        assert (tw["shape"], tw["source"], tw["split"]) == (f["shape"], f["source"], f["split"])
        assert tw["boxes"] == f["boxes"] and tw["fallback"] == f["fallback"]          # pair-exact boxes
        assert tw["path"] == f["background"] and tw["fake"] == f"{kind}:{fid}"
        assert set(tw["proposals"]) == {g[0] for g in RF.GEOMETRY}
        assert f["split"] == RF.p7_split(f["source"]) and f["polarity"] == tw["polarity"]
        for bs in tw["proposals"].values():
            for x0, y0, x1, y1 in bs:
                assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
    assert fakes[("r6l", "f200")]["polarity"] == "light" and fakes[("r6x", "f300")]["polarity"] == "dark"
    assert twins[("r6xc", "f300")]["path"] == twins[("r6xc", "f301")]["path"]          # two fakes per background
    assert twins[("r6cc", "f002")]["proposals"] == {"0.7": [], "0.4": []}               # b2: none -> pair-exact
    assert fakes[("r6x", "f302")]["source"] == fakes[("r6x", "f303")]["source"] != fakes[("r6x", "f300")]["source"]
    assert {fakes[("r6x", f)]["split"] for f in ("f300", "f302")} == {"train", "val"}
    pol = res["bprime"]["polarity"]
    assert pol["r6x"] == {"dark": 2, "light": 2} and pol["r6l"] == {"light": 2}


def test_twin_proposals_are_the_host_vehicles_regions(tmp_path):
    from mlcore.smoke_cver import assign_regions

    g = _grid([(*NEAR_HOST, 0.95), (*FAR, 0.95), (*ON_OTHER, 0.95)])
    ox, oy, ow, oh = OTHER
    other = (ox, oy, ox + ow, oy + oh)
    props = RF.twin_proposals(g, (H, W), HOST, [other])
    assert set(props) == {"0.7", "0.4"}
    for tag, thr, _s in RF.GEOMETRY:
        regs = RF.frame_regions(g, (H, W), thr)
        assert len(regs) == 3
        assert len(props[tag]) == 1                                     # only the region under the host
        (x0, y0, x1, y1), = props[tag]
        assert x0 <= NEAR_HOST[0] and y0 <= NEAR_HOST[1] and x1 >= NEAR_HOST[2] and y1 >= NEAR_HOST[3]
        assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
    alone = RF.twin_proposals(g, (H, W), HOST, [])                      # r6c frames: the host box alone
    assert len(alone["0.7"]) == 2                                       # ON_OTHER now falls to the host too
    single = RF.twin_proposals(_grid([(*NEAR_HOST, 0.95), (*FAR, 0.95)]), (H, W), HOST, [])
    assert len(single["0.7"]) == 1
    assert RF.twin_proposals(_grid([]), (H, W), HOST, []) == {"0.7": [], "0.4": []}
    regs = [r for _b, _m, r in RF.frame_regions(g, (H, W), 0.7)]
    assert sorted(assign_regions(regs, [HOST, other], 150 * math.sqrt(H * W / (960 * 540)), 1.0, 0.25)) == [-1, 0, 1]
    _res, idx, _args = _bprime_case(tmp_path)
    tw = {(f["kind"], f["id"]): f for f in idx["frames"] if f["kind"] in RF.R6_TWIN}
    assert tw[("r6xc", "f302")]["proposals"] == props                    # the stock frame's other vehicle counts
    assert tw[("r6xc", "f302")]["vehicle"]["other_boxes"] == [OTHER]
    assert tw[("r6xc", "f300")]["proposals"] == single and tw[("r6cc", "f000")]["proposals"] == single


def test_twin_tiles_draw_proposal_or_pair_exact_boxes(tmp_path):
    _res, idx, args = _bprime_case(tmp_path)
    ds = RF.RealFrameTiles(args[6], "all", {"r6xc": 0.5, "r6cc": 0.5}, 800, 5)
    g = ds.geometry_counts()
    prop = sum(n for k in g.values() for t, n in k.items() if t.startswith("prop_"))
    assert 0.35 < prop / 800 < 0.5                       # 50 / 50, minus the b2 twin (no proposal: pair-exact)
    f002 = next(i for i, f in enumerate(ds.frames["r6cc"]) if f["id"] == "f002")
    assert not any(geom.startswith("prop_") for k, fi, _c, _f, geom in ds._plan if k == "r6cc" and fi == f002)
    drawn = ds.manifest()["twin_draws"]
    assert set(drawn) == {"r6cc", "r6xc"} and sum(sum(v.values()) for v in drawn.values()) == 800
    for i, (kind, fi, crop, _flip, geom) in enumerate(ds._plan[:40]):
        tile, mask = ds._read(i)
        assert tile.shape == (RF.P7_TILE, RF.P7_TILE, 3) and not mask.any()            # twins are all clean
        x, y, grp = ds.__getitem__(i, return_group=True)
        assert grp == RF.GROUP_CLEAN and float(y.max()) == 0.0


def test_anchors_are_all_ignore_with_group_2(tmp_path):
    res, idx, args = _bprime_case(tmp_path)
    anc = [f for f in idx["frames"] if f["kind"] == "anc"]
    a1 = [f for f in anc if f["origin"] == "a1"]
    a2 = [f for f in anc if f["origin"] == "a2"]
    assert all(f["label"] == "teacher" for f in anc)
    assert len(a1) == 4 and len(a2) == 5                    # excluded by source / ref / p18 frame; the blank one
    assert res["bprime"]["anchors"]["counts"]["a1_no_region"] == 1
    assert {f["source"] for f in a1}.isdisjoint({"yt:excluded_src", "yt:blank"})
    assert all(f["ref"] not in ("c1_pakistan:by_ref.jpg", "c1_pakistan:in_p18.jpg") for f in a1)
    assert {f["split"] for f in a1} == {"train", "val"} and all(f["split"] == RF.p7_split(f["source"]) for f in a1)
    assert sorted(f["split"] for f in a2) == ["train"] * 3 + ["val"] * 2
    for f in a1:
        assert len(f["crops"]) == RF.ANCHOR_MAX_BOXES
        for x0, y0, x1, y1 in f["crops"]:
            assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H
    assert all(f["crops"] == [[0, 0, 256, 256]] for f in a2)
    ds = RF.RealFrameTiles(args[6], "all", {"anc": 1.0}, 600, 9, return_group=True)
    origins = ds.manifest()["anc_origin_tiles"]
    assert 0.58 < origins["a1"] / 600 < 0.75 and origins["a1"] + origins["a2"] == 600      # 2 : 1
    for i in range(0, 600, 60):
        tile, mask = ds._read(i)
        assert tile.shape == (RF.P7_TILE, RF.P7_TILE, 3) and (mask == RF.MASK_IGNORE).all()
        x, y, grp = ds[i]
        assert grp == RF.GROUP_ANC == 2 and bool((y == 255.0).all()) and x.shape == (3, RF.P7_TILE, RF.P7_TILE)
    boxes = RF.anchor_boxes(_grid(A1_HOT), (H, W))
    assert len(boxes) == 4 and boxes == a1[0]["crops"]
    areas = [(b[2] - b[0]) * (b[3] - b[1]) for b in boxes]
    assert areas == sorted(areas, reverse=True)


def test_anchor_frames_exclusions_and_determinism():
    stills = [{"ref": f"c1:s{i:02d}.jpg", "path": f"/x/s{i:02d}.jpg", "source": f"yt:v{i % 7}"} for i in range(30)]
    ex = {"refs": ["c1:s00.jpg"], "sources": ["yt:v1"], "paths": ["/x/s02.jpg"]}
    a = RF.anchor_frames(stills, ex, 10, 20261220)
    b = RF.anchor_frames(list(reversed(stills)), ex, 10, 20261220)
    c = RF.anchor_frames(stills, ex, 10, 1)
    assert a == b and a["frames"] != c["frames"] and len(a["frames"]) == 10
    refs = {f["ref"] for f in a["frames"]}
    assert "c1:s00.jpg" not in refs and "c1:s02.jpg" not in refs
    assert all(f["source"] != "yt:v1" for f in a["frames"])
    assert a["eligible"] == 30 - 1 - 5 - 1 and a["seed"] == 20261220          # s00; the 5 stills of v1; s02
    assert all(f["split"] == RF.p7_split(f["source"]) for f in a["frames"])
    assert len(RF.anchor_frames(stills, ex, 1000, 3)["frames"]) == a["eligible"]
    with pytest.raises(ValueError, match="twice"):
        RF.anchor_frames(stills + stills[:1], {}, 5, 1)


def test_manifest_polarity_and_group_counts(tmp_path):
    _res, _idx, args = _bprime_case(tmp_path)
    ds = RF.RealFrameTiles(args[6], "all", RF.BPRIME_MIXES["bpKD"], 500, 2, return_group=True)
    m = ds.manifest()
    assert m["polarity"]["frames"]["r6x"] == {"dark": 2, "light": 2}
    assert m["polarity"]["frames"]["r6l"] == {"light": 2} and m["polarity"]["frames"]["r6c"]
    tiles = m["polarity"]["tiles"]
    assert sum(sum(v.values()) for k, v in tiles.items() if k in RF.R6_POS) == sum(
        ds.alloc[k] for k in RF.R6_POS)
    assert m["groups"]["tiles"] == {"POS": sum(ds.alloc[k] for k in ("pos", "r6c", "r6l", "r6x")),
                                    "CLEAN": sum(ds.alloc[k] for k in RF.KINDS if RF.KIND_GROUP[k] == 1
                                                 and k in ds.alloc),
                                    "ANC": ds.alloc["anc"]}
    assert m["bprime"]["n_fakes"] == {"r6c": 4, "r6l": 2, "r6x": 4} and m["return_group"]


# --------------------------------------------------------------------------- #
# darkness audit
# --------------------------------------------------------------------------- #

class _StubTiles:
    def __init__(self, dark_smoke, n=40):
        self.dark_smoke, self.n = dark_smoke, n

    def __len__(self):
        return self.n

    def group_of(self, i):
        return RF.GROUP_ANC if i % 10 == 9 else RF.GROUP_POS

    def _read(self, i):
        rng = np.random.default_rng(i)
        mask = np.where(rng.random((32, 32)) < 0.4, RF.MASK_SMOKE, 0).astype(np.uint8)
        mask[:2] = RF.MASK_IGNORE
        if self.dark_smoke:
            img = np.full((32, 32, 3), 200, np.uint8)
            img[mask == RF.MASK_SMOKE] = 30
        else:
            img = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
        if i % 10 == 9:
            mask[:] = RF.MASK_IGNORE
        return img, mask


def test_darkness_audit_separates_dark_equals_smoke():
    bal = RF.darkness_audit(_StubTiles(False), 30, 1)
    dark = RF.darkness_audit(_StubTiles(True), 30, 1)
    assert abs(bal["darkness_auc"] - 0.5) < 0.03 and dark["darkness_auc"] > 0.99
    assert 0.0 <= bal["smoothness_auc"] <= 1.0 and bal["tiles"] == 30
    assert RF.darkness_audit(_StubTiles(True), 30, 1) == dark                      # seeded
    assert RF.DARKNESS_BAR == (0.40, 0.60)


def test_darkness_audit_record_on_the_toy_indexes(tmp_path):
    _res, _idx, args = _bprime_case(tmp_path)
    kept = tmp_path / "kept.json"
    kept.write_text(json.dumps({"kept": ["p_train", "p_val"]}))
    rec = RF.darkness_audit_record(args[6], args[0], kept, tmp_path / "p20" / "darkness_audit.json", n=20, seed=3)
    assert rec["index_sha256"] == RP._sha256(args[6]) and rec["p18_index"]["sha256"] == RP._sha256(args[0])
    assert set(rec["results"]) == {"p18A", "bpD", "bpKD"}
    assert rec["results"]["bpKD"]["shares"] == RF.BPRIME_MIXES["bpKD"] and rec["results"]["bpD"]["tiles"] == 20
    assert rec["enforced"] == (not RF.DARKNESS_BAR[0] <= rec["results"]["p18A"]["darkness_auc"] <= RF.DARKNESS_BAR[1])
    assert json.loads((tmp_path / "p20" / "darkness_audit.json").read_text()) == rec


# --------------------------------------------------------------------------- #
# gates
# --------------------------------------------------------------------------- #

def test_bprime_gates_refuse_missing_failed_or_foreign_files(tmp_path):
    _res, _idx, args = _bprime_case(tmp_path)
    index = args[6]
    with pytest.raises(RF.BPrimeGateError, match="g7_bprime.json missing"):
        RF.bprime_gates(index)
    _gate_files(index)
    out = RF.bprime_gates(index)
    assert out["index_sha256"] == RP._sha256(index) and set(out["qa_sheets"]) == RF.R6_POS
    assert out["darkness"]["enforced"] is False and out["g7e_e2_exclude"] == "absent at gate time"
    for kw, msg in (({"skip": ("g7d",)}, "g7d_dev.json missing"), ({"g7d": 1}, "G7d"), ({"g7e": 2}, "G7e"),
                    ({"skip": ("qa_r6x",)}, "qa_overlay_r6x"), ({"realism": 37}, "realism gate"),
                    ({"enforced_bad": True, "audit_ok": False}, "darkness")):
        for p in index.parent.glob("*.json*"):
            if p.name != index.name:
                p.unlink()
        for p in index.parent.glob("qa_overlay_*.jpg"):
            p.unlink()
        _gate_files(index, **kw)
        with pytest.raises(RF.BPrimeGateError, match=msg):
            RF.bprime_gates(index)
    _gate_files(index, enforced_bad=False, audit_ok=False)     # the bar is enforced only if p18A's mix fails it
    assert RF.bprime_gates(index)["darkness"]["enforced"] is False
    _gate_files(index, enforced_bad=True, audit_ok=True)
    assert RF.bprime_gates(index)["darkness"]["enforced"] is True
    (index.parent / "qa_overlay_r6l.jpg").write_bytes(b"not the sheet")
    with pytest.raises(RF.BPrimeGateError, match="QA sheet"):
        RF.bprime_gates(index)
    _gate_files(index)
    index.write_text(index.read_text() + " ")                                  # the index changed after its gates
    with pytest.raises(RF.BPrimeGateError, match="another index"):
        RF.bprime_gates(index)


# --------------------------------------------------------------------------- #
# refusals and drops
# --------------------------------------------------------------------------- #

def test_the_bprime_index_refuses_bad_inputs_and_drops_sealed_matches(tmp_path):
    args = _bprime_case(tmp_path, build=False)
    p18, fakes, passed, bg, fg, anchors, out = args
    with pytest.raises(ValueError, match="not a p18 index"):
        RF.build_bprime_index(tmp_path / "base" / "index.json", fakes, passed, bg, fg, anchors, out)
    with pytest.raises(ValueError, match="two manifests"):
        RF.build_bprime_index(p18, {**fakes, "r6l": fakes["r6l"] + fakes["r6c"]}, passed, bg, fg, anchors, out)
    with pytest.raises(ValueError, match="unknown fake kind"):
        RF.build_bprime_index(p18, {**fakes, "r6q": fakes["r6l"]}, passed, bg, fg, anchors, out)
    RF.build_bprime_index(*args)
    with pytest.raises(ValueError, match="already holds b'"):
        RF.build_bprime_index(out, fakes, passed, bg, fg, anchors, tmp_path / "x.json")
    drop = tmp_path / "g7b.json"
    drop.write_text(json.dumps({"index_sha256": "x", "matches": 2, "pass": False,
                                "drop_ids": ["f302", "a1:c1_pakistan:a0.jpg"],
                                "matched": {"f302": ["sealed"], "a1:c1_pakistan:a0.jpg": ["sealed"]}}))
    res = RF.build_bprime_index(*args[:6], tmp_path / "d.json", drop_path=drop)
    idx = json.loads((tmp_path / "d.json").read_text())
    ids = {(f["kind"], f["id"]) for f in idx["frames"]}
    assert ("r6x", "f302") not in ids and ("r6xc", "f302") not in ids and ("r6x", "f303") in ids
    assert "a1:c1_pakistan:a0.jpg" not in {i for _k, i in ids} and res["bprime"]["n_fakes"]["r6x"] == 3
    assert res["bprime"]["dropped_sealed"]["ids"] == ["a1:c1_pakistan:a0.jpg", "f302"]
    drop.write_text(json.dumps(["f999"]))
    with pytest.raises(ValueError, match="not among the consensus fakes"):
        RF.build_bprime_index(*args[:6], tmp_path / "d.json", drop_path=drop)
    (tmp_path / "bg" / "s0.jpg").write_bytes((tmp_path / "bg" / "b0.jpg").read_bytes())   # a twin re-rendered
    with pytest.raises(ValueError, match="fresh grids folder|differs from its recorded sha256"):
        RF.build_bprime_index(*args[:6], tmp_path / "e.json")


def test_new_kind_qa_sheet_and_cli(tmp_path):
    _res, _idx, args = _bprime_case(tmp_path)
    res = RF.make_r6c_qa(args[6], tmp_path / "qa_r6x.jpg", n=3, seed=1, kind="r6x")
    doc = json.loads((tmp_path / "qa_r6x.jpg.json").read_text())
    assert res["n"] == 3 and doc["kind"] == "r6x" and len(doc["alignment_all"]) == 4
    assert RF.main(["bprime", "qa", "--index", str(args[6]), "--kind", "r6l",
                    "--out", str(tmp_path / "qa_r6l.jpg")]) == 0
    assert json.loads((tmp_path / "qa_r6l.jpg.json").read_text())["n"] == 2


# --------------------------------------------------------------------------- #
# regression: p7 / p8 / p18 draws, reads and the QA sheet are byte-identical
# --------------------------------------------------------------------------- #

#: Computed with the code before T4 (p18 toy index of test_real_frames_p18._case): sha256[:16] of the plans of
#: epochs 0, 1, 2 and of the manifest's path-free keys.
GOLDEN_PLANS = {
    "p7A:train:400:3": (["3d7ded75d4f553d1", "a918507a95d47215", "a8474cf4d6efd212"], "7539ee46d1b9aa43"),
    "p7A:val:40:4": (["fb3e8fb99f6c0d8b", "a585080315203255", "d3fd0171ea9ad785"], "fb4ad3dcddc54c51"),
    "p7A:all:123:5": (["5f45cf0196fa6050", "cb897bc0b9d74bfb", "f8f92fd85cc41bb9"], "e9cc2368389811ea"),
    "p7B:train:400:3": (["234a5d7e34305c9e", "a088ab2f7a4ca39e", "e60aa914b876e581"], "dc9e011b48e89e35"),
    "p7B:val:40:4": (["b6db733b75bf5cea", "36203d11882a95a4", "ad07e552ddbbeb3c"], "3f63c6537021bbbc"),
    "p7B:all:123:5": (["0299bb36ac3cb699", "1348e4ec90539f01", "ff818a9656c92266"], "f9ecfb1cfbe68b80"),
    "p8A:train:400:3": (["e5df4aed29eb58e8", "525b0ebebbfc9e3f", "3f3ce053d5f88dad"], "18001410aba1ba37"),
    "p8A:val:40:4": (["edeaddacb191deee", "c498a3fae982cc88", "b8a5ddb0916ae3e0"], "11dba71ebaa4c4e4"),
    "p8A:all:123:5": (["741089126979a350", "626a5008228e9e95", "0e9ead8dead1edd0"], "8796605207235fb3"),
    "p8B:train:400:3": (["f706b7c8adaeebdb", "e23bc53ededcc4ec", "6a98448f23bbbf8b"], "8b1e60f5e17fc6a9"),
    "p8B:val:40:4": (["36af7ef675f60a3e", "93d9f7385491ea9c", "e3c7f9a9f51973b9"], "831da7c805c1b4ca"),
    "p8B:all:123:5": (["eaee54fc95766efb", "23d47d056c08cde8", "2f396fa1d9fa4467"], "ac381422c24486d7"),
    "p18A:train:400:3": (["89b9fd0907c2383c", "978f47b3f843c36d", "fdac86a6266b6629"], "a36dcfaae0bc88eb"),
    "p18A:val:40:4": (["d0215bbe4bc236bb", "ce9c4af53147bf96", "40236625d82f2a66"], "f08b844400a1dad1"),
    "p18A:all:123:5": (["1ae01170b3a13c90", "2451eb358c80521d", "4de467ecec0ff550"], "10a228fb5aab7e87"),
    "p18B:train:400:3": (["8532dfea9663ea08", "d9f62c14cbb6367e", "669b23569ff4c7be"], "8aaa4136f43e3aa6"),
    "p18B:val:40:4": (["5b5f73d1bd07a246", "041f6fe60f956e6f", "2b2f3d41be45b40d"], "76a86c34cf93f4a7"),
    "p18B:all:123:5": (["f46f462abce24f56", "043e60b554428c23", "cd45065e7382945d"], "ebf681361b0e85df"),
}
GOLDEN_MANIFEST_KEYS = [
    "alloc", "base_index", "draws_per_frame", "enhance", "frames", "geometry", "index", "index_sha256", "kept",
    "label_rule", "n8", "n8r_draws_per_vehicle", "n8r_origin_shares", "n8r_origin_tiles", "n8r_origin_vehicles",
    "n8r_sampling", "pos_sampling", "pos_source_frames", "pos_source_shares", "pos_source_tiles", "r6c",
    "r6c_sampling", "resample", "shares", "sources", "split", "split_rule", "tile", "tiles"]
GOLDEN_READS, GOLDEN_GETITEM, GOLDEN_QA = "acaeb5ba24aaddc7", "2209038d81eb69f2", "d79f243d355bf3d9"


def _h(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()[:16]


def _plan_digest(ds) -> str:
    return hashlib.sha256(json.dumps([[list(v) if isinstance(v, tuple) else v for v in p]
                                      for p in ds._plan]).encode()).hexdigest()[:16]


def test_p7_p8_p18_draws_are_unchanged(tmp_path):
    _case(tmp_path)
    idx = tmp_path / "p18" / "index.json"
    for key, (plans, man) in GOLDEN_PLANS.items():
        mix, split, n, seed = key.split(":")
        ds = RF.RealFrameTiles(idx, split, RF.P7_MIXES[mix], int(n), int(seed))
        got = [_plan_digest(ds)]
        for e in (1, 2):
            ds.set_epoch(e)
            got.append(_plan_digest(ds))
        m = ds.manifest()
        keep = {k: m[k] for k in ("frames", "sources", "tiles", "alloc", "shares", "resample", "geometry",
                                  "pos_sampling", "pos_source_frames", "pos_source_tiles", "pos_source_shares",
                                  "draws_per_frame", "n8r_draws_per_vehicle", "n8r_sampling", "n8r_origin_vehicles",
                                  "n8r_origin_tiles", "n8r_origin_shares", "r6c_sampling", "enhance", "tile",
                                  "kept", "split")}
        assert (got, _h(keep)) == (plans, man), key
        assert sorted(m) == GOLDEN_MANIFEST_KEYS, key
    ds = RF.RealFrameTiles(idx, "all", RF.P7_MIXES["p18B"], 60, 11)
    h = hashlib.sha256()
    for i in range(len(ds)):
        t, mk = ds._read(i)
        h.update(t.tobytes())
        h.update(mk.tobytes())
    assert h.hexdigest()[:16] == GOLDEN_READS
    h = hashlib.sha256()
    for i in range(0, len(ds), 7):
        x, y = ds[i]
        h.update(x.numpy().tobytes())
        h.update(y.numpy().tobytes())
    assert h.hexdigest()[:16] == GOLDEN_GETITEM
    RF.make_r6c_qa(idx, tmp_path / "qa.jpg", n=3, seed=1)
    doc = json.loads((tmp_path / "qa.jpg.json").read_text())
    assert sorted(doc) == ["alignment_all", "alignment_summary", "index", "index_sha256", "n", "n_fakes", "seed",
                           "sheet_sha256", "shown", "smoke_le_clean"]
    assert _h({k: doc[k] for k in ("sheet_sha256", "n_fakes", "seed", "n", "shown", "alignment_all",
                                   "alignment_summary", "smoke_le_clean")}) == GOLDEN_QA


def test_p18_mixes_on_the_bprime_index_ignore_the_new_kinds(tmp_path):
    """A p18 mix drawn on a b' index uses only p18's kinds (no anchor, no r6l / r6x tile)."""
    _res, _idx, args = _bprime_case(tmp_path)
    ds = RF.RealFrameTiles(args[6], "all", RF.P7_MIXES["p18A"], 200, 4)
    assert set(ds.alloc) == set(RF.P7_MIXES["p18A"]) and {k for k, *_r in ds._plan} <= set(RF.KINDS[:7])

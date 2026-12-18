"""p22a (P22_NOTES "Quick arm"): p21KDa plus ``ccn`` -- the bg-QA kits' keep == true close-up clean frames, all-0
masks, treated as ytc frames.  The p22aKD mix, the ccn index (kept only, leak check, masks), its gates (p21KDa's on
the parent plus the ccn ones), the trainer's p22aKD arm -- and p21KDa's own mix and draws unchanged."""

from __future__ import annotations

import json
import math

import cv2
import numpy as np
import pytest
import torch

from mlcore.training import real_frames as RF
from mlcore.training import real_plumes as RP
from mlcore.training import train_unet as T
from tests.test_real_frames_bprime import _plan_digest, _record_grids, _save_grid
from tests.test_real_frames_p18 import H, W, _gates
from tests.test_real_frames_p21 import _e2x, _known
from tests.test_real_frames_p21a import _kept, _p21a_audit, _p21a_case
from tests.test_train_unet_distill import _run, _teacher


def _clip(split, n):
    """The n-th pexels clip id whose ccn source p7_split sends to *split*."""
    return [f"pexels_{i}" for i in range(4000) if RF.p7_split(f"ccn:pexels_{i}") == split][n]


def _frame(d, stem):
    p = d / "frames" / f"{stem}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([7, *map(ord, stem)])
    img = cv2.resize(rng.integers(0, 256, (12, 18, 3)).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(p), img)
    return p


def _kits(tmp_path, *, extra_kept=()):
    """Two toy kits' merged.json: kept frames in train and val sources (one clip with two frames), a keep == false
    frame, a frame with no keep field, and the grids (one with a region, others with none)."""
    d = tmp_path / "ccn"
    rows = {"a": [(_clip("train", 0), "f0050", True), (_clip("train", 0), "f0100", True),
                  (_clip("train", 1), "f0050", False), (_clip("val", 0), "f0050", True)],
            "b": [(_clip("train", 2), "f0050", True), (_clip("val", 1), "f0050", True),
                  (_clip("val", 2), "f0050", None), *extra_kept]}
    merged, grids, frames = [], d / "grids", {}
    for kit, items in rows.items():
        doc = {}
        for clip, f, keep in items:
            p = _frame(d, f"{clip}_{f}")
            ref = f"ccn:{p.stem}"
            _save_grid(grids, ref, [(140, 110, 240, 180, 0.95)] if f == "f0050" else [])
            frames[ref] = p
            doc[str(p)] = {"code": "x", "why": "ok"} if keep is None else {"code": "x", "keep": keep}
        m = d / f"kit_{kit}" / "merged.json"
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_text(json.dumps(doc))
        merged.append(m)
    _record_grids(grids, frames)
    return merged, grids, frames


def _p22a_case(tmp_path, **kw):
    _res, _idx, pidx, inp = _p21a_case(tmp_path)
    merged, grids, frames = _kits(tmp_path, **kw)
    e2, known = _e2x(tmp_path), _known(tmp_path)
    out = tmp_path / "train_p22a" / "index.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    res = RF.build_p22a_index(pidx, merged, grids, out, e2_exclude=e2, known_ids=known)
    return res, json.loads(out.read_text()), out, {"parent": pidx, "merged": merged, "grids": grids, "frames": frames,
                                                   "p18": inp["p18"], "e2": e2, "known": known}


def test_p22a_mix_is_p21kda_with_ytc_012_and_ccn_008():
    mix, base = RF.P22_MIXES[RF.P22A_MIX], RF.P21_MIXES[RF.P21A_MIX]
    assert RF.P22A_MIX == "p22aKD" and math.isclose(sum(mix.values()), 1.0, abs_tol=1e-9)
    assert mix["ytc"] == 0.12 and mix["ccn"] == 0.08 and set(mix) == set(base) | {"ccn"}
    assert {k: v for k, v in mix.items() if k not in ("ytc", "ccn")} == {k: v for k, v in base.items() if k != "ytc"}
    assert math.isclose(mix["ytc"] + mix["ccn"], base["ytc"]) and mix["anc"] == 0.20
    assert set(RF.P21_MIXES) == {"p21KD", RF.P21A_MIX} and RF.P21_MIXES[RF.P21A_MIX] == base   # p21a unchanged
    assert RF.TILE_KIND_GROUP["ccn"] == RF.GROUP_CLEAN and "ccn" not in RF.KINDS and "ccn" not in RF.P21_KINDS
    assert "p22aKD" in T.DESIGN_MIXES


def test_ccn_indexes_kept_frames_only_with_all_zero_masks(tmp_path):
    res, idx, out, inp = _p22a_case(tmp_path)
    parent = json.loads(inp["parent"].read_text())
    n = len(parent["frames"])
    assert idx["frames"][:n] == parent["frames"]                       # the p21KDa frames as they are
    ccn = idx["frames"][n:]
    assert len(ccn) == 5 and {f["kind"] for f in ccn} == {"ccn"}      # 7 rows: 1 keep == false and 1 without keep out
    assert res["p22a"]["ccn"]["frames"] == 5 and idx["counts"]["ccn"] == 5
    paths = {f["path"] for f in ccn}
    assert all("pexels" in p for p in paths) and not any(str(_clip("train", 1)) in p for p in paths)
    for f in ccn:
        m = cv2.imread(f["mask"], cv2.IMREAD_GRAYSCALE)
        assert m.shape == (H, W) and not m.any() and f["mask_sha256"] == RP._sha256(f["mask"])
        assert f["source"] == f["group"] == f"ccn:{RF.ccn_clip_id(f['path'])}" and f["split"] == RF.p7_split(f["source"])
        assert f["smoke_px"] == 0 and f["ignore_px"] == 0 and f["p21_fallback"]
    assert {f["source"] for f in ccn if "_f0050" in f["path"]} >= {f"ccn:{_clip('train', 0)}"}
    assert idx["by_kind_split"]["ccn:train"] == 3 and idx["by_kind_split"]["ccn:val"] == 2
    assert idx["p22a"]["shares"] == RF.P22_MIXES[RF.P22A_MIX] and idx["p21a"] == parent["p21a"]
    assert RF.ccn_clip_id("/x/4tEBrj8f4wE_0162103.png") == "4tEBrj8f4wE"
    assert RF.ccn_clip_id("/x/pexels_10637506_f0050.png") == "pexels_10637506"


def test_ccn_leak_check_as_ytc(tmp_path):
    _res, _i, _o, inp = _p22a_case(tmp_path)
    frames = sorted(inp["frames"].items())
    by_clip = {RF.ccn_clip_id(p): (r, p) for r, p in frames}
    hit_ref, hit_path = by_clip[_clip("train", 2)]
    e2 = _e2x(tmp_path / "e2b", ids=[_clip("val", 0).upper()], images=[("E2#1", hit_path)])
    out = tmp_path / "leak" / "index.json"
    out.parent.mkdir()
    res = RF.build_p22a_index(inp["parent"], inp["merged"], inp["grids"], out, e2_exclude=e2, known_ids=inp["known"])
    dropped = res["p22a"]["ccn"]["dropped"]
    assert dropped[str(hit_path)] == "e2_phash"
    assert {v for v in dropped.values()} == {"e2_phash", "e2_id"} and str(hit_path) in dropped
    assert res["p22a"]["ccn"]["frames"] == 5 - len(dropped)
    known = _known(tmp_path / "k2", ids=[_clip("train", 0)])
    res = RF.build_p22a_index(inp["parent"], inp["merged"], inp["grids"], out, e2_exclude=inp["e2"], known_ids=known)
    assert sum(v == "known_id" for v in res["p22a"]["ccn"]["dropped"].values()) == 2


def test_p22a_tiles_draw_ccn_as_clean_and_leave_p21kda_draws_alone(tmp_path):
    _res, idx, out, inp = _p22a_case(tmp_path)
    mix = RF.P22_MIXES[RF.P22A_MIX]
    ds = RF.RealFrameTiles(out, "train", mix, 5000, 1337, kept=["p_train", "p_val"], return_group=True)
    assert ds.alloc["anc"] == 1000 and ds.alloc["ccn"] == 400 and ds.alloc["ytc"] == 600 and ds.alloc["ytr"] == 800
    assert sum(ds.alloc.values()) == 5000
    seen = 0
    for i, (k, *_r) in enumerate(ds._plan):
        if k == "ccn" and seen < 15:
            _tile, mask = ds._read(i)
            assert not mask.any() and ds.group_of(i) == RF.GROUP_CLEAN
            seen += 1
    assert seen == 15 and set(ds.yt_channel_counts()["ccn"]) <= {f["source"] for f in idx["frames"] if f["kind"] == "ccn"}
    assert ds.manifest()["p22a"]["mix"] == RF.P22A_MIX and ds.manifest()["groups"]["tiles"]["CLEAN"] >= 1000
    val = RF.RealFrameTiles(out, "val", {k: v for k, v in mix.items() if k != "anc"}, 100, 2, kept=["p_train", "p_val"],
                            resample=False)
    assert val.alloc["ccn"] > 0
    # p21KDa's own mix draws the same on the parent index and on the p22a index (ccn is only appended)
    p21 = RF.P21_MIXES[RF.P21A_MIX]
    a = RF.RealFrameTiles(inp["parent"], "train", p21, 400, 5, kept=["p_train", "p_val"])
    b = RF.RealFrameTiles(out, "train", p21, 400, 5, kept=["p_train", "p_val"])
    assert _plan_digest(a) == _plan_digest(b) and "ccn" not in b.alloc


def test_p22a_gates(tmp_path):
    _res, idx, out, inp = _p22a_case(tmp_path)
    with pytest.raises(RF.P21GateError, match="g7_r6c.json missing"):    # the parent's p21KDa gates run first
        RF.p22a_gates(out)
    _gates(inp["p18"])
    with pytest.raises(RF.P21GateError, match="darkness_audit_p21a.json missing"):
        RF.p22a_gates(out)
    _p21a_audit(inp["parent"], tmp_path)
    ok = RF.p22a_gates(out)
    assert ok["ccn"]["frames"] == 5 and ok["leak"] == {"checked": 5, "failed": 0} and ok["mix"] == RF.P22A_MIX
    assert ok["p21a"]["index_sha256"] == RP._sha256(inp["parent"])
    ccn = [f for f in idx["frames"] if f["kind"] == "ccn"]
    with pytest.raises(RF.P21GateError, match="not a p22a index"):
        RF.p22a_gates(inp["parent"])
    # a non-zero mask
    m = cv2.imread(ccn[0]["mask"], cv2.IMREAD_GRAYSCALE)
    m[0, 0] = RF.MASK_SMOKE
    cv2.imwrite(ccn[0]["mask"], m)
    with pytest.raises(RF.P21GateError, match="all-0"):
        RF.p22a_gates(out)
    m[0, 0] = 0
    cv2.imwrite(ccn[0]["mask"], m)
    RF.p22a_gates(out)
    # a frame no longer keep == true in its kit
    kit = inp["merged"][0]
    doc = json.loads(kit.read_text())
    kit.write_text(json.dumps({k: {**v, "keep": False} for k, v in doc.items()}))
    with pytest.raises(RF.P21GateError, match="changed"):
        RF.p22a_gates(out)
    kit.write_text(json.dumps(doc))
    RF.p22a_gates(out)
    # E2_EXCLUDE changed after the leak check
    inp["e2"].write_text(inp["e2"].read_text() + " ")
    with pytest.raises(RF.P21GateError, match="E2_EXCLUDE|changed"):
        RF.p22a_gates(out)


def test_train_unet_p22akd_arm(tmp_path, monkeypatch):
    """p22aKD: p21KDa's objective, schedule and selection; its gates (p22a_gates) never waived; the checkpoint
    records the mix with ccn in its allocation."""
    _res, idx, out, inp = _p22a_case(tmp_path)
    kept = _kept(tmp_path)
    monkeypatch.setattr(T, "get_device", lambda: torch.device("cpu"))
    teacher = _teacher(tmp_path)
    opts = {"index": str(out), "kept": str(kept), "mix": "p22aKD", "train": 5000, "val": 1000}
    kd = {"teacher": str(teacher), "teacher_sha": RP._sha256(teacher), "lam_anchor": 1.0, "lam_pos": 0.5,
          "tau_clean": 0.1, "hard_targets": False}
    with pytest.raises(RF.P21GateError, match="g7_r6c.json missing"):
        _run(T, tmp_path, opts, kd)
    _gates(inp["p18"])
    _p21a_audit(inp["parent"], tmp_path)
    with pytest.raises(ValueError, match="p22aKD trains with"):
        _run(T, tmp_path, opts, {**kd, "hard_targets": True})
    summary = _run(T, tmp_path, opts, kd, epochs=1)
    tr = torch.load(str(tmp_path / "cand.pt"), map_location="cpu", weights_only=False)["dataset_manifest"]["train"]
    assert tr["mix"] == "p22aKD" and tr["mix_shares"] == RF.P22_MIXES["p22aKD"]
    assert tr["alloc"]["ccn"] == 3 and tr["bprime"]["gates"]["ccn"]["frames"] == 5
    assert tr["bprime"]["design"] == "p21/P21_PLAN.md" and len(summary["history"]) == 1

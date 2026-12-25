"""p22b (P21_PLAN A9): the ``ccr`` kind -- product-proposer region crops of QA-window clean close-up clips (all-0
masks, the +10 % crop box, no jitter, no flip, <= 40 per clip) on the p22a index, the p22bKD mix, the index and its
gates (p22a's on the parent plus the ccr ones, the leak check as ccn / ytc), the trainer's arm."""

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
from tests.test_real_frames_bprime import _plan_digest
from tests.test_real_frames_p18 import H, W, _gates
from tests.test_real_frames_p21 import _e2x, _known
from tests.test_real_frames_p21a import _kept, _p21a_audit
from tests.test_real_frames_p22a import _p22a_case
from tests.test_train_unet_distill import _run, _teacher

FRAMES = (0, 5, 10)


def _pid(split, n, base=7000):
    return [str(i) for i in range(base, base + 4000) if RF.p7_split(f"ccn:pexels_{i}") == split][n]


def _clip(ccr, pid, t0, kind, n_regions, status="ok"):
    name = f"ccr_px_{pid}_{int(t0 * 1000):07d}"
    mp4 = ccr / "clips" / f"{name}.mp4"
    mp4.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15, (W, H))
    rng = np.random.default_rng([int(pid), 3])
    for i in range(11):
        img = cv2.resize(rng.integers(0, 256, (9, 12, 3)).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
        vw.write(img)
    vw.release()
    rec = {"clip": name, "source": "pexels", "id": pid, "t0": t0, "dur": 6.0, "kind": kind, "block": "b",
           "frames": 11, "sha256": RP._sha256(mp4), "status": status}
    rows = [{"clip": name, "frame": FRAMES[k % 3], "seq": k, "shape": [H, W], "bbox": [20 + k, 30, 60 + k, 70],
             "crop": [18 + k, 28, 64 + k, 74], "vehicle": [10.0, 10.0, 200.0, 150.0], "veh_type": "car",
             "veh_conf": 0.9, "n_blocks": 3} for k in range(n_regions)]
    return rec, rows


def _ccr_case(tmp_path):
    _res, _idx, p22a, inp = _p22a_case(tmp_path)
    ccr = tmp_path / "ccr"
    specs = [(_pid("train", 0), 3.7, "qa", 50), (_pid("train", 1), 1.0, "qa", 6), (_pid("val", 0), 2.0, "qa", 5),
             (_pid("train", 2), 9.0, "extra", 7)]
    led, rows = {}, []
    for pid, t0, kind, n in specs:
        rec, rs = _clip(ccr, pid, t0, kind, n)
        led[rec["clip"]] = rec
        rows += rs
    (ccr / "clips.json").write_text(json.dumps({"schema": "asg.p22_ccr_clips/1", "clips": led}))
    (ccr / "regions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "train_p22b" / "index.json"
    out.parent.mkdir()
    res = RF.build_p22b_index(p22a, ccr, out, e2_exclude=inp["e2"], known_ids=inp["known"])
    return res, json.loads(out.read_text()), out, {**inp, "p22a": p22a, "ccr": ccr, "led": led, "specs": specs}


def test_p22b_mix_is_a9s_shares():
    mix = RF.P22_MIXES[RF.P22B_MIX]
    assert RF.P22B_MIX == "p22bKD" and math.isclose(sum(mix.values()), 1.0, abs_tol=1e-9)
    assert mix == {"pos": 0.132, "r6c": 0.044, "r6cc": 0.022, "n8": 0.066, "n8r": 0.066, "bgx": 0.025, "mined": 0.025,
                   "ytr": 0.16, "ytc": 0.10, "ccn": 0.02, "ccr": 0.14, "anc": 0.20}
    assert set(RF.P21_MIXES) == {"p21KD", RF.P21A_MIX} and RF.P22_MIXES[RF.P22A_MIX]["ytc"] == 0.12
    assert RF.TILE_KIND_GROUP["ccr"] == RF.GROUP_CLEAN and "ccr" not in RF.P21_KINDS and "ccr" in RF.ALL_TILE_KINDS
    assert "p22bKD" in T.DESIGN_MIXES


def test_ccr_index_is_qa_window_clips_capped_with_all_zero_masks(tmp_path):
    res, idx, out, inp = _ccr_case(tmp_path)
    parent = json.loads(inp["p22a"].read_text())
    n = len(parent["frames"])
    assert idx["frames"][:n] == parent["frames"]
    ccr = idx["frames"][n:]
    per = {}
    for f in ccr:
        per[f["clip"]] = per.get(f["clip"], 0) + 1
    qa = [name for name, r in inp["led"].items() if r["kind"] == "qa"]
    assert set(per) == set(qa) and sorted(per.values()) == [5, 6, 40]          # the extra window is left out
    assert res["p22b"]["ccr"]["items"] == 51 and idx["counts"]["ccr"] == 51
    rows = {(json.loads(ln)["clip"], json.loads(ln)["frame"], tuple(json.loads(ln)["crop"]))
            for ln in (inp["ccr"] / "regions.jsonl").read_text().splitlines()}
    for f in ccr:
        assert f["kind"] == "ccr" and (f["clip"], f["frame"], tuple(f["crop"])) in rows
        assert not cv2.imread(f["mask"], cv2.IMREAD_GRAYSCALE).any() and f["split"] == RF.p7_split(f"ccn:{f['video']}")
        assert cv2.imread(f["path"]).shape[:2] == (H, W) and f["source"] == f"ccr:{f['video']}"
    assert idx["p22b"]["shares"] == RF.P22_MIXES[RF.P22B_MIX] and idx["p22a"] == parent["p22a"]
    allrows = [json.loads(ln) for ln in (inp["ccr"] / "regions.jsonl").read_text().splitlines()]
    assert RF.ccr_select(inp["led"], allrows) == RF.ccr_select(inp["led"], allrows)        # seeded
    assert sorted(map(len, RF.ccr_select(inp["led"], allrows).values())) == [5, 6, 40]


def test_ccr_leak_check(tmp_path):
    _res, idx, out, inp = _ccr_case(tmp_path)
    first = next(f for f in idx["frames"] if f["kind"] == "ccr")
    e2 = _e2x(tmp_path / "e2b", ids=[_pid("train", 1)], images=[("E2#1", first["path"])])
    o2 = tmp_path / "leak" / "index.json"
    o2.parent.mkdir()
    res = RF.build_p22b_index(inp["p22a"], inp["ccr"], o2, e2_exclude=e2, known_ids=inp["known"])
    d = res["p22b"]["ccr"]["dropped"]
    assert d.get("e2_phash", 0) >= 1 and d.get("e2_id", 0) == 6 and res["p22b"]["ccr"]["items"] == 51 - sum(d.values())
    known = _known(tmp_path / "k2", ids=[])
    assert RF.build_p22b_index(inp["p22a"], inp["ccr"], o2, e2_exclude=inp["e2"], known_ids=known)["p22b"]


def test_ccr_tiles_are_the_crop_without_jitter_or_flip(tmp_path):
    _res, idx, out, inp = _ccr_case(tmp_path)
    mix = RF.P22_MIXES[RF.P22B_MIX]
    ds = RF.RealFrameTiles(out, "train", mix, 5000, 1337, kept=["p_train", "p_val"], return_group=True)
    assert ds.alloc["ccr"] == 700 and ds.alloc["ccn"] == 100 and sum(ds.alloc.values()) == 5000
    seen = 0
    for i, (k, fi, crop, flip, geom) in enumerate(ds._plan):
        if k != "ccr" or seen >= 10:
            continue
        f = ds.frames["ccr"][fi]
        assert crop == tuple(f["crop"]) and flip is False and geom == "ccr" and ds.group_of(i) == RF.GROUP_CLEAN
        tile, mask = ds._read(i)
        assert not mask.any() and tile.shape[:2] == (RF.P7_TILE, RF.P7_TILE)
        seen += 1
    assert seen == 10 and ds.geometry_counts()["ccr"] == {"ccr": 700}
    assert ds.manifest()["p22b"]["mix"] == RF.P22B_MIX
    val = RF.RealFrameTiles(out, "val", {k: v for k, v in mix.items() if k != "anc"}, 100, 2, kept=["p_train", "p_val"],
                            resample=False)
    assert val.alloc["ccr"] > 0
    for name, base_idx in (("p22aKD", inp["p22a"]), ("p21KDa", inp["parent"])):   # earlier mixes draw alike
        m = RF.P22_MIXES[RF.P22A_MIX] if name == "p22aKD" else RF.P21_MIXES[RF.P21A_MIX]
        a = RF.RealFrameTiles(base_idx, "train", m, 400, 5, kept=["p_train", "p_val"])
        b = RF.RealFrameTiles(out, "train", m, 400, 5, kept=["p_train", "p_val"])
        assert _plan_digest(a) == _plan_digest(b)


def test_p22b_gates(tmp_path):
    _res, idx, out, inp = _ccr_case(tmp_path)
    with pytest.raises(RF.P21GateError, match="g7_r6c.json missing"):
        RF.p22b_gates(out)
    _gates(inp["p18"])
    _p21a_audit(inp["parent"], tmp_path)
    ok = RF.p22b_gates(out)
    assert ok["ccr"]["items"] == 51 and ok["ccr"]["clips"] == 3 and ok["leak"]["failed"] == 0
    assert ok["p22a"]["ccn"]["frames"] == 5
    with pytest.raises(RF.P21GateError, match="not a p22b index"):
        RF.p22b_gates(inp["p22a"])
    ccr = [f for f in idx["frames"] if f["kind"] == "ccr"]
    m = cv2.imread(ccr[0]["mask"], cv2.IMREAD_GRAYSCALE)
    m[0, 0] = 255
    cv2.imwrite(ccr[0]["mask"], m)
    with pytest.raises(RF.P21GateError, match="all-0"):
        RF.p22b_gates(out)
    m[0, 0] = 0
    cv2.imwrite(ccr[0]["mask"], m)
    RF.p22b_gates(out)
    led = json.loads((inp["ccr"] / "clips.json").read_text())
    for r in led["clips"].values():
        r["kind"] = "extra"
    (inp["ccr"] / "clips.json").write_text(json.dumps(led))
    with pytest.raises(RF.P21GateError, match="changed"):
        RF.p22b_gates(out)


def test_train_unet_p22bkd_arm(tmp_path, monkeypatch):
    _res, idx, out, inp = _ccr_case(tmp_path)
    kept = _kept(tmp_path)
    monkeypatch.setattr(T, "get_device", lambda: torch.device("cpu"))
    teacher = _teacher(tmp_path)
    opts = {"index": str(out), "kept": str(kept), "mix": "p22bKD", "train": 5000, "val": 1000}
    kd = {"teacher": str(teacher), "teacher_sha": RP._sha256(teacher), "lam_anchor": 1.0, "lam_pos": 0.5,
          "tau_clean": 0.1, "hard_targets": False}
    with pytest.raises(RF.P21GateError, match="g7_r6c.json missing"):
        _run(T, tmp_path, opts, kd)
    _gates(inp["p18"])
    _p21a_audit(inp["parent"], tmp_path)
    with pytest.raises(ValueError, match="p22bKD trains with"):
        _run(T, tmp_path, opts, {**kd, "hard_targets": True})
    summary = _run(T, tmp_path, opts, kd, epochs=1)
    tr = torch.load(str(tmp_path / "cand.pt"), map_location="cpu", weights_only=False)["dataset_manifest"]["train"]
    assert tr["mix"] == "p22bKD" and tr["mix_shares"] == RF.P22_MIXES["p22bKD"]
    assert tr["alloc"]["ccr"] == 5 and tr["bprime"]["gates"]["ccr"]["items"] == 51 and len(summary["history"]) == 1

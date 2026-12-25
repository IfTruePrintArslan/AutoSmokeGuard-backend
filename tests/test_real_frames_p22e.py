"""p22e (P21_PLAN A12): the gated b' light fakes r6l / r6lc on the p22b index, the p22eKD mix, the index and its gates
(p22b's on the parent plus the r6l ones), the trainer's arm with L_max on clean tiles including r6lc."""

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
from tests.test_real_frames_bprime import _batch, _plan_digest, _twin_grids
from tests.test_real_frames_p18 import _gates, _src
from tests.test_real_frames_p21 import _e2x
from tests.test_real_frames_p21a import _kept, _p21a_audit
from tests.test_real_frames_p22b import _ccr_case
from tests.test_train_unet_distill import _run, _teacher


def _p22e_case(tmp_path, e2=None):
    _r, _i, p22b, inp = _ccr_case(tmp_path)
    tr, tr2, va = _src("train", "pexels:u"), _src("train", "pexels:x"), _src("val", "pexels:w")
    specs = [("f200", f"bg:stock:{tr}", "stock", "s0", "light", ()), ("f201", f"bg:stock:{tr2}", "stock", "s1", "light", ()),
             ("f202", f"bg:stock:{va}", "stock", "s2", "light", ()), ("f203", f"bg:stock:{va}", "stock", "s3", "light", ()),
             ("f204", f"bg:stock:{tr}", "stock", "s4", "light", ())]            # f204: not in kept.json
    manifest, _pass = _batch(tmp_path, "r6l", specs)
    keys = [(f"stock:s{k}.jpg", tmp_path / "bg" / f"s{k}.jpg", False) for k in range(5)]
    _twin_grids(tmp_path, keys)
    kept = tmp_path / "r6l" / "kept.json"
    kept.write_text(json.dumps({"kept": ["f200", "f201", "f202", "f203"]}))
    out = tmp_path / "train_p22e" / "index.json"
    out.parent.mkdir()
    res = RF.build_p22e_index(p22b, manifest, kept, tmp_path / "bggrids", tmp_path / "grids", out,
                              e2_exclude=e2 or inp["e2"])
    return res, json.loads(out.read_text()), out, {**inp, "p22b": p22b, "manifest": manifest, "kept": kept}


def test_p22e_mix_is_a12s_shares():
    mix = RF.P22_MIXES[RF.P22E_MIX]
    assert RF.P22E_MIX == "p22eKD" and math.isclose(sum(mix.values()), 1.0, abs_tol=1e-9)
    assert mix == {"pos": 0.132, "r6c": 0.044, "r6cc": 0.022, "r6l": 0.06, "r6lc": 0.03, "n8": 0.066, "n8r": 0.066,
                   "bgx": 0.025, "mined": 0.025, "ytr": 0.16, "ytc": 0.07, "ccn": 0.02, "ccr": 0.08, "anc": 0.20}
    assert RF.P22_MIXES["p22cKD"] == RF.P22_MIXES["p22bKD"] and "p22eKD" in T.DESIGN_MIXES
    assert set(RF.P21_MIXES) == {"p21KD", RF.P21A_MIX}


def test_the_index_adds_only_the_kept_light_fakes_and_their_twins(tmp_path):
    res, idx, out, inp = _p22e_case(tmp_path)
    parent = json.loads(inp["p22b"].read_text())
    n = len(parent["frames"])
    assert idx["frames"][:n] == parent["frames"]
    new = idx["frames"][n:]
    assert sorted(f["kind"] for f in new) == ["r6l"] * 4 + ["r6lc"] * 4
    assert {f["id"] for f in new} == {"f200", "f201", "f202", "f203"}            # f204 is left out
    assert res["p22e"]["fakes"]["r6l"] == 4 and res["p22e"]["fakes"]["r6lc"] == 4 and idx["counts"]["r6l"] == 4
    for f in new:
        if f["kind"] == "r6l":
            assert f["smoke_px"] > 0 and f["polarity"] == "light" and Path_ok(f["alpha"])
        else:
            assert f["proposals"] and f["fake"] == f"r6l:{f['id']}"
    assert {f["split"] for f in new if f["kind"] == "r6l"} == {"train", "val"}
    assert idx["p22b"] == parent["p22b"] and idx["p22e"]["shares"] == RF.P22_MIXES[RF.P22E_MIX]


def Path_ok(p):
    return cv2.imread(p, cv2.IMREAD_UNCHANGED) is not None


def test_the_leak_check_drops_a_pair_and_refuses_when_a_split_empties(tmp_path):
    _r, idx, out, inp = _p22e_case(tmp_path)
    fakes = {f["id"]: f for f in idx["frames"] if f["kind"] == "r6l"}
    o2 = tmp_path / "leak" / "index.json"
    o2.parent.mkdir()
    args = (inp["p22b"], inp["manifest"], inp["kept"], tmp_path / "bggrids", tmp_path / "grids", o2)
    res = RF.build_p22e_index(*args, e2_exclude=_e2x(tmp_path / "e2b", ids=[fakes["f200"]["source"]]))
    d = res["p22e"]["fakes"]["dropped_leak"]
    assert d == {"f200": "e2_id"} and res["p22e"]["fakes"]["r6l"] == 3 and res["p22e"]["fakes"]["r6lc"] == 3
    with pytest.raises(ValueError, match="train and val are needed"):
        RF.build_p22e_index(*args, e2_exclude=_e2x(tmp_path / "e2c", ids=[fakes["f202"]["source"], fakes["f203"]["source"]]))


def test_p22e_tiles_draw_the_light_fakes_with_their_labels(tmp_path):
    _r, idx, out, inp = _p22e_case(tmp_path)
    mix = RF.P22_MIXES[RF.P22E_MIX]
    ds = RF.RealFrameTiles(out, "train", mix, 5000, 1337, kept=["p_train", "p_val"], return_group=True)
    assert ds.alloc["r6l"] == 300 and ds.alloc["r6lc"] == 150 and ds.alloc["ccr"] == 400
    assert sum(ds.alloc.values()) == 5000
    got = {"r6l": 0, "r6lc": 0}
    for i, (k, *_r2) in enumerate(ds._plan):
        if k in got and got[k] < 8:
            _t, m = ds._read(i)
            if k == "r6l":
                assert ds.group_of(i) == RF.GROUP_POS
            else:
                assert not m.any() and ds.group_of(i) == RF.GROUP_CLEAN
            got[k] += 1
    assert got == {"r6l": 8, "r6lc": 8}
    val = RF.RealFrameTiles(out, "val", {k: v for k, v in mix.items() if k != "anc"}, 100, 2, kept=["p_train", "p_val"],
                            resample=False)
    assert val.alloc["r6l"] > 0 and val.alloc["r6lc"] > 0
    for m, base in ((RF.P22_MIXES[RF.P22B_MIX], inp["p22b"]), (RF.P21_MIXES[RF.P21A_MIX], inp["parent"])):
        a = RF.RealFrameTiles(base, "train", m, 400, 5, kept=["p_train", "p_val"])
        b = RF.RealFrameTiles(out, "train", m, 400, 5, kept=["p_train", "p_val"])
        assert _plan_digest(a) == _plan_digest(b)


def test_p22e_gates(tmp_path):
    _r, idx, out, inp = _p22e_case(tmp_path)
    with pytest.raises(RF.P21GateError, match="g7_r6c.json missing"):
        RF.p22e_gates(out)
    _gates(inp["p18"])
    _p21a_audit(inp["parent"], tmp_path)
    ok = RF.p22e_gates(out)
    assert ok["fakes"]["r6l"] == 4 and ok["leak"] == {"checked": 4, "failed": 0} and ok["p22b"]["ccr"]["items"] == 51
    with pytest.raises(RF.P21GateError, match="not a p22e index"):
        RF.p22e_gates(inp["p22b"])
    fake = next(f for f in idx["frames"] if f["kind"] == "r6l")
    a = cv2.imread(fake["alpha"], cv2.IMREAD_UNCHANGED)
    a[0, 0] = 255 - a[0, 0]
    cv2.imwrite(fake["alpha"], a)
    with pytest.raises(RF.P21GateError, match="alpha is missing or changed"):
        RF.p22e_gates(out)
    inp["kept"].write_text(json.dumps({"kept": ["f200"]}))
    with pytest.raises(RF.P21GateError, match="changed"):
        RF.p22e_gates(out)


def test_train_unet_p22ekd_arm_uses_lam_max(tmp_path, monkeypatch):
    _r, idx, out, inp = _p22e_case(tmp_path)
    kept = _kept(tmp_path)
    monkeypatch.setattr(T, "get_device", lambda: torch.device("cpu"))
    teacher = _teacher(tmp_path)
    opts = {"index": str(out), "kept": str(kept), "mix": "p22eKD", "train": 5000, "val": 1000}
    kd = {"teacher": str(teacher), "teacher_sha": RP._sha256(teacher), "lam_anchor": 1.0, "lam_pos": 0.5,
          "tau_clean": 0.1, "hard_targets": False, "lam_max": 0.3}
    with pytest.raises(RF.P21GateError, match="g7_r6c.json missing"):
        _run(T, tmp_path, opts, kd)
    _gates(inp["p18"])
    _p21a_audit(inp["parent"], tmp_path)
    with pytest.raises(ValueError, match="lam_max is for p22cKD / p22eKD only"):
        _run(T, tmp_path, {**opts, "mix": "p22bKD", "index": str(inp["p22b"])}, kd)
    _run(T, tmp_path, opts, kd, epochs=1)
    man = torch.load(str(tmp_path / "cand.pt"), map_location="cpu", weights_only=False)["dataset_manifest"]
    assert man["distill"]["lam_max"] == 0.3 and man["train"]["mix"] == "p22eKD"
    assert man["train"]["alloc"]["r6l"] == 2 and man["train"]["bprime"]["gates"]["fakes"]["r6l"] == 4

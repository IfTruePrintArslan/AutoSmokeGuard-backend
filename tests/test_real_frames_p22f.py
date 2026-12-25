"""p22f (P21_PLAN A13): the round-2 light and close fakes on the p22b index, the p22fKD / p22fLKD mixes, the index and
its gates, and the trainer's arm."""

from __future__ import annotations

import json
import math

import pytest
import torch

from mlcore.training import real_frames as RF
from mlcore.training import real_plumes as RP
from mlcore.training import train_unet as T
from tests.test_real_frames_bprime import _batch, _twin_grids
from tests.test_real_frames_p18 import _gates, _src
from tests.test_real_frames_p21a import _kept, _p21a_audit
from tests.test_real_frames_p22b import _ccr_case, _pid
from tests.test_train_unet_distill import _run, _teacher


def _pool(tmp_path, name, kind, specs, *, gate=True):
    """One pool folder (fakes/, kept.json, gate.json) holding every spec but those in a group ending ``!``."""
    _batch(tmp_path, kind, [(f, g.rstrip("!"), ds, bg, "light", ()) for f, g, ds, bg in specs])
    d = tmp_path / name
    (tmp_path / kind).rename(d)
    (d / "kept.json").write_text(json.dumps({"kept": [f for f, g, *_r in specs if not g.endswith("!")]}))
    if gate:
        (d / "gate.json").write_text(json.dumps({"pass": True, "kept_sha256": RP._sha256(d / "kept.json")}))
    return d


def _case(tmp_path, monkeypatch, *, close=True, light2=True):
    monkeypatch.setattr(RF, "P22F_MIN_KEPT", 3)
    _r, _i, p22b, inp = _ccr_case(tmp_path)
    tr, va = _src("train", "pexels:u"), _src("val", "pexels:w")
    cv, ct = f"pexels:{_pid('val', 0)}", f"pexels:{_pid('train', 0)}"
    specs = {
        "fakes_light": ("r6l", [("f200", f"bg:stock:{tr}", "stock", "s0"), ("f201", f"bg:stock:{va}", "stock", "s1"),
                                ("f202", f"bg:stock:{tr}!", "stock", "s2")]),
        "fakes_light2": ("r6l", [("f1000", f"bg:stock:{tr}", "stock", "s0"), ("f1001", f"bg:stock:{va}", "stock", "s1"),
                                 ("f1002", f"bg:stock:{tr}", "stock", "s2")]),
        "fakes_close2": ("r6x", [("f500", cv, "stock", "s3"), ("f501", ct, "stock", "s4"), ("f502", tr, "stock", "s5"),
                                 ("f503", va, "stock", "s6")]),
    }
    dirs = {n: _pool(tmp_path, n, k, s, gate=n != "fakes_light") for n, (k, s) in specs.items()}
    _twin_grids(tmp_path, [(f"stock:s{k}.jpg", tmp_path / "bg" / f"s{k}.jpg", False) for k in range(7)])
    out = tmp_path / "train_f" / "index.json"
    out.parent.mkdir()
    kw = {"light2_dir": dirs["fakes_light2"] if light2 else None,
          "close2_dir": dirs["fakes_close2"] if close else None, "e2_exclude": inp["e2"]}
    args = (p22b, dirs["fakes_light"], out, tmp_path / "bggrids", tmp_path / "grids")
    res = RF.build_p22f_index(*args, **kw)
    return res, json.loads(out.read_text()), out, {**inp, "p22b": p22b, "dirs": dirs, "args": args, "kw": kw,
                                                   "clips": (cv, ct)}


def test_p22f_mixes_are_a13s_shares():
    mix, low = RF.P22_MIXES["p22fKD"], RF.P22_MIXES["p22fLKD"]
    assert math.isclose(sum(mix.values()), 1.0, abs_tol=1e-9) and math.isclose(sum(low.values()), 1.0, abs_tol=1e-9)
    assert mix == {"pos": 0.132, "r6c": 0.044, "r6cc": 0.022, "r6l": 0.08, "r6lc": 0.03, "r6x": 0.05, "r6xc": 0.04,
                   "n8": 0.046, "n8r": 0.046, "bgx": 0.025, "mined": 0.025, "ytr": 0.13, "ytc": 0.05, "ccn": 0.02,
                   "ccr": 0.06, "anc": 0.20}
    assert low == {**{k: v for k, v in mix.items() if k not in ("r6x", "r6xc")},
                   "ytr": 0.16, "n8": 0.066, "n8r": 0.066, "ccr": 0.08}
    assert set(RF.P22F_MIXES) <= set(T.DESIGN_MIXES)


def test_the_index_adds_the_kept_fakes_of_every_pool_with_one_split_a_clip(tmp_path, monkeypatch):
    res, idx, _out, inp = _case(tmp_path, monkeypatch)
    parent = json.loads(inp["p22b"].read_text())
    n = len(parent["frames"])
    assert idx["frames"][:n] == parent["frames"] and idx["p22f"]["mix"] == "p22fKD"
    new = idx["frames"][n:]
    assert {f["id"] for f in new if f["kind"] == "r6l"} == {"f200", "f201", "f1000", "f1001", "f1002"}
    assert {f["id"] for f in new if f["kind"] == "r6x"} == {"f500", "f501", "f502", "f503"}
    assert res["p22f"]["n"] == {"r6l": 5, "r6lc": 5, "r6x": 4, "r6xc": 4}
    by_source = {}
    for f in new:
        by_source.setdefault(f["source"], set()).add(f["split"])
    assert all(len(v) == 1 for v in by_source.values())
    cv, ct = inp["clips"]
    assert by_source[cv] == {"val"} and by_source[ct] == {"train"}   # the clip's ccr split


def test_without_a_close_pool_the_fallback_mix(tmp_path, monkeypatch):
    res, idx, out, _inp = _case(tmp_path, monkeypatch, close=False, light2=False)
    assert res["p22f"]["mix"] == "p22fLKD" and res["p22f"]["n"] == {"r6l": 2, "r6lc": 2}
    ds = RF.RealFrameTiles(out, "train", RF.P22_MIXES["p22fLKD"], 1000, 1, kept=["p_train", "p_val"])
    assert ds.alloc["r6l"] == 80 and ds.alloc["ytr"] == 160 and "r6x" not in ds.alloc


def test_refusals(tmp_path, monkeypatch):
    _r, _idx, out, inp = _case(tmp_path, monkeypatch)
    d = inp["dirs"]
    gate = d["fakes_close2"] / "gate.json"
    good = gate.read_text()
    gate.write_text(good.replace("true", "false"))
    with pytest.raises(ValueError, match="not usable"):
        RF.build_p22f_index(*inp["args"], **inp["kw"])
    gate.write_text(good)
    old = tmp_path / "fakes_close"
    d["fakes_close2"].rename(old)
    with pytest.raises(ValueError, match="mirrored"):
        RF.build_p22f_index(*inp["args"], **{**inp["kw"], "close2_dir": old})
    old.rename(d["fakes_close2"])
    light = d["fakes_light"]
    (light / "gate.json").write_text(json.dumps({"pass": True, "kept_sha256": RP._sha256(light / "kept.json")}))
    monkeypatch.setattr(RF, "P22F_MIN_KEPT", 2)
    with pytest.raises(ValueError, match="collide"):
        RF.build_p22f_index(*inp["args"], **{**inp["kw"], "light2_dir": light})


def test_p22f_tiles_gates_and_trainer(tmp_path, monkeypatch):
    _r, idx, out, inp = _case(tmp_path, monkeypatch)
    ds = RF.RealFrameTiles(out, "train", RF.P22_MIXES["p22fKD"], 5000, 1337, kept=["p_train", "p_val"],
                           return_group=True)
    assert ds.alloc["r6x"] == 250 and ds.alloc["r6xc"] == 200 and sum(ds.alloc.values()) == 5000
    seen = set()
    for i, (k, *_x) in enumerate(ds._plan):
        if k in ("r6x", "r6xc") and k not in seen:
            _t, m = ds._read(i)
            assert ds.group_of(i) == (RF.GROUP_POS if k == "r6x" else RF.GROUP_CLEAN)
            assert k == "r6x" or not m.any()
            seen.add(k)
    assert seen == {"r6x", "r6xc"}
    _gates(inp["p18"])
    _p21a_audit(inp["parent"], tmp_path)
    ok = RF.p22f_gates(out)
    assert ok["mix"] == "p22fKD" and ok["fakes"]["r6x"] == 4 and ok["leak"] == {"checked": 9, "failed": 0}
    kept = _kept(tmp_path)
    monkeypatch.setattr(T, "get_device", lambda: torch.device("cpu"))
    teacher = _teacher(tmp_path)
    opts = {"index": str(out), "kept": str(kept), "mix": "p22fKD", "train": 5000, "val": 1000}
    kd = {"teacher": str(teacher), "teacher_sha": RP._sha256(teacher), "lam_anchor": 1.0, "lam_pos": 0.5,
          "tau_clean": 0.1, "hard_targets": False, "lam_max": 0.3}
    with pytest.raises(ValueError, match="built for p22fKD"):
        _run(T, tmp_path, {**opts, "mix": "p22fLKD"}, kd)
    _run(T, tmp_path, opts, kd, epochs=1)
    man = torch.load(str(tmp_path / "cand.pt"), map_location="cpu", weights_only=False)["dataset_manifest"]
    assert man["distill"]["lam_max"] == 0.3 and man["train"]["mix"] == "p22fKD" and man["train"]["p22f"]["n"]["r6x"] == 4
    (inp["dirs"]["fakes_close2"] / "kept.json").write_text(json.dumps({"kept": ["f500"]}))
    with pytest.raises(RF.P21GateError, match="pool close2"):
        RF.p22f_gates(out)

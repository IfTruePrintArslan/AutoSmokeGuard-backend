"""p21 (P21_PLAN §3-§4): the real YouTube train-side kinds ``ytr`` / ``ytc`` in the tile index (source and group =
the channel), the p21KD mix, the p21 gates and the trainer's p21KD arm -- and that every earlier kind, mix, draw and
manifest is unchanged."""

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
from tests.test_real_frames_bprime import _bprime_case, _gate_files, _plan_digest, _record_grids, _save_grid
from tests.test_real_frames_p18 import H, W
from tests.test_train_unet_distill import _run, _teacher

CORE_YT = (150, 120, 230, 170)             # a ytr frame's 255 pixels (x0, y0, x1, y1)
BAND_YT = (140, 110, 240, 180)             # their ignore band
HOT_ON = (140, 110, 240, 180, 0.95)        # a DB-Net region over the core
HOT_OFF = (10, 10, 60, 50, 0.95)           # a DB-Net region far from it
PEAK = (300, 200)                          # a ytc frame's teacher-max peak (x, y)


def _chan(split, n=0):
    """The n-th channel id whose source ``yt:<id>`` p7_split sends to *split*."""
    got = [f"UC{i:022d}" for i in range(4000) if RF.p7_split(f"yt:UC{i:022d}") == split]
    return got[n]


def _yt_frame(d, vid, k, j, shade):
    p = d / "frames" / vid / f"w{k}_f{j}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((H, W, 3), shade, np.uint8)
    cv2.rectangle(img, (150, 60), (230, 120), (40, 40, 40), -1)
    cv2.imwrite(str(p), img)
    return p


def _yt_mask(d, vid, k, j, kind, core=True):
    p = d / "masks" / vid / f"w{k}_f{j}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    m = np.zeros((H, W), np.uint8)
    if kind == "ytr":
        x0, y0, x1, y1 = BAND_YT
        m[y0:y1, x0:x1] = RF.MASK_IGNORE
        if core:
            x0, y0, x1, y1 = CORE_YT
            m[y0:y1, x0:x1] = RF.MASK_SMOKE
    cv2.imwrite(str(p), m)
    return p


#: (video, kind, split, channel n, DB-Net hot regions, a core?) -- both kinds in both splits; v_off: the region misses
#: the smoke (core-box fallback); v_none: no 255 pixel (left out); c_blank: a clean frame with no region (peak crops).
YT_SPECS = [("v_on", "ytr", "train", 0, [HOT_ON], True), ("v_off", "ytr", "train", 1, [HOT_OFF], True),
            ("v_none", "ytr", "train", 0, [HOT_ON], False), ("v_val", "ytr", "val", 0, [HOT_ON], True),
            ("c_hot", "ytc", "train", 2, [HOT_OFF, HOT_ON], True), ("c_blank", "ytc", "train", 3, [], True),
            ("c_val", "ytc", "val", 1, [HOT_OFF], True)]


def _p21_labels(tmp_path, *, qa_pass=True, mask_ignore=None, ytc_smoke=False):
    """Toy p21 labels (two frames per video, one window), their DB-Net grids (recorded) and a QA record."""
    d = tmp_path / "p21"
    frames, grid_frames = {}, {}
    for vid, kind, split, n, hot, core in YT_SPECS:
        ch = _chan(split, n)
        for j in (0, 1):
            fp = _yt_frame(d, vid, 0, j, 90 + 10 * j)
            mp = _yt_mask(d, vid, 0, j, kind, core)
            if ytc_smoke and kind == "ytc":
                m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                m[0:5, 0:5] = RF.MASK_SMOKE
                cv2.imwrite(str(mp), m)
            fid = f"{vid}:w0_f{j}"
            ref = f"yt:{vid}/w0_f{j}"
            _save_grid(d / "grids", ref, hot)
            grid_frames[ref] = fp
            frames[fid] = {"kind": kind, "status": "labelled", "video_id": vid, "channel_id": ch, "wid": f"{vid}:w0",
                           "k": 0, "j": j, "t": 0.667, "path": str(fp), "sha256": RP._sha256(fp), "mask": str(mp),
                           "mask_sha256": RP._sha256(mp), "teacher_max": 0.6, "teacher_peak_xy": list(PEAK)}
    frames["v_drop:w0_f0"] = {**frames["v_on:w0_f0"], "status": "dropped"}
    _record_grids(d / "grids", grid_frames)
    labels = d / "labels.json"
    labels.write_text(json.dumps({"schema": RF.P21_LABELS_SCHEMA, "mask_smoke": 255,
                                  "mask_ignore": RF.MASK_IGNORE if mask_ignore is None else mask_ignore,
                                  "mask_zero": 0, "rule": {"toy": True}, "thresholds": {"smoke_in": 0.3},
                                  "frames": frames}))
    qa = d / "qa_r1.json"
    qa.write_text(json.dumps({"schema": RF.P21_QA_SCHEMA, "pass": qa_pass, "n": 60, "wrong": 0 if qa_pass else 9,
                              "labels_sha256": RP._sha256(labels)}))
    return labels, qa, d / "grids"


def _p21_case(tmp_path, **kw):
    _res, _idx, args = _bprime_case(tmp_path)
    labels, qa, grids = _p21_labels(tmp_path, **kw)
    out = tmp_path / "p21" / "index" / "index.json"
    res = RF.build_p21_index(args[6], labels, qa, grids, out)
    return res, json.loads(out.read_text()), args[6], out, (labels, qa, grids)


# --------------------------------------------------------------------------- #
# kinds, mix, groups
# --------------------------------------------------------------------------- #

def test_p21_kinds_mix_and_groups():
    assert RF.KINDS == ("pos", "bgx", "mined", "n8", "n8r", "r6c", "r6cc", "r6l", "r6lc", "r6x", "r6xc", "anc")
    assert RF.P21_KINDS == ("ytr", "ytc") and RF.TILE_KINDS == RF.KINDS + RF.P21_KINDS
    assert set(RF.KIND_GROUP) == set(RF.KINDS) and "ytr" not in RF.KIND_GROUP
    assert RF.TILE_KIND_GROUP["ytr"] == RF.GROUP_POS and RF.TILE_KIND_GROUP["ytc"] == RF.GROUP_CLEAN
    assert {k: RF.TILE_KIND_GROUP[k] for k in RF.KINDS} == RF.KIND_GROUP
    mix = RF.P21_MIXES["p21KD"]
    assert mix["ytr"] == 0.20 and mix["ytc"] == 0.25 and math.isclose(sum(mix.values()), 1.0, abs_tol=1e-9)
    kd = RF.BPRIME_MIXES["bpKD"]
    assert set(mix) == set(kd) | {"ytr", "ytc"} and "v2" not in mix and set(mix) <= set(RF.TILE_KINDS)
    for k, v in kd.items():                                   # the other 0.55 in bpKD's proportions
        assert math.isclose(mix[k], 0.55 * v, abs_tol=1e-9)
    assert "p21KD" not in RF.P7_MIXES and set(RF.P21_MIXES) == {"p21KD"}


# --------------------------------------------------------------------------- #
# the index
# --------------------------------------------------------------------------- #

def test_the_p21_index_adds_ytr_and_ytc_by_channel(tmp_path):
    res, idx, bp, _out, (labels, qa, _g) = _p21_case(tmp_path)
    base = json.loads(bp.read_text())
    n = len(base["frames"])
    assert idx["frames"][:n] == base["frames"]                 # the b' frames as they are
    assert idx["bprime"] == base["bprime"] and idx["bprime_index"]["sha256"] == RP._sha256(bp)
    yt = {f["id"]: f for f in idx["frames"][n:]}
    assert {f["kind"] for f in yt.values()} == {"ytr", "ytc"}
    assert "v_none:w0_f0" not in yt and "v_drop:w0_f0" not in yt  # no core: left out; dropped: never labelled
    assert res["counts"]["ytr_no_core"] == 2 and res["counts"]["ytr"] == 6 and res["counts"]["ytc"] == 6
    for f in yt.values():
        assert f["source"] == f["group"] == f"yt:{f['source'][3:]}" and f["source"].startswith("yt:UC")
        assert f["split"] == RF.p7_split(f["source"]) and f["rear"] == [] and f["shape"] == [H, W]
    spec = {v: (s, n_) for v, _k, s, n_, _h, _c in YT_SPECS}
    for fid, f in yt.items():
        split, n_ = spec[f["video"]]
        assert f["split"] == split and f["source"] == f"yt:{_chan(split, n_)}"
    on = yt["v_on:w0_f0"]                                       # the region over the core is its box
    (x0, y0, x1, y1), = on["boxes"]["0.7"]
    assert x0 <= CORE_YT[0] and y0 <= CORE_YT[1] and x1 >= CORE_YT[2] and y1 >= CORE_YT[3]
    off = yt["v_off:w0_f1"]                                     # a region away from the smoke: none, core-box fallback
    assert off["boxes"] == {"0.7": [], "0.4": []}
    (cx0, cy0, cx1, cy1), = off["p21_fallback"]
    assert (cx0, cy0, cx1, cy1) == (142, 115, 238, 175)          # the core's bbox + 10 %
    hot = yt["c_hot:w0_f0"]                                     # a clean frame: every DB-Net region
    assert len(hot["boxes"]["0.7"]) == 2
    blank = yt["c_blank:w0_f0"]                                 # no region: crops around the teacher peak
    assert blank["boxes"] == {"0.7": [], "0.4": []} and len(blank["p21_fallback"]) == len(RF.P21_PEAK_SCALES)
    for (bx0, by0, bx1, by1), sc in zip(blank["p21_fallback"], RF.P21_PEAK_SCALES):
        side = min(round(sc * H), H, W)
        assert bx1 - bx0 == by1 - by0 == side and 0 <= bx0 and bx1 <= W and 0 <= by0 and by1 <= H
        assert bx0 <= PEAK[0] <= bx1 and by0 <= PEAK[1] <= by1
    p = idx["p21"]
    assert p["labels"]["sha256"] == RP._sha256(labels) and p["label_qa"]["sha256"] == RP._sha256(qa)
    assert p["schema"] == RF.P21_SCHEMA and p["group"] == "yt:<channel_id>"
    assert idx["by_kind_split"]["ytr:train"] == 4 and idx["by_kind_split"]["ytc:val"] == 2


def test_the_p21_index_refuses_bad_inputs(tmp_path):
    _res, _idx, args = _bprime_case(tmp_path)
    bp, out = args[6], tmp_path / "out.json"
    labels, qa, grids = _p21_labels(tmp_path / "a", qa_pass=False)
    with pytest.raises(RF.P21GateError, match="did not pass"):
        RF.build_p21_index(bp, labels, qa, grids, out)
    labels, qa, grids = _p21_labels(tmp_path / "b")
    doc = json.loads(labels.read_text())
    doc["rule"]["changed"] = True
    labels.write_text(json.dumps(doc))
    with pytest.raises(RF.P21GateError, match="made on other labels"):
        RF.build_p21_index(bp, labels, qa, grids, out)
    labels, qa, grids = _p21_labels(tmp_path / "c", mask_ignore=7)
    with pytest.raises(ValueError, match="other mask values"):
        RF.build_p21_index(bp, labels, qa, grids, out)
    labels, qa, grids = _p21_labels(tmp_path / "d", ytc_smoke=True)
    with pytest.raises(ValueError, match="ytc mask holds smoke"):
        RF.build_p21_index(bp, labels, qa, grids, out)
    labels, qa, grids = _p21_labels(tmp_path / "e")
    with pytest.raises(ValueError, match="not a b' index"):
        RF.build_p21_index(tmp_path / "p18" / "index.json", labels, qa, grids, out)
    RF.build_p21_index(bp, labels, qa, grids, out)
    with pytest.raises(ValueError, match="already holds p21 frames"):
        RF.build_p21_index(out, labels, qa, grids, tmp_path / "out2.json")
    fp = tmp_path / "e" / "p21" / "frames" / "v_on" / "w0_f0.png"
    cv2.imwrite(str(fp), np.zeros((H, W, 3), np.uint8))      # a frame changed after labelling
    with pytest.raises(ValueError, match="grid|sha256"):
        RF.build_p21_index(bp, labels, qa, grids, tmp_path / "out3.json")


# --------------------------------------------------------------------------- #
# tiles
# --------------------------------------------------------------------------- #

def test_p21kd_tiles_groups_labels_and_channel_first_draws(tmp_path):
    _res, _idx, _bp, out, _ = _p21_case(tmp_path)
    ds = RF.RealFrameTiles(out, "train", RF.P21_MIXES["p21KD"], 5000, 1337, return_group=True)
    assert ds.alloc["ytr"] == 1000 and ds.alloc["ytc"] == 1250 and ds.alloc["anc"] == 550
    assert sum(ds.alloc.values()) == 5000
    assert sum(n for k, n in ds.alloc.items() if k not in ("anc", "ytr", "ytc")) == 2200
    kinds = [k for k, *_r in ds._plan]
    for i, k in enumerate(kinds):
        if k in RF.P21_KINDS:
            assert ds.group_of(i) == RF.P21_KIND_GROUP[k]
    g = ds.group_counts()
    assert g["ANC"] == 550 and g["POS"] == sum(ds.alloc[k] for k in ("pos", "r6c", "r6l", "r6x", "ytr"))
    assert g["CLEAN"] == 5000 - g["ANC"] - g["POS"]
    ch = ds.yt_channel_counts()
    assert set(ch["ytr"]) == {f"yt:{_chan('train', 0)}", f"yt:{_chan('train', 1)}"}
    assert all(abs(n - 500) < 80 for n in ch["ytr"].values())  # channel first: ~even, whatever the frame counts
    seen = {"ytr": 0, "ytc": 0}
    for i, k in enumerate(kinds):
        if k in seen and seen[k] < 25:
            tile, mask = ds._read(i)
            assert tile.shape == (RF.P7_TILE, RF.P7_TILE, 3) and mask.shape == (RF.P7_TILE, RF.P7_TILE)
            if k == "ytc":
                assert not mask.any()
            else:
                assert set(np.unique(mask)) <= {0, RF.MASK_IGNORE, RF.MASK_SMOKE}
            seen[k] += 1
    smoky = [i for i, p in enumerate(ds._plan) if p[0] == "ytr" and p[4] in ("0.7", "p21_fallback")]
    assert any((ds._read(i)[1] == RF.MASK_SMOKE).any() for i in smoky[:20])
    x, y, grp = ds[kinds.index("ytr")]
    assert grp == RF.GROUP_POS and tuple(x.shape) == (3, RF.P7_TILE, RF.P7_TILE)
    m = ds.manifest()
    assert m["frames"]["ytr"] == 4 and m["frames"]["ytc"] == 4 and m["p21"]["schema"] == RF.P21_SCHEMA
    assert "ytr" in m["groups"]["kinds"]["POS"] and "ytc" in m["groups"]["kinds"]["CLEAN"]
    assert m["yt_channel_tiles"] == ch and "geometry" in m and m["groups"]["tiles"]["ANC"] == 550
    val = RF.RealFrameTiles(out, "val", {k: v for k, v in RF.P21_MIXES["p21KD"].items() if k != "anc"}, 100, 2,
                            resample=False, return_group=True)
    assert {k for k, *_r in val._plan} >= {"ytr", "ytc"}


def test_earlier_mixes_draw_the_same_on_the_p21_index(tmp_path):
    """bpKD / bpD / p18A on the p21 index draw exactly what they draw on the b' index; their manifests differ only in
    the index, its p21 record and the frame counts of the yt kinds."""
    _res, _idx, bp, out, _ = _p21_case(tmp_path)
    for mix, split, n, seed in (("bpKD", "train", 500, 3), ("bpD", "all", 300, 4), ("p18A", "val", 120, 5)):
        a = RF.RealFrameTiles(bp, split, RF.P7_MIXES[mix], n, seed, return_group=mix != "p18A")
        b = RF.RealFrameTiles(out, split, RF.P7_MIXES[mix], n, seed, return_group=mix != "p18A")
        for e in (0, 1):
            a.set_epoch(e)
            b.set_epoch(e)
            assert _plan_digest(a) == _plan_digest(b), (mix, e)
        ma, mb = a.manifest(), b.manifest()
        extra = set(mb) - set(ma)
        assert extra == {"p21", "bprime_index", "yt_sampling", "yt_channel_frames", "yt_channel_tiles"}
        for k in set(ma) - {"index", "index_sha256", "frames", "sources", "groups"}:
            assert ma[k] == mb[k], (mix, k)
        for k in ("frames", "sources"):
            assert ma[k] == {x: v for x, v in mb[k].items() if x not in RF.P21_KINDS}, (mix, k)
            assert set(mb[k]) - set(ma[k]) == set(RF.P21_KINDS)
        if "groups" in ma:
            assert ma["groups"]["tiles"] == mb["groups"]["tiles"]
        assert "ytr" not in a.frames or not a.frames["ytr"]


# --------------------------------------------------------------------------- #
# gates, CLI, the trainer
# --------------------------------------------------------------------------- #

def test_p21_gates(tmp_path):
    _res, _idx, bp, out, (labels, _qa, _g) = _p21_case(tmp_path)
    with pytest.raises(RF.P21GateError, match="the b' index's gates"):
        RF.p21_gates(out)
    _gate_files(bp)
    res = RF.p21_gates(out)
    assert res["index_sha256"] == RP._sha256(out) and res["bprime"]["index_sha256"] == RP._sha256(bp)
    assert res["label_qa"]["sha256"]
    with pytest.raises(RF.P21GateError, match="not a p21 index"):
        RF.p21_gates(bp)
    labels.write_text(labels.read_text() + " ")
    with pytest.raises(RF.P21GateError, match="labels .* changed"):
        RF.p21_gates(out)
    assert issubclass(RF.P21GateError, RF.BPrimeGateError)


def test_p21_index_cli(tmp_path):
    _res, _idx, args = _bprime_case(tmp_path)
    labels, qa, grids = _p21_labels(tmp_path)
    out = tmp_path / "cli" / "index.json"
    assert RF.main(["p21", "index", "--bprime", str(args[6]), "--labels", str(labels), "--qa", str(qa),
                    "--grids", str(grids), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["p21"]["counts"]["ytr"] == 6
    bad = tmp_path / "bad_qa.json"
    bad.write_text(json.dumps({"schema": RF.P21_QA_SCHEMA, "pass": False}))
    assert RF.main(["p21", "index", "--bprime", str(args[6]), "--labels", str(labels), "--qa", str(bad),
                    "--grids", str(grids), "--out", str(tmp_path / "x.json")]) == 3


def test_train_unet_p21kd_arm(tmp_path, monkeypatch):
    """p21KD: bpKD's objective and flags on a p21 index; its gates are never waived; test mode refuses a p21
    candidate path; the checkpoint records the mix, the gates and the ytr / ytc allocation."""
    _res, _idx, bp, index, _ = _p21_case(tmp_path)
    kept = tmp_path / "kept.json"
    kept.write_text(json.dumps({"kept": ["p_train", "p_val"], "toy": False}))
    monkeypatch.setattr(T, "get_device", lambda: torch.device("cpu"))
    teacher = _teacher(tmp_path)
    sha = RP._sha256(teacher)
    opts = {"index": str(index), "kept": str(kept), "mix": "p21KD", "train": 5000, "val": 1000}
    kd = {"teacher": str(teacher), "teacher_sha": sha, "lam_anchor": 1.0, "lam_pos": 0.5, "tau_clean": 0.1,
          "hard_targets": False}
    with pytest.raises(RF.P21GateError, match="g7_bprime.json missing"):
        _run(T, tmp_path, opts, kd)
    _gate_files(bp)
    with pytest.raises(ValueError, match="need distill"):
        _run(T, tmp_path, opts, None)
    with pytest.raises(ValueError, match="p21KD trains with"):
        _run(T, tmp_path, opts, {**kd, "hard_targets": True})
    with pytest.raises(ValueError, match="refuses to write a b' candidate"):
        _run(T, tmp_path, opts, kd, out_path=tmp_path / "p21" / "models" / "x.pt")
    with pytest.raises(ValueError, match="refuses to write a b' candidate"):
        _run(T, tmp_path, opts, kd, out_path=tmp_path / "smoke_unet.candidate_p21KD_a100.pt")
    with pytest.raises(ValueError, match="shipped"):
        _run(T, tmp_path, opts, kd, bprime_test_mode=False)
    summary = _run(T, tmp_path, opts, kd, epochs=1)
    blob = torch.load(str(tmp_path / "cand.pt"), map_location="cpu", weights_only=False)
    man = blob["dataset_manifest"]
    assert man["train"]["mix"] == "p21KD" and man["train"]["mix_shares"] == RF.P21_MIXES["p21KD"]
    assert man["train"]["bprime"]["design"] == "p21/P21_PLAN.md"
    assert man["train"]["bprime"]["gates"]["index_sha256"] == RP._sha256(index)
    assert man["train"]["alloc"]["ytr"] == 8 and man["train"]["alloc"]["ytc"] == 10
    assert sum(man["train"]["alloc"].values()) == 40 and man["distill"]["mix"] == "p21KD"
    assert "ytr" in man["val"]["alloc"] and "anc" not in man["val"]["alloc"]
    assert len(summary["history"]) == 1 and summary["history"][0]["groups"]["ANC"] == man["train"]["alloc"]["anc"]
    cli = T._build_arg_parser().parse_args(
        ["--dataset", "real_frames", "--real-index", "i", "--real-kept", "k", "--real-mix", "p21KD",
         "--distill-teacher", "t.pt", "--distill-sha", sha, "--select", "val_objective", "--bprime-test-mode"])
    assert cli.real_mix == "p21KD"
    with pytest.raises(SystemExit):
        T.main(["--dataset", "real_frames", "--real-index", "i", "--real-kept", "k", "--real-mix", "p21KD"])

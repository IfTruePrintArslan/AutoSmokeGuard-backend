"""p23 (P23_PLAN A6): the p23KD mix and its single constant, the phr / hcn kinds, the index (new YouTube frames and
photos on the p22f index: leak and near-duplicate checks, splits, drops), its gates (minimums, QA per label set, G7 /
G7b files, darkness audit) and the trainer's arm -- and that every earlier mix draws as before."""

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
from tests.test_real_frames_p18 import H, W, _gates, _src
from tests.test_real_frames_p21 import CORE_YT, HOT_ON, PEAK, _chan, _e2x, _known, _qa_log, _yt_frame
from tests.test_real_frames_p21a import _kept, _p21a_audit
from tests.test_real_frames_p22f import _case as _p22f_case
from tests.test_train_unet_distill import _run, _teacher

MIX = RF.P23_ARM["mix"]
KEPT = ["p_train", "p_val"]
#: (video, label kind, split, channel n, search intent)
YT = [("n_smoke_t", "ytr", "train", 10, "smoky"), ("n_smoke_v", "ytr", "val", 10, "smoky"),
      ("n_smoke_c", "ytr", "train", 11, "clean"), ("n_clean_s", "ytc", "train", 12, "smoky"),
      ("n_clean_t", "ytc", "train", 13, "clean"), ("n_clean_v", "ytc", "val", 13, "clean")]


def _mask(path, smoky):
    m = np.full((H, W), RF.MASK_IGNORE if smoky else 0, np.uint8)
    if smoky:
        x0, y0, x1, y1 = CORE_YT
        m[y0:y1, x0:x1] = RF.MASK_SMOKE
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), m)
    return path


def _rec(kind, fp, mp, **kw):
    return {"kind": kind, "status": "labelled", "path": str(fp), "sha256": RP._sha256(fp), "mask": str(mp),
            "mask_sha256": RP._sha256(mp), "teacher_peak_xy": list(PEAK), **kw}


def _labels(d, schema, frames, n=60):
    d.mkdir(parents=True, exist_ok=True)
    p = d / "labels.json"
    p.write_text(json.dumps({"schema": schema, "mask_smoke": RF.MASK_SMOKE, "mask_ignore": RF.MASK_IGNORE,
                             "mask_zero": 0, "frames": frames}))
    qa = _qa_log(d, RP._sha256(p), [(1, True)])
    if n != 60:
        _qa_n(qa, n)
    return p, qa


def _qa_n(log, n):
    doc = json.loads(log.read_text())
    f = log.parent / doc["events"][0]["file"]
    f.write_text(json.dumps({**json.loads(f.read_text()), "n": n}))
    doc["events"][0]["sha256"] = RP._sha256(f)
    log.write_text(json.dumps(doc))


def _inputs(tmp_path, *, photos=(), yt=()):
    """The p23 labels: two frames a video, one a photo.  Photos: (name, kind, source, video, channel)."""
    d = tmp_path / "p23"
    grids, refs, yf, pf = d / "grids", {}, {}, {}
    for vid, kind, split, n, _want in [*YT, *yt]:
        for j in (0, 1):
            fp = _yt_frame(d, vid, 0, j, 90 + 10 * j)
            ref = f"yt:{vid}/w0_f{j}"
            refs[ref] = fp
            _save_grid(grids, ref, [HOT_ON] if j else [])
            yf[f"{vid}:w0_f{j}"] = _rec(kind, fp, _mask(d / "masks" / vid / f"f{j}.png", kind == "ytr"), video_id=vid,
                                       channel_id=_chan(split, n), wid=f"{vid}:w0", k=0, j=j)
    base = [("ph_t", "phr", _src("train", "https://x/a"), None, None),
            ("ph_v", "phr", _src("val", "https://x/a"), None, None),
            ("ph_c", "hcn", _src("train", "https://x/b"), None, None)]
    for k, (name, kind, source, vid, ch) in enumerate([*base, *photos]):
        fp = _yt_frame(d, name, 7, k, 100)
        refs[f"photo:{name}"] = fp
        _save_grid(grids, f"photo:{name}", [])
        pf[f"photo:{name}"] = _rec(kind, fp, _mask(d / "masks" / f"{name}.png", kind == "phr"), source=source,
                                   video_id=vid, channel_id=ch)
    pf["photo:gone"] = {**pf["photo:ph_t"], "status": "dropped", "why": "grader_drop"}
    _record_grids(grids, refs)
    cand = d / "train_candidates.json"
    cand.write_text(json.dumps([{"id": v[0], "want": v[4]} for v in [*YT, *yt]]))
    cmap = d / "channel_map.json"
    cmap.write_text(json.dumps({}))
    yl, yq = _labels(d / "yt", RF.P21_LABELS_SCHEMA, yf)
    pl, pq = _labels(d / "ph", RF.P23_PHOTO_SCHEMA, pf)
    return {"yt": (yl, yq), "photos": (pl, pq), "cand": cand, "cmap": cmap, "grids": grids}


def _build(tmp_path, base, p, **kw):
    out = kw.pop("out", tmp_path / "train_p23" / "index.json")
    res = RF.build_p23_index(base["out"], *p["yt"], p["cand"], *p["photos"], p["grids"], out,
                             e2_exclude=kw.pop("e2", base["e2"]), known_ids=kw.pop("known", base["known"]),
                             channel_map=p["cmap"], **kw)
    return res, json.loads(out.read_text()), out


@pytest.fixture
def base(tmp_path, monkeypatch):
    monkeypatch.setitem(RF.P23_ARM, "min_new_train", {"ytr": 2, "hcn": 2})
    _r, _i, out, inp = _p22f_case(tmp_path, monkeypatch, close=False, light2=False)
    return {**inp, "out": out}


def _leak_files(out, **over):
    idx = json.loads(out.read_text())
    n = len(idx["frames"]) - idx["p23"]["parent"]["frames"]
    for g in ("g7", "g7b"):
        doc = {"schema": RF.P23_LEAK_SCHEMA, "gate": g, "index_sha256": RP._sha256(out), "checked": n, "matches": 0,
               "pass": True, "drop_ids": [], **over.get(g, {})}
        (out.parent / RF.P23_GATE_FILES[g]).write_text(json.dumps(doc))


def _audit(out):
    doc = {"index_sha256": RP._sha256(out), "enforced": False, "pass": True,
           "results": {"p18A": {"darkness_auc": 0.5}, MIX: {"darkness_auc": 0.7, "shares": RF.P22_MIXES[MIX]}}}
    (out.parent / RF.P23_GATE_FILES["audit"]).write_text(json.dumps(doc))


def _all_gates(tmp_path, base, out):
    _gates(base["p18"])
    _p21a_audit(base["parent"], tmp_path)
    _leak_files(out)
    _audit(out)


def test_the_mix_is_a6s_and_lives_in_one_constant():
    mix, old = RF.P22_MIXES["p23KD"], RF.P22_MIXES["p22fLKD"]
    assert mix is RF.P23_ARM["shares"] and MIX == "p23KD" and MIX in T.DESIGN_MIXES
    assert RF.P23_ARM["min_new_train"] == {"ytr": 30, "hcn": 50}
    assert mix == {"pos": 0.1, "r6c": 0.044, "r6l": 0.06, "ytr": 0.18, "phr": 0.032, "r6cc": 0.022, "r6lc": 0.022,
                   "n8": 0.05, "n8r": 0.066, "bgx": 0.025, "mined": 0.025, "ytc": 0.05, "ccn": 0.02, "ccr": 0.044,
                   "hcn": 0.06, "anc": 0.2}
    for g in (RF.GROUP_POS, RF.GROUP_CLEAN, RF.GROUP_ANC):          # only the shares inside a family move
        a, b = (sum(v for k, v in m.items() if RF.GROUP_FAMILY[RF.TILE_KIND_GROUP[k]] == g) for m in (mix, old))
        assert math.isclose(a, b, abs_tol=1e-9)
    assert RF.ALL_TILE_KINDS[-2:] == ("phr", "hcn") and not set(RF.P23_KINDS) & set(RF.TILE_KINDS)
    assert (RF.TILE_KIND_GROUP["phr"], RF.TILE_KIND_GROUP["hcn"]) == (RF.GROUP_POS_STRICT, RF.GROUP_CLEAN)


def test_the_index_sorts_the_new_frames_into_kinds_and_splits(tmp_path, base):
    held = json.loads(base["out"].read_text())["frames"]
    old = next(f for f in held if f["kind"] == "ytr" and f["split"] == "val")
    ch = _chan("val", 13)
    photos = [("a_vid", "phr", _src("train", "yt:v"), old["video"], None),    # its video is a val video of the parent
              ("b_chan", "hcn", _src("train", "yt:w"), "w1", ch),             # its channel is a new val channel
              ("c_chan", "hcn", _src("val", "yt:z"), "z1", "UCq"),            # first of its channel: its own split
              ("d_chan", "hcn", _src("train", "yt:z"), "z2", "UCq")]          # follows c_chan
    p = _inputs(tmp_path, photos=photos)
    res, idx, _out = _build(tmp_path, base, p)
    n = len(held)
    assert idx["frames"][:n] == held
    new = {f["id"]: f for f in idx["frames"][n:]}
    assert {i: new[f"{i}:w0_f0"]["kind"] for i in ("n_smoke_t", "n_smoke_c", "n_clean_s", "n_clean_t")} == {
        "n_smoke_t": "ytr", "n_smoke_c": "ytr", "n_clean_s": "ytc", "n_clean_t": "hcn"}
    assert "photo:gone" not in new and new["photo:ph_t"]["kind"] == "phr"
    assert {k: new[f"photo:{k}"]["split"] for k in ("ph_t", "ph_v", "a_vid", "b_chan", "c_chan", "d_chan")} == {
        "ph_t": "train", "ph_v": "val", "a_vid": "val", "b_chan": "val", "c_chan": "val", "d_chan": "val"}
    x0, y0, x1, y1 = new["photo:ph_t"]["p21_fallback"][0]
    assert x0 < CORE_YT[0] and y0 < CORE_YT[1] and x1 > CORE_YT[2] and y1 > CORE_YT[3]
    assert len(new["photo:ph_c"]["p21_fallback"]) == len(RF.P21_PEAK_SCALES)
    assert res["p23"]["n"] == {"ytr": 6, "ytc": 2, "hcn": 8, "phr": 3} and res["p23"]["leak"]["dropped"] == {}
    assert res["p23"]["minimums"]["new_train_sources"] == {"ytr": 2, "hcn": 2} and res["p23"]["minimums"]["pass"]


def test_leaks_and_near_duplicates_drop_the_whole_source(tmp_path, base):
    v = "yt:"
    photos = [("k_photo", "hcn", f"{v}knownvid001", "knownvid001", None),
              ("e_id", "hcn", f"{v}e2video0001", "e2video0001", None),
              ("e_chan", "hcn", f"{v}othervid001", "othervid001", "UCe2")]
    yt = [("x_known", "ytr", "train", 20, "smoky"), ("x_hash", "ytr", "train", 21, "smoky"),
          ("x_dup", "ytc", "train", 22, "clean"), ("x_old", "ytc", "train", 23, "clean")]
    p = _inputs(tmp_path, photos=photos, yt=yt)
    d = tmp_path / "p23" / "frames"
    held = json.loads(base["out"].read_text())["frames"]
    old = next(f for f in held if f["kind"] == "ytc" and f["split"] == "train")
    doc = json.loads(p["yt"][0].read_text())
    for vid, src in (("x_dup", d / "n_smoke_t" / "w0_f0.png"), ("x_old", old["path"])):   # copies of other frames
        r = doc["frames"][f"{vid}:w0_f0"]
        cv2.imwrite(r["path"], cv2.imread(str(src)))
        r["sha256"] = RP._sha256(r["path"])
        rec = p["grids"] / RF.R6C_GRID_RECORD
        rec.write_text(json.dumps({**json.loads(rec.read_text()), f"yt:{vid}/w0_f0": r["sha256"]}))
    p["yt"] = _labels(tmp_path / "p23" / "yt", RF.P21_LABELS_SCHEMA, doc["frames"])
    e2 = _e2x(tmp_path / "e2b", ids=["e2video0001", "yt:UCe2"], images=[("E#1", d / "x_hash" / "w0_f1.png")])
    known = _known(tmp_path / "k2", ids=["x_known", "knownvid001"])
    drop = tmp_path / "g7.json"
    drop.write_text(json.dumps({"drop_ids": ["n_clean_s:w0_f0"], "matched": {}}))
    res, idx, _out = _build(tmp_path, base, p, e2=e2, known=known, drop_ids=[drop])
    assert res["p23"]["leak"]["dropped"] == {
        "yt:x_known": "known_id", "yt:x_hash": "e2_phash", "yt:e2video0001": "e2_id", "yt:othervid001": "e2_channel",
        "yt:x_dup": "near_duplicate_new", "yt:x_old": "near_duplicate_index", "yt:n_clean_s": "drop_ids"}
    ids = {f["id"] for f in idx["frames"][len(held):]}
    assert "photo:k_photo" in ids                                   # the known ids are for YouTube frames only
    assert not any(i.startswith(("x_", "n_clean_s")) for i in ids)
    drop.write_text(json.dumps({"drop_ids": ["nope"]}))
    with pytest.raises(ValueError, match="do not hold"):
        _build(tmp_path, base, p, drop_ids=[drop])


def test_tiles_and_earlier_mixes(tmp_path, base):
    p = _inputs(tmp_path)
    _res, _idx, out = _build(tmp_path, base, p)
    ds = RF.RealFrameTiles(out, "train", RF.P22_MIXES[MIX], 5000, 1337, kept=KEPT, return_group=True)
    assert ds.alloc["phr"] == 160 and ds.alloc["hcn"] == 300 and sum(ds.alloc.values()) == 5000
    seen = set()
    for i, (k, *_x) in enumerate(ds._plan):
        if k in RF.P23_KINDS and k not in seen:
            _t, m = ds._read(i)
            assert ds.group_of(i) == RF.TILE_KIND_GROUP[k]
            assert (set(np.unique(m)) <= {RF.MASK_SMOKE, RF.MASK_IGNORE}) if k == "phr" else not m.any()
            seen.add(k)
    man = ds.manifest()
    assert seen == set(RF.P23_KINDS) and man["up_only_kd_strict"] == ["ytr", "phr"] and man["p23"]["mix"] == MIX
    old = {k: v for k, v in RF.P22_MIXES["p22fLKD"].items() if k not in ("ytr", "ytc")}
    a, b = (RF.RealFrameTiles(i, "train", old, 2000, 5, kept=KEPT) for i in (base["out"], out))
    assert _plan_digest(a) == _plan_digest(b)
    q = RF.RealFrameTiles(base["out"], "train", RF.P22_MIXES["p22fLKD"], 2000, 5, kept=KEPT)
    kinds = [k for k, *_r in sorted(q._plan, key=lambda t: RF.ALL_TILE_KINDS.index(t[0]))]
    assert not set(kinds) & set(RF.P23_KINDS) and "p23" not in q.manifest()
    assert q.manifest()["up_only_kd_strict"] == ["ytr"]


def test_p22f_plan_is_the_same_without_the_p23_kinds(base, monkeypatch):
    now = _plan_digest(RF.RealFrameTiles(base["out"], "train", RF.P22_MIXES["p22fLKD"], 5000, 1337, kept=KEPT))
    monkeypatch.setattr(RF, "ALL_TILE_KINDS", RF.TILE_KINDS + RF.P22_KINDS)
    monkeypatch.setattr(RF, "YT_LIKE", RF.P21_KINDS + RF.P22_KINDS)
    assert now == _plan_digest(RF.RealFrameTiles(base["out"], "train", RF.P22_MIXES["p22fLKD"], 5000, 1337, kept=KEPT))


def test_gates(tmp_path, base, monkeypatch):
    p = _inputs(tmp_path)
    _res, idx, out = _build(tmp_path, base, p)
    with pytest.raises(RF.P21GateError, match="g7b_p23.json missing"):
        RF.p23_gates(out)
    _all_gates(tmp_path, base, out)
    ok = RF.p23_gates(out)
    assert ok["minimums"]["pass"] and ok["leak"]["failed"] == 0 and ok["p22f"]["mix"] == "p22fLKD"

    def refused(match):
        with pytest.raises(RF.P21GateError, match=match):
            RF.p23_gates(out)
    _leak_files(out, g7b={"matches": 1, "pass": False})
    refused("drop-ids")
    _leak_files(out, g7b={"checked": 1})
    refused("checked 1 frames")
    _leak_files(out, g7={"index_sha256": "0"})
    refused("another gate or index")
    _leak_files(out)
    with monkeypatch.context() as m:                                # the bars: read from P23_ARM, met by the frames
        m.setitem(RF.P23_ARM, "min_new_train", {"ytr": 30, "hcn": 50})
        refused("too few new train sources")
    with monkeypatch.context() as m:
        m.setitem(RF.P23_ARM, "shares", {**RF.P23_ARM["shares"], "hcn": 0.05})
        refused("another p23 mix")
    _qa_n(p["photos"][1], 2)
    refused("sampled fewer than 3 frames")
    _qa_n(p["photos"][1], 60)
    f = next(x for x in idx["frames"] if x["kind"] == "hcn")
    good = cv2.imread(f["mask"], cv2.IMREAD_GRAYSCALE)
    cv2.imwrite(f["mask"], np.full_like(good, 255))
    refused("missing or changed")
    cv2.imwrite(f["mask"], good)
    base["e2"].write_text(base["e2"].read_text() + " ")
    refused("E2_EXCLUDE.json is missing or changed")


def test_the_darkness_audit_and_the_cli(tmp_path, base, monkeypatch):
    p = _inputs(tmp_path)
    out = tmp_path / "train_p23" / "index.json"
    args = ["p23", "index", "--p22f-index", base["out"], "--labels", p["yt"][0], "--qa", p["yt"][1], "--candidates",
            p["cand"], "--photo-labels", p["photos"][0], "--photo-qa", p["photos"][1], "--grids", p["grids"],
            "--e2-exclude", base["e2"], "--known-ids", base["known"], "--channel-map", p["cmap"], "--out", out]
    assert RF.main([str(a) for a in args]) == 0
    monkeypatch.setattr(RF, "DARKNESS_AUDIT_N", 60)
    assert RF.main(["p23", "audit", "--index", str(out), "--kept", str(_kept(tmp_path))]) == 0
    doc = json.loads((out.parent / RF.P23_GATE_FILES["audit"]).read_text())
    assert doc["results"][MIX]["shares"] == RF.P22_MIXES[MIX] and doc["index_sha256"] == RP._sha256(out)
    assert RF.main(["p23", "gates", "--index", str(out)]) == 3         # no G7 / G7b files yet


def test_the_trainers_p23_arm(tmp_path, base, monkeypatch):
    p = _inputs(tmp_path)
    _res, _idx, out = _build(tmp_path, base, p)
    _all_gates(tmp_path, base, out)
    monkeypatch.setattr(T, "get_device", lambda: torch.device("cpu"))
    teacher = _teacher(tmp_path)
    opts = {"index": str(out), "kept": str(_kept(tmp_path)), "mix": MIX, "train": 5000, "val": 1000}
    kd = {"teacher": str(teacher), "teacher_sha": RP._sha256(teacher), "lam_anchor": 1.0, "lam_pos": 0.5,
          "tau_clean": 0.1, "hard_targets": False}
    _run(T, tmp_path, opts, kd, epochs=1)
    man = torch.load(str(tmp_path / "cand.pt"), map_location="cpu", weights_only=False)["dataset_manifest"]
    assert man["distill"]["lam_max"] == T.P22F_LAM_MAX == 0.3 and man["train"]["mix"] == MIX
    assert man["train"]["p23"]["n"]["phr"] == 2 and man["train"]["alloc"]["hcn"] >= 1
    with pytest.raises(RF.P21GateError, match="not a p22f index"):
        _run(T, tmp_path, {**opts, "mix": "p22fLKD", "index": str(base["p22b"])}, kd)

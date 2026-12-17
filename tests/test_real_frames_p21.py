"""p21 (P21_PLAN §3-§4, amendment A1): the real YouTube train-side kinds ``ytr`` / ``ytc`` in the tile index (source
and group = the channel), the leak check against E2_EXCLUDE, the label-QA rounds, the p21KD mix and darkness audit,
the p21 gates and the trainer's p21KD arm (strict up-only KD, the design schedule) -- and that every earlier kind,
mix, draw and manifest is unchanged."""

from __future__ import annotations

import json
import math
from pathlib import Path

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
    """A yt frame: a seeded texture per (video, frame) -- distinct pHashes -- and a dark 'vehicle'."""
    p = d / "frames" / vid / f"w{k}_f{j}.png"
    p.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng([sum(map(ord, vid)), k, j])
    img = cv2.resize(rng.integers(0, 256, (12, 18, 3)).astype(np.uint8), (W, H), interpolation=cv2.INTER_CUBIC)
    img = cv2.addWeighted(img, 0.8, np.full_like(img, shade), 0.2, 0)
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


def _qa_log(d, labels_sha, rounds):
    """The QA rounds log (sheets.py merge qa) with its round files: *rounds* = [(round, pass[, labels sha])]."""
    q = d / "qa"
    q.mkdir(parents=True, exist_ok=True)
    events = []
    for r in rounds:
        rnd, ok, sha = (*r, labels_sha) if len(r) == 2 else r
        f = q / f"qa_r{rnd}.json"
        f.write_text(json.dumps({"schema": RF.P21_QA_SCHEMA, "round": rnd, "labels_sha256": sha, "pass": ok,
                                 "n": 60, "wrong": 0 if ok else 9}))
        events.append({"round": rnd, "labels_sha256": sha, "pass": ok, "file": f.name, "sha256": RP._sha256(f)})
    log = q / "qa_rounds.json"
    log.write_text(json.dumps({"schema": RF.P21_QA_ROUNDS_SCHEMA, "events": events}))
    return log


def _p21_labels(tmp_path, *, rounds=((1, True),), mask_ignore=None, ytc_smoke=False, extra=()):
    """Toy p21 labels (two frames per video, one window), their DB-Net grids (recorded) and a QA rounds log.
    *extra*: more (video, kind, split, channel n, hot, core) specs."""
    d = tmp_path / "p21"
    frames, grid_frames = {}, {}
    for vid, kind, split, n, hot, core in [*YT_SPECS, *extra]:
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
    return labels, _qa_log(d, RP._sha256(labels), rounds), d / "grids"


def _e2x(tmp_path, ids=(), images=()):
    """A toy E2_EXCLUDE.json: *ids* (any strings) and the frame pHashes of *images* ([(ref, path)])."""
    rows = []
    for ref, path in images:
        hv = RF.hash_variants(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), True)
        rows.append({"ref": ref, "ph": [f"{a:016x}" for a, _b in hv], "dh": [f"{b:016x}" for _a, b in hv]})
    p = tmp_path / "E2" / RF.E2_EXCLUDE_NAME
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"youtube": list(ids), RF.E2X_PHASH_KEY: {"scheme": RF.E2X_PHASH_SCHEME, "frames": rows}}))
    return p


def _known(tmp_path, ids=()):
    p = tmp_path / "dedup" / "known_ids.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"ids": {"youtube": {i: ["datasets/x"] for i in ids}}}))
    return p


def _build(bp, labels, qa, grids, out, tmp_path, **kw):
    return RF.build_p21_index(bp, labels, qa, grids, out, e2_exclude=kw.pop("e2", None) or _e2x(tmp_path),
                              known_ids=kw.pop("known", None) or _known(tmp_path), **kw)


def _p21_case(tmp_path, **kw):
    _res, _idx, args = _bprime_case(tmp_path)
    labels, qa, grids = _p21_labels(tmp_path, **kw)
    out = tmp_path / "p21" / "index" / "index.json"
    res = _build(args[6], labels, qa, grids, out, tmp_path)
    return res, json.loads(out.read_text()), args[6], out, (labels, qa, grids)


def _p21_audit(index, *, p18=0.55, p21=0.5, ok=True, shares=None):
    """The p21 darkness-audit gate file beside *index*, made for it (written directly)."""
    lo, hi = RF.DARKNESS_BAR
    doc = {"schema": "asg.p21_darkness_audit/1", "index_sha256": RP._sha256(index),
           "results": {"p18A": {"darkness_auc": p18, "shares": RF.P7_MIXES["p18A"]},
                       "p21KD": {"darkness_auc": p21, "shares": shares or RF.P21_MIXES["p21KD"]}},
           "enforced": not lo <= p18 <= hi, "pass": ok}
    (index.parent / RF.P21_GATE_FILES["audit"]).write_text(json.dumps(doc))


# --------------------------------------------------------------------------- #
# kinds, mix, groups
# --------------------------------------------------------------------------- #

def test_p21_kinds_mix_and_groups():
    assert RF.KINDS == ("pos", "bgx", "mined", "n8", "n8r", "r6c", "r6cc", "r6l", "r6lc", "r6x", "r6xc", "anc")
    assert RF.P21_KINDS == ("ytr", "ytc") and RF.TILE_KINDS == RF.KINDS + RF.P21_KINDS
    assert set(RF.KIND_GROUP) == set(RF.KINDS) and "ytr" not in RF.KIND_GROUP
    assert RF.TILE_KIND_GROUP["ytr"] == RF.GROUP_POS_STRICT == T.GROUP_POS_STRICT == 3
    assert RF.TILE_KIND_GROUP["ytc"] == RF.GROUP_CLEAN and RF.GROUP_FAMILY[RF.GROUP_POS_STRICT] == RF.GROUP_POS
    assert {k: RF.TILE_KIND_GROUP[k] for k in RF.KINDS} == RF.KIND_GROUP
    assert set(RF.GROUP_NAMES) == {0, 1, 2}                    # counts and manifests keep POS / CLEAN / ANC
    mix = RF.P21_MIXES["p21KD"]
    assert mix["ytr"] == 0.20 and mix["ytc"] == 0.25 and math.isclose(sum(mix.values()), 1.0, abs_tol=1e-9)
    kd = RF.BPRIME_MIXES["bpKD"]
    assert set(mix) == set(kd) | {"ytr", "ytc"} and "v2" not in mix and set(mix) <= set(RF.TILE_KINDS)
    for k, v in kd.items():                                   # the other 0.55 in bpKD's proportions
        assert math.isclose(mix[k], 0.55 * v, abs_tol=1e-9)
    assert "p21KD" not in RF.P7_MIXES and set(RF.P21_MIXES) == {"p21KD", "p21KDa"}   # A4 adds p21KDa


def test_phash_port_is_hashlib2():
    """real_frames' pHash / dHash are r4gates hashlib2's (pinned on a fixed picture; the p21 tool tests compare the
    two on random pictures)."""
    yy, xx = np.mgrid[0:120, 0:200]
    g = ((xx * 1.1 + yy * 0.7) % 256).astype(np.uint8)
    cv2.circle(g, (60, 50), 25, 255, -1)
    got = [(f"{a:016x}", f"{b:016x}") for a, b in RF.hash_variants(g, True)]
    assert got == [("872b183dcae0cbc7", "ffdfcfcfcefefcfc"), ("81621d3f553e1ee1", "ffcfcf8fcfdffefe"),
                   ("e1f31c10fd0e183f", "9f8f0f0f9f9fffff"), ("d27e4d689f911692", "00040c0c8c80c0c0")]
    assert RF.hash_variants(g, False) == RF.hash_variants(g, True)[:3]
    x = np.array([0, 1, 2 ** 63, 2 ** 64 - 1], np.uint64)
    assert list(RF._popcount64(x)) == [0, 1, 1, 64]


# --------------------------------------------------------------------------- #
# the index
# --------------------------------------------------------------------------- #

def test_the_p21_index_adds_ytr_and_ytc_by_channel(tmp_path):
    res, idx, bp, _out, (labels, qa, _g) = _p21_case(tmp_path)
    base = json.loads(bp.read_text())
    n = len(base["frames"])
    assert idx["frames"][:n] == base["frames"]                 # the b' frames as they are (nothing matched E2)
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
    assert p["label_qa"]["rounds"] == [1]
    assert p["schema"] == RF.P21_SCHEMA and p["group"] == "yt:<channel_id>"
    assert idx["by_kind_split"]["ytr:train"] == 4 and idx["by_kind_split"]["ytc:val"] == 2
    lk = p["leak"]
    assert lk["frames_after"] == len(idx["frames"]) and lk["checked"]["yt_frames"] == 14
    assert lk["checked"]["base_frames"] == n and lk["dropped"]["yt_videos"] == {} and lk["e2_exclude"]["frames"] == 0


def test_the_p21_index_refuses_bad_inputs(tmp_path):
    _res, _idx, args = _bprime_case(tmp_path)
    bp, out = args[6], tmp_path / "out.json"
    labels, qa, grids = _p21_labels(tmp_path / "a", rounds=((1, False),))
    with pytest.raises(RF.P21GateError, match=r"failed on these labels .* round\(s\) \[1\]"):
        _build(bp, labels, qa, grids, out, tmp_path)
    labels, qa, grids = _p21_labels(tmp_path / "a2", rounds=((1, False), (2, True)))    # a later pass never outvotes
    with pytest.raises(RF.P21GateError, match=r"round\(s\) \[1\]"):
        _build(bp, labels, qa, grids, out, tmp_path)
    labels, qa, grids = _p21_labels(tmp_path / "a3", rounds=((1, False, "f" * 64), (2, True)))   # failed on others
    assert _build(bp, labels, qa, grids, out, tmp_path)["p21"]["label_qa"]["rounds"] == [2]
    labels, qa, grids = _p21_labels(tmp_path / "a4", rounds=((1, True), (3, True)))
    with pytest.raises(RF.P21GateError, match="have a gap"):
        _build(bp, labels, qa, grids, out, tmp_path)
    labels, qa, grids = _p21_labels(tmp_path / "a5")
    (qa.parent / "qa_r2.json").write_text(json.dumps({"schema": RF.P21_QA_SCHEMA, "round": 2, "pass": False}))
    with pytest.raises(RF.P21GateError, match=r"does not list the QA rounds \['qa_r2.json'\]"):
        _build(bp, labels, qa, grids, out, tmp_path)
    (qa.parent / "qa_r2.json").unlink()
    r1 = qa.parent / "qa_r1.json"
    r1.write_text(r1.read_text().replace('"pass": true', '"pass": false'))
    with pytest.raises(RF.P21GateError, match="missing or changed"):
        _build(bp, labels, qa, grids, out, tmp_path)
    labels, qa, grids = _p21_labels(tmp_path / "b")
    doc = json.loads(labels.read_text())
    doc["rule"]["changed"] = True
    labels.write_text(json.dumps(doc))
    with pytest.raises(RF.P21GateError, match="no label-QA round was made on these labels"):
        _build(bp, labels, qa, grids, out, tmp_path)
    labels, qa, grids = _p21_labels(tmp_path / "c", mask_ignore=7)
    with pytest.raises(ValueError, match="other mask values"):
        _build(bp, labels, qa, grids, out, tmp_path)
    labels, qa, grids = _p21_labels(tmp_path / "d", ytc_smoke=True)
    with pytest.raises(ValueError, match="ytc mask holds smoke"):
        _build(bp, labels, qa, grids, out, tmp_path)
    labels, qa, grids = _p21_labels(tmp_path / "e")
    with pytest.raises(ValueError, match="not a b' index"):
        _build(tmp_path / "p18" / "index.json", labels, qa, grids, out, tmp_path)
    missing = tmp_path / "nowhere" / RF.E2_EXCLUDE_NAME
    with pytest.raises(RF.P21GateError, match="missing: the leak check cannot run"):
        _build(bp, labels, qa, grids, out, tmp_path, e2=missing)
    missing.parent.mkdir()
    missing.write_text(json.dumps({"youtube": ["x"]}))
    with pytest.raises(RF.P21GateError, match="no frame_phash section"):
        _build(bp, labels, qa, grids, out, tmp_path, e2=missing)
    other = tmp_path / "nowhere" / "other.json"
    other.write_text(missing.read_text())
    with pytest.raises(ValueError, match="reads E2_EXCLUDE.json only"):
        _build(bp, labels, qa, grids, out, tmp_path, e2=other)
    _build(bp, labels, qa, grids, out, tmp_path)
    with pytest.raises(ValueError, match="already holds p21 frames"):
        _build(out, labels, qa, grids, tmp_path / "out2.json", tmp_path)
    fp = tmp_path / "e" / "p21" / "frames" / "v_on" / "w0_f0.png"
    cv2.imwrite(str(fp), np.zeros((H, W, 3), np.uint8))      # a frame changed after labelling
    with pytest.raises(ValueError, match="grid|sha256"):
        _build(bp, labels, qa, grids, tmp_path / "out3.json", tmp_path)


def test_the_leak_check_drops_known_and_e2_matches(tmp_path):
    """A1.5: yt videos already held (known ids, the b' index) and yt videos matching E2_EXCLUDE (an id, a channel, a
    frame's pHash) are left out whole; b' frames matching E2 (pHash of their image or a fake's background, or a
    yt: source id) are left out.  Test wins."""
    _res, _idx, args = _bprime_case(tmp_path)
    bp = args[6]
    base = json.loads(bp.read_text())
    base_vid = next(m.group(1) for f in base["frames"] for m in [RF._YT_VIDEO_SOURCE.match(f["source"])] if m)
    extra = [("k_known", "ytr", "train", 4, [HOT_ON], True), (base_vid, "ytc", "train", 5, [], True),
             ("e_chan", "ytc", "train", 6, [], True)]
    labels, qa, grids = _p21_labels(tmp_path, extra=extra)
    anc = next(f for f in base["frames"] if f["kind"] == "anc")      # a b' picture E2 also holds
    rng = np.random.default_rng(9)
    cv2.imwrite(anc["path"], cv2.resize(rng.integers(0, 256, (12, 18, 3)).astype(np.uint8), (W, H)))
    hit_base = {f"{f['kind']}:{f['id']}" for f in base["frames"] if anc["path"] in (f["path"], f.get("background"))}
    bp_src = next(f["source"][3:] for f in base["frames"] if RF._YT_VIDEO_SOURCE.match(f["source"])
                  and f["source"][3:] != base_vid)
    id_base = {f"{f['kind']}:{f['id']}" for f in base["frames"] if f["source"] == f"yt:{bp_src}"}
    e2 = _e2x(tmp_path, ids=["v_val", _chan("train", 6), bp_src.upper()],
              images=[("e2:item7/f3", tmp_path / "p21" / "frames" / "c_hot" / "w0_f1.png"), ("e2:x", anc["path"])])
    out = tmp_path / "p21" / "index" / "index.json"
    res = _build(bp, labels, qa, grids, out, tmp_path, e2=e2, known=_known(tmp_path, ["k_known", "zzz"]))
    idx = json.loads(out.read_text())
    lk = idx["p21"]["leak"]
    assert lk["dropped_ids"]["yt_videos"] == {"k_known": "known_id", base_vid: "base_index", "v_val": "e2_id",
                                             "e_chan": "e2_channel", "c_hot": "e2_phash"}
    assert lk["dropped"]["yt_frames"] == {"known_id": 2, "base_index": 2, "e2_id": 2, "e2_channel": 2,
                                          "e2_phash": 2}                 # c_hot: its frame 0 goes too
    assert lk["dropped_ids"]["e2_refs"]["c_hot:w0_f1"] == ["e2:item7/f3"]
    assert set(lk["dropped_ids"]["base_frames"]) == hit_base | id_base and hit_base and id_base
    assert {lk["dropped_ids"]["base_frames"][k] for k in hit_base} == {"e2_phash"}
    assert {lk["dropped_ids"]["base_frames"][k] for k in id_base - hit_base} == {"e2_id"}
    ids = {f"{f['kind']}:{f['id']}" for f in idx["frames"]}
    assert not ids & (hit_base | id_base)
    assert not {f["video"] for f in idx["frames"] if f["kind"] in RF.P21_KINDS} & set(lk["dropped_ids"]["yt_videos"])
    assert lk["frames_after"] == len(idx["frames"]) == len(base["frames"]) - len(hit_base | id_base) + 8
    assert lk["known_ids"]["youtube"] == 2 and lk["e2_exclude"]["frames"] == 2 and lk["e2_exclude"]["hashes"] == 8
    assert res["counts"]["ytr"] == 4 and res["counts"]["ytc"] == 4      # v_on, v_off; c_blank, c_val
    with pytest.raises(ValueError, match=r"no \['ytc'\] frame is left"):
        _build(bp, labels, qa, grids, tmp_path / "o2.json", tmp_path, known=_known(tmp_path, ["c_blank", "c_val"]),
               e2=e2)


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
    assert g["CLEAN"] == 5000 - g["ANC"] - g["POS"] and set(g) == {"POS", "CLEAN", "ANC"}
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
    assert grp == RF.GROUP_POS_STRICT and tuple(x.shape) == (3, RF.P7_TILE, RF.P7_TILE)
    assert ds[kinds.index("pos")][2] == RF.GROUP_POS
    m = ds.manifest()
    assert m["frames"]["ytr"] == 4 and m["frames"]["ytc"] == 4 and m["p21"]["schema"] == RF.P21_SCHEMA
    assert "ytr" in m["groups"]["kinds"]["POS"] and "ytc" in m["groups"]["kinds"]["CLEAN"]
    assert m["up_only_kd_strict"] == ["ytr"]
    assert m["yt_channel_tiles"] == ch and "geometry" in m and m["groups"]["tiles"]["ANC"] == 550
    val = RF.RealFrameTiles(out, "val", {k: v for k, v in RF.P21_MIXES["p21KD"].items() if k != "anc"}, 100, 2,
                            resample=False, return_group=True)
    assert {k for k, *_r in val._plan} >= {"ytr", "ytc"}


def test_earlier_mixes_draw_the_same_on_the_p21_index(tmp_path):
    """bpKD / bpD / p18A on the p21 index (nothing matched E2) draw exactly what they draw on the b' index; their
    manifests differ only in the index, its p21 record and the frame counts of the yt kinds."""
    _res, _idx, bp, out, _ = _p21_case(tmp_path)
    for mix, split, n, seed in (("bpKD", "train", 500, 3), ("bpD", "all", 300, 4), ("p18A", "val", 120, 5)):
        a = RF.RealFrameTiles(bp, split, RF.P7_MIXES[mix], n, seed, return_group=mix != "p18A")
        b = RF.RealFrameTiles(out, split, RF.P7_MIXES[mix], n, seed, return_group=mix != "p18A")
        for e in (0, 1):
            a.set_epoch(e)
            b.set_epoch(e)
            assert _plan_digest(a) == _plan_digest(b), (mix, e)
            assert [a.group_of(i) for i in range(n)] == [b.group_of(i) for i in range(n)]
        ma, mb = a.manifest(), b.manifest()
        extra = set(mb) - set(ma)
        assert extra == {"p21", "bprime_index", "yt_sampling", "yt_channel_frames", "yt_channel_tiles",
                         "up_only_kd_strict"}
        for k in set(ma) - {"index", "index_sha256", "frames", "sources", "groups"}:
            assert ma[k] == mb[k], (mix, k)
        for k in ("frames", "sources"):
            assert ma[k] == {x: v for x, v in mb[k].items() if x not in RF.P21_KINDS}, (mix, k)
            assert set(mb[k]) - set(ma[k]) == set(RF.P21_KINDS)
        if "groups" in ma:
            assert ma["groups"]["tiles"] == mb["groups"]["tiles"]
        assert "ytr" not in a.frames or not a.frames["ytr"]


# --------------------------------------------------------------------------- #
# gates, audit, CLI
# --------------------------------------------------------------------------- #

def test_p21_gates(tmp_path):
    _res, _idx, bp, out, (labels, qa, _g) = _p21_case(tmp_path)
    with pytest.raises(RF.P21GateError, match="the b' index's gates.*darkness_audit_p21.json missing"):
        RF.p21_gates(out)
    _gate_files(bp)
    with pytest.raises(RF.P21GateError, match="darkness_audit_p21.json missing"):
        RF.p21_gates(out)
    _p21_audit(out)
    res = RF.p21_gates(out)
    assert res["index_sha256"] == RP._sha256(out) and res["bprime"]["index_sha256"] == RP._sha256(bp)
    assert res["label_qa"]["rounds"] == [1] and res["leak"]["dropped"]["base_frames"] == {}
    assert res["darkness"]["p21KD"] == 0.5 and not res["darkness"]["enforced"]
    _p21_audit(out, p18=0.75, p21=0.7, ok=False)              # enforced (p18A fails the bar) and p21KD fails it
    with pytest.raises(RF.P21GateError, match="darkness AUC of p21KD"):
        RF.p21_gates(out)
    _p21_audit(out, p18=0.75, p21=0.55)                       # enforced and met
    assert RF.p21_gates(out)["darkness"]["enforced"]
    _p21_audit(out, p18=0.55, p21=0.9)                        # p18A passes: reported only
    RF.p21_gates(out)
    _p21_audit(out, shares={**RF.P21_MIXES["p21KD"], "ytr": 0.3})
    with pytest.raises(RF.P21GateError, match="other shares"):
        RF.p21_gates(out)
    _p21_audit(out)
    doc = json.loads(qa.read_text())                          # a later round failed on the same labels
    f2 = qa.parent / "qa_r2.json"
    f2.write_text(json.dumps({"schema": RF.P21_QA_SCHEMA, "round": 2, "labels_sha256": RP._sha256(labels),
                              "pass": False}))
    doc["events"].append({"round": 2, "labels_sha256": RP._sha256(labels), "pass": False, "file": f2.name,
                          "sha256": RP._sha256(f2)})
    qa.write_text(json.dumps(doc))
    with pytest.raises(RF.P21GateError, match=r"round\(s\) \[2\]"):
        RF.p21_gates(out)
    _qa_log(qa.parent.parent, RP._sha256(labels), ((1, True),))
    f2.unlink()
    RF.p21_gates(out)
    e2 = Path(json.loads(out.read_text())["p21"]["leak"]["e2_exclude"]["file"])
    e2.write_text(e2.read_text().replace('"youtube": []', '"youtube": ["new"]'))   # E2 grew after the check
    with pytest.raises(RF.P21GateError, match="E2_EXCLUDE.json is missing or changed since the leak check"):
        RF.p21_gates(out)
    with pytest.raises(RF.P21GateError, match="not a p21 index"):
        RF.p21_gates(bp)
    idx = json.loads(out.read_text())
    del idx["p21"]["leak"]
    out.write_text(json.dumps(idx))
    _p21_audit(out)
    with pytest.raises(RF.P21GateError, match="leak check .* has not run on this index"):
        RF.p21_gates(out)
    labels.write_text(labels.read_text() + " ")
    with pytest.raises(RF.P21GateError, match="labels .* changed"):
        RF.p21_gates(out)
    assert issubclass(RF.P21GateError, RF.BPrimeGateError)


def test_p21_darkness_audit_record(tmp_path):
    _res, _idx, bp, out, _ = _p21_case(tmp_path)
    kept = tmp_path / "kept.json"
    kept.write_text(json.dumps({"kept": ["p_train", "p_val"], "toy": False}))
    _gate_files(bp)
    doc = RF.p21_darkness_audit_record(out, tmp_path / "p18" / "index.json", kept, n=20, seed=3)
    f = out.parent / RF.P21_GATE_FILES["audit"]
    assert json.loads(f.read_text()) == doc and doc["index_sha256"] == RP._sha256(out)
    assert set(doc["results"]) == {"p18A", "p21KD"} and doc["results"]["p21KD"]["length"] == 5000
    assert doc["results"]["p21KD"]["shares"] == RF.P21_MIXES["p21KD"] and doc["results"]["p21KD"]["tiles"] == 20
    lo, hi = RF.DARKNESS_BAR
    assert doc["enforced"] == (not lo <= doc["results"]["p18A"]["darkness_auc"] <= hi)
    if doc["pass"]:
        assert RF.p21_gates(out)["darkness"]["p21KD"] == doc["results"]["p21KD"]["darkness_auc"]
    assert RF.main(["p21", "audit", "--index", str(out), "--p18-index", str(tmp_path / "p18" / "index.json"),
                    "--kept", str(kept), "--n", "20", "--seed", "3"]) == 0
    assert json.loads(f.read_text()) == doc


def test_p21_index_cli(tmp_path):
    _res, _idx, args = _bprime_case(tmp_path)
    labels, qa, grids = _p21_labels(tmp_path)
    out = tmp_path / "cli" / "index.json"
    common = ["--labels", str(labels), "--grids", str(grids), "--e2-exclude", str(_e2x(tmp_path)),
              "--known-ids", str(_known(tmp_path))]
    assert RF.main(["p21", "index", "--bprime", str(args[6]), "--qa", str(qa), "--out", str(out), *common]) == 0
    assert json.loads(out.read_text())["p21"]["counts"]["ytr"] == 6
    bad = _qa_log(tmp_path / "bad", RP._sha256(labels), ((1, False),))
    assert RF.main(["p21", "index", "--bprime", str(args[6]), "--qa", str(bad), "--out", str(tmp_path / "x.json"),
                    *common]) == 3
    with pytest.raises(SystemExit):                            # the leak check's inputs are required
        RF.main(["p21", "index", "--bprime", str(args[6]), "--qa", str(qa), "--labels", str(labels), "--grids",
                 str(grids), "--out", str(tmp_path / "y.json")])


# --------------------------------------------------------------------------- #
# the trainer: strict up-only KD, the design schedule, the p21KD arm
# --------------------------------------------------------------------------- #

def test_up_only_kd_skips_ignore_pixels_on_strict_positives():
    """A1.6: on a GROUP_POS_STRICT tile (ytr) the up-only KL and its tile test use label-255 pixels only; a POS tile
    (b' kinds) keeps {1, ignore}; L_gt is the same for both."""
    crit = T.DistillLoss(lam_anchor=1.0, lam_pos=1.0)
    IGN = T.IGNORE_INDEX
    y = torch.tensor([[[[1.0, IGN], [0.0, 0.0]]]])
    z = torch.tensor([[[[-2.0, -4.0], [-3.0, -3.0]]]])
    u = torch.tensor([[[[3.0, 5.0], [-3.0, -3.0]]]])
    kl = T.DistillLoss.kl(u, z)[0, 0]
    pos = crit.terms(z, y, torch.tensor([T.GROUP_POS]), u)
    strict = crit.terms(z, y, torch.tensor([T.GROUP_POS_STRICT]), u)
    assert torch.isclose(pos["pos_kl"], (kl[0, 0] + kl[0, 1]) / 2)
    assert torch.isclose(strict["pos_kl"], kl[0, 0])
    assert torch.equal(pos["gt"], strict["gt"])
    u2 = torch.tensor([[[[-3.0, 5.0], [-3.0, -3.0]]]])        # only the ignore pixel is confirmed
    assert float(crit.terms(z, y, torch.tensor([T.GROUP_POS_STRICT]), u2)["pos_kl"]) == 0.0
    assert float(crit.terms(z, y, torch.tensor([T.GROUP_POS]), u2)["pos_kl"]) > 0.0
    both = crit.terms(torch.cat([z, z]), torch.cat([y, y]), torch.tensor([T.GROUP_POS, T.GROUP_POS_STRICT]),
                      torch.cat([u, u]))
    assert torch.isclose(both["pos_kl"], (2 * kl[0, 0] + kl[0, 1]) / 3)
    clean = crit.terms(z, y, torch.tensor([T.GROUP_CLEAN]), u)   # ytc (CLEAN): no up-only term at all
    assert float(clean["pos_kl"]) == 0.0


def test_the_design_schedule_is_the_default_for_bpkd_and_p21kd():
    base = ["--dataset", "real_frames", "--real-index", "i", "--real-kept", "k"]
    for mix in ("bpKD", "p21KD"):
        a = T._build_arg_parser().parse_args([*base, "--real-mix", mix])
        assert T.resolve_run_args(a) == T.RUN_DESIGN == {"lr": 1e-4, "epochs": 8, "warmup_epochs": 1,
                                                         "patience": 1000, "train_tiles": 5000}
        assert (a.lr, a.epochs, a.warmup, a.patience, a.real_train) == (1e-4, 8, 1, 1000, 5000)
        a = T._build_arg_parser().parse_args([*base, "--real-mix", mix, "--epochs", "8", "--lr", "0.0001"])
        assert T.resolve_run_args(a)["epochs"] == 8                # the design's own values are no override
        for flag, v in (("--epochs", "9"), ("--lr", "5e-5"), ("--warmup", "2"), ("--patience", "10"),
                        ("--real-train", "4000")):
            a = T._build_arg_parser().parse_args([*base, "--real-mix", mix, flag, v])
            with pytest.raises(SystemExit, match="needs --override-design"):
                T.resolve_run_args(a)
        a = T._build_arg_parser().parse_args([*base, "--real-mix", mix, "--lr", "5e-5", "--override-design"])
        assert T.resolve_run_args(a)["lr"] == 5e-5 and a.epochs == 8
    for argv in ([*base, "--real-mix", "bpD"], [*base, "--real-mix", "p18A"], []):
        a = T._build_arg_parser().parse_args(argv)
        assert T.resolve_run_args(a) == T.RUN_LEGACY == {"lr": 1e-3, "epochs": 60, "warmup_epochs": 3,
                                                         "patience": 10, "train_tiles": 4000}
    with pytest.raises(SystemExit, match="--override-design is for"):
        T.resolve_run_args(T._build_arg_parser().parse_args([*base, "--real-mix", "p18A", "--override-design"]))


def test_train_unet_p21kd_arm(tmp_path, monkeypatch):
    """p21KD: bpKD's objective and flags on a p21 index; its gates are never waived; test mode refuses a p21
    candidate path; outside test mode the design's schedule needs override_design; the checkpoint records the mix,
    the gates, the schedule and the ytr / ytc allocation."""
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
    with pytest.raises(RF.P21GateError, match="darkness_audit_p21.json missing"):
        _run(T, tmp_path, opts, kd)
    _p21_audit(index)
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
    with pytest.raises(ValueError, match="override_design is for"):
        _run(T, tmp_path, {**opts, "mix": "bpD", "index": str(bp)},
             {**kd, "lam_anchor": 0.0, "lam_pos": 0.0, "hard_targets": True}, override_design=True)
    summary = _run(T, tmp_path, opts, kd, epochs=1)
    blob = torch.load(str(tmp_path / "cand.pt"), map_location="cpu", weights_only=False)
    man = blob["dataset_manifest"]
    assert man["train"]["mix"] == "p21KD" and man["train"]["mix_shares"] == RF.P21_MIXES["p21KD"]
    assert man["train"]["bprime"]["design"] == "p21/P21_PLAN.md"
    assert man["train"]["bprime"]["gates"]["index_sha256"] == RP._sha256(index)
    assert man["train"]["bprime"]["gates"]["darkness"]["p21KD"] == 0.5
    rd = man["train"]["bprime"]["run_design"]
    assert rd["design"] == T.RUN_DESIGN and rd["overridden"] == {"epochs": 1} and not rd["override_design"]
    assert man["train"]["alloc"]["ytr"] == 8 and man["train"]["alloc"]["ytc"] == 10
    assert sum(man["train"]["alloc"].values()) == 40 and man["distill"]["mix"] == "p21KD"
    assert "ytr" in man["val"]["alloc"] and "anc" not in man["val"]["alloc"]
    assert len(summary["history"]) == 1 and summary["history"][0]["groups"]["ANC"] == man["train"]["alloc"]["anc"]
    monkeypatch.setattr(T, "SHIPPED_SHA256", sha)              # outside test mode (the toy teacher posing as shipped)
    with pytest.raises(ValueError, match=r"\{'epochs': 2\} needs --override-design"):
        _run(T, tmp_path, opts, kd, bprime_test_mode=False)
    _run(T, tmp_path, opts, kd, bprime_test_mode=False, override_design=True, epochs=1)
    rd = torch.load(str(tmp_path / "cand.pt"), map_location="cpu",
                    weights_only=False)["dataset_manifest"]["train"]["bprime"]["run_design"]
    assert rd["override_design"] and rd["overridden"] == {"epochs": 1} and rd["effective"]["lr"] == 1e-4
    cli = T._build_arg_parser().parse_args(
        ["--dataset", "real_frames", "--real-index", "i", "--real-kept", "k", "--real-mix", "p21KD",
         "--distill-teacher", "t.pt", "--distill-sha", sha, "--select", "val_objective", "--bprime-test-mode"])
    assert cli.real_mix == "p21KD"
    with pytest.raises(SystemExit):
        T.main(["--dataset", "real_frames", "--real-index", "i", "--real-kept", "k", "--real-mix", "p21KD"])

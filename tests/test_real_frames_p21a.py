"""P21_PLAN amendment A4 (p21KDa): the p21 round on the p18 index -- no b' fakes.  The p21KDa mix (GT ytc 0.25 / ytr
0.20 / base 0.55 in the chosen base mix's proportions, x 0.8, plus anchors 0.20), the base-mix choice by the darkness
audit, the anchor pool from existing data, the p21KDa index (leak check over every p18, anchor and yt frame), its own
gate path (no b' fake-data gate), the trainer's p21KDa arm, and the anti-churn loss on A3's positive-only ytr tiles
(255 and ignore, no 0 pixel) -- with every earlier mix and draw unchanged."""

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
from tests.test_real_frames_bprime import _anchors, _bprime_case, _gate_files, _plan_digest
from tests.test_real_frames_p18 import _case, _gates
from tests.test_real_frames_p21 import _e2x, _known, _p21_labels, _qa_log
from tests.test_train_unet_distill import _run, _teacher

BASE = "p18A"


# --------------------------------------------------------------------------- #
# the toy p21KDa case
# --------------------------------------------------------------------------- #

def _a3_labels(labels):
    """A3: every ytr mask is ignore outside its 255 pixels (no 0 pixel); the labels' sha changes, so the QA log is
    rewritten for them (round 1 passed)."""
    doc = json.loads(labels.read_text())
    for fr in doc["frames"].values():
        if fr["kind"] == "ytr":
            m = cv2.imread(fr["mask"], cv2.IMREAD_GRAYSCALE)
            m[m == 0] = RF.MASK_IGNORE
            cv2.imwrite(fr["mask"], m)
            fr["mask_sha256"] = RP._sha256(fr["mask"])
    labels.write_text(json.dumps(doc))
    return _qa_log(labels.parent, RP._sha256(labels), ((1, True),))


def _kept(tmp_path):
    k = tmp_path / "kept.json"
    if not k.is_file():
        k.write_text(json.dumps({"kept": ["p_train", "p_val"], "toy": False}))
    return k


def _base_audit(tmp_path, p18, *, aucs=None, chosen="first", name="base_audit_p21a.json"):
    """A base-audit record (written directly): *aucs* per candidate; ``chosen`` the first inside the bar."""
    lo, hi = RF.DARKNESS_BAR
    aucs = aucs or {"p18A": 0.55, "p7A": 0.58}
    res = {m: {"darkness_auc": a, "smoothness_auc": 0.5, "shares": RF.P7_MIXES[m],
               "length": RF.P21A_BASE_AUDIT_TILES[m], "pass": a is not None and lo <= a <= hi}
           for m, a in aucs.items()}
    first = next((m for m in RF.P21A_BASE_CANDIDATES if res[m]["pass"]), None)
    kept = _kept(tmp_path)
    doc = {"schema": RF.P21A_BASE_AUDIT_SCHEMA, "p18_index": {"file": str(p18), "sha256": RP._sha256(p18)},
           "kept": {"file": str(kept), "sha256": RP._sha256(kept)}, "bar": list(RF.DARKNESS_BAR),
           "candidates": list(RF.P21A_BASE_CANDIDATES), "results": res,
           "chosen": first if chosen == "first" else chosen, "pass": first is not None}
    p = tmp_path / "train_a" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc))
    return p


def _p21a_audit(index, tmp_path, *, p18=0.55, mix=0.5, ok=True, shares=None):
    """The p21KDa darkness-audit gate file beside *index*, made for it (written directly)."""
    lo, hi = RF.DARKNESS_BAR
    kept = _kept(tmp_path)
    doc = {"schema": "asg.p21a_darkness_audit/1", "index_sha256": RP._sha256(index),
           "kept": {"file": str(kept), "sha256": RP._sha256(kept)},
           "results": {"p18A": {"darkness_auc": p18, "shares": RF.P7_MIXES["p18A"]},
                       RF.P21A_MIX: {"darkness_auc": mix, "shares": shares or RF.P21_MIXES[RF.P21A_MIX]}},
           "enforced": not lo <= p18 <= hi, "pass": ok}
    (index.parent / RF.P21A_GATE_FILES["audit"]).write_text(json.dumps(doc))


def _p21a_case(tmp_path, *, e2=None, known=None, a3=True):
    """The toy p18 index, an A2 anchor pool, the base audit, A3-style toy labels and the p21KDa index."""
    _case(tmp_path)
    p18 = tmp_path / "p18" / "index.json"
    a2 = _anchors(tmp_path)["a2"]
    anchors = tmp_path / "train_a" / "anchors.json"
    RF.build_p21a_anchors(p18, {"a2": a2}, anchors)
    audit = _base_audit(tmp_path, p18)
    labels, qa, grids = _p21_labels(tmp_path)
    if a3:
        qa = _a3_labels(labels)
    out = tmp_path / "train_a" / "index.json"
    res = RF.build_p21a_index(p18, anchors, audit, labels, qa, grids, out, e2_exclude=e2 or _e2x(tmp_path),
                              known_ids=known or _known(tmp_path))
    return res, json.loads(out.read_text()), out, {"p18": p18, "anchors": anchors, "audit": audit, "labels": labels,
                                                   "qa": qa, "grids": grids}


# --------------------------------------------------------------------------- #
# the mix
# --------------------------------------------------------------------------- #

def test_p21kda_mix_is_4000_gt_plus_1000_anchors():
    mix = RF.P21_MIXES[RF.P21A_MIX]
    assert RF.P21A_MIX == "p21KDa" and RF.P21A_BASE_MIX == BASE and BASE == RF.P21A_BASE_CANDIDATES[0]
    assert mix == RF.p21a_shares(BASE) and math.isclose(sum(mix.values()), 1.0, abs_tol=1e-9)
    assert mix["anc"] == 0.20 and set(mix) == set(RF.P7_MIXES[BASE]) | {"ytr", "ytc", "anc"}
    assert "v2" not in mix and not set(mix) & {"r6l", "r6lc", "r6x", "r6xc"}     # no b' fake kind
    gt = {k: v for k, v in mix.items() if k != "anc"}
    tot = sum(gt.values())
    assert math.isclose(tot, 0.80, abs_tol=1e-9)
    assert math.isclose(gt["ytc"] / tot, 0.25) and math.isclose(gt["ytr"] / tot, 0.20)
    for k, v in RF.P7_MIXES[BASE].items():                     # the other 0.55 in the base's proportions
        assert math.isclose(gt[k] / tot, 0.55 * v, abs_tol=1e-9)
    for name in ("p7B", "p8A", "p8B", "bpKD", "bpD"):          # a v2 share or a b' kind: never a base
        with pytest.raises(ValueError, match="not a base mix"):
            RF.p21a_shares(name)
    assert set(RF.P21A_BASE_CANDIDATES) == set(RF.P21A_BASE_AUDIT_TILES) == {"p18A", "p7A"}
    kd = RF.BPRIME_MIXES["bpKD"]                               # p21KD is unchanged
    assert RF.P21_MIXES["p21KD"] == {**{k: round(v * 0.55, 10) for k, v in kd.items()}, "ytr": 0.20, "ytc": 0.25}
    assert RF.P21A_MIX not in RF.P7_MIXES and set(RF.P21_MIXES) == {"p21KD", RF.P21A_MIX}
    assert "p21KDa" in T.DESIGN_MIXES and T.DESIGN_MIXES[:2] == ("bpKD", "p21KD")


# --------------------------------------------------------------------------- #
# the base audit, the anchors
# --------------------------------------------------------------------------- #

def test_the_base_audit_audits_every_candidate_and_picks_the_first_inside_the_bar(tmp_path):
    _case(tmp_path)
    p18 = tmp_path / "p18" / "index.json"
    out = tmp_path / "ba.json"
    doc = RF.p21a_base_audit(p18, _kept(tmp_path), out, n=30, seed=3)
    assert json.loads(out.read_text()) == doc and doc["candidates"] == list(RF.P21A_BASE_CANDIDATES)
    lo, hi = RF.DARKNESS_BAR
    for m in RF.P21A_BASE_CANDIDATES:
        r = doc["results"][m]
        assert r["shares"] == RF.P7_MIXES[m] and r["length"] == RF.P21A_BASE_AUDIT_TILES[m] and r["tiles"] == 30
        assert r["pass"] == (r["darkness_auc"] is not None and lo <= r["darkness_auc"] <= hi)
    first = next((m for m in RF.P21A_BASE_CANDIDATES if doc["results"][m]["pass"]), None)
    assert doc["chosen"] == first and doc["pass"] == (first is not None)
    assert doc["p18_index"]["sha256"] == RP._sha256(p18) and doc["split"] == "train"
    # the p18A draw is exactly the §4.8 audit's p18A draw (same index, length, seeds)
    ref = RF.darkness_audit(RF.RealFrameTiles(p18, "train", RF.P7_MIXES["p18A"], RF.DARKNESS_AUDIT_TILES["p18A"],
                                              RF.DARKNESS_TILES_SEED, kept=["p_train", "p_val"]), 30, 3)
    assert ref["darkness_auc"] == doc["results"]["p18A"]["darkness_auc"]
    with pytest.raises(FileExistsError, match="made once"):
        RF.p21a_base_audit(p18, _kept(tmp_path), out, n=30, seed=3)
    assert RF.main(["p21a", "base-audit", "--p18-index", str(p18), "--kept", str(_kept(tmp_path)), "--out",
                    str(out)]) == 3
    (tmp_path / "b").mkdir()
    _res, _idx, args = _bprime_case(tmp_path / "b")
    with pytest.raises(ValueError, match="more than the p18 kinds"):
        RF.p21a_base_audit(args[6], _kept(tmp_path), tmp_path / "ba2.json")


def test_the_base_choice_gate(tmp_path):
    _case(tmp_path)
    p18 = tmp_path / "p18" / "index.json"
    ok = RF._p21a_base_choice(_base_audit(tmp_path, p18), p18)
    assert ok["chosen"] == BASE and ok["darkness_auc"] == {"p18A": 0.55, "p7A": 0.58}
    for aucs, chosen, msg in (({"p18A": 0.7, "p7A": 0.58}, "first", "chose p7A, but the code's P21A_BASE_MIX is p18A"),
                              ({"p18A": 0.7, "p7A": 0.65}, "first", "no existing base mix passes"),
                              ({"p18A": 0.55, "p7A": 0.58}, "p7A", "is not the first candidate inside the bar"),
                              ({"p18A": 0.7, "p7A": 0.5}, "p18A", "is not the first candidate inside the bar")):
        with pytest.raises(RF.P21GateError, match=msg):
            RF._p21a_base_choice(_base_audit(tmp_path, p18, aucs=aucs, chosen=chosen), p18)
    a = _base_audit(tmp_path, p18)
    doc = json.loads(a.read_text())
    doc["candidates"] = ["p7A", "p18A"]
    a.write_text(json.dumps(doc))
    with pytest.raises(RF.P21GateError, match="other candidates"):
        RF._p21a_base_choice(a, p18)
    a = _base_audit(tmp_path, p18)
    with pytest.raises(RF.P21GateError, match="changed since"):
        RF._p21a_base_choice(a, p18, expect_sha="0" * 64)
    other = tmp_path / "other_p18.json"
    other.write_text(p18.read_text() + " ")
    with pytest.raises(RF.P21GateError, match="another p18 index"):
        RF._p21a_base_choice(a, other)
    with pytest.raises(RF.P21GateError, match="missing"):
        RF._p21a_base_choice(tmp_path / "nowhere.json", p18)


def test_the_anchor_pool_comes_from_existing_data(tmp_path):
    _case(tmp_path)
    p18 = tmp_path / "p18" / "index.json"
    a2 = _anchors(tmp_path)["a2"]
    out = tmp_path / "anchors.json"
    res = RF.build_p21a_anchors(p18, {"a2": a2}, out)
    doc = json.loads(out.read_text())
    assert res["frames"] == 5 and doc["by_split"] == {"train": 3, "val": 2} and doc["schema"] == RF.P21A_ANCHORS_SCHEMA
    assert {f["origin"] for f in doc["frames"]} == {"a2"} and {f["label"] for f in doc["frames"]} == {"teacher"}
    assert all(f["kind"] == "anc" and f["crops"] == [[0, 0, 256, 256]] for f in doc["frames"])
    assert doc["spec"] == {"a2": {"root": a2["root"]}} and doc["p18_index"]["sha256"] == RP._sha256(p18)
    with pytest.raises(FileExistsError):
        RF.build_p21a_anchors(p18, {"a2": a2}, out)
    assert RF.main(["p21a", "anchors", "--p18-index", str(p18), "--a2-root", a2["root"], "--out",
                    str(tmp_path / "cli.json")]) == 0
    assert json.loads((tmp_path / "cli.json").read_text())["frames"] == doc["frames"]
    for f in (tmp_path / "anc" / "v2" / "val" / "images").glob("*.png"):     # no val anchor: refused
        f.unlink()
    with pytest.raises(ValueError, match="train and val"):
        RF.build_p21a_anchors(p18, {"a2": a2}, tmp_path / "a_noval.json")
    with pytest.raises(ValueError, match="anchor spec"):
        RF.build_p21a_anchors(p18, {}, tmp_path / "a_none.json")


# --------------------------------------------------------------------------- #
# the index
# --------------------------------------------------------------------------- #

def test_the_p21kda_index_is_the_p18_base_plus_anchors_plus_yt(tmp_path):
    res, idx, out, inp = _p21a_case(tmp_path)
    p18 = json.loads(inp["p18"].read_text())
    n = len(p18["frames"])
    assert idx["frames"][:n] == p18["frames"]                  # the p18 frames as they are (nothing matched E2)
    anc = [f for f in idx["frames"] if f["kind"] == "anc"]
    assert idx["frames"][n:n + len(anc)] == json.loads(inp["anchors"].read_text())["frames"] and len(anc) == 5
    yt = [f for f in idx["frames"][n + len(anc):]]
    assert {f["kind"] for f in yt} == {"ytr", "ytc"} and len(yt) == len(idx["frames"]) - n - 5
    assert not {f["kind"] for f in idx["frames"]} & {"r6l", "r6lc", "r6x", "r6xc"}
    assert idx.get("bprime") is None and idx.get("bprime_index") is None and idx["r6c"] == p18["r6c"]
    a = idx["p21a"]
    assert a["schema"] == RF.P21A_SCHEMA and a["mix"] == RF.P21A_MIX and a["base_mix"] == BASE
    assert a["shares"] == RF.P21_MIXES[RF.P21A_MIX] and a["base_audit"]["chosen"] == BASE
    assert a["anchors"]["kept"] == 5 and a["anchors"]["dropped_e2"] == 0 and a["frames_kept"] == {"p18": n, "anc": 5}
    assert idx["p18_index"]["sha256"] == RP._sha256(inp["p18"]) and a["no_bprime_fakes"] is True
    lk = idx["p21"]["leak"]
    assert lk["checked"]["base_frames"] == n + 5 and lk["frames_after"] == len(idx["frames"])
    assert "every yt and base frame pHashed" in lk["rule"]
    assert idx["counts"]["anc"] == 5 and idx["by_kind_split"]["anc:train"] == 3 and idx["by_kind_split"]["anc:val"] == 2
    assert res["p21"]["counts"]["ytr"] == 6 and res["p21"]["counts"]["ytc"] == 6
    # A3: a ytr frame's mask is 255 and ignore only
    for f in yt:
        vals = set(np.unique(cv2.imread(f["mask"], cv2.IMREAD_GRAYSCALE)).tolist())
        assert vals <= ({RF.MASK_SMOKE, RF.MASK_IGNORE} if f["kind"] == "ytr" else {0})


def test_p21kda_tiles_draw_4000_gt_and_1000_anchors(tmp_path):
    _res, _idx, out, inp = _p21a_case(tmp_path)
    ds = RF.RealFrameTiles(out, "train", RF.P21_MIXES[RF.P21A_MIX], 5000, 1337, kept=["p_train", "p_val"],
                           return_group=True)
    assert ds.alloc["anc"] == 1000 and ds.alloc["ytr"] == 800 and ds.alloc["ytc"] == 1000
    assert sum(ds.alloc.values()) == 5000 and sum(n for k, n in ds.alloc.items() if k in RF.P7_MIXES[BASE]) == 2200
    assert ds.anchor_origin_counts() == {"a2": 1000}           # A2 only: the origin draw renormalises to it
    g = ds.group_counts()
    assert g["ANC"] == 1000 and g["POS"] == sum(ds.alloc[k] for k in ("pos", "r6c", "ytr"))
    kinds = [k for k, *_r in ds._plan]
    seen = 0
    for i, k in enumerate(kinds):
        if k == "ytr" and seen < 20:                           # A3 tiles: no 0 pixel
            tile, mask = ds._read(i)
            assert set(np.unique(mask).tolist()) <= {RF.MASK_IGNORE, RF.MASK_SMOKE}
            assert ds.group_of(i) == RF.GROUP_POS_STRICT
            seen += 1
    m = ds.manifest()
    assert m["p21a"]["mix"] == RF.P21A_MIX and m["p21"]["schema"] == RF.P21_SCHEMA and m["up_only_kd_strict"] == ["ytr"]
    gt = {k: v for k, v in RF.P21_MIXES[RF.P21A_MIX].items() if k != "anc"}
    val = RF.RealFrameTiles(out, "val", gt, 100, 2, kept=["p_train", "p_val"], resample=False, return_group=True)
    assert math.isclose(val.shares["ytc"], 0.25) and math.isclose(val.shares["ytr"], 0.20)
    anc_val = RF.RealFrameTiles(out, "val", {"anc": 1.0}, 10, 3, resample=False, return_group=True)
    assert {k for k, *_r in anc_val._plan} == {"anc"}
    # an audit draw with ytr tiles that hold no 0 pixel still scores
    au = RF.darkness_audit(ds, 40, 5)
    assert au["tiles"] == 40 and au["pixels"]["smoke"] > 0 and au["pixels"]["clean"] > 0


def test_earlier_mixes_draw_the_same_on_the_p21kda_index(tmp_path):
    """p18A and p7A on the p21KDa index draw exactly what they draw on the p18 index (the p18 frames come first,
    unchanged): the base audit's draws are the training base's draws."""
    _res, _idx, out, inp = _p21a_case(tmp_path)
    for mix, split, n, seed in (("p18A", "train", 400, 1337), ("p7A", "train", 300, 4), ("p18A", "val", 120, 5)):
        a = RF.RealFrameTiles(inp["p18"], split, RF.P7_MIXES[mix], n, seed, kept=["p_train", "p_val"])
        b = RF.RealFrameTiles(out, split, RF.P7_MIXES[mix], n, seed, kept=["p_train", "p_val"])
        for e in (0, 1):
            a.set_epoch(e)
            b.set_epoch(e)
            assert _plan_digest(a) == _plan_digest(b), (mix, e)


def test_the_p21kda_index_leak_check_covers_base_anchors_and_yt(tmp_path):
    """A1.5 over every frame: an anchor and a p18 frame matching E2_EXCLUDE's pHashes are left out, as is a yt video
    in known_ids; the anchors' drops are recorded."""
    _case(tmp_path)
    p18 = tmp_path / "p18" / "index.json"
    a2 = _anchors(tmp_path)["a2"]
    anchors = tmp_path / "train_a" / "anchors.json"
    RF.build_p21a_anchors(p18, {"a2": a2}, anchors)
    anc0 = json.loads(anchors.read_text())["frames"][0]
    rng = np.random.default_rng(4)                             # make it a distinctive picture E2 also holds
    cv2.imwrite(anc0["path"], cv2.resize(rng.integers(0, 256, (12, 18, 3)).astype(np.uint8), (256, 256)))
    pos = next(f for f in json.loads(p18.read_text())["frames"] if f["kind"] == "pos")
    labels, qa, grids = _p21_labels(tmp_path)
    qa = _a3_labels(labels)
    e2 = _e2x(tmp_path, images=[("e2:a", anc0["path"]), ("e2:b", pos["path"])])
    out = tmp_path / "train_a" / "index.json"
    with pytest.raises(ValueError, match="differ from their recorded sha256"):   # the anchor changed after the pool
        RF.build_p21a_index(p18, anchors, _base_audit(tmp_path, p18), labels, qa, grids, out, e2_exclude=e2,
                            known_ids=_known(tmp_path))
    anchors.unlink()
    RF.build_p21a_anchors(p18, {"a2": a2}, anchors)
    res = RF.build_p21a_index(p18, anchors, _base_audit(tmp_path, p18), labels, qa, grids, out, e2_exclude=e2,
                              known_ids=_known(tmp_path, ["v_on"]))
    idx = json.loads(out.read_text())
    lk = idx["p21"]["leak"]
    dropped = lk["dropped_ids"]["base_frames"]
    assert dropped[f"pos:{pos['id']}"] == "e2_phash" and set(dropped.values()) == {"e2_phash"}
    assert {k for k in dropped if k.startswith("anc:")} == {f"anc:{anc0['id']}"}
    assert lk["dropped_ids"]["yt_videos"]["v_on"] == "known_id"
    assert idx["p21a"]["anchors"]["dropped_e2"] == 1 and idx["p21a"]["anchors"]["kept"] == 4
    assert not any(f["kind"] == "anc" and f["id"] == anc0["id"] for f in idx["frames"])
    assert res["p21a"]["frames_kept"]["anc"] == 4


def test_the_p21kda_index_refuses_bad_inputs(tmp_path):
    _case(tmp_path)
    p18 = tmp_path / "p18" / "index.json"
    anchors = tmp_path / "train_a" / "anchors.json"
    RF.build_p21a_anchors(p18, {"a2": _anchors(tmp_path)["a2"]}, anchors)
    labels, qa, grids = _p21_labels(tmp_path)
    qa = _a3_labels(labels)
    out = tmp_path / "train_a" / "index.json"

    def build(audit=None, **kw):
        args = dict(e2_exclude=_e2x(tmp_path), known_ids=_known(tmp_path))
        a = kw.pop("anchors", anchors)
        q = kw.pop("qa", qa)
        return RF.build_p21a_index(kw.pop("p18", p18), a, audit or _base_audit(tmp_path, p18), labels, q, grids,
                                   kw.pop("out", out), **args)

    with pytest.raises(RF.P21GateError, match="chose p7A"):
        build(_base_audit(tmp_path, p18, aucs={"p18A": 0.7, "p7A": 0.5}, name="ba_p7a.json"))
    with pytest.raises(RF.P21GateError, match="no existing base mix passes"):
        build(_base_audit(tmp_path, p18, aucs={"p18A": 0.7, "p7A": 0.7}, name="ba_none.json"))
    bad_qa = _qa_log(tmp_path / "badqa", RP._sha256(labels), ((1, False),))
    with pytest.raises(RF.P21GateError, match="failed on these labels"):
        build(qa=bad_qa)
    other = tmp_path / "train_a" / "anchors_other.json"
    doc = json.loads(anchors.read_text())
    doc["p18_index"]["sha256"] = "0" * 64
    other.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="another p18 index"):
        build(anchors=other)
    (tmp_path / "b").mkdir()
    _res, _idx, args = _bprime_case(tmp_path / "b")
    with pytest.raises(ValueError, match="more than the p18 kinds"):
        build(p18=args[6])
    mask = next(f["mask"] for f in json.loads(p18.read_text())["frames"] if f["kind"] == "pos")
    keep = open(mask, "rb").read()
    import os
    os.remove(mask)                                            # a pos mask gone from disk: refused up front
    with pytest.raises(OSError, match="masks / alphas"):
        build()
    open(mask, "wb").write(keep)
    build()
    with pytest.raises(ValueError, match="more than the p18 kinds"):
        build(p18=out, out=tmp_path / "o2.json")


# --------------------------------------------------------------------------- #
# gates, audit
# --------------------------------------------------------------------------- #

def test_p21kda_gates_are_their_own_path(tmp_path):
    _res, _idx, out, inp = _p21a_case(tmp_path)
    with pytest.raises(RF.P21GateError, match="the p18 base's gates.*g7_r6c.json missing"):
        RF.p21a_gates(out)
    _gates(inp["p18"])
    with pytest.raises(RF.P21GateError, match=r"darkness_audit_p21a.json missing \(real_frames p21a audit\)"):
        RF.p21a_gates(out)
    _p21a_audit(out, tmp_path)
    res = RF.p21a_gates(out)
    assert res["index_sha256"] == RP._sha256(out) and res["mix"] == RF.P21A_MIX
    assert res["base_choice"]["chosen"] == BASE and res["p18"]["index_sha256"] == RP._sha256(inp["p18"])
    assert res["label_qa"]["rounds"] == [1] and res["darkness"][RF.P21A_MIX] == 0.5 and not res["darkness"]["enforced"]
    assert "bprime" not in res and "G7d" in res["rule"]       # no b' gate is consulted
    _p21a_audit(out, tmp_path, p18=0.57)                       # not the base audit's p18A draw
    with pytest.raises(RF.P21GateError, match="not the base audit's"):
        RF.p21a_gates(out)
    _p21a_audit(out, tmp_path, p18=0.75, mix=0.7, ok=False)     # enforced (p18A fails) and p21KDa fails it
    with pytest.raises(RF.P21GateError, match="darkness AUC of p21KDa"):
        RF.p21a_gates(out)
    _p21a_audit(out, tmp_path, shares=RF.P21_MIXES["p21KD"])
    with pytest.raises(RF.P21GateError, match="other shares"):
        RF.p21a_gates(out)
    _p21a_audit(out, tmp_path)
    RF.p21a_gates(out)
    inp["audit"].write_text(inp["audit"].read_text() + " ")    # the base choice changed after the index
    with pytest.raises(RF.P21GateError, match="changed since the index was built"):
        RF.p21a_gates(out)
    _base_audit(tmp_path, inp["p18"])
    RF.p21a_gates(out)
    e2 = tmp_path / "E2" / RF.E2_EXCLUDE_NAME
    keep = e2.read_text()
    e2.write_text(keep.replace('"youtube": []', '"youtube": ["new"]'))
    with pytest.raises(RF.P21GateError, match="E2_EXCLUDE.json is missing or changed"):
        RF.p21a_gates(out)
    e2.write_text(keep)
    _qa_log(inp["labels"].parent, RP._sha256(inp["labels"]), ((1, True), (2, False)))   # a later round failed
    with pytest.raises(RF.P21GateError, match=r"round\(s\) \[2\]"):
        RF.p21a_gates(out)
    _qa_log(inp["labels"].parent, RP._sha256(inp["labels"]), ((1, True),))
    (inp["labels"].parent / "qa" / "qa_r2.json").unlink()
    RF.p21a_gates(out)
    assert RF.main(["p21a", "gates", "--index", str(out)]) == 0
    # the other gate paths refuse a p21KDa index, and p21KDa's refuses theirs
    with pytest.raises(RF.BPrimeGateError, match="not a b' index"):
        RF.bprime_gates(out)
    with pytest.raises(RF.P21GateError, match="b' index .* is missing"):
        RF.p21_gates(out)
    with pytest.raises(RF.P21GateError, match="not a p21KDa index"):
        RF.p21a_gates(inp["p18"])
    _gates(inp["p18"], g7_hits=1)
    with pytest.raises(RF.P21GateError, match="G7 did not pass"):
        RF.p21a_gates(out)
    assert RF.main(["p21a", "gates", "--index", str(out)]) == 3


def test_p21kda_darkness_audit_record(tmp_path):
    _res, _idx, out, inp = _p21a_case(tmp_path)
    kept = _kept(tmp_path)
    doc = RF.p21a_darkness_audit_record(out, inp["p18"], kept, n=20, seed=3)
    f = out.parent / RF.P21A_GATE_FILES["audit"]
    assert json.loads(f.read_text()) == doc and doc["index_sha256"] == RP._sha256(out)
    assert set(doc["results"]) == {"p18A", RF.P21A_MIX} and doc["schema"] == "asg.p21a_darkness_audit/1"
    r = doc["results"][RF.P21A_MIX]
    assert r["length"] == RF.P21_DARKNESS_TILES and r["shares"] == RF.P21_MIXES[RF.P21A_MIX] and r["tiles"] == 20
    lo, hi = RF.DARKNESS_BAR
    assert doc["enforced"] == (not lo <= doc["results"]["p18A"]["darkness_auc"] <= hi)
    base = RF.p21a_base_audit(inp["p18"], kept, tmp_path / "real_base.json", n=20, seed=3)
    assert base["results"]["p18A"]["darkness_auc"] == doc["results"]["p18A"]["darkness_auc"]   # the same draw
    with pytest.raises(ValueError, match="not a p21KDa index"):
        RF.p21a_darkness_audit_record(inp["p18"], inp["p18"], kept)
    with pytest.raises(ValueError, match="not the p18 index"):
        RF.p21a_darkness_audit_record(out, inp["anchors"], kept)
    assert RF.main(["p21a", "audit", "--index", str(out), "--p18-index", str(inp["p18"]), "--kept", str(kept),
                    "--n", "20", "--seed", "3"]) == 0
    assert json.loads(f.read_text()) == doc


def test_p21a_index_cli(tmp_path):
    _case(tmp_path)
    p18 = tmp_path / "p18" / "index.json"
    anchors = tmp_path / "train_a" / "anchors.json"
    assert RF.main(["p21a", "anchors", "--p18-index", str(p18), "--a2-root", _anchors(tmp_path)["a2"]["root"],
                    "--out", str(anchors)]) == 0
    labels, qa, grids = _p21_labels(tmp_path)
    qa = _a3_labels(labels)
    common = ["--p18-index", str(p18), "--anchors", str(anchors), "--labels", str(labels), "--qa", str(qa), "--grids",
              str(grids), "--e2-exclude", str(_e2x(tmp_path)), "--known-ids", str(_known(tmp_path))]
    out = tmp_path / "cli" / "index.json"
    assert RF.main(["p21a", "index", *common, "--base-audit", str(_base_audit(tmp_path, p18)), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["p21a"]["anchors"]["kept"] == 5
    bad = _base_audit(tmp_path, p18, aucs={"p18A": 0.7, "p7A": 0.5}, name="bad.json")
    assert RF.main(["p21a", "index", *common, "--base-audit", str(bad), "--out", str(tmp_path / "x.json")]) == 3


# --------------------------------------------------------------------------- #
# the trainer, and the loss on A3's positive-only ytr tiles
# --------------------------------------------------------------------------- #

def test_distill_loss_on_positive_only_strict_tiles():
    """A3: a ytr tile holds 255 and ignore, no 0 pixel.  Its L_gt is the BCE toward 1 on its 255 pixels plus the
    batch-aggregated Dice (no soft clean target: there is no GT-0 pixel); the up-only KL takes its 255 pixels only;
    an ignore pixel gets no gradient; next to a clean tile the batch Dice counts the clean tile's false positives;
    a ytr tile cut with no 255 pixel adds nothing."""
    IGN = T.IGNORE_INDEX
    crit = T.DistillLoss(lam_anchor=1.0, lam_pos=0.5)
    y = torch.full((1, 1, 4, 4), IGN)
    y[0, 0, :2, :2] = 1.0
    g = torch.Generator().manual_seed(0)
    z = torch.randn((1, 1, 4, 4), generator=g).requires_grad_(True)
    u = torch.full((1, 1, 4, 4), 4.0)                          # the teacher fires everywhere (ignore pixels too)
    u[0, 0, 0, 0] = -4.0
    t = crit.terms(z, y, torch.tensor([T.GROUP_POS_STRICT]), u)
    v = y == 1.0
    bce = torch.nn.functional.binary_cross_entropy_with_logits(z[v], torch.ones(int(v.sum())))
    p = torch.sigmoid(z) * v
    dice = (2.0 * p.sum() + 1.0) / (p.sum() + v.sum() + 1.0)
    assert torch.isclose(t["gt"], 0.5 * bce + 0.5 * (1.0 - dice))
    kl = T.DistillLoss.kl(u.clamp(-9, 9), z.detach())
    sel = v & (torch.sigmoid(u) >= 0.5) & (z.detach() < u)
    assert bool(sel.any()) and torch.isclose(t["pos_kl"], kl[sel].mean())
    assert float(t["anchor_kl"]) == 0.0 and torch.isfinite(t["loss"])
    t["loss"].backward()
    assert torch.all(z.grad[~v] == 0) and torch.all(z.grad[v] != 0)   # ignore pixels: no gradient at all
    # next to a clean tile (GT 0, soft target min(p_t, 0.1)): the batch Dice counts that tile's probabilities
    y2 = torch.cat([y, torch.zeros_like(y)])
    z2 = torch.cat([z.detach(), torch.full_like(z.detach(), 2.0)])
    u2 = torch.cat([u, torch.full_like(u, -4.0)])
    both = crit.terms(z2, y2, torch.tensor([T.GROUP_POS_STRICT, T.GROUP_CLEAN]), u2)
    pc = torch.sigmoid(z2[1:])
    dice2 = (2.0 * p.sum() + 1.0) / (p.sum() + pc.sum() + v.sum() + 1.0)
    assert dice2 < dice and torch.isfinite(both["gt"])
    # a ytr tile with no 255 pixel (all ignore): nothing at all
    empty = crit.terms(z.detach(), torch.full_like(y, IGN), torch.tensor([T.GROUP_POS_STRICT]), u)
    assert float(empty["gt"]) == 0.0 and float(empty["pos_kl"]) == 0.0 and float(empty["loss"]) == 0.0
    plus = crit.terms(z2, torch.cat([torch.full_like(y, IGN), torch.zeros_like(y)]),
                      torch.tensor([T.GROUP_POS_STRICT, T.GROUP_CLEAN]), u2)
    alone = crit.terms(z2[1:], torch.zeros_like(y), torch.tensor([T.GROUP_CLEAN]), u2[1:])
    assert torch.isclose(plus["loss"], alone["loss"])


def test_the_design_schedule_is_the_default_for_p21kda():
    base = ["--dataset", "real_frames", "--real-index", "i", "--real-kept", "k", "--real-mix", "p21KDa"]
    a = T._build_arg_parser().parse_args(base)
    assert T.resolve_run_args(a) == T.RUN_DESIGN
    a = T._build_arg_parser().parse_args([*base, "--epochs", "9"])
    with pytest.raises(SystemExit, match="needs --override-design"):
        T.resolve_run_args(a)
    with pytest.raises(SystemExit, match="needs --distill-teacher"):
        T.main(base)


def test_train_unet_p21kda_arm(tmp_path, monkeypatch):
    """p21KDa: bpKD's objective, flags and selection on a p21KDa index; its own gates (never b' gates, never
    waived); test mode refuses a p21 candidate path; the checkpoint records the mix, the gates, the schedule and the
    allocation (anchors 0.20)."""
    _res, _idx, index, inp = _p21a_case(tmp_path)
    kept = _kept(tmp_path)
    monkeypatch.setattr(T, "get_device", lambda: torch.device("cpu"))
    teacher = _teacher(tmp_path)
    sha = RP._sha256(teacher)
    opts = {"index": str(index), "kept": str(kept), "mix": "p21KDa", "train": 5000, "val": 1000}
    kd = {"teacher": str(teacher), "teacher_sha": sha, "lam_anchor": 1.0, "lam_pos": 0.5, "tau_clean": 0.1,
          "hard_targets": False}
    with pytest.raises(RF.P21GateError, match="g7_r6c.json missing"):
        _run(T, tmp_path, opts, kd)
    _gates(inp["p18"])
    with pytest.raises(RF.P21GateError, match="darkness_audit_p21a.json missing"):
        _run(T, tmp_path, opts, kd)
    _p21a_audit(index, tmp_path)
    with pytest.raises(ValueError, match="p21KDa trains with"):
        _run(T, tmp_path, opts, {**kd, "hard_targets": True})
    with pytest.raises(ValueError, match="p21KDa trains with"):
        _run(T, tmp_path, opts, {**kd, "lam_anchor": 0.0})
    with pytest.raises(ValueError, match="refuses to write a b' candidate"):
        _run(T, tmp_path, opts, kd, out_path=tmp_path / "smoke_unet.candidate_p21KDa_s1337.pt")
    with pytest.raises(ValueError, match="shipped"):
        _run(T, tmp_path, opts, kd, bprime_test_mode=False)
    with pytest.raises(RF.BPrimeGateError, match="not a b' index"):    # bpKD on a p21KDa index: refused
        _run(T, tmp_path, {**opts, "mix": "bpKD"}, kd)
    with pytest.raises(RF.P21GateError, match="b' index"):            # p21KD on it: refused
        _run(T, tmp_path, {**opts, "mix": "p21KD"}, kd)
    summary = _run(T, tmp_path, opts, kd, epochs=1)
    man = torch.load(str(tmp_path / "cand.pt"), map_location="cpu", weights_only=False)["dataset_manifest"]
    tr = man["train"]
    assert tr["mix"] == "p21KDa" and tr["mix_shares"] == RF.P21_MIXES["p21KDa"]
    assert tr["bprime"]["design"] == "p21/P21_PLAN.md" and tr["bprime"]["mix"] == "p21KDa"
    gates = tr["bprime"]["gates"]
    assert gates["index_sha256"] == RP._sha256(index) and gates["base_choice"]["chosen"] == BASE
    assert gates["darkness"]["p21KDa"] == 0.5 and "bprime" not in gates
    assert tr["bprime"]["run_design"]["design"] == T.RUN_DESIGN
    assert tr["alloc"]["anc"] == 8 and sum(tr["alloc"].values()) == 40 and tr["p21a"]["base_mix"] == BASE
    assert "anc" not in man["val"]["alloc"] and "ytr" in man["val"]["alloc"]
    assert man["distill"]["mix"] == "p21KDa" and len(summary["history"]) == 1
    assert summary["history"][0]["groups"]["ANC"] == 8


def test_weight_avg_bn_stream_takes_p21kda(tmp_path):
    """weight_avg's BN re-estimation draws p21KDa's training stream (anchors included, groups returned)."""
    from mlcore.training import weight_avg as WA

    _res, _idx, index, _inp = _p21a_case(tmp_path)
    loader = WA.build_bn_loader(index, _kept(tmp_path), "p21KDa", 3, 20261217, batch_size=4)
    ds = loader.dataset
    assert ds.shares == pytest.approx(RF.P21_MIXES["p21KDa"]) and len(ds) == 12 and ds.return_group
    batches = list(loader)
    assert len(batches) == 3 and all(len(b) == 3 and tuple(b[0].shape) == (4, 3, 256, 256) for b in batches)

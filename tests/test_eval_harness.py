"""
The evaluation harnesses a fine-tuned segmenter is accepted or rejected on.

``mlcore.training.eval_clips`` / ``eval_placebo`` / ``eval_povsseg`` are ports
of the scripts that produced the shipped model's published figures (5/18 smoky
caught, 4/20 clean and 3/8 busy-traffic false alarms; placebo vertical-down AUC
0.8203; PoVSSeg macro block-16 IoU 0.0457).  The full reproduction runs on the
real corpus and is recorded in the fine-tune report; these tests pin the parts
that must not silently change:

* the clip harness takes its rules from the live product, not a copy;
* the holdout groups are the published ones (18 / 20 / 8 / 12 clips);
* the statistics are the published estimators (resampling unit, seeds);
* the placebo windows are disjoint from the exhaust window;
* a PoVSSeg fold model can never be scored on images it trained on.

CPU only, no corpus, no network.
"""
import json
from itertools import product as cartesian

import numpy as np
import pytest
import torch

from mlcore import pipeline as P
from mlcore.config import MLConfig
from mlcore.model import SmokeUNet
from mlcore.training import eval_clips as EC
from mlcore.training import eval_placebo as EP
from mlcore.training import eval_povsseg as EV
from mlcore.training import eval_stats as ES
from mlcore.training import finetune_data as FD


@pytest.fixture(scope="module")
def splits():
    if not FD.DEFAULT_SPLITS_PATH.is_file():
        pytest.skip("finetune_splits.json not built")
    return FD.load_splits(FD.DEFAULT_SPLITS_PATH)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #

def test_auc_equals_pairwise_definition_with_ties():
    rng = np.random.default_rng(0)
    e = rng.integers(0, 4, 30).astype(float)
    p = rng.integers(0, 4, 25).astype(float)
    brute = np.mean([(a > b) + 0.5 * (a == b) for a, b in cartesian(e, p)])
    assert ES.auc(e, p) == pytest.approx(brute)


def test_source_bootstrap_resamples_whole_sources():
    # Two sources: one always alarms, one never.  Resampling sources (not
    # clips) can only produce 0, 0.5 or 1 for a two-source group.
    src = np.array(["a", "a", "a", "b"])
    alarms = {"m": np.array([True, True, True, False])}
    out = ES.source_bootstrap({"g": np.ones(4, bool)}, src, alarms, nb=400)
    lo, hi = out["g"]["m"]["ci"]
    assert out["g"]["m"]["n"] == "3/4" and out["g"]["m"]["sources"] == 2
    assert {lo, hi} <= {0.0, 0.5, 0.75, 1.0}
    again = ES.source_bootstrap({"g": np.ones(4, bool)}, src, alarms, nb=400)
    assert again == out  # fixed seed: reproducible


def test_sign_test_and_paired_delta():
    assert ES.sign_test([0.1] * 10)[0] < 0.01
    assert ES.sign_test([0.0] * 5)[0] == 1.0
    src = np.array(["a", "b", "c"])
    same = {"ref": np.array([1, 0, 1], bool), "cand": np.array([1, 0, 1], bool)}
    cell = ES.source_bootstrap({"g": np.ones(3, bool)}, src, same, reference="ref", nb=200)["g"]["cand"]
    assert cell["delta_ci"] == [0.0, 0.0]


# --------------------------------------------------------------------------- #
# Clip harness
# --------------------------------------------------------------------------- #

def test_holdout_groups_are_the_published_ones(splits):
    items = EC.clip_items(splits, "holdout")
    assert len(items) == 39 and [c["id"] for c in items] == sorted(c["id"] for c in items)
    kinds = [c["kind"] for c in items]
    assert sum(c["label"] == "pos" for c in items) == 18
    assert kinds.count("traffic") == 8 and kinds.count("closeup") == 12 and kinds.count("hard") == 1
    assert len(splits["eval_clips"]) == 124


def test_product_config_is_the_product_default_but_the_segmenter():
    cfg = EC.product_config("cand.pt", device="cpu")
    ref = MLConfig().validate()
    for k, v in ref.to_dict().items():
        if k not in EC.OVERRIDDEN_FIELDS:  # segmenter, device, and plate OCR (irrelevant to smoke)
            assert getattr(cfg, k) == v, k
    if hasattr(cfg, "plate_enabled"):
        assert cfg.plate_enabled is False
    assert cfg.segmenter_weights == "cand.pt"


def test_rules_are_read_live_from_the_product(monkeypatch):
    rules = EC.product_rules()
    assert rules["SMOKE_BLOB_FLOOR_PIXELS"] == P.SMOKE_BLOB_FLOOR_PIXELS
    assert rules["MIN_SMOKE_TRACK_HITS"] == P.MIN_SMOKE_TRACK_HITS
    monkeypatch.setattr(P, "MIN_SMOKE_TRACK_HITS", P.MIN_SMOKE_TRACK_HITS + 1)
    assert EC.product_rules()["MIN_SMOKE_TRACK_HITS"] == P.MIN_SMOKE_TRACK_HITS  # no private copy


def _results(splits, smoky, clean_traffic, clean_closeup, rules=None):
    """Synthetic per-clip results with the given alarm counts per group."""
    items = EC.clip_items(splits, "holdout")
    left = {"pos": smoky, "traffic": clean_traffic, "closeup": clean_closeup}
    out = {}
    for c in items:
        key = "pos" if c["label"] == "pos" else c["kind"]
        alarm = left.get(key, 0) > 0
        if alarm:
            left[key] -= 1
        out[c["id"]] = {"alarm": alarm}
    return {"rules": rules or EC.product_rules(), "items": out}


def test_score_counts_and_parity(splits):
    shipped = _results(splits, 5, 3, 1)
    res = EC.score({"shipped": shipped}, splits)
    assert EC.parity_errors(res, "shipped") == []
    assert res["table"]["smoky"]["shipped"]["n"] == "5/18"
    assert res["table"]["clean"]["shipped"]["n"] == "4/20"
    assert res["table"]["traffic"]["shipped"]["n"] == "3/8"
    off = EC.score({"shipped": _results(splits, 6, 3, 1)}, splits)
    assert EC.parity_errors(off, "shipped") == ["smoky: got 6/18, published 5/18"]


def test_gate_a_and_paired_delta(splits):
    res = EC.score({"shipped": _results(splits, 5, 3, 1), "cand": _results(splits, 7, 3, 1),
                    "worse": _results(splits, 9, 4, 1)}, splits, reference="shipped")
    assert res["gate_a"]["cand"]["pass"] is True
    assert res["gate_a"]["worse"]["pass"] is False  # one more busy-traffic false alarm
    assert res["table"]["smoky"]["cand"]["delta_vs_shipped"] == pytest.approx(2 / 18)


def test_score_refuses_mixed_rules_and_missing_clips(splits):
    a = _results(splits, 5, 3, 1)
    b = _results(splits, 5, 3, 1, rules={**EC.product_rules(), "MIN_SMOKE_TRACK_HITS": 99})
    with pytest.raises(ValueError):
        EC.score({"a": a, "b": b}, splits)
    a["items"].popitem()
    with pytest.raises(ValueError):
        EC.score({"a": a}, splits)


def test_run_uses_the_product_pipeline_and_resumes(tmp_path, monkeypatch, splits):
    calls = []

    def fake_analyze(path, out_dir, cfg):
        calls.append((path, cfg.segmenter_weights))
        return {"total_smoke": 1 if "pos" in path else 0, "total_vehicles": 2, "frames_processed": 30,
                "segmenter_mode": "unet", "overall_severity": "low",
                "smoke_persistence": {"applied": True, "tracked_vehicles": 2, "confirmed_vehicles": 1}}

    monkeypatch.setattr(EC, "analyze_media", fake_analyze)
    w = tmp_path / "w.pt"
    w.write_bytes(b"weights")
    items = EC.clip_items(splits, "holdout")[:3]
    out = tmp_path / "r.json"
    EC.run(w, items, tmp_path, out, "x")
    assert len(calls) == 3 and all(c[1] == str(w) for c in calls)
    EC.run(w, items, tmp_path, out, "x")  # resume: nothing re-analysed
    assert len(calls) == 3
    saved = json.loads(out.read_text())
    assert saved["weights_sha256"] == FD.sha256_file(w) and len(saved["items"]) == 3

    monkeypatch.setattr(EC, "analyze_media", lambda *a, **k: {**fake_analyze(*a, **k), "segmenter_mode": "classical"})
    with pytest.raises(RuntimeError):  # a checkpoint that failed to load must not score as "no smoke"
        EC.run(w, EC.clip_items(splits, "holdout")[3:4], tmp_path, tmp_path / "r2.json", "x")


# --------------------------------------------------------------------------- #
# Placebo
# --------------------------------------------------------------------------- #

def test_placebo_windows_never_overlap_the_exhaust_window():
    shape = (480, 854)
    roi = {"x": 300, "y": 200, "w": 160, "h": 60}
    down, ok = EP.vertical_placebo(roi, shape, "D")
    assert ok["ok"] and down["y"] == roi["y"] + roi["h"] and down["h"] == roi["h"]
    _, ok_edge = EP.vertical_placebo({"x": 0, "y": 440, "w": 100, "h": 60}, shape, "D")
    assert not ok_edge["ok"]
    lat, ok_l = EP.lateral_placebo({"x": 330, "y": 150, "w": 100, "h": 80}, roi, shape)
    assert ok_l["ok"] and (lat["x"] >= roi["x"] + roi["w"] or lat["x"] + lat["w"] <= roi["x"])


def test_placebo_summary_and_subsets():
    rng = np.random.default_rng(1)
    rows = []
    for c in range(10):
        for _ in range(5):
            rows.append({"clip": f"c{c}", "source": "src_ia_smoketypes" if c < 2 else f"s{c}",
                         "selflab_touched": c == 9, "pld_ok": True, "plu_ok": False, "pl2_ok": False,
                         "squash_area__e": float(rng.uniform(0.3, 1.0)), "squash_area__pd": 0.0,
                         "squash_mean__e": 0.5, "squash_mean__pd": 0.1})
    clean = EP.select(rows, "source_clean", ["src_ia_smoketypes"])
    assert {r["clip"] for r in clean} == {f"c{c}" for c in range(2, 10)}
    assert {r["clip"] for r in EP.select(rows, "untouched")} == {f"c{c}" for c in range(9)}
    s = EP.summarise(clean, boot=300)
    cell = s["cells"]["pd|squash|area"]
    assert cell["auc"] == 1.0 and cell["n"] == 40 and cell["clips"] == 8
    assert s["pass"] is True


# --------------------------------------------------------------------------- #
# PoVSSeg
# --------------------------------------------------------------------------- #

def test_tiles_cover_the_image_and_blocks_pool():
    cells, t = EV.grid(1080, 1920, 0.25)
    cover = np.zeros((1080, 1920), bool)
    for y, x in cells:
        cover[y:y + t, x:x + t] = True
    assert cover.all()
    m = np.zeros((33, 33), bool)
    m[32, 32] = True
    assert EV.blockify(m).shape == (3, 3) and EV.blockify(m)[2, 2]
    assert EV.block_max(np.eye(16, dtype=np.float32)).max() == 1.0


def test_threshold_is_cross_fitted():
    # Fold 0's own best threshold is 0.9; the other folds' is 0.5.  Fold 0 must
    # be scored at the threshold the OTHER folds chose.
    def row(fold, sid, val):
        return {"sid": str(sid), "fold": fold, "pb960": np.array([[val]], np.float16), "gb960": np.array([[True]]),
                "pb": np.array([[val]], np.float16), "gb": np.array([[True]])}
    rows = [row(0, 0, 0.92)] + [row(k, 10 + k, 0.55) for k in range(1, 5)]
    rows += [{**row(k, 20 + k, 0.45), "gb960": np.array([[False]]), "gb": np.array([[False]])} for k in range(1, 5)]
    per, ts = EV.crossfit(rows, "960")
    assert ts[0] <= 0.55  # chosen on folds 1-4, not on fold 0's own image
    assert all(0 <= v <= 1 for v in per.values())


def test_cv_refuses_a_model_that_saw_its_test_fold(tmp_path, splits):
    test0 = FD.povsseg_ids(splits, 0, "test")
    m = SmokeUNet(base=4)
    for k in range(5):
        train = FD.povsseg_ids(splits, k, "train")
        if k == 0:
            train = train + test0[:1]  # leaked
        torch.save({"state_dict": m.state_dict(), "arch": "SmokeUNet", "base": 4,
                    "dataset_manifest": {"finetune": {"real": {"fold": str(k), "povsseg_train_ids": train,
                                                               "povsseg_innerval_ids": []}}}},
                   tmp_path / f"c_f{k}.pt")
    with pytest.raises(ValueError):
        EV.cv_jobs(str(tmp_path / "c_f{fold}.pt"), splits)


def test_rows_round_trip_without_pickle(tmp_path):
    rows = [{"sid": "26", "fold": 2, "frac": 0.1, "checkpoint": "x", "pb": np.zeros((2, 3), np.float16),
             "gb": np.zeros((2, 3), bool), "pb960": np.ones((1, 1), np.float16), "gb960": np.ones((1, 1), bool)}]
    EV.save_rows(rows, tmp_path / "r.npz")
    back = EV.load_rows(tmp_path / "r.npz")
    assert back[0]["sid"] == "26" and back[0]["pb"].shape == (2, 3) and bool(back[0]["gb960"][0, 0])



# --------------------------------------------------------------------------- #
# Review fix wave
# --------------------------------------------------------------------------- #

def test_ncc_audit_flags_an_identical_frame(tmp_path):
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    other = rng.integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    for name, im in (("train.png", img), ("same.png", img), ("other.png", other)):
        import cv2
        cv2.imwrite(str(tmp_path / name), im)
    res = FD.ncc_audit({"t": tmp_path / "train.png"},
                       {"same": tmp_path / "same.png", "other": tmp_path / "other.png"})
    assert res["flagged"] == ["same"]


def test_audit_fails_loudly_on_missing_media(tmp_path):
    from mlcore.training import finetune_unet as FT
    splits = {
        "schema": FD.SPLITS_SCHEMA,
        "data_roots": {"povsseg": "p", "realvid": "r"},
        "povsseg": {"images": []}, "realvid": {"frames": []},
        "eval_exclusion": {"allowed_sources": [], "forbidden_sources": {}, "mlop_holdout_clips": []},
        "eval_clips": [{"id": "x", "clip": "x", "source": "s", "path": "datasets/clips/x.mp4",
                        "label": "neg", "kind": "traffic", "split": "holdout"}],
        "placebo_clips": [],
    }
    path = tmp_path / "s.json"
    path.write_text(json.dumps(splits))
    with pytest.raises(FT.AuditMediaMissing, match="1 audit media missing"):
        FT.run_audit(path, tmp_path, tmp_path / "out.json", backend_root=tmp_path)
    assert FT.main(["audit", "--splits", str(path), "--data-root", str(tmp_path),
                    "--out", str(tmp_path / "o.json")]) == 4


def test_povsseg_single_excludes_what_the_checkpoint_trained_on(tmp_path, splits):
    m = SmokeUNet(base=4)
    plain = tmp_path / "plain.pt"
    torch.save({"state_dict": m.state_dict(), "arch": "SmokeUNet", "base": 4}, plain)
    _, ids, excluded = EV.single_job(plain, splits)
    assert len(ids) == 150 and excluded == 0  # never trained on PoVSSeg: all 150
    train = FD.povsseg_ids(splits, "all", "train")
    inner = FD.povsseg_ids(splits, "all", "innerval")
    tuned = tmp_path / "tuned.pt"
    torch.save({"state_dict": m.state_dict(), "arch": "SmokeUNet", "base": 4,
                "dataset_manifest": {"finetune": {"real": {"fold": "all", "povsseg_train_ids": train,
                                                           "povsseg_innerval_ids": inner}}}}, tuned)
    with pytest.raises(ValueError):  # --fold all saw every image: nothing honest to score
        EV.single_job(tuned, splits)
    fold0 = tmp_path / "f0.pt"
    torch.save({"state_dict": m.state_dict(), "arch": "SmokeUNet", "base": 4,
                "dataset_manifest": {"finetune": {"real": {"fold": "0",
                    "povsseg_train_ids": FD.povsseg_ids(splits, 0, "train"),
                    "povsseg_innerval_ids": FD.povsseg_ids(splits, 0, "innerval")}}}}, fold0)
    _, ids0, excluded0 = EV.single_job(fold0, splits)
    assert set(ids0) == set(FD.povsseg_ids(splits, 0, "test")) and excluded0 == 120


def test_delta_is_printed_for_any_reference_position(splits, capsys):
    res = EC.score({"cand": _results(splits, 7, 3, 1), "shipped": _results(splits, 5, 3, 1)},
                   splits, reference="shipped")
    EC._print_table(res, "shipped")
    out = capsys.readouterr().out
    assert "d[" in out.splitlines()[1]  # the candidate column (first) carries the delta


def test_expect_published_requires_the_published_subset(tmp_path):
    with pytest.raises(SystemExit):
        EP.main(["score", "--rows", str(tmp_path / "missing.json"), "--subset", "source_clean",
                 "--expect-published", "shipped"])

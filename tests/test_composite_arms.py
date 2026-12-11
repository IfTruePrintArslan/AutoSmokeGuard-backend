"""
Round 4g P3n (ruling 67): the two label arms of one render, and training on one of them.

* ``CompositeGenerator(dual_labels=True)`` gives both arms' masks of every tile (``meta["arm_masks"]``), equal to
  what a generator of each single variant gives for the same seed and index -- identical images, flipped together;
  a negative is all background in both;
* ``composite_render --arms S,R`` writes ``masks_S/`` and ``masks_R/`` beside one ``tiles/`` (no ``masks/``), equal
  to the two single-variant renders; one render directory holds one arm setting;
* ``train_unet``'s ``ShardTiles(arm=...)`` reads its arm's masks (ignore band decoded) and refuses a render without
  that arm; ``EpochSample`` draws N tiles per epoch without replacement, a function of (seed, epoch);
* a ``composite_shards`` run trains on one arm with a per-epoch draw and records both in its manifest.
"""
import json

import cv2
import numpy as np
import pytest
import torch

from mlcore.training import composite_dataset as C
from mlcore.training import composite_render as R
from mlcore.training import train_unet as T

from .test_composite_dataset import TILE, _gen, _lenient_core, cache, corpus  # noqa: F401  (fixtures)


def test_dual_labels_are_the_single_variants_masks_of_one_tile(cache, corpus, monkeypatch):  # noqa: F811
    _lenient_core(monkeypatch)
    dual = _gen(cache, corpus, negative_fraction=0.3, dual_labels=True)
    single = {v: _gen(cache, corpus, negative_fraction=0.3, label_variant=v) for v in C.LABEL_VARIANTS}
    seen = {"positive": 0, "negative": 0}
    for i in range(10):
        rd = dual.sample(i, fallback="none")
        rs = {v: g.sample(i, fallback="none") for v, g in single.items()}
        assert (rd is None) == (rs["S"] is None) == (rs["R"] is None)
        if rd is None:
            continue
        img, mask, meta = rd
        assert set(meta["arm_masks"]) == set(C.LABEL_VARIANTS)
        assert np.array_equal(meta["arm_masks"][dual.label_variant], mask)
        for v in C.LABEL_VARIANTS:
            assert np.array_equal(rs[v][0], img)                       # one render: the same image
            assert np.array_equal(rs[v][1], meta["arm_masks"][v])     # each arm's mask is that variant's
            cov = meta["arm_coverage"][v]
            assert cov == [round(float((rs[v][1] == C.MASK_SMOKE).mean()), 5),
                           round(float((rs[v][1] == C.MASK_IGNORE).mean()), 5)]
        if meta["label"] == "negative":
            assert all(not m.any() for m in meta["arm_masks"].values())
        else:
            assert meta["label_modes"]["R"] == "core"                 # ruling 67: R keeps its core at every upscale
            s, r = meta["arm_masks"]["S"], meta["arm_masks"]["R"]
            assert not ((s == C.MASK_SMOKE) & (r != C.MASK_SMOKE)).any() and np.array_equal(s == 0, r == 0)
        seen[meta["label"]] += 1
    assert seen["positive"] >= 2 and seen["negative"] >= 1
    plain = _gen(cache, corpus, negative_fraction=0.0)
    res = next(r for r in (plain.sample(i, fallback="reserve") for i in range(8)) if r is not None)
    assert "arm_masks" not in res[2]                                    # opt-in only


def test_a_dual_arm_render_equals_the_two_single_variant_renders(cache, corpus, tmp_path, monkeypatch):  # noqa: F811
    _lenient_core(monkeypatch)
    kw = dict(n=6, workers=1, data_root=corpus, size=TILE, shard_size=4, frame_cap=False)
    dual, s_out, r_out = tmp_path / "dual", tmp_path / "s", tmp_path / "r"
    R.render(cache, "train", 21, dual, arms="S,R", **kw)
    R.render(cache, "train", 21, s_out, label_variant="S", **kw)
    R.render(cache, "train", 21, r_out, label_variant="R", **kw)
    spec = json.loads((dual / R.MANIFEST).read_text())["spec"]
    assert spec["arms"] == ["S", "R"] and json.loads((s_out / R.MANIFEST).read_text())["spec"]["arms"] is None
    assert not list(dual.glob("shard_*/masks/*.png"))
    rows, rows_s, rows_r = R.read_rows(dual), R.read_rows(s_out), R.read_rows(r_out)
    done = [i for i, r in rows.items() if not r.get("skipped")]
    assert done and set(done) == {i for i, r in rows_s.items() if not r.get("skipped")}
    for i in done:
        r = rows[i]
        assert set(r["masks"]) == {"S", "R"} and r["mask"] == r["masks"][C.LABEL_VARIANT]
        tile = cv2.imread(str(dual / r["tile"]))
        assert np.array_equal(tile, cv2.imread(str(s_out / rows_s[i]["tile"])))
        for arm, single, srows in (("S", s_out, rows_s), ("R", r_out, rows_r)):
            got = cv2.imread(str(dual / r["masks"][arm]), cv2.IMREAD_GRAYSCALE)
            assert got is not None and np.array_equal(got, cv2.imread(str(single / srows[i]["mask"]),
                                                                       cv2.IMREAD_GRAYSCALE))
        if r["kind"] == "positive":
            assert set(r["meta"]["label_modes"]) == {"S", "R"} and set(r["meta"]["arm_coverage"]) == {"S", "R"}
    # resumable: a lost arm mask is rendered again, the rest is not
    victim = done[0]
    (dual / rows[victim]["masks"]["S"]).unlink()
    run = R.render(cache, "train", 21, dual, arms="S,R", **kw)
    assert run["rendered"] + run["skipped"] == 1 and (dual / rows[victim]["masks"]["S"]).is_file()
    with pytest.raises(SystemExit):                       # one directory, one arm setting
        R.render(cache, "train", 21, dual, **kw)
    for bad in ("S", "S,S", "S,R,X"):
        with pytest.raises(ValueError):
            R.parse_arms(bad)
    assert R.parse_arms("R,S") == ("S", "R") and R.parse_arms(None) == ()


def test_shard_tiles_read_one_arm_and_epoch_sample_draws_without_replacement(cache, corpus, tmp_path,  # noqa: F811
                                                                            monkeypatch):
    _lenient_core(monkeypatch)
    kw = dict(n=8, workers=1, data_root=corpus, size=TILE, shard_size=4, frame_cap=False)
    dual, single = tmp_path / "dual", tmp_path / "single"
    R.render(cache, "train", 22, dual, arms="S,R", **kw)
    R.render(cache, "train", 22, single, label_variant="R", **kw)
    with pytest.raises(FileNotFoundError):
        T.ShardTiles(dual)                                    # a dual render has no masks/: an arm must be chosen
    with pytest.raises(ValueError):
        T.ShardTiles(single, arm="S")                         # a single-variant render holds no arm
    rows = R.read_rows(dual)
    for arm in ("S", "R"):
        ds = T.ShardTiles(dual, arm=arm)
        assert ds.manifest()["arm"] == arm and len(ds) == sum(1 for r in rows.values() if not r.get("skipped"))
        for k, name in enumerate(ds.names):
            shard, stem = name.split("/")
            row = rows[int(stem)]
            want = cv2.imread(str(dual / row["masks"][arm]), cv2.IMREAD_GRAYSCALE)
            _img, mask = ds._read(k)
            assert np.array_equal(mask, want)
            _x, y = ds[k]
            assert torch.equal(y[0] == T.IGNORE_INDEX, torch.from_numpy(want == T.MASK_IGNORE))
            assert torch.equal(y[0] == 1.0, torch.from_numpy(want == 255))
    base = T.ShardTiles(dual, arm="R")
    with pytest.raises(ValueError):
        T.EpochSample(base, len(base) + 1, 0)
    es = T.EpochSample(base, 3, seed=5)
    orders = {}
    for epoch in (1, 2, 1):
        es.set_epoch(epoch)
        got = [es._order[i] for i in range(len(es))]
        assert len(es) == 3 and len(set(got)) == 3 and all(0 <= g < len(base) for g in got)
        orders.setdefault(epoch, got)
        assert orders[epoch] == got                           # a function of (seed, epoch)
    assert any(not np.array_equal(es.order(e), es.order(1)) for e in range(2, 12))
    assert np.array_equal(T.EpochSample(base, 3, seed=5).order(4), es.order(4))


def test_composite_shards_trains_on_one_arm_with_a_per_epoch_draw(cache, corpus, tmp_path, monkeypatch):  # noqa: F811
    _lenient_core(monkeypatch)
    shards = tmp_path / "pre"
    kw = dict(workers=1, data_root=corpus, size=TILE, shard_size=8, frame_cap=False, arms="S,R")
    R.render(cache, "train", 23, shards / "train", n=10, **kw)
    R.render(cache, "val", 24, shards / "val", n=4, **kw)
    out = tmp_path / "models" / "smoke_unet.candidate_toy.pt"
    summary = T.train(out_path=out, epochs=1, batch_size=4, base=4, seed=3, data_source="composite_shards",
                      composite={"shards": str(shards), "arm": "S", "train_per_epoch": 5}, select="val_loss",
                      patience=10)
    assert summary["train_tiles_per_epoch"] == 5 and out.is_file()
    blob = torch.load(str(out), map_location="cpu", weights_only=False)
    man = blob["dataset_manifest"]
    assert man["train"]["arm"] == "S" and man["val"]["arm"] == "S" and man["train"]["mask_dir"] == "masks_S"
    assert man["train"]["per_epoch"]["tiles"] == 5
    with pytest.raises(SystemExit):
        T.main(["--dataset", "synth", "--mask-arm", "S", "--epochs", "1"])


def test_the_prerender_renders_both_arms_from_disjoint_splits_and_records_its_identity(cache, corpus, tmp_path,  # noqa: F811
                                                                                      monkeypatch):
    from mlcore.training import composite_prerender as P
    _lenient_core(monkeypatch)
    out = tmp_path / "pre"
    # the fixture's val split is 2 small videos; val is rendered without the frame cap (train with it)
    man = P.prerender(cache, out, n_train=6, n_val=2, seed=31, val_seed=32, workers=1, data_root=corpus,
                      min_free_gb=0.0, shard_size=8)
    assert man["complete"], json.dumps({k: man.get(k) for k in ("stopped", "disjoint", "train", "val")})[:3000]
    assert man["disjoint"]["disjoint"] and man["arms"] == ["S", "R"]
    assert man["train"]["counts"]["tiles"] == 6 and man["val"]["counts"]["tiles"] == 2
    assert man["train"]["spec"]["split"] == "train" and man["val"]["spec"]["split"] == "val"
    assert man["train"]["spec"]["frame_cap"] is True and man["val"]["spec"]["frame_cap"] is False
    assert man["val"]["counts"]["positive_frames"] >= 1 and 0 < man["val"]["counts"]["max_frame_share"] <= 1
    assert man["train"]["spec"]["arms"] == ["S", "R"] and man["throughput"]["hours_per_30k"] > 0
    code = man["identity"]["code"]
    assert code["generator_version"] == C.GENERATOR_VERSION and "composite_dataset.py" in code["files_sha256"]
    assert "backgrounds.jsonl" in man["identity"]["cache"]["files_sha256"]
    assert P.quotas(30000) == (19800, 10200)
    for split in ("train", "val"):
        assert T.ShardTiles(out / split, arm="S").names == T.ShardTiles(out / split, arm="R").names
    again = P.prerender(cache, out, n_train=6, n_val=2, seed=31, val_seed=32, workers=1, data_root=corpus,
                        min_free_gb=0.0, shard_size=8)                 # resumes: nothing left to render
    assert again["complete"] and all(r["rendered"] == 0 for r in again["runs"]["train"][1:])
    with pytest.raises(SystemExit):
        P.prerender(cache, out, n_train=7, n_val=2, seed=31, val_seed=32, workers=1, data_root=corpus,
                    min_free_gb=0.0, shard_size=8)
    ok = P.check(out)                                                   # run_p6.sh's guard
    assert ok["tiles"] == {"train": 6, "val": 2} and ok["generator_version"] == C.GENERATOR_VERSION
    assert P.main(["check", str(out)]) == 0
    victim = next(r for r in R.read_rows(out / "val").values() if not r.get("skipped"))
    (out / "val" / victim["masks"]["R"]).unlink()
    with pytest.raises(ValueError, match="missing"):
        P.check(out)
    assert P.main(["check", str(out)]) == 1

"""
Fine-tuning the shipped SmokeUNet: sampler, splits, init, manifest, safety.

``mlcore.training.finetune_unet`` exists to adapt the shipped segmenter to real
smoke without losing what makes it the only model that passes the placebo
control.  These tests pin the properties that keep such a run honest:

* every batch really is the requested synthetic/real mix, and every synthetic
  tile is still seen exactly once per epoch (the curriculum is not diluted);
* PoVSSeg folds and real-video source splits are disjoint and deterministic,
  and nothing from the evaluation corpus can reach a training batch;
* the run starts from the base weights, not a fresh initialisation;
* the candidate records where it came from, loads in the product's own
  segmenter (``weights_only=True``), and the live ``smoke_unet.pt`` is never
  written.

Everything runs on CPU with tiny generated tensors in a few seconds -- no
corpus, no GPU.  The two committed-manifest tests read only
``finetune_splits.json`` (no pixels).
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from PIL import Image

from mlcore.config import DEFAULT_SEGMENTER_WEIGHTS, MLConfig
from mlcore.model import SmokeUNet
from mlcore.segmenter import SmokeSegmenter
from mlcore.training import finetune_data as FD
from mlcore.training import finetune_unet as FT

TILE = 64  # SmokeUNet needs sides divisible by 16; 64 keeps CPU time trivial


# --------------------------------------------------------------------------- #
# Fixtures: a tiny synthetic set, a tiny real corpus, a tiny base checkpoint
# --------------------------------------------------------------------------- #

def _tile(rng, positive):
    img = rng.integers(40, 200, size=(TILE, TILE, 3), dtype=np.uint8)
    mask = np.zeros((TILE, TILE), np.uint8)
    if positive:
        y, x = rng.integers(8, 32, size=2)
        mask[y:y + 20, x:x + 24] = 255
        img[mask > 0] = 230
    return img, mask


@pytest.fixture
def synth_root(tmp_path):
    root = tmp_path / "smoke_synth"
    rng = np.random.default_rng(0)
    kinds = ["cast_shadow", "dust", "plain"]
    manifest = {"name": "smoke_synth", "generator_version": "test", "seed": 1, "tile_size": TILE}
    for split, n in (("train", 12), ("val", 6)):
        (root / split / "images").mkdir(parents=True)
        (root / split / "masks").mkdir(parents=True)
        index = []
        for i in range(n):
            pos = i % 2 == 0
            img, mask = _tile(rng, pos)
            name = f"{i:06d}.png"
            cv2.imwrite(str(root / split / "images" / name), img)
            cv2.imwrite(str(root / split / "masks" / name), mask)
            rec = {"file": name, "label": "positive" if pos else "negative"}
            if not pos:
                rec["negative_kind"] = kinds[i % 3]
            index.append(rec)
        (root / split / "index.json").write_text(json.dumps(index))
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


@pytest.fixture
def base_ckpt(tmp_path, synth_root):
    torch.manual_seed(7)
    model = SmokeUNet(base=4)
    path = tmp_path / "base.pt"
    torch.save({
        "state_dict": model.state_dict(), "arch": "SmokeUNet", "base": 4, "input_size": TILE,
        "params": model.count_parameters(), "epoch": 1, "trained_at": "test",
        "dataset_manifest": json.loads((synth_root / "manifest.json").read_text()),
    }, path)
    return path


def _frame_with_plume(rng, h=120, w=200):
    img = rng.integers(60, 160, size=(h, w, 3), dtype=np.uint8)
    mask = np.zeros((h, w), np.uint8)
    mask[60:90, 80:130] = 1
    img[mask > 0] = 215
    return img, mask


@pytest.fixture
def real_root(tmp_path):
    """A miniature corpus with the real layout and a matching split manifest."""
    root = tmp_path / "assets"
    pov = root / FD.POVSSEG_SUBDIR
    rv = root / FD.REALVID_SUBDIR
    for d in (pov / "image", pov / "lable", rv / "images", rv / "masks"):
        d.mkdir(parents=True)
    rng = np.random.default_rng(1)
    images = []
    for i in range(10):
        sid = str(100 + i)
        img, mask = _frame_with_plume(rng)
        cv2.imwrite(str(pov / "image" / f"img{sid}.png"), img)
        pal = Image.fromarray(mask, mode="P")
        pal.putpalette([0, 0, 0, 128, 0, 0] + [0] * 762)
        pal.save(pov / "lable" / f"label{sid}.png")
        images.append({
            "id": sid, "image": f"image/img{sid}.png", "mask": f"lable/label{sid}.png",
            "image_sha256": FD.sha256_file(pov / "image" / f"img{sid}.png"),
            "mask_sha256": FD.sha256_file(pov / "lable" / f"label{sid}.png"),
            "fold": i % 5, "group": i, "gt_frac": float(mask.mean()),
            "vehicle_box": {"x": 70, "y": 20, "w": 70, "h": 50} if i % 2 else None,
        })
    frames = []
    for i, (source, ok) in enumerate([("src_ia_smoketypes", True)] * 3 + [("src_px_exhaust_pipe_closeup", False)] * 2):
        name = f"clip{i}__f0000{i}.png"
        img, mask = _frame_with_plume(rng)
        cv2.imwrite(str(rv / "images" / name), img)
        cv2.imwrite(str(rv / "masks" / name), mask * 255)
        frames.append({
            "name": name, "image": f"images/{name}", "mask": f"masks/{name}",
            "image_sha256": FD.sha256_file(rv / "images" / name), "mask_sha256": FD.sha256_file(rv / "masks" / name),
            "clip": f"clip{i}", "source": source, "vehicle_box": {"x": 75, "y": 25, "w": 60, "h": 45},
            "trainable": ok,
        })
    splits = {
        "schema": FD.SPLITS_SCHEMA,
        "data_roots": {"povsseg": FD.POVSSEG_SUBDIR, "realvid": FD.REALVID_SUBDIR},
        "povsseg": {"k": 5, "images": images,
                    "inner_val": {**{str(k): [str(100 + (k + 1) % 5)] for k in range(5)}, "all": ["104"]}},
        "realvid": {"allowed_sources": ["src_ia_smoketypes"], "frames": frames},
        "eval_exclusion": {"allowed_sources": ["src_ia_smoketypes"],
                           "forbidden_sources": {"src_px_exhaust_pipe_closeup": ["mlop_holdout"]},
                           "mlop_holdout_clips": []},
    }
    path = tmp_path / "splits.json"
    path.write_text(json.dumps(splits))
    return root, path


# --------------------------------------------------------------------------- #
# Sampler
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("rf", [0.25, 0.3, 0.1])
def test_sampler_real_fraction_within_tolerance(rf):
    s = FD.MixedBatchSampler(n_synth=2800, pool_sizes=[100, 112], batch_size=16, real_fraction=rf, seed=3)
    batches = list(s)
    real = [sum(1 for i in b if i >= 2800) for b in batches]
    full = [r for b, r in zip(batches, real) if len(b) == 16]
    target = 16 * rf
    # Every full batch holds floor or ceil of the target -- never drifts.
    assert set(full) <= {int(np.floor(target)), int(np.ceil(target))}
    overall = sum(real) / sum(len(b) for b in batches)
    assert abs(overall - rf) <= 1.0 / 16
    assert len(batches) == len(s)


def test_sampler_keeps_every_synthetic_tile_once_per_epoch():
    s = FD.MixedBatchSampler(n_synth=2800, pool_sizes=[100, 112], batch_size=16, real_fraction=0.25, seed=3)
    synth = [i for b in s for i in b if i < 2800]
    # Exactly once each: smoke_synth's positive/negative and negative-kind
    # proportions reach the optimiser unchanged (no dilution, no re-weighting).
    assert len(synth) == len(set(synth))
    assert len(set(synth)) >= 2800 - 8  # at most a dropped sub-half final batch


def test_sampler_respects_pool_weights_and_is_deterministic():
    kw = dict(n_synth=4000, pool_sizes=[50, 50], batch_size=16, real_fraction=0.25, seed=11)
    a = FD.MixedBatchSampler(pool_weights=[0.8, 0.2], **kw)
    b = FD.MixedBatchSampler(pool_weights=[0.8, 0.2], **kw)
    a.set_epoch(2)
    b.set_epoch(2)
    first, second = list(a), list(b)
    assert first == second
    b.set_epoch(3)
    assert list(b) != first
    real = [i for bt in first for i in bt if i >= 4000]
    share0 = sum(1 for i in real if i < 4050) / len(real)
    assert abs(share0 - 0.8) < 0.05


def test_sampler_zero_fraction_is_pure_synthetic():
    s = FD.MixedBatchSampler(n_synth=100, pool_sizes=[10], batch_size=8, real_fraction=0.0, seed=0)
    assert all(i < 100 for b in s for i in b)


# --------------------------------------------------------------------------- #
# Splits: the committed manifest
# --------------------------------------------------------------------------- #

@pytest.fixture(scope="module")
def committed():
    if not FD.DEFAULT_SPLITS_PATH.is_file():
        pytest.skip("finetune_splits.json not built")
    return FD.load_splits(FD.DEFAULT_SPLITS_PATH)


def test_povsseg_folds_disjoint_complete_and_group_closed(committed):
    every = {r["id"] for r in committed["povsseg"]["images"]}
    assert len(every) == 150
    tests_seen = set()
    for k in range(5):
        tr = set(FD.povsseg_ids(committed, k, "train"))
        iv = set(FD.povsseg_ids(committed, k, "innerval"))
        te = set(FD.povsseg_ids(committed, k, "test"))
        assert not (tr & iv) and not (tr & te) and not (iv & te)
        assert tr | iv | te == every
        assert len(te) == 30
        tests_seen |= te
        assert FD.povsseg_ids(committed, k, "train") == FD.povsseg_ids(committed, k, "train")
    assert tests_seen == every  # every image is scored by exactly one fold model
    assert not FD.povsseg_ids(committed, "all", "test")
    folds_of_group = {}
    for r in committed["povsseg"]["images"]:
        folds_of_group.setdefault(r["group"], set()).add(r["fold"])
    assert all(len(f) == 1 for f in folds_of_group.values()), "a near-duplicate group spans folds"


def test_committed_realvid_never_trains_on_eval_sources(committed):
    banned = FD.forbidden_sources(committed)
    trainable = [f for f in committed["realvid"]["frames"] if f["trainable"]]
    assert trainable and all(f["source"] not in banned for f in trainable)
    assert {f["source"] for f in trainable} <= set(committed["eval_exclusion"]["allowed_sources"])
    # The source behind four of the eighteen held-out smoky clips.
    assert "src_px_exhaust_pipe_closeup" in banned
    hold = {c["source"] for c in committed["eval_exclusion"]["mlop_holdout_clips"]}
    assert hold <= banned


# --------------------------------------------------------------------------- #
# Splits: selection and the contamination guard
# --------------------------------------------------------------------------- #

def test_realvid_split_is_by_source(real_root):
    root, path = real_root
    splits = FD.load_splits(path)
    train = FD.select_records(splits, root, ("realvid",), 0, "train")
    assert {r.source for r in train} == {"src_ia_smoketypes"}  # forbidden source filtered out
    held = FD.select_records(splits, root, ("realvid",), 0, "heldout", holdout_sources={"src_ia_smoketypes"})
    train2 = FD.select_records(splits, root, ("realvid",), 0, "train", holdout_sources={"src_ia_smoketypes"})
    assert len(held) == 3 and not train2
    assert not ({r.source for r in held} & {r.source for r in train2})


def test_contamination_guard_raises(real_root):
    root, path = real_root
    splits = FD.load_splits(path)
    bad = FD.RealRecord(key="realvid:x", pool="realvid", image=Path("x"), mask=Path("y"), decode="u8_255",
                        source="src_px_exhaust_pipe_closeup")
    with pytest.raises(FD.ContaminationError):
        FD.assert_trainable([bad], splits)


def test_real_crops_are_product_shaped(real_root):
    root, path = real_root
    splits = FD.load_splits(path)
    recs = FD.select_records(splits, root, ("povsseg", "realvid"), 0, "train")
    for mode in ("mask", "roi", "mixed"):
        ds = FD.RealCropDataset(recs, augment=True, seed=0, crop_mode=mode, size=TILE)
        x, y = ds[0]
        assert tuple(x.shape) == (3, TILE, TILE) and tuple(y.shape) == (1, TILE, TILE)
    det = FD.RealCropDataset(recs, augment=False, seed=0, crop_mode="mask", size=TILE, deterministic=True)
    assert all(float(det[i][1].sum()) > 0 for i in range(len(det)))  # a plume-anchored crop holds the plume
    assert torch.equal(det[0][0], det[0][0])


def test_palette_masks_decode_to_nonempty(real_root):
    root, _ = real_root
    m = FD.read_mask(root / FD.POVSSEG_SUBDIR / "lable" / "label100.png", "palette01")
    assert set(np.unique(m)) == {0, 255} and m.any()


# --------------------------------------------------------------------------- #
# Init, safety rails, manifest
# --------------------------------------------------------------------------- #

def test_init_loads_the_base_weights(base_ckpt):
    state, meta, sha = FT.load_base_checkpoint(base_ckpt, sha_prefix="")
    model = FT.build_model_from_base(state, meta)
    for k, v in model.state_dict().items():
        assert torch.equal(v, state[k]), k
    torch.manual_seed(999)
    fresh = SmokeUNet(base=4)
    assert not torch.equal(fresh.enc1.block[0].weight, model.enc1.block[0].weight)
    with pytest.raises(ValueError):
        FT.load_base_checkpoint(base_ckpt, sha_prefix="ffffffff" if not sha.startswith("ffffffff") else "0")


@pytest.mark.parametrize("tag", ["", "../smoke_unet", "a/b", ".hidden", "x" * 80])
def test_bad_tags_rejected(tmp_path, tag):
    with pytest.raises(ValueError):
        FT.resolve_candidate_path(tmp_path, tag)


def test_candidate_path_is_never_the_live_model():
    path = FT.resolve_candidate_path(DEFAULT_SEGMENTER_WEIGHTS.parent, "rf25_f0_s1337")
    assert path.name == "smoke_unet.candidate_ft_rf25_f0_s1337.pt"
    assert path.resolve() != DEFAULT_SEGMENTER_WEIGHTS.resolve()


def test_mps_without_watermarks_is_refused(monkeypatch):
    monkeypatch.delenv("PYTORCH_MPS_HIGH_WATERMARK_RATIO", raising=False)
    monkeypatch.setenv("PYTORCH_MPS_LOW_WATERMARK_RATIO", "1.4")
    with pytest.raises(SystemExit):
        FT.check_mps_env(torch.device("mps"))
    FT.check_mps_env(torch.device("cpu"))  # CPU never needs them


def test_tiny_end_to_end_run_writes_a_loadable_candidate(tmp_path, synth_root, base_ckpt, real_root):
    root, splits_path = real_root
    live_sha = FD.sha256_file(DEFAULT_SEGMENTER_WEIGHTS) if DEFAULT_SEGMENTER_WEIGHTS.is_file() else None
    out_dir = tmp_path / "out"
    cfg = FT.FinetuneConfig(
        tag="tiny_f0_s1", fold=0, seed=1, base=str(base_ckpt), base_sha_prefix="", out_dir=str(out_dir),
        report_dir=str(tmp_path / "runs"), synth_root=str(synth_root), splits=str(splits_path),
        data_root=str(root), real_fraction=0.25, batch_size=4, lr=3e-3, epochs=3, warmup_epochs=0,
        patience=3, freeze_encoder_epochs=1, device="cpu", max_synth_dice_drop=1.0,
        max_neg_fire_increase=1.0,
    )
    summary = FT.finetune(cfg)  # real tiles follow the base's input_size (64 here)

    cand = Path(summary["candidate"])
    assert cand.name == "smoke_unet.candidate_ft_tiny_f0_s1.pt" and cand.parent == out_dir
    assert not (out_dir / "smoke_unet.pt").exists()
    if live_sha is not None:
        assert FD.sha256_file(DEFAULT_SEGMENTER_WEIGHTS) == live_sha  # live model untouched

    blob = torch.load(cand, map_location="cpu", weights_only=True)  # what the product does
    ft = blob["dataset_manifest"]["finetune"]
    assert ft["schema"] == FT.FINETUNE_SCHEMA and ft["seed"] == 1
    assert ft["base_checkpoint"]["sha256"] == FD.sha256_file(base_ckpt)
    assert ft["real"]["fold"] == "0"
    assert ft["real"]["povsseg_test_ids"] == ["100", "105"]
    assert not set(ft["real"]["povsseg_train_ids"]) & set(ft["real"]["povsseg_test_ids"])
    assert ft["real"]["realvid_train_sources"] == ["src_ia_smoketypes"]
    assert ft["mix"]["real_fraction"] == 0.25 and 0 < ft["mix"]["achieved_real_fraction"] <= 0.5
    assert ft["splits_manifest"]["sha256"] == FD.sha256_file(splits_path)
    assert blob["dataset_manifest"]["name"] == "smoke_synth"  # the synthetic composition is carried over
    assert blob["arch"] == "SmokeUNet" and blob["params"] == SmokeUNet(base=4).count_parameters()

    seg = SmokeSegmenter(MLConfig(segmenter_weights=str(cand), device="cpu"))
    assert seg.resolved_mode() == "unet"
    report = json.loads((tmp_path / "runs" / "tiny_f0_s1.json").read_text())
    assert report["history"][0]["epoch"] == 0 and report["history"][1]["encoder_frozen"] is True


def test_existing_candidate_is_not_overwritten(tmp_path, synth_root, base_ckpt, real_root):
    root, splits_path = real_root
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    (out_dir / "smoke_unet.candidate_ft_dup.pt").write_bytes(b"keep")
    cfg = FT.FinetuneConfig(tag="dup", base=str(base_ckpt), base_sha_prefix="", out_dir=str(out_dir),
                            synth_root=str(synth_root), splits=str(splits_path), data_root=str(root),
                            device="cpu")
    with pytest.raises(FileExistsError):
        FT.finetune(cfg)
    assert (out_dir / "smoke_unet.candidate_ft_dup.pt").read_bytes() == b"keep"


# --------------------------------------------------------------------------- #
# Roboflow pool, per-pool selection, from-scratch arm
# --------------------------------------------------------------------------- #

def test_committed_roboflow_split_is_by_scene_group(committed):
    if "roboflow" not in committed:
        pytest.skip("roboflow pool not in the manifest")
    frames = committed["roboflow"]["frames"]
    train = {f["gid"] for f in frames if f["split"] == "train"}
    val = {f["gid"] for f in frames if f["split"] == "val"}
    assert train and val and not (train & val)  # a photo's replicas never straddle the split
    assert len(frames) == committed["roboflow"]["n_train"] + committed["roboflow"]["n_val"]


def test_selection_averages_pools_so_one_cannot_swamp_another():
    rec = {"synth_val": {"loss": 0.2},
           "real_val_by_pool": {"povsseg": {"loss": 0.6}, "roboflow": {"loss": 0.2}}}
    # mean(0.6, 0.2) = 0.4 regardless of how many crops each pool has
    assert FT.selection_score(rec, 0.5) == pytest.approx(0.5 * 0.4 + 0.5 * 0.2)
    only = {"synth_val": {"loss": 0.2}, "real_val_by_pool": {"povsseg": {"loss": 0.6}}}
    assert FT.selection_score(only, 0.5) == pytest.approx(0.4)


def test_scratch_init_rejects_base_anchored_options():
    with pytest.raises(ValueError):
        FT.FinetuneConfig(tag="x", init="scratch", freeze_encoder_epochs=1)
    with pytest.raises(ValueError):
        FT.FinetuneConfig(tag="x", init="scratch", l2sp=0.1)


def test_scratch_run_trains_fresh_weights_against_the_base_reference(tmp_path, synth_root, base_ckpt, real_root):
    root, splits_path = real_root
    cfg = FT.FinetuneConfig(
        tag="scratch_s1", init="scratch", fold=0, seed=1, base=str(base_ckpt), base_sha_prefix="",
        out_dir=str(tmp_path / "out"), report_dir=str(tmp_path / "runs"), synth_root=str(synth_root),
        splits=str(splits_path), data_root=str(root), batch_size=4, lr=3e-3, epochs=2, warmup_epochs=0,
        patience=3, device="cpu", max_synth_dice_drop=1.0, max_neg_fire_increase=1.0,
    )
    summary = FT.finetune(cfg)
    blob = torch.load(summary["candidate"], map_location="cpu", weights_only=True)
    assert blob["dataset_manifest"]["finetune"]["init"] == "scratch"
    base_state = torch.load(base_ckpt, map_location="cpu", weights_only=True)["state_dict"]
    assert not torch.equal(blob["state_dict"]["enc1.block.0.weight"], base_state["enc1.block.0.weight"])
    report = json.loads((tmp_path / "runs" / "scratch_s1.json").read_text())
    assert report["history"][0]["reference"] is True  # epoch 0 = the base model, the guards' reference


def test_keep_unguarded_saves_a_labelled_checkpoint_when_guards_block(tmp_path, synth_root, base_ckpt, real_root):
    root, splits_path = real_root
    cfg = FT.FinetuneConfig(
        tag="ug_s1", init="scratch", fold=0, seed=1, base=str(base_ckpt), base_sha_prefix="",
        out_dir=str(tmp_path / "out"), report_dir=str(tmp_path / "runs"), synth_root=str(synth_root),
        splits=str(splits_path), data_root=str(root), batch_size=4, lr=3e-3, epochs=1, warmup_epochs=0,
        device="cpu", max_synth_dice_drop=-1.0, keep_unguarded=True,  # an impossible guard
    )
    summary = FT.finetune(cfg)
    assert summary["candidate"] is None
    ug = summary["unguarded_candidate"]
    assert ug and ug.endswith("smoke_unet.candidate_ft_ug_s1_unguarded.pt")
    ft = torch.load(ug, map_location="cpu", weights_only=True)["dataset_manifest"]["finetune"]
    assert ft["guard_eligible"] is False and ft["guard_failures"]


def test_never_train_list_blocks_a_record_and_is_in_the_manifest(committed, real_root):
    sha = next(iter(FD.NEVER_TRAIN_SHA256))
    bad = FD.RealRecord(key="roboflow:x.jpg", pool="roboflow", image=Path("x"), mask=Path("y"), decode="u8_255",
                        source="roboflow:x", image_sha256=sha)
    _, path = real_root
    with pytest.raises(FD.ContaminationError):
        FD.assert_trainable([bad], FD.load_splits(path))
    if "never_train_sha256" in committed["eval_exclusion"]:
        assert set(FD.NEVER_TRAIN_SHA256) <= set(committed["eval_exclusion"]["never_train_sha256"])


# --------------------------------------------------------------------------- #
# Review fix wave
# --------------------------------------------------------------------------- #

def test_committed_allow_list_equals_the_code_constant(committed):
    assert set(committed["eval_exclusion"]["allowed_sources"]) == set(FD.TRAIN_ALLOWED_SOURCES)
    assert set(committed["realvid"]["allowed_sources"]) == set(FD.TRAIN_ALLOWED_SOURCES)


def test_realvid_source_neither_allowed_nor_forbidden_raises(real_root):
    _, path = real_root
    stray = FD.RealRecord(key="realvid:x", pool="realvid", image=Path("x"), mask=Path("y"), decode="u8_255",
                          source="src_never_heard_of")
    with pytest.raises(FD.ContaminationError):
        FD.assert_trainable([stray], FD.load_splits(path))


def test_manifest_marking_an_eval_source_trainable_raises_instead_of_filtering(real_root, tmp_path):
    root, path = real_root
    splits = json.loads(path.read_text())
    for f in splits["realvid"]["frames"]:
        if f["source"] == "src_px_exhaust_pipe_closeup":
            f["trainable"] = True  # an edited / corrupted manifest
    edited = tmp_path / "edited.json"
    edited.write_text(json.dumps(splits))
    with pytest.raises(FD.ContaminationError):
        FD.select_records(FD.load_splits(edited), root, ("realvid",), 0, "train")


def test_allow_list_is_the_intersection_of_code_and_manifest(real_root):
    _, path = real_root
    splits = FD.load_splits(path)
    splits["eval_exclusion"]["allowed_sources"] = ["src_ia_smoketypes", "src_widened_by_edit"]
    assert FD.allowed_sources(splits) == {"src_ia_smoketypes"}
    assert "src_widened_by_edit" in FD.possibly_trained_sources(splits)


def test_default_pool_weights_cover_every_pool_equally():
    cfg = FT.FinetuneConfig(tag="w", pools=("povsseg", "realvid", "roboflow"))
    assert cfg.pool_weights == {"povsseg": 0.5, "realvid": 0.5, "roboflow": 0.5}
    with pytest.raises(ValueError):
        FT.FinetuneConfig(tag="w", pools=("povsseg", "roboflow"), pool_weights={"povsseg": 0.7})


def _blocked_cfg(tmp_path, synth_root, base_ckpt, real_root, **kw):
    root, splits_path = real_root
    return FT.FinetuneConfig(
        tag="blk", fold=0, seed=1, base=str(base_ckpt), base_sha_prefix="", out_dir=str(tmp_path / "out"),
        report_dir=str(tmp_path / "runs"), synth_root=str(synth_root), splits=str(splits_path), data_root=str(root),
        batch_size=4, epochs=1, warmup_epochs=0, device="cpu", max_synth_dice_drop=-1.0, **kw)


def test_overwrite_removes_stale_outputs_and_report_has_no_infinity(tmp_path, synth_root, base_ckpt, real_root):
    out = tmp_path / "out"
    out.mkdir()
    for name in ("smoke_unet.candidate_ft_blk.pt", "smoke_unet.candidate_ft_blk_unguarded.pt"):
        (out / name).write_bytes(b"stale")
    cfg = _blocked_cfg(tmp_path, synth_root, base_ckpt, real_root, init="scratch", overwrite=True)
    summary = FT.finetune(cfg)  # an impossible guard: no epoch is eligible
    assert summary["candidate"] is None and summary["best_score"] is None
    assert not (out / "smoke_unet.candidate_ft_blk.pt").exists()
    assert not (out / "smoke_unet.candidate_ft_blk_unguarded.pt").exists()
    assert "Infinity" not in (tmp_path / "runs" / "blk.json").read_text()


def test_flagged_ncc_audit_refuses_and_clean_one_is_recorded(tmp_path, synth_root, base_ckpt, real_root):
    bad = tmp_path / "bad_audit.json"
    bad.write_text(json.dumps({"flagged": ["some_clip"], "n_train_images": 1, "n_eval_media": 1}))
    with pytest.raises(FD.ContaminationError):
        FT.finetune(_blocked_cfg(tmp_path, synth_root, base_ckpt, real_root, ncc_audit=str(bad)))
    good = tmp_path / "audit.json"
    good.write_text(json.dumps({"flagged": [], "n_train_images": 3, "n_eval_media": 2}))
    rec = FT._audit_record(str(good))
    assert rec["provided"] and rec["sha256"] == FD.sha256_file(good) and rec["flagged"] == 0

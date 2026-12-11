"""
Round 4g phase bgx (P3n): screened expansion backgrounds into a composite cache (``mlcore.training.composite_bgx``).

* the screen keeps a frame only when every verdict it has is ``clean`` -- doubtful, smoke, other words and ids
  without a verdict are dropped; an incomplete screen is refused unless missing ids are explicitly dropped;
* the manifest guard refuses a frame whose file, path or sha256 is not the screened one, and any exclusion-list hit
  (sha256, identity tokens) refuses the whole integration with nothing written;
* kept frames become 480-row copies with the product's annotations; a source's frames share one split group;
* the bgx rows replace earlier bgx rows of ``backgrounds.jsonl`` (the other rows untouched and backed up), the
  generator draws from them, and refuses a bgx row the screen record does not hold;
* the feasibility screen can run for some keys only, keeping every other row.
"""
import json
import shutil

import cv2
import numpy as np
import pytest

from mlcore.training import composite_bgx as B
from mlcore.training import composite_dataset as C
from mlcore.training.finetune_data import ContaminationError, sha256_file

from .test_composite_dataset import TILE, _gen, _lenient_core, _road, cache, corpus  # noqa: F401  (fixtures)


def _sources(n_train, n_val):
    """Source ids whose bgx group lands in train / val."""
    train, val, i = [], [], 0
    while len(train) < n_train or len(val) < n_val:
        sid = f"kv_{9000 + i}"
        (val if C._split_of("bg", f"bg:bgx:{sid}") == "val" else train).append(sid)
        i += 1
    return train[:n_train] + val[:n_val]


def fake_detect(frame):
    h, w = frame.shape[:2]
    return [{"bbox": {"x": int(0.30 * w), "y": int(0.30 * h), "w": int(0.38 * w), "h": int(0.40 * h)},
             "vehicle_type": "car", "confidence": 0.9},
            {"bbox": {"x": int(0.05 * w), "y": int(0.20 * h), "w": int(0.22 * w), "h": int(0.30 * h)},
             "vehicle_type": "truck", "confidence": 0.8}]


def fake_people(frame):
    return []


def fake_view(img, boxes):
    return [(0.995, 0.002, 0.002, 0.001) if k == 0 else (0.01, 0.01, 0.01, 0.97) for k in range(len(boxes))]


FNS = dict(detect_fn=fake_detect, person_fn=fake_people, view_fn=fake_view)


@pytest.fixture()
def staged(corpus, cache, tmp_path):  # noqa: F811
    """A copy of the corpus and the cache, a staging folder of 8 frames from 4 sources, its key and verdicts."""
    root, cc = tmp_path / "root", tmp_path / "cache"
    shutil.copytree(corpus, root)
    shutil.copytree(cache, cc)
    rng = np.random.default_rng(31)
    stage = root / C.BGX_STAGING
    rows, key = [], {}
    k = 0
    for sid in _sources(2, 2):
        for j in range(2):
            fid = f"{sid}_{j * 9000:08d}"
            rel = f"frames/{sid}/{fid}.jpg"
            (stage / "frames" / sid).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(stage / rel), cv2.resize(_road(rng), (960, 720)), [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            sha = sha256_file(stage / rel)
            rows.append({"id": fid, "kind": "frame", "source_id": sid, "file": rel, "sha256": sha,
                         "source_url": f"https://kartaview.org/details/{sid[3:]}", "frame_url": f"https://x/{fid}",
                         "provider": "kartaview", "channel": "kartaview", "status": "downloaded",
                         "group": f"{sid}:s00", "width": 960, "height": 720, "region": "pakistan"})
            key[f"g_{k:04d}"] = {"id": fid, "rel": f"{C.BGX_STAGING}/{rel}", "source_id": sid, "group": f"{sid}:s00",
                                 "sha256": sha}
            k += 1
    rows.append({"id": "source_x", "kind": "source", "file": None, "source_id": "kv_9000"})
    (stage / C.BGX_MANIFEST).write_text("".join(json.dumps(r) + "\n" for r in rows))
    kmap = tmp_path / "bgscreen2_map.json"
    kmap.write_text(json.dumps({"what": "test key", "n": len(key), "items": key}))
    verdicts = {sid: "clean" for sid in key}
    verdicts["g_0001"] = "doubtful"
    return {"root": root, "cache": cc, "map": kmap, "key": key, "verdicts": verdicts, "tmp": tmp_path,
            "exclude": root / "EXCLUDE.json"}


def _write_verdicts(tmp_path, verdicts, parts=2):
    ids = sorted(verdicts)
    paths = []
    for p in range(parts):
        path = tmp_path / f"bgscreen2_A_p{p + 1}.json"
        path.write_text(json.dumps({"grader": "A", "items": {i: {"verdict": verdicts[i], "conf": 3, "where": ""}
                                                             for i in ids[p::parts]}}))
        paths.append(path)
    return paths


def test_the_screen_keeps_only_frames_every_verdict_calls_clean(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"grader": "A", "items": {"g_0": {"verdict": "clean"}, "g_1": {"verdict": "doubtful"},
                                                      "g_2": {"verdict": "smoke"}, "g_3": {"verdict": "Clean "},
                                                      "g_4": {"verdict": "unsure"}, "g_5": "clean",
                                                      "g_9": {"verdict": "clean"}}}))
    b = tmp_path / "b.json"
    b.write_text(json.dumps([{"id": "g_5", "verdict": "smoke"}, {"id": "g_0", "verdict": "clean"}]))
    s = B.load_screen([a, b], [f"g_{i}" for i in range(7)])
    assert s["kept"] == ["g_0", "g_3"]
    assert s["dropped"] == {"g_1": "doubtful", "g_2": "smoke", "g_4": "other:unsure", "g_5": "smoke",
                            "g_6": "missing"}
    assert s["unknown_ids"] == ["g_9"] and s["coverage"] == 6 and s["ids"] == 7
    assert set(s["files"]) == {"a.json", "b.json"}


def test_integration_merges_screened_frames_split_by_source(staged, monkeypatch):
    _lenient_core(monkeypatch)
    before = (staged["cache"] / "backgrounds.jsonl").read_text()
    paths = _write_verdicts(staged["tmp"], staged["verdicts"])
    rec = B.integrate(staged["cache"], paths, staged["map"], data_root=staged["root"], exclude=staged["exclude"],
                      **FNS)
    assert rec["counts"]["screened"] == 8 and rec["counts"]["screen_kept"] == 7
    assert rec["counts"]["screen_dropped"] == {"doubtful": 1} and rec["dropped"]["screen"] == {"g_0001": "doubtful"}
    rows = [r for r in C._read_jsonl(staged["cache"] / "backgrounds.jsonl") if r["dataset"] == "bgx"]
    assert len(rows) == rec["counts"]["rows"] == 7 and rows == C._read_jsonl(staged["cache"] / B.BGX_ROWS_FILE)
    assert (staged["cache"] / B.BACKUP_FILE).read_text() == before
    base = [r for r in C._read_jsonl(staged["cache"] / "backgrounds.jsonl") if r["dataset"] != "bgx"]
    assert "".join(json.dumps(r) + "\n" for r in base) == before
    dropped_rel = staged["key"]["g_0001"]["rel"]
    assert dropped_rel not in {r["src_rel"] for r in rows}
    by_group = {}
    for r in rows:
        assert r["group"] == f"bg:bgx:{r['key'].split(':', 1)[1].split('/')[0]}"
        assert r["shape"][0] == B.BGX_FRAME_H and r["src_shape"] == [720, 960]
        img = cv2.imread(str(staged["root"] / r["rel"]))
        assert img.shape[:2] == tuple(r["shape"]) and sha256_file(staged["root"] / r["rel"]) == r["sha256"]
        assert sha256_file(staged["root"] / r["src_rel"]) == r["src_sha256"]
        assert r["detections"][0]["p_view"][0] > 0.99 and C.source_view(r["detections"][0], r["shape"]) == "r"
        assert C.source_view(r["detections"][1], r["shape"]) is None
        by_group.setdefault(r["group"], set()).add(r["split"])
    assert all(len(v) == 1 for v in by_group.values()) and {next(iter(v)) for v in by_group.values()} == {"train",
                                                                                                         "val"}
    screen = C.load_bgx_screen(staged["cache"])
    assert set(screen) == {r["key"] for r in rows}
    assert json.loads((staged["cache"] / "cache_manifest.json").read_text())["bgx"]["rows"] == 7
    # the generator draws from the bgx frames (they are the only frames of their dataset; weight them alone)
    gen = _gen(staged["cache"], staged["root"], negative_fraction=0.0,
               background_weights={"c1_pakistan": 1e-9, "bgx": 1.0})
    assert gen.bgx_counts["train"] == sum(1 for r in rows if r["split"] == "train")
    assert gen.manifest()["bgx_rows"] == dict(sorted(gen.bgx_counts.items()))
    used = set()
    for i in range(10):
        res = gen.sample(i, fallback="reserve")
        if res is not None:
            used.add(res[2]["background_dataset"])
    assert "bgx" in used
    # re-running replaces the bgx rows (same result), the other rows untouched
    rec2 = B.integrate(staged["cache"], paths, staged["map"], data_root=staged["root"], exclude=staged["exclude"],
                       **FNS)
    assert rec2["counts"] == rec["counts"]
    assert C._read_jsonl(staged["cache"] / B.BGX_ROWS_FILE) == rows
    assert B.status(staged["cache"])["bgx_rows"] == 7


def test_the_generator_refuses_a_bgx_row_the_screen_does_not_hold(staged, monkeypatch):
    _lenient_core(monkeypatch)
    paths = _write_verdicts(staged["tmp"], staged["verdicts"])
    B.integrate(staged["cache"], paths, staged["map"], data_root=staged["root"], exclude=staged["exclude"], **FNS)
    cc = staged["cache"]
    doc = json.loads((cc / C.BGX_SCREEN_FILE).read_text())
    victim = sorted(doc["kept"])[0]
    doc["kept"].pop(victim)
    (cc / C.BGX_SCREEN_FILE).write_text(json.dumps(doc))
    with pytest.raises(ContaminationError, match="not kept by the bgx screen"):
        _gen(cc, staged["root"])
    (cc / C.BGX_SCREEN_FILE).unlink()
    with pytest.raises(ContaminationError, match="without"):
        _gen(cc, staged["root"])


def test_an_exclusion_hit_or_a_changed_file_refuses_the_integration(staged):
    cc = staged["cache"]
    before = (cc / "backgrounds.jsonl").read_text()
    paths = _write_verdicts(staged["tmp"], staged["verdicts"])
    victim = staged["key"]["g_0002"]
    excl = json.loads(staged["exclude"].read_text())
    excl["sha256"] = excl["sha256"] + [victim["sha256"]]
    hit = staged["tmp"] / "EXCLUDE_sha.json"
    hit.write_text(json.dumps(excl))
    with pytest.raises(ContaminationError, match="g_0002"):
        B.integrate(cc, paths, staged["map"], data_root=staged["root"], exclude=hit, **FNS)
    excl = json.loads(staged["exclude"].read_text())
    excl["sources"] = excl["sources"] + [f"src_{victim['source_id']}_00000000"]   # an eval source id in the fields
    tok = staged["tmp"] / "EXCLUDE_tok.json"
    tok.write_text(json.dumps(excl))
    with pytest.raises(ContaminationError):
        B.integrate(cc, paths, staged["map"], data_root=staged["root"], exclude=tok, **FNS)
    assert (cc / "backgrounds.jsonl").read_text() == before and not (cc / C.BGX_SCREEN_FILE).exists()
    # a staged file that changed after the screen
    f = staged["root"] / victim["rel"]
    cv2.imwrite(str(f), cv2.flip(cv2.imread(str(f)), 1))
    with pytest.raises(ValueError, match="changed since it was screened"):
        B.integrate(cc, paths, staged["map"], data_root=staged["root"], exclude=staged["exclude"], **FNS)
    # an incomplete screen is refused unless missing ids are dropped on purpose
    part = _write_verdicts(staged["tmp"], staged["verdicts"])[:1]
    with pytest.raises(ValueError, match="cover"):
        B.integrate(cc, part, staged["map"], data_root=staged["root"], exclude=staged["exclude"], **FNS)
    assert (cc / "backgrounds.jsonl").read_text() == before


def test_rows_are_rechecked_as_derived_copies_and_originals():
    excl = C.ExclusionList(frozenset({"a" * 64}), ("kv_12345",), frozenset(), frozenset({"datasets/x/orig.jpg"}))
    row = {"key": "bgx:k/f.jpg", "rel": "datasets/y/copy.jpg", "sha256": "b" * 64, "fields": [],
           "src_rel": "datasets/x/other.jpg", "src_sha256": "c" * 64}
    assert C._row_hit(excl, row, {}) is None
    assert "sha256" in C._row_hit(excl, dict(row, src_sha256="a" * 64), {})
    assert "path" in C._row_hit(excl, dict(row, src_rel="datasets/x/orig.jpg"), {})
    assert "source" in C._row_hit(excl, row, {"datasets/x/other.jpg": ("https://kartaview.org/kv_12345",)})


def test_a_cache_changed_since_the_first_integration_is_refused(staged):
    paths = _write_verdicts(staged["tmp"], staged["verdicts"])
    B.integrate(staged["cache"], paths, staged["map"], data_root=staged["root"], exclude=staged["exclude"], **FNS)
    bg = staged["cache"] / "backgrounds.jsonl"
    rows = C._read_jsonl(bg)
    rows[0] = dict(rows[0], split="val" if rows[0]["split"] == "train" else "train")
    bg.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(ValueError, match="no longer"):
        B.integrate(staged["cache"], paths, staged["map"], data_root=staged["root"], exclude=staged["exclude"], **FNS)


def test_feasibility_for_some_keys_keeps_every_other_row(staged, monkeypatch):
    _lenient_core(monkeypatch)
    paths = _write_verdicts(staged["tmp"], staged["verdicts"])
    B.integrate(staged["cache"], paths, staged["map"], data_root=staged["root"], exclude=staged["exclude"], **FNS)
    cc = staged["cache"]
    other = {"key": "c1_pakistan:never.jpg", "split": "train", "bbox": [1, 2, 3, 4], "bins": {"3": [0, 30]},
             "rule": C.FEASIBILITY_RULE}
    (cc / C.FEASIBILITY_FILE).write_text(json.dumps(other) + "\n")
    keys = B.bgx_keys(cc)
    res = C.annotate_feasibility(cc, ("train", "val"), tries=1, data_root=staged["root"], keys=keys)
    rows = C._read_jsonl(cc / C.FEASIBILITY_FILE)
    assert rows[0] == other and len(rows) > 1 and {r["key"] for r in rows[1:]} <= set(keys)
    assert all(r["rule"] == C.FEASIBILITY_RULE for r in rows) and sum(res["counts"].values()) >= 1

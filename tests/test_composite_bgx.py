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
from collections import Counter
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


def test_a_source_with_any_smoke_frame_is_dropped_whole(staged, monkeypatch):
    """Ruling 70 (as ruling 59): a smoke verdict drops its whole source, clean frames too; a source whose only flag was
    doubtful keeps its clean frames."""
    _lenient_core(monkeypatch)
    verdicts = dict(staged["verdicts"])
    verdicts["g_0002"] = "smoke"                                     # source 1: g_0002 smoke, g_0003 clean
    paths = _write_verdicts(staged["tmp"], verdicts)
    rec = B.integrate(staged["cache"], paths, staged["map"], data_root=staged["root"], exclude=staged["exclude"],
                      **FNS)
    key = staged["key"]
    c = rec["counts"]
    assert c["screen_kept"] == 6 and c["smoke_sources"] == 1 and c["smoke_source_dropped"] == 1
    assert rec["smoke_sources"] == [key["g_0002"]["source_id"]]
    assert rec["dropped"]["smoke_source"] == {"g_0003": "smoke_source"}
    srcs = {r["src_rel"] for r in C._read_jsonl(staged["cache"] / B.BGX_ROWS_FILE)}
    assert key["g_0003"]["rel"] not in srcs and key["g_0000"]["rel"] in srcs       # doubtful-only source kept
    assert c["rows"] == 5 and set(C.load_bgx_screen(staged["cache"])) == {
        r["key"] for r in C._read_jsonl(staged["cache"] / B.BGX_ROWS_FILE)}
    assert B.smoke_sources({"dropped": {"g_0000": "doubtful+smoke", "g_0004": "doubtful"}}, key) == [
        key["g_0000"]["source_id"]]


def test_view_candidates_sheets_and_answers(staged, monkeypatch):
    """Ruling 72: the view sheets show the vehicles that could be rear sources but for the view; the answers become
    by-eye labels (rear at conf >= 2 -> r, front -> f, else u) that survive a re-integration; feasibility is re-run
    and stale bgx feasibility rows are removed."""
    _lenient_core(monkeypatch)
    paths = _write_verdicts(staged["tmp"], staged["verdicts"])
    B.integrate(staged["cache"], paths, staged["map"], data_root=staged["root"], exclude=staged["exclude"], **FNS)
    cc = staged["cache"]
    rows = C._read_jsonl(cc / B.BGX_ROWS_FILE)
    cands = B.view_candidates(rows)
    # fake_view: detection 0 most likely rear, detection 1 most likely no source
    assert cands and {c["detection"] for c in cands} == {0} and len(cands) == len(rows)
    sheets, key_path = staged["tmp"] / "sheets", staged["tmp"] / "_key" / "bgxview_map.json"
    counts = B.view_sheets(cc, sheets, key_path, scratch=staged["tmp"] / "scratch", data_root=staged["root"],
                           tries=2, feasible_only=False)
    assert counts["panels"] == len(cands) and counts["infeasible_as_rear"] == 0
    assert not (staged["tmp"] / "scratch").exists()
    key = json.loads(key_path.read_text())
    assert key["n"] == len(cands) and sorted(key["items"]) == [f"v_{i:04d}" for i in range(len(cands))]
    assert (sheets / "README.txt").is_file() and len(list(sheets.glob("bgxview_*.jpg"))) == 1
    assert "rear" in (sheets / "README.txt").read_text()
    feas = B.view_sheets(cc, staged["tmp"] / "sheets2", staged["tmp"] / "k2.json", scratch=staged["tmp"] / "scr2",
                         data_root=staged["root"], tries=2)
    assert feas["panels"] + feas["infeasible_as_rear"] == len(cands) and not (staged["tmp"] / "scr2").exists()
    # answers: rear conf 3, rear conf 1, front, side ...
    ids = sorted(key["items"])
    kinds = [("rear", 3), ("rear", 1), ("front", 2), ("side", 3)]
    ans = {vid: {"view": kinds[i % 4][0], "exhaust_end": "right", "conf": kinds[i % 4][1]} for i, vid in enumerate(ids)}
    with pytest.raises(ValueError, match="cover"):
        B.integrate_views(cc, key_path, [_answers(staged["tmp"], dict(list(ans.items())[:-1]))],
                          data_root=staged["root"], tries=2)
    stale = {"key": "bgx:kv_0/gone.jpg", "split": "train", "bbox": [1, 2, 3, 4], "bins": {"3": [1, 1]},
             "rule": C.FEASIBILITY_RULE}
    with open(cc / C.FEASIBILITY_FILE, "a") as fh:
        fh.write(json.dumps(stale) + "\n")
    other = {"key": "c1_pakistan:never.jpg", "detection": 0, "label": "r"}       # another dataset's label: kept
    (cc / C.VIEW_LABELS_FILE).write_text(json.dumps(other) + "\n")
    rec = B.integrate_views(cc, key_path, [_answers(staged["tmp"], ans)], data_root=staged["root"], tries=2)
    want = {"rear": "r", "front": "f", "side": "u"}
    expect = {vid: ("u" if (a["view"] == "rear" and a["conf"] < 2) else want[a["view"]]) for vid, a in ans.items()}
    assert rec["labels"] == dict(Counter(expect.values())) and rec["n_checked"] == len(ids)
    assert rec["feasibility"]["stale_keys_removed"] == 1 and "train" in rec["source_frames"]
    assert all(r["key"] != stale["key"] for r in C._iter_jsonl(cc / C.FEASIBILITY_FILE))
    review = json.loads((cc / B.VIEW_REVIEW_FILE).read_text())
    assert {"what", "n_checked", "n_changed", "changes"} <= set(review)
    assert set(review["changes"][0]) == {"key", "detection", "split", "old", "new", "reason"}
    labels = {(r["key"], r["detection"]): r["label"] for r in B.bgx_view_labels(cc)}
    for vid, it in key["items"].items():
        assert labels[(it["key"], it["detection"])] == expect[vid]
    got = {(r["key"], di): d.get("view_label") for r in C._read_jsonl(cc / B.BGX_ROWS_FILE)
           for di, d in enumerate(r["detections"])}
    assert all(got[k] == v for k, v in labels.items())
    assert (cc / B.VIEW_LABELS_BACKUP).read_text() == json.dumps(other) + "\n"
    assert C._read_jsonl(cc / C.VIEW_LABELS_FILE)[0] == other
    # a re-integration re-applies the labels by key and box
    rec2 = B.integrate(cc, paths, staged["map"], data_root=staged["root"], exclude=staged["exclude"], **FNS)
    assert rec2["counts"]["view_labels"] == {"applied": len(labels), "unmatched": 0}
    got2 = {(r["key"], di): d.get("view_label") for r in C._read_jsonl(cc / B.BGX_ROWS_FILE)
            for di, d in enumerate(r["detections"])}
    assert all(got2[k] == v for k, v in labels.items())
    assert not B.view_candidates(C._read_jsonl(cc / B.BGX_ROWS_FILE))      # labelled vehicles are not asked again


def _answers(tmp_path, items, name="bgxview_A_p1.json"):
    path = tmp_path / name
    path.write_text(json.dumps({"grader": "A", "items": items}))
    return path


def test_view_label_of_answers():
    a = lambda v, c: {"view": v, "conf": c, "exhaust_end": "unknown"}  # noqa: E731
    assert B.view_label_of([a("rear", 2)]) == "r" and B.view_label_of([a("rear", 3), a("rear", 2)]) == "r"
    assert B.view_label_of([a("rear", 1)]) == "u" and B.view_label_of([a("rear", 3), a("side", 3)]) == "u"
    assert B.view_label_of([a("front", 1)]) == "f" and B.view_label_of([a("unclear", 3)]) == "u"
    assert B.view_label_of([]) == "u"


def test_a_windowed_recording_drops_its_smoke_window_and_the_neighbours():
    """Ruling 74: a merged recording staged in 300 s windows counts each window as a source; a smoke window drops
    itself and the windows next to it, the rest of the recording stays.  Other sources still drop whole (ruling 70)."""
    flags = [B.WINDOWED_FLAG]
    key, staging = {}, {}
    for n, (src, seg, fl) in enumerate([("hf", 0, flags), ("hf", 1, flags), ("hf", 2, flags), ("hf", 3, flags),
                                        ("hf", 4, flags), ("kv", 0, []), ("kv", 0, [])]):
        sid = f"g_{n}"
        key[sid] = {"id": f"f{n}", "source_id": src}
        staging[f"f{n}"] = {"segment": seg, "flags": fl}
    screen = {"kept": ["g_0", "g_1", "g_2", "g_4", "g_5"], "dropped": {"g_3": "smoke", "g_6": "doubtful+smoke"}}
    drops, summary = B.smoke_drops(screen, key, staging)
    assert drops == {"g_2": "smoke_window", "g_4": "smoke_window", "g_5": "smoke_source"}
    assert summary["smoke_sources"] == ["kv"] and summary["smoke_windows"] == {"hf": [3]}
    assert summary["windows_dropped"] == {"hf": [2, 4]}


def test_hand_drops_and_forced_u_overrides(staged, monkeypatch):
    """Ruling 77: a frame dropped by hand leaves the rows and the screen at every later integration; a forced-u id is
    labelled u whatever its answers; a label whose frame is gone is reported, not applied."""
    _lenient_core(monkeypatch)
    paths = _write_verdicts(staged["tmp"], staged["verdicts"])
    cc = staged["cache"]
    B.integrate(cc, paths, staged["map"], data_root=staged["root"], exclude=staged["exclude"], **FNS)
    key_path = staged["tmp"] / "_key" / "bgxview_map.json"
    B.view_sheets(cc, staged["tmp"] / "sheets", key_path, scratch=staged["tmp"] / "scratch",
                  data_root=staged["root"], tries=2, feasible_only=False)
    key = json.loads(key_path.read_text())
    ids = sorted(key["items"])
    gone = key["items"][ids[0]]["key"]
    with pytest.raises(ValueError, match="not bgx keys"):
        B.add_frame_drops(cc, ["c1_pakistan:x.jpg"], "no", "test")
    B.add_frame_drops(cc, [gone], "possible real exhaust haze", "ruling 77")
    rec = B.integrate(cc, paths, staged["map"], data_root=staged["root"], exclude=staged["exclude"], **FNS)
    assert rec["counts"]["hand_dropped"] == 1 and rec["dropped"]["hand"] == {gone: "possible real exhaust haze"}
    keys = {r["key"] for r in C._read_jsonl(cc / B.BGX_ROWS_FILE)}
    assert gone not in keys and gone not in C.load_bgx_screen(cc)
    ans = {vid: {"view": "rear", "exhaust_end": "right", "conf": 3} for vid in ids}
    with pytest.raises(ValueError, match="overrides"):
        B.integrate_views(cc, key_path, [_answers(staged["tmp"], ans)], data_root=staged["root"], tries=2,
                          force_u={"v_9999": "x"})
    rec = B.integrate_views(cc, key_path, [_answers(staged["tmp"], ans)], data_root=staged["root"], tries=2,
                            force_u={ids[1]: "ambiguous"})
    labels = {(r["key"], r["detection"]): r["label"] for r in B.bgx_view_labels(cc)}
    it = key["items"][ids[1]]
    assert labels[(it["key"], it["detection"])] == "u" and rec["forced_u"] == {ids[1]: "ambiguous"}
    assert rec["not_in_rows"] == [gone] and rec["labels"]["r"] == len(ids) - 1
    assert "forced u" in next(c["reason"] for c in rec["changes"] if c["key"] == it["key"])

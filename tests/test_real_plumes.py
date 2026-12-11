"""Round 5 (rulings 73 / 76): the real-plume library -- pool, plume-box sheets, extraction, element caps."""

from __future__ import annotations

import json

import cv2
import numpy as np
import pytest

from mlcore.training import composite_dataset as C
from mlcore.training import real_plumes as RP


def test_grid_cells_parse_ranges_and_lists():
    assert RP.parse_cell("A1") == (0, 0) and RP.parse_cell("l8") == (11, 7)
    assert RP.parse_cells("F5:G6") == {(5, 4), (6, 4), (5, 5), (6, 5)}
    assert RP.parse_cells(["F5-F6", "A1"]) == {(5, 4), (5, 5), (0, 0)}
    assert RP.parse_cells("B2, C3") == {(1, 1), (2, 2)} and RP.parse_cells(None) == set()
    with pytest.raises(ValueError):
        RP.parse_cell("M1")
    with pytest.raises(ValueError):
        RP.parse_cell("A9")
    m = RP.cells_mask({(0, 0)}, (80, 120))
    assert m.sum() == 10 * 10 and m[:10, :10].all()


def test_fill_from_boundary_is_exact_on_known_pixels_and_smooth_inside():
    yy, xx = np.mgrid[0:64, 0:96].astype(np.float32)
    img = np.stack([xx / 96.0, yy / 64.0, 0.5 + 0 * xx], -1)
    known = np.ones((64, 96), bool)
    known[20:44, 30:70] = False
    out = RP.fill_from_boundary(img, known)
    assert np.array_equal(out[known], img[known])
    assert float(np.abs(out[~known] - img[~known]).max()) < 0.08          # a linear ramp is recovered closely


def _scene(colour):
    h, w = 480, 640
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(0)
    bg = np.clip(np.stack([90 + 0.1 * xx, 100 + 0.05 * yy, 110 + 0.02 * xx], -1) + rng.normal(0, 3, (h, w, 3)),
                 0, 255).astype(np.uint8)
    g = np.exp(-(((xx - 320) / 70) ** 2 + ((yy - 300) / 40) ** 2)).astype(np.float32)
    noise = cv2.GaussianBlur(rng.random((h, w)).astype(np.float32), (0, 0), 6)
    noise = (noise - noise.min()) / (noise.max() - noise.min())
    alpha = np.clip(0.8 * g * (0.5 + noise), 0, 1)
    lin = C.to_linear(bg)
    img = np.clip(C.to_srgb(alpha[..., None] * colour + (1 - alpha[..., None]) * lin), 0, 255).astype(np.uint8)
    cells = {(c, r) for c in range(RP.GRID_COLS) for r in range(RP.GRID_ROWS)
             if (alpha[slice(*RP.cell_rect((c, r), img.shape)[1::2]),
                       slice(*RP.cell_rect((c, r), img.shape)[0::2])] >= 0.02).mean() > 0.01}
    return bg, img, alpha, cells


@pytest.mark.parametrize("name, colour", [("soot", (0.01, 0.01, 0.012)), ("mist", (0.6, 0.6, 0.6)),
                                          ("grey", (0.3, 0.3, 0.3))])
def test_extraction_recovers_a_known_alpha_over_a_predictable_background(name, colour):
    """I = a S + (1 - a) B over a smooth background: the alpha comes back (shape and mass), the polarity is the
    plume's, nothing is rejected; the same cells of the clean frame are rejected (no plume)."""
    bg, img, alpha, cells = _scene(np.asarray(colour, np.float32))
    el = RP.extract_plume(img, cells, (6, 5))
    est = np.zeros_like(alpha)
    x0, y0, x1, y1 = el["rect"]
    est[y0:y1, x0:x1] = el["alpha"]
    reg = RP.cells_mask(cells, img.shape)
    assert np.corrcoef(alpha[reg], est[reg])[0, 1] > 0.98
    assert 0.85 < est.sum() / alpha.sum() < 1.25
    darker = float(np.mean(colour)) < float(C.to_linear(bg).mean())      # grey 0.3 is lighter than this road
    assert el["polarity"] == ("dark" if darker else "light")
    assert el["ok"] and not el["rejects"] and el["metrics"]["snr"] > RP.REJECT["thin_snr"]
    neg = RP.extract_plume(bg, cells, (6, 5))
    assert not neg["ok"] and "thin_snr" in neg["rejects"]
    ax, ay = el["anchor"]
    assert 0 <= ax <= el["alpha"].shape[1] and 0 <= ay <= el["alpha"].shape[0]
    assert abs(np.hypot(*el["direction"]) - 1.0) < 1e-3


def test_pool_rules_vapour_notes_sources_and_caps(tmp_path):
    """Ruling 76: exhaust / real photo not false / cutout good / conf >= 2 from every grader, no condensation or
    vapour note; the source is the manifest's from_video else page_url; at most box_cap frames of a source go to the
    plume-box sheets, the most different."""
    frames = tmp_path / "data"
    frames.mkdir()
    key, manifest, grades = {}, [], {}
    rng = np.random.default_rng(1)
    for n in range(9):
        sid, mid = f"s_{n:04d}", f"m{n}"
        img = (rng.random((36, 64, 3)) * 255).astype(np.uint8) if n % 2 else np.full((36, 64, 3), 20 * n, np.uint8)
        cv2.imwrite(str(frames / f"{mid}.png"), img)
        key[sid] = {"id": mid, "file": f"{mid}.png", "sha256": None}
        manifest.append({"id": mid, "from_video": "v1" if n < 6 else None, "page_url": f"p{n}", "frame_time": n})
        grades[sid] = {"verdict": "exhaust", "real_photo": True, "cutout": "good", "conf": 3, "note": ""}
    grades["s_0006"]["note"] = "white condensation in cold air"
    grades["s_0007"]["cutout"] = "poor"
    grades["s_0008"]["real_photo"] = None                                  # not false: eligible
    (tmp_path / "map.json").write_text(json.dumps(key))
    (tmp_path / "g1.json").write_text(json.dumps({"grader": "p1", "items": grades}))
    (tmp_path / "man.jsonl").write_text("\n".join(json.dumps(r) for r in manifest) + "\n")
    spec = {"name": "s2", "map": "map.json", "grades": ["g1.json"], "root": "data", "manifest": "man.jsonl",
            "source_fields": ["from_video", "page_url"]}
    cands, counts = RP.pool_candidates(spec, tmp_path)
    assert [c["screen_id"] for c in cands] == [f"s_{n:04d}" for n in (0, 1, 2, 3, 4, 5, 8)]
    assert counts["vapour_note"] == 1 and counts["not_eligible"] == 1 and counts["sources"] == 2
    pool = RP.select_pool([spec], tmp_path, box_cap=3)
    assert {k: pool["counts"][k] for k in ("eligible", "sources", "boxed")} == {"eligible": 7, "sources": 2, "boxed": 4}
    v1 = [f for f in pool["frames"] if f["source"] == "v1"]
    assert len(v1) == 3 and all(f["source_frames"] == 6 and f["element_cap"] == 3 for f in v1)
    # ruling 78: an x screen (frames by template, more required fields) sharing a video with s2 -- one source, the
    # larger cap for all of its frames
    xkey, xgr = {}, {}
    for n in range(4):
        sid = f"x_{n:04d}"
        cv2.imwrite(str(frames / f"{sid}.jpg"), np.full((36, 64, 3), 40 * n, np.uint8))
        xkey[sid] = {"video": "https://www.youtube.com/watch?v=abcdefghijk" if n < 3 else "v9", "t": float(n)}
        xgr[sid] = {"verdict": "exhaust", "real_photo": True, "cutout": "good", "conf": 2, "emitter": "tailpipe",
                    "vapour": False, "note": ""}
    xgr["x_0001"]["vapour"] = True
    xgr["x_0002"]["emitter"] = "stack"
    (tmp_path / "xmap.json").write_text(json.dumps({"items": xkey}))
    (tmp_path / "xg.json").write_text(json.dumps({"items": xgr}))
    for r in manifest[:2]:
        r["from_video"] = "https://youtu.be/abcdefghijk"
    (tmp_path / "man.jsonl").write_text("\n".join(json.dumps(r) for r in manifest) + "\n")
    xspec = {"name": "x", "map": "xmap.json", "grades": ["xg.json"], "root": "data", "frame_template": "{sid}.jpg",
             "require": {"emitter": ["tailpipe"], "vapour": [False]}, "source_fields": ["video"], "time_field": "t",
             "element_cap": 10, "box_cap": 10}
    pool = RP.select_pool([spec, xspec], tmp_path)
    assert pool["per_screen"][1]["eligible"] == 2 and pool["counts"]["sources_in_several_screens"] == 1
    yt = [f for f in pool["frames"] if f["source"] == "yt:abcdefghijk"]
    assert {f["screen_id"] for f in yt} == {"s_0000", "s_0001", "x_0000"} and all(f["element_cap"] == 10 for f in yt)
    assert RP.source_key("https://www.youtube.com/shorts/abcdefghijk") == "yt:abcdefghijk"
    listed = dict(spec, ids=["s_0007"])
    assert "s_0007" in {c["screen_id"] for c in RP.pool_candidates(listed, tmp_path)[0]}
    assert RP.STACK_HINT.search("rising from the bed stack") and not RP.STACK_HINT.search("from the tailpipe")


def test_farthest_first_picks_the_most_different():
    d = np.array([[0.0], [0.1], [5.0], [5.1], [10.0]])
    assert RP.farthest_first(d, 3, 0) == [0, 4, 2] and RP.farthest_first(d, 9, 0) == [0, 1, 2, 3, 4]


def test_plumebox_sheets_key_answers_and_regions(tmp_path):
    img = np.full((360, 640, 3), 100, np.uint8)
    path = tmp_path / "f.jpg"
    cv2.imwrite(str(path), img)
    out = RP.make_plumebox_sheets([{"ref": "bgx:g_0001", "path": str(path), "sha256": RP._sha256(path)}], None,
                                  tmp_path / "sheets", tmp_path / "_key" / "pb.json", name="t")
    assert out["sheets"] == 1 and (tmp_path / "sheets" / "p_0000.jpg").is_file()
    readme = (tmp_path / "sheets" / "README.txt").read_text()
    assert "plume_cells" in readme and "emitter" in readme and "A-L" in readme
    key = json.loads((tmp_path / "_key" / "pb.json").read_text())
    assert key["items"]["p_0000"]["ref"] == "bgx:g_0001" and key["items"]["p_0000"]["shape"] == [360, 640]
    with pytest.raises(ValueError):
        RP.make_plumebox_sheets([{"ref": "x", "path": str(path), "sha256": "0" * 64}], None, tmp_path / "s2",
                                tmp_path / "k2.json")
    a = {"status": "ok", "plume_cells": ["F5:G6"], "exhaust_cell": "F6", "vehicle_cells": ["D3:F6"],
         "emitter": "tailpipe", "conf": 3}
    b = dict(a, plume_cells=["F5:H6"], exhaust_cell="G6")
    for n, ans in (("A", a), ("B", b)):
        (tmp_path / f"pb_{n}.json").write_text(json.dumps({"grader": n, "items": {"p_0000": ans}}))
    got = RP.load_plumebox_answers([tmp_path / "pb_A.json", tmp_path / "pb_B.json"], key["items"])
    reg = RP.region_of(got["p_0000"])
    assert reg["exhaust"] == (5, 5) and (7, 4) in reg["plume"] and reg["emitter"] == "tailpipe"
    assert RP.region_of([dict(got["p_0000"][0], status="skip")]) is None
    assert RP.region_of([got["p_0000"][0], dict(got["p_0000"][1], exhaust=(9, 1))]) is None
    assert RP.region_of([got["p_0000"][0], dict(got["p_0000"][1], emitter="stack")])["emitter"] is None
    (tmp_path / "bad.json").write_text(json.dumps({"items": {"p_9999": a}}))
    with pytest.raises(ValueError):
        RP.load_plumebox_answers([tmp_path / "bad.json"], key["items"])


def test_emitter_tag_and_element_cap():
    assert RP.emitter_of("stack", 0, (0, 1), None) == ("stack", "graders")
    assert RP.emitter_of(None, 10.0, (0.1, -0.9), (0, 0, 100, 100)) == ("stack", "geometry")
    assert RP.emitter_of(None, 90.0, (0.9, -0.1), (0, 0, 100, 100)) == ("tailpipe", "geometry")
    rng = np.random.default_rng(0)
    metas, alphas = [], {}
    for n in range(5):
        a = rng.random((20 + 5 * n, 30)).astype(np.float32)
        m = {"id": f"x_{n}", "ok": n != 4, "source": {"source": "v1"}, "metrics": {"residual": 0.1 * n},
             "polarity": "dark", "s_rgb": [0.02, 0.02, 0.02], "ambient_y": 0.2, "direction": [1.0, 0.0]}
        metas.append(m)
        alphas[m["id"]] = a
    metas.append({**metas[0], "id": "x_9", "source": {"source": "v2"}})
    alphas["x_9"] = alphas["x_0"]
    keep = RP.cap_elements(metas, alphas, cap=2)
    assert "x_0" in keep and "x_9" in keep and "x_4" not in keep and len(keep) == 3


def test_extract_library_end_to_end(tmp_path):
    """Graded plume boxes -> elements (alpha PNG, source crop, meta with emitter and anchor) -> library.json with the
    per-source selection; a cluttered background is not extracted."""
    _bg, img, _alpha, cells = _scene(np.asarray((0.01, 0.01, 0.012), np.float32))
    srcs = []
    for n in range(3):
        path = tmp_path / f"f{n}.png"
        cv2.imwrite(str(path), img)
        srcs.append({"ref": f"s2:s_{n:04d}", "path": str(path), "sha256": RP._sha256(path), "source": "v1"})
    RP.make_plumebox_sheets(srcs, None, tmp_path / "sheets", tmp_path / "key.json")
    cols = sorted({c for c, _ in cells})
    rows = sorted({r for _, r in cells})
    rng = f"{RP.COL_NAMES[cols[0]]}{rows[0] + 1}:{RP.COL_NAMES[cols[-1]]}{rows[-1] + 1}"
    ans = {"p_0000": {"status": "ok", "plume_cells": [rng], "exhaust_cell": "G6", "vehicle_cells": [],
                      "emitter": "tailpipe", "behind": "plain", "conf": 3},
           "p_0001": {"status": "ok", "plume_cells": [rng], "exhaust_cell": "G6", "vehicle_cells": [],
                      "emitter": "tailpipe", "behind": "cluttered", "conf": 3},
           "p_0002": {"status": "ok", "plume_cells": [rng], "exhaust_cell": "G6", "vehicle_cells": [],
                      "emitter": "stack", "behind": "plain", "conf": 3}}
    (tmp_path / "a.json").write_text(json.dumps({"grader": "A", "items": ans}))
    lib = RP.extract_library(tmp_path / "key.json", [tmp_path / "a.json"], None, tmp_path / "lib")
    assert lib["counts"]["cluttered_background"] == 1 and lib["counts"]["ok"] == 1
    assert lib["counts"]["stack_skipped"] == 1 and lib["counts"]["behind:plain:cut"] == 1     # ruling 79: tailpipe only
    assert lib["counts"]["behind:plain:ok"] == 1 and lib["schema"] == RP.PL.LIBRARY_SCHEMA
    assert lib["selected"] == lib["elements"] == lib["tailpipe"] and len(lib["selected"]) == 1
    meta = json.loads((tmp_path / "lib" / "elements" / f"{lib['selected'][0]}.json").read_text())
    assert meta["schema"] == RP.ELEMENT_SCHEMA and meta["emitter"] == "tailpipe" and meta["behind"] == "plain"
    a16 = cv2.imread(str(tmp_path / "lib" / "elements" / meta["alpha_file"]), cv2.IMREAD_UNCHANGED)
    assert a16.dtype == np.uint16 and a16.shape == (meta["rect"][3] - meta["rect"][1], meta["rect"][2] - meta["rect"][0])


def test_plumebox_sheets_by_source_split_in_halves(tmp_path):
    """Ruling 79: a source's frames are numbered together and the two halves meet at a source boundary."""
    srcs = []
    for n, (src, k) in enumerate([("a", 3), ("b", 1), ("c", 4), ("d", 2)]):
        for j in range(k):
            path = tmp_path / f"{src}{j}.png"
            cv2.imwrite(str(path), np.full((40, 60, 3), 10 * n + j, np.uint8))
            srcs.append({"ref": f"s2:{src}{j}", "path": str(path), "source": src, "screen": "s2", "frame_time": j})
    out = RP.make_plumebox_sheets(srcs, None, tmp_path / "sheets", tmp_path / "key.json", by_source=True)
    key = json.loads((tmp_path / "key.json").read_text())["items"]
    order = [key[f"p_{i:04d}"]["source"] for i in range(10)]
    assert all(order[i] == order[i + 1] or order[i] not in order[i + 1:] for i in range(9))   # sources contiguous
    a, b = out["halves"]
    assert a["n"] + b["n"] == 10 and a["last"] < b["first"]
    assert key[a["last"]]["source"] != key[b["first"]]["source"] and abs(a["n"] - 5) <= 2
    assert "half A" in (tmp_path / "sheets" / "README.txt").read_text()


def test_standin_library_is_a_loadable_library_in_both_splits(tmp_path):
    """Generator 5.0.0's stand-in library (tests and smoke renders only): schema-identical to a cut one, every
    element tailpipe and placeable, sources in both splits; the truth mode keeps each composite's true alpha."""
    lib = RP.make_standin_library(tmp_path / "lib", n=6, seed=2, per_source=2, extract=False, min_val_sources=1)
    assert lib["standin"] and lib["cut"] == "truth" and len(lib["selected"]) == 6
    L = RP.PL.PlumeLibrary(tmp_path / "lib")
    assert len(L) == 6 and {r["split"] for r in L.records} == {"train", "val"}
    for r in L.records:
        m = r["meta"]
        a = L.alpha(r)
        assert m["emitter"] == "tailpipe" and m["source"]["screen"] == "standin" and m["vehicle_rect"]
        ax, ay = m["anchor"]
        assert 0 <= ax < a.shape[1] and 0 <= ay < a.shape[0] and abs(np.hypot(*m["direction"]) - 1.0) < 1e-3
    # the same frame, cut: a smooth scene, a light plume -- the matte recovers it
    rng = np.random.default_rng(4)
    fr = RP.standin_frame(rng, RP.standin_alpha(rng), "light", 1.0)
    el = RP.extract_plume(fr["img"], fr["plume"], fr["exhaust"], fr["vehicle"])
    x0, y0, x1, y1 = el["rect"]
    t = fr["alpha"][y0:y1, x0:x1]
    sup = (t > 0.02) | (el["alpha"] > 0.02)
    assert el["polarity"] == "light" and float(np.corrcoef(t[sup], el["alpha"][sup])[0, 1]) > 0.7

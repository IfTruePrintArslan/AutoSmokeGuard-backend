"""The evaluation protocol for real footage: source folds, a frozen final test, envelope flags.

Every number this project reports about real footage must come from sources the
model (and every threshold, rule constant or ROI choice) never saw.  This module
fixes, once, which source plays which role, and writes it to the committed
``protocol_splits.json`` (relative paths + sha256, no pixels):

``final_test``
    A small group of whole sources, drawn once with a fixed seed, stratified by
    type.  Never trained on, never tuned on; each finalist is scored on it
    exactly once.
``tune`` folds 0..K-1
    Every other source, dealt into K folds by source, stratified by type.  Any
    choice (threshold, rule constant, ROI geometry) is selected leave-one-source-out
    inside this pool; source-fold fine-tunes train on K-1 folds and are scored on
    the held-out fold.

Items whose framing is outside the product's envelope (a tailpipe/tyre close-up
with no vehicle in frame; ``OUT_OF_ENVELOPE_SOURCES``) stay in the corpus but are
flagged, and never count toward the headline smoky recall in either direction.

Two sources are not eligible for the final test, and that choice is recorded:
``src_ia_smoketypes`` (48 clips, the largest source by far) and
``src_ia_dieselpull`` (8 of the 12 stack-source clips).  Freezing either would
leave the tuning pool with almost nothing of that type; both were also examined
frame by frame in the Phase 1 diagnosis.
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from . import finetune_data as FD

SCHEMA = "asg.protocol_splits/1"
DEFAULT_PROTOCOL_PATH: Path = Path(__file__).resolve().with_name("protocol_splits.json")
SEED = 20261201
K = 5
#: Framing outside a roadside/traffic camera's envelope: no vehicle in frame.
OUT_OF_ENVELOPE_SOURCES = frozenset({"src_px_exhaust_pipe_closeup"})
#: Not drawable into the final test (see the module docstring).
FINAL_TEST_INELIGIBLE = frozenset({"src_ia_smoketypes", "src_ia_dieselpull"}) | OUT_OF_ENVELOPE_SOURCES
#: Share of each stratum's eligible sources frozen into the final test.
FINAL_SHARE = 0.20
#: Sources that are the same *scene* (same place, same camera position) although
#: ``groups.json`` links them to different raw videos.  Folds and the final test
#: are drawn over scenes, so a scene can never sit on both sides.  Each merge was
#: confirmed by eye after a cross-source frame-NCC scan (all pairs >= 0.78 were
#: inspected; only this one is the same scene -- the rest are composition look-alikes).
SCENE_MERGES = {
    "src_N280_dhaka_traffic_elevated_a": "scene:dhaka_overpass",
    "src_N281_dhaka_traffic_elevated_b": "scene:dhaka_overpass",
}
#: Same-scene pairs found *after* the draw was frozen, by a pan/zoom-robust scan
#: (ORB features + RANSAC homography inliers between every cross-scene pair;
#: this pair had 96 inliers, the next-best pair 32 and every pair >= 17 was
#: checked by eye and is a texture look-alike).  Frame-NCC missed it because the
#: camera pans between the two clips.  Both sources already sit in the same role
#: and fold, so the draw stands; the merge relabels the scene, which is the unit
#: of leave-one-scene-out selection and of the clustered bootstrap.
#: :func:`build_protocol` refuses a draw in which a post-draw merge would straddle
#: roles or folds -- such a merge must move to ``SCENE_MERGES`` and the draw be redone.
POST_DRAW_SCENE_MERGES = {
    "src_px_neg_indian_street": "scene:mumbai_flyover",
    "src_px_neg_mumbai_street": "scene:mumbai_flyover",
}


def scene_of(source: str) -> str:
    """The grouping unit for folds and the final test (the draw uses ``SCENE_MERGES`` only)."""
    return SCENE_MERGES.get(source, source)


def scene_label(source: str) -> str:
    """The scene an item belongs to for selection and CIs: both merge tables applied."""
    return POST_DRAW_SCENE_MERGES.get(source, scene_of(source))


def _stratum(items: Sequence[Mapping[str, Any]]) -> str:
    """A source's type: its majority (label, kind)."""
    label, kind = Counter((i["label"], i["kind"]) for i in items).most_common(1)[0][0]
    return f"{label}:{kind}"


def collect_items(splits: Mapping[str, Any], data_root: Path) -> list[dict[str, Any]]:
    """Every corpus clip and every ``eval_extra`` photo, with label, kind, source and sha256."""
    data_root = Path(data_root)
    items = []
    for c in splits["eval_clips"]:
        items.append({"id": c["clip"], "media": "clip", "path": c["path"], "source": c["source"],
                      "label": c["label"], "kind": c["kind"], "mlop_split": c["split"],
                      "sha256": FD.sha256_file(data_root / c["path"])})
    extra = data_root / FD.EVAL_EXTRA_SUBDIR
    for p in sorted(extra.glob("*.jpg")) if extra.is_dir() else []:
        clean = "clean" in p.stem
        items.append({"id": f"extra:{p.stem}", "media": "photo", "path": f"{FD.EVAL_EXTRA_SUBDIR}/{p.name}",
                      "source": f"extra:{p.stem}", "label": "neg" if clean else "pos",
                      "kind": "photo_clean" if clean else "photo_smoky", "mlop_split": None,
                      "sha256": FD.sha256_file(p)})
    return items


def build_protocol(items: Sequence[Mapping[str, Any]], seed: int = SEED, k: int = K) -> dict[str, Any]:
    """Assign every source to ``final_test`` or a tuning fold (see the module docstring)."""
    by_src: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for it in items:
        by_src[scene_of(it["source"])].append(it)
    strata: dict[str, list[str]] = defaultdict(list)
    for s, its in sorted(by_src.items()):
        strata[_stratum(its)].append(s)
    rng = np.random.default_rng(seed)
    role: dict[str, str] = {}
    fold: dict[str, int | None] = {}
    plan = {}
    for st in sorted(strata):
        srcs = sorted(strata[st])
        eligible = [s for s in srcs if not ({i["source"] for i in by_src[s]} & FINAL_TEST_INELIGIBLE)]
        order = [eligible[i] for i in rng.permutation(len(eligible))]
        n_final = int(round(FINAL_SHARE * len(eligible))) if len(eligible) >= 3 else (1 if len(eligible) == 2 else 0)
        if st.startswith("pos:photo") or st.startswith("neg:photo"):
            n_final = min(1, len(eligible))
        final = set(order[:n_final])
        for s in srcs:
            role[s] = "final_test" if s in final else "tune"
        plan[st] = {"sources": len(srcs), "eligible_for_final": len(eligible), "final_test": sorted(final)}
        # Deal this stratum's tuning sources into folds, largest first, always to
        # the fold with the fewest items of this stratum (ties: fewest items overall).
        tune = [s for s in srcs if s not in final]
        tune = sorted(tune, key=lambda s: (-len(by_src[s]), float(rng.random())))
        for s in tune:
            load = [(sum(len(by_src[x]) for x in fold if fold[x] == f and x in tune),
                     sum(len(by_src[x]) for x in fold if fold[x] == f)) for f in range(k)]
            fold[s] = int(min(range(k), key=lambda f: load[f]))
        for s in final:
            fold[s] = None
    out_items = []
    for it in items:
        s = scene_of(it["source"])
        out_items.append({**it, "scene": scene_label(it["source"]), "role": role[s], "fold": fold[s],
                          "in_envelope": it["source"] not in OUT_OF_ENVELOPE_SOURCES})
    placed: dict[str, set] = defaultdict(set)
    for it in out_items:
        placed[it["scene"]].add((it["role"], it["fold"]))
    straddle = sorted(s for s, v in placed.items() if len(v) > 1)
    if straddle:
        raise ValueError(f"post-draw scene merge straddles roles/folds: {straddle}; move it to SCENE_MERGES")
    out_items.sort(key=lambda i: (i["role"], -1 if i["fold"] is None else i["fold"], i["source"], i["id"]))
    return {
        "schema": SCHEMA, "seed": seed, "k": k, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "final_share": FINAL_SHARE, "final_test_ineligible": sorted(FINAL_TEST_INELIGIBLE),
        "out_of_envelope_sources": sorted(OUT_OF_ENVELOPE_SOURCES),
        "scene_merges": dict(SCENE_MERGES), "post_draw_scene_merges": dict(POST_DRAW_SCENE_MERGES),
        "strata": plan, "items": out_items,
    }


def load_protocol(path: Path = DEFAULT_PROTOCOL_PATH) -> dict[str, Any]:
    data = json.loads(Path(path).read_text())
    if data.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema {data.get('schema')!r}, expected {SCHEMA!r}")
    return data


def items_where(protocol: Mapping[str, Any], role: str | None = None, fold: int | None = None,
                exclude_fold: int | None = None) -> list[dict[str, Any]]:
    """Items by role and fold (``exclude_fold`` gives a fold's training complement)."""
    out = []
    for it in protocol["items"]:
        if role is not None and it["role"] != role:
            continue
        if fold is not None and it["fold"] != fold:
            continue
        if exclude_fold is not None and it["fold"] == exclude_fold:
            continue
        out.append(it)
    return out


def summary(protocol: Mapping[str, Any]) -> dict[str, Any]:
    """Counts per role/fold and type, items and sources -- for the report."""
    out: dict[str, Any] = {}
    for it in protocol["items"]:
        key = "final_test" if it["role"] == "final_test" else f"fold{it['fold']}"
        d = out.setdefault(key, {"items": Counter(), "sources": defaultdict(set)})
        t = f"{it['label']}:{it['kind']}" + ("" if it["in_envelope"] else ":OUT")
        d["items"][t] += 1
        d["sources"][t].add(it["scene"])
    return {k: {t: f"{v['items'][t]} items / {len(v['sources'][t])} src" for t in sorted(v["items"])}
            for k, v in sorted(out.items())}


def write_protocol(protocol: Mapping[str, Any], path: Path = DEFAULT_PROTOCOL_PATH) -> None:
    FD.write_splits(protocol, path)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse  # noqa: PLC0415

    ap = argparse.ArgumentParser(prog="python -m mlcore.training.protocol", description=__doc__.split("\n")[0])
    ap.add_argument("--splits", default=str(FD.DEFAULT_SPLITS_PATH))
    ap.add_argument("--data-root", default=str(FD.DEFAULT_DATA_ROOT))
    ap.add_argument("--out", default=str(DEFAULT_PROTOCOL_PATH))
    args = ap.parse_args(argv)
    proto = build_protocol(collect_items(FD.load_splits(Path(args.splits)), Path(args.data_root)))
    write_protocol(proto, Path(args.out))
    print(json.dumps(summary(proto), indent=1))
    print(json.dumps(proto["strata"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

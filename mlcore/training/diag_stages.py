"""Where does the product lose a smoky clip, or let a clean one alarm?

For one image or video this traces every stage of :func:`mlcore.pipeline.analyze_media`
and records, for **every** exhaust ROI (not only the ones that fired):

* the detection (class, confidence, box) and its track,
* the ROI the product cut (``VehicleDetector.exhaust_roi``),
* the segmenter's response inside it (mean / p95 / max probability),
* the four acceptance features against their thresholds -- area ratio, largest
  blob ratio, largest blob pixels against the *resolution-scaled* floor
  (:func:`mlcore.pipeline.smoke_blob_floor`), smoke density -- and which of them
  failed,
* the persistence evidence of every track (hits, longest run, hit fraction).

It does not re-implement the decision.  Frames go through the product's own
``_FrameAnalyzer.process`` and ``VehicleTracker``; the ROI measurements are then
repeated with the same product functions, and :class:`ParityError` is raised if
a single ROI's fire/no-fire verdict disagrees with the product's.  So the trace
is the product, annotated.

:func:`attribute` then names the first stage that lost a smoky item:

``a_no_vehicle``     the detector found (almost) nothing to cut an ROI from
``b_roi_geometry``   strong full-frame smoke response lies outside every ROI
``c_weak_response``  ROIs exist but the segmenter barely responds in them
``d_rule``           the response is real but a four-condition gate blocks it
``e_persistence``    ROIs fired but no track was persistent enough

and, for a clean item that alarmed, what fired and by how much it cleared each
gate.  The attribution is a first pass to be checked against the contact sheets
(:func:`contact_sheet`), which show the frame, every ROI and its mask, and a
full-frame segmenter heat map -- the plume's location is a visual judgement the
trace alone cannot make.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np

from .. import pipeline as P
from ..config import MLConfig
from ..intensity import extract_features, smoke_density
from ..preprocess import crop as crop_region
from ..preprocess import iter_frames, load_image, media_kind
from ..tracking import VehicleTracker, persistent_tracks

logger = logging.getLogger("asg.ml")

SCHEMA = "asg.diag_stages/1"
CONDITIONS = ("area", "blobr", "blobpx", "density")
STAGES = ("caught", "a_no_vehicle", "b_roi_geometry", "c_weak_response", "d_rule", "e_persistence")
#: A ROI whose limiting condition reaches this share of its threshold counts as
#: "the response is there, a gate stopped it" (d) rather than "weak" (c).
NEAR_FIRE = 0.5
#: Full-frame heat at or above this, outside every ROI, is "plume outside the ROI".
HEAT_THR = 0.5


class ParityError(RuntimeError):
    """The re-measured ROI verdict disagrees with the product's own."""


@dataclass
class RoiRow:
    frame_seq: int
    frame_index: int
    det_i: int
    track_id: int
    cls: str
    conf: float
    bbox: dict
    roi: dict
    measurable: bool
    area: float = 0.0
    blobr: float = 0.0
    blobpx: float = 0.0
    floor: float = 0.0
    density: float = 0.0
    mean_p: float = 0.0
    p95_p: float = 0.0
    max_p: float = 0.0
    fired: bool = False
    passed: dict = field(default_factory=dict)
    closeness: float = 0.0
    limiting: str = ""


def thresholds(floor: float) -> dict[str, float]:
    """The product's acceptance thresholds, read live from :mod:`mlcore.pipeline`."""
    return {"area": P.MIN_SMOKE_AREA_RATIO, "blobr": P.MIN_SMOKE_BLOB_RATIO,
            "blobpx": float(floor), "density": P.MIN_SMOKE_DENSITY}


def gate(values: Mapping[str, float], floor: float) -> tuple[dict[str, bool], float, str]:
    """Per-condition pass, closeness (min value/threshold) and the limiting condition."""
    th = thresholds(floor)
    ratios = {c: float(values[c]) / th[c] if th[c] > 0 else 0.0 for c in CONDITIONS}
    passed = {c: float(values[c]) >= th[c] for c in CONDITIONS}
    limiting = min(ratios, key=ratios.get)
    return passed, float(ratios[limiting]), limiting


def _frames(path: Path, cfg: MLConfig) -> Iterable[tuple[int, float, np.ndarray]]:
    if media_kind(path) == "image":
        return [(0, 0.0, load_image(path))]
    return iter_frames(path, sample_rate=cfg.frame_sample_rate, max_frames=cfg.max_frames,
                       max_seconds=float(cfg.max_video_seconds))


def _heat(segmenter: Any, frame: np.ndarray) -> np.ndarray:
    """Full-frame ms-mean probability map (the PoVSSeg readout) -- where the model sees smoke anywhere."""
    from .eval_povsseg import predict_ms  # noqa: PLC0415

    net = segmenter._ensure_net()
    if net is None:
        return np.zeros(frame.shape[:2], np.float32)
    return predict_ms(net, segmenter.device, frame).astype(np.float32)


def _thumb(frame: np.ndarray, width: int = 640) -> tuple[np.ndarray, float]:
    s = width / float(frame.shape[1])
    return cv2.resize(frame, (width, max(1, int(round(frame.shape[0] * s)))), interpolation=cv2.INTER_AREA), s


def trace(path: Path | str, cfg: MLConfig, analyzer: Any | None = None, keep: int = 6, heat_frames: int = 3,
          with_heat: bool = True) -> dict[str, Any]:
    """Run the product on *path* and record every stage (see the module docstring)."""
    path = Path(path)
    analyzer = analyzer or P._FrameAnalyzer(cfg)
    frames = list(_frames(path, cfg)) if media_kind(path) == "image" else _frames(path, cfg)
    tracker = VehicleTracker()
    rows: list[RoiRow] = []
    kept: list[dict[str, Any]] = []      # frames kept for the contact sheet
    n_frames = 0
    n_with_det = 0
    heat_done = 0
    heat_out = []                         # per heat frame: share of strong heat outside all ROIs
    for seq, (fi, _ts, raw) in enumerate(frames):
        vehicles, working = analyzer.process(raw)
        n_frames += 1
        track_ids = tracker.update(fi, vehicles)
        n_with_det += bool(vehicles)
        boxes = [analyzer.detector.exhaust_roi(v["bbox"], working.shape) for v in vehicles]
        crops = [crop_region(working, b) for b in boxes]
        seg = analyzer.segmenter.segment_many(crops) if crops else []
        floor = P.smoke_blob_floor(working.shape)
        frame_rows = []
        for i, (v, b, roi, (mask, _c)) in enumerate(zip(vehicles, boxes, crops, seg)):
            official = v.get("smoke") is not None
            measurable = bool(roi.size) and min(roi.shape[:2]) >= P.MIN_MEASURABLE_ROI_SIDE
            row = RoiRow(seq, int(fi), i, int(track_ids[i]), str(v.get("vehicle_type", "?")),
                         round(float(v.get("confidence", 0.0)), 4), dict(v["bbox"]), dict(b), measurable)
            if measurable:
                f = extract_features(mask, roi, binarise_at=cfg.mask_threshold)
                d = smoke_density(f)
                vals = {"area": f["area_ratio"], "blobr": f["largest_blob_ratio"],
                        "blobpx": f["largest_blob_pixels"], "density": d}
                passed, closeness, limiting = gate(vals, floor)
                row.area, row.blobr, row.blobpx, row.density = (round(float(vals[c]), 6) for c in CONDITIONS)
                row.floor = float(floor)
                m = np.asarray(mask, np.float32)
                row.mean_p, row.p95_p, row.max_p = (round(float(x), 4) for x in
                                                    (m.mean(), np.percentile(m, 95), m.max()))
                row.passed, row.closeness, row.limiting = passed, round(closeness, 4), limiting
                row.fired = all(passed.values())
            if row.fired != official:
                raise ParityError(f"{path.name} frame {fi} det {i}: re-measured fired={row.fired}, "
                                  f"product fired={official}")
            rows.append(row)
            frame_rows.append((row, mask if measurable else None))
        best = max((r.closeness for r, _ in frame_rows), default=0.0)
        want_heat = with_heat and heat_done < heat_frames and (seq % 8 == 0 or media_kind(path) == "image")
        if want_heat or len(kept) < keep or best > min(k["best"] for k in kept):
            thumb, s = _thumb(working)
            entry = {"seq": seq, "frame_index": int(fi), "best": best, "scale": s, "thumb": thumb,
                     "rois": [(asdict(r), None if m is None else cv2.resize(np.asarray(m, np.float32),
                               (max(1, int(r.roi["w"] * s)), max(1, int(r.roi["h"] * s)))))
                              for r, m in frame_rows], "heat": None}
            if want_heat:
                heat = _heat(analyzer.segmenter, working)
                inside = np.zeros(heat.shape, bool)
                for b in boxes:
                    inside[b["y"]:b["y"] + b["h"], b["x"]:b["x"] + b["w"]] = True
                strong = heat >= HEAT_THR
                heat_out.append(float((strong & ~inside).sum()) / max(1.0, float(strong.sum())) if strong.any()
                                else 0.0)
                entry["heat"] = cv2.resize(heat, (thumb.shape[1], thumb.shape[0]))
                entry["heat_strong_px"] = int(strong.sum())
                heat_done += 1
            kept.append(entry)
            if len(kept) > keep + heat_frames:
                # drop the weakest non-heat frame
                cand = [k for k in kept if k["heat"] is None]
                if cand:
                    kept.remove(min(cand, key=lambda k: k["best"]))
    single = n_frames <= 1
    persistent = persistent_tracks(tracker.tracks, P.MIN_SMOKE_TRACK_HITS, P.MIN_SMOKE_TRACK_RUN,
                                   P.MIN_SMOKE_TRACK_FRACTION)
    alarm = any(r.fired for r in rows) if single else bool(persistent)
    tracks = [t.as_dict() for t in tracker.tracks]
    return {"schema": SCHEMA, "path": str(path), "frames": n_frames, "frames_with_detection": n_with_det,
            "single_frame": single, "alarm": alarm, "persistent_tracks": [t.track_id for t in persistent],
            "rows": [asdict(r) for r in rows], "tracks": tracks, "heat_outside_share": heat_out,
            "kept": kept}


def attribute(tr: Mapping[str, Any], positive: bool) -> dict[str, Any]:
    """First-pass stage attribution for one traced item (see the module docstring)."""
    rows = [r for r in tr["rows"] if r["measurable"]]
    fired = [r for r in tr["rows"] if r["fired"]]
    hits = {"min_hits": P.MIN_SMOKE_TRACK_HITS, "min_run": P.MIN_SMOKE_TRACK_RUN,
            "min_fraction": P.MIN_SMOKE_TRACK_FRACTION}
    best = max(rows, key=lambda r: r["closeness"], default=None)
    fired_tracks = sorted({r["track_id"] for r in fired})
    best_track = max((t for t in tr["tracks"] if t["hits"] > 0), key=lambda t: (t["hits"], t["longest_run"]),
                     default=None)
    out: dict[str, Any] = {
        "alarm": tr["alarm"], "frames": tr["frames"], "frames_with_detection": tr["frames_with_detection"],
        "rois": len(tr["rows"]), "fired_rois": len(fired), "fired_tracks": len(fired_tracks),
        "best_roi": None if best is None else {k: best[k] for k in (
            "frame_index", "cls", "conf", "area", "blobr", "blobpx", "floor", "density", "mean_p", "max_p",
            "closeness", "limiting")},
        "best_track": best_track, "persistence_rule": hits,
        "heat_outside_share": round(float(np.median(tr["heat_outside_share"])), 3)
        if tr["heat_outside_share"] else None,
    }
    det_share = tr["frames_with_detection"] / max(1, tr["frames"])
    if positive:
        if tr["alarm"]:
            stage = "caught"
        elif fired:
            stage = "e_persistence"
        elif not rows or det_share < 0.25:
            stage = "a_no_vehicle"
        elif best["closeness"] >= NEAR_FIRE:
            stage = "d_rule"
        elif out["heat_outside_share"] is not None and out["heat_outside_share"] >= 0.5:
            stage = "b_roi_geometry"
        else:
            stage = "c_weak_response"
        out["stage"] = stage
        if stage == "d_rule":
            near = [r for r in rows if r["closeness"] >= NEAR_FIRE]
            out["failing_conditions"] = {c: sum(1 for r in near if not r["passed"][c]) for c in CONDITIONS}
            out["near_fire_rois"] = len(near)
    else:
        out["stage"] = "false_alarm" if tr["alarm"] else "clean"
        if tr["alarm"]:
            # How far the firing ROIs cleared each gate (min ratio over fired ROIs per condition).
            th = {c: None for c in CONDITIONS}
            for c in CONDITIONS:
                th[c] = round(min(r[c] / thresholds(r["floor"])[c] for r in fired), 3)
            out["fired_min_margin"] = th
            out["alarming_tracks"] = [t for t in tr["tracks"] if t["track_id"] in set(tr["persistent_tracks"])] \
                if not tr["single_frame"] else fired_tracks
    return out


def contact_sheet(tr: Mapping[str, Any], title: str, out: Path) -> None:
    """Frames with every ROI (yellow; red = fired), its mask (blue), detections (green), heat map panels."""
    panels = []
    for k in sorted(tr["kept"], key=lambda k: k["seq"]):
        img = k["thumb"].copy()
        s = k["scale"]
        for r, m in k["rois"]:
            bx = r["bbox"]
            cv2.rectangle(img, (int(bx["x"] * s), int(bx["y"] * s)),
                          (int((bx["x"] + bx["w"]) * s), int((bx["y"] + bx["h"]) * s)), (0, 200, 0), 1)
            rb = r["roi"]
            x0, y0 = int(rb["x"] * s), int(rb["y"] * s)
            if m is not None:
                h, w = m.shape[:2]
                sub = img[y0:y0 + h, x0:x0 + w]
                mm = (m[:sub.shape[0], :sub.shape[1]] >= 0.5)
                sub[mm] = (0.45 * sub[mm] + 0.55 * np.array([255, 80, 0])).astype(np.uint8)
            col = (0, 0, 255) if r["fired"] else (0, 220, 255)
            cv2.rectangle(img, (x0, y0), (int((rb["x"] + rb["w"]) * s), int((rb["y"] + rb["h"]) * s)), col, 2)
            cv2.putText(img, f"{r['closeness']:.2f}{r['limiting'][:2]}", (x0 + 2, y0 + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1)
        cv2.putText(img, f"f{k['frame_index']} best {k['best']:.2f}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1)
        panels.append(img)
        if k["heat"] is not None:
            hm = cv2.applyColorMap(np.clip(k["heat"] * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
            panels.append(cv2.addWeighted(k["thumb"], 0.5, hm, 0.5, 0))
    if not panels:
        return
    h = max(p.shape[0] for p in panels)
    panels = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT) for p in panels]
    cols = 3
    rows = [panels[i:i + cols] for i in range(0, len(panels), cols)]
    rows = [np.hstack(r + [np.zeros_like(panels[0])] * (cols - len(r))) for r in rows]
    sheet = np.vstack(rows)
    bar = np.zeros((28, sheet.shape[1], 3), np.uint8)
    cv2.putText(bar, title[:150], (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), np.vstack([bar, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 82])


def save_trace(tr: Mapping[str, Any], out: Path) -> None:
    """The trace without its pixel payloads (contact sheets carry those)."""
    slim = {k: v for k, v in tr.items() if k != "kept"}
    slim["kept_frames"] = [k["frame_index"] for k in tr["kept"]]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(slim, default=float))


def items_from_manifest(splits: Mapping[str, Any], data_root: Path, include_extra: bool = True,
                        exclude_sources: Iterable[str] = ()) -> list[dict[str, Any]]:
    """Every evaluation clip (minus excluded sources) and every ``eval_extra`` photo, labelled."""
    from . import finetune_data as FD  # noqa: PLC0415

    skip = set(exclude_sources)
    items = [{"id": c["clip"], "path": str(Path(data_root) / c["path"]), "positive": c["label"] == "pos",
              "kind": c["kind"], "split": c["split"], "source": c["source"]}
             for c in splits["eval_clips"] if c["source"] not in skip]
    extra = Path(data_root) / FD.EVAL_EXTRA_SUBDIR
    if include_extra and extra.is_dir():
        for p in sorted(extra.glob("*.jpg")):
            clean = "clean" in p.stem
            items.append({"id": f"extra:{p.stem}", "path": str(p), "positive": not clean,
                          "kind": "photo_clean" if clean else "photo_smoky", "split": "extra",
                          "source": f"extra:{p.stem}"})
    return items


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: trace, attribute and sheet every evaluation item."""
    import argparse  # noqa: PLC0415

    from . import finetune_data as FD  # noqa: PLC0415

    ap = argparse.ArgumentParser(prog="python -m mlcore.training.diag_stages", description=__doc__.split("\n")[0])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--weights", default=None, help="segmenter weights (default: the product's)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--splits", default=str(FD.DEFAULT_SPLITS_PATH))
    ap.add_argument("--data-root", default=str(FD.DEFAULT_DATA_ROOT))
    ap.add_argument("--only", default="", help="comma list of item ids")
    ap.add_argument("--no-heat", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    splits = FD.load_splits(Path(args.splits))
    items = items_from_manifest(splits, Path(args.data_root),
                                exclude_sources=FD.possibly_trained_sources(splits))
    if args.only:
        want = set(args.only.split(","))
        items = [i for i in items if i["id"] in want]
    cfg = MLConfig(device=args.device, **({"segmenter_weights": args.weights} if args.weights else {}))
    if hasattr(cfg, "plate_enabled"):
        cfg.plate_enabled = False
    cfg = cfg.validate()
    analyzer = P._FrameAnalyzer(cfg)
    out = Path(args.out_dir)
    summary = []
    for n, it in enumerate(items, 1):
        res_path = out / "traces" / f"{it['id'].replace(':', '_')}.json"
        if res_path.is_file():
            summary.append(json.loads(res_path.read_text())["summary"])
            continue
        tr = trace(it["path"], cfg, analyzer=analyzer, with_heat=not args.no_heat)
        att = attribute(tr, it["positive"])
        row = {**{k: it[k] for k in ("id", "positive", "kind", "split", "source")}, **att}
        contact_sheet(tr, f"{it['id']} [{it['kind']}/{it['split']}] {att['stage']} "
                          f"best={att['best_roi'] and att['best_roi']['closeness']}",
                      out / "sheets" / f"{it['id'].replace(':', '_')}.jpg")
        slim = {k: v for k, v in tr.items() if k != "kept"}
        res_path.parent.mkdir(parents=True, exist_ok=True)
        res_path.write_text(json.dumps({"summary": row, "trace": slim}, default=float))
        summary.append(row)
        logger.info("[%d/%d] %-50s %-16s alarm=%s", n, len(items), it["id"], att["stage"], tr["alarm"])
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

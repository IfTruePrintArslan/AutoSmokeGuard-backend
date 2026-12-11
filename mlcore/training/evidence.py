"""Where does an alarm's evidence lie?  Sheets for review, and the headline metric.

A smoky item counts as **caught** only when the alarm's evidence -- the firing
ROI masks of the alarming track -- lies on the plume; an alarm on the right
vehicle that fired on its own shadow, the dirt under it or its bodywork is
reported as "alarm on right vehicle" but not as caught.  False alarms on clean
items are reviewed the same way, so it is recorded *what* fired.

Where no pixel ground truth exists the call is a human review of the sheet this
module draws (frame, vehicle box, firing ROI, mask), stored in a reviews JSON
keyed by configuration and item, so every headline number can be traced to the
sheet it rests on.

:func:`headline` turns per-item alarms + reviews into the protocol's table:
in-envelope smoky items (alarm on right vehicle / caught on plume),
out-of-envelope smoky items as their own row, and false alarms per clean type,
each with a scene-clustered bootstrap CI.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from . import roi_cache as RC

#: Review vocabulary.
VEHICLE = ("right", "wrong", "none")
EVIDENCE = ("plume", "shadow", "dirt_dust", "bodywork", "roof", "blur", "sky_light", "other")


def evidence_sheet(item: Mapping[str, Any], cfg: Mapping[str, Any], title: str, out: Path,
                   max_panels: int = 6) -> dict[str, Any]:
    """Draw the frames an alarm rests on; return the scored result."""
    res = RC.score_item(item, cfg)
    fired, which = RC.fired_matrix(item, cfg)
    ev = res["evidence_dets"] or [int(j) for j in np.flatnonzero(fired)]
    if not ev:
        return res
    pick = [ev[int(round(i))] for i in np.linspace(0, len(ev) - 1, min(max_panels, len(ev)))]
    panels = []
    ti = list(item["thrs"]).index(cfg["thr"])
    for j in pick:
        d = item["dets"][j]
        seq = d[0]
        buf = item["thumbs"].get(seq)
        if buf is None:
            continue
        img = cv2.imdecode(np.asarray(buf, np.uint8), cv2.IMREAD_COLOR)
        s = img.shape[1] / float(item["shape"][1])
        cv2.rectangle(img, (int(d[2] * s), int(d[3] * s)), (int((d[2] + d[4]) * s), int((d[3] + d[5]) * s)),
                      (0, 200, 0), 1)
        gi = int(which[j])
        if gi >= 0:
            x, y, w, h, _m = item["rois"][j, gi]
            x0, y0, x1, y1 = int(x * s), int(y * s), int((x + w) * s), int((y + h) * s)
            m = item["masks"].get(f"{j}:{gi}")
            if m is not None and x1 > x0 and y1 > y0:
                mm = cv2.resize(np.asarray(m, np.float32), (x1 - x0, y1 - y0)) >= float(item["thrs"][ti])
                sub = img[y0:y1, x0:x1]
                sub[mm[:sub.shape[0], :sub.shape[1]]] = (0.4 * sub[mm[:sub.shape[0], :sub.shape[1]]]
                                                          + 0.6 * np.array([255, 80, 0])).astype(np.uint8)
            cv2.rectangle(img, (x0, y0), (x1, y1), (0, 0, 255), 2)
            cv2.putText(img, item["geoms"][gi][:12], (x0 + 2, max(10, y0 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.35,
                        (0, 0, 255), 1)
        cv2.putText(img, f"f{d[1]} {d[7]}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        panels.append(img)
    if panels:
        h = max(p.shape[0] for p in panels)
        panels = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 0, cv2.BORDER_CONSTANT) for p in panels]
        rows = [np.hstack(panels[i:i + 3] + [np.zeros_like(panels[0])] * (3 - len(panels[i:i + 3])))
                for i in range(0, len(panels), 3)]
        sheet = np.vstack(rows)
        bar = np.zeros((24, sheet.shape[1], 3), np.uint8)
        cv2.putText(bar, title[:140], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out), np.vstack([bar, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return res


def _boot(groups: Mapping[str, np.ndarray], scenes: np.ndarray, value: np.ndarray, nb: int = 5000,
          seed: int = 20261201) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    out = {}
    for g, gm in groups.items():
        sc = np.unique(scenes[gm])
        if len(sc) == 0:
            out[g] = [0.0, 0.0]
            continue
        by = [np.flatnonzero(gm & (scenes == s)) for s in sc]
        draws = np.empty(nb)
        for b in range(nb):
            ii = np.concatenate([by[k] for k in rng.integers(0, len(sc), len(sc))])
            draws[b] = value[ii].mean()
        out[g] = np.percentile(draws, [2.5, 97.5]).round(3).tolist()
    return out


def headline(items: Sequence[Mapping[str, Any]], alarms: Mapping[str, bool],
             reviews: Mapping[str, Mapping[str, str]]) -> dict[str, Any]:
    """The protocol table for one configuration over ``items`` (one role or the pooled set).

    ``reviews[item_id] = {"vehicle": right|wrong|none, "evidence": <EVIDENCE>}`` is
    required for every alarmed item; an alarmed smoky item without a review raises.
    """
    ids = [i["id"] for i in items]
    scenes = np.array([i["scene"] for i in items])
    lab = np.array([i["label"] for i in items])
    kind = np.array([i["kind"] for i in items])
    env = np.array([bool(i["in_envelope"]) for i in items])
    alarm = np.array([bool(alarms[i]) for i in ids])
    missing = [i for i, a in zip(ids, alarm) if a and i not in reviews]
    if missing:
        raise ValueError(f"{len(missing)} alarmed items lack an evidence review, e.g. {missing[:3]}")
    right = np.array([bool(a) and reviews.get(i, {}).get("vehicle") == "right" for i, a in zip(ids, alarm)])
    plume = np.array([bool(r) and reviews.get(i, {}).get("evidence") == "plume" for i, r in zip(ids, right)])
    smoky = (lab == "pos") & env
    groups = {"smoky_in_envelope": smoky, "smoky_out_of_envelope": (lab == "pos") & ~env,
              "clean_all": lab == "neg", "clean_traffic": kind == "traffic", "clean_closeup": kind == "closeup",
              "clean_hard": kind == "hard", "clean_photo": kind == "photo_clean"}
    tab: dict[str, Any] = {}
    ci_alarm = _boot(groups, scenes, alarm.astype(float))
    ci_right = _boot(groups, scenes, right.astype(float))
    ci_plume = _boot(groups, scenes, plume.astype(float))
    for g, gm in groups.items():
        n = int(gm.sum())
        cell = {"n": n, "scenes": int(len(np.unique(scenes[gm]))), "alarm": int(alarm[gm].sum()),
                "alarm_ci": ci_alarm[g]}
        if g.startswith("smoky"):
            cell.update(right_vehicle=int(right[gm].sum()), right_vehicle_ci=ci_right[g],
                        caught_on_plume=int(plume[gm].sum()), caught_on_plume_ci=ci_plume[g])
        else:
            ev = defaultdict(int)
            for i, a, m in zip(ids, alarm, gm):
                if a and m:
                    ev[reviews[i]["evidence"]] += 1
            cell["false_alarm_evidence"] = dict(ev)
        tab[g] = cell
    return tab


def load_reviews(path: Path, config_tag: str) -> dict[str, dict[str, str]]:
    if not Path(path).is_file():
        return {}
    return json.loads(Path(path).read_text()).get(config_tag, {})

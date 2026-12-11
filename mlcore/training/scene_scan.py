"""Find corpus items that show the same scene although they are filed as different sources.

The protocol groups items by *scene* so that a place never sits on both sides of
a fold or of the final test.  ``groups.json`` links clips cut from one raw video,
but two raw videos can still film one place -- the Dhaka overpass pair, or the
Mumbai flyover pair, where the camera pans between the two clips.  A whole-frame
correlation misses the second kind; this scan does not:

* every item contributes a few frames (a photo: itself; a clip: first, middle,
  last), greyscale, resized to :data:`SCAN_WIDTH`, CLAHE-equalised;
* ORB features are matched between every pair of items from *different* scenes
  (Lowe ratio test), and a RANSAC homography is fitted;
* a pair scores the most RANSAC inliers over its frame pairs.

Shared geometry survives pan, zoom and lighting changes, so the same place
scores far above everything else (the Mumbai pair: 96 inliers; the next pair: 32,
a gravel-texture look-alike).  The scan only ranks candidates -- every pair it
puts near the top is checked by eye before a merge is recorded in
:mod:`mlcore.training.protocol`.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

SCAN_WIDTH = 640
N_FEATURES = 800
LOWE_RATIO = 0.75
RANSAC_PX = 5.0
MIN_GOOD = 12

Features = tuple[np.ndarray, np.ndarray]


def frame_features(frame: np.ndarray) -> Features | None:
    """ORB keypoints (as points) and descriptors of one BGR or grey frame."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    s = SCAN_WIDTH / float(g.shape[1])
    g = cv2.resize(g, (SCAN_WIDTH, max(1, int(round(g.shape[0] * s)))), interpolation=cv2.INTER_AREA)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g)
    kp, de = cv2.ORB_create(nfeatures=N_FEATURES).detectAndCompute(g, None)
    if de is None or len(kp) < 20:
        return None
    return np.float32([k.pt for k in kp]), de


def pair_inliers(a: Features, b: Features) -> int:
    """RANSAC homography inliers among ratio-tested matches from ``a`` to ``b``."""
    (pa, da), (pb, db) = a, b
    matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da, db, k=2)
    good = [m[0] for m in matches if len(m) == 2 and m[0].distance < LOWE_RATIO * m[1].distance]
    if len(good) < MIN_GOOD:
        return 0
    src = pa[[g.queryIdx for g in good]]
    dst = pb[[g.trainIdx for g in good]]
    h, mask = cv2.findHomography(src, dst, cv2.RANSAC, RANSAC_PX)
    return 0 if h is None or mask is None else int(mask.sum())


def item_frames(path: Path, media: str) -> list[np.ndarray]:
    """A photo itself; a clip's first, middle and last decodable frames."""
    if media == "photo":
        img = cv2.imread(str(path))
        return [] if img is None else [img]
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for t in sorted({0, n // 2, max(0, n - 2)}):
        cap.set(cv2.CAP_PROP_POS_FRAMES, t)
        ok, f = cap.read()
        if ok:
            out.append(f)
    cap.release()
    return out


def scan(items: Sequence[Mapping[str, Any]], data_root: Path) -> list[list[Any]]:
    """``[[id_a, id_b, inliers], ...]`` for every cross-scene pair, most similar first."""
    feats: dict[str, list[Features]] = {}
    for it in items:
        fs = [frame_features(f) for f in item_frames(Path(data_root) / it["path"], it["media"])]
        feats[it["id"]] = [f for f in fs if f is not None]
    scene = {it["id"]: it["scene"] for it in items}
    out = []
    for a, b in combinations([it["id"] for it in items], 2):
        if scene[a] == scene[b]:
            continue
        best = max((pair_inliers(x, y) for x in feats[a] for y in feats[b]), default=0)
        out.append([a, b, int(best)])
    out.sort(key=lambda r: (-r[2], r[0], r[1]))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    import argparse  # noqa: PLC0415

    from . import finetune_data as FD  # noqa: PLC0415
    from . import protocol as PR  # noqa: PLC0415

    ap = argparse.ArgumentParser(prog="python -m mlcore.training.scene_scan", description=__doc__.split("\n")[0])
    ap.add_argument("--protocol", default=str(PR.DEFAULT_PROTOCOL_PATH))
    ap.add_argument("--data-root", default=str(FD.DEFAULT_DATA_ROOT))
    ap.add_argument("--out", required=True, help="JSON list of [id_a, id_b, inliers]")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args(argv)
    pairs = scan(PR.load_protocol(Path(args.protocol))["items"], Path(args.data_root))
    Path(args.out).write_text(json.dumps(pairs))
    for row in pairs[:args.top]:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

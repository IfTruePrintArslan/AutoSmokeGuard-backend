"""smoke_synth v3: real smoke composited onto real vehicle photographs.

Why this exists
---------------
The shipped SmokeUNet was trained on generator 2.0.0 (:mod:`.synth_dataset`):
procedural fractal-noise plumes alpha-blended onto exhaust-ROI crops from 128
COCO photographs.  On real road footage it responds weakly to real plumes and
fires on shadows and bodywork, and two in-domain fine-tunes on the small real
corpus did not fix that.  This generator keeps everything v2 got right -- the
label rule, the hard negatives and their proportions, the "smoke is additive
airlight, a shadow is multiplicative" lesson -- and replaces the two synthetic
parts that do not look like the deployment:

* **the smoke is real.**  Smoke *elements* (RGBA mattes) are extracted once,
  offline, from real footage: smoke filmed on plain dark / bright / chroma
  backgrounds (difference matting against the estimated plain background) and
  real smoke with binary masks (difference matting against an inpainted
  background).  Each element keeps its own density texture and shading.
* **the vehicles are real and many.**  Backgrounds are thousands of road
  photographs and dashcam frames (Pakistani and South-Asian roads first), and
  every tile is cut around a vehicle the *product's own detector* found.

Pipeline (offline, cached)
--------------------------
``build`` indexes every source, enforces the evaluation exclusion list (sha256
of every file, plus source ids / URLs from the scrapers' manifests -- any hit
raises :class:`ContaminationError` and nothing is written), extracts the smoke
elements (rejecting frames whose background is not plain, mattes cut off by the
frame, coloured "smoke", hard-edged non-smoke, implausible alpha) and runs
:class:`~mlcore.detector.VehicleDetector` on every background (the enhanced
frame, as :class:`mlcore.pipeline._FrameAnalyzer` does).  The cache holds PNG
elements, JSONL indices and a manifest; no tiles are written.

Pipeline (per sample, on the fly; round 4)
------------------------------------------
:class:`CompositeGenerator` makes every tile from ``(seed, split, epoch,
index)`` alone, so a sample is reproducible without storing it:

1. **the scene** is drawn first and is shared by positives and negatives
   (C6): tile mode (``cver`` / ``roi``), the vehicle's share of the frame
   (:data:`BOX_SHARE_QUANTILES`, real DB-Net box shares, plus close-range boxes
   up to the whole frame), the c_ver crop upscale (:data:`CVER_UPSCALE_QUANTILES`,
   1-12x, the real DB-Net region spread) and aspect, and the camera stage
   (colour, defocus or motion blur, sensor noise, codec softening, at most one
   mild JPEG, enhance).  A vehicle is picked in that box-share bin; the
   camera's own vehicle (POV handlebars, hoods, dashboards) is never one
   (:func:`flag_ego_detections`);
2. **placement** -- the plume starts at the tailpipe (bottom 0-15% of the box,
   weighted to the sides) or, for some trucks/buses, at a stack.  Its area is
   drawn relative to the box (median about 0.3-0.5, p90 about 1.2), it is
   stretched along its drift and drifts beside, below or away from the
   vehicle; a plume with more than a drawn share (8-45%) of its dense matte
   inside the box is re-placed;
3. **colour** (:meth:`CompositeGenerator._colour`) -- a contrast against the
   plume's surroundings is drawn the way it is measured on real masks (mean
   L* over the plume minus a ring around it; 82% drawn darker) with small a*/b*
   offsets, and the near-neutral smoke colour solved for that hits it through
   the sample's camera colours (the smoke is thickened when black or white
   smoke cannot reach it); shaded like the element, blurred to the
   background's sharpness, composited in linear light;
4. **the camera stage** -- colour, the scene's optics, noise, codec softening
   and JPEG (on the crop's padded region; the whole frame when enhance needs
   it: same pixels), then the product's own :func:`mlcore.preprocess.enhance`
   of the whole frame on most tiles;
5. **the tile** is cut with the geometry the segmenter actually receives and
   squashed to 256x256 with :meth:`SmokeSegmenter._to_tensor`'s interpolation:

   * ``roi`` -- :meth:`VehicleDetector.exhaust_roi` of the (slightly jittered)
     vehicle box: the still-image path;
   * ``cver`` -- a DB-Net region of whole blocks (:func:`region_for`) of the
     scene's upscale and aspect, cut as bbox +10% each side, exactly
     ``mlcore.smoke_cver._region_crop``: the video path.  A positive's crop is
     placed by how much of it the plume covers -- inside the plume ("interior",
     drawn more often the higher the upscale, as on real footage) or on its
     edge and surroundings (:func:`coverage_center`); a negative's on its
     effect or by kind.

6. **label** (C3, :func:`label_tile`) -- the scene with and without the smoke
   goes through the identical camera stage (one noise field) and is compared
   before enhance, the domain real masks are drawn in; smoke (255) is alpha
   >= 0.10 with CIE76 dE >= 5 between the two, closed and hole-filled; every
   other pixel with alpha >= 0.02 is the *ignore band* (``MASK_IGNORE``: no
   loss, no metric); the rest is background.  A positive with too little
   visible smoke is re-placed (same scene), and after 40 tries emitted as a
   negative.

Negatives (34%, all-zero masks) use the same scene draws: v2's kinds
(cast_shadow, mined_real, dust, shadow, plain), ``paste_control`` (a real
smoke-*shaped* element pasted through the identical placement pipeline as a
shadow, texture patch or sub-cutoff dust, so "something was pasted here"
predicts nothing), and the close-range kinds -- ``ground_texture`` (floor near
and below the rear), ``exhaust_hardware`` (tailpipe, bumper, diffuser) and
``partial_vehicle`` (bodywork cut by the crop or the frame).  Defocused and
motion-blurred variants come from the shared camera stage.  34% of positives
sit on a cast shadow and 20% carry a distractor kept off the plume, as in v2.

Splits are by **group** (source video / camera session / scene / photograph)
for both backgrounds and smoke elements, by a seeded hash, so train and val
never share a background photo, a source video, or a smoke source -- and a
growing corpus does not reshuffle the existing assignment.

CLI::

    python -m mlcore.training.composite_dataset build --exclude <EXCLUDE.json> [--device mps]
    python -m mlcore.training.composite_dataset derive --from <round-3 cache> --out <round-4 cache>
    python -m mlcore.training.composite_dataset dump --n 64 --out <dir>
    python -m mlcore.training.composite_dataset stats --n 600
    python -m mlcore.training.composite_dataset summary

Training: ``python -m mlcore.training.train_unet --dataset composite`` or
``python -m mlcore.training.finetune_unet train --synth-source composite ...``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import shutil
import sys
import time
import zlib
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import cv2
import numpy as np

from ..detector import VehicleDetector
from ..pipeline import MIN_MEASURABLE_ROI_SIDE
from ..preprocess import enhance
from . import plume_library as PL
from . import plume_sim as PS
from . import synth_dataset as S
from .finetune_data import DEFAULT_DATA_ROOT, NEVER_TRAIN_SHA256, ContaminationError, sha256_file
from .train_unet import MASK_IGNORE as TRAIN_MASK_IGNORE
from .train_unet import SmokeSegDataset

logger = logging.getLogger("asg.ml")

GENERATOR_NAME = "smoke_synth_v3_composite"
#: 4.x: round-4 data (close-range negatives, plume geometry, ignore band, polarity,
#: one shared crop / box-share / camera pipeline for positives and negatives).  4.3.2 (round 4g P3g, ruling 16):
#: a plume's outline is a volumetric envelope (:func:`plume_envelope`), the element its internal texture only.
#: 4.3.3 (round 4g P3h, rulings 20-23 and 25): the envelope's sharp-shouldered cross-section (crisp where it
#: billows out), wisps and a veil inside the tile, the light-contrast cap, the near-body line, the render's frame
#: cap (exclude_frames) and the rule search cap (RULE_SEARCH_K).  4.4.0 (round 4g P3i, rulings 27-29): the plume's
#: density is a snapshot of an offline smoke simulation (:mod:`.plume_sim`, PLUME_DENSITY) seen through Beer-Lambert
#: transmittance and lit by the scene's ambient light (:meth:`CompositeGenerator._colour`); no crop- or zoom-dependent
#: texture; the near-body line of rear and rear three-quarter sources at 60% of the box.  4.4.1 (round 4g P3j, rulings
#: 33-35): the smoke's albedo -- soot SOOT_ALBEDO of the ambient light and darker in its dense core (SOOT_SELF_SHADOW),
#: mist MIST_ALBEDO bounded by the sky, not the ground; close sources' plumes beside the box (CLOSE_LATERAL); the sim
#: library filtered at build time (plume_sims_v2); GEOMETRY_TRIES 8.  4.4.2 (round 4g P3k, ruling 38): the plume
#: geometry is 4.4.0's again (PLUME_GEOMETRY "fitted": no close-range drift) with 4.4.1's albedo -- variant A, chosen
#: by the registered G1 rule over variant B ("occluded": the hood line and the frame's edges as occluders, close
#: sizes from the real close plumes; off, kept for comparison).  4.4.3 (round 4g P3l, rulings 52-54): the sim's far
#: field spreads with depth (SIM_DEPTH_SPREAD; plume_sims_v3), the core's masking measured band by band against the
#: smoke's own change (:func:`masking_texture`), the view labels audited (:func:`rear_view_audit`), no synthetic cast
#: shadow (CAST_SHADOWS off).  4.5.0 (round 4g P3m, rulings 58-62): two label variants (LABEL_VARIANT "S" / "R",
#: :func:`variant_label`) and no acceptance rule; background frames with real smoke excluded
#: (:func:`load_background_exclusion`); side-view plumes not cut at the frame's open side (SIDE_FRAME_OCCLUDES); the
#: band-matched masking on a Gaussian pyramid (:func:`_blur_pyr`); a mist lit by the light where it is (LOCAL_LIGHT).
#: 4.6.0 (round 4g P3n, ruling 67): the two label arms differ at high upscale -- S keeps the a-priori contrast floor and
#: the footprint IGNORE at U_IGNORE and above, R is its core 255 at every upscale (:func:`variant_label`); both arms'
#: masks of one render (``CompositeGenerator(dual_labels=True)``: ``meta["arm_masks"]``); the screened expansion
#: backgrounds (bgx, :mod:`.composite_bgx`) are a background dataset of their own, guarded by the cache's screen record.
#: 5.0.0 (round 5, rulings 73 and 76-79): the plume density is a REAL plume -- an element of the real-plume library
#: (:mod:`.plume_library`, cut by :mod:`.real_plumes`; PLUME_DENSITY ``"library"``), sampled per source first,
#: tailpipe elements only, scaled to the source vehicle, its exhaust anchor on the tailpipe point below the bumper
#: line, no smoke above that line inside the box's x-range (:func:`.plume_library.bumper_weight`), its colour its own
#: albedo relit to the scene (:func:`.plume_library.relit_field`; no tile-contrast solve, no depth rescale); the c_ver
#: window on the plume's VISIBLE body (luma change >= CVER_VISIBLE_LUMA at frame scale), never anchored on the smoke
#: under the vehicle (:meth:`CompositeGenerator._target_crop`).  Labels as 4.6.0 (both arms).
GENERATOR_VERSION = "5.0.0"
#: The oldest cache index the generator reads (a round-4 index: the camera's own vehicle flagged, close-range
#: vehicles eligible); 5.0.0 changed the plume, not the index.
CACHE_INDEX_MAJOR = 4
CACHE_SCHEMA = "asg.composite_cache/1"
#: Tile side, as v2 and ``MLConfig.input_size``.
TILE = S.TILE
#: Where ``build`` writes unless told otherwise (outside the repo: it holds
#: derived corpus pixels).
DEFAULT_CACHE_DIR: Path = Path(os.environ.get("ASG_COMPOSITE_CACHE")
                              or (DEFAULT_DATA_ROOT / "datasets" / "composite_cache_r4"))
#: Exclusion list used when ``--exclude`` is not given.
EXCLUDE_ENV = "ASG_EXCLUDE_JSON"

# --- class balance: v2's, imported, not copied ------------------------------ #
MASK_ALPHA_CUTOFF = S.MASK_ALPHA_CUTOFF
LABEL_SMOOTH_SIGMA = S.LABEL_SMOOTH_SIGMA
NEGATIVE_FRACTION = S.NEGATIVE_FRACTION
POSITIVE_ON_SHADOW_FRACTION = S.POSITIVE_ON_SHADOW_FRACTION
POSITIVE_DISTRACTOR_FRACTION = S.POSITIVE_DISTRACTOR_FRACTION
#: Round 4g P3 (G5 "hard-edged dark band", c_019 ... n_028): the vehicle's cast shadow is drawn in the
#: frame around the vehicle (:func:`vehicle_shadow_field`), no longer v2's 256 px field stretched over the
#: exhaust canvas -- whose "contact band" (a near-opaque rectangle) and canvas-wide quad, cut by the
#: canvas's 8% border taper, read as pasted dark bars in the frame.  The footprint spans
#: CAST_SHADOW_WIDTH x the box width, starts CAST_SHADOW_TOP box heights above the box bottom (under the
#: body), reaches CAST_SHADOW_DEPTH box heights along the ground (its far edge slid by CAST_SHADOW_LEAN per
#: unit reach: the sun's azimuth); each lateral end fades over CAST_SHADOW_END_TAPER of its width, its edge
#: blur is CAST_SHADOW_PENUMBRA box heights (never a hard edge), and the field is drawn in a window padded
#: past its blur (never cut but by the frame).  The darkening is v2's (``apply_cast_shadow``: multiplicative,
#: k 0.35-0.88, a blue tint).  Positives on a shadow, distractors and negatives draw the same shadow (C6).
CAST_SHADOW_WIDTH = (0.80, 1.05)
CAST_SHADOW_TOP = (0.04, 0.14)
CAST_SHADOW_DEPTH = (0.05, 0.30)
CAST_SHADOW_LEAN = (-0.9, 0.9)
CAST_SHADOW_END_TAPER = (0.12, 0.30)
CAST_SHADOW_PENUMBRA = (0.025, 0.12)
#: Round 4g P3l (G6, cal785: 5 of the 23 ``cast_shadow`` negatives were called smoke or doubtful -- n_002 and n_097
#: smoke, a soft dark oval under the bumper): the synthetic cast shadow is no shadow the sun casts.  The sun's
#: 0.53 degree disc gives a car's shadow a penumbra of about 1% of the occluder's height above the road -- under a
#: pixel at frame scale -- while this one's edge blur is 2.5-12% of the box height and its "ambient" fall darkens it
#: towards the contact line: a soft-edged dark gradient beside the wheels, at the c_ver upscales the very shape of a
#: faint dark puff (as the ellipse was in P3e).  A sharp-edged version was the P3 "hard-edged dark band".  So no
#: synthetic cast shadow is drawn (CAST_SHADOWS off): not as a negative kind (RETIRED_NEGATIVE_KINDS), not under a
#: light positive, not as a distractor -- removed from all three together, so a shadow still predicts nothing (C6).
#: The real vehicles' own shadows stay in every kind cut from real frames.
CAST_SHADOWS = False
#: ... and the soft under-vehicle ellipse (negative kind ``shadow``, distractors): centred under the box
#: bottom, SHADOW_ELLIPSE_AXES x (box width, box height) half-axes, tilted at most SHADOW_ELLIPSE_TILT
#: degrees (a shadow lies on the ground), blurred by SHADOW_ELLIPSE_BLUR x its minor half-axis.
SHADOW_ELLIPSE_AXES = ((0.30, 0.55), (0.05, 0.16))
SHADOW_ELLIPSE_TILT = 8.0
SHADOW_ELLIPSE_BLUR = (0.35, 0.80)
#: Negative kinds (round 4).  v2's kinds keep their relative order of weight,
#: ``paste_control`` keeps its 12%, and three close-range kinds (C1) are cut from
#: real frames around the vehicle's known box with no effect added:
#:
#: * ``ground_texture`` -- asphalt, gravel, concrete, wet or snowy floor near and
#:   below the vehicle's rear;
#: * ``exhaust_hardware`` -- centred on the tailpipe / bumper / diffuser zone;
#: * ``partial_vehicle`` -- on the vehicle body, cut by the crop (or the frame).
#:
#: v2's ``motion_blur`` kind is gone: motion blur and defocus are now part of the
#: camera stage every tile goes through (C6), so "smeared" no longer predicts
#: "negative"; every kind, positives included, has blurred variants.  Floor
#: texture -- the commonest real false-alarm region -- weighs most of the
#: close-range kinds; ``plain`` tiles are cut anywhere in the frame, as DB-Net
#: fires anywhere (road, verge, sky) on clean footage.
#:
#: Round 4d (D6): ``mined_dbnet`` -- real hard negatives, the regions DB-Net
#: (Coarse2fine) proposes on the cache's own clean background frames at the
#: c_ver crop protocol (:data:`MINED_FILE`: crops, scores and the vehicle boxes
#: they were kept for; no pixels), each tile centred on a proposal and cut with
#: the scene's c_ver geometry like every other tile (C6).  They take
#: :data:`MINED_DBNET_SHARE` of the negatives (per generator: ``mined_share``;
#: 0 when the cache has none) and the synthetic kinds share the rest in these
#: proportions.
#:
#: Round 4e (E3, G6): ``dust`` and ``paste_control`` are no longer drawn.  By eye on the round-4d gate
#: negatives they made most of the tiles a viewer calls smoke or haze: road dust *is* a haze, and the pasted
#: ground shapes (soft dark polygons, semi-transparent texture patches, dust) read as dark smoke puffs or
#: haze once cut at the c_ver upscales -- a negative a grader could call smoke is impure.  Their code
#: stays for experiments (:meth:`CompositeGenerator._paste_control`, :meth:`CompositeGenerator._dust`);
#: the other synthetic kinds share their weight in proportion.  Pasted-effect negatives remain (cast and
#: ellipse shadows), so "something was pasted here" still predicts nothing.
#: Round 4g P3e (cal782 G6: 3 of the 4 doubtful negatives -- grey mottling, a dark smudge behind a wheel, a
#: pale blob under a bumper -- were ``shadow`` tiles, about 6 drawn, against 1 of ~94 for the other kinds): the
#: soft under-vehicle ellipse is retired as a negative kind and as a distractor.  A blurred dark ellipse at
#: the bumper line has no light source behind it; cut at the c_ver upscales it is a soft dark blob with no
#: edge, the very shape of a faint dark puff.  The physical cast shadow (``cast_shadow``) stays.
PASTE_CONTROL_SHARE = 0.12
SYNTHETIC_NEGATIVE_KINDS: dict[str, float] = {k: v for k, v in {
    "cast_shadow": 0.16, "mined_real": 0.08, "plain": 0.12,
    "ground_texture": 0.22, "exhaust_hardware": 0.10, "partial_vehicle": 0.06,
}.items() if CAST_SHADOWS or k != "cast_shadow"}
#: The round-4d kinds round 4e no longer draws (see above).  Round 4f (G6) also retires
#: ``mined_dbnet``: on the r4e gate sheet it made 4 of the 5 negatives an independent grader saw smoke
#: in (4 of its 42 tiles, against 1 of 158 for every other kind), its proposal score carries no purity
#: signal, and a few frames recur many times.  The code stays (``mined_share``) for a later, curated pool.
RETIRED_NEGATIVE_KINDS = ("dust", "paste_control", "mined_dbnet", "shadow") + (() if CAST_SHADOWS else ("cast_shadow",))
MINED_FILE = "mined_negatives.jsonl"
MINED_DBNET_SHARE = 0.0
#: A mined region is cut only when at least this share of it lies in the (zoomed) frame.
MINED_MIN_INSIDE = 0.5


def negative_kind_weights(mined_share: float = MINED_DBNET_SHARE) -> dict[str, float]:
    """The negative kinds' probabilities: ``mined_dbnet`` at *mined_share*, the synthetic kinds the rest."""
    m = float(np.clip(mined_share, 0.0, 1.0))
    total = sum(SYNTHETIC_NEGATIVE_KINDS.values())
    return {**{k: v / total * (1.0 - m) for k, v in SYNTHETIC_NEGATIVE_KINDS.items()}, "mined_dbnet": m}


NEGATIVE_KINDS: dict[str, float] = negative_kind_weights()
CLOSE_RANGE_KINDS = ("ground_texture", "exhaust_hardware", "partial_vehicle")
PASTE_CONTROL_VARIANTS = {"shadow_shape": 0.35, "texture_patch": 0.35, "dust_shape": 0.30}
#: Round 4c (W7): paste-control shapes lie flat on the ground beside the vehicle,
#: never at its tailpipe: width and height (x the box's), gap from the box's side
#: (x its width) and centre height (fraction of the box height from its top).
GROUND_SHAPE_SIZE = ((0.25, 0.80), (0.06, 0.22))
GROUND_SHAPE_GAP = (0.08, 0.60)
GROUND_SHAPE_LEVEL = (0.92, 1.25)
#: Round 4c (W7): a dust negative's c_ver crop is never mostly dust -- a tile
#: filled with faint dust reads as haze (smoke).  At most DUST_TILE_MAX of the
#: tile at >= DUST_VISIBLE of the cloud's peak (its visible extent: on a flat
#: background even the cloud's 10% fringe shows).
DUST_TILE_MAX = 0.45
DUST_VISIBLE = 0.10
#: v2's ``make_plume_alpha`` ``min_coverage``: a positive's label must cover this share of the tile.
MIN_LABEL_COVERAGE = 0.006
#: v2's opacity floor (just above the label cutoff).
MIN_PEAK_OPACITY = 0.38

# --- tile geometry (C1, C6) -------------------------------------------------- #
#: Share of tiles cut as c_ver (DB-Net region) crops; the rest are exhaust ROIs.
#: Round 4: the video path (c_ver) is the product's main path and the one the
#: real reference crops come from (round 3: 50%).
CVER_SHARE = 0.85
#: A negative's c_ver crop is centred on a DB-Net block drawn in proportion to
#: its effect's evidence (blocks >= CVER_EVIDENCE_FLOOR x the strongest), then
#: moved by up to CVER_CENTER_JITTER of the crop's own size.
CVER_EVIDENCE_POWER, CVER_EVIDENCE_FLOOR, CVER_CENTER_JITTER = 1.0, 0.10, 0.35
#: A positive's c_ver crop is placed by how much of it the visible plume covers.
#: "Interior" crops (> CVER_INTERIOR_COVERAGE plume) are drawn with a probability
#: rising with the crop upscale -- knots ``(upscale, probability)``, linear in
#: log upscale: real DB-Net plume regions are never interior below 4x, a quarter
#: are at 4-8x, all are at >= 8x (p6diag, 66 mask-labelled regions; 16.7%
#: overall).  The knots sit a little higher so that, with edge crops that end up
#: over half plume, about 17% of all positive tiles are interior.  Otherwise the
#: crop takes the plume's edge and its surroundings: CVER_EDGE_COVERAGE of it on
#: the plume (real: median 0.29 below 4x).
#: Round 4c (W4): interiors start lower (3x) and must be all plume (> 0.97 of
#: the crop visibly covered; was 0.55, which left most "interior" tiles under
#: 0.9 smoke once the label's ignore band is taken off): real interior regions
#: (>= 0.9 plume, n = 20) are 6-7% of the positives' regions.
CVER_INTERIOR_BY_UPSCALE = ((3.0, 0.0), (5.0, 0.12), (7.0, 0.30), (9.5, 0.7), (11.5, 1.0))
CVER_INTERIOR_COVERAGE = 0.97
CVER_EDGE_COVERAGE = (0.08, 0.45)
#: Round 4f (R1): no interior crops (a whole-tile blur is never a positive).  A "dense" crop instead --
#: CVER_DENSE_COVERAGE of it on the plume, the rest its clean surroundings -- with a probability rising
#: with the upscale (knots ``(upscale, p)``, log-linear), the C2 share of tiles over half plume.
#: Round 4g: the knots raised (0.05-0.55 -> 0.15-0.75; at 0.10-0.65 0.05-0.075 of tiles were over half smoke on
#: seed 4242) and the dense part is the plume's visible change at
#: DENSE_HEAVY_REL (was 0.5) of its p99 with no footprint cap (was 0.92): on seed 778 no dense crop found a
#: window, and no tile was over half smoke.  The structural rule STRUCT_CTX_MIN still keeps clean context.
CVER_DENSE_BY_UPSCALE = ((2.0, 0.15), (4.0, 0.30), (7.0, 0.55), (11.5, 0.75))
CVER_DENSE_COVERAGE = (0.55, 0.85)
CVER_FOOTPRINT_MAX = 0.75
CVER_DENSE_FOOTPRINT_MAX = 1.0
DENSE_HEAVY_REL = 0.25
#: Visible-plume proxy for the placement: alpha >= LABEL_MIN_ALPHA and a luma
#: change of at least this (0-255) -- about dE 5 at mid grey.
CVER_VISIBLE_LUMA = 8.0
#: Share of tiles pushed through the product's enhance() (the default config).
ENHANCE_FRACTION = 0.85
#: DB-Net input convention (``mlcore.dbnet``): 960x540 pixel area, 16 px blocks.
DBNET_REF_W, DBNET_REF_H, DBNET_BLOCK = 960, 540, 16
#: ``MLConfig.cver_min_blocks``.
CVER_MIN_BLOCKS = 2
#: c_ver crop upscale (``size / sqrt(w * h)``): ONE distribution for positives and
#: negatives, drawn per sample before anything else.  Quantile knots
#: ``(probability, upscale)``, log-linear between them: the shape of the DB-Net
#: regions the confirmer receives on real footage (all regions: median 3.2x, p90
#: 10.3x; on clean footage: median 3.8x), 1x to 12x -- with the exhaust-ROI tiles
#: (mostly below 1x) all tiles together have the real median.  Round 3 never went
#: above 4x, while 43% of real regions do.
CVER_UPSCALE_QUANTILES = ((0.0, 1.0), (0.10, 1.4), (0.25, 2.3), (0.50, 3.9), (0.75, 7.0), (0.90, 10.5), (1.0, 12.0))
MAX_CVER_UPSCALE = 12.0
#: DB-Net region aspect (width / height): log-normal (real regions: p10 0.74, median 1.49, p90 2.92).
CVER_ASPECT_MEDIAN, CVER_ASPECT_LOG_SIGMA = 1.49, 0.54
#: Largest upscale an exhaust-ROI (still-image path) crop may need.
MAX_CROP_UPSCALE = 4.0
#: Exhaust-ROI box jitter (fraction of the box), standing in for detector noise.
ROI_BOX_JITTER = 0.04
#: Vehicle box share of the frame (box area / frame area): ONE distribution for
#: positives and negatives, drawn per sample.  The quantile knots follow real
#: plumes' vehicles (distant stacks at ~0.5% of the frame to close rear views at
#: ~45%); on top, :data:`CLOSE_RANGE_BOX_SHARE` of samples are close-range
#: (log-uniform 0.5-1.0), where real clean footage raises its false alarms.
#: Round 4g P3c (G1 box_over_frame): the real shares are bimodal -- a quarter under 0.017 (distant), almost none
#: between 0.03 and 0.14, the rest 0.14-0.51 (item-weighted, 134 plumes) -- knots on both sides of the gap (one
#: knot pair 0.0167 / 0.26 spread 12% of the draws into it).
BOX_SHARE_QUANTILES = ((0.0, 0.003), (0.10, 0.005), (0.25, 0.0167), (0.30, 0.143), (0.40, 0.228), (0.50, 0.262),
                       (0.75, 0.385), (0.90, 0.466), (1.0, 0.51))
CLOSE_RANGE_BOX_SHARE = (0.15, 0.50, 1.00)
#: Log-spaced box-share bins the vehicle pools are indexed by.
BOX_SHARE_BIN_EDGES = tuple(float(v) for v in np.geomspace(0.002, 1.0, 19))
#: Round 4c (W6): zoom windows.  A source vehicle covering s0 of its frame also
#: serves box-share targets t up to s0 x ZOOM_MAX**2: the frame is cut to a
#: window 1 / z of its size around the vehicle (z = sqrt(t / s0), the box
#: inside the window), which is then upsampled like any low frame
#: (FRAME_MIN_H).  Close-range rear views are few; without zooming, the large
#: box-share bins (58% of scenes) would repeat a few hundred frames.
#: Round 4g P3c (G1 box_over_frame): 2.2 (was 1.8) -- at 1.8 half the close-range targets stopped at the cap (their
#: sources cover 10-13% of the frame: 0.31-0.42 zoomed, real p75 / p90 0.38 / 0.47; KS 0.19-0.23 on non-gate seed
#: 4242); at 2.2, re-screened (FEASIBILITY_RULE r4g-4), 0.12-0.15 with 82-93 distinct backgrounds per 200 positives
#: (63-67 at 1.8) and fewer skipped slots (26-40 of 355 against 52-56).
ZOOM_MAX = 2.2
#: The window keeps the vehicle's surroundings where its frame has them: ZOOM_ROOM
#: x the box below it (the ground its plume lies on) and beside it on each side
#: (:func:`zoom_cap`) -- room for a real-sized plume (real: width / box median 0.9,
#: p75 2.0; at 0.35 / 0.15 the zoomed plumes were cut to 0.6x).
ZOOM_ROOM = (0.70, 0.35)
#: Round 4g P3c (G1 box_over_frame): ... and for a close-range target the room shrinks to ZOOM_ROOM_CLOSE, log-linear
#: in the target box share between ZOOM_CLOSE_SHARES (ZOOM_ROOM at and below the first).  With ZOOM_ROOM and
#: ZOOM_TOP_ROOM a window can hold a box of at most ~0.32 of it (1 / (1.85 x 1.7)), so no zoom reached the real
#: close range (box over frame: real p75 0.38, p90 0.47; 12% of real plumes over 0.45, where the composite had none:
#: every scene drawn there -- 40% of them -- was lent to the 0.25-0.36 cell's 21 frames).  Real close-range plumes
#: need little room: over box shares of 0.45 they sit beside the box's lower half (top / bottom 0.40 / 0.94 of its
#: height, centroid 0.24 box widths outside it; width 0.5, area 0.14 x the box; item-weighted, 16 plumes of 5 items).
ZOOM_ROOM_CLOSE = (0.15, 0.30)
ZOOM_CLOSE_SHARES = (0.25, 0.45)
#: Round 4g (G5): ... and ZOOM_TOP_ROOM x the box height above it.  The window's top could sit on the box's
#: top: in the builder's blind r4f look 32 of 53 doubtful / failed positives had the box touching the top of
#: the frame (r4e grader FAILs: 9 of 46), against 23 of 97 passes -- a cut-off vehicle under a plume.
ZOOM_TOP_ROOM = 0.15
#: Round 4c (W6): background diversity.  Per epoch, every source frame is
#: assigned to one (tile mode, box-share bin) cell it can serve (weighted by
#: that cell's demand over its supply), and each cell walks its frames in a
#: fixed order: per dataset, one frame per video group before a second one
#: (higher-resolution frames first on average), the datasets interleaved by
#: their weights.  The j-th positive of an epoch drawn into a cell takes the
#: j-th frame of the walk for its first SLOT_SAME_FRAME vehicles and, for up to SLOT_ATTEMPTS - 1
#: further vehicles, frames from the walk's far end (walked backwards); later
#: tries and the rescue draws pick at random among the frames the cell got this
#: epoch (round 4d), negatives (same pool, C6) and the reserve / anchor draws at
#: random over the cell.
#: Round 4g P3g (ruling 17): every cell walks all of its frames the flattened weights keep, and the later tries,
#: the reserve and the negatives draw over the whole cell by those weights (FRAME_CAP_SHARE).
SLOT_ATTEMPTS = 2
#: ... and before that, the first SLOT_SAME_FRAME draws all stay on the walk's j-th frame (a vehicle of it
#: drawn afresh each time): a vehicle that rejects its plumes no longer spends a second frame of the walk
#: (round 4c: with real-sized plumes about half the first vehicles fail, and their walks overran the cells;
#: round 4d: all MAX_ATTEMPTS draws -- the D1 visibility rule fails more first vehicles, and 8 left
#: 310 distinct frames per 400 gate positives against 326 with 12).
SLOT_SAME_FRAME = 12
#: A box-share bin with fewer source frames than this lends its scenes to the
#: nearest bin with enough (a handful of frames cannot carry a bin's draws).  Round 4f: 30, with the feasibility
#: screen at FEASIBILITY_TRIES 10 -- under the R1 visible-core rule few close-range frames hold a plume (box
#: share 0.25-0.50: 46 frames).  Non-gate seed 4242: at 25 with 4 tries every scene over 0.13 took a mid-range
#: vehicle (box_over_frame p75 0.20 against the real 0.38); at 12 with 10 tries those few close-range frames
#: carried half the positives (5 frames 6-7 times in 120) and the plume area over the box fell to a median 0.16
#: against the real 0.30.  Round 4g (structural screen, FEASIBILITY_TRIES 30, 292 train source frames): 20 --
#: non-gate seed 4242, loose rule, n=200: at 30 box_over_frame KS 0.53 (close range lent to box share 0.13-0.18),
#: at 10 0.17 with 93 distinct backgrounds, at 20 0.21 with 97.
MIN_CELL_FRAMES = 20
_SLOT_STREAM = 0x5107
#: Round 4g P3g (ruling 17: no background frame over 2% of a render's positives; cal783: the top 3 frames held 24 /
#: 24 / 23 of 300).  Inside a cell a dataset was drawn by its configured weight whatever its frame count there
#: (two c2_south_asia frames took a quarter of the largest close-range cell's random draws).  Now each frame of a
#: cell has the weight ``dataset weight x min(1, n / FRAME_COUNT_REF) / n`` (n: the dataset's frames in the cell;
#: x HIGH_RES_WEIGHT at high resolution), and the weights are flattened (iterative capping over all cells, by
#: their scene demand) so that no frame's expected share of the positives exceeds FRAME_CAP_SHARE x
#: FRAME_CAP_MARGIN (the margin: frames that hold a plume more easily are kept more often than drawn).  A cell
#: whose frames cannot carry its demand under that cap spills the excess of its scenes (at most FRAME_SPILL_MAX) to
#: the nearest cell below it, their box share redrawn inside that cell's bin.  The random draws (a slot's later
#: tries, the reserve and the negatives) take these weights; the slot walk keeps its one-use-per-pass order with
#: the datasets interleaved by them.
FRAME_CAP_SHARE = 0.02
#: P3h: 0.9 (was 0.75) -- with the render's hard cap (:func:`frame_cap_pass`) holding the 2% the close-range frames
#: may be drawn nearer it: box KS 0.238 against 0.276 (non-gate seed 4243, n 200; 33 slots skipped against 19).
FRAME_CAP_MARGIN = 0.9
#: Round 4g P3n (ruling 77): no single bgx source over BGX_SOURCE_CAP_SHARE of a render's positives -- the bgx
#: sources hold long same-vehicle series (a night police-pickup run filled ~30 view panels).  The source is the
#: split group (``bg:bgx:<source_id>``; a recording staged in windows counts whole).  The flattened weights hold its
#: expected share under the cap x FRAME_CAP_MARGIN, the render's hard pass (:func:`frame_cap_pass`) at the cap.
BGX_SOURCE_CAP_SHARE = 0.03
FRAME_COUNT_REF = 8
FRAME_SPILL_MAX = 0.5
#: ... a cell's slot walk covers its frames whose flattened weight is at least FRAME_WALK_MIN_REL x the uniform one.
FRAME_WALK_MIN_REL = 0.5
#: Round 4d (D3, D7): the plume feasibility screen.  Per source vehicle and box-share cell it serves, up
#: to FEASIBILITY_TRIES strict positive draws on it (c_ver, the cell's box-share range, fresh scenes,
#: stopping at the first visible plume).  A (vehicle, cell) where none places one -- no ground beside or
#: below it, the plume always on its body, on another vehicle or off the ground -- leaves the cell, for
#: positives and negatives alike (C6): such frames spent the walks (in the close-range cells half the
#: first frames failed) and the positives then repeated frames.  ``source_feasibility.jsonl`` in the
#: cache (:func:`annotate_feasibility`); without it every vehicle stays.  Round 4g (P6): its own file (the r4f
#: ``source_feasibility.jsonl`` stays for the r4f snapshot) and a rule version: rows of another (or no) version
#: are ignored -- the r4f screen ran under the strict visible-core argmax and kept 309 of 839 train source
#: frames (r4f: 65 distinct backgrounds in 120 positives).  Re-run ``feasibility`` after a rule change.
#: Round 4g P3c: re-screened under generator 4.3 (the tile target, the boundary and contrast rules, the polarity mix,
#: the close-range zoom room, ZOOM_MAX 2.2) into its own file -- ``source_feasibility_r4g.jsonl`` (rule r4g-2,
#: screened under 4.0) stays for the cal779-cal782 renders (r4g-2: 873 feasible train cells on 291 frames; r4g-4: 751
#: on 265, the close-range bin 0.35-0.50 27 frames against 6; an intermediate r4g-3 file at ZOOM_MAX 1.8: 616 on 243).
#: Round 4g P3e2: re-screened under 4.3.1 (plume room by box share, the ego clearance, the person padding) as r4g-5;
#: ``source_feasibility_r4g4.jsonl`` (r4g-4, screened under 4.3.0) stays in the cache.  Round 4g P3h (ruling 21):
#: re-screened under 4.3.3 (the near-body line for rear sources, the envelope's shoulder) as r4g-6;
#: ``source_feasibility_r4g5.jsonl`` (r4g-5, the cal783 / cal784 renders) stays in the cache.  Round 4g P3l:
#: re-screened under 4.4.3 (the corrected view labels, the depth-spread plume library, the band-matched masking of
#: the core) as r4g-7; ``source_feasibility_r4g6.jsonl`` (r4g-6, the cal785 render) stays in the cache.  Round 4g
#: P3m (ruling 59): re-screened under 4.5.0 (the background exclusion, the open frame side of side views, the local
#: light of mists) as r4g-8; ``source_feasibility_r4g7.jsonl`` (r4g-7) stays in the cache.
#: Round 5 (generator 5.0.0): the plume is a real element placed by the bumper line -- a new screen (r5-1, its own
#: file); ``source_feasibility_r4g8.jsonl`` (r4g-8, sim plumes) stays in the cache.
FEASIBILITY_FILE = "source_feasibility_r5.jsonl"
FEASIBILITY_RULE = "r5-1"
#: Round 4g: 30 candidates (was 10 strict draws) -- under the hood guards most close-range dashcam vehicles hold a
#: plume rarely; at 10 tries 206 train source frames kept a cell (bins over box share 0.18: 19 frames).
FEASIBILITY_TRIES = 30
_FEASIBILITY_STREAM = 0xFEA5

# --- camera stage, shared by every tile (C5, C6) ----------------------------- #
#: Drawn once per sample (re-drawn placements keep them), applied to the whole
#: frame after compositing, in camera order: colour (white balance, saturation,
#: contrast, brightness), optics (defocus or motion blur), sensor noise, then at
#: most one mild JPEG pass -- the scraped frames are JPEGs already, and round
#: 3's second, harsher pass (q 58-94 on 55% of frames) left blockiness at 1.16
#: against real 0.99.
#: Frames lower than FRAME_MIN_H are first upsampled to it (never downsampled):
#: the real footage is 854x480, the scraped dashcam frames 640x360, and the
#: upsampling also moves their 8 px JPEG grid off the 8 px phase.
FRAME_MIN_H = 480
#: Camera colour: saturation factor, white-balance gain shift (blue up / red
#: down; N(mean, sd), clipped), contrast and brightness (uniform).  The scraped
#: roads are warmer and more saturated than the real footage (ring b* median
#: +2.9 vs -3.0, a* spread 13 vs 6 units) and brighter (L* 46 vs 41).
CAMERA_SATURATION = (0.50, 0.95)
CAMERA_WB = (0.065, 0.03, -0.02, 0.13)
CAMERA_CONTRAST = (0.80, 1.15)
CAMERA_BRIGHTNESS = (-20.0, 12.0)
DEFOCUS = (0.22, 0.6, 2.2)          # probability, Gaussian sigma range (frame px)
MOTION = (0.10, 3, 9)               # probability, kernel length range (frame px)
SENSOR_NOISE = (0.5, 2.0)           # Gaussian sigma range (grey levels, at half resolution)
#: Video codec softening after the noise (probability, Gaussian sigma range,
#: frame px).  Round 4d (D5): off.  Round 4 added it (p 0.8) because real clean
#: DB-Net regions carry less gradient than composite negatives at the same crop
#: upscale -- but that gap is where DB-Net fires (smooth floor, road, sky), not
#: the real camera: around real plumes the frames keep twice the composites'
#: fine texture (ring hf, item-weighted median 1.99 L* against 0.76 with the
#: softening; 1.05 without).  Real DB-Net proposals are now mined instead
#: (:data:`MINED_DBNET_SHARE`); the stage stays for experiments.
CODEC_SOFTEN = (0.0, 0.5, 1.3)
#: Round 4c (W3): the codec's quantisation -- fine detail (the frame minus its
#: sigma-1 px blur) under CODEC_CORING grey levels is dropped (soft threshold;
#: probability, range): sensor noise and the faint background texture left
#: behind smoke vanish while real edges stay.  Real footage keeps 0.29 (median)
#: of the ring's fine texture inside a plume.
CODEC_CORING = (0.80, 1.0, 3.5)
#: Round 4d (D5): the camera's own sharpening (in-camera / ISP unsharp mask:
#: probability, amount range, Gaussian sigma in frame px), before the sensor
#: noise.  Most backgrounds are 360p video upsampled to FRAME_MIN_H rows: per
#: pixel they are softer than the real 480p footage.  Matched to the real ring's
#: fine texture as a coarse band (median 1.99, p25-p75 1.41-3.17 L*): the
#: composites' ring reaches a median of about 1.6 (p25-p75 0.9-2.5), never
#: tuned per item.  Applied to every tile, positives and negatives alike.
CAMERA_SHARPEN = (0.90, 0.5, 1.5, 1.0)
JPEG = (0.15, 85, 95)               # probability, quality range
#: Round 4d (D5): interpolation of the upsampling to FRAME_MIN_H rows (and of zoom
#: windows): bicubic, the sharper of OpenCV's standard upsamplers (linear blurs
#: the 360p frames' texture further).
FRAME_UPSAMPLE_INTERP = cv2.INTER_CUBIC
#: Round 4g P3e (cal782 c_227: black rows along a tile's bottom edge): some photos carry a thin dark frame line
#: (coco 102497: a 1 px border at grey 7-11 inside a 1 px ramp, its interior at 60-100).  Magnified by the
#: zoom window and the crop it became a black band -- padding in all but name.  :func:`repair_dark_border`
#: replaces such edge lines -- within BORDER_SCAN of each side (at least 2 px), darker than BORDER_DARK_MAX
#: and than BORDER_DARK_RATIO x the first clean line inside -- with that clean line (edge replication: never
#: black).  A frame that is dark up to its edge (night, a tunnel) has no clean line brighter than it: kept.
BORDER_SCAN = 0.02
BORDER_DARK_MAX = 40.0
BORDER_DARK_RATIO = 0.75

# --- placement (C2) -------------------------------------------------------------- #
#: Tailpipe zone, as fractions of the vehicle box: x in [x0, x1] of the width,
#: y in the bottom [0, y_band] of the height (round 4: under the bumper, 10%).  Round 4 reaches the box's side
#: edges: seen from the side or three-quarter, the tailpipe is at the rear edge
#: (real plumes sit beside the box: centroid x p10 -0.86 / p90 1.47 of its width).
TAILPIPE_ZONE = (0.02, 0.98, 0.10)
#: Where across the zone: (probability, low, high) -- mostly towards the sides.
TAILPIPE_X_MIX = ((0.45, 0.02, 0.25), (0.45, 0.75, 0.98), (0.10, 0.25, 0.75))
STACK_TYPES = frozenset({"truck", "bus"})
#: Of positives on a truck/bus, the share given a stack origin (top rear).
STACK_SHARE = 0.18
#: Round 4: stack plumes are off.  A box's top is not where a stack is (bus
#: roofs, cargo, cranes): by eye, 14 of 16 stack placements of the first r4
#: iteration were implausible.  Side views of heavy vehicles are then no
#: source either; the stack code stays for a later, located stack origin.
STACK_PLUMES = False
#: Heavy truck / bus probability a stack source needs (round 4c annotates no
#: ``p_heavy``: with stacks off, no vehicle is a heavy source).
P_HEAVY_MIN = 0.80
#: Plume size: its dense matte's area (alpha >= 0.10 at the drawn opacity) over
#: the vehicle box area, log-normal -- real plumes: p10 0.11, median 0.30, p90
#: 1.2 -- clipped to the range; ``(log10 median, log10 sigma)``.
PLUME_AREA_LOG10 = (math.log10(1.25), 0.40)
#: Plume elongation along its drift (length / width multiplier, log-uniform from
#: the first value to the second; area kept): real trails reach 2.3x the box
#: width (p90 width / box).
PLUME_STRETCH = (1.0, 4.0)
#: Round 4c: both by the source box's share of the frame.  Real plumes, item-weighted: boxes under 2% of
#: the frame (distant vehicles) trail plumes 0.7x their area and 2.2x their width at the median; boxes of
#: 15-45% 0.23-0.26x and 0.8-0.9x; above 45% 0.16x and 0.5x.  Knots ``(box share, area median, stretch
#: max)``, log-linear in the box share, flat outside; the medians are the dense matte's and sit above the
#: real labels' (no alpha gain: the visible label is smaller; the room each source has truncates them).
#: PLUME_AREA_LOG10 / PLUME_STRETCH hold for shares the knots do not set (none).  Round 4d: the area
#: medians x1.25 (and ROOM_FILL 1.6, PLUME_AREA_RANGE to 2.5): the D2 ground / neighbour rules re-draw
#: large plumes more often, and the emitted label areas had fallen below real at every box share (G1
#: area / box KS 0.31 on the gate positives; 0.24 with these).  Round 4e: area x1.1, stretch x1.2 -- the
#: sources without ground below them (SOURCE_ROOM_BELOW) were the ones trailing plumes along the frame's
#: bottom edge, the widest; without them few plumes passed 1.8x the box width (real p90 2.3; G1 width / box
#: KS 0.266 on the r4e gate sample, 0.21 with these on a non-gate tuning seed).
#: Round 4g P3e (ruling 9): the stretch max at shares 0.15 / 0.45 4.8 / 3.6 -> 7.0 / 6.0 (the close-range upper
#: tail: real width / box p90 2.07 over shares of 14%, ours 1.35; the extent rules still bound the length), and
#: the area medians at 0.005 / 0.02 3.025 / 2.75 -> 4.5 / 3.6 with PLUME_AREA_RANGE's top 2.5 -> 4.0 (real labels
#: of boxes under 1% of the frame: area / box median 0.91, p90 3.1; ours 0.49 / 0.93 once PLUME_SPREAD_BY_BOX_SHARE
#: gave them the room).  Non-gate seeds 4242-4244 pooled, loose rule: width KS 0.237 -> 0.226, skips 4.2% -> 7.5%.
PLUME_SIZE_BY_BOX_SHARE = ((0.005, 4.5, 10.8), (0.02, 3.6, 8.4), (0.15, 1.925, 7.0), (0.45, 1.375, 6.0))
#: W9 (round 4c): the stretch and drift are drawn to fit the extent / reach rules (:meth:`_place`): the
#: plume's length at most PLUME_FIT[0] of the extent allowed, its dense matte taken as an ellipse of
#: elongation PLUME_FIT[1] x the stretch.  Draws that could never pass were most of the rejections.
PLUME_FIT = (0.9, 1.7)
PLUME_AREA_RANGE = (0.04, 4.0)
#: W9 (round 4c): the area draw is truncated (re-drawn) at the room the plume
#: has -- ROOM_FILL x the ground outside the box in the rows and columns a plume
#: may cover (:func:`plume_room`), over the share of it that must lie outside the
#: box: plumes that could never pass the inside-box / ground rules are not rendered.  Round 4d: 1.6 (see
#: PLUME_SIZE_BY_BOX_SHARE) -- the room is an estimate; the ground rule itself decides.
ROOM_FILL = 1.6
#: Drift direction, degrees below horizontal, pointing away from the box centre:
#: ``(probability, low, high)``.  Exhaust trails behind a moving vehicle (sideways
#: in the image) and spreads over the ground behind it (towards the camera:
#: down in the image) -- most of it outside the box.
#: Round 4g P3e (ruling 9, width): 0.50 / 0.35 / 0.15 -> 0.65 / 0.25 / 0.10 -- more trails along the road
#: (real width / box p75 2.03, p90 2.32 against 1.19 / 1.44 at 4.3.0).
DRIFT_MIX = ((0.65, -20.0, 25.0), (0.25, 25.0, 65.0), (0.10, 65.0, 100.0))
#: Share of plumes drifting back across the box instead of away from it.
DRIFT_INWARD_SHARE = 0.15
STACK_ELEVATION = (45.0, 100.0)
#: Per positive, the most of the plume's dense matte allowed inside the vehicle
#: box, uniform in this range: some overlap with the body (smoke in front of the
#: rear bumper) stays, but the median is well under 0.2 (round 4c: real labels
#: lie outside their box -- inside share median 0, p90 0.06 -- and a plume over
#: the dark underbody measures brighter than its ring).
INSIDE_BOX_CAP = (0.05, 0.35)
#: W9: a plume whose pre-turbulence dense matte is this much over its cap is given up before the
#: turbulence is drawn (:meth:`CompositeGenerator._place`; measured: none of those ends within its cap).
INSIDE_PRECHECK_MARGIN = 0.10
#: Round 4d (D7): the other placement rules are pre-checked on the pre-turbulence matte too (dense
#: proxy: >= PRECHECK_DENSE of its peak, as the inside pre-check), every limit loosened by PRECHECK_SLACK
#: (x the share limits; + (slack - 1) x the box for the extent / rise / reach / roof lines).  Observed
#: (40 gate positives, 5836 placements, the precheck only watching): at 1.2 it gives up 8 of the 461
#: placements that would pass after the turbulence (1.7%; 1.0: 7.4%) and 42% fewer fail there than at 1.5.
PRECHECK_DENSE = 0.10
PRECHECK_SLACK = 1.2
#: Round 4c: a rear-view source with less than INSIDE_CLOSE[0] x its height of frame below it (a close
#: vehicle at the frame's bottom: its exhaust can only show over its bumper or beside it) may keep up to
#: INSIDE_CLOSE[1] more of its plume inside the box, scaled by how little room there is.  Without it two
#: in three such vehicles never kept a plume (W6: their positives spent other frames).
INSIDE_CLOSE = (0.40, 0.30)
#: Extra softening of the plume's own edge (Gaussian sigma, frame px, uniform):
#: real plume boundaries are softer than the mattes' (implied edge sigma: median
#: 1.1 px, p90 3.2 px).
PLUME_EDGE_SOFTEN = (0.3, 2.5)
#: Round 4c (F2, G10): smoke is a participating medium.  The element's matte,
#: modulated by multi-octave turbulence, is a density d; the optical depth is
#: k * d and the opacity alpha = 1 - exp(-k d) (transmittance exp(-k d)).  Per
#: plume, k is solved so that the 95th percentile of alpha over the plume
#: (alpha >= LABEL_MIN_ALPHA) hits a target drawn from ALPHA_P95_QUANTILES --
#: the real plumes' spread (realvid temporal background-subtraction alpha,
#: item-weighted: p10 0.45, p25 0.51, median 0.64, p75 0.82, p90 0.90; almost
#: none of a real plume is at alpha >= 0.9).  Round 4's peak-opacity mixture
#: and alpha gain made "ink blots" (alpha p95 median 0.95, 10% opaque).
ALPHA_P95_QUANTILES = ((0.0, 0.36), (0.10, 0.45), (0.25, 0.51), (0.50, 0.64), (0.75, 0.82), (0.90, 0.90),
                       (1.0, 0.94))
#: Rank correlation (Gaussian copula) between a plume's density and its drawn
#: contrast: thick smoke is the high-contrast smoke, so the contrast is reached
#: through the smoke's colour (in-scattered light), never by thickening it.
DENSITY_CONTRAST_RHO = 0.85
#: Round 4f (R1): strength coupled to zoom.  The density's normal score is correlated ZOOM_DENSITY_RHO
#: with the c_ver crop's upscale rank (:func:`upscale_rank`; roi tiles: uncoupled), the contrast follows
#: it (DENSITY_CONTRAST_RHO), the edge softening is anti-correlated ZOOM_SOFTEN_RHO -- marginals kept
#: (Gaussian copula).  Real reference (p6diag, 19 items with plume regions): item median dE vs region
#: upscale Spearman 0.43 (permutation p 0.06), |dL| 0.46 (p 0.05), edge sigma -0.30 (p 0.22).
ZOOM_DENSITY_RHO = 0.6
ZOOM_SOFTEN_RHO = 0.6
#: ... and the crop upscale to the scene's box share (normal scores, -ZOOM_BOX_RHO; both marginals kept, so
#: negatives -- the same scene draws -- keep the positives' joint too, C6).  Real reference: item median
#: upscale vs box over frame Spearman +0.28 (p 0.24, 19 items): no measurable relation either way.
ZOOM_BOX_RHO = 0.6
#: A placement whose tile fails :func:`visible_core` is redrawn stronger (density and contrast normal
#: scores + STRENGTH_STEP, softening halved) up to STRENGTH_RETRIES times, then re-placed.
STRENGTH_RETRIES = 2
STRENGTH_STEP = 0.7
#: ... and every placement's density / contrast normal score starts STRENGTH_BASE up (the visible-core rule
#: keeps the stronger part of the drawn distribution; G1 is measured on what is emitted).
STRENGTH_BASE = 0.8
#: Forward scattering: behind the smoke the background is seen through a blur
#: of SCATTER_SIGMA px (uniform, at FRAME_MIN_H rows), mixed in with weight
#: 1 - exp(-SCATTER_GAIN x depth): the thicker the smoke, the less of the
#: background's contrast and detail survives (real: fine texture in the plume
#: core 0.29 x its ring's, item-weighted median).
#: Round 4g P3h (cal784 G4: dark cores read as shadow or a vehicle's underside): SCATTER_GAIN 1.0 -> 0.35 -- a
#: veil: the ground's texture stays faintly visible through the smoke, attenuated by it (at gain 1 a core of alpha
#: 0.9 hid all of it behind a blurred, flat field; tile-scale texture ratio core / ring of dark 0-1.5x tiles 0.61
#: at 4.3.2 against the real 0.79).
SCATTER_SIGMA = (1.0, 3.0)
SCATTER_GAIN = 0.35
#: Density turbulence (F2 / F3): the element's density is modulated by a
#: multi-scale noise field, log-amplitude uniform in TURBULENCE_AMP, at scales
#: TURBULENCE_SCALES x the plume's size (at least 1.2 px) plus the fine octaves
#: TURBULENCE_FINE_PX (frame px) -- an element enlarged 10x has no structure of
#: its own left at the crop's scale.
#: Round 4g P3e (cal782: "cotton-ball" / "sticker" puffs, speckle, splash clouds): the fine octaves
#: (TURBULENCE_FINE_PX, 1.2 and 2.2 frame px) are gone and no octave is finer than TURBULENCE_MIN_PX (was 1.2).
#: At a log-amplitude up to 0.9 they cut the plume into popcorn-sized lumps a few px across, bright and
#: clear by turns -- the pasted-puff texture -- and at a high crop upscale the crop-scale octaves
#: (CROP_TURBULENCE_SCALES) already give the tile its own structure.  The amplitude range is lowered with
#: them (real plume texture: DoG band-pass std of L* inside the plume's bbox crop, item-weighted p25/50/75/90
#: 1.9 / 3.1 / 3.8 / 4.5; at 4.3.0 2.5 / 3.4 / 4.8 / 6.1 on non-gate seed 4242, KS 0.20 -- the upper tail).
TURBULENCE_AMP = (0.3, 0.7)
TURBULENCE_SCALES = (0.012, 0.03, 0.07, 0.15)
TURBULENCE_FINE_PX: tuple[float, ...] = ()
TURBULENCE_MIN_PX = 2.0
#: Round 4g P3i (ruling 27): the crop-scale octaves (P3), the crop window's wisps and the element's billows at the
#: crop's scale (P3h, CROP_*) are gone.  They were texture that depended on where the tile was cut and on its zoom --
#: structure real smoke cannot have (a real plume does not know where DB-Net will crop it), and a shortcut a
#: segmenter could learn.  All structure is now made at the frame's resolution before the camera stage
#: (PLUME_DENSITY); a high-zoom tile of a real plume is blurry and blocky, and ruling 11 labels what is not visible.
#: Round 4g P3g (ruling 16, generator 4.3.2; cal783 G5 63%: flat stains / puddles, camouflage blotches, snow
#: trails, hard edges).  A non-stack plume's density is a volumetric envelope (:func:`plume_envelope`), no longer
#: an element matte rotated to the drift and stretched: 4.3.1 stretched the element along the drift by
#: sqrt(stretch) and thinned it across by the same factor -- width bought by thinning, so the wider the plume
#: the lower it lay (frame-scale height / box median 0.52 against the real 0.87, height / width 0.45 against
#: 0.63, far / near height 1.0), a low ribbon along the road that read as a wet stain; and the element's own
#: cut sides became straight plume edges (cal783 c_184: an element side cut by its image border, rotated 87
#: degrees and stretched 3.5x, the "straight hard top edge"; c_251 the "trapezoid").  The envelope is a cone
#: from the exhaust along the drift: a Gaussian cross-section whose sigma grows linearly from PLUME_CONE_SOURCE
#: x the box height at the source to the far end's (the drawn far height / 2 PLUME_CONE_VISIBLE), a centre line
#: that rises (buoyancy) by PLUME_CONE_RISE x the far height, an axial density falling as (sigma0 / sigma(s)) **
#: PLUME_CONE_DECAY -- the smoke thins as it spreads -- that dissolves over the last PLUME_CONE_FADE of its
#: length, and an outline displaced by a smooth field at the scale of the local thickness (PLUME_CONE_WARP x
#: sigma(s)): billowy, soft, one body.  Width comes from the cone's length and spread, never from thinning.
#: Knots ``(box share, length median in box widths, far height median in box heights)``, log-linear in the share,
#: flat outside; both log-normal (PLUME_CONE_LOG_SIGMA, normal scores correlated PLUME_CONE_RHO) and fitted to the
#: extent / rise / reach / room the source has (:meth:`CompositeGenerator._place_envelope`).  Real reference
#: (p6diag frame-scale labels, item-weighted): width / box 2.17 / 0.95 / 0.83 / 0.52 and height / box 1.32 /
#: 1.19 / 0.85 / 0.55 at box shares under 2%, 2-15%, 15-45% and over 45%; their tops sit 0.5-0.6 box heights
#: above the box bottom (top_rel median 0.40-0.52).
PLUME_CONE_BY_BOX_SHARE = ((0.005, 2.8, 1.4), (0.02, 2.1, 1.2), (0.15, 1.4, 1.0), (0.45, 0.85, 0.75))
PLUME_CONE_LOG_SIGMA = (0.40, 0.30)
PLUME_CONE_RHO = 0.3
PLUME_CONE_SOURCE = (0.03, 0.08)
PLUME_CONE_SOURCE_MIN_PX = 0.8
PLUME_CONE_VISIBLE = 1.1
PLUME_CONE_RISE = (0.35, 0.55)
#: Round 4g P3g pre-check: the rise was 0.05-0.35 of the far height -- the cone then grew about as much down as up,
#: its lower half spread over the road under the source (dark plumes read as stains on the asphalt).  At 0.35-0.55
#: the lower edge stays near the exhaust's height (the ground bounds it) and the cone grows upward.
#: ... and the cross-section is lopsided: its sigma above the centre line x (1 + PLUME_CONE_ASYM), below x (1 -
#: PLUME_CONE_ASYM) (x |the across-drift part of "up"|: none for a plume drifting straight down) -- buoyant smoke
#: billows up, the ground holds its underside.  Frame-scale labels at close range (box share >= 15%, seed 4242):
#: the bottoms already sat where the real ones do (bottom / box median 1.17 against 1.14) but the tops 0.27 box
#: heights low (top_rel 0.67 against 0.40) -- the symmetric cone put half its spread on the road.
PLUME_CONE_ASYM = 0.3
#: ... and the cone widens at least PLUME_CONE_SPREAD_MIN-fold from its source: a cone squeezed under the rise /
#: ego lines starts thinner, down to PLUME_CONE_SOURCE_SHRINK x its drawn source sigma, and one squeezed further is
#: re-placed.  At 1.2-fold (4.3.2 draft) a squeezed cone was a tube of even thickness with a round end, the
#: pre-check's "sausages"; with no lower bound on the source the squeezed cones became worms of smoke lying on the
#: road (far heights 0.06-0.17 box heights from draws of 0.7-1.0).  Re-placing every cone squeezed under 35% of
#: its drawn far height instead emptied the closest cell (box share >= 35%: 3 of 160 draws placed, 17 of its 20
#: frames dead; G1 box_over_frame KS 0.30), and cutting such cones short put them inside the box.
PLUME_CONE_SPREAD_MIN = 2.0
PLUME_CONE_SOURCE_SHRINK = 0.5
#: ... and a cone the fit leaves under PLUME_CONE_MIN_HEIGHT x the box height at its far end is re-placed: with the
#: camera's hood or the frame's bottom just under the exhaust the source starts thin and the fit kept 0.06-0.2
#: box-height worms and sausages along the hood line (pre-check).  Real frame-scale label heights: p25 0.60-0.66
#: box heights at every box share.  At 0.25 the closest cell (box share >= 35%, beside a box that fills the frame)
#: placed 4 of 160 draws (12 with no floor; non-gate seed 4242), at 0.15 8 (box share 25-35%: 20 of 336, 27).
PLUME_CONE_MIN_HEIGHT = 0.15
#: ... the cross-section's order (:func:`plume_envelope`: 1 Gaussian, soft edges; above 1 a flatter body whose
#: fall-off steepens -- at 1.3-2.2 the depth mapping saturated the body into a flat opaque sheet with a sharp
#: outline, the "stain" look), and the visible extent above / below the far axis end, x the far height, the
#: first (analytic) fit assumes.  The fit is then checked on the envelope itself: its visible extent (the body
#: :func:`edge_ramp` keeps at the plume's depth scale, :func:`depth_scale` on the proxy, its alpha floor divided
#: by PLUME_CONE_VIS_MOD for the texture's reach and the ramp) is brought, by up to PLUME_CONE_FIT_ITERS rescalings, to within
#: PLUME_CONE_FIT_MARGIN x the box height of the rise and reach lines and to the frame's edge band, its far
#: height grown back towards the drawn one where the analytic fit was too cautious.  The far height is at most
#: PLUME_CONE_ASPECT_MAX x the length: a short fat cone has no room to spread and thin, and reads as a blob.
PLUME_CONE_ORDER = (1.0, 1.15)
PLUME_CONE_HALF = 0.55
PLUME_CONE_VIS_MOD = 1.3
PLUME_CONE_FIT_ITERS = 3
PLUME_CONE_FIT_MARGIN = 0.04
PLUME_CONE_ASPECT_MAX = 1.0
#: ... and at least PLUME_CONE_ASPECT_MIN x the length (a cone squeezed under the rise / ego lines is shortened,
#: never drawn as a thin rod along the road: the pre-check's "white stick").
PLUME_CONE_ASPECT_MIN = 0.25
#: ... and its visible extent runs at most PLUME_CONE_FRAME_RUN x the distance to the frame's side past the source:
#: to the frame's edge, its fading far end in the edge band (FRAME_EDGE_MAX_SHARE; real plumes leave the frame,
#: width / box p75 2.0, but at 1.25 the edge-band rule took a third of the close-range geometry draws).
PLUME_CONE_FRAME_RUN = 1.0
#: ... the axial density falls as (sigma0 / sigma(s)) ** PLUME_CONE_DECAY (1: the column density of a fixed load
#: spread across the drift; below 1, some of the far body's loss is the fade's) -- the dense core near the source,
#: the far body translucent.
PLUME_CONE_DECAY = (0.6, 1.1)
#: The cone's drift (degrees below horizontal, as :data:`DRIFT_MIX`): mostly along the road.  4.3.1's mix put 35%
#: of the plumes 25-100 degrees down the frame -- with the cone's own spread and rise those ran their far end
#: past the reach line (real frame-scale labels end 0.2 / 0.8 box heights below the box at close / distant range).
PLUME_CONE_DRIFT_MIX = ((0.75, -10.0, 20.0), (0.20, 20.0, 50.0), (0.05, 50.0, 90.0))
#: ... and with no room below its source for the cone's lower half (the reach / ego line just under the exhaust)
#: it drifts up, at most asin(PLUME_CONE_UP_MAX) (25 degrees) above horizontal, instead of being dropped.
PLUME_CONE_UP_MAX = 0.42
PLUME_CONE_FADE = (0.25, 0.45)
PLUME_CONE_WARP = (0.25, 0.45)
#: ... computed on a proxy grid of at most ENVELOPE_PROXY_PX a side (it is smooth at the scale of sigma0), the
#: smallest sigma there at least ENVELOPE_MIN_SIGMA proxy px.
ENVELOPE_PROXY_PX = 256
ENVELOPE_MIN_SIGMA = 0.6
#: Round 4g P3h (ruling 23, the render budget): the fit's iterations and the cheap checks (low-resolution,
#: inside-box, the geometry precheck) run on a proxy of at most ENVELOPE_FIT_PX a side -- the render's
#: ENVELOPE_PROXY_PX proxy is made once, for a geometry that passed them.  4.3.2 made every fit iteration at 256
#: px: half of the generator's time went to plumes the low-resolution check then gave up (seed 4250, 40 loose
#: positives: 26 candidates per positive, 10 placements per candidate, 2.8 envelopes per placement).  The random
#: fields are drawn on a grid of at most ENVELOPE_NOISE_PX a side whatever the proxy (:func:`plume_envelope`), so
#: both proxies hold the same plume.
ENVELOPE_FIT_PX = 96
ENVELOPE_NOISE_PX = 96
#: Round 4g P3h (ruling 20: G1 edge_sigma_px KS 0.308 at 4.3.2 -- the Gaussian cone's falloff and its ramp left
#: the frame-scale outline softer than real, box share 15-45%: L* gradient p90 at the label's edge 1.85 / px against
#: the real 4.24, edge sigma p50 2.8 px against 1.9).  A sharp-shouldered cross-section whose sharpness varies along
#: the outline (:func:`plume_envelope` *shoulder*): where the outline is crisp the Gaussian is cut to zero at
#: PLUME_SHOULDER_U sigma(s) from the centre line over PLUME_SHOULDER_W sigma(s), elsewhere its soft tail stays.
#: The crispness follows the billows (weight PLUME_SHOULDER_BULGE: crisp where the warp bulges the outline out, a
#: billow's front; wispy between billows and over the dissolving far end), about PLUME_SHOULDER_CRISP of the
#: envelope crisp, the map's edges PLUME_SHOULDER_SPAN wide (unit-std field units).  Where crisp, the edge ramp
#: and the extra edge blur are those of a crisp edge too (:func:`edge_ramp` *crisp*, :meth:`CompositeGenerator._soften`):
#: one soft body, its outline locally crisp and locally wispy.  (3g: no ramp anywhere gave KS 0.25 and crisp
#: puddles, wedges and sausages with a drawn edge by eye; a global super-Gaussian order of 1.3-2.2 a flat sheet.)
PLUME_SHOULDER_U = (1.6, 2.2)
PLUME_SHOULDER_W = 0.25
PLUME_SHOULDER_W_PX = 1.2
#: P3h: 0.55-0.85 crisp (was 0.30-0.60) with the ramp at ENVELOPE_RAMP_SIGMA 0.2 -- the tile's ring around the label
#: core sat under the soft tail (ring alpha 0.22-0.24; non-gate seed 4243, n 200: edge KS 0.11-0.15 either way).
PLUME_SHOULDER_CRISP = (0.55, 0.85)
PLUME_SHOULDER_BULGE = 0.7
PLUME_SHOULDER_SPAN = 0.8
#: The element is the envelope's internal texture only (:func:`element_texture`): its matte's band-pass log
#: ratio (blurs of ELEMENT_TEXTURE_BLUR x its side), weighted to zero outside its own dense support (its outline
#: never shows), unit std, mapped along the drift (its across extent PLUME_TEXTURE_SCALE x the plume's mean
#: thickness, along up to PLUME_TEXTURE_ANISO x that; mirrored beyond) at log-amplitude PLUME_TEXTURE_AMP.
ELEMENT_TEXTURE_BLUR = (0.006, 0.06)
PLUME_TEXTURE_SCALE = (1.0, 1.6)
PLUME_TEXTURE_ANISO = 2.0
PLUME_TEXTURE_AMP = (0.15, 0.30)
#: Density turbulence inside the envelope (ruling 16: low amplitude, a floor, never a threshold): log-amplitude
#: ENVELOPE_TURB_AMP at scales ENVELOPE_TURB_SCALES x the plume's mean thickness (no octave finer than a quarter
#: of it, at least TURBULENCE_MIN_PX), and the whole modulation (texture x turbulence) clipped to
#: ENVELOPE_MOD_CLIP: it can thin the smoke to 0.6 of its envelope, never cut it into islands.
#: (Pre-check: texture 0.25-0.45 and turbulence 0.12-0.28 mottled the dark bodies -- camouflage on the road; the
#: volume's light, ENVELOPE_LIT_AMP, now carries the structure.)
ENVELOPE_TURB_AMP = (0.08, 0.20)
#: ... light smoke keeps more of both (PLUME_TEXTURE_AMP_LIGHT, ENVELOPE_TURB_AMP_LIGHT): it is held translucent
#: (LIGHT_ALPHA_P95_MAX) and its colour near white, where the light's shading cannot show -- at the dark plumes'
#: amplitudes large light plumes read as smooth white "sausages".
PLUME_TEXTURE_AMP_LIGHT = (0.30, 0.50)
ENVELOPE_TURB_AMP_LIGHT = (0.15, 0.30)
ENVELOPE_TURB_SCALES = (0.25, 0.5, 1.0)
ENVELOPE_MOD_CLIP = (0.6, 1.5)
#: Round 4g P3g: the volume's light.  A cloud is lit from above: the upper faces of its billows lighter, their
#: undersides darker (real dark plumes are cauliflowers of light-grey tops over near-black hollows; a dark
#: plume of one flat colour read as a stain on the road).  The smoke's colour is scaled by ``exp(amp x
#: tanh(ENVELOPE_LIT_GAIN x b x d log(density) / dy))`` -- b the blur (ENVELOPE_LIT_BLUR x the plume's mean
#: thickness) the log density is taken at, amp drawn in ENVELOPE_LIT_AMP -- within SMOKE_SHADING.
ENVELOPE_LIT_AMP = (0.25, 0.40)
ENVELOPE_LIT_BLUR = 0.12
ENVELOPE_LIT_GAIN = 3.0
#: Round 4g P3i (ruling 27, generator 4.4.0): the plume's density source.  4.3.2-4.3.3 made it procedurally -- a
#: cone envelope with noise and an element's texture mapped onto it (:func:`plume_envelope`), and 4.3.3 added wisps
#: inside the crop window: at both scales the look failed (3h pre-check: 53 of 75 tiles featureless, white cotton,
#: low dark sausages; frame-scale height / box 0.53 against the real 0.87, image islands 1 against 2).  Now:
#: * ``"sim"``: a snapshot of the offline smoke-simulation library (:mod:`.plume_sim`, ``plume_sims_v1`` in the
#:   cache): buoyant rise, a pulsed jet, crosswind shear, vorticity confinement, dissipation -- the morphology
#:   (rise, puffs, fragmentation, dispersal) comes from the flow (:meth:`CompositeGenerator._place_sim`);
#: * ``"hybrid"``: the sim's density x a real element's fine texture at the element's native resolution (one element
#:   px per frame px, never enlarged: HYBRID_TEXTURE_*);
#: * ``"element"``: a real element's alpha at its native resolution (never enlarged), a smooth falloff along the
#:   drift only as gentle attenuation (ELEMENT_ENVELOPE_GAMMA; :meth:`CompositeGenerator._place_element_native`);
#: * ``"envelope"``: 4.3.3's (kept for comparison only).
#: Chosen by the P3i bake-off (seed 4246; the ruling-29 measures and by eye).
#: * ``"library"`` (round 5, generator 5.0.0): a REAL plume from the real-plume library (:mod:`.plume_library`;
#:   :meth:`CompositeGenerator._place_library`) -- every sim / procedural density failed the in-frame realism gate.
PLUME_DENSITY = "library"
#: The sim plume's dense extent (alpha >= LABEL_MIN_ALPHA at the drawn depth scale), by the box's share of the frame:
#: knots ``(box share, length median in box widths along the drift from the exhaust, height median in box heights,
#: up + down)``, log-linear in the share, flat outside; both log-normal (SIM_LOG_SIGMA, normal scores correlated
#: SIM_RHO).  A snapshot is picked among the SIM_ASPECT_K whose aspect (height / length) is nearest the drawn one,
#: and scaled to it: uniformly, with at most SIM_ANISO between its axes.
SIM_PLUME_BY_BOX_SHARE = ((0.005, 3.0, 1.9), (0.02, 2.2, 1.6), (0.15, 1.4, 1.35), (0.45, 0.7, 0.75))
SIM_LOG_SIGMA = (0.35, 0.30)
SIM_RHO = 0.3
SIM_ASPECT_K = 24
SIM_ANISO = (0.85, 1.18)
#: ... preferring (at least SIM_PICK_MIN of them) snapshots whose smoke below the exhaust fits the room below the
#: source; fitted to the rise / reach / ego / frame lines by a scale across (the extent, the frame's sides) and one
#: down the frame, at most SIM_FIT_ANISO apart (1.5 -> 2.0: at 1.5 a plume cut short by the frame's side was cut
#: as low -- 'aniso' bound 60% of the close-range fits on seed 4246).
SIM_PICK_MIN = 3
SIM_FIT_ANISO = 2.0
#: Round 4g P3k (ruling 38, variant B): SIM_FIT_ANISO for a close source (CLOSE_SIZE_SHARE) -- relaxed only as far
#: as the real close plumes need (see PLUME_GEOMETRY).
SIM_FIT_ANISO_CLOSE = 2.0
SIM_PICK_TRIES = 12
#: Snapshots are fitted and rendered at SIM_RES of their grid (column density: no finer structure survives); the
#: fit samples at most SIM_FIT_POINTS of the dense cells (its extremes are the hull's, exact).
SIM_RES = 0.5
SIM_FIT_POINTS = 600
#: Round 4g P3m (throughput, ruling 61): the snapshots' column densities a generator keeps (an LRU memo, keyed by
#: snapshot: the tiles are unchanged).  4.4.3's depth spread made each density about 2.6 ms; at 1,024 a render
#: worker re-made about 410 per tile (seed 4247, 60 tiles: 5,104 distinct of 84,332 lookups), at 3,072 about 170
#: (about 100 KB each: about 0.3 GB per worker).
SIM_CACHE_SIZE = 3072
SIM_UP_SHARE = 0.75
#: The drift turns to the other side when the room from the exhaust to the frame's side is under SIM_SIDE_REACH x
#: the drawn length and the other side has more.
SIM_SIDE_REACH = 0.6
#: A 2D snapshot seen as the column density through a 3D plume (:func:`sim_column_density`): blurred at
#: SIM_COLUMN_REL x its height, SIM_COLUMN_KEEP of its own log density kept, compressed to SIM_COLUMN_GAMMA.
SIM_COLUMN_REL = 0.06
SIM_COLUMN_KEEP = 0.25
SIM_COLUMN_GAMMA = 0.6
#: ... less SIM_COLUMN_FLOOR of its p99.9 before the compression and tapered to zero over the outer
#: SIM_COLUMN_TAPER cells of the stored crop: the compression lifts the snapshot's faint far field (0.1-0.2% of its
#: peak) to the body's median, a uniform veil filling the warped crop -- a parallelogram pasted on the road
#: (the hyb2 pre-check sheets).
SIM_COLUMN_FLOOR = 0.01
SIM_COLUMN_TAPER = 3
#: ... and its near field diffused: within about SIM_NEAR_REL x its height of the exhaust (Gaussian weight) the
#: density is blurred at SIM_NEAR_BLUR x the column's sigma.  A 2D jet keeps the exhaust's pulses as a string of
#: round puffs (a ball chain, a sausage) where a real exhaust's puff opens into a cone within a few tailpipe widths
#: -- and the DB-Net crops sit right there (the hyb3 / sim3 pre-check tiles: chains, balls and tubes by the wheel).
SIM_NEAR_REL = 0.20
SIM_NEAR_BLUR = 1.6
#: Round 4g P3l (G5 classes 1-2, cal785: worms, tubes, sausages, serpentine S-curls; upright figure-like columns):
#: the sim's density diffusion is one fixed blur per step (plume_sim ``diffusion``), so a 2D plume widens only as the
#: square root of its travel and keeps a tube of nearly constant width -- and its vortex street's coherent S-turns,
#: a 2D flow having no vortex stretching to break them up -- along its whole path.  A turbulent plume's eddies grow
#: with it: its width grows linearly with the distance from the source (a round jet's scalar half-width, as a
#: Gaussian sigma, about 0.1 x the distance: Pope, Turbulent Flows, ch. 5) and its depth with it, and the line of
#: sight through that depth averages the in-plane structure over eddies of that size.  The column density is
#: therefore blurred, beyond the column's own sigma (added in quadrature: independent spreads), at SIM_DEPTH_SPREAD x
#: the distance from the exhaust: the far plume widens and thins as a 3D one does (its mass kept), the near field
#: keeps its shape.  Drawn from SIM_DEPTH_STEPS blur levels per octave, interpolated in log sigma.
SIM_DEPTH_SPREAD = 0.10
SIM_DEPTH_STEPS = 2
#: Round 4g P3i: snapshots a plume never looks like are not used (re-picked; the verdict of
#: :meth:`CompositeGenerator._sim_density`, remembered by :meth:`CompositeGenerator._sim_usable`):
#: * "boxed": smoke that filled the sim's domain and was removed in its sponge band (plume_sim.SIM_SPONGE) ends in
#:   straight, axis-aligned edges -- a rectangle pasted on the road.  Over SIM_SPONGE_MAX (of its peak) on the line
#:   SIM_SPONGE_LINE cells from the domain's border: 27% of the library; below it the density is faded out over
#:   SIM_SPONGE_FADE cells inside the band (smoothstep), never cut.
#: * "chain": a pulsed jet in a strong crosswind -- a thin chain of puffs along a line, a dark sausage or snake on the
#:   road at frame scale.  Its dense matte's mean thickness (2 x area / perimeter) under SIM_THICK_MIN x its longest
#:   side (by eye on 27 snapshots: chains 0.06-0.15, billowing plumes 0.19-0.30).
SIM_SPONGE_LINE = 12
SIM_SPONGE_MAX = 0.02
SIM_SPONGE_FADE = 24
SIM_THICK_MIN = 0.13
#: The visible area of a sim plume as a share of its dense bbox (length x height; for the room the source has).
SIM_FILL = 0.45
#: Drift, degrees below horizontal, ``(probability, low, high)``: the sim's wind axis is sheared down by that angle
#: (its buoyant "up" stays up; a rotation would tip the rise sideways).  At most 45 degrees: a steeper shear is a
#: smear, not a plume coming towards the camera.
SIM_DRIFT_MIX = ((0.80, -10.0, 20.0), (0.20, 20.0, 45.0))
#: Round 4g P3j (ruling 34): a close vehicle's plume rises beside it, as the real ones do (box share >= 15% -- 86
#: plumes of 17 items, item-weighted: inside share p50 0, p75 0.06; top_rel 0.40; the plume's centre CLOSE_LATERAL
#: box widths from the box's).  4.4.0's rose over the box's lower corner from the tailpipe (inside p50 0.21, its
#: centre 0.58 box widths out; 85% of the fits broke the inside cap, the generator's main cost).  From
#: CLOSE_LATERAL_SHARE[0] of the frame (fully at [1]; log-linear between) the plume drifts outward -- away from the
#: box's centre, never back across it (DRIFT_INWARD_SHARE off) -- level (CLOSE_DRIFT_MIX: the wake carries it out
#: sideways, its own buoyancy lifts it; no shear towards the camera, whose hood bounds a close source's reach), and
#: its visible start is carried outward from the tailpipe: by the offset that puts its dense body's centre at a
#: lateral position drawn from the real close plumes' (CLOSE_LATERAL, quantile knots of |cx_rel - 0.5|), at most
#: CLOSE_LATERAL_GAP x PLUME_SOURCE_GAP x the box height -- the body still meets its source (plume_body_problem).
#: The inside measure and its cap (INSIDE_BOX_CAP) are unchanged.  Round 4g P3k (ruling 38): only in the "occluded"
#: geometry (PLUME_GEOMETRY below; off in generator 4.4.2).
CLOSE_LATERAL_SHARE = (0.05, 0.15)
CLOSE_DRIFT_MIX = ((1.0, -10.0, 10.0),)
CLOSE_LATERAL = ((0.0, 0.07), (0.10, 0.18), (0.25, 0.31), (0.50, 0.80), (0.75, 1.05), (0.90, 1.44), (1.0, 1.48))
CLOSE_LATERAL_GAP = 0.8
#: Round 4g P3k (ruling 38): the plume's geometry, one code path for both of the ruling's variants:
#: * ``"occluded"`` (variant B): the close-range drift above, and the camera's hood line and the frame's edges are
#:   OCCLUDERS -- the plume is rendered at its drawn size and the part of it below the hood line or outside the frame
#:   is hidden (its label with it); they never shrink it (4.4.1's fit squeezed the whole plume until its faint matte
#:   cleared the hood line and its dense matte the frame's edge bands: close-range fit scale p50 0.46, G1 area 0.35).
#:   A close source's dense size is drawn from the real close plumes (CLOSE_SIZE_*) and its fit may squeeze across up
#:   to SIM_FIT_ANISO_CLOSE x down;
#: * ``"fitted"`` (variant A): generator 4.4.0's geometry -- no close-range drift (CLOSE_LATERAL_SHARE unused, its
#:   draw not taken), the hood line and the frame's edge bands as limits the fit shrinks the plume to, every size
#:   from SIM_PLUME_BY_BOX_SHARE, SIM_FIT_ANISO everywhere.
#: The physical albedo (ruling 33) and the rest of 4.4.1 are the same in both.  Generator 4.4.2: ``"fitted"`` (variant
#: A), chosen by the registered G1 rule (P3k, seeds 4242-4244, n 600 pooled): A passed every KS (max 0.236, dE) and
#: share; B failed area_over_box 0.250 (0.2504) and edge_sigma_px 0.283 -- its plumes beside the box are seen against
#: the smooth road, where 4.4.0's were cut by the vehicle's body line (crisp label edges), and wide close plumes run
#: off the frame (visible width p50 0.75 of the drawn).  ``"occluded"`` stays available, off.
PLUME_GEOMETRY = "fitted"
PLUME_GEOMETRIES = ("occluded", "fitted")
#: Round 4g P3m (ruling 60, G1 area_over_box): a side source's plume (view L / R: a rear three-quarter or side view)
#: trails behind the vehicle along the road -- across the picture, out of the frame's side behind the rear end.  The
#: real reference holds no view information (p6diag real_plume_stats_raw: no view field), so its size is set from
#: geometry: a plume's physical size does not depend on the view, and in box units neither does the drawn size (a
#: side box is the car's length where a rear box is its width, and the plume seen side-on shows its length along the
#: road where a rear view shows its spread: both ratios about 2.5), so SIM_PLUME_BY_BOX_SHARE holds for both.  In 4.4.3
#: the "fitted" geometry then shrank it to the frame's side (the edge band, FRAME_EDGE_BAND): 4.4.3 G1 runs, n 600 --
#: side plumes kept a median 0.49 of their drawn length (rear 0.88), the frame in 51 of their 61 fits (rear 138 of
#: 539), their area / box p50 0.10 (rear 0.22) -- the low tail of G1 area_over_box.  The frame's side is the camera's
#: viewport: it hides the smoke beyond it and does not change its size (ruling 38's physics).  With
#: SIDE_FRAME_OCCLUDES that side is an occluder for a side source (the plume is rendered at its fitted size and the
#: frame cuts it, its label with it): no fit to it, no edge-band rule on it; every other limit stays.
SIDE_FRAME_OCCLUDES = True
#: Round 4g P3k (ruling 38, variant B): a close source's (box share in CLOSE_SIZE_SHARE) dense plume size is drawn
#: from the real close plumes' (box share 15-45%: 70 plumes of 15 items, weighted as G1 weighs them): its width over
#: the box width from CLOSE_SIZE_WIDTH and its area over the box area from CLOSE_SIZE_AREA (quantile knots), their
#: normal scores correlated CLOSE_SIZE_RHO (the real pair's, item-weighted).  The dense length along the (level)
#: drift is that width, the dense height the area over SIM_FILL x that width (the visible share of the dense bbox).
#: (SIM_PLUME_BY_BOX_SHARE drew a log-normal around 1.4 -> 0.7 box widths: real close plumes spread far wider --
#: width p10 / p90 0.23 / 2.07 -- than SIM_LOG_SIGMA allows.)
CLOSE_SIZE_SHARE = (0.15, 0.45)
CLOSE_SIZE_WIDTH = ((0.0, 0.166), (0.10, 0.233), (0.25, 0.527), (0.50, 0.835), (0.75, 1.889), (0.90, 2.068),
                    (1.0, 2.268))
CLOSE_SIZE_AREA = ((0.0, 0.053), (0.10, 0.104), (0.25, 0.146), (0.50, 0.240), (0.75, 0.395), (0.90, 1.181),
                   (1.0, 1.224))
CLOSE_SIZE_RHO = 0.62
#: The plume's edge: outside its body (alpha >= SIM_RAMP_REL x its 99th percentile) its alpha is ramped to zero over
#: SIM_EDGE_RAMP_PX frame px -- a fixed width, never the tile's (4.3.x ramped over EDGE_RAMP_TILE_PX tile px at the
#: crop's upscale: an edge that depended on the zoom).
SIM_EDGE_RAMP_PX = 3.0
SIM_RAMP_REL = 0.12
#: The volume's light (:func:`envelope_shading` on the sim's density): lighter tops over darker hollows.
SIM_LIT_AMP = (0.20, 0.35)
#: Hybrid: the element's band-pass log texture (Gaussian blurs of HYBRID_TEXTURE_BLUR frame px = element px) taken
#: inside its dense interior, unit std, mirrored across the plume at one element px per frame px (never enlarged), at
#: log-amplitude HYBRID_TEXTURE_AMP through HYBRID_TEXTURE_CLIP; the element is redrawn (up to 4 times) until its
#: interior is at least HYBRID_ELEMENT_MIN_PX on its long side.
HYBRID_TEXTURE_BLUR = (0.8, 7.0)
HYBRID_TEXTURE_AMP = (0.20, 0.40)
HYBRID_TEXTURE_CLIP = (0.6, 1.6)
HYBRID_ELEMENT_MIN_PX = 96
#: Element: the element at its native resolution at most (ELEMENT_NATIVE_MAX of its long side), attenuated along the
#: drift by ``(1 - s / (1.25 L)) ** ELEMENT_ENVELOPE_GAMMA`` (s the distance along the drift, L the element's length).
ELEMENT_NATIVE_MAX = 0.88
ELEMENT_ENVELOPE_GAMMA = 0.35
#: Round 4g P3i (ruling 27): the smoke's colour is the scene's ambient light in-scattered (:func:`ambient_light`),
#: desaturated to AMBIENT_DESAT of its chroma (smoke is grey), scaled by the smoke's albedo -- solved, one number,
#: for the tile's drawn contrast (the visibility solver); with LIGHT_ALPHA_P95_MAX a light plume's whiteness is
#: bounded by its light and its optical depth (no opaque white cotton).
#: Round 4g P3j (ruling 33, generator 4.4.1): the in-scattered light is the smoke's single-scatter albedo omega times
#: the light falling on it, the albedo the particles' own (one number per plume, solved for the tile's drawn
#: contrast within its material's range; with ALBEDO_LIGHT_MAX gone, the 3h ground cap TILE_LIGHT_REL_MAX gone and
#: the ring-relative dark floor DARK_SMOKE_L_FLOOR no longer used on this path):
#: * soot (dark smoke: black carbon, omega SOOT_ALBEDO) scatters little, and once: an isotropic in-scatter averages
#:   the light from every direction -- the scene's ambient (:func:`ambient_light`: the upper and lower hemispheres
#:   at equal solid angle, the frame's upper half -- sky, buildings, trees as seen from the road -- and its lower
#:   half, the ground).  Dense soot is far darker than that ambient grey (omega <= 0.30); its darkness has a floor
#:   (omega >= 0.05) where 4.4.0 solved it to near black (albedo p50 0.03 of its brighter 0.6 sky / 0.4 ground mix);
#: * mist / steam (light smoke: water or oil droplets, omega MIST_ALBEDO) scatters nearly all of it, lit between
#:   the diffuse ambient (the shaded side) and the sky / sun (the brightest AMBIENT_SKY_Q of the frame's upper
#:   AMBIENT_SKY_BAND): its whiteness is bounded by the sky's luminance x its albedo -- never by the ground it lies
#:   over (4.4.0: 0.95 x the sky / ground mix held 68% of the light plumes at that ceiling, short of their target).
#: The colour is the ambient's, desaturated to AMBIENT_DESAT of its chroma (smoke is grey).  When the albedo is at
#: the bound and the tile's contrast is still out of reach (or overshot), the optical depth moves instead
#: (:meth:`CompositeGenerator._positive`: STRENGTH_DEPTH_STEP up, ALBEDO_THIN_STEPS down).
AMBIENT_SKY_BAND = 0.4
AMBIENT_SKY_Q = 0.10
AMBIENT_DESAT = (0.10, 0.35)
AMBIENT_PROXY_PX = 96.0
SOOT_ALBEDO = (0.05, 0.30)
MIST_ALBEDO = (0.90, 0.99)
#: Round 4g P3m (ruling 62, class 6): a mist is lit by the light where it is, not the frame's.  4.4.x lit every mist
#: by the frame's sky (cal785 c_022 / c_277, frame ocr3vGDK7f4_00632: a mist in a shaded underpass solved to L* 95.9
#: against an ambient of 39 -- an opaque white blob).  :func:`local_shade`: the LOCAL_LIGHT_Q quantile of the linear
#: luminance around the plume (its rect grown by LOCAL_LIGHT_SPAN of its size each side) over the same quantile of the
#: frame's ground (white-patch lightness: the brightest surfaces set the light level, not the dark ones' reflectance),
#: clipped to [LOCAL_SHADE_MIN, 1] -- only ever dimmer (open light keeps the sky bound); the floor is about the
#: share of full daylight a diffuse sky alone gives in shade.  Light smoke only (LOCAL_LIGHT); soot is unchanged.
LOCAL_LIGHT = True
LOCAL_LIGHT_Q = 0.90
LOCAL_LIGHT_SPAN = 1.0
LOCAL_SHADE_MIN = 0.10
#: ... a solved tile contrast over ALBEDO_OVERSHOOT x its target with the albedo at its faint bound is thinned (the
#: optical depth x the target / the reached contrast, at most ALBEDO_THIN_STEPS times): the drawn target is kept.
ALBEDO_OVERSHOOT = 1.05
ALBEDO_THIN_STEPS = 2
#: ... and soot shadows itself: at an albedo this low the light is scattered once, so a point inside the plume is lit
#: only by what reaches it through the smoke around it.  Per pixel, the in-scattered light of soot is
#: :func:`soot_inscatter` of its optical depth (tau = -ln(1 - alpha)) -- the plane-parallel single-scatter layer lit
#: by isotropic light on both faces, seen face-on: 1 for a thin veil, 0.48 at alpha 0.5, 0.25 at 0.86, -> 0.153
#: (= (1 - ln 2) / 2) for an opaque core.  Dense soot is darker than its thin edges; mist (albedo ~1) re-scatters
#: the light into its interior and keeps its whiteness (no such factor).  Off: measured on seeds 4248 / 4249 with
#: the close-range drift (n 200 each) it left G1 dE as it was (0.213 / 0.217 against 0.214 / 0.206 without) and
#: moved dL (0.201 / 0.234 against 0.170 / 0.187) and the plume area away from real; the albedo range alone keeps
#: soot darker than the ambient grey.
SOOT_SELF_SHADOW = False
#: F1 placement rules, checked on every rendered plume (frame px):
#: * the vehicle's body is the box above its bottom BODY_LINE (bumper, wheels,
#:   ground level): at most BODY_MAX_SHARE of the dense plume on the source's
#:   body, OTHER_BODY_MAX_SHARE on any other detection's;
#: * a low exhaust never rises above the roof (box top minus ROOF_MARGIN x
#:   its height);
#: * extent of the dense plume: width <= PLUME_MAX_EXTENT[0] x the box width,
#:   height <= [1] (low exhaust) / [2] (stack) x the box height (real: width /
#:   box p95 2.6, height / box p90 1.9);
#: * people: at most PEOPLE_MAX_SHARE of any person box under the faint plume
#:   (alpha >= the ignore cutoff); the box is padded by PERSON_PAD x its size
#:   and reaches PERSON_BELOW x its height below the feet (a rider's
#:   bicycle / motorbike, the ground at a pedestrian's feet: by eye, smoke
#:   there reads as smoke over the person);
#: * frame edge: at most FRAME_EDGE_MAX_SHARE of the dense plume in the
#:   frame's bottom, left or right FRAME_EDGE_BAND (a plume that runs off an
#:   edge leaves only a strip along it);
#: * rise / reach (non-stack): the dense plume stays below the top
#:   PLUME_RISE_TOP of the source's height (by eye: ground-level exhaust that
#:   climbs to the roof reads as a smoke column or a fire) and ends at most
#:   PLUME_BELOW_MAX x its height below its bottom (towards the camera: over
#:   the foreground and the camera's own vehicle).
#: * on-board video: at most EGO_MAX_SHARE of the faint plume below the
#:   group's ego line (camera's own hood, dashboard, handlebars).
BODY_LINE = 0.22
BODY_MAX_SHARE = 0.03
#: Round 4g P3h (ruling 22, close range): a rear (``r``) or rear three-quarter (by-eye ``qL`` / ``qR``) source's
#: plume may overlap the vehicle's lower body up to BODY_LINE_NEAR of the box height from its bottom -- the smoke
#: lies between the camera and the car.  Side views (``sL`` / ``sR``) and probe-decided views keep BODY_LINE.
#: Round 4g P3i (ruling 29): 0.25 -> 0.60 -- the real close-range plume tops sit 0.40 of the box height down
#: (box share 15-45%, item-weighted top_rel p50); the smoke veils the body (Beer-Lambert), its texture shows through.
BODY_LINE_NEAR = 0.60
NEAR_BODY_VIEW_LABELS = ("r", "qL", "qR")
OTHER_BODY_MAX_SHARE = 0.02
#: Round 4d (D2): any other detection -- its whole box and OTHER_BELOW x its height under it -- holds at
#: most OTHER_BODY_MAX_SHARE of the dense plume and the dense plume covers at most OTHER_BOX_MAX_COVER of
#: that area (round 4c checked only the body above the bottom BODY_LINE: plumes ran under neighbours).
OTHER_BELOW = 0.10
OTHER_BOX_MAX_COVER = 0.02
STACK_BODY_TOP = 0.15
ROOF_MARGIN = 0.05
PLUME_MAX_EXTENT = (2.8, 2.2, 3.0)
#: Round 4g P3e (cal782 c_286: a trail's faint tip reaching a scooter rider): 0.03 / 0.10 -> 0.01 / 0.25 --
#: a faint wing touching a padded rider box stayed under 3% of it.
PEOPLE_MAX_SHARE = 0.01
PERSON_PAD = 0.25
PERSON_BELOW = 0.25
FRAME_EDGE_BAND = 0.06
#: Round 4g (G5): 0.40 -> 0.20 (r4f look: plumes running off the frame's side read as sheets cut by the edge).
FRAME_EDGE_MAX_SHARE = 0.20
#: Round 4g (G5, "sprawling sheets"): a plume from a rear view ("r") stays near its vehicle across the road:
#: at most REAR_SIDE_MAX_SHARE of the dense plume beyond REAR_SIDE_REACH x the box width from either side
#: (real width / box p75 2.0, p90 2.3 -- from a tailpipe near one side a plume drifting outward reaches about a
#: box width past it; at 0.8 the rule took a third of the geometry draws on seed 778).
REAR_SIDE_REACH = 1.2
REAR_SIDE_MAX_SHARE = 0.10
#: Round 4g P3e (ruling 9: G1 width_over_box KS 0.32 at 4.3.0).  The deficit sat in the distant vehicles (box
#: under 1% of the frame: real width / box median 2.33, 18% of the real weight; ours 1.21, 9%) and in the upper
#: tail at every share (real p90 2.07 at shares over 14%, ours 1.35).  The plume's room now follows the box
#: share: knots ``(box share, side reach, horizontal extent, vertical extent, rise top, below max)`` -- in place
#: of REAR_SIDE_REACH, PLUME_MAX_EXTENT[0] / [1], PLUME_RISE_TOP and PLUME_BELOW_MAX -- log-linear in the share,
#: flat outside.  The vertical band had confined every plume to 0.4-1.6 box heights from the box top, where
#: real distant plumes run from 0.36 (p25 0.08) to 2.08 (p90 3.0; item-weighted, boxes under 1% of the frame):
#: a plume of a few box areas could only fit as a flat ribbon, and the large ones were all rejected (emitted
#: dense-area target median 0.6 box areas against the drawn 3.0).  Close range keeps the round-4g band (G5:
#: columns, trails towards the camera); the side reach goes 1.2 -> 2.4 there (real width / box p90 2.07).
#: Round 4g P3g (generator 4.3.2): the rise top 0.30 / 0.40 -> 0.25 from 2% of the frame up.  The line held the
#: dense plume to the lower 60% of a close vehicle, where the real frame-scale label tops sit higher (box share >=
#: 15%: top_rel p25 / p50 / p75 -0.11 / 0.40 / 0.57, item-weighted) -- with the label's top below the dense one,
#: the line at 0.40 truncated the real spread at its median.  The 4.3.1 ribbon read as a column at the roof; the
#: cone rises at its far end, beside the box (the body rule).
#: Round 4g P3i (generator 4.4.0): the rise top 0.25 -> 0.10 from 2% of the frame up.  A sim plume rises beside the
#: body (the body rule keeps it off the body above BODY_LINE / BODY_LINE_NEAR); at 0.25 the line bound a third of the
#: close-range fits and held the real top_rel p25 (-0.11) out of reach (seed 4246: top_rel p50 0.66, real 0.40).
PLUME_SPREAD_BY_BOX_SHARE = ((0.005, 2.6, 4.0, 3.0, 0.10, 2.0), (0.02, 2.4, 3.6, 2.4, 0.10, 1.0),
                             (0.15, 2.4, 3.4, 2.2, 0.10, 0.60), (0.45, 2.4, 3.4, 2.2, 0.10, 0.60))
PLUME_RISE_TOP = 0.25
PLUME_BELOW_MAX = 0.60
EGO_MAX_SHARE = 0.01
#: Round 4g P3e (cal782 c_048 / c_061: the label touching the camera car's hood edge): the faint plume keeps
#: EGO_CLEARANCE x the frame's height above the ego line (or the hood guard, ONBOARD_HOOD_BAND), and a c_ver
#: tile reaches at most EGO_CROP_SLACK of its height past that line (it was only held to its centre: a 6x tile
#: of a plume ending at the line showed the hood's edge across its bottom).
EGO_CLEARANCE = 0.03
EGO_CROP_SLACK = 0.05
#: W2 (round 4c): the plume stays over the road / ground near its source
#: (:func:`ground_mask`): at most GROUND_OFF_MAX of the dense plume outside the
#: ground mask and the source's own box.  The mask is computed on a
#: GROUND_GRID-px grid.  Round 4d (D2): the round-4c mask (seeded beside the
#: vehicle, loose tolerances, vegetation allowed when the seed was green) spread
#: over walls, verges, hillsides and hazy sky on most frames.  Now it is the
#: road the source stands on: seeded by the band GROUND_SEED (box-relative x
#: range, y range) right under its rear, a pixel is ground-like when its a* / b*
#: lie within GROUND_TOL[0] robust spreads of the seed's and its L* within
#: GROUND_TOL[1] (floors GROUND_FLOOR: chroma, L*, texture cap), its fine texture
#: is at most GROUND_HF x the seed's p75, it is never vegetation (chroma >=
#: VEGETATION[0] at a hue of VEGETATION[1]-[2] degrees: green to yellow-green)
#: and it lies below GROUND_TOP x the box height from its top; the mask is the
#: ground-like region connected to the seed.  A seed that is itself vegetation or
#: too small leaves no ground (no plume).
GROUND_OFF_MAX = 0.15
GROUND_GRID = 160
GROUND_SEED = ((0.05, 0.95), (0.96, 1.15))
#: Round 4d (D3): a box on the frame's bottom edge seeds from the road beside its bottom instead: rows from
#: GROUND_BESIDE[0] x its height down, GROUND_BESIDE[1] x its width out on each side.
GROUND_BESIDE = (0.85, 0.5)
GROUND_TOL = (3.0, 3.0)
GROUND_FLOOR = (2.0, 7.0, 1.0)
GROUND_HF = 2.0
GROUND_TOP = 0.55
VEGETATION = (5.0, 95.0, 200.0)
#: Round 4c: "L" / "R" sources (rear three-quarter or side views, the rear at
#: the box's left / right end): the plume starts under the rear end
#: (REAR_END_ZONE: u in [lo, hi] of the width from that end, v from the
#: bottom), trails away behind the vehicle -- never back across it -- and keeps
#: at most REAR_END_INSIDE_MAX of its dense matte inside the box.
REAR_END_ZONE = (0.02, 0.22, 0.10)
REAR_END_INSIDE_MAX = 0.20
#: Road dust (F5): width and height of the cloud (x the box's), centre height
#: (fraction of the box height from its top: at and below the wheels).
DUST_WIDTH = (0.8, 1.6)
DUST_HEIGHT = (0.10, 0.25)
DUST_LEVEL = (1.0, 1.10)
#: F3: a positive tile with FLAT_INTERIOR_SHARE or more smoke must show
#: structure: std of L* >= FLAT_MIN_L_STD and of its 2-12 px band-pass >=
#: FLAT_MIN_MID (real interior DB-Net regions, 20 crops wholly inside dense
#: plumes: p10 5.84 / 0.46, p25 11.2 / 0.57; by eye, composite tiles under
#: ~8 / 0.5 read as flat grey).  Flat tiles stay common among negatives.
FLAT_INTERIOR_SHARE = 0.25
FLAT_MIN_L_STD = 8.0
FLAT_MIN_MID = 0.50
#: Round 4g (ruling 2: no argmax): a positive is the FIRST of up to POSITIVE_ATTEMPTS candidates (the scene is
#: kept; each a fresh vehicle draw, plume geometry, one strength draw and one crop) that passes the structural
#: rules and the acceptance rule (:class:`VisibilityRule`).  Candidates are never scored against each other.
POSITIVE_ATTEMPTS = 36
#: Negative attempts per sample (the scene is kept); the last one always returns a tile.
MAX_ATTEMPTS = 12
#: Retired in round 4g (the in-scene candidates are POSITIVE_ATTEMPTS); kept for old callers.
RESCUE_ATTEMPTS = 24
#: Then (``fallback``) single candidates on fresh scenes from a reserve stream of the same (epoch, index) ...
RESERVE_DRAWS = 64
#: Round 4f: the first this many reserve draws keep the scene's crop geometry (mode, upscale, aspect); the rest
#: keep its mode only -- at a 9-12x upscale almost no plume is visibly smoke (R1), and those positives fell
#: through to the anchor (non-gate seed 4242: 15 of 120 positives one repeated tile).
RESERVE_KEEP_DRAWS = 24
#: ... what they keep of it.  Round 4g P3e (ruling 9): the box-share target and its bin too -- the reserve
#: (57-62% of the positives at 4.3.0) drew a fresh box share, and the distant sources, which fail the plume
#: rules most, were traded for close ones: boxes under 1% of the frame were 9% of the emitted positives
#: against 19% of the slots' draws and of the real plumes (non-gate seed 4242).
RESERVE_KEEP_KEYS = ("mode", "upscale", "aspect", "box_share_target", "bin")
#: Round 4g P3h (ruling 21): the later reserve draws (from RESERVE_KEEP_DRAWS) keep these -- the box share and its
#: bin as well as the mode (4.3.2: the mode only).  The render's frame cap sends the slots of its busiest frames,
#: most of them close-range, back through the reserve; with a fresh box share their re-renders drifted to the
#: distant cells (non-gate seed 4242: box_over_frame p50 0.19 against the real 0.26).  Under r4g-6 (non-gate seed
#: 4243, n 200): box KS 0.276 with 19 slots skipped, against 0.331 / 11 with the mode only.
RESERVE_LATE_KEEP_KEYS = ("mode", "box_share_target", "bin")
#: ... and the last draws (from RESERVE_FREE_DRAWS) keep the mode only and drop the ground preference
#: (TILE_GROUND_LIMIT): a last resort, so a slot is skipped only when no scene holds a plume at all.  With the box
#: share and the ground floor kept to the end, 18% of the slots were skipped (non-gate seeds 4242-4244, n 300 each:
#: 230 of 1293), most of them dark ones -- the emitted light share rose to 0.32 against the drawn 0.23.
RESERVE_FREE_DRAWS = 48
#: ... and last the generator's anchor positive: the first strict draw of a fixed stream that succeeds
#: (searched once per generator, deterministic).  A drawn positive is therefore always emitted as a
#: visible positive; only a cache that yields no positive in ANCHOR_SEARCH draws raises (a broken cache).
ANCHOR_SEARCH = 2000
#: Round 4g P3e (ruling 11, label by rule).  A candidate that passes the structural rules and the loose floor
#: (:data:`LOOSE_RULE`) is a *structural pass*; the acceptance rule then only decides its label:
#: ``rule_accept`` -- the visible core 255 (:func:`core_label`); ``ignore_fallback`` -- the whole smoke
#: footprint IGNORE and the clean context 0 (:func:`ignore_label`): the network is never taught "smoke" on
#: smoke the rule cannot certify, nor "background" on composited smoke.
#:
#: * At a crop upscale of U_IGNORE and above there is no candidate search: the first structural pass is kept
#:   (cal782: graders read 54-79% of composite smoke at 6-12x as featureless blur, and no rule over the tile's
#:   smoke measures certified those tiles).
#: * Below it the first candidate the rule accepts is kept (random order, at most POSITIVE_ATTEMPTS, as
#:   before); when none is accepted the slot's FIRST structural pass is emitted with the ignore label instead
#:   of falling through to the reserve.  The reserve is used only when no candidate of the slot is a
#:   structural pass; its draws search the same way while they keep the slot's geometry
#:   (:data:`RESERVE_KEEP_DRAWS`), then take their first structural pass (a search past it would trade the
#:   drawn zoom for an easier one).
#:
#: The upscale and scene mix is then the structural passes' (matched to real), whatever the rule accepts.
#: Round 4g P3m (ruling 58): the acceptance rule is retired -- no search: a slot's first structural pass is its
#: positive (the reserve only when none is), labelled by its label variant (:func:`variant_label`, LABEL_VARIANT);
#: at U_IGNORE and above its whole footprint is IGNORE in both variants (ruling 11 kept).  Round 4g P3n (ruling 67):
#: in S only -- R labels its core 255 at every upscale.
U_IGNORE = 6.0
_RESERVE_STREAM, _ANCHOR_STREAM = 0x5E5E, 0xA4C0
#: Retired in round 4g (one placement per candidate).
PLACE_TRIES = 4
#: Structural re-draws of a candidate's plume geometry (origin, element, size, drift: plume off the ground, on a
#: body, oversized, too thin) before the candidate is given up.  These rules never look at visibility.
#: Round 4g P3j (ruling 35): 12 -> 8.  Of the candidates on seed 4248 whose geometry passed, 85% passed by the 8th
#: draw; the rest of the 12 went mostly to candidates that never pass (654 of 1,422 used all 12: 72% of the
#: placement calls).  At 8 the placement calls per accepted positive fall by about 12%.
GEOMETRY_TRIES = 8
#: R2 (round 4f, G9): the placement rules are first checked on a low-resolution render (the source box
#: LOWRES_BOX_PX px on its short side, the element from a copy of at most LOWRES_ELEMENT_PX px); only
#: placements passing there are rendered at full size (most placements failed these rules at full cost).
LOWRES_BOX_PX = 32
LOWRES_ELEMENT_PX = 192

# --- colour and polarity (C4) ----------------------------------------------------- #
#: Share of plumes drawn darker than their surroundings (real, item-weighted: 77%
#: measured darker; some drawn-dark plumes cannot reach their contrast and measure brighter):
#: the C4 target the background-dependent draw below lands near (on this generator's backgrounds).
DARKER_SHARE = 0.82
#: Round 4c (C4: the tint is chosen relative to the local background luminance): probability a plume
#: is darker than its surroundings, by the mean L* of the ring around it (in the camera's colours;
#: knots ``(L*, p_dark)``, linear between them, flat outside).  Real masks, item-weighted: below L* 32
#: four in five are brighter, at 32-50 89-99% are darker, above 50 mixed (few items); the knots are
#: looser than that.  Dark smoke over dark ground cannot reach a real contrast at a real density (no
#: alpha gain): 80% of such plumes needed black smoke and still fell short.
DARK_SHARE_BY_RING_L = ((20.0, 0.60), (30.0, 0.72), (36.0, 0.95), (50.0, 0.95), (62.0, 0.78))
#: Round 4f (R1, C4): the light (brighter-than-ring) draw share is this factor of the knots' -- light plumes
#: fail the visible-core rule more often than dark ones under the camera's enhance (non-gate seed 4242: at
#: 0.4 the emitted brighter share was 0.05 against the real 0.23; at 1.3, with the close-range cells' frames, 0.39).
#: Clipped to a probability.  Round 4g (G5, "pasted blob": every r4e grader blob was a light plume; r4f emitted
#: 0.31 brighter, but under the argmax): 1.0 -- the knots as measured; at 0.6 the loose candidates emitted 0.13
#: brighter (non-gate seed 4242, n=200).  The light plumes' blob look is handled by LIGHT_ALPHA_P95_MAX.
LIGHT_DRAW_FACTOR = 1.0
#: Round 4g P3c (ruling 8): the polarity mix is the real one, drawn first.  A positive slot's smoke is light
#: (brighter than its ground) when its uniform polarity draw falls under TILE_LIGHT_SHARE[bin] of its tile's crop-upscale
#: bin (TILE_TARGET_EDGES), else dark; the draw is kept by every candidate of the slot and by its reserve draws, and
#: no candidate flips it -- so the emitted mix is the drawn one, whatever the grounds.  The shares are the real DB-Net
#: plume regions' (tile |dL*| sign; 56 regions with a ring, 19 items): 2/23, 3/14, 4/15 light below 1.5x / 1.5-3x /
#: 3-6x, 3/4 at 6-10x and no ring at 10x+ (all interior).  A logistic in log upscale (slope 1.23, item-bootstrap
#: 90% interval 0.13-2.47) rises to 0.47-0.65 past 6x on those 4 regions, which with this generator's upscale mix
#: (median ~3x, 15% exhaust-ROI tiles) would put the frame-level brighter share near 0.31 against G1's real 0.231: the
#: two high bins are held at 0.35 (a monotone trend; the 6-10x 90% binomial interval for 3/4 is 0.25-0.99).
TILE_LIGHT_SHARE = (0.09, 0.20, 0.27, 0.35, 0.35)
#: ... and its ground is a placement preference only (it never changes the polarity).  Real smoke shows against its
#: ground: light smoke over dark ground (>= 3x: rings of L* 15-31, p25-p75; the real masks: four in five brighter
#: below L* 32), dark smoke over bright ground (>= 3x: 44-63; at 32-50 89-99% of the real masks are darker).  Light
#: smoke is held translucent (LIGHT_ALPHA_P95_MAX) and dark smoke keeps an L* floor (DARK_SMOKE_L_FLOOR), so over
#: mid-grey ground either reaches its real relative target and still stays faint (phase 3b, tiles reaching cal779's
#: grader-OK median core dE p90: light over < 30 70-91%, dark over >= 54 59-75%, either over 38-54 17-54%).  The
#: preferred ground (:func:`ground_preferred`; the mean L* of the ring around the smoke's body in the tile): light
#: under TILE_GROUND_LIGHT_BELOW, dark at or over TILE_GROUND_DARK_ABOVE (each below / from TILE_TARGET_SLOT_MIN_UP),
#: loosened by TILE_GROUND_STEP (dark, light) L* per plume of the slot already re-placed for its ground ("tile_ground"; counted over
#: the plumes that reach the colour stage, so geometry re-draws do not spend it; the reserve draws count on): a scene
#: with no preferred ground still holds its smoke, on the nearest ground it has, when the solved tile contrast reaches
#: its target (TILE_REACH_MIN, the densify steps).  Phase 3c, non-gate seed 4242 (n 300 x 3 runs; median core dE p90
#: by ring L*): light < 20 / 20-25 / 25-30 / 34-45: 54-58 / 51 / 48-50 / 39-47 (cal779 light grader-OK: 51); dark at
#: >= 3x 34-44 / 44-54 / 54-60 / 60-70: 35 / 37 / 42 / 46 (cal779 dark grader-OK at >= 3x: 38), below 3x 34-44 /
#: 44-54: 33 / 36 (1.5-3x: 33).  A fixed preference for the first 8 ground checks of a slot skipped 108 of 355 slots;
#: for the first 8 candidates (most spent on geometry) left 135 of 300 tiles on other ground.  Per-polarity pre-screen
#: (cal779 grader-OK medians of the same polarity): light at >= 3x reached them only on ground under ~17 (light core N
#: p50 by ground < 15 / 15-20 / 20-25 / 25-30 / > 30: 16.6-18.0 / 14-15 / 12.7-14 / 12.8-13.9 / 9.6-10.4; reference
#: 14.9-15.2), dark at >= 3x only over ~56 (core dE p90 by ground < 44 / 44-52 / 52-56 / 56-60 / > 60: 32 / 34 / 35 /
#: 38.5 / 44; reference 38.3): hence the stricter bars from 3x and the slower light loosening (light 24 / step 4: core
#: N p50 13-14 at >= 3x).  A slower dark step (2) held the dark >= 3x tiles on brighter ground but skipped 45-59 slots
#: of 355 (26-40 at 4).
TILE_GROUND_LIGHT_BELOW = (18.0, 16.0)
TILE_GROUND_DARK_ABOVE = (44.0, 56.0)
TILE_GROUND_STEP = (3.0, 2.0)
#: Round 4g P3h (ruling 10 / 25 pre-screen: 4.3.2-4.3.3 dark tiles at 3-6x sat on rings of L* < 45 in 24 of 93,
#: at 1.5-3x under 35 in 10 of 68, |dE| 10-16 there; the real dark plumes at >= 3x: rings of 44-63, p25-p75): the
#: loosening stops at TILE_GROUND_LIMIT -- dark smoke never on a ring under its floor, light never over its
#: ceiling (the real light rings' p75, 31), each (below / from TILE_TARGET_SLOT_MIN_UP).
TILE_GROUND_LIMIT = ((35.0, 44.0), (31.0, 31.0))
#: A c_ver positive slot at a crop upscale >= TILE_TARGET_SLOT_MIN_UP draws its tile target once
#: (:func:`draw_tile_target`), so its candidates aim at the same quantile: at high zoom most rejects are the
#: tile contrast's (dense targets over dark ground), and with a fresh draw per candidate the emitted targets
#: came out low (6-10x dark: median |dL*| target 10.4 emitted vs 16 drawn).  Below, every candidate draws.
TILE_TARGET_SLOT_MIN_UP = 3.0
#: Round 4c (C4): a placement whose solved plume does not differ from its ring by at least this
#: much L* in its polarity's direction (dark: darker) is re-placed.  Such plumes -- drawn dark, black
#: smoke over a patch brighter than its ring -- measured brighter and near-zero contrast (19% of dark
#: plumes; G1 brighter share 0.34 against the real 0.23 +/- 0.10).
POLARITY_MIN_DL = 2.0
#: Contrast of the plume against the band around it, the way it is measured on
#: real masks (mean L* over the plume minus mean L* over a ring outside it, in
#: the camera's colours): |dL| quantile knots ``(probability, value)`` per
#: polarity, a little wider than the item-weighted real spread (darker: p10 3.9,
#: median 11.0, p90 22.6; brighter: p10 10.7, median 23.1, p90 32.8).  Round 4c: the knots sit
#: ~1-3 above the real spread -- at a real density (no alpha gain) the measured plume, its faint
#: fringe included, lands short of its target (black / white smoke at the high end).  Round 4e: the dark
#: knots' low and middle raised (x1.2-1.4, the top x1.1) -- the measured dark plumes of the r4e gate sample sat
#: well under the real darker spread (dL median -7.4 against -11.0; G1 dE KS 0.253 with the old knots, 0.16-0.19
#: with these on a non-gate tuning seed).
SMOKE_CONTRAST = {"dark": ((0.0, 3.5), (0.10, 6.5), (0.25, 11.0), (0.50, 15.5), (0.75, 21.0), (0.90, 27.5),
                           (1.0, 37.0)),
                  "light": ((0.0, 5.0), (0.10, 11.0), (0.25, 17.0), (0.50, 25.0), (0.75, 32.5), (0.90, 38.0),
                            (1.0, 46.0))}
#: Chroma of the plume against the same ring: b* offset ~ N(mean, sd) per
#: polarity, a* offset ~ N(mean, sd), both clipped to +/- SMOKE_CHROMA_CLIP
#: (real: b* offset median -2.9 darker / -0.2 brighter, a* offset within +/-2).
SMOKE_DB = {"dark": (-2.8, 3.5), "light": (0.0, 5.5)}
SMOKE_DA = (0.2, 1.4)
SMOKE_CHROMA_CLIP = 12.0
#: The smoke colour itself stays near-neutral (a*, b* ranges): over a saturated
#: background the plume then dulls it, as real smoke does, instead of matching it.
SMOKE_TINT_LIMIT = ((-6.0, 6.0), (-18.0, 12.0))
#: Round 4g P3g (cal783 c_288 / c_299, "bluish tint": dark plumes on dark or night frames): where a dark plume's
#: ring is darker than DARK_TINT_RING_L (L*), the smoke's own b* is at least min(the ring's b*, 0) -
#: DARK_TINT_SLACK -- no bluer than its ground, or than neutral where the ground is warm.  The solver had pushed it
#: to the tint limit (b* -18 x the chroma scale) to reach the drawn b* offset (SMOKE_DB) over a ground it could
#: barely change, a blue cast over black asphalt.
#: Pre-check (4.3.2): over brighter ground too -- dark plumes at b* -7 over a sunlit road read as a blue / teal
#: liquid on it.  The floor now holds wherever the ring is darker than DARK_TINT_RING_L = 100, i.e. always.
DARK_TINT_RING_L = 100.0
DARK_TINT_SLACK = 3.0
#: No smoke pixel is ever fully opaque (F2: the background shows through all but
#: the densest core).
ALPHA_CAP = 0.95
#: Round 4e (E2, G5): a light (brighter-than-ground) plume's alpha p95 is held at or below this.  By eye
#: on the round-4d gate positives every "white pasted blob" (7 clear, 7 doubtful of 200) was a light plume
#: drawn at alpha p95 0.79-0.94: near-white smoke that hides the road reads as paint, not gas.  The cap
#: thins the optical depth (``alpha -> 1 - (1 - alpha) ** f``, i.e. ``k -> f k``), so the ground shows
#: through; the contrast target is kept (whiter smoke where it is reachable).  Real alpha p95: median 0.64.
#: Round 4g (G5): 0.60 -> 0.50 (the r4f blind look's light sheets over the road still hid it).
LIGHT_ALPHA_P95_MAX = 0.50
#: Round 4g P3 (G4: dark smoke read as "a shadow", "an object", "no smoke texture"): dark smoke is a veil
#: lit by in-scattered daylight -- its own L* is at least a fraction of its ring's, from DARK_SMOKE_L_FLOOR[1]
#: at the weakest contrast draw down to DARK_SMOKE_L_FLOOR[0] at the strongest.  Solved without a floor, 37 of
#: 38 dark plumes checked (non-gate seed 4242) came out pure black (the target out of reach at their density),
#: and black composited at alpha a *is* a multiplicative shadow ((1 - a) x the background: its normalised
#: texture kept) -- the very cue that tells a shadow from smoke (``synth_dataset.apply_cast_shadow``).
DARK_SMOKE_L_FLOOR = (0.15, 0.40)
#: Round 4g P3b (cal781 c_111, a navy-blue band): the smoke's own chroma is held near neutral where it is dark --
#: the SMOKE_TINT_LIMIT ranges scaled by ``clip(L* / SMOKE_CHROMA_L_REF, SMOKE_CHROMA_MIN_SCALE, 1)``.  Near-black
#: smoke is near-grey (soot absorbs every wavelength); without the scale the solver pushed dark plumes it could not
#: darken further (the L* floor) to b* -18 at L* 8, a saturated navy no exhaust has.
SMOKE_CHROMA_L_REF = 40.0
SMOKE_CHROMA_MIN_SCALE = 0.25
#: Round 4g P3e (cal782 c_014 / 017 / 094 / 191: near-white puffs tinted sky-blue or cream): the same holds
#: where the smoke is light -- the ranges also scaled by ``clip((100 - L*) / SMOKE_CHROMA_BRIGHT_REF, ...)``.
#: White smoke scatters every wavelength alike; without the scale the solver pushed near-white plumes it could
#: not brighten further to the tint limit (b* -18 at L* 84, b* +12 at L* 100), a saturated pastel.
SMOKE_CHROMA_BRIGHT_REF = 30.0
#: Shading the element keeps from its own matte colour (multiplicative, clipped).  Round 4g P3g: 0.8-1.2 ->
#: 0.7-1.35, the room the envelope's lit-from-above shading (ENVELOPE_LIT_AMP) needs.
SMOKE_SHADING = (0.7, 1.35)
SMOKE_KINDS = ("dark", "light")
#: Longest side (px) of the window the smoke colour is solved on.
COLOUR_PROXY = 64

# --- round 4g P3b: tile-scale smoke matched to real, per crop-upscale bin ------------------------------ #
#: The real DB-Net plume regions (p6diag ``regions.npz`` y == 1, the G1 reference; their enhanced region crops and
#: plume masks from ``real_region_tiles.npz`` / ``real_tiles.npz``, the mask registered into each region crop),
#: per crop-upscale bin: the visible smoke's relative contrast in the 256 px tile -- its |dL*| against a ring
#: around it (plume_stats on the tile) over the room the ring leaves in its direction (its L* when darker,
#: 100 - L* when brighter) -- and its share of the tile (G1's own measure: plume-in-region over the crop, the lower
#: bound its >50% share is counted on).  Real tile contrast rises with the zoom (|dL*| medians 13.7 / 14.7 / 24.9 /
#: 24.9) and its size with the ground: high-contrast dark smoke sits on bright ground (ring L* 50-80, |dL*| 24-42),
#: light smoke on dark ground (< 30); relative to the room the medians are 0.26 / 0.30 / 0.33 / 0.33.  The
#: generator used to draw the plume's contrast independently of the tile and put a faint haze into high-zoom tiles
#: (cal781 tile |dL*| medians 10.2 / 11.7 / 12.7 / 9.3 / 10.4, core shares 0.07-0.24); an absolute per-bin
#: target was out of reach over the darker composite grounds (dark smoke on a ring of L* 40: |dL*| 8 at alpha
#: 0.56, phase 3b probe).  Bins: upscale < TILE_TARGET_EDGES[0], ... >= TILE_TARGET_EDGES[-1].  Quantile knots
#: ``(probability, value)``, region-level (unweighted; 65 regions of 19 items, one failed registration left out);
#: bins with fewer than 5 regions with a measurable ring (6-10x: 4, 10x+: 0 -- their regions are all plume) take
#: the contrast of every region at >= 3x (19 regions, 10 items).
TILE_TARGET_EDGES = (1.5, 3.0, 6.0, 10.0)
TILE_CONTRAST_KNOTS = (
    ((0.0, 0.017), (0.10, 0.118), (0.25, 0.200), (0.50, 0.261), (0.75, 0.383), (0.90, 0.414), (1.0, 0.491)),
    ((0.0, 0.190), (0.10, 0.220), (0.25, 0.253), (0.50, 0.297), (0.75, 0.379), (0.90, 0.514), (1.0, 0.591)),
    ((0.0, 0.170), (0.10, 0.261), (0.25, 0.301), (0.50, 0.328), (0.75, 0.428), (0.90, 0.478), (1.0, 0.554)),
    ((0.0, 0.031), (0.10, 0.153), (0.25, 0.287), (0.50, 0.328), (0.75, 0.448), (0.90, 0.563), (1.0, 0.675)),
    ((0.0, 0.031), (0.10, 0.153), (0.25, 0.287), (0.50, 0.328), (0.75, 0.448), (0.90, 0.563), (1.0, 0.675)))
#: ... and the absolute |dL*| at the same quantile (real medians 13.7 / 14.7 / 24.9 / 24.9): the target is the larger
#: of the two (:func:`tile_target_dl`), so dark smoke over dark ground has to be dense and nearly black or is given
#: up -- real high-contrast dark smoke is over bright ground.  The real tiles are seen through the product's
#: enhance (CLAHE), the colour is solved before it: an enhanced sample's absolute target is divided by
#: ENHANCE_CONTRAST_GAIN, the enhance's median gain on the solved tile |dL*| (1.56; 1.01 without it: phase 3b,
#: non-gate seed 4242, 200 positives).
TILE_DL_KNOTS = (
    ((0.0, 1.0), (0.10, 7.5), (0.25, 9.2), (0.50, 13.7), (0.75, 19.6), (0.90, 23.4), (1.0, 28.6)),
    ((0.0, 6.8), (0.10, 10.3), (0.25, 11.2), (0.50, 14.7), (0.75, 21.5), (0.90, 36.9), (1.0, 38.2)),
    ((0.0, 7.6), (0.10, 9.8), (0.25, 11.6), (0.50, 24.9), (0.75, 28.5), (0.90, 32.0), (1.0, 41.7)),
    ((0.0, 1.9), (0.10, 7.7), (0.25, 11.0), (0.50, 24.9), (0.75, 29.2), (0.90, 36.9), (1.0, 45.2)),
    ((0.0, 1.9), (0.10, 7.7), (0.25, 11.0), (0.50, 24.9), (0.75, 29.2), (0.90, 36.9), (1.0, 45.2)))
ENHANCE_CONTRAST_GAIN = 1.56
TILE_SHARE_KNOTS = (
    ((0.0, 0.057), (0.10, 0.175), (0.25, 0.244), (0.50, 0.290), (0.75, 0.358), (0.90, 0.408), (1.0, 0.495)),
    ((0.0, 0.072), (0.10, 0.096), (0.25, 0.133), (0.50, 0.188), (0.75, 0.295), (0.90, 0.438), (1.0, 0.483)),
    ((0.0, 0.134), (0.10, 0.157), (0.25, 0.219), (0.50, 0.332), (0.75, 0.418), (0.90, 0.522), (1.0, 0.640)),
    ((0.0, 0.171), (0.10, 0.274), (0.25, 0.429), (0.50, 0.471), (0.75, 0.550), (0.90, 0.668), (1.0, 0.747)),
    ((0.0, 0.735), (0.10, 0.736), (0.25, 0.745), (0.50, 0.775), (0.75, 0.776), (0.90, 0.778), (1.0, 0.781)))
#: The contrast draw is the real distribution above TILE_VISIBLE_REL, and the solved |dL*| at least TILE_VISIBLE_DL
#: (8.0, the label code's visible-mean dE): real masks were drawn on whole frames, and some real regions hold smoke
#: no one could see in the tile (|dL*| 1-8, relative 0.02-0.19); a positive tile must show its smoke (G4).
TILE_VISIBLE_REL = 0.15
TILE_VISIBLE_DL = 8.0
#: Round 4g P3h (ruling 10 / 25 pre-screen: 4.3.2's dark tiles reached 0.79-0.89 of cal782's grader-OK dark medians
#: of the tile's core-vs-ring dE, by bin): a dark target's relative contrast is drawn above TILE_VISIBLE_REL_DARK
#: (0.34: the dark 0-1.5x / 1.5-3x core dE 0.81 / 0.91 -> 0.84-0.98 / 0.99-1.02 of it, non-gate seed 4243, n 200;
#: the rest of the gap is the ground, TILE_GROUND_LIMIT).
TILE_VISIBLE_REL_DARK = 0.34
#: Round 4g P3j (ruling 33): the 3h cap on a light target's relative contrast by its ring's L* (TILE_LIGHT_REL_MAX,
#: "light smoke over a dark ground stays grey") is gone -- it bound 52% of the 4.4.0 light targets (seeds 4242-4244,
#: at 0.70 of the drawn target) and held the whole-plume dE upper quarter out of reach.  A light plume's whiteness is
#: bounded by its light (the sky / sun x its albedo: :func:`albedo_bounds_l`), not by the ground.
#: Rank correlation of the contrast and share draws (Gaussian copula; real, pooled: Spearman 0.34) and of the
#: density with the contrast (thick smoke is the high-contrast smoke).
TILE_TARGET_RHO = 0.34
TILE_DENSITY_RHO = 0.5
#: A tile keeps clean context: the share target is held at or below TILE_SHARE_MAX (the real >= 10x regions are
#: all plume -- a whole-tile positive is never emitted, STRUCT_CTX_MIN) and the window at most 1 - TILE_CLEAN_MIN
#: under the plume's faint extent.  Round 4g P3c: 0.78 (was 0.62), the real 10x+ shares -- the window, not the
#: target, now keeps the clean context.
TILE_SHARE_MAX = 0.78
TILE_CLEAN_MIN = 0.20
#: The crop is placed where the plume's visible body -- alpha >= CORE_PROXY_REL x its 99th percentile (the label
#: core's own relative threshold, CORE_N_REL, on the alpha), at least LABEL_MIN_ALPHA -- covers the share target
#: within TILE_SHARE_TOL (relative; once more at twice the tolerance before the candidate is given up).
CORE_PROXY_REL = 0.25
#: Round 4g P3g: :func:`edge_ramp`'s body for an envelope plume -- alpha >= ENVELOPE_RAMP_REL x its 99th percentile.
#: At CORE_PROXY_REL the ramp cut much of a cone's translucent far part (its density (sigma0 / sigma) ** decay of
#: the source's) to an edge a few px past the dense near end; at 0 (all of alpha >= LABEL_MIN_ALPHA) the faint
#: far body diluted the label's contrast (G1 dE KS 0.28, non-gate seed 4242, n=200).
ENVELOPE_RAMP_REL = 0.20
#: ... ramped out over at least ENVELOPE_RAMP_SIGMA x the cone's mean sigma (px): at EDGE_RAMP_TILE_PX / upscale (a
#: few frame px) a large plume's outline was cut crisp (pre-check: white "sausages" with a drawn edge; with the tile
#: ramp on the dark plumes only, puddles, wedges and sausages with a drawn edge on the asphalt).  Open (G1): the
#: frame-scale edge is softer than the real one (edge_sigma_px p50 1.9-2.2 px against 1.1, KS 0.28-0.34 on non-gate
#: seeds 4242 / 4243; 0.25 with the tile ramp on dark plumes).  P3h: 0.2 (was 0.4) with the sharper shoulder
#: (PLUME_SHOULDER_CRISP): edge KS 0.11-0.18 (non-gate seed 4243, n 200).
ENVELOPE_RAMP_SIGMA = 0.2
TILE_SHARE_TOL = 0.25
#: The label core (the twins' visible change) comes out smaller than that alpha body: the body is placed to cover
#: the share target x TILE_SHARE_GAIN (at most 1 - TILE_CLEAN_MIN; median core / target 0.72 without it, phase 3b,
#: non-gate seed 4242, 164 c_ver positives; 1.35 lifted G1's >50% share to 0.125 but cut the 10x+ tiles' core
#: contrast below the pre-screen -- 1.2).  Round 4g P3c (G1 >50% share): per crop-upscale bin -- the core falls
#: further short of the body at high zoom (emitted >50% shares by bin at 1.2: 0 / 0 / 0.05 / 0.15 / 0.43; real, G1's
#: lower-bound measure: 0 / 0 / 2 of 16 / 2 of 5 / 7 of 7), and with the share cap at TILE_SHARE_MAX the 6x+ windows
#: reach the clean-context ceiling (1 - TILE_CLEAN_MIN), which is then what holds the share (non-gate seeds 4242 /
#: 4243: 0.075-0.11 from 1.2 x 5 to these).
TILE_SHARE_GAIN = (1.2, 1.3, 2.0, 2.2, 2.4)
#: The colour is solved for the drawn contrast between that body and the ring around it inside the tile (the real
#: measurement: plume_stats on the tile, the ring a quarter of sqrt(core area) wide, 4-40 tile px).  When the smoke
#: colour cannot reach it (black / white, the dark L* floor), the plume is made denser -- the optical depth x
#: STRENGTH_DEPTH_STEP, at most STRENGTH_STEPS times, its alpha p95 at most STRENGTH_P95_MAX (the top of
#: ALPHA_P95_QUANTILES: dark smoke over mid-grey ground needs alpha ~0.8 in the tile's body for the real relative
#: contrast) -- and solved again; a candidate still under TILE_REACH_MIN of its target is given up ("tile_contrast";
#: round 4g P3c: the drawn polarity is kept -- the light -> dark flip of phase 3b is gone, see TILE_LIGHT_SHARE).
STRENGTH_DEPTH_STEP = 2.0
STRENGTH_STEPS = 3
#: P3h (cal784 "featureless dark blobs ... vehicle underside"): the densify steps stop at an alpha p95 of 0.86
#: (was 0.94) -- the crop's structure (CROP_WISP_DEPTH_MAX) shows through a body that is not opaque.
STRENGTH_P95_MAX = 0.86
TILE_REACH_MIN = 0.75
#: The plume's edge (every positive): outside its body -- alpha >= CORE_PROXY_REL x its 99th percentile, holes up
#: to twice the ramp closed -- the alpha is ramped to zero (smoothstep) over EDGE_RAMP_TILE_PX tile px at the
#: crop's upscale (at least EDGE_RAMP_MIN_PX frame px).  The softened, depth-mapped matte used to fall off over
#: tens of tile px at high zoom: the ring around the visible body in the tile sat under faint smoke (alpha body /
#: ring 0.57 / 0.19, phase 3b probe), so no smoke colour reached the real contrast and the tile read as a haze
#: field.  Real plumes end at a visible edge (G1 frame edge sigma: real p50 1.1 px, the old matte 1.8).
EDGE_RAMP_TILE_PX = 10.0
EDGE_RAMP_MIN_PX = 3.0
#: Round 4g P3h (ruling 20): where the envelope's outline is crisp (PLUME_SHOULDER_CRISP) the ramp is
#: EDGE_RAMP_CRISP_PX[1] tile px at the crop's upscale, at least EDGE_RAMP_CRISP_PX[0] frame px (cal782's grader-OK
#: tiles: edge sigma p50 3.1 tile px at 1.5-3x, 5.9 at 6-10x -- under one frame px).
EDGE_RAMP_CRISP_PX = (1.5, 4.0)
#: Boundary (structural, every c_ver positive): the label core meets clean background inside the tile -- of the
#: band BOUNDARY_RING_PX (tile px at 256) outside the core, inside the tile, at least BOUNDARY_CLEAN_MIN shows no
#: smoke (alpha < IGNORE_MIN_ALPHA, or the twins' raw dE under BOUNDARY_CLEAN_REL x the core's median dE), and the
#: core's edge inside the tile is at least BOUNDARY_LEN_MIN tile sides long.  A core inside a uniform veil, with
#: no edge against clean ground, is never a positive.
BOUNDARY_RING_PX = (4, 16)
BOUNDARY_CLEAN_MIN = 0.25
BOUNDARY_CLEAN_REL = 0.25
BOUNDARY_LEN_MIN = 0.5

# --- labels (C3) ------------------------------------------------------------------ #
#: Smoke (label 1): compositing alpha >= LABEL_MIN_ALPHA and CIE76 dE >= LABEL_DELTA_E
#: between the tile and its smoke-free twin (identical camera stage, so the
#: noise cancels; before the product's enhance, the domain real masks are drawn
#: in), after closing and hole filling.  Round 3
#: asked for dE >= 12 and left 30% of the alpha >= 0.10 pixels -- the visible
#: fringe, median dE 6.3 -- labelled background.
LABEL_DELTA_E = 5.0
LABEL_MIN_ALPHA = 0.10
#: Ignore band (no loss, no metric): every other pixel the smoke touched.
IGNORE_MIN_ALPHA = 0.02
MASK_SMOKE = 255
MASK_IGNORE = TRAIN_MASK_IGNORE
#: Round-3 names kept for the label helpers.
VISIBLE_DELTA_E = LABEL_DELTA_E
VISIBLE_MIN_ALPHA = LABEL_MIN_ALPHA
#: A positive is emitted only if its smoke label is a recognisable plume:
#: >= 4% of the tile, mean dE over it >= 8 (round 3: 12, on enhanced tiles;
#: real plumes are as faint as dE 5.5 against their ring at p10), >= 3% of the tile thick, one main
#: component (>= 60% of it), standing out from the fine texture (mean dE >= 2.5
#: x the RMS of L* minus its 3 px blur), not a tall strip (h/w <= 4), and in an
#: exhaust-ROI tile below 45% of the tile height.  Otherwise the placement is
#: re-drawn (the sample's scene draws -- box share, crop upscale, camera -- are
#: kept, so re-drawing cannot skew them).
VISIBLE_MIN_AREA = 0.04
VISIBLE_MEAN_DELTA_E = 8.0
VISIBLE_MIN_THICKNESS = 0.03
VISIBLE_MIN_MAIN_COMPONENT = 0.60
VISIBLE_MIN_SALIENCE = 2.5
VISIBLE_MAX_ASPECT = 4.0
VISIBLE_ROI_MIN_CENTROID_Y = 0.45
#: Round 4d (D1): tile-scale visibility -- would a viewer see smoke inside the label in the tile
#: shown?  Measured on the camera-domain tiles with and without the smoke (C3's twins) and the label:
#: ``struct`` the band-pass (DoG 1.5 / 6 px) RMS of the smoke's L* change in the label's core, ``sharp``
#: the mean L* gradient (sigma 1.5 px) of the tile with smoke inside the label, ``band`` the share of
#: the tile on the label's boundary band (7 px, off the tile border: a label without an edge in the
#: tile has none).  Logistic score, fit to 150 by-eye verdicts on candidate positives (graded with
#: the measure hidden; 5-fold CV AUC 0.87): ``1 / (1 + exp(-(b0 + b1 ln struct + b2 ln sharp + b3 ln
#: band)))``.  A non-interior placement scoring under VISIBILITY_MIN_P is re-drawn (CV: keeps 79% of the
#: visible, drops 64% of the invisible); interior crops keep the F3 flatness rule (C2's interior share).
VISIBILITY_COEF = (3.0166, 1.2457, 0.5727, 0.9939)
VISIBILITY_MIN_P = 0.30
#: Round 4e (C3b, G4): a candidate split of the C3 smoke set at tile scale (after the crop and the upscale:
#: what the network sees) into the smoke a viewer sees in the tile alone -- a perceptible boundary or
#: internal structure (:func:`seen_ratio`, :func:`seen_smoke`), labelled smoke -- and the rest, a uniform
#: tint with no visible edge or structure, for the ignore band (:func:`label_tile_seen`).  Scales (tile px
#: at 256) and their weights, the contrast floor (L*a*b* units) and the background-masking factor of the
#: ratio, the evidence ratio (C3B_TAU), the smallest evidence patch (tile share), how closely the label hugs
#: the evidence and how far it grows into the body inside it (px at 256).  Past that, the dense side of a
#: substantial visible edge (an evidence patch of at least C3B_SEED_MIN of the tile) is seen as far as it
#: stays dense -- the C3 pixels connected to the edge with Delta E >= C3B_CORE_DE.  A positive would keep at
#: least C3B_MIN_AREA of the tile seen, C3B_MIN_DEPTH x the tile thick.
#:
#: NOT WIRED INTO THE GENERATOR.  Calibrated blind by eye on 150 candidate positives of this generator (the
#: outline drawn, the measure hidden): at tau 1.0, 56 of 150 tiles show visible smoke under the label (85
#: label smoke no viewer sees, 9 borderline); raising tau never gets the kept tiles to 97% clean (tau 2.0:
#: 61% of 69 kept, 5.0: 80% of 15), nor does a logistic score on tau, crop upscale and boundary contrast
#: (cross-validated: 97% only for its top 10 of 150).  Clean tiles by crop upscale: < 1.5 24/35, 1.5-2.5
#: 13/23, 2.5-3.5 10/29, 3.5-5 8/24, >= 5 1/39 -- past ~3 the smoke is a blur at tile scale.  Round 4d's
#: D1 filter (VISIBILITY_MIN_P) stays.
C3B_SCALES = (1.5, 3.0, 6.0)
C3B_WEIGHTS = (1.0, 1.0, 0.8)
C3B_FLOOR = 2.5
C3B_MASKING = 0.5
C3B_TAU = 1.5
C3B_EVIDENCE_MIN = 0.002
C3B_HUG = 5
C3B_GROW = 16
C3B_SEED_MIN = 0.005
C3B_CORE_DE = 8.0
C3B_MIN_AREA = 0.03
C3B_MIN_DEPTH = 0.04
#: Components smaller than this share of the tile are dropped (after a closing
#: and hole filling: the label outlines a plume, not scattered fragments).
VISIBLE_SPECK = 0.005
#: Round 4f (R1, G4): positives are visible by construction (:func:`visible_core`).  The label is the
#: visible plume body only -- the change between the shown twins (after the crop, the upscale and the
#: product's enhance) at least VCORE_T_ABS and VCORE_REL of its peak, alpha >= VCORE_MIN_ALPHA, closed /
#: opened (px at 256), parts under VCORE_COMPONENT_MIN of the tile dropped; the rest of the footprint
#: and a VCORE_IGNORE_BAND px band around the core are IGNORE.  Clean context: Delta E < VCORE_CLEAN_DE.
VCORE_SIGMA = 2.0
VCORE_T_ABS = 6.0
VCORE_REL = 0.5
VCORE_MIN_ALPHA = 0.05
VCORE_CLOSE, VCORE_OPEN = 7, 5
VCORE_COMPONENT_MIN = 0.01
VCORE_CLEAN_DE = 2.5
VCORE_NEAR_PX, VCORE_NEAR_MIN_PX = 40, 50
VCORE_IGNORE_BAND = 4
#: A positive is emitted only when its core passes all of these (:func:`visible_core`): clean context
#: over ``ctx`` of the tile (no whole-tile blur), a core of ``core`` of the tile, a core-vs-context Lab
#: contrast, internal structure, a boundary gradient and a density structure.  Calibrated on the
#: independent grader's verdicts on the 200 r4e G4 tiles (re-rendered; features measured with the
#: verdicts hidden in the fit's grid only): kept 31 of 200, 1 graded NONE ("unsure"), 91 of the 92 NONE
#: tiles rejected.  Dark smoke reads at a lower contrast (``contrast_dark``: 2 more dark tiles kept, no error).
ACCEPT_MIN = {"ctx": 0.20, "core": 0.02, "contrast": 20.0, "contrast_dark": 17.0, "struct": 3.5, "edge": 2.0,
              "alpha_struct": 0.06}
#: R2 (round 4f): CROP_CANDIDATES crops per rendered plume are pre-checked on their raw tiles (before the
#: camera stage, PRECHECK_TILE px) with the floors x ACCEPT_PRECHECK_RELAX; the clearest goes on.
CROP_CANDIDATES = 6
PRECHECK_TILE = 128
ACCEPT_PRECHECK_RELAX = 0.8
#: Wisps / strands, measured on the dense matte (alpha > 0.25 x its peak) at the
#: element's stored resolution: thickness = 2 x max distance transform over the
#: matte's minor axis (4 sigma of its second moments) -- a filled ellipse or a
#: band of any length scores ~0.9-1.0, several thin strands spread over an area
#: score low; elongation = major / minor axis catches the single thin line.
MIN_THICKNESS_RATIO = 0.40
MAX_ELONGATION = 12.0
#: Round 3's body-overlap measure (share of alpha inside the box above its
#: bottom 20%), kept in the sample metadata.
MAX_BODY_OVERLAP = 0.15

# --- vehicle eligibility ------------------------------------------------------ #
#: Box floor (40x30 px): distant trucks with stack plumes sit at ~0.5% of a frame.
MIN_BOX_AREA = 40 * 30
#: Close-range vehicles up to the whole frame are used (C1).
MAX_BOX_FRAME_SHARE = 1.0
#: A box reaching this close to the frame's bottom edge (fraction of the frame
#: height, at least 2 px) is never used (F1): the camera's own vehicle
#: (handlebars, hood, dashboard), or a vehicle whose exhaust is off-frame.
BOTTOM_CUT_FRAC = 0.005
#: A box reaching the frame's top edge (fraction of the frame height) is never
#: a plume source (F1, :func:`source_view`): by eye these are the camera's own
#: vehicle seen from inside (rickshaw / bus frames), storefronts or tents read
#: as vehicles, or vehicles too close to show where their exhaust is.  Few
#: vehicles (2% of sources) but drawn often: they fill the large box-share bins.
TOP_CUT_FRAC = 0.02
#: Round 4e (E2, G5): a source needs ground below it -- at least this many box heights of frame rows
#: under the box's bottom edge.  By eye on the round-4d gate positives the vehicles whose wheels sit on
#: the frame's bottom edge (or on the camera's own hood band) made 4 of 7 "plume far from its source / at
#: the frame bottom" failures and a vegetation one: the plume has no road to lie on and is drawn
#: sideways along the bottom edge, often over the camera's own car.  Both classes (C6: the pools).
SOURCE_ROOM_BELOW = 0.10
#: Datasets whose frames come from on-board videos, where the camera's own
#: vehicle (handlebars, dashboard, hood) is often detected.  Round 4g P3n: the
#: screened expansion frames (bgx: KartaView sequences captured from vehicles and
#: a forward dashcam) are on-board too.
ONBOARD_VIDEO_DATASETS = frozenset({"c1_pakistan", "c2_south_asia", "bgx"})
#: Round 4f (G5: 6 of 21 r4e failures were plumes over the camera car's hood / dashboard, in on-board
#: frames whose group had no ego line -- most groups have too few frames for :func:`static_stats`, and a
#: per-frame hood-line detector tried on 34 frames was unreliable).  On on-board frames without an ego line
#: the faint plume stays above a guard line: the frame's bottom ONBOARD_HOOD_BAND (background rows; the six
#: hoods' tops sat at 0.77-0.87 of the frame), or -- for a source standing in that band (the hood, if any,
#: is below the road it stands on) -- ONBOARD_BELOW_MAX of its height under its bottom.
ONBOARD_HOOD_BAND = 0.20
ONBOARD_BELOW_MAX = 0.06
#: Round 4f (G5: needle lines, road-stripe ribbons, detached fragments): the final dense matte (alpha >=
#: LABEL_MIN_ALPHA) is one body -- its largest part at least PLUME_MAIN_SHARE of it, within
#: PLUME_SOURCE_GAP source heights of the origin -- and not a ribbon (major / minor axis <= PLUME_MAX_ELONGATION,
#: minor axis >= PLUME_MIN_THICK source heights).
PLUME_MAIN_SHARE = 0.85
PLUME_SOURCE_GAP = 0.25
#: Round 4g P3 (G5 far_from_source, thin slivers at the frame's bottom): a c_ver tile is cut where the plume
#: is seen *attached to its source* -- the crop window holds visible plume (the crop placement's
#: ``occupied`` set) within PLUME_SOURCE_GAP source heights of the origin, at least TILE_ANCHOR_INNER of the
#: window's half-sides in from its border -- and its label core reaches within TILE_SOURCE_GAP source heights
#: of the origin (``core_src_dist_bh``: the same attachment gap the whole plume is held to, plus the
#: label's own 4 px ignore band at most).  A crop on a far tail of the plume read as a detached patch.
TILE_ANCHOR_INNER = 0.70
TILE_SOURCE_GAP = PLUME_SOURCE_GAP
PLUME_MAX_ELONGATION = 6.0
#: Round 4g P3e (cal782 c_233: a narrow stripe trail running down towards the camera): a dense matte whose long
#: axis lies more than PLUME_STEEP_DEG off the horizontal is held to PLUME_MAX_ELONGATION_STEEP.  A trail
#: towards the camera is seen end-on and foreshortened -- short and wide -- while a stretched element aimed
#: down the frame becomes a stripe.  Along the road (sideways) long trails stay (real width / box p90 2.3).
PLUME_STEEP_DEG = 25.0
PLUME_MAX_ELONGATION_STEEP = 3.5
PLUME_MIN_THICK = 0.08
#: Round 4f (G5 wrong end: trailers, rickshaw fronts): trucks and buses seen from the side or the rear
#: three-quarter are no source (their exhaust end cannot be told from the box).
SIDE_SOURCE_TYPES = frozenset({"car"})

# --- sampling weights --------------------------------------------------------- #
BACKGROUND_WEIGHTS = {"c1_pakistan": 0.40, "c2_south_asia": 0.22, "c4_generic": 0.20, "pk_plate_det": 0.08,
                      "c3_photos": 0.06, "plpcd": 0.04, "bgx": 0.15}
#: Round 4g P3n: ``bgx`` (:mod:`.composite_bgx`, screened expansion road frames: 78% Pakistan, 20% India, the rest
#: South Asia, all captured from vehicles).  Positives and negatives are drawn only from frames with a source
#: vehicle, and bgx has no by-eye view labels: the view probe (VIEW_MIN_P) passes 37 of its 1,803 argmax-rear
#: vehicles, 27 source frames in train against c1_pakistan's 156.  0.15 draws a bgx source frame as often as a
#: c1_pakistan one (expected share of a train render 8.7%, 0.32% per frame against c1's 0.33%; 0.35, the weight its
#: region mix would give, drew each 1.8x as often: 15.5% of the tiles on 27 frames).
#: Within a dataset, a frame at least this tall is drawn this many times as
#: often (C5: prefer 854x480-class sources where a dataset has them).
HIGH_RES_MIN_H, HIGH_RES_WEIGHT = 480, 2.0
#: s1 (difference-matted on plain backdrops) gives the cleanest mattes.  The
#: masked sources (IJmond industrial, SMOKE5K wildfire) are distant smoke
#: matted against an inpainted background, blobbier and more prone to leaked
#: structure, so they get small shares.  PoVSSeg (independent benchmark) and
#: roboflow_smoke (contains augmented evaluation frames) are never sources.
#: Pass ``element_weights`` to change the mix.
ELEMENT_WEIGHTS = {"s1_alpha_ready": 0.80, "IJmond": 0.12, "SMOKE5K": 0.08}
#: A dataset with fewer items than this gets its weight scaled by n / ref, so
#: three usable plate close-ups cannot claim a fixed share and repeat dozens
#: of times per epoch (seen on the first contact sheet).
BACKGROUND_WEIGHT_REF = 500
ELEMENT_WEIGHT_REF = 50
VAL_FRACTION = 0.20
SPLIT_SEED = 20261202

# --- matte extraction thresholds --------------------------------------------- #
MATTE_MAX_SIDE = 1024
ELEMENT_MAX_SIDE = 384           # smoke is low-frequency; keeps the cache small on a shared disk
#: ``build`` stops extracting (resumably) below this much free disk.
MIN_FREE_BYTES = 1_000_000_000
ELEMENT_MIN_SIDE = 20
BG_COLOUR_TOL = 18.0          # sRGB distance: "background-like" pixel of an alpha-ready frame
RING_PLAIN_MIN = 0.50         # share of the border ring that must be background-like
BG_MAX_STD = 8.0              # colour std of the background-like ring pixels
BG_MAX_LAPLACIAN = 4.0        # mean |Laplacian| of the background-like pixels (texture)
MIN_CORE_CONTRAST_ALPHA = 40.0
MIN_CORE_CONTRAST_MASKED = 20.0
MAX_SIDES_CUT = 2
MIN_COVERAGE = 0.003
MAX_COVERAGE = 0.70
SHARP_GRAD = 0.25             # alpha change per pixel that counts as a hard edge
MAX_SHARP_FRACTION = 0.10     # share of alpha-edge pixels allowed to be hard
MAX_SHARP_RAW = 0.04          # masked element, before smoothing: painted lines / edges leaking through
MAX_LINE_FRACTION = 0.30      # longest straight edge (Hough) on the rendered element / 256: poles, bodywork, frames
MAX_INTERIOR_EDGES = 0.08     # Canny edge density inside the dense matte: leaked background structure
MAX_HF_RATIO = 0.35           # mean |Laplacian| of alpha (at 256 px) over mean alpha: fine texture = not smoke
MAX_SOLID_FRACTION = 0.70     # share of the element (alpha > 0.1) at alpha >= 0.95: letters, discs, objects
MAX_SATURATION = 0.15         # smoke is achromatic; coloured inks/powders are not exhaust ...
MAX_SATURATION_P90 = 0.30     # ... not even in part of the plume
STATIC_OVERLAY_SHARE = 0.85   # foreground in this share of a video's frames = burnt-in overlay
MASK_MAX_FRAC = 0.50
MASK_MIN_PX = 300
MAX_SATURATED_ALPHA = 0.70    # masked element: share of mask pixels at alpha >= 0.95 (dense smoke is opaque)
MAX_NEAR_ZERO_ALPHA = 0.60    # masked element: share of mask pixels at alpha <= 0.05
MIN_MEAN_ALPHA = 0.10
GROUP_ELEMENT_CAP = 15        # elements per source group (one video / session)
DHASH_DUPLICATE_BITS = 5
GAMMA = 2.2

# --- smoke-likeness filter (CLIP zero-shot, offline, extraction venv) -------- #
CLIP_ARCH = "ViT-B-32-quickgelu"
#: fp16 state_dict of OpenAI's ViT-B/32 CLIP for :data:`CLIP_ARCH` (~300 MB).
CLIP_WEIGHTS_ENV = "ASG_CLIP_WEIGHTS"
SMOKE_PROMPTS = ("a photo of smoke", "a cloud of smoke", "a plume of smoke", "a puff of white smoke",
                 "black smoke", "grey smoke", "exhaust smoke", "steam", "a wisp of smoke", "fog")
NOT_SMOKE_PROMPTS = ("a photo of an object", "text", "a logo", "a watermark", "fire", "flames", "a balloon",
                     "a person", "a face", "a hand", "a building", "a lamp", "a light bulb", "a flower",
                     "a circle", "a geometric shape", "a car", "an animal", "a tree", "a landscape",
                     "a mountain", "a pole", "a window", "a feather", "fabric", "a sparkle",
                     "smoke with a watermark", "smoke with text written on it", "a person smoking",
                     "a rectangle", "a stick of incense")
#: Elements whose CLIP smoke probability is below this are not used.
MIN_CLIP_SMOKE = 0.60

_YT_RE = re.compile(r"(?:youtube\.com/(?:watch\?(?:[^#]*&)?v=|shorts/|embed/)|youtu\.be/|archive\.org/details/youtube-)"
                    r"([A-Za-z0-9_-]{11})")
_PEXELS_RE = re.compile(r"pexels\.com/video/(?:[^/?#]*-)?(\d{5,})")
_BARE_YT_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_SMOKE5K_SYNTHETIC_RE = re.compile(r"^(?:train_|test_)?\d+_\d+$")
_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# =========================================================================== #
# Small helpers
# =========================================================================== #

_LIN_LUT = ((np.arange(256, dtype=np.float64) / 255.0) ** GAMMA).astype(np.float32)


def to_linear(img: np.ndarray) -> np.ndarray:
    """sRGB (uint8 or float 0-255) -> linear light in [0, 1] (gamma 2.2)."""
    if img.dtype == np.uint8:
        return _LIN_LUT[img]
    return np.power(np.clip(img.astype(np.float32), 0.0, 255.0) / 255.0, GAMMA).astype(np.float32)


def to_srgb(lin: np.ndarray) -> np.ndarray:
    """Linear light -> sRGB float 0-255."""
    return (255.0 * np.power(np.clip(lin, 0.0, 1.0), 1.0 / GAMMA)).astype(np.float32)


def luma(bgr: np.ndarray) -> np.ndarray:
    """BT.601 luminance of a BGR array (float32)."""
    b = bgr.astype(np.float32)
    return 0.114 * b[..., 0] + 0.587 * b[..., 1] + 0.299 * b[..., 2]


def composite_linear(bg: np.ndarray, alpha: np.ndarray, colour: np.ndarray) -> np.ndarray:
    """``a*C + (1-a)*B`` in linear light; *bg* uint8 BGR, *colour* sRGB (broadcastable)."""
    a = np.clip(alpha, 0.0, 1.0).astype(np.float32)[..., None]
    out = a * to_linear(np.broadcast_to(np.asarray(colour, np.float32), bg.shape)) + (1.0 - a) * to_linear(bg)
    return np.clip(to_srgb(out) + 0.5, 0, 255).astype(np.uint8)


def tile_resize(img: np.ndarray, size: int) -> np.ndarray:
    """Squash to ``size x size`` with :meth:`SmokeSegmenter._to_tensor`'s interpolation rule."""
    h, w = img.shape[:2]
    interp = cv2.INTER_AREA if (h > size or w > size) else cv2.INTER_LINEAR
    return cv2.resize(img, (size, size), interpolation=interp)


def label_from_alpha(alpha: np.ndarray, size: int | None = None) -> np.ndarray:
    """v2's ground-truth rule, applied to a tile's compositing alpha.

    ``make_plume_alpha`` builds ``alpha = base * opacity`` (``base`` peaks at 1)
    and labels ``GaussianBlur(base, LABEL_SMOOTH_SIGMA * size / 256)``,
    peak-renormalised, times ``opacity``, ``> MASK_ALPHA_CUTOFF``.  Given only
    ``alpha``, ``opacity = alpha.max()`` and ``base = alpha / opacity`` -- so the
    same alpha always gets the same label as v2 would give it.
    """
    alpha = np.asarray(alpha, np.float32)
    size = int(size or alpha.shape[0])
    opacity = float(alpha.max()) if alpha.size else 0.0
    if opacity <= 1e-6:
        return np.zeros(alpha.shape, bool)
    base = alpha / opacity
    label_field = cv2.GaussianBlur(base, (0, 0), sigmaX=LABEL_SMOOTH_SIGMA * size / 256.0)
    peak = float(label_field.max())
    if peak > 1e-6:
        label_field = label_field / peak
    return (label_field * opacity) > MASK_ALPHA_CUTOFF


def label_quality(label: np.ndarray, before: np.ndarray, mean_de: float, size: int) -> dict[str, float]:
    """Thickness (px), main-component share and salience of a visible label (see VISIBLE_*)."""
    if not label.any():
        return {"depth": 0.0, "main": 0.0, "salience": 0.0, "edge": 1.0, "aspect": math.inf, "centroid_y": 0.0}
    m = label.astype(np.uint8)
    depth = float(cv2.distanceTransform(m, cv2.DIST_L2, 5).max())
    n, _lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    main = float(st[1:, cv2.CC_STAT_AREA].max()) / float(m.sum())
    k = max(3, int(round(15 * size / 256.0)) | 1)
    near = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
    l_star = cv2.cvtColor(before.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[..., 0]
    # Fine texture only (reflections, patterns, motion streaks): the L* residual
    # after a 3 px blur.  Large-scale structure -- a dark bumper next to bright
    # road -- does not hide a plume and must not count against it.
    hf = l_star - cv2.GaussianBlur(l_star, (0, 0), 3.0 * size / 256.0)
    texture = float(np.sqrt(np.mean(hf[near] ** 2)))
    band = max(1, int(round(0.20 * label.shape[1])))
    edge = float(label[:, :band].sum() + label[:, -band:].sum()) / float(m.sum())
    ys, xs = np.nonzero(m)
    aspect = float(ys.max() - ys.min() + 1) / float(xs.max() - xs.min() + 1)
    return {"depth": depth, "main": main, "salience": mean_de / max(texture, 1.0), "edge": edge,
            "aspect": aspect, "centroid_y": float(ys.mean()) / float(label.shape[0])}


def tile_visibility(before: np.ndarray, after: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """D1 (round 4d): the tile-scale visibility measures and score of a positive (see :data:`VISIBILITY_COEF`).

    *before* / *after*: the camera-domain tiles without / with the smoke; *mask*: its label
    (:data:`MASK_SMOKE` on smoke).  Returns ``struct``, ``sharp``, ``band``, ``cover`` and ``p``."""
    size = mask.shape[0]
    lab = mask == MASK_SMOKE
    if not lab.any():
        return {"struct": 0.0, "sharp": 0.0, "band": 0.0, "cover": 0.0, "p": 0.0}
    sc = size / 256.0
    lb = cv2.cvtColor(before.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[..., 0]
    la = cv2.cvtColor(after.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[..., 0]
    d = la - lb
    lu = lab.astype(np.uint8)
    k7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(7 * sc)) | 1),) * 2)
    k11 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(11 * sc)) | 1),) * 2)
    inner = np.zeros(lab.shape, bool)
    e = max(1, int(round(4 * sc)))
    inner[e:-e, e:-e] = True
    band = (cv2.dilate(lu, k7) > 0) & ~(cv2.erode(lu, k7) > 0) & inner
    core = cv2.erode(lu, k11) > 0
    dog = cv2.GaussianBlur(d, (0, 0), 1.5 * sc) - cv2.GaussianBlur(d, (0, 0), 6.0 * sc)
    struct = float(np.sqrt(np.mean(dog[core] ** 2))) if core.sum() > 50 * sc * sc else 0.0
    g = cv2.GaussianBlur(la, (0, 0), 1.5 * sc)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)) / 8.0 * sc
    sharp = float(grad[lab].mean())
    out = {"struct": struct, "sharp": sharp, "band": float(band.mean()), "cover": float(lab.mean())}
    b0, b1, b2, b3 = VISIBILITY_COEF
    z = b0 + b1 * math.log(max(struct, 1e-3)) + b2 * math.log(max(sharp, 1e-3)) + b3 * math.log(max(out["band"], 1e-3))
    out["p"] = 1.0 / (1.0 + math.exp(-z))
    return out


def label_is_visible(q: Mapping[str, float], area: float, mean_de: float, size: int, mode: str = "cver") -> bool:
    """All visibility / anchoring conditions of a positive's smoke label (see VISIBLE_*).

    Round 3 also rejected labels lying mostly along the tile's left / right
    borders; round 4 drops that rule: plumes now trail beside the vehicle and
    region crops cut through them, as DB-Net's do on real footage.
    """
    return (area >= VISIBLE_MIN_AREA and mean_de >= VISIBLE_MEAN_DELTA_E
            and q["depth"] >= VISIBLE_MIN_THICKNESS * size and q["main"] >= VISIBLE_MIN_MAIN_COMPONENT
            and q["salience"] >= VISIBLE_MIN_SALIENCE
            and q.get("aspect", 0.0) <= VISIBLE_MAX_ASPECT
            and (mode != "roi" or q.get("centroid_y", 1.0) >= VISIBLE_ROI_MIN_CENTROID_Y))


def visible_label(before: np.ndarray, after: np.ndarray, alpha: np.ndarray, size: int | None = None) -> np.ndarray:
    """See :func:`visible_label_stats` (mask only)."""
    return visible_label_stats(before, after, alpha, size)[0]


def visible_label_stats(before: np.ndarray, after: np.ndarray, alpha: np.ndarray, size: int | None = None,
                        ) -> tuple[np.ndarray, float]:
    """Smoke where the composite *visibly* differs from the scene without it (C3: label 1).

    ``before`` / ``after`` are the tile without and with the smoke, put through
    identical camera / product post-processing; ``alpha`` the compositing alpha
    at tile scale.  Pixels with CIE76 Delta E >= :data:`LABEL_DELTA_E` and
    alpha >= :data:`LABEL_MIN_ALPHA`, closed, holes filled, specks dropped.
    Returns ``(mask, mean Delta E over the mask)``.
    """
    size = int(size or alpha.shape[0])
    lab_b = cv2.cvtColor(before.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    lab_a = cv2.cvtColor(after.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    de = cv2.GaussianBlur(np.linalg.norm(lab_a - lab_b, axis=2), (0, 0), max(0.5, size / 256.0))
    vis = ((de >= VISIBLE_DELTA_E) & (alpha >= VISIBLE_MIN_ALPHA)).astype(np.uint8)
    k = max(3, int(round(11 * size / 256.0)) | 1)
    vis = cv2.morphologyEx(vis, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    # fill holes: background components not touching the border
    inv = (1 - vis).astype(np.uint8)
    n_i, lab_i, st_i, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    hs, ws = vis.shape
    for c in range(1, n_i):
        x, y, w_, h_ = st_i[c, :4]
        if x > 0 and y > 0 and x + w_ < ws and y + h_ < hs:
            vis[lab_i == c] = 1
    vis &= (alpha >= VISIBLE_MIN_ALPHA * 0.5).astype(np.uint8)
    n, labels, st, _ = cv2.connectedComponentsWithStats(vis, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= VISIBLE_SPECK * size * size
    mask = keep[labels]
    return mask, (float(de[mask].mean()) if mask.any() else 0.0)


def label_tile(before: np.ndarray, after: np.ndarray, alpha: np.ndarray, size: int | None = None,
               ) -> tuple[np.ndarray, np.ndarray, float]:
    """Round-4 tile mask: ``(uint8 mask, smoke bool, mean Delta E over the smoke)``.

    ``MASK_SMOKE`` (255) on the visible smoke (:func:`visible_label_stats`),
    ``MASK_IGNORE`` on every other pixel with compositing alpha >=
    :data:`IGNORE_MIN_ALPHA` (smoke too faint to call either way: no loss, no
    metric), 0 elsewhere.
    """
    smoke, mean_de = visible_label_stats(before, after, alpha, size)
    mask = np.zeros(alpha.shape, np.uint8)
    mask[(alpha >= IGNORE_MIN_ALPHA) & ~smoke] = MASK_IGNORE
    mask[smoke] = MASK_SMOKE
    return mask, smoke, mean_de


def _ellipse(k: float) -> np.ndarray:
    k = max(3, int(round(k)) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def _fill_holes(m: np.ndarray) -> np.ndarray:
    """*m* (uint8 0/1) with its holes (background parts not touching the border) filled."""
    n, lab, st, _ = cv2.connectedComponentsWithStats((1 - m).astype(np.uint8), connectivity=4)
    hs, ws = m.shape
    inner = np.zeros(n, bool)
    x, y, w_, h_ = st[:, 0], st[:, 1], st[:, 2], st[:, 3]
    inner[1:] = ((x > 0) & (y > 0) & (x + w_ < ws) & (y + h_ < hs))[1:]
    return (m.astype(bool) | inner[lab]).astype(np.uint8)


def visible_core(before: np.ndarray, after: np.ndarray, alpha: np.ndarray, relax: float = 1.0,
                 dark: bool = False) -> dict[str, Any]:
    """R1 (round 4f): the visible plume body of a positive tile, and whether it may be emitted.

    *before* / *after*: the tile without / with the smoke as the network sees it (after the crop, the
    upscale and the product's enhance, one noise field); *alpha*: the compositing alpha at tile scale.
    The change ``E`` (CIE76 Delta E, blurred :data:`VCORE_SIGMA` px) is the core where it reaches
    ``max(VCORE_T_ABS, VCORE_REL x its 99th percentile over the footprint)`` with alpha >=
    :data:`VCORE_MIN_ALPHA` -- closed, filled, opened, parts under :data:`VCORE_COMPONENT_MIN` of the
    tile dropped.  *Clean* context: alpha < :data:`IGNORE_MIN_ALPHA` or ``E`` < :data:`VCORE_CLEAN_DE`;
    *near*: the clean pixels within :data:`VCORE_NEAR_PX` of the core.  Measures: ``ctx`` (clean share),
    ``core`` (core share), ``contrast`` (Lab distance, core mean vs near mean, with the smoke),
    ``struct`` (std of the smoke's L* change band-passed 2-10 px, in the core), ``edge`` (75th percentile
    of ``E``'s gradient on the core's boundary inside the tile) and ``alpha_struct`` (the alpha's own
    2-10 px band-pass std over its mean, in the core).  ``accept``: all of :data:`ACCEPT_MIN` met
    (the contrast, structure and edge floors x *relax*; a cheap pre-check passes ``relax`` < 1).
    Calibrated on the independent grader's r4e G4 verdicts; see :data:`ACCEPT_MIN`.
    """
    size = alpha.shape[0]
    sc = size / 256.0
    lb = cv2.cvtColor(before.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    la = cv2.cvtColor(after.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    d = la - lb
    e = cv2.GaussianBlur(np.sqrt((d * d).sum(2)), (0, 0), VCORE_SIGMA * sc)
    foot = alpha >= IGNORE_MIN_ALPHA
    empty = np.zeros(alpha.shape, bool)
    out: dict[str, Any] = {"core_mask": empty, "accept": False, "why": "no_footprint", "ctx": 1.0, "core": 0.0,
                           "contrast": 0.0, "struct": 0.0, "edge": 0.0, "alpha_struct": 0.0}
    if int(foot.sum()) < 20:
        return out
    peak = float(np.percentile(e[foot], 99))
    thr = max(VCORE_T_ABS, VCORE_REL * peak)
    core = ((e >= thr) & (alpha >= VCORE_MIN_ALPHA)).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, _ellipse(VCORE_CLOSE * sc))
    core = cv2.morphologyEx(_fill_holes(core), cv2.MORPH_OPEN, _ellipse(VCORE_OPEN * sc))
    n, lab, st, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= VCORE_COMPONENT_MIN * size * size
    core_b = keep[lab]
    clean = ~foot | (e < VCORE_CLEAN_DE)
    out.update(core_mask=core_b, ctx=float(clean.mean()), core=float(core_b.mean()), peak_de=peak)
    if not core_b.any():
        out["why"] = "no_core"
        return out
    dc = cv2.distanceTransform((~core_b).astype(np.uint8), cv2.DIST_L2, 5)
    near = clean & (dc <= VCORE_NEAR_PX * sc)
    if int(near.sum()) < VCORE_NEAR_MIN_PX * sc * sc:
        out["why"] = "no_context"
        return out
    out["contrast"] = float(np.linalg.norm(la[core_b].mean(0) - la[near].mean(0)))
    dl = d[..., 0]
    mid = cv2.GaussianBlur(dl, (0, 0), 2.0 * sc) - cv2.GaussianBlur(dl, (0, 0), 10.0 * sc)
    out["struct"] = float(np.std(mid[core_b]))
    dog = cv2.GaussianBlur(alpha, (0, 0), 2.0 * sc) - cv2.GaussianBlur(alpha, (0, 0), 10.0 * sc)
    out["alpha_struct"] = float(np.std(dog[core_b])) / max(float(alpha[core_b].mean()), 1e-3)
    bnd = core_b & ~(cv2.erode(core_b.astype(np.uint8), _ellipse(3)) > 0)
    m = max(2, int(round(3 * sc)))
    bnd[:m], bnd[-m:], bnd[:, :m], bnd[:, -m:] = False, False, False, False
    if bnd.any():
        eb = cv2.GaussianBlur(e, (0, 0), 1.5 * sc)
        gm = np.hypot(cv2.Sobel(eb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(eb, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
        out["edge"] = float(np.percentile(gm[bnd], 75)) * sc
    lim = ACCEPT_MIN
    why = None
    if out["ctx"] < lim["ctx"]:
        why = "whole_tile"
    elif out["core"] < lim["core"]:
        why = "small_core"
    elif out["contrast"] < relax * lim["contrast_dark" if dark else "contrast"]:
        why = "low_contrast"
    elif out["struct"] < relax * lim["struct"]:
        why = "no_structure"
    elif out["edge"] < relax * lim["edge"]:
        why = "no_edge"
    elif out["alpha_struct"] < relax * lim["alpha_struct"]:
        why = "flat_density"
    out.update(accept=why is None, why=why)
    return out


def visibility_margin(v: Mapping[str, Any], dark: bool = False) -> float:
    """How clearly a :func:`visible_core` result clears its floors: the smallest of its measures over its floor."""
    if v.get("core_mask") is None or not v["core_mask"].any() or v["contrast"] <= 0.0:
        return 0.0
    lim = ACCEPT_MIN
    return min(v["contrast"] / lim["contrast_dark" if dark else "contrast"], v["struct"] / lim["struct"],
               v["edge"] / lim["edge"], v["alpha_struct"] / lim["alpha_struct"])


def core_label(core: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """R1 (round 4f): a positive's mask -- :data:`MASK_SMOKE` on the visible core, :data:`MASK_IGNORE` on
    the rest of the footprint (alpha >= :data:`IGNORE_MIN_ALPHA`) and a :data:`VCORE_IGNORE_BAND` px band
    around the core (its boundary is soft: neither side is a sure call), 0 elsewhere."""
    size = alpha.shape[0]
    band = cv2.dilate(core.astype(np.uint8), _ellipse(2 * VCORE_IGNORE_BAND * size / 256.0 + 1)) > 0
    mask = np.zeros(alpha.shape, np.uint8)
    mask[(alpha >= IGNORE_MIN_ALPHA) | band] = MASK_IGNORE
    mask[core] = MASK_SMOKE
    return mask


def ignore_label(core: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Round 4g P3e (ruling 11): the mask of a structural pass the acceptance rule does not certify -- the
    whole smoke footprint (:func:`core_label`'s 255 core and its IGNORE band and footprint) :data:`MASK_IGNORE`,
    the clean context 0.  No pixel is taught "smoke" and none of the composited smoke "background"."""
    mask = core_label(core, alpha)
    mask[mask == MASK_SMOKE] = MASK_IGNORE
    return mask


def label_for(core: np.ndarray, alpha: np.ndarray, mode: str) -> np.ndarray:
    """The positive's mask for the retired acceptance rule's *mode* (:data:`RULE_LABEL_MODES`; round 4g P3m: the
    generator labels by :func:`variant_label`)."""
    if mode == "rule_accept":
        return core_label(core, alpha)
    if mode == "ignore_fallback":
        return ignore_label(core, alpha)
    raise ValueError(f"unknown label mode {mode!r}")


# --- round 4g: visibility features and the pluggable acceptance rule (rulings 2, 3) ------------------ #
#: Ruling 3: visibility is measured on the smoke's own change -- the composite minus the clean tile, both
#: as the network sees them (tile scale, after the camera stage and the product's enhance, one noise field)
#: -- normalised by the clean tile's local texture (masking), so background texture never raises a score.
#: ``N = DeltaE / sqrt(MASK_FLOOR**2 + (MASK_GAIN * T)**2)``: DeltaE (CIE76, blurred FEAT_BLUR px) over a
#: just-noticeable floor and ``T``, the local RMS (Gaussian window MASK_TEX_WIN px) of the clean tile's L*
#: high-passed at MASK_TEX_HP px.  All pixel sizes are at 256 px and scale with the tile.
FEAT_BLUR = 1.0
MASK_TEX_HP = 2.0
MASK_TEX_WIN = 4.0
MASK_FLOOR = 2.3
MASK_GAIN = 1.0
#: Round 4g P3l (G5 class 3, cal785: the label on the car body, bumper, underbody or tyres; 21 of its 29 tiles at
#: the 3-10x c_ver upscales): visual masking is band-specific -- a masker raises the threshold of a target in its
#: own spatial-frequency band (Legge & Foley 1980) -- but ``T`` was the clean tile's texture at MASK_TEX_HP (2 px)
#: only.  An upscaled tile holds no 2 px detail, so ``T`` was ~0 everywhere and a smooth darkening over a bumper's
#: edge, a shadow line or a tyre counted as fully visible.  ``T`` is band-matched (:func:`masking_texture` with the
#: change): the clean tile's L* local RMS in octave bands -- between consecutive MASK_BANDS sigmas, the first band
#: 4.4.2's MASK_TEX_HP high-pass, each over a window MASK_BAND_WIN x its upper sigma -- averaged with the weights of
#: the smoke's own change (Lab) in the same bands at that pixel.  On a flat background ``T`` stays 0 and ``N`` is
#: 4.4.2's; a fine change is masked by fine texture as before, a smooth one by the background's coarse structure.
MASK_BANDS = (2.0, 4.0, 8.0, 16.0, 32.0)
MASK_BAND_WIN = 2.0
#: The smoke core of the features (and the label's 255): ``N >= max(CORE_N_ABS, CORE_N_REL x the p99 of N
#: over the footprint)`` with alpha >= VCORE_MIN_ALPHA, closed / filled / opened like :func:`visible_core`,
#: parts under VCORE_COMPONENT_MIN of the tile dropped.
CORE_N_ABS = 2.5
CORE_N_REL = 0.25
#: Ring of the difference-image contrast (px outside the core) and the border band of ``core_border_share``.
FEAT_RING_PX = 8
BORDER_PX = 16
#: Structural tile rule (always on, never fitted): at least this share of the tile is clean context (alpha <
#: IGNORE_MIN_ALPHA or raw DeltaE < VCORE_CLEAN_DE) -- no whole-tile blur is ever a positive.
STRUCT_CTX_MIN = 0.20
#: Ruling 4a: the calibration sample's LOOSE acceptance -- reject only "essentially no smoke change": no
#: region of at least VCORE_COMPONENT_MIN (1%) of the tile where the smoke's masked change reaches CORE_N_ABS
#: (on a flat background DeltaE ~5.8, a little over LABEL_DELTA_E).  Builder's seed-778 look: at 0.5 x the peak
#: (round 4f's VCORE_REL) the core was a median 6% of the tile with the visible fringe in IGNORE, and no tile
#: was over half smoke (G1, ruling 5: real 16.7%).  The generator always applies it, AND the configured rule.
LOOSE_RULE: dict[str, Any] = {"kind": "thresholds", "min": {"core_share": 0.01}}
#: Round 4g P3h (ruling 23, the pre-score): the range each share feature can take, for the rule's best case
#: (:meth:`VisibilityRule.could_accept`).
RULE_FEATURE_RANGES: dict[str, tuple[float, float]] = {"core_share": (0.0, 1.0), "core_border_share": (0.0, 1.0),
                                                       "core_over_foot": (0.0, 1.0), "foot_share": (0.0, 1.0)}


#: Round 4g P3m (ruling 61, the render budget): the band-matched masking's large Gaussians -- the bands' sigmas and
#: their windows, up to 64 px -- made smoke_features 5x slower (15 -> 74 ms a call).  A Gaussian of sigma >=
#: MASK_PYR_MIN_SIGMA px is taken on a copy downsampled by the power of two f that leaves at least MASK_PYR_LOW_SIGMA px
#: of it at the low resolution (area filter down, linear interpolation up; their own spread, f^2 / 12 + f^2 / 6, taken
#: off the sigma): the same blur, to the accuracy of the band's own smoothness (:func:`_blur_pyr`).  The definition
#: (the bands, the windows, the weights) is unchanged; the core masks it gives match the direct blurs' (P3m report).
MASK_PYR_MIN_SIGMA = 4.0
MASK_PYR_LOW_SIGMA = 4.0


def _blur_pyr(x: np.ndarray, sigma: float) -> np.ndarray:
    """``cv2.GaussianBlur(x, (0, 0), sigma)``, for a large *sigma* on a downsampled copy (:data:`MASK_PYR_MIN_SIGMA`)."""
    if sigma < MASK_PYR_MIN_SIGMA:
        return cv2.GaussianBlur(x, (0, 0), sigma)
    f = 2 ** int(math.floor(math.log2(sigma / MASK_PYR_LOW_SIGMA)))
    h, w = x.shape[:2]
    hl, wl = max(2, int(round(h / f))), max(2, int(round(w / f)))
    fy, fx = h / float(hl), w / float(wl)
    small = cv2.resize(x, (wl, hl), interpolation=cv2.INTER_AREA)
    sx = math.sqrt(max(sigma * sigma - 0.25 * fx * fx, 0.25 * fx * fx)) / fx
    sy = math.sqrt(max(sigma * sigma - 0.25 * fy * fy, 0.25 * fy * fy)) / fy
    small = cv2.GaussianBlur(small, (0, 0), sigmaX=sx, sigmaY=sy)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def masking_texture(l_star: np.ndarray, size: int | None = None, change: np.ndarray | None = None) -> np.ndarray:
    """``T``: the local RMS of *l_star* (a clean tile's L*, 0-100) high-passed at :data:`MASK_TEX_HP` px, over a
    :data:`MASK_TEX_WIN` px Gaussian window (px at 256; *size*: the tile side, default its height).

    Round 4g P3l: with *change* (the smoke's Lab change, ``after - before``, H x W x 3) ``T`` is band-matched: the
    local RMS of *l_star* in each octave band of :data:`MASK_BANDS` (the first band the high-pass above, each over a
    window :data:`MASK_BAND_WIN` x its upper sigma), averaged with the weights of the change's local energy in the
    same bands -- the masker in the target's own band."""
    sc = float(size or l_star.shape[0]) / 256.0
    l_star = l_star.astype(np.float32)
    if change is None:
        hp = l_star - cv2.GaussianBlur(l_star, (0, 0), MASK_TEX_HP * sc)
        return np.sqrt(np.maximum(cv2.GaussianBlur(hp * hp, (0, 0), MASK_TEX_WIN * sc), 0.0))
    d = np.asarray(change, np.float32)
    prev_l, prev_d = l_star, d
    num = np.zeros(l_star.shape, np.float32)
    den = np.zeros(l_star.shape, np.float32)
    for k, sig in enumerate(MASK_BANDS):
        gl = _blur_pyr(l_star, sig * sc)
        gd = _blur_pyr(d, sig * sc)
        bl, bd = prev_l - gl, prev_d - gd
        win = (MASK_TEX_WIN if k == 0 else MASK_BAND_WIN * sig) * sc
        t2 = _blur_pyr(bl * bl, win)
        e = _blur_pyr((bd * bd).sum(2), win)
        num += e * np.maximum(t2, 0.0)
        den += e
        prev_l, prev_d = gl, gd
    return np.sqrt(num / np.maximum(den, 1e-9)).astype(np.float32)


def _dog(x: np.ndarray, sc: float) -> np.ndarray:
    return cv2.GaussianBlur(x, (0, 0), 2.0 * sc) - cv2.GaussianBlur(x, (0, 0), 10.0 * sc)


def smoke_features(before: np.ndarray, after: np.ndarray, alpha: np.ndarray,
                   ) -> tuple[dict[str, float], np.ndarray]:
    """Ruling 3 (round 4g): ``(features, core)`` of a positive tile from its clean / smoky twins.

    *before* / *after*: BGR uint8 tiles without / with the smoke as the network sees them; *alpha*: the
    compositing alpha at tile scale.  ``core`` (bool): where the masking-normalised change ``N`` is high
    (:data:`CORE_N_ABS`, :data:`CORE_N_REL`) -- the label's smoke.  Features (all floats):

    * core size / place: ``core_share``; ``core_border_share`` (of the core within :data:`BORDER_PX` of the
      tile border); ``cx`` / ``cy`` (core centroid / side); ``bbox_fill``; ``core_over_foot``; ``foot_share``;
      ``ctx_share`` (clean context share);
    * core signal: ``n_p50`` / ``n_p90`` (``N``), ``nl_p50`` / ``nl_p90`` (masked |dL*|), ``de_p50`` /
      ``de_p90`` (raw DeltaE), ``dl_mean`` / ``da_mean`` / ``db_mean`` (signed Lab change), ``n_peak`` (p99 of
      ``N`` over the footprint);
    * core shape: ``compactness`` (4 pi A / P^2 of the largest part), ``solidity``, ``n_components``,
      ``largest_share``;
    * difference image: ``diff_contrast`` (mean ``N`` core minus ring, the ring :data:`FEAT_RING_PX` px wide),
      ``diff_contrast_de`` (the same in DeltaE), ``diff_edge`` (p75 of the gradient of ``N`` on the core's
      boundary inside the tile), ``diff_struct`` (std in the core of the 2-10 px band-pass of dL* minus its
      least-squares share of the clean tile's own band-pass -- the background showing through -- over the
      masking denominator), ``alpha_struct`` (the alpha's 2-10 px band-pass std over its mean);
    * clean tile: ``tex_core`` / ``tex_tile`` (median ``T``), ``bg_l_core`` / ``bg_l_tile`` (mean L*);
    * alpha: ``alpha_core_mean``, ``alpha_core_p90``.
    """
    size = int(alpha.shape[0])
    sc = size / 256.0
    lb = cv2.cvtColor(before.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    la = cv2.cvtColor(after.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    d = la - lb
    de_raw = np.sqrt((d * d).sum(2))
    de = cv2.GaussianBlur(de_raw, (0, 0), FEAT_BLUR * sc)
    dl = cv2.GaussianBlur(d[..., 0], (0, 0), FEAT_BLUR * sc)
    tex = masking_texture(lb[..., 0], size, d)  # round 4g P3l: band-matched to the smoke's own change
    den = np.sqrt(MASK_FLOOR ** 2 + (MASK_GAIN * tex) ** 2)
    n_map = de / den
    nl_map = np.abs(dl) / den
    foot = alpha >= IGNORE_MIN_ALPHA
    clean = ~foot | (de_raw < VCORE_CLEAN_DE)
    f: dict[str, float] = {k: 0.0 for k in (
        "core_share", "core_border_share", "cx", "cy", "bbox_fill", "core_over_foot", "n_p50", "n_p90", "nl_p50",
        "nl_p90", "de_p50", "de_p90", "dl_mean", "da_mean", "db_mean", "n_peak", "compactness", "solidity",
        "n_components", "largest_share", "diff_contrast", "diff_contrast_de", "diff_edge", "diff_struct",
        "alpha_struct", "tex_core", "bg_l_core", "alpha_core_mean", "alpha_core_p90")}
    f.update(ctx_share=float(clean.mean()), foot_share=float(foot.mean()), tex_tile=float(np.median(tex)),
             bg_l_tile=float(lb[..., 0].mean()))
    empty = np.zeros(alpha.shape, bool)
    if int(foot.sum()) < 20:
        return f, empty
    peak = float(np.percentile(n_map[foot], 99))
    f["n_peak"] = peak
    core = ((n_map >= max(CORE_N_ABS, CORE_N_REL * peak)) & (alpha >= VCORE_MIN_ALPHA)).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, _ellipse(VCORE_CLOSE * sc))
    core = cv2.morphologyEx(_fill_holes(core), cv2.MORPH_OPEN, _ellipse(VCORE_OPEN * sc))
    n, lab, st, cen = cv2.connectedComponentsWithStats(core, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= VCORE_COMPONENT_MIN * size * size
    core_b = keep[lab]
    if not core_b.any():
        return f, empty
    area = int(core_b.sum())
    areas = st[1:, cv2.CC_STAT_AREA][keep[1:]]
    big = int(np.flatnonzero(keep)[int(np.argmax(areas))])
    ys, xs = np.nonzero(core_b)
    edge = np.zeros(alpha.shape, bool)
    bp = max(1, int(round(BORDER_PX * sc)))
    edge[:bp], edge[-bp:], edge[:, :bp], edge[:, -bp:] = True, True, True, True
    f.update(core_share=area / float(size * size), core_border_share=float(edge[core_b].mean()),
             cx=float(xs.mean()) / size, cy=float(ys.mean()) / size,
             bbox_fill=area / float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)),
             core_over_foot=area / float(max(int(foot.sum()), 1)), n_components=float(len(areas)),
             largest_share=float(areas.max()) / area)
    nc, nlc, dec = n_map[core_b], nl_map[core_b], de[core_b]
    f.update(n_p50=float(np.percentile(nc, 50)), n_p90=float(np.percentile(nc, 90)),
             nl_p50=float(np.percentile(nlc, 50)), nl_p90=float(np.percentile(nlc, 90)),
             de_p50=float(np.percentile(dec, 50)), de_p90=float(np.percentile(dec, 90)),
             dl_mean=float(dl[core_b].mean()), da_mean=float(d[..., 1][core_b].mean()),
             db_mean=float(d[..., 2][core_b].mean()))
    main = (lab == big).astype(np.uint8)
    contours, _ = cv2.findContours(main, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        per = max(float(cv2.arcLength(cnt, True)), 1.0)
        hull = max(float(cv2.contourArea(cv2.convexHull(cnt))), 1.0)
        f.update(compactness=float(min(1.0, 4.0 * math.pi * float(main.sum()) / (per * per))),
                 solidity=float(min(1.0, float(main.sum()) / hull)))
    ring = (cv2.dilate(core_b.astype(np.uint8), _ellipse(2 * FEAT_RING_PX * sc + 1)) > 0) & ~core_b
    if ring.any():
        f.update(diff_contrast=float(nc.mean() - n_map[ring].mean()), diff_contrast_de=float(dec.mean() - de[ring].mean()))
    else:
        f.update(diff_contrast=float(nc.mean()), diff_contrast_de=float(dec.mean()))
    bnd = core_b & ~(cv2.erode(core_b.astype(np.uint8), _ellipse(3)) > 0)
    m = max(2, int(round(3 * sc)))
    bnd[:m], bnd[-m:], bnd[:, :m], bnd[:, -m:] = False, False, False, False
    if bnd.any():
        nb = cv2.GaussianBlur(n_map, (0, 0), 1.5 * sc)
        gm = np.hypot(cv2.Sobel(nb, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(nb, cv2.CV_32F, 0, 1, ksize=3)) / 8.0
        f["diff_edge"] = float(np.percentile(gm[bnd], 75)) * sc
    y_bp = _dog(d[..., 0], sc)[core_b]
    x_bp = _dog(lb[..., 0], sc)[core_b]
    xx = float((x_bp * x_bp).sum())
    k = float(np.clip((x_bp * y_bp).sum() / xx, -1.0, 0.0)) if xx > 1e-6 else 0.0
    f["diff_struct"] = float(np.std(y_bp - k * x_bp)) / float(np.sqrt((den[core_b] ** 2).mean()))
    ac = alpha[core_b]
    f.update(alpha_struct=float(np.std(_dog(alpha.astype(np.float32), sc)[core_b])) / max(float(ac.mean()), 1e-3),
             tex_core=float(np.median(tex[core_b])), bg_l_core=float(lb[..., 0][core_b].mean()),
             alpha_core_mean=float(ac.mean()), alpha_core_p90=float(np.percentile(ac, 90)))
    return f, core_b


# --- round 4g P3m: the label variants S and R (ruling 58) -------------------------------------------------------- #
#: Ruling 58 (the owner, 5 Dec 2026, "footage decides"): the accept-rule track is closed; there are two label variants
#: of one rendered tile set, and real footage decides between them after training.  Both kept ruling 11's whole-
#: footprint IGNORE at a crop upscale of U_IGNORE and above (p6diag D1: blur taught as smoke is the close-range false
#: alarm) until ruling 67 (round 4g P3n, 5 Dec 2026): the S core kept 98.4% of the R core's pixels below U_IGNORE, so
#: the arms now differ where the footage question is -- S keeps the footprint IGNORE at U_IGNORE and above, R labels
#: its core 255 at every upscale ("all physically present smoke is smoke").  Below U_IGNORE:
#: * ``"R"`` -- all physically present smoke is smoke: 255 is :func:`smoke_features`' loose core (N >=
#:   max(CORE_N_ABS, CORE_N_REL x its peak)), the rest of the footprint and a band around the core IGNORE
#:   (:func:`core_label`);
#: * ``"S"`` -- only clearly contrasted smoke is smoke: 255 is the S core (:func:`s_core`, a subset of the R core),
#:   every other pixel of the footprint, of the R core and of its band IGNORE; a tile whose S core is empty is IGNORE
#:   only (the R core's :func:`ignore_label`).
#: The clean context (0) is the same in both, and so is the tile: the variant switches the label only (one render, two
#: masks; :func:`variant_label`).  LABEL_VARIANT is the default; ``CompositeGenerator(label_variant=...)`` and the
#: renderer's ``--label-variant`` set it per render; ``CompositeGenerator(dual_labels=True)`` (the renderer's
#: ``--arms``) gives both arms' masks of every tile (``meta["arm_masks"]``, ruling 67: one render, two masks).
LABEL_VARIANTS = ("S", "R")
LABEL_VARIANT = "R"
#: The label modes a positive's mask is made in (``meta["label_mode"]``): ``core`` (its variant's core is 255),
#: ``ignore_upscale`` (S at U_IGNORE and above: the footprint IGNORE), ``ignore_no_s_core`` (S: no S core).
LABEL_MODES = ("core", "ignore_upscale", "ignore_no_s_core")
#: The modes of the retired acceptance rule (:func:`label_for`; ruling 11's two labels, kept for the module only).
RULE_LABEL_MODES = ("rule_accept", "ignore_fallback")
#: The S core, fixed a priori from perceptual standards before any S label was measured -- never from grades:
#: * metric -- CIEDE2000 (CIE 142-2001 / ISO/CIE 11664-6, k_L = k_C = k_H = 1; implemented and checked against the
#:   test pairs of Sharma, Wu & Dalal 2005, Color Res. Appl. 30(1)) between the composite and its clean twin -- both
#:   the tile as the network sees it -- each smoothed at S_SMOOTH_PX (px at 256; the finest band of the masking model,
#:   MASK_TEX_HP): the local mean colour with and without the smoke, the smoke's contrast against the clean background
#:   at that place rather than its pixel texture;
#: * floor -- S_DE00_MIN: the top step of the usual colour-difference scale (Mokrzycki & Tatol 2011, "Colour
#:   difference Delta E -- a survey", Machine Graphics & Vision 20(4): 1-2 seen by an experienced observer only, 2-3.5
#:   by an inexperienced one too, 3.5-5 a clear difference, over 5 "the observer notices two different colours").  An
#:   S label says "this region is smoke", a second object over the road -- two colours, not a shade of one.  The scale
#:   is for samples side by side; a tile shows the smoke against its surround, with soft edges and no clean twin to
#:   compare with, which can only raise thresholds, so the top step is the one that stays clear there.  (A CIEDE2000
#:   unit is about one just-noticeable difference: 5 is about five.)
#: * minimum connected area -- Johnson's criteria (Johnson 1958, "Analysis of image forming systems"): recognising a
#:   target, not only detecting it, takes about 4 resolvable cycles -- S_RECOGNITION_PX resolvable px -- across its
#:   characteristic dimension, taken as sqrt(area) as in the NVESD target-acquisition models.  An upscaled tile
#:   resolves no more than its source, one resolvable px being one background px: a connected part of the S core is
#:   kept when its area is at least (S_RECOGNITION_PX x the tile px per background px)^2.
#: Only R-core pixels are candidates (S never calls smoke what R does not).
S_SMOOTH_PX = 2.0
S_DE00_MIN = 5.0
S_RECOGNITION_PX = 8.0


def ciede2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """The CIEDE2000 colour difference (k_L = k_C = k_H = 1) of two arrays of CIELAB colours (``(..., 3)``: L*, a*,
    b*), element by element (Sharma, Wu & Dalal 2005, eqs. 1-22)."""
    p, q = np.asarray(lab1, np.float64), np.asarray(lab2, np.float64)
    l1, a1, b1 = p[..., 0], p[..., 1], p[..., 2]
    l2, a2, b2 = q[..., 0], q[..., 1], q[..., 2]
    cb7 = (0.5 * (np.hypot(a1, b1) + np.hypot(a2, b2))) ** 7
    g = 0.5 * (1.0 - np.sqrt(cb7 / (cb7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + g) * a1, (1.0 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    zero = (c1p * c2p) == 0.0
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, np.where(dh < -180.0, dh + 360.0, dh))
    dh = np.where(zero, 0.0, dh)
    d_l, d_c = l2 - l1, c2p - c1p
    d_h = 2.0 * np.sqrt(c1p * c2p) * np.sin(np.radians(dh) / 2.0)
    lb, cb = 0.5 * (l1 + l2), 0.5 * (c1p + c2p)
    hs = h1p + h2p
    hb = np.where(np.abs(h1p - h2p) <= 180.0, 0.5 * hs, np.where(hs < 360.0, 0.5 * (hs + 360.0), 0.5 * (hs - 360.0)))
    hb = np.where(zero, hs, hb)
    t = (1.0 - 0.17 * np.cos(np.radians(hb - 30.0)) + 0.24 * np.cos(np.radians(2.0 * hb))
         + 0.32 * np.cos(np.radians(3.0 * hb + 6.0)) - 0.20 * np.cos(np.radians(4.0 * hb - 63.0)))
    d_theta = 30.0 * np.exp(-(((hb - 275.0) / 25.0) ** 2))
    cb7p = cb ** 7
    r_c = 2.0 * np.sqrt(cb7p / (cb7p + 25.0 ** 7))
    s_l = 1.0 + 0.015 * (lb - 50.0) ** 2 / np.sqrt(20.0 + (lb - 50.0) ** 2)
    s_c = 1.0 + 0.045 * cb
    s_h = 1.0 + 0.015 * cb * t
    r_t = -np.sin(np.radians(2.0 * d_theta)) * r_c
    x, y, z = d_l / s_l, d_c / s_c, d_h / s_h
    return np.sqrt(np.maximum(x * x + y * y + z * z + r_t * y * z, 0.0))


def s_core(before: np.ndarray, after: np.ndarray, core: np.ndarray, src_upscale: float,
           ) -> tuple[np.ndarray, dict[str, float]]:
    """Round 4g P3m (ruling 58): the S core of a positive tile (bool) and its measures -- the R *core* pixels where the
    CIEDE2000 difference of the S_SMOOTH_PX-smoothed twins (*before* / *after*: the BGR tiles as the network sees
    them) reaches :data:`S_DE00_MIN`, in connected parts of at least ``(S_RECOGNITION_PX x src_upscale) ** 2`` px
    (*src_upscale*: tile px per background px).  See :data:`S_DE00_MIN`."""
    size = int(core.shape[0])
    a_min = (S_RECOGNITION_PX * max(float(src_upscale), 1e-6)) ** 2
    info = {"s_core_share": 0.0, "s_parts": 0.0, "s_min_area_px": float(a_min), "de00_core_p50": float("nan"),
            "de00_core_p90": float("nan")}
    out = np.zeros(core.shape, bool)
    if not core.any():
        return out, info
    sig = S_SMOOTH_PX * size / 256.0
    lab = [cv2.GaussianBlur(cv2.cvtColor(t.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab), (0, 0), sig)
           for t in (before, after)]
    ys, xs = np.nonzero(core)
    de = ciede2000(lab[0][ys, xs], lab[1][ys, xs])
    info.update(de00_core_p50=float(np.percentile(de, 50)), de00_core_p90=float(np.percentile(de, 90)))
    on = de >= S_DE00_MIN
    if not on.any():
        return out, info
    cand = np.zeros(core.shape, np.uint8)
    cand[ys[on], xs[on]] = 1
    n, lab_m, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= a_min
    out = keep[lab_m]
    info.update(s_core_share=float(out.mean()), s_parts=float(keep.sum()))
    return out, info


def variant_label(core: np.ndarray, s: np.ndarray, alpha: np.ndarray, variant: str, upscale: float,
                  ) -> tuple[np.ndarray, str]:
    """Round 4g P3m (ruling 58): a positive's mask and label mode (:data:`LABEL_MODES`) in label *variant*
    (:data:`LABEL_VARIANTS`) from its R *core*, its S core *s*, its tile alpha and its crop *upscale*.  Round 4g P3n
    (ruling 67): R is its core 255 (:func:`core_label`) at every upscale; S is the footprint IGNORE at
    :data:`U_IGNORE` and above, below it the R core's :func:`ignore_label` with the S core 255 (IGNORE only when the S
    core is empty)."""
    if variant not in LABEL_VARIANTS:
        raise ValueError(f"label variant must be one of {LABEL_VARIANTS}, got {variant!r}")
    if variant == "R":
        return core_label(core, alpha), "core"
    if float(upscale) >= U_IGNORE:
        return ignore_label(core, alpha), "ignore_upscale"
    mask = ignore_label(core, alpha)
    if not s.any():
        return mask, "ignore_no_s_core"
    mask[s & core] = MASK_SMOKE
    return mask, "core"


_RULE_TRANSFORMS: dict[str, Callable[[float], float]] = {
    "none": lambda x: x, "log": lambda x: math.log(max(x, 1e-6)), "log1p": lambda x: math.log1p(max(x, 0.0)),
    "sqrt": lambda x: math.sqrt(max(x, 0.0)), "logit": lambda x: math.log(min(max(x, 1e-4), 1 - 1e-4)
                                                                         / (1 - min(max(x, 1e-4), 1 - 1e-4)))}


class VisibilityRule:
    """Ruling 2 (round 4g): the pluggable acceptance rule ``accept(features) -> bool``.

    A JSON-able spec, so the rule fitted in phase 3 drops in without a code change:

    * ``{"kind": "thresholds", "min": {feature: v}, "max": {feature: v}}`` -- every bound met;
    * ``{"kind": "logistic", "features": [{"name", "weight", "transform" ("none" / "log" / "log1p" / "sqrt" /
      "logit"), "center", "scale"}], "categorical": {feature: {value: weight}}, "bias", "threshold"}`` --
      ``sigmoid(bias + sum weight x (transform(x) - center) / scale + categorical) >= threshold``;
    * ``{"kind": "all", "rules": [spec, ...]}`` -- every rule.

    A feature the rule needs and the candidate lacks fails it.  ``why(features)`` names the first failure.
    """

    def __init__(self, spec: Mapping[str, Any]) -> None:
        kind = spec.get("kind")
        if kind not in {"thresholds", "logistic", "all"}:
            raise ValueError(f"unknown visibility rule kind {kind!r}")
        self.spec: dict[str, Any] = json.loads(json.dumps(spec))
        self.kind = kind
        self._subs = [VisibilityRule(s) for s in spec.get("rules", ())] if kind == "all" else []
        if kind == "logistic":
            for t in spec.get("features", ()):
                if t.get("transform", "none") not in _RULE_TRANSFORMS:
                    raise ValueError(f"unknown transform {t.get('transform')!r}")

    @classmethod
    def load(cls, src: "str | Path | Mapping[str, Any] | VisibilityRule | None") -> "VisibilityRule":
        """A rule from a spec dict, a JSON file, an existing rule, or None (the :data:`LOOSE_RULE`)."""
        if isinstance(src, VisibilityRule):
            return src
        if src is None:
            return cls(LOOSE_RULE)
        if isinstance(src, Mapping):
            return cls(src)
        return cls(json.loads(Path(src).read_text()))

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(self.spec))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    def score(self, features: Mapping[str, Any]) -> float | None:
        """The logistic probability (``None`` for other kinds or a missing feature)."""
        if self.kind != "logistic":
            return None
        z = float(self.spec.get("bias", 0.0))
        for t in self.spec.get("features", ()):
            v = features.get(t["name"])
            if v is None or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                return None
            x = _RULE_TRANSFORMS[t.get("transform", "none")](float(v))
            z += float(t["weight"]) * (x - float(t.get("center", 0.0))) / float(t.get("scale", 1.0) or 1.0)
        for name, table in (self.spec.get("categorical") or {}).items():
            z += float(table.get(str(features.get(name)), 0.0))
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))

    def why(self, features: Mapping[str, Any]) -> str | None:
        """``None`` when *features* pass, else the first failing bound / the rule's name."""
        if self.kind == "all":
            for r in self._subs:
                w = r.why(features)
                if w is not None:
                    return w
            return None
        if self.kind == "thresholds":
            for side, ok in (("min", lambda v, b: v >= b), ("max", lambda v, b: v <= b)):
                for name, bound in (self.spec.get(side) or {}).items():
                    v = features.get(name)
                    if v is None or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                        return f"missing:{name}"
                    if not ok(float(v), float(bound)):
                        return f"{side}:{name}"
            return None
        p = self.score(features)
        if p is None:
            return "missing:logistic"
        return None if p >= float(self.spec.get("threshold", 0.5)) else "logistic"

    def accept(self, features: Mapping[str, Any]) -> bool:
        return self.why(features) is None

    def could_accept(self, known: Mapping[str, Any]) -> bool:
        """Round 4g P3h (ruling 23): whether some candidate with these *known* features could pass -- every other
        feature at its best within :data:`RULE_FEATURE_RANGES` (one the ranges lack: anything, so True).  A
        cheap bound before a candidate's colour and render: False only when no tile could be accepted."""
        if self.kind == "all":
            return all(r.could_accept(known) for r in self._subs)
        if self.kind == "thresholds":
            for side, ok in (("min", lambda v, b: v >= b), ("max", lambda v, b: v <= b)):
                for name, bound in (self.spec.get(side) or {}).items():
                    v = known.get(name)
                    if isinstance(v, (int, float)) and math.isfinite(float(v)) and not ok(float(v), float(bound)):
                        return False
            return True
        z = float(self.spec.get("bias", 0.0))
        for t in self.spec.get("features", ()):
            f = _RULE_TRANSFORMS[t.get("transform", "none")]
            wgt, c, s = float(t["weight"]), float(t.get("center", 0.0)), float(t.get("scale", 1.0) or 1.0)
            v = known.get(t["name"])
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                z += wgt * (f(float(v)) - c) / s
            elif t["name"] in RULE_FEATURE_RANGES:
                lo, hi = RULE_FEATURE_RANGES[t["name"]]
                z += max(wgt * (f(x) - c) / s for x in (lo, hi) if math.isfinite(f(x)))
            else:
                return True
        for _name, table in (self.spec.get("categorical") or {}).items():
            z += max([0.0] + [float(v) for v in table.values()])
        return 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z)))) >= float(self.spec.get("threshold", 0.5))


def generator_rule(configured: "str | Path | Mapping[str, Any] | VisibilityRule | None") -> VisibilityRule:
    """The rule a generator applies: :data:`LOOSE_RULE` AND *configured* (when given)."""
    if configured is None:
        return VisibilityRule(LOOSE_RULE)
    rule = VisibilityRule.load(configured)
    if rule.spec == LOOSE_RULE or (rule.kind == "all" and rule.spec.get("rules", [None])[0] == LOOSE_RULE):
        return rule  # already the loose floor (and more)
    return VisibilityRule({"kind": "all", "rules": [LOOSE_RULE, rule.to_dict()]})


def visible_body_problem(before: np.ndarray, after: np.ndarray, alpha: np.ndarray, xy: tuple[int, int],
                         origin: Sequence[float], box: Sequence[float]) -> str | None:
    """Round 4g (G5: pasted blob, far from source, ribbons): the plume's *visible* part in the frame (before
    the camera stage: raw DeltaE >= :data:`LABEL_DELTA_E` with alpha >= :data:`LABEL_MIN_ALPHA`) is one body
    that starts near *origin*.  *before* / *after* / *alpha*: the plume window at frame position *xy*.
    ``"vis_none"``, ``"vis_fragments"`` (the largest part under :data:`PLUME_MAIN_SHARE` of it) or
    ``"vis_detached"`` (further than :data:`PLUME_SOURCE_GAP` x the box height from the origin), else None.
    Measured at a scale where the box is at most 96 px high."""
    bh = max(float(box[3]), 1.0)
    s = min(1.0, 96.0 / bh)
    if s < 1.0:
        size = (max(2, int(round(alpha.shape[1] * s))), max(2, int(round(alpha.shape[0] * s))))
        before, after = (cv2.resize(x, size, interpolation=cv2.INTER_AREA) for x in (before, after))
        alpha = cv2.resize(alpha.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    lb = cv2.cvtColor(before.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    la = cv2.cvtColor(after.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    de = cv2.GaussianBlur(np.sqrt(((la - lb) ** 2).sum(2)), (0, 0), 1.0)
    vis = ((de >= LABEL_DELTA_E) & (alpha >= LABEL_MIN_ALPHA)).astype(np.uint8)
    if int(vis.sum()) < 12:
        return "vis_none"
    vis = cv2.morphologyEx(vis, cv2.MORPH_CLOSE, _ellipse(max(3.0, 0.06 * bh * s)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(vis, connectivity=8)
    areas = st[1:, cv2.CC_STAT_AREA].astype(np.float64)
    total = float(areas.sum())
    areas = np.where(areas >= 0.01 * total, areas, 0.0)  # specks of turbulence
    main = int(np.argmax(areas)) + 1
    if areas[main - 1] < PLUME_MAIN_SHARE * areas.sum():
        return "vis_fragments"
    ys, xs = np.nonzero(lab == main)
    gap = float(np.min(np.hypot(xs / s + xy[0] - float(origin[0]), ys / s + xy[1] - float(origin[1]))))
    if gap > PLUME_SOURCE_GAP * bh:
        return "vis_detached"
    return None


#: Round 4g (G5, hood / dashboard; curation): the builder's by-eye review of every source group, one frame
#: each (``{"groups": {group: {"guard": fraction of frame height} | {"drop": reason}}}`` in the cache).  A
#: guard lowers the group's ego line to it (plumes stay above; sources whose bottom lies below it + 2% are no
#: source); a dropped group (interior / window frames, scenes of people or animals, a trailer rear) is no
#: background at all, for positives and negatives alike (C6).
HOOD_REVIEW_FILE = "hood_review_r4g.json"
EGO_SOURCE_MARGIN = 0.02


def load_hood_review(cache_dir: Path) -> dict[str, dict[str, Any]]:
    path = Path(cache_dir) / HOOD_REVIEW_FILE
    if not path.is_file():
        return {}
    return dict(json.loads(path.read_text()).get("groups", {}))


#: Round 4g P3m (ruling 59): background frames with real smoke in them.  Unlabelled real smoke is label noise in a
#: positive's background and a "no smoke" label on smoke in a negative.  Two independent screeners graded every frame
#: the pools could draw (r4gates/r4g/bgscreen, never a model); the cache's versioned BACKGROUND_EXCLUSION_FILE lists
#: every frame either marked smoke or doubtful (``"frames"``) and, as ``"groups"``, every source video with a frame
#: either marked smoke -- all of its frames are listed too, and a frame of it added to the cache later is excluded by
#: its group.  The generator drops those rows from both splits, for positives and negatives alike (C6), and refuses to
#: load one (:meth:`CompositeGenerator._load_bg`); a cache that holds another version of the file is refused.
BACKGROUND_EXCLUSION_FILE = "background_exclusion_v1.json"
BACKGROUND_EXCLUSION_VERSION = 1


def load_background_exclusion(cache_dir: str | Path) -> tuple[frozenset[str], frozenset[str], dict[str, Any]]:
    """``(frame keys, groups, status)`` of the cache's background exclusion (:data:`BACKGROUND_EXCLUSION_FILE`);
    empty when the cache has none.  Raises when the cache holds another version of it (stale code or cache)."""
    cache_dir = Path(cache_dir)
    path = cache_dir / BACKGROUND_EXCLUSION_FILE
    others = sorted(p.name for p in cache_dir.glob("background_exclusion_v*.json") if p.name != BACKGROUND_EXCLUSION_FILE)
    if not path.is_file():
        if others:
            raise ValueError(f"composite cache {cache_dir} holds {others} but not {BACKGROUND_EXCLUSION_FILE}: the "
                             "generator and the cache's background exclusion are of different versions")
        return frozenset(), frozenset(), {"used": False, "why": "no file"}
    d = json.loads(path.read_text())
    if int(d.get("version", -1)) != BACKGROUND_EXCLUSION_VERSION:
        raise ValueError(f"{path}: version {d.get('version')!r}, the generator reads {BACKGROUND_EXCLUSION_VERSION}")
    keys, groups = frozenset(str(k) for k in d.get("frames", ())), frozenset(str(g) for g in d.get("groups", ()))
    status = {"used": True, "file": BACKGROUND_EXCLUSION_FILE, "version": BACKGROUND_EXCLUSION_VERSION,
              "rule": d.get("rule"), "frames": len(keys), "groups": len(groups),
              "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return keys, groups, status


def _grad_mag(x: np.ndarray, sigma: float) -> np.ndarray:
    """Gradient magnitude of *x* (1 or 3 channels, vector norm) after a Gaussian blur of *sigma* px."""
    g = cv2.GaussianBlur(x, (0, 0), sigma)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    if g.ndim == 3:
        return np.sqrt((gx * gx + gy * gy).sum(axis=2))
    return np.sqrt(gx * gx + gy * gy)


def seen_ratio(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """C3b (round 4e): per pixel, how far the smoke's own edges and structure stand out in the tile.

    *before* / *after* are the camera-domain tiles without / with the smoke (C3's twins, one noise field).
    At each scale ``s`` of :data:`C3B_SCALES` (tile px at 256) the smoke's change ``D`` (CIE L*a*b*, the
    tile with the smoke minus the tile without) is differentiated at ``s`` and scale-normalised (a step of
    height ``h`` scores ``~h``, a ramp over ``W`` px ``~2.5 s h / W``): its boundary and its internal
    structure respond, a uniform tint or a slow density ramp barely does.  It is compared with what a
    viewer sees past: :data:`C3B_FLOOR` plus :data:`C3B_MASKING` x the background's own contrast at that
    scale (local RMS, sigma ``3 s``) -- texture hides a faint edge.  Returns the weighted maximum over the
    scales (:data:`C3B_WEIGHTS`); >= :data:`C3B_TAU` reads as seen."""
    size = before.shape[0]
    sc = size / 256.0
    lb = cv2.cvtColor(before.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    la = cv2.cvtColor(after.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    d = la - lb
    l_b = np.ascontiguousarray(lb[..., 0])
    root = math.sqrt(2.0 * math.pi)
    ratio = np.zeros(d.shape[:2], np.float32)
    for s, wgt in zip(C3B_SCALES, C3B_WEIGHTS):
        s_ = max(0.5, s * sc)
        gd = (s_ * root) * _grad_mag(d, s_)
        gb = (s_ * root) * _grad_mag(l_b, s_)
        masking = np.sqrt(cv2.GaussianBlur(gb * gb, (0, 0), 3.0 * s_))
        np.maximum(ratio, wgt * gd / (C3B_FLOOR + C3B_MASKING * masking), out=ratio)
    return ratio


def seen_smoke(before: np.ndarray, after: np.ndarray, smoke: np.ndarray, *, tau: float | None = None,
               ratio: np.ndarray | None = None) -> np.ndarray:
    """C3b (round 4e): the part of the C3 smoke set (*smoke*) a viewer sees as smoke in the tile alone.

    Evidence is where :func:`seen_ratio` reaches *tau* (:data:`C3B_TAU`) in coherent patches (each at
    least :data:`C3B_EVIDENCE_MIN` of the tile: a speck of noise is no edge).  The seen smoke is the C3 set
    within :data:`C3B_HUG` px of evidence, grown inside the C3 set by up to :data:`C3B_GROW` px (the body
    just inside a visible edge) and, from every evidence patch of at least :data:`C3B_SEED_MIN` of the tile,
    through the dense C3 pixels (Delta E >= :data:`C3B_CORE_DE`) connected to it (the figure behind a seen
    edge); the C3 pixels it encloses are filled (a plume whose outline is seen is seen inside), and specks
    under :data:`VISIBLE_SPECK` dropped.  A uniform tint with no visible edge or
    structure in the tile -- a flat interior, a strip along the tile's border -- is not seen."""
    size = smoke.shape[0]
    sc = size / 256.0
    if not smoke.any():
        return np.zeros(smoke.shape, bool)
    r = seen_ratio(before, after) if ratio is None else ratio
    ev = (r >= (C3B_TAU if tau is None else float(tau))).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(ev, connectivity=8)
    area = st[:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    keep[1:] = area[1:] >= C3B_EVIDENCE_MIN * size * size
    strong = np.zeros(n, bool)
    strong[1:] = area[1:] >= C3B_SEED_MIN * size * size
    ev = keep[lab].astype(np.uint8)
    hug = max(1, int(round(C3B_HUG * sc)))
    k_hug = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * hug + 1,) * 2)
    seen = (cv2.dilate(ev, k_hug) > 0) & smoke
    if not seen.any():
        return seen
    step = max(1, int(round(3 * sc)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * step + 1,) * 2)
    cur = seen.astype(np.uint8)
    sm = smoke.astype(np.uint8)
    for _ in range(int(math.ceil(C3B_GROW * sc / step))):
        cur = cv2.dilate(cur, k) & sm
    # the dense side of a substantial seen edge, as far as it stays dense
    lab_b = cv2.cvtColor(np.clip(before, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    lab_a = cv2.cvtColor(np.clip(after, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    core = (smoke & (np.linalg.norm(lab_a - lab_b, axis=2) >= C3B_CORE_DE)).astype(np.uint8)
    seeds = (cv2.dilate(strong[lab].astype(np.uint8), k_hug) > 0) & core.astype(bool)
    if seeds.any():
        _, lab_c = cv2.connectedComponents(core, connectivity=8)
        hit = np.unique(lab_c[seeds])
        cur |= np.isin(lab_c, hit[hit > 0]).astype(np.uint8)
    # fill: C3 pixels enclosed by the seen smoke (holes not touching the tile's border)
    inv = (1 - cur).astype(np.uint8)
    n_i, lab_i, st_i, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    hs, ws = cur.shape
    for c in range(1, n_i):
        x, y, w_, h_ = st_i[c, :4]
        if x > 0 and y > 0 and x + w_ < ws and y + h_ < hs:
            cur[lab_i == c] = 1
    cur &= sm
    n, lab, st, _ = cv2.connectedComponentsWithStats(cur, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= VISIBLE_SPECK * size * size
    return keep[lab]


def label_tile_seen(before: np.ndarray, after: np.ndarray, alpha: np.ndarray, size: int | None = None,
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Round-4e tile mask (C3b): ``(uint8 mask, C3 smoke, seen smoke, mean Delta E over the C3 smoke)``.

    The C3 smoke set (:func:`label_tile`) is split at tile scale: its part a viewer sees
    (:func:`seen_smoke`) is :data:`MASK_SMOKE`, the rest joins the ignore band (:data:`MASK_IGNORE`: smoke
    that is there but not visible in the tile -- no loss, no metric); 0 elsewhere."""
    mask, smoke, mean_de = label_tile(before, after, alpha, size)
    seen = seen_smoke(before, after, smoke)
    mask[smoke & ~seen] = MASK_IGNORE
    return mask, smoke, seen, mean_de


def seen_quality(seen: np.ndarray) -> dict[str, float]:
    """Area (tile share) and thickness (px: 2 x the largest inscribed radius) of the seen smoke."""
    if not seen.any():
        return {"area": 0.0, "depth": 0.0}
    m = seen.astype(np.uint8)
    return {"area": float(m.mean()), "depth": 2.0 * float(cv2.distanceTransform(m, cv2.DIST_L2, 5).max())}


def lab_colour(l_star: float, a_star: float, b_star: float) -> np.ndarray:
    """BGR float colour (0-255) of a CIE L*a*b* triple (clipped to the sRGB gamut)."""
    lab = np.array([[[l_star, a_star, b_star]]], np.float32)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)[0, 0] * 255.0, 0.0, 255.0).astype(np.float32)


def mean_lab(bgr: np.ndarray, weight: np.ndarray | None = None) -> np.ndarray:
    """(Weighted) mean CIE L*a*b* of a BGR uint8 / float 0-255 array."""
    lab = cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    if weight is None:
        return lab.mean(0)
    w = np.asarray(weight, np.float32).reshape(-1)
    return (lab * w[:, None]).sum(0) / max(float(w.sum()), 1e-6)


def strand_stats(alpha: np.ndarray) -> tuple[float, float]:
    """``(thickness, elongation)`` of an element's dense matte (see :data:`MIN_THICKNESS_RATIO`)."""
    a = np.asarray(alpha, np.float32)
    if a.size:  # fill the pores of textured puffs; separate strands stay separate
        a = cv2.GaussianBlur(a, (0, 0), max(1.0, 0.015 * max(a.shape)))
    peak = float(a.max()) if a.size else 0.0
    m = (a > 0.25 * peak).astype(np.uint8) if peak > 1e-3 else np.zeros(a.shape, np.uint8)
    ys, xs = np.nonzero(m)
    if len(xs) < 50:
        return 0.0, math.inf
    lam = np.clip(np.linalg.eigvalsh(np.cov(np.stack([xs, ys]).astype(np.float64))), 1e-6, None)
    minor, major = 4.0 * math.sqrt(lam[0]), 4.0 * math.sqrt(lam[1])
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    return float(2.0 * dt.max() / max(minor, 1.0)), float(major / max(minor, 1.0))


def thickness_ratio(alpha: np.ndarray) -> float:
    """Thickness part of :func:`strand_stats`."""
    return strand_stats(alpha)[0]


def is_strand(alpha: np.ndarray) -> bool:
    """A wisp / strand element: too thin for its own extent, or a single thin line."""
    thickness, elongation = strand_stats(alpha)
    return thickness < MIN_THICKNESS_RATIO or elongation > MAX_ELONGATION


def body_overlap(alpha: np.ndarray, xy: tuple[int, int], box: Sequence[float]) -> float:
    """Share of a plume's alpha on the vehicle body: inside the box, above its bottom 20%."""
    x0, y0 = xy
    h, w = alpha.shape
    bx, by, bw, bh = box
    bx0, bx1 = int(round(bx)) - x0, int(round(bx + bw)) - x0
    by0, by1 = int(round(by)) - y0, int(round(by + 0.80 * bh)) - y0
    total = float(alpha.sum())
    if total <= 1e-6:
        return 0.0
    sub = alpha[max(0, by0):max(0, min(h, by1)), max(0, bx0):max(0, min(w, bx1))]
    return float(sub.sum()) / total


REVIEW_FILE = "element_review.json"
#: Later by-eye element rejections ``{"rejected": {key: reason}, "method": ...}`` in a derived cache's annotations,
#: merged into its copy of :data:`REVIEW_FILE` by :func:`derive_cache`.
REVIEW_EXTRA_FILE = "element_review_extra.json"


def load_element_review(cache_dir: Path) -> tuple[set[str] | None, dict[str, str]]:
    """By-eye review of the elements: ``(reviewed keys or None, {rejected key: reason})``."""
    path = Path(cache_dir) / REVIEW_FILE
    if not path.is_file():
        return None, {}
    data = json.loads(path.read_text())
    reviewed = data.get("reviewed")  # absent: no review list, only rejections
    return (set(reviewed) if reviewed is not None else None), dict(data.get("rejected", {}))


def _opacity_needed(alpha_unit: np.ndarray, size: int, coverage: float = MIN_LABEL_COVERAGE) -> float:
    """Smallest opacity factor at which :func:`label_from_alpha` covers *coverage* of the tile."""
    peak = float(alpha_unit.max())
    if peak <= 1e-6:
        return math.inf
    field_ = cv2.GaussianBlur(alpha_unit / peak, (0, 0), sigmaX=LABEL_SMOOTH_SIGMA * size / 256.0)
    fpeak = float(field_.max())
    if fpeak <= 1e-6:
        return math.inf
    q = float(np.quantile(field_ / fpeak, 1.0 - coverage))
    return MASK_ALPHA_CUTOFF / (peak * q) if q > 1e-6 else math.inf


def _downscale(img: np.ndarray, max_side: int, interp: int = cv2.INTER_AREA) -> np.ndarray:
    h, w = img.shape[:2]
    s = max_side / float(max(h, w))
    if s >= 1.0:
        return img
    return cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=interp)


def _split_of(namespace: str, group: str, val_fraction: float = VAL_FRACTION, seed: int = SPLIT_SEED) -> str:
    """Seeded, stable group -> split assignment (adding data never moves an existing group)."""
    digest = hashlib.sha256(f"{seed}|{namespace}|{group}".encode()).hexdigest()
    return "val" if int(digest[:8], 16) / 2.0 ** 32 < val_fraction else "train"


def _dhash(alpha: np.ndarray) -> int:
    g = cv2.resize(alpha.astype(np.float32), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _border_taper(h: int, w: int, frac: float = 0.08) -> np.ndarray:
    """1 inside, ramping to 0 over the outer *frac* of each side (no straight cut edges)."""
    ry = max(1.0, frac * h)
    rx = max(1.0, frac * w)
    y = np.minimum(np.arange(h, dtype=np.float32) + 0.5, h - np.arange(h, dtype=np.float32) - 0.5) / ry
    x = np.minimum(np.arange(w, dtype=np.float32) + 0.5, w - np.arange(w, dtype=np.float32) - 0.5) / rx
    return (np.clip(y, 0, 1)[:, None] * np.clip(x, 0, 1)[None, :]).astype(np.float32)


class _LRU:
    def __init__(self, capacity: int) -> None:
        self.capacity = int(capacity)
        self._d: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any, make: Callable[[], Any]) -> Any:
        if key in self._d:
            self._d.move_to_end(key)
            return self._d[key]
        value = make()
        self._d[key] = value
        while len(self._d) > self.capacity:
            self._d.popitem(last=False)
        return value

    def __getstate__(self) -> dict:  # DataLoader workers start with an empty cache
        return {"capacity": self.capacity, "_d": OrderedDict()}


# =========================================================================== #
# Exclusion list
# =========================================================================== #

def url_ids(text: str | None) -> set[str]:
    """Canonical source identifiers found in a URL / id string (YouTube, Pexels, plain URL)."""
    if not text:
        return set()
    text = str(text).strip()
    out = {f"yt:{m}" for m in _YT_RE.findall(text)}
    out |= {f"pexels:{m}" for m in _PEXELS_RE.findall(text)}
    if _BARE_YT_RE.match(text):
        out.add(f"yt:{text}")
    if "://" in text:
        norm = text.split("://", 1)[1].split("#", 1)[0].rstrip("/").lower()
        if norm.startswith("www."):
            norm = norm[4:]
        out.add(f"url:{norm}")
    return out


#: Identity field carried by a manifest row the evaluation-leak audit marked ``"status": "excluded"``.
EXCLUDED_STATUS_FIELD = "manifest-status:excluded"


def _source_token(s: str) -> str:
    """The scrapers' normalisation of an exclusion source id (``scrape/code_smoke/common.py``)."""
    return re.sub(r"^(extra:commons_|extra:|src_)", "", s).lower()


@dataclass(frozen=True)
class ExclusionList:
    """Evaluation media that must never reach training, in three forms.

    * ``sha256`` -- every file listed in ``EXCLUDE.json`` plus
      :data:`finetune_data.NEVER_TRAIN_SHA256`;
    * ``tokens`` -- the evaluation source ids and item ids, normalised as the
      scrapers do (prefix stripped, lower case, >= 7 characters), matched
      against the identity fields of a manifest record (numeric tokens only on
      digit boundaries);
    * ``url_ids`` -- canonical ids (YouTube id, Pexels id, normalised URL) of
      the evaluation clips' source URLs, read from the evaluation corpora's own
      manifests for every listed path.
    """

    sha256: frozenset[str]
    tokens: tuple[str, ...]
    url_ids: frozenset[str]
    paths: frozenset[str]
    provenance: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path, data_root: Path | None = None) -> "ExclusionList":
        path = Path(path)
        data = json.loads(path.read_text())
        shas = set(data.get("sha256", [])) | set(NEVER_TRAIN_SHA256)
        toks = {_source_token(s) for s in list(data.get("sources", [])) + list(data.get("item_ids", []))}
        toks = sorted(t for t in toks if len(t) >= 7)
        paths = {str(p) for p in data.get("paths", [])}
        ids: set[str] = set()
        for url in data.get("urls", []):
            ids |= url_ids(url)
        if data_root is not None:
            ids |= _eval_manifest_url_ids(Path(data_root), paths)
        return cls(frozenset(shas), tuple(toks), frozenset(ids), frozenset(paths),
                   {"path": path.name, "sha256": sha256_file(path), "n_sha256": len(shas), "n_tokens": len(toks),
                    "n_url_ids": len(ids), "n_paths": len(paths)})

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "ExclusionList":
        return cls(frozenset(d["sha256"]), tuple(d["tokens"]), frozenset(d["url_ids"]), frozenset(d.get("paths", [])),
                   dict(d.get("provenance", {})))

    def to_dict(self) -> dict[str, Any]:
        return {"sha256": sorted(self.sha256), "tokens": list(self.tokens), "url_ids": sorted(self.url_ids),
                "paths": sorted(self.paths), "provenance": dict(self.provenance)}

    def union(self, other: "ExclusionList") -> "ExclusionList":
        return ExclusionList(self.sha256 | other.sha256, tuple(sorted(set(self.tokens) | set(other.tokens))),
                             self.url_ids | other.url_ids, self.paths | other.paths,
                             {"merged": [dict(self.provenance), dict(other.provenance)]})

    def hits(self, *, sha256: Iterable[str] = (), fields: Iterable[str] = (), rel: str = "") -> list[str]:
        """Why this item is excluded (empty list: it is not)."""
        why = [f"sha256:{s[:12]}" for s in sha256 if s and s in self.sha256]
        if rel and rel in self.paths:
            why.append(f"path:{rel}")
        values = [str(f) for f in fields if f]
        if EXCLUDED_STATUS_FIELD in values:
            why.append("manifest:status=excluded")
        for v in values:
            for uid in url_ids(v):
                if uid in self.url_ids:
                    why.append(f"url:{uid}")
        hay = " ".join(values).lower()
        for t in self.tokens:
            if t.isdigit():
                if re.search(rf"(?<!\d){t}(?!\d)", hay):
                    why.append(f"source:{t}")
            elif t in hay:
                why.append(f"source:{t}")
        return why


def _eval_manifest_url_ids(data_root: Path, paths: set[str]) -> set[str]:
    """Source-URL ids of the listed evaluation clips, from the evaluation corpora's manifests."""
    names = {Path(p).name for p in paths}
    rows: list[Mapping[str, Any]] = []
    realvid = data_root / "datasets" / "realvid_clips"
    man = realvid / "realvid" / "MANIFEST.json"
    if man.is_file():
        data = json.loads(man.read_text())
        for key in ("clips", "items", "files"):
            if isinstance(data.get(key), list):
                rows += data[key]
        for v in data.values():
            if isinstance(v, list):
                rows += [r for r in v if isinstance(r, dict)]
    for sheet in sorted((realvid / "realvid2" / "sheets").glob("*.jsonl")) if realvid.is_dir() else []:
        for line in sheet.read_text().splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    out: set[str] = set()
    for r in rows:
        name = Path(str(r.get("filename") or r.get("file") or "")).name
        if name and name in names:
            out |= url_ids(r.get("source_url"))
    readme = data_root / "datasets" / "eval_extra" / "README.md"
    if readme.is_file():
        for url in re.findall(r"https?://[^\s|)`]+", readme.read_text()):
            out |= url_ids(url)
    return out


def resolve_exclusion(path: str | Path | None, data_root: Path) -> ExclusionList:
    """Load the exclusion list from *path* or ``$ASG_EXCLUDE_JSON``; refuse to run without one."""
    path = path or os.environ.get(EXCLUDE_ENV)
    if not path:
        raise ContaminationError(
            f"no evaluation exclusion list: pass --exclude <EXCLUDE.json> or set {EXCLUDE_ENV}; "
            "composite data is never built without one")
    if not Path(path).is_file():
        raise FileNotFoundError(f"exclusion list {path} not found")
    return ExclusionList.load(path, data_root)


# =========================================================================== #
# Source inventory
# =========================================================================== #

@dataclass(frozen=True)
class SourceItem:
    """One input file: a background photo, an alpha-ready smoke frame, or a masked smoke image."""

    key: str
    dataset: str
    role: str                     # "background" | "alpha" | "masked"
    path: str
    rel: str                      # relative to the data root
    group: str
    mask_path: str = ""
    mask_decode: str = ""         # "gt0" | "palette" | "gt127"
    fields: tuple[str, ...] = ()  # manifest identity fields (ids, URLs, titles)
    manifest_sha: str = ""


BACKGROUND_DIRS: dict[str, tuple[str, bool]] = {
    "c1_pakistan": ("scraped_cars/c1_pakistan", False),
    "c2_south_asia": ("scraped_cars/c2_south_asia", False),
    "c3_photos": ("scraped_cars/c3_photos", True),
    "c4_generic": ("scraped_cars/c4_generic", True),
    "pk_plate_det": ("pk_plate_det/images", False),
    "plpcd": ("plpcd/images", False),
}
#: Never a background: vehicles already emitting smoke would be labelled clean.
FORBIDDEN_BACKGROUND_DIRS = ("scraped_cars/smoky",)


def _load_manifests(root: Path) -> dict[str, dict[str, Any]]:
    """Every ``*.jsonl`` row directly under *root*, keyed by its ``file`` (relative to *root*)."""
    out: dict[str, dict[str, Any]] = {}
    if not root.is_dir():
        return out
    for man in sorted(root.glob("*.jsonl")):
        for line in man.read_text(errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            f = rec.get("file")
            if f:
                out.setdefault(str(f), rec)
    return out


def current_identity_fields(data_root: Path) -> dict[str, tuple[str, ...]]:
    """Identity fields of every manifest row *now*, keyed by path relative to the data root.

    Scrapers keep appending to their manifests while a long build runs, so a
    file that was clean when it was indexed can be named as an evaluation
    source later; :func:`finalise_cache` and :class:`CompositeGenerator`
    re-check against this, not only against what was recorded at index time.
    """
    out: dict[str, tuple[str, ...]] = {}
    for sub in ("scraped_cars", "scraped_smoke"):
        root = Path(data_root) / "datasets" / sub
        for f, rec in _load_manifests(root).items():
            out[f"datasets/{sub}/{f}"] = _identity_fields(rec)
    # Round 4g P3n: the bgx staging manifest, keyed by the original frame's path (a bgx row's ``src_rel``)
    root = Path(data_root) / BGX_STAGING
    for f, rec in _load_manifests(root).items():
        out[f"{BGX_STAGING}/{f}"] = bgx_identity_fields(rec)
    return out


#: Round 4g P3n: the screened expansion backgrounds (:mod:`.composite_bgx`).  ``bgx`` rows of ``backgrounds.jsonl``
#: are 480-row copies (BGX_FRAMES) of staged frames (BGX_STAGING) a screener marked clean; the cache's
#: BGX_SCREEN_FILE lists them and the generator refuses a bgx row it does not list (:func:`load_bgx_screen`).
BGX_DATASET = "bgx"
BGX_STAGING = "datasets/bg_expand_v1"
BGX_MANIFEST = "manifest_bgx.jsonl"
BGX_FRAMES = "frames_480"
BGX_SCREEN_FILE = "bgx_screen.json"
BGX_SCREEN_SCHEMA = "asg.bgx_screen/1"
#: Identity fields of a bgx manifest row beyond :func:`_identity_fields` (exclusion tokens / URL ids are matched
#: against all of them).
BGX_ID_KEYS = ("source_id", "frame_url", "channel", "channel_id", "provider")


def bgx_identity_fields(rec: Mapping[str, Any] | None) -> tuple[str, ...]:
    """The identity fields of a bgx staging-manifest row: :func:`_identity_fields` plus :data:`BGX_ID_KEYS`."""
    if not rec:
        return ()
    return _identity_fields(rec) + tuple(str(rec[k]) for k in BGX_ID_KEYS if rec.get(k))


def load_bgx_screen(cache_dir: str | Path) -> dict[str, str] | None:
    """Round 4g P3n: ``{bgx row key: original sha256}`` of the frames the bgx screen kept (:data:`BGX_SCREEN_FILE`),
    or ``None`` when the cache has no screen record."""
    path = Path(cache_dir) / BGX_SCREEN_FILE
    if not path.is_file():
        return None
    d = json.loads(path.read_text())
    if d.get("schema") != BGX_SCREEN_SCHEMA:
        raise ValueError(f"{path}: schema {d.get('schema')!r}, the generator reads {BGX_SCREEN_SCHEMA}")
    return {str(k): str(v["src_sha256"]) for k, v in d["kept"].items()}


def bgx_row_problem(r: Mapping[str, Any], screen: Mapping[str, str] | None) -> str | None:
    """Why a ``bgx`` background row may not be used (``None``: it may): no screen record, not kept by the screen,
    or its original is not the screened file."""
    if screen is None:
        return f"{r['key']}: a bgx row in a cache without {BGX_SCREEN_FILE}"
    if r["key"] not in screen:
        return f"{r['key']}: not kept by the bgx screen"
    if str(r.get("src_sha256") or "") != screen[r["key"]]:
        return f"{r['key']}: its original's sha256 is not the screened file's"
    return None


def _identity_fields(rec: Mapping[str, Any] | None) -> tuple[str, ...]:
    if not rec:
        return ()
    keys = ("id", "source_url", "page_url", "from_video", "video_title", "title", "query_source", "file")
    fields = tuple(str(rec[k]) for k in keys if rec.get(k))
    if str(rec.get("status", "")).lower() == "excluded":
        fields += (EXCLUDED_STATUS_FIELD,)   # quarantined by the leak audit
    return fields


def _video_group(stem: str, rec: Mapping[str, Any] | None) -> str:
    if rec:
        fv = rec.get("from_video")
        if fv:
            ids = sorted(i for i in url_ids(str(fv)) if i.startswith("yt:"))
            return ids[0] if ids else str(fv)
        for k in ("source_url", "page_url"):
            if rec.get(k):
                ids = sorted(url_ids(str(rec[k])))
                if ids:
                    return ids[0]
    m = re.match(r"^(?:yt_)?(.+)_\d+$", stem)
    return f"yt:{m.group(1)}" if m else stem


def _background_group(dataset: str, rel: str, rec: Mapping[str, Any] | None) -> str:
    stem = Path(rel).stem
    if dataset in {"c1_pakistan", "c2_south_asia"}:
        return _video_group(stem, rec)
    if dataset == "c4_generic":
        m = re.match(r"^(MVI_\d+)_", stem)
        sub = Path(rel).parent.name
        return f"{sub}:{m.group(1)}" if m else f"{sub}:{stem}"
    if dataset == "pk_plate_det":
        m = re.match(r"^[0-9a-f]{8}-(.+?)(?:_jpg|_JPG|_png)?\.rf\.", Path(rel).name)
        return m.group(1) if m else stem
    return stem


def inventory_backgrounds(data_root: Path) -> list[SourceItem]:
    """Every background photo on disk (``scraped_cars/smoky`` is never one)."""
    base = Path(data_root) / "datasets"
    cars_root = base / "scraped_cars"
    manifests = _load_manifests(cars_root)
    items: list[SourceItem] = []
    forbidden = [(base / d).resolve() for d in FORBIDDEN_BACKGROUND_DIRS]
    for dataset, (sub, recursive) in BACKGROUND_DIRS.items():
        d = base / sub
        if not d.is_dir():
            continue
        files = sorted(d.rglob("*") if recursive else d.glob("*"))
        for p in files:
            if not p.is_file() or p.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            rp = p.resolve()
            if any(str(rp).startswith(str(f) + os.sep) for f in forbidden):
                continue
            rel = str(p.relative_to(data_root))
            rec = manifests.get(str(p.relative_to(cars_root))) if str(rp).startswith(str(cars_root.resolve())) else None
            items.append(SourceItem(
                key=f"{dataset}:{p.relative_to(d)}", dataset=dataset, role="background", path=str(p), rel=rel,
                group=f"bg:{dataset}:{_background_group(dataset, str(p.relative_to(d)), rec)}",
                fields=_identity_fields(rec) + (p.name,), manifest_sha=str((rec or {}).get("sha256") or "")))
    return items


def _smoke5k_group(stem: str) -> str:
    s = re.sub(r"^(train|test)_", "", stem)
    m = re.match(r"^(\d{6,})_", s)
    return m.group(1) if m else s


def inventory_smoke(data_root: Path, *, datasets: Iterable[str] | None = None) -> tuple[list[SourceItem], Counter]:
    """Every smoke source on disk, and what was skipped (synthetic / unpaired).

    ``s2`` (vehicle exhaust without masks) is not used.  SMOKE5K's synthetic
    composites are skipped by name and by manifest note: real smoke only.
    PoVSSeg is deliberately **not** a source: it stays an independent
    benchmark (``eval_povsseg``), so none of its plumes may be pasted.
    ``roboflow_smoke`` is **not** a source either: the evaluation-leak audit
    found hundreds of its files to be augmented frames of evaluation clips,
    so the whole set is treated as contaminated.  Only
    ``scraped_smoke/s1_alpha_ready`` and ``scraped_smoke/s3_masked/*`` are read.
    """
    base = Path(data_root) / "datasets"
    wanted = set(datasets) if datasets else None
    skipped: Counter = Counter()
    items: list[SourceItem] = []
    smoke_root = base / "scraped_smoke"
    manifests = _load_manifests(smoke_root)

    def want(name: str) -> bool:
        return wanted is None or name in wanted

    s1 = smoke_root / "s1_alpha_ready"
    if s1.is_dir() and want("s1_alpha_ready"):
        for p in sorted(s1.iterdir()):
            if p.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            rec = manifests.get(f"s1_alpha_ready/{p.name}")
            if rec is not None and rec.get("smoke_in_title") is False:
                # The scrape selected by query only; a title that never mentions
                # smoke is the cheapest available precision prior (scraped_smoke/README.md).
                skipped["s1_alpha_ready:smoke_not_in_title"] += 1
                continue
            items.append(SourceItem(
                key=f"s1_alpha_ready:{p.name}", dataset="s1_alpha_ready", role="alpha", path=str(p),
                rel=str(p.relative_to(data_root)), group=f"smoke:s1:{_video_group(p.stem, rec)}",
                fields=_identity_fields(rec) + (p.name,), manifest_sha=str((rec or {}).get("sha256") or "")))
    s3 = smoke_root / "s3_masked"
    for ds_dir in sorted(s3.iterdir()) if s3.is_dir() else []:
        if not ds_dir.is_dir() or not want(ds_dir.name):
            continue
        img_dir, mask_dir = ds_dir / "img", ds_dir / "mask"
        for p in sorted(img_dir.glob("*")) if img_dir.is_dir() else []:
            if p.suffix.lower() not in _IMAGE_SUFFIXES:
                continue
            rec = manifests.get(f"s3_masked/{ds_dir.name}/img/{p.name}")
            note = str((rec or {}).get("note") or "").lower()
            if "synthetic" in note or (ds_dir.name == "SMOKE5K" and _SMOKE5K_SYNTHETIC_RE.match(p.stem)):
                skipped[f"{ds_dir.name}:synthetic_excluded"] += 1
                continue
            mask = mask_dir / f"{p.stem}.png"
            if rec and rec.get("mask_file"):
                mask = smoke_root / str(rec["mask_file"])
            if not mask.is_file():
                skipped[f"{ds_dir.name}:no_mask"] += 1
                continue
            if ds_dir.name == "IJmond":
                grp = p.stem.split("_frame_")[0]
            elif ds_dir.name == "SMOKE5K":
                grp = _smoke5k_group(p.stem)
            else:
                grp = p.stem
            items.append(SourceItem(
                key=f"{ds_dir.name}:{p.name}", dataset=ds_dir.name, role="masked", path=str(p),
                rel=str(p.relative_to(data_root)), group=f"smoke:{ds_dir.name}:{grp}", mask_path=str(mask),
                mask_decode="gt0", fields=_identity_fields(rec) + (p.name,),
                manifest_sha=str((rec or {}).get("sha256") or "")))
    return items, skipped


class _HashCache:
    """sha256 per file, cached by (path, size, mtime) in ``hashes.json``."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self.data: dict[str, list] = {}
        if path is not None and path.is_file():
            try:
                self.data = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                self.data = {}
        self.dirty = False

    def sha(self, file: str) -> str:
        st = os.stat(file)
        hit = self.data.get(file)
        if hit and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
            return str(hit[2])
        digest = sha256_file(Path(file))
        self.data[file] = [st.st_size, st.st_mtime_ns, digest]
        self.dirty = True
        return digest

    def save(self) -> None:
        if self.path is not None and self.dirty:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data))
            tmp.replace(self.path)
            self.dirty = False


def enforce_exclusion(items: Sequence[SourceItem], exclusion: ExclusionList, hashes: _HashCache,
                      mask_too: bool = True) -> dict[str, str]:
    """sha256 of every item; raises :class:`ContaminationError` naming every excluded one."""
    shas: dict[str, str] = {}
    bad: list[str] = []
    for it in items:
        sha = hashes.sha(it.path)
        shas[it.key] = sha
        cand = [sha, it.manifest_sha]
        if mask_too and it.mask_path:
            cand.append(hashes.sha(it.mask_path))
        why = exclusion.hits(sha256=cand, fields=it.fields, rel=it.rel)
        if why:
            bad.append(f"{it.key} ({', '.join(sorted(set(why)))})")
    if bad:
        raise ContaminationError(f"{len(bad)} source file(s) are on the evaluation exclusion list: {bad[:20]}")
    return shas


# =========================================================================== #
# Smoke matte extraction
# =========================================================================== #

@dataclass
class Matte:
    """One extracted smoke element: straight (unpremultiplied) sRGB colour + alpha."""

    alpha: np.ndarray    # float32 [0, 1]
    colour: np.ndarray   # float32 sRGB BGR 0-255
    stats: dict[str, Any]


def _dominant_colour(px: np.ndarray) -> np.ndarray:
    """Median colour of the most populated luminance mode of *px* ((n, 3) float)."""
    lum = luma(px.reshape(-1, 1, 3)).reshape(-1)
    hist, edges = np.histogram(lum, bins=32, range=(0, 256))
    centre = 0.5 * (edges[int(np.argmax(hist))] + edges[int(np.argmax(hist)) + 1])
    sel = np.abs(lum - centre) <= 12.0
    return np.median(px[sel], axis=0).astype(np.float32)


def _at_256(alpha: np.ndarray) -> np.ndarray:
    """The matte at the 256 px scale texture/edge checks are calibrated at (elements are pasted at ~50-500 px)."""
    a = alpha.astype(np.float32)
    s = 256.0 / max(a.shape)
    size = (max(2, int(round(a.shape[1] * s))), max(2, int(round(a.shape[0] * s))))
    return cv2.resize(a, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)


def _sharp_fraction(alpha: np.ndarray) -> float:
    """Share of alpha-edge pixels that are hard edges (text, objects, leaked background), at 256 px."""
    a = cv2.GaussianBlur(_at_256(alpha), (0, 0), 0.7)
    gx = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    g = np.sqrt(gx * gx + gy * gy)
    edge = int((g > 0.02).sum())
    if edge < 50:
        return 0.0
    return float((g > SHARP_GRAD).sum()) / edge


def _saturation(colour: np.ndarray, alpha: np.ndarray) -> tuple[float, float]:
    """Alpha-weighted mean and 90th percentile of the smoke colour's HSV saturation (where alpha >= 0.15)."""
    c = np.clip(colour, 0, 255)
    mx, mn = c.max(axis=-1), c.min(axis=-1)
    sat = (mx - mn) / np.maximum(mx, 8.0)
    sel = alpha >= 0.15
    if int(sel.sum()) < 20:
        sel = alpha >= 0.05
    if int(sel.sum()) < 20:
        return 0.0, 0.0
    w = alpha[sel]
    return float((sat[sel] * w).sum() / max(float(w.sum()), 1e-6)), float(np.percentile(sat[sel], 90))


def _hf_ratio(alpha: np.ndarray) -> float:
    """Fine-texture energy of an alpha matte at 256 px: smoke is soft, objects and text are not."""
    a = _at_256(alpha)
    lap = np.abs(cv2.Laplacian(a, cv2.CV_32F, ksize=3))
    sel = a > 0.05
    if int(sel.sum()) < 50:
        return 0.0
    return float(lap[sel].mean() / max(float(a[sel].mean()), 1e-3))


def smoke_kind(colour_bgr: Sequence[float]) -> str:
    """``black`` / ``white`` / ``blue`` / ``grey`` from a mean smoke colour (sRGB BGR)."""
    b, g, r = (float(v) for v in colour_bgr)
    lum = 0.114 * b + 0.587 * g + 0.299 * r
    if lum < 75:
        return "black"
    if b - r > 10:
        return "blue"
    if lum > 170:
        return "white"
    return "grey"


def light_alpha_factor(a: np.ndarray, cap: float = LIGHT_ALPHA_P95_MAX) -> float:
    """Optical-depth factor ``f <= 1`` that brings the alpha p95 over the plume (alpha >=
    :data:`LABEL_MIN_ALPHA`) down to *cap* (``1 - (1 - alpha) ** f``); 1.0 when it is already there."""
    on = a[a >= LABEL_MIN_ALPHA]
    if on.size == 0:
        return 1.0
    p95 = float(np.quantile(on, 0.95))
    if p95 <= cap:
        return 1.0
    return float(math.log1p(-cap) / math.log1p(-min(p95, 0.999)))


def _colour_field(lin: np.ndarray, alpha: np.ndarray, b_lin: np.ndarray, c_lin: np.ndarray) -> np.ndarray:
    """De-premultiplied smoke colour (sRGB float), flat estimate where alpha is too thin to invert."""
    a = alpha[..., None]
    cpx = np.clip(b_lin + (lin - b_lin) / np.maximum(a, 0.05), 0.0, 1.0)
    hi = alpha >= 0.5
    flat = np.median(cpx[hi], axis=0) if int(hi.sum()) > 20 else np.asarray(c_lin, np.float32).reshape(3)
    w = np.clip((alpha - 0.15) / 0.25, 0.0, 1.0)[..., None]
    field_ = w * cpx + (1.0 - w) * flat.reshape(1, 1, 3)
    field_ = cv2.GaussianBlur(field_.astype(np.float32), (0, 0), 1.5)
    return to_srgb(field_)


def structure_stats(alpha: np.ndarray, colour: np.ndarray) -> dict[str, float]:
    """Straight-edge and interior-edge measures of an element rendered on black, at 256 px.

    Smoke has no straight edges and little sharp structure inside its body;
    poles, bodywork, window frames, lane markings and terrain lines leaking
    into a matte do.  ``line_frac``: the longest Hough segment over 256;
    ``interior_edges``: Canny edge density where the matte is dense.
    """
    a = _at_256(alpha)
    c = cv2.resize(colour.astype(np.float32), (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    rendered = np.clip(a * luma(c), 0, 255).astype(np.uint8)
    edges = cv2.Canny(cv2.GaussianBlur(rendered, (3, 3), 0), 40, 110)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=25, minLineLength=24, maxLineGap=3)
    longest = 0.0
    if lines is not None:
        seg = lines.reshape(-1, 4).astype(np.float32)
        longest = float(np.sqrt((seg[:, 2] - seg[:, 0]) ** 2 + (seg[:, 3] - seg[:, 1]) ** 2).max())
    body = cv2.erode((a > 0.5).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    interior = float((edges[body] > 0).mean()) if int(body.sum()) >= 50 else 0.0
    return {"line_frac": round(longest / 256.0, 4), "interior_edges": round(interior, 4)}


class MattingUnavailable(RuntimeError):
    """pymatting is not installed: masked sources need the extraction venv."""


def matting_extent(img_bgr: np.ndarray, mask: np.ndarray, r: int, max_side: int = 256) -> np.ndarray:
    """Closed-form matte (Levin et al., via pymatting) of a masked smoke region: its *extent*.

    Trimap from the mask: the eroded mask is probable foreground, outside the
    dilated mask is background, the band between is unknown.  For translucent
    smoke the matte comes out near-binary (the solver explains the core as an
    opaque foreground), so it is used for where the smoke is and where its
    boundary falls along image colour edges -- not for how dense it is.
    """
    try:
        from pymatting import estimate_alpha_cf  # noqa: PLC0415
    except ImportError as exc:  # pragma: no cover - depends on the venv
        raise MattingUnavailable("masked smoke sources need pymatting: run `build` from the extraction venv") from exc
    h, w = mask.shape
    s = min(1.0, max_side / float(max(h, w)))
    size = (max(8, int(round(w * s))), max(8, int(round(h * s))))
    small = cv2.resize(img_bgr, size, interpolation=cv2.INTER_AREA)
    m = cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST)
    rs = max(2, int(round(r * s)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rs + 1, 2 * rs + 1))
    fg = cv2.erode(m, ker).astype(bool)
    if int(fg.sum()) < 10:
        fg = cv2.erode(m, np.ones((3, 3), np.uint8)).astype(bool)
    bg = ~cv2.dilate(m, ker).astype(bool)
    tri = np.full(m.shape, 0.5, np.float64)
    tri[bg], tri[fg] = 0.0, 1.0
    if not fg.any() or not bg.any():
        return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(1.0, r / 2.0))
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float64) / 255.0
    a = np.clip(estimate_alpha_cf(rgb, tri), 0.0, 1.0).astype(np.float32)
    return np.clip(cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)


def _fade_cut_sides(a: np.ndarray, sides: Sequence[str], frac: float = 0.20) -> np.ndarray:
    """Fade the element out towards the sides where the source frame cut it off."""
    h, w = a.shape
    out = a.copy()
    for side in sides:
        n = max(2, int(round(frac * (w if side in {"left", "right"} else h))))
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, n, dtype=np.float32))
        if side == "left":
            out[:, :n] *= ramp[None, :]
        elif side == "right":
            out[:, -n:] *= ramp[::-1][None, :]
        elif side == "top":
            out[:n, :] *= ramp[:, None]
        else:
            out[-n:, :] *= ramp[::-1][:, None]
    return out


def _finalise(alpha: np.ndarray, colour: np.ndarray, stats: dict[str, Any],
              offset: tuple[int, int] = (0, 0), frame_hw: tuple[int, int] | None = None,
              ) -> tuple[Matte | None, str]:
    """Crop to the alpha bbox, run the per-element checks, cap the size.

    ``stats["src_box"]`` is the element's ``[x, y, w, h]`` in the (downscaled)
    source frame, ``stats["src_scale"]`` that frame's scale.
    """
    ys, xs = np.nonzero(alpha > 0.02)
    if len(xs) == 0:
        return None, "empty"
    pad = 3
    y0, y1 = max(0, ys.min() - pad), min(alpha.shape[0], ys.max() + pad + 1)
    x0, x1 = max(0, xs.min() - pad), min(alpha.shape[1], xs.max() + pad + 1)
    a, c = alpha[y0:y1, x0:x1], colour[y0:y1, x0:x1]
    fx0, fy0 = int(offset[0] + x0), int(offset[1] + y0)
    stats = {**stats, "src_box": [fx0, fy0, int(x1 - x0), int(y1 - y0)]}
    if frame_hw is not None:
        fh, fw = frame_hw
        edges = {"left": (fx0 <= 2, a[:, :2]), "right": (fx0 + a.shape[1] >= fw - 2, a[:, -2:]),
                 "top": (fy0 <= 2, a[:2, :]), "bottom": (fy0 + a.shape[0] >= fh - 2, a[-2:, :])}
        cut = [k for k, (touch, strip) in edges.items() if touch and float(strip.mean()) > 0.05]
        if cut:
            a = _fade_cut_sides(a, cut)
            stats["cut_sides"] = cut
    if min(a.shape) < ELEMENT_MIN_SIDE or float((a > 0.1).sum()) < 150:
        return None, "too_small"
    sharp = _sharp_fraction(a)
    sat, sat90 = _saturation(c, a)
    hf = _hf_ratio(a)
    support = a > 0.1
    solid = float((a[support] >= 0.95).mean()) if support.any() else 0.0
    stats = {**stats, "sharp_frac": round(sharp, 4), "saturation": round(sat, 4), "saturation_p90": round(sat90, 4),
             "hf_ratio": round(hf, 4), "solid_frac": round(solid, 4), **structure_stats(a, c)}
    if solid > MAX_SOLID_FRACTION:
        return Matte(a, c, stats), "solid_shape"
    if stats["line_frac"] > MAX_LINE_FRACTION:
        return Matte(a, c, stats), "straight_edges"
    if stats["interior_edges"] > MAX_INTERIOR_EDGES:
        return Matte(a, c, stats), "interior_edges"
    if sharp > MAX_SHARP_FRACTION:
        return Matte(a, c, stats), "hard_edges"
    if hf > MAX_HF_RATIO:
        return Matte(a, c, stats), "fine_texture"
    if sat > MAX_SATURATION or sat90 > MAX_SATURATION_P90:
        return Matte(a, c, stats), "coloured"
    s = ELEMENT_MAX_SIDE / float(max(a.shape))
    if s < 1.0:
        size = (max(1, int(round(a.shape[1] * s))), max(1, int(round(a.shape[0] * s))))
        a = cv2.resize(a, size, interpolation=cv2.INTER_AREA)
        c = cv2.resize(c, size, interpolation=cv2.INTER_AREA)
    wsum = float(a.sum())
    mean_c = (c * a[..., None]).reshape(-1, 3).sum(0) / max(wsum, 1e-6)
    inner = a > 0.05
    stats.update({
        "w": int(a.shape[1]), "h": int(a.shape[0]),
        "coverage": round(float((a > 0.1).mean()), 4),
        "mean_alpha": round(float(a[inner].mean()) if inner.any() else 0.0, 4),
        "p90_alpha": round(float(np.percentile(a[inner], 90)) if inner.any() else 0.0, 4),
        "colour_bgr": [round(float(v), 1) for v in mean_c],
        "kind": smoke_kind(mean_c),
    })
    return Matte(a.astype(np.float32), c.astype(np.float32), stats), ""


def _components(alpha: np.ndarray, colour: np.ndarray, stats: dict[str, Any], max_elements: int = 2,
                ) -> tuple[list[Matte], list[tuple[str, dict]]]:
    h, w = alpha.shape
    comp = cv2.morphologyEx((alpha > 0.06).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, labels, st, _ = cv2.connectedComponentsWithStats(comp, connectivity=8)
    order = sorted(range(1, n), key=lambda i: -float(alpha[labels == i].sum()))
    min_area = max(400.0, MIN_COVERAGE * h * w)
    mattes: list[Matte] = []
    rejects: list[tuple[str, dict]] = []
    for i in order[: max_elements + 2]:
        if st[i, cv2.CC_STAT_AREA] < min_area or len(mattes) >= max_elements:
            continue
        keep = cv2.dilate((labels == i).astype(np.uint8), np.ones((15, 15), np.uint8)).astype(np.float32)
        keep = cv2.GaussianBlur(keep, (0, 0), 4.0)
        matte, why = _finalise(alpha * np.clip(keep * 1.5, 0, 1), colour, dict(stats), frame_hw=(h, w))
        if why:
            rejects.append((why, matte.stats if matte else dict(stats)))
        else:
            mattes.append(matte)
    if not mattes and not rejects:
        rejects.append(("too_small", dict(stats)))
    return mattes, rejects


def _background_field(f: np.ndarray, bg: np.ndarray, b_col: np.ndarray) -> np.ndarray:
    """Smooth background colour field (normalised convolution of background pixels at 256 px).

    Plain backdrops still have vignetting and gentle gradients; a single
    background colour turns them into broad, faint alpha slabs.
    """
    h, w = f.shape[:2]
    s = 256.0 / max(h, w)
    size = (max(8, int(round(w * s))), max(8, int(round(h * s))))
    fs = cv2.resize(f, size, interpolation=cv2.INTER_AREA)
    ms = cv2.resize(bg.astype(np.float32), size, interpolation=cv2.INTER_AREA)
    sigma = 0.06 * 256.0
    num = cv2.GaussianBlur(fs * ms[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(ms, (0, 0), sigma)
    wgt = np.clip(den / 0.3, 0.0, 1.0)[..., None]
    field_ = wgt * (num / np.maximum(den, 1e-3)[..., None]) + (1.0 - wgt) * b_col.reshape(1, 1, 3)
    return cv2.resize(field_.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)


#: An overlay map covering more of the frame than this is not a watermark (it
#: is a steady plume); it is discarded rather than inpainted away.
MAX_OVERLAY_SHARE = 0.08


def static_overlay(paths: Sequence[str], width: int = 320) -> np.ndarray | None:
    """Burnt-in overlays (watermarks, logos, corner marks) of one video's frames.

    A watermark is foreground in (nearly) every frame, *constant* in value and
    *edged* (text strokes, logo outlines).  A steady plume is also foreground in
    every frame -- it is emitted from the same place -- but its values churn
    and it has no crisp edges, so all three conditions are required: foreground
    in >= :data:`STATIC_OVERLAY_SHARE` of frames, temporal luminance std < 8,
    within 2 px of an edge of the median frame.  Returns a 0/1 float map
    (``width`` wide), or ``None`` with < 4 frames of one size or when the map
    covers more than :data:`MAX_OVERLAY_SHARE` of the frame.
    """
    maps, lums = [], []
    shape = None
    for p in paths:
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        if shape is None:
            shape = (h, w)
        if (h, w) != shape:
            continue
        small = cv2.resize(img, (width, max(8, int(round(h * width / w)))), interpolation=cv2.INTER_AREA).astype(np.float32)
        rw = max(2, int(0.03 * min(small.shape[:2])))
        ring = np.zeros(small.shape[:2], bool)
        ring[:rw], ring[-rw:], ring[:, :rw], ring[:, -rw:] = True, True, True, True
        b = _dominant_colour(small[ring])
        maps.append(np.linalg.norm(small - b, axis=2) > 12.0)
        lums.append(luma(small))
    if len(maps) < 4:
        return None
    share = np.mean(maps, axis=0)
    stack = np.stack(lums)
    steady = stack.std(axis=0) < 8.0
    median = np.clip(np.median(stack, axis=0), 0, 255).astype(np.uint8)
    edged = cv2.dilate(cv2.Canny(median, 30, 90), np.ones((5, 5), np.uint8)) > 0
    static = (share >= STATIC_OVERLAY_SHARE) & steady & edged
    if float(static.mean()) > MAX_OVERLAY_SHARE:
        return None
    return static.astype(np.float32)


def extract_alpha_ready(img: np.ndarray, overlay: np.ndarray | None = None,
                        ) -> tuple[list[Matte], list[tuple[str, dict]]]:
    """Smoke filmed on a plain background -> elements, by difference matting.

    The background colour is the dominant colour of the frame's border ring;
    the frame is rejected unless that background is plain (most of the ring
    matches it, little colour spread, little texture).  Smoke colour ``C`` is
    the dense core (the 0.5% of foreground pixels furthest from the
    background, in linear light); alpha is the projection of ``I - B`` on
    ``C - B`` with the background's own 98th-percentile response as the black
    point -- for a black background this is exactly normalised luminance with a
    robust black point and a dense-core white point, for a white background it
    is the darkening, and a chroma-key background works the same way.
    """
    src_h = img.shape[0]
    img = _downscale(img, MATTE_MAX_SIDE)
    h, w = img.shape[:2]
    base: dict[str, Any] = {"method": "alpha_ready", "src_scale": round(h / float(src_h), 5)}
    if min(h, w) < 48:
        return [], [("too_small", base)]
    f = img.astype(np.float32)
    rw = max(2, int(round(0.03 * min(h, w))))
    ring = np.zeros((h, w), bool)
    ring[:rw], ring[-rw:], ring[:, :rw], ring[:, -rw:] = True, True, True, True
    b_col = _dominant_colour(f[ring])
    static = np.zeros((h, w), np.float32)
    if overlay is not None:
        static = cv2.resize((overlay >= STATIC_OVERLAY_SHARE).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        k = max(3, int(0.012 * w) | 1)
        static = np.clip(cv2.GaussianBlur(cv2.dilate(static, np.ones((k, k), np.uint8)), (0, 0), k / 3.0) * 1.5, 0, 1)
        base["static_overlay_frac"] = round(float((static > 0.5).mean()), 4)
    bg = (np.linalg.norm(f - b_col, axis=2) <= BG_COLOUR_TOL) & (static < 0.5)
    b_field = _background_field(f, bg, b_col)
    resid = f - b_field
    bg = (np.linalg.norm(resid, axis=2) <= BG_COLOUR_TOL) & (static < 0.5)
    ring_bg = bg[ring]
    lap = np.abs(cv2.Laplacian(cv2.GaussianBlur(luma(resid), (0, 0), 1.0), cv2.CV_32F))
    inner = cv2.erode(bg.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    bg_lum = float(luma(b_col.reshape(1, 1, 3))[0, 0])
    base.update({
        "bg_bgr": [round(float(v), 1) for v in b_col], "bg_luma": round(bg_lum, 1),
        "ring_bg_frac": round(float(ring_bg.mean()), 3),
        "bg_std": round(float(resid[ring][ring_bg].std(axis=0).mean()) if ring_bg.sum() > 10 else 99.0, 2),
        "bg_laplacian": round(float(lap[inner].mean()) if inner.sum() > 100 else 0.0, 2),
    })
    base["polarity"] = "dark_bg" if bg_lum < 90 else ("bright_bg" if bg_lum > 165 else "chroma_bg")
    if base["ring_bg_frac"] < RING_PLAIN_MIN:
        return [], [("background_not_plain", base)]
    if base["bg_std"] > BG_MAX_STD or base["bg_laplacian"] > BG_MAX_LAPLACIAN:
        return [], [("background_not_plain", base)]
    fg = ~bg & (static < 0.5)
    if float(fg.mean()) < MIN_COVERAGE:
        return [], [("no_smoke", base)]
    lin = to_linear(img)
    b_lin = to_linear(b_field)
    d = lin - b_lin
    dn = np.linalg.norm(d, axis=2)
    thr = float(np.quantile(dn[fg], 0.995))
    core = fg & (dn >= thr)
    c_lin = np.median(lin[core], axis=0)
    contrast = float(np.linalg.norm(to_srgb(c_lin) - b_col))
    base["contrast"] = round(contrast, 1)
    if contrast < MIN_CORE_CONTRAST_ALPHA:
        return [], [("low_contrast", base)]
    cb = c_lin.reshape(1, 1, 3) - b_lin
    proj = (d * cb).sum(axis=2) / np.maximum((cb * cb).sum(axis=2), 1e-4)
    t0 = float(np.clip(np.quantile(proj[bg], 0.98), 0.02, 0.5))
    alpha = np.clip((proj - t0) / max(1.0 - t0, 1e-3), 0.0, 1.0).astype(np.float32)
    # Second pass.  Gamma makes the sRGB background tolerance asymmetric: on a
    # white backdrop, black smoke up to alpha ~0.15 still looks "background"
    # and drags the background field down under the plume.  Rebuild the field
    # from pixels the first estimate calls clear, then re-project.
    clear = bg & (cv2.dilate(alpha, np.ones((15, 15), np.uint8)) < 0.005)
    if int(clear.sum()) > 0.2 * int(bg.sum()):
        b_field = _background_field(f, clear, b_col)
        b_lin = to_linear(b_field)
        d = lin - b_lin
        cb = c_lin.reshape(1, 1, 3) - b_lin
        proj = (d * cb).sum(axis=2) / np.maximum((cb * cb).sum(axis=2), 1e-4)
        t0 = float(np.clip(np.quantile(proj[clear], 0.98), 0.02, 0.5))
        alpha = np.clip((proj - t0) / max(1.0 - t0, 1e-3), 0.0, 1.0).astype(np.float32)
    sides = [alpha[:2].reshape(-1), alpha[-2:].reshape(-1), alpha[:, :2].reshape(-1), alpha[:, -2:].reshape(-1)]
    cut = sum(float((s > 0.15).mean()) > 0.2 for s in sides)
    cov = float((alpha > 0.1).mean())
    base.update({"sides_cut": int(cut), "frame_coverage": round(cov, 4)})
    if cut > MAX_SIDES_CUT:
        return [], [("cut_off", base)]
    if cov > MAX_COVERAGE:
        return [], [("fills_frame", base)]
    alpha = alpha * _border_taper(h, w, 0.03)
    colour = _colour_field(lin, alpha, b_lin, c_lin)
    hole = (static > 0.3).astype(np.uint8)
    if hole.any():
        # Fill the overlay's footprint from the surrounding smoke instead of
        # cutting a hard-edged hole in it.
        a8 = cv2.inpaint(np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint8), hole, 5, cv2.INPAINT_TELEA)
        c8 = cv2.inpaint(np.clip(colour + 0.5, 0, 255).astype(np.uint8), hole, 5, cv2.INPAINT_TELEA)
        alpha, colour = a8.astype(np.float32) / 255.0, c8.astype(np.float32)
    return _components(alpha, colour, base)


def _inpaint_background(img: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Background behind *region* by Telea inpainting at <= 320 px, smoothed (sRGB float)."""
    h, w = img.shape[:2]
    s = min(1.0, 320.0 / max(h, w))
    small = cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    ms = cv2.resize(region.astype(np.uint8), (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST)
    ms = cv2.dilate(ms, np.ones((3, 3), np.uint8))
    filled = cv2.inpaint(small, ms * 255, 3, cv2.INPAINT_TELEA)
    big = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    big = cv2.GaussianBlur(big, (0, 0), max(1.0, 1.0 / s))
    return np.where(region[..., None], big, img.astype(np.float32))


def extract_masked(img: np.ndarray, mask: np.ndarray, max_elements: int = 3, dense: np.ndarray | None = None,
                   ) -> tuple[list[Matte], list[tuple[str, dict]]]:
    """Real smoke with a binary mask -> elements: matting for extent, translucency for density.

    Per mask component: the smoke's *extent* is a closed-form matte from a
    mask trimap (:func:`matting_extent`).  Its *density* cannot come from that
    matte -- smoke is translucent, and a matting solver with an opaque-core
    trimap returns ~1 inside the mask, so its foreground estimate is just the
    pixels behind the smoke (measured: opaque patches of sky, terrain and
    chimneys).  Density is therefore the translucency projection: the
    background ``B`` behind the (dilated) mask is inpainted, the smoke colour
    ``C`` is the median of the dense core (the 15% of eroded-mask pixels
    furthest from ``B``), alpha is the projection of ``I - B`` on ``C - B``,
    times the extent, and the colour is de-premultiplied against ``B``.  Elements whose alpha is implausible -- mostly saturated (an opaque
    object, or a mask over the wrong thing) or mostly near zero (the mask does
    not follow visible smoke) -- are rejected.

    *dense* (optional): an opacity-graded mask's high-opacity part (IJmond's
    255 vs 155).  The dense core and the alpha normalisation are then taken
    from it, so semi-transparent smoke stays semi-transparent.
    """
    src_h = img.shape[0]
    img = _downscale(img, MATTE_MAX_SIDE)
    h, w = img.shape[:2]
    if mask.shape[:2] != (h, w):
        mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= 0.5
    mask = mask.astype(bool)
    if dense is not None:
        if dense.shape[:2] != (h, w):
            dense = cv2.resize(dense.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) >= 0.5
        dense = dense.astype(bool) & mask
    base: dict[str, Any] = {"method": "masked", "polarity": "masked", "mask_frac": round(float(mask.mean()), 5),
                            "src_scale": round(h / float(src_h), 5)}
    if base["mask_frac"] > MASK_MAX_FRAC:
        return [], [("mask_too_large", base)]
    if int(mask.sum()) < MASK_MIN_PX:
        return [], [("mask_too_small", base)]
    lin_full = to_linear(img)
    n, labels, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(mask.astype(np.uint8), np.ones((7, 7), np.uint8)),
                                                        connectivity=8)
    order = sorted(range(1, n), key=lambda i: -int(st[i, cv2.CC_STAT_AREA]))
    mattes: list[Matte] = []
    rejects: list[tuple[str, dict]] = []
    for i in order:
        if len(mattes) >= max_elements:
            break
        cm_full = (labels == i) & mask
        area = int(cm_full.sum())
        if area < MASK_MIN_PX:
            continue
        x, y, bw, bh = (int(v) for v in st[i, :4])
        r = int(np.clip(0.12 * math.sqrt(area), 4, 40))
        pad = 3 * r + int(0.1 * max(bw, bh))
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
        win_img = img[y0:y1, x0:x1]
        cm = cm_full[y0:y1, x0:x1]
        md = cv2.dilate(mask[y0:y1, x0:x1].astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))).astype(bool)
        b_srgb = _inpaint_background(win_img, md)
        b_lin = to_linear(b_srgb)
        lin = lin_full[y0:y1, x0:x1]
        d = lin - b_lin
        dn = np.linalg.norm(d, axis=2)
        core_region = cv2.erode(cm.astype(np.uint8), np.ones((max(1, r // 2) * 2 + 1,) * 2, np.uint8)).astype(bool)
        cd = dense[y0:y1, x0:x1] & cm if dense is not None else None
        if cd is not None and int((core_region & cd).sum()) >= 20:
            core_region = core_region & cd
        if int(core_region.sum()) < 20:
            core_region = cm
        thr = float(np.quantile(dn[core_region], 0.85))
        core = core_region & (dn >= thr)
        c_lin = np.median(lin[core], axis=0)
        b_med = np.median(b_srgb[cm], axis=0)
        stats = {**base, "component_px": area, "contrast": round(float(np.linalg.norm(to_srgb(c_lin) - b_med)), 1),
                 "bg_luma": round(float(luma(b_med.reshape(1, 1, 3))[0, 0]), 1)}
        if stats["contrast"] < MIN_CORE_CONTRAST_MASKED:
            rejects.append(("low_contrast", stats))
            continue
        cb = c_lin.reshape(1, 1, 3) - b_lin
        n2 = np.maximum((cb * cb).sum(axis=2), 1e-3)
        proj = (d * cb).sum(axis=2) / n2
        # Extent from a closed-form matte of the window (boundary along image
        # colour edges); density from the translucency projection.
        feather = matting_extent(win_img, mask[y0:y1, x0:x1], r) * md
        alpha = np.clip(proj, 0.0, 1.0).astype(np.float32)
        raw_sharp = _sharp_fraction(alpha * (feather > 0.5))
        # The inpainted background cannot reproduce fine background texture
        # (gravel, foliage); that residual is not smoke.  Smoke is smooth at
        # this scale, so a light blur removes the leak without changing it.
        alpha = cv2.GaussianBlur(alpha, (0, 0), max(1.0, 0.005 * max(alpha.shape))) * feather
        inside = alpha[cm]
        stats.update({
            "sharp_raw": round(raw_sharp, 4),
            "saturated_frac": round(float((inside >= 0.95).mean()), 4),
            "near_zero_frac": round(float((inside <= 0.05).mean()), 4),
            "mean_alpha_in_mask": round(float(inside.mean()), 4),
        })
        if raw_sharp > MAX_SHARP_RAW:
            rejects.append(("leaked_structure", stats))
            continue
        if stats["saturated_frac"] > MAX_SATURATED_ALPHA:
            rejects.append(("alpha_saturated", stats))
            continue
        if stats["mean_alpha_in_mask"] < MIN_MEAN_ALPHA or stats["near_zero_frac"] > MAX_NEAR_ZERO_ALPHA:
            rejects.append(("alpha_near_zero", stats))
            continue
        norm_px = alpha[cd] if cd is not None and int(cd.sum()) >= 20 else inside
        stats["opacity_hint"] = bool(cd is not None and int(cd.sum()) >= 20)
        p99 = float(np.percentile(norm_px, 99))
        if p99 > 0.2:
            alpha = np.clip(alpha / p99, 0.0, 1.0)
        colour = _colour_field(lin, alpha, b_lin, c_lin)
        matte, why = _finalise(alpha, colour, stats, offset=(x0, y0), frame_hw=(h, w))
        if why:
            rejects.append((why, matte.stats if matte else stats))
        else:
            mattes.append(matte)
    if not mattes and not rejects:
        rejects.append(("mask_too_small", base))
    return mattes, rejects


def _read_mask(path: str, decode: str) -> tuple[np.ndarray, np.ndarray | None]:
    """``(smoke, dense)``: the binary mask, and its top opacity level when the mask is graded (else None)."""
    if decode == "palette":
        from PIL import Image  # noqa: PLC0415

        with Image.open(path) as im:
            arr = np.array(im)
        return (arr > 0 if arr.ndim == 2 else arr[..., 0] > 0), None
    m = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise OSError(f"could not read mask {path}")
    smoke = m > (127 if decode == "gt127" else 0)
    levels = np.unique(m[smoke]) if smoke.any() else np.array([])
    dense = (m >= int(levels.max())) if decode == "gt0" and len(levels) >= 2 and int(levels.min()) < 200 else None
    return smoke, dense


def process_smoke_source(task: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: extract the elements of one smoke source and write their PNGs.

    Returns ``{"elements": [...rows], "rejections": [...rows]}``.  Never raises
    on a bad file (it is a rejection).
    """
    cv2.setNumThreads(1)
    item = SourceItem(**task["item"])
    out_dir = Path(task["out_dir"])
    rows: list[dict[str, Any]] = []
    rejs: list[dict[str, Any]] = []
    try:
        img = cv2.imread(item.path, cv2.IMREAD_COLOR)
        if img is None:
            raise OSError("unreadable image")
        if item.role == "alpha":
            overlay = None
            if task.get("overlay"):
                ov = cv2.imread(str(task["overlay"]), cv2.IMREAD_GRAYSCALE)
                overlay = ov.astype(np.float32) / 255.0 if ov is not None else None
            mattes, rejects = extract_alpha_ready(img, overlay)
        else:
            smoke_mask, dense = _read_mask(item.mask_path, item.mask_decode)
            mattes, rejects = extract_masked(img, smoke_mask, dense=dense)
    except Exception as exc:  # noqa: BLE001 - one bad file is a rejection, not a crash
        return {"elements": [], "rejections": [{"source_key": item.key, "dataset": item.dataset,
                                                "reason": "read_error", "stats": {"error": str(exc)[:200]}}]}
    for why, st in rejects:
        rejs.append({"source_key": item.key, "dataset": item.dataset, "reason": why,
                     "stats": {k: v for k, v in st.items() if not isinstance(v, np.ndarray)}})
    stem = hashlib.sha1(item.key.encode()).hexdigest()[:16]
    for k, m in enumerate(mattes):
        rel = f"elements/{item.dataset}/{stem}_{k}.png"
        path = out_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        rgba = np.dstack([np.clip(m.colour + 0.5, 0, 255).astype(np.uint8),
                          np.clip(m.alpha * 255.0 + 0.5, 0, 255).astype(np.uint8)])
        if not cv2.imwrite(str(path), rgba, [int(cv2.IMWRITE_PNG_COMPRESSION), 6]):
            rejs.append({"source_key": item.key, "dataset": item.dataset, "reason": "write_error", "stats": {}})
            continue
        rows.append({"key": f"{item.key}#{k}", "file": rel, "source_key": item.key, "dataset": item.dataset,
                     "group": item.group, "dhash": _dhash(m.alpha), **m.stats})
    return {"elements": rows, "rejections": rejs}


# =========================================================================== #
# Cache building
# =========================================================================== #

def crop_upscale(w: float, h: float, size: int = TILE) -> float:
    """Upscale a ``w x h`` crop needs to become a ``size`` tile (geometric mean of both axes)."""
    return float(size) / math.sqrt(max(float(w), 1.0) * max(float(h), 1.0))


def eligible_vehicles(detections: Sequence[Mapping[str, Any]], shape: Sequence[int], size: int = TILE,
                      max_upscale: float = MAX_CROP_UPSCALE, *, roi: bool = True) -> list[dict[str, Any]]:
    """Vehicles a training tile may be cut around (round 4).

    Every detection the product keeps, above a 40x30 px floor
    (:data:`MIN_BOX_AREA`), up to the whole frame (close range, C1), that is
    not the camera's own vehicle (``"ego"``, set by
    :func:`flag_ego_detections`) and not cut by the frame's bottom edge
    (:data:`BOTTOM_CUT_FRAC`).  With *roi* the product's exhaust ROI must
    also be measurable (both sides >= ``MIN_MEASURABLE_ROI_SIDE``) and reach the
    ``size`` tile within *max_upscale* (5% headroom for the box jitter); c_ver
    tiles draw their crop independently of the vehicle (``roi=False``).
    """
    fh, fw = int(shape[0]), int(shape[1])
    out = []
    for d in detections:
        if d.get("ego"):
            continue
        b = d["bbox"]
        w, h = int(b["w"]), int(b["h"])
        if w * h < MIN_BOX_AREA or w * h > MAX_BOX_FRAME_SHARE * fw * fh:
            continue
        if int(b["y"]) + h >= fh - max(2, int(BOTTOM_CUT_FRAC * fh)):
            continue  # cut by the frame's bottom edge: the camera's own vehicle, or its tailpipe is off-frame
        if roi:
            r = VehicleDetector.exhaust_roi(b, (fh, fw))
            if min(r["w"], r["h"]) < MIN_MEASURABLE_ROI_SIDE:
                continue
            if crop_upscale(r["w"], r["h"], size) * 1.05 > max_upscale:
                continue
        out.append(dict(d))
    return out


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


#: A box at the same place (IoU > EGO_IOU, frame-relative) in at least this share
#: of a source video's frames (and >= 3 of them) is the camera's own vehicle or a
#: burnt-in overlay, not traffic.
EGO_IOU, EGO_RECUR_SHARE = 0.6, 0.4


def flag_ego_detections(rows: Sequence[dict[str, Any]]) -> int:
    """Mark the camera's own vehicle in every background row (``detection["ego"] = True``); returns the count.

    On-board footage detects its own handlebars, dashboard or hood, and round 4
    uses close-range boxes, where those dominate.  Flagged:

    * a box that recurs (:data:`EGO_IOU`) in :data:`EGO_RECUR_SHARE` of its
      source group's frames -- handlebars, hoods, dashboards, map boards,
      overlays (and parked cars filmed from a fixed camera: a small loss);
    * in on-board video datasets, a motorcycle box touching the bottom tenth of
      the frame, centred and >= 25% of the width (POV handlebars), and any box
      touching the bottom tenth that is >= 60% of the width (hood, dashboard).
    """
    by_group: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        for d in r.get("detections", []):
            d.pop("ego", None)
        by_group.setdefault(r["group"], []).append(r)
    flagged = 0
    for group_rows in by_group.values():
        n = len(group_rows)
        boxes = []
        for fi, r in enumerate(group_rows):
            fh, fw = (float(v) for v in r["shape"])
            for d in r.get("detections", []):
                b = d["bbox"]
                boxes.append((fi, d, (b["x"] / fw, b["y"] / fh, (b["x"] + b["w"]) / fw, (b["y"] + b["h"]) / fh)))
        if n >= 3:
            need = max(3, int(math.ceil(EGO_RECUR_SHARE * n)))
            for fi, d, rel in boxes:
                frames = {fj for fj, _d, other in boxes if fj != fi and _box_iou(rel, other) > EGO_IOU}
                if len(frames) + 1 >= need:
                    d["ego"] = True
        for fi, d, rel in boxes:
            if d.get("ego") or group_rows[fi]["dataset"] not in ONBOARD_VIDEO_DATASETS:
                continue
            x0, y0, x1, y1 = rel
            bottom = y1 >= 0.9
            pov_bike = (d.get("vehicle_type") == "motorcycle" and bottom and 0.2 < (x0 + x1) / 2 < 0.8
                        and x1 - x0 >= 0.25)
            if pov_bike or (bottom and x1 - x0 >= 0.6):
                d["ego"] = True
        flagged += sum(1 for _fi, d, _rel in boxes if d.get("ego"))
    return flagged


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(_iter_jsonl(path))


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    if not Path(path).is_file():
        return
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def _append_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with open(path, "a") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


DetectFn = Callable[[np.ndarray], list[dict[str, Any]]]


def _product_detect_fn(device: str | None) -> DetectFn:
    from ..config import MLConfig  # noqa: PLC0415

    det = VehicleDetector(MLConfig(device=device))
    if not det.available:
        raise RuntimeError("vehicle detector weights unavailable")
    return lambda frame: det.detect(enhance(frame))


#: COCO "person" class of the product's YOLO model, and the confidence floor
#: people are kept at (low: a plume must never be drawn over a person, so a
#: doubtful person still counts).
COCO_PERSON_CLASS = 0
PERSON_CONF = 0.25
PEOPLE_FILE = "people.jsonl"


def _product_person_fn(device: str | None) -> DetectFn:
    """People (COCO class 0) in a frame, by the product's own YOLO model, on the enhanced frame as vehicles are."""
    from ..config import MLConfig  # noqa: PLC0415

    det = VehicleDetector(MLConfig(device=device))
    model = det._ensure_model()
    if model is None:
        raise RuntimeError("vehicle detector weights unavailable")

    def fn(frame: np.ndarray) -> list[dict[str, Any]]:
        res = model.predict(enhance(frame), verbose=False, device=det.device, conf=PERSON_CONF,
                            classes=[COCO_PERSON_CLASS])
        boxes = getattr(res[0], "boxes", None) if res else None
        if boxes is None or len(boxes) == 0:
            return []
        fh, fw = frame.shape[:2]
        out = []
        for (x1, y1, x2, y2), score in zip(boxes.xyxy.detach().cpu().numpy(), boxes.conf.detach().cpu().numpy()):
            x, y = int(max(0, min(round(float(x1)), fw - 1))), int(max(0, min(round(float(y1)), fh - 1)))
            out.append({"bbox": {"x": x, "y": y, "w": int(max(1, min(round(float(x2)) - x, fw - x))),
                                 "h": int(max(1, min(round(float(y2)) - y, fh - y)))},
                        "confidence": round(float(score), 4)})
        return out
    return fn


def detect_people(cache_dir: Path, data_root: Path | None = None, *, device: str | None = None,
                  detect_fn: DetectFn | None = None, progress_every: int = 500) -> int:
    """Person boxes for every background of a cache, appended to ``<cache>/people.jsonl`` (resumable).

    Round 4 never draws smoke over a person (F1); the vehicle detection kept
    vehicle classes only.  Returns the number of frames processed this call.
    """
    cache_dir = Path(cache_dir)
    manifest = load_cache_manifest(cache_dir)
    root = Path(data_root) if data_root else Path(str(manifest.get("data_root") or DEFAULT_DATA_ROOT))
    out = cache_dir / PEOPLE_FILE
    done = {r["key"] for r in _iter_jsonl(out)}
    fn = detect_fn or _product_person_fn(device)
    n, buf, t0 = 0, [], time.time()
    for r in _iter_jsonl(cache_dir / "backgrounds.jsonl"):
        if r["key"] in done:
            continue
        img = cv2.imread(str(root / r["rel"]), cv2.IMREAD_COLOR)
        people = fn(img) if img is not None else []
        buf.append({"key": r["key"], "people": people, "read": img is not None})
        n += 1
        if len(buf) >= 50:
            _append_jsonl(out, buf)
            buf = []
        if progress_every and n % progress_every == 0:
            logger.info("people: %d frames, %.0f s", n, time.time() - t0)
    if buf:
        _append_jsonl(out, buf)
    return n


# --------------------------------------------------------------------------- #
# Source vehicles (F1): which detections a plume may be drawn from
# --------------------------------------------------------------------------- #

#: Round 4c (F1): a plume is drawn only from a vehicle whose tailpipe side faces
#: the camera -- seen from the rear, rear three-quarter, or from the side with
#: the plume trailing behind the rear axle.  Front and front three-quarter
#: views, unusable boxes and unknown views never emit (they stay available for
#: negatives).  The view of a detection is, in order:
#:
#: * its by-eye label (``vehicle_view_labels.jsonl``: ``r`` rear, ``qL`` / ``qR``
#:   rear three-quarter with the rear on the image's left / right, ``sL`` /
#:   ``sR`` side view with the rear on the left / right, ``f`` front, ``g``
#:   front three-quarter, ``x`` not a usable vehicle, ``u`` unsure);
#: * else the view probe (``vehicle_probe.npz``: a linear softmax on the
#:   product YOLO's own backbone features, layers 6 and 10, plus lamp colour
#:   and box geometry, fitted on the by-eye labels with mirror augmentation and
#:   averaged over the mirrored crop) -- classes ``r`` (rear), ``L`` (rear on
#:   the left: ``qL`` / ``sL``), ``R``, ``n`` (no source) -- when its most
#:   likely source class reaches VIEW_MIN_P; below that the view is unknown and
#:   the vehicle never emits.  At 0.96 (chosen by group-wise 5-fold
#:   cross-validation on the fitting labels only) its 408 decisions on the
#:   round-4c cache, labelled by eye afterwards (never fitted), were 97.5%
#:   right; at 0.98, 157 of 157.  Every one of those 408 vehicles now carries
#:   its by-eye label, so no source in the round-4c cache is a probe decision.
VEHICLE_PROBE_FILE = "vehicle_probe.npz"
VEHICLE_ANNOTATIONS_FILE = "vehicle_annotations.jsonl"
VIEW_LABELS_FILE = "vehicle_view_labels.jsonl"
VIEW_CROP = 256
LAMP_CROP = 192
VIEW_PAD = 0.10
VIEW_CLASSES = ("r", "L", "R", "n")
VIEW_MIN_P = 0.98
#: By-eye label -> emitted view (``None``: never a source).
VIEW_LABELS = {"r": "r", "qL": "L", "sL": "L", "qR": "R", "sR": "R", "f": None, "g": None, "x": None, "u": None}
SOURCE_VIEWS = ("r", "L", "R")


def _view_crop(img: np.ndarray, b: Mapping[str, Any]) -> np.ndarray:
    """The detection plus VIEW_PAD of its size on each side, resized to VIEW_CROP square."""
    h, w = img.shape[:2]
    px, py = VIEW_PAD * float(b["w"]), VIEW_PAD * float(b["h"])
    x0, y0 = int(max(0, float(b["x"]) - px)), int(max(0, float(b["y"]) - py))
    x1, y1 = int(min(w, float(b["x"]) + float(b["w"]) + px)), int(min(h, float(b["y"]) + float(b["h"]) + py))
    big = max(y1 - y0, x1 - x0) > VIEW_CROP
    return cv2.resize(img[y0:y1, x0:x1], (VIEW_CROP, VIEW_CROP), interpolation=cv2.INTER_AREA if big else cv2.INTER_LINEAR)


def _view_geometry(b: Mapping[str, Any], shape: Sequence[int]) -> list[float]:
    h, w = float(shape[0]), float(shape[1])
    bw, bh = float(b["w"]), float(b["h"])
    return [math.log(bw / bh), math.log(bw * bh / (h * w)), math.log(bw * bh), float(b["x"] <= 2),
            float(b["x"] + bw >= w - 2), float(b["y"] <= 2), (float(b["y"]) + bh / 2.0) / h]


def _lamp_colour(crop: np.ndarray) -> list[float]:
    """Share of red-lamp and white-lamp pixels in a 2 x 3 grid of the crop (rear lights are red)."""
    if crop.shape[0] != LAMP_CROP or crop.shape[1] != LAMP_CROP:
        crop = cv2.resize(crop, (LAMP_CROP, LAMP_CROP))
    c = crop.astype(np.float32)
    b_, g_, r_ = c[..., 0], c[..., 1], c[..., 2]
    red = (r_ > 90) & (r_ > 1.6 * g_) & (r_ > 1.4 * b_)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    white = (hsv[..., 2] > 215) & (hsv[..., 1] < 40)
    s = LAMP_CROP
    out = []
    for m in (red, white):
        for ya, yb in ((0.15, 0.5), (0.5, 0.85)):
            for xa, xb in ((0.0, 0.33), (0.33, 0.67), (0.67, 1.0)):
                out.append(float(m[int(ya * s):int(yb * s), int(xa * s):int(xb * s)].mean()))
    return out


class VehicleViewProbe:
    """Per detection ``(p_r, p_L, p_R, p_n)`` (:data:`VIEW_CLASSES`), from the product YOLO backbone and
    ``vehicle_probe.npz``, averaged over the crop and its mirror image (``L`` and ``R`` swapped back)."""

    def __init__(self, probe_path: str | Path, device: str | None = None) -> None:
        import torch  # noqa: PLC0415

        from ..config import MLConfig  # noqa: PLC0415

        z = np.load(probe_path)
        self.classes = [str(c) for c in z["view_classes"]]
        if tuple(self.classes) != VIEW_CLASSES:
            raise ValueError(f"{probe_path}: view classes {self.classes}, expected {list(VIEW_CLASSES)}")
        self.layers = [int(v) for v in z["layers"]]
        self.view = tuple(np.asarray(z[f"view_{k}"], np.float32) for k in ("mu", "sd", "W", "b"))
        det = VehicleDetector(MLConfig(device=device or "cpu"))
        model = det._ensure_model()
        if model is None:
            raise RuntimeError("vehicle detector weights unavailable")
        self.net = model.model.eval()
        self.torch = torch

    def _backbone(self, crops: Sequence[np.ndarray]) -> np.ndarray:
        """Per layer: 4 x 4 average pool, global mean and global max of the feature map."""
        torch = self.torch
        with torch.inference_mode():
            x = torch.from_numpy(np.stack([c[:, :, ::-1] for c in crops]).copy()).permute(0, 3, 1, 2).float() / 255.0
            x = x.to(next(self.net.parameters()).device)
            outs = []
            for i, layer in enumerate(self.net.model[:max(self.layers) + 1]):
                x = layer(x)
                if i in self.layers:
                    outs += [torch.nn.functional.adaptive_avg_pool2d(x, 4).flatten(1), x.mean((2, 3)),
                             x.amax((2, 3))]
            return torch.cat(outs, 1).float().cpu().numpy()

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        mu, sd, w, b = self.view
        z = ((x - mu) / sd) @ w + b
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)

    def __call__(self, img: np.ndarray, boxes: Sequence[Mapping[str, Any]]) -> list[tuple[float, ...]]:
        if not boxes:
            return []
        crops = [_view_crop(img, b) for b in boxes]
        flips = [np.ascontiguousarray(c[:, ::-1]) for c in crops]
        geo = [_view_geometry(b, img.shape) for b in boxes]
        geo_f = [[*g[:3], g[4], g[3], *g[5:]] for g in geo]  # mirrored: left / right edge contacts swap
        x = np.concatenate([self._backbone(crops), np.array([_lamp_colour(c) for c in crops], np.float32),
                            np.array(geo, np.float32)], 1)
        xf = np.concatenate([self._backbone(flips), np.array([_lamp_colour(c) for c in flips], np.float32),
                             np.array(geo_f, np.float32)], 1)
        p = 0.5 * (self._softmax(x) + self._softmax(xf)[:, [0, 2, 1, 3]])
        return [tuple(round(float(v), 4) for v in row) for row in p]


def annotate_vehicles(cache_dir: Path, data_root: Path | None = None, *, probe: Callable | None = None,
                      device: str | None = None, progress_every: int = 2000) -> int:
    """``(p_r, p_L, p_R, p_n)`` of every detection, to ``<cache>/vehicle_annotations.jsonl`` (resumable)."""
    cache_dir = Path(cache_dir)
    manifest = load_cache_manifest(cache_dir)
    root = Path(data_root) if data_root else Path(str(manifest.get("data_root") or DEFAULT_DATA_ROOT))
    out = cache_dir / VEHICLE_ANNOTATIONS_FILE
    done = {r["key"] for r in _iter_jsonl(out)}
    fn = probe or VehicleViewProbe(cache_dir / VEHICLE_PROBE_FILE, device)
    n, buf, t0 = 0, [], time.time()
    for r in _iter_jsonl(cache_dir / "backgrounds.jsonl"):
        if r["key"] in done:
            continue
        img = cv2.imread(str(root / r["rel"]), cv2.IMREAD_COLOR)
        boxes = [d["bbox"] for d in r.get("detections", [])]
        probs = fn(img, boxes) if img is not None and boxes else []
        buf.append({"key": r["key"], "probs": [list(p) for p in probs]})
        n += 1
        if len(buf) >= 100:
            _append_jsonl(out, buf)
            buf = []
        if progress_every and n % progress_every == 0:
            logger.info("vehicles: %d frames, %.0f s", n, time.time() - t0)
    if buf:
        _append_jsonl(out, buf)
    return n


def source_room(d: Mapping[str, Any], shape: Sequence[int]) -> bool:
    """The geometry :func:`source_view` asks of any source, whatever its view: the box not cut by the frame's top edge
    (:data:`TOP_CUT_FRAC`) and :data:`SOURCE_ROOM_BELOW` box heights of frame below it."""
    b = d["bbox"]
    if float(b["y"]) <= TOP_CUT_FRAC * float(shape[0]):
        return False
    return float(shape[0]) - (float(b["y"]) + float(b["h"])) >= SOURCE_ROOM_BELOW * float(b["h"])


def source_view(d: Mapping[str, Any], shape: Sequence[int]) -> str | None:
    """Where detection *d* may emit a plume from (round 4c, F1): ``"r"`` (rear: under the rear bumper),
    ``"L"`` / ``"R"`` (rear three-quarter or side view, the rear at the box's left / right end), or ``None``.

    ``None``: a front / front three-quarter view, not a usable vehicle, an unknown
    view (no label and the probe below :data:`VIEW_MIN_P`), a box cut by the
    frame's top edge (:data:`TOP_CUT_FRAC`), or one with less than
    :data:`SOURCE_ROOM_BELOW` box heights of frame below it (round 4e).  Boxes cut by
    the bottom edge are no vehicle at all (:func:`eligible_vehicles`).
    """
    if not source_room(d, shape):
        return None  # cut by the frame's top edge or no ground below it (see source_room)
    label = d.get("view_label")
    if label is not None:
        view = VIEW_LABELS.get(str(label))
    else:
        p = d.get("p_view")
        if not p or len(p) != len(VIEW_CLASSES):
            return None
        k = int(np.argmax(np.asarray(p[:3], np.float64)))
        view = SOURCE_VIEWS[k] if float(p[k]) >= VIEW_MIN_P else None
    if view in ("L", "R") and d.get("vehicle_type") not in SIDE_SOURCE_TYPES:
        return None  # round 4f (G5): a side-on truck / bus (see SIDE_SOURCE_TYPES)
    return view


#: Round 4g P3l (G5 class 4 "wrong_end", cal785 c_015 ... c_236): a by-eye ``r`` (pure rear) label on a rear
#: three-quarter view puts 45% of its tailpipe draws (TAILPIPE_X_MIX) under the side panel -- at the front-side
#: wheel when the panel is wide.  A rear face is bilaterally symmetric and a three-quarter view (a side panel in
#: the box) is not, so the by-eye audit of the ``r`` sources (:func:`rear_view_audit`) reviews them most
#: asymmetric and widest first: each box crop at REAR_AUDIT_HEIGHT px high, its gradient field correlated with its
#: own mirror image at the best axis shift within REAR_AUDIT_SHIFT of its width (:func:`rear_face_symmetry`).  Of
#: the r4 cache's ``r`` sources the 38 rear three-quarter views found by eye (side panel over ~20% of the box;
#: view_label_review_r4g3l.json) ranked in the first 95 of the 311 drawable ones and the first 30% (292) of all 981;
#: the review is by eye, the score only orders it.
REAR_AUDIT_HEIGHT = 64
REAR_AUDIT_SHIFT = 0.15


def rear_face_symmetry(gray: np.ndarray) -> float:
    """Round 4g P3l: the bilateral symmetry (-1..1) of a vehicle box crop (*gray*, any size): the normalised
    correlation of its gradient field (Sobel on a 1 px blur at :data:`REAR_AUDIT_HEIGHT` px high) with the field
    of its mirror image, best over axis shifts up to :data:`REAR_AUDIT_SHIFT` of its width.  A rear face scores
    high; a rear three-quarter view (rear face and a side panel) low."""
    g = np.asarray(gray, np.float32)
    if g.ndim == 3:
        g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    if g.shape[0] < 8 or g.shape[1] < 8:
        return 0.0
    hh = REAR_AUDIT_HEIGHT
    ww = max(16, int(round(g.shape[1] * hh / float(g.shape[0]))))
    c = cv2.GaussianBlur(cv2.resize(g, (ww, hh), interpolation=cv2.INTER_AREA), (0, 0), 1.0)
    gx, gy = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3)
    mgx, mgy = -gx[:, ::-1], gy[:, ::-1]  # the mirror image's gradient field (x component flips sign)
    best = -1.0
    smax = int(round(REAR_AUDIT_SHIFT * ww))
    for s in range(-smax, smax + 1):
        if s >= 0:
            a, m = (gx[:, s:], gy[:, s:]), (mgx[:, :ww - s], mgy[:, :ww - s])
        else:
            a, m = (gx[:, :ww + s], gy[:, :ww + s]), (mgx[:, -s:], mgy[:, -s:])
        num = float((a[0] * m[0]).sum() + (a[1] * m[1]).sum())
        den = math.sqrt(float((a[0] ** 2).sum() + (a[1] ** 2).sum()) * float((m[0] ** 2).sum() + (m[1] ** 2).sum()))
        if den > 1e-6:
            best = max(best, num / den)
    return float(best)


def rear_view_audit(cache_dir: str | Path, splits: Sequence[str] = ("train", "val"),
                    data_root: str | Path | None = None) -> list[dict[str, Any]]:
    """Round 4g P3l: every detection of *splits* that emits as a pure rear (``r``, :func:`source_view`), most
    suspicious first for a by-eye review of its view label: ``score`` = the rank share of its asymmetry
    (:func:`rear_face_symmetry`, least symmetric 1) plus that of its box aspect (widest 1).  Rows: ``key``,
    ``detection``, ``split``, ``label``, ``type``, ``box``, ``sym``, ``aspect``, ``score``, ``rel``."""
    cache_dir = Path(cache_dir)
    manifest = load_cache_manifest(cache_dir)
    root = Path(data_root) if data_root else Path(str(manifest.get("data_root") or DEFAULT_DATA_ROOT))
    out: list[dict[str, Any]] = []
    for bg in _iter_jsonl(cache_dir / "backgrounds.jsonl"):
        if bg.get("split") not in set(splits):
            continue
        img = None
        for di, d in enumerate(bg.get("detections", [])):
            if not eligible_vehicles([d], bg["shape"], roi=False) or source_view(d, bg["shape"]) != "r":
                continue
            if img is None:
                img = cv2.imread(str(root / bg["rel"]), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    break
            b = d["bbox"]
            x0, y0 = max(0, int(b["x"])), max(0, int(b["y"]))
            x1 = min(img.shape[1], int(round(float(b["x"]) + float(b["w"]))))
            y1 = min(img.shape[0], int(round(float(b["y"]) + float(b["h"]))))
            out.append({"key": bg["key"], "detection": di, "split": bg["split"], "label": d.get("view_label"),
                        "type": d.get("vehicle_type"), "box": [b["x"], b["y"], b["w"], b["h"]], "rel": bg["rel"],
                        "sym": round(rear_face_symmetry(img[y0:y1, x0:x1]), 4),
                        "aspect": round(float(b["w"]) / max(float(b["h"]), 1.0), 3)})
    if out:
        n = float(len(out))
        sym = np.array([o["sym"] for o in out])
        asp = np.array([o["aspect"] for o in out])
        def rank_share(v: np.ndarray) -> np.ndarray:
            return np.argsort(np.argsort(v, kind="stable"), kind="stable") / n
        score = rank_share(-sym) + rank_share(asp)  # least symmetric 1, widest 1
        for o, s in zip(out, score):
            o["score"] = round(float(s), 4)
        out.sort(key=lambda o: -o["score"])
    return out


# --------------------------------------------------------------------------- #
# Background curation (F4): grayscale / sepia, overlays, interiors, POV vehicle
# --------------------------------------------------------------------------- #

CURATION_FILE = "curation.json"
#: By-eye curation on top of :data:`CURATION_FILE` (F4 / round 4c W5): ``{"frames": {key: reason},
#: "groups": {group: reason}, "datasets": {dataset: reason}}``, merged by :func:`derive_cache`.
CURATION_REVIEW_FILE = "curation_review.json"
#: Grayscale: 90th percentile of Lab chroma below this; sepia: a* / b* spread
#: below (a, b) with a warm mean b* above the third value.
MONO_CHROMA_P90 = 3.5
SEPIA = (2.0, 2.5, 4.0)
#: Fades / black frames: share of the frame at L* < 8.
DARK_FRAME_SHARE = 0.60
#: Picture-in-picture, broadcast graphics, meme frames: perfectly straight,
#: axis-aligned edges (>= 18% of the frame side, inside the frame) meeting at
#: >= OVERLAY_CORNERS corners.  A video group with >= OVERLAY_GROUP_SHARE of
#: its frames flagged is a broadcast and is dropped whole.
OVERLAY_CORNERS = 2
OVERLAY_GROUP_SHARE = 0.20
#: On-board video groups: per-pixel temporal std of the frames (160 px wide).
#: Static, edged content away from the bottom (HUDs, broadcast graphics,
#: logos, interiors) over STATIC_EDGED_MAX of the frame drops the group; the
#: static region connected to the bottom edge is the camera's own vehicle
#: (hood, dashboard, handlebars): over EGO_INTERIOR_SHARE of the frame the
#: group is dropped (car interior / dashboard footage), over EGO_MIN_SHARE no
#: plume may reach below its top (``ego_line``, fraction of the frame height).
#: (A local window per frame was tried: uniform sky / asphalt reads as
#: static there, so whole groups are judged.)
STATIC_STD = 12.0
STATIC_EDGED_MAX = 0.02
EGO_MIN_SHARE, EGO_INTERIOR_SHARE = 0.03, 0.30


def frame_curation_stats(img: np.ndarray) -> dict[str, float]:
    """Per-frame curation features: chroma spread, dark share, straight-edge overlay corners."""
    small = cv2.resize(img, (160, max(8, int(round(img.shape[0] * 160 / img.shape[1])))), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab).reshape(-1, 3)
    chroma = np.hypot(lab[:, 1], lab[:, 2])
    s = cv2.resize(img, (320, max(8, int(round(img.shape[0] * 320 / img.shape[1])))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hh, ww = g.shape
    gy, gx = np.abs(np.diff(g, axis=0)) > 40.0, np.abs(np.diff(g, axis=1)) > 40.0
    bh, bw = max(2, int(0.03 * hh)), max(2, int(0.03 * ww))

    def runs(row: np.ndarray, min_len: int) -> list[tuple[int, int]]:
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= min_len]

    hs = [(y, a, b) for y in range(bh, hh - 1 - bh) for a, b in runs(gy[y], int(0.18 * ww))]
    vs = [(x, a, b) for x in range(bw, ww - 1 - bw) for a, b in runs(gx[:, x], int(0.18 * hh))]
    corners = sum(1 for y, xa, xb in hs for x, ya, yb in vs
                  if min(abs(x - xa), abs(x - xb)) <= 3 and min(abs(y - ya), abs(y - yb)) <= 3)
    return {"c_p90": float(np.percentile(chroma, 90)), "a_std": float(lab[:, 1].std()),
            "b_std": float(lab[:, 2].std()), "b_mean": float(lab[:, 2].mean()),
            "dark_share": float((lab[:, 0] < 8.0).mean()), "corners": int(corners)}


def frame_curation_reason(st: Mapping[str, float]) -> str | None:
    """Why a frame is excluded from the background pool (positives and negatives alike), or ``None``."""
    if st["c_p90"] < MONO_CHROMA_P90:
        return "grayscale"
    a_max, b_max, b_warm = SEPIA
    if st["a_std"] < a_max and st["b_std"] < b_max and st["b_mean"] > b_warm:
        return "sepia"
    if st["dark_share"] > DARK_FRAME_SHARE:
        return "dark_frame"
    if st["corners"] >= OVERLAY_CORNERS:
        return "overlay"
    return None


def _static_small(img: np.ndarray, width: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """``(luma, edges)`` of a frame at *width* px, for :func:`static_stats`."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (width, max(8, int(round(h * width / w)))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return g.astype(np.float32), cv2.dilate(cv2.Canny(g, 40, 100), np.ones((3, 3), np.uint8)) > 0


def static_stats(smalls: Sequence[tuple[np.ndarray, np.ndarray]]) -> dict[str, float] | None:
    """Static content of frames of one camera (see :data:`STATIC_STD`); ``None`` under 6 frames of one size."""
    if not smalls:
        return None
    shape = smalls[0][0].shape
    same = [s for s in smalls if s[0].shape == shape]
    if len(same) < 6:
        return None
    std, ep = np.stack([s[0] for s in same]).std(0), np.mean([s[1] for s in same], axis=0)
    hh, ww = std.shape
    st = cv2.morphologyEx((std < STATIC_STD).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _n, lab = cv2.connectedComponents(st, connectivity=8)
    bottom = [c for c in set(lab[-1].tolist()) if c > 0]
    ego = np.isin(lab, bottom) if bottom else np.zeros((hh, ww), bool)
    # height of the ego run up from the bottom row, per column
    col_h = np.array([hh if ego[:, x].all() else int(np.argmax(~ego[::-1, x])) for x in range(ww)])
    return {"static_share": float(st.mean()), "ego_share": float(ego.mean()),
            "ego_line": float(1.0 - np.percentile(col_h, 90) / hh),
            "static_edged": float(((st > 0) & ~ego & (ep >= 0.5)).mean())}


def group_static_stats(frames: Sequence[np.ndarray], width: int = 160) -> dict[str, float] | None:
    """:func:`static_stats` of whole frames (``None`` under 6 frames of one size)."""
    return static_stats([_static_small(img, width) for img in frames])


def static_reason(st: Mapping[str, float] | None) -> str | None:
    """Why a frame with local static statistics *st* is dropped, or ``None``."""
    if st is None:
        return None
    if st["static_edged"] > STATIC_EDGED_MAX:
        return "static_overlay"
    if st["ego_share"] > EGO_INTERIOR_SHARE:
        return "interior_or_dashboard"
    return None


def curate_backgrounds(cache_dir: Path, data_root: Path | None = None, progress_every: int = 2000) -> dict[str, Any]:
    """Frame and group curation of a cache's backgrounds, written to ``<cache>/curation.json``.

    ``{"frames": {key: reason}, "ego_line": {group: fraction}, "groups": {group: stats}, ...}``;
    :func:`derive_cache` drops the frames and attaches the ego lines.
    """
    cache_dir = Path(cache_dir)
    manifest = load_cache_manifest(cache_dir)
    root = Path(data_root) if data_root else Path(str(manifest.get("data_root") or DEFAULT_DATA_ROOT))
    rows = _read_jsonl(cache_dir / "backgrounds.jsonl")
    frames: dict[str, str] = {}
    flagged_in_group: Counter = Counter()
    group_n: Counter = Counter()
    t0 = time.time()
    for i, r in enumerate(rows):
        group_n[r["group"]] += 1
        img = cv2.imread(str(root / r["rel"]), cv2.IMREAD_COLOR)
        if img is None:
            frames[r["key"]] = "unreadable"
            continue
        why = frame_curation_reason(frame_curation_stats(img))
        if why:
            frames[r["key"]] = why
            if why == "overlay":
                flagged_in_group[r["group"]] += 1
        if progress_every and (i + 1) % progress_every == 0:
            logger.info("curation: %d frames, %.0f s", i + 1, time.time() - t0)
    by_group: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_group.setdefault(r["group"], []).append(r)
    groups: dict[str, dict[str, Any]] = {}
    ego_line: dict[str, float] = {}
    for gi, (g, grows) in enumerate(by_group.items()):
        why = None
        if flagged_in_group[g] >= max(2, OVERLAY_GROUP_SHARE * group_n[g]):
            why = "broadcast_overlay"
        st = None
        if grows[0]["dataset"] in ONBOARD_VIDEO_DATASETS:
            smalls = []
            for r in grows:
                im = cv2.imread(str(root / r["rel"]), cv2.IMREAD_COLOR)
                if im is not None:
                    smalls.append(_static_small(im))
            st = static_stats(smalls)
            why = why or static_reason(st)
            if why is None and st is not None and st["ego_share"] >= EGO_MIN_SHARE:
                ego_line[g] = round(st["ego_line"], 4)
        groups[g] = {"frames": len(grows), "stats": st, "excluded": why}
        if why:
            for r in grows:
                frames.setdefault(r["key"], why)
        if progress_every and (gi + 1) % 100 == 0:
            logger.info("curation: %d / %d groups, %.0f s", gi + 1, len(by_group), time.time() - t0)
    out = {"frames": dict(sorted(frames.items())), "ego_line": ego_line, "groups": groups,
           "reasons": dict(Counter(frames.values())),
           "thresholds": {"mono_chroma_p90": MONO_CHROMA_P90, "sepia": list(SEPIA), "dark_frame_share": DARK_FRAME_SHARE,
                          "overlay_corners": OVERLAY_CORNERS, "overlay_group_share": OVERLAY_GROUP_SHARE,
                          "static_std": STATIC_STD, "static_edged_max": STATIC_EDGED_MAX,
                          "ego_min_share": EGO_MIN_SHARE, "ego_interior_share": EGO_INTERIOR_SHARE}}
    (cache_dir / CURATION_FILE).write_text(json.dumps(out, indent=1))
    return out


def build_cache(
    data_root: Path,
    cache_dir: Path,
    exclusion: ExclusionList,
    *,
    detect_fn: DetectFn | None = None,
    device: str | None = None,
    workers: int = 4,
    smoke_datasets: Iterable[str] | None = None,
    skip_elements: bool = False,
    skip_detect: bool = False,
    limit: int | None = None,
    progress_every: int = 250,
    element_scorer: ElementScorer | None = None,
    dbnet_screen: str | Path | None = None,
    finalise: bool = True,
) -> dict[str, Any]:
    """Index, exclusion-check, extract and score elements, detect vehicles; resumable.

    Raises :class:`ContaminationError` before writing anything if any source
    file is on the exclusion list.  *element_scorer* (:class:`ClipSmokeScorer`)
    scores each new element; unscored elements are never used.  *dbnet_screen*
    (opt-in, off by default) drops every background DB-Net flagged as
    containing smoke, and every one it did not screen.  It is off because a
    by-eye check of flagged frames found ~97% false positives (sky, haze, road,
    night lights): filtering would discard most of the data to remove < 2%
    real smoke.  A screen file present in the cache is still recorded in the
    manifest as an artifact.  ``finalise=False``
    (``prepare``) stops after the resumable intermediates (element PNGs,
    ``elements_raw.jsonl``, scores, ``detections.jsonl``): nothing the
    generator reads is written, and the final ``build`` re-checks everything.
    """
    data_root, cache_dir = Path(data_root), Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    hashes = _HashCache(cache_dir / "hashes.json")
    started = time.time()

    bgs = inventory_backgrounds(data_root)
    smoke, skipped = inventory_smoke(data_root, datasets=smoke_datasets)
    if limit:
        by: dict[str, list[SourceItem]] = {}
        for it in bgs + smoke:
            by.setdefault(it.dataset, []).append(it)
        keep = {it.key for v in by.values() for it in v[: int(limit)]}
        bgs = [b for b in bgs if b.key in keep]
        smoke = [s for s in smoke if s.key in keep]
    logger.info("inventory: %d backgrounds, %d smoke sources (skipped %s)", len(bgs), len(smoke), dict(skipped))
    try:
        bg_sha = enforce_exclusion(bgs, exclusion, hashes, mask_too=False)
        smoke_sha = enforce_exclusion(smoke, exclusion, hashes)
    finally:
        hashes.save()
    logger.info("exclusion check passed (%d files hashed) in %.0fs", len(bg_sha) + len(smoke_sha), time.time() - started)

    # ---- smoke elements --------------------------------------------------- #
    el_path, rej_path = cache_dir / "elements_raw.jsonl", cache_dir / "rejections.jsonl"
    done = {r["source_key"] for r in _read_jsonl(el_path)} | {r["source_key"] for r in _read_jsonl(rej_path)}
    todo = [s for s in smoke if s.key not in done]
    if not skip_elements and todo:
        logger.info("extracting smoke elements from %d sources (%d already done)", len(todo), len(done))
        overlays = _overlay_maps(cache_dir, [s for s in smoke if s.role == "alpha"],
                                 {s.group for s in todo if s.role == "alpha"})
        tasks = [{"item": asdict(s), "out_dir": str(cache_dir), "overlay": overlays.get(s.group, "")} for s in todo]
        n_done = 0
        if workers and workers > 1:
            import multiprocessing as mp  # noqa: PLC0415
            from concurrent.futures import ProcessPoolExecutor  # noqa: PLC0415

            with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
                for res in pool.map(process_smoke_source, tasks, chunksize=8):
                    _append_jsonl(el_path, res["elements"])
                    _append_jsonl(rej_path, res["rejections"])
                    n_done += 1
                    if progress_every and n_done % progress_every == 0:
                        logger.info("  elements: %d/%d sources (%.0fs)", n_done, len(tasks), time.time() - started)
                    if n_done % 100 == 0 and shutil.disk_usage(cache_dir).free < MIN_FREE_BYTES:
                        logger.error("less than %.1f GB free: stopping element extraction (re-run build to resume)",
                                     MIN_FREE_BYTES / 1e9)
                        pool.shutdown(wait=False, cancel_futures=True)
                        break
        else:
            for t in tasks:
                res = process_smoke_source(t)
                _append_jsonl(el_path, res["elements"])
                _append_jsonl(rej_path, res["rejections"])
                if shutil.disk_usage(cache_dir).free < MIN_FREE_BYTES:
                    logger.error("less than %.1f GB free: stopping element extraction", MIN_FREE_BYTES / 1e9)
                    break

    if element_scorer is not None and not skip_elements:
        n = score_elements(cache_dir, element_scorer)
        logger.info("scored %d new elements for smoke-likeness", n)

    # ---- vehicle detections ----------------------------------------------- #
    det_path = cache_dir / "detections.jsonl"
    det_rows = {r["key"]: r for r in _read_jsonl(det_path)}
    todo_bg = [b for b in bgs if b.key not in det_rows or det_rows[b.key].get("sha256") != bg_sha[b.key]]
    if not skip_detect and todo_bg:
        fn = detect_fn or _product_detect_fn(device)
        logger.info("detecting vehicles on %d backgrounds", len(todo_bg))
        batch: list[dict[str, Any]] = []
        for k, b in enumerate(todo_bg, 1):
            img = cv2.imread(b.path, cv2.IMREAD_COLOR)
            row = {"key": b.key, "sha256": bg_sha[b.key]}
            if img is None:
                row.update(error="unreadable", shape=None, detections=[])
            else:
                row.update(shape=[int(img.shape[0]), int(img.shape[1])], detections=fn(img))
            batch.append(row)
            if len(batch) >= 50 or k == len(todo_bg):
                _append_jsonl(det_path, batch)
                batch = []
            if progress_every and k % progress_every == 0:
                logger.info("  detect: %d/%d (%.0fs)", k, len(todo_bg), time.time() - started)
        det_rows = {r["key"]: r for r in _read_jsonl(det_path)}

    if not finalise:
        return {"prepared": True, "backgrounds": len(bgs), "detected": len(det_rows), "smoke_sources": len(smoke),
                "elements_raw": len(_read_jsonl(cache_dir / "elements_raw.jsonl"))}
    return finalise_cache(data_root, cache_dir, exclusion, bgs, bg_sha, smoke, smoke_sha, skipped, det_rows,
                          dbnet_screen=dbnet_screen)


_FLAG_KEYS = ("flagged", "flag", "smoke", "smoky", "dbnet_smoke", "drop", "excluded", "has_smoke")
_ID_KEYS = ("rel", "path", "file", "key", "image", "sha256", "id")


def load_dbnet_screen(path: str | Path) -> dict[str, bool]:
    """``identifier -> flagged`` from the DB-Net background screen (several layouts accepted).

    Identifiers are whatever the screen names a frame by (path relative to the
    data root or to ``scraped_cars``, absolute path, cache key, sha256); every
    one of them is indexed.
    """
    data = json.loads(Path(path).read_text())
    out: dict[str, bool] = {}

    def flag_of(rec: Any) -> bool | None:
        if isinstance(rec, bool):
            return rec
        if isinstance(rec, Mapping):
            for k in _FLAG_KEYS:
                if k in rec and isinstance(rec[k], (bool, int)):
                    return bool(rec[k])
            status = str(rec.get("status") or rec.get("verdict") or "").lower()
            if status:
                return status in {"flagged", "smoke", "smoky", "drop", "excluded", "reject"}
        return None

    def add(ident: Any, flagged: bool) -> None:
        if isinstance(ident, str) and ident:
            out[ident] = out.get(ident, False) or flagged

    def walk(obj: Any) -> None:
        if isinstance(obj, list):
            for rec in obj:
                if isinstance(rec, Mapping):
                    f = flag_of(rec)
                    if f is not None:
                        for k in _ID_KEYS:
                            add(rec.get(k), f)
                elif isinstance(rec, str):
                    add(rec, True)          # a bare list names flagged frames
        elif isinstance(obj, Mapping):
            for k in ("flagged", "flagged_paths", "drop"):
                if isinstance(obj.get(k), list) and all(isinstance(x, str) for x in obj[k]):
                    for x in obj[k]:
                        add(x, True)
            for k in ("items", "results", "backgrounds", "frames", "screen", "clean", "per_image"):
                if k in obj:
                    if k == "clean" and isinstance(obj[k], list):
                        for x in obj[k]:
                            add(x, False)
                    else:
                        walk(obj[k])
            for k, v in obj.items():
                f = flag_of(v)
                if f is not None and ("/" in k or "." in k or ":" in k or len(k) == 64):
                    add(k, f)
    walk(data)
    return out


def screen_verdict(row: Mapping[str, Any], screen: Mapping[str, bool], data_root: Path | None = None) -> bool | None:
    """True = flagged by DB-Net, False = screened clean, None = not in the screen."""
    rel = str(row.get("rel", ""))
    ids = {rel, str(row.get("key", "")), str(row.get("sha256", "")), rel.split("datasets/", 1)[-1],
           rel.split("scraped_cars/", 1)[-1]}
    if data_root is not None and rel:
        ids.add(str(Path(data_root) / rel))
        ids.add(str((Path(data_root) / rel).resolve()))
    hits = [screen[i] for i in ids if i in screen]
    return (any(hits) if hits else None)


def render_for_clip(alpha: np.ndarray, colour: np.ndarray, size: int = 224) -> np.ndarray:
    """The element as it will be pasted, square-padded: on black, or on light grey when it is dark smoke."""
    a = alpha.astype(np.float32)
    lum = float((luma(colour) * a).sum() / max(float(a.sum()), 1e-6))
    bg = 0 if lum >= 100 else 200
    h, w = a.shape
    s = (size - 8) / float(max(h, w))
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    a = cv2.resize(a, (nw, nh), interpolation=cv2.INTER_AREA)
    c = cv2.resize(colour.astype(np.float32), (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), bg, np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = composite_linear(canvas[y0:y0 + nh, x0:x0 + nw], a, c)
    return canvas


class ClipSmokeScorer:
    """Zero-shot P(smoke) of rendered elements with OpenAI ViT-B/32 CLIP (open_clip; extraction venv only)."""

    def __init__(self, weights: str | Path, device: str | None = None) -> None:
        import open_clip  # noqa: PLC0415
        import torch  # noqa: PLC0415

        self.torch = torch
        dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = torch.device(dev)
        model = open_clip.create_model(CLIP_ARCH, pretrained=None)
        state = torch.load(str(weights), map_location="cpu", weights_only=True)
        model.load_state_dict({k: v.float() for k, v in state.items()}, strict=True)
        self.model = model.eval().to(self.device)
        tok = open_clip.get_tokenizer(CLIP_ARCH)
        with torch.inference_mode():
            text = self.model.encode_text(tok(list(SMOKE_PROMPTS) + list(NOT_SMOKE_PROMPTS)).to(self.device))
        self.text = text / text.norm(dim=-1, keepdim=True)
        self.n_pos = len(SMOKE_PROMPTS)
        self.mean = torch.tensor((0.48145466, 0.4578275, 0.40821073)).view(1, 3, 1, 1)
        self.std = torch.tensor((0.26862954, 0.26130258, 0.27577711)).view(1, 3, 1, 1)
        self.weights_sha256 = sha256_file(Path(weights))

    def __call__(self, renders: Sequence[np.ndarray]) -> list[float]:
        torch = self.torch
        out: list[float] = []
        for i in range(0, len(renders), 64):
            batch = np.stack([cv2.cvtColor(r, cv2.COLOR_BGR2RGB) for r in renders[i:i + 64]]).astype(np.float32) / 255.0
            x = (torch.from_numpy(batch).permute(0, 3, 1, 2) - self.mean) / self.std
            with torch.inference_mode():
                f = self.model.encode_image(x.to(self.device))
                f = f / f.norm(dim=-1, keepdim=True)
                probs = (100.0 * f @ self.text.T).softmax(dim=-1)
            out += probs[:, : self.n_pos].sum(dim=1).float().cpu().tolist()
        return out


ElementScorer = Callable[[Sequence[np.ndarray]], list[float]]


def score_elements(cache_dir: Path, scorer: ElementScorer, progress_every: int = 500) -> int:
    """CLIP-score every extracted element without a score yet (``element_scores.jsonl``, resumable)."""
    cache_dir = Path(cache_dir)
    path = cache_dir / "element_scores.jsonl"
    done = {r["key"] for r in _read_jsonl(path)}
    todo = [r for r in _read_jsonl(cache_dir / "elements_raw.jsonl") if r["key"] not in done]
    for i in range(0, len(todo), 64):
        chunk = todo[i:i + 64]
        renders = []
        for r in chunk:
            rgba = cv2.imread(str(cache_dir / r["file"]), cv2.IMREAD_UNCHANGED)
            renders.append(render_for_clip(rgba[..., 3].astype(np.float32) / 255.0, rgba[..., :3].astype(np.float32)))
        scores = scorer(renders)
        _append_jsonl(path, [{"key": r["key"], "clip_smoke": round(float(sc), 5)} for r, sc in zip(chunk, scores)])
        if progress_every and (i // 64) % max(1, progress_every // 64) == 0:
            logger.info("  clip: %d/%d elements", min(i + 64, len(todo)), len(todo))
    return len(todo)


def _overlay_maps(cache_dir: Path, alpha_items: Sequence[SourceItem], groups: set[str]) -> dict[str, str]:
    """Per video group, the static-overlay map (:func:`static_overlay`) as a PNG in the cache."""
    by: dict[str, list[str]] = {}
    for it in alpha_items:
        if it.group in groups:
            by.setdefault(it.group, []).append(it.path)
    out: dict[str, str] = {}
    odir = Path(cache_dir) / "overlays"
    for g, paths in by.items():
        if len(paths) < 4:
            continue
        path = odir / f"{hashlib.sha1(g.encode()).hexdigest()[:16]}_{len(paths)}.png"
        if not path.is_file():
            m = static_overlay(sorted(paths))
            if m is None:
                continue
            odir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(path), np.clip(m * 255.0 + 0.5, 0, 255).astype(np.uint8))
        out[g] = str(path)
    return out


def _screen_record(cache_dir: Path, applied_path: str | Path | None,
                   screen: Mapping[str, bool] | None) -> dict[str, Any] | None:
    """Manifest record of the DB-Net screen: applied as a filter, or only kept as an artifact."""
    path = Path(applied_path) if applied_path else Path(cache_dir) / "dbnet_screen.json"
    if not path.is_file():
        return None
    data = screen if screen is not None else load_dbnet_screen(path)
    return {"path": path.name, "sha256": sha256_file(path), "entries": len(data),
            "flagged": int(sum(bool(v) for v in data.values())), "applied": applied_path is not None}


def finalise_cache(data_root: Path, cache_dir: Path, exclusion: ExclusionList, bgs: Sequence[SourceItem],
                   bg_sha: Mapping[str, str], smoke: Sequence[SourceItem], smoke_sha: Mapping[str, str],
                   skipped: Mapping[str, int], det_rows: Mapping[str, Mapping[str, Any]],
                   dbnet_screen: str | Path | None = None) -> dict[str, Any]:
    """Write ``backgrounds.jsonl`` / ``elements.jsonl`` / ``cache_manifest.json`` from the raw results."""
    smoke_by_key = {s.key: s for s in smoke}
    # The inventory may be an hour old: re-check every source against the
    # manifests as they are now before anything is written.
    fresh = current_identity_fields(data_root)
    late = []
    for it in list(bgs) + list(smoke):
        sha = bg_sha.get(it.key) or smoke_sha.get(it.key) or ""
        why = exclusion.hits(sha256=[sha], fields=tuple(it.fields) + fresh.get(it.rel, ()), rel=it.rel)
        if why:
            late.append(f"{it.key} ({', '.join(sorted(set(why)))})")
    if late:
        raise ContaminationError(f"{len(late)} source file(s) are now on the evaluation exclusion list "
                                 f"(manifests changed during the build): {late[:20]}")
    # Backgrounds: dedupe identical files, attach detections and the split.
    seen_sha: set[str] = set()
    bg_rows: list[dict[str, Any]] = []
    bg_counts: Counter = Counter()
    vehicle_counts: Counter = Counter()
    screen = load_dbnet_screen(dbnet_screen) if dbnet_screen else None
    unscreened = 0
    for b in bgs:
        sha = bg_sha[b.key]
        if sha in seen_sha:
            bg_counts[f"{b.dataset}:duplicate"] += 1
            continue
        seen_sha.add(sha)
        det = det_rows.get(b.key)
        if det is None or det.get("sha256") != sha:
            bg_counts[f"{b.dataset}:not_detected"] += 1
            continue
        if not det.get("shape"):
            bg_counts[f"{b.dataset}:unreadable"] += 1
            continue
        row_ids = {"rel": b.rel, "key": b.key, "sha256": sha}
        if screen is not None:
            verdict = screen_verdict(row_ids, screen, data_root)
            if verdict is None:
                bg_counts[f"{b.dataset}:dbnet_unscreened"] += 1
                unscreened += 1
                continue
            if verdict:
                bg_counts[f"{b.dataset}:dbnet_flagged"] += 1
                continue
        bg_rows.append({"key": b.key, "dataset": b.dataset, "rel": b.rel, "group": b.group, "sha256": sha,
                        "split": _split_of("bg", b.group), "shape": det["shape"],
                        "detections": [dict(d) for d in det.get("detections", [])], "n_eligible": 0,
                        "fields": list(b.fields)})
    vehicle_counts["ego_flagged"] = flag_ego_detections(bg_rows)
    for r in bg_rows:
        vehicles = eligible_vehicles(r["detections"], r["shape"], roi=False)
        r["n_eligible"] = len(vehicles)
        vehicle_counts["cver_pool"] += len(vehicles)
        vehicle_counts["roi_pool"] += len(eligible_vehicles(r["detections"], r["shape"]))
        bg_counts[f"{r['dataset']}:{'usable' if vehicles else 'no_eligible_vehicle'}"] += 1
    if screen is not None and unscreened > 0.2 * max(1, unscreened + len(bg_rows)):
        raise ValueError(f"the DB-Net screen {dbnet_screen} does not name {unscreened} backgrounds: "
                         "identifier format mismatch or an incomplete screen")
    # Elements: drop sources no longer present, unscored / not smoke-like
    # elements, near-duplicates and over-cap groups.
    scores = {r["key"]: float(r["clip_smoke"]) for r in _read_jsonl(cache_dir / "element_scores.jsonl")}
    reviewed, rejected_by_eye = load_element_review(cache_dir)
    raw = _read_jsonl(cache_dir / "elements_raw.jsonl")
    raw.sort(key=lambda r: (r["group"], r["source_key"], r["key"]))
    el_rows: list[dict[str, Any]] = []
    el_counts: Counter = Counter()
    per_group: dict[str, list[int]] = {}
    for r in raw:
        src = smoke_by_key.get(r["source_key"])
        if src is None:
            continue
        score = scores.get(r["key"])
        if score is None:
            el_counts[f"{r['dataset']}:unscored"] += 1
            continue
        if score < MIN_CLIP_SMOKE:
            el_counts[f"{r['dataset']}:clip_not_smoke"] += 1
            continue
        rgba = cv2.imread(str(cache_dir / r["file"]), cv2.IMREAD_UNCHANGED)
        thick, elong = strand_stats(rgba[..., 3].astype(np.float32) / 255.0) if rgba is not None else (0.0, math.inf)
        if thick < MIN_THICKNESS_RATIO or elong > MAX_ELONGATION:
            el_counts[f"{r['dataset']}:wisp"] += 1
            continue
        if r["key"] in rejected_by_eye:
            el_counts[f"{r['dataset']}:by_eye_reject"] += 1
            continue
        if reviewed is not None and r["key"] not in reviewed:
            el_counts[f"{r['dataset']}:unreviewed"] += 1
            continue
        r = {**r, "thickness": round(thick, 4), "elongation": round(elong, 3)}
        hashes_in_group = per_group.setdefault(r["group"], [])
        if any(bin(int(r["dhash"]) ^ h).count("1") <= DHASH_DUPLICATE_BITS for h in hashes_in_group):
            el_counts[f"{r['dataset']}:near_duplicate"] += 1
            continue
        if len(hashes_in_group) >= GROUP_ELEMENT_CAP:
            el_counts[f"{r['dataset']}:group_cap"] += 1
            continue
        hashes_in_group.append(int(r["dhash"]))
        el_counts[f"{r['dataset']}:accepted"] += 1
        el_rows.append({**r, "split": _split_of("smoke", r["group"]), "src_sha256": smoke_sha[r["source_key"]],
                        "src_rel": src.rel, "fields": list(src.fields), "clip_smoke": score})
    rej = [r for r in _read_jsonl(cache_dir / "rejections.jsonl") if r["source_key"] in smoke_by_key]
    rej_counts = Counter(f"{r['dataset']}:{r['reason']}" for r in rej)
    for path, rows in ((cache_dir / "backgrounds.jsonl", bg_rows), (cache_dir / "elements.jsonl", el_rows)):
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.replace(path)
    split_counts = {
        "backgrounds": dict(Counter(f"{r['split']}" for r in bg_rows if r["n_eligible"])),
        "background_groups": {s: len({r["group"] for r in bg_rows if r["split"] == s and r["n_eligible"]})
                              for s in ("train", "val")},
        "vehicles": {s: int(sum(r["n_eligible"] for r in bg_rows if r["split"] == s)) for s in ("train", "val")},
        "elements": dict(Counter(r["split"] for r in el_rows)),
        "element_groups": {s: len({r["group"] for r in el_rows if r["split"] == s}) for s in ("train", "val")},
    }
    manifest = {
        "schema": CACHE_SCHEMA, "name": GENERATOR_NAME, "generator_version": GENERATOR_VERSION,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "data_root": str(Path(data_root).resolve()),
        "exclusion": exclusion.to_dict(),
        "dbnet_screen": _screen_record(cache_dir, dbnet_screen, screen),
        "clip": {"arch": CLIP_ARCH, "min_smoke": MIN_CLIP_SMOKE, "scored": len(scores)},
        "element_review": ({"reviewed": len(reviewed or ()), "rejected": len(rejected_by_eye)}
                           if reviewed is not None else None),
        "vehicles": dict(vehicle_counts),
        "split": {"strategy": "seeded hash of source group (video / session / scene / photo)",
                  "val_fraction": VAL_FRACTION, "seed": SPLIT_SEED},
        "counts": {"backgrounds": dict(sorted(bg_counts.items())), "elements": dict(sorted(el_counts.items())),
                   "element_rejections": dict(sorted(rej_counts.items())),
                   "smoke_sources": dict(Counter(s.dataset for s in smoke)),
                   "smoke_skipped": dict(skipped), "splits": split_counts},
        "elements_by_kind": dict(Counter(f"{r['dataset']}:{r['kind']}" for r in el_rows)),
        "thresholds": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))
                       and not isinstance(v, bool) and k not in {"TILE"}},
    }
    tmp = cache_dir / "cache_manifest.tmp"
    tmp.write_text(json.dumps(manifest, indent=1))
    tmp.replace(cache_dir / "cache_manifest.json")
    return manifest


def derive_cache(src_dir: Path, out_dir: Path, *, drops: Mapping[str, str] | None = None,
                 exclusion: ExclusionList | None = None, data_root: Path | None = None,
                 annotations_dir: Path | None = None) -> dict[str, Any]:
    """A round-4 cache index over a built cache, without touching or copying it.

    Writes ``backgrounds.jsonl`` (detections re-flagged by
    :func:`flag_ego_detections`, ``n_eligible`` by the round-4
    :func:`eligible_vehicles`), ``elements.jsonl`` and ``cache_manifest.json``
    into *out_dir*.  Element files stay in *src_dir* (``elements_dir`` in the
    manifest); the element review is copied, with later by-eye rejections from
    ``element_review_extra.json`` in *annotations_dir* merged in.  *drops* (row key -> reason)
    removes backgrounds / elements, e.g. leakage-gate hits.  Every row is
    re-checked against the source exclusion list (plus *exclusion*) first.

    Round-4 annotations found in *annotations_dir* (default *out_dir*) are
    merged: ``curation.json`` drops frames (:func:`curate_backgrounds`) and
    gives the on-board ego lines, ``curation_review.json`` the by-eye
    curation (frames, video groups and whole datasets dropped, with reasons),
    ``people.jsonl`` the person boxes (:func:`detect_people`),
    ``vehicle_annotations.jsonl`` each detection's view probabilities ``p_view``
    (:func:`annotate_vehicles`) and ``vehicle_view_labels.jsonl`` the by-eye view
    labels (``view_label``, :func:`source_view`).
    """
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    if src_dir.resolve() == out_dir.resolve():
        raise ValueError("derive_cache writes a new cache: --out must differ from --from")
    manifest, bgs, els = load_cache(src_dir)
    excl = ExclusionList.from_dict(manifest["exclusion"])
    if exclusion is not None:
        excl = excl.union(exclusion)
    root = Path(data_root) if data_root else Path(str(manifest.get("data_root") or DEFAULT_DATA_ROOT))
    verify_cache_rows(excl, bgs, els, fresh=current_identity_fields(root) if root.is_dir() else None)
    drops = dict(drops or {})
    dropped: Counter = Counter()
    ann = Path(annotations_dir) if annotations_dir else out_dir
    cur = json.loads((ann / CURATION_FILE).read_text()) if (ann / CURATION_FILE).is_file() else {}
    curated, ego_lines = cur.get("frames", {}), cur.get("ego_line", {})
    by_eye = json.loads((ann / CURATION_REVIEW_FILE).read_text()) if (ann / CURATION_REVIEW_FILE).is_file() else {}
    rv_frames, rv_groups = by_eye.get("frames", {}), by_eye.get("groups", {})
    rv_datasets = by_eye.get("datasets", {})
    view_labels: dict[str, dict[int, str]] = {}
    for r in _iter_jsonl(ann / VIEW_LABELS_FILE):
        view_labels.setdefault(r["key"], {})[int(r["detection"])] = str(r["label"])
    people = {r["key"]: [[d["bbox"][k] for k in ("x", "y", "w", "h")] for d in r["people"]]
              for r in _iter_jsonl(ann / PEOPLE_FILE)}
    vprobs = {r["key"]: r["probs"] for r in _iter_jsonl(ann / VEHICLE_ANNOTATIONS_FILE)}
    bg_rows = []
    for r in bgs:
        if r["key"] in drops:
            dropped["backgrounds"] += 1
            continue
        if r["key"] in curated:
            dropped[f"curation:{curated[r['key']]}"] += 1
            continue
        hit = rv_datasets.get(r["dataset"]) or rv_groups.get(r["group"]) or rv_frames.get(r["key"])
        if hit:
            dropped[f"review:{str(hit).split(':')[0]}"] += 1
            continue
        row = {**r, "detections": [dict(d) for d in r.get("detections", [])]}
        if r["key"] in people:
            row["people"] = people[r["key"]]
        if r["key"] in ego_lines or r["group"] in ego_lines:
            row["ego_line"] = ego_lines.get(r["key"], ego_lines.get(r["group"]))
        probs = vprobs.get(r["key"])
        if probs is not None and len(probs) == len(row["detections"]):
            for d, p in zip(row["detections"], probs):
                d["p_view"] = [float(v) for v in p]
        for di, lab in view_labels.get(r["key"], {}).items():
            if 0 <= di < len(row["detections"]):
                row["detections"][di]["view_label"] = lab
        bg_rows.append(row)
    vehicle_counts: Counter = Counter()
    vehicle_counts["ego_flagged"] = flag_ego_detections(bg_rows)
    for r in bg_rows:
        r["n_eligible"] = len(eligible_vehicles(r["detections"], r["shape"], roi=False))
        vehicle_counts["cver_pool"] += r["n_eligible"]
        vehicle_counts["roi_pool"] += len(eligible_vehicles(r["detections"], r["shape"]))
    el_rows = []
    for r in els:
        if r["key"] in drops:
            dropped["elements"] += 1
            continue
        el_rows.append(dict(r))
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, rows in ((out_dir / "backgrounds.jsonl", bg_rows), (out_dir / "elements.jsonl", el_rows)):
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
        tmp.replace(path)
    review, extra_path = src_dir / REVIEW_FILE, ann / REVIEW_EXTRA_FILE
    if review.is_file():
        shutil.copyfile(review, out_dir / REVIEW_FILE)
    if extra_path.is_file():  # later by-eye rejections (round 4d): merged, never lost on a re-derive
        merged = json.loads(review.read_text()) if review.is_file() else {}
        extra = json.loads(extra_path.read_text())
        merged.setdefault("rejected", {}).update(extra.get("rejected", {}))
        merged["method"] = " | ".join(m for m in (merged.get("method"), extra.get("method")) if m)
        (out_dir / REVIEW_FILE).write_text(json.dumps(merged, indent=1))
    split_counts = {
        "backgrounds": dict(Counter(f"{r['split']}" for r in bg_rows if r["n_eligible"])),
        "background_groups": {s: len({r["group"] for r in bg_rows if r["split"] == s and r["n_eligible"]})
                              for s in ("train", "val")},
        "vehicles": {s: int(sum(r["n_eligible"] for r in bg_rows if r["split"] == s)) for s in ("train", "val")},
        "elements": dict(Counter(r["split"] for r in el_rows)),
        "element_groups": {s: len({r["group"] for r in el_rows if r["split"] == s}) for s in ("train", "val")},
    }
    counts = dict(manifest.get("counts") or {})
    counts["splits"] = split_counts
    out = {
        **manifest, "generator_version": GENERATOR_VERSION, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "data_root": str(root.resolve()), "exclusion": excl.to_dict(),
        "elements_dir": str(Path(manifest.get("elements_dir") or src_dir).resolve()),
        "derived_from": {"cache": str(src_dir.resolve()), "generator_version": manifest.get("generator_version"),
                         "manifest_sha256": sha256_file(src_dir / "cache_manifest.json")},
        "drops": {"rows": dict(sorted(drops.items())), "dropped": dict(dropped)},
        "annotations": {"curation": cur.get("reasons"), "curation_thresholds": cur.get("thresholds"),
                        "people_frames": len(people), "vehicle_frames": len(vprobs),
                        "view_labels": int(sum(len(v) for v in view_labels.values())),
                        "review": {"frames": len(rv_frames), "groups": len(rv_groups),
                                   "datasets": sorted(rv_datasets)},
                        "ego_lines": len(ego_lines),
                        "vehicle_probe_sha256": sha256_file(ann / VEHICLE_PROBE_FILE)
                        if (ann / VEHICLE_PROBE_FILE).is_file() else None},
        "vehicles": dict(vehicle_counts), "counts": counts,
        "thresholds": {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (int, float))
                       and not isinstance(v, bool) and k not in {"TILE"}},
    }
    tmp = out_dir / "cache_manifest.tmp"
    tmp.write_text(json.dumps(out, indent=1))
    tmp.replace(out_dir / "cache_manifest.json")
    return out


# =========================================================================== #
# Geometry: tailpipe zone, DB-Net region crops
# =========================================================================== #

def dbnet_input_size(h: int, w: int) -> tuple[int, int]:
    """``(width, height)`` of the DB-Net input for an ``h x w`` frame (mirrors ``mlcore.dbnet.input_size``)."""
    s = math.sqrt(DBNET_REF_W * DBNET_REF_H / float(h * w))
    return (max(DBNET_BLOCK, int(round(w * s / DBNET_BLOCK)) * DBNET_BLOCK),
            max(DBNET_BLOCK, int(round(h * s / DBNET_BLOCK)) * DBNET_BLOCK))


def dbnet_grid(h: int, w: int) -> tuple[int, int, float, float]:
    """``(grid_w, grid_h, frame px per block x, y)`` -- as ``smoke_cver.block_regions`` maps blocks."""
    iw, ih = dbnet_input_size(h, w)
    gw, gh = iw // DBNET_BLOCK, ih // DBNET_BLOCK
    return gw, gh, w / float(gw), h / float(gh)


def region_crop_box(xs: np.ndarray, ys: np.ndarray, sx: float, sy: float, h: int, w: int) -> tuple[int, int, int, int]:
    """Crop box of a block region: bbox + 10% each side, clamped (``smoke_cver._region_crop``)."""
    xs = np.asarray(xs)
    ys = np.asarray(ys)
    x0, x1 = xs * sx, np.minimum((xs + 1) * sx, w)
    y0, y1 = ys * sy, np.minimum((ys + 1) * sy, h)
    bx0, by0 = int(x0.astype(np.int64).min()), int(y0.astype(np.int64).min())
    bx1, by1 = int(np.ceil(x1).astype(np.int64).max()), int(np.ceil(y1).astype(np.int64).max())
    px, py = int(0.1 * (bx1 - bx0)), int(0.1 * (by1 - by0))
    return (max(0, bx0 - px), max(0, by0 - py), min(w, bx1 + px), min(h, by1 + py))


def simulate_dbnet_region(evidence: np.ndarray, rng: np.random.Generator, tau: tuple[float, float] = (0.06, 0.30),
                          perturb: bool = True) -> tuple[int, int, int, int] | None:
    """The crop c_ver would hand the SmokeUNet if DB-Net fired on *evidence*.

    *evidence* is a full-frame map (visible alpha of the plume, or a negative's
    effect strength).  Block evidence is its mean over each DB-Net block; blocks
    at or above a sampled sensitivity fire.  DB-Net's imprecision is simulated:
    the firing set is sometimes dilated by one block, cut to a sub-rectangle, or
    joined by a stray adjacent block.  The region is the strongest 8-connected
    component of >= ``CVER_MIN_BLOCKS`` blocks (a lone strongest block is grown
    by its strongest neighbour).
    """
    h, w = evidence.shape[:2]
    gw, gh, sx, sy = dbnet_grid(h, w)
    blocks = cv2.resize(evidence.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    if float(blocks.max()) <= 1e-4:
        return None
    fire = blocks >= float(rng.uniform(*tau))
    if perturb and fire.any():
        roll = rng.random()
        if roll < 0.30:
            fire = cv2.dilate(fire.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        elif roll < 0.45:
            ys, xs = np.nonzero(fire)
            ya, yb, xa, xb = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
            hh, ww = max(1, int(round((yb - ya) * rng.uniform(0.5, 1.0)))), max(1, int(round((xb - xa) * rng.uniform(0.5, 1.0))))
            oy, ox = int(rng.integers(ya, yb - hh + 1)), int(rng.integers(xa, xb - ww + 1))
            cut = np.zeros_like(fire)
            cut[oy:oy + hh, ox:ox + ww] = True
            if (fire & cut).sum() >= CVER_MIN_BLOCKS:
                fire = fire & cut
        elif roll < 0.60:
            ys, xs = np.nonzero(fire)
            k = int(rng.integers(len(xs)))
            ny = int(np.clip(ys[k] + rng.integers(-1, 2), 0, gh - 1))
            nx = int(np.clip(xs[k] + rng.integers(-1, 2), 0, gw - 1))
            fire[ny, nx] = True
    n, labels = cv2.connectedComponents(fire.astype(np.uint8), connectivity=8)
    best, best_score = None, -1.0
    for c in range(1, n):
        sel = labels == c
        if int(sel.sum()) < CVER_MIN_BLOCKS:
            continue
        score = float(blocks[sel].sum())
        if score > best_score:
            best, best_score = sel, score
    if best is None:
        y, x = np.unravel_index(int(np.argmax(blocks)), blocks.shape)
        nb = [(yy, xx) for yy in range(y - 1, y + 2) for xx in range(x - 1, x + 2)
              if (yy, xx) != (y, x) and 0 <= yy < gh and 0 <= xx < gw]
        if not nb:
            return None
        ny, nx = max(nb, key=lambda t: blocks[t])
        ys, xs = np.array([y, ny]), np.array([x, nx])
    else:
        ys, xs = np.nonzero(best)
    return region_crop_box(xs, ys, sx, sy, h, w)


def random_rear_region(box: Sequence[float], shape: Sequence[int], rng: np.random.Generator) -> tuple[int, int, int, int]:
    """A block-aligned DB-Net-like region near the vehicle's rear/ground (where its false alarms sit)."""
    h, w = int(shape[0]), int(shape[1])
    gw, gh, sx, sy = dbnet_grid(h, w)
    bx, by, bw, bh = box
    cx = bx + bw * rng.uniform(-0.1, 1.1)
    cy = by + bh * rng.uniform(0.70, 1.25)
    nbw = int(rng.integers(1, max(2, int(round(bw / sx * 0.8))) + 1))
    nbh = int(rng.integers(1, max(2, int(round(bh / sy * 0.6))) + 1))
    if nbw * nbh < CVER_MIN_BLOCKS:
        nbw = max(nbw, CVER_MIN_BLOCKS)
    gx0 = int(np.clip(round(cx / sx - nbw / 2.0), 0, max(0, gw - nbw)))
    gy0 = int(np.clip(round(cy / sy - nbh / 2.0), 0, max(0, gh - nbh)))
    ys, xs = np.mgrid[gy0:min(gh, gy0 + nbh), gx0:min(gw, gx0 + nbw)]
    return region_crop_box(xs.reshape(-1), ys.reshape(-1), sx, sy, h, w)


def jittered_exhaust_roi(box: Sequence[float], shape: Sequence[int], rng: np.random.Generator,
                         jitter: float = ROI_BOX_JITTER) -> tuple[int, int, int, int]:
    """:meth:`VehicleDetector.exhaust_roi` of the box moved/scaled by up to *jitter* (detector noise)."""
    h, w = int(shape[0]), int(shape[1])
    bx, by, bw, bh = box
    nw, nh = bw * rng.uniform(1 - jitter, 1 + jitter), bh * rng.uniform(1 - jitter, 1 + jitter)
    nx, ny = bx + bw * rng.uniform(-jitter, jitter), by + bh * rng.uniform(-jitter, jitter)
    x0, y0 = int(np.clip(round(nx), 0, w - 2)), int(np.clip(round(ny), 0, h - 2))
    bbox = {"x": x0, "y": y0, "w": int(max(1, min(round(nw), w - x0))), "h": int(max(1, min(round(nh), h - y0)))}
    roi = VehicleDetector.exhaust_roi(bbox, (h, w))
    return roi["x"], roi["y"], roi["x"] + roi["w"], roi["y"] + roi["h"]


def zoom_room_factors(target: float | None = None) -> tuple[float, float]:
    """Round 4g P3c: the ``(below, beside)`` room factors of a zoom window for a box-share *target*: :data:`ZOOM_ROOM`
    up to :data:`ZOOM_CLOSE_SHARES` [0], :data:`ZOOM_ROOM_CLOSE` from [1], log-linear between (None: ZOOM_ROOM)."""
    if target is None:
        return ZOOM_ROOM
    lo, hi = (math.log(v) for v in ZOOM_CLOSE_SHARES)
    f = float(np.clip((math.log(max(float(target), 1e-9)) - lo) / (hi - lo), 0.0, 1.0))
    return tuple(a + (b - a) * f for a, b in zip(ZOOM_ROOM, ZOOM_ROOM_CLOSE))


def zoom_room(box: Sequence[float], shape: Sequence[int], target: float | None = None) -> tuple[float, float, float]:
    """The room a zoom window keeps around *box* (frame px): ``(below, left, right)``, :func:`zoom_room_factors`
    (for a box-share *target*) x the box where the frame has it."""
    fh, fw = float(shape[0]), float(shape[1])
    bx, by, bw, bh = (float(v) for v in box)
    f_below, f_side = zoom_room_factors(target)
    return (min(f_below * bh, max(0.0, fh - (by + bh))), min(f_side * bw, max(0.0, bx)),
            min(f_side * bw, max(0.0, fw - (bx + bw))))


def zoom_top(box: Sequence[float]) -> float:
    """Round 4g: the room (frame px) a zoom window keeps above *box*: :data:`ZOOM_TOP_ROOM` x its height,
    where the frame has it."""
    return min(ZOOM_TOP_ROOM * float(box[3]), max(0.0, float(box[1])))


def zoom_cap(box: Sequence[float], shape: Sequence[int], target: float | None = None) -> float:
    """The largest zoom (>= 1) of a window around *box* that keeps :func:`zoom_room` (for a box-share *target*; at
    most :data:`ZOOM_MAX`)."""
    fh, fw = float(shape[0]), float(shape[1])
    _bx, _by, bw, bh = (float(v) for v in box)
    below, left, right = zoom_room(box, shape, target)
    top = zoom_top(box)
    return max(1.0, min(ZOOM_MAX, 0.98 * fh / max(bh + below + top, 1.0), 0.98 * fw / max(bw + left + right, 1.0)))


def tailpipe_origin(box: Sequence[float], rng: np.random.Generator) -> tuple[float, float]:
    """A tailpipe position: bottom 0-15% of the box, 2-98% across, weighted to the sides (:data:`TAILPIPE_X_MIX`)."""
    bx, by, bw, bh = box
    _x_lo, _x_hi, y_band = TAILPIPE_ZONE
    roll, acc, u = rng.random(), 0.0, 0.5
    for p_, lo, hi in TAILPIPE_X_MIX:
        acc += p_
        if roll < acc:
            u = rng.uniform(lo, hi)
            break
    v = rng.uniform(0.0, y_band)
    return bx + bw * u, by + bh * (1.0 - v)


def stack_origin(box: Sequence[float], rng: np.random.Generator) -> tuple[float, float]:
    """A vertical-stack outlet: top rear of a truck/bus box."""
    bx, by, bw, bh = box
    u = rng.uniform(0.05, 0.30) if rng.random() < 0.5 else rng.uniform(0.70, 0.95)
    return bx + bw * u, by + bh * rng.uniform(0.0, 0.12)


def view_origin(view: str, box: Sequence[float], rng: np.random.Generator) -> tuple[float, float]:
    """Where a plume starts for a source seen as *view* (:func:`source_view`): ``"r"`` anywhere under the
    rear bumper (:func:`tailpipe_origin`); ``"L"`` / ``"R"`` under the rear end at the box's left / right
    (:data:`REAR_END_ZONE`)."""
    if view == "r":
        return tailpipe_origin(box, rng)
    bx, by, bw, bh = box
    u = rng.uniform(*REAR_END_ZONE[:2])
    if view == "R":
        u = 1.0 - u
    return bx + bw * u, by + bh * (1.0 - rng.uniform(0.0, REAR_END_ZONE[2]))


def turbulence_field(shape: Sequence[int], scales_px: Sequence[float], rng: np.random.Generator,
                     power: float = 0.5) -> np.ndarray:
    """Unit-std multi-scale noise (octave weights ~ scale ** *power*), drawn at reduced resolution for large
    scales."""
    h, w = int(shape[0]), int(shape[1])
    f = np.zeros((h, w), np.float32)
    for sc in scales_px:
        k = max(1, int(sc // 3))
        hs, ws = max(2, -(-h // k)), max(2, -(-w // k))
        n = cv2.GaussianBlur(rng.standard_normal((hs, ws), dtype=np.float32), (0, 0), max(0.6, sc / k))
        n /= max(float(n.std()), 1e-6)
        f += float(sc) ** power * cv2.resize(n, (w, h), interpolation=cv2.INTER_LINEAR)
    return f / max(float(f.std()), 1e-6)


def turbulence_fields(shape: Sequence[int], scales_px: Sequence[float], rng: np.random.Generator, k: int,
                      power: float = 0.5) -> np.ndarray:
    """Round 4g P3h: *k* independent :func:`turbulence_field` s at once (``(h, w, k)``; one blur and one resize per
    octave for all of them -- the envelope's billow and crispness fields)."""
    h, w = int(shape[0]), int(shape[1])
    f = np.zeros((h, w, k), np.float32)
    for sc in scales_px:
        kk = max(1, int(sc // 3))
        hs, ws = max(2, -(-h // kk)), max(2, -(-w // kk))
        bs = max(0.6, sc / kk)
        nz = cv2.GaussianBlur(rng.standard_normal((hs, ws, k), dtype=np.float32), (0, 0), bs)
        nz = nz.reshape(hs, ws, k)
        if (hs, ws) != (h, w):
            nz = cv2.resize(nz, (w, h), interpolation=cv2.INTER_LINEAR).reshape(h, w, k)
        # a blurred unit field's std is about 1 / (2 sqrt(pi) sigma): the octave weights, the final std exact
        f += np.float32(float(sc) ** power * 2.0 * math.sqrt(math.pi) * max(bs, 0.5)) * nz
    sd = np.asarray(cv2.meanStdDev(f if k > 1 else f[..., 0])[1], np.float32).reshape(-1)[:k] if k <= 4 \
        else f.reshape(-1, k).std(0)
    f /= np.maximum(sd, 1e-6)
    return f


def apply_turbulence(alpha: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Modulate a rendered element's alpha with :func:`turbulence_field` (F2 / F3 internal density structure;
    round 4g P3i: no crop-scale octaves)."""
    n = int((alpha >= 0.25 * max(float(alpha.max()), 1e-6)).sum())
    ext = math.sqrt(max(n, 1))
    amp = float(rng.uniform(*TURBULENCE_AMP))
    scales = sorted({*TURBULENCE_FINE_PX, *(max(TURBULENCE_MIN_PX, s * ext) for s in TURBULENCE_SCALES)})
    field = turbulence_field(alpha.shape, scales, rng)
    log_mod = amp * field - 0.5 * amp * amp
    return np.maximum(alpha * np.exp(np.clip(log_mod, -30.0, 30.0)), 0.0).astype(np.float32)


def plume_cone_knots(box_share: float) -> tuple[float, float]:
    """``(length median in box widths, far height median in box heights)`` of a plume from a box covering
    *box_share* of its frame (:data:`PLUME_CONE_BY_BOX_SHARE`, log-linear in the share, flat outside)."""
    xs = [math.log(k[0]) for k in PLUME_CONE_BY_BOX_SHARE]
    x = math.log(max(float(box_share), 1e-6))
    return (math.exp(float(np.interp(x, xs, [math.log(k[1]) for k in PLUME_CONE_BY_BOX_SHARE]))),
            math.exp(float(np.interp(x, xs, [math.log(k[2]) for k in PLUME_CONE_BY_BOX_SHARE]))))


def plume_envelope(shape: Sequence[int], origin: Sequence[float], drift: Sequence[float], length: float,
                   sigma0: float, sigma1: float, rise: float, decay: float, fade: float, warp: float,
                   rng: np.random.Generator, *, order: float = 1.0, proxy: float = ENVELOPE_PROXY_PX,
                   asym: float = 0.0, shoulder: Sequence[float] | None = None,
                   out: dict[str, Any] | None = None,
                   ) -> tuple[np.ndarray, tuple[int, int, int, int], float] | None:
    """Round 4g P3g (ruling 16): a plume's density envelope (see :data:`PLUME_CONE_BY_BOX_SHARE`).

    A cone from *origin* (frame px) along *drift*: s is the distance along the drift (clipped to [0, *length*]
    where it sets the cone), v across it.  The cross-section is ``exp(-0.5 |v / sigma(s)| ** (2 order))`` (order
    1: Gaussian; above 1 a flatter body with a quicker, still smooth fall-off) with ``sigma(s) = sigma0 + (sigma1 -
    sigma0) s / length``; the centre line is lifted by ``rise x (s / length) ** 1.5`` (the part of "up", -y,
    across the drift: buoyancy); the axial density is ``(sigma0 / sigma(s)) ** decay`` -- falling as the smoke
    spreads -- times a smoothstep that dissolves the last *fade* x *length*, with a round cap of sigma0 behind
    the source.  The cone keeps spreading and rising through the fade, which is centred on *length* (half of it
    before, half after): the far end dissolves at its full width.  The cross-section's sigma is x (1 + *asym*
    |b|) above the centre line and x (1 - *asym* |b|) below it (b the across-drift part of "up";
    :data:`PLUME_CONE_ASYM`).  The coordinates are displaced by ``warp x sigma(s)`` x a smooth unit field at the
    scale of the mean sigma, so the outline billows while the body stays one.  Computed on a proxy grid of at
    most *proxy* px a side (sigma there at least :data:`ENVELOPE_MIN_SIGMA` px).  Returns ``(proxy density, its
    peak 1 at the source; (x0, y0, x1, y1) the frame window it covers; the proxy's scale)`` or None (off the frame).

    Round 4g P3h: the random fields (the billow's displacement, the shoulder's crispness) are drawn on a grid of
    at most :data:`ENVELOPE_NOISE_PX` a side over the window, whatever *proxy* is: the same draws give the same
    plume at the fit's coarse proxy (:data:`ENVELOPE_FIT_PX`) and the render's.  *shoulder* ``(u_c, width, crisp
    share)`` (ruling 20, :data:`PLUME_SHOULDER_U`): a sharp-shouldered cross-section where the outline is crisp --
    the Gaussian cut to zero between ``u_c -+ width / 2`` sigma(s) from the centre line -- and the Gaussian's own
    soft tail where it is wispy.  The crispness map (0 wispy .. 1 crisp) follows the billows -- crisp where the
    displacement bulges the outline out (a billow's front), wispy between them -- mixed with its own field
    (:data:`PLUME_SHOULDER_BULGE`), about *crisp share* of the envelope crisp, and wispy over the dissolving far
    end.  *out*: receives ``"crisp"`` (that map on the proxy grid)."""
    h, w = int(shape[0]), int(shape[1])
    d = np.asarray(drift, np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    n = np.array([-d[1], d[0]])
    b = -float(n[1])  # the across-drift part of "up" (0, -1)
    big_l = max(float(length), 1.0)
    s0 = max(float(sigma0), 1e-3)
    s1 = max(float(sigma1), s0)
    ox, oy = float(origin[0]), float(origin[1])
    t_end = 1.0 + 0.5 * float(fade)
    xs_, ys_ = [], []
    for t in (0.0, 0.25 * t_end, 0.5 * t_end, 0.75 * t_end, t_end):  # the centre line +- 3.2 sigma(s) bounds it
        cx = ox + t * big_l * d[0] + rise * t ** 1.5 * b * n[0]
        cy = oy + t * big_l * d[1] + rise * t ** 1.5 * b * n[1]
        r = 3.2 * (s0 + (s1 - s0) * t) * (1.0 + float(warp)) * (1.0 + abs(float(asym)))
        xs_ += [cx - r, cx + r]
        ys_ += [cy - r, cy + r]
    x0, x1 = int(max(0, math.floor(min(xs_)))), int(min(w, math.ceil(max(xs_))))
    y0, y1 = int(max(0, math.floor(min(ys_)))), int(min(h, math.ceil(max(ys_))))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    sp = min(1.0, float(proxy) / float(max(x1 - x0, y1 - y0)))
    pw, ph = max(2, int(round((x1 - x0) * sp))), max(2, int(round((y1 - y0) * sp)))
    kx, ky = (x1 - x0) / float(pw), (y1 - y0) / float(ph)
    gx = (x0 + (np.arange(pw, dtype=np.float32) + 0.5) * kx - 0.5 - ox).astype(np.float32)
    gy = (y0 + (np.arange(ph, dtype=np.float32) + 0.5) * ky - 0.5 - oy).astype(np.float32)
    xx, yy = np.meshgrid(gx, gy)
    n0, n1, d0, d1 = np.float32(n[0]), np.float32(n[1]), np.float32(d[0]), np.float32(d[1])
    s = xx * d0 + yy * d1
    # the random fields on the noise grid (resolution-independent), resized to the proxy
    sn = min(1.0, float(ENVELOPE_NOISE_PX) / float(max(x1 - x0, y1 - y0)))
    nw_, nh_ = max(2, int(round((x1 - x0) * sn))), max(2, int(round((y1 - y0) * sn)))

    nf = int(warp > 0.0) * 2 + int(shoulder is not None)
    fields = None
    if nf:  # billow x / y (warp), crispness (shoulder): one draw at the mean sigma's scales
        fields = turbulence_fields((nh_, nw_), [max(1.5, f * 0.5 * (s0 + s1) * sn) for f in (0.6, 1.2)], rng, nf)
        if (nh_, nw_) != (ph, pw):
            fields = cv2.resize(fields, (pw, ph), interpolation=cv2.INTER_LINEAR).reshape(ph, pw, nf)
    bulge = None
    if warp > 0.0:
        sig_lin = s0 + (s1 - s0) * np.clip(s / big_l, 0.0, t_end)
        amp = (float(warp) * sig_lin).astype(np.float32)
        f1, f2 = fields[..., 0], fields[..., 1]
        xx = xx + amp * f1
        yy = yy + amp * f2
        s = xx * d0 + yy * d1
        bulge = (f1 * n0 + f2 * n1) * np.float32(1.0 / math.sqrt(2.0))  # the displacement across the drift
    v = xx * n0 + yy * n1
    t = np.clip(s / big_l, 0.0, t_end)
    sig = s0 + (s1 - s0) * t
    sig_p = np.maximum(sig, ENVELOPE_MIN_SIGMA / sp)
    vc = float(rise) * b * t ** 1.5
    if asym:  # lopsided: wider above the centre line, tighter below (buoyancy; the ground)
        k_up = np.float32(float(asym) * abs(b))
        sig_p = sig_p * np.where((v - vc) * np.float32(b) > 0.0, 1.0 + k_up, 1.0 - k_up).astype(np.float32)
    fade_w = _smoothstep((t_end * big_l - s) / max(float(fade) * big_l, 1e-3))
    axial = (s0 / sig) ** float(decay) * fade_w
    cap = np.exp(-0.5 * (np.minimum(s, 0.0) / max(s0, ENVELOPE_MIN_SIGMA / sp)) ** 2)
    u = (v - vc) / sig_p
    base = (axial * cap).astype(np.float32)
    crisp = wu = None
    if shoulder is not None:
        u_c, width, share = (float(x) for x in shoulder)
        own = fields[..., -1]
        cf = own if bulge is None else (PLUME_SHOULDER_BULGE * (-np.sign(u) * bulge)
                                        + math.sqrt(max(0.0, 1.0 - PLUME_SHOULDER_BULGE ** 2)) * own)
        theta = _normal_ppf(float(np.clip(1.0 - share, 0.02, 0.98)))
        crisp = (_smoothstep((cf - theta) / PLUME_SHOULDER_SPAN + 0.5) * fade_w).astype(np.float32)
        # the cut's width: PLUME_SHOULDER_W_PX frame px (crisp at the frame's resolution), at most *width* sigma
        wu = np.clip(PLUME_SHOULDER_W_PX / np.maximum(sig_p, 1e-3), 0.02, max(width, 0.02)).astype(np.float32)
    if out is not None:
        out.update(base=base, u=u.astype(np.float32), crisp=crisp, wu=wu, order=float(order),
                   u_c=None if shoulder is None else float(shoulder[0]))
    dens = base * envelope_profile(u, float(order), crisp, wu, None if shoulder is None else float(shoulder[0]))
    return dens.astype(np.float32), (x0, y0, x1, y1), sp


def envelope_profile(u: np.ndarray, order: float, crisp: np.ndarray | None, wu: np.ndarray | None,
                     u_c: float | None) -> np.ndarray:
    """Round 4g P3h: :func:`plume_envelope`'s cross-section at the signed across-drift coordinate *u* (sigma
    units): ``exp(-0.5 |u| ** (2 order))``, cut to zero between ``u_c -+ wu / 2`` where *crisp* (ruling 20)."""
    u2 = u * u
    prof = np.exp(-0.5 * (u2 if float(order) == 1.0 else u2 ** float(order)))
    if crisp is not None and wu is not None and u_c is not None:
        prof = prof * (1.0 - crisp * _smoothstep((np.abs(u) - float(u_c)) / wu + 0.5))
    return prof.astype(np.float32)


def envelope_frame(fields: Mapping[str, Any], window: Sequence[int]) -> tuple[np.ndarray, np.ndarray | None,
                                                                         tuple[int, int]]:
    """Round 4g P3h (ruling 20): a :func:`plume_envelope` evaluated at the frame's resolution from its proxy's smooth
    fields (*fields*: its *out*) -- the axial density, the across-drift coordinate, the crispness and the cut's
    width resampled onto the frame *window*, the cross-section (:func:`envelope_profile`) taken there, so a crisp
    outline is crisp at the frame's pixels (the 256 px proxy of a large plume is 3-4 frame px a pixel).
    ``(density window, crispness window or None, (x0, y0))``."""
    x0, y0, x1, y1 = (int(v) for v in window)
    ww, wh = max(1, x1 - x0), max(1, y1 - y0)

    def up(a: np.ndarray | None) -> np.ndarray | None:
        if a is None:
            return None
        interp = cv2.INTER_AREA if ww < a.shape[1] else cv2.INTER_LINEAR
        return cv2.resize(a, (ww, wh), interpolation=interp)
    crisp = up(fields.get("crisp"))
    dens = up(fields["base"]) * envelope_profile(up(fields["u"]), float(fields.get("order", 1.0)), crisp,
                                                 up(fields.get("wu")), fields.get("u_c"))
    return dens.astype(np.float32), crisp, (x0, y0)


def envelope_window(proxy: np.ndarray, window: Sequence[int], scale: float = 1.0,
                    ) -> tuple[np.ndarray, tuple[int, int]]:
    """A :func:`plume_envelope` proxy resampled onto its frame *window* at frame *scale* (1: the frame; the
    low-resolution precheck's scale): ``(density window, (x0, y0))``."""
    x0, y0, x1, y1 = (int(round(int(v) * scale)) for v in window)  # never past the scaled frame's edge
    ww, wh = max(1, x1 - x0), max(1, y1 - y0)
    interp = cv2.INTER_AREA if ww < proxy.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(proxy, (ww, wh), interpolation=interp), (x0, y0)


def element_texture(alpha: np.ndarray, colour: np.ndarray,
                    ) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    """Round 4g P3g (ruling 16): an element as internal texture only.  ``(texture, colour, support bbox)``:
    the matte's band-pass log ratio (Gaussian blurs of :data:`ELEMENT_TEXTURE_BLUR` x its side), unit std over
    its dense support and weighted to zero outside it (its outline and cut sides never show); its colour blended
    to the alpha-weighted mean colour by the same weight; the bbox ``(x0, y0, x1, y1)`` of that support."""
    a = np.asarray(alpha, np.float32)
    side = float(max(a.shape))
    b1, b2 = (max(0.7, f * side) for f in ELEMENT_TEXTURE_BLUR)
    a1 = cv2.GaussianBlur(a, (0, 0), b1)
    a2 = cv2.GaussianBlur(a, (0, 0), b2)
    wsup = _smoothstep((a2 / max(float(a2.max()), 1e-6) - 0.15) / 0.35).astype(np.float32)
    t = np.clip(np.log((a1 + 0.02) / (a2 + 0.02)), -1.5, 1.5)
    ws = float(wsup.sum())
    col = np.asarray(colour, np.float32)
    cmean = (col * a[..., None]).sum((0, 1)) / max(float(a.sum()), 1e-6)
    if ws < 4.0:
        return (np.zeros_like(a), np.broadcast_to(np.clip(cmean, 0, 255), col.shape).astype(np.uint8).copy(),
                (0, 0, a.shape[1], a.shape[0]))
    mu = float((t * wsup).sum() / ws)
    sd = math.sqrt(max(float(((t - mu) ** 2 * wsup).sum() / ws), 1e-6))
    tex = ((t - mu) / sd * wsup).astype(np.float32)
    blend = np.clip(cmean + wsup[..., None] * (col - cmean), 0, 255).astype(np.uint8)
    ys, xs = np.nonzero(wsup >= 0.5)
    box = ((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs)
           else (0, 0, a.shape[1], a.shape[0]))
    return tex, blend, box


def envelope_shading(density: np.ndarray, thick: float, amp: float) -> np.ndarray:
    """Round 4g P3g: the lit-from-above factor of a plume's colour (:data:`ENVELOPE_LIT_AMP`): above 1 where the
    (blurred) log density rises downwards -- the upper face of the body and of each billow -- below 1 on the
    undersides, within :data:`SMOKE_SHADING`.  *thick*: the plume's mean thickness (px)."""
    peak = max(float(density.max()), 1e-6)
    b = max(1.0, ENVELOPE_LIT_BLUR * float(thick))
    ld = cv2.GaussianBlur(np.log(density.astype(np.float32) / peak + 0.02), (0, 0), b)
    gy = cv2.Sobel(ld, cv2.CV_32F, 0, 1, ksize=3) * np.float32(0.125 * b)
    return np.clip(np.exp(float(amp) * np.tanh(ENVELOPE_LIT_GAIN * gy)), *SMOKE_SHADING).astype(np.float32)


_DENSE_DEPTH = -math.log(1.0 - LABEL_MIN_ALPHA)


def depth_scale(density: np.ndarray, alpha_p95: float, *, presorted: bool = False) -> float:
    """``k`` such that ``alpha = 1 - exp(-k * density)`` has its 95th percentile over the plume (alpha >=
    :data:`LABEL_MIN_ALPHA`) at *alpha_p95* (bisection on log k; *presorted*: ascending positive values)."""
    v = density if presorted else np.sort(density[density > 1e-3], axis=None)
    n = len(v)
    if n == 0:
        return 1.0
    target = -math.log(1.0 - min(float(alpha_p95), 0.999))
    lo, hi = math.log(0.02), math.log(1000.0)
    for _ in range(20):  # R2 (round 4f): 20 halvings of log k's range (was 36): ~1e-5 relative
        mid = 0.5 * (lo + hi)
        k = math.exp(mid)
        i0 = int(np.searchsorted(v, _DENSE_DEPTH / k))
        if i0 >= n or k * float(v[min(n - 1, i0 + int(0.95 * (n - i0)))]) < target:
            lo = mid
        else:
            hi = mid
    return math.exp(hi)


def depth_alpha(density: np.ndarray, k: float) -> np.ndarray:
    """Opacity of smoke of this density at depth scale *k* (never above :data:`ALPHA_CAP`)."""
    return np.minimum(1.0 - np.exp(-float(k) * density), ALPHA_CAP).astype(np.float32)


def scatter_composite(frame: np.ndarray, alpha: np.ndarray, colour: np.ndarray, xy: tuple[int, int],
                      sigma: float, gain: float = SCATTER_GAIN) -> np.ndarray:
    """The window of *frame* at *xy* seen through smoke (F2): in linear light,
    ``alpha * C + (1 - alpha) * B'``, where ``B'`` is the background mixed with its
    *sigma*-px blur by ``1 - (1 - alpha) ** gain`` (forward scattering: thick smoke
    hides the background's detail, not only its contrast).  *colour*: sRGB, window-sized."""
    x0, y0 = xy
    hh, ww = alpha.shape
    fh, fw = frame.shape[:2]
    pad = int(math.ceil(3.0 * sigma)) if sigma > 0.3 else 0
    px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
    px1, py1 = min(fw, x0 + ww + pad), min(fh, y0 + hh + pad)
    lin = to_linear(frame[py0:py1, px0:px1])
    sl = (slice(y0 - py0, y0 - py0 + hh), slice(x0 - px0, x0 - px0 + ww))
    a = np.clip(alpha, 0.0, 1.0).astype(np.float32)[..., None]
    bg = lin[sl]
    if pad:
        blur = cv2.GaussianBlur(lin, (0, 0), float(sigma))[sl]
        bg = bg + (1.0 - (1.0 - a) ** gain) * (blur - bg)
    out = a * to_linear(np.broadcast_to(np.asarray(colour, np.float32), bg.shape)) + (1.0 - a) * bg
    return np.clip(to_srgb(out) + 0.5, 0, 255).astype(np.uint8)


def _row_extremes(mask: np.ndarray) -> np.ndarray:
    """Round 4g P3j: the outermost set cell of each row of a bool *mask* (both ends), as ``(x, y)`` float64 points --
    a superset of the mask's convex hull vertices (any linear map takes the same extremes on both)."""
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return np.zeros((0, 2), np.float64)
    sub = mask[rows]
    x0 = np.argmax(sub, axis=1)
    x1 = sub.shape[1] - 1 - np.argmax(sub[:, ::-1], axis=1)
    return np.concatenate([np.column_stack([x0, rows]), np.column_stack([x1, rows])]).astype(np.float64)


def close_lateral_weight(box_share: float) -> float:
    """Round 4g P3j (ruling 34): how far a source covering *box_share* of its frame is a close source whose plume
    rises beside it -- 0 under :data:`CLOSE_LATERAL_SHARE` [0], 1 from [1], log-linear between."""
    lo, hi = (math.log(v) for v in CLOSE_LATERAL_SHARE)
    return float(np.clip((math.log(max(float(box_share), 1e-6)) - lo) / max(hi - lo, 1e-6), 0.0, 1.0))


def plume_geometry() -> str:
    """Round 4g P3k (ruling 38): the configured :data:`PLUME_GEOMETRY` (``"occluded"`` / ``"fitted"``)."""
    if PLUME_GEOMETRY not in PLUME_GEOMETRIES:
        raise ValueError(f"unknown PLUME_GEOMETRY {PLUME_GEOMETRY!r}")
    return PLUME_GEOMETRY


def close_size_source(box_share: float) -> bool:
    """Round 4g P3k (ruling 38, variant B): whether a source covering *box_share* of its frame draws its plume's
    size from the real close plumes (:data:`CLOSE_SIZE_SHARE`, ``"occluded"`` geometry only)."""
    lo, hi = CLOSE_SIZE_SHARE
    return plume_geometry() == "occluded" and lo <= float(box_share) <= hi


def close_size_draw(z1: float, z2: float) -> tuple[float, float]:
    """Round 4g P3k (ruling 38, variant B): ``(dense length in box widths, dense height in box heights)`` of a close
    source's plume from two independent standard normals: the real close plumes' width / box
    (:data:`CLOSE_SIZE_WIDTH`) and area / box (:data:`CLOSE_SIZE_AREA`) at normal scores correlated
    :data:`CLOSE_SIZE_RHO`; the height is the area over :data:`SIM_FILL` x the width."""
    za = CLOSE_SIZE_RHO * float(z1) + math.sqrt(1.0 - CLOSE_SIZE_RHO ** 2) * float(z2)
    width = _quantile_at(_normal_cdf(float(z1)), CLOSE_SIZE_WIDTH)
    area = _quantile_at(_normal_cdf(za), CLOSE_SIZE_AREA)
    return width, area / (SIM_FILL * width)


def occlude_below(a: np.ndarray, y0: float, line: float | None) -> np.ndarray:
    """Round 4g P3k (ruling 38, variant B): *a* (a window whose top row sits at frame row *y0*) with everything at
    and below frame row *line* hidden -- the camera's own hood occludes the smoke behind it (``None``: no hood)."""
    if line is None:
        return a
    r = int(math.ceil(float(line) - float(y0)))
    if r >= a.shape[0]:
        return a
    out = a.copy()
    out[max(r, 0):] = 0.0
    return out


def sim_plume_knots(box_share: float) -> tuple[float, float]:
    """Round 4g P3i: ``(dense length median in box widths, dense height median in box heights)`` of a sim plume
    from a box covering *box_share* of its frame (:data:`SIM_PLUME_BY_BOX_SHARE`, log-linear in the share, flat
    outside)."""
    xs = [math.log(k[0]) for k in SIM_PLUME_BY_BOX_SHARE]
    x = math.log(max(float(box_share), 1e-6))
    return (math.exp(float(np.interp(x, xs, [math.log(k[1]) for k in SIM_PLUME_BY_BOX_SHARE]))),
            math.exp(float(np.interp(x, xs, [math.log(k[2]) for k in SIM_PLUME_BY_BOX_SHARE]))))


def sim_column_density(dens: np.ndarray, extent: Mapping[str, float],
                       source: Sequence[float] | None = None) -> np.ndarray:
    """Round 4g P3i: a 2D sim snapshot as the column density a camera sees through a 3D plume.  A 2D flow keeps
    thin, sharp filaments (vortex sheets stretched in the plane) that a plume's depth averages away along the line
    of sight; the snapshot is blurred at :data:`SIM_COLUMN_REL` x its height (cells) and blended with itself
    geometrically (:data:`SIM_COLUMN_KEEP` of its own log density kept): the billows, puffs and gaps stay, the
    worm-like filaments go.  A slice also over-concentrates the jet's near field (a 3D jet spreads in depth too):
    the density is compressed to the power :data:`SIM_COLUMN_GAMMA`.  With the exhaust's cell *source* ``(x, y)``
    the near field is diffused first (:data:`SIM_NEAR_REL`, :data:`SIM_NEAR_BLUR`) and the column's blur grows with
    the distance from it (:data:`SIM_DEPTH_SPREAD`, round 4g P3l: a turbulent plume's linear spreading)."""
    span = float(extent["up"] + extent["down"])
    sig = max(0.5, SIM_COLUMN_REL * span)
    d = np.asarray(dens, np.float32)
    r = None
    if source is not None:
        yy, xx = np.ogrid[:d.shape[0], :d.shape[1]]
        r = np.sqrt((xx - float(source[0])) ** 2 + (yy - float(source[1])) ** 2).astype(np.float32)
    if r is not None and SIM_NEAR_REL > 0.0:
        r0 = max(1.0, SIM_NEAR_REL * span)
        wgt = np.exp(-(r * r) / (2.0 * r0 * r0)).astype(np.float32)
        d = wgt * cv2.GaussianBlur(d, (0, 0), SIM_NEAR_BLUR * sig) + (1.0 - wgt) * d
    if r is not None and SIM_DEPTH_SPREAD > 0.0:
        b = depth_spread_blur(d, np.sqrt(sig * sig + (SIM_DEPTH_SPREAD * r) ** 2), sig)
    else:
        b = cv2.GaussianBlur(d, (0, 0), sig)
    out = np.exp(SIM_COLUMN_KEEP * np.log(d + 1e-4) + (1.0 - SIM_COLUMN_KEEP) * np.log(b + 1e-4)) - 1e-4
    pos = out > 1e-4
    if pos.any():  # the faint far field off (SIM_COLUMN_FLOOR), before the compression lifts it
        out = out - SIM_COLUMN_FLOOR * float(np.percentile(out[pos], 99.9))
    out = np.maximum(out, 0.0) ** SIM_COLUMN_GAMMA
    h, w = out.shape
    if SIM_COLUMN_TAPER > 0 and min(h, w) > 2 * SIM_COLUMN_TAPER + 2:  # zero at the crop's edges
        ramp = np.clip(np.minimum(np.arange(h), np.arange(h)[::-1]) / float(SIM_COLUMN_TAPER), 0.0, 1.0)
        out *= ramp[:, None].astype(np.float32)
        ramp = np.clip(np.minimum(np.arange(w), np.arange(w)[::-1]) / float(SIM_COLUMN_TAPER), 0.0, 1.0)
        out *= ramp[None, :].astype(np.float32)
    pos = out > 1e-4
    return (out / max(float(np.percentile(out[pos], 99.9)) if pos.any() else 1.0, 1e-6)).astype(np.float32)


def depth_spread_blur(d: np.ndarray, sigma: np.ndarray, sig0: float) -> np.ndarray:
    """Round 4g P3l: *d* blurred at the per-pixel Gaussian *sigma* (>= *sig0*): blurs at :data:`SIM_DEPTH_STEPS`
    levels per octave from *sig0* up, linearly interpolated in log2 sigma."""
    sig0 = max(float(sig0), 0.3)
    lv = np.log2(np.maximum(sigma, sig0) / sig0) * float(SIM_DEPTH_STEPS)
    top = int(math.ceil(float(lv.max()))) if lv.size else 0
    levels = [cv2.GaussianBlur(d, (0, 0), sig0 * 2.0 ** (j / float(SIM_DEPTH_STEPS))) for j in range(top + 1)]
    if top == 0:
        return levels[0]
    j0 = np.clip(np.floor(lv).astype(np.int32), 0, top - 1)
    t = np.clip(lv - j0, 0.0, 1.0).astype(np.float32)
    stack = np.stack(levels)
    lo = np.take_along_axis(stack, j0[None], 0)[0]
    hi = np.take_along_axis(stack, (j0 + 1)[None], 0)[0]
    return ((1.0 - t) * lo + t * hi).astype(np.float32)


def sim_sponge_fade(dens: np.ndarray, crop: Sequence[int], grid: Sequence[int], sponge: int) -> tuple[np.ndarray, float]:
    """Round 4g P3i: a stored snapshot (*crop* ``[x0, y0, x1, y1]`` of a *grid* ``(rows, cols)`` domain) faded to zero
    towards the domain's sponge band (smoothstep over :data:`SIM_SPONGE_FADE` cells, zero at *sponge* cells from the
    border), and its peak share on the line :data:`SIM_SPONGE_LINE` cells from the border (:data:`SIM_SPONGE_MAX`)."""
    x0, y0, x1, y1 = (int(v) for v in crop)
    gh, gw = int(grid[0]), int(grid[1])
    d = np.asarray(dens, np.float32)
    ys, xs = np.arange(y0, y0 + d.shape[0]), np.arange(x0, x0 + d.shape[1])
    dy, dx = np.minimum(ys, gh - 1 - ys), np.minimum(xs, gw - 1 - xs)
    edge = 0.0
    k = SIM_SPONGE_LINE
    for line in (dy == k, dy == gh - 1 - k):
        if line.any():
            edge = max(edge, float(d[line].max()))
    for line in (dx == k, dx == gw - 1 - k):
        if line.any():
            edge = max(edge, float(d[:, line].max()))

    def ramp(v: np.ndarray) -> np.ndarray:
        t = np.clip((v - float(sponge)) / float(max(SIM_SPONGE_FADE, 1)), 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    return d * ramp(dy)[:, None] * ramp(dx)[None, :], edge


def sim_snapshot_density(dens: np.ndarray, row: Mapping[str, Any], grid: Sequence[int], sponge: int,
                         ) -> tuple[np.ndarray, np.ndarray, str | None, tuple[float, float]]:
    """Round 4g P3i: a stored sim snapshot's (*dens*: density over its peak; *row*: its library row) column density
    (:func:`sim_column_density`) at :data:`SIM_RES` of its grid, faded out towards the sim's sponge band
    (:func:`sim_sponge_fade`) and padded for the column's blurs (never cut at the stored crop), its sorted positive
    values, why it is not used (``"boxed"`` / ``"chain"``, :data:`SIM_SPONGE_MAX`, :data:`SIM_THICK_MIN`) or None,
    and the exhaust's pixel-centre position in it."""
    d, edge = sim_sponge_fade(dens, row["crop"], grid, sponge)
    if SIM_RES < 1.0:
        d = cv2.resize(d, (max(2, int(round(d.shape[1] * SIM_RES))), max(2, int(round(d.shape[0] * SIM_RES)))),
                       interpolation=cv2.INTER_AREA)
    ext = {k: SIM_RES * float(v) for k, v in row["extent"].items() if k != "aspect"}
    sig = SIM_COLUMN_REL * (ext["up"] + ext["down"])
    sx, sy = SIM_RES * float(row["source"][0]), SIM_RES * float(row["source"][1])
    far = math.hypot(max(sx, d.shape[1] - sx), max(sy, d.shape[0] - sy))  # the crop's farthest corner from the exhaust
    # padded for the column's blurs: the near field's, and the depth spread's at the farthest smoke (2.5 sigma)
    pad = int(math.ceil(max(2.0 * max(SIM_NEAR_BLUR, 1.0) * sig, 2.5 * math.hypot(sig, SIM_DEPTH_SPREAD * far)))) + 2
    d = np.pad(d, pad)
    src = (SIM_RES * float(row["source"][0]) - 0.5 + pad, SIM_RES * float(row["source"][1]) - 0.5 + pad)
    d = sim_column_density(d, ext, src)
    why = "boxed" if edge > SIM_SPONGE_MAX else ("chain" if sim_thickness(d) < SIM_THICK_MIN else None)
    return d, np.sort(d[d > 1e-3], axis=None), why, src


def sim_filter_spec() -> dict[str, Any]:
    """Round 4g P3j (ruling 35): the snapshot verdict's definition (:func:`sim_snapshot_density`), recorded in a
    library filtered at build time -- a generator whose verdict differs filters the library's picks itself."""
    return {"verdict": "boxed/chain", "res": SIM_RES, "sponge_line": SIM_SPONGE_LINE, "sponge_max": SIM_SPONGE_MAX,
            "sponge_fade": SIM_SPONGE_FADE, "thick_min": SIM_THICK_MIN, "column": [SIM_COLUMN_REL, SIM_COLUMN_KEEP,
            SIM_COLUMN_GAMMA, SIM_COLUMN_FLOOR, SIM_COLUMN_TAPER], "near": [SIM_NEAR_REL, SIM_NEAR_BLUR],
            "depth": [SIM_DEPTH_SPREAD, SIM_DEPTH_STEPS]}


def sim_snapshot_verdict(dens: np.ndarray, row: Mapping[str, Any], grid: Sequence[int], sponge: int) -> str | None:
    """Round 4g P3j (ruling 35): why a stored snapshot is not used (:func:`sim_snapshot_density`), or None -- the
    build-time filter of :func:`plume_sim.build_library`."""
    return sim_snapshot_density(dens, row, grid, sponge)[2]


def sim_thickness(dens: np.ndarray, alpha_p95: float = 0.8) -> float:
    """Round 4g P3i: the mean thickness (2 x area / perimeter) of a column density's dense matte (at depth scale
    *alpha_p95*) over its longest side -- a chain of puffs is thin (:data:`SIM_THICK_MIN`)."""
    pos = dens[dens > 1e-3]
    if pos.size < 20:
        return 0.0
    k = depth_scale(np.sort(pos, axis=None), alpha_p95, presorted=True)
    dense = (dens >= _DENSE_DEPTH / k).astype(np.uint8)
    area = float(dense.sum())
    if area < 12:
        return 0.0
    perim = float((dense.astype(bool) & ~cv2.erode(dense, np.ones((3, 3), np.uint8)).astype(bool)).sum())
    ys, xs = np.nonzero(dense)
    side = max(int(xs.max() - xs.min()) + 1, int(ys.max() - ys.min()) + 1)
    return 2.0 * area / max(perim, 1.0) / float(side)


def _l_of_y(y: float) -> float:
    """L* of a grey of linear luminance *y*."""
    return float(cv2.cvtColor(to_srgb(np.full(3, max(float(y), 0.0), np.float32))[None, None] / 255.0,
                              cv2.COLOR_BGR2Lab)[0, 0, 0])


def ambient_light(frame: np.ndarray) -> dict[str, Any]:
    """Round 4g P3i (ruling 27) / P3j (ruling 33): the light a plume in this scene in-scatters.  ``"rgb"`` / ``"y"`` /
    ``"l"``: the ambient -- the mean over every direction, the upper and lower hemispheres at equal solid angle: the
    frame's upper half (sky, buildings, trees as seen from the road) and its lower half (the ground), in linear
    light; ``"sky_rgb"`` / ``"sky_y"`` / ``"sky_l"``: the sky / sun -- the brightest :data:`AMBIENT_SKY_Q` share of
    the frame's upper :data:`AMBIENT_SKY_BAND`; ``"upper_l"``, ``"ground_l"``.  Linear BGR in 0-1."""
    fh, fw = frame.shape[:2]
    s = min(1.0, AMBIENT_PROXY_PX / float(max(fh, fw)))
    small = frame if s >= 1.0 else cv2.resize(frame, (max(2, int(round(fw * s))), max(2, int(round(fh * s)))),
                                              interpolation=cv2.INTER_AREA)
    lin = to_linear(small).reshape(small.shape[0], small.shape[1], 3)
    y = 0.114 * lin[..., 0] + 0.587 * lin[..., 1] + 0.299 * lin[..., 2]
    top = max(1, int(round(AMBIENT_SKY_BAND * small.shape[0])))
    yt, lt = y[:top].reshape(-1), lin[:top].reshape(-1, 3)
    thr = float(np.quantile(yt, 1.0 - AMBIENT_SKY_Q))
    sky = lt[yt >= thr].mean(0).astype(np.float32)
    half = max(1, small.shape[0] // 2)
    upper = lin[:half].reshape(-1, 3).mean(0)
    ground = lin[half:].reshape(-1, 3).mean(0) if small.shape[0] > half else upper
    rgb = (0.5 * upper + 0.5 * ground).astype(np.float32)

    def y_of(c: np.ndarray) -> float:
        return float(0.114 * c[0] + 0.587 * c[1] + 0.299 * c[2])
    yy, ys = y_of(rgb), y_of(sky)
    yg = y[half:] if small.shape[0] > half else y[:half]
    return {"rgb": rgb, "y": yy, "l": _l_of_y(yy), "sky_rgb": sky, "sky_y": ys, "sky_l": _l_of_y(ys),
            "upper_l": _l_of_y(y_of(upper)), "ground_l": _l_of_y(y_of(ground)),
            "ground_q": float(np.quantile(yg, LOCAL_LIGHT_Q))}


def ambient_smoke_lab(l_star: float, ambient: Mapping[str, Any], desat: float) -> np.ndarray:
    """Round 4g P3i: the Lab of smoke of lightness *l_star* lit by *ambient* (:func:`ambient_light`): the ambient
    light desaturated to *desat* of its chroma (about its luminance), scaled (the smoke's albedo) to that
    lightness."""
    rgb = np.asarray(ambient["rgb"], np.float32)
    yy = max(float(ambient["y"]), 1e-4)
    grey = yy + float(desat) * (rgb - yy)
    lab = cv2.cvtColor(to_srgb(np.clip(grey / max(float(grey.max()), 1e-4), 0.0, 1.0))[None, None] / 255.0,
                       cv2.COLOR_BGR2Lab)[0, 0].astype(np.float64)
    k = float(l_star) / max(float(lab[0]), 1e-3)
    return np.array([float(l_star), float(lab[1]) * k, float(lab[2]) * k], np.float64)


def albedo_bounds_l(ambient: Mapping[str, Any], polarity: str, shade: float = 1.0) -> tuple[float, float]:
    """Round 4g P3j (ruling 33): the L* range of the light a smoke of *polarity* in-scatters in this scene -- its
    albedo range x the light on it: soot (``"dark"``) :data:`SOOT_ALBEDO` x the ambient (darker than the ambient
    grey); mist (``"light"``) from :data:`MIST_ALBEDO` [0] x the ambient (its shaded side) to [1] x the sky / sun.
    Round 4g P3m (ruling 62, class 6): a mist in shade is lit by the light where it is -- *shade*
    (:func:`local_shade`, at most 1) scales the light on it; soot is unchanged."""
    if polarity == "dark":
        return (_l_of_y(SOOT_ALBEDO[0] * float(ambient["y"])), _l_of_y(SOOT_ALBEDO[1] * float(ambient["y"])))
    k = float(np.clip(shade, LOCAL_SHADE_MIN, 1.0))
    lo = _l_of_y(MIST_ALBEDO[0] * k * float(ambient["y"]))
    hi = _l_of_y(MIST_ALBEDO[1] * k * max(float(ambient["sky_y"]), float(ambient["y"])))
    return min(lo, hi), hi


def local_shade(frame: np.ndarray, rect: Sequence[int], ambient: Mapping[str, Any]) -> float:
    """Round 4g P3m (ruling 62, class 6): how much of the scene's light falls where a plume is -- the brightest
    surfaces around it against the brightest of the frame's ground (the :data:`LOCAL_LIGHT_Q` quantile of linear
    luminance, white-patch / Retinex lightness, Land & McCann 1971: the brightest surface in view sets the light
    level, whatever the darker surfaces' own reflectance).  Around = *rect* (frame px, ``x0, y0, x1, y1``) grown by
    :data:`LOCAL_LIGHT_SPAN` of its size on every side, at the ambient's proxy resolution.  At most 1 (a plume in
    open light keeps the scene's light), at least :data:`LOCAL_SHADE_MIN`."""
    fh, fw = frame.shape[:2]
    x0, y0, x1, y1 = (int(v) for v in rect)
    gx, gy = int(round(LOCAL_LIGHT_SPAN * (x1 - x0))), int(round(LOCAL_LIGHT_SPAN * (y1 - y0)))
    wx0, wy0, wx1, wy1 = max(0, x0 - gx), max(0, y0 - gy), min(fw, x1 + gx), min(fh, y1 + gy)
    if wx1 - wx0 < 2 or wy1 - wy0 < 2:
        return 1.0
    s = min(1.0, AMBIENT_PROXY_PX / float(max(fh, fw)))
    win = frame[wy0:wy1, wx0:wx1]
    if s < 1.0:
        win = cv2.resize(win, (max(2, int(round(win.shape[1] * s))), max(2, int(round(win.shape[0] * s)))),
                         interpolation=cv2.INTER_AREA)
    lin = to_linear(win).reshape(-1, 3)
    y = 0.114 * lin[:, 0] + 0.587 * lin[:, 1] + 0.299 * lin[:, 2]
    ref = float(ambient.get("ground_q", 0.0))
    if ref <= 1e-4:
        return 1.0
    return float(np.clip(float(np.quantile(y, LOCAL_LIGHT_Q)) / ref, LOCAL_SHADE_MIN, 1.0))


_SOOT_TAU = np.linspace(0.0, 8.0, 801)
_SOOT_G: np.ndarray | None = None


def soot_inscatter(alpha: np.ndarray) -> np.ndarray:
    """Round 4g P3j (ruling 33): the share of the light a soot pixel of opacity *alpha* in-scatters against a thin
    veil's -- single scattering (albedo << 1) in a plane-parallel layer of optical depth ``tau = -ln(1 - alpha)``,
    isotropic phase function, lit by isotropic light on both faces and seen face-on::

        g(tau) = 1/2 int_0^tau [E2(t) + E2(tau - t)] e^-t dt / (1 - e^-tau)

    (E2 the exponential integral; 48-node Gauss-Legendre in the direction cosine, tabulated): 1 at tau -> 0, 0.48 at
    alpha 0.5, 0.25 at alpha 0.86, (1 - ln 2) / 2 = 0.153 for an opaque layer (:data:`SOOT_SELF_SHADOW`)."""
    global _SOOT_G
    if _SOOT_G is None:
        x, w = np.polynomial.legendre.leggauss(48)
        mu, wm = 0.5 * (x + 1.0), 0.5 * w
        tau = np.maximum(_SOOT_TAU, 1e-6)[:, None]
        t1 = mu * (1.0 - np.exp(-tau * (1.0 + mu) / mu)) / (1.0 + mu)
        t2 = mu * (np.exp(-tau) - np.exp(-tau / mu)) / (1.0 - mu)
        g = 0.5 * ((t1 + t2) * wm).sum(axis=1) / np.maximum(1.0 - np.exp(-tau[:, 0]), 1e-9)
        g[0] = 1.0
        _SOOT_G = g.astype(np.float32)
    tau = -np.log1p(-np.clip(np.asarray(alpha, np.float32), 0.0, 0.9997))
    return np.interp(tau, _SOOT_TAU, _SOOT_G).astype(np.float32)


def ambient_whiteness_l(ambient: Mapping[str, Any]) -> float:
    """Round 4g P3i (ruling 27) / P3j (ruling 33): the lightest a smoke can be in this scene -- a mist's in-scattered
    light is at most :data:`MIST_ALBEDO` [1] of the sky / sun's luminance (L*), whatever the ground."""
    return albedo_bounds_l(ambient, "light")[1]


def hybrid_texture(alpha: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Round 4g P3i (ruling 27, hybrid): a real element's fine texture at its native resolution -- the band-pass
    log ratio of its matte (Gaussian blurs of :data:`HYBRID_TEXTURE_BLUR` px), unit std over its dense interior --
    cropped to that interior's bbox ``(x0, y0, x1, y1)`` (its outline and cut sides never show)."""
    a = np.asarray(alpha, np.float32)
    a1 = cv2.GaussianBlur(a, (0, 0), HYBRID_TEXTURE_BLUR[0])
    a2 = cv2.GaussianBlur(a, (0, 0), HYBRID_TEXTURE_BLUR[1])
    t = np.log((a1 + 0.02) / (a2 + 0.02))
    inner = cv2.erode((a2 >= 0.35 * max(float(a2.max()), 1e-6)).astype(np.uint8),
                      _ellipse(2.0 * HYBRID_TEXTURE_BLUR[1] + 1.0)).astype(bool)
    if int(inner.sum()) < 64:
        return np.zeros((2, 2), np.float32), (0, 0, 0, 0)
    ys, xs = np.nonzero(inner)
    x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    v = t[inner]
    tex = (t[y0:y1, x0:x1] - float(v.mean())) / max(float(v.std()), 1e-3)
    # outside the interior (inside its bbox) the texture fades to zero: no outline inside the tiling
    w = cv2.GaussianBlur(inner[y0:y1, x0:x1].astype(np.float32), (0, 0), 2.0)
    return np.clip(tex * w, -3.0, 3.0).astype(np.float32), (x0, y0, x1, y1)


def tile_texture(tex: np.ndarray, shape: tuple[int, int], rng: np.random.Generator) -> tuple[np.ndarray, dict[str, Any]]:
    """Round 4g P3i: *tex* laid over a window of *shape* at one texture px per frame px (never enlarged),
    mirrored past its border, at a random offset and flip."""
    th, tw = tex.shape
    flip = bool(rng.random() < 0.5)
    dx, dy = float(rng.uniform(0.0, tw)), float(rng.uniform(0.0, th))
    src = np.ascontiguousarray(tex[:, ::-1] if flip else tex)
    m = np.array([[1.0, 0.0, -dx], [0.0, 1.0, -dy]], np.float32)
    out = cv2.warpAffine(src, m, (int(shape[1]), int(shape[0])), flags=cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_REFLECT_101)
    return out, {"flip": flip, "offset": [round(dx, 1), round(dy, 1)]}


def tile_structure(tile: np.ndarray) -> dict[str, float]:
    """F3 internal-structure statistics of a 256-px tile: std of L* and of its 2-12 px band-pass."""
    l_star = cv2.cvtColor(tile.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[..., 0]
    mid = cv2.GaussianBlur(l_star, (0, 0), 2.0) - cv2.GaussianBlur(l_star, (0, 0), 12.0)
    return {"L_std": float(l_star.std()), "mid": float(mid.std())}


def _count_in(mask: np.ndarray, xy: tuple[int, int], rect: Sequence[float]) -> tuple[int, int]:
    """``(set pixels of *mask* at *xy* inside frame rectangle *rect* (x, y, w, h), the rectangle's area)``."""
    x0, y0 = xy
    hh, ww = mask.shape
    rx, ry, rw, rh = rect
    ix0, ix1 = int(np.clip(round(rx) - x0, 0, ww)), int(np.clip(round(rx + rw) - x0, 0, ww))
    iy0, iy1 = int(np.clip(round(ry) - y0, 0, hh)), int(np.clip(round(ry + rh) - y0, 0, hh))
    return int(mask[iy0:iy1, ix0:ix1].sum()), max(int(round(rw)) * int(round(rh)), 1)


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / max(a[2] * a[3] + b[2] * b[3] - inter, 1e-9)


def placement_problem(alpha: np.ndarray, xy: tuple[int, int], box: Sequence[float], *, stack: bool,
                      others: Sequence[Sequence[float]] = (), people: Sequence[Sequence[float]] = (),
                      ego_y: float | None = None, frame_hw: Sequence[int] | None = None,
                      slack: float = 1.0, rear: bool = False, body_line: float = BODY_LINE,
                      open_side: float | None = None) -> str | None:
    """The first F1 placement rule (see :data:`BODY_LINE`) a plume breaks, or ``None``.

    *alpha* is the plume's effective alpha (opacity applied) with its top-left
    at *xy*; *box* the source vehicle, *others* every other detection and
    *people* the person boxes (all frame px, x / y / w / h); *ego_y* the
    frame row below which the camera's own vehicle shows (``None``: none);
    *frame_hw* the frame's height and width (the edge-strip rule).  *slack* (>= 1) loosens every
    limit by that factor (the pre-turbulence precheck: only clear failures).  *rear* (a rear-view source,
    round 4g): :data:`REAR_SIDE_REACH` holds (``"side"``).  *body_line*: the share of the box height from its
    bottom the plume may overlap (:data:`BODY_LINE`; :data:`BODY_LINE_NEAR` for a rear or rear three-quarter
    source, round 4g P3h ruling 22).  *open_side* (round 4g P3m, ruling 60: -1 left, +1 right): the frame's side a
    side source's plume trails out of -- it hides the plume there (:data:`SIDE_FRAME_OCCLUDES`), so its edge band
    is no limit.
    """
    dense = alpha >= LABEL_MIN_ALPHA
    n_dense = int(dense.sum())
    if n_dense == 0:
        return None
    x0, y0 = xy
    bx, by, bw, bh = box
    rows, cols = np.any(dense, axis=1), np.any(dense, axis=0)
    r0, r1 = int(np.argmax(rows)), len(rows) - int(np.argmax(rows[::-1]))
    c0, c1 = int(np.argmax(cols)), len(cols) - int(np.argmax(cols[::-1]))
    sl = float(slack) - 1.0  # extra room, x the box size
    side_reach, extent_w, extent_h, rise_top, below_max = plume_spread_knots(
        None if frame_hw is None else bw * bh / float(frame_hw[0] * frame_hw[1]))
    if c1 - c0 > (1.0 + sl) * extent_w * bw or r1 - r0 > (1.0 + sl) * (PLUME_MAX_EXTENT[2] if stack else extent_h) * bh:
        return "extent"
    if not stack and y0 + r0 < by - (ROOF_MARGIN + sl) * bh:
        return "roof"
    if not stack and y0 + r0 < by + (rise_top - sl) * bh:
        return "rise"
    if not stack and y0 + r1 > by + (1.0 + below_max + sl) * bh:
        return "reach"
    if rear and not stack:
        reach = (side_reach + sl) * bw
        lo, hi = int(math.floor(bx - reach)) - x0, int(math.ceil(bx + bw + reach)) - x0
        out = int(dense[:, :max(0, lo)].sum()) + int(dense[:, max(0, hi):].sum())
        if out > slack * REAR_SIDE_MAX_SHARE * n_dense:
            return "side"
    top = by + (STACK_BODY_TOP * bh if stack else 0.0)
    body_bottom = by + (1.0 - float(body_line)) * bh
    if body_bottom > top and _count_in(dense, xy, (bx, top, bw, body_bottom - top))[0] > slack * BODY_MAX_SHARE * n_dense:
        return "body"
    for o in others:
        if _iou(o, box) >= 0.5:
            continue  # the source itself (or a duplicate detection of it)
        # Round 4d (D2): the whole box and the ground just under it (OTHER_BELOW): a plume running
        # under a neighbouring car (between its wheels, over its shadow) reads as pasted.
        n_in, area = _count_in(dense, xy, (o[0], o[1], o[2], (1.0 + OTHER_BELOW) * o[3]))
        if n_in > slack * OTHER_BODY_MAX_SHARE * n_dense or n_in > slack * OTHER_BOX_MAX_COVER * area:
            return "other_body"
    faint = alpha >= IGNORE_MIN_ALPHA
    for p in people:
        px, py, pw, ph = p
        rect = (px - PERSON_PAD * pw, py - PERSON_PAD * ph, pw * (1.0 + 2.0 * PERSON_PAD),
                ph * (1.0 + PERSON_PAD + PERSON_BELOW))
        n, area = _count_in(faint, xy, rect)
        if n > PEOPLE_MAX_SHARE * area:
            return "people"
    if ego_y is not None:
        below = int(faint[max(0, int(math.ceil(ego_y)) - y0):].sum())
        if below > EGO_MAX_SHARE * max(int(faint.sum()), 1):
            return "ego"
    if frame_hw is not None:
        fh, fw = (float(v) for v in frame_hw[:2])
        bottom = int(dense[max(0, int(fh * (1.0 - FRAME_EDGE_BAND)) - y0):].sum())
        left = 0 if (open_side is not None and open_side < 0) else \
            int(dense[:, :max(0, int(math.ceil(fw * FRAME_EDGE_BAND)) - x0)].sum())
        right = 0 if (open_side is not None and open_side > 0) else \
            int(dense[:, max(0, int(fw * (1.0 - FRAME_EDGE_BAND)) - x0):].sum())
        if max(bottom, left, right) > slack * FRAME_EDGE_MAX_SHARE * n_dense:
            return "frame_edge"
    return None


def source_body_line(view: str | None, view_label: str | None, stack: bool) -> float:
    """The share of a source's box height (from its bottom) its plume may overlap (:func:`placement_problem`):
    :data:`BODY_LINE_NEAR` for a rear or rear three-quarter source (round 4g P3h ruling 22, P3i ruling 29: 60%),
    else :data:`BODY_LINE`."""
    near = not stack and (view == "r" or view_label in NEAR_BODY_VIEW_LABELS)
    return BODY_LINE_NEAR if near else BODY_LINE


def mask_share_in_box(mask: np.ndarray, xy: tuple[int, int], box: Sequence[float]) -> float:
    """Share of *mask* (a window at frame position *xy*) inside the ``(x, y, w, h)`` *box*."""
    n = int(mask.sum())
    if n == 0:
        return 0.0
    x0, y0 = xy
    hh, ww = mask.shape
    bx, by, bw, bh = box
    ix0, ix1 = int(np.clip(round(bx) - x0, 0, ww)), int(np.clip(round(bx + bw) - x0, 0, ww))
    iy0, iy1 = int(np.clip(round(by) - y0, 0, hh)), int(np.clip(round(by + bh) - y0, 0, hh))
    return float(mask[iy0:iy1, ix0:ix1].sum()) / n


def plume_body_problem(alpha: np.ndarray, xy: tuple[int, int], origin: Sequence[float], box: Sequence[float],
                       ) -> str | None:
    """Round 4f (G5): ``"fragments"``, ``"detached"`` or ``"ribbon"`` when the dense matte (alpha >=
    :data:`LABEL_MIN_ALPHA`) at frame position *xy* is not one plume body from *origin* (see
    :data:`PLUME_MAIN_SHARE`), else ``None``."""
    dense = (alpha >= LABEL_MIN_ALPHA).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(dense, connectivity=8)
    if n <= 1:
        return None
    areas = st[1:, cv2.CC_STAT_AREA].astype(np.float64)
    main = int(np.argmax(areas)) + 1
    if areas[main - 1] < PLUME_MAIN_SHARE * areas.sum():
        return "fragments"
    ys, xs = np.nonzero(lab == main)
    bh = max(float(box[3]), 1.0)
    gap = float(np.min(np.hypot(xs + xy[0] - float(origin[0]), ys + xy[1] - float(origin[1]))))
    if gap > PLUME_SOURCE_GAP * bh:
        return "detached"
    if len(xs) >= 5:
        ev, evec = np.linalg.eigh(np.cov(np.stack([xs, ys]).astype(np.float64)))
        major, minor = 4.0 * math.sqrt(max(ev[1], 1e-6)), 4.0 * math.sqrt(max(ev[0], 1e-6))
        steep = abs(math.degrees(math.atan2(abs(float(evec[1, 1])), abs(float(evec[0, 1]))))) > PLUME_STEEP_DEG
        limit = PLUME_MAX_ELONGATION_STEEP if steep else PLUME_MAX_ELONGATION
        if major > limit * minor or minor < PLUME_MIN_THICK * bh:
            return "ribbon"
    return None


def plume_spread_knots(box_share: float | None) -> tuple[float, float, float, float, float]:
    """``(side reach, horizontal extent, vertical extent, rise top, below max)`` -- box widths / heights -- of a
    non-stack plume from a box covering *box_share* of its frame (:data:`PLUME_SPREAD_BY_BOX_SHARE`, log-linear in
    the share; round 4g P3e).  ``None`` (or no knots): the fixed round-4g values."""
    if box_share is None or not PLUME_SPREAD_BY_BOX_SHARE:
        return REAR_SIDE_REACH, PLUME_MAX_EXTENT[0], PLUME_MAX_EXTENT[1], PLUME_RISE_TOP, PLUME_BELOW_MAX
    xs = [math.log(k[0]) for k in PLUME_SPREAD_BY_BOX_SHARE]
    x = math.log(max(float(box_share), 1e-6))
    return tuple(float(np.interp(x, xs, [k[i] for k in PLUME_SPREAD_BY_BOX_SHARE])) for i in range(1, 6))


def plume_size_knots(box_share: float) -> tuple[float, float]:
    """``(area median, stretch max)`` of a plume from a box covering *box_share* of its frame
    (:data:`PLUME_SIZE_BY_BOX_SHARE`, log-linear in the share)."""
    if not PLUME_SIZE_BY_BOX_SHARE:
        return 10.0 ** PLUME_AREA_LOG10[0], PLUME_STRETCH[1]
    xs = [math.log(k[0]) for k in PLUME_SIZE_BY_BOX_SHARE]
    x = math.log(max(float(box_share), 1e-6))
    area = math.exp(float(np.interp(x, xs, [math.log(k[1]) for k in PLUME_SIZE_BY_BOX_SHARE])))
    return area, float(np.interp(x, xs, [k[2] for k in PLUME_SIZE_BY_BOX_SHARE]))


def plume_room(ground: np.ndarray, box: Sequence[float], behind: float | None = None) -> float:
    """W9 (round 4c): the largest plume area (x the box's, as :data:`PLUME_AREA_LOG10`) that can fit:
    :data:`ROOM_FILL` x the *ground* pixels outside the box in the rows a non-stack plume may cover
    (:data:`PLUME_RISE_TOP` .. :data:`PLUME_BELOW_MAX`, above the bottom edge band) and the columns its
    extent allows (only the rear end's side for *behind*), over the share that must lie outside the box."""
    h, w = ground.shape[:2]
    bx, by, bw, bh = (float(v) for v in box)
    _reach, ext_w, _ext_h, rise_top, below_max = plume_spread_knots(bw * bh / float(h * w))
    r0 = int(np.clip(by + rise_top * bh, 0, h))
    r1 = int(np.clip(min(by + (1.0 + below_max) * bh, h * (1.0 - FRAME_EDGE_BAND)), 0, h))
    ext = ext_w * bw
    lo, hi = bx - ext, bx + bw + ext
    if behind is not None:
        lo, hi = (lo, bx + 0.5 * bw) if behind < 0 else (bx + 0.5 * bw, hi)
    c0, c1 = int(np.clip(lo, 0, w)), int(np.clip(hi, 0, w))
    if r1 <= r0 or c1 <= c0:
        return 0.0
    zone = ground[r0:r1, c0:c1].copy()
    ix0, ix1 = int(np.clip(round(bx) - c0, 0, c1 - c0)), int(np.clip(round(bx + bw) - c0, 0, c1 - c0))
    iy0, iy1 = int(np.clip(round(by) - r0, 0, r1 - r0)), int(np.clip(round(by + bh) - r0, 0, r1 - r0))
    zone[iy0:iy1, ix0:ix1] = False
    return ROOM_FILL * float(zone.sum()) / ((1.0 - INSIDE_BOX_CAP[1]) * max(bw * bh, 1.0))


def ground_mask(frame: np.ndarray, box: Sequence[float], others: Sequence[Sequence[float]] = ()) -> np.ndarray:
    """W2 (round 4c, round 4d D2): the road / ground the source vehicle stands on, as a frame-sized bool mask.

    No model: colour and texture consistency with the road right under the
    vehicle's rear (the seed band :data:`GROUND_SEED`, minus every detection box),
    at :data:`GROUND_GRID` px -- see :data:`GROUND_OFF_MAX`.  Vegetation
    (:data:`VEGETATION`) never counts; nothing above :data:`GROUND_TOP` of the
    box counts; the mask is the ground-like region connected to the seed.  When
    the vehicle's bottom is at the frame's bottom edge the seed is the road
    beside its bottom (:data:`GROUND_BESIDE`).  Verges, hillsides, walls, sky and other vehicles fail the
    colour / texture / height test or are not connected to the road under it.
    """
    h, w = frame.shape[:2]
    g = max(1, int(round(max(h, w) / float(GROUND_GRID))))
    sw_, sh_ = max(8, -(-w // g)), max(8, -(-h // g))
    small = cv2.resize(frame, (sw_, sh_), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    lab = cv2.GaussianBlur(lab, (0, 0), 0.8)
    L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
    hf = cv2.GaussianBlur(np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.5)), (0, 0), 1.5)
    hue = np.degrees(np.arctan2(B, A)) % 360.0
    veg = (np.hypot(A, B) >= VEGETATION[0]) & (hue >= VEGETATION[1]) & (hue <= VEGETATION[2])
    fx, fy = sw_ / float(w), sh_ / float(h)
    bx, by, bw, bh = box
    (ux0, ux1), (uy0, uy1) = GROUND_SEED
    seed = np.zeros((sh_, sw_), bool)
    sx0, sx1 = int(max(0, math.floor((bx + ux0 * bw) * fx))), int(min(sw_, math.ceil((bx + ux1 * bw) * fx)))
    sy0, sy1 = int(max(0, math.floor((by + uy0 * bh) * fy))), int(min(sh_, math.ceil((by + uy1 * bh) * fy)))
    if sh_ - int(math.ceil((by + bh) * fy)) < 2:
        # The box sits on the frame's bottom edge: the road beside its bottom (never the box's own
        # bottom band -- on a truck or a van that is its body).
        sy0, sy1 = int(max(0, math.floor((by + GROUND_BESIDE[0] * bh) * fy))), sh_
        seed[sy0:sy1, int(max(0, math.floor((bx - GROUND_BESIDE[1] * bw) * fx))):
             int(min(sw_, math.ceil((bx + (1.0 + GROUND_BESIDE[1]) * bw) * fx)))] = True
        seed[:, int(max(0, math.floor(bx * fx))):int(min(sw_, math.ceil((bx + bw) * fx)))] = False
    else:
        seed[sy0:sy1, sx0:sx1] = True
    for o in others:  # other vehicles are not ground
        ox0, ox1 = int(math.floor(o[0] * fx)), int(math.ceil((o[0] + o[2]) * fx))
        oy0, oy1 = int(math.floor(o[1] * fy)), int(math.ceil((o[1] + o[3]) * fy))
        seed[max(0, oy0):max(0, oy1), max(0, ox0):max(0, ox1)] = False
    empty = np.zeros((h, w), bool)
    if int(seed.sum()) < 4:
        return empty  # no road visible under the vehicle: no plume
    if float(veg[seed].mean()) > 0.5:
        return empty  # the vehicle stands on grass / a verge: no exhaust plume drawn there

    def spread(v: np.ndarray, floor: float) -> tuple[float, float]:
        med = float(np.median(v))
        return med, max(floor, 1.4826 * float(np.median(np.abs(v - med))))
    road = seed & ~veg
    (ma, sa), (mb, sb) = spread(A[road], GROUND_FLOOR[0]), spread(B[road], GROUND_FLOOR[0])
    ml, sl = spread(L[road], GROUND_FLOOR[1])
    hf_cap = max(GROUND_FLOOR[2], GROUND_HF * float(np.percentile(hf[road], 75)))
    tol_c, tol_l = GROUND_TOL
    like = (np.hypot((A - ma) / sa, (B - mb) / sb) <= tol_c) & (np.abs(L - ml) <= tol_l * sl) & (hf <= hf_cap) & ~veg
    top = int(max(0, math.floor((by + GROUND_TOP * bh) * fy)))
    like[:top] = False
    for o in others:
        ox0, ox1 = int(math.floor(o[0] * fx)), int(math.ceil((o[0] + o[2]) * fx))
        oy0, oy1 = int(math.floor(o[1] * fy)), int(math.ceil((o[1] + o[3]) * fy))
        like[max(0, oy0):max(0, oy1), max(0, ox0):max(0, ox1)] = False
    like |= road
    n, lab_cc = cv2.connectedComponents(like.astype(np.uint8), connectivity=4)
    keep = np.unique(lab_cc[road])
    keep = keep[keep > 0]
    mask = np.isin(lab_cc, keep).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)


def keep_source_body(alpha: np.ndarray, origin: tuple[float, float]) -> np.ndarray:
    """F1: a plume is one body from its source.  Of the faint matte's (alpha >=
    :data:`IGNORE_MIN_ALPHA`) connected parts only one is kept: the heaviest of
    those that start within 10% of the canvas size of the part nearest *origin*
    (canvas px).  An element with several blobs otherwise puts smoke far from any
    exhaust (round 4: a fragment on a dashboard); a speck by the origin never wins."""
    faint = (alpha >= IGNORE_MIN_ALPHA).astype(np.uint8)
    n, lab = cv2.connectedComponents(faint, connectivity=8)
    if n <= 2:
        return alpha
    ys, xs = np.nonzero(faint)
    ids = lab[ys, xs]
    dist = np.full(n, np.inf)
    np.minimum.at(dist, ids, np.hypot(xs - float(origin[0]), ys - float(origin[1])))
    mass = np.bincount(ids, weights=alpha[ys, xs], minlength=n)
    near = dist <= dist[1:].min() + 0.10 * max(alpha.shape)
    near[0] = False
    best = int(np.argmax(np.where(near, mass, -1.0)))
    keep = cv2.dilate((lab == best).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    return np.where(keep, alpha, 0.0).astype(alpha.dtype, copy=False)


def in_tailpipe_zone(origin: Sequence[float], box: Sequence[float], tol: float = 1e-6) -> bool:
    bx, by, bw, bh = box
    x_lo, x_hi, y_band = TAILPIPE_ZONE
    u, v = (origin[0] - bx) / bw, 1.0 - (origin[1] - by) / bh
    return x_lo - tol <= u <= x_hi + tol and -tol <= v <= y_band + tol


def effect_canvas(box: Sequence[float], shape: Sequence[int], grow: float = 0.15) -> tuple[int, int, int, int]:
    """Window negatives and shadows are drawn in: the exhaust ROI grown by *grow* each side."""
    h, w = int(shape[0]), int(shape[1])
    bx, by, bw, bh = box
    roi = VehicleDetector.exhaust_roi({"x": int(bx), "y": int(by), "w": int(bw), "h": int(bh)}, (h, w))
    gx, gy = grow * roi["w"], grow * roi["h"]
    x0, y0 = int(max(0, roi["x"] - gx)), int(max(0, roi["y"] - gy))
    x1, y1 = int(min(w, roi["x"] + roi["w"] + gx)), int(min(h, roi["y"] + roi["h"] + gy))
    return x0, y0, max(x0 + 2, x1), max(y0 + 2, y1)


def _smoothstep(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def vehicle_shadow_field(rng: np.random.Generator, box: Sequence[float], shape: Sequence[int],
                         ) -> tuple[np.ndarray, tuple[int, int], dict[str, float]] | None:
    """Round 4g P3: the occlusion field (0-1) of a vehicle's cast shadow on the ground, in frame px.

    Built analytically around the box (:data:`CAST_SHADOW_WIDTH` ... :data:`CAST_SHADOW_PENUMBRA`): a
    lateral profile that fades over each end (relative to the shadow's own width), a soft top under the
    body, the umbra deepest at the contact line and fading with the reach (ambient skylight), a ragged
    outline (a smooth displacement) and a Gaussian penumbra -- drawn in a window padded past the blur, so
    it is never cut but by the frame.  Returns ``(field window, (x0, y0), params)`` or None (off frame)."""
    h, w = int(shape[0]), int(shape[1])
    bx, by, bw, bh = (float(v) for v in box)
    bw, bh = max(bw, 2.0), max(bh, 2.0)
    y_bot = by + bh
    y_c = y_bot - bh * float(rng.uniform(0.0, 0.04))
    y_top = y_bot - bh * float(rng.uniform(*CAST_SHADOW_TOP))
    depth = bh * float(rng.uniform(*CAST_SHADOW_DEPTH))
    lean = float(rng.uniform(*CAST_SHADOW_LEAN))
    half = 0.5 * bw * float(rng.uniform(*CAST_SHADOW_WIDTH))
    spread = float(rng.uniform(0.85, 1.25))  # the far edge's width / the contact line's
    cx = bx + 0.5 * bw + bw * float(rng.uniform(-0.06, 0.06))
    end = float(rng.uniform(*CAST_SHADOW_END_TAPER))
    pen = max(1.0, bh * float(rng.uniform(*CAST_SHADOW_PENUMBRA)))
    fall = max(1.0, depth * float(rng.uniform(0.45, 1.3)))
    y_far = y_c + depth
    reach_x = abs(lean) * depth + half * max(spread, 1.0)
    pad = 3.0 * pen + 0.08 * bh + 2.0
    x0, x1 = int(max(0, math.floor(cx - reach_x - pad))), int(min(w, math.ceil(cx + reach_x + pad)))
    y0, y1 = int(max(0, math.floor(y_top - pad))), int(min(h, math.ceil(y_far + pad)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    # a ragged outline: the coordinates displaced by a smooth noise field (the casting silhouette, the ground)
    rag = 0.04 * bh * float(rng.uniform(0.5, 1.5))
    scales = [max(1.5, f * bh) for f in (0.08, 0.2)]
    xx = xx + rag * turbulence_field(xx.shape, scales, rng)
    yy = yy + 0.5 * rag * turbulence_field(xx.shape, scales, rng)
    t = np.clip((yy - y_c) / max(depth, 1e-3), 0.0, 1.0)  # 0 at the contact line, 1 at the far edge
    centre = cx + lean * depth * t
    half_y = half * (1.0 + (spread - 1.0) * t)
    u = np.abs(xx - centre) / np.maximum(half_y, 1.0)
    lateral = _smoothstep((1.0 - u) / end)
    top = _smoothstep((yy - y_top) / max(0.35 * (y_c - y_top), 1.0))
    far = _smoothstep((y_far - yy) / max(0.25 * depth, 1.0))
    ambient = np.exp(-np.maximum(yy - y_c, 0.0) / fall)
    field = (lateral * top * far * ambient).astype(np.float32)
    field = cv2.GaussianBlur(field, (0, 0), pen)
    params = {"lean": round(lean, 3), "depth": round(depth / bh, 3), "penumbra": round(pen / bh, 4),
              "width": round(2.0 * half / bw, 3), "end_taper": round(end, 3)}
    return np.clip(field, 0.0, 1.0), (x0, y0), params


def vehicle_ellipse_field(rng: np.random.Generator, box: Sequence[float], shape: Sequence[int],
                          ) -> tuple[np.ndarray, tuple[int, int]] | None:
    """Round 4g P3: v2's soft under-vehicle ellipse, in frame px around the box (:data:`SHADOW_ELLIPSE_AXES`),
    padded past its blur.  Returns ``(darkening window 0-1, (x0, y0))`` with v2's strength, or None."""
    h, w = int(shape[0]), int(shape[1])
    bx, by, bw, bh = (float(v) for v in box)
    ax = max(2.0, bw * float(rng.uniform(*SHADOW_ELLIPSE_AXES[0])))
    ay = max(1.5, bh * float(rng.uniform(*SHADOW_ELLIPSE_AXES[1])))
    cx = bx + bw * float(rng.uniform(0.3, 0.7))
    cy = by + bh * float(rng.uniform(0.92, 1.04))
    tilt = float(rng.uniform(-SHADOW_ELLIPSE_TILT, SHADOW_ELLIPSE_TILT))
    sigma = max(1.0, ay * float(rng.uniform(*SHADOW_ELLIPSE_BLUR)))
    pad = 3.0 * sigma + 2.0
    x0, x1 = int(max(0, math.floor(cx - ax - pad))), int(min(w, math.ceil(cx + ax + pad)))
    y0, y1 = int(max(0, math.floor(cy - ax * 0.15 - ay - pad))), int(min(h, math.ceil(cy + ax * 0.15 + ay + pad)))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    m = np.zeros((y1 - y0, x1 - x0), np.float32)
    cv2.ellipse(m, (int(round(cx - x0)), int(round(cy - y0))), (int(round(ax)), int(round(ay))), tilt, 0, 360,
                1.0, -1, lineType=cv2.LINE_AA)
    m = cv2.GaussianBlur(m, (0, 0), sigma)
    m *= float(rng.uniform(0.35, 0.72)) * float(rng.uniform(0.35, 0.65))
    return m, (x0, y0)


def estimate_blur_sigma(gray: np.ndarray) -> float:
    """Background blur (Gaussian sigma, px) by re-blur: edge strength before/after a sigma-1 blur."""
    if min(gray.shape[:2]) < 16:
        return 1.0
    g = gray.astype(np.float32)

    def strength(img: np.ndarray) -> float:
        gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
        return float(np.percentile(np.sqrt(gx * gx + gy * gy), 99))

    e0 = strength(g)
    if e0 < 16.0:
        return 1.0
    r = float(np.clip(strength(cv2.GaussianBlur(g, (0, 0), 1.0)) / e0, 0.05, 0.98))
    return float(np.clip(r / math.sqrt(1.0 - r * r), 0.3, 4.0))


def render_element(alpha: np.ndarray, colour: np.ndarray, shape: Sequence[int], origin: Sequence[float],
                   size_px: float, drift: Sequence[float], rng: np.random.Generator, *, anchor: str = "dense",
                   stretch: float = 1.0, colour_now: bool = True,
                   ) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int], dict[str, Any]] | None:
    """Scale, flip and rotate an element so it drifts along *drift* from *origin*.

    *anchor* ``"dense"`` puts the element's dense point on *origin* (round 3);
    ``"upstream"`` (round 4) puts its upstream end there -- the point of its
    dense matte furthest against the drift -- so the plume streams *away* from
    the outlet instead of piling up around it.  *stretch* elongates it along
    the drift by ``sqrt(stretch)`` and thins it across by the same factor (area
    kept), about the anchor.  Returns ``(alpha_window,
    colour_window, (x0, y0), info)`` in frame coordinates, or ``None`` when the
    element lands outside the frame.  Without *colour_now* the colour window is
    ``None`` and ``info["warp"]`` lets :func:`render_colour` make it later (a
    placement that may still be rejected skips the 3-channel warp).
    """
    h, w = int(shape[0]), int(shape[1])
    flip = bool(rng.random() < 0.5)
    if flip:
        alpha, colour = alpha[:, ::-1], colour[:, ::-1]
    alpha, colour = np.ascontiguousarray(alpha), np.ascontiguousarray(colour)
    he, we = alpha.shape
    f = float(size_px) / max(he, we)
    asp = float(rng.uniform(0.8, 1.25))
    fx, fy = f * math.sqrt(asp), f / math.sqrt(asp)
    nw, nh = max(2, int(round(we * fx))), max(2, int(round(he * fy)))
    # Shape analysis (dense point, centroid, upstream end) on a proxy of at
    # most RENDER_PROXY px a side, in the scaled element's coordinates.
    ps = min(1.0, RENDER_PROXY / float(max(nw, nh)))
    pw, ph = max(2, int(round(nw * ps))), max(2, int(round(nh * ps)))
    proxy = cv2.resize(alpha, (pw, ph), interpolation=cv2.INTER_AREA)
    kx, ky = nw / float(pw), nh / float(ph)
    blur = cv2.GaussianBlur(proxy, (0, 0), max(1.0, 0.08 * min(pw, ph)))
    qy, qx = np.unravel_index(int(np.argmax(blur)), blur.shape)
    px, py = (qx + 0.5) * kx - 0.5, (qy + 0.5) * ky - 0.5
    mass = float(proxy.sum())
    if mass <= 1e-6:
        return None
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float32)
    cx = (float((proxy * xx).sum() / mass) + 0.5) * kx - 0.5
    cy = (float((proxy * yy).sum() / mass) + 0.5) * ky - 0.5
    de = np.array([cx - px, cy - py], np.float64)
    if np.linalg.norm(de) < 0.05 * max(nw, nh):
        ang = rng.uniform(0, 2 * math.pi)
        de = np.array([math.cos(ang), math.sin(ang)])
    phi = math.atan2(drift[1], drift[0]) - math.atan2(de[1], de[0]) + math.radians(rng.normal(0.0, 12.0))
    cr, sr = math.cos(phi), math.sin(phi)
    rot = np.array([[cr, -sr], [sr, cr]])
    dunit = np.asarray(drift, np.float64) / max(np.linalg.norm(drift), 1e-9)
    if anchor == "upstream":
        ys_, xs_ = np.nonzero(proxy >= 0.25 * float(proxy.max()))
        pts = np.stack([(xs_ + 0.5) * kx - 0.5, (ys_ + 0.5) * ky - 0.5], 1)
        proj = (pts @ rot.T) @ dunit
        k = int(np.argpartition(proj, int(0.02 * (len(proj) - 1)))[int(0.02 * (len(proj) - 1))])
        px, py = float(pts[k, 0]), float(pts[k, 1])  # 2nd percentile: robust to stray specks
        target = np.asarray(origin, np.float64) - dunit * rng.uniform(0.0, 0.06) * max(nw, nh)
    else:
        target = np.asarray(origin, np.float64) + dunit * rng.uniform(0.0, 0.12) * max(nw, nh)
    t = target - rot @ np.array([px, py], np.float64)
    lin, off = rot, t
    if abs(float(stretch) - 1.0) > 1e-6:
        k = math.sqrt(float(stretch))
        along = np.outer(dunit, dunit)
        stretch_m = k * along + (np.eye(2) - along) / k
        lin, off = stretch_m @ rot, stretch_m @ (t - target) + target
    corners = np.array([[0, 0], [nw, 0], [0, nh], [nw, nh]], np.float64) @ lin.T + off
    x0, y0 = int(max(0, math.floor(corners[:, 0].min()))), int(max(0, math.floor(corners[:, 1].min())))
    x1, y1 = int(min(w, math.ceil(corners[:, 0].max()))), int(min(h, math.ceil(corners[:, 1].max())))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    off = off - np.array([x0, y0], np.float64)
    shrink = fx < 1 and fy < 1
    if shrink:  # shrink first (area filter), then rotate
        src_a = cv2.resize(alpha, (nw, nh), interpolation=cv2.INTER_AREA)
        m = np.hstack([lin, off[:, None]])
    else:  # one warp from the source: never materialise the enlarged element
        sx, sy = nw / float(we), nh / float(he)
        src_a = alpha
        m = np.hstack([lin @ np.diag([sx, sy]), (lin @ np.array([0.5 * (sx - 1), 0.5 * (sy - 1)]) + off)[:, None]])
    m = m.astype(np.float32)
    aw = cv2.warpAffine(src_a, m, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0)
    if float(aw.sum()) < 4.0:
        return None
    info: dict[str, Any] = {"scale": round(f, 4), "rotation_deg": round(math.degrees(phi), 1)}
    warp = {"m": m, "size": (x1 - x0, y1 - y0), "flip": flip, "shrink": (nw, nh) if shrink else None}
    if colour_now:
        return np.clip(aw, 0, 1), render_colour(colour if not flip else colour[:, ::-1], warp), (x0, y0), info
    info["warp"] = warp
    return np.clip(aw, 0, 1), None, (x0, y0), info


def render_colour(colour: np.ndarray | None, warp: Mapping[str, Any]) -> np.ndarray:
    """The colour window of a :func:`render_element` placement (*colour*: the element's, unflipped; the
    envelope's texture mapping, round 4g P3g, mirrors it past its border: ``warp["border"]``, and scales it by
    its shading, ``warp["shade"]``, :func:`envelope_shading`)."""
    if warp.get("m") is None:  # round 4g P3i: a sim plume has no element colour -- grey, shaded (its light: _colour)
        ww, wh = (int(v) for v in warp["size"])
        out = np.full((wh, ww, 3), 128.0, np.float32)
    else:
        src = np.ascontiguousarray(colour[:, ::-1] if warp["flip"] else colour)
        if warp["shrink"] is not None:
            src = cv2.resize(src, tuple(warp["shrink"]), interpolation=cv2.INTER_AREA)
        out = cv2.warpAffine(src, warp["m"], tuple(warp["size"]), flags=cv2.INTER_LINEAR,
                             borderMode=int(warp.get("border", cv2.BORDER_REPLICATE)))
    shade = warp.get("shade")
    if shade is not None:  # round 4g P3g: the envelope's lit-from-above shading (envelope_shading)
        out = np.clip(out * shade[..., None], 0.0, 255.0).astype(out.dtype)
    return out


#: Longest side of the proxy :func:`render_element` analyses an element's shape on.
RENDER_PROXY = 128.0


# =========================================================================== #
# The generator
# =========================================================================== #

def load_cache_manifest(cache_dir: Path) -> dict[str, Any]:
    cache_dir = Path(cache_dir)
    man_path = cache_dir / "cache_manifest.json"
    if not man_path.is_file():
        raise FileNotFoundError(f"no composite cache at {cache_dir}: run `python -m mlcore.training.composite_dataset build`")
    manifest = json.loads(man_path.read_text())
    if manifest.get("schema") != CACHE_SCHEMA:
        raise ValueError(f"{man_path}: schema {manifest.get('schema')!r}, expected {CACHE_SCHEMA!r}")
    return manifest


def load_cache(cache_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    cache_dir = Path(cache_dir)
    manifest = load_cache_manifest(cache_dir)
    return manifest, _read_jsonl(cache_dir / "backgrounds.jsonl"), _read_jsonl(cache_dir / "elements.jsonl")


def _row_hit(exclusion: ExclusionList, r: Mapping[str, Any], fresh: Mapping[str, Sequence[str]],
             element: bool = False) -> str | None:
    """``"key (reasons)"`` if a cached background / element row is on the exclusion list, else ``None``."""
    rel = r.get("src_rel" if element else "rel", "")
    fields = list(r.get("fields", [])) + list(fresh.get(rel, ()))
    shas = [r.get("src_sha256" if element else "sha256", "")]
    why: list[str] = []
    if not element and r.get("src_rel"):
        # round 4g P3n: a derived background (bgx) is checked as its original too -- file, path and manifest fields
        shas.append(str(r.get("src_sha256") or ""))
        fields += list(fresh.get(str(r["src_rel"]), ()))
        why += exclusion.hits(rel=str(r["src_rel"]))
    why += exclusion.hits(sha256=shas, fields=fields, rel=rel)
    return f"{r['key']} ({', '.join(sorted(set(why)))})" if why else None


def verify_cache_rows(exclusion: ExclusionList, backgrounds: Sequence[Mapping[str, Any]],
                      elements: Sequence[Mapping[str, Any]], fresh: Mapping[str, Sequence[str]] | None = None) -> None:
    """Re-check every cached source against the exclusion list (and *fresh* manifest fields); raise on any hit."""
    fresh = fresh or {}
    bad = [h for h in (_row_hit(exclusion, r, fresh) for r in backgrounds) if h]
    bad += [h for h in (_row_hit(exclusion, r, fresh, element=True) for r in elements) if h]
    if bad:
        raise ContaminationError(f"{len(bad)} cached composite source(s) are on the evaluation exclusion list: {bad[:20]}")


def _quantile_draw(rng: np.random.Generator, knots: Sequence[tuple[float, float]]) -> float:
    """A draw from the distribution with these ``(probability, value)`` quantile knots, log-linear between."""
    return _quantile_at(float(rng.random()), knots)


def _quantile_at(u: float, knots: Sequence[tuple[float, float]]) -> float:
    """The *u*-quantile of the distribution with these ``(probability, value)`` knots, log-linear between."""
    ps = [float(p) for p, _v in knots]
    vs = [math.log(float(v)) for _p, v in knots]
    return float(math.exp(np.interp(float(u), ps, vs)))


def _normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _normal_ppf(u: float) -> float:
    from statistics import NormalDist  # noqa: PLC0415
    return float(NormalDist().inv_cdf(min(max(float(u), 1e-6), 1.0 - 1e-6)))


def upscale_rank(upscale: float) -> float:
    """R1 (round 4f): the normal score of a c_ver crop upscale under :data:`CVER_UPSCALE_QUANTILES`."""
    ps = [float(p) for p, _v in CVER_UPSCALE_QUANTILES]
    vs = [math.log(float(v)) for _p, v in CVER_UPSCALE_QUANTILES]
    return _normal_ppf(float(np.interp(math.log(max(float(upscale), 1e-3)), vs, ps)))


def tile_target_bin(upscale: float) -> int:
    """Round 4g P3b: the crop-upscale bin of :data:`TILE_TARGET_EDGES` (0 .. len(edges))."""
    return int(np.searchsorted(np.asarray(TILE_TARGET_EDGES, float), float(upscale), side="right"))


def _quantile_cdf(x: float, knots: Sequence[tuple[float, float]]) -> float:
    """The probability at *x* of the distribution with these quantile knots (the inverse of :func:`_quantile_at`)."""
    ps = [float(p) for p, _v in knots]
    vs = [math.log(float(v)) for _p, v in knots]
    return float(np.interp(math.log(max(float(x), 1e-9)), vs, ps))


def draw_tile_target(rng: np.random.Generator, upscale: float,
                     z: Sequence[float] | None = None, dark: bool = False) -> dict[str, float]:
    """Round 4g P3b: a positive's tile-scale target from the real regions of its crop-upscale bin.

    ``rel``: the relative |dL*| of the visible smoke against the ring around it in the tile
    (:data:`TILE_CONTRAST_KNOTS` above :data:`TILE_VISIBLE_REL`; see :func:`tile_target_dl`); ``dl``: the absolute
    |dL*| at the same quantile (:data:`TILE_DL_KNOTS` above :data:`TILE_VISIBLE_DL`); ``share``: the smoke's share of the tile (:data:`TILE_SHARE_KNOTS`, at most
    :data:`TILE_SHARE_MAX`), rank-correlated :data:`TILE_TARGET_RHO` (Gaussian copula); ``z`` / ``u``: the
    contrast's normal score / quantile within its bin (the density follows it); ``bin``.  *z*: the two standard
    normal scores to use (a positive slot draws them once, so every candidate of the slot aims at the same
    quantiles -- rejected candidates do not bias the emitted targets low); else drawn from *rng*.  *dark*: the
    relative contrast is drawn above :data:`TILE_VISIBLE_REL_DARK` (round 4g P3h)."""
    b = tile_target_bin(upscale)
    ck, sk = TILE_CONTRAST_KNOTS[b], TILE_SHARE_KNOTS[b]
    z0, z1 = (float(z[0]), float(z[1])) if z is not None else (float(rng.standard_normal()),
                                                                 float(rng.standard_normal()))
    z_c = z0
    z_s = TILE_TARGET_RHO * z_c + math.sqrt(1.0 - TILE_TARGET_RHO ** 2) * z1
    u_c = _normal_cdf(z_c)
    lo = _quantile_cdf(max(TILE_VISIBLE_REL, TILE_VISIBLE_REL_DARK) if dark else TILE_VISIBLE_REL, ck)
    rel = _quantile_at(lo + (1.0 - lo) * u_c, ck)
    lo_a = _quantile_cdf(TILE_VISIBLE_DL, TILE_DL_KNOTS[b])
    dl = _quantile_at(lo_a + (1.0 - lo_a) * u_c, TILE_DL_KNOTS[b])
    share = min(_quantile_at(_normal_cdf(z_s), sk), TILE_SHARE_MAX)
    return {"bin": b, "rel": float(rel), "dl": float(dl), "share": float(share), "z": z_c, "u": u_c}


def tile_target_dl(rel: float, ring_l: float, dark: bool, dl: float = 0.0) -> float:
    """Round 4g P3b: the |dL*| a tile target asks for against a ring of mean *ring_l*: its relative contrast *rel*
    x the room in the smoke's direction (L* when darker, 100 - L* when brighter) or its absolute *dl*, the larger,
    at least :data:`TILE_VISIBLE_DL` (round 4g P3j, ruling 33: no cap by the ground's L*)."""
    room = float(ring_l) if dark else 100.0 - float(ring_l)
    want = max(float(rel) * max(room, 0.0), float(dl))
    return max(want, TILE_VISIBLE_DL)


def tile_polarity(u: float, upscale: float) -> str:
    """Round 4g P3c: a positive's smoke polarity from its uniform draw *u* and its tile's crop upscale:
    ``"light"`` when *u* falls under :data:`TILE_LIGHT_SHARE` of the upscale's bin, else ``"dark"``."""
    return "light" if float(u) < TILE_LIGHT_SHARE[tile_target_bin(upscale)] else "dark"


def ground_preferred(polarity: str, ring_l: float, upscale: float, misses: int = 0) -> bool:
    """Round 4g P3c: whether a ring of mean L* *ring_l* is the preferred ground of *polarity* smoke in a tile at
    this crop upscale, after *misses* of the slot's plumes were re-placed for their ground: light under
    :data:`TILE_GROUND_LIGHT_BELOW`, dark at or over :data:`TILE_GROUND_DARK_ABOVE` (below / from
    :data:`TILE_TARGET_SLOT_MIN_UP`), each loosened by :data:`TILE_GROUND_STEP` L* per miss."""
    hi = int(float(upscale) >= TILE_TARGET_SLOT_MIN_UP)
    if polarity == "light":  # P3h: never loosened past the ceiling (TILE_GROUND_LIMIT)
        return float(ring_l) < min(TILE_GROUND_LIGHT_BELOW[hi] + TILE_GROUND_STEP[1] * max(0, int(misses)),
                                   TILE_GROUND_LIMIT[1][hi])
    return float(ring_l) >= max(TILE_GROUND_DARK_ABOVE[hi] - TILE_GROUND_STEP[0] * max(0, int(misses)),
                                TILE_GROUND_LIMIT[0][hi])


def tile_contrast(tile: np.ndarray, core: np.ndarray) -> tuple[float, float]:
    """Round 4g P3b: a core's contrast in its tile, measured as the real regions are (p6diag ``plume_stats`` on the
    256 px tile): the Lab mean over the core minus the mean over a ring a quarter of sqrt(its area) wide (4-40 px)
    around it, inside the tile.  ``(dE, dL*)``; NaN without a core or a ring of 30 px."""
    n = int(core.sum())
    if n < 30:
        return float("nan"), float("nan")
    r = int(np.clip(round(0.25 * math.sqrt(n)), 4, 40))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    ring = (cv2.dilate(core.astype(np.uint8), k) > 0) & ~core
    if int(ring.sum()) < 30:
        return float("nan"), float("nan")
    lab = cv2.cvtColor(tile.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)
    d = lab[core].mean(0) - lab[ring].mean(0)
    return float(np.linalg.norm(d)), float(d[0])


def boundary_stats(core: np.ndarray, alpha: np.ndarray, de: np.ndarray | None = None) -> dict[str, float]:
    """Round 4g P3b: how a tile's label core meets clean background (the structural boundary rule).

    ``clean``: the share of the band :data:`BOUNDARY_RING_PX` (tile px at 256) outside the core, inside the tile
    (a 3 px border left out), that shows no smoke -- the tile-scale *alpha* under :data:`IGNORE_MIN_ALPHA`, or
    (with *de*, the raw dE between the tile's twins) a change under :data:`BOUNDARY_CLEAN_REL` x the core's
    median; ``length``: the core's edge inside the tile, in tile sides."""
    size = int(core.shape[0])
    sc = size / 256.0
    c8 = core.astype(np.uint8)
    lo, hi = BOUNDARY_RING_PX
    band = (cv2.dilate(c8, _ellipse(2 * hi * sc + 1)) > 0) & ~(cv2.dilate(c8, _ellipse(2 * lo * sc + 1)) > 0)
    edge = core.astype(bool) & ~(cv2.erode(c8, np.ones((3, 3), np.uint8)) > 0)
    m = max(1, int(round(3 * sc)))
    for arr in (band, edge):
        arr[:m], arr[-m:], arr[:, :m], arr[:, -m:] = False, False, False, False
    clean = alpha < IGNORE_MIN_ALPHA
    if de is not None and core.any():
        clean = clean | (de < BOUNDARY_CLEAN_REL * float(np.median(de[core.astype(bool)])))
    nb = int(band.sum())
    return {"clean": float(clean[band].mean()) if nb else 0.0, "length": float(edge.sum()) / float(size)}


def edge_ramp(a: np.ndarray, width: float, rel: float = CORE_PROXY_REL, crisp: np.ndarray | None = None,
              crisp_width: float | None = None) -> np.ndarray:
    """Round 4g P3b: the matte *a* with its faint wings cut (:data:`EDGE_RAMP_TILE_PX`): kept inside its body
    (alpha >= *rel* x its 99th percentile over alpha >= :data:`LABEL_MIN_ALPHA`, at least that; holes up to 2
    *width* px closed), ramped to zero (smoothstep) over *width* px outside it.  Round 4g P3g: an envelope
    plume's body is all of its alpha >= LABEL_MIN_ALPHA (*rel* :data:`ENVELOPE_RAMP_REL`).  Round 4g P3h (ruling
    20): with *crisp* (a map of *a*'s shape, 0 wispy .. 1 crisp: :func:`plume_envelope`) the ramp's width goes from
    *width* to *crisp_width* where the outline is crisp."""
    dense = a >= LABEL_MIN_ALPHA
    if width <= 0.0 or not dense.any():
        return a
    thr = max(LABEL_MIN_ALPHA, float(rel) * float(np.percentile(a[dense], 99)))
    body = cv2.morphologyEx((a >= thr).astype(np.uint8), cv2.MORPH_CLOSE, _ellipse(2.0 * width + 1.0))
    d = cv2.distanceTransform((1 - body).astype(np.uint8), cv2.DIST_L2, 3)
    wd: float | np.ndarray = float(width)
    if crisp is not None and crisp_width is not None and crisp.shape == a.shape:
        wd = float(width) + (min(float(crisp_width), float(width)) - float(width)) * np.clip(crisp, 0.0, 1.0)
        wd = np.maximum(wd, 0.5)
    return (a * _smoothstep(1.0 - d / wd)).astype(np.float32)


def smoke_chroma_scale(l_star: float) -> float:
    """The factor the smoke's own a* / b* range (:data:`SMOKE_TINT_LIMIT`) is scaled by at lightness *l_star*:
    near-neutral where the smoke is near-black (:data:`SMOKE_CHROMA_L_REF`) or near-white
    (:data:`SMOKE_CHROMA_BRIGHT_REF`, round 4g P3e), at least :data:`SMOKE_CHROMA_MIN_SCALE`."""
    return float(np.clip(min(l_star / SMOKE_CHROMA_L_REF, (100.0 - l_star) / SMOKE_CHROMA_BRIGHT_REF),
                         SMOKE_CHROMA_MIN_SCALE, 1.0))


def frame_scale(shape: Sequence[int]) -> float:
    """Upsampling factor of a background frame: up to :data:`FRAME_MIN_H` rows, never down."""
    return max(1.0, FRAME_MIN_H / float(shape[0]))


def repair_dark_border(img: np.ndarray) -> np.ndarray:
    """*img* with a dark frame line along any side replaced by the first clean line inside it
    (:data:`BORDER_SCAN`, round 4g P3e); the same array when there is none (shape always kept)."""
    out = img
    for axis in (0, 1):
        n = img.shape[axis]
        depth = max(2, int(round(BORDER_SCAN * n)))
        if n < 4 * depth:
            continue
        for end in (0, 1):
            idx = [(i if end == 0 else n - 1 - i) for i in range(depth + 1)]
            means = [float(np.take(out, j, axis=axis).mean()) for j in idx]
            dark = 0
            while dark < depth and means[dark] < BORDER_DARK_MAX and means[dark] < BORDER_DARK_RATIO * means[depth]:
                dark += 1
            if dark == 0:
                continue
            while dark < depth and means[dark] < BORDER_DARK_RATIO * means[depth]:
                dark += 1  # the ramp between the line and the picture
            if dark >= depth:
                continue  # dark well inside: content, not a frame line
            if out is img:
                out = img.copy()
            clean = np.take(out, idx[dark], axis=axis)
            for j in idx[:dark]:
                if axis == 0:
                    out[j] = clean
                else:
                    out[:, j] = clean
    return out


def draw_box_share(rng: np.random.Generator) -> float:
    """The vehicle box share of the frame for one sample (:data:`BOX_SHARE_QUANTILES`, close range on top)."""
    p, lo, hi = CLOSE_RANGE_BOX_SHARE
    if rng.random() < p:
        return float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
    return _quantile_draw(rng, BOX_SHARE_QUANTILES)


def box_share_rank(share: float) -> float:
    """R1 (round 4f): the normal score of a box share under :func:`draw_box_share`'s distribution."""
    p, lo, hi = CLOSE_RANGE_BOX_SHARE
    x = math.log(max(float(share), 1e-9))
    f_close = float(np.clip((x - math.log(lo)) / (math.log(hi) - math.log(lo)), 0.0, 1.0))
    f_q = float(np.interp(x, [math.log(v) for _p, v in BOX_SHARE_QUANTILES], [q for q, _v in BOX_SHARE_QUANTILES]))
    return _normal_ppf(p * f_close + (1.0 - p) * f_q)


def draw_cver_geometry(rng: np.random.Generator, share: float | None = None) -> tuple[float, float]:
    """``(upscale, aspect)`` of one sample's c_ver crop (:data:`CVER_UPSCALE_QUANTILES`).  With the scene's box
    *share* (R1, round 4f) the upscale's normal score is correlated -:data:`ZOOM_BOX_RHO` with the share's: the
    marginal is kept, high zooms go with smaller sources -- a tile at 8x then holds a plume edge and its
    surroundings instead of a featureless piece of a plume eight times its size."""
    u = float(rng.random())
    if share is not None:
        z = -ZOOM_BOX_RHO * box_share_rank(share) + math.sqrt(1.0 - ZOOM_BOX_RHO ** 2) * _normal_ppf(u)
        u = _normal_cdf(z)
    up = _quantile_at(u, CVER_UPSCALE_QUANTILES)
    aspect = float(np.clip(math.exp(rng.normal(math.log(CVER_ASPECT_MEDIAN), CVER_ASPECT_LOG_SIGMA)), 0.33, 4.0))
    return up, aspect


def region_for(center: Sequence[float], upscale: float, aspect: float, shape: Sequence[int],
               size: int = TILE) -> tuple[int, int, int, int]:
    """A DB-Net region crop of about *upscale* (``size / sqrt(w h)``) and *aspect* around *center*.

    Whole DB-Net blocks (at least :data:`CVER_MIN_BLOCKS`), their bbox + 10% each
    side (:func:`region_crop_box`, ``smoke_cver._region_crop``), never needing
    more than :data:`MAX_CVER_UPSCALE`.
    """
    h, w = int(shape[0]), int(shape[1])
    gw, gh, sx, sy = dbnet_grid(h, w)
    side = float(size) / max(float(upscale), 1e-3)
    cw, ch = side * math.sqrt(aspect), side / math.sqrt(aspect)
    nbw = int(np.clip(round(cw / (1.2 * sx)), 1, gw))
    nbh = int(np.clip(round(ch / (1.2 * sy)), 1, gh))
    while True:
        if nbw * nbh >= CVER_MIN_BLOCKS:
            gx0 = int(np.clip(round(center[0] / sx - nbw / 2.0), 0, gw - nbw))
            gy0 = int(np.clip(round(center[1] / sy - nbh / 2.0), 0, gh - nbh))
            ys, xs = np.mgrid[gy0:gy0 + nbh, gx0:gx0 + nbw]
            crop = region_crop_box(xs.reshape(-1), ys.reshape(-1), sx, sy, h, w)
            if crop_upscale(crop[2] - crop[0], crop[3] - crop[1], size) <= MAX_CVER_UPSCALE:
                return crop
        if nbw >= gw and nbh >= gh:
            return 0, 0, w, h
        if (nbw / float(nbh) <= aspect and nbw < gw) or nbh >= gh:
            nbw += 1
        else:
            nbh += 1


def evidence_center(evidence: np.ndarray, rng: np.random.Generator, power: float = 2.0,
                    floor: float = 0.3) -> tuple[float, float] | None:
    """Where DB-Net would fire on a full-frame *evidence* map: a block drawn by its evidence (frame px)."""
    h, w = evidence.shape[:2]
    gw, gh, sx, sy = dbnet_grid(h, w)
    blocks = cv2.resize(evidence.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    peak = float(blocks.max())
    if peak <= 1e-5:
        return None
    ys, xs = np.nonzero(blocks >= floor * peak)
    p = blocks[ys, xs].astype(np.float64) ** power
    k = int(rng.choice(len(xs), p=p / p.sum()))
    return ((xs[k] + rng.uniform(0.0, 1.0)) * sx, (ys[k] + rng.uniform(0.0, 1.0)) * sy)


#: Padding (frame px) of the region the camera stage is run on around a crop, and
#: the JPEG block alignment of its corner: wider than the optics, codec and JPEG
#: neighbourhoods together, so the region's inner pixels equal the whole frame's.
CAMERA_PAD = 48
CAMERA_ALIGN = 16


def camera_region(crop: Sequence[int], shape: Sequence[int]) -> tuple[int, int, int, int]:
    """The padded, block-aligned frame region the camera stage is run on for *crop*."""
    h, w = int(shape[0]), int(shape[1])
    x0 = max(0, (int(crop[0]) - CAMERA_PAD) // CAMERA_ALIGN * CAMERA_ALIGN)
    y0 = max(0, (int(crop[1]) - CAMERA_PAD) // CAMERA_ALIGN * CAMERA_ALIGN)
    return x0, y0, min(w, int(crop[2]) + CAMERA_PAD), min(h, int(crop[3]) + CAMERA_PAD)


def _clahe_grid(shape: Sequence[int]) -> tuple[int, int, int, int]:
    """``(tiles per side, tile height, tile width, frame tiles)`` of :func:`mlcore.preprocess.enhance`'s CLAHE.

    OpenCV pads both sides by a whole tile's remainder (``t - size % t``) when either is not divisible."""
    h, w = int(shape[0]), int(shape[1])
    t = max(2, min(8, h // 16, w // 16))
    ph, pw = (h, w) if (h % t == 0 and w % t == 0) else (h + t - h % t, w + t - w % t)
    return t, ph // t, pw // t, t


def enhance_window(crop: Sequence[int], shape: Sequence[int]) -> tuple[int, int, int, int]:
    """R2 (round 4f): the frame region :func:`enhance_crop` needs for *crop* -- the CLAHE tiles around it
    plus one tile each side (the bilinear blend of tile maps) and 2 px (the bilateral filter)."""
    h, w = int(shape[0]), int(shape[1])
    t, th, tw, _ = _clahe_grid(shape)
    x0, y0, x1, y1 = (int(v) for v in crop)
    tx0, tx1 = max(0, x0 // tw - 1), min(t, -(-x1 // tw) + 1)
    ty0, ty1 = max(0, y0 // th - 1), min(t, -(-y1 // th) + 1)
    return max(0, tx0 * tw - 2), max(0, ty0 * th - 2), min(w, tx1 * tw + 2), min(h, ty1 * th + 2)


def enhance_crop(pixels: np.ndarray, origin: Sequence[int], crop: Sequence[int], shape: Sequence[int]) -> np.ndarray:
    """``enhance(frame)[crop]`` from *pixels* = ``frame[window]`` (``window`` from :func:`enhance_window`,
    top-left *origin*), without the whole frame: the bilateral filter and the CLAHE on the tile-aligned
    window only (equal to the whole-frame result up to the CLAHE's float rounding: at most 2 levels on
    a few pixels in 10^4)."""
    h, w = int(shape[0]), int(shape[1])
    if h < 32 or w < 32:
        return enhance(np.ascontiguousarray(pixels))[crop[1] - origin[1]:crop[3] - origin[1],
                                                       crop[0] - origin[0]:crop[2] - origin[0]]
    t, th, tw, _ = _clahe_grid(shape)
    x0, y0, x1, y1 = (int(v) for v in crop)
    bx0, by0 = int(origin[0]), int(origin[1])
    tx0, tx1 = max(0, x0 // tw - 1), min(t, -(-x1 // tw) + 1)
    ty0, ty1 = max(0, y0 // th - 1), min(t, -(-y1 // th) + 1)
    X0, X1, Y0, Y1 = tx0 * tw, tx1 * tw, ty0 * th, ty1 * th
    d = cv2.bilateralFilter(np.ascontiguousarray(pixels), d=5, sigmaColor=45, sigmaSpace=45)
    lab = cv2.cvtColor(d, cv2.COLOR_BGR2LAB)
    lw = lab[Y0 - by0:min(Y1, h) - by0, X0 - bx0:min(X1, w) - bx0, 0]
    padb, padr = Y1 - min(Y1, h), X1 - min(X1, w)
    if padb or padr:
        lw = cv2.copyMakeBorder(lw, 0, padb, 0, padr, cv2.BORDER_REFLECT_101)
    lo = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(tx1 - tx0, ty1 - ty0)).apply(np.ascontiguousarray(lw))
    sub = lab[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0].copy()
    sub[..., 0] = lo[y0 - Y0:y1 - Y0, x0 - X0:x1 - X0]
    return cv2.cvtColor(sub, cv2.COLOR_LAB2BGR)


def dense_probability(upscale: float) -> float:
    """Round 4f: probability that a positive's c_ver crop is a dense one (:data:`CVER_DENSE_BY_UPSCALE`)."""
    us = [math.log(u) for u, _p in CVER_DENSE_BY_UPSCALE]
    ps = [p for _u, p in CVER_DENSE_BY_UPSCALE]
    return float(np.interp(math.log(max(float(upscale), 1e-3)), us, ps))


def interior_probability(upscale: float) -> float:
    """Probability that a positive's c_ver crop is an interior one (:data:`CVER_INTERIOR_BY_UPSCALE`)."""
    us = [math.log(u) for u, _p in CVER_INTERIOR_BY_UPSCALE]
    ps = [p for _u, p in CVER_INTERIOR_BY_UPSCALE]
    return float(np.interp(math.log(max(float(upscale), 1e-3)), us, ps))


def coverage_center(occupied: np.ndarray, crop_wh: Sequence[float], interior: bool,
                    rng: np.random.Generator, cover: Sequence[float] | None = None,
                    footprint: np.ndarray | None = None, footprint_max: float = 1.0,
                    anchor: np.ndarray | None = None, anchor_inner: float = 1.0) -> tuple[float, float] | None:
    """A crop centre (frame px) for a ``crop_wh`` window that *occupied* covers by more than
    :data:`CVER_INTERIOR_COVERAGE` (*interior*), by *cover* ``(lo, hi)`` when given (round 4f: the dense
    crops, :data:`CVER_DENSE_COVERAGE`) or by :data:`CVER_EDGE_COVERAGE` (edge), the window inside the
    frame; ``None`` when no position qualifies.  With *footprint* (round 4f), the window also keeps at most
    *footprint_max* of it under that mask (the plume's faint extent: clean context in the tile).  With
    *anchor* (round 4g P3), the window's inner *anchor_inner* (of each side) also holds an *anchor* pixel."""
    h, w = occupied.shape[:2]
    cw, ch = max(1.0, float(crop_wh[0])), max(1.0, float(crop_wh[1]))
    g = max(1, int(min(cw, ch) // 6))
    gw, gh = max(1, -(-w // g)), max(1, -(-h // g))
    small = cv2.resize(occupied.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
    kw, kh = int(np.clip(round(cw / g), 1, gw)), int(np.clip(round(ch / g), 1, gh))
    cov = cv2.boxFilter(small, -1, (kw, kh), normalize=True, borderType=cv2.BORDER_CONSTANT)
    valid = np.zeros((gh, gw), bool)
    valid[kh // 2:max(kh // 2 + 1, gh - (kh - kh // 2) + 1), kw // 2:max(kw // 2 + 1, gw - (kw - kw // 2) + 1)] = True
    lo, hi = CVER_EDGE_COVERAGE if cover is None else cover
    ok = (cov > CVER_INTERIOR_COVERAGE) if (interior and cover is None) else ((cov >= lo) & (cov <= hi))
    if footprint is not None:
        fp = cv2.boxFilter(cv2.resize(footprint.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA), -1,
                           (kw, kh), normalize=True, borderType=cv2.BORDER_CONSTANT)
        ok &= fp <= footprint_max
    if anchor is not None:
        an = cv2.resize(anchor.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
        ikw, ikh = max(1, int(round(kw * anchor_inner))), max(1, int(round(kh * anchor_inner)))
        ok &= cv2.boxFilter(an, -1, (ikw, ikh), normalize=False, borderType=cv2.BORDER_CONSTANT) > 1e-6
    ys, xs = np.nonzero(ok & valid)
    if not len(xs):
        return None
    k = int(rng.integers(len(xs)))
    return float(min(w - 1, (xs[k] + rng.uniform()) * g)), float(min(h - 1, (ys[k] + rng.uniform()) * g))


def draw_camera(rng: np.random.Generator, enhance_fraction: float = ENHANCE_FRACTION) -> dict[str, Any]:
    """One sample's camera stage: colour (:data:`CAMERA_SATURATION` ...), :data:`DEFOCUS`, :data:`MOTION`,
    :data:`SENSOR_NOISE`, :data:`JPEG` and enhance."""
    mu, sd, lo, hi = CAMERA_WB
    colour = [round(float(rng.uniform(*CAMERA_SATURATION)), 4), round(float(np.clip(rng.normal(mu, sd), lo, hi)), 4),
              round(float(rng.uniform(*CAMERA_CONTRAST)), 4), round(float(rng.uniform(*CAMERA_BRIGHTNESS)), 2)]
    p, lo, hi = DEFOCUS
    defocus = float(rng.uniform(lo, hi)) if rng.random() < p else 0.0
    p, lo, hi = MOTION
    motion = None
    if rng.random() < p / max(1.0 - DEFOCUS[0], 1e-6) and not defocus:
        motion = [int(rng.integers(lo, hi + 1)), round(float(rng.uniform(0.0, 180.0)), 1)]
    noise = float(rng.uniform(*SENSOR_NOISE))
    p, lo, hi = CODEC_SOFTEN
    codec = float(rng.uniform(lo, hi)) if rng.random() < p else 0.0
    p, lo, hi = CODEC_CORING
    coring = float(rng.uniform(lo, hi)) if rng.random() < p else 0.0
    p, lo, hi, _sigma = CAMERA_SHARPEN
    sharpen = float(rng.uniform(lo, hi)) if rng.random() < p else 0.0
    p, lo, hi = JPEG
    quality = int(rng.integers(lo, hi + 1)) if rng.random() < p else 0
    return {"colour": colour, "defocus": round(defocus, 3), "motion": motion, "noise": round(noise, 3),
            "sharpen": round(sharpen, 3), "codec": round(codec, 3), "coring": round(coring, 3), "jpeg": quality,
            "enhance": bool(rng.random() < enhance_fraction)}


def camera_matrix(colour: Sequence[float]) -> np.ndarray:
    """The 3x4 BGR colour matrix of ``[saturation, white-balance shift, contrast, brightness]``."""
    sat, wb, contrast, brightness = (float(v) for v in colour)
    w = np.array([0.114, 0.587, 0.299], np.float64)
    desat = sat * np.eye(3) + (1.0 - sat) * np.outer(np.ones(3), w)
    m = contrast * np.diag([1.0 + wb, 1.0, 1.0 - wb]) @ desat
    return np.hstack([m, np.full((3, 1), brightness)]).astype(np.float32)


def codec_coring(img: np.ndarray, threshold: float) -> np.ndarray:
    """A video codec's quantisation of fine detail (:data:`CODEC_CORING`): the uint8 frame's detail
    above its sigma-1 px blur, soft-thresholded at *threshold* grey levels."""
    f = img.astype(np.float32)
    base = cv2.GaussianBlur(f, (0, 0), 1.0)
    d = f - base
    d = np.sign(d) * np.maximum(np.abs(d) - np.float32(threshold), 0.0)
    return np.clip(base + d + 0.5, 0, 255).astype(np.uint8)


def camera_colour(img: np.ndarray, colour: Sequence[float]) -> np.ndarray:
    """:func:`camera_matrix` applied to a BGR frame (uint8 in, uint8 out; float in, float out)."""
    return cv2.transform(img, camera_matrix(colour))


def motion_kernel(length: int, angle: float) -> np.ndarray:
    """Normalised line kernel of *length* px at *angle* degrees."""
    length = max(1, int(length))
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), float(angle), 1.0),
                       (length, length))
    return k / max(float(k.sum()), 1e-6)


def apply_optics(img: np.ndarray, cam: Mapping[str, Any]) -> np.ndarray:
    """The camera stage's defocus / motion blur (frames and alpha maps alike)."""
    if cam.get("defocus"):
        img = cv2.GaussianBlur(img, (0, 0), float(cam["defocus"]))
    if cam.get("motion"):
        img = cv2.filter2D(img, -1, motion_kernel(*cam["motion"]))
    return img


def frame_cap_pass(rows: Iterable[tuple[int, str]], n_positives: int, share: float = FRAME_CAP_SHARE,
                   groups: Mapping[str, str] | None = None, group_share: float = BGX_SOURCE_CAP_SHARE,
                   ) -> tuple[list[int], set[str], int]:
    """Round 4g P3h (ruling 21: no background frame over FRAME_CAP_SHARE of a render's positives, the slot walk
    and the reserve draws alike -- cal784 B-half: one frame 11 of 150).  *rows*: ``(index, background key)`` of
    the emitted positives; *n_positives*: the render's positives.  Each frame keeps its first ``cap = max(1,
    floor(share x n_positives))`` positives by index; returns ``(the indices past them -- to be rendered again
    with the closed frames excluded, in index order; the frames at the cap (closed); cap)``.  A render repeats
    the pass until no index is past its frame's cap (:func:`mlcore.training.composite_render.render`): each
    pass is a function of the rows before it, so the result is deterministic.

    Ruling 77: *groups* (``{background key: source}``, every key of the capped sources) caps each source at ``max(1,
    floor(group_share x n_positives))`` positives the same way; a source at its cap closes all of its frames."""
    cap = max(1, int(math.floor(float(share) * int(n_positives) + 1e-9)))
    groups = groups or {}
    gcap = max(1, int(math.floor(float(group_share) * int(n_positives) + 1e-9)))
    seen: Counter = Counter()
    gseen: Counter = Counter()
    over: list[int] = []
    for index, key in sorted(rows):
        g = groups.get(key)
        if seen[key] >= cap or (g is not None and gseen[g] >= gcap):
            over.append(int(index))
        else:
            seen[key] += 1
            if g is not None:
                gseen[g] += 1
    closed = {k for k, v in seen.items() if v >= cap}
    closed |= {k for k, g in groups.items() if gseen[g] >= gcap}
    return over, closed, cap


class CompositeGenerator:
    """Deterministic on-the-fly composites from a built cache.

    ``sample(index, epoch)`` depends only on ``(seed, split, epoch, index)`` and
    the cache contents.  Per sample, the *scene* -- tile mode, vehicle box share,
    c_ver crop upscale and aspect, camera stage -- is drawn first, from the same
    distributions for positives and negatives, and kept when a placement is
    re-drawn, so neither the label nor the re-drawing can be read off them (C6).
    """

    def __init__(
        self,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        split: str = "train",
        *,
        seed: int = 1337,
        size: int = TILE,
        cver_share: float = CVER_SHARE,
        negative_fraction: float = NEGATIVE_FRACTION,
        enhance_fraction: float = ENHANCE_FRACTION,
        exclude: str | Path | ExclusionList | None = None,
        background_weights: Mapping[str, float] | None = None,
        element_weights: Mapping[str, float] | None = None,
        data_root: str | Path | None = None,
        apply_dbnet_screen: bool = False,
        mined_share: float | None = None,
        use_feasibility: bool = True,
        label_variant: str | None = None,
        dual_labels: bool = False,
        plume_library: str | Path | None = None,
    ) -> None:
        if split not in {"train", "val"}:
            raise ValueError(f"split must be train or val, got {split!r}")
        # Round 4g P3m (ruling 58): the label variant (no acceptance rule any more)
        self.label_variant = str(LABEL_VARIANT if label_variant is None else label_variant)
        if self.label_variant not in LABEL_VARIANTS:
            raise ValueError(f"label_variant must be one of {LABEL_VARIANTS}, got {label_variant!r}")
        # Round 4g P3n (ruling 67): every tile also carries both arms' masks (meta["arm_masks"])
        self.dual_labels = bool(dual_labels)
        self.cache_dir = Path(cache_dir)
        self.split = split
        self.seed = int(seed)
        self.size = int(size)
        self.cver_share = float(cver_share)
        self.negative_fraction = float(negative_fraction)
        self.enhance_fraction = float(enhance_fraction)
        manifest = load_cache_manifest(self.cache_dir)
        major = int(str(manifest.get("generator_version") or "0").split(".")[0] or 0)
        if major < CACHE_INDEX_MAJOR:
            raise ValueError(f"composite cache {self.cache_dir} was indexed by generator "
                             f"{manifest.get('generator_version')}: run `derive` for a round-4 index (camera's own "
                             "vehicle flagged, close-range vehicles eligible)")
        self.cache_manifest = manifest
        self.elements_dir = Path(manifest.get("elements_dir") or self.cache_dir)
        recorded = Path(str(manifest.get("data_root") or ""))
        self.data_root = Path(data_root) if data_root else (recorded if recorded.is_dir() else DEFAULT_DATA_ROOT)
        exclusion = ExclusionList.from_dict(manifest["exclusion"])
        extra = exclude if exclude is not None else os.environ.get(EXCLUDE_ENV)
        if isinstance(extra, ExclusionList):
            exclusion = exclusion.union(extra)
        elif extra:
            exclusion = exclusion.union(ExclusionList.load(extra))
        fresh = current_identity_fields(self.data_root)
        # Opt-in only (see build_cache): DB-Net's flags are ~97% false positives.
        screen_path = self.cache_dir / "dbnet_screen.json"
        screen = load_dbnet_screen(screen_path) if apply_dbnet_screen and screen_path.is_file() else None
        # Streamed and slimmed: every row is exclusion-checked (both splits), and
        # only what sampling reads is kept -- six DataLoader workers hold a copy.
        self.backgrounds = []
        bad: list[str] = []
        hood = load_hood_review(self.cache_dir)
        self.hood_counts: Counter = Counter()
        # Round 4g P3m (ruling 59): frames the background screen found real smoke in -- both splits, both classes
        self._bg_excluded_keys, self._bg_excluded_groups, self.background_exclusion = \
            load_background_exclusion(self.cache_dir)
        excluded: Counter = Counter()
        bgx_screen = load_bgx_screen(self.cache_dir)  # round 4g P3n: the screened expansion frames
        bgx_bad: list[str] = []
        self.bgx_counts: Counter = Counter()
        for r in _iter_jsonl(self.cache_dir / "backgrounds.jsonl"):
            hit = _row_hit(exclusion, r, fresh)
            if hit:
                bad.append(hit)
                continue
            if r["dataset"] == BGX_DATASET:
                why_bgx = bgx_row_problem(r, bgx_screen)
                if why_bgx:
                    bgx_bad.append(why_bgx)
                    continue
                self.bgx_counts[r["split"]] += 1
            if r["key"] in self._bg_excluded_keys or r["group"] in self._bg_excluded_groups:
                excluded[r["split"]] += 1
                continue
            if r["split"] != split:
                continue
            if screen is not None and screen_verdict(r, screen, self.data_root) is not False:
                continue  # flagged (real smoke would be labelled background) or never screened
            review = hood.get(r["group"], {})
            if "drop" in review:
                self.hood_counts["dropped_frames"] += 1
                continue  # round 4g: no background (interior, people / animal scene, trailer rear)
            ego_line = float(r.get("ego_line", 1.0))
            if "guard" in review:
                ego_line = min(ego_line, float(review["guard"]))
                self.hood_counts["guarded_frames"] += 1
            fh0 = float(r["shape"][0])
            dets = []
            for d in eligible_vehicles(r["detections"], r["shape"], size=self.size, roi=False):
                view = source_view(d, r["shape"])
                if view is not None and ego_line < 1.0 and \
                        (d["bbox"]["y"] + d["bbox"]["h"]) / fh0 > ego_line + EGO_SOURCE_MARGIN:
                    view = None  # round 4g: at / under the camera's own hood -- never a source
                    self.hood_counts["sources_below_guard"] += 1
                dets.append({"bbox": d["bbox"], "vehicle_type": d["vehicle_type"], "view": view,
                             "heavy": d["vehicle_type"] in STACK_TYPES and float(d.get("p_heavy", 0.0)) >= P_HEAVY_MIN})
            if dets:
                self.backgrounds.append({"key": r["key"], "dataset": r["dataset"], "rel": r["rel"],
                                         "group": r["group"], "sha256": r.get("sha256", ""), "shape": r["shape"],
                                         "detections": dets,
                                         "all_boxes": [[d["bbox"][k] for k in ("x", "y", "w", "h")]
                                                       for d in r["detections"]],
                                         "people": r.get("people", []), "ego_line": ego_line,
                                         "hood_reviewed": bool(review)})
        self.background_exclusion = dict(self.background_exclusion, dropped_rows=dict(sorted(excluded.items())))
        if bgx_bad:
            raise ContaminationError(f"{len(bgx_bad)} bgx background row(s) are not screened clean: {bgx_bad[:20]}")
        els = _read_jsonl(self.cache_dir / "elements.jsonl")
        bad += [h for h in (_row_hit(exclusion, r, fresh, element=True) for r in els) if h]
        if bad:
            raise ContaminationError(f"{len(bad)} cached composite source(s) are on the evaluation exclusion list: "
                                     f"{bad[:20]}")
        reviewed, rejected = load_element_review(self.cache_dir)
        self.elements = [r for r in els if r["split"] == split and r["key"] not in rejected
                         and (reviewed is None or r["key"] in reviewed)]
        if not self.backgrounds:
            raise ValueError(f"composite cache {self.cache_dir} has no {split} background with an eligible vehicle")
        if not self.elements:
            raise ValueError(f"composite cache {self.cache_dir} has no {split} smoke element")
        # Round 4g P3e (ruling 11): the loose floor is part of the structural pass.  P3m (ruling 58): no rule labels it
        self.floor_rule = VisibilityRule(LOOSE_RULE)
        self.feasibility_status: dict[str, Any] = {"used": False}
        self._infeasible = self._load_feasibility() if use_feasibility else set()
        self._build_pools(background_weights or BACKGROUND_WEIGHTS)
        self._el_index, self._el_p, self.element_shares = self._weighted(
            self.elements, element_weights or ELEMENT_WEIGHTS, ELEMENT_WEIGHT_REF)
        self._mined = self._load_mined()
        self._mined_cells: dict[tuple[str, int], Any] = {}
        share = MINED_DBNET_SHARE if mined_share is None else float(mined_share)
        self.mined_share = share if self._mined else 0.0
        self.negative_kinds = negative_kind_weights(self.mined_share)
        self._neg_names = list(self.negative_kinds)
        p = np.array([self.negative_kinds[k] for k in self._neg_names], np.float64)
        self._neg_probs = p / p.sum()
        self._split_id = int(zlib.crc32(split.encode("utf-8")))
        self._bg_cache = _LRU(32)
        self._el_cache = _LRU(256)
        self._dense_cache = _LRU(512)
        self._sorted_cache = _LRU(512)
        self._low_cache = _LRU(512)
        self._level_cache = _LRU(96)
        self._texture_cache = _LRU(96)
        self._sim_cache = _LRU(SIM_CACHE_SIZE)
        self._sim_unfit: dict[str, str | None] = {}
        self._sim_filtered: bool | None = None
        self._sims: PS.SimLibrary | None = None
        if PLUME_DENSITY in ("sim", "hybrid"):
            self._sim_library()  # round 4g P3i: the plume density's source must be in the cache
        # Round 5 (generator 5.0.0): the real-plume library -- *plume_library*, else $ASG_PLUME_LIBRARY, else the
        # cache's (or the cache it was derived from) real_plumes/ -- this split's tailpipe elements, every one of
        # them (both splits) checked against the evaluation exclusion list
        self._plumes: PL.PlumeLibrary | None = None
        if PLUME_DENSITY == "library":
            root = PL.resolve_library(plume_library, os.environ, dict.fromkeys((self.cache_dir, self.elements_dir)))
            self._plumes = PL.PlumeLibrary(root, split)
            bad_pl = self._plumes.exclusion_hits(exclusion.hits)
            if bad_pl:
                raise ContaminationError(f"{len(bad_pl)} real-plume element(s) come from evaluation media: {bad_pl[:20]}")
            if not len(self._plumes):
                raise ValueError(f"real-plume library {root} has no {split} tailpipe element")
        self.rejections: Counter = Counter()
        self._exclude: frozenset[int] = frozenset()  # P3h (ruling 21): frames a render's cap has closed
        self.last_rejects: Counter = Counter()  # the reasons of the latest sample()'s rejected candidates
        self._anchor: int | None = None

    # -- pools ------------------------------------------------------------- #

    def _load_feasibility(self) -> set[tuple[int, int, int]]:
        """``(background index, detection index, box-share bin)`` the feasibility screen found no plume for
        (:data:`FEASIBILITY_FILE`; matched by the vehicle's box)."""
        path = self.cache_dir / FEASIBILITY_FILE
        out: set[tuple[int, int, int]] = set()
        if not path.is_file():
            self.feasibility_status = {"used": False, "why": "no file"}
            return out
        by_key = {b["key"]: i for i, b in enumerate(self.backgrounds)}
        stale = 0
        for r in _iter_jsonl(path):
            if r.get("rule") != FEASIBILITY_RULE:
                stale += 1  # round 4g (P6): screened under other rules -- ignored
                continue
            bi = by_key.get(r["key"])
            if bi is None:
                continue
            boxes = {tuple(float(d["bbox"][k]) for k in ("x", "y", "w", "h")): di
                     for di, d in enumerate(self.backgrounds[bi]["detections"])}
            di = boxes.get(tuple(float(v) for v in r["bbox"]))
            if di is None:
                continue
            out.update((bi, di, int(b)) for b, (ok, _tried) in r["bins"].items() if not ok)
        self.feasibility_status = {"used": bool(out) or not stale, "rule": FEASIBILITY_RULE, "stale_rows": stale,
                                   "infeasible": len(out)}
        if stale:
            logger.warning("%s: %d feasibility rows of another rule version ignored (re-run `feasibility`)",
                           path, stale)
        return out

    def _load_mined(self) -> dict[tuple[int, int], list[tuple[tuple[int, int, int, int], float, int]]]:
        """The mined DB-Net regions (:data:`MINED_FILE`) of this split's frames, per source vehicle
        ``(background index, detection index)`` they were kept for: ``[(crop x0 y0 x1 y1, p_max, n_blocks)]``
        in background pixels.  Matched by the vehicle's box; frames no longer in the cache, regions marked
        ``rejected`` (by-eye purity review) and non-source vehicles are skipped."""
        path = self.cache_dir / MINED_FILE
        out: dict[tuple[int, int], list[tuple[tuple[int, int, int, int], float, int]]] = {}
        if not path.is_file():
            return out
        by_key = {b["key"]: i for i, b in enumerate(self.backgrounds)}
        for r in _iter_jsonl(path):
            bi = by_key.get(r["key"])
            if bi is None or r.get("split") != self.split:
                continue
            bg = self.backgrounds[bi]
            if [int(v) for v in r["shape"]] != [int(v) for v in bg["shape"]]:
                continue
            boxes = {tuple(float(d["bbox"][k]) for k in ("x", "y", "w", "h")): di
                     for di, d in enumerate(bg["detections"]) if d["view"] in SOURCE_VIEWS}
            for g in r["regions"]:
                if g.get("rejected"):
                    continue
                crop = tuple(int(v) for v in g["crop"])
                for veh in g["vehicles"]:
                    di = boxes.get(tuple(float(v) for v in veh[2]))
                    if di is not None:
                        out.setdefault((bi, di), []).append((crop, float(g["p_max"]), int(g["n_blocks"])))
        return out

    def _mined_pick(self, rng: np.random.Generator, scene: Mapping[str, Any]) -> tuple[int, int] | None:
        """A source vehicle with mined regions in the scene's (tile mode, box-share) cell, the cell's
        dataset draw probabilities kept (None when the cell has none)."""
        pool = "pos:" + scene["mode"]
        key = (pool, self._pools[pool + ":nearest"][scene["bin"]])
        if key not in self._mined_cells:
            cell = self._pools[pool][key[1]]
            p, lists = [], []
            for pn, frs in zip(cell["p"], cell["frames"]):
                pairs = [(bi, di) for bi in frs.tolist() for di in cell["veh"][bi] if (bi, di) in self._mined]
                if pairs:
                    p.append(float(pn))
                    lists.append(pairs)
            self._mined_cells[key] = (np.array(p) / sum(p), lists) if lists else None
        cand = self._mined_cells[key]
        if cand is None:
            return None
        pairs = cand[1][int(rng.choice(len(cand[1]), p=cand[0]))]
        return pairs[int(rng.integers(len(pairs)))]

    def _mined_crop(self, pick: tuple[int, int], xf: tuple[float, float, float], shape: Sequence[int],
                    upscale: float) -> tuple[tuple[int, int, int, int], dict[str, Any]] | None:
        """The vehicle's mined region, as proposed (bbox + 10%), in frame pixels: of those at least
        :data:`MINED_MIN_INSIDE` inside the (zoomed) frame, the one whose crop upscale is nearest the scene's
        (the tile is then cut around its centre with the scene's geometry, :meth:`_negative`)."""
        h, w = int(shape[0]), int(shape[1])
        x0w, y0w, sc = xf
        best = None
        for crop, p_max, n_blocks in self._mined[pick]:
            fx0, fy0 = (crop[0] - x0w) * sc, (crop[1] - y0w) * sc
            fx1, fy1 = (crop[2] - x0w) * sc, (crop[3] - y0w) * sc
            ix0, iy0 = int(max(0, math.floor(fx0))), int(max(0, math.floor(fy0)))
            ix1, iy1 = int(min(w, math.ceil(fx1))), int(min(h, math.ceil(fy1)))
            if ix1 - ix0 < 8 or iy1 - iy0 < 8:
                continue
            if (ix1 - ix0) * (iy1 - iy0) < MINED_MIN_INSIDE * (fx1 - fx0) * (fy1 - fy0):
                continue
            d = abs(math.log(crop_upscale(ix1 - ix0, iy1 - iy0, self.size) / float(upscale)))
            if best is None or d < best[0]:
                best = (d, (ix0, iy0, ix1, iy1), {"mined_crop": list(crop), "mined_p_max": p_max,
                                                  "mined_n_blocks": n_blocks})
        return None if best is None else (best[1], best[2])

    def _build_pools(self, weights: Mapping[str, float]) -> None:
        """Source vehicles per tile mode and box-share bin (zoom windows included), with per-bin dataset
        draw probabilities; and each source frame's cells (round 4c, W6)."""
        edges = np.asarray(BOX_SHARE_BIN_EDGES)
        nbins = len(edges) - 1
        n_bg = Counter(b["dataset"] for b in self.backgrounds)
        default = float(np.mean(list(weights.values()))) if weights else 1.0
        ds_weight = {d: float(weights.get(d, default)) * min(1.0, n / float(BACKGROUND_WEIGHT_REF))
                     for d, n in n_bg.items()}

        def bin_of(share: float) -> int:
            return int(np.clip(np.searchsorted(edges, share, side="right") - 1, 0, nbins - 1))

        # pool -> bin -> dataset -> frame index -> vehicle indices (only source vehicles: F1, C6)
        raw: dict[str, list[dict[str, dict[int, list[int]]]]] = {m: [{} for _ in range(nbins)]
                                                                  for m in ("pos:roi", "pos:cver")}
        counts: Counter = Counter()
        for bi, bg in enumerate(self.backgrounds):
            fh, fw = (int(v) for v in bg["shape"])
            for di, d in enumerate(bg["detections"]):
                if not eligible_vehicles([d], bg["shape"], size=self.size, roi=False):
                    continue
                modes = ["cver"] + (["roi"] if eligible_vehicles([d], bg["shape"], size=self.size) else [])
                for m in modes:
                    counts[m] += 1
                if d.get("view") not in SOURCE_VIEWS:
                    continue
                share = d["bbox"]["w"] * d["bbox"]["h"] / float(fh * fw)
                for m in modes:
                    counts["pos:" + m] += 1
                    z_hi = zoom_cap((d["bbox"]["x"], d["bbox"]["y"], d["bbox"]["w"], d["bbox"]["h"]), (fh, fw), 1.0)
                    for b in range(bin_of(share), bin_of(min(1.0, share * z_hi ** 2)) + 1):
                        if (bi, di, b) in self._infeasible:
                            counts["infeasible:" + m] += 1
                            continue
                        raw["pos:" + m][b].setdefault(bg["dataset"], {}).setdefault(bi, []).append(di)
        self._pools: dict[str, Any] = {}
        self.vehicle_counts = {m: int(counts[m]) for m in ("roi", "cver", "pos:roi", "pos:cver", "infeasible:roi",
                                                          "infeasible:cver")}
        self.background_shares: dict[str, dict[str, int]] = {}
        self._frame_cells: dict[int, list[tuple[str, int]]] = {}
        for m, bins in raw.items():
            pool: list[dict[str, Any] | None] = []
            for by_ds in bins:
                names = sorted(by_ds)
                if not names:
                    pool.append(None)
                    continue
                p = np.array([ds_weight.get(n, default) for n in names], np.float64)
                frames = [np.array(sorted(by_ds[n]), np.int32) for n in names]
                pool.append({"names": names, "p": p / p.sum(), "frames": frames,
                             "veh": {bi: tuple(dis) for n in names for bi, dis in by_ds[n].items()}})
            filled = [i for i, b in enumerate(pool) if b is not None]
            if not filled:
                raise ValueError(f"composite cache {self.cache_dir} has no {self.split} source vehicle for "
                                 f"{m[4:]} tiles")
            n_fr = {i: sum(len(f) for f in pool[i]["frames"]) for i in filled}
            if max(n_fr.values()) >= MIN_CELL_FRAMES:
                filled = [i for i in filled if n_fr[i] >= MIN_CELL_FRAMES]
            nearest = [min(filled, key=lambda j: (abs(j - i), j)) for i in range(nbins)]
            self._pools[m] = pool
            self._pools[m + ":nearest"] = nearest
            share_ds: Counter = Counter()
            for c, cell in enumerate(pool):
                if cell:
                    for n, fr in zip(cell["names"], cell["frames"]):
                        share_ds[n] += len(fr)
                        for bi in fr.tolist():
                            self._frame_cells.setdefault(bi, []).append((m, c))
            self.background_shares[m] = dict(sorted(share_ds.items()))
        # demand of each (pool, cell): the scene draws that land there (nearest filled bin)
        drng = np.random.default_rng(_SLOT_STREAM)
        shares = np.array([draw_box_share(drng) for _ in range(20000)])
        pb = np.bincount(np.clip(np.searchsorted(edges, shares, side="right") - 1, 0, nbins - 1),
                         minlength=nbins) / float(len(shares))
        self._cell_demand: dict[tuple[str, int], float] = Counter()
        for m, pm in (("pos:cver", self.cver_share), ("pos:roi", 1.0 - self.cver_share)):
            for b in range(nbins):
                self._cell_demand[(m, self._pools[m + ":nearest"][b])] += pm * float(pb[b])
        # Cell weights: a frame goes to one of its cells with probability proportional to their
        # weights, balanced (iterative scaling) so each cell expects frames in proportion to its demand.
        # Only cells some scene draws into take part.
        cell_ids = sorted({c for cells in self._frame_cells.values() for c in cells if self._cell_demand.get(c, 0) > 0})
        cix = {c: i for i, c in enumerate(cell_ids)}
        self._frame_cells = {bi: [c for c in cells if c in cix] for bi, cells in self._frame_cells.items()}
        self._frame_cells = {bi: cells for bi, cells in self._frame_cells.items() if cells}
        rows = np.array([k for k, cells in enumerate(self._frame_cells.values()) for _ in cells], np.int64)
        cols = np.array([cix[c] for cells in self._frame_cells.values() for c in cells], np.int64)
        dem = np.array([self._cell_demand[c] for c in cell_ids], np.float64)
        target = dem / max(dem.sum(), 1e-12) * len(self._frame_cells)
        w = np.ones(len(cell_ids), np.float64)
        for _ in range(60):
            norm = np.bincount(rows, weights=w[cols], minlength=len(self._frame_cells))
            expected = np.bincount(cols, weights=w[cols] / norm[rows], minlength=len(cell_ids))
            w = np.clip(w * (target / np.maximum(expected, 1e-9)) ** 0.5, 1e-6, 1e6)
        self._cell_weight = {c: float(w[cix[c]]) for c in cell_ids}
        self._cell_want = {c: float(dem[cix[c]] / max(dem.sum(), 1e-12) * len(self._frame_cells)) for c in cell_ids}
        self._flatten_frames(ds_weight, default)
        self._slots: _LRU = _LRU(4)
        self._ranks: dict[int, dict[str, Any]] = {}

    def _flatten_frames(self, ds_weight: Mapping[str, float], default: float) -> None:
        """Round 4g P3g (ruling 17): each demanded cell's frame draw weights (``self._frame_p[cell]``: frame
        indices, probabilities) and its scene spill (``self._spill[cell]``: share, target bin) -- see
        :data:`FRAME_CAP_SHARE`."""
        cap = FRAME_CAP_SHARE * FRAME_CAP_MARGIN
        gcap = BGX_SOURCE_CAP_SHARE * FRAME_CAP_MARGIN
        cells = sorted(c for c, d in self._cell_demand.items() if d > 0)
        grp = {i: str(b["group"]) for i, b in enumerate(self.backgrounds)
               if str(b.get("key", "")).startswith(BGX_DATASET + ":")}      # ruling 77: the capped sources
        base: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
        for c in cells:
            cell = self._pools[c[0]][c[1]]
            frs, ws = [], []
            for n, fr in zip(cell["names"], cell["frames"]):
                w_ds = float(ds_weight.get(n, default)) * min(1.0, len(fr) / float(FRAME_COUNT_REF)) / max(len(fr), 1)
                for bi in fr.tolist():
                    hi = int(self.backgrounds[bi]["shape"][0]) >= HIGH_RES_MIN_H
                    frs.append(bi)
                    ws.append(w_ds * (HIGH_RES_WEIGHT if hi else 1.0))
            w = np.asarray(ws, np.float64)
            base[c] = (np.asarray(frs, np.int64), w / w.sum())
        nbins = len(BOX_SHARE_BIN_EDGES) - 1
        spill: dict[tuple[str, int], tuple[float, int]] = {}
        total = max(float(sum(self._cell_demand[c] for c in cells)), 1e-12)
        q = {c: base[c][1].copy() for c in cells}
        for _outer in range(12):
            dem = {c: self._cell_demand[c] / total for c in cells}
            for c, (s_c, tb) in spill.items():
                tc = (c[0], self._pools[c[0] + ":nearest"][tb])
                dem[c] -= s_c * self._cell_demand[c] / total
                dem[tc] = dem.get(tc, 0.0) + s_c * self._cell_demand[c] / total
            q = {c: base[c][1].copy() for c in cells}
            share: dict[int, float] = {}
            gshare: dict[str, float] = {}
            for _inner in range(400):  # cap the over-drawn frames and sources, renormalise, repeat
                share = {}
                for c in cells:
                    for bi, qq in zip(base[c][0].tolist(), (dem.get(c, 0.0) * q[c]).tolist()):
                        share[bi] = share.get(bi, 0.0) + qq
                gshare = {}
                for bi, g in grp.items():
                    gshare[g] = gshare.get(g, 0.0) + share.get(bi, 0.0)
                if max(share.values()) <= cap * 1.001 and max(gshare.values(), default=0.0) <= gcap * 1.001:
                    break
                for c in cells:
                    f = np.array([min(1.0, cap / max(share[bi], 1e-12))
                                  * (min(1.0, gcap / max(gshare[grp[bi]], 1e-12)) if bi in grp else 1.0)
                                  for bi in base[c][0].tolist()])
                    q[c] = q[c] * f
                    q[c] = q[c] / q[c].sum()
            over = [c for c in cells if max(share[bi] for bi in base[c][0].tolist()) > cap * 1.02
                    and spill.get(c, (0.0, 0))[0] < FRAME_SPILL_MAX
                    and any(self._pools[c[0] + ":nearest"][b] < c[1] for b in range(nbins))]
            if not over:
                break
            # the cell that loads its frames most (demand per frame) spills part of its scenes to the cell below
            c = max(over, key=lambda c_: dem.get(c_, 0.0) / len(base[c_][0]))
            tb = max(b for b in range(nbins) if self._pools[c[0] + ":nearest"][b] < c[1])
            need = 1.0 - cap / max(share[bi] for bi in base[c][0].tolist())
            spill[c] = (min(FRAME_SPILL_MAX, 1.0 - (1.0 - spill.get(c, (0.0, tb))[0]) * (1.0 - need)), tb)
        self._frame_p = {c: (base[c][0], q[c]) for c in cells}
        self._spill = spill
        self.frame_cap = {"expected_max_share": round(max(share.values()), 4), "cap": round(cap, 4),
                          "bgx_source_cap": round(gcap, 4),
                          "bgx_source_expected_max_share": round(max(gshare.values(), default=0.0), 4),
                          "bgx_expected_share": round(sum(gshare.values()), 4),
                          "spill": {f"{c[0]}:{c[1]}": [round(v[0], 3), int(v[1])] for c, v in sorted(spill.items())}}

    def capped_groups(self, by_index: bool = False) -> dict[Any, str]:
        """Ruling 77: ``{background key (or index): source}`` of the frames under the per-source cap
        (:data:`BGX_SOURCE_CAP_SHARE`): the bgx rows, by their split group."""
        pre = BGX_DATASET + ":"
        return {(i if by_index else b["key"]): str(b["group"]) for i, b in enumerate(self.backgrounds)
                if str(b.get("key", "")).startswith(pre)}

    def expected_shares(self) -> dict[str, dict[str, float]]:
        """The flattened weights' expected share of the positives per background frame (key), per dataset and per
        bgx source (:meth:`_flatten_frames`; before the spill and the render's hard pass)."""
        total = max(float(sum(self._cell_demand[c] for c in self._frame_p)), 1e-12)
        frame: dict[str, float] = {}
        for c, (frs, q) in self._frame_p.items():
            for bi, qq in zip(frs.tolist(), (self._cell_demand[c] / total * q).tolist()):
                k = self.backgrounds[bi]["key"]
                frame[k] = frame.get(k, 0.0) + qq
        ds: dict[str, float] = {}
        for i, b in enumerate(self.backgrounds):
            if b["key"] in frame:
                n = str(b.get("dataset") or str(b["key"]).split(":")[0])
                ds[n] = ds.get(n, 0.0) + frame[b["key"]]
        src: dict[str, float] = {}
        for k, g in self.capped_groups().items():
            src[g] = src.get(g, 0.0) + frame.get(k, 0.0)
        return {"frame": frame, "dataset": ds, "bgx_source": src}

    def _spill_scene(self, rng: np.random.Generator, pool: str, share: float, b: int) -> tuple[float, int]:
        """A scene's box share and bin after its cell's spill (:data:`FRAME_SPILL_MAX`): one more draw when the
        cell spills, a second (the share, log-uniform in the top third of the target bin, next to the bin it
        leaves: box_over_frame's shape kept) when this scene goes."""
        sp = self._spill.get((pool, self._pools[pool + ":nearest"][b]))
        if sp is None:
            return share, b
        if rng.random() < sp[0]:
            edges = BOX_SHARE_BIN_EDGES
            tb = int(sp[1])
            lo, hi = math.log(edges[tb]), math.log(edges[tb + 1])
            share = float(math.exp(rng.uniform(lo + (hi - lo) * 2.0 / 3.0, hi)))
            return share, tb
        return share, b

    def _epoch_cells(self, epoch: int) -> dict[tuple[str, int], dict[str, Any]]:
        """This epoch's frame order per (pool, cell) (W6): see :data:`SLOT_ATTEMPTS`."""
        def make() -> dict[tuple[str, int], dict[str, Any]]:
            rng = np.random.default_rng([self.seed, self._split_id, int(epoch), _SLOT_STREAM])
            assigned: dict[tuple[str, int], dict[str, list[int]]] = {}
            # Round 4g P3g (ruling 17): every demanded cell walks all of its frames the flattened weights keep
            # (FRAME_WALK_MIN_REL); a frame shared by cells is walked by each, its load held by the weights
            # (_flatten_frames: a close-range frame saturated by its own cell drops out of the mid-range walks).
            # Round 4d's exclusive assignment (each frame to the one cell furthest below its share) left the
            # ROI tiles' largest box-share cell 3 frames for its slots; their later draws then piled onto the
            # one of them that held a plume (16 of 200 positives, non-gate seed 4242).
            for c in sorted(self._frame_p):
                frs, q = self._frame_p[c]
                for bi, qq in zip(frs.tolist(), q.tolist()):
                    if qq >= FRAME_WALK_MIN_REL / len(frs):
                        assigned.setdefault(c, {}).setdefault(self.backgrounds[bi]["dataset"], []).append(bi)
            out: dict[tuple[str, int], dict[str, Any]] = {}
            for c, by_ds in assigned.items():
                cell = self._pools[c[0]][c[1]]
                names = [n for n in cell["names"] if n in by_ds]
                fq = dict(zip(*(v.tolist() for v in self._frame_p[c]))) if c in self._frame_p else {}
                if fq:  # P3g (ruling 17): the datasets by their frames' flattened weights here
                    p = np.array([sum(fq.get(bi, 0.0) for bi in by_ds[n]) for n in names], np.float64) + 1e-12
                else:
                    p = np.array([cell["p"][cell["names"].index(n)] for n in names], np.float64)
                orders = []
                for n in names:
                    frs = by_ds[n]
                    groups: dict[str, list[int]] = {}
                    for bi in frs:
                        groups.setdefault(self.backgrounds[bi]["group"], []).append(bi)
                    keyed = []
                    for g in sorted(groups):
                        members = groups[g]
                        perm = rng.permutation(len(members))
                        for level, j in enumerate(perm):
                            bi = members[int(j)]
                            hi = int(self.backgrounds[bi]["shape"][0]) >= HIGH_RES_MIN_H
                            keyed.append((level, float(rng.exponential()) / (HIGH_RES_WEIGHT if hi else 1.0), bi))
                    keyed.sort()
                    orders.append(np.array([k[2] for k in keyed], np.int32))
                key = [self.seed, self._split_id, int(epoch), _SLOT_STREAM, int(c[1]), int(c[0] == "pos:roi")]
                out[c] = {"names": names, "p": p / p.sum(), "orders": orders,
                                          "walk": {d: {"choice": [], "seen": [], "used": np.zeros(len(names), np.int64),
                                       "rng": np.random.default_rng([*key, d])} for d in (0, 1)}}
            return out
        return self._slots.get(int(epoch), make)

    def _slot_frame(self, epoch: int, cell_key: tuple[str, int], position: int, backward: bool = False,
                    ) -> int | None:
        """The frame at *position* of this epoch's walk through a cell, from its start or (*backward*)
        from its end (None: the cell got no frame this epoch)."""
        cells = self._epoch_cells(epoch)
        st = cells.get(cell_key)
        if st is None:
            return None
        wk = st["walk"][int(backward)]
        sizes = np.array([len(o) for o in st["orders"]], np.int64)
        while len(wk["choice"]) <= position:  # positions are generated in order: a fixed sequence
            # a dataset by its weight among those with frames left in this pass over the cell
            left = wk["used"] < sizes
            if not left.any():
                wk["used"][:] = 0
                left = sizes > 0
            p = np.where(left, st["p"], 0.0)
            k = int(np.searchsorted(np.cumsum(p) / p.sum(), wk["rng"].random(), side="right").clip(0, len(p) - 1))
            wk["choice"].append(k)
            wk["seen"].append(int(wk["used"][k]))
            wk["used"][k] += 1
        k = int(wk["choice"][position])
        order = st["orders"][k]
        j = int(wk["seen"][position]) % len(order)
        return int(order[len(order) - 1 - j] if backward else order[j])

    def _scene_cell(self, index: int, epoch: int) -> tuple[str, int] | None:
        """The (pool, cell) of positive *index*'s scene (None for a negative), from its first draws only
        (the order of :meth:`_head` and :meth:`_scene`: class, kind, tile mode, box share)."""
        rng = np.random.default_rng([self.seed, self._split_id, int(epoch), int(index)])
        if rng.random() < self.negative_fraction:
            return None
        pool = "pos:" + ("cver" if rng.random() < self.cver_share else "roi")
        edges = np.asarray(BOX_SHARE_BIN_EDGES)
        share = draw_box_share(rng)
        b = int(np.clip(np.searchsorted(edges, share, side="right") - 1, 0, len(edges) - 2))
        b = self._spill_scene(rng, pool, share, b)[1]
        return pool, self._pools[pool + ":nearest"][b]

    def _rank(self, index: int, epoch: int) -> tuple[tuple[str, int] | None, int]:
        """``(cell, j)``: the (pool, cell) positive *index* draws into and how many earlier positives of
        this epoch draw into it (replaying their first draws; cached per epoch); ``(None, -1)`` for a
        negative."""
        st = self._ranks.get(int(epoch))
        if st is None:
            if len(self._ranks) >= 2:
                self._ranks.clear()
            st = self._ranks[int(epoch)] = {"cells": [], "ranks": [], "count": Counter()}
        while len(st["cells"]) <= index:
            c = self._scene_cell(len(st["cells"]), epoch)
            st["cells"].append(c)
            st["ranks"].append(st["count"][c] if c is not None else -1)
            if c is not None:
                st["count"][c] += 1
        return st["cells"][index], st["ranks"][index]

    @staticmethod
    def _weighted(rows: Sequence[Mapping[str, Any]], weights: Mapping[str, float], ref: int,
                  ) -> tuple[list[list[int]], np.ndarray, dict[str, float]]:
        """Per-dataset draw probabilities: the configured weight, scaled down for datasets with < *ref* items."""
        by: dict[str, list[int]] = {}
        for i, r in enumerate(rows):
            by.setdefault(r["dataset"], []).append(i)
        names = sorted(by)
        default = float(np.mean(list(weights.values()))) if weights else 1.0
        p = np.array([float(weights.get(n, default)) * min(1.0, len(by[n]) / float(ref)) for n in names], np.float64)
        p = p / p.sum()
        return [by[n] for n in names], p, {n: round(float(v), 4) for n, v in zip(names, p)}

    # -- loading ----------------------------------------------------------- #

    def _load_bg(self, row: Mapping[str, Any]) -> np.ndarray:
        """The background frame at its native size (cached; never modify it).  Round 4g P3m (ruling 59): a frame on
        the background exclusion (:data:`BACKGROUND_EXCLUSION_FILE`) is refused."""
        if row["key"] in self._bg_excluded_keys or row.get("group") in self._bg_excluded_groups:
            raise ValueError(f"background {row['key']} is on the background exclusion ({BACKGROUND_EXCLUSION_FILE}): "
                             "real smoke in the frame")

        def make() -> np.ndarray:
            img = cv2.imread(str(self.data_root / row["rel"]), cv2.IMREAD_COLOR)
            if img is None:
                raise OSError(f"background {row['rel']} unreadable")
            if [img.shape[0], img.shape[1]] != list(row["shape"]):
                raise ValueError(f"background {row['rel']} changed size since detection")
            return repair_dark_border(img)
        return self._bg_cache.get(row["key"], make)

    def _frame_window(self, row: Mapping[str, Any], window: Sequence[int]) -> tuple[np.ndarray, float]:
        """A new frame: the ``(x0, y0, w, h)`` window of the background, upsampled to :data:`FRAME_MIN_H`
        rows if it is lower (see :func:`frame_scale`), and the scale it was resized by."""
        x0, y0, ww, wh = (int(v) for v in window)
        img = self._load_bg(row)[y0:y0 + wh, x0:x0 + ww]
        sc = frame_scale((wh, ww))
        if sc > 1.0:
            img = cv2.resize(img, (int(round(ww * sc)), int(round(wh * sc))), interpolation=FRAME_UPSAMPLE_INTERP)
            sc = img.shape[0] / float(wh)
        else:
            img = img.copy()
        return img, sc

    def _load_element(self, row: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        def make() -> tuple[np.ndarray, np.ndarray]:
            rgba = cv2.imread(str(self.elements_dir / row["file"]), cv2.IMREAD_UNCHANGED)
            if rgba is None or rgba.ndim != 3 or rgba.shape[2] != 4:
                raise OSError(f"element {row['file']} unreadable")
            a = rgba[..., 3].astype(np.float32) / 255.0
            inner = a[a > 0.02]
            peak = float(np.percentile(inner, 99.5)) if inner.size else 1.0
            # Peak-normalised: the sampled opacity then means the same for every element.
            # Colour stays uint8 (warped and blurred as such): a third of the memory.
            return np.clip(a / max(peak, 0.05), 0.0, 1.0), np.ascontiguousarray(rgba[..., :3])
        return self._el_cache.get(row["key"], make)

    def _pick(self, rng: np.random.Generator, index: list[list[int]], p: np.ndarray, rows: Sequence[Any]) -> Any:
        group = index[int(rng.choice(len(index), p=p))]
        return rows[group[int(rng.integers(len(group)))]]

    def _vehicle_frame(self, rng: np.random.Generator, scene: dict[str, Any], pick: tuple[int, int] | None = None,
                       ) -> tuple[dict[str, Any], np.ndarray, dict[str, Any], tuple, tuple[float, float, float]]:
        """A background and a source vehicle for the scene's box-share bin and tile mode, the frame
        cut to a zoom window around it when the bin asks for a larger box (:data:`ZOOM_MAX`).

        Round 4 (F1): only vehicles that can be a plume source (:func:`source_view`) -- for
        negatives too, so positives and negatives keep one vehicle / background distribution (C6).
        Round 4c (W6): the first :data:`SLOT_ATTEMPTS` draws of a sample take its slots in this
        epoch's walk through the cell; later draws pick at random.  Returns ``(bg, frame, vehicle,
        box, (x0, y0, scale))``: background-pixel ``(x, y)`` is frame pixel ``((x - x0) * scale,
        (y - y0) * scale)``.  *pick* (or ``scene["pick"]``) ``(background index, detection index)``: that
        vehicle (the mined negatives, :meth:`_mined_pick`; the feasibility screen), zoomed as any other.
        """
        pick = pick if pick is not None else scene.get("pick")
        bi, di = pick if pick is not None else self._vehicle_draw(rng, scene)
        return self._zoom_window(rng, scene, bi, di)

    def _vehicle_draw(self, rng: np.random.Generator, scene: dict[str, Any]) -> tuple[int, int]:
        """The scene cell's next source vehicle ``(background index, detection index)``: slot walk, then random."""
        pool = "pos:" + scene["mode"]
        c_idx = self._pools[pool + ":nearest"][scene["bin"]]
        cell = self._pools[pool][c_idx]
        bi = None
        slot = scene.get("slot")
        draws = int(scene.get("draws", 0))
        scene["draws"] = draws + 1
        ex = self._exclude
        scene["frame_capped"] = False
        if slot is not None and draws < SLOT_SAME_FRAME + SLOT_ATTEMPTS - 1:
            epoch, rank = slot
            bi = (self._slot_frame(epoch, (pool, c_idx), rank) if draws < SLOT_SAME_FRAME else
                  self._slot_frame(epoch, (pool, c_idx), rank * (SLOT_ATTEMPTS - 1) + draws - SLOT_SAME_FRAME,
                                   backward=True))
            if bi is not None and bi in ex:
                bi = None  # P3h (ruling 21): the render's cap has closed this frame -- a random open one
        if bi is None:
            # Round 4g P3g (ruling 17): a slot's later draws, the reserve's and the negatives' -- over the whole
            # cell by the frames' flattened weights (FRAME_CAP_SHARE).  Round 4d had kept a slot's later draws on
            # the frames its cell got that epoch: for a scarce cell a handful, and they piled onto the easiest.
            frs, fp = self._frame_p[(pool, c_idx)]
            if ex:  # P3h (ruling 21): over the cell's frames the render's cap leaves open
                fp = fp * np.fromiter((int(f) not in ex for f in frs.tolist()), np.float64, len(frs))
                tot = float(fp.sum())
                if tot <= 0.0:
                    scene["frame_capped"] = True  # every frame of the cell is closed: the candidate is given up
                    fp = self._frame_p[(pool, c_idx)][1]
                else:
                    fp = fp / tot
            bi = int(frs[int(rng.choice(len(frs), p=fp))])
        dis = cell["veh"][bi]
        return bi, int(dis[int(rng.integers(len(dis)))])

    def _zoom_window(self, rng: np.random.Generator, scene: dict[str, Any], bi: int, di: int,
                     ) -> tuple[dict[str, Any], np.ndarray, dict[str, Any], tuple, tuple[float, float, float]]:
        bg = self.backgrounds[bi]
        veh = bg["detections"][di]
        b = veh["bbox"]
        fh, fw = (int(v) for v in bg["shape"])
        bx, by, bw, bh = (float(b[k]) for k in ("x", "y", "w", "h"))
        s0 = bw * bh / float(fh * fw)
        t_share = float(scene["box_share_target"])
        z = min(math.sqrt(max(t_share, 1e-9) / s0), zoom_cap((bx, by, bw, bh), (fh, fw), t_share))
        if z > 1.02:
            ww, wh = int(round(fw / z)), int(round(fh / z))
            below, left, right = zoom_room((bx, by, bw, bh), (fh, fw), t_share)
            top = zoom_top((bx, by, bw, bh))
            x_lo, x_hi = max(0, int(math.ceil(bx + bw + right)) - ww), min(int(bx - left), fw - ww)
            y_lo, y_hi = max(0, int(math.ceil(by + bh + below)) - wh), min(int(by - top), fh - wh)
            wx0 = int(rng.integers(x_lo, x_hi + 1)) if x_hi >= x_lo else int(np.clip(bx - left, 0, fw - ww))
            wy0 = int(rng.integers(y_lo, y_hi + 1)) if y_hi >= y_lo else int(np.clip(by - top, 0, fh - wh))
            window = (wx0, wy0, ww, wh)
        else:
            z, window = 1.0, (0, 0, fw, fh)
        frame, sc = self._frame_window(bg, window)
        scene["zoom"], scene["window"] = round(float(z), 4), [int(v) for v in window]
        xf = (float(window[0]), float(window[1]), float(sc))
        return bg, frame, veh, ((bx - xf[0]) * sc, (by - xf[1]) * sc, bw * sc, bh * sc), xf

    # -- public ------------------------------------------------------------ #

    def kind_of(self, index: int, epoch: int = 0) -> str:
        """The *drawn* kind of sample *index*: ``"positive"`` or a negative kind (cheap: the first draws only).

        The emitted kind is always the drawn kind: a drawn positive falls back to a
        positive (rescue, reserve, anchor), a negative's last attempt always returns a tile.
        """
        rng = np.random.default_rng([self.seed, self._split_id, int(epoch), int(index)])
        if rng.random() < self.negative_fraction:
            return str(rng.choice(self._neg_names, p=self._neg_probs))
        return "positive"

    def _head(self, index: int, epoch: int) -> tuple[np.random.Generator, bool, str, dict[str, Any]]:
        """A sample's first draws: its rng, class, kind and scene (shared by :meth:`sample` and the slots)."""
        rng = np.random.default_rng([self.seed, self._split_id, int(epoch), int(index)])
        negative = bool(rng.random() < self.negative_fraction)
        kind = str(rng.choice(self._neg_names, p=self._neg_probs)) if negative else "positive"
        return rng, negative, kind, self._scene(rng)

    def _strict_positive(self, rng: np.random.Generator, debug: bool, keep: Mapping[str, Any] | None = None,
                         tile_z: Sequence[float] | None = None, u_pol: float | None = None,
                         ground_strict: bool | dict[str, int] = False):
        """One positive candidate on a fresh scene (None when it fails).  *keep*: a scene whose tile mode, crop
        upscale and aspect the fresh scene takes (round 4f: the reserve draws keep the drawn crop geometry, so a
        hard zoom is not traded for an easy one -- C2, G1).  *u_pol* (round 4g P3c): the slot's polarity draw (a
        reserve candidate keeps it: the emitted polarity mix is the drawn one); else drawn here."""
        scene = self._scene(rng)
        if keep is not None:
            scene.update({k: keep[k] for k in RESERVE_KEEP_KEYS if k in keep})
        u = float(rng.random())
        return self._positive(rng, scene, u if u_pol is None else float(u_pol), debug, tile_z=tile_z,
                              ground_strict=ground_strict)

    def _reserve_positive(self, index: int, epoch: int, debug: bool, keep: Mapping[str, Any] | None = None,
                          anchor: bool = True, tile_z: Sequence[float] | None = None, u_pol: float | None = None,
                          ground: dict[str, int] | None = None):
        """The same-class fallback of a drawn positive: :data:`RESERVE_DRAWS` single candidates on fresh scenes
        from a reserve stream of this (epoch, index), the first that passes; then (*anchor*) the generator's
        anchor positive, else None.  *u_pol*: the slot's polarity draw, kept (round 4g P3c); *ground*: the slot's
        ground-preference counter, continued (a fresh one when None).  Round 4g P3m (ruling 58): the first
        structural pass, whatever its label."""
        ground = {"misses": 0} if ground is None else ground
        for j in range(RESERVE_DRAWS):
            sub = np.random.default_rng([self.seed, self._split_id, int(epoch), int(index), _RESERVE_STREAM, j])
            free = j >= RESERVE_FREE_DRAWS  # P3h: the last resort keeps the mode only, any ground
            late = RESERVE_LATE_KEEP_KEYS if not free else ("mode",)
            result = self._strict_positive(sub, debug, keep if j < RESERVE_KEEP_DRAWS or keep is None
                                           else {k: keep[k] for k in late if k in keep},
                                           tile_z=tile_z, u_pol=u_pol,
                                           ground_strict=ground if not free else False)
            if result is not None:
                result[2]["reserve_draws"] = j + 1
                result[2]["reserve_tried"] = j + 1
                return result
        if not anchor:
            return None
        self._exclude = frozenset()  # the anchor is the one fixed draw: never capped
        result = self._strict_positive(self._anchor_rng(self._anchor_draw()), debug)
        if result is None:  # the anchor draw is deterministic: it succeeded when it was searched
            raise RuntimeError(f"composite sample {index}: the anchor positive no longer reproduces")
        result[2]["anchor"] = True
        return result

    def _anchor_rng(self, j: int) -> np.random.Generator:
        return np.random.default_rng([self.seed, self._split_id, _ANCHOR_STREAM, int(j)])

    def _anchor_draw(self) -> int:
        """The first strict draw of the anchor stream that yields a visible positive (searched once)."""
        if self._anchor is None:
            for j in range(ANCHOR_SEARCH):
                if self._strict_positive(self._anchor_rng(j), False) is not None:
                    self._anchor = j
                    break
            else:
                raise RuntimeError(f"composite cache {self.cache_dir} ({self.split}) produced no visible positive in "
                                   f"{ANCHOR_SEARCH} strict draws: the cache or its annotations are broken")
        return self._anchor

    def _scene(self, rng: np.random.Generator) -> dict[str, Any]:
        mode = "cver" if rng.random() < self.cver_share else "roi"
        share = draw_box_share(rng)
        edges = np.asarray(BOX_SHARE_BIN_EDGES)
        b = int(np.clip(np.searchsorted(edges, share, side="right") - 1, 0, len(edges) - 2))
        share, b = self._spill_scene(rng, "pos:" + mode, share, b)  # P3g (ruling 17)
        upscale, aspect = draw_cver_geometry(rng, share)
        return {"mode": mode, "box_share_target": round(share, 5), "bin": b, "upscale": upscale, "aspect": aspect,
                "camera": draw_camera(rng, self.enhance_fraction)}

    def sample(self, index: int, epoch: int = 0, debug: bool = False, *, fallback: str = "anchor",
               exclude_frames: "Iterable[str] | None" = None,
               ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
        """``(image_bgr_uint8, mask_uint8, meta)``.

        The mask is ``MASK_SMOKE`` (255) on visible smoke, ``MASK_IGNORE`` on the
        ignore band and 0 elsewhere.  With *debug* ``meta["debug"]`` holds the tile
        before / after the effect and the effect map, and ``meta["debug_frame"]``
        the whole camera-domain frames (never flipped; ``meta["flipped"]`` says
        whether the tile was).

        Round 4g (ruling 2): a drawn positive is the FIRST of up to :data:`POSITIVE_ATTEMPTS` candidates of
        its scene that passes (:meth:`_positive`); ``meta["candidates"]`` counts them and ``meta["rejects"]``
        the reasons of the failed ones (also ``self.last_rejects``).  When none passes, *fallback*:
        ``"anchor"`` (on-the-fly training: never None) -- reserve candidates on fresh scenes, then the anchor;
        ``"reserve"`` -- the reserve candidates, else None; ``"none"`` -- None (the offline renderer skips and
        logs the index).

        Round 4g P3e (ruling 11, :data:`U_IGNORE`): "passes" means a structural pass (the structural rules and the
        loose floor).  Round 4g P3m (ruling 58): there is no acceptance rule -- the first structural pass is the
        positive, labelled by the generator's label variant (:func:`variant_label`; ``meta["label_variant"]``,
        ``meta["label_mode"]``); the reserve is entered only when no candidate of the slot is a structural pass.

        Round 4g P3h (ruling 21): *exclude_frames* -- background keys a render's frame cap has closed
        (:func:`frame_cap_pass`); a positive's every vehicle draw (its slot walk, later tries, the reserve) skips
        them, a cell with no open frame gives its candidate up (``frame_cap``).  Negatives are not capped.
        """
        if fallback not in {"anchor", "reserve", "none"}:
            raise ValueError(f"fallback must be anchor, reserve or none, got {fallback!r}")
        self.last_rejects = Counter()
        rng, negative, kind, scene = self._head(index, epoch)
        keys = frozenset(exclude_frames or ())
        if keys and not negative:
            if getattr(self, "_bg_index", None) is None:
                self._bg_index = {b["key"]: i for i, b in enumerate(self.backgrounds)}
            self._exclude = frozenset(self._bg_index[k] for k in keys if k in self._bg_index)
        else:
            self._exclude = frozenset()
        try:
            return self._sample(index, epoch, debug, fallback, rng, negative, kind, scene)
        finally:
            self._exclude = frozenset()

    def _sample(self, index: int, epoch: int, debug: bool, fallback: str, rng: np.random.Generator, negative: bool,
                kind: str, scene: dict[str, Any]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
        cell, rank = self._rank(index, epoch)
        pool = "pos:" + scene["mode"]
        if cell != (None if negative else (pool, self._pools[pool + ":nearest"][scene["bin"]])):
            raise RuntimeError(f"composite sample {index}: slot replay out of step with the scene draws")
        if not negative:
            scene["slot"] = (int(epoch), rank)
        u_pol = None if negative else float(rng.random())  # the polarity draw (P3c: TILE_LIGHT_SHARE, per slot)
        # Round 4g P3b: the tile target's quantiles, once per slot (draw_tile_target)
        tile_z = None if negative else (float(rng.standard_normal()), float(rng.standard_normal()))
        if scene["mode"] != "cver" or float(scene["upscale"]) < TILE_TARGET_SLOT_MIN_UP:
            tile_z = None
        result = None
        if negative:
            for attempt in range(MAX_ATTEMPTS):
                result = self._negative(rng, kind, scene, debug, attempt == MAX_ATTEMPTS - 1)
                if result is not None:
                    break
        else:
            ground = {"misses": 0}  # P3c: the slot's ground preference (loosens with each miss)
            for attempt in range(POSITIVE_ATTEMPTS):
                result = self._positive(rng, scene, u_pol, debug, tile_z=tile_z, ground_strict=ground)
                if result is not None:
                    break  # P3m (ruling 58): the first structural pass, whatever its label
            if result is None and fallback != "none":
                result = self._reserve_positive(index, epoch, debug, scene, anchor=fallback == "anchor", u_pol=u_pol,
                                                ground=ground)
            if result is None:
                return None
        if result is None:  # unreachable: _negative(last=True) never returns None
            raise RuntimeError(f"composite sample {index} could not be generated")
        image, mask, meta = result
        if not negative:
            meta.update(candidates=attempt + 1 + int(meta.get("reserve_tried", meta.get("reserve_draws", 0))),
                        rejects=dict(sorted(self.last_rejects.items())))
        flipped = bool(rng.random() < 0.5)
        if flipped:
            image, mask = np.ascontiguousarray(image[:, ::-1]), np.ascontiguousarray(mask[:, ::-1])
            if "arm_masks" in meta:
                meta["arm_masks"] = {k: np.ascontiguousarray(v[:, ::-1]) for k, v in meta["arm_masks"].items()}
            if debug:
                meta["debug"] = {k: (np.ascontiguousarray(v[:, ::-1]) if isinstance(v, np.ndarray) else v)
                                 for k, v in meta["debug"].items()}
        meta.update(index=int(index), epoch=int(epoch), split=self.split, attempts=attempt + 1,
                    label_variant=self.label_variant,
                    scene={k: scene[k] for k in ("mode", "box_share_target", "upscale", "aspect")},
                    mask_coverage=round(float((mask == MASK_SMOKE).mean()), 5),
                    ignore_coverage=round(float((mask == MASK_IGNORE).mean()), 5))
        if "arm_masks" in meta:
            meta["arm_coverage"] = {k: [round(float((v == MASK_SMOKE).mean()), 5),
                                        round(float((v == MASK_IGNORE).mean()), 5)]
                                    for k, v in meta["arm_masks"].items()}
        if debug:
            meta["flipped"] = flipped
        return image, mask, meta

    def manifest(self) -> dict[str, Any]:
        cm = self.cache_manifest
        return {
            "name": GENERATOR_NAME, "generator_version": GENERATOR_VERSION, "split": self.split, "seed": self.seed,
            "tile_size": self.size, "negative_fraction_target": self.negative_fraction,
            "negative_kinds_target": dict(NEGATIVE_KINDS),
            "positive_on_shadow_fraction_target": POSITIVE_ON_SHADOW_FRACTION, "cver_share": self.cver_share,
            "enhance_fraction": self.enhance_fraction,
            "backgrounds": len(self.backgrounds), "background_groups": len({b["group"] for b in self.backgrounds}),
            "elements": len(self.elements), "element_groups": len({e["group"] for e in self.elements}),
            "background_vehicles_by_dataset": self.background_shares, "element_shares": self.element_shares,
            "vehicles": self.vehicle_counts, "darker_share": DARKER_SHARE,
            "acceptance": {"rule": None, "retired": "ruling 58 (round 4g P3m)", "loose": LOOSE_RULE,
                           "positive_attempts": POSITIVE_ATTEMPTS, "struct_ctx_min": STRUCT_CTX_MIN,
                           "features": "smoke_features (ruling 3: masked difference image)"},
            "hood_review": dict(self.hood_counts), "background_exclusion": dict(self.background_exclusion),
            "bgx_rows": dict(sorted(self.bgx_counts.items())),
            "feasibility": self.feasibility_status, "frame_cap": self.frame_cap,
            "scene": {"cver_upscale_quantiles": [list(q) for q in CVER_UPSCALE_QUANTILES],
                      "box_share_quantiles": [list(q) for q in BOX_SHARE_QUANTILES],
                      "close_range_box_share": list(CLOSE_RANGE_BOX_SHARE),
                      "camera": {"defocus": list(DEFOCUS), "motion": list(MOTION), "noise": list(SENSOR_NOISE),
                                 "jpeg": list(JPEG)}},
            "label": {"rule": "masked-core+ignore", "variant": self.label_variant, "u_ignore": U_IGNORE,
                      "u_ignore_arms": ["S"], "dual_labels": self.dual_labels,
                      "s_core": {"metric": "CIEDE2000", "smooth_px": S_SMOOTH_PX, "de00_min": S_DE00_MIN,
                                 "recognition_px": S_RECOGNITION_PX},
                      "core_n_abs": CORE_N_ABS, "core_n_rel": CORE_N_REL,
                      "mask_floor": MASK_FLOOR, "mask_gain": MASK_GAIN, "delta_e": LABEL_DELTA_E,
                      "min_alpha": LABEL_MIN_ALPHA,
                      "ignore_min_alpha": IGNORE_MIN_ALPHA, "mask_smoke": MASK_SMOKE, "mask_ignore": MASK_IGNORE,
                      "min_area": VISIBLE_MIN_AREA, "mean_delta_e": VISIBLE_MEAN_DELTA_E, "speck": VISIBLE_SPECK},
            "cache": {"created_at": cm.get("created_at"), "schema": cm.get("schema"),
                      "generator_version": cm.get("generator_version"), "derived_from": cm.get("derived_from"),
                      "exclusion": cm.get("exclusion", {}).get("provenance"), "counts": cm.get("counts")},
            "plume_density": self._density_manifest(),
        }

    def _density_manifest(self) -> dict[str, Any]:
        """Round 4g P3i: the plume density source (PLUME_DENSITY) and, for a sim, its library's provenance.  Round 4g
        P3k: the plume geometry (PLUME_GEOMETRY)."""
        out: dict[str, Any] = {"kind": PLUME_DENSITY, "geometry": plume_geometry()}
        if PLUME_DENSITY in ("sim", "hybrid"):
            m = self._sim_library().manifest
            out["library"] = {k: m.get(k) for k in ("schema", "library", "seed", "sims", "snapshots", "grid",
                                                     "code_sha256", "bytes")}
        if PLUME_DENSITY == "hybrid":
            out["texture"] = {"blur_px": list(HYBRID_TEXTURE_BLUR), "amp": list(HYBRID_TEXTURE_AMP),
                              "clip": list(HYBRID_TEXTURE_CLIP), "element_min_px": HYBRID_ELEMENT_MIN_PX}
        if self._plumes is not None:  # round 5: the real-plume library and how its elements are placed
            out["library"] = self._plumes.describe()
            out["placement"] = {"rotation_deg": PL.ROTATION_DEG, "tailpipe_x": list(PL.TAILPIPE_X),
                                "tailpipe_x_motorcycle": list(PL.TAILPIPE_X_MOTORCYCLE),
                                "tailpipe_band": PL.TAILPIPE_BAND, "rear_end_x": list(PL.REAR_END_X),
                                "bumper_line": dict(PL.BUMPER_LINE), "bumper_ramp": PL.BUMPER_RAMP,
                                "bumper_side_ramp": PL.BUMPER_SIDE_RAMP, "soot_albedo_max": PL.SOOT_ALBEDO_MAX,
                                "fit_scales": list(PL.FIT_SCALES),
                                "light_tint": PL.LIGHT_TINT, "sampling": "source first, then element; tailpipe; "
                                                                        "the tile's polarity when the split has it"}
        return out

    # -- effects ----------------------------------------------------------- #

    def _cast_shadow(self, rng: np.random.Generator, frame: np.ndarray, box: tuple, *, positive: bool,
                     suppress: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        """The vehicle's cast shadow (:func:`vehicle_shadow_field`, round 4g P3) darkened into *frame* with
        v2's ``apply_cast_shadow``; returns the full-frame occlusion field and its parameters.  *positive* is
        kept for the call sites (positives, distractors and negatives draw the same shadow: C6)."""
        full = np.zeros(frame.shape[:2], np.float32)
        placed = vehicle_shadow_field(rng, box, frame.shape)
        if placed is None:
            return full, {"placed": 0.0}
        f, (x0, y0), params = placed
        hh, ww = f.shape
        if suppress is not None:
            f = f * (1.0 - suppress[y0:y0 + hh, x0:x0 + ww])
        frame[y0:y0 + hh, x0:x0 + ww], _ = S.apply_cast_shadow(frame[y0:y0 + hh, x0:x0 + ww], rng, field=f)
        full[y0:y0 + hh, x0:x0 + ww] = f
        return full, params

    def _ellipse_shadow(self, rng: np.random.Generator, frame: np.ndarray, box: tuple,
                        suppress: np.ndarray | None = None) -> np.ndarray:
        """The soft under-vehicle ellipse (:func:`vehicle_ellipse_field`, round 4g P3), multiplicative."""
        full = np.zeros(frame.shape[:2], np.float32)
        placed = vehicle_ellipse_field(rng, box, frame.shape)
        if placed is None:
            return full
        dark, (x0, y0) = placed
        hh, ww = dark.shape
        if suppress is not None:
            dark = dark * (1.0 - suppress[y0:y0 + hh, x0:x0 + ww])
        win = frame[y0:y0 + hh, x0:x0 + ww].astype(np.float32) * (1.0 - dark[..., None])
        frame[y0:y0 + hh, x0:x0 + ww] = np.clip(win, 0, 255).astype(np.uint8)
        full[y0:y0 + hh, x0:x0 + ww] = dark
        return full

    def _dust(self, rng: np.random.Generator, frame: np.ndarray, box: tuple,
              suppress: np.ndarray | None = None) -> np.ndarray:
        """Road dust (F5): a low, wide, patchy cloud at wheel / road level under the vehicle -- never a
        plume from the exhaust -- with v2's opacity (0.16-0.34) and ``apply_dust``'s colour, linear blend."""
        h, w = frame.shape[:2]
        bx, by, bw, bh = box
        cw, ch = bw * float(rng.uniform(*DUST_WIDTH)), bh * float(rng.uniform(*DUST_HEIGHT))
        cx, cy = bx + bw * float(rng.uniform(0.25, 0.75)), by + bh * float(rng.uniform(*DUST_LEVEL))
        x0, x1 = int(max(0, math.floor(cx - 0.8 * cw))), int(min(w, math.ceil(cx + 0.8 * cw)))
        y0, y1 = int(max(0, math.floor(cy - 1.1 * ch))), int(min(h, math.ceil(cy + 1.1 * ch)))
        full = np.zeros(frame.shape[:2], np.float32)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return full
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        d = ((xx - cx) / (0.5 * cw)) ** 2 + ((yy - cy) / (0.5 * ch)) ** 2
        field = turbulence_field((y1 - y0, x1 - x0), [max(1.2, f * cw) for f in (0.03, 0.08, 0.2)], rng)
        a = np.exp(-1.2 * d) * np.exp(0.7 * field)
        a = cv2.GaussianBlur(a.astype(np.float32), (0, 0), max(1.0, 0.08 * ch))
        a = a / max(float(a.max()), 1e-6) * float(rng.uniform(0.16, 0.34))
        if suppress is not None:
            a = a * (1.0 - suppress[y0:y1, x0:x1])
        value = float(rng.uniform(120.0, 185.0))
        colour = np.clip(np.array([value * 0.62, value * 0.80, value], np.float32)
                         + rng.uniform(-10, 10, 3).astype(np.float32), 0, 255)
        frame[y0:y1, x0:x1] = composite_linear(frame[y0:y1, x0:x1], a, colour)
        full[y0:y1, x0:x1] = a
        return full

    def _element_level(self, el: Mapping[str, Any], alpha: np.ndarray, colour: np.ndarray, size_px: float,
                       ) -> tuple[np.ndarray, np.ndarray]:
        """R2 (round 4f): the element's matte and colour from the smallest of its halvings (cached) still at
        least *size_px* a side -- a plume is never drawn from a copy smaller than itself, and the shrink
        (INTER_AREA from the stored element) no longer dominates a placement's cost."""
        lv = 0
        while max(alpha.shape) / float(2 ** (lv + 1)) >= max(float(size_px), 2.0) and lv < 6:
            lv += 1
        if lv == 0:
            return alpha, colour

        def make() -> tuple[np.ndarray, np.ndarray]:
            prev_a, prev_c = self._element_level(el, alpha, colour, max(alpha.shape) / float(2 ** (lv - 1)))
            size = (max(2, (prev_a.shape[1] + 1) // 2), max(2, (prev_a.shape[0] + 1) // 2))
            return (cv2.resize(prev_a, size, interpolation=cv2.INTER_AREA),
                    cv2.resize(prev_c, size, interpolation=cv2.INTER_AREA))
        return self._level_cache.get((el["key"], lv), make)

    def _low_element(self, el: Mapping[str, Any], alpha: np.ndarray) -> np.ndarray:
        """An element's matte at most :data:`LOWRES_ELEMENT_PX` px a side (cached; R2, round 4f)."""
        def make() -> np.ndarray:
            f = LOWRES_ELEMENT_PX / float(max(alpha.shape))
            if f >= 1.0:
                return alpha
            size = (max(2, int(round(alpha.shape[1] * f))), max(2, int(round(alpha.shape[0] * f))))
            return cv2.resize(alpha, size, interpolation=cv2.INTER_AREA)
        return self._low_cache.get(el["key"], make)

    def _sorted_density(self, key: str, alpha: np.ndarray) -> np.ndarray:
        """An element's positive matte values, sorted (a fixed subsample of at most 20000)."""
        def make() -> np.ndarray:
            v = alpha[alpha > 1e-3].astype(np.float32)
            if len(v) > 20000:
                v = v[np.linspace(0, len(v) - 1, 20000).astype(np.int64)]
            return np.sort(v)
        return self._sorted_cache.get(key, make)

    def _dense_count(self, key: str, alpha: np.ndarray, threshold: float) -> int:
        """Pixels of an element with alpha >= *threshold* (from a cached 1024-bin tail count)."""
        def make() -> np.ndarray:
            hist = np.histogram(alpha, bins=1024, range=(0.0, 1.0 + 1e-6))[0]
            return np.cumsum(hist[::-1])[::-1]
        tail = self._dense_cache.get(key, make)
        b = int(math.ceil(float(threshold) * 1024))
        return int(tail[b]) if b < len(tail) else 0

    def _place(self, rng: np.random.Generator, frame: np.ndarray, box: tuple, origin: tuple[float, float],
               stack: bool, alpha_p95: float = 0.64, soften: bool = True, behind: float | None = None,
               area_max: float | None = None, inside_max: float | None = None,
               precheck: Callable[[np.ndarray, tuple[int, int]], str | None] | None = None,
               lowres: tuple[float, Callable[[np.ndarray, tuple[int, int]], str | None]] | None = None,
               bottom: float | None = None, light: bool = False, hood: float | None = None,
               vehicle_type: str | None = None,
               ) -> tuple[np.ndarray, np.ndarray, tuple[int, int], dict[str, Any], dict[str, Any]] | str | None:
        """Pick an element and render it at *origin*, sized and aimed as real exhaust plumes are (C2).

        The plume streams away from the box (:data:`DRIFT_MIX`), towards the side
        with room for it, and not downwards when the box sits on the frame's
        bottom edge.  With *behind* (-1 left, +1 right: the rear end of an ``"L"`` / ``"R"`` source,
        :func:`view_origin`) it always trails that way, away from the vehicle, never back across it.
        Its density is modulated by :func:`apply_turbulence`.  Its area is re-drawn above *area_max*
        (:func:`plume_room`: a plume that cannot fit is not rendered).  With *inside_max*, a plume whose
        dense matte before its turbulence (alpha >= 0.1 x peak: it tracks the final dense matte's inside
        share to within a few points) lies more than that share inside the box is given up before the
        turbulence is drawn, returning ``"inside_box"`` (W9: most of the cost of a rejected plume).
        With *soften* it is also blurred to the scene
        (:meth:`_soften`); without, the colour window is ``None`` and
        ``info["warp"]`` makes it later (:func:`render_colour`; callers that may
        still reject the geometry do both later).  With *lowres* ``(scale, check)`` (R2, round 4f) the
        placement is first rendered at that scale from a small copy of the element (the same random
        draws: the generator's state is restored) and given up with *check*'s reason, if any.

        Round 4g P3i (ruling 27, generator 4.4.0): a non-stack plume's density is :data:`PLUME_DENSITY`'s -- a
        smoke-simulation snapshot (:meth:`_place_sim`; ``"hybrid"``: with the element's fine texture at its native
        resolution), the element itself at its native resolution (:meth:`_place_element_native`) or 4.3.3's
        envelope (:meth:`_place_envelope`).  No structure depends on the tile's crop or zoom.  The stack path
        (off: :data:`STACK_PLUMES`) is 4.3.1's.  Round 4g P3k (ruling 38): *hood* -- the camera's own hood line (frame
        row) that hides a sim plume below it in the ``"occluded"`` geometry (:data:`PLUME_GEOMETRY`).

        Round 5 (generator 5.0.0): with the ``"library"`` density a non-stack plume is a real element
        (:meth:`_place_library`; *vehicle_type* sets its bumper line), and its exhaust anchor -- the tailpipe point,
        ``info["origin"]`` -- replaces *origin*.
        """
        if not stack and PLUME_DENSITY == "library":
            return self._place_library(rng, frame, box, behind, vehicle_type, soften=soften, area_max=area_max,
                                       inside_max=inside_max, precheck=precheck, light=light, hood=hood)
        el = self._pick(rng, self._el_index, self._el_p, self.elements)
        alpha, colour = self._load_element(el)
        if not stack:
            kw = dict(soften=soften, behind=behind, area_max=area_max, inside_max=inside_max, precheck=precheck,
                      lowres=lowres, alpha_p95=alpha_p95, bottom=bottom, light=light)
            density = PLUME_DENSITY
            if density in ("sim", "hybrid"):
                return self._place_sim(rng, frame, box, origin, el, alpha, colour, hybrid=density == "hybrid",
                                       hood=hood, **kw)
            if density == "element":
                return self._place_element_native(rng, frame, box, origin, el, alpha, colour, **kw)
            if density != "envelope":
                raise ValueError(f"unknown PLUME_DENSITY {density!r}")
            return self._place_envelope(rng, frame, box, origin, el, alpha, colour, **kw)
        bx, by, bw, bh = box
        hi = PLUME_AREA_RANGE[1] if area_max is None else float(np.clip(area_max, *PLUME_AREA_RANGE))
        area_med, stretch_max = plume_size_knots(bw * bh / float(frame.shape[0] * frame.shape[1]))
        spread = plume_spread_knots(bw * bh / float(frame.shape[0] * frame.shape[1]))
        for _ in range(16):
            area = 10.0 ** rng.normal(math.log10(area_med), PLUME_AREA_LOG10[1])
            if area <= hi:
                break
        area = float(np.clip(area, PLUME_AREA_RANGE[0], hi))
        # the element's own depth scale at this density target sizes the plume (its dense area)
        k_el = depth_scale(self._sorted_density(el["key"], alpha), alpha_p95, presorted=True)
        n_dense = self._dense_count(el["key"], alpha, _DENSE_DEPTH / k_el)
        if n_dense < 20:
            return None
        f = math.sqrt(area * bw * bh / float(n_dense))
        size_px = min(f * max(alpha.shape), 2.5 * max(frame.shape[:2]))
        stretch = float(math.exp(rng.uniform(math.log(PLUME_STRETCH[0]), math.log(stretch_max))))
        length = 0.0
        if not stack:
            # W9 (round 4c): drawn to fit the extent rule -- the dense matte taken as an ellipse of the
            # element's typical elongation (PLUME_FIT[1]) times the stretch: its length at most PLUME_FIT[0]
            # of PLUME_MAX_EXTENT x the box width
            dense_px = area * bw * bh
            extent_w = spread[1]
            s_fit = (PLUME_FIT[0] * extent_w * bw) ** 2 / (4.0 / math.pi * PLUME_FIT[1] * dense_px)
            stretch = min(stretch, max(PLUME_STRETCH[0], s_fit))
            length = math.sqrt(4.0 / math.pi * PLUME_FIT[1] * stretch * dense_px)
        if stack:
            elev = math.radians(rng.uniform(*STACK_ELEVATION))
            side = 1.0 if rng.random() < 0.5 else -1.0
            drift = (side * math.cos(elev), -math.sin(elev))
        else:
            roll, acc, below = rng.random(), 0.0, DRIFT_MIX[-1][2]
            for p_, lo, hi in DRIFT_MIX:
                acc += p_
                if roll < acc:
                    below = float(rng.uniform(lo, hi))
                    break
            fh, fw = frame.shape[:2]
            reach = 0.3 * size_px
            if behind is not None:
                side = 1.0 if behind > 0 else -1.0  # the rear end's side: trailing behind the vehicle
                below = min(below, 85.0)  # ... never back under it
            else:
                side = 1.0 if origin[0] >= bx + 0.5 * bw else -1.0
                room = {1.0: fw - (bx + bw), -1.0: bx}
                if room[side] < reach and room[-side] > room[side]:
                    side = -side  # no room beside the box on this side
                if rng.random() < DRIFT_INWARD_SHARE:
                    side = -side
            if fh - (by + bh) < reach:
                below = min(below, float(rng.uniform(-20.0, 10.0)))  # box on the frame's bottom edge
            # ... and the reach rule: a long plume drops at most to PLUME_BELOW_MAX below the box (real long
            # trails run along the road, not towards the camera)
            drop = by + (1.0 + spread[4]) * bh - origin[1]
            if length > 0.0 and drop < length:
                below = min(below, math.degrees(math.asin(float(np.clip(drop / length, 0.0, 1.0)))))
            th = math.radians(below)
            drift = (side * math.cos(th), math.sin(th))
        if lowres is not None:
            s_low, check = lowres
            a_low = self._low_element(el, alpha)
            state = rng.bit_generator.state
            out_l = render_element(a_low, a_low, (max(2, int(round(frame.shape[0] * s_low))),
                                                  max(2, int(round(frame.shape[1] * s_low)))),
                                   (origin[0] * s_low, origin[1] * s_low), size_px * s_low, drift, rng,
                                   anchor="upstream", stretch=stretch, colour_now=False)
            rng.bit_generator.state = state
            if out_l is None:
                return None
            why = check(out_l[0], out_l[2])
            if why is not None:
                return why
        src_a, src_c = self._element_level(el, alpha, colour, size_px)
        out = render_element(src_a, src_c, frame.shape, origin, size_px, drift, rng, anchor="upstream", stretch=stretch,
                             colour_now=soften)
        if out is None:
            return None
        a, c, (x0, y0), info = out
        if inside_max is not None and mask_share_in_box(a >= 0.1 * max(float(a.max()), 1e-6), (x0, y0), box) > inside_max:
            return "inside_box"
        if precheck is not None:  # D7 (round 4d): the placement rules on the matte before its turbulence
            why = precheck(a, (x0, y0))
            if why is not None:
                return why
        a = keep_source_body(apply_turbulence(a, rng), (origin[0] - x0, origin[1] - y0))
        info.update(plume_area_target=round(area, 4), drift_deg=round(math.degrees(math.atan2(-drift[1], drift[0])), 1),
                    stretch=round(stretch, 3))
        if soften:
            a, c = self._soften(rng, frame, a, c, (x0, y0), info)
        else:
            info["warp"]["colour"] = src_c
        return a, c, (x0, y0), el, info

    def _sim_prefiltered(self) -> bool:
        """Round 4g P3j (ruling 35): whether the sim library was filtered at build time by this generator's
        snapshot verdict (its manifest's ``filter`` is :func:`sim_filter_spec`): its picks never re-pick."""
        if self._sim_filtered is None:
            self._sim_filtered = self._sim_library().manifest.get("filter") == sim_filter_spec()
        return bool(self._sim_filtered)

    def _sim_library(self) -> PS.SimLibrary:
        """Round 4g P3i: the cache's smoke-simulation library (:mod:`.plume_sim`; loaded once) -- in the cache, or
        for a derived index (:func:`derive_cache`) in the cache it was derived from (its ``elements_dir``)."""
        if self._sims is None:
            where = [d for d in dict.fromkeys((self.cache_dir, self.elements_dir))
                     if (d / PS.SIM_LIBRARY_DIR / "index.jsonl").is_file()]
            if not where:
                raise FileNotFoundError(f"no plume simulation library in {self.cache_dir} (build it: python -m "
                                        f"mlcore.training.plume_sim build --cache <cache> --sims 2400 --seed "
                                        f"{PS.SIM_LIBRARY_SEED} --filtered --usable-sims {PS.SIM_USABLE_SIMS})")
            self._sims = PS.SimLibrary(where[0])
        return self._sims

    def _sim_density(self, row: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, str | None, tuple[float, float]]:
        """A sim snapshot's column density (:func:`sim_column_density`; over its peak) at :data:`SIM_RES` of its
        grid, faded out towards the sim's sponge band (:func:`sim_sponge_fade`) and padded for the column's blurs
        (never cut at the stored crop), its sorted positive values, why it is not used (``"boxed"`` / ``"chain"``,
        :data:`SIM_SPONGE_MAX`, :data:`SIM_THICK_MIN`) or None, and the exhaust's pixel-centre position in it
        (cached by snapshot)."""
        def make() -> tuple[np.ndarray, np.ndarray, str | None, tuple[float, float]]:
            lib = self._sim_library()
            return sim_snapshot_density(lib.load(row), row, lib.manifest.get("grid", PS.SIM_GRID),
                                        int(lib.manifest.get("sponge", PS.SIM_SPONGE)))
        return self._sim_cache.get(row["id"], make)

    def _sim_usable(self, row: Mapping[str, Any]) -> bool:
        """Whether a snapshot is used at all (:meth:`_sim_density`'s verdict; remembered by snapshot).  Round 4g
        P3j (ruling 35): a library filtered at build time with this generator's filter (:func:`sim_filter_spec` in
        its manifest) holds usable snapshots only."""
        if self._sim_prefiltered():
            return True
        why = self._sim_unfit.get(row["id"], ())
        if why == ():
            why = self._sim_density(row)[2]
            self._sim_unfit[row["id"]] = why
        return why is None

    def _hybrid_texture(self, el: Mapping[str, Any], alpha: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        """:func:`hybrid_texture` of an element at its native resolution (cached by element)."""
        return self._texture_cache.get(("hybrid", el["key"]), lambda: hybrid_texture(alpha))

    @staticmethod
    def _sim_pick(lib: PS.SimLibrary, rng: np.random.Generator, aspect: float, down_max: float,
                  along_max: tuple[float, float] = (math.inf, math.inf),
                  usable: Callable[[Mapping[str, Any]], bool] | None = None) -> Mapping[str, Any]:
        """Round 4g P3i: a snapshot among the :data:`SIM_ASPECT_K` (*usable*: of those it accepts) whose aspect is
        nearest *aspect*, preferring those whose smoke below the exhaust is at most *down_max* of their height and
        whose smoke down / up the wind from it is at most *along_max* of their length (the room to the frame's
        sides) -- else the :data:`SIM_PICK_MIN` nearest to that.  *usable* is a property of the snapshot alone: the
        pick depends on the draws and the library only."""
        k = SIM_ASPECT_K
        la = math.log(max(float(aspect), 1e-3))
        i = int(np.searchsorted(lib.log_aspect, la))
        span = k
        while True:
            cand = np.arange(max(0, i - span), min(len(lib.rows), i + span))
            cand = cand[np.argsort(np.abs(lib.log_aspect[cand] - la), kind="stable")]
            if usable is not None:
                good = []
                for j in cand:
                    if usable(lib.rows[int(j)]):
                        good.append(int(j))
                        if len(good) >= k:
                            break
                cand = np.array(good, np.int64)
            else:
                cand = cand[:k]
            if len(cand) >= k or span >= len(lib.rows):
                break
            span *= 4
        if len(cand) == 0:
            return lib.rows[min(i, len(lib.rows) - 1)]
        ext = [lib.rows[j]["extent"] for j in cand]
        down = np.array([e["down"] / max(e["up"] + e["down"], 1.0) for e in ext])
        right = np.array([e["right"] / max(e["left"] + e["right"], 1.0) for e in ext])
        over = (np.maximum(down - float(down_max), 0.0) + np.maximum(right - float(along_max[0]), 0.0)
                + np.maximum(1.0 - right - float(along_max[1]), 0.0))
        ok = cand[over <= 0.0]
        if len(ok) < SIM_PICK_MIN:
            ok = cand[np.argsort(over, kind="stable")[:SIM_PICK_MIN]]
        return lib.rows[int(ok[int(rng.integers(len(ok)))])]

    def _sim_fit(self, row: Mapping[str, Any], alpha_p95: float, length: float, height: float, below: float,
                 side: float, origin: Sequence[float], box: Sequence[float], hw: Sequence[int],
                 spread: Sequence[float], room: Mapping[str, float], occluded: bool = False,
                 aniso: float = SIM_FIT_ANISO, open_side: float | None = None) -> dict[str, Any] | str:
        """Round 4g P3i: a sim snapshot scaled to the drawn dense *length* / *height* (:data:`SIM_ANISO`), its
        wind axis sheared down by *below* degrees and mirrored to *side*, fitted on its dense matte at depth scale
        *alpha_p95* (and its faint matte, for the ego line): a scale across (the extent line, the frame's sides)
        and one down the frame (the rise / reach / ego lines, the frame's bottom band, the extent line; *room*:
        frame px from the exhaust), at most *aniso* (:data:`SIM_FIT_ANISO`) apart -- never grown.  ``"pre_fit"``
        when it cannot fit, else the fit with its dense share inside the box (``"inside"``).  Round 4g P3k (ruling
        38): *occluded* -- the hood line and the frame's sides and bottom band are occluders that hide part of the
        plume (:meth:`_place_sim`), never limits it is shrunk to; the extent, rise and reach lines still are.  Round 4g
        P3m (ruling 60): *open_side* (-1 left, +1 right) -- that side of the frame hides the plume and is no limit
        (:data:`SIDE_FRAME_OCCLUDES`)."""
        bx, by, bw, bh = (float(v) for v in box)
        fh, fw = (float(v) for v in hw[:2])
        ox, oy = float(origin[0]), float(origin[1])
        dens, sorted_v, unfit, (su, sv) = self._sim_density(row)  # the exhaust: pixel-centre, in the density's grid
        if unfit is not None:
            return unfit
        k_s = depth_scale(sorted_v, alpha_p95, presorted=True)
        dense_m = dens >= _DENSE_DEPTH / k_s
        ys, xs = np.nonzero(dense_m)
        if len(xs) < 12:
            return "pre_fit"
        # the extremes of a linear map lie on the hull, and the hull's vertices are each row's outermost cells: those
        # give the dense / faint mattes' extents exactly (P3j: in place of the hull itself -- the same extremes, a
        # fifth of the fit's cost); a strided sample (SIM_FIT_POINTS) the edge-band quantiles and the share inside
        hull = _row_extremes(dense_m)
        step = max(1, len(xs) // SIM_FIT_POINTS)
        pts = np.column_stack([xs[::step], ys[::step]]).astype(np.float64)
        fhull = _row_extremes(dens >= -math.log(1.0 - IGNORE_MIN_ALPHA) / k_s)
        du, dv = hull[:, 0] - su, hull[:, 1] - sv
        span_u, span_v = float(du.max() - du.min()) + 1.0, float(dv.max() - dv.min()) + 1.0
        s_l, s_h = length / span_u, height / span_v
        sc = math.sqrt(s_l * s_h)
        an = float(np.clip(s_h / s_l, *SIM_ANISO))
        sx, sy = sc / math.sqrt(an), sc * math.sqrt(an)
        t = math.tan(math.radians(below))
        # frame offsets from the exhaust at fit scales (mx, my): x = mx xr, y = my ya + mx yb (the drift's shear);
        # the hull's (exact extremes) and the sample's (quantiles)
        xr, ya, yb = side * sx * du, sy * dv, t * sx * du
        xs_, ya_s, yb_s = side * sx * (pts[:, 0] - su), sy * (pts[:, 1] - sv), t * sx * (pts[:, 0] - su)
        ya_f, yb_f = sy * (fhull[:, 1] - sv), t * sx * (fhull[:, 0] - su)
        q = 1.0 - 0.75 * FRAME_EDGE_MAX_SHARE  # most of the edge-band allowance (the rule checks the final matte)
        fit: list[str] = []
        mx = 1.0
        xq_hi, xq_lo = (float(v) for v in np.quantile(xs_, (q, 1.0 - q)))
        for room_x, ext, why, toward in ((PLUME_FIT[0] * spread[1] * bw, float(xr.max() - xr.min()), "extent", 0.0),
                                         (fw * (1.0 - FRAME_EDGE_BAND) - ox, xq_hi, "frame", 1.0),
                                         (ox - fw * FRAME_EDGE_BAND, -xq_lo, "frame", -1.0)):
            if why == "frame" and (occluded or (open_side is not None and toward * open_side > 0)):
                continue  # P3k (ruling 38) / P3m (ruling 60): the frame's side hides the plume, it never shrinks it
            if ext > 1e-6 and mx * ext > room_x:
                mx = max(0.0, room_x / ext)
                if why not in fit:
                    fit.append(why)
        ext_h = PLUME_FIT[0] * spread[2] * bh

        k_q = min(len(ya_s) - 1, int(q * (len(ya_s) - 1) + 0.5))

        def v_problem(my_: float, mx_: float) -> str | None:
            y = my_ * ya + mx_ * yb
            if -float(y.min()) > room["up"]:
                return "rise"
            if float(y.max()) > room["down"]:
                return "reach"
            if not occluded and float(np.partition(my_ * ya_s + mx_ * yb_s, k_q)[k_q]) > room["frame"]:
                return "frame"
            if float(y.max() - y.min()) > ext_h:
                return "extent"
            if not occluded and float((my_ * ya_f + mx_ * yb_f).max()) > room["ego"]:
                return "ego"
            return None
        # down the frame: the largest my (at most *aniso* x mx) whose plume, across at most *aniso* x my, keeps to the
        # rise / reach / ego lines and the frame's bottom band (bisected: one scale squeezes, never smears)
        mx_h = mx

        def across(my_: float) -> float:
            return min(mx_h, float(aniso) * my_)
        my = min(1.0, float(aniso) * mx_h)
        why_v = v_problem(my, across(my))
        if why_v is not None:
            fit.append(why_v)
            lo, hi = 0.0, my
            for _ in range(14):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if v_problem(mid, across(mid)) is None else (lo, mid)
            my = lo
        mx = across(my)
        if mx < mx_h:
            fit.append("aniso")
        if my <= 0.0 or v_problem(my, mx) is not None:
            return "pre_fit"
        y = my * ya + mx * yb
        h_fit, w_fit = float(y.max() - y.min()), mx * float(xr.max() - xr.min())
        if h_fit < PLUME_CONE_MIN_HEIGHT * bh or w_fit < 3.0:
            return "pre_fit"  # squeezed flat under the source: never a worm along the hood line
        X, Y = ox + mx * xs_, oy + my * ya_s + mx * yb_s
        inside = float(np.mean((X >= bx) & (X < bx + bw) & (Y >= by) & (Y < by + bh)))
        # P3j (ruling 34): the room left to the frame's side the plume drifts to (its edge-band quantile, as fitted)
        slack = ((fw * (1.0 - FRAME_EDGE_BAND) - (ox + mx * xq_hi)) if side > 0
                 else ((ox + mx * xq_lo) - fw * FRAME_EDGE_BAND))
        return {"dens": dens, "su": su, "sv": sv, "sx": sx, "sy": sy, "t": t, "mx": mx, "my": my, "h_fit": h_fit,
                "w_fit": w_fit, "span_v": span_v, "fit": fit, "inside": inside, "cx": float(X.mean()),
                "slack": float(slack)}

    def _plume_draw(self, rng: np.random.Generator, frame: np.ndarray, box: Sequence[float], origin: Sequence[float],
                    behind: float | None, area_max: float | None) -> dict[str, Any]:
        """Round 4g P3i: a non-stack plume's dense length / height (:data:`SIM_PLUME_BY_BOX_SHARE`, shrunk to the
        room the source has: *area_max*) and its drift (:data:`SIM_DRIFT_MIX`; *behind*, the room beside the box
        and the frame's bottom edge as 4.3.x).  Round 4g P3k (ruling 38): a close source's size from the real close
        plumes (:func:`close_size_draw`, ``"occluded"`` geometry); no close-range drift (nor its draw) in the
        ``"fitted"`` geometry (:data:`PLUME_GEOMETRY`)."""
        bx, by, bw, bh = (float(v) for v in box)
        fh, fw = frame.shape[:2]
        ox = float(origin[0])
        share = bw * bh / float(fh * fw)
        z1, z2_ = float(rng.standard_normal()), float(rng.standard_normal())
        close_size = close_size_source(share)
        if close_size:
            length, height = (v * s for v, s in zip(close_size_draw(z1, z2_), (bw, bh)))
        else:
            len_med, h_med = sim_plume_knots(share)
            z2 = SIM_RHO * z1 + math.sqrt(1.0 - SIM_RHO ** 2) * z2_
            length = len_med * math.exp(SIM_LOG_SIGMA[0] * z1) * bw
            height = h_med * math.exp(SIM_LOG_SIGMA[1] * z2) * bh
        out: dict[str, Any] = {"drawn": (length / bw, height / bh), "fit": [], "close_size": close_size}
        if area_max is not None:  # W9: the visible area at most the room the source has (box areas)
            room = max(float(area_max), PLUME_AREA_RANGE[0]) * bw * bh
            a_vis = SIM_FILL * length * height
            if a_vis > room:
                f = math.sqrt(room / a_vis)
                length, height = length * f, height * f
                out["fit"].append("room")
        # P3j (ruling 34): a close source's plume drifts out level and rises beside the box (CLOSE_LATERAL_SHARE);
        # P3k (ruling 38): not in the "fitted" geometry (variant A: 4.4.0's, no draw taken)
        close = plume_geometry() == "occluded" and bool(rng.random() < close_lateral_weight(share))
        mix = CLOSE_DRIFT_MIX if close else SIM_DRIFT_MIX
        roll, acc, below = rng.random(), 0.0, mix[-1][2]
        for p_, lo, hi in mix:
            acc += p_
            if roll < acc:
                below = float(rng.uniform(lo, hi))
                break
        reach = SIM_SIDE_REACH * length
        if behind is not None:
            side = 1.0 if behind > 0 else -1.0  # the rear end's side: trailing behind the vehicle
        else:
            side = 1.0 if ox >= bx + 0.5 * bw else -1.0
            room_x = {1.0: fw - ox, -1.0: ox}  # from the exhaust to the frame's side
            if (plume_geometry() == "fitted" and room_x[side] < reach and room_x[-side] > room_x[side]):
                # no room on this side: across the bumper (a rear source's plume may veil it).  P3k (ruling 38): not
                # in the "occluded" geometry -- the frame's side hides a plume, it never turns it (back across the
                # box: 614 of 705 inside-cap rejects of close plumes over 1.5 box widths on seed 4250)
                side = -side
            if not close and rng.random() < DRIFT_INWARD_SHARE:
                side = -side
        if fh - (by + bh) < 0.3 * length:
            below = min(below, float(rng.uniform(-20.0, 10.0)))  # box on the frame's bottom edge
        lateral = _quantile_at(float(rng.random()), CLOSE_LATERAL) if close else None
        out.update(length=length, height=height, below=below, side=side, lateral=lateral)
        return out

    def _place_sim(self, rng: np.random.Generator, frame: np.ndarray, box: tuple, origin: tuple[float, float],
                   el: Mapping[str, Any], alpha: np.ndarray, colour: np.ndarray, *, soften: bool,
                   behind: float | None, area_max: float | None, inside_max: float | None,
                   precheck: Callable[[np.ndarray, tuple[int, int]], str | None] | None,
                   lowres: tuple[float, Callable[[np.ndarray, tuple[int, int]], str | None]] | None,
                   alpha_p95: float = 0.64, bottom: float | None = None, light: bool = False, hybrid: bool = False,
                   hood: float | None = None,
                   ) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int], Mapping[str, Any], dict[str, Any]] | str | None:
        """Round 4g P3i (ruling 27): a non-stack plume whose density is a smoke-simulation snapshot
        (:mod:`.plume_sim`: buoyant rise, a pulsed jet, crosswind shear, vortices, dissipation).  Its dense
        length and height are drawn (:meth:`_plume_draw`), a snapshot of about that aspect picked
        (:data:`SIM_ASPECT_K`) and scaled to them (:data:`SIM_ANISO`), its wind axis sheared down by the drift's
        angle (its rise stays up), mirrored to the drift's side, its exhaust on *origin*; then shrunk (never
        grown) to the rise / reach / extent lines (:data:`PLUME_SPREAD_BY_BOX_SHARE`, :data:`PLUME_FIT`), the
        camera's own vehicle (*bottom*: its faint matte) and the frame's sides, on the snapshot's dense matte at
        depth scale *alpha_p95*.  With *hybrid* its density is modulated by a real element's fine texture at the
        element's native resolution (:func:`hybrid_texture`, :data:`HYBRID_TEXTURE_AMP`).  Lit from above
        (:func:`envelope_shading`, :data:`SIM_LIT_AMP`); grey -- its colour is the scene's ambient light
        (:meth:`_colour`).  Returns as :meth:`_place` (``"pre_fit"``: no scale fits).

        Round 4g P3k (ruling 38, ``"occluded"`` geometry, :data:`PLUME_GEOMETRY`): the plume is fitted to the
        extent, rise and reach lines only; the frame (the render window) and the camera's hood line *hood* hide what
        lies outside / below them -- the plume and so its label -- and never shrink it.  A close source's fit may
        squeeze across up to :data:`SIM_FIT_ANISO_CLOSE` x down."""
        bx, by, bw, bh = (float(v) for v in box)
        fh, fw = frame.shape[:2]
        ox, oy = float(origin[0]), float(origin[1])
        spread = plume_spread_knots(bw * bh / float(fh * fw))
        drw = self._plume_draw(rng, frame, box, origin, behind, area_max)
        length, height, below, side, fit = drw["length"], drw["height"], drw["below"], drw["side"], drw["fit"]
        occluded = plume_geometry() == "occluded"
        hood = float(hood) if (occluded and hood is not None) else None
        aniso = SIM_FIT_ANISO_CLOSE if drw["close_size"] else SIM_FIT_ANISO
        lib = self._sim_library()
        top_lim, bot_lim = by + spread[3] * bh, by + (1.0 + spread[4]) * bh
        margin = PLUME_CONE_FIT_MARGIN * bh
        room = {"up": oy - (top_lim + margin), "down": bot_lim - margin - oy,
                "ego": math.inf if (bottom is None or occluded) else float(bottom) - SIM_EDGE_RAMP_PX - 1.0 - oy,
                "frame": fh * (1.0 - FRAME_EDGE_BAND) - oy}
        # the snapshot: of the SIM_ASPECT_K nearest the drawn aspect, one whose smoke below its exhaust fits the room
        # below the source (a plume squeezed by the road under it reads as a stain); fitted, and re-picked (up to
        # SIM_PICK_TRIES) while it would not fit or would lie more than *inside_max* inside the box
        # ... and as tall as the room above the exhaust allows (most of a plume rises: SIM_UP_SHARE of it)
        h_pick = min(height, max(room["up"], 0.0) / SIM_UP_SHARE)
        down_max = (room["down"] if occluded else min(room["down"], room["ego"], fh - oy)) / max(h_pick, 1.0)
        # ... and whose smoke down / up the wind fits the room to the frame's sides
        # (P3k: not in the "occluded" geometry -- the frame hides the plume, it never picks its shape)
        r_fwd = (fw * (1.0 - FRAME_EDGE_BAND) - ox) if side > 0 else (ox - fw * FRAME_EDGE_BAND)
        r_back = (ox - fw * FRAME_EDGE_BAND) if side > 0 else (fw * (1.0 - FRAME_EDGE_BAND) - ox)
        # P3m (ruling 60): a side source's plume trails out of the frame's side behind it, which hides it
        open_side = side if (behind is not None and SIDE_FRAME_OCCLUDES and not occluded) else None
        along_max = ((math.inf, math.inf) if occluded
                     else (math.inf if open_side is not None else max(r_fwd, 0.0) / max(length, 1.0),
                           max(r_back, 0.0) / max(length, 1.0)))
        why: str = "pre_fit"
        fitted = None
        lateral = drw.get("lateral")
        gap_max = CLOSE_LATERAL_GAP * PLUME_SOURCE_GAP * bh
        oxs, off = ox, 0.0
        for _ in range(SIM_PICK_TRIES):
            row = self._sim_pick(lib, rng, max(h_pick, 1.0) / max(length, 1.0), down_max, along_max,
                                 None if self._sim_prefiltered() else self._sim_usable)
            fitted = self._sim_fit(row, alpha_p95, length, height, below, side, (ox, oy), box, (fh, fw), spread, room,
                                   occluded, aniso, open_side)
            if isinstance(fitted, str):
                why, fitted = fitted, None
                continue
            oxs, off = ox, 0.0
            if lateral is not None:
                # P3j (ruling 34): the visible start carried outward so the dense body's centre lies at the drawn
                # lateral position (box widths from the box's centre), within the source gap and into the room the
                # fit left to the frame's side (never shrunk to make room: the same plume, moved); re-fitted there
                x_t = bx + 0.5 * bw + side * float(lateral) * bw
                off = float(np.clip(side * (x_t - fitted["cx"]), 0.0, max(0.0, min(gap_max, fitted["slack"]))))
                if off >= 1.0:
                    moved = self._sim_fit(row, alpha_p95, length, height, below, side, (ox + side * off, oy), box,
                                          (fh, fw), spread, room, occluded, aniso, open_side)
                    if isinstance(moved, dict):
                        fitted, oxs = moved, ox + side * off
                    else:
                        off = 0.0
                else:
                    off = 0.0
            if inside_max is not None and fitted["inside"] > inside_max:
                why, fitted = "inside_box", None
                continue
            break
        if fitted is None:
            return why
        ox = oxs  # the plume's own exhaust (P3j: carried outward by *off* from the tailpipe at close range)
        fit += fitted["fit"]
        dens, su, sv, sx, sy, t = (fitted[k] for k in ("dens", "su", "sv", "sx", "sy", "t"))
        mx, my, h_fit, w_fit, span_v = (fitted[k] for k in ("mx", "my", "h_fit", "w_fit", "span_v"))
        ax0, ay0 = mx * sx, my * sy
        hs, ws = dens.shape

        def warp(scale: float) -> tuple[np.ndarray, tuple[int, int]]:
            ax, ay = ax0 * scale, ay0 * scale
            src, au, av = dens, 1.0, 1.0
            if ax < 1.0 and ay < 1.0:  # shrink first (area filter)
                nw_, nh_ = max(2, int(round(ws * ax))), max(2, int(round(hs * ay)))
                src = cv2.resize(dens, (nw_, nh_), interpolation=cv2.INTER_AREA)
                au, av = ws / float(nw_), hs / float(nh_)
            cu, cv_ = 0.5 * au - 0.5 - su, 0.5 * av - 0.5 - sv
            mat = np.array([[side * ax * au, 0.0, ox * scale + side * ax * cu],
                            [t * ax * au, ay * av, oy * scale + ay * cv_ + t * ax * cu]], np.float64)
            sh, sw = src.shape
            corners = np.array([[-0.5, -0.5, 1.0], [sw - 0.5, -0.5, 1.0], [-0.5, sh - 0.5, 1.0],
                                [sw - 0.5, sh - 0.5, 1.0]]) @ mat.T
            lim_w, lim_h = int(round(fw * scale)), int(round(fh * scale))
            x0_ = int(max(0, math.floor(corners[:, 0].min()) - 3))
            y0_ = int(max(0, math.floor(corners[:, 1].min()) - 3))
            x1_ = int(min(lim_w, math.ceil(corners[:, 0].max()) + 4))
            y1_ = int(min(lim_h, math.ceil(corners[:, 1].max()) + 4))
            if x1_ - x0_ < 2 or y1_ - y0_ < 2:
                return np.zeros((0, 0), np.float32), (x0_, y0_)
            mat[:, 2] -= (x0_, y0_)
            out = cv2.warpAffine(src, mat.astype(np.float32), (x1_ - x0_, y1_ - y0_), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            # P3k (ruling 38): the window is the frame's (the frame's edges hide the rest); the hood hides what is below
            out = occlude_below(out, y0_, None if hood is None else hood * scale)
            return np.maximum(out, 0.0).astype(np.float32), (x0_, y0_)
        if lowres is not None:
            s_low, check = lowres
            a_l, xy_l = warp(s_low)
            if a_l.size == 0:
                return None
            why = check(a_l, xy_l)
            if why is not None:
                return why
        a, (x0, y0) = warp(1.0)
        if a.size == 0 or float(a.max()) <= 1e-6:
            return None
        if inside_max is not None and mask_share_in_box(a >= 0.1 * float(a.max()), (x0, y0), box) > inside_max:
            return "inside_box"
        if precheck is not None:  # D7 (round 4d): the placement rules on the bare density
            why = precheck(a, (x0, y0))
            if why is not None:
                return why
        tex_info = None
        if hybrid:  # the element's fine texture at its native resolution (one element px per frame px)
            el_t, a_t = el, alpha
            tex, tb = self._hybrid_texture(el_t, a_t)
            for _ in range(4):
                if max(tb[2] - tb[0], tb[3] - tb[1]) >= HYBRID_ELEMENT_MIN_PX:
                    break
                el_t = self._pick(rng, self._el_index, self._el_p, self.elements)
                a_t = self._load_element(el_t)[0]
                tex, tb = self._hybrid_texture(el_t, a_t)
            if tb[2] > tb[0]:
                tw_, t_inf = tile_texture(tex, a.shape, rng)
                amp = float(rng.uniform(*HYBRID_TEXTURE_AMP))
                a = (a * np.clip(np.exp(amp * tw_ - 0.5 * amp * amp), *HYBRID_TEXTURE_CLIP)).astype(np.float32)
                tex_info = {"element": el_t["key"], "amp": round(amp, 3),
                            "interior_px": [int(tb[2] - tb[0]), int(tb[3] - tb[1])], **t_inf}
        a = keep_source_body(a, (ox - x0, oy - y0))
        thick = 0.5 * my * sy * span_v
        lit_amp = float(rng.uniform(*SIM_LIT_AMP))
        shade = envelope_shading(a, thick, lit_amp)
        drift = (side * math.cos(math.radians(below)), math.sin(math.radians(below)))
        info: dict[str, Any] = {
            "scale": 1.0 if tex_info is not None else round(max(ax0, ay0), 4), "rotation_deg": 0.0,
            "plume_area_target": round(SIM_FILL * mx * my * length * height / max(bw * bh, 1.0), 4),
            "drift_deg": round(math.degrees(math.atan2(-drift[1], drift[0])), 1),
            "sim": {"id": row["id"], "sim": int(row["sim"]), "snap": int(row["snap"]),
                    "library_seed": int(lib.manifest.get("seed", -1)), "px_per_cell": [round(ax0 * SIM_RES, 3), round(ay0 * SIM_RES, 3)],
                    "flip": bool(side < 0), "below_deg": round(below, 1), "fit_scale": [round(mx, 3), round(my, 3)],
                    "length_bw": round(w_fit / bw, 3), "height_bh": round(h_fit / bh, 3),
                    "drawn": [round(v, 3) for v in drw["drawn"]], "fit": fit, "lit_amp": round(lit_amp, 3),
                    "geometry": plume_geometry(), "close_size": bool(drw["close_size"]),
                    "hood": None if hood is None else round(hood, 1),
                    "texture": tex_info,
                    "lateral": None if lateral is None else {"target_bw": round(float(lateral), 3),
                                                             "offset_bw": round(off / max(bw, 1.0), 3)}}}
        warp_c = {"m": None, "size": (a.shape[1], a.shape[0]), "flip": False, "shrink": None, "shade": shade}
        if soften:
            c = render_colour(None, warp_c)
            a, c = self._soften(rng, frame, a, c, (x0, y0), info)
            return a, c, (x0, y0), el, info
        info["warp"] = dict(warp_c, colour=None)
        return a, None, (x0, y0), el, info

    def _place_library(self, rng: np.random.Generator, frame: np.ndarray, box: tuple, behind: float | None,
                       vehicle_type: str | None, *, soften: bool, area_max: float | None, inside_max: float | None,
                       precheck: Callable[[np.ndarray, tuple[int, int]], str | None] | None, light: bool = False,
                       hood: float | None = None,
                       ) -> tuple[np.ndarray, np.ndarray, tuple[int, int], Mapping[str, Any], dict[str, Any]] | str | None:
        """Round 5 (generator 5.0.0): a non-stack plume that is a REAL plume -- an element of the real-plume library
        (:class:`.plume_library.PlumeLibrary`: a source uniformly, then one of its elements; of the tile's drawn
        polarity, *light*, when the split has one), at its source vehicle's scale onto *box*
        (:func:`.plume_library.element_scale`), flipped to trail to the drawn side (a side source's: *behind*; a rear
        source's: either, at random), turned by at most :data:`.plume_library.ROTATION_DEG`, its exhaust anchor on the
        tailpipe point (:func:`.plume_library.tailpipe_target`), and no smoke above the bumper line inside the box's
        x-range (:func:`.plume_library.bumper_weight`, ruling 79).  The alpha is the element's own (no depth rescale,
        no turbulence, no edge ramp).  The colour returned is the element's UNRELIT smoke-colour field (linear),
        window-sized: :meth:`_library_colour` relights it.  ``info["origin"]``: the anchor in the frame.  Returns as
        :meth:`_place` (``"pre_room"``: more dense smoke than the ground beside the source holds, as
        :func:`plume_room`)."""
        assert self._plumes is not None
        bx, by, bw, bh = (float(v) for v in box)
        fh, fw = frame.shape[:2]
        rec, fallback = self._plumes.pick(rng, "light" if light else "dark")
        meta = rec["meta"]
        alpha = self._plumes.alpha(rec)
        scale, scale_by = PL.element_scale(meta, alpha.shape, bw)
        view = "r" if behind is None else ("L" if behind < 0 else "R")
        side = (1.0 if behind > 0 else -1.0) if behind is not None else (1.0 if rng.random() < 0.5 else -1.0)
        d0 = float((meta.get("direction") or (1.0, 0.0))[0])
        flip = (d0 < 0.0) != (side < 0.0)
        rot = float(rng.uniform(-PL.ROTATION_DEG, PL.ROTATION_DEG))
        target = PL.tailpipe_target(box, view, side, vehicle_type, rng)
        f_line = PL.bumper_line(vehicle_type)
        why: str | None = None
        placed_at = None
        for shrink in PL.FIT_SCALES:  # the approved placement: (1.0,) -- no shrink-to-fit
            placed = PL.place_element(alpha, meta, (fh, fw), target, scale * float(shrink), flip, rot)
            if placed is None:
                continue
            a, s_w, (x0, y0), direction = placed
            a = occlude_below((a * PL.bumper_weight(a.shape, (x0, y0), box, f_line)).astype(np.float32), y0, hood)
            peak = float(a.max())
            if peak <= 1e-4:
                continue
            n_dense = int((a >= LABEL_MIN_ALPHA).sum())
            area = n_dense / max(bw * bh, 1.0)
            if area_max is not None and area > area_max:
                why = "pre_room"
                continue
            if inside_max is not None and mask_share_in_box(a >= 0.1 * peak, (x0, y0), box) > inside_max:
                why = "inside_box"
                continue
            if precheck is not None:
                why = precheck(a, (x0, y0))
                if why is not None:
                    continue
            placed_at = float(shrink)
            break
        if placed_at is None:
            return why
        scale *= placed_at
        info: dict[str, Any] = {
            "scale": round(scale, 4), "rotation_deg": round(rot, 2), "plume_area_target": round(area, 4),
            "drift_deg": round(math.degrees(math.atan2(-direction[1], direction[0])), 1),
            "origin": (float(target[0]), float(target[1])),
            "real_plume": {"id": rec["key"], "source": rec["group"], "dataset": rec["dataset"],
                           "polarity": meta.get("polarity"), "polarity_fallback": bool(fallback),
                           "scale": round(scale, 4), "scale_by": scale_by, "fit_shrink": placed_at,
                           "flip": bool(flip),
                           "rotation_deg": round(rot, 2), "side": int(side), "view": view,
                           "anchor": [round(float(target[0]), 1), round(float(target[1]), 1)],
                           "bumper_line": f_line, "native_px": [int(alpha.shape[0]), int(alpha.shape[1])],
                           "behind": meta.get("behind")}}
        if soften:
            a, s_w = self._soften(rng, frame, a, s_w, (x0, y0), info, edge=False)
        return a, s_w, (x0, y0), rec, info

    def _library_colour(self, frame: np.ndarray, a: np.ndarray, s_field: np.ndarray, xy: tuple[int, int],
                        rec: Mapping[str, Any], ambient: Mapping[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
        """Round 5: a real plume's smoke colour in this scene (sRGB float 0-255, window-sized) -- its colour field
        *s_field* (linear, as placed) relit (:func:`.plume_library.relit_field`): soot by the scene's *ambient*,
        mist by the light where it is (:func:`local_shade`, as :meth:`_colour` with :data:`LOCAL_LIGHT`)."""
        meta = rec["meta"]
        pol = str(meta.get("polarity") or "dark")
        x0, y0 = xy
        shade = 1.0
        if pol == "light" and LOCAL_LIGHT:
            ys_, xs_ = np.nonzero(a >= LABEL_MIN_ALPHA)
            body = ((x0 + int(xs_.min()), y0 + int(ys_.min()), x0 + int(xs_.max()) + 1, y0 + int(ys_.max()) + 1)
                    if len(xs_) else (x0, y0, x0 + a.shape[1], y0 + a.shape[0]))
            shade = local_shade(frame, body, ambient)
        lin = PL.relit_field(s_field, float(meta.get("ambient_y") or 0.0), pol, ambient["rgb"], float(ambient["y"]),
                             float(ambient["sky_y"]), shade, MIST_ALBEDO[1])
        w = np.clip(a, 0.0, 1.0)
        y_lin = float((PL._y(lin) * w).sum() / max(float(w.sum()), 1e-6))
        ref = float(ambient["y"]) * (shade if pol == "light" else 1.0)
        return to_srgb(lin), {"polarity": pol, "shade": round(float(shade), 3),
                              "albedo": round(y_lin / max(ref, 1e-4), 3),
                              "source_ambient_y": meta.get("ambient_y")}

    def _library_measure(self, frame: np.ndarray, a: np.ndarray, col: np.ndarray, win_after: np.ndarray,
                         xy: tuple[int, int], crop: Sequence[int] | None, camera: Sequence[float] | None,
                         polarity: str, scatter: float, ground_up: float, ground_misses: int | None,
                         target_dl: float, lit: Mapping[str, Any], ambient: Mapping[str, Any]) -> dict[str, Any]:
        """Round 5: a real plume's colour as :meth:`_colour` reports it, MEASURED (nothing solved): the whole plume's
        mean Lab against its ring (the C4 polarity check; regions as :meth:`_colour`'s), and the ground it is seen
        against -- the ring around its body inside the tile *crop* (else the plume's) -- with the ground preference
        (:func:`ground_preferred`; ``"ground_gap"`` when the slot must re-place it).  *win_after*: the plume window
        composited (:func:`scatter_composite`); *target_dl*: the tile's drawn contrast, recorded only."""
        x0, y0 = xy
        hh, ww = a.shape
        fh, fw = frame.shape[:2]
        cm = camera_matrix(camera if camera is not None else (1.0, 0.0, 1.0, 0.0))

        def to_lab(bgr: np.ndarray) -> np.ndarray:
            return cv2.cvtColor(np.clip(cv2.transform(bgr.astype(np.float32), cm), 0, 255) / 255.0,
                                cv2.COLOR_BGR2Lab)

        def regions(rect: Sequence[int], proxy: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
            wx0, wy0, wx1, wy1 = (int(v) for v in rect)
            bef = frame[wy0:wy1, wx0:wx1]
            aft = bef.copy()
            A = np.zeros(bef.shape[:2], np.float32)
            px0, py0, px1, py1 = max(wx0, x0), max(wy0, y0), min(wx1, x0 + ww), min(wy1, y0 + hh)
            if px1 > px0 and py1 > py0:
                A[py0 - wy0:py1 - wy0, px0 - wx0:px1 - wx0] = a[py0 - y0:py1 - y0, px0 - x0:px1 - x0]
                aft[py0 - wy0:py1 - wy0, px0 - wx0:px1 - wx0] = win_after[py0 - y0:py1 - y0, px0 - x0:px1 - x0]
            sc = min(1.0, COLOUR_PROXY / float(max(bef.shape[:2]))) if proxy else 1.0
            if sc < 1.0:
                size = (max(1, int(round(bef.shape[1] * sc))), max(1, int(round(bef.shape[0] * sc))))
                bef, aft = (cv2.resize(x_, size, interpolation=cv2.INTER_AREA) for x_ in (bef, aft))
                A = cv2.resize(A, size, interpolation=cv2.INTER_AREA)
            return A, to_lab(bef), to_lab(aft), sc

        n = int((a >= LABEL_MIN_ALPHA).sum())
        r = int(np.clip(round(0.25 * math.sqrt(max(n, 1))), 4, 40))
        rect = (max(0, x0 - r - 1), max(0, y0 - r - 1), min(fw, x0 + ww + r + 1), min(fh, y0 + hh + r + 1))
        A, lb, la, sc = regions(rect, True)
        rs = max(1, int(round(r * sc)))
        kc = max(3, int(round(11 * sc)) | 1)
        de = np.linalg.norm(la - lb, axis=2)
        m = A >= LABEL_MIN_ALPHA
        vis = cv2.morphologyEx((m & (de >= LABEL_DELTA_E)).astype(np.uint8), cv2.MORPH_CLOSE,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
        if int(vis.sum()) >= 4:
            m = vis.astype(bool) & (A >= 0.5 * LABEL_MIN_ALPHA)
        if int(m.sum()) < 4:
            m = A >= 0.5 * float(A.max())
        ring = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rs + 1, 2 * rs + 1)))
        ring = ring.astype(bool) & ~m
        if int(ring.sum()) < 4:
            ring = ~m if (~m).any() else m
        got, ring_lab = la[m].mean(0), lb[ring].mean(0)
        ground_l = float(ring_lab[0])
        if crop is not None:
            At, lbt, lat, sct = regions(crop, True)
            foot = At >= IGNORE_MIN_ALPHA
            if int(foot.sum()) >= 4:
                mt = At >= max(LABEL_MIN_ALPHA, CORE_PROXY_REL * float(np.percentile(At[foot], 99)))
                vt = mt & (np.linalg.norm(lat - lbt, axis=2) >= LABEL_DELTA_E)
                if int(vt.sum()) >= 4:
                    mt = vt
                ph, pw = At.shape
                kt = max(3, int(round(VCORE_CLOSE * pw / TILE)) | 1)
                mt = _fill_holes(cv2.morphologyEx(mt.astype(np.uint8), cv2.MORPH_CLOSE,
                                                  cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kt, kt)))).astype(bool)
                if int(mt.sum()) >= 4:
                    r_t = float(np.clip(round(0.25 * math.sqrt(float(mt.sum()) * TILE * TILE / float(pw * ph))), 4, 40))
                    kx, ky = max(1, int(round(r_t * pw / TILE))), max(1, int(round(r_t * ph / TILE)))
                    rt = cv2.dilate(mt.astype(np.uint8),
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kx + 1, 2 * ky + 1)))
                    rt = rt.astype(bool) & ~mt
                    if int(rt.sum()) >= 4:
                        ground_l = float(lbt[rt][:, 0].mean())
        ground_match = ground_preferred(polarity, ground_l, ground_up)
        if ground_misses is not None and not ground_preferred(polarity, ground_l, ground_up, ground_misses):
            return {"polarity": polarity, "ground_gap": round(ground_l, 1), "ground_l": round(ground_l, 1)}
        w = np.clip(a, 0.0, 1.0)[..., None]
        smoke = (col * w).reshape(-1, 3).sum(0) / max(float(w.sum()), 1e-6)
        smoke_lab = cv2.cvtColor(np.clip(smoke, 0, 255).astype(np.float32)[None, None] / 255.0, cv2.COLOR_BGR2Lab)[0, 0]
        sign = -1.0 if polarity == "dark" else 1.0
        return {"polarity": polarity, "light_thin": 1.0, "smoke_lab": [round(float(v), 1) for v in smoke_lab],
                "target_d_lab": [round(sign * float(target_dl), 2), 0.0, 0.0],
                "ring_lab": [round(float(v), 1) for v in ring_lab], "scatter_sigma": round(float(scatter), 2),
                "smoke_l_floor": None, "smoke_b_floor": None,
                "plume_lab_solved": [round(float(v), 1) for v in got], "tile_solve": False, "tile_reached": None,
                "ground_l": round(ground_l, 1), "ground_match": bool(ground_match),
                "ambient": {"l": round(float(ambient["l"]), 1), "sky_l": round(float(ambient["sky_l"]), 1),
                            "ground_l": round(float(ambient["ground_l"]), 1), "shade": lit.get("shade"),
                            "albedo": lit.get("albedo"), "source_ambient_y": lit.get("source_ambient_y"),
                            "bound": None, "relit": True}}

    def _place_element_native(self, rng: np.random.Generator, frame: np.ndarray, box: tuple,
                              origin: tuple[float, float], el: Mapping[str, Any], alpha: np.ndarray,
                              colour: np.ndarray, *, soften: bool, behind: float | None, area_max: float | None,
                              inside_max: float | None,
                              precheck: Callable[[np.ndarray, tuple[int, int]], str | None] | None,
                              lowres: tuple[float, Callable[[np.ndarray, tuple[int, int]], str | None]] | None,
                              alpha_p95: float = 0.64, bottom: float | None = None, light: bool = False,
                              ) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int], Mapping[str, Any], dict[str, Any]] | str | None:
        """Round 4g P3i (ruling 27 B): a non-stack plume that is a real element's alpha at its native resolution
        at most (:data:`ELEMENT_NATIVE_MAX`; never enlarged), its upstream end on *origin*, along the drawn drift
        (:meth:`_plume_draw`), attenuated along the drift only gently (:data:`ELEMENT_ENVELOPE_GAMMA`).  Returns
        as :meth:`_place`."""
        bx, by, bw, bh = (float(v) for v in box)
        ox, oy = float(origin[0]), float(origin[1])
        drw = self._plume_draw(rng, frame, box, origin, behind, area_max)
        th = math.radians(drw["below"])
        drift = (drw["side"] * math.cos(th), math.sin(th))
        native = float(max(alpha.shape))
        size_px = min(1.15 * max(drw["length"], drw["height"]), ELEMENT_NATIVE_MAX * native)
        if size_px < 8.0:
            return "pre_fit"
        out = render_element(alpha, colour, frame.shape, origin, size_px, drift, rng, anchor="upstream", stretch=1.0,
                             colour_now=False)
        if out is None:
            return None
        a, _c, (x0, y0), info = out
        hh, ww = a.shape
        yy, xx = np.mgrid[0:hh, 0:ww].astype(np.float32)
        s_al = (xx + x0 - ox) * drift[0] + (yy + y0 - oy) * drift[1]
        dense = a >= 0.1 * max(float(a.max()), 1e-6)
        ln = max(float(s_al[dense].max()) if dense.any() else 1.0, 1.0)
        att = np.clip(1.0 - s_al / (1.25 * ln), 0.0, 1.0) ** ELEMENT_ENVELOPE_GAMMA
        a = (a * att).astype(np.float32)
        if lowres is not None:
            s_low, check = lowres
            size_l = (max(2, int(round(ww * s_low))), max(2, int(round(hh * s_low))))
            xl, yl = int(round(x0 * s_low)), int(round(y0 * s_low))
            lim_h, lim_w = max(2, int(round(frame.shape[0] * s_low))), max(2, int(round(frame.shape[1] * s_low)))
            a_l = cv2.resize(a, size_l, interpolation=cv2.INTER_AREA)[:max(1, lim_h - yl), :max(1, lim_w - xl)]
            why = check(a_l, (xl, yl))
            if why is not None:
                return why
        if inside_max is not None and mask_share_in_box(a >= 0.1 * float(a.max()), (x0, y0), box) > inside_max:
            return "inside_box"
        if precheck is not None:
            why = precheck(a, (x0, y0))
            if why is not None:
                return why
        a = keep_source_body(a, (ox - x0, oy - y0))
        info.update(plume_area_target=round(SIM_FILL * drw["length"] * drw["height"] / max(bw * bh, 1.0), 4),
                    drift_deg=round(math.degrees(math.atan2(-drift[1], drift[0])), 1),
                    element_native={"size_px": round(size_px, 1), "native_px": int(native),
                                    "drawn": [round(v, 3) for v in drw["drawn"]], "below_deg": round(drw["below"], 1),
                                    "gamma": ELEMENT_ENVELOPE_GAMMA})
        if soften:
            c = render_colour(colour, info.pop("warp"))
            a, c = self._soften(rng, frame, a, c, (x0, y0), info)
            return a, c, (x0, y0), el, info
        info["warp"]["colour"] = colour
        return a, None, (x0, y0), el, info

    def _element_texture(self, el: Mapping[str, Any], alpha: np.ndarray, colour: np.ndarray,
                         ) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
        """:func:`element_texture` of an element level (cached by element and size)."""
        return self._texture_cache.get((el["key"], alpha.shape), lambda: element_texture(alpha, colour))

    def _place_envelope(self, rng: np.random.Generator, frame: np.ndarray, box: tuple, origin: tuple[float, float],
                        el: Mapping[str, Any], alpha: np.ndarray, colour: np.ndarray, *, soften: bool,
                        behind: float | None, area_max: float | None, inside_max: float | None,
                        precheck: Callable[[np.ndarray, tuple[int, int]], str | None] | None,
                        lowres: tuple[float, Callable[[np.ndarray, tuple[int, int]], str | None]] | None,
                        alpha_p95: float = 0.64, bottom: float | None = None, light: bool = False,
                        ) -> tuple[np.ndarray, np.ndarray | None, tuple[int, int], Mapping[str, Any], dict[str, Any]] | str | None:
        """Round 4g P3g (ruling 16): a non-stack plume as a volumetric envelope (:func:`plume_envelope`, see
        :data:`PLUME_CONE_BY_BOX_SHARE`) with the element *el* as its internal texture (:func:`element_texture`)
        and low turbulence with a floor (:data:`ENVELOPE_MOD_CLIP`).  The cone's length (box widths) and far
        height (box heights) are drawn for the box's share of the frame, shrunk to the room the source has
        (*area_max*, :func:`plume_room`), and its drift drawn as 4.3.1's (:data:`PLUME_CONE_DRIFT_MIX`, *behind*, the room
        beside the box, the frame's bottom edge); the far height is then fitted under the rise line and the
        length to the reach and extent lines (:data:`PLUME_SPREAD_BY_BOX_SHARE`, :data:`PLUME_FIT`) and the frame's
        side (:data:`PLUME_CONE_FRAME_RUN`), first analytically, then on the envelope's visible extent at depth scale *alpha_p95*
        (:data:`PLUME_CONE_FIT_ITERS`); *bottom* (frame row: the camera's own vehicle, less its clearance) the
        faint plume (alpha >= :data:`IGNORE_MIN_ALPHA`) stays above; *light*: the tile's drawn polarity is light
        (:data:`PLUME_TEXTURE_AMP_LIGHT`).  The
        *lowres* / *inside_max* / *precheck* checks run on the bare envelope.  Returns as :meth:`_place`
        (``"pre_fit"``: no cone fits)."""
        bx, by, bw, bh = (float(v) for v in box)
        fh, fw = frame.shape[:2]
        ox, oy = float(origin[0]), float(origin[1])
        share = bw * bh / float(fh * fw)
        len_med, h_med = plume_cone_knots(share)
        spread = plume_spread_knots(share)
        z1 = float(rng.standard_normal())
        z2 = PLUME_CONE_RHO * z1 + math.sqrt(1.0 - PLUME_CONE_RHO ** 2) * float(rng.standard_normal())
        length = len_med * math.exp(PLUME_CONE_LOG_SIGMA[0] * z1) * bw
        height = h_med * math.exp(PLUME_CONE_LOG_SIGMA[1] * z2) * bh
        sigma0 = max(PLUME_CONE_SOURCE_MIN_PX, float(rng.uniform(*PLUME_CONE_SOURCE)) * bh)
        rise_f = float(rng.uniform(*PLUME_CONE_RISE))
        decay = float(rng.uniform(*PLUME_CONE_DECAY))
        fade = float(rng.uniform(*PLUME_CONE_FADE))
        warp = float(rng.uniform(*PLUME_CONE_WARP))
        order = float(rng.uniform(*PLUME_CONE_ORDER))
        # P3h (ruling 20): the sharp-shouldered cross-section, crisp where the billows bulge out
        shoulder = (float(rng.uniform(*PLUME_SHOULDER_U)), PLUME_SHOULDER_W, float(rng.uniform(*PLUME_SHOULDER_CRISP)))
        src_h = 2.0 * PLUME_CONE_VISIBLE * sigma0
        drawn = (length / bw, height / bh)
        fit = []
        if area_max is not None:  # W9: the visible area at most the room the source has (box areas)
            a_vis = 0.5 * (src_h + height) * length * (1.0 - 0.5 * fade)
            room = max(float(area_max), PLUME_AREA_RANGE[0]) * bw * bh
            if a_vis > room:
                f = math.sqrt(room / a_vis)
                length, height = length * f, height * f
                fit.append("room")
        h_cap = height  # the drawn far height, in the room the source has
        roll, acc, below = rng.random(), 0.0, PLUME_CONE_DRIFT_MIX[-1][2]
        for p_, lo, hi in PLUME_CONE_DRIFT_MIX:
            acc += p_
            if roll < acc:
                below = float(rng.uniform(lo, hi))
                break
        reach = 0.3 * length
        if behind is not None:
            side = 1.0 if behind > 0 else -1.0  # the rear end's side: trailing behind the vehicle
            below = min(below, 85.0)  # ... never back under it
        else:
            side = 1.0 if ox >= bx + 0.5 * bw else -1.0
            room_x = {1.0: fw - (bx + bw), -1.0: bx}
            if room_x[side] < reach and room_x[-side] > room_x[side]:
                side = -side  # no room beside the box on this side
            if rng.random() < DRIFT_INWARD_SHARE:
                side = -side
        if fh - (by + bh) < reach:
            below = min(below, float(rng.uniform(-20.0, 10.0)))  # box on the frame's bottom edge
        # the far end's visible extent across the drift (its billow included), above / below the axis
        bill = 1.0 + 0.5 * warp
        half = PLUME_CONE_HALF * bill
        half_up, half_dn = half * (1.0 + PLUME_CONE_ASYM), half * (1.0 - PLUME_CONE_ASYM)  # horizontal drift
        top_lim, bot_lim = by + spread[3] * bh, by + (1.0 + spread[4]) * bh
        if bottom is not None:
            bot_lim = min(bot_lim, float(bottom))  # the camera's own vehicle (ego line)
        # a source just above that line starts thin (its faint round cap clear of it)
        sigma0 = max(PLUME_CONE_SOURCE_MIN_PX, min(sigma0, (bot_lim - oy) / 3.0))
        src_h = 2.0 * PLUME_CONE_VISIBLE * sigma0
        drop = (bot_lim - oy) - max(0.0, half_dn - rise_f) * height
        if length > 0.0 and drop < length:  # the reach line: a long plume drops at most to it -- and rises when
            # there is no room below its source (a hood or the frame's bottom just under the exhaust)
            below = min(below, math.degrees(math.asin(float(np.clip(drop / length, -PLUME_CONE_UP_MAX, 1.0)))))
        th = math.radians(below)
        sn, cs = math.sin(th), abs(math.cos(th))
        lift = rise_f * cs * cs + half_up * cs  # rows the far end's top sits above its axis end, x the height
        if sn < 0.0 and drop >= 0.0 and lift * height > PLUME_FIT[0] * (oy + length * sn - top_lim):
            th, sn, cs = 0.0, 0.0, 1.0  # an upward drift would leave the far end no room to rise: along the road
            lift = rise_f + half_up
        up_room = oy + length * sn - top_lim
        if lift * height > PLUME_FIT[0] * up_room:
            height = PLUME_FIT[0] * up_room / lift  # the rise line
            fit.append("rise")
        down = half_dn * cs - rise_f * cs * cs
        if down > 1e-6 and oy + length * sn + down * height > bot_lim:
            height = min(height, max(0.0, PLUME_FIT[0] * (bot_lim - oy - length * sn) / down))  # the reach line
            fit.append("reach")
        if cs > 1e-3 and length * cs > PLUME_FIT[0] * spread[1] * bw - height * abs(sn):  # the extent line
            length = max(0.0, (PLUME_FIT[0] * spread[1] * bw - height * abs(sn)) / cs)
            fit.append("extent")
        l_cap = length
        edge_x = ((fw - ox) if side > 0 else ox) * PLUME_CONE_FRAME_RUN
        if cs > 1e-3 and length * cs > edge_x:  # the frame: the cone runs at most a little past its side
            length = max(0.0, edge_x / cs)
            fit.append("frame")
        if height > PLUME_CONE_ASPECT_MAX * length:  # no room to spread: a shorter, lower cone, never a blob
            height = PLUME_CONE_ASPECT_MAX * length
            fit.append("aspect")
        if height < PLUME_CONE_ASPECT_MIN * length:  # no room to rise: a shorter cone, never a rod
            length = height / PLUME_CONE_ASPECT_MIN
            fit.append("aspect")
        # the thinnest source it may start from, spread PLUME_CONE_SPREAD_MIN-fold
        h_min = max(2.0, 2.0 * PLUME_CONE_VISIBLE * PLUME_CONE_SPREAD_MIN
                    * max(PLUME_CONE_SOURCE_MIN_PX, PLUME_CONE_SOURCE_SHRINK * sigma0))
        if length < 3.0 or height < h_min:
            return "pre_fit"
        drift = (side * math.cos(th), math.sin(th))
        # the fit checked on the envelope: its visible extent (the label's floor at this depth scale) within the
        # rise / reach lines and the frame's edge band, the far height grown back towards the drawn one
        top_ok = top_lim + PLUME_CONE_FIT_MARGIN * bh
        bot_ok = bot_lim - PLUME_CONE_FIT_MARGIN * bh
        far_ok = edge_x
        state = rng.bit_generator.state  # every pass draws the same billow
        sigma_0 = sigma0
        for it in range(PLUME_CONE_FIT_ITERS + 1):
            sigma1 = max(height / (2.0 * PLUME_CONE_VISIBLE), PLUME_CONE_SPREAD_MIN * PLUME_CONE_SOURCE_MIN_PX)
            sigma0 = max(PLUME_CONE_SOURCE_MIN_PX, PLUME_CONE_SOURCE_SHRINK * sigma_0,
                         min(sigma_0, sigma1 / PLUME_CONE_SPREAD_MIN))
            rng.bit_generator.state = state
            env_fit: dict[str, Any] = {}
            env = plume_envelope((fh, fw), origin, drift, length, sigma0, sigma1, rise_f * height, decay, fade,
                                 warp, rng, order=order, asym=PLUME_CONE_ASYM, proxy=ENVELOPE_FIT_PX,
                                 shoulder=shoulder, out=env_fit)
            if env is None:
                return None
            prox, win, sp = env
            if it == PLUME_CONE_FIT_ITERS:
                break
            a_p = 1.0 - np.exp(-depth_scale(prox, alpha_p95) * prox)
            dense = a_p >= LABEL_MIN_ALPHA
            if not dense.any():
                break
            # the body edge_ramp keeps (its faint wings ramped out), the texture's reach allowed for
            vis = a_p >= max(LABEL_MIN_ALPHA, ENVELOPE_RAMP_REL * float(np.percentile(a_p[dense], 99))) / PLUME_CONE_VIS_MOD
            rows, cols = np.flatnonzero(vis.any(axis=1)), np.flatnonzero(vis.any(axis=0))
            if len(rows) == 0:
                break
            top, bot = win[1] + rows[0] / sp, win[1] + (rows[-1] + 1) / sp
            if bottom is not None:  # the ego rule holds the faint plume: the body plus the ramp edge_ramp leaves
                bot = bot + ENVELOPE_RAMP_SIGMA * sigma1
            far = (win[0] + (cols[-1] + 1) / sp - ox) if side > 0 else (ox - win[0] - cols[0] / sp)
            f_h = min(h_cap / height, PLUME_CONE_ASPECT_MAX * length / height)
            if top < oy - 1.0:
                f_h = min(f_h, (oy - top_ok) / (oy - top))
            if bot > oy + 1.0:
                f_h = min(f_h, (bot_ok - oy) / (bot - oy))
            f_l = min(l_cap / length, far_ok / far) if far > 1.0 else 1.0
            f_l = min(f_l, f_h * height / (PLUME_CONE_ASPECT_MIN * length))
            if 0.97 <= f_h <= 1.05 and 0.97 <= f_l <= 1.05:
                break
            height *= float(np.clip(f_h, 0.5, 2.0))
            length *= float(np.clip(f_l, 0.5, 2.0))
            if "env" not in fit:
                fit.append("env")
            if length < 3.0 or height < h_min:
                return "pre_fit"
        if height < PLUME_CONE_MIN_HEIGHT * bh:
            return "pre_fit"  # squeezed flat under the source: never a worm along the hood line
        rise = rise_f * height
        if lowres is not None:
            s_low, check = lowres
            a_l, xy_l = envelope_window(prox, win, s_low)
            why = check(a_l, xy_l)
            if why is not None:
                return why
        a_env, (x0, y0) = envelope_window(prox, win, 1.0)  # P3h: the cheap checks on the fit's proxy
        if float(a_env.max()) <= 1e-6:
            return None
        if inside_max is not None and mask_share_in_box(a_env >= 0.1 * float(a_env.max()), (x0, y0), box) > inside_max:
            return "inside_box"
        if precheck is not None:  # D7 (round 4d): the placement rules on the bare envelope
            why = precheck(a_env, (x0, y0))
            if why is not None:
                return why
        env_out: dict[str, Any] = env_fit
        if sp < 1.0:  # P3h: the render's proxy, the same draws (the noise grid) at ENVELOPE_PROXY_PX
            after = rng.bit_generator.state
            rng.bit_generator.state = state
            env_out = {}
            env = plume_envelope((fh, fw), origin, drift, length, sigma0, sigma1, rise, decay, fade, warp, rng,
                                 order=order, asym=PLUME_CONE_ASYM, shoulder=shoulder, out=env_out)
            rng.bit_generator.state = after
            if env is None:
                return None
            prox, win, sp = env
        # P3h (ruling 20): the cross-section taken at the frame's pixels (a crisp outline stays crisp)
        a_env, crisp_map, (x0, y0) = envelope_frame(env_out, win)
        if crisp_map is None:
            crisp_map = np.zeros_like(a_env)
        # the element as internal texture: its across extent PLUME_TEXTURE_SCALE x the mean thickness, along up to
        # PLUME_TEXTURE_ANISO x that, centred on the cone's middle, mirrored past its border
        wh, ww = a_env.shape
        thick = PLUME_CONE_VISIBLE * (sigma0 + sigma1)
        he, we = alpha.shape
        flip = bool(rng.random() < 0.5)
        ex0, ey0, ex1, ey1 = self._element_texture(el, alpha, colour)[2]
        f_ac = float(rng.uniform(*PLUME_TEXTURE_SCALE)) * thick / max(float(ey1 - ey0), 1.0)
        f_al = f_ac * min(PLUME_TEXTURE_ANISO, max(1.0, length / max(float(ex1 - ex0) * f_ac, 1e-6)))
        src_a, src_c = self._element_level(el, alpha, colour, max(f_al * we, f_ac * he))
        lv = src_a.shape[1] / float(we)
        tex, col_t, (ex0, ey0, ex1, ey1) = self._element_texture(el, src_a, src_c)
        if flip:
            tex = tex[:, ::-1]
            ex0, ex1 = tex.shape[1] - ex1, tex.shape[1] - ex0
        d = np.asarray(drift, np.float64)
        n = np.array([-d[1], d[0]])
        b_up = -float(n[1])
        jit = math.radians(float(rng.normal(0.0, 10.0)))
        ua = np.array([d[0] * math.cos(jit) - d[1] * math.sin(jit), d[0] * math.sin(jit) + d[1] * math.cos(jit)])
        un = np.array([-ua[1], ua[0]])
        lin = np.column_stack([ua * (f_al / lv), un * (f_ac / lv)])
        s_c = float(rng.uniform(0.35, 0.60)) * length
        mid = np.array([ox, oy]) + s_c * d + rise * (s_c / length) ** 1.5 * b_up * n
        off = mid - np.array([x0, y0], np.float64) - lin @ np.array([0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)])
        m = np.hstack([lin, off[:, None]]).astype(np.float32)
        tw = cv2.warpAffine(np.ascontiguousarray(tex), m, (ww, wh), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT_101)
        tex_amp = float(rng.uniform(*(PLUME_TEXTURE_AMP_LIGHT if light else PLUME_TEXTURE_AMP)))
        turb_amp = float(rng.uniform(*(ENVELOPE_TURB_AMP_LIGHT if light else ENVELOPE_TURB_AMP)))
        scales = sorted({max(TURBULENCE_MIN_PX, f * thick) for f in ENVELOPE_TURB_SCALES})
        log_mod = tex_amp * tw + turb_amp * turbulence_field((wh, ww), scales, rng) - 0.5 * turb_amp ** 2
        a = keep_source_body((a_env * np.clip(np.exp(log_mod), *ENVELOPE_MOD_CLIP)).astype(np.float32),
                             (ox - x0, oy - y0))
        lit_amp = float(rng.uniform(*ENVELOPE_LIT_AMP))
        warp_c = {"m": m, "size": (ww, wh), "flip": flip, "shrink": None, "border": cv2.BORDER_REFLECT_101,
                  "shade": envelope_shading(a, thick, lit_amp)}
        a_vis = 0.5 * (2.0 * PLUME_CONE_VISIBLE * sigma0 + height) * length * (1.0 - 0.5 * fade)
        info: dict[str, Any] = {
            "scale": round(max(f_al, f_ac), 4), "rotation_deg": round(math.degrees(math.atan2(ua[1], ua[0])), 1),
            "plume_area_target": round(a_vis / max(bw * bh, 1.0), 4),
            "drift_deg": round(math.degrees(math.atan2(-drift[1], drift[0])), 1),
            "cone": {"length_bw": round(length / bw, 3), "height_bh": round(height / bh, 3),
                     "sigma0_bh": round(sigma0 / bh, 4), "rise": round(rise_f, 3), "decay": round(decay, 3),
                     "fade": round(fade, 3), "warp": round(warp, 3), "order": round(order, 3),
                     "texture_amp": round(tex_amp, 3), "lit_amp": round(lit_amp, 3), "asym": PLUME_CONE_ASYM,
                     "turbulence_amp": round(turb_amp, 3), "drawn": [round(v, 3) for v in drawn], "fit": fit,
                     "below_deg": round(math.degrees(th), 1), "sigma_px": round(0.5 * (sigma0 + sigma1), 2),
                     "shoulder": [round(shoulder[0], 3), round(shoulder[2], 3)],
                     "crisp_share": round(float(crisp_map[a >= 0.1 * float(a.max())].mean()), 3)},
            "crisp": crisp_map}
        if soften:
            c = render_colour(col_t, warp_c)
            a, c = self._soften(rng, frame, a, c, (x0, y0), info)
            info.pop("crisp", None)
            return a, c, (x0, y0), el, info
        info["warp"] = dict(warp_c, colour=col_t)
        return a, None, (x0, y0), el, info

    def _soften(self, rng: np.random.Generator, frame: np.ndarray, a: np.ndarray, c: np.ndarray,
                xy: tuple[int, int], info: dict[str, Any], u_soft: float | None = None, edge: bool = True,
                ) -> tuple[np.ndarray, np.ndarray]:
        """Blur a rendered plume to the background's sharpness, plus :data:`PLUME_EDGE_SOFTEN` (at quantile
        *u_soft* when given: R1, round 4f).  Round 5: without *edge* (a real plume: its edges are its own) the
        background-matching blur only."""
        x0, y0 = xy
        if "bg_sigma" in info:
            sigma0 = float(info["bg_sigma"])
        else:
            sigma0 = estimate_blur_sigma(luma(frame[y0:y0 + a.shape[0], x0:x0 + a.shape[1]]))
        sigma_el = 0.5 * max(1.0, info["scale"])
        lo_s, hi_s = PLUME_EDGE_SOFTEN
        extra = float(lo_s + (hi_s - lo_s) * (rng.random() if u_soft is None else float(u_soft))) if edge else 0.0
        match = math.sqrt(max(sigma0 ** 2 - sigma_el ** 2, 0.0))
        add = math.sqrt(match ** 2 + extra ** 2)
        # Round 4 (F3): the background-matching blur applies to the whole plume, the extra
        # softening (PLUME_EDGE_SOFTEN) to its edge only -- blurring the core too erased the
        # plume's internal structure ("flat grey" interior tiles).
        if match > 0.3:
            a = cv2.GaussianBlur(a, (0, 0), match)
        if add > 0.3:
            c = cv2.GaussianBlur(c, (0, 0), add)
        if extra > 0.3:
            soft = cv2.GaussianBlur(a, (0, 0), extra)
            peak = max(float(soft.max()), 1e-6)
            core = np.clip((soft / peak - 0.15) / 0.45, 0.0, 1.0)
            crisp = info.get("crisp")
            if crisp is not None and crisp.shape == a.shape:  # P3h (ruling 20): a crisp outline keeps its edge
                core = np.maximum(core, crisp)
            a = soft + (a - soft) * core
        info.update(blur_sigma=round(add, 3), bg_sigma=round(sigma0, 3))
        return a, c

    def _colour(self, rng: np.random.Generator, frame: np.ndarray, a: np.ndarray, c: np.ndarray,
                xy: tuple[int, int], polarity: str | None, camera: Sequence[float] | None = None, *,
                u_contrast: float | None = None, scatter: float = 0.0, u_polarity: float | None = None,
                tile: Sequence[int] | None = None, target_rel: float | None = None, target_abs: float = 0.0,
                light_factor: float = LIGHT_DRAW_FACTOR,
                ground_up: float | None = None, ground_misses: int | None = None,
                ambient: Mapping[str, Any] | None = None, colour_rng: np.random.Generator | None = None,
                ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        """Smoke colour (in-scattered light) set against its surroundings (C4), shaded like the element.

        With *polarity* ``None`` the plume is dark when *u_polarity* (a uniform draw) falls below
        :data:`DARK_SHARE_BY_RING_L` at the ring's mean L*, else light.  A target contrast is drawn -- :data:`SMOKE_CONTRAST` below (``dark``) or
        above (``light``) the mean L* of a ring around the plume (at quantile
        *u_contrast* when given), with the :data:`SMOKE_DA` / :data:`SMOKE_DB`
        chroma offsets -- and the one smoke colour solved for whose composite
        (:func:`scatter_composite`: linear light, at this alpha, the background
        blurred by *scatter* px behind the smoke, through the sample's *camera*
        colour stage) has that mean over the plume.  Plume and ring are those of
        the real-mask measurement: the visible smoke (alpha >=
        :data:`LABEL_MIN_ALPHA`, dE >= :data:`LABEL_DELTA_E`, closed) and a band a
        quarter of sqrt(area) wide (4-40 px) around it.  The alpha is never
        changed (round 4c: no thickening); a target the smoke colour cannot reach
        at this density is clipped (black / white smoke).

        Round 4g P3b: *target_rel* (a relative |dL*|, :func:`tile_target_dl` against the ring) replaces the drawn
        contrast, and with *tile* (a ``(x0, y0, x1, y1)``
        crop of the frame) it is the contrast *inside the tile*: between the plume's visible body in the crop
        (alpha >= :data:`CORE_PROXY_REL` x its 99th percentile there, at least :data:`LABEL_MIN_ALPHA`, refined to
        dE >= :data:`LABEL_DELTA_E`) and the ring around that body inside the crop (a quarter of sqrt(its area at
        tile scale) wide, 4-40 tile px) -- how the real regions' tile contrast is measured.  Without a body or a
        ring in the crop the plume-scale solve is used.  The smoke's own chroma is held near neutral where it is
        dark (:data:`SMOKE_CHROMA_L_REF`).  ``info["tile_reached"]``: the solved tile contrast over its target
        (``None`` without the tile solve).  Round 4g P3c: *ground_up* is the tile's crop upscale; with *ground_misses*
        (the slot's ground misses so far) a plume whose ring -- inside the tile when there is one, else around the
        plume -- is not its polarity's preferred ground (:func:`ground_preferred`) is not solved:
        ``info["ground_gap"]`` holds the ring's L* (the caller re-places the plume).  ``info["ground_l"]`` / ``info["ground_match"]``: that ring's
        mean L* and whether it is preferred.

        Round 4g P3i (ruling 27): with *ambient* (:func:`ambient_light`) the smoke's colour is that light
        in-scattered -- desaturated to :data:`AMBIENT_DESAT` of its chroma (drawn from *colour_rng*), its lightness
        (the albedo) the one number solved for the target contrast, at most :func:`ambient_whiteness_l` -- and no
        chroma offsets are drawn.

        Returns ``(colour, alpha, info)``: the per-pixel smoke colour and the
        alpha (capped at :data:`ALPHA_CAP`), both window-sized.
        """
        x0, y0 = xy
        hh, ww = a.shape
        fh, fw = frame.shape[:2]
        a = np.clip(a, 0.0, ALPHA_CAP).astype(np.float32)
        lc = luma(c)
        wsum = max(float(a.sum()), 1e-6)
        l_el = float((lc * a).sum() / wsum)
        mod = np.clip(lc / max(l_el, 1.0), *SMOKE_SHADING).astype(np.float32)
        mod_lit = mod
        n = int((a >= LABEL_MIN_ALPHA).sum())
        r = int(np.clip(round(0.25 * math.sqrt(max(n, 1))), 4, 40))
        cm = camera_matrix(camera if camera is not None else (1.0, 0.0, 1.0, 0.0))

        def to_lab(bgr: np.ndarray) -> np.ndarray:
            return cv2.cvtColor(np.clip(bgr, 0, 255).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)

        def prepare(rect: Sequence[int], alpha: np.ndarray) -> dict[str, Any]:
            """A frame window's alpha, shading and background as seen through the smoke (linear light, the
            scatter blur), and the clean background's Lab in the camera's colours, at the proxy resolution."""
            wx0, wy0, wx1, wy1 = (int(v) for v in rect)
            win = frame[wy0:wy1, wx0:wx1]
            A = np.zeros(win.shape[:2], np.float32)
            Mo = np.ones(win.shape[:2], np.float32)
            px0, py0, px1, py1 = max(wx0, x0), max(wy0, y0), min(wx1, x0 + ww), min(wy1, y0 + hh)
            if px1 > px0 and py1 > py0:
                A[py0 - wy0:py1 - wy0, px0 - wx0:px1 - wx0] = alpha[py0 - y0:py1 - y0, px0 - x0:px1 - x0]
                Mo[py0 - wy0:py1 - wy0, px0 - wx0:px1 - wx0] = mod[py0 - y0:py1 - y0, px0 - x0:px1 - x0]
            lin_full = to_linear(win)
            if scatter > 0.3:  # what the smoke lets through: the background, partly seen through its blur
                w_sc = (1.0 - (1.0 - A) ** SCATTER_GAIN)[..., None]
                lin_eff = lin_full + w_sc * (cv2.GaussianBlur(lin_full, (0, 0), float(scatter)) - lin_full)
            else:
                lin_eff = lin_full
            s = min(1.0, COLOUR_PROXY / float(max(win.shape[:2])))
            if s < 1.0:
                size = (max(1, int(round(win.shape[1] * s))), max(1, int(round(win.shape[0] * s))))
                win = cv2.resize(win, size, interpolation=cv2.INTER_AREA)
                A = cv2.resize(A, size, interpolation=cv2.INTER_AREA)
                Mo = cv2.resize(Mo, size, interpolation=cv2.INTER_AREA)
                lin_eff = cv2.resize(lin_eff, size, interpolation=cv2.INTER_AREA)
            return {"A": A, "Mo": Mo, "lin": lin_eff, "lab_bg": to_lab(cv2.transform(win.astype(np.float32), cm)),
                    "s": s}

        def composite(x_lab: np.ndarray, P: Mapping[str, Any], where: np.ndarray | None = None) -> np.ndarray:
            x = lab_colour(*(float(v) for v in x_lab))
            col = np.clip(P["Mo"][..., None] * x[None, None, :], 0.0, 255.0)
            al = P["A"][..., None]
            if where is not None:
                al, col, lb = al[where], col[where], P["lin"][where]
                return to_lab(cv2.transform(to_srgb(al * to_linear(col) + (1.0 - al) * lb)[None], cm))[0]
            return to_lab(cv2.transform(to_srgb(al * to_linear(col) + (1.0 - al) * P["lin"]), cm))

        def plume_regions(x_lab: np.ndarray | None, P: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
            A = P["A"]
            rs = max(1, int(round(r * P["s"])))
            kc = max(3, int(round(11 * P["s"])) | 1)
            m = A >= LABEL_MIN_ALPHA
            if x_lab is not None:
                de = np.linalg.norm(composite(x_lab, P) - P["lab_bg"], axis=2)
                vis = (m & (de >= LABEL_DELTA_E)).astype(np.uint8)
                vis = cv2.morphologyEx(vis, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
                if int(vis.sum()) >= 4:
                    m = vis.astype(bool) & (A >= 0.5 * LABEL_MIN_ALPHA)
            if int(m.sum()) < 4:
                m = A >= 0.5 * float(A.max())
            ring = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rs + 1, 2 * rs + 1)))
            ring = ring.astype(bool) & ~m
            if int(ring.sum()) < 4:
                ring = ~m if (~m).any() else m
            return m, ring

        def tile_regions(x_lab: np.ndarray | None, P: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray] | None:
            A = P["A"]
            foot = A >= IGNORE_MIN_ALPHA
            if int(foot.sum()) < 4:
                return None
            m = A >= max(LABEL_MIN_ALPHA, CORE_PROXY_REL * float(np.percentile(A[foot], 99)))
            if x_lab is not None:
                vis = m & (np.linalg.norm(composite(x_lab, P) - P["lab_bg"], axis=2) >= LABEL_DELTA_E)
                if int(vis.sum()) >= 4:
                    m = vis
            ph, pw = A.shape
            # closed and filled as the label core is (VCORE_CLOSE at tile scale): the ring lies outside the smoke
            kc = max(3, int(round(VCORE_CLOSE * pw / TILE)) | 1)
            m = _fill_holes(cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE,
                                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))).astype(bool)
            if int(m.sum()) < 4:
                return None
            r_t = float(np.clip(round(0.25 * math.sqrt(float(m.sum()) * TILE * TILE / float(pw * ph))), 4, 40))
            kx, ky = max(1, int(round(r_t * pw / TILE))), max(1, int(round(r_t * ph / TILE)))
            ring = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * kx + 1, 2 * ky + 1)))
            ring = ring.astype(bool) & ~m
            if int(ring.sum()) < 4:
                return None
            return m, ring

        l_floor = [0.0]
        b_floor = [-math.inf]
        desat = float((colour_rng if colour_rng is not None else rng).uniform(*AMBIENT_DESAT)) if ambient else 0.0
        l_ceil = [100.0]  # P3j (ruling 33): with *ambient*, the polarity's albedo range (albedo_bounds_l)

        def clamp(x_lab: np.ndarray) -> np.ndarray:
            x_lab = np.asarray(x_lab, np.float64).copy()
            x_lab[0] = float(np.clip(x_lab[0], min(l_floor[0], l_ceil[0]), l_ceil[0]))
            if ambient:  # P3i: the ambient light in-scattered, at this lightness
                x_lab = ambient_smoke_lab(x_lab[0], ambient, desat)
            k = smoke_chroma_scale(x_lab[0])
            x_lab[1] = float(np.clip(x_lab[1], SMOKE_TINT_LIMIT[0][0] * k, SMOKE_TINT_LIMIT[0][1] * k))
            x_lab[2] = float(np.clip(x_lab[2], max(SMOKE_TINT_LIMIT[1][0] * k, min(b_floor[0], SMOKE_TINT_LIMIT[1][1] * k)),
                                     SMOKE_TINT_LIMIT[1][1] * k))
            return x_lab

        def solve(meas: Callable[[np.ndarray], np.ndarray], target: np.ndarray, guess: np.ndarray,
                  slope0: float) -> tuple[np.ndarray, np.ndarray]:
            got = meas(guess)
            slope = np.full(3, float(slope0))
            for _ in range(8):
                err = target - got
                if ambient:
                    err[1:] = 0.0  # P3i: the lightness alone is solved (the chroma is the ambient's)
                if float(np.abs(err).max()) < 0.75:
                    break
                nxt = clamp(guess + err / slope)
                moved = nxt - guess
                if float(np.abs(moved).max()) < 1e-3:
                    break
                got2 = meas(nxt)
                ok = np.abs(moved) > 1e-3
                slope[ok] = np.clip((got2 - got)[ok] / moved[ok], 0.05, 2.0)
                guess, got = nxt, got2
            return guess, got

        plume_rect = (max(0, x0 - r - 1), max(0, y0 - r - 1), min(fw, x0 + ww + r + 1), min(fh, y0 + hh + r + 1))
        Pw = prepare(plume_rect, a)
        ring_l_pw = float(Pw["lab_bg"][plume_regions(None, Pw)[1]][:, 0].mean())
        if polarity is None:
            p_dark = max(0.0, 1.0 - (1.0 - float(np.interp(ring_l_pw, *zip(*DARK_SHARE_BY_RING_L)))) * light_factor)
            polarity = "dark" if (u_polarity if u_polarity is not None else rng.random()) < p_dark else "light"
        thin = 1.0
        if polarity == "light":
            thin = light_alpha_factor(a)
            if thin < 1.0:  # E2 (round 4e): light smoke stays translucent (LIGHT_ALPHA_P95_MAX)
                a = (1.0 - (1.0 - a) ** thin).astype(np.float32)
                Pw = prepare(plume_rect, a)
        elif ambient and SOOT_SELF_SHADOW:  # P3j (ruling 33): soot lit through itself -- its dense core darker
            mod = (mod_lit * soot_inscatter(a)).astype(np.float32)
            Pw = prepare(plume_rect, a)
        sign = -1.0 if polarity == "dark" else 1.0
        knots = SMOKE_CONTRAST[polarity]
        shade = 1.0
        if ambient and polarity == "light" and LOCAL_LIGHT:  # P3m (ruling 62, class 6): the light where it is
            ys_, xs_ = np.nonzero(a >= LABEL_MIN_ALPHA)
            body = ((x0 + int(xs_.min()), y0 + int(ys_.min()), x0 + int(xs_.max()) + 1, y0 + int(ys_.max()) + 1)
                    if len(xs_) else (x0, y0, x0 + ww, y0 + hh))
            shade = local_shade(frame, body, ambient)
        alb_l = albedo_bounds_l(ambient, polarity, shade) if ambient else None
        if alb_l is not None:  # P3j (ruling 33): soot darker than the ambient grey, mist at most the sky's whiteness
            l_floor[0], l_ceil[0] = alb_l
        if target_rel is not None:
            d_l = sign * tile_target_dl(target_rel, ring_l_pw, polarity == "dark", target_abs)
        else:
            d_l = sign * (_quantile_at(u_contrast, knots) if u_contrast is not None else _quantile_draw(rng, knots))
        if ambient:
            d_a = d_b = 0.0
        else:
            mu, sd = SMOKE_DB[polarity]
            d_b = float(np.clip(rng.normal(mu, sd), -SMOKE_CHROMA_CLIP, SMOKE_CHROMA_CLIP))
            d_a = float(np.clip(rng.normal(*SMOKE_DA), -SMOKE_CHROMA_CLIP, SMOKE_CHROMA_CLIP))
        d_vec = np.array([d_l, d_a, d_b], np.float64)
        u_f = float(u_contrast) if u_contrast is not None else 0.5

        def floor_at(ring_lab: np.ndarray) -> None:
            if polarity == "dark":
                if alb_l is None:  # without the scene's light (stacks): the ring-relative floor of round 4g P3
                    lo_f, hi_f = DARK_SMOKE_L_FLOOR
                    l_floor[0] = float(ring_lab[0]) * (hi_f - (hi_f - lo_f) * u_f)
                # P3g: dark smoke never bluer than its ground (DARK_TINT_RING_L: on every ground since the pre-check)
                b_floor[0] = (min(float(ring_lab[2]), 0.0) - DARK_TINT_SLACK if float(ring_lab[0]) < DARK_TINT_RING_L
                              else -math.inf)

        x_lab: np.ndarray | None = None
        Pt = prepare(tile, a) if tile is not None else None
        tr = tile_regions(None, Pt) if Pt is not None else None
        # P3c: the ground the smoke is seen against -- the ring around its body inside the tile (else the plume's)
        ground_l = float(Pt["lab_bg"][tr[1]][:, 0].mean()) if tr is not None else ring_l_pw
        ground_up_ = ground_up if ground_up is not None else 1.0
        ground_match = ground_preferred(polarity, ground_l, ground_up_)
        if ground_misses is not None and not ground_preferred(polarity, ground_l, ground_up_, ground_misses):
            return (np.zeros((hh, ww, 3), np.float32), a,
                    {"polarity": polarity, "ground_gap": round(ground_l, 1), "ground_l": round(ground_l, 1)})
        tile_got = None
        if tr is not None:
            for _round in range(2):
                tr = tile_regions(x_lab, Pt) or tr
                m_t, ring_t = tr
                ring_lab_t = Pt["lab_bg"][ring_t].mean(0)
                floor_at(ring_lab_t)
                if target_rel is not None:  # the relative target against this ring
                    d_l = sign * tile_target_dl(target_rel, float(ring_lab_t[0]), polarity == "dark", target_abs)
                    d_vec[0] = d_l

                def meas(x: np.ndarray, m_t: np.ndarray = m_t, ring_t: np.ndarray = ring_t) -> np.ndarray:
                    cl = composite(x, Pt)
                    return cl[m_t].mean(0) - cl[ring_t].mean(0)
                start = clamp(ring_lab_t + d_vec if x_lab is None else x_lab)
                slope0 = max(float(Pt["A"][m_t].mean() - Pt["A"][ring_t].mean()), 0.05)
                x_lab, tile_got = solve(meas, d_vec, start, slope0)
        else:
            for _round in range(2):
                m, ring = plume_regions(x_lab, Pw)
                ring_lab = Pw["lab_bg"][ring].mean(0)
                floor_at(ring_lab)
                target = ring_lab + d_vec.astype(np.float32)
                target[0] = float(np.clip(target[0], 1.0, 99.0))
                start = clamp(target.astype(np.float64) if x_lab is None else x_lab)
                x_lab, _got = solve(lambda x, m=m: composite(x, Pw, m).mean(0), target, start,
                                    max(float(Pw["A"][m].mean()), 0.15))
        # the whole plume as solved: its mean against its ring (the C4 polarity check, the G1 measurement's view)
        m, ring = plume_regions(x_lab, Pw)
        ring_lab = Pw["lab_bg"][ring].mean(0)
        got = composite(x_lab, Pw, m).mean(0)
        base = lab_colour(*(float(v) for v in x_lab))
        col = mod[..., None] * base[None, None, :]
        info = {"polarity": polarity, "light_thin": round(thin, 3), "smoke_lab": [round(float(v), 1) for v in x_lab],
                "target_d_lab": [round(d_l, 2), round(d_a, 2), round(d_b, 2)],
                "ring_lab": [round(float(v), 1) for v in ring_lab], "scatter_sigma": round(float(scatter), 2),
                "smoke_l_floor": round(float(l_floor[0]), 2),
                "smoke_b_floor": None if not math.isfinite(b_floor[0]) else round(float(b_floor[0]), 2),
                "plume_lab_solved": [round(float(v), 1) for v in got],
                "tile_solve": tile_got is not None, "tile_reached": None,
                "ground_l": round(ground_l, 1), "ground_match": bool(ground_match)}
        if ambient:
            y_s = float(np.dot(to_linear(base), (0.114, 0.587, 0.299)))
            # P3j (ruling 33): the albedo against the polarity's light (soot: the ambient; mist: the sky / sun), and
            # which bound of its range the solve ended on ("lo": the faint end -- dark soot at its lightest, mist at
            # its dimmest --, "hi": the strong end)
            ref_y = (float(ambient["y"]) if polarity == "dark"
                     else float(np.clip(shade, LOCAL_SHADE_MIN, 1.0)) * max(float(ambient["sky_y"]), float(ambient["y"])))
            at = None
            if alb_l is not None:
                weak, strong = (alb_l[1], alb_l[0]) if polarity == "dark" else (alb_l[0], alb_l[1])
                at = "hi" if abs(float(x_lab[0]) - strong) < 0.3 else ("lo" if abs(float(x_lab[0]) - weak) < 0.3 else None)
            info["ambient"] = {"l": round(float(ambient["l"]), 1), "sky_l": round(float(ambient["sky_l"]), 1),
                               "ground_l": round(float(ambient["ground_l"]), 1), "desat": round(desat, 3),
                               "l_floor": round(float(l_floor[0]), 1), "l_ceil": round(float(l_ceil[0]), 1),
                               "shade": round(float(shade), 3),
                               "albedo": round(y_s / max(ref_y, 1e-4), 3), "bound": at}
        if tile_got is not None:
            info.update(tile_solved_dl=round(float(tile_got[0]), 2), tile_ring_l=round(float(ring_lab_t[0]), 1),
                        tile_alpha=[round(float(Pt["A"][m_t].mean()), 3), round(float(Pt["A"][ring_t].mean()), 3)],
                        tile_body_share=round(float(m_t.mean()), 3),
                        tile_reached=round(float(tile_got[0]) / d_l, 3) if abs(d_l) > 1e-6 else 1.0)
        return np.clip(col, 0, 255).astype(np.float32), a, info

    @staticmethod
    def _camera(frame: np.ndarray, cam: Mapping[str, Any], noise: np.ndarray,
                region: Sequence[int] | None = None) -> np.ndarray:
        """The camera stage -- colour, optics, sensor *noise* (a whole-frame field), codec
        softening, one mild JPEG -- on the whole frame or on a ``(x0, y0, x1, y1)`` region of it.
        A region from :func:`camera_region` gives the whole-frame pixels inside its padding."""
        x0, y0, x1, y1 = region if region is not None else (0, 0, frame.shape[1], frame.shape[0])
        out = apply_optics(camera_colour(frame[y0:y1, x0:x1], cam["colour"]), cam).astype(np.float32)
        if cam.get("sharpen"):
            out = out + float(cam["sharpen"]) * (out - cv2.GaussianBlur(out, (0, 0), CAMERA_SHARPEN[3]))
        out = np.clip(out + noise[y0:y1, x0:x1] + 0.5, 0, 255).astype(np.uint8)
        if cam.get("coring"):
            out = codec_coring(out, float(cam["coring"]))
        if cam.get("codec"):
            out = cv2.GaussianBlur(out, (0, 0), float(cam["codec"]))
        if cam.get("jpeg"):
            ok, buf = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), int(cam["jpeg"])])
            if ok:
                decoded = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if decoded is not None:
                    out = decoded
        return out

    def _render(self, rng: np.random.Generator, frames: Sequence[np.ndarray], crop: tuple[int, int, int, int],
                cam: Mapping[str, Any], debug: bool = False) -> dict[str, Any]:
        """One sample's frames through one camera stage (one noise field, so it cancels between them).

        ``tiles``: the camera-domain crop + squash of every frame (the domain real masks are drawn in).
        ``shown``: the same tiles as the network sees them -- through the product's enhance when the
        camera says so (R1, round 4f: the visible core is measured on these twins).  ``image``: the
        shown tile of ``frames[-1]``.  Only the frame region the crop needs is processed
        (:func:`camera_region`; with the enhance, :func:`enhance_window`: R2, round 4f); with *debug*,
        ``frames``: the whole camera-domain frames.
        """
        h, w = frames[0].shape[:2]
        # sensor noise, spatially correlated over ~2 px as demosaicing and video coding leave it
        half = rng.standard_normal(((h + 1) // 2, (w + 1) // 2, 3), dtype=np.float32) * np.float32(cam["noise"])
        noise = cv2.resize(half, (w, h), interpolation=cv2.INTER_LINEAR)
        x0, y0, x1, y1 = crop
        enh = bool(cam.get("enhance"))
        win = enhance_window(crop, (h, w)) if enh else crop
        rx0, ry0, rx1, ry1 = region = camera_region(win, (h, w))
        cams = [self._camera(f, cam, noise, region) for f in frames]
        tiles = [np.ascontiguousarray(tile_resize(c[y0 - ry0:y1 - ry0, x0 - rx0:x1 - rx0], self.size)) for c in cams]
        if enh:
            wx0, wy0, wx1, wy1 = win
            shown = [np.ascontiguousarray(tile_resize(enhance_crop(c[wy0 - ry0:wy1 - ry0, wx0 - rx0:wx1 - rx0],
                                                                   (wx0, wy0), crop, (h, w)), self.size))
                     for c in cams]
        else:
            shown = tiles
        out: dict[str, Any] = {"tiles": tiles, "shown": shown, "image": shown[-1]}
        if debug:
            out["frames"] = [self._camera(f, cam, noise) for f in frames]
        return out

    def _cver_crop(self, rng: np.random.Generator, scene: Mapping[str, Any], shape: Sequence[int],
                   center: Sequence[float]) -> tuple[int, int, int, int]:
        """The scene's DB-Net region around *center*, moved by up to :data:`CVER_CENTER_JITTER` of its size."""
        side = float(self.size) / scene["upscale"]
        cw, ch = side * math.sqrt(scene["aspect"]), side / math.sqrt(scene["aspect"])
        j = CVER_CENTER_JITTER
        c = (center[0] + rng.uniform(-j, j) * cw, center[1] + rng.uniform(-j, j) * ch)
        return region_for(c, scene["upscale"], scene["aspect"], shape, self.size)

    @staticmethod
    def _negative_center(rng: np.random.Generator, kind: str, box: tuple, shape: Sequence[int]) -> tuple[float, float]:
        """Where a negative's c_ver crop sits, by kind (frame px)."""
        h, w = int(shape[0]), int(shape[1])
        bx, by, bw, bh = box
        if kind == "ground_texture":       # floor near and below the rear
            cx = bx + bw * rng.uniform(-0.3, 1.3)
            cy = by + bh * rng.uniform(0.95, 1.6) if by + bh < h - 4 else by + bh * rng.uniform(0.85, 1.0)
        elif kind == "exhaust_hardware":   # tailpipe, bumper, diffuser
            cx, cy = bx + bw * rng.uniform(0.08, 0.92), by + bh * rng.uniform(0.72, 0.98)
        elif kind == "partial_vehicle":    # the body, cut by the crop or the frame
            cx, cy = bx + bw * rng.uniform(0.0, 1.0), by + bh * rng.uniform(0.15, 0.95)
        elif kind == "plain":              # anywhere in the frame
            cx, cy = w * rng.uniform(0.0, 1.0), h * rng.uniform(0.0, 1.0)
        else:                              # round 3's rear / ground region
            cx, cy = bx + bw * rng.uniform(-0.1, 1.1), by + bh * rng.uniform(0.70, 1.25)
        return float(np.clip(cx, 0, w - 1)), float(np.clip(cy, 0, h - 1))

    # -- positives / negatives -------------------------------------------- #

    def _reject(self, why: str) -> None:
        """Count a rejected positive candidate by reason (``self.rejections``; ``self.last_rejects`` for the
        latest :meth:`sample`)."""
        self.rejections[why] += 1
        self.last_rejects[why] += 1
        return None

    def _target_crop(self, rng: np.random.Generator, scene: Mapping[str, Any], a_eff: np.ndarray,
                     xy: tuple[int, int], origin: Sequence[float], bh: float, shape: Sequence[int],
                     wh: Sequence[float], share: float, visible: np.ndarray | None = None,
                     box: Sequence[float] | None = None) -> tuple[int, int, int, int] | str:
        """Round 4g P3b: a positive's c_ver crop for its drawn tile *share* (:func:`draw_tile_target`), or the
        reason there is none.

        The plume's visible body is where its alpha reaches :data:`CORE_PROXY_REL` x its 99th percentile (at least
        :data:`LABEL_MIN_ALPHA`): the window is placed where that body covers *share* of it (within
        :data:`TILE_SHARE_TOL`, relative; then twice that), at most ``1 -`` :data:`TILE_CLEAN_MIN` of it under the
        plume's faint extent (clean context), and its inner :data:`TILE_ANCHOR_INNER` holds body within
        :data:`PLUME_SOURCE_GAP` source heights of the source (round 4g P3: crops where the plume meets its
        source).  Alpha only -- the colour is solved for the tile afterwards.

        Round 5 (generator 5.0.0, the R-arm root fix of ruling 79): with *visible* (window-sized, the plume's
        visible change at frame scale -- luma change >= :data:`CVER_VISIBLE_LUMA` where alpha >=
        :data:`LABEL_MIN_ALPHA`, its colour known before the crop) the body is that, not the alpha; and with the
        source *box* (frame px, x / y / w / h) nothing inside it anchors the window -- the densest smoke under the
        vehicle, over the under-car shadow and the tyres, changes the image least."""
        h, w = int(shape[0]), int(shape[1])
        x0, y0 = xy
        hh, ww = a_eff.shape
        dense = a_eff >= LABEL_MIN_ALPHA
        if not dense.any():
            return "no_evidence"
        body = np.zeros((h, w), np.float32)
        if visible is not None:
            vis = cv2.morphologyEx((np.asarray(visible, bool) & dense).astype(np.uint8), cv2.MORPH_CLOSE,
                                   cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
            if not vis.any():
                return "no_evidence"
            body[y0:y0 + hh, x0:x0 + ww] = vis
        else:
            thr = max(LABEL_MIN_ALPHA, CORE_PROXY_REL * float(np.percentile(a_eff[dense], 99)))
            body[y0:y0 + hh, x0:x0 + ww] = a_eff >= thr
        faint = np.zeros((h, w), np.float32)
        faint[y0:y0 + hh, x0:x0 + ww] = a_eff >= IGNORE_MIN_ALPHA
        ox, oy = float(origin[0]) - x0, float(origin[1]) - y0
        gy, gx = np.ogrid[0:hh, 0:ww]
        anchor = np.zeros((h, w), np.float32)
        anchor[y0:y0 + hh, x0:x0 + ww] = (body[y0:y0 + hh, x0:x0 + ww] > 0) & (
            (gx - ox) ** 2 + (gy - oy) ** 2 <= (PLUME_SOURCE_GAP * bh) ** 2)
        if box is not None:
            bx_, by_, bw_, bh_ = (float(v) for v in box)
            anchor[max(0, int(math.floor(by_))):max(0, int(math.ceil(by_ + bh_))),
                   max(0, int(math.floor(bx_))):max(0, int(math.ceil(bx_ + bw_)))] = 0.0
        if not anchor.any():
            return "tile_detached"
        share = min(float(share) * TILE_SHARE_GAIN[tile_target_bin(scene["upscale"])], 1.0 - TILE_CLEAN_MIN)
        for tol in (TILE_SHARE_TOL, 2.0 * TILE_SHARE_TOL):
            center = coverage_center(body, wh, False, rng, cover=(share * (1.0 - tol), min(1.0, share * (1.0 + tol))),
                                     footprint=faint, footprint_max=1.0 - TILE_CLEAN_MIN, anchor=anchor,
                                     anchor_inner=TILE_ANCHOR_INNER)
            if center is not None:
                return region_for(center, scene["upscale"], scene["aspect"], shape, self.size)
        return "no_window"

    def _positive(self, rng: np.random.Generator, scene: Mapping[str, Any], u_pol: float, debug: bool,
                  last: bool = False, tile_z: Sequence[float] | None = None,
                  ground_strict: bool | dict[str, int] = False):
        """ONE positive candidate (round 4g, ruling 2), or None (the reason counted by :meth:`_reject`).

        Round 4g P3c: *u_pol* is the slot's polarity draw (:func:`tile_polarity` at the tile's crop upscale); with
        *ground_strict* a plume over ground its polarity does not prefer is re-placed (:func:`ground_preferred`):
        ``True`` / ``False``, or the slot's counter ``{"misses": n}`` (the preference loosens with n; a miss counts).

        A fresh source vehicle of the scene's cell (the slot walk), its plume geometry re-drawn up to
        :data:`GEOMETRY_TRIES` times against the structural rules only (on the body, off the ground,
        oversized, out of the frame; these never look at visibility), then ONE strength draw (coupled to the
        zoom), the polarity, ONE crop, the camera stage and the product's enhance.  The candidate is kept when
        the structural tile rules hold (people, the camera's own vehicle, one plume body from its source --
        dense and visible --, no whole-tile blur: :data:`STRUCT_CTX_MIN`) and its :func:`smoke_features` pass the
        loose floor (:data:`LOOSE_RULE`).  Round 4g P3m (ruling 58): its label is its variant's
        (:func:`variant_label`: R -- the features' core 255, at every upscale since P3n / ruling 67; S -- the S
        core, :func:`s_core`, and at :data:`U_IGNORE` and above the footprint IGNORE) with the rest of the
        footprint and a band IGNORE.  Nothing is ever compared between candidates: :meth:`sample` takes the first
        that passes.  *last* is unused (kept for the call signature).
        """
        bg, frame, veh, box, xf = self._vehicle_frame(rng, scene)
        if scene.get("frame_capped"):
            return self._reject("frame_cap")  # P3h (ruling 21): every frame of the cell is closed by the cap
        h, w = frame.shape[:2]
        mode, cam = scene["mode"], scene["camera"]
        # F1 (round 4c): the source's view decides where its exhaust shows (source_view): under the
        # rear bumper when seen from the rear, under the rear end -- trailing behind -- when seen
        # three-quarter or from the side; stacks (off) only on verified heavy vehicles.
        view = veh.get("view")
        if view not in SOURCE_VIEWS:
            raise ValueError(f"vehicle in {bg['key']} is no plume source (view {view!r})")
        stack = STACK_PLUMES and mode == "cver" and bool(veh.get("heavy")) and rng.random() < STACK_SHARE
        behind = None if (stack or view == "r") else (-1.0 if view == "L" else 1.0)
        # P3m (ruling 60): the frame's side behind a side source hides its plume (SIDE_FRAME_OCCLUDES)
        open_side = behind if (behind is not None and SIDE_FRAME_OCCLUDES) else None
        rear = view == "r" and not stack
        # P3h (ruling 22): a rear / rear three-quarter source's plume may overlap the lower body (BODY_LINE_NEAR)
        body_line = source_body_line(view, veh.get("view_label"), stack)
        # Round 5 (generator 5.0.0): a real plume from the library -- its own alpha and colour (relit), no strength
        lib = self._plumes is not None and not stack

        def draw_origin(b: Sequence[float], r: np.random.Generator) -> tuple[float, float]:
            return stack_origin(b, r) if stack else view_origin(view, b, r)
        # annotations are in the background's pixels: into the frame (zoom window, upsampling)
        ox, oy, sc = xf
        others = [[(o[0] - ox) * sc, (o[1] - oy) * sc, o[2] * sc, o[3] * sc] for o in bg.get("all_boxes", ())]
        people = [[(q[0] - ox) * sc, (q[1] - oy) * sc, q[2] * sc, q[3] * sc] for q in bg.get("people", ())]
        ego_line = float(bg.get("ego_line", 1.0))
        ego_y = (ego_line * float(bg["shape"][0]) - oy) * sc if ego_line < 1.0 else None
        if ego_y is not None and ego_y >= h:
            ego_y = None  # the camera's own vehicle is outside the zoom window
        meta: dict[str, Any] = {"label": "positive", "negative_kind": None, "background": bg["key"],
                                "background_dataset": bg["dataset"], "background_group": bg["group"],
                                "vehicle_type": veh["vehicle_type"],
                                "box": [round(v, 1) for v in box], "frame_shape": [h, w], "stack": stack,
                                "source_view": view,
                                "box_share": round(box[2] * box[3] / float(h * w), 5),
                                "box_share_target": scene["box_share_target"], "camera": dict(cam),
                                "zoom": scene.get("zoom", 1.0), "window": scene.get("window"),
                                "vehicle_draw": int(scene.get("draws", 0))}
        if ego_y is not None and box[1] + box[3] > ego_y + 0.02 * h:
            return self._reject("ego_source")  # the camera's own vehicle (or one cut by it): never a source
        bx, by, bw, bh = box
        if ego_y is None and bg["dataset"] in ONBOARD_VIDEO_DATASETS and (stack or plume_geometry() == "fitted"):
            # Round 4f (G5): an on-board frame with no ego line found -- guard the hood / dashboard band.  Round 4g
            # P3k (ruling 38): not in the "occluded" geometry -- the by-eye hood review (HOOD_REVIEW_FILE: every
            # source group; a group it does not list has no hood, dashboard, handlebars or overlay in view) found
            # nothing there to hide the smoke, and the band is no hood to cut it at
            band_y = ((1.0 - ONBOARD_HOOD_BAND) * float(bg["shape"][0]) - oy) * sc
            ego_y = max(band_y, by + (1.0 + ONBOARD_BELOW_MAX) * bh)
            meta["hood_guard"] = round(ego_y, 1)
        ego_crop_y = ego_y  # the line no c_ver tile may reach past (EGO_CROP_SLACK)
        # Round 4g P3k (ruling 38): in the "occluded" geometry the line is the camera's hood, which hides the plume
        # behind it (hood: _place_sim hides what lies below, here again after the blur) -- no clearance kept above it
        hood = ego_y if (not stack and plume_geometry() == "occluded") else None
        if ego_y is not None and hood is None:
            ego_y = ego_y - EGO_CLEARANCE * h  # round 4g P3e: the faint plume keeps clear of the line
        # Round 4g P3b: the tile's target first -- from the real regions of its crop upscale's bin, the contrast of
        # the visible smoke against the ring around it in the tile and its share of the tile (draw_tile_target);
        # the ROI tile's crop is fixed by the box, so it is drawn first too.  Round 4g P3e: before the cast shadow,
        # whose draw depends on the tile's polarity (POSITIVE_ON_SHADOW_FRACTION)
        roi_crop = None if mode == "cver" else jittered_exhaust_roi(box, (h, w), rng)
        t_up = (float(scene["upscale"]) if roi_crop is None
                else crop_upscale(roi_crop[2] - roi_crop[0], roi_crop[3] - roi_crop[1], self.size))
        shadow = None
        if (CAST_SHADOWS and not stack and rng.random() < POSITIVE_ON_SHADOW_FRACTION
                and tile_polarity(u_pol, t_up) == "light"):
            shadow, params = self._cast_shadow(rng, frame, box, positive=True)
            meta.update(on_cast_shadow=True, **{f"shadow_{k}": v for k, v in params.items()})
        before = frame  # the scene without smoke (shadow included); never modified below
        ground = ground_mask(before, box, [o for o in others if _iou(o, box) < 0.5])
        allowed = ground.copy()
        allowed[max(0, int(by)):max(0, int(math.ceil(by + bh))), max(0, int(bx)):max(0, int(math.ceil(bx + bw)))] = True
        area_max = None if stack else plume_room(ground, box, behind)
        below_room = max(0.0, h - (by + bh)) / max(bh, 1.0)  # frame rows below the source, x its height
        if area_max is not None and area_max < PLUME_AREA_RANGE[0]:
            return self._reject("no_room")  # no ground beside / below the source for even the smallest plume

        def off_ground(a_e: np.ndarray, xy: tuple[int, int], slack: float = 1.0, allow: np.ndarray = allowed) -> bool:
            d = a_e >= LABEL_MIN_ALPHA
            nd = int(d.sum())
            win = allow[xy[1]:xy[1] + a_e.shape[0], xy[0]:xy[0] + a_e.shape[1]]
            return nd > 0 and int((d & ~win).sum()) > slack * GROUND_OFF_MAX * nd

        def geometry_precheck(a_pre: np.ndarray, xy: tuple[int, int]) -> str | None:
            # D7 (round 4d): the rules the turbulence hardly changes, on the pre-turbulence dense matte
            # (>= PRECHECK_DENSE of its peak), with PRECHECK_SLACK.
            proxy = (a_pre >= PRECHECK_DENSE * max(float(a_pre.max()), 1e-6)).astype(np.float32)
            why = placement_problem(proxy, xy, box, stack=stack, others=others, ego_y=ego_y, frame_hw=(h, w),
                                    slack=PRECHECK_SLACK, rear=rear, body_line=body_line, open_side=open_side)
            if why is None and off_ground(proxy, xy, slack=PRECHECK_SLACK):
                why = "off_ground"
            return None if why is None else "pre_" + why
        # R2 (round 4f): the same rules first on a low-resolution render (LOWRES_BOX_PX)
        s_low = min(1.0, LOWRES_BOX_PX / max(1.0, min(bw, bh)))
        cap_now = [0.0]
        lowres = None
        if s_low < 0.7:
            box_l = (bx * s_low, by * s_low, bw * s_low, bh * s_low)
            others_l = [[v * s_low for v in o] for o in others]
            hw_l = (max(2, int(round(h * s_low))), max(2, int(round(w * s_low))))
            allowed_l = cv2.resize(allowed.astype(np.uint8), (hw_l[1], hw_l[0]),
                                   interpolation=cv2.INTER_NEAREST).astype(bool)
            ego_l = None if ego_y is None else ego_y * s_low

            def low_check(a_l: np.ndarray, xy_l: tuple[int, int]) -> str | None:
                peak = max(float(a_l.max()), 1e-6)
                if mask_share_in_box(a_l >= 0.1 * peak, xy_l, box_l) > cap_now[0] + INSIDE_PRECHECK_MARGIN:
                    return "low_inside_box"
                proxy = (a_l >= PRECHECK_DENSE * peak).astype(np.float32)
                why = placement_problem(proxy, xy_l, box_l, stack=stack, others=others_l, ego_y=ego_l,
                                        frame_hw=hw_l, slack=PRECHECK_SLACK, rear=rear, body_line=body_line,
                                        open_side=open_side)
                if why is None and off_ground(proxy, xy_l, slack=PRECHECK_SLACK, allow=allowed_l):
                    why = "off_ground"
                return None if why is None else "low_" + why
            lowres = (s_low, low_check)
        tgt = draw_tile_target(rng, t_up, tile_z, dark=tile_polarity(u_pol, t_up) == "dark")
        # R1 (round 4f): strength coupled to zoom (Gaussian copula on the crop upscale's rank) and (P3b) to the
        # tile's contrast target -- ONE draw
        z_up = upscale_rank(scene["upscale"]) if mode == "cver" else 0.0
        rho = ZOOM_DENSITY_RHO if mode == "cver" else 0.0
        side = float(self.size) / scene["upscale"]
        wh = (side * math.sqrt(scene["aspect"]), side / math.sqrt(scene["aspect"]))
        z1 = (STRENGTH_BASE + rho * z_up + TILE_DENSITY_RHO * tgt["z"]
              + math.sqrt(max(0.0, 1.0 - rho * rho - TILE_DENSITY_RHO ** 2)) * float(rng.standard_normal()))
        zs = (-ZOOM_SOFTEN_RHO * z_up + math.sqrt(1.0 - ZOOM_SOFTEN_RHO ** 2) * float(rng.standard_normal())
              if mode == "cver" else float(rng.standard_normal()))
        q95 = _quantile_at(_normal_cdf(z1), ALPHA_P95_QUANTILES)
        cap = float(rng.uniform(*INSIDE_BOX_CAP))
        if behind is not None:
            cap = min(cap, REAR_END_INSIDE_MAX)
        elif not stack and below_room < INSIDE_CLOSE[0]:
            cap += INSIDE_CLOSE[1] * (1.0 - below_room / INSIDE_CLOSE[0])
        cap = max(cap, 0.25 if stack else 0.0)
        cap_now[0] = cap
        placed_ok = None
        for geo in range(GEOMETRY_TRIES):
            origin = draw_origin(box, rng)
            if shadow is not None:
                for _ in range(40):  # emit from inside the shadow, still inside the source zone
                    cand = draw_origin(box, rng)
                    cx, cy = int(np.clip(cand[0], 0, w - 1)), int(np.clip(cand[1], 0, h - 1))
                    if shadow[cy, cx] > 0.45:
                        origin = cand
                        break
            placed = self._place(rng, before, box, origin, stack, q95, soften=False, behind=behind,
                                 area_max=area_max, inside_max=cap + INSIDE_PRECHECK_MARGIN,
                                 precheck=geometry_precheck, lowres=lowres, bottom=ego_y,
                                 light=tile_polarity(u_pol, t_up) == "light", hood=hood,
                                 vehicle_type=veh["vehicle_type"])
            if isinstance(placed, str):
                self.rejections["geo:" + placed] += 1  # the plume would lie on the vehicle: re-place it
                continue
            if placed is None:
                self.rejections["geo:place"] += 1
                continue
            a0, c, (x0, y0), el, info = placed
            if lib:
                origin = info.pop("origin")  # the element's exhaust anchor: the tailpipe point
            hh, ww = a0.shape
            a_eff = a0 if lib else depth_alpha(a0, depth_scale(a0, q95))
            dense = a_eff >= LABEL_MIN_ALPHA
            n_dense = int(dense.sum())
            if n_dense < 20:
                self.rejections["geo:thin"] += 1
                continue
            ix0, ix1 = int(np.clip(round(bx) - x0, 0, ww)), int(np.clip(round(bx + bw) - x0, 0, ww))
            iy0, iy1 = int(np.clip(round(by) - y0, 0, hh)), int(np.clip(round(by + bh) - y0, 0, hh))
            inside = float(dense[iy0:iy1, ix0:ix1].sum()) / n_dense
            if inside > cap:
                self.rejections["geo:inside_box"] += 1
                continue
            problem = placement_problem(a_eff, (x0, y0), box, stack=stack, others=others, frame_hw=(h, w),
                                        rear=rear, body_line=body_line, open_side=open_side)
            if problem is None and off_ground(a_eff, (x0, y0)):
                problem = "off_ground"  # W2: over a hillside, vegetation, sky or a building
            if problem is not None:
                self.rejections["geo:" + problem] += 1
                continue
            placed_ok = (origin, a0, c, (x0, y0), el, info, inside, geo + 1)
            break
        if placed_ok is None:
            return self._reject("geometry")  # the vehicle keeps rejecting every plume geometry
        origin, a0, c, (x0, y0), el, info, inside, geo_tries = placed_ok
        hh, ww = a0.shape
        if not lib:
            warp = info.pop("warp")
            c = render_colour(warp.pop("colour"), warp)
        info["bg_sigma"] = estimate_blur_sigma(luma(before[y0:y0 + hh, x0:x0 + ww]))
        a, c_s = self._soften(rng, before, a0, c, (x0, y0), info, u_soft=_normal_cdf(zs), edge=not lib)
        a = occlude_below(a, y0, hood)  # P3k: the blur never carries the plume past the hood's edge
        crisp = info.pop("crisp", None)
        k_depth = 1.0 if lib else depth_scale(a, q95)
        if lib:
            a_eff = np.clip(a, 0.0, 1.0).astype(np.float32)  # round 5: the real plume's own alpha
        elif not stack and "cone" not in info:
            # Round 4g P3i (ruling 27): the faint wings ramped out over a fixed width in frame px (SIM_EDGE_RAMP_PX)
            # -- never the tile's (4.3.x: EDGE_RAMP_TILE_PX / the crop's upscale, an edge that knew the zoom)
            a_eff = edge_ramp(depth_alpha(a, k_depth), SIM_EDGE_RAMP_PX, SIM_RAMP_REL)
        else:
            # Round 4g P3b: the plume ends at an edge -- its faint wings ramped out over EDGE_RAMP_TILE_PX at the tile
            ramp_px = max(EDGE_RAMP_MIN_PX, EDGE_RAMP_TILE_PX / max(t_up, 1e-3))
            crisp_px = max(EDGE_RAMP_CRISP_PX[0], EDGE_RAMP_CRISP_PX[1] / max(t_up, 1e-3))
            if not stack and "cone" in info:  # P3g: an envelope fades over a share of its own thickness
                ramp_px = max(ramp_px, ENVELOPE_RAMP_SIGMA * float(info["cone"]["sigma_px"]))
            # P3h (ruling 20): where the outline is crisp the ramp is the tile's (a few frame px)
            a_eff = edge_ramp(depth_alpha(a, k_depth), ramp_px, CORE_PROXY_REL if stack else ENVELOPE_RAMP_REL,
                              crisp=crisp, crisp_width=crisp_px)

        def plume_problem(a_now: np.ndarray) -> str | None:
            why_ = placement_problem(a_now, (x0, y0), box, stack=stack, others=others, people=people,
                                     ego_y=ego_y, frame_hw=(h, w), rear=rear, body_line=body_line,
                                     open_side=open_side)
            if why_ is None and off_ground(a_now, (x0, y0)):
                why_ = "off_ground"
            if why_ is None and not stack:
                why_ = plume_body_problem(a_now, (x0, y0), origin, box)
            return why_
        problem = plume_problem(a_eff)
        if problem is not None:
            return self._reject(problem)  # F1 / G5: a person, the camera's own car, fragments, a ribbon
        info.update(inside_box=round(inside, 3), body_overlap=round(body_overlap(a, (x0, y0), box), 3))
        scatter = float(rng.uniform(*SCATTER_SIGMA)) * h / float(FRAME_MIN_H)
        # Round 4g P3i (ruling 27): the smoke's light is the scene's (ambient_light), its colour draws from a seed
        # drawn before the crop -- which crop the tile takes never changes the plume's structure or colour draws
        ambient = None if stack else ambient_light(before)
        colour_seed = int(rng.integers(2 ** 62))
        lib_vis = lib_col = lib_after = lib_lit = None
        if lib:
            # Round 5 (the R-arm root fix, ruling 79): the colour at frame scale first -- the element's own, relit --
            # so the window can be placed on the plume's VISIBLE body (CVER_VISIBLE_LUMA), not on its alpha
            lib_col, lib_lit = self._library_colour(before, a_eff, c_s, (x0, y0), el, ambient)
            lib_after = scatter_composite(before, a_eff, lib_col, (x0, y0), scatter)
            lib_vis = ((np.abs(luma(lib_after) - luma(before[y0:y0 + hh, x0:x0 + ww])) >= CVER_VISIBLE_LUMA)
                       & (a_eff >= LABEL_MIN_ALPHA))
        # Round 4g P3b: the tile before the colour -- a c_ver crop where the plume's visible body covers the drawn
        # share (alpha only), clean context kept, the source end in it (_target_crop) -- then the colour solved
        # for the drawn contrast inside that tile, the plume made denser when the colour cannot reach it
        if mode == "cver":
            crop = self._target_crop(rng, scene, a_eff, (x0, y0), origin, bh, (h, w), wh, tgt["share"],
                                     visible=lib_vis, box=box if lib else None)
            if isinstance(crop, str):
                return self._reject(crop)
            if ego_crop_y is not None and (0.5 * (crop[1] + crop[3]) > ego_crop_y
                                           or crop[3] > ego_crop_y + EGO_CROP_SLACK * (crop[3] - crop[1])):
                return self._reject("ego_crop")  # a tile of (or reaching into) the camera's own vehicle
        else:
            crop = roi_crop
        a_base = a_eff
        dl_abs = tgt["dl"] / (ENHANCE_CONTRAST_GAIN if cam.get("enhance") else 1.0)  # solved before the enhance
        state = rng.bit_generator.state
        steps, flipped, thins = 0, False, 0
        # Round 4g P3c (ruling 8): the polarity is the slot's draw at the tile's bin (TILE_LIGHT_SHARE), never the
        # ground's and never flipped; the ground is a placement preference (ground_preferred)
        pol_force = tile_polarity(u_pol, t_up)
        ground_count = ground_strict if isinstance(ground_strict, dict) else ({"misses": 0} if ground_strict else None)
        ground_misses = None if ground_count is None else int(ground_count.get("misses", 0))
        while lib:
            # Round 5: nothing solved -- the real plume's relit colour, measured (polarity, ring, ground)
            cinfo = self._library_measure(before, a_eff, lib_col, lib_after, (x0, y0), crop, cam["colour"],
                                          str(lib_lit["polarity"]), scatter, t_up, ground_misses, dl_abs, lib_lit,
                                          ambient)
            if cinfo.get("ground_gap") is not None:
                if ground_count is not None:
                    ground_count["misses"] = ground_count.get("misses", 0) + 1
                return self._reject("tile_ground")  # not its preferred ground yet: re-placed
            col, a_col = lib_col, a_eff
            break
        while not lib:
            rng.bit_generator.state = state  # every solve draws the same chroma offsets
            col, a_col, cinfo = self._colour(rng, before, a_eff, c_s, (x0, y0), pol_force, cam["colour"],
                                             u_contrast=tgt["u"], scatter=scatter,
                                             tile=crop, target_rel=tgt["rel"], target_abs=dl_abs,
                                             ground_up=t_up, ground_misses=ground_misses, ambient=ambient,
                                             colour_rng=np.random.default_rng(colour_seed))
            if cinfo.get("ground_gap") is not None:
                if ground_count is not None:
                    ground_count["misses"] = ground_count.get("misses", 0) + 1
                return self._reject("tile_ground")  # not its preferred ground yet: re-placed
            reach = cinfo.get("tile_reached")
            if reach is None:
                break
            if (reach > ALBEDO_OVERSHOOT and thins < ALBEDO_THIN_STEPS
                    and (cinfo.get("ambient") or {}).get("bound") == "lo"):
                # P3j (ruling 33): the albedo is at its faint end (the lightest soot, the dimmest mist) and the tile
                # still overshoots its drawn contrast: less smoke -- the optical depth x the target / the reached
                f = float(np.clip(1.0 / reach, 0.25, 0.95))
                a_base = (1.0 - (1.0 - np.clip(a_col, 0.0, 0.999)) ** f).astype(np.float32)
                a_eff = a_base
                k_depth *= f
                thins += 1
                continue
            if reach >= 0.95:
                break
            p95 = float(np.percentile(a_eff[a_eff >= LABEL_MIN_ALPHA], 95))
            if cinfo["polarity"] == "dark" and steps < STRENGTH_STEPS and p95 < STRENGTH_P95_MAX - 1e-3:
                f = min(STRENGTH_DEPTH_STEP, math.log(1.0 - STRENGTH_P95_MAX) / math.log(max(1e-6, 1.0 - p95)))
                a_base = (1.0 - (1.0 - a_base) ** f).astype(np.float32)  # the optical depth x f
                a_eff = a_base
                k_depth *= f
                steps += 1
                continue
            break
        if steps or thins:
            problem = plume_problem(a_eff)
            if problem is not None:  # the denser (thinner) plume breaks a placement rule
                return self._reject(("dense_" if steps else "thin_") + problem)
        a_eff = a_col
        if cinfo.get("tile_reached") is not None and cinfo["tile_reached"] < TILE_REACH_MIN:
            return self._reject("tile_contrast")  # the drawn tile contrast is out of reach at this density
        polarity = cinfo["polarity"]
        got_dl = cinfo["plume_lab_solved"][0] - cinfo["ring_lab"][0]
        if got_dl > -POLARITY_MIN_DL if polarity == "dark" else got_dl < POLARITY_MIN_DL:
            return self._reject("polarity")  # C4: no smoke colour reads darker (brighter) than its ring here
        alpha = np.zeros((h, w), np.float32)
        alpha[y0:y0 + hh, x0:x0 + ww] = a_eff
        after = before.copy()
        after[y0:y0 + hh, x0:x0 + ww] = scatter_composite(before, a_eff, col, (x0, y0), scatter)
        if not stack:
            problem = visible_body_problem(before[y0:y0 + hh, x0:x0 + ww], after[y0:y0 + hh, x0:x0 + ww], a_eff,
                                           (x0, y0), origin, box)
            if problem is not None:
                return self._reject(problem)  # G5: the plume as seen is a blob, pieces, or away from its source
        a_frame = apply_optics(alpha, cam)
        cx0, cy0, cx1, cy1 = crop
        a_tile = tile_resize(a_frame[cy0:cy1, cx0:cx1], self.size)
        scene_frame = after
        distractor = CAST_SHADOWS and rng.random() < POSITIVE_DISTRACTOR_FRACTION  # P3l: no synthetic shadow
        if distractor:
            scene_frame = after.copy()
            kk = max(3, int(round(9 * (cx1 - cx0) / self.size)) | 1)
            sup = cv2.dilate((alpha > 0.03).astype(np.float32), np.ones((kk, kk), np.uint8))
            sup = np.clip(cv2.GaussianBlur(sup, (0, 0), max(2.0, kk / 2.0)) * 1.6, 0.0, 1.0)
            # Round 4e (E3): no dust distractor -- an unlabelled haze beside the plume is smoke (G4); round 4g
            # P3e: no ellipse either (RETIRED_NEGATIVE_KINDS)
            self._cast_shadow(rng, scene_frame, box, positive=False, suppress=sup)
            meta["distractor"] = "cast_shadow"
        # Ruling 3: the features are measured on the scene with and without the smoke through the *same*
        # camera stage (one noise field, so it cancels) and the product's enhance: what the network sees.
        # Distractors are kept off the plume and out of both twins.
        frames = [before, after] + ([scene_frame] if distractor else [])
        rendered = self._render(rng, frames, crop, cam, debug)
        feats, core = smoke_features(rendered["shown"][0], rendered["shown"][1], a_tile)
        if feats["ctx_share"] < STRUCT_CTX_MIN:
            return self._reject("whole_tile")  # structural: a positive is never a whole-tile blur
        # generator context (categorical as strings): the acceptance rule may use any of it
        crop_up = crop_upscale(cx1 - cx0, cy1 - cy0, self.size)
        src_tx = (origin[0] - cx0) * self.size / float(cx1 - cx0)
        src_ty = (origin[1] - cy0) * self.size / float(cy1 - cy0)
        if core.any():
            ys, xs = np.nonzero(core)
            dist_px = float(np.min(np.hypot(xs - src_tx, ys - src_ty)))
        else:
            dist_px = float("nan")
        bh_tile = bh * self.size / float(cy1 - cy0)
        feats.update(
            crop_upscale=float(crop_up), box_over_frame=float(box[2] * box[3] / float(h * w)), zoom=float(scene.get("zoom", 1.0)),
            tile_mode=mode, enhanced=float(bool(cam.get("enhance"))), cam_defocus=float(cam.get("defocus") or 0.0),
            cam_motion=float((cam.get("motion") or [0])[0]), cam_jpeg=float(cam.get("jpeg") or 0),
            cam_noise=float(cam.get("noise") or 0.0), cam_codec=float(cam.get("codec") or 0.0),
            element_dataset=str(el["dataset"]), element_kind=str(el.get("kind")), colour_class=str(polarity),
            strength_q95=float(q95), strength_z1=float(z1), depth_scale=float(k_depth),
            core_src_dist_px=dist_px, core_src_dist_bh=dist_px / max(bh_tile, 1e-6),
            source_in_tile=float(0 <= src_tx < self.size and 0 <= src_ty < self.size),
            source_view=str(view), vehicle_type=str(veh["vehicle_type"]),
            drift_deg=float(info.get("drift_deg", 0.0)), plume_area_target=float(info.get("plume_area_target", 0.0)),
            inside_box=float(inside), peak_alpha=float(a_frame.max()), distractor=float(distractor),
            on_shadow=float(shadow is not None), ring_l=float(cinfo["ring_lab"][0]),
            target_dl=float(cinfo["target_d_lab"][0]), light_thin=float(cinfo.get("light_thin", 1.0)))
        # Round 4g P3b: the tile as the real regions are measured (its core against the ring around it), the
        # target it was drawn for, and how the core meets clean background (the boundary rule)
        t_de, t_dl = tile_contrast(rendered["image"], core)
        lab_tw = [cv2.cvtColor(t_.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab) for t_ in rendered["shown"][:2]]
        bstats = boundary_stats(core, a_tile, np.linalg.norm(lab_tw[1] - lab_tw[0], axis=2))
        feats.update(tile_de=t_de, tile_dl=t_dl, tile_target_rel=float(tgt["rel"]), tile_target_abs=float(dl_abs), tile_target_share=float(tgt["share"]),
                     tile_bin=float(tgt["bin"]),
                     # round 5: a real plume is not solved for the drawn contrast -- its measured tile |dL*| over it
                     tile_reached=float(cinfo["tile_reached"] if cinfo.get("tile_reached") is not None
                                        else (abs(t_dl) / max(dl_abs, 1e-6) if lib and math.isfinite(t_dl)
                                              else "nan")),
                     strength_steps=float(steps), albedo_thins=float(thins), polarity_flipped=float(flipped),
                     boundary_clean=bstats["clean"],
                     boundary_len=bstats["length"], ground_l=float(cinfo.get("ground_l", float("nan"))),
                     ground_match=float(bool(cinfo.get("ground_match"))),
                     ground_misses=float(ground_misses if ground_misses is not None else -1))
        if mode == "cver" and core.any() and not (feats["core_src_dist_bh"] <= TILE_SOURCE_GAP):
            return self._reject("tile_detached")  # round 4g P3 (G5 far_from_source): structural (no core: the rule)
        if mode == "cver" and core.any() and (bstats["clean"] < BOUNDARY_CLEAN_MIN
                                              or bstats["length"] < BOUNDARY_LEN_MIN):
            return self._reject("no_boundary")  # P3b: a core in a uniform veil, no edge against clean ground
        why = self.floor_rule.why(feats)
        if why is not None:
            return self._reject("floor:" + why)  # the loose floor (LOOSE_RULE): part of the structural pass
        # Round 4g P3m (ruling 58): a structural pass is the positive; its label is its variant's.  Both variants' cores
        # are recorded (the S core: tile px per background px for its recognition area -- the crop's upscale times
        # the zoom window's / small frame's upsampling)
        s_mask, s_info = s_core(rendered["shown"][0], rendered["shown"][1], core, crop_up * float(xf[2]))
        # P3n (ruling 67): both arms' labels of this one render; the generator's own variant is the returned mask
        arms = {v_: variant_label(core, s_mask, a_tile, v_, crop_up) for v_ in LABEL_VARIANTS}
        mask, label_mode = arms[self.label_variant]
        foot_n = max(float(feats["foot_share"]), 1e-9)
        feats.update(label_variant=self.label_variant, label_mode=label_mode,
                     s_core_over_foot=float(s_info["s_core_share"] / foot_n) if feats["foot_share"] > 0 else 0.0,
                     **{k_: float(v_) for k_, v_ in s_info.items()})
        image = rendered["image"]
        meta.update(label_variant=self.label_variant, label_mode=label_mode,
                    label_modes={v_: m_ for v_, (_k, m_) in arms.items()},
                    s_core_area=round(float(s_info["s_core_share"]), 5))
        if self.dual_labels:
            meta["arm_masks"] = {v_: k_ for v_, (k_, _m) in arms.items()}
        meta.update(tile_mode=mode, crop=[int(v) for v in crop], origin=[round(v, 1) for v in origin],
                    element=el["key"], element_dataset=el["dataset"], element_kind=el["kind"],
                    alpha_p95_target=round(q95, 4), depth_scale=round(k_depth, 4),
                    weak=False, enhanced=bool(cam.get("enhance")), colour_kind=polarity, geometry_tries=geo_tries,
                    crop_kind="target" if mode == "cver" else "roi", strength_steps=steps, albedo_thins=thins,
                    polarity_flipped=flipped,
                    ground_misses=ground_misses,
                    tile_target={k_: round(float(v_), 4) for k_, v_ in tgt.items()},
                    visible_area=round(float(core.mean()), 5),
                    visibility={k_: round(float(feats[k_]), 4) for k_ in
                                ("ctx_share", "core_share", "n_p50", "n_p90", "diff_contrast", "diff_struct",
                                 "diff_edge", "alpha_struct")},
                    features=feats,
                    crop_upscale=round(crop_up, 3), plume_density=None if stack else PLUME_DENSITY,
                    peak_alpha=round(float(a_frame.max()), 3), zoom_rank=round(z_up, 3),
                    **info, **cinfo)
        if not distractor:
            meta.pop("distractor", None)
        if debug:
            meta["debug"] = {"before": rendered["tiles"][0], "after": rendered["tiles"][1], "effect": a_tile,
                             "c3": core, "s_core": s_mask, "shown_before": rendered["shown"][0],
                             "shown_after": rendered["shown"][1]}
            fr = rendered["frames"]
            meta["debug_frame"] = {"cam_before": fr[0], "cam_after": fr[1], "cam_final": fr[-1], "alpha": a_frame}
        return image, mask, meta

    def _negative(self, rng: np.random.Generator, kind: str, scene: Mapping[str, Any], debug: bool,
                  last: bool = False):
        pick = self._mined_pick(rng, scene) if kind == "mined_dbnet" else None
        bg, frame, veh, box, xf = self._vehicle_frame(rng, scene, pick=pick)
        zoom = (scene.get("zoom", 1.0), scene.get("window"))
        mode, cam = scene["mode"], scene["camera"]
        if kind == "mined_real" and rng.random() < 0.45:
            # v2's "shadow_rich" mining: of a few real candidates keep the one most like a shadow on a bright surface.
            best = (S.BackgroundBank._shadow_score(self._roi_tile(frame, box)), bg, frame, veh, box, zoom)
            for _ in range(3):
                cand = self._vehicle_frame(rng, scene)
                sc = S.BackgroundBank._shadow_score(self._roi_tile(cand[1], cand[3]))
                if sc > best[0]:
                    best = (sc, *cand[:4], (scene.get("zoom", 1.0), scene.get("window")))
            _, bg, frame, veh, box, zoom = best
        h, w = frame.shape[:2]
        meta: dict[str, Any] = {"label": "negative", "negative_kind": kind, "background": bg["key"],
                                "background_dataset": bg["dataset"], "vehicle_type": veh["vehicle_type"],
                                "box": [round(v, 1) for v in box], "frame_shape": [h, w],
                                "box_share": round(box[2] * box[3] / float(h * w), 5),
                                "box_share_target": scene["box_share_target"], "camera": dict(cam),
                                "zoom": zoom[0], "window": zoom[1]}
        before = frame.copy() if debug else None
        effect = None
        if kind == "cast_shadow":
            effect, params = self._cast_shadow(rng, frame, box, positive=False)
            meta.update({f"shadow_{k}": v for k, v in params.items()})
        elif kind == "shadow":
            effect = self._ellipse_shadow(rng, frame, box)
        elif kind == "dust":
            effect = self._dust(rng, frame, box)
        elif kind == "paste_control":
            effect = self._paste_control(rng, frame, box, meta)
            if effect is None:
                if not last:
                    return None
                # The last attempt always yields a negative (the round-3 crash, sample 11373 / epoch 26, was a
                # last attempt whose placement failed): the real scene, without the pasted shape.
                meta["paste_variant"] = "none_placed"
        mined = self._mined_crop(pick, xf, frame.shape, scene["upscale"]) if pick is not None and mode == "cver" else None
        if kind == "mined_dbnet":
            # D6: around a real DB-Net proposal (c_ver); in ROI mode the ROI of a vehicle DB-Net fired at
            meta["mined"] = "region" if mined is not None else ("roi" if pick is not None and mode == "roi"
                                                                 else "no_candidate")
            if meta["mined"] == "no_candidate" and not last:
                return None  # redrawn (another mined vehicle); the last attempt cuts the rear region
            if mined is not None:
                meta.update(mined[1])
        if mined is not None:
            # Centred on the proposal, cut with the scene's own c_ver geometry (upscale, aspect, jitter), as
            # every other tile (C6): cut as proposed, its crop sizes / shapes set the kind apart (G8 0.607).
            px0, py0, px1, py1 = mined[0]
            crop = self._cver_crop(rng, scene, frame.shape, (0.5 * (px0 + px1), 0.5 * (py0 + py1)))
        elif mode == "cver":
            center = (evidence_center(effect, rng, CVER_EVIDENCE_POWER, CVER_EVIDENCE_FLOOR)
                      if effect is not None and float(effect.max()) > 0.05 else None)
            if center is None:
                center = self._negative_center(rng, kind, box, frame.shape)
            crop = self._cver_crop(rng, scene, frame.shape, center)
            dusty = kind == "dust" or meta.get("paste_variant") == "dust_shape"
            if dusty and effect is not None and float(effect.max()) > 0.0:
                cloud = effect >= DUST_VISIBLE * float(effect.max())
                x0_, y0_, x1_, y1_ = crop
                if float(cloud[y0_:y1_, x0_:x1_].mean()) > DUST_TILE_MAX:  # W7: never a tile of haze
                    side = float(self.size) / scene["upscale"]
                    wh = (side * math.sqrt(scene["aspect"]), side / math.sqrt(scene["aspect"]))
                    edge = coverage_center(cloud.astype(np.float32), wh, False, rng)
                    if edge is None:
                        edge = self._negative_center(rng, "plain", box, frame.shape)
                    crop = region_for(edge, scene["upscale"], scene["aspect"], frame.shape, self.size)
                    if float(cloud[crop[1]:crop[3], crop[0]:crop[2]].mean()) > DUST_TILE_MAX:
                        meta["dust_off_tile"] = True
                        crop = self._cver_crop(rng, scene, frame.shape,
                                               self._negative_center(rng, "plain", box, frame.shape))
        else:
            crop = jittered_exhaust_roi(box, frame.shape, rng)
        rendered = self._render(rng, ([before] if debug else []) + [frame], crop, cam, debug)
        image = rendered["image"]
        mask = np.zeros((self.size, self.size), np.uint8)
        if self.dual_labels:  # P3n (ruling 67): a negative is all background in both arms
            meta["arm_masks"] = {v_: np.zeros_like(mask) for v_ in LABEL_VARIANTS}
        x0, y0, x1, y1 = crop
        meta.update(tile_mode=mode, crop=[int(v) for v in crop], enhanced=bool(cam.get("enhance")),
                    crop_upscale=round(crop_upscale(x1 - x0, y1 - y0, self.size), 3))
        if debug:
            fr = rendered["frames"]
            meta["debug"] = {"before": rendered["tiles"][0], "after": rendered["tiles"][-1],
                             "effect": tile_resize(effect[y0:y1, x0:x1], self.size) if effect is not None else None}
            meta["debug_frame"] = {"cam_before": fr[0], "cam_after": fr[-1], "cam_final": fr[-1], "alpha": None}
        return image, mask, meta

    @staticmethod
    def _roi_tile(frame: np.ndarray, box: tuple) -> np.ndarray:
        x0, y0, x1, y1 = effect_canvas(box, frame.shape, grow=0.0)
        return tile_resize(frame[y0:y1, x0:x1], 128)

    def _ground_shape(self, rng: np.random.Generator, frame: np.ndarray, box: tuple,
                      ) -> tuple[np.ndarray, tuple[int, int]] | None:
        """A paste-control shape (W7): a soft, flat, irregular polygon -- the outline of a pole's, a
        sign's or a tree's shadow, a road repair or a wet patch -- lying on the ground beside the
        vehicle (:data:`GROUND_SHAPE_SIZE`), never under its rear bumper and never smoke-shaped.
        Returns ``(field 0-1, (x0, y0))`` or ``None`` when no spot beside the vehicle is in frame."""
        h, w = frame.shape[:2]
        bx, by, bw, bh = box
        sw = bw * float(rng.uniform(*GROUND_SHAPE_SIZE[0]))
        sh = bh * float(rng.uniform(*GROUND_SHAPE_SIZE[1]))
        room = {-1.0: bx, 1.0: w - (bx + bw)}
        side = 1.0 if rng.random() < 0.5 else -1.0
        if room[side] < 0.6 * sw and room[-side] > room[side]:
            side = -side
        gap = bw * float(rng.uniform(*GROUND_SHAPE_GAP))
        cx = (bx - gap - 0.5 * sw) if side < 0 else (bx + bw + gap + 0.5 * sw)
        cy = by + bh * float(rng.uniform(*GROUND_SHAPE_LEVEL))
        x0, x1 = int(max(0, math.floor(cx - 0.5 * sw))), int(min(w, math.ceil(cx + 0.5 * sw)))
        y0, y1 = int(max(0, math.floor(cy - 0.5 * sh))), int(min(h, math.ceil(cy + 0.5 * sh)))
        if x1 - x0 < 8 or y1 - y0 < 4:
            return None
        n = int(rng.integers(4, 8))
        ang = np.sort(rng.uniform(0.0, 2.0 * math.pi, n))
        rad = rng.uniform(0.55, 1.0, n)
        pts = np.stack([cx + 0.5 * sw * rad * np.cos(ang), cy + 0.5 * sh * rad * np.sin(ang)], 1)
        skew = float(rng.uniform(-0.6, 0.6)) * sh  # a cast shape leans with the light
        pts[:, 0] += skew * (pts[:, 1] - cy) / max(sh, 1.0)
        field = np.zeros((y1 - y0, x1 - x0), np.float32)
        cv2.fillPoly(field, [np.round(pts - [x0, y0]).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
        if float(field.sum()) < 20:
            return None
        field = cv2.GaussianBlur(field, (0, 0), max(0.6, float(rng.uniform(0.02, 0.08)) * min(sw, sh)))
        return field / max(float(field.max()), 1e-6), (x0, y0)

    def _paste_control(self, rng: np.random.Generator, frame: np.ndarray, box: tuple,
                       meta: dict[str, Any]) -> np.ndarray | None:
        """A pasted effect that is not smoke (W7: never smoke-shaped, never at the tailpipe).

        ``shadow_shape``: a flat irregular shadow on the ground beside the vehicle
        (:meth:`_ground_shape`, multiplicative darkening); ``texture_patch``: the same
        kind of shape filled with another frame's texture (a repaired or wet patch of
        road); ``dust_shape``: road dust at wheel level (:meth:`_dust`)."""
        names = list(PASTE_CONTROL_VARIANTS)
        p = np.array([PASTE_CONTROL_VARIANTS[n] for n in names], np.float64)
        variant = str(rng.choice(names, p=p / p.sum()))
        if variant == "dust_shape":
            meta.update(paste_variant=variant)
            return self._dust(rng, frame, box)
        placed = self._ground_shape(rng, frame, box)
        if placed is None:
            return None
        a, (x0, y0) = placed
        hh, ww = a.shape
        win = frame[y0:y0 + hh, x0:x0 + ww]
        if variant == "shadow_shape":
            frame[y0:y0 + hh, x0:x0 + ww], _ = S.apply_cast_shadow(win, rng, field=a)
            strength = a
        else:  # texture_patch
            other = self.backgrounds[int(rng.integers(len(self.backgrounds)))]
            src = self._load_bg(other)
            sh_, sw_ = src.shape[:2]
            if sh_ < hh or sw_ < ww:
                src = cv2.resize(src, (max(sw_, ww), max(sh_, hh)), interpolation=cv2.INTER_LINEAR)
                sh_, sw_ = src.shape[:2]
            py, px = int(rng.integers(0, sh_ - hh + 1)), int(rng.integers(0, sw_ - ww + 1))
            op = float(rng.uniform(0.5, 1.0))
            frame[y0:y0 + hh, x0:x0 + ww] = composite_linear(win, a * op, src[py:py + hh, px:px + ww].astype(np.float32))
            strength = a * op
        full = np.zeros(frame.shape[:2], np.float32)
        full[y0:y0 + hh, x0:x0 + ww] = strength
        meta.update(paste_variant=variant, paste_xy=[int(x0), int(y0)], paste_wh=[int(ww), int(hh)])
        return full


class CompositeDataset(SmokeSegDataset):
    """Torch dataset over :class:`CompositeGenerator` (normalisation inherited from ``SmokeSegDataset``).

    ``length`` samples per epoch; with ``resample_each_epoch`` the trainer's
    :meth:`set_epoch` draws fresh composites every epoch (validation keeps
    epoch 0, so its tiles never change).  Masks carry the round-4 ignore band
    (``MASK_IGNORE``): the loss and the composite val metrics skip it.
    """

    ignore_value = MASK_IGNORE

    def __init__(self, cache_dir: str | Path = DEFAULT_CACHE_DIR, split: str = "train", length: int = 2800,
                 seed: int = 1337, *, size: int = TILE, augment: bool = False, resample_each_epoch: bool = False,
                 **generator_kwargs: Any) -> None:
        # Deliberately not calling SmokeSegDataset.__init__: there is no
        # images/masks directory; _read below supplies the pairs.
        self.gen = CompositeGenerator(cache_dir, split, seed=seed, size=size, **generator_kwargs)
        self.root = Path(cache_dir)
        self.split = split
        self.augment = bool(augment)
        self.size = int(size)
        self.length = int(length)
        self.resample_each_epoch = bool(resample_each_epoch)
        self.epoch = 0
        self._rng = np.random.default_rng(seed + 17)
        self._cache = None
        self.names = [f"{split}:{i:06d}" for i in range(self.length)]

    def __len__(self) -> int:
        return self.length

    def set_epoch(self, epoch: int) -> None:
        if self.resample_each_epoch:
            self.epoch = int(epoch)

    def sample(self, index: int, debug: bool = False) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        return self.gen.sample(index, epoch=self.epoch, debug=debug)

    def _read(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        image, mask, _ = self.gen.sample(index, epoch=self.epoch)
        return image, mask

    def kinds(self) -> list[str]:
        """Per-index ``negative_kind`` (or ``"positive"``) as emitted, for the trainers' per-kind fire rates.

        The emitted kind is the drawn kind (a drawn positive always falls back to a
        positive), so this reads the first draws only and generates nothing.
        """
        return [self.gen.kind_of(i, self.epoch) for i in range(self.length)]

    def manifest(self) -> dict[str, Any]:
        return {**self.gen.manifest(), "length": self.length, "resample_each_epoch": self.resample_each_epoch}


# =========================================================================== #
# Realism statistics, contact sheet
# =========================================================================== #

def region_stats(tile: np.ndarray, region: np.ndarray, before: np.ndarray | None = None,
                 ring_px: int = 12) -> dict[str, float] | None:
    """v2's realism statistics for one region of a tile.

    ``lum_ratio`` / ``stdmean_ratio``: inside the region against a ring around
    it, in the same tile (what can be measured on real footage).
    ``lum_after_before`` / ``stdmean_after_before``: inside the region, against
    the same pixels before the effect (v2's 1.066 / 1.345 / 0.661 figures).
    """
    region = region.astype(bool)
    if int(region.sum()) < 30:
        return None
    ring = cv2.dilate(region.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * ring_px + 1, 2 * ring_px + 1))).astype(bool) & ~region
    if int(ring.sum()) < 30:
        return None
    g = luma(tile)
    lin, lout = float(g[region].mean()), float(g[ring].mean())
    cin, cout = float(g[region].std()) / max(lin, 1.0), float(g[ring].std()) / max(lout, 1.0)
    out = {"lum_in": lin, "lum_ratio": lin / max(lout, 1.0), "stdmean_ratio": cin / max(cout, 1e-3)}
    if before is not None:
        gb = luma(before)
        bm = float(gb[region].mean())
        out["lum_after_before"] = lin / max(bm, 1.0)
        out["stdmean_after_before"] = cin / max(float(gb[region].std()) / max(bm, 1.0), 1e-3)
    return out


def _summarise(values: list[dict[str, float]]) -> dict[str, Any]:
    if not values:
        return {"n": 0}
    out: dict[str, Any] = {"n": len(values)}
    for key in values[0]:
        arr = np.array([v[key] for v in values if key in v], np.float64)
        if arr.size:
            out[key] = {"mean": round(float(arr.mean()), 3), "median": round(float(np.median(arr)), 3),
                        "min": round(float(arr.min()), 3), "p10": round(float(np.percentile(arr, 10)), 3),
                        "p90": round(float(np.percentile(arr, 90)), 3)}
    return out


def realism_stats(gen: CompositeGenerator, n: int, epoch: int = 0) -> dict[str, Any]:
    """Generate *n* samples and report v2's realism statistics plus composition counts."""
    pos_after: list[dict[str, float]] = []
    pos_final: list[dict[str, float]] = []
    neg_after: dict[str, list] = {}
    neg_final: dict[str, list] = {}
    comp: Counter = Counter()
    dark_smoke = dark_bg = total_smoke = total = 0.0
    shadowlike = positives = weak = 0
    visible_areas: list[float] = []
    attempts: list[int] = []
    t0 = time.time()
    for i in range(n):
        image, mask, meta = gen.sample(i, epoch=epoch, debug=True)
        dbg = meta["debug"]
        comp[f"label:{meta['label']}"] += 1
        comp[f"tile_mode:{meta['tile_mode']}"] += 1
        g = luma(image)
        lab = mask == MASK_SMOKE
        dark = g < S.DARK_LUMA
        dark_smoke += float((dark & lab).sum())
        dark_bg += float((dark & ~lab).sum())
        total_smoke += float(lab.sum())
        total += float(g.size)
        if meta["label"] == "positive":
            positives += 1
            weak += int(bool(meta.get("weak")))
            comp[f"colour:{meta.get('colour_kind')}"] += 1
            comp[f"element:{meta.get('element_dataset')}"] += 1
            comp[f"on_cast_shadow:{bool(meta.get('on_cast_shadow'))}"] += 1
            comp[f"stack:{bool(meta.get('stack'))}"] += 1
            comp[f"background:{meta.get('background_dataset')}"] += 1
            comp[f"positive_tile_mode:{meta['tile_mode']}"] += 1
            visible_areas.append(float(meta.get("visible_area", lab.mean())))
            attempts.append(int(meta.get("attempts", 1)))
            s = region_stats(dbg["after"], lab, before=dbg["before"])
            if s:
                pos_after.append(s)
            s = region_stats(image, lab)
            if s:
                pos_final.append(s)
                if s["lum_in"] < S.DARK_LUMA and (s["lum_in"] - s["lum_in"] / max(s["lum_ratio"], 1e-6)) < -25.0:
                    shadowlike += 1
        else:
            kind = meta["negative_kind"]
            comp[f"negative:{kind}"] += 1
            if meta.get("paste_variant"):
                comp[f"paste_variant:{meta['paste_variant']}"] += 1
            eff = dbg.get("effect")
            if eff is not None and float(eff.max()) > 0.05:
                region = eff >= 0.3 * float(eff.max())
                s = region_stats(dbg["after"], region, before=dbg["before"])
                if s:
                    neg_after.setdefault(kind, []).append(s)
                s = region_stats(image, region)
                if s:
                    neg_final.setdefault(kind, []).append(s)
    base_rate = total_smoke / max(total, 1.0)
    p_dark = dark_smoke / max(dark_smoke + dark_bg, 1.0)
    return {
        "n": n, "seconds": round(time.time() - t0, 1), "per_sample_ms": round(1000 * (time.time() - t0) / max(n, 1), 1),
        "composition": dict(sorted(comp.items())), "weak_positives": weak,
        "visible_area": ({"p5": round(float(np.percentile(visible_areas, 5)), 4),
                          "p25": round(float(np.percentile(visible_areas, 25)), 4),
                          "median": round(float(np.median(visible_areas)), 4),
                          "p75": round(float(np.percentile(visible_areas, 75)), 4),
                          "p95": round(float(np.percentile(visible_areas, 95)), 4),
                          "min": round(float(min(visible_areas)), 4)} if visible_areas else None),
        "positive_attempts": ({"mean": round(float(np.mean(attempts)), 3),
                               "resampled_share": round(float(np.mean([a > 1 for a in attempts])), 4),
                               "max": int(max(attempts))} if attempts else None),
        "positives": {"after_composite_vs_before": _summarise(pos_after), "final_tile_label_vs_ring": _summarise(pos_final)},
        "negatives_after_effect_vs_before": {k: _summarise(v) for k, v in sorted(neg_after.items())},
        "negatives_final_tile_region_vs_ring": {k: _summarise(v) for k, v in sorted(neg_final.items())},
        "negatives_all_shadowlike_after_vs_before": _summarise(
            [s for k in ("cast_shadow", "shadow") for s in neg_after.get(k, [])]),
        "darkness_balance": {
            "dark_luma_threshold": S.DARK_LUMA, "p_smoke": round(base_rate, 6), "p_smoke_given_dark": round(p_dark, 6),
            "lift": round(p_dark / max(base_rate, 1e-9), 4), "shadowlike_positives": shadowlike,
            "shadowlike_positive_fraction": round(shadowlike / max(positives, 1), 4),
            "dark_background_px_per_dark_smoke_px": round(dark_bg / max(dark_smoke, 1.0), 3)},
    }


def v2_positive_stats(root: Path, n: int = 400) -> dict[str, Any]:
    """The same label-vs-ring statistics on smoke_synth 2.0.0's own on-disk positives, for comparison."""
    index = json.loads((Path(root) / "train" / "index.json").read_text())
    stats = []
    for r in index:
        if r.get("label") != "positive":
            continue
        img = cv2.imread(str(Path(root) / "train" / "images" / r["file"]), cv2.IMREAD_COLOR)
        m = cv2.imread(str(Path(root) / "train" / "masks" / r["file"]), cv2.IMREAD_GRAYSCALE)
        if img is None or m is None:
            continue
        s = region_stats(img, m > 127)
        if s:
            stats.append(s)
        if len(stats) >= n:
            break
    return _summarise(stats)


def contact_sheet(samples: Sequence[tuple[np.ndarray, np.ndarray, Mapping[str, Any]]], cols: int = 8,
                  cell: int = 192) -> np.ndarray:
    """Grid of tiles: smoke outline green, ignore band yellow, negatives framed red, a one-line caption each."""
    cells = []
    for image, mask, meta in samples:
        t = cv2.resize(image, (cell, cell), interpolation=cv2.INTER_AREA)
        m = cv2.resize(mask, (cell, cell), interpolation=cv2.INTER_NEAREST)
        for value, colour in ((MASK_IGNORE, (0, 255, 255)), (MASK_SMOKE, (0, 255, 0))):
            contours, _ = cv2.findContours((m == value).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(t, contours, -1, colour, 1)
        if meta["label"] == "negative":
            cv2.rectangle(t, (0, 0), (cell - 1, cell - 1), (0, 0, 255), 2)
            cap = f"N {meta['tile_mode']} {meta['negative_kind']}" + (f":{meta.get('paste_variant')}" if meta.get("paste_variant") else "")
        else:
            cap = f"P {meta['tile_mode']} {str(meta.get('element_dataset'))[:8]} {meta.get('colour_kind')} a95 {meta.get('alpha_p95_target', 0):.2f}"
        cv2.rectangle(t, (0, cell - 13), (cell, cell), (0, 0, 0), -1)
        cv2.putText(t, cap[:40], (2, cell - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1, cv2.LINE_AA)
        cells.append(t)
    while len(cells) % cols:
        cells.append(np.zeros((cell, cell, 3), np.uint8))
    rows = [np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)]
    return np.vstack(rows)


def element_sheet(cache_dir: Path, rows: Sequence[Mapping[str, Any]], cols: int = 10, cell: int = 128) -> np.ndarray:
    """Elements composited on a mid-grey/checker background, for eyeballing matte quality."""
    cells = []
    yy, xx = np.mgrid[0:cell, 0:cell]
    checker = np.where(((yy // 16 + xx // 16) % 2)[..., None] == 0, 70, 110).astype(np.uint8).repeat(3, axis=2)
    for r in rows:
        rgba = cv2.imread(str(Path(cache_dir) / r["file"]), cv2.IMREAD_UNCHANGED)
        if rgba is None:
            continue
        h, w = rgba.shape[:2]
        s = (cell - 4) / max(h, w)
        rgba = cv2.resize(rgba, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        canvas = checker.copy()
        oy, ox = (cell - rgba.shape[0]) // 2, (cell - rgba.shape[1]) // 2
        win = canvas[oy:oy + rgba.shape[0], ox:ox + rgba.shape[1]]
        canvas[oy:oy + rgba.shape[0], ox:ox + rgba.shape[1]] = composite_linear(
            win, rgba[..., 3].astype(np.float32) / 255.0, rgba[..., :3].astype(np.float32))
        cv2.putText(canvas, f"{r['dataset'][:10]} {r['kind']}", (2, cell - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.3,
                    (0, 255, 255), 1, cv2.LINE_AA)
        cells.append(canvas)
    while len(cells) % cols:
        cells.append(np.zeros((cell, cell, 3), np.uint8))
    return np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])


# =========================================================================== #
# Robustness sweep
# =========================================================================== #

_SWEEP_GEN: CompositeGenerator | None = None


def _sweep_init(cache_dir: str, split: str, seed: int, data_root: str | None) -> None:
    global _SWEEP_GEN
    cv2.setNumThreads(1)
    _SWEEP_GEN = CompositeGenerator(cache_dir, split, seed=seed, data_root=data_root)


_FEAS_GEN: "CompositeGenerator | None" = None


def _feasibility_init(cache_dir: str, split: str, data_root: str | None) -> None:
    global _FEAS_GEN
    cv2.setNumThreads(1)
    _FEAS_GEN = CompositeGenerator(cache_dir, split, seed=0, data_root=data_root, use_feasibility=False)


def _feasibility_job(job: tuple[int, int, tuple[int, ...], int]) -> dict[str, Any]:
    bi, di, bins, tries = job
    gen = _FEAS_GEN
    assert gen is not None
    bg = gen.backgrounds[bi]
    edges = BOX_SHARE_BIN_EDGES
    out: dict[str, list[int]] = {}
    for b in bins:
        ok = tried = 0
        while tried < tries and not ok:
            rng = np.random.default_rng([_FEASIBILITY_STREAM, zlib.crc32(bg["key"].encode("utf-8")), di, b, tried])
            tried += 1
            scene = gen._scene(rng)
            scene.update(mode="cver", bin=int(b), pick=(bi, di),
                         box_share_target=float(math.exp(rng.uniform(math.log(edges[b]), math.log(edges[b + 1])))))
            res = gen._positive(rng, scene, float(rng.random()), False)
            ok = int(res is not None)
        out[str(b)] = [ok, tried]
    box = bg["detections"][di]["bbox"]
    return {"key": bg["key"], "split": gen.split, "bbox": [box[k] for k in ("x", "y", "w", "h")], "bins": out,
            "rule": FEASIBILITY_RULE}


def annotate_feasibility(cache_dir: str | Path, splits: Sequence[str] = ("train", "val"), *, workers: int = 1,
                         tries: int = FEASIBILITY_TRIES, data_root: str | Path | None = None,
                         keys: Iterable[str] | None = None) -> dict[str, Any]:
    """The plume feasibility screen (:data:`FEASIBILITY_FILE`): every source vehicle of every box-share bin
    of its cells, up to *tries* positive candidates each (round 4g: under :data:`LOOSE_RULE` and the structural
    rules -- a cell is dropped for its geometry, never for a visibility rule; rows carry :data:`FEASIBILITY_RULE`).
    Deterministic (seeded by frame, detection, bin and try); re-run it after the placement rules or the annotations
    change.  *keys* (round 4g P3n: frames added to a screened cache, e.g. bgx): screen only these background keys and
    keep the file's rows of every other key (the rows of a screened key are replaced)."""
    cache_dir = Path(cache_dir)
    only = None if keys is None else frozenset(str(k) for k in keys)
    rows: list[dict[str, Any]] = []
    if only is not None:
        rows = [r for r in _iter_jsonl(cache_dir / FEASIBILITY_FILE) if r.get("key") not in only]
    counts: Counter = Counter()
    t0 = time.time()
    for split in splits:
        gen = CompositeGenerator(cache_dir, split, seed=0, data_root=data_root, use_feasibility=False)
        bins: dict[tuple[int, int], set[int]] = {}
        edges = np.asarray(BOX_SHARE_BIN_EDGES)
        for bi, bg in enumerate(gen.backgrounds):
            if only is not None and bg["key"] not in only:
                continue
            fh, fw = (int(v) for v in bg["shape"])
            for di, d in enumerate(bg["detections"]):
                if d.get("view") not in SOURCE_VIEWS:
                    continue
                b = d["bbox"]
                share = b["w"] * b["h"] / float(fh * fw)
                z_hi = zoom_cap((b["x"], b["y"], b["w"], b["h"]), (fh, fw), 1.0)
                lo, hi = (int(np.clip(np.searchsorted(edges, v, side="right") - 1, 0, len(edges) - 2))
                          for v in (share, min(1.0, share * z_hi ** 2)))
                bins[(bi, di)] = set(range(lo, hi + 1))
        jobs = [(bi, di, tuple(sorted(bs)), int(tries)) for (bi, di), bs in sorted(bins.items())]
        if not jobs:
            continue
        args = (str(cache_dir), split, str(data_root) if data_root else None)
        if workers <= 1:
            _feasibility_init(*args)
            results: Iterable[dict[str, Any]] = map(_feasibility_job, jobs)
            pool = None
        else:
            import multiprocessing as mp  # noqa: PLC0415
            pool = mp.get_context("spawn").Pool(workers, initializer=_feasibility_init, initargs=args)
            results = pool.imap(_feasibility_job, jobs, chunksize=4)
        try:
            for n, r in enumerate(results, 1):
                rows.append(r)
                for ok, _tried in r["bins"].values():
                    counts[f"{split}:{'feasible' if ok else 'infeasible'}"] += 1
                if n % 200 == 0:
                    logger.info("feasibility %s: %d / %d vehicles, %.0f s", split, n, len(jobs), time.time() - t0)
        finally:
            if pool is not None:
                pool.close()
                pool.join()
    tmp = cache_dir / (FEASIBILITY_FILE + ".tmp")
    with open(tmp, "w") as fh:
        for r in rows:
            fh.write(json.dumps(r, separators=(",", ":")) + "\n")
    tmp.replace(cache_dir / FEASIBILITY_FILE)
    return {"generator_version": GENERATOR_VERSION, "rule": FEASIBILITY_RULE, "tries": int(tries), "counts": dict(counts),
            "seconds": round(time.time() - t0, 1)}


def _sweep_chunk(job: tuple[int, int, int]) -> dict[str, Any]:
    epoch, start, stop = job
    gen = _SWEEP_GEN
    assert gen is not None
    out: dict[str, Any] = {"samples": 0, "failures": [], "drawn_positive": 0, "emitted_positive": 0,
                           "rescued": 0, "reserve": 0, "anchor": 0}
    for i in range(start, stop):
        drawn = gen.kind_of(i, epoch)
        try:
            image, mask, meta = gen.sample(i, epoch=epoch)
        except Exception as exc:  # noqa: BLE001 -- every failure is counted, never hidden
            out["failures"].append([epoch, i, f"{type(exc).__name__}: {exc}"])
            continue
        out["samples"] += 1
        ok = image.shape == (gen.size, gen.size, 3) and mask.shape == (gen.size, gen.size)
        positive = meta["label"] == "positive"
        smoke, ignore = bool((mask == MASK_SMOKE).any()), bool((mask == MASK_IGNORE).any())
        # Round 4g P3m (ruling 58): a positive carries 255 exactly when its label mode is "core"; an ignore-only
        # positive (S: ruling 11's >= U_IGNORE footprint, or an empty S core) has its footprint IGNORE and no
        # 255; a negative never has 255
        if positive:
            mode = meta.get("label_mode", "core")
            valid = (smoke and mode == "core") or (mode in LABEL_MODES[1:] and not smoke and ignore)
        else:
            valid = not smoke
        if not valid or not ok:
            out["failures"].append([epoch, i, "invalid tile or label"])
        out["drawn_positive"] += drawn == "positive"
        out["emitted_positive"] += positive
        out["rescued"] += bool(meta.get("rescue_attempts"))
        out["reserve"] += bool(meta.get("reserve_draws"))
        out["anchor"] += bool(meta.get("anchor"))
        if (drawn == "positive") != positive or (positive and meta.get("weak")):
            out["failures"].append([epoch, i, f"drawn {drawn} emitted as {meta['label']}"
                                              + (" (weak)" if meta.get("weak") else "")])
    return out


def sweep_samples(cache_dir: str | Path, split: str = "train", *, seed: int = 1337, epochs: Iterable[int] = range(30),
                  indices: Iterable[int] = range(2000), workers: int = 1, data_root: str | Path | None = None,
                  chunk: int = 100) -> dict[str, Any]:
    """Generate every (epoch, index) and count failures (an exception, a tile whose label is not
    its class -- round 4g P3m: a positive's by its label mode, :data:`LABEL_MODES` -- or an emitted class that is
    not the drawn one); also counts drawn / emitted
    positives and the positives that needed the rescue, reserve or anchor fallbacks."""
    idx = list(indices)
    jobs = [(int(e), idx[k], idx[min(k + chunk, len(idx)) - 1] + 1) for e in epochs for k in range(0, len(idx), chunk)]
    args = (str(cache_dir), split, int(seed), str(data_root) if data_root else None)
    total: dict[str, Any] = {"samples": 0, "failures": [], "drawn_positive": 0, "emitted_positive": 0,
                             "rescued": 0, "reserve": 0, "anchor": 0}
    t0 = time.time()
    if workers <= 1:
        _sweep_init(*args)
        results: Iterable[dict[str, Any]] = map(_sweep_chunk, jobs)
    else:
        import multiprocessing as mp  # noqa: PLC0415
        pool = mp.get_context("spawn").Pool(workers, initializer=_sweep_init, initargs=args)
        results = pool.imap_unordered(_sweep_chunk, jobs)
    try:
        for n, r in enumerate(results, 1):
            for k in total:
                total[k] += r[k]
            if n % 20 == 0:
                logger.info("sweep: %d / %d chunks, %d samples, %d failures, %.0f s", n, len(jobs),
                            total["samples"], len(total["failures"]), time.time() - t0)
    finally:
        if workers > 1:
            pool.close()
            pool.join()
    total.update(seconds=round(time.time() - t0, 1), epochs=sorted({j[0] for j in jobs}), indices=len(idx),
                 seed=int(seed), split=split)
    return total


# =========================================================================== #
# CLI
# =========================================================================== #

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m mlcore.training.composite_dataset",
                                     description="smoke_synth v3: real smoke composited onto real vehicles.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="index, exclusion-check, extract smoke elements, detect vehicles")
    b.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT))
    b.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    b.add_argument("--exclude", default=None, help=f"evaluation exclusion list (default ${EXCLUDE_ENV})")
    b.add_argument("--device", default=None, help="detector device (default: auto)")
    b.add_argument("--workers", type=int, default=4)
    b.add_argument("--smoke-datasets", default="", help="comma list to restrict smoke sources")
    b.add_argument("--skip-elements", action="store_true")
    b.add_argument("--skip-detect", action="store_true")
    b.add_argument("--limit", type=int, default=None, help="per-dataset cap (smoke runs)")
    b.add_argument("--clip-weights", default=None,
                   help=f"fp16 {CLIP_ARCH} state_dict for the smoke-likeness filter (default ${CLIP_WEIGHTS_ENV})")
    b.add_argument("--dbnet-screen", default=None,
                   help="OPT-IN: drop backgrounds this DB-Net screen flags (off by default: ~97%% of its flags "
                        "are false positives); a screen in the cache is recorded either way")
    b.add_argument("--prepare-only", action="store_true",
                   help="extract, score and detect but write nothing the generator reads (no screen needed yet)")
    a = sub.add_parser("annotate", help="round-4 annotations of a cache: people, source vehicles, background curation")
    a.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    a.add_argument("--data-root", default=None)
    a.add_argument("--device", default=None, help="detector device (default: auto)")
    a.add_argument("--steps", default="people,vehicles,curate",
                   help=f"comma list of people ({PEOPLE_FILE}), vehicles ({VEHICLE_ANNOTATIONS_FILE}; needs "
                        f"{VEHICLE_PROBE_FILE} in the cache) and curate ({CURATION_FILE}); then run derive")
    d = sub.add_parser("derive", help="round-4 index over a built cache (ego-flagged vehicles, optional drops)")
    d.add_argument("--from", dest="src", required=True, help="built cache to read (never modified)")
    d.add_argument("--out", required=True, help="new cache folder for the index and manifest")
    d.add_argument("--drops", default=None, help="JSON {row key: reason} of backgrounds / elements to leave out")
    d.add_argument("--exclude", default=None, help=f"extra exclusion list (default ${EXCLUDE_ENV})")
    d.add_argument("--data-root", default=None)
    f = sub.add_parser("feasibility", help=f"plume feasibility screen of the source vehicles ({FEASIBILITY_FILE})")
    f.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    f.add_argument("--data-root", default=None)
    f.add_argument("--splits", default="train,val")
    f.add_argument("--workers", type=int, default=1)
    f.add_argument("--tries", type=int, default=FEASIBILITY_TRIES)
    r = sub.add_parser("rear-audit", help="the 'r' sources, most asymmetric / widest first, for a by-eye view review")
    r.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    r.add_argument("--data-root", default=None)
    r.add_argument("--splits", default="train,val")
    r.add_argument("--out", required=True, help="JSON list (rear_view_audit rows)")
    w = sub.add_parser("sweep", help="generate every (epoch, index) pair and count failures")
    w.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
    w.add_argument("--data-root", default=None)
    w.add_argument("--split", default="train", choices=("train", "val"))
    w.add_argument("--seed", type=int, default=1337)
    w.add_argument("--epochs", type=int, default=30)
    w.add_argument("--indices", type=int, default=2000)
    w.add_argument("--workers", type=int, default=1)
    w.add_argument("--out", default=None, help="write the JSON here too")
    for name in ("dump", "stats", "summary"):
        p = sub.add_parser(name)
        p.add_argument("--cache", default=str(DEFAULT_CACHE_DIR))
        p.add_argument("--exclude", default=None)
        if name in {"dump", "stats"}:
            p.add_argument("--split", default="val", choices=("train", "val"))
            p.add_argument("--seed", type=int, default=1337)
            p.add_argument("--cver-share", type=float, default=CVER_SHARE)
        if name == "dump":
            p.add_argument("--n", type=int, default=64)
            p.add_argument("--start", type=int, default=0)
            p.add_argument("--out", required=True)
            p.add_argument("--elements", type=int, default=60, help="also write an element sheet of this many")
        if name == "stats":
            p.add_argument("--n", type=int, default=600)
            p.add_argument("--v2-root", default=None, help="smoke_synth 2.0.0 root, for side-by-side positives")
            p.add_argument("--out", default=None, help="write the JSON here too")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s")
    if args.cmd == "build":
        data_root = Path(args.data_root)
        exclusion = resolve_exclusion(args.exclude, data_root)
        clip_weights = args.clip_weights or os.environ.get(CLIP_WEIGHTS_ENV)
        if not args.skip_elements and not clip_weights:
            raise SystemExit(f"--clip-weights (or ${CLIP_WEIGHTS_ENV}) is required: unscored elements are never used")
        screen = Path(args.dbnet_screen) if args.dbnet_screen else None
        if screen is not None and not screen.is_file():
            raise SystemExit(f"DB-Net background screen {screen} not found")
        scorer = ClipSmokeScorer(clip_weights, args.device) if clip_weights and not args.skip_elements else None
        man = build_cache(data_root, Path(args.cache), exclusion, device=args.device, workers=args.workers,
                          element_scorer=scorer, dbnet_screen=None if args.prepare_only else screen,
                          finalise=not args.prepare_only,
                          smoke_datasets=[s for s in args.smoke_datasets.split(",") if s] or None,
                          skip_elements=args.skip_elements, skip_detect=args.skip_detect, limit=args.limit)
        print(json.dumps(man.get("counts", man), indent=1))
        return 0
    if args.cmd == "annotate":
        cache, root = Path(args.cache), Path(args.data_root) if args.data_root else None
        steps = {x.strip() for x in args.steps.split(",") if x.strip()}
        done = {}
        if "people" in steps:
            done["people"] = detect_people(cache, root, device=args.device)
        if "vehicles" in steps:
            done["vehicles"] = annotate_vehicles(cache, root, device=args.device)
        if "curate" in steps:
            done["curate"] = curate_backgrounds(cache, root)["reasons"]
        print(json.dumps(done, indent=1))
        return 0
    if args.cmd == "derive":
        extra = args.exclude or os.environ.get(EXCLUDE_ENV)
        data_root = Path(args.data_root) if args.data_root else None
        man = derive_cache(Path(args.src), Path(args.out),
                           drops=json.loads(Path(args.drops).read_text()) if args.drops else None,
                           exclusion=ExclusionList.load(extra, data_root) if extra else None, data_root=data_root)
        print(json.dumps({"vehicles": man["vehicles"], "splits": man["counts"]["splits"], "drops": man["drops"]["dropped"]},
                         indent=1))
        return 0
    if args.cmd == "feasibility":
        res = annotate_feasibility(args.cache, [s for s in args.splits.split(",") if s], workers=args.workers,
                                   tries=args.tries, data_root=args.data_root)
        print(json.dumps(res, indent=1))
        return 0
    if args.cmd == "rear-audit":
        rows = rear_view_audit(args.cache, [s for s in args.splits.split(",") if s], data_root=args.data_root)
        Path(args.out).write_text(json.dumps(rows, indent=1))
        print(json.dumps({"r_sources": len(rows), "out": args.out}, indent=1))
        return 0
    if args.cmd == "sweep":
        res = sweep_samples(args.cache, args.split, seed=args.seed, epochs=range(args.epochs),
                            indices=range(args.indices), workers=args.workers, data_root=args.data_root)
        text = json.dumps(res, indent=1)
        if args.out:
            Path(args.out).write_text(text)
        print(text)
        return 0 if not res["failures"] else 1
    if args.cmd == "summary":
        man, bgs, els = load_cache(Path(args.cache))
        print(json.dumps({"counts": man["counts"], "elements_by_kind": man.get("elements_by_kind"),
                          "exclusion": man["exclusion"]["provenance"]}, indent=1))
        return 0
    gen = CompositeGenerator(args.cache, args.split, seed=args.seed, cver_share=args.cver_share, exclude=args.exclude)
    if args.cmd == "dump":
        out = Path(args.out)
        (out / "images").mkdir(parents=True, exist_ok=True)
        (out / "masks").mkdir(parents=True, exist_ok=True)
        samples, index = [], []
        for i in range(args.start, args.start + args.n):
            image, mask, meta = gen.sample(i)
            cv2.imwrite(str(out / "images" / f"{i:06d}.png"), image)
            cv2.imwrite(str(out / "masks" / f"{i:06d}.png"), mask)
            samples.append((image, mask, meta))
            index.append({"file": f"{i:06d}.png", **meta})
        cv2.imwrite(str(out / "contact_sheet.png"), contact_sheet(samples))
        (out / "index.json").write_text(json.dumps(index, indent=1))
        if args.elements:
            rng = np.random.default_rng(args.seed)
            pick = [gen.elements[int(k)] for k in rng.choice(len(gen.elements), min(args.elements, len(gen.elements)),
                                                              replace=False)]
            cv2.imwrite(str(out / "element_sheet.png"), element_sheet(gen.elements_dir, pick))
        print(json.dumps({"out": str(out), "contact_sheet": str(out / "contact_sheet.png"), "n": len(samples)}, indent=1))
        return 0
    if args.cmd == "stats":
        res = realism_stats(gen, args.n)
        if args.v2_root:
            res["v2_positives_final_tile_label_vs_ring"] = v2_positive_stats(Path(args.v2_root), n=min(args.n, 600))
        text = json.dumps(res, indent=1)
        if args.out:
            Path(args.out).write_text(text)
        print(text)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())

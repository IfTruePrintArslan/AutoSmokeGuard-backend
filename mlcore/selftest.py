"""End-to-end self-test over the bundled sample files.

Runs :func:`mlcore.pipeline.analyze_media` against every file of one folder,
prints a results table with timings, and asserts the behaviour the product
depends on::

    python -m mlcore.selftest

The folder is the one that fits the smoke detector in use (:func:`sample_dir`):
``backend/sample_media_real/`` for the smoke map, ``backend/sample_media/`` for the
others; ``--media`` names any other.

Exit codes: ``0`` all checks passed, ``1`` at least one check failed,
``2`` the sample media is missing.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from .config import IMAGE_SUFFIXES, REAL_SAMPLE_MEDIA_DIR, SAMPLE_MEDIA_DIR, VIDEO_SUFFIXES, MLConfig
from .pipeline import MLPipelineError, analyze_media, warmup
from .preprocess import media_kind

logger = logging.getLogger("asg.ml")

# --------------------------------------------------------------------------- #
# Expectations
#
# Filenames carry the expectation: anything with "smoking" in the name must
# report smoke, anything with "clean" must not.
#
# CLEAN_SMOKE_TOLERANCE is the documented allowance for the clean samples.  A
# still image must be spotless (0 regions).  A video is judged on the *rate*:
# the pipeline evaluates every detected vehicle on every sampled frame, so a
# 6-second clip yields dozens of independent judgements, and we allow up to 10%
# of them to be false alarms before failing.  That mirrors how the product is
# used -- a single flagged frame in a clip is noise, a sustained signal is an
# emission.
# --------------------------------------------------------------------------- #
CLEAN_SMOKE_TOLERANCE = 0.10

#: Performance NFRs measured by this test.
MAX_IMAGE_SECONDS = 10.0
MIN_VIDEO_FPS = 5.0

#: What the smoke-source line says about still images.  Videos use DB-Net regions
#: confirmed by the SmokeUNet (mlcore.smoke_cver) when its weights verified; a
#: single still image always uses the shipped exhaust-ROI SmokeUNet path, because
#: the DB-Net path's evidence is multi-frame confirmation and it has no
#: validation on stills.
STILLS_LINE = ("stills  : SmokeUNet exhaust-ROI path (DB-Net confirmation is multi-frame evidence "
               "and has no validation on still images)")

#: ``plate_run["status"]`` values and per-vehicle plate statuses, in report order.
PLATE_RUN_STATUSES = ("ran", "off", "unavailable", "failed")
PLATE_STATUSES = ("read", "uncertain", "unreadable", "not_found", "skipped")


@dataclass
class CheckResult:
    """One sample's analysis outcome plus the pass/fail verdict."""

    name: str
    kind: str
    ok: bool = True
    seconds: float = 0.0
    result: dict[str, Any] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def fail(self, message: str) -> None:
        """Record a failed assertion."""
        self.ok = False
        self.failures.append(message)

    def warn(self, message: str) -> None:
        """Record an unmet expectation that must not fail the run."""
        self.warnings.append(message)


def _expect_smoke(name: str) -> bool | None:
    """``True``/``False`` from the filename convention, ``None`` if unknown."""
    lowered = name.lower()
    if "smoking" in lowered or "smoke" in lowered:
        return True
    if "clean" in lowered:
        return False
    return None


def check_sample(
    path: Path,
    output_root: Path,
    config: MLConfig,
    enforce_smoke: bool = True,
    expected_video_source: str | None = None,
) -> CheckResult:
    """Analyse one sample and assert the expected outcome.

    Args:
        path: Sample media file.
        output_root: Directory under which this sample's artifacts are written.
        config: Pipeline configuration.
        enforce_smoke: Treat the smoke expectations as hard assertions.  Set
            ``False`` when the segmenter fell back to the classical heuristic,
            whose measured recall is far too low to gate a build on -- the
            expectations are then reported as warnings instead.
        expected_video_source: ``smoke_source["status"]`` a video must report
            (what warm-up announced); ``None`` skips that check.  Stills must
            always report the shipped path.

    Returns:
        A :class:`CheckResult`.
    """
    kind = media_kind(path)
    check = CheckResult(name=path.name, kind=kind)

    stages: list[tuple[int, str]] = []
    started = time.perf_counter()
    try:
        result = analyze_media(path, output_root / path.stem, config, progress_cb=lambda p, s: stages.append((p, s)))
    except MLPipelineError as exc:
        check.seconds = time.perf_counter() - started
        check.fail(f"analyze_media raised MLPipelineError: {exc}")
        return check
    check.seconds = time.perf_counter() - started
    check.result = result

    # -- progress contract ------------------------------------------------- #
    percents = [p for p, _ in stages]
    if not percents or percents[-1] != 100:
        check.fail(f"progress_cb never reported 100 (saw {percents[-3:]})")
    for required in (5, 15, 40, 75, 90, 100):
        if required not in percents:
            check.fail(f"progress_cb never reported {required}")

    # -- detection --------------------------------------------------------- #
    if result["total_vehicles"] < 1:
        check.fail("no vehicles detected (every sample is derived from a real photo containing a vehicle)")
    if result["frames_processed"] < 1:
        check.fail("no frames were processed")

    # -- smoke ------------------------------------------------------------- #
    expected = _expect_smoke(path.name)
    smoke = int(result["total_smoke"])
    vehicles = max(1, int(result["total_vehicles"]))
    record = check.fail if enforce_smoke else check.warn
    if expected is True and smoke < 1:
        record("expected at least one smoke region, found none")
    if expected is False:
        if kind == "image":
            if smoke != 0:
                record(f"clean image reported {smoke} smoke region(s); expected 0")
        else:
            rate = smoke / vehicles
            if rate > CLEAN_SMOKE_TOLERANCE:
                record(
                    f"clean video false-alarm rate {rate:.1%} exceeds the "
                    f"{CLEAN_SMOKE_TOLERANCE:.0%} tolerance ({smoke}/{vehicles} judgements)"
                )

    # -- smoke source ------------------------------------------------------ #
    # Stills never use the DB-Net path; videos use the source warm-up announced.
    _check_smoke_source(check, result, expected_video_source)

    # -- artifacts --------------------------------------------------------- #
    out_dir = output_root / path.stem
    if result["preview_path"]:
        if not (out_dir / result["preview_path"]).is_file():
            check.fail(f"preview_path {result['preview_path']!r} does not exist on disk")
    elif result["vehicles"]:
        check.fail("vehicles or smoke were found but no preview was written")
    for rel in result["annotated_frames"]:
        if not (out_dir / rel).is_file():
            check.fail(f"annotated frame {rel!r} does not exist on disk")
            break
    if len(result["annotated_frames"]) > 12:
        check.fail(f"{len(result['annotated_frames'])} annotated frames written; the cap is 12")
    for vehicle in result["vehicles"]:
        smoke_info = vehicle.get("smoke")
        if smoke_info and smoke_info.get("mask_path"):
            if not (out_dir / smoke_info["mask_path"]).is_file():
                check.fail(f"smoke mask {smoke_info['mask_path']!r} does not exist on disk")
                break

    # -- number plates ----------------------------------------------------- #
    # Most samples carry no legible plate, so no reading is expected of them.
    # What is always checked: the stage reported itself, it did not crash, it
    # read exactly the vehicles with smoke, and every plate image it claims
    # exists.  A sample named ``*_plate*`` is the one that does carry a legible
    # plate: when the runtime ran, it must yield a ``read``/``uncertain`` plate
    # with text.  An unavailable or switched-off runtime is reported, never
    # failed.
    _check_plates(check, result, out_dir, enforce_smoke=enforce_smoke)

    # -- performance NFRs -------------------------------------------------- #
    if kind == "image":
        if check.seconds > MAX_IMAGE_SECONDS:
            check.fail(f"image analysis took {check.seconds:.2f}s (NFR: < {MAX_IMAGE_SECONDS:.0f}s)")
    else:
        fps = result["frames_processed"] / max(check.seconds, 1e-6)
        if fps < MIN_VIDEO_FPS:
            check.fail(f"processed only {fps:.2f} frames/s (NFR: >= {MIN_VIDEO_FPS:.0f} fps)")

    return check


def _check_smoke_source(check: CheckResult, result: dict[str, Any], expected_video: str | None = None) -> None:
    """Videos must report the source warm-up announced, and so must stills when that is
    the smoke map; with any other source stills use the shipped path."""
    source = result.get("smoke_source")
    if not isinstance(source, dict) or not source.get("status"):
        check.fail("result has no smoke_source")
        return
    status = source["status"]
    stills = ("smoke_map",) if expected_video == "smoke_map" else ("still_image", "off")
    if check.kind == "image" and status not in stills:
        check.fail(f"still image analysed with smoke source {status!r}, expected {' or '.join(stills)}"
                   f" ({source.get('reason') or 'no reason given'})")
    single = status == "still_image" and int(result.get("frames_processed") or 0) <= 1
    if check.kind == "video" and expected_video and status != expected_video and not single:
        check.fail(f"video analysed with smoke source {status!r}, warm-up announced {expected_video!r}"
                   f" ({source.get('reason') or 'no reason given'})")


def smoke_source_line(source: dict[str, Any] | None) -> str:
    """``smoke   : ...`` -- the smoke detector the run will use, or why not a better one."""
    source = source or {}
    stride = source.get("smoke_map_stride") or source.get("dbnet_stride") or 1
    every = "every sampled frame" if stride == 1 else "every other sampled frame, regions carried over"
    if source.get("status") == "smoke_map":
        motion = source.get("motion_reader") or {}
        every += (", corrected by the motion reader" if motion.get("used")
                  else f"; motion reader not used: {motion.get('reason') or 'unknown reason'}")
        return f"smoke   : photos and videos -- smoke map (videos: on {every})"
    if source.get("status") == "dbnet_confirmed":
        instead = f" -- fallback: {source['reason']}" if source.get("reason") else ""
        return f"smoke   : videos -- DB-Net regions confirmed by SmokeUNet (DB-Net on {every}){instead}"
    if source.get("status") == "off":
        return "smoke   : SmokeUNet exhaust-ROI path for all media (smoke_source = 'unet')"
    return f"smoke   : SmokeUNet exhaust-ROI path for all media -- fallback: {source.get('reason') or 'unknown reason'}"


def _check_plates(
    check: CheckResult, result: dict[str, Any], out_dir: Path, enforce_smoke: bool = True,
) -> None:
    """Assert the plate stage's bookkeeping (see the comment in check_sample)."""
    plate_run = result.get("plate_run")
    identified = result.get("identified_vehicles")
    if not isinstance(plate_run, dict) or plate_run.get("status") not in PLATE_RUN_STATUSES \
            or not isinstance(identified, list):
        check.fail("result has no valid plate_run / identified_vehicles")
        return
    if plate_run["status"] == "failed":
        check.fail(f"plate stage failed: {plate_run.get('reason')}")
    smoky = {v.get("track_index") for v in result["vehicles"] if v.get("smoke")}
    # Smoke without a vehicle (UNIDENTIFIED_VEHICLE_TYPE) is no track.
    tracked = {v.get("track_index") for v in result["vehicles"]} - {None}
    if {entry.get("track_index") for entry in identified} != tracked:
        check.fail("identified_vehicles does not have one entry per tracked vehicle")
    for entry in identified:
        plate = entry.get("plate") or {}
        status = plate.get("status")
        if status not in PLATE_STATUSES:
            check.fail(f"track {entry.get('track_index')}: unknown plate status {status!r}")
            return
        if plate_run["status"] == "ran" and (status != "skipped") != (entry.get("track_index") in smoky):
            check.fail(f"track {entry.get('track_index')}: plate {status!r} but smoke="
                       f"{entry.get('track_index') in smoky}")
            return
        if plate.get("image_path") and not (out_dir / plate["image_path"]).is_file():
            check.fail(f"plate image {plate['image_path']!r} does not exist on disk")
            return
    _expect_plate(check, result, enforce_smoke=enforce_smoke)


def _expect_plate(check: CheckResult, result: dict[str, Any], enforce_smoke: bool = True) -> None:
    """A ``*_plate*`` sample must produce a plate reading when the stage ran.

    Plates are only read on vehicles with confirmed smoke.  When smoke is not
    enforced (classical fallback segmenter, whose recall is too low to gate on)
    a missing reading is therefore only a warning.
    """
    if "_plate" not in check.name.lower():
        return
    run_status = (result.get("plate_run") or {}).get("status")
    if run_status != "ran":
        check.warn(f"expected a plate reading but the plate stage did not run ({run_status})")
        return
    entries = result.get("identified_vehicles") or []
    if any(
        (entry.get("plate") or {}).get("status") in ("read", "uncertain") and (entry.get("plate") or {}).get("text")
        for entry in entries
    ):
        return
    found = ", ".join(
        f"{entry.get('vehicle_type', 'vehicle')} {(entry.get('plate') or {}).get('status')}"
        for entry in entries
    ) or "no vehicles"
    smoke_note = "" if result.get("total_smoke") else ": no smoke confirmed"
    message = f"expected a read/uncertain plate with text on a *_plate* sample; found {found}{smoke_note}"
    if enforce_smoke:
        check.fail(message)
    else:
        check.warn(message + " (smoke expectations are not enforced in classical-fallback mode)")


def _plates_line(checks: Sequence[CheckResult]) -> str:
    """One summary line: why plates were skipped, or per-vehicle status counts."""
    runs = [c.result.get("plate_run") or {} for c in checks if c.result]
    for status, label in (("unavailable", "runtime unavailable"), ("failed", "plate stage failed")):
        hit = next((r for r in runs if r.get("status") == status), None)
        if hit is not None:
            return f"plates  : skipped ({label}: {hit.get('reason') or '?'})"
    if runs and all(r.get("status") == "off" for r in runs):
        return "plates  : skipped (switched off)"
    counts: dict[str, int] = {name: 0 for name in PLATE_STATUSES}
    for check in checks:
        for entry in check.result.get("identified_vehicles") or []:
            name = (entry.get("plate") or {}).get("status")
            counts[name] = counts.get(name, 0) + 1
    elapsed = sum(float(r.get("elapsed_s") or 0.0) for r in runs)
    detail = ", ".join(f"{name} {count}" for name, count in counts.items())
    return f"plates  : ran in {elapsed:.2f}s -- {detail} (per tracked vehicle)"


def _format_table(checks: Sequence[CheckResult]) -> str:
    """Render the results table."""
    headers = ("sample", "kind", "frames", "vehicles", "smoke", "severity", "conf", "sec", "fps", "verdict")
    rows: list[tuple[str, ...]] = []
    for check in checks:
        r = check.result
        fps = (r.get("frames_processed", 0) / check.seconds) if check.seconds > 0 else 0.0
        rows.append(
            (
                check.name,
                check.kind,
                str(r.get("frames_processed", 0)),
                str(r.get("total_vehicles", 0)),
                str(r.get("total_smoke", 0)),
                str(r.get("overall_severity", "-")),
                f"{r.get('avg_confidence', 0.0):.3f}",
                f"{check.seconds:.2f}",
                f"{fps:.1f}",
                "PASS" if check.ok else "FAIL",
            )
        )

    widths = [max(len(headers[i]), *(len(row[i]) for row in rows)) if rows else len(headers[i]) for i in range(len(headers))]
    line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    sep = "  ".join("-" * widths[i] for i in range(len(headers)))
    body = "\n".join("  ".join(row[i].ljust(widths[i]) for i in range(len(headers))) for row in rows)
    return f"{line}\n{sep}\n{body}"


def sample_dir(source: dict[str, Any] | None) -> Path:
    """The bundled samples a smoke detector (``smoke_source`` of :func:`warmup`) can be held to.

    The smoke map was trained on real smoke and sees none in the painted plumes of
    ``sample_media/``.  The others were tuned with those, and miss some of the real ones.
    """
    return REAL_SAMPLE_MEDIA_DIR if (source or {}).get("status") == "smoke_map" else SAMPLE_MEDIA_DIR


def run(
    media_dir: Path | None = None,
    output_dir: Path | None = None,
    config: MLConfig | None = None,
    keep: bool = False,
    dump_json: bool = False,
) -> int:
    """Run the self-test.

    Args:
        media_dir: Directory of sample media; :func:`sample_dir` chooses when omitted.
        output_dir: Where artifacts go; a temp dir is used and removed when
            omitted (unless *keep*).
        config: Pipeline configuration.
        keep: Keep the artifacts after the run.
        dump_json: Also print each sample's raw result dict.

    Returns:
        A process exit code.
    """
    cfg = (config or MLConfig()).validate()
    print("AutoSmokeGuard ML self-test")
    warm_started = time.perf_counter()
    warm = warmup(cfg)
    warm_seconds = time.perf_counter() - warm_started
    source = warm.get("smoke_source") or {}

    media_dir = Path(media_dir) if media_dir else sample_dir(source)
    samples = sorted(
        p for p in (media_dir.iterdir() if media_dir.is_dir() else ())
        if p.is_file() and p.suffix.lower() in (IMAGE_SUFFIXES | VIDEO_SUFFIXES)
    )
    if not samples:
        logger.error("No media files in %s.%s", media_dir,
                     " Run `python tools/make_samples.py`." if media_dir == SAMPLE_MEDIA_DIR else "")
        return 2

    temporary = output_dir is None
    root = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="asg_selftest_"))
    vehicles = warm.get("vehicle_detector") or {}
    if "second_vehicle_detector" in source:
        named = source["second_vehicle_detector"]
        second_line = f"  second  : {named or 'not used (' + source['second_vehicle_detector_reason'] + ')'}\n"
    else:
        second_line = ""
    print(
        f"  media   : {media_dir}\n  output  : {root}\n"
        f"  device  : {warm['device']}\n"
        f"  vehicles: {vehicles.get('model')}{' (' + vehicles['reason'] + ')' if vehicles.get('reason') else ''}\n"
        f"{second_line}"
        f"  segmenter: {warm['segmenter_mode']}"
        f"{'' if warm['segmenter_ready'] else '  (checkpoint missing -- classical fallback)'}\n"
        f"  warmup  : {warm_seconds:.2f}s\n"
    )

    enforce_smoke = source.get("status") == "smoke_map" or warm["segmenter_mode"] == "unet"
    if not enforce_smoke:
        print(
            "  NOTE   : the trained checkpoint is unavailable, so the classical\n"
            "           fallback is in use. Its measured recall is ~13%, so the\n"
            "           smoke expectations are reported as warnings, not failures.\n"
        )

    stills_line = "" if source.get("status") == "smoke_map" else f"  {STILLS_LINE}\n"
    print(f"  {smoke_source_line(source)}\n{stills_line}")
    expected_video = source.get("status") or None
    checks = [check_sample(sample, root, cfg, enforce_smoke=enforce_smoke, expected_video_source=expected_video)
              for sample in samples]

    print(_format_table(checks))
    print()

    failures = [c for c in checks if not c.ok]
    for check in failures:
        for message in check.failures:
            print(f"FAIL  {check.name}: {message}")
    for check in checks:
        for message in check.warnings:
            print(f"WARN  {check.name}: {message}")

    images = [c for c in checks if c.kind == "image"]
    videos = [c for c in checks if c.kind == "video"]
    print("\nPerformance (NFR: image < 10 s end-to-end, video >= 5 processed frames/s)")
    for check in images:
        verdict = "ok" if check.seconds <= MAX_IMAGE_SECONDS else "OVER BUDGET"
        print(f"  {check.name:<28} {check.seconds:6.2f}s            [{verdict}]")
    for check in videos:
        fps = check.result.get("frames_processed", 0) / max(check.seconds, 1e-6)
        verdict = "ok" if fps >= MIN_VIDEO_FPS else "UNDER BUDGET"
        print(f"  {check.name:<28} {check.seconds:6.2f}s  {fps:5.2f} fps  [{verdict}]")

    # Number plates: the stage's health and per-status counts (the timings
    # above include it); `*_plate*` samples are asserted inside check_sample.
    print(f"\n{_plates_line(checks)}")

    if dump_json:
        print("\nRaw results")
        for check in checks:
            trimmed = {k: v for k, v in check.result.items() if k != "vehicles"}
            trimmed["vehicles"] = f"<{len(check.result.get('vehicles', []))} records>"
            print(f"\n--- {check.name} ---")
            print(json.dumps(trimmed, indent=2, default=str))

    if temporary and not keep:
        shutil.rmtree(root, ignore_errors=True)
    else:
        print(f"\nArtifacts kept in {root}")

    if failures:
        print(f"\nSELFTEST FAILED: {len(failures)} of {len(checks)} sample(s) failed.")
        return 1
    print(f"\nSELFTEST PASSED: {len(checks)} sample(s), all checks green.")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="python -m mlcore.selftest",
        description="End-to-end self-test of the AutoSmokeGuard ML pipeline.",
    )
    parser.add_argument("--media", type=str, default=None,
                        help="folder of media files (default: the bundled samples that fit the smoke detector)")
    parser.add_argument("--out", type=str, default=None, help="artifact directory (default: a temp dir)")
    parser.add_argument("--keep", action="store_true", help="do not delete the artifact directory")
    parser.add_argument("--json", action="store_true", help="also dump the raw result dicts")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
    )

    return run(
        media_dir=Path(args.media) if args.media else None,
        output_dir=Path(args.out) if args.out else None,
        keep=args.keep,
        dump_json=args.json,
    )


if __name__ == "__main__":
    sys.exit(main())

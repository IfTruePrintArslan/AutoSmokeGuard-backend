"""The plate-reading runtime: availability checks and the two ONNX wrappers.

``mlcore.plates`` runs two committed MIT models through onnxruntime directly
(no fast-plate-ocr / open-image-models at runtime).  The golden tests pin the
wrappers to what those reference libraries produce on the committed fixtures
(``tests/fixtures/plates/golden.json``, recorded by
``tests/fixtures/plates/make_fixtures.py golden`` in a throwaway venv).
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from mlcore.config import (
    PLATE_ASSET_SHA256,
    PLATE_DETECTOR_WEIGHTS,
    PLATE_OCR_CONFIG,
    PLATE_OCR_WEIGHTS,
    MLConfig,
)
from mlcore.plates import runtime
from mlcore.plates.detector import PlateDetector, decode_detections, letterbox
from mlcore.plates.ocr import PlateOCR, decode_plates
from mlcore.plates.runtime import PlateRuntimeStatus, plate_runtime_status

BACKEND_DIR = Path(__file__).resolve().parents[1]
COMMITTED_ASSETS = BACKEND_DIR / "ml_assets" / "anpr"
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "plates"
GOLDEN = json.loads((FIXTURES / "golden.json").read_text(encoding="utf-8"))

DETECTOR_NAME = "yolo-v9-t-512-license-plate-end2end.onnx"
OCR_NAME = "cct_s_v2_global.onnx"
OCR_CONFIG_NAME = "cct_s_v2_global_plate_config.yaml"


def _cfg_for(directory: Path) -> MLConfig:
    return MLConfig(
        plate_detector_weights=str(directory / DETECTOR_NAME),
        plate_ocr_weights=str(directory / OCR_NAME),
        plate_ocr_config=str(directory / OCR_CONFIG_NAME),
    )


@pytest.fixture
def fake_onnxruntime(monkeypatch):
    """Let the status check see an importable onnxruntime on any platform."""
    monkeypatch.setitem(sys.modules, "onnxruntime", types.ModuleType("onnxruntime"))


def _imread(path: Path) -> np.ndarray:
    import cv2

    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert img is not None, path
    return img


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


# ===========================================================================
# Config: paths, pins and knobs
# ===========================================================================

def test_plate_config_defaults_and_paths():
    cfg = MLConfig()
    assert cfg.plate_enabled is True
    assert cfg.plate_confidence_threshold == 0.99   # measured on P-LPCD (Task 7, R18)
    assert cfg.plate_det_conf == 0.40
    assert cfg.plate_crops_per_track == 4
    assert PLATE_DETECTOR_WEIGHTS.name == DETECTOR_NAME
    assert PLATE_OCR_WEIGHTS.name == OCR_NAME
    assert PLATE_OCR_CONFIG.name == OCR_CONFIG_NAME
    for path in (PLATE_DETECTOR_WEIGHTS, PLATE_OCR_WEIGHTS, PLATE_OCR_CONFIG):
        assert path.parent.name == "anpr"
    assert cfg.plate_detector_weights == str(PLATE_DETECTOR_WEIGHTS)
    assert cfg.plate_ocr_weights == str(PLATE_OCR_WEIGHTS)
    assert cfg.plate_ocr_config == str(PLATE_OCR_CONFIG)


def test_plate_config_coerces_and_clamps():
    cfg = MLConfig.from_dict({
        "plate_enabled": "off", "plate_confidence_threshold": "0.1",
        "plate_det_conf": 5, "plate_crops_per_track": "50",
    }).validate()
    assert cfg.plate_enabled is False
    assert cfg.plate_confidence_threshold == 0.30
    assert cfg.plate_det_conf == 0.99
    assert cfg.plate_crops_per_track == 4
    cfg = MLConfig(plate_confidence_threshold=2.0, plate_crops_per_track=0).validate()
    assert cfg.plate_confidence_threshold == 0.99
    assert cfg.plate_crops_per_track == 1


def _marker_env(sys_platform, machine, release, version):
    """A complete PEP 508 environment, so nothing leaks in from this machine."""
    system = {"linux": "Linux", "win32": "Windows", "darwin": "Darwin"}[sys_platform]
    return {
        "implementation_name": "cpython",
        "implementation_version": "3.12.8",
        "os_name": "nt" if sys_platform == "win32" else "posix",
        "platform_machine": machine,
        "platform_python_implementation": "CPython",
        "platform_release": release,
        "platform_system": system,
        "platform_version": version,
        "python_full_version": "3.12.8",
        "python_version": "3.12",
        "sys_platform": sys_platform,
    }


#: (environment, onnxruntime installed?) -- real platform strings.
MARKER_CASES = [
    # Linux kernel releases are not PEP 440 versions; pip < 26 used to raise on them.
    (_marker_env("linux", "x86_64", "6.11.0-1018-azure",
                 "#18~24.04.1-Ubuntu SMP Sat Jun 28 04:46:03 UTC 2025"), True),
    (_marker_env("linux", "aarch64", "6.10.14-linuxkit",
                 "#1 SMP Thu Oct 24 19:28:55 UTC 2024"), True),
    (_marker_env("win32", "AMD64", "2022Server", "10.0.20348"), True),
    (_marker_env("win32", "AMD64", "10", "10.0.19045"), True),
    # macOS 13 (Darwin 22) on Apple Silicon: no wheel.
    (_marker_env("darwin", "arm64", "22.6.0",
                 "Darwin Kernel Version 22.6.0: Wed Jul  5 22:17:35 PDT 2023; "
                 "root:xnu-8796.141.3~6/RELEASE_ARM64_T8112"), False),
    (_marker_env("darwin", "arm64", "21.6.0",
                 "Darwin Kernel Version 21.6.0: Mon Aug 22 20:20:07 PDT 2022; "
                 "root:xnu-8020.140.49~2/RELEASE_ARM64_T8101"), False),
    # macOS 14 and 26 (Darwin 23 / 25) on Apple Silicon: wheel exists.
    (_marker_env("darwin", "arm64", "23.4.0",
                 "Darwin Kernel Version 23.4.0: Fri Mar 15 00:10:42 PDT 2024; "
                 "root:xnu-10063.101.17~1/RELEASE_ARM64_T6020"), True),
    (_marker_env("darwin", "arm64", "25.5.0",
                 "Darwin Kernel Version 25.5.0: Tue Oct 14 21:52:13 PDT 2025; "
                 "root:xnu-12377.41.6~2/RELEASE_ARM64_T6041"), True),
    # Intel Mac: no wheel at all.
    (_marker_env("darwin", "x86_64", "24.0.0",
                 "Darwin Kernel Version 24.0.0: Tue Sep 24 23:39:07 PDT 2024; "
                 "root:xnu-11215.1.12~1/RELEASE_X86_64"), False),
]


def _onnxruntime_requirement():
    from packaging.requirements import Requirement

    lines = [line.split(" #")[0].strip()
             for line in (BACKEND_DIR / "requirements.txt").read_text(encoding="utf-8").splitlines()]
    (line,) = [line for line in lines if line.startswith("onnxruntime")]
    return Requirement(line)          # raises on an invalid PEP 508 marker


def test_onnxruntime_requirement_is_skipped_where_no_wheel_exists():
    # onnxruntime 1.32's macOS wheels are arm64-only and need macOS 14
    # (Darwin 23): elsewhere on macOS pip must skip it, never fail the install.
    req = _onnxruntime_requirement()
    assert str(req.specifier) == "==1.32.0"
    for env, installed in MARKER_CASES:
        assert req.marker.evaluate(env) is installed, env


def test_onnxruntime_marker_never_compares_platform_release_as_a_version():
    """pip < 26 evaluates every clause, and an ordering comparison on
    platform_release raises InvalidVersion on a Linux kernel string such as
    ``6.11.0-1018-azure`` -- which broke ``pip install`` in the Docker image
    (python:3.12-slim ships pip 25).  String tests only."""
    marker = str(_onnxruntime_requirement().marker)
    ordering = r"(<=|>=|<|>)"
    assert not re.search(rf"platform_release\s*{ordering}", marker), marker
    assert not re.search(rf"{ordering}\s*platform_release", marker), marker
    assert not re.search(rf"platform_version\s*{ordering}|{ordering}\s*platform_version", marker), marker


def test_committed_plate_assets_match_their_pinned_checksums():
    assert set(PLATE_ASSET_SHA256) == {DETECTOR_NAME, OCR_NAME, OCR_CONFIG_NAME}
    for name, digest in PLATE_ASSET_SHA256.items():
        data = (COMMITTED_ASSETS / name).read_bytes()
        assert hashlib.sha256(data).hexdigest() == digest, name


# ===========================================================================
# plate_runtime_status
# ===========================================================================

def test_status_reports_missing_runtime(monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)   # import -> ImportError
    status = plate_runtime_status(MLConfig())
    assert status == PlateRuntimeStatus(available=False, reason="onnxruntime is not installed")


def test_status_reports_missing_and_corrupt_model(tmp_path, fake_onnxruntime):
    cfg = _cfg_for(tmp_path)
    assert plate_runtime_status(cfg) == PlateRuntimeStatus(
        False, f"model file missing: {DETECTOR_NAME}")

    for name in (DETECTOR_NAME, OCR_NAME, OCR_CONFIG_NAME):
        shutil.copyfile(COMMITTED_ASSETS / name, tmp_path / name)
    assert plate_runtime_status(cfg) == PlateRuntimeStatus(True, "")

    (tmp_path / OCR_CONFIG_NAME).unlink()
    assert plate_runtime_status(cfg) == PlateRuntimeStatus(
        False, f"model file missing: {OCR_CONFIG_NAME}")
    shutil.copyfile(COMMITTED_ASSETS / OCR_CONFIG_NAME, tmp_path / OCR_CONFIG_NAME)

    corrupt = tmp_path / "corrupt"
    corrupt.mkdir()
    for name in (DETECTOR_NAME, OCR_NAME, OCR_CONFIG_NAME):
        shutil.copyfile(COMMITTED_ASSETS / name, corrupt / name)
    data = bytearray((corrupt / OCR_NAME).read_bytes())
    data[len(data) // 2] ^= 0xFF
    (corrupt / OCR_NAME).write_bytes(bytes(data))
    assert plate_runtime_status(_cfg_for(corrupt)) == PlateRuntimeStatus(
        False, f"model checksum mismatch: {OCR_NAME}")


def test_status_rejects_a_file_without_a_pinned_checksum(tmp_path, fake_onnxruntime):
    for name in (DETECTOR_NAME, OCR_NAME, OCR_CONFIG_NAME):
        shutil.copyfile(COMMITTED_ASSETS / name, tmp_path / name)
    shutil.copyfile(COMMITTED_ASSETS / OCR_NAME, tmp_path / "finetuned.onnx")
    cfg = _cfg_for(tmp_path)
    cfg.plate_ocr_weights = str(tmp_path / "finetuned.onnx")
    assert plate_runtime_status(cfg) == PlateRuntimeStatus(
        False, "model checksum mismatch: finetuned.onnx")


def test_status_hashes_each_file_once_per_process(tmp_path, fake_onnxruntime, monkeypatch):
    for name in (DETECTOR_NAME, OCR_NAME, OCR_CONFIG_NAME):
        shutil.copyfile(COMMITTED_ASSETS / name, tmp_path / name)
    calls = []
    real = runtime._hash_file
    monkeypatch.setattr(runtime, "_hash_file", lambda p: calls.append(p) or real(p))
    cfg = _cfg_for(tmp_path)
    for _ in range(3):
        assert plate_runtime_status(cfg).available
    assert len(calls) == 3

    # A file replaced in place (new size/mtime) is hashed again, not trusted.
    target = tmp_path / OCR_CONFIG_NAME
    target.write_bytes(target.read_bytes() + b"\n# edited\n")
    assert plate_runtime_status(cfg) == PlateRuntimeStatus(
        False, f"model checksum mismatch: {OCR_CONFIG_NAME}")
    assert len(calls) == 4


def test_status_is_available_with_the_committed_assets():
    pytest.importorskip("onnxruntime")
    assert plate_runtime_status(_cfg_for(COMMITTED_ASSETS)) == PlateRuntimeStatus(True, "")


def _run_status_module(extra_env):
    env = {**os.environ, "ASG_WORKER_BOOTSTRAP": "False", **extra_env}
    return subprocess.run(
        [sys.executable, "-m", "mlcore.plates.runtime"], cwd=BACKEND_DIR, env=env,
        capture_output=True, text=True, timeout=180,
    )


def _ort_importable() -> bool:
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def test_status_module_prints_one_line_and_honours_asg_ml_assets(tmp_path):
    proc = _run_status_module({"ASG_ML_ASSETS": str(tmp_path)})
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert len(lines) == 1, proc.stdout
    # Importing mlcore must not pull mlcore.plates.runtime in before runpy
    # executes it as __main__ (it would run twice and warn on stderr).
    assert "found in sys.modules" not in proc.stderr, proc.stderr
    if _ort_importable():
        assert lines[0] == f"plate reading: unavailable (model file missing: {DETECTOR_NAME})"
    else:
        assert lines[0] == "plate reading: unavailable (onnxruntime is not installed)"


def test_status_module_reports_available_with_the_committed_assets(monkeypatch):
    pytest.importorskip("onnxruntime")
    monkeypatch.delenv("ASG_ML_ASSETS", raising=False)
    proc = _run_status_module({})
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == ["plate reading: available"]


# ===========================================================================
# Pure pre/post-processing (no onnxruntime needed)
# ===========================================================================

def test_letterbox_matches_the_yolo_v9_reference_geometry():
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    out, ratio, (dw, dh) = letterbox(img, 512)
    assert out.shape == (512, 512, 3)
    assert ratio == pytest.approx(1.28)
    assert (dw, dh) == (0.0, 64.0)
    assert (out[:64] == 114).all() and (out[-64:] == 114).all()

    out, ratio, (dw, dh) = letterbox(np.zeros((320, 240, 3), dtype=np.uint8), 512)
    assert out.shape == (512, 512, 3)
    assert (dw, dh) == (64.0, 0.0)


def test_decode_detections_unletterboxes_filters_sorts_and_clips():
    # rows: [batch, x1, y1, x2, y2, class, score] in letterboxed 512x512 space
    raw = np.array([
        [0, 10, 64 + 10, 100, 64 + 40, 0, 0.55],
        [0, 200, 64 + 100, 300, 64 + 140, 0, 0.90],
        [0, 50, 64 + 50, 60, 64 + 60, 0, 0.20],        # below threshold
        [0, -20, 64 + 300, 530, 64 + 400, 0, 0.60],    # spills past the image
    ], dtype=np.float32)
    boxes = decode_detections(raw, ratio=1.28, pad=(0.0, 64.0), image_hw=(300, 400), conf=0.40)
    assert [b[4] for b in boxes] == pytest.approx([0.90, 0.60, 0.55])
    assert boxes[0][:4] == (156, 78, 234, 109)
    assert boxes[1][:4] == (0, 234, 400, 300)
    assert boxes[2][:4] == (7, 7, 78, 31)
    assert all(isinstance(v, int) for b in boxes for v in b[:4])
    assert all(isinstance(b[4], float) for b in boxes)


def test_decode_detections_handles_no_rows():
    empty = np.zeros((0, 7), dtype=np.float32)
    assert decode_detections(empty, ratio=1.0, pad=(0.0, 0.0), image_hw=(10, 10), conf=0.4) == []


def test_decode_plates_strips_trailing_pad_and_its_confidences():
    alphabet = "AB1_"
    probs = np.zeros((2, 4, 4), dtype=np.float32)
    # "AB1" + pad, then "1" + pad + "A" + pad (an inner pad is kept, like the reference)
    for i, (idx, p) in enumerate([(0, .9), (1, .8), (2, .7), (3, .99)]):
        probs[0, i, idx] = p
    for i, (idx, p) in enumerate([(2, .6), (3, .5), (0, .4), (3, .95)]):
        probs[1, i, idx] = p
    out = decode_plates(probs, alphabet, "_")
    assert out[0][0] == "AB1"
    assert out[0][1] == pytest.approx((0.9, 0.8, 0.7))
    assert out[1][0] == "1_A"
    assert out[1][1] == pytest.approx((0.6, 0.5, 0.4))
    assert all(isinstance(c, float) for _, confs in out for c in confs)


def test_wrappers_load_nothing_until_used(tmp_path):
    # Construction must be cheap and must not touch onnxruntime: Task 3 builds
    # the reader once per analysis, after plate_runtime_status said yes.
    detector = PlateDetector(tmp_path / "missing.onnx")
    assert detector.detect(np.zeros((0, 10, 3), dtype=np.uint8)) == []
    ocr = PlateOCR(tmp_path / "missing.onnx", COMMITTED_ASSETS / OCR_CONFIG_NAME)
    assert ocr.read_many([]) == []


class _Arg:
    def __init__(self, name, shape):
        self.name, self.shape = name, shape


class _FakeSession:
    """Stands in for onnxruntime.InferenceSession (records how it is used)."""

    def __init__(self, inputs, outputs, result):
        self._inputs, self._outputs, self._result = inputs, outputs, result
        self.fed = []

    def get_inputs(self):
        return self._inputs

    def get_outputs(self):
        return self._outputs

    def run(self, names, feeds):
        self.fed.append((names, {k: v.copy() for k, v in feeds.items()}))
        (tensor,) = feeds.values()
        return [self._result(tensor)]


def _fake_detector_session():
    return _FakeSession([_Arg("images", [1, 3, 512, 512])], [_Arg("output0", ["batch", 7])],
                        lambda x: np.zeros((0, 7), dtype=np.float32))


def _fake_ocr_session(vocab=37):
    def result(x):
        probs = np.zeros((len(x), 10, vocab), dtype=np.float32)
        probs[:, :, vocab - 1] = 1.0            # every slot is the pad
        probs[:, 0, 10] = 2.0                   # ... except slot 0 = "A"
        return probs
    return _FakeSession([_Arg("input", ["N", 64, 128, 3])],
                        [_Arg("plate", ["N", 10, vocab]), _Arg("region", ["N", 66])], result)


def test_wrappers_create_their_session_once_across_threads(monkeypatch):
    import threading
    import time

    from mlcore.plates import detector as detector_module
    from mlcore.plates import ocr as ocr_module

    made = []

    def slow(factory):
        def create(path):
            made.append(path)
            time.sleep(0.05)                    # widen the race window
            return factory()
        return create

    monkeypatch.setattr(detector_module, "create_session", slow(_fake_detector_session))
    monkeypatch.setattr(ocr_module, "create_session", slow(_fake_ocr_session))
    detector = PlateDetector(COMMITTED_ASSETS / DETECTOR_NAME)
    ocr = PlateOCR(COMMITTED_ASSETS / OCR_NAME, COMMITTED_ASSETS / OCR_CONFIG_NAME)
    image = np.full((60, 90, 3), 200, dtype=np.uint8)
    results = []

    def work():
        results.append((detector.detect(image), ocr.read_many([image, image[:0]])))

    threads = [threading.Thread(target=work) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(made) == 2
    assert results == [([], [("A", (2.0,)), ("", ())])] * 8


def test_wrappers_feed_the_models_the_reference_tensors(monkeypatch):
    from mlcore.plates import detector as detector_module
    from mlcore.plates import ocr as ocr_module

    det_session, ocr_session = _fake_detector_session(), _fake_ocr_session()
    monkeypatch.setattr(detector_module, "create_session", lambda path: det_session)
    monkeypatch.setattr(ocr_module, "create_session", lambda path: ocr_session)
    image = np.zeros((300, 400, 3), dtype=np.uint8)
    image[..., 0] = 255                                     # pure blue in BGR
    PlateDetector(Path("x.onnx")).detect(image)
    names, feeds = det_session.fed[0]
    assert names == ["output0"]
    tensor = feeds["images"]
    assert tensor.shape == (1, 3, 512, 512) and tensor.dtype == np.float32
    assert tensor.flags.c_contiguous
    # RGB order, scaled to [0, 1], grey 114 letterbox bands above and below.
    assert tensor[0, 2, 256, 256] == 1.0 and tensor[0, 0, 256, 256] == 0.0
    assert tensor[0, 0, 10, 256] == pytest.approx(114 / 255)

    PlateOCR(Path("x.onnx"), COMMITTED_ASSETS / OCR_CONFIG_NAME).read_many([image])
    names, feeds = ocr_session.fed[0]
    assert names == ["plate"]
    tensor = feeds["input"]
    assert tensor.shape == (1, 64, 128, 3) and tensor.dtype == np.uint8
    assert (tensor[0, :, :, 2] == 255).all() and (tensor[0, :, :, 0] == 0).all()


def test_ocr_refuses_a_model_that_does_not_fit_its_config(monkeypatch):
    from mlcore.plates import ocr as ocr_module

    monkeypatch.setattr(ocr_module, "create_session", lambda path: _fake_ocr_session(vocab=36))
    ocr = PlateOCR(Path("x.onnx"), COMMITTED_ASSETS / OCR_CONFIG_NAME)
    with pytest.raises(ValueError, match="does not match its config"):
        ocr.read_many([np.zeros((20, 60, 3), dtype=np.uint8)])


def test_ocr_rejects_a_bad_plate_config(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("max_plate_slots: 10\nalphabet: 'AB'\npad_char: '_'\n"
                   "img_height: 64\nimg_width: 128\n", encoding="utf-8")
    with pytest.raises(ValueError):
        PlateOCR(COMMITTED_ASSETS / OCR_NAME, bad)


def test_plate_modules_never_import_torch_or_ultralytics():
    # Code rule (controller ruling R1): the plate stage stays a pure
    # onnxruntime + numpy + OpenCV path.  mlcore/__init__ loads torch for the
    # rest of the package, so this is checked on the source, not sys.modules.
    for path in sorted((BACKEND_DIR / "mlcore" / "plates").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            else:
                continue
            for name in names:
                assert name.split(".")[0] not in {"torch", "torchvision", "ultralytics"}, (
                    f"{path.name} imports {name}")


# ===========================================================================
# Golden parity with the reference libraries (real ONNX inference)
# ===========================================================================

def test_detector_matches_reference_boxes():
    pytest.importorskip("onnxruntime")
    golden = GOLDEN["detector"]
    assert golden["model"] == DETECTOR_NAME
    detector = PlateDetector(COMMITTED_ASSETS / DETECTOR_NAME,
                             conf_threshold=golden["conf_threshold"])
    assert golden["images"], "golden.json has no detector entries"
    for name, expected in golden["images"].items():
        got = detector.detect(_imread(FIXTURES / name))
        assert len(got) == len(expected), (name, got, expected)
        assert [b[4] for b in got] == sorted((b[4] for b in got), reverse=True)
        for want in expected:
            best = max(got, key=lambda b: _iou(b[:4], want["box"]))
            assert _iou(best[:4], want["box"]) >= 0.9, (name, best, want)
            assert abs(best[4] - want["score"]) <= 0.02, (name, best, want)


def test_detector_finds_nothing_on_a_blank_canvas():
    pytest.importorskip("onnxruntime")
    detector = PlateDetector(COMMITTED_ASSETS / DETECTOR_NAME)
    assert detector.detect(np.full((240, 320, 3), 128, dtype=np.uint8)) == []


def test_ocr_matches_reference_text():
    pytest.importorskip("onnxruntime")
    golden = GOLDEN["ocr"]
    assert golden["model"] == OCR_NAME and golden["config"] == OCR_CONFIG_NAME
    names = sorted(golden["images"])
    assert len(names) == 8
    ocr = PlateOCR(COMMITTED_ASSETS / OCR_NAME, COMMITTED_ASSETS / OCR_CONFIG_NAME)
    results = ocr.read_many([_imread(FIXTURES / name) for name in names])
    assert len(results) == len(names)
    for name, (text, confs) in zip(names, results):
        want = golden["images"][name]
        assert text == want["text"], name
        assert len(confs) == len(text), name
        for got_p, want_p in zip(confs, want["char_probs"][:len(text)]):
            assert abs(got_p - want_p) <= 0.01, (name, confs, want["char_probs"])

    # One at a time gives the same answer as the batch.
    single = ocr.read_many([_imread(FIXTURES / names[0])])
    assert single[0][0] == results[0][0]
    assert single[0][1] == pytest.approx(results[0][1], abs=1e-4)

"""The launcher's ML phase reports whether number-plate reading is available.

``phase_ml_assets`` asks the backend interpreter (``python -m
mlcore.plates.runtime``) instead of checking anything itself: the launcher is
standard-library only and the sha256 pins live in ``mlcore/config.py`` alone.
The check is informational -- it never fails the phase.
"""
import pytest

from tools import dev_runner


class _Step:
    def __init__(self):
        self.skipped = None
        self.summary = None
        self.soft_failed = False

    def skip(self, reason):
        self.skipped = reason

    def done(self, summary):
        self.summary = summary

    def problem(self, summary):
        self.soft_failed = True
        self.summary = summary


@pytest.fixture
def ml_launcher(monkeypatch, tmp_path):
    """A Launcher whose ML assets are already present and whose children are faked."""
    assets = tmp_path / 'ml_assets'
    assets.mkdir()
    yolo, yolo_map = assets / 'yolo11n.pt', assets / 'yolo11s.pt'
    for path in (yolo, yolo_map):
        with open(path, 'wb') as handle:
            handle.truncate(2_000_000)
    unet = assets / 'smoke_unet.pt'
    unet.write_bytes(b'weights')
    monkeypatch.setattr(dev_runner, 'ML_ASSETS_DIR', assets)
    monkeypatch.setattr(dev_runner, 'YOLO_WEIGHTS', yolo)
    monkeypatch.setattr(dev_runner, 'YOLO_MAP_WEIGHTS', yolo_map)
    monkeypatch.setattr(dev_runner, 'UNET_WEIGHTS', unet)

    def make(*argv, output='', code=0, raises=None):
        args = dev_runner.build_parser().parse_args(['--backend-only', '--no-color', *argv])
        launcher = dev_runner.Launcher(args)
        launcher.calls = []

        def fake_run(cmd, **kwargs):
            launcher.calls.append((list(cmd), kwargs))
            if raises is not None:
                raise raises
            return code, output

        monkeypatch.setattr(launcher, 'run', fake_run)
        return launcher

    return make


def _run_phase(launcher):
    step = _Step()
    launcher.phase_ml_assets(step)
    return step


def test_available_is_relayed(ml_launcher, capsys):
    launcher = ml_launcher(output='plate reading: available\n')
    step = _run_phase(launcher)
    out = capsys.readouterr().out
    assert 'plate reading: available' in out
    assert step.summary == 'ML assets ready' and not step.soft_failed
    assert launcher.warnings == []

    (cmd, kwargs), = launcher.calls
    assert cmd == launcher.python_cmd('-m', 'mlcore.plates.runtime')
    assert kwargs['env']['ASG_WORKER_BOOTSTRAP'] == 'False'
    assert kwargs['cwd'] == dev_runner.BACKEND_DIR
    assert kwargs['check'] is False


def test_unavailable_is_relayed_as_a_warning_not_a_failure(ml_launcher, capsys):
    # Anything else the interpreter prints (warnings on stderr) is ignored.
    launcher = ml_launcher(output='SomeWarning: noise\n'
                                  'plate reading: unavailable (onnxruntime is not installed)\n')
    step = _run_phase(launcher)
    out = capsys.readouterr().out
    assert 'plate reading: unavailable (onnxruntime is not installed)' in out
    assert 'noise' not in out
    assert step.summary == 'ML assets ready' and not step.soft_failed
    assert launcher.warnings == ['plate reading: unavailable (onnxruntime is not installed)']


@pytest.mark.parametrize('kwargs', [
    {'output': 'Traceback (most recent call last):\nImportError: torch', 'code': 1},
    {'raises': dev_runner.LauncherError('plate reading check timed out after 120s')},
])
def test_a_broken_check_never_fails_the_phase(ml_launcher, capsys, kwargs):
    launcher = ml_launcher(**kwargs)
    step = _run_phase(launcher)
    out = capsys.readouterr().out
    assert 'plate reading: unavailable (the status check failed)' in out
    assert step.summary == 'ML assets ready' and not step.soft_failed


def test_skip_ml_skips_the_plate_check_too(ml_launcher, capsys):
    launcher = ml_launcher('--skip-ml', output='plate reading: available\n')
    step = _run_phase(launcher)
    assert step.skipped == '--skip-ml'
    assert launcher.calls == []
    assert 'plate reading' not in capsys.readouterr().out


def test_the_launcher_carries_no_copy_of_the_plate_checksums():
    source = (dev_runner.TOOLS_DIR / 'dev_runner.py').read_text(encoding='utf-8')
    from mlcore.config import PLATE_ASSET_SHA256
    for digest in PLATE_ASSET_SHA256.values():
        assert digest not in source

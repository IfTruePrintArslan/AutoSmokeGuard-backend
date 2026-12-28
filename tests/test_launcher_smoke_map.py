"""The launcher and the smoke map: fetch its backbone, then report it as the detector in use.

Two phases follow each other and neither fails the launch: ``phase_smoke_map``
downloads the backbone (``tools/fetch_smoke_map.py``, faked here), ``phase_dbnet`` the
fallback detector's checkpoint, and then the backend says which detector will really
run.  ``test_launcher_dbnet.py`` covers the second phase by itself.
"""
import pytest

from mlcore import smoke_cver
from tools import dev_runner, fetch_dbnet, fetch_smoke_map

from .test_launcher_dbnet import ready_banner
from .test_launcher_plate_check import _Step

MAP_READY = ('smoke detector: smoke map (photos and videos)\n'
             'smoke map on mps: photos; in videos every sampled frame\n'
             'vehicle detector: yolo11s\n'
             'helper boxes: on (low-confidence vehicle boxes, smoke step only)\n')
NO_MAP = ('smoke map not used: smoke map backbone not found (dinov3_vits16.safetensors); '
          'fetch it with: python tools/fetch_smoke_map.py')
DBNET_INSTEAD = (f'smoke detector: DB-Net confirmed (video) (fallback: {NO_MAP})\n'
                 'DB-Net on cpu: every other sampled frame, regions carried over in between\n')
NEITHER = ('smoke detector: SmokeUNet exhaust ROI (fallback: DB-Net weights not found (Coarse2fine.pth); '
           f'fetch them with: python tools/fetch_dbnet.py; {NO_MAP})\n')


@pytest.fixture
def launcher(monkeypatch, tmp_path):
    """A launcher whose two downloads and status check are scripted; ``fetches`` lists the files asked for."""
    monkeypatch.setattr(dev_runner, 'SMOKE_MAP_BACKBONE', tmp_path / 'ml_assets/smoke_map/dinov3_vits16.safetensors')
    monkeypatch.setattr(dev_runner, 'DBNET_WEIGHTS', tmp_path / 'ml_assets/dbnet/Coarse2fine.pth')
    monkeypatch.setattr(dev_runner, 'ENV_FILE', tmp_path / 'no.env')
    monkeypatch.delenv('ASG_ML_ASSETS', raising=False)

    def make(*argv, output=MAP_READY, map_error=None, dbnet_error=None, present=False):
        fetches = []
        for module, error in ((fetch_smoke_map, map_error), (fetch_dbnet, dbnet_error)):
            def ensure(path, error=error, **kwargs):
                fetches.append(path)
                if error is not None:
                    raise error
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b'x' * 10)
                return 'downloaded'

            monkeypatch.setattr(module, 'verified', lambda path: present)
            monkeypatch.setattr(module, 'ensure', ensure)
        made = dev_runner.Launcher(dev_runner.build_parser().parse_args(['--backend-only', '--no-color', *argv]))
        monkeypatch.setattr(made, 'run', lambda cmd, **kwargs: (0, output))
        made.fetches = fetches
        return made

    return make


def run_phases(launcher):
    """Both phases, as the plan runs them; their summaries."""
    summaries = []
    for phase in (launcher.phase_smoke_map, launcher.phase_dbnet):
        step = _Step()
        phase(step)
        assert not step.soft_failed
        summaries.append(step.skipped or step.summary)
    return summaries


def test_the_launcher_and_the_backend_use_the_same_words():
    assert dev_runner.SMOKE_STATUS_MAP == smoke_cver.STATUS_MAP == MAP_READY.splitlines()[0]
    assert dev_runner.SMOKE_STATUS_READY == smoke_cver.STATUS_READY


def test_both_files_are_fetched_and_the_map_is_reported(launcher, capsys):
    made = launcher()
    assert run_phases(made) == ['backbone ready', 'smoke map (photos and videos)']
    out = capsys.readouterr().out
    assert made.fetches == [dev_runner.SMOKE_MAP_BACKBONE, dev_runner.DBNET_WEIGHTS]
    assert 'downloading dinov3_vits16.safetensors from Hugging Face' in out and fetch_smoke_map.BACKBONE_URL in out
    assert 'smoke detector: smoke map (photos and videos)' in out and 'helper boxes: on' in out
    assert 'vehicle detector: yolo11s' in out
    assert made.warnings == [] and 'WEAKER' not in ready_banner(made, capsys)


def test_the_banner_names_real_footage_to_try_the_app_with(launcher, monkeypatch, tmp_path, capsys):
    """The smoke in ``sample_media/`` is painted, and the map reports none there."""
    (tmp_path / 'real').mkdir()
    (tmp_path / 'real' / 'a.jpg').write_bytes(b'')
    monkeypatch.setattr(dev_runner, 'REAL_SAMPLE_MEDIA_DIR', tmp_path / 'real')
    assert f'{tmp_path / "real"}  (1 file)' in ready_banner(launcher(), capsys)
    monkeypatch.setattr(dev_runner, 'REAL_SAMPLE_MEDIA_DIR', tmp_path / 'gone')
    monkeypatch.setattr(dev_runner, 'SAMPLE_MEDIA_DIR', tmp_path / 'painted')
    assert f'{tmp_path / "painted"}  (not generated)' in ready_banner(launcher(), capsys)


def test_a_verified_file_is_not_downloaded_again(launcher, capsys):
    made = launcher(present=True)
    assert run_phases(made)[0] == 'backbone ready'
    assert made.fetches == [] and 'Smoke map: dinov3_vits16.safetensors already present' in capsys.readouterr().out


def test_without_the_backbone_dbnet_stands_in_and_the_banner_says_what_to_do(launcher, capsys):
    made = launcher(map_error=fetch_smoke_map.FetchError('download failed: offline'), output=DBNET_INSTEAD)
    assert run_phases(made) == ['not downloaded', 'DB-Net confirmed (video), fallback']
    assert made.warnings == ['Smoke map weights: download failed: offline', DBNET_INSTEAD.splitlines()[0]]
    assert 'DB-Net on cpu: every other sampled frame' in capsys.readouterr().out
    out = ready_banner(made, capsys)
    assert 'The WEAKER smoke detector is in use.' in out and 'Why: download failed: offline' in out
    assert fetch_smoke_map.BACKBONE_URL in out and dev_runner.rel(dev_runner.SMOKE_MAP_BACKBONE) in out
    assert 'drive.google.com' not in out


def test_with_both_downloads_failed_the_banner_asks_for_the_better_detector(launcher, capsys):
    made = launcher(map_error=fetch_smoke_map.CertificateError('CERTIFICATE_VERIFY_FAILED'),
                    dbnet_error=fetch_dbnet.FetchError('quota exhausted'), output=NEITHER)
    assert run_phases(made) == ['not downloaded', 'shipped smoke path (fallback)']
    out = ready_banner(made, capsys)
    assert 'Why: CERTIFICATE_VERIFY_FAILED' in out and 'SSL_CERT_FILE' in out
    assert fetch_smoke_map.BACKBONE_URL in out and 'drive.google.com' not in out


def test_a_failed_dbnet_download_does_not_matter_while_the_map_runs(launcher, capsys):
    made = launcher(dbnet_error=fetch_dbnet.FetchError('quota exhausted'))
    assert run_phases(made) == ['backbone ready', 'smoke map (photos and videos)']
    assert made.warnings == ['DB-Net weights: quota exhausted'] and 'WEAKER' not in ready_banner(made, capsys)


def test_a_failed_map_download_nobody_asked_for_is_not_blamed(launcher, capsys):
    """``ASG_SMOKE_SOURCE=cver`` with DB-Net missing: its download is the one to repeat."""
    made = launcher(map_error=fetch_smoke_map.FetchError('offline'), dbnet_error=fetch_dbnet.FetchError('no quota'),
                    output='smoke detector: SmokeUNet exhaust ROI (fallback: DB-Net weights not found (Coarse2fine.pth); '
                           'fetch them with: python tools/fetch_dbnet.py)\n')
    run_phases(made)
    out = ready_banner(made, capsys)
    assert 'Why: no quota' in out and 'drive.google.com' in out and 'huggingface.co' not in out


@pytest.mark.parametrize('error', [RuntimeError('something unexpected'), IsADirectoryError(21, 'Is a directory')])
def test_no_error_of_the_download_fails_the_launch(launcher, error):
    made = launcher(map_error=error, output=DBNET_INSTEAD)
    assert run_phases(made)[0] == 'not downloaded' and made.warnings[0].startswith('Smoke map weights: ')


def test_skip_ml_skips_both(launcher):
    made = launcher('--skip-ml')
    assert run_phases(made) == ['--skip-ml', '--skip-ml'] and made.fetches == []


def test_the_backbone_goes_where_the_server_will_look(launcher, monkeypatch, tmp_path):
    env_file = tmp_path / 'backend.env'
    env_file.write_text(f'ASG_ML_ASSETS={tmp_path / "elsewhere"}\n', encoding='utf-8')
    monkeypatch.setattr(dev_runner, 'ENV_FILE', env_file)
    made = launcher()
    run_phases(made)
    assert made.fetches[0] == tmp_path / 'elsewhere' / 'smoke_map' / 'dinov3_vits16.safetensors'

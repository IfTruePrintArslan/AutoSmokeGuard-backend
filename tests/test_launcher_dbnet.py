"""The launcher's DB-Net phase: fetch the checkpoint, then say which smoke detector runs.

Here the smoke map is out of the picture (``ASG_SMOKE_SOURCE=cver`` or its file is
missing); the phase before this one and what the map changes: ``test_launcher_smoke_map.py``.

The phase never fails the launch.  The download is ``tools/fetch_dbnet.py``
(faked here); which detector the analysis will really use is answered by the
backend interpreter (``python -m mlcore.smoke_cver``), because it holds the
sha256 pin, the device and the configuration.
"""
import http.client
import re

import pytest

from tools import dev_runner, fetch_dbnet
from .test_launcher_plate_check import _Step

READY = ('smoke detector: DB-Net confirmed (video)\n'
         'DB-Net on cpu: every other sampled frame, regions carried over in between\n'
         'helper boxes: off\n'
         'stills: SmokeUNet exhaust-ROI path (DB-Net confirmation is multi-frame evidence '
         'and has no validation on still images)\n')
FALLBACK = ('smoke detector: SmokeUNet exhaust ROI (fallback: DB-Net weights not found '
            '(Coarse2fine.pth); fetch them with: python tools/fetch_dbnet.py)\n')


@pytest.fixture
def dbnet_launcher(monkeypatch, tmp_path):
    weights = tmp_path / 'ml_assets' / 'dbnet' / 'Coarse2fine.pth'
    monkeypatch.setattr(dev_runner, 'DBNET_WEIGHTS', weights)
    monkeypatch.setattr(dev_runner, 'ENV_FILE', tmp_path / 'no.env')
    monkeypatch.delenv('ASG_ML_ASSETS', raising=False)
    fetches = []

    def make(*argv, present=True, output=READY, raises=None, fetch_error=None):
        monkeypatch.setattr(fetch_dbnet, 'verified', lambda path: present)

        def ensure(path, **kwargs):
            fetches.append(path)
            if fetch_error is not None:
                raise fetch_error
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'x' * 10)
            return 'downloaded'

        monkeypatch.setattr(fetch_dbnet, 'ensure', ensure)
        args = dev_runner.build_parser().parse_args(['--backend-only', '--no-color', *argv])
        launcher = dev_runner.Launcher(args)
        launcher.calls = []
        launcher.fetches = fetches

        def fake_run(cmd, **kwargs):
            launcher.calls.append((list(cmd), kwargs))
            if raises is not None:
                raise raises
            return 0, output

        monkeypatch.setattr(launcher, 'run', fake_run)
        return launcher

    return make


def run_phase(launcher):
    step = _Step()
    launcher.phase_dbnet(step)
    return step


def test_present_weights_are_not_downloaded_and_ready_is_relayed(dbnet_launcher, capsys):
    launcher = dbnet_launcher()
    step = run_phase(launcher)
    out = capsys.readouterr().out
    assert 'already present (sha256 verified)' in out
    assert 'smoke detector: DB-Net confirmed (video)' in out
    assert 'helper boxes: off' in out and 'stills: SmokeUNet exhaust-ROI path' in out
    assert launcher.fetches == [] and launcher.warnings == []
    assert step.summary == 'DB-Net confirmed (video)' and not step.soft_failed

    (cmd, kwargs), = launcher.calls
    assert cmd == launcher.python_cmd('-m', 'mlcore.smoke_cver')
    assert kwargs['env']['ASG_WORKER_BOOTSTRAP'] == 'False'
    assert kwargs['cwd'] == dev_runner.BACKEND_DIR
    assert kwargs['check'] is False


def test_missing_weights_are_downloaded(dbnet_launcher, capsys):
    launcher = dbnet_launcher(present=False)
    step = run_phase(launcher)
    out = capsys.readouterr().out
    assert launcher.fetches == [dev_runner.DBNET_WEIGHTS]
    assert "downloading Coarse2fine.pth from the authors' Google Drive link" in out
    assert 'sha256 verified' in out
    assert step.summary == 'DB-Net confirmed (video)'


def test_a_failed_download_warns_and_the_launch_goes_on(dbnet_launcher, capsys):
    launcher = dbnet_launcher(present=False, output=FALLBACK,
                              fetch_error=fetch_dbnet.FetchError('download failed: offline'))
    step = run_phase(launcher)
    out = capsys.readouterr().out
    assert 'DB-Net weights: download failed: offline' in out
    assert launcher.warnings == ['DB-Net weights: download failed: offline', FALLBACK.strip()]
    assert step.summary == 'shipped smoke path (fallback)' and not step.soft_failed


@pytest.mark.parametrize('kwargs', [
    {'output': 'Traceback (most recent call last):\nImportError: torch'},
    {'raises': dev_runner.LauncherError('smoke detector check timed out after 300s')},
])
def test_a_broken_status_check_never_fails_the_phase(dbnet_launcher, capsys, kwargs):
    launcher = dbnet_launcher(**kwargs)
    step = run_phase(launcher)
    assert 'smoke detector: unknown (the status check failed)' in capsys.readouterr().out
    assert step.summary == 'shipped smoke path (fallback)' and not step.soft_failed


def test_skip_ml_skips_the_download_and_the_check(dbnet_launcher, capsys):
    launcher = dbnet_launcher('--skip-ml', present=False)
    step = run_phase(launcher)
    assert step.skipped == '--skip-ml'
    assert launcher.calls == [] and launcher.fetches == []
    assert 'DB-Net' not in capsys.readouterr().out


def test_the_phase_follows_the_other_ml_asset_phases(dbnet_launcher):
    plan = [handler.__name__ for _title, handler in dbnet_launcher().build_plan()]
    first = plan.index('phase_ml_assets')
    assert plan[first:first + 3] == ['phase_ml_assets', 'phase_smoke_map', 'phase_dbnet']
    frontend = dev_runner.Launcher(dev_runner.build_parser().parse_args(['--frontend-only', '--no-color']))
    assert 'phase_dbnet' not in [h.__name__ for _t, h in frontend.build_plan()]


@pytest.mark.parametrize('error', [
    http.client.IncompleteRead(b'', 1000),
    RuntimeError('something unexpected'),
    IsADirectoryError(21, 'Is a directory'),
], ids=['http-protocol', 'unexpected', 'disk'])
def test_no_download_error_ever_fails_the_launch(dbnet_launcher, capsys, error):
    launcher = dbnet_launcher(present=False, output=FALLBACK, fetch_error=error)
    step = run_phase(launcher)
    out = capsys.readouterr().out
    assert 'DB-Net weights:' in out
    assert launcher.warnings[0].startswith('DB-Net weights:')
    assert step.summary == 'shipped smoke path (fallback)' and not step.soft_failed



def test_asg_ml_assets_from_backend_env_is_honoured(dbnet_launcher, monkeypatch, tmp_path):
    assets = tmp_path / 'assets-from-env-file'
    env_file = tmp_path / 'backend.env'
    env_file.write_text(f'DATABASE_URL=postgresql://x\nASG_ML_ASSETS={assets}\n', encoding='utf-8')
    monkeypatch.setattr(dev_runner, 'ENV_FILE', env_file)
    launcher = dbnet_launcher(present=False)
    expected = assets / 'dbnet' / 'Coarse2fine.pth'
    assert launcher.dbnet_weights() == expected

    run_phase(launcher)
    assert launcher.fetches == [expected]                      # downloaded where the server will look
    assert launcher.warnings == []
    (_cmd, kwargs), = launcher.calls
    assert kwargs['env']['ASG_ML_ASSETS'] == str(assets)       # and the status child checks there too


def test_a_relative_env_value_is_relative_to_backend_and_the_process_env_wins(dbnet_launcher, monkeypatch,
                                                                              tmp_path):
    env_file = tmp_path / 'backend.env'
    env_file.write_text('ASG_ML_ASSETS=assets\n', encoding='utf-8')
    monkeypatch.setattr(dev_runner, 'ENV_FILE', env_file)
    launcher = dbnet_launcher()
    assert launcher.dbnet_weights() == dev_runner.BACKEND_DIR / 'assets' / 'dbnet' / 'Coarse2fine.pth'

    monkeypatch.setenv('ASG_ML_ASSETS', str(tmp_path / 'from-shell'))   # like load_dotenv: no override
    assert launcher.ml_assets_env() == {}
    assert launcher.dbnet_weights() == dev_runner.DBNET_WEIGHTS


def test_an_empty_process_value_wins_over_backend_env_like_on_the_server(dbnet_launcher, monkeypatch,
                                                                       tmp_path):
    env_file = tmp_path / 'backend.env'
    env_file.write_text(f'ASG_ML_ASSETS={tmp_path / "from-file"}\n', encoding='utf-8')
    monkeypatch.setattr(dev_runner, 'ENV_FILE', env_file)
    monkeypatch.setenv('ASG_ML_ASSETS', '')        # set but empty: load_dotenv keeps it -> default dir
    launcher = dbnet_launcher()
    assert launcher.ml_assets_env() == {}
    assert launcher.dbnet_weights() == dev_runner.DBNET_WEIGHTS


def test_an_interpolated_env_value_is_not_guessed(dbnet_launcher, monkeypatch, tmp_path, capsys):
    env_file = tmp_path / 'backend.env'
    env_file.write_text('ASG_ML_ASSETS=${HOME}/asg-assets\n', encoding='utf-8')
    monkeypatch.setattr(dev_runner, 'ENV_FILE', env_file)
    launcher = dbnet_launcher()
    assert launcher.dbnet_weights() == dev_runner.DBNET_WEIGHTS
    assert launcher.ml_assets_env() == {}
    run_phase(launcher)
    (_cmd, kwargs), = launcher.calls
    assert 'ASG_ML_ASSETS' not in kwargs['env'] or kwargs['env']['ASG_ML_ASSETS'] != '${HOME}/asg-assets'
    warned = [w for w in launcher.warnings if 'interpolation' in w]
    assert len(warned) == 1, 'warned once, not per lookup'


def status_check_env(launcher):
    run_phase(launcher)
    (_cmd, kwargs), = launcher.calls
    return kwargs['env']


def test_the_status_check_sees_the_settings_of_backend_env(dbnet_launcher, monkeypatch, tmp_path):
    """Else it would describe another configuration than the server, which reads the file, runs with."""
    wanted = {'ASG_SMOKE_SOURCE': 'unet', 'ASG_SMOKE_HELPER_BOXES': 'on', 'ASG_FORCE_CPU': '1', 'ASG_DBNET_STRIDE': '2'}
    for key in wanted:
        monkeypatch.delenv(key, raising=False)
    env_file = tmp_path / 'backend.env'
    env_file.write_text('SECRET_KEY=x\nASG_WORKER_BOOTSTRAP=True\n# ASG_DBNET_WEIGHTS=/not/this\n'
                        'ASG_SMOKE_SOURCE=cver\nASG_SMOKE_HELPER_BOXES="on"  \nexport ASG_FORCE_CPU=1\n'
                        'ASG_DBNET_STRIDE=2 # every other frame\nASG_SMOKE_SOURCE=unet\n', encoding='utf-8')
    monkeypatch.setattr(dev_runner, 'ENV_FILE', env_file)
    env = status_check_env(dbnet_launcher())
    assert {key: env.get(key) for key in wanted} == wanted
    assert env['ASG_WORKER_BOOTSTRAP'] == 'False' and 'ASG_DBNET_WEIGHTS' not in env


def test_the_process_environment_wins_over_backend_env(dbnet_launcher, monkeypatch, tmp_path):
    env_file = tmp_path / 'backend.env'
    env_file.write_text('ASG_SMOKE_HELPER_BOXES=on\nASG_SMOKE_SOURCE=unet\n', encoding='utf-8')
    monkeypatch.setattr(dev_runner, 'ENV_FILE', env_file)
    monkeypatch.setenv('ASG_SMOKE_HELPER_BOXES', 'off')
    monkeypatch.setenv('ASG_SMOKE_SOURCE', '')
    env = status_check_env(dbnet_launcher())
    assert (env['ASG_SMOKE_HELPER_BOXES'], env['ASG_SMOKE_SOURCE']) == ('off', '')


def test_every_setting_the_models_read_is_passed_on():
    config = (dev_runner.BACKEND_DIR / 'mlcore' / 'config.py').read_text(encoding='utf-8')
    names = set(re.findall(r'environ\.get\("(ASG_\w+)"', config))
    assert {'ASG_SMOKE_HELPER_BOXES', 'ASG_SMOKE_SOURCE', 'ASG_ML_ASSETS', 'ASG_FORCE_CPU'} <= names
    assert [name for name in names if not name.startswith(dev_runner.MLCORE_ENV)] == []


# --------------------------------------------------------------------------- #
# the end-of-start-up message
# --------------------------------------------------------------------------- #
def ready_banner(launcher, capsys):
    capsys.readouterr()
    launcher.print_ready_banner()
    return capsys.readouterr().out


def test_the_ready_banner_says_the_weaker_detector_is_in_use_and_how_to_fix_it(dbnet_launcher, capsys):
    launcher = dbnet_launcher(present=False, output=FALLBACK,
                              fetch_error=fetch_dbnet.FetchError('download failed: offline'))
    run_phase(launcher)
    out = ready_banner(launcher, capsys)
    assert 'The WEAKER smoke detector is in use' in out
    assert 'Why: download failed: offline' in out
    assert 'start the app again' in out
    assert 'https://drive.google.com/file/d/%s' % fetch_dbnet.DBNET_DRIVE_ID in out
    assert dev_runner.rel(dev_runner.DBNET_WEIGHTS) in out
    assert 'certificate' not in out


def test_a_certificate_failure_explains_the_certificate_fix(dbnet_launcher, capsys):
    launcher = dbnet_launcher(present=False, output=FALLBACK,
                              fetch_error=fetch_dbnet.CertificateError('CERTIFICATE_VERIFY_FAILED'))
    run_phase(launcher)
    out = ready_banner(launcher, capsys)
    assert 'Install Certificates.command' in out and 'SSL_CERT_FILE' in out


def test_a_fallback_without_a_download_problem_gives_the_backend_reason(dbnet_launcher, capsys):
    launcher = dbnet_launcher(output='smoke detector: SmokeUNet exhaust ROI (fallback: DB-Net check failed '
                                     '(RuntimeError))\n')
    run_phase(launcher)
    out = ready_banner(launcher, capsys)
    assert 'The WEAKER smoke detector is in use' in out
    assert 'Why: DB-Net check failed (RuntimeError)' in out
    assert 'drive.google.com' not in out, 'the weights are there; downloading them again would not help'


@pytest.mark.parametrize('kwargs', [{}, {'present': False}], ids=['already-present', 'downloaded'])
def test_no_such_message_when_dbnet_is_ready(dbnet_launcher, capsys, kwargs):
    launcher = dbnet_launcher(**kwargs)
    run_phase(launcher)
    assert 'WEAKER' not in ready_banner(launcher, capsys)


def test_an_unknown_detector_is_not_called_weaker(dbnet_launcher, capsys):
    launcher = dbnet_launcher(output='Traceback')
    run_phase(launcher)
    out = ready_banner(launcher, capsys)
    assert 'WEAKER' not in out
    assert 'smoke detector: unknown (the status check failed)' in out

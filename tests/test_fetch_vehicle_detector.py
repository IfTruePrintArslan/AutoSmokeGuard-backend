"""``tools/fetch_vehicle_detector.py``: the download of the second vehicle detector (standard library only).

No network: ``fetch`` takes the opener as a parameter.  How a response becomes a verified
file is ``fetch_dbnet.install``, covered by ``test_fetch_dbnet.py``; here: what is asked
for, where the answer may lead, that every component means the same file, and the
launcher's phase.
"""
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from mlcore import config
from tools import dev_runner, fetch_dbnet, fetch_smoke_map, fetch_vehicle_detector as fetcher

from .test_fetch_dbnet import PAYLOAD, PINS, Opener, Response
from .test_launcher_plate_check import _Step

BACKEND = Path(fetcher.__file__).resolve().parent.parent
NAME = 'yolo26l_objects365.pt'


def test_the_pins_of_the_tool_are_those_of_the_config():
    assert fetcher.WEIGHTS_SHA256 == config.SMOKE_MAP_SECOND_SHA256
    assert fetcher.WEIGHTS_SIZE_BYTES == config.SMOKE_MAP_SECOND_SIZE_BYTES == 54_105_317
    assert fetcher.DEFAULT_DEST == dev_runner.SECOND_DETECTOR_WEIGHTS
    assert fetcher.DEFAULT_DEST == fetch_dbnet.ml_assets_dir() / NAME
    assert config.SMOKE_MAP_SECOND_SHA256 == '9979d8da65b081857af3a049fb3dc40dc66a341e03a99700433400aa9be17800'
    assert fetcher.WEIGHTS_URL == ('https://github.com/ultralytics/assets/releases/download/v8.4.0/'
                                   'yolo26l-objv1-150.pt')


def test_the_pinned_file_is_downloaded_and_installed(tmp_path):
    dest, opener = tmp_path / NAME, Opener(Response(PAYLOAD))
    assert fetcher.ensure(dest, opener=opener, **PINS) == 'downloaded'
    assert dest.read_bytes() == PAYLOAD and opener.urls == [fetcher.WEIGHTS_URL]
    assert fetcher.ensure(dest, opener=Opener(), **PINS) == 'present'


def test_a_wrong_file_is_refused_and_leaves_nothing(tmp_path):
    dest = tmp_path / 'assets' / NAME
    dest.parent.mkdir()
    dest.write_bytes(b'something else')
    with pytest.raises(fetcher.FetchError, match='did not verify'):
        fetcher.ensure(dest, opener=Opener(Response(PAYLOAD[:-1])), **PINS)
    assert list(dest.parent.iterdir()) == []


def redirected(handler, url, target):
    return handler.redirect_request(urllib.request.Request(url), None, 302, 'Found', {}, target)


@pytest.mark.parametrize('target', [
    'https://release-assets.githubusercontent.com/github-production-release-asset/1?sig=x',
    'https://objects.githubusercontent.com/github-production-release-asset-2e65be/1',
    'https://github.com/ultralytics/assets/releases/download/v8.4.0/x.pt',
])
def test_the_redirects_of_github_releases_are_followed(target):
    assert redirected(fetcher.OnlyGitHubReleases(), fetcher.WEIGHTS_URL, target).full_url == target


@pytest.mark.parametrize('target', [
    'http://objects.githubusercontent.com/x', 'https://evil.example/x', 'https://raw.githubusercontent.com/x',
    'https://github.com.evil.example/x', 'https://huggingface.co/x',
])
def test_any_other_redirect_is_refused(target):
    with pytest.raises(fetcher.FetchError, match='unexpected'):
        redirected(fetcher.OnlyGitHubReleases(), fetcher.WEIGHTS_URL, target)


def test_the_hosts_of_github_are_allowed_for_this_file_only():
    assert not any('github' in host for host in fetch_smoke_map.ALLOWED_HOSTS)
    with pytest.raises(fetch_smoke_map.FetchError):
        redirected(fetch_smoke_map.OnlyHuggingFace(), fetch_smoke_map.BACKBONE_URL,
                   'https://objects.githubusercontent.com/x')


def test_exit_codes_and_messages(tmp_path, monkeypatch, capsys):
    def offline(*_a, **_k):
        raise fetcher.FetchError('download failed: offline')

    monkeypatch.setattr(fetcher, 'fetch', offline)
    assert fetcher.main(['--dest', str(tmp_path / NAME)]) == 1
    assert capsys.readouterr().err == 'Second vehicle detector: download failed: offline\n'
    monkeypatch.setattr(fetcher, 'ensure', lambda *_a, **_k: 'present')
    assert fetcher.main(['--dest', str(tmp_path / NAME)]) == 0
    assert f'present ({NAME}, sha256 verified)' in capsys.readouterr().out


def test_it_runs_as_a_plain_script_from_anywhere(tmp_path):
    done = subprocess.run([sys.executable, '-S', str(BACKEND / 'tools' / 'fetch_vehicle_detector.py'), '--help'],
                          cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert '--dest' in done.stdout


def test_the_docker_build_fetches_it_only_when_asked_and_no_local_copy_rides_along():
    """The torch in the image has no GPU support, and there the pipeline leaves the detector out."""
    dockerfile = (BACKEND / 'Dockerfile').read_text(encoding='utf-8')
    assert 'ARG FETCH_SECOND_DETECTOR=0\n' in dockerfile and 'python tools/fetch_vehicle_detector.py' in dockerfile
    assert f'ml_assets/{NAME}*' in (BACKEND / '.dockerignore').read_text(encoding='utf-8')


@pytest.mark.skipif(shutil.which('git') is None or not (BACKEND / '.git').exists(), reason='not a git checkout')
def test_the_file_is_never_committed():
    for name in (NAME, NAME + '.abc.part'):
        done = subprocess.run(['git', 'check-ignore', '-q', f'ml_assets/{name}'], cwd=BACKEND, timeout=60)
        assert done.returncode == 0, name


# --------------------------------------------------------------------------- #
# the launcher
# --------------------------------------------------------------------------- #
@pytest.fixture
def launcher(monkeypatch, tmp_path):
    monkeypatch.setattr(dev_runner, 'SECOND_DETECTOR_WEIGHTS', tmp_path / 'ml_assets' / NAME)
    monkeypatch.setattr(dev_runner, 'ENV_FILE', tmp_path / 'no.env')
    monkeypatch.delenv('ASG_ML_ASSETS', raising=False)

    def make(*argv, error=None):
        fetches = []

        def ensure(path, **_kwargs):
            fetches.append(path)
            if error is not None:
                raise error
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'x')

        monkeypatch.setattr(fetcher, 'verified', lambda path: False)
        monkeypatch.setattr(fetcher, 'ensure', ensure)
        made = dev_runner.Launcher(dev_runner.build_parser().parse_args(['--backend-only', '--no-color', *argv]))
        made.fetches = fetches
        return made

    return make


def test_the_phase_downloads_it_before_the_detectors_are_reported(launcher):
    made = launcher()
    plan = [handler.__name__ for _title, handler in made.build_plan()]
    assert plan.index('phase_second_detector') < plan.index('phase_dbnet')
    step = _Step()
    made.phase_second_detector(step)
    assert step.summary == 'second vehicle detector ready' and made.fetches == [dev_runner.SECOND_DETECTOR_WEIGHTS]


def test_a_failed_download_never_fails_the_launch(launcher):
    made, step = launcher(error=fetcher.FetchError('offline')), _Step()
    made.phase_second_detector(step)
    assert not step.soft_failed and step.summary == 'not downloaded'
    assert made.warnings == ['Second vehicle detector weights: offline']


def test_skip_ml_skips_it(launcher):
    made, step = launcher('--skip-ml'), _Step()
    made.phase_second_detector(step)
    assert step.skipped == '--skip-ml' and made.fetches == []

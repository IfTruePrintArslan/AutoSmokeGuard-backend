"""``tools/fetch_smoke_map.py``: the download of the smoke map's backbone (standard library only).

No network: ``fetch`` takes the opener as a parameter.  How a response becomes a
verified file (temporary file, size and hash checks, deadline, permissions) is
``fetch_dbnet.install``, covered by ``test_fetch_dbnet.py``; here: what is asked for,
where the answer may lead, and that every component means the same file.
"""
import http.client
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from tools import dev_runner, fetch_dbnet, fetch_smoke_map

from .test_fetch_dbnet import PAYLOAD, PINS, Opener, Response

BACKEND = Path(fetch_smoke_map.__file__).resolve().parent.parent


@pytest.fixture
def dest(tmp_path):
    return tmp_path / 'smoke_map' / 'dinov3_vits16.safetensors'


def test_the_pinned_file_is_downloaded_and_installed(dest):
    opener = Opener(Response(PAYLOAD))
    assert fetch_smoke_map.fetch(dest, opener=opener, **PINS) == len(PAYLOAD)
    assert dest.read_bytes() == PAYLOAD and [p.name for p in dest.parent.iterdir()] == [dest.name]
    assert opener.urls == [fetch_smoke_map.BACKBONE_URL]


def test_the_address_names_a_fixed_revision():
    assert re.fullmatch(r'https://huggingface\.co/timm/vit_small_patch16_dinov3\.lvd1689m/resolve/[0-9a-f]{40}/'
                        r'model\.safetensors', fetch_smoke_map.BACKBONE_URL)


def test_the_request_says_nothing_about_the_user(dest):
    """Python's default headers only: no user agent of ours, no token, no cookie, no query."""
    seen = []

    def opener(request, timeout=None):
        seen.append(request)
        return Response(PAYLOAD)

    fetch_smoke_map.fetch(dest, opener=opener, **PINS)
    (request,) = seen
    assert request.header_items() == [] and request.data is None and '?' not in request.full_url


@pytest.mark.parametrize('answer, message', [
    (Response(PAYLOAD[:-1]), 'did not verify'),
    (Response(PAYLOAD[:-1] + b'X'), 'did not verify'),
    (Response(PAYLOAD * 3), 'larger than expected'),
    (Response(b'<html>not found</html>', 'text/html'), 'did not verify'),
    (urllib.error.URLError('no route to host'), 'download failed'),
    (http.client.RemoteDisconnected('closed'), 'download failed'),
], ids=['short', 'altered', 'too long', 'a web page', 'offline', 'disconnected'])
def test_a_failed_download_gives_a_readable_error_and_leaves_nothing(dest, answer, message):
    with pytest.raises(fetch_smoke_map.FetchError, match=message):
        fetch_smoke_map.fetch(dest, opener=Opener(answer), **PINS)
    assert list(dest.parent.iterdir()) == []


# --------------------------------------------------------------------------- #
# redirects
# --------------------------------------------------------------------------- #
def redirected(target):
    request = urllib.request.Request(fetch_smoke_map.BACKBONE_URL)
    return fetch_smoke_map.OnlyHuggingFace().redirect_request(request, None, 302, 'Found', {}, target)


@pytest.mark.parametrize('target', [
    'https://us.aws.cdn.hf.co/xet-bridge-us/x/y?signature=1', 'https://cdn-lfs.hf.co/repos/x',
    'https://cdn-lfs.huggingface.co/repos/x', 'https://huggingface.co/api/resolve-cache/models/x', 'https://HF.CO/x',
])
def test_redirects_within_hugging_face_are_followed(target):
    assert redirected(target).full_url == target


@pytest.mark.parametrize('target', [
    'http://cdn-lfs.hf.co/repos/x', 'https://evil.example/x', 'https://hf.co.evil.example/x', 'https://nothf.co/x',
    'https://hf.co@evil.example/x', 'https://evil.example/huggingface.co', 'ftp://hf.co/x', 'https:///x',
])
def test_any_other_redirect_is_refused(target):
    with pytest.raises(fetch_smoke_map.FetchError, match='unexpected'):
        redirected(target)


def test_the_real_opener_checks_certificates_and_redirects(dest, monkeypatch):
    context, handlers = object(), []
    monkeypatch.setattr(fetch_dbnet, 'trusted_context', lambda: context)
    monkeypatch.setattr(urllib.request, 'HTTPSHandler', lambda context: ('https', context))

    class Built:
        open = staticmethod(Opener(Response(PAYLOAD)))

    monkeypatch.setattr(urllib.request, 'build_opener', lambda *h: handlers.extend(h) or Built)
    fetch_smoke_map.fetch(dest, **PINS)
    assert handlers[0] == ('https', context) and isinstance(handlers[1], fetch_smoke_map.OnlyHuggingFace)


def test_a_refused_redirect_reaches_the_caller_as_it_is(dest):
    def opener(request, timeout=None):
        return redirected('https://evil.example/x')

    with pytest.raises(fetch_smoke_map.FetchError, match='redirected the download somewhere unexpected'):
        fetch_smoke_map.fetch(dest, opener=opener, **PINS)
    assert list(dest.parent.iterdir()) == []


# --------------------------------------------------------------------------- #
# the command
# --------------------------------------------------------------------------- #
def test_ensure_keeps_a_verified_file_and_replaces_a_wrong_one(dest):
    dest.parent.mkdir()
    dest.write_bytes(PAYLOAD)
    assert fetch_smoke_map.ensure(dest, opener=Opener(), **PINS) == 'present'
    dest.write_bytes(b'something else')
    assert fetch_smoke_map.ensure(dest, opener=Opener(Response(PAYLOAD)), **PINS) == 'downloaded'
    assert dest.read_bytes() == PAYLOAD
    dest.write_bytes(b'something else')
    with pytest.raises(fetch_smoke_map.FetchError):
        fetch_smoke_map.ensure(dest, opener=Opener(urllib.error.URLError('offline')), **PINS)
    assert not dest.exists(), 'a wrong file must not stay where the pipeline looks'


def test_exit_codes_and_messages(dest, monkeypatch, capsys):
    def offline(*_a, **_k):
        raise fetch_smoke_map.FetchError('download failed: offline')

    monkeypatch.setattr(fetch_smoke_map, 'fetch', offline)
    assert fetch_smoke_map.main(['--dest', str(dest)]) == 1
    assert capsys.readouterr().err == 'Smoke map backbone: download failed: offline\n'
    dest.mkdir(parents=True)                                    # a directory where the file should be
    assert fetch_smoke_map.main(['--dest', str(dest)]) == 1
    assert 'Smoke map backbone:' in capsys.readouterr().err
    monkeypatch.setattr(fetch_smoke_map, 'ensure', lambda *_a, **_k: 'present')
    assert fetch_smoke_map.main(['--dest', str(dest)]) == 0
    assert 'present (dinov3_vits16.safetensors, sha256 verified)' in capsys.readouterr().out


def test_it_runs_as_a_plain_script_from_anywhere(tmp_path):
    """The Docker build calls it before anything is installed or importable."""
    done = subprocess.run([sys.executable, '-S', str(BACKEND / 'tools' / 'fetch_smoke_map.py'), '--help'],
                          cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert '--dest' in done.stdout


# --------------------------------------------------------------------------- #
# one file, everywhere
# --------------------------------------------------------------------------- #
def test_pins_and_paths_agree_everywhere():
    from mlcore import config

    assert fetch_smoke_map.BACKBONE_SHA256 == config.SMOKE_MAP_BACKBONE_SHA256
    assert fetch_smoke_map.BACKBONE_SIZE_BYTES == config.SMOKE_MAP_BACKBONE_SIZE_BYTES
    assert fetch_smoke_map.DEFAULT_DEST == config.SMOKE_MAP_BACKBONE == dev_runner.SMOKE_MAP_BACKBONE
    source = (BACKEND / 'ml_assets' / 'smoke_map' / 'SOURCE.md').read_text(encoding='utf-8')
    repository, revision = fetch_smoke_map.BACKBONE_URL.removesuffix('/model.safetensors').split('/resolve/')
    for fact in (repository, revision, config.SMOKE_MAP_BACKBONE_SHA256, config.SMOKE_MAP_HEAD_SHA256,
                 config.SMOKE_MOTION_SHA256):
        assert fact in source, 'SOURCE.md is about other files'


def test_every_component_honours_asg_ml_assets(tmp_path):
    probe = ("from mlcore.config import MLConfig, SMOKE_MAP_BACKBONE\n"
             "from tools import dev_runner, fetch_smoke_map\n"
             "print(SMOKE_MAP_BACKBONE); print(MLConfig().smoke_map_backbone)\n"
             "print(fetch_smoke_map.DEFAULT_DEST); print(dev_runner.SMOKE_MAP_BACKBONE)\n")
    env = {**os.environ, 'ASG_ML_ASSETS': str(tmp_path / 'assets'), 'PYTHONPATH': str(BACKEND)}
    done = subprocess.run([sys.executable, '-c', probe], cwd=BACKEND, env=env, capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == [str(tmp_path / 'assets' / 'smoke_map' / 'dinov3_vits16.safetensors')] * 4


@pytest.mark.parametrize('has_one', [False, True])
@pytest.mark.parametrize('name, path, setting', [
    ('smoke_map_head.pt', 'SMOKE_MAP_HEAD', 'smoke_map_head'),
    ('motion_reader.pt', 'SMOKE_MOTION_WEIGHTS', 'smoke_motion_weights')])
def test_an_assets_folder_without_a_head_gets_the_committed_one(tmp_path, has_one, name, path, setting):
    """The download only brings the backbone, so a folder outside the repository has no head at first."""
    head = tmp_path / 'smoke_map' / name
    if has_one:
        head.parent.mkdir()
        head.write_bytes(b'x')
    probe = f"from mlcore.config import MLConfig, {path}\nprint({path})\nprint(MLConfig().validate().{setting})"
    env = {**os.environ, 'ASG_ML_ASSETS': str(tmp_path), 'PYTHONPATH': str(BACKEND)}
    done = subprocess.run([sys.executable, '-c', probe], cwd=BACKEND, env=env, capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [str(head if has_one else BACKEND / 'ml_assets' / 'smoke_map' / head.name)] * 2


@pytest.mark.skipif(shutil.which('git') is None or not (BACKEND / '.git').exists(), reason='not a git checkout')
@pytest.mark.parametrize('name, ignored', [
    ('dinov3_vits16.safetensors', True), ('dinov3_vits16.safetensors.k3x_9ab2.part', True),
    ('smoke_map_head.pt', False), ('motion_reader.pt', False), ('SOURCE.md', False), ('LICENSE-DINOv3.md', False),
])
def test_only_the_backbone_is_kept_out_of_git(name, ignored):
    done = subprocess.run(['git', 'check-ignore', '--no-index', '-q', f'ml_assets/smoke_map/{name}'], cwd=BACKEND)
    assert done.returncode == (0 if ignored else 1)


def test_the_docker_image_gets_the_backbone_from_the_fetcher_not_from_the_build_folder():
    assert 'ml_assets/smoke_map/*.safetensors*' in (BACKEND / '.dockerignore').read_text().splitlines()
    dockerfile = (BACKEND / 'Dockerfile').read_text()
    assert 'ARG FETCH_SMOKE_MAP=1' in dockerfile and 'python tools/fetch_smoke_map.py' in dockerfile
    assert '--build-arg FETCH_SMOKE_MAP=0' in (BACKEND / '.github' / 'workflows' / 'ci.yml').read_text()

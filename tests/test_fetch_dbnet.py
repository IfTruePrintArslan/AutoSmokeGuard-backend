"""``tools/fetch_dbnet.py``: the DB-Net checkpoint download (standard library only).

No network: ``fetch`` takes the opener as a parameter and these tests hand it
canned responses -- Google Drive's "can't scan this file for viruses" page
(the form the real endpoint returns for a file of this size), then the bytes.
"""
import hashlib
import http.client
import io
import os
import ssl
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.parse
from pathlib import Path

import pytest

from tools import dev_runner, fetch_dbnet

PAYLOAD = b'\x80\x02weights' * 100
SHA = hashlib.sha256(PAYLOAD).hexdigest()
PINS = {'sha256': SHA, 'size': len(PAYLOAD)}

CONFIRM_PAGE = (
    '<!DOCTYPE html><html><head><title>Google Drive - Virus scan warning</title></head><body>'
    '<p class="uc-warning-caption">Google Drive can\'t scan this file for viruses.</p>'
    '<form id="download-form" action="https://drive.usercontent.google.com/download" method="get">'
    '<input type="submit" id="uc-download-link" class="jfk-button" value="Download anyway"/>'
    '<input type="hidden" name="id" value="FILEID"><input type="hidden" name="export" value="download">'
    '<input type="hidden" name="confirm" value="t"><input type="hidden" name="uuid" value="0f1e-uuid">'
    '</form></body></html>'
)


class Response(io.BytesIO):
    def __init__(self, body, content_type='application/octet-stream'):
        super().__init__(body if isinstance(body, bytes) else body.encode())
        self.headers = {'Content-Type': content_type, 'Content-Length': str(len(self.getvalue()))}


class Opener:
    """Hands out canned responses in order and records the requested URLs."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.urls = []

    def __call__(self, request, timeout=None):
        self.urls.append(request.full_url)
        item = self.responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def query(url):
    return dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))


def test_direct_download_is_verified_and_installed(tmp_path):
    dest = tmp_path / 'dbnet' / 'Coarse2fine.pth'
    opener = Opener(Response(PAYLOAD))
    assert fetch_dbnet.fetch(dest, file_id='FILEID', opener=opener, **PINS) == len(PAYLOAD)
    assert dest.read_bytes() == PAYLOAD
    assert not dest.with_name(dest.name + '.part').exists()
    assert query(opener.urls[0]) == {'id': 'FILEID', 'export': 'download'}


def test_large_file_confirmation_page_is_followed(tmp_path):
    dest = tmp_path / 'Coarse2fine.pth'
    opener = Opener(Response(CONFIRM_PAGE, 'text/html; charset=utf-8'), Response(PAYLOAD))
    fetch_dbnet.fetch(dest, file_id='FILEID', opener=opener, **PINS)
    assert dest.read_bytes() == PAYLOAD
    second = opener.urls[1]
    assert second.startswith('https://drive.usercontent.google.com/download?')
    assert query(second) == {'id': 'FILEID', 'export': 'download', 'confirm': 't', 'uuid': '0f1e-uuid'}


def test_confirm_form_parser_ignores_the_submit_button():
    action, fields = fetch_dbnet.confirm_request(CONFIRM_PAGE)
    assert action == 'https://drive.usercontent.google.com/download'
    assert fields == {'id': 'FILEID', 'export': 'download', 'confirm': 't', 'uuid': '0f1e-uuid'}
    assert fetch_dbnet.confirm_request('<html>quota exceeded</html>') is None


@pytest.mark.parametrize('responses, message', [
    ([Response('<html>Too many users have viewed or downloaded this file</html>', 'text/html')],
     'no download confirmation form'),
    ([Response(CONFIRM_PAGE, 'text/html'), Response('<html>sign in</html>', 'text/html')],
     'still returned a web page'),
    ([Response(PAYLOAD[:-1])], 'did not verify'),
    ([Response(PAYLOAD[:-1] + b'X')], 'did not verify'),
    ([urllib.error.URLError('no route to host')], 'download failed'),
])
def test_failures_raise_a_readable_error_and_leave_nothing_behind(tmp_path, responses, message):
    dest = tmp_path / 'dbnet' / 'Coarse2fine.pth'
    with pytest.raises(fetch_dbnet.FetchError, match=message):
        fetch_dbnet.fetch(dest, file_id='FILEID', opener=Opener(*responses), **PINS)
    assert list(dest.parent.iterdir()) == []


def test_an_oversized_download_is_aborted(tmp_path):
    dest = tmp_path / 'dbnet' / 'Coarse2fine.pth'
    with pytest.raises(fetch_dbnet.FetchError, match='larger than expected'):
        fetch_dbnet.fetch(dest, opener=Opener(Response(PAYLOAD * 3)), **PINS)
    assert list(dest.parent.iterdir()) == []


def test_ensure_keeps_a_verified_file_and_replaces_a_wrong_one(tmp_path):
    dest = tmp_path / 'Coarse2fine.pth'
    dest.write_bytes(PAYLOAD)
    opener = Opener()
    assert fetch_dbnet.ensure(dest, opener=opener, **PINS) == 'present'
    assert opener.urls == []

    dest.write_bytes(b'not the checkpoint')
    opener = Opener(Response(PAYLOAD))
    assert fetch_dbnet.ensure(dest, opener=opener, **PINS) == 'downloaded'
    assert dest.read_bytes() == PAYLOAD

    dest.write_bytes(b'not the checkpoint')
    with pytest.raises(fetch_dbnet.FetchError):
        fetch_dbnet.ensure(dest, opener=Opener(urllib.error.URLError('offline')), **PINS)
    assert not dest.exists(), 'a wrong file must not stay where the pipeline looks'


def test_cli_exit_codes(tmp_path, monkeypatch, capsys):
    dest = tmp_path / 'Coarse2fine.pth'

    def offline(*_a, **_k):
        raise fetch_dbnet.FetchError('download failed: offline')

    monkeypatch.setattr(fetch_dbnet, 'fetch', offline)
    assert fetch_dbnet.main(['--dest', str(dest)]) == 1
    assert 'DB-Net weights: download failed: offline' in capsys.readouterr().err

    monkeypatch.setattr(fetch_dbnet, 'ensure', lambda *_a, **_k: 'present')
    assert fetch_dbnet.main(['--dest', str(dest)]) == 0


def test_pins_and_paths_agree_everywhere(settings):
    from mlcore import config

    assert fetch_dbnet.DBNET_SHA256 == config.DBNET_SHA256
    assert fetch_dbnet.DBNET_SIZE_BYTES == config.DBNET_SIZE_BYTES
    assert fetch_dbnet.DBNET_DRIVE_ID == config.DBNET_DRIVE_ID
    # one location rule everywhere ($ASG_ML_ASSETS or backend/ml_assets): see
    # test_every_component_honours_asg_ml_assets for the override
    assert fetch_dbnet.DEFAULT_DEST == config.DBNET_WEIGHTS
    assert dev_runner.DBNET_WEIGHTS == config.DBNET_WEIGHTS
    assert Path(settings.ASG['DBNET_WEIGHTS']) == config.DBNET_WEIGHTS


def test_the_checkpoint_is_kept_out_of_git():
    rules = (Path(fetch_dbnet.__file__).resolve().parent.parent / '.gitignore').read_text().splitlines()
    assert 'ml_assets/dbnet/*' in rules
    assert '!ml_assets/dbnet/SOURCE.md' in rules
    assert not any(rule.startswith('!ml_assets/dbnet/') and rule.endswith('.pth') for rule in rules)


# --------------------------------------------------------------------------- #
# protocol errors, the confirmation URL, deadline, temp files, CLI, location
# --------------------------------------------------------------------------- #
class CutResponse(Response):
    """A chunked body cut off mid-stream: the second read raises IncompleteRead."""

    def __init__(self):
        super().__init__(PAYLOAD)
        self.reads = 0

    def read(self, n=-1):
        self.reads += 1
        if self.reads > 1:
            raise http.client.IncompleteRead(b'', 1000)
        return super().read(n)


@pytest.mark.parametrize('responses', [
    [CutResponse()],
    [http.client.BadStatusLine('garbage')],
    [Response(CONFIRM_PAGE, 'text/html'), http.client.RemoteDisconnected('closed')],
], ids=['incomplete-read', 'bad-status-line', 'disconnect-after-confirm'])
def test_http_protocol_errors_become_fetch_errors_and_leave_nothing(tmp_path, responses):
    dest = tmp_path / 'dbnet' / 'Coarse2fine.pth'
    with pytest.raises(fetch_dbnet.FetchError, match='download failed'):
        fetch_dbnet.fetch(dest, opener=Opener(*responses), **PINS)
    assert list(dest.parent.iterdir()) == []


@pytest.mark.parametrize('action, expected', [
    ('https://drive.usercontent.google.com/download',
     'https://drive.usercontent.google.com/download?id=FILEID&confirm=t'),
    ('/download', 'https://drive.usercontent.google.com/download?id=FILEID&confirm=t'),
    ('https://drive.usercontent.google.com/download?authuser=0',
     'https://drive.usercontent.google.com/download?authuser=0&id=FILEID&confirm=t'),
    ('https://doc-0s-1c.googleusercontent.com/x', 'https://doc-0s-1c.googleusercontent.com/x?id=FILEID&confirm=t'),
])
def test_confirmation_url_is_resolved_and_merged(action, expected):
    assert fetch_dbnet.confirm_url(action, {'id': 'FILEID', 'confirm': 't'}) == expected


@pytest.mark.parametrize('action', [
    'http://drive.usercontent.google.com/download',      # not https
    'https://evil.example/download',
    'https://google.com.evil.example/download',
    'https://notgoogle.com/download',
    'file:///etc/passwd',
    'ftp://drive.google.com/x',
])
def test_confirmation_form_may_only_point_at_google_over_https(tmp_path, action):
    page = CONFIRM_PAGE.replace('https://drive.usercontent.google.com/download', action)
    opener = Opener(Response(page, 'text/html'), Response(PAYLOAD))
    with pytest.raises(fetch_dbnet.FetchError, match='unexpected'):
        fetch_dbnet.fetch(tmp_path / 'Coarse2fine.pth', opener=opener, **PINS)
    assert len(opener.urls) == 1, 'the foreign URL must not be requested'


def test_the_whole_download_has_a_deadline(tmp_path):
    ticks = iter([0.0, 10.0, 10_000.0])
    dest = tmp_path / 'dbnet' / 'Coarse2fine.pth'

    class Slow(Response):
        def read(self, n=-1):
            return super().read(16)

    with pytest.raises(fetch_dbnet.FetchError, match='longer than 15 minutes'):
        fetch_dbnet.fetch(dest, opener=Opener(Slow(PAYLOAD)), clock=lambda: next(ticks), **PINS)
    assert list(dest.parent.iterdir()) == []


def test_each_fetch_writes_its_own_temporary_file(tmp_path):
    dest = tmp_path / 'dbnet' / 'Coarse2fine.pth'
    seen = []

    def progress(got, total):
        seen.extend(p.name for p in dest.parent.iterdir())

    fetch_dbnet.fetch(dest, opener=Opener(Response(PAYLOAD)), progress=progress, **PINS)
    temp = set(seen)
    assert len(temp) == 1
    (name,) = temp
    assert name.startswith('Coarse2fine.pth.') and name.endswith('.part') and name != 'Coarse2fine.pth.part'
    assert sorted(p.name for p in dest.parent.iterdir()) == ['Coarse2fine.pth']


def test_the_file_is_hashed_again_on_disk_before_it_is_installed(tmp_path, monkeypatch):
    dest = tmp_path / 'dbnet' / 'Coarse2fine.pth'
    monkeypatch.setattr(fetch_dbnet, 'sha256_of', lambda path: '0' * 64)   # what is on disk differs
    with pytest.raises(fetch_dbnet.FetchError, match='changed on disk'):
        fetch_dbnet.fetch(dest, opener=Opener(Response(PAYLOAD)), **PINS)
    assert list(dest.parent.iterdir()) == []


def test_cli_reports_a_disk_error_instead_of_a_traceback(tmp_path, capsys):
    dest = tmp_path / 'Coarse2fine.pth'
    dest.mkdir()                                     # a directory where the file should be
    assert fetch_dbnet.main(['--dest', str(dest)]) == 1
    assert 'DB-Net weights:' in capsys.readouterr().err


def test_every_component_honours_asg_ml_assets(tmp_path):
    """mlcore, the fetcher, the launcher and the Django setting agree on where the file lives."""
    backend = Path(fetch_dbnet.__file__).resolve().parent.parent
    probe = (
        "import os, django\n"
        "from mlcore.config import DBNET_WEIGHTS\n"
        "from tools import fetch_dbnet, dev_runner\n"
        "from django.conf import settings\n"
        "print(DBNET_WEIGHTS); print(fetch_dbnet.DEFAULT_DEST); print(dev_runner.DBNET_WEIGHTS)\n"
        "print(settings.ASG['DBNET_WEIGHTS'])\n"
    )
    env = {**os.environ, 'ASG_ML_ASSETS': str(tmp_path / 'assets'), 'PYTHONPATH': str(backend),
           'DJANGO_SETTINGS_MODULE': 'config.settings'}
    done = subprocess.run([sys.executable, '-c', probe], cwd=backend, env=env, capture_output=True, text=True,
                          timeout=300)
    assert done.returncode == 0, done.stderr
    expected = str(tmp_path / 'assets' / 'dbnet' / 'Coarse2fine.pth')
    assert done.stdout.split() == [expected] * 4



@pytest.mark.skipif(os.name == 'nt', reason='POSIX permissions')
def test_the_installed_checkpoint_is_world_readable(tmp_path):
    dest = tmp_path / 'dbnet' / 'Coarse2fine.pth'
    old = os.umask(0o077)
    try:
        fetch_dbnet.fetch(dest, opener=Opener(Response(PAYLOAD)), **PINS)
    finally:
        os.umask(old)
    assert stat.S_IMODE(dest.stat().st_mode) == 0o644


def test_a_new_fetch_removes_only_its_own_stale_temp_files(tmp_path):
    folder = tmp_path / 'dbnet'
    folder.mkdir()
    dest = folder / 'Coarse2fine.pth'
    hour_ago = time.time() - 2 * 3600
    stale = folder / 'Coarse2fine.pth.k3x_9ab2.part'
    fresh = folder / 'Coarse2fine.pth.z81qq0me.part'          # a download still running elsewhere
    legacy = folder / 'Coarse2fine.pth.part'                  # not this fetcher's pattern
    other = folder / 'notes.k3x_9ab2.part'
    for path in (stale, fresh, legacy, other, dest):
        path.write_bytes(b'x')
    for path in (stale, legacy, other, dest):
        os.utime(path, (hour_ago, hour_ago))

    with pytest.raises(fetch_dbnet.FetchError):
        fetch_dbnet.fetch(dest, opener=Opener(urllib.error.URLError('offline')), **PINS)
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        ['Coarse2fine.pth', 'Coarse2fine.pth.z81qq0me.part', 'Coarse2fine.pth.part', 'notes.k3x_9ab2.part'])


@pytest.mark.skipif(os.name == 'nt', reason='POSIX symlinks and permissions')
def test_the_sweep_ignores_symlinks_and_directories(tmp_path):
    folder = tmp_path / 'dbnet'
    folder.mkdir()
    dest = folder / 'Coarse2fine.pth'
    old = time.time() - 2 * 3600
    target = tmp_path / 'precious.bin'
    target.write_bytes(b'keep me')
    os.utime(target, (old, old))
    link = folder / 'Coarse2fine.pth.l1nk0000.part'
    link.symlink_to(target)
    as_dir = folder / 'Coarse2fine.pth.d1r00000.part'
    as_dir.mkdir()
    os.utime(as_dir, (old, old))
    assert fetch_dbnet.remove_stale_temps(dest) == []
    assert link.is_symlink() and target.read_bytes() == b'keep me' and as_dir.is_dir()


@pytest.mark.skipif(os.name == 'nt', reason='POSIX permissions')
def test_a_created_download_directory_is_0755_whatever_the_umask(tmp_path):
    dest = tmp_path / 'assets' / 'dbnet' / 'Coarse2fine.pth'
    old = os.umask(0o077)
    try:
        fetch_dbnet.fetch(dest, opener=Opener(Response(PAYLOAD)), **PINS)
    finally:
        os.umask(old)
    assert stat.S_IMODE(dest.parent.stat().st_mode) == 0o755
    assert stat.S_IMODE(dest.stat().st_mode) == 0o644

    existing = tmp_path / 'mine'
    existing.mkdir(mode=0o700)
    os.chmod(existing, 0o700)
    fetch_dbnet.fetch(existing / 'Coarse2fine.pth', opener=Opener(Response(PAYLOAD)), **PINS)
    assert stat.S_IMODE(existing.stat().st_mode) == 0o700, 'an existing directory keeps its mode'


# --------------------------------------------------------------------------- #
# trusted certificates (python.org's Python for macOS ships without any)
# --------------------------------------------------------------------------- #
def an_empty_store(monkeypatch):
    """What ``ssl.create_default_context()`` returns when Python has no certificate store."""
    monkeypatch.setattr(ssl, 'create_default_context', lambda *_a, **_k: ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT))


def real_bundle():
    certifi = pytest.importorskip('certifi')
    return Path(certifi.where())


def assert_verifies(context):
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname is True


def test_an_empty_certificate_store_is_filled_from_a_trusted_bundle(monkeypatch):
    bundle = real_bundle()
    an_empty_store(monkeypatch)
    monkeypatch.setattr(fetch_dbnet, 'ca_bundles', lambda: [Path('/does/not/exist.pem'), bundle])
    context = fetch_dbnet.trusted_context()
    assert context.cert_store_stats()['x509_ca'] > 50
    assert_verifies(context)


def test_a_working_certificate_store_is_used_as_it_is(monkeypatch, tmp_path):
    own = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    own.load_verify_locations(cafile=str(real_bundle()))
    monkeypatch.setattr(ssl, 'create_default_context', lambda *_a, **_k: own)
    monkeypatch.setattr(fetch_dbnet, 'ca_bundles', lambda: pytest.fail('the own store is enough'))
    assert fetch_dbnet.trusted_context() is own


def test_without_any_bundle_checking_stays_on(monkeypatch, tmp_path):
    an_empty_store(monkeypatch)
    broken = tmp_path / 'broken.pem'
    broken.write_text('not a certificate')
    monkeypatch.setattr(fetch_dbnet, 'ca_bundles', lambda: [broken])
    context = fetch_dbnet.trusted_context()
    assert context.cert_store_stats()['x509_ca'] == 0
    assert_verifies(context)


@pytest.mark.parametrize('layout', ['lib/python3.14/site-packages', 'Lib/site-packages'])
def test_the_backend_virtualenv_bundle_is_found_without_certifi(monkeypatch, tmp_path, layout):
    """The launcher's own Python has no certifi; the virtualenv it just built does."""
    bundle = tmp_path / '.venv' / layout / 'certifi' / 'cacert.pem'
    bundle.parent.mkdir(parents=True)
    bundle.write_text('x')
    monkeypatch.setattr(fetch_dbnet, 'BACKEND_DIR', tmp_path)
    monkeypatch.setitem(sys.modules, 'certifi', None)       # import certifi -> ImportError
    assert fetch_dbnet.ca_bundles()[0].samefile(bundle)


def test_the_download_uses_the_trusted_context(monkeypatch, tmp_path):
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    monkeypatch.setattr(fetch_dbnet, 'trusted_context', lambda: context)
    seen = []

    def urlopen(request, timeout=None, context=None):
        seen.append(context)
        return Response(CONFIRM_PAGE, 'text/html') if len(seen) == 1 else Response(PAYLOAD)

    monkeypatch.setattr(fetch_dbnet.urllib.request, 'urlopen', urlopen)
    fetch_dbnet.fetch(tmp_path / 'Coarse2fine.pth', **PINS)
    assert seen == [context, context], 'both the first request and the confirmed one'


def test_a_certificate_failure_is_recognisable(tmp_path):
    error = urllib.error.URLError(ssl.SSLCertVerificationError(1, 'CERTIFICATE_VERIFY_FAILED'))
    with pytest.raises(fetch_dbnet.CertificateError, match='CERTIFICATE_VERIFY_FAILED'):
        fetch_dbnet.fetch(tmp_path / 'Coarse2fine.pth', opener=Opener(error), **PINS)
    assert issubclass(fetch_dbnet.CertificateError, fetch_dbnet.FetchError)

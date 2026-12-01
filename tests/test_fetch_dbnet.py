"""``tools/fetch_dbnet.py``: the DB-Net checkpoint download (standard library only).

No network: ``fetch`` takes the opener as a parameter and these tests hand it
canned responses -- Google Drive's "can't scan this file for viruses" page
(the form the real endpoint returns for a file of this size), then the bytes.
"""
import hashlib
import io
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
    # mlcore honours ASG_ML_ASSETS; the launcher, the fetcher and the Django
    # setting all use backend/ml_assets
    tail = ('ml_assets', 'dbnet', 'Coarse2fine.pth')
    assert config.DBNET_WEIGHTS.parts[-2:] == tail[1:]
    assert fetch_dbnet.DEFAULT_DEST == dev_runner.DBNET_WEIGHTS
    assert dev_runner.DBNET_WEIGHTS == dev_runner.BACKEND_DIR.joinpath(*tail)
    assert Path(settings.ASG['DBNET_WEIGHTS']) == dev_runner.BACKEND_DIR.joinpath(*tail)


def test_the_checkpoint_is_kept_out_of_git():
    rules = (Path(fetch_dbnet.__file__).resolve().parent.parent / '.gitignore').read_text().splitlines()
    assert 'ml_assets/dbnet/*' in rules
    assert '!ml_assets/dbnet/SOURCE.md' in rules
    assert not any(rule.startswith('!ml_assets/dbnet/') and rule.endswith('.pth') for rule in rules)

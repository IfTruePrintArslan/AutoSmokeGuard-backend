"""``tools/make_samples.py`` must explain itself on a fresh clone."""
import importlib.util
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parent.parent / 'tools' / 'make_samples.py'


@pytest.fixture
def make_samples(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location('_make_samples_under_test', TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class FakeDetector:
        available = True

        def __init__(self, *a, **k):
            pass

    monkeypatch.setattr(module, 'VehicleDetector', FakeDetector)
    monkeypatch.setattr(module, 'COCO128_IMAGES_DIR', tmp_path / 'no-coco')
    monkeypatch.setattr(module, 'DATASETS_DIR', tmp_path / 'no-datasets')
    return module


def test_missing_sources_exit_cleanly_with_an_actionable_message(
        make_samples, tmp_path, capsys):
    rc = make_samples.main(['--out', str(tmp_path / 'out')])

    assert rc != 0
    err = capsys.readouterr().err
    assert 'Missing source photographs' in err
    assert '000000000257.jpg' in err                 # what is missing
    assert 'sample_media' in err and 'already' in err  # you may not need this
    assert 'coco128.zip' in err and 'bus.jpg' in err   # where to get them


def test_build_all_still_raises_a_runtime_error(make_samples, tmp_path):
    with pytest.raises(RuntimeError, match='Missing source photographs'):
        make_samples.build_all(tmp_path / 'out')

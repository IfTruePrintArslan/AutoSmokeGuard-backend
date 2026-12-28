"""The web layer leaves the smoke source to mlcore, hands it the DB-Net checkpoint path and keeps the record.

``build_ml_config`` passes ``ASG['DBNET_WEIGHTS']``; the worker stores the
pipeline's ``smoke_source`` (which detector produced the evidence and, on a
fallback, why) and ``smoke_helper_boxes`` (whether low-confidence boxes took
part) in the run's ``_runtime`` stash next to ``device`` and
``segmenter_mode``.
"""
import pytest
from django.conf import settings

from analysis import services
from analysis.models import AnalysisResult

from .test_analysis import (  # noqa: F401  (fixtures)
    FakePipeline,
    analyze,
    fake_mlcore,
    fake_result,
    inline_worker,
    media,
    media_factory,
)


def test_ml_config_gets_the_dbnet_checkpoint_path():
    config = services.build_ml_config({})
    assert config.dbnet_weights == str(settings.ASG['DBNET_WEIGHTS'])
    assert config.smoke_source == 'smoke_map', 'DB-Net is what takes over when the map is not available'
    assert config.smoke_helper_boxes == 'auto', 'the device decides'


@pytest.mark.django_db
@pytest.mark.parametrize('smoke_source, expected', [
    ({'status': 'fallback', 'detector': 'smokeunet_exhaust_roi',
      'reason': 'DB-Net weights failed the sha256 check (got 0123456789ab...)', 'dbnet_stride': None},
     None),
    (None, {}),
    ('garbage', {}),
])
def test_the_worker_keeps_the_smoke_source_record(auth_client, media, fake_mlcore, smoke_source, expected):
    def result():
        out = fake_result()
        if smoke_source is not None:
            out['smoke_source'] = smoke_source
        return out

    fake_mlcore.analyze_media = FakePipeline(result_factory=result)
    analysis_id = analyze(auth_client, media).json()['analysis_id']
    runtime = AnalysisResult.objects.get(pk=analysis_id).settings_snapshot[services.RUNTIME_KEY]
    assert runtime['smoke_source'] == (smoke_source if expected is None else expected)
    assert runtime['device'] == 'cpu'


@pytest.mark.django_db
@pytest.mark.parametrize('record, expected', [
    ({'used': True, 'failure': None}, {'used': True, 'failure': None}), (None, {}), ('garbage', {}),
])
def test_the_worker_keeps_whether_helper_boxes_were_used(auth_client, media, fake_mlcore, record, expected):
    def result():
        return {**fake_result(), **({} if record is None else {'smoke_helper_boxes': record})}

    fake_mlcore.analyze_media = FakePipeline(result_factory=result)
    analysis_id = analyze(auth_client, media).json()['analysis_id']
    runtime = AnalysisResult.objects.get(pk=analysis_id).settings_snapshot[services.RUNTIME_KEY]
    assert runtime['smoke_helper_boxes'] == expected

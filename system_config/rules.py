"""
Single source of truth for what a valid system configuration looks like.

Three layers enforce these rules and all of them import from here so the
numbers can never drift apart:

* the model (field validators + :meth:`SystemSetting.clean`), which the Django
  admin form runs;
* the DRF serializer behind ``PATCH /api/settings``;
* the analysis pipeline, whose run-time clamps *are* the saved bounds (a
  value the settings screen accepts is a value a run will honour).

This module must stay import-light: ``analysis.services`` and
``system_config.models`` both import it.
"""
import re

from django.core.exceptions import ValidationError

from common.validators import (
    SUPPORTED_IMAGE_EXTENSIONS,
    SUPPORTED_VIDEO_EXTENSIONS,
)

# -- numeric bounds ---------------------------------------------------------

MAX_UPLOAD_MB_MIN = 1
MAX_UPLOAD_MB_MAX = 4096
MAX_VIDEO_SECONDS_MIN = 1
MAX_VIDEO_SECONDS_MAX = 3600
FRAME_SAMPLE_RATE_MIN = 1
FRAME_SAMPLE_RATE_MAX = 60

#: Analyses clamp to these; the saved value must therefore live inside them.
CONFIDENCE_MIN = 0.05
CONFIDENCE_MAX = 0.95
MASK_THRESHOLD_MIN = 0.05
MASK_THRESHOLD_MAX = 0.95

#: Combined plate confidence at/above which a plate reading counts as "read".
PLATE_CONFIDENCE_MIN = 0.30
PLATE_CONFIDENCE_MAX = 0.99
#: Default threshold, measured (``python -m mlcore.training.plates_eval``) on
#: the P-LPCD evaluation split: the lowest threshold in the admin range whose
#: ``read`` precision reached 90% (87 of 96 ``read`` plates exactly right).
#: Chosen on the split it is reported on, so the figure is optimistic.  Must
#: equal ``MLConfig.plate_confidence_threshold``'s default (a test checks).
PLATE_CONFIDENCE_DEFAULT = 0.99

SEVERITY_MIN = 0.0
SEVERITY_MAX = 1.0

#: Default severity band edges, on the scale of ``mlcore.intensity.severity_score``
#: (detector confidence x (0.6 x plume size + 0.4 x plume darkness), 0-1), which
#: ``map_severity_score``, the smoke map's formula, is made to share.
#: Both edges are inclusive: a score at or below ``severity_low_max`` is low,
#: at or below ``severity_moderate_max`` moderate, above it high.  Until
#: system_config migration 0003 the bands applied to a different score (the
#: detection density) with defaults 0.33 / 0.66; that migration moves stored
#: values onto this scale.
SEVERITY_LOW_MAX_DEFAULT = 0.50
SEVERITY_MODERATE_MAX_DEFAULT = 0.65

SEVERITY_LOW_MAX_HELP = (
    'Severity score (0-1) at or below this is "low". The score grows with the '
    'size of the plume and with how dense or dark it is.'
)
SEVERITY_MODERATE_MAX_HELP = (
    'Severity score (0-1) at or below this is "moderate"; above it is "high".'
)

# -- format tokens ----------------------------------------------------------

#: Lower-case letters/digits only, 2-5 characters.
FORMAT_TOKEN_RE = re.compile(r'^[a-z0-9]{2,5}$')

BAD_TOKEN_MESSAGE = (
    '"{value}" is not a valid format token — use lower-case letters/'
    'digits only, 2-5 characters, no dots, slashes or whitespace.'
)
UNSUPPORTED_MESSAGE = '"{value}" is not supported. Supported formats: {supported}.'
EMPTY_MESSAGE = 'At least one format is required.'
SEVERITY_ORDER_MESSAGE = (
    'severity_low_max must be strictly less than severity_moderate_max.'
)


def normalise_tokens(raw_items):
    """Lower-case, dot-strip, whitespace-strip and de-duplicate, in order."""
    tokens = []
    for item in raw_items:
        token = str(item).strip().lstrip('.').lower()
        if token and token not in tokens:
            tokens.append(token)
    return tokens


def check_format_tokens(tokens, whitelist):
    """
    Validate already-normalised ``tokens``; raise ``ValidationError`` on the
    first problem.  Returns ``tokens`` for chaining.
    """
    if not tokens:
        raise ValidationError(EMPTY_MESSAGE, code='empty')
    for token in tokens:
        if not FORMAT_TOKEN_RE.match(token):
            raise ValidationError(
                BAD_TOKEN_MESSAGE.format(value=token), code='bad_token')
        if token not in whitelist:
            raise ValidationError(
                UNSUPPORTED_MESSAGE.format(
                    value=token, supported=', '.join(whitelist)),
                code='unsupported')
    return tokens


def validate_format_csv(value, whitelist):
    """Validate a stored/entered CSV string against ``whitelist``."""
    check_format_tokens(normalise_tokens((value or '').split(',')), whitelist)


def validate_image_formats(value):
    """Model field validator for ``allowed_image_formats``."""
    validate_format_csv(value, SUPPORTED_IMAGE_EXTENSIONS)


def validate_video_formats(value):
    """Model field validator for ``allowed_video_formats``."""
    validate_format_csv(value, SUPPORTED_VIDEO_EXTENSIONS)


def check_severity_order(low, moderate):
    """``low`` must be strictly below ``moderate`` (when both are known)."""
    if low is not None and moderate is not None and low >= moderate:
        raise ValidationError(SEVERITY_ORDER_MESSAGE, code='severity_order')

"""
The time zone a PDF report prints its times in.

The web page shows times in the viewer's own zone.  A PDF is rendered on the
server, often with no browser involved, so the closest match is the zone of
the machine the server runs on, which is the viewer's machine for a local
install.  Any other deployment sets ``ASG_REPORT_TIME_ZONE``.

``TIME_ZONE`` stays UTC and is not used here: it is how the API and the logs
express instants, and Django also applies it to the process (``TZ``), which is
why the machine's zone is read from its zone file and not from ``time``.
"""
import os
from datetime import timezone as dt_timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from django.conf import settings

#: The machine's own zone on Linux and macOS.
LOCALTIME_FILE = Path('/etc/localtime')


def report_time_zone():
    """The ``tzinfo`` for reports; ``None`` means "ask the operating system"."""
    if settings.ASG_REPORT_TIME_ZONE:
        return ZoneInfo(settings.ASG_REPORT_TIME_ZONE)
    if os.name == 'nt':
        # Django does not touch the process zone on Windows, so
        # ``astimezone(None)`` gives the zone chosen in the Control Panel.
        return None
    try:
        with open(LOCALTIME_FILE, 'rb') as handle:
            return ZoneInfo.from_file(handle)
    except (OSError, ValueError):
        return dt_timezone.utc


def to_report_time(value):
    """The aware datetime *value* in the report's time zone."""
    return value.astimezone(report_time_zone())

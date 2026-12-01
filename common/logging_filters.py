"""
Logging filters.

``django.server`` (runserver's request line) logs the raw request target,
query string included, so a ``?plate=`` search term would reach the launcher
log.  :class:`RedactQueryParams` rewrites those values with the same rules
the request-log middleware uses.
"""
import logging
import re

from .middleware import redact_query_string

#: ``?a=1&b=2`` inside a larger string (request line, URL, ...).
_QUERY = re.compile(r'\?([^\s"]+)')


def redact_text(text):
    """Redact sensitive query values anywhere inside ``text``."""
    return _QUERY.sub(lambda m: '?' + redact_query_string(m.group(1)), text)


class RedactQueryParams(logging.Filter):
    """Rewrite sensitive query-string values in a record's msg and args."""

    def filter(self, record):
        if isinstance(record.msg, str):
            record.msg = redact_text(record.msg)
        if isinstance(record.args, tuple):
            record.args = tuple(
                redact_text(a) if isinstance(a, str) else a
                for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {
                k: redact_text(v) if isinstance(v, str) else v
                for k, v in record.args.items()}
        return True

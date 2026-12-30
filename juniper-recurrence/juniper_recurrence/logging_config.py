"""Application logging configuration for the juniper-recurrence service.

Closes the audit's H1 finding: the service previously never configured logging, so
``settings.log_level`` was read by nothing and the app emitted no operational log lines.

:func:`init_logging` is the single entrypoint; the app's lifespan calls it at startup. Logging
runs on juniper-logging either way (PR 3.3 of juniper-ml's logging plan,
``notes/JUNIPER_2026-12-26_JUNIPER-ECOSYSTEM_LOGGING-IMPLEMENTATION-PLAN.md``): the two modes
(``12factor`` writes stdout only, ``custom`` a per-process file and the console), the whole level
table, and the shared text line and JSON object. With the optional ``[observability]`` extra it
goes through :func:`juniper_observability.configure_logging`, whose JSON records also carry
``request_id``; without the extra it calls :func:`juniper_logging.configure` itself.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from juniper_logging import LoggingSetup, configure

if TYPE_CHECKING:
    from juniper_recurrence.settings import Settings

__all__ = ["init_logging"]


def init_logging(settings: Settings) -> LoggingSetup:
    """Configure root logging from ``settings`` (replaces existing handlers; call once at startup).

    ``settings.log_level`` and ``settings.log_format`` are what the settings object resolved from
    an init argument, this service's variables, the project-wide ``JUNIPER_LOG_*`` variables and
    the YAML ``service:`` block, in that order; ``None`` leaves juniper-logging's default (INFO,
    text). The mode, directory, file name and console switch come from
    ``JUNIPER_RECURRENCE_LOG_<PARAM>``, then ``JUNIPER_LOG_<PARAM>``. An unknown value raises
    ``ValueError``. Returns what was decided.
    """
    try:
        from juniper_observability import configure_logging
    except ImportError:
        root = logging.getLogger()
        for handler in root.handlers[:]:
            root.removeHandler(handler)
        return configure(settings.service_name.removeprefix("juniper-"), logger=root, level=settings.log_level, format=settings.log_format)
    return configure_logging(settings.log_level, settings.log_format, settings.service_name)

"""juniper-recurrence-client — HTTP client for the juniper-recurrence service.

A lean ``requests``-based client wrapping the juniper-recurrence FastAPI app's REST surface
(train / predict / cross-validate / inspect / health). Mirrors juniper-data-client and
juniper-cascor-client so consumers (notably juniper-canopy's recurrence backend adapter) drive
every Juniper backend the same way.
"""

from __future__ import annotations

import logging

from juniper_recurrence_client._version import __version__
from juniper_recurrence_client.client import JuniperRecurrenceClient, RequestHook
from juniper_recurrence_client.exceptions import (
    JuniperRecurrenceClientError,
    JuniperRecurrenceConfigurationError,
    JuniperRecurrenceConflictError,
    JuniperRecurrenceConnectionError,
    JuniperRecurrenceNotFoundError,
    JuniperRecurrenceTimeoutError,
    JuniperRecurrenceValidationError,
)

# LR-85 (juniper-ml notes/JUNIPER_2026-12-24_JUNIPER-ECOSYSTEM_LOGGING-REQUIREMENTS.md): a library configures no handler
# and writes no file. The NullHandler on the package's top-level logger keeps a host that configures no logging from
# getting this package's WARNING and ERROR records on stderr through logging's last-resort handler. A host that does
# configure logging gets every record, at the level it sets.
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "__version__",
    "JuniperRecurrenceClient",
    "RequestHook",
    "JuniperRecurrenceClientError",
    "JuniperRecurrenceConnectionError",
    "JuniperRecurrenceTimeoutError",
    "JuniperRecurrenceNotFoundError",
    "JuniperRecurrenceConflictError",
    "JuniperRecurrenceValidationError",
    "JuniperRecurrenceConfigurationError",
]

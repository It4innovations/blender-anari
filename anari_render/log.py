# SPDX-FileCopyrightText: 2026 IT4Innovations, VSB - Technical University of Ostrava
#
# SPDX-License-Identifier: MIT

"""Messages of the extension. Environment: ANARI_RENDER_TRACE=1 traces the export."""

from __future__ import annotations

import logging
import os

_logger = logging.getLogger("anari_render")
_trace = bool(os.environ.get("ANARI_RENDER_TRACE"))


def trace_enabled():
    return _trace


def error(message):
    _logger.error(message)


def warning(message):
    _logger.warning(message)


def info(message):
    _logger.info(message)


def trace(message):
    if _trace:
        print("ANARI " + message, flush=True)


def exception(message):
    """Log an exception which is being handled, with its traceback."""
    _logger.error(message, exc_info=True)

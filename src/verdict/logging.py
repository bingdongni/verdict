"""Structured logging setup built on structlog.

Call ``configure_logging`` once at startup.  Every module obtains its
own logger via ``get_logger(__name__)``.
"""

from __future__ import annotations

import logging
import sys
from typing import Any

import structlog

from verdict.config import get_settings

_configured = False


def configure_logging(*, level: str | None = None, fmt: str | None = None) -> None:
    """Wire structlog processors and stdlib bridge.

    Safe to call multiple times; subsequent calls are no-ops unless
    ``force=True`` (used internally by tests).

    Args:
        level: Override the log level from settings.
        fmt: Override the output format (``json`` or ``console``).
    """
    global _configured  # noqa: PLW0603
    if _configured:
        return

    settings = get_settings()
    effective_level = (level or settings.log_level).upper()
    effective_fmt = fmt or settings.log_format

    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.UnicodeDecoder(),
    ]

    if effective_fmt == "json":
        renderer: Any = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=sys.stderr.isatty())

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )

    formatter = structlog.stdlib.ProcessorFormatter(
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(formatter)

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(effective_level)

    for noisy in ("httpx", "httpcore", "litellm", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    _configured = True


def get_logger(name: str) -> structlog.stdlib.BoundLogger:
    """Return a bound logger for the given module name.

    Lazily triggers ``configure_logging`` on first call so that
    importing a module is enough to get a working logger.
    """
    if not _configured:
        configure_logging()
    return structlog.get_logger(name)

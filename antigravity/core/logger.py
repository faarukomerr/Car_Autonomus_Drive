"""
antigravity.core.logger — Structured logging setup using structlog.
"""

from __future__ import annotations

import logging
import sys

import structlog


def setup_logger(level: str = "INFO", json_format: bool = False) -> None:
    """
    Configure structured logging for the entire application.

    Args:
        level: Log level string ("DEBUG", "INFO", "WARNING", "ERROR").
        json_format: If True, output JSON lines; otherwise, human-readable console output.
    """
    log_level = getattr(logging, level.upper(), logging.INFO)

    if json_format:
        renderer = structlog.processors.JSONRenderer()
    else:
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.StackInfoRenderer(),
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(file=sys.stderr),
        cache_logger_on_first_use=True,
    )

"""Centralized logging configuration for the application."""

import logging
import sys


def configure_logging(debug: bool = True) -> None:
    """Configure the root logger with a consistent format.

    Args:
        debug: If True, sets log level to DEBUG; otherwise INFO.
               In production you almost never want DEBUG-level logs,
               since they can leak sensitive data and hurt performance.
    """
    level = logging.DEBUG if debug else logging.INFO

    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        stream=sys.stdout,
    )
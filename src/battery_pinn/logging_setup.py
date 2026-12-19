"""Logging setup for the command line: one ``battery_pinn`` logger, a level chosen by ``-v``/``-q``."""

import logging
import sys
from typing import Any

__all__ = [
    "LOGGER_NAME",
    "configure_logging",
    "level_for",
    "status_logger",
]

#: Name of the package logger that the command line configures.
LOGGER_NAME = "battery_pinn"


def level_for(verbose: bool = False, quiet: bool = False) -> int:
    """Return the logging level for the flags: DEBUG with ``verbose``, WARNING with ``quiet``, else INFO."""
    if verbose and quiet:
        raise ValueError("verbose and quiet cannot both be set")
    if verbose:
        return logging.DEBUG
    if quiet:
        return logging.WARNING
    return logging.INFO


def configure_logging(verbose: bool = False, quiet: bool = False) -> logging.Logger:
    """Send ``battery_pinn`` log records to stderr at the level the flags ask for.

    Calling it again replaces the handler it installed earlier, so repeated calls
    (as in tests, or several ``main`` calls in one process) never duplicate output.
    Results printed by the commands stay on stdout; only status messages go here.
    """
    logger = logging.getLogger(LOGGER_NAME)
    level = level_for(verbose, quiet)
    for handler in [h for h in logger.handlers if getattr(h, "_battery_pinn_cli", False)]:
        logger.removeHandler(handler)
    handler = logging.StreamHandler(sys.stderr)
    handler._battery_pinn_cli = True  # type: ignore[attr-defined]
    fmt = "%(levelname)s %(name)s: %(message)s" if verbose else "%(message)s"
    handler.setFormatter(logging.Formatter(fmt))
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


class _StdoutStatusHandler(logging.StreamHandler):
    """Print status records to the current ``sys.stdout``, at the level set on the ``battery_pinn`` logger.

    ``sys.stdout`` is looked up for every record (so redirected or captured output works), and the level is
    read from the ``battery_pinn`` logger each time, so ``configure_logging`` (``-v`` / ``-q``) governs it.
    When nobody has set a level, INFO is shown: the package prints its progress without any setup.
    """

    def __init__(self) -> None:
        super().__init__(sys.stdout)

    @property
    def stream(self) -> Any:
        return sys.stdout

    @stream.setter
    def stream(self, value: Any) -> None:  # StreamHandler.__init__ assigns it; the property ignores it
        pass

    def filter(self, record: logging.LogRecord) -> bool:
        threshold = logging.getLogger(LOGGER_NAME).level or logging.INFO
        return record.levelno >= threshold


def status_logger(name: str) -> logging.Logger:
    """Return the ``battery_pinn.<name>`` logger whose records print to stdout with no logging setup.

    For progress lines that library users have always seen (the training status). Records stay out of the
    root logger's handlers, so they are not shown twice if the application configures logging itself; to
    silence them set ``logging.getLogger("battery_pinn").setLevel(logging.WARNING)``.
    """
    logger = logging.getLogger(f"{LOGGER_NAME}.{name}")
    # Checked by attribute, not isinstance: a re-imported copy of this module must not add a second handler.
    if not any(getattr(h, "_battery_pinn_status", False) for h in logger.handlers):
        handler = _StdoutStatusHandler()
        handler._battery_pinn_status = True  # type: ignore[attr-defined]
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
    return logger

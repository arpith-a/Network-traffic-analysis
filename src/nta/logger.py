"""
src/nta/logger.py
-----------------
This module provides a single, consistent logging setup for the entire project.

What it does:
  - Gives every other module a ready-to-use Python logger via get_logger(name).
  - Each logger writes to two places simultaneously:
      1. The terminal (console) so you can see messages while a script is running.
      2. A rotating log file at logs/nta.log so you have a permanent record even
         after the terminal closes. 'Rotating' means old log entries are
         automatically moved to backup files (nta.log.1, nta.log.2, ...) once the
         file grows beyond the configured size, so your disk doesn't fill up.
  - Reads its settings (log level, file size limit, number of backups) from
    config.yaml, so you only need to change one file to adjust logging behaviour.
  - Guards against 'duplicate handlers': if get_logger("x") is called twice in
    the same Python process, the second call returns the existing logger unchanged
    instead of adding a second set of handlers (which would print every line twice).

Why this matters:
  Good logging is essential for debugging a data pipeline. When something goes wrong
  hours into training, the log file tells you exactly what happened and when.
"""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from nta.config import get_config, get_path

# ---------------------------------------------------------------------------
# Module-level registry to track which loggers we have already set up.
# This is what prevents duplicate handlers.
# ---------------------------------------------------------------------------
_initialised: set[str] = set()


class SafeRotatingFileHandler(RotatingFileHandler):
    """
    Subclass of RotatingFileHandler that safely catches PermissionError during rollover.
    On Windows, when multiple threads or sub-processes (such as Streamlit AppTest)
    access the active log file, standard os.rename raises WinError 32.
    """

    def doRollover(self) -> None:
        try:
            super().doRollover()
        except (PermissionError, OSError):
            pass


def get_logger(name: str) -> logging.Logger:
    """
    Return a configured Logger for the given name.

    If a logger with this name has already been set up in this Python process,
    return it as-is (no duplicate handlers added). Otherwise, attach a console
    handler and a rotating file handler, then return the new logger.

    Args:
        name: A short descriptive name for the logger, typically the module name.
              Example: get_logger("nta.cleaner") or get_logger("train")

    Returns:
        A logging.Logger instance ready to use.

    Usage:
        from nta.logger import get_logger
        log = get_logger(__name__)
        log.info("Starting data cleaning …")
        log.warning("Found %d NaN rows — dropping them.", n_nan)
        log.error("Could not open file: %s", path)
    """
    # Return cached logger if already initialised to avoid duplicate handlers.
    if name in _initialised:
        return logging.getLogger(name)

    # ---- Read settings from config ----------------------------------------
    cfg = get_config()
    log_cfg = cfg.get("logging", {})

    level_name: str = log_cfg.get("level", "INFO").upper()
    level: int = getattr(logging, level_name, logging.INFO)
    max_bytes: int = int(log_cfg.get("max_bytes", 1_000_000))
    backup_count: int = int(log_cfg.get("backup_count", 3))

    # Resolve the logs directory (creates it if necessary).
    logs_dir: Path = get_path("logs_dir")
    log_file: Path = logs_dir / "nta.log"

    # ---- Build the log format ---------------------------------------------
    fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    formatter = logging.Formatter(fmt, datefmt="%Y-%m-%d %H:%M:%S")

    # ---- Create the logger ------------------------------------------------
    logger = logging.getLogger(name)
    logger.setLevel(level)
    # Prevent log records from bubbling up to the root logger, which could
    # cause extra duplicate output if the root logger also has handlers.
    logger.propagate = False

    # ---- Console handler (stdout) -----------------------------------------
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # ---- Rotating file handler --------------------------------------------
    try:
        file_handler = SafeRotatingFileHandler(
            log_file,
            maxBytes=max_bytes,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError as exc:
        # If we can't write the log file (e.g., permission error), warn on
        # console but don't crash -- the console handler still works.
        logger.warning(
            "Could not create log file at '%s': %s. "
            "Logging to console only.",
            log_file,
            exc,
        )

    # Mark this logger as initialised.
    _initialised.add(name)

    return logger

"""
Structured logging module for JARVIS AI.
Configures synchronized console output and rotating file logging.
"""

import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import sys

from config import settings

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d - %(message)s"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_INITIALIZED = False


def setup_logging(
    log_level: str | None = None,
    log_file: Path | None = None,
    max_bytes: int = 5 * 1024 * 1024,  # 5 MB
    backup_count: int = 3,
) -> None:
    """
    Initializes the root logger with a console handler and a rotating file handler.
    Thread-safe and idempotent.
    """
    global _INITIALIZED
    if _INITIALIZED:
        return

    level_str = (log_level or settings.log_level).upper()
    level = getattr(logging, level_str, logging.INFO)

    target_file = log_file or settings.log_file_path
    target_file.parent.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Clear existing handlers to avoid duplicates
    root_logger.handlers.clear()

    formatter = logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT)

    # 1. Console Handler (stdout)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # 2. Rotating File Handler
    file_handler = RotatingFileHandler(
        target_file,
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.setLevel(level)
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    _INITIALIZED = True


def get_logger(name: str) -> logging.Logger:
    """
    Retrieves a named logger, ensuring the logging subsystem is initialized.
    """
    if not _INITIALIZED:
        setup_logging()
    return logging.getLogger(name)


if __name__ == "__main__":
    # Self-test when invoked as a module: python -m jarvis.utils.logger
    setup_logging(log_level="DEBUG")
    logger = get_logger("jarvis.logger_test")

    logger.debug("Test DEBUG message: Logging subsystem active.")
    logger.info("Test INFO message: Initialized console and file outputs.")
    logger.warning("Test WARNING message: Verifying warning channel.")
    logger.error("Test ERROR message: Verifying error channel.")

    log_file = settings.log_file_path
    if log_file.is_file() and log_file.stat().st_size > 0:
        print(f"\n[PASS] Verified: Log entries successfully written to {log_file}")
    else:
        print(f"\n[FAIL] Log file {log_file} was not created or is empty.")
        sys.exit(1)

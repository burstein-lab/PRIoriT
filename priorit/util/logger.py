import logging
import sys
from pathlib import Path
from typing import Optional

TRACE = 5
LOGGER_NAME = "util_logger"

# Add the 'TRACE' log level (lower than DEBUG)
logging.addLevelName(TRACE, "TRACE")


def trace(self, message, *args, **kwargs):
    if self.isEnabledFor(TRACE):
        self._log(TRACE, message, args, stacklevel=2, **kwargs)


logging.Logger.trace = trace


DETAILED_FORMAT = "%(asctime)s [%(levelname)s] [%(module)s:%(funcName)s:%(lineno)d] - %(message)s"
CONSOLE_FORMAT = "%(asctime)s %(levelname)s %(message)s"


def setup_logger(
    log_level: int,
    log_file_path: Optional[Path | str] = None,
    console_stream=sys.stdout,
    console_format: str = DETAILED_FORMAT,
):
    """The file, when given, receives everything at DEBUG or finer in the detailed format."""
    logger = logging.getLogger(LOGGER_NAME)
    if logger.hasHandlers():
        return get_logger()

    console_handler = logging.StreamHandler(console_stream)
    console_handler.setLevel(log_level)
    console_handler.set_name("orit_logger")
    console_handler.setFormatter(logging.Formatter(console_format))
    logger.addHandler(console_handler)
    logger.setLevel(log_level)

    if log_file_path is not None:
        file_level = min(log_level, logging.DEBUG)
        file_handler = logging.FileHandler(log_file_path)
        file_handler.setLevel(file_level)
        file_handler.setFormatter(logging.Formatter(DETAILED_FORMAT))
        logger.addHandler(file_handler)
        logger.setLevel(file_level)

    return get_logger()


def get_logger():
    return logging.getLogger(LOGGER_NAME)

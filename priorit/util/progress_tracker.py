import logging
from typing import Optional

from priorit.util import logger as util_logger

logger = util_logger.get_logger()

DEFAULT_LOG_INTERVAL = 10_000


class ProgressTracker:
    """
    A class for tracking progress through an iterable with periodic logging.

    Attributes:
    ---
    LOG_FORMAT : str
        The format string used for logging progress information.
    iterable : iterable
        The input iterable to process and track.
    log_interval : int
        The interval at which the progress should be logged (number of iterations).
    total : int, optional
        The total number of entries in the iterable.
    task_name : str, optional
        The name of the task, included in the logs if provided.

    Methods:
    ---
    __iter__()
        Makes the object iterable, logging progress at specified intervals.
    _log_progress()
        Logs the current progress based on the specified format.
    """

    LOG_FORMAT = "{name}Processed {count}/{total} entries."

    def __init__(
        self,
        iterable,
        log_interval: Optional[int] = None,
        total: Optional[int] = None,
        task_name: Optional[str] = None,
        log_level: int = logging.DEBUG,
    ):
        self.iterable = iterable
        self.log_interval = log_interval or DEFAULT_LOG_INTERVAL
        self.total = total if total is not None else len(iterable)
        self.task_name = f"{task_name}: " if task_name else ""
        self.processed_count = 0
        self.log_level = log_level

    def _log_progress(self):
        logger.log(
            self.log_level,
            self.LOG_FORMAT.format(
                name=self.task_name, count=self.processed_count, total=self.total
            )
        )

    def __iter__(self):
        for item in self.iterable:
            self.processed_count += 1
            if self.processed_count % self.log_interval == 0:
                self._log_progress()
            yield item

"""
data pipeline logging module - provides structured logging capabilities

adapts a custom DONE level (between INFO and WARNING), with colored console output and file rotation.

Usage:
    from video2data.common.logger import get_logger

    logger = get_logger("my_task")
    logger.info("Starting processing")
    logger.log_done("Task completed")

    # Child logger (inherits handlers from root)
    child = get_logger("my_task.subtask")
    child.debug("Detailed debug info")
    child.log_done("Subtask completed")
"""

import logging
import logging.handlers
import multiprocessing
import os
import sys
from logging.handlers import QueueHandler, QueueListener, RotatingFileHandler
from datetime import datetime
from pathlib import Path

DONE_LEVEL_NUM = 25
logging.addLevelName(DONE_LEVEL_NUM, "DONE")
logging.DONE = DONE_LEVEL_NUM  # type: ignore[attr-defined]


def _log_done(self, message, *args, **kwargs):
    """log a DONE level message"""
    if self.isEnabledFor(DONE_LEVEL_NUM):
        self._log(DONE_LEVEL_NUM, message, args, kwargs)


logging.Logger.log_done = _log_done  # type: ignore[attr-defined]

_COLORS = {
    "ERROR": "\033[91m",  # red
    "WARNING": "\033[93m",  # yellow
    "INFO": "\033[97m",  # white
    "DONE": "\033[92m",  # green
    "DEBUG": "\033[90m",  # gray
    "RESET": "\033[0m",  # reset
}

_LOG_FORMAT = "[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s"

# 默认日志目录固定在仓库根的 logs/video2data，不随启动目录变化。
LOG_ROOT = Path(__file__).resolve().parents[4] / "logs" / "video2data"
_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

_LOGGING_CONFIGURED = False

# Handlers created by the main process; reused by the log listener that
# receives records forwarded from worker subprocesses.
_CONSOLE_HANDLER: "logging.Handler | None" = None
_FILE_HANDLER: "logging.Handler | None" = None


class _ColoredFormatter(logging.Formatter):
    """adds color to console log messages based on their level"""

    def format(self, record):
        formatted = super().format(record)
        color = _COLORS.get(record.levelname, _COLORS["RESET"])
        reset = _COLORS["RESET"]
        return f"{color}{formatted}{reset}"


def _setup_logging():
    """configures logging with a colored console handler and a rotating file handler.
    Ensures that logging is only configured once.
    """
    global _LOGGING_CONFIGURED, _CONSOLE_HANDLER, _FILE_HANDLER
    if _LOGGING_CONFIGURED:
        return
    _LOGGING_CONFIGURED = True

    # Only the main process owns the file/console handlers. In a spawned worker,
    # module-level get_logger() calls (e.g. in data_loader) must NOT create a
    # second log file — worker logs are forwarded to the main process instead
    # (see configure_worker_logging / start_log_listener). If the worker hasn't
    # configured its queue handler yet, fall back to a no-op so nothing is lost
    # silently while also avoiding stray empty files.
    if multiprocessing.current_process().name != "MainProcess":
        root_logger = logging.getLogger()
        root_logger.setLevel(logging.DEBUG)
        if not root_logger.handlers:
            root_logger.addHandler(logging.NullHandler())
        return

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    # ---- console handler (colored output) ----
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(_ColoredFormatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    root_logger.addHandler(console_handler)

    # ---- file handler (plain text, automatic rotation) ----
    log_dir = str(LOG_ROOT)
    os.makedirs(log_dir, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f"pipeline_{timestamp}.log")

    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=100 * 1024 * 1024,  # 100 MB
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    root_logger.addHandler(file_handler)

    _CONSOLE_HANDLER = console_handler
    _FILE_HANDLER = file_handler


def _extract_timestamp(base: str) -> str:
    """Pull the ``YYYYMMDD_HHMMSS`` timestamp out of a log file name.

    Log files are named ``<prefix>_<timestamp>.log``. When the trailing two
    underscore-separated parts look like a timestamp they are reused (so a
    relocated/renamed file keeps its original time); otherwise a fresh
    timestamp is generated.
    """
    stem = base[:-len(".log")] if base.endswith(".log") else base
    parts = stem.split("_")
    if len(parts) >= 2:
        day, sec = parts[-2], parts[-1]
        if len(day) == 8 and day.isdigit() and len(sec) == 6 and sec.isdigit():
            return f"{day}_{sec}"
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _move_file(old_path: str, new_path: str) -> None:
    """Move *old_path* to *new_path*, copying content on cross-device failure."""
    if not os.path.exists(old_path):
        return
    try:
        os.replace(old_path, new_path)
    except OSError:
        # e.g. cross-filesystem move: copy bytes then drop the original.
        try:
            with open(old_path, "rb") as src, open(new_path, "wb") as dst:
                dst.write(src.read())
            os.remove(old_path)
        except OSError:
            pass


def _relocate_file_handler(target_dir: str, name: str, timestamp: "str | None" = None) -> None:
    """Switch the active file handler to ``target_dir/<name>_<timestamp>.log``.

    Closes the current :class:`RotatingFileHandler`, moves any already-written
    content to the new path (see :func:`_move_file`), and installs a fresh
    handler there. No-op in worker subprocesses and when no file handler exists.

    When *timestamp* is given it is used verbatim in the new file name (so a
    workflow can make its log share the same ``run_ts`` as its config
    snapshot); otherwise the timestamp is extracted from the current log file
    name (see :func:`_extract_timestamp`).
    """
    global _FILE_HANDLER
    if multiprocessing.current_process().name != "MainProcess":
        return
    _setup_logging()
    if _FILE_HANDLER is None or not isinstance(_FILE_HANDLER, RotatingFileHandler):
        return

    old_path = _FILE_HANDLER.baseFilename
    if timestamp is None:
        timestamp = _extract_timestamp(os.path.basename(old_path))

    safe_name = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name)
    os.makedirs(target_dir, exist_ok=True)
    new_path = os.path.join(target_dir, f"{safe_name}_{timestamp}.log")
    if os.path.abspath(new_path) == os.path.abspath(old_path):
        return

    root_logger = logging.getLogger()
    _FILE_HANDLER.close()
    root_logger.removeHandler(_FILE_HANDLER)
    _move_file(old_path, new_path)

    new_handler = RotatingFileHandler(
        new_path,
        maxBytes=100 * 1024 * 1024,  # 100 MB
        backupCount=5,
        encoding="utf-8",
    )
    new_handler.setLevel(logging.DEBUG)
    new_handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt=_DATE_FORMAT))
    root_logger.addHandler(new_handler)
    _FILE_HANDLER = new_handler


def set_log_dir(log_dir: str, name: str = "pipeline", timestamp: "str | None" = None) -> None:
    """Relocate the active log file into *log_dir* as ``<name>_<timestamp>.log``.

    ``_setup_logging()`` runs at import time — before a workflow's output
    directory is known — so the first file lands in ``<repo>/logs/video2data/``.
    A workflow calls this once it has created ``output_dir/log/`` to move
    logging there while preserving anything already written.

    No-op in worker subprocesses (they have no file handler).

    Args:
        log_dir: Target directory (e.g. ``output_dir/log``). Created if absent.
        name: Prefix for the log file. Sanitized to filename-safe characters.
        timestamp: Optional ``YYYYMMDD_HHMMSS`` string used verbatim in the file
            name. When given, the log shares this run timestamp (e.g. with the
            config snapshot); otherwise it is reused from the current log file.
    """
    _relocate_file_handler(log_dir, name, timestamp)


def set_log_file_name(name: str) -> None:
    """Rename the active log file in place to ``<name>_<timestamp>.log``.

    Kept for backward compatibility: relocates within the current log
    directory. New code targeting a workflow's output should use
    :func:`set_log_dir` instead.

    No-op in worker subprocesses and when no file handler exists.

    Args:
        name: Prefix for the log file. Sanitized to filename-safe characters.
    """
    if multiprocessing.current_process().name != "MainProcess":
        return
    _setup_logging()
    if _FILE_HANDLER is None or not isinstance(_FILE_HANDLER, RotatingFileHandler):
        return
    current_dir = os.path.dirname(_FILE_HANDLER.baseFilename)
    _relocate_file_handler(current_dir, name)


def start_log_listener(log_queue) -> QueueListener:
    """Start a listener (main process) that writes records forwarded from
    worker subprocesses into the single shared console + file handlers.

    Workers send their ``LogRecord``s through *log_queue* (see
    :func:`configure_worker_logging`); the listener runs on a background thread
    and dispatches each record to the same handlers used by the main process,
    so every worker's output lands in the one ``pipeline_<timestamp>.log`` file.

    Args:
        log_queue: A ``multiprocessing.Queue`` shared with the workers.

    Returns:
        A started :class:`logging.handlers.QueueListener`. Call ``.stop()`` on
        it once all workers have been joined.
    """
    _setup_logging()
    handlers = [h for h in (_CONSOLE_HANDLER, _FILE_HANDLER) if h is not None]
    listener = QueueListener(log_queue, *handlers, respect_handler_level=True)
    listener.start()
    return listener


def configure_worker_logging(log_queue) -> None:
    """Configure logging inside a worker subprocess.

    Because the pipeline uses the ``spawn`` start method, each worker is a fresh
    interpreter where the module-level configuration flag is reset. Without this
    function every worker would call :func:`_setup_logging` and create its own
    ``pipeline_<timestamp>.log`` file. Instead, route all records through a
    :class:`logging.handlers.QueueHandler` so they are handled centrally by the
    main process (see :func:`start_log_listener`).

    Args:
        log_queue: The same ``multiprocessing.Queue`` passed to
            :func:`start_log_listener` in the main process.
    """
    global _LOGGING_CONFIGURED
    root_logger = logging.getLogger()
    # Drop any handlers inherited/created in this subprocess.
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    root_logger.setLevel(logging.DEBUG)
    root_logger.addHandler(QueueHandler(log_queue))
    # Prevent _setup_logging() from adding file/console handlers in the worker.
    _LOGGING_CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """get a configured logger instance with the specified name. Supports hierarchical loggers using dot notation.

    Args:
        name: logger name, supports hierarchical loggers using dot notation (e.g., "data_processing.clean")

    Returns:
        A configured logging.Logger instance, supporting standard logging methods and log_done()
    """
    _setup_logging()
    return logging.getLogger(name)

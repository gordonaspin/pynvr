"""Logging helpers and custom formatters used by the application.

This module provides utility functions for configuring logging from a JSON
configuration file, handlers for uncaught exceptions, and custom logging
filters/formatters used across the project.

Public API
- `setup_logging(logging_config)` — configure logging from a config file.
- `handle_unhandled_exception` / `handle_thread_exception` — hooks to log
    uncaught exceptions.
- `MyJSONFormatter` — JSON formatter for structured logging.
- `NonErrorFilter`, `KeywordFilter` — helpers to filter or mask logs.
"""
import atexit
import json
import sys
import threading
from collections import deque
from datetime import datetime
from logging import (
    getLogger,
    Logger,
    Handler,
    LogRecord,
    Formatter,
    Filter,
    config,
    getHandlerByName,
    INFO,
    makeLogRecord
)
from pathlib import Path
from types import TracebackType
from typing import Any, Type, override

from pynvr.constants import ExitCode, MAX_LOG_LINES
from pynvr.api.types import LogEntry

logger = getLogger("pynvr")

event_log = deque(maxlen=MAX_LOG_LINES)

# =========================
# LOGGING
# =========================

def setup_logging(config_path: Path) -> Path:
    """Configure logging using a JSON config file.

    Loads the JSON logging configuration from `logging_config`, ensures any
    directories referenced by file handlers exist, applies the configuration,
    registers shutdown hooks for queue listeners, and installs exception
    hooks for unhandled exceptions and thread exceptions.

    Returns the folder path used by file handlers (last handler encountered
    with a `filename`), or raises SystemExit if the config file is missing.
    """
    try:
        with open(config_path, encoding="utf-8") as f_in:
            json_config: dict[str, Any] = json.load(f_in)
    except FileNotFoundError:
        print(f"logging config file {config_path} not found")
        sys.exit(ExitCode.EXIT_FAILED_CLICK_USAGE.value)

    folder_path: Path = Path()
    for handler in json_config['handlers'].values():
        file: str = handler.get('filename', None)
        if file:
            folder_path = Path(file).parent
            folder_path.mkdir(parents=True, exist_ok=True)

    try:
        config.dictConfig(json_config)
    except (PermissionError, ValueError) as e:
        print(f"error {e} in creating/writing to {file}, is the path writable ?")
        sys.exit(ExitCode.EXIT_FAILED_CLICK_USAGE.value)

    queue_handler: Handler = getHandlerByName("queue_handler")
    if queue_handler is not None:
        queue_handler.listener.start()
        atexit.register(queue_handler.listener.stop)

    sys.excepthook = handle_unhandled_exception
    threading.excepthook = handle_thread_exception
    getLogger().info("logging configured at path: %s", folder_path)

    return folder_path

def handle_unhandled_exception(exc_type: Type[BaseException],
                               exc_value: BaseException,
                               exc_traceback: TracebackType) -> None:
    """
    Handler for unhandled exceptions that will write to the logs.
    """
    # Check if it's a KeyboardInterrupt and call the default hook if it is
    # This allows the program to exit normally with Ctrl+C
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return

    # Log the exception with the traceback
    # Using logger.exception() is a shortcut that automatically adds exc_info
    unhandled_logger: Logger = getLogger("unhandled")
    unhandled_logger.critical("unhandled exception occurred",
                    exc_info=(exc_type, exc_value, exc_traceback))

def handle_thread_exception(args: Any) -> None:
    """
    Custom exception hook to handle uncaught exceptions in threads.
    """
    unhandled_logger: Logger = getLogger("unhandled")
    unhandled_logger.critical("exception in thread: %s",
                    args.thread.name,
                    exc_info=(args.exc_type, args.exc_value, args.exc_traceback))

LOG_RECORD_BUILTIN_ATTRS: list[str] = {
    "args",
    "asctime",
    "created",
    "exc_info",
    "exc_text",
    "filename",
    "funcName",
    "levelname",
    "levelno",
    "lineno",
    "module",
    "msecs",
    "message",
    "msg",
    "name",
    "pathname",
    "process",
    "processName",
    "relativeCreated",
    "stack_info",
    "thread",
    "threadName",
    "taskName",
}


class JSONFormatter(Formatter):
    """Structured JSON formatter for logging records.

    The formatter converts `LogRecord` instances to JSON objects, including
    configured keys and any extra attributes present on the record.
    """
    def __init__(
        self,
        *,
        fmt_keys: dict[str, str] | None = None) -> "JSONFormatter":
        super().__init__()
        self.fmt_keys: dict[str, str] = fmt_keys if fmt_keys is not None else {}

    @override
    def format(self, record: LogRecord) -> str:
        """Format a LogRecord as a JSON string.

        This builds a dictionary representation via `_prepare_log_dict` and
        serializes it to JSON.
        """
        message: dict[str, str | Any] = self._prepare_log_dict(record)
        return json.dumps(message, default=str)

    def _prepare_log_dict(self, record: LogRecord) -> dict[str, str | Any]:
        """Prepare a dictionary from a LogRecord suitable for JSON serialization.

        Extracts configured fields, timestamps, exception and stack traces,
        and any extra attributes attached to the LogRecord.
        """
        always_fields: dict[str, str] = {
            "timestamp": datetime.fromtimestamp(
                record.created).astimezone(),
            "level": record.levelname,
            "module": record.module,
            "funcName": record.funcName,
            "pathname": f"{record.pathname}:{record.lineno}",
            "message": record.getMessage(),
        }
        if record.exc_info is not None:
            always_fields["exc_info"] = self.formatException(record.exc_info)

        if record.stack_info is not None:
            always_fields["stack_info"] = self.formatStack(record.stack_info)

        message: dict[str, str | Any] = {
            key: msg_val
            if (msg_val := always_fields.pop(val, None)) is not None
            else getattr(record, val)
            for key, val in self.fmt_keys.items()
        }
        message.update(always_fields)

        for key, val in record.__dict__.items():
            if key not in LOG_RECORD_BUILTIN_ATTRS:
                message[key] = val

        return message

class NonErrorFilter(Filter):
    """Filter that allows only non-error (INFO and below) records.

    Returns True for records at INFO level or below, False otherwise.
    """
    @override
    def filter(self, record: LogRecord) -> bool | LogRecord:
        """Return True when the record should be logged (level <= INFO)."""
        return record.levelno <= INFO

class KeywordFilter(Filter):
    """Filter that masks configured keywords in log messages.

    Keywords registered via `add_keyword`/`add_keywords` will be replaced with
    asterisks of the same length when present in a log message.
    """
    _keywords: set = set()

    def __init__(self, name: str="KeywordFilter") -> "KeywordFilter":
        """Initialize the filter with an optional name (passed to base class)."""
        super().__init__(name)

    @override
    def filter(self, record: LogRecord) -> bool | LogRecord:
        """Mask any configured keywords in the record's message and allow it.

        Always returns True to let the record pass through after masking.
        """
        message: str = record.getMessage()
        for keyword in self._keywords:
            if keyword in message:
                record.msg = message.replace(keyword, "*" * len(keyword))
                record.args = []
                break

        return True

    @classmethod
    def add_keyword(cls, keyword: str) -> None:
        """Register a single keyword to be masked in future log messages."""
        cls._keywords.add(keyword)

    @classmethod
    def add_keywords(cls, keywords: list[str]) -> None:
        """Register multiple keywords to be masked in future log messages."""
        cls._keywords.update(keywords)

class LogEventHandler(Handler):
    """Custom logging handler that stores log records in an in-memory deque.

    This handler is intended for capturing log events for later retrieval,
    such as for displaying recent logs in a web interface.
    """
    def __init__(self, level: int = INFO) -> "LogEventHandler":
        """Initialize the handler with an optional logging level."""
        super().__init__(level)

    @override
    def emit(self, record: LogRecord) -> None:
        """Emit a log record by appending it to the global event log."""
        try:

            recording = getattr(record, "recording", False)
            file_path = getattr(record, "file_path", None)
            message = getattr(record, "message", "")

            entry = LogEntry(
                timestamp=record.created,
                level="recording" if recording else record.levelname.lower(),
                message=message,
                file_path=file_path if file_path else None,
                anchor=f"{file_path.parent.name}/{file_path.name}" if file_path else None
            )
            event_log.append(entry)

        except Exception:
            self.handleError(record)

STANDARD_ATTRS = set(makeLogRecord({}).__dict__.keys())

class ExtraFormatter(Formatter):
    """Custom formatter that includes extra attributes from LogRecord in the output.
    This formatter extends the standard logging.Formatter to include any additional
    attributes that may have been added to the LogRecord via the `extra` parameter."""
    def format(self, record):
    # Format the standard message first
        base_message = super().format(record)

        # Extract only the custom keys passed via 'extra'
        extras = {
            k: v for k, v in record.__dict__.items() if k not in STANDARD_ATTRS
        }

        if extras:
            if "file_path" in extras and isinstance(extras["file_path"], Path):
                return f"{base_message} {extras['file_path']}"

        return base_message

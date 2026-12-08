"""Paths, configuration, JSON and process-wide training exclusion."""

import json
import logging
import os
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import yaml

ROOT = Path(__file__).resolve().parents[1]


class JsonLogFormatter(logging.Formatter):
    """Emit machine-readable records without logging input events or credentials."""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        for field in ["model", "training_seconds", "bytes", "checksum", "run_id"]:
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging() -> None:
    """Configure scientific-component logs without replacing Streamlit's handlers."""
    logger = logging.getLogger("src")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


def settings() -> dict:
    """Load versioned defaults."""
    return yaml.safe_load((ROOT / "config/settings.yaml").read_text())


def write_json(path: Path, value: dict) -> None:
    """Atomically replace a report."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


@contextmanager
def training_lock(root: Path = ROOT) -> Iterator[None]:
    """Exclude simultaneous training across browser sessions and CLI processes."""
    path = root / "models/.training.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as error:
        raise RuntimeError("Training already active. See docs for stale-lock recovery.") from error
    try:
        os.write(descriptor, str(os.getpid()).encode())
        os.close(descriptor)
        yield
    finally:
        path.unlink(missing_ok=True)

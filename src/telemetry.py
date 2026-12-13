"""Process-local, bounded operational statistics; never accept input contents or identifiers."""

import json
import logging
import os
import re
import subprocess
import threading
import time
from collections import defaultdict, deque
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

OPERATIONS = {
    "runtime_startup",
    "csv_validation",
    "single_prediction",
    "batch_prediction",
    "dashboard_error",
}
_LOCK = threading.Lock()
_STARTED = time.time()
_STATS = defaultdict(lambda: {"calls": 0, "failures": 0, "durations": deque(maxlen=256)})
_LOGGER = logging.getLogger("particleai.operations")
_LOGGER.setLevel(logging.INFO)
_LOGGER.propagate = False
if not _LOGGER.handlers:
    _HANDLER = logging.StreamHandler()
    _HANDLER.setFormatter(logging.Formatter("%(message)s"))
    _LOGGER.addHandler(_HANDLER)


@dataclass
class Outcome:
    succeeded: bool = True


def record(operation, succeeded, elapsed):
    if operation not in OPERATIONS:
        raise ValueError("Unknown operational metric.")
    elapsed = max(0.0, float(elapsed))
    with _LOCK:
        stats = _STATS[operation]
        stats["calls"] += 1
        stats["failures"] += int(not succeeded)
        stats["durations"].append(elapsed)
    # Fixed keys and operation names only; no exception messages, frames or upload values.
    _LOGGER.info(
        json.dumps(
            {
                "event": "operation_completed",
                "operation": operation,
                "success": bool(succeeded),
                "duration_ms": round(1000 * elapsed, 3),
            }
        )
    )


@contextmanager
def observe(operation):
    outcome = Outcome()
    started = time.perf_counter()
    try:
        yield outcome
    except Exception:
        outcome.succeeded = False
        raise
    finally:
        record(operation, outcome.succeeded, time.perf_counter() - started)


def memory_mb():
    """Current RSS on Linux hosts; unavailable rather than an invented value elsewhere."""
    try:
        resident_pages = int(Path("/proc/self/statm").read_text().split()[1])
        return round(resident_pages * os.sysconf("SC_PAGE_SIZE") / 1024**2, 1)
    except (OSError, ValueError, AttributeError, IndexError):
        return None


def snapshot():
    with _LOCK:
        operations = []
        for name, stats in sorted(_STATS.items()):
            durations = sorted(stats["durations"])
            operations.append(
                {
                    "operation": name,
                    "calls": stats["calls"],
                    "failures": stats["failures"],
                    "recent_mean_ms": round(1000 * sum(durations) / len(durations), 3),
                    "recent_p95_ms": round(
                        1000 * durations[max(0, (95 * len(durations) + 99) // 100 - 1)], 3
                    ),
                    "latency_samples": len(durations),
                }
            )
    return {
        "scope": "This server process only; resets on restart. Latency uses at most 256 recent calls per operation.",
        "uptime_seconds": int(time.time() - _STARTED),
        "rss_mb": memory_mb(),
        "operations": operations,
    }


def build_revision(root):
    try:
        directory = Path(root) / ".git"
        head = (directory / "HEAD").read_text().strip()
        if head.startswith("ref: refs/"):
            reference = head.removeprefix("ref: ")
            if ".." not in Path(reference).parts:
                loose = directory / reference
                if loose.is_file():
                    head = loose.read_text().strip()
                elif (directory / "packed-refs").is_file():
                    for line in (directory / "packed-refs").read_text().splitlines():
                        if line.endswith(" " + reference):
                            head = line.split()[0]
                            break
        if re.fullmatch(r"[0-9a-f]{40}", head):
            return head
    except OSError:
        pass
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        )
        revision = result.stdout.strip()
        return revision if re.fullmatch(r"[0-9a-f]{40}", revision) else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"

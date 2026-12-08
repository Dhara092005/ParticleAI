"""Durable local jobs with a single leased worker and cooperative cancellation."""

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from uuid import uuid4

from src.control_store import audit, now, transaction
from src.security import current_principal, require
from src.utils import ROOT


class JobCancelled(Exception):
    pass


JOB_PERMISSIONS = {
    "development": "train",
    "training": "train",
    "stability": "study",
    "external_admission": "protocol",
    "external_evaluation": "manage",
}


def process_alive(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() == 5
        code = wintypes.DWORD()
        try:
            return not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value == 259
        finally:
            kernel.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def submit(kind, config, principal, root=ROOT, launch=True):
    if kind not in JOB_PERMISSIONS:
        raise ValueError("Unknown job type.")
    require(principal, JOB_PERMISSIONS[kind])
    from src.threshold_analysis import _run_id

    _run_id(config.get("anchor_run_id"))
    if not (root / f"reports/metrics/{config['anchor_run_id']}.json").exists():
        raise ValueError("Job anchor report is missing.")
    if kind.startswith("external_"):
        from src.external_evaluation import _record

        with transaction(root) as connection:
            document, status = _record(connection, config.get("external_id"))
        allowed = ["staged", "checking"] if kind == "external_admission" else ["ready"]
        if status not in allowed or document["candidate_run_id"] != config["anchor_run_id"]:
            raise ValueError("External job state/candidate does not match the frozen protocol.")
    identifier = uuid4().hex
    encoded = json.dumps(config, allow_nan=False)
    with transaction(root) as connection:
        if (
            connection.execute(
                "SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')"
            ).fetchone()[0]
            >= 10
        ):
            raise ValueError("The local queue is limited to ten pending/running jobs.")
        connection.execute(
            "INSERT INTO jobs(id,kind,config,actor,status,progress,created,updated) VALUES(?,?,?,?,?,?,?,?)",
            (
                identifier,
                kind,
                encoded,
                principal["name"],
                "queued",
                "Waiting for worker",
                now(),
                now(),
            ),
        )
        audit(connection, principal["name"], "job_submitted", {"job_id": identifier, "kind": kind})
    if launch:
        start_worker(root)
    return identifier


def start_worker(root=ROOT):
    logs = root / ".state/jobs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "worker.log").open("ab") as log:
        subprocess.Popen(
            [sys.executable, "-m", "src.jobs", "--root", str(root)],
            cwd=ROOT,
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            start_new_session=os.name != "nt",
        )


def jobs(root=ROOT):
    with transaction(root) as connection:
        return [dict(row) for row in connection.execute("SELECT * FROM jobs ORDER BY created DESC")]


def cancel(identifier, principal, root=ROOT):
    require(principal, "train")
    with transaction(root) as connection:
        row = connection.execute("SELECT * FROM jobs WHERE id=?", (identifier,)).fetchone()
        if not row or (row["actor"] != principal["name"] and principal["role"] != "admin"):
            raise PermissionError("Only the job owner or an administrator can cancel it.")
        if row["status"] not in ["queued", "running"]:
            raise ValueError("This job is no longer active.")
        connection.execute(
            "UPDATE jobs SET cancel=1,status=CASE WHEN status='queued' THEN 'cancelled' ELSE status END,updated=? WHERE id=?",
            (now(), identifier),
        )
        audit(connection, principal["name"], "job_cancel_requested", {"job_id": identifier})


def worker(root=ROOT, once=False):
    owner = uuid4().hex
    with transaction(root) as connection:
        lease = connection.execute("SELECT * FROM leases WHERE name='worker'").fetchone()
        if lease and process_alive(lease["pid"]):
            return
        # A previous worker is proven absent. Preserve failed/interrupted records;
        # never silently retry scientific jobs or kill a PID read from disk.
        connection.execute(
            "UPDATE jobs SET status='interrupted',error='Worker exited before completion',updated=? WHERE status='running'",
            (now(),),
        )
        connection.execute(
            "INSERT OR REPLACE INTO leases VALUES('worker',?,?,?)",
            (owner, os.getpid(), time.time()),
        )
    lock = root / "models/.training.lock"
    if lock.exists():
        try:
            pid = int(lock.read_text())
            if not process_alive(pid):
                lock.unlink()
        except (ValueError, OSError):
            pass
    stopped = threading.Event()

    def heartbeat():
        while not stopped.wait(10):
            with transaction(root) as connection:
                connection.execute(
                    "UPDATE leases SET updated=? WHERE name='worker' AND owner=?",
                    (time.time(), owner),
                )

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    try:
        while True:
            with transaction(root) as connection:
                row = connection.execute(
                    "SELECT * FROM jobs WHERE status='queued' ORDER BY created LIMIT 1"
                ).fetchone()
                if row is None:
                    connection.execute(
                        "DELETE FROM leases WHERE name='worker' AND owner=?", (owner,)
                    )
                    return
                if lock.exists():
                    row = None
                else:
                    connection.execute(
                        "UPDATE jobs SET status='running',updated=? WHERE id=?", (now(), row["id"])
                    )
            if row is None:
                if once:
                    return
                time.sleep(1)
                continue
            identifier = row["id"]

            def progress(message="Working"):
                with transaction(root) as connection:
                    state = connection.execute(
                        "SELECT cancel FROM jobs WHERE id=?", (identifier,)
                    ).fetchone()
                    if state["cancel"]:
                        raise JobCancelled(
                            "Cancelled at a safe checkpoint; current fit was allowed to finish."
                        )
                    connection.execute(
                        "UPDATE jobs SET progress=?,updated=? WHERE id=?",
                        (message, now(), identifier),
                    )

            try:
                principal = current_principal(row["actor"], root)
                require(principal, JOB_PERMISSIONS[row["kind"]])
                config = json.loads(row["config"])
                anchor = json.loads(
                    (root / f"reports/metrics/{config['anchor_run_id']}.json").read_text()
                )
                progress("Preparing saved development context")
                if row["kind"] in ["external_admission", "external_evaluation"]:
                    from src.external_evaluation import admit_external, consume_external

                    action = (
                        admit_external if row["kind"] == "external_admission" else consume_external
                    )
                    result = action(config["external_id"], row["actor"], root, progress=progress)
                elif row["kind"] == "training":
                    from src.train import train_experiment

                    protected = sorted(
                        set(anchor["split_event_ids"]["validation"])
                        | set(anchor["split_event_ids"]["test"])
                    )
                    result = train_experiment(
                        config["sample"],
                        config["models"],
                        config["tune"],
                        config["parameters"],
                        root=root,
                        seed=config["seed"],
                        development_only=True,
                        protected_event_ids=protected,
                        progress=lambda _, message: progress(message),
                        checkpoint=lambda: progress("Checking cancellation"),
                    )
                elif row["kind"] == "development":
                    from src.experiments import development_batch

                    result = development_batch(
                        anchor,
                        config["sizes"],
                        config["seeds"],
                        config["models"],
                        root,
                        progress,
                        checkpoint=lambda: progress("Checking cancellation"),
                    )
                else:
                    from src.stability import training_stability
                    from src.research_context import research_context

                    from src.utils import training_lock

                    with training_lock(root):
                        train, _, _, meta, _ = research_context(anchor, root)
                        result = training_stability(
                            train,
                            meta["population_class_counts"],
                            names=config["models"],
                            repeats=config["repeats"],
                            sample=config["sample"],
                            seed=config["seed"],
                            progress=progress,
                        )
                    result.update(
                        run_id=anchor["run_id"],
                        model_sha256=meta["model_sha256"],
                        snapshot_sha256=meta["csv_sha256"],
                    )
                    from src.utils import write_json

                    write_json(root / f"reports/research/{identifier}_stability.json", result)
                with transaction(root) as connection:
                    connection.execute(
                        "UPDATE jobs SET status='complete',result=?,progress='Complete',updated=? WHERE id=?",
                        (json.dumps(result, allow_nan=False), now(), identifier),
                    )
                    audit(connection, row["actor"], "job_completed", {"job_id": identifier})
            except JobCancelled as error:
                with transaction(root) as connection:
                    connection.execute(
                        "UPDATE jobs SET status='cancelled',error=?,updated=? WHERE id=?",
                        (str(error), now(), identifier),
                    )
                    audit(connection, row["actor"], "job_cancelled", {"job_id": identifier})
            except Exception as error:
                with transaction(root) as connection:
                    connection.execute(
                        "UPDATE jobs SET status='failed',error=?,updated=? WHERE id=?",
                        (f"{type(error).__name__}: {error}", now(), identifier),
                    )
                    audit(
                        connection,
                        row["actor"],
                        "job_failed",
                        {"job_id": identifier, "error_type": type(error).__name__},
                    )
            if once:
                return
    finally:
        stopped.set()
        thread.join(timeout=15)
        with transaction(root) as connection:
            connection.execute("DELETE FROM leases WHERE name='worker' AND owner=?", (owner,))


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    arguments = parser.parse_args()
    worker(arguments.root)

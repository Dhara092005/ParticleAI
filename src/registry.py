"""Digest-verified model cards and atomic active/previous model pointers."""

import hashlib
import json

import joblib

from src.control_store import audit, now, transaction
from src.data_loader import FEATURES
from src.threshold_analysis import _run_id, load_validation_snapshot
from src.utils import ROOT


def active_run(root=ROOT):
    if not (root / ".state/control.sqlite3").exists():
        return None
    with transaction(root) as connection:
        row = connection.execute("SELECT run_id FROM pointers WHERE name='active'").fetchone()
    return row["run_id"] if row else None


def report_path(root=ROOT):
    active = active_run(root)
    if active:
        verify_registered(active, root)
    return (
        root / f"reports/metrics/{active}.json" if active else root / "reports/metrics/latest.json"
    )


def register(run_id, actor="local_owner", root=ROOT):
    run_id = _run_id(run_id)
    model_path, metrics_path = (
        root / f"models/{run_id}.joblib",
        root / f"reports/metrics/{run_id}.json",
    )
    model_hash = hashlib.sha256(model_path.read_bytes()).hexdigest()
    report_bytes = metrics_path.read_bytes()
    report = json.loads(report_bytes)
    bundle = joblib.load(model_path)
    if (
        report["run_id"] != run_id
        or bundle.get("run_id") != run_id
        or bundle.get("features") != FEATURES
    ):
        raise ValueError("Model/report identity or feature schema mismatch.")
    if (
        bundle.get("model_name") != report["selected_model"]
        or bundle["threshold"] != report["validation"][report["selected_model"]]["threshold"]
    ):
        raise ValueError("Model/report selection or threshold mismatch.")
    load_validation_snapshot(report, root)
    card = {
        "run_id": run_id,
        "model": report["selected_model"],
        "seed": report["seed"],
        "sample": report["sample"],
        "scope": report.get("scope", "historical_final_evaluation"),
        "validation_auc": report["validation"][report["selected_model"]]["roc_auc"],
        "intended_use": "Local educational simulation classification.",
        "limitations": "Uncalibrated simulation scores; no detector validation or discovery claim. "
        "Development candidates have no final assessment. Validation selection optimism and weight instability remain.",
        "data_doi": "10.7483/OPENDATA.ATLAS.ZBP2.M5T8",
        "review": None,
    }
    report_hash = hashlib.sha256(report_bytes).hexdigest()
    with transaction(root) as connection:
        existing = connection.execute(
            "SELECT model_hash,report_hash FROM models WHERE run_id=?", (run_id,)
        ).fetchone()
        if existing:
            if (existing["model_hash"], existing["report_hash"]) != (model_hash, report_hash):
                raise ValueError("Registered immutable model/report has changed.")
            return card
        connection.execute(
            "INSERT INTO models VALUES(?,?,?,?,?,?)",
            (run_id, model_hash, report_hash, json.dumps(card), "candidate", now()),
        )
        audit(
            connection,
            actor,
            "model_registered",
            {"run_id": run_id, "model_sha256": model_hash, "report_sha256": report_hash},
        )
    return card


def verify_registered(run_id, root=ROOT):
    run_id = _run_id(run_id)
    with transaction(root) as connection:
        row = connection.execute("SELECT * FROM models WHERE run_id=?", (run_id,)).fetchone()
    if row is None:
        raise ValueError("Register this model before review or activation.")
    row = dict(row)
    for path, key in [
        (root / f"models/{run_id}.joblib", "model_hash"),
        (root / f"reports/metrics/{run_id}.json", "report_hash"),
    ]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != row[key]:
            raise ValueError("Registered artifact digest mismatch; activation refused.")
    return row


def review(run_id, rationale, actor="local_owner", root=ROOT):
    if len(rationale.strip()) < 20:
        raise ValueError("Provide a review rationale of at least 20 characters.")
    verify_registered(run_id, root)
    with transaction(root) as connection:
        row = connection.execute("SELECT card FROM models WHERE run_id=?", (run_id,)).fetchone()
        card = json.loads(row["card"])
        card["review"] = {
            "actor": actor,
            "rationale": rationale,
            "created": now(),
            "scope": "local research serving only",
        }
        connection.execute(
            "UPDATE models SET card=?,status='reviewed' WHERE run_id=?", (json.dumps(card), run_id)
        )
        audit(connection, actor, "model_reviewed", {"run_id": run_id, "rationale": rationale})


def activate(run_id, actor="local_owner", root=ROOT, rationale=""):
    if len(rationale.strip()) < 20:
        raise ValueError("Document the activation/rollback reason (at least 20 characters).")
    row = verify_registered(run_id, root)
    if row["status"] != "reviewed":
        raise ValueError("Only reviewed candidates can be activated.")
    with transaction(root) as connection:
        previous = connection.execute("SELECT run_id FROM pointers WHERE name='active'").fetchone()
        if previous and previous["run_id"] != run_id:
            connection.execute(
                "INSERT OR REPLACE INTO pointers VALUES('previous',?)", (previous["run_id"],)
            )
        connection.execute("INSERT OR REPLACE INTO pointers VALUES('active',?)", (run_id,))
        audit(
            connection,
            actor,
            "model_activated",
            {
                "run_id": run_id,
                "previous": previous["run_id"] if previous else None,
                "rationale": rationale,
            },
        )


def rollback(actor="local_owner", root=ROOT, rationale=""):
    with transaction(root) as connection:
        previous = connection.execute(
            "SELECT run_id FROM pointers WHERE name='previous'"
        ).fetchone()
    if not previous:
        raise ValueError("No previous active model is available.")
    activate(previous["run_id"], actor, root, rationale)


def list_models(root=ROOT):
    with transaction(root) as connection:
        records = [
            dict(row) for row in connection.execute("SELECT * FROM models ORDER BY created DESC")
        ]
    for record in records:
        record["card"] = json.loads(record["card"])
    return records


def adopt_current(actor="local_owner", root=ROOT):
    """Initialize registry to the existing current model without replacing scientific artifacts."""
    if active_run(root):
        return active_run(root)
    report = json.loads((root / "reports/metrics/latest.json").read_text())
    run = report["run_id"]
    current = joblib.load(root / "models/best.joblib")
    if current.get("run_id") != run:
        raise ValueError("Legacy current model and latest report differ.")
    if (root / "models/best.joblib").read_bytes() != (root / f"models/{run}.joblib").read_bytes():
        raise ValueError("Legacy current model differs from its immutable run artifact.")
    register(run, actor, root)
    rationale = (
        "Adopt the existing local current model; preserve its original scientific assessment."
    )
    review(run, rationale, actor, root)
    activate(run, actor, root, rationale)
    return run

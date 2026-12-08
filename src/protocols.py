"""Predeclared, single-use evaluation on events excluded from tracked model histories."""

import hashlib
import json
from collections import Counter
from uuid import uuid4

import numpy as np
import pandas as pd

from src.control_store import audit, now, transaction
from src.data_loader import DATA_PATH, FEATURES, validate_features
from src.evaluate import evaluate, normalised_weights
from src.preprocessing import encode_labels
from src.registry import verify_registered
from src.utils import ROOT, training_lock, write_json


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def list_protocols(root=ROOT):
    with transaction(root) as connection:
        return [
            {"id": row["id"], "status": row["status"], **json.loads(row["document"])}
            for row in connection.execute("SELECT * FROM protocols")
        ]


def reserved_ids(root=ROOT):
    if not (root / ".state/control.sqlite3").exists():
        return set()
    return {event for protocol in list_protocols(root) for event in protocol["event_ids"]}


def create_protocol(
    run_id,
    sample,
    seed,
    minimum_auc,
    rationale,
    history_attested,
    actor="local_owner",
    root=ROOT,
    path=DATA_PATH,
):
    if not history_attested or len(rationale.strip()) < 30:
        raise ValueError(
            "Attest complete tracked training history and provide a 30-character evaluation rationale."
        )
    if (
        type(sample) is not int
        or not 20 <= sample <= 100000
        or type(seed) is not int
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Choose 20–100,000 evaluation events and a valid integer seed.")
    if not np.isfinite(minimum_auc) or not 0.5 <= minimum_auc <= 1:
        raise ValueError("Predeclare an AUC acceptance threshold in [0.5, 1].")
    candidate = verify_registered(run_id, root)
    with training_lock(root):
        if any(protocol["candidate_run_id"] == run_id for protocol in list_protocols(root)):
            raise ValueError(
                "This candidate already has a frozen evaluation protocol; repeated assessment is refused."
            )
        used = reserved_ids(root)
        for report_path in (root / "reports/metrics").glob("*.json"):
            if report_path.name == "latest.json":
                continue
            report = json.loads(report_path.read_text())
            splits = report.get("split_event_ids", {})
            if not all(name in splits for name in ["train", "validation", "test"]):
                raise ValueError("Incomplete tracked split history; reservation refused.")
            used.update(event for values in splits.values() for event in values)
        ids = pd.read_csv(path, usecols=["EventId"]).EventId.to_numpy()
        if (
            pd.Series(ids).duplicated().any()
            or not np.isfinite(ids).all()
            or not np.equal(ids, np.floor(ids)).all()
        ):
            raise ValueError("Source IDs must be unique finite integers.")
        eligible = np.sort(ids[~np.isin(ids, list(used))])
        if len(eligible) < sample:
            raise ValueError("Not enough events outside tracked model/evaluation history.")
        selected = (
            np.random.default_rng(seed).choice(eligible, sample, replace=False).astype(int).tolist()
        )
        identifier = uuid4().hex
        document = {
            "created": now(),
            "candidate_run_id": run_id,
            "model_sha256": candidate["model_hash"],
            "report_sha256": candidate["report_hash"],
            "source_sha256": file_hash(path),
            "event_ids": selected,
            "sample": sample,
            "seed": seed,
            "primary_metric": "unweighted_roc_auc",
            "minimum_auc": float(minimum_auc),
            "threshold_rule": "candidate frozen validation-selected threshold",
            "rationale": rationale,
            "history_attested_by": actor,
            "result": None,
            "limitations": "Unused by tracked models is not proof of external independence. "
            "EDA/untracked training or prior knowledge may compromise freshness. Same simulated release, "
            "not real-detector data. History completeness is an operator attestation.",
        }
        with transaction(root) as connection:
            connection.execute(
                "INSERT INTO protocols VALUES(?,?,?)",
                (identifier, json.dumps(document), "reserved"),
            )
            audit(
                connection,
                actor,
                "evaluation_reserved",
                {
                    "protocol_id": identifier,
                    "candidate": run_id,
                    "sample": sample,
                    "primary_metric": document["primary_metric"],
                    "minimum_auc": minimum_auc,
                    "source_sha256": document["source_sha256"],
                },
            )
    return identifier


def evaluate_once(identifier, actor="local_owner", root=ROOT, path=DATA_PATH):
    """Consume before reading outcomes; even failed attempts cannot be adaptively retried."""
    with transaction(root) as connection:
        row = connection.execute("SELECT * FROM protocols WHERE id=?", (identifier,)).fetchone()
        if not row or row["status"] != "reserved":
            raise ValueError("Only an unused reserved protocol can be evaluated.")
        document = json.loads(row["document"])
        connection.execute(
            "UPDATE protocols SET status='running_consumed' WHERE id=?", (identifier,)
        )
        audit(connection, actor, "evaluation_consumed", {"protocol_id": identifier})
    try:
        candidate = verify_registered(document["candidate_run_id"], root)
        if (
            candidate["model_hash"] != document["model_sha256"]
            or candidate["report_hash"] != document["report_sha256"]
            or file_hash(path) != document["source_sha256"]
        ):
            raise ValueError("Frozen candidate or source digest changed.")
        selected, counts = [], Counter()
        for chunk in pd.read_csv(
            path, usecols=["EventId", "Label", "Weight", *FEATURES], chunksize=50000
        ):
            if not chunk.Label.isin(["b", "s"]).all():
                raise ValueError("Invalid source labels.")
            counts.update(chunk.Label.value_counts().to_dict())
            selected.append(chunk[chunk.EventId.isin(document["event_ids"])])
        events = pd.concat(selected).set_index("EventId").loc[document["event_ids"]].reset_index()
        import joblib

        bundle = joblib.load(root / f"models/{document['candidate_run_id']}.joblib")
        scores = bundle["pipeline"].predict_proba(validate_features(events))[:, 1]
        metrics = evaluate(
            encode_labels(events.Label),
            scores,
            normalised_weights(events, dict(counts)),
            bundle["threshold"],
        )
        result = {
            "protocol_id": identifier,
            "candidate_run_id": document["candidate_run_id"],
            "scope": "predeclared_tracked_history_holdout",
            "metrics": metrics,
            "primary_acceptance_met": metrics["roc_auc"] >= document["minimum_auc"],
            "minimum_auc": document["minimum_auc"],
            "model_sha256": document["model_sha256"],
            "source_sha256": document["source_sha256"],
            "limitations": document["limitations"],
        }
        write_json(root / f"reports/evaluation/{identifier}.json", result)
        with transaction(root) as connection:
            document["result"] = result
            connection.execute(
                "UPDATE protocols SET status='complete',document=? WHERE id=?",
                (json.dumps(document), identifier),
            )
            audit(
                connection,
                actor,
                "evaluation_completed",
                {
                    "protocol_id": identifier,
                    "roc_auc": metrics["roc_auc"],
                    "primary_acceptance_met": result["primary_acceptance_met"],
                },
            )
        return result
    except Exception:
        with transaction(root) as connection:
            connection.execute(
                "UPDATE protocols SET status='failed_consumed' WHERE id=?", (identifier,)
            )
            audit(connection, actor, "evaluation_failed_consumed", {"protocol_id": identifier})
        raise

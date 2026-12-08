"""Frozen external-data assessments: provenance, exact-event screening and single use.

Structural validation and fingerprints cannot certify scientific independence or units.
Only genuine user-supplied datasets enter the application; synthetic data is for tests.
"""

import csv
import hashlib
import io
import json
import re
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.control_store import audit, now, transaction
from src.data_loader import DATA_PATH, FEATURES, validate_features
from src.protocols import file_hash
from src.registry import verify_registered
from src.threshold_analysis import (
    load_validation_snapshot,
    recall_operating_points,
    threshold_metrics,
)
from src.utils import ROOT, training_lock, write_json

MAX_BYTES = 25 * 1024 * 1024
MAX_ROWS = 100000
LIMITATIONS = (
    "External classification assessment with a frozen model/threshold. Provenance, label semantics, "
    "feature units and prior non-use are operator attestations, not software certification. "
    "Canonical feature fingerprints reject known duplicates but do not reliably detect coarsely rounded/near-duplicate events, "
    "untracked sources, correlated samples or domain mismatch. Bootstrap percentile intervals condition "
    "on observed class counts and the fixed model/threshold; they do not establish detector validity "
    "or guarantee coverage. Physical AMS/yields are omitted because no dataset-specific luminosity/weight "
    "protocol is established. This report does not replace the original test assessment or activate a model."
)


def _identifier(identifier):
    if not isinstance(identifier, str) or not re.fullmatch("[a-f0-9]{32}", identifier):
        raise ValueError("Invalid external protocol identifier.")
    return identifier


def _record(connection, identifier):
    row = connection.execute(
        "SELECT * FROM external_evaluations WHERE id=?", (_identifier(identifier),)
    ).fetchone()
    if row is None:
        raise ValueError("Unknown external evaluation protocol.")
    return json.loads(row["document"]), row["status"]


def list_external(root=ROOT):
    with transaction(root) as connection:
        rows = list(connection.execute("SELECT * FROM external_evaluations"))
    return [
        {
            "id": row["id"],
            "status": row["status"],
            **{
                key: value
                for key, value in json.loads(row["document"]).items()
                if key not in ["feature_hashes"]
            },
        }
        for row in rows
    ]


def candidate_threshold_plan(run_id, objective="saved_ams", recall_target=None, root=ROOT):
    """Resolve a threshold using only a digest-verified candidate validation snapshot."""
    model = verify_registered(run_id, root)
    report = json.loads((root / f"reports/metrics/{run_id}.json").read_text())
    rows, metadata = load_validation_snapshot(report, root)
    saved = float(metadata["saved_threshold"])
    if objective == "saved_ams" and recall_target is None:
        point = threshold_metrics(rows.target, rows.signal_score, rows.evaluation_weight, saved)
    elif objective == "validation_recall" and recall_target in (0.5, 0.8, 0.9):
        point = (
            recall_operating_points(
                rows.target, rows.signal_score, rows.evaluation_weight, [recall_target]
            )
            .iloc[0]
            .to_dict()
        )
        point.pop("operating_point")
        point.pop("target_recall")
    else:
        raise ValueError("Choose saved_ams or validation_recall with target 0.5, 0.8 or 0.9.")
    return {
        "selection_method_version": 1,
        "candidate_run_id": run_id,
        "model_sha256": model["model_hash"],
        "report_sha256": model["report_hash"],
        "validation_snapshot_sha256": metadata["csv_sha256"],
        "objective": objective,
        "target_recall": recall_target,
        "threshold": point["threshold"],
        "saved_model_threshold": saved,
        "validation_metrics": point,
        "scope": "validation_only_threshold_selection",
        "limitations": "Empirical validation selection, not a guarantee of external recall. "
        "Recall targets retain score ties; AMS and classification counts use different weighting. "
        "No model activation or independent evaluation has occurred.",
    }


def freeze_external(
    run_id,
    reference,
    version,
    rationale,
    minimum_auc,
    seed,
    attestations,
    actor="local_owner",
    root=ROOT,
    objective="saved_ams",
    recall_target=None,
):
    if len(reference.strip()) < 12 or not version.strip() or len(rationale.strip()) < 30:
        raise ValueError(
            "Provide a source/citation, dataset version and 30-character scientific rationale."
        )
    if set(attestations) != {"unused_for_development", "compatible_labels_and_units"} or not all(
        value is True for value in attestations.values()
    ):
        raise ValueError(
            "Attest prior non-use and compatible feature/label definitions before freezing."
        )
    if (
        type(seed) is not int
        or not 0 <= seed < 2**32
        or not np.isfinite(minimum_auc)
        or not 0.5 <= minimum_auc <= 1
    ):
        raise ValueError("Choose a valid integer seed and predeclared minimum AUC in [0.5, 1].")
    model = verify_registered(run_id, root)
    selection = candidate_threshold_plan(run_id, objective, recall_target, root)
    threshold = selection["threshold"]
    identifier = uuid4().hex
    document = {
        "method_version": 2,
        "created": now(),
        "actor": actor,
        "candidate_run_id": run_id,
        "model_sha256": model["model_hash"],
        "report_sha256": model["report_hash"],
        "threshold": threshold,
        "threshold_selection": selection,
        "source_reference": reference,
        "dataset_version": version,
        "rationale": rationale,
        "attestations": attestations,
        "primary_metric": "unweighted_roc_auc",
        "minimum_auc": float(minimum_auc),
        "seed": seed,
        "bootstrap_replicates": 1000,
        "confidence_level": 0.95,
        "result": None,
        "limitations": LIMITATIONS,
    }
    with transaction(root) as connection:
        for row in connection.execute("SELECT document FROM external_evaluations"):
            existing = json.loads(row["document"])
            if (
                existing["candidate_run_id"] == run_id
                and existing["source_reference"] == reference
                and existing["dataset_version"] == version
            ):
                raise ValueError("This candidate/source/version already has a frozen protocol.")
        connection.execute(
            "INSERT INTO external_evaluations VALUES(?,?,?)",
            (identifier, json.dumps(document), "frozen"),
        )
        audit(
            connection,
            actor,
            "external_protocol_frozen",
            {
                "protocol_id": identifier,
                "candidate_run_id": run_id,
                "source_reference": reference,
                "dataset_version": version,
                "minimum_auc": minimum_auc,
                "threshold": threshold,
                "threshold_objective": objective,
                "target_recall": recall_target,
                "validation_snapshot_sha256": selection["validation_snapshot_sha256"],
            },
        )
    return identifier


def parse_external(payload):
    if len(payload) > MAX_BYTES:
        raise ValueError("External CSV exceeds 25 MiB.")
    text = payload.decode("utf-8-sig")
    header = next(csv.reader(io.StringIO(text)), [])
    if len(header) != len(set(header)) or set(header) != set(["EventId", "Label", *FEATURES]):
        raise ValueError(
            "Require exactly EventId, Label and the 30 canonical features, with unique headers. No weights or extra metadata."
        )
    frame = pd.read_csv(io.StringIO(text), nrows=MAX_ROWS + 1, float_precision="round_trip")
    if not 20 <= len(frame) <= MAX_ROWS:
        raise ValueError("Provide 20–100,000 labeled external events.")
    if (
        not frame.Label.isin(["b", "s"]).all()
        or frame.Label.nunique() != 2
        or frame.Label.value_counts().min() < 5
    ):
        raise ValueError("Require s/b labels only and at least five events in each class.")
    ids = pd.to_numeric(frame.EventId, errors="raise")
    if (
        not np.isfinite(ids).all()
        or (ids < 0).any()
        or not (ids == np.floor(ids)).all()
        or ids.duplicated().any()
    ):
        raise ValueError("External EventId values must be unique nonnegative finite integers.")
    if any(pd.api.types.is_bool_dtype(frame[name]) for name in FEATURES):
        raise ValueError("Features must be numeric measurements, not boolean columns.")
    validate_features(frame)
    return frame


def feature_fingerprints(frame):
    """Normalize numerical roundoff to 12 significant digits for conservative screening.

    Only fingerprints are rounded; model inputs retain full parsed precision.
    Magnitude scaling is clipped to avoid overflow for extreme finite inputs.
    """
    values = validate_features(frame).to_numpy(dtype="<f8", copy=True)
    mask = np.isfinite(values) & (values != 0)
    factors = np.power(10.0, np.clip(11 - np.floor(np.log10(np.abs(values[mask]))), -300, 300))
    values[mask] = np.round(values[mask] * factors) / factors
    values[np.isnan(values)] = np.nan
    values[values == 0] = 0.0
    return [hashlib.sha256(row.tobytes()).hexdigest() for row in values]


def stage_external(identifier, payload, actor="local_owner", root=ROOT):
    frame = parse_external(payload)
    fingerprints = feature_fingerprints(frame)
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError(
            "Repeated identical feature tuples require deduplication before independent evaluation."
        )
    canonical = (
        frame[["EventId", "Label", *FEATURES]].to_csv(index=False, float_format="%.17g").encode()
    )
    with transaction(root) as connection:
        document, status = _record(connection, identifier)
        if status not in ["frozen", "staged", "admission_rejected"]:
            raise ValueError(
                "This protocol is checking, admitted or consumed; upload replacement is forbidden."
            )
        document.update(
            source_sha256=hashlib.sha256(canonical).hexdigest(),
            upload_sha256=hashlib.sha256(payload).hexdigest(),
            rows=len(frame),
            class_counts=frame.Label.value_counts().to_dict(),
            feature_hashes=fingerprints,
        )
        directory = root / ".evaluation_data"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{identifier}.csv"
        temporary = directory / f".{identifier}.tmp"
        try:
            temporary.write_bytes(canonical)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        connection.execute(
            "UPDATE external_evaluations SET document=?,status='staged' WHERE id=?",
            (json.dumps(document), identifier),
        )
        audit(
            connection,
            actor,
            "external_dataset_staged",
            {
                "protocol_id": identifier,
                "rows": len(frame),
                "source_sha256": document["source_sha256"],
            },
        )


def _overlap_check(document, identifier, root, reference_path, progress):
    if not reference_path.exists():
        raise FileNotFoundError(
            "The official reference CSV is needed for conservative overlap screening."
        )
    supplied = set(document["feature_hashes"])
    matched, count = set(), 0
    for chunk in pd.read_csv(
        reference_path, usecols=FEATURES, chunksize=50000, float_precision="round_trip"
    ):
        matched.update(supplied.intersection(feature_fingerprints(chunk)))
        count += len(chunk)
        if progress:
            progress(f"Screening external inputs against {count:,} original-release events")
    with transaction(root) as connection:
        for row in connection.execute(
            "SELECT id,status,document FROM external_evaluations WHERE id<>?", (identifier,)
        ):
            if row["status"] in ["ready", "running_consumed", "complete", "failed_consumed"]:
                matched.update(
                    supplied.intersection(json.loads(row["document"]).get("feature_hashes", []))
                )
    if matched:
        raise ValueError(
            f"Overlap screening rejected {len(matched)} canonical feature tuple(s) from the original release or another admitted/consumed external evaluation."
        )
    return {
        "original_release_events_screened": count,
        "exact_matches": 0,
        "reference_sha256": file_hash(reference_path),
        "method": "SHA-256 of 30 features rounded to 12 significant digits for roundoff screening (exponent scaling clipped to ±300); missing sentinel/NaN and signed zero normalized. Full-precision scoring inputs are unchanged.",
        "independence_certified": False,
    }


def admit_external(
    identifier, actor="local_owner", root=ROOT, reference_path=DATA_PATH, progress=None
):
    with transaction(root) as connection:
        document, status = _record(connection, identifier)
        if document.get("method_version") not in (1, 2):
            raise ValueError("Unsupported frozen external method version.")
        if status not in ["staged", "checking"]:
            raise ValueError(
                "Only a staged dataset can be screened; consumed assessments are never retried."
            )
        connection.execute(
            "UPDATE external_evaluations SET status='checking' WHERE id=?", (identifier,)
        )
    try:
        with training_lock(root):
            path = root / ".evaluation_data" / f"{identifier}.csv"
            if file_hash(path) != document["source_sha256"]:
                raise ValueError("Staged dataset digest changed.")
            document["overlap_screen"] = _overlap_check(
                document, identifier, root, reference_path, progress
            )
            with transaction(root) as connection:
                connection.execute(
                    "UPDATE external_evaluations SET document=?,status='ready' WHERE id=?",
                    (json.dumps(document), identifier),
                )
                audit(
                    connection,
                    actor,
                    "external_dataset_admitted",
                    {
                        "protocol_id": identifier,
                        "source_sha256": document["source_sha256"],
                        "independence_certified": False,
                    },
                )
    except Exception:
        with transaction(root) as connection:
            connection.execute(
                "UPDATE external_evaluations SET status='admission_rejected' WHERE id=?",
                (identifier,),
            )
            audit(connection, actor, "external_admission_rejected", {"protocol_id": identifier})
        raise
    return {
        "protocol_id": identifier,
        "status": "ready",
        "overlap_screen": document["overlap_screen"],
    }


def _classification(y, scores, threshold):
    chosen = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, chosen, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn))
    return {
        "roc_auc": float(roc_auc_score(y, scores)),
        "accuracy": float(accuracy_score(y, chosen)),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "specificity": float(tn / (tn + fp)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def consume_external(
    identifier, actor="local_owner", root=ROOT, progress=None, reference_path=DATA_PATH
):
    with transaction(root) as connection:
        document, status = _record(connection, identifier)
        if document.get("method_version") not in (1, 2):
            raise ValueError("Unsupported frozen external method version.")
        if status != "ready":
            raise ValueError("Only an admitted, unconsumed external assessment can run.")
        connection.execute(
            "UPDATE external_evaluations SET status='running_consumed' WHERE id=?", (identifier,)
        )
        audit(connection, actor, "external_evaluation_consumed", {"protocol_id": identifier})
    try:
        model = verify_registered(document["candidate_run_id"], root)
        if (
            model["model_hash"] != document["model_sha256"]
            or model["report_hash"] != document["report_sha256"]
        ):
            raise ValueError("Frozen model/report digest changed.")
        path = root / ".evaluation_data" / f"{identifier}.csv"
        if file_hash(path) != document["source_sha256"]:
            raise ValueError("Admitted dataset digest changed.")
        if file_hash(reference_path) != document["overlap_screen"]["reference_sha256"]:
            raise ValueError("Overlap-screening reference changed after admission.")
        frame = parse_external(path.read_bytes())
        bundle = joblib.load(root / f"models/{document['candidate_run_id']}.joblib")
        if document["method_version"] == 1:
            if bundle["threshold"] != document["threshold"]:
                raise ValueError("Frozen score threshold changed.")
        else:
            selection = document["threshold_selection"]
            expected = candidate_threshold_plan(
                document["candidate_run_id"],
                selection["objective"],
                selection["target_recall"],
                root,
            )
            if selection != expected or document["threshold"] != expected["threshold"]:
                raise ValueError("Frozen validation threshold selection changed.")
        if progress:
            progress("Scoring the frozen external assessment once")
        y = frame.Label.map({"b": 0, "s": 1}).to_numpy()
        scores = bundle["pipeline"].predict_proba(validate_features(frame))[:, 1]
        if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise ValueError("Model returned invalid scores.")
        metrics = _classification(y, scores, document["threshold"])
        rng = np.random.default_rng(document["seed"])
        groups = [np.flatnonzero(y == label) for label in [0, 1]]
        names = ["roc_auc", "precision", "recall", "f1"]
        draws = np.empty((document["bootstrap_replicates"], len(names)))
        for i, row in enumerate(draws):
            ids = np.concatenate([rng.choice(group, len(group), replace=True) for group in groups])
            observed = _classification(y[ids], scores[ids], document["threshold"])
            row[:] = [observed[name] for name in names]
            if progress and i % 100 == 0:
                progress(f"External conditional bootstrap {i + 1}/{len(draws)}")
        lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
        precision, recall, _ = precision_recall_curve(y, scores)
        fpr, tpr, _ = roc_curve(y, scores)
        metrics["pr_auc"] = float(auc(recall, precision))
        result = {key: value for key, value in document.items() if key != "feature_hashes"}
        result.pop("result", None)
        result.update(
            protocol_id=identifier,
            scope="external_frozen_classification_assessment",
            completed=now(),
            metrics=metrics,
            primary_acceptance_met=metrics["roc_auc"] >= document["minimum_auc"],
            intervals=[
                {
                    "metric": name,
                    "estimate": metrics[name],
                    "lower": float(lower[i]),
                    "upper": float(upper[i]),
                }
                for i, name in enumerate(names)
            ],
            roc={"fpr": fpr.tolist(), "tpr": tpr.tolist()},
            pr={"precision": precision.tolist(), "recall": recall.tolist()},
            bootstrap_method="1000 class-stratified paired event draws; 95% equal-tail percentile bounds; frozen threshold/model",
            original_test_changed=False,
            active_model_changed=False,
        )
        write_json(root / f"reports/evaluation/external_{identifier}.json", result)
        with transaction(root) as connection:
            document["result"] = result
            connection.execute(
                "UPDATE external_evaluations SET document=?,status='complete' WHERE id=?",
                (json.dumps(document), identifier),
            )
            audit(
                connection,
                actor,
                "external_evaluation_completed",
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
                "UPDATE external_evaluations SET status='failed_consumed' WHERE id=?", (identifier,)
            )
            audit(
                connection,
                actor,
                "external_evaluation_failed_consumed",
                {"protocol_id": identifier},
            )
        raise

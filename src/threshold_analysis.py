"""Validation-only threshold diagnostics and auditable, immutable score snapshots."""

import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data_loader import DATA_PATH, FEATURES, validate_features
from src.evaluate import ams, normalised_weights
from src.preprocessing import encode_labels
from src.utils import ROOT

SNAPSHOT_COLUMNS = ["EventId", "target", "signal_score", "physical_weight", "evaluation_weight"]


def _vectors(y, scores, weights) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reject nonfinite, inconsistent, single-class or out-of-domain diagnostics."""
    y = np.asarray(y, dtype=float)
    scores = np.asarray(scores, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if y.ndim != 1 or scores.shape != y.shape or weights.shape != y.shape or not len(y):
        raise ValueError(
            "Labels, scores and weights must be nonempty matching one-dimensional arrays."
        )
    if not all(np.isfinite(values).all() for values in [y, scores, weights]):
        raise ValueError("Threshold inputs must contain finite values.")
    if not np.isin(y, [0, 1]).all() or len(np.unique(y)) != 2:
        raise ValueError("Validation diagnostics require both binary classes (0 and 1).")
    if ((scores < 0) | (scores > 1)).any() or (weights < 0).any():
        raise ValueError("Scores must be in [0, 1] and evaluation weights nonnegative.")
    return y.astype(np.int8), scores, weights


def _point(y: np.ndarray, scores: np.ndarray, weights: np.ndarray, threshold: float) -> dict:
    """Evaluate one threshold exactly, using the same score >= threshold rule as inference."""
    selected = scores >= threshold
    signal = y == 1
    tp = int((selected & signal).sum())
    fp = int((selected & ~signal).sum())
    fn = int((~selected & signal).sum())
    tn = int((~selected & ~signal).sum())
    signal_yield = float(weights[selected & signal].sum())
    background_yield = float(weights[selected & ~signal].sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": float(threshold),
        "ams": ams(signal_yield, background_yield),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": (tp + tn) / len(y),
        "specificity": tn / (tn + fp),
        "false_positive_rate": fp / (tn + fp),
        "signal_yield": signal_yield,
        "background_yield": background_yield,
        "selected_events": tp + fp,
        "selected_fraction": (tp + fp) / len(y),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def threshold_metrics(y, scores, weights, threshold: float) -> dict:
    """Compute unweighted classification metrics and separately weighted physical yields."""
    y, scores, weights = _vectors(y, scores, weights)
    threshold = float(threshold)
    if not np.isfinite(threshold) or not 0 <= threshold <= 1.000001:
        raise ValueError("Threshold must be finite and between 0 and 1.000001.")
    return _point(y, scores, weights, threshold)


def threshold_curve(y, scores, weights, saved_threshold: float) -> pd.DataFrame:
    """Evaluate a deterministic quantile grid plus the reference/saved operating points.

    Curves are diagnostics on validation only. The saved deployment threshold is not
    changed. The 1.000001 endpoint explicitly represents rejecting every event.
    """
    y, scores, weights = _vectors(y, scores, weights)
    threshold_metrics(y, scores, weights, saved_threshold)
    candidates = np.unique(
        np.r_[0.0, 0.5, 1.0, 1.000001, saved_threshold, np.quantile(scores, np.linspace(0, 1, 201))]
    )
    return pd.DataFrame([_point(y, scores, weights, threshold) for threshold in candidates])


def recall_operating_points(y, scores, weights, targets=(0.5, 0.8, 0.9)) -> pd.DataFrame:
    """Highest inclusive score cutoff meeting each empirical validation recall target.

    Whole score ties are retained. The highest feasible cutoff minimizes background
    acceptance among scalar score thresholds meeting the target on these rows;
    it gives no population recall guarantee and does not optimize weighted AMS.
    """
    y, scores, weights = _vectors(y, scores, weights)
    targets = np.asarray(targets, dtype=float)
    if targets.ndim != 1 or not len(targets) or not np.isfinite(targets).all():
        raise ValueError("Recall targets must be a nonempty finite vector in (0, 1].")
    if ((targets <= 0) | (targets > 1)).any():
        raise ValueError("Recall targets must be in (0, 1].")
    signal_scores = np.sort(scores[y == 1])[::-1]
    points = []
    for target in targets:
        required = int(np.ceil(float(target) * len(signal_scores)))
        threshold = float(signal_scores[required - 1])
        points.append(
            {
                "operating_point": f"Validation recall target ≥{target:.0%}",
                "target_recall": float(target),
                **_point(y, scores, weights, threshold),
            }
        )
    return pd.DataFrame(points)


def operating_points(
    y, scores, weights, saved_threshold: float, preview_threshold: float
) -> pd.DataFrame:
    """Compare a frozen operating point, a conventional reference and validation alternatives."""
    curve = threshold_curve(y, scores, weights, saved_threshold)
    points = [
        ("Saved model threshold", saved_threshold),
        ("Reference threshold (0.5)", 0.5),
        ("Validation F1 maximum (grid)", float(curve.loc[curve.f1.idxmax(), "threshold"])),
        ("Validation AMS maximum (grid)", float(curve.loc[curve.ams.idxmax(), "threshold"])),
        ("Interactive preview", preview_threshold),
    ]
    comparison = pd.DataFrame(
        [
            {"operating_point": label, **threshold_metrics(y, scores, weights, threshold)}
            for label, threshold in points
        ]
    )
    return pd.concat(
        [
            comparison.iloc[:-1],
            recall_operating_points(y, scores, weights).drop(columns="target_recall"),
            comparison.iloc[-1:],
        ],
        ignore_index=True,
    )


def _run_id(run_id: str) -> str:
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid local experiment identifier.")
    return run_id


def _validation_ids(report: dict) -> list[int]:
    """Fail closed if saved partitions overlap or their exact identity is unavailable."""
    splits = report.get("split_event_ids", {})
    if not all(name in splits for name in ["train", "validation", "test"]):
        raise ValueError("Exact saved train/validation/test identifiers are required.")
    groups = {
        name: set(values)
        for name, values in splits.items()
        if name in ["train", "validation", "test"]
    }
    if any(len(groups[name]) != len(splits[name]) for name in groups):
        raise ValueError("Saved partition identifiers contain duplicates.")
    if (
        groups["train"] & groups["validation"]
        or groups["train"] & groups["test"]
        or groups["validation"] & groups["test"]
    ):
        raise ValueError("Saved partitions overlap; refusing threshold diagnostics.")
    ids = splits["validation"]
    if not ids or not all(isinstance(value, int) for value in ids):
        raise ValueError("Validation event identifiers must be a nonempty integer list.")
    if len(ids) != report["split_sizes"][1]:
        raise ValueError("Saved validation size does not match the saved identifiers.")
    return ids


def _matches_original(report: dict, rows: pd.DataFrame) -> None:
    """Require exact validation identity and reproduce the original selected-model results."""
    ids = _validation_ids(report)
    if rows.EventId.tolist() != ids:
        raise ValueError("Snapshot does not match this run's ordered validation event IDs.")
    model = report["selected_model"]
    expected = report["validation"][model]
    observed = threshold_metrics(
        rows.target, rows.signal_score, rows.evaluation_weight, expected["threshold"]
    )
    auc = roc_auc_score(rows.target, rows.signal_score)
    if not np.isclose(auc, expected["roc_auc"], rtol=0, atol=1e-8):
        raise ValueError("Validation scores do not reproduce the original ROC-AUC.")
    for metric in ["precision", "recall", "f1", "accuracy", "specificity", "ams"]:
        if not np.isclose(observed[metric], expected[metric], rtol=1e-7, atol=1e-8):
            raise ValueError(f"Validation scores/weights do not reproduce original {metric}.")
    actual_matrix = [[observed["tn"], observed["fp"]], [observed["fn"], observed["tp"]]]
    if actual_matrix != expected["confusion_matrix"]:
        raise ValueError("Validation scores do not reproduce the original confusion matrix.")


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_bytes(payload)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_validation_snapshot(
    report: dict,
    validation: pd.DataFrame,
    scores,
    population_counts: dict,
    root: Path = ROOT,
    source: str = "training",
) -> tuple[pd.DataFrame, dict]:
    """Persist only validation predictions, without changing any model or run report."""
    run_id = _run_id(report["run_id"])
    _validation_ids(report)
    y = encode_labels(validation.Label).to_numpy()
    weights = normalised_weights(validation, population_counts)
    _vectors(y, scores, weights)
    physical = validation.Weight.to_numpy(dtype=float)
    if not np.isfinite(physical).all() or (physical < 0).any():
        raise ValueError("Physical validation weights must be finite and nonnegative.")
    rows = pd.DataFrame(
        {
            "EventId": validation.EventId.to_numpy(),
            "target": y,
            "signal_score": np.asarray(scores, dtype=float),
            "physical_weight": physical,
            "evaluation_weight": weights,
        }
    )
    _matches_original(report, rows)
    payload = rows.to_csv(index=False, float_format="%.17g").encode("utf-8")
    metadata = {
        "schema_version": 1,
        "scope": "validation_only",
        "run_id": run_id,
        "model_name": report["selected_model"],
        "saved_threshold": report["validation"][report["selected_model"]]["threshold"],
        "rows": len(rows),
        "population_class_counts": {key: int(value) for key, value in population_counts.items()},
        "weight_convention": "Weight * population_class_count / validation_class_count",
        "source": source,
        "csv_sha256": hashlib.sha256(payload).hexdigest(),
    }
    directory = root / "reports/validation"
    _atomic_bytes(directory / f"{run_id}.csv", payload)
    _atomic_bytes(
        directory / f"{run_id}.json", json.dumps(metadata, indent=2, allow_nan=False).encode()
    )
    return rows, metadata


def load_validation_snapshot(report: dict, root: Path = ROOT) -> tuple[pd.DataFrame, dict]:
    """Read and validate a score snapshot; no dataset or fitted model is accessed."""
    run_id = _run_id(report["run_id"])
    directory = root / "reports/validation"
    metadata = json.loads((directory / f"{run_id}.json").read_text(encoding="utf-8"))
    payload = (directory / f"{run_id}.csv").read_bytes()
    if metadata.get("scope") != "validation_only" or metadata.get("schema_version") != 1:
        raise ValueError("Unsupported validation snapshot scope or schema.")
    if metadata.get("run_id") != run_id or metadata.get("model_name") != report["selected_model"]:
        raise ValueError("Validation snapshot belongs to a different experiment/model.")
    if hashlib.sha256(payload).hexdigest() != metadata.get("csv_sha256"):
        raise ValueError("Validation snapshot integrity check failed.")
    rows = pd.read_csv(io.BytesIO(payload), float_precision="round_trip")
    if list(rows) != SNAPSHOT_COLUMNS or len(rows) != metadata.get("rows"):
        raise ValueError("Validation snapshot schema/row count mismatch.")
    if not np.isfinite(rows.physical_weight).all() or (rows.physical_weight < 0).any():
        raise ValueError("Invalid physical weights in validation snapshot.")
    expected_threshold = report["validation"][report["selected_model"]]["threshold"]
    if metadata.get("saved_threshold") != expected_threshold:
        raise ValueError("Snapshot's frozen threshold differs from the original report.")
    _matches_original(report, rows)
    return rows, metadata


def prepare_validation_snapshot(
    run_id: str, root: Path = ROOT, data_path: Path = DATA_PATH
) -> tuple[pd.DataFrame, dict]:
    """Reconstruct an older run from exact IDs and score validation rows only.

    Full-release label counts establish inclusion probabilities, as in original
    training. Test/train feature rows are not passed to the estimator or metrics.
    Original validation metrics must reproduce before the new snapshot is accepted.
    """
    run_id = _run_id(run_id)
    report = json.loads((root / f"reports/metrics/{run_id}.json").read_text(encoding="utf-8"))
    if report.get("run_id") != run_id:
        raise ValueError("Run report identifier mismatch.")
    ids = _validation_ids(report)
    directory = root / "reports/validation"
    if (directory / f"{run_id}.json").exists():
        return load_validation_snapshot(report, root)
    wanted = set(ids)
    chunks, counts, population = [], Counter(), 0
    columns = ["EventId", *FEATURES, "Label", "Weight"]
    for chunk in pd.read_csv(data_path, usecols=columns, chunksize=50000):
        if not chunk.Label.isin(["b", "s"]).all():
            raise ValueError("Source dataset contains invalid labels.")
        counts.update(chunk.Label.value_counts().to_dict())
        population += len(chunk)
        selected = chunk[chunk.EventId.isin(wanted)]
        if not selected.empty:
            chunks.append(selected)
    if population != report["population"]:
        raise ValueError("Source dataset population differs from the original experiment.")
    if not chunks:
        raise ValueError("Saved validation events are absent from the source dataset.")
    validation = pd.concat(chunks, ignore_index=True)
    if validation.EventId.duplicated().any() or set(validation.EventId) != wanted:
        raise ValueError("Source dataset is missing validation events or contains duplicate IDs.")
    validation = validation.set_index("EventId").loc[ids].reset_index()
    bundle = joblib.load(root / f"models/{run_id}.joblib")
    if bundle.get("run_id") != run_id or bundle.get("model_name") != report["selected_model"]:
        raise ValueError("Saved model does not belong to this experiment.")
    saved_threshold = report["validation"][report["selected_model"]]["threshold"]
    if bundle.get("threshold") != saved_threshold or bundle.get("features") != FEATURES:
        raise ValueError("Model schema or saved threshold differs from the experiment report.")
    scores = bundle["pipeline"].predict_proba(validate_features(validation))[:, 1]
    return save_validation_snapshot(
        report,
        validation,
        scores,
        dict(counts),
        root,
        source="reconstructed_from_saved_validation_ids",
    )

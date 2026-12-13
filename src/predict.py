"""Validated single/batch inference; uploaded serialized models are never loaded."""

import csv
import io

import joblib
import numpy as np
import pandas as pd

from src.data_loader import validate_features
from src.utils import ROOT
from src.telemetry import observe


def load_model(path=None, root=ROOT) -> dict:
    """Load only a trusted local artifact (Joblib can execute arbitrary code)."""
    if path is None:
        from src.registry import active_run, verify_registered

        active = active_run(root)
        if active:
            verify_registered(active, root)
            path = root / f"models/{active}.joblib"
    path = path or root / "models/best.joblib"
    if not path.exists():
        raise FileNotFoundError("Train a model before making predictions.")
    return joblib.load(path)


def predict_batch(frame: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    """Validate complete physics schema and return original rows with predictions."""
    with observe("batch_prediction"):
        return _predict(frame, bundle)


def _predict(frame, bundle):
    values = validate_features(frame)
    scores = bundle["pipeline"].predict_proba(values)[:, 1]
    if (
        len(scores) != len(frame)
        or not np.isfinite(scores).all()
        or ((scores < 0) | (scores > 1)).any()
    ):
        raise ValueError("The saved model produced invalid classification scores.")
    result = frame.copy()
    result["signal_score"] = scores
    result["prediction"] = ["s" if x >= bundle["threshold"] else "b" for x in scores]
    result["threshold"] = bundle["threshold"]
    result["model_run_id"] = bundle.get("run_id", "unknown")
    result["model_name"] = bundle.get("model_name", "unknown")
    result["score_interpretation"] = (
        "Uncalibrated simulation classifier score; not a discovery probability."
    )
    return result


def predict_event(event: dict, bundle: dict) -> dict:
    """Apply exactly the same pipeline as batch inference."""
    with observe("single_prediction"):
        return _predict(pd.DataFrame([event]), bundle).iloc[0].to_dict()


def read_uploaded_csv(content: bytes) -> pd.DataFrame:
    """Bounded UTF-8 CSV parsing that rejects ambiguous headers and invalid features."""
    if len(content) > 25 * 1024 * 1024:
        raise ValueError("Upload exceeds 25 MB.")
    text = content.decode("utf-8-sig")
    header = next(csv.reader(io.StringIO(text)), [])
    if len(header) != len(set(header)):
        raise ValueError("CSV contains duplicate column names.")
    try:
        frame = pd.read_csv(io.StringIO(text), nrows=100001)
    except pd.errors.EmptyDataError as error:
        raise ValueError("CSV is empty.") from error
    if len(frame) > 100000:
        raise ValueError("Upload exceeds 100,000 rows.")
    validate_features(frame)
    return frame


def export_predictions(frame: pd.DataFrame) -> str:
    """Neutralize formulas in retained string metadata when exported to spreadsheets."""
    safe = frame.copy()
    for column in safe.select_dtypes(include="object"):
        safe[column] = safe[column].map(
            lambda value: "'" + value
            if isinstance(value, str) and value.startswith(("=", "+", "-", "@", "\t", "\r"))
            else value
        )
    return safe.to_csv(index=False)

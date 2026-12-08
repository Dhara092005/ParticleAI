"""Read exact training/validation context while excluding final test feature rows."""

import hashlib

import pandas as pd
import numpy as np

from src.data_loader import DATA_PATH, FEATURES, validate_features
from src.predict import load_model
from src.threshold_analysis import _validation_ids, load_validation_snapshot
from src.utils import ROOT


def research_context(report, root=ROOT, path=DATA_PATH):
    validation_ids = _validation_ids(report)
    train_ids = report["split_event_ids"]["train"]
    wanted = set(train_ids) | set(validation_ids)
    chunks = []
    for chunk in pd.read_csv(
        path, usecols=["EventId", "Label", "Weight", *FEATURES], chunksize=50000
    ):
        selected = chunk[chunk.EventId.isin(wanted)]
        if not selected.empty:
            chunks.append(selected)
    if not chunks:
        raise ValueError("Saved development events are missing.")
    frame = pd.concat(chunks).set_index("EventId")
    if frame.index.duplicated().any() or set(frame.index) != wanted:
        raise ValueError("Missing or duplicated saved development events.")
    train = frame.loc[train_ids].reset_index()
    validation = frame.loc[validation_ids].reset_index()
    validate_features(train)
    validate_features(validation)
    rows, metadata = load_validation_snapshot(report, root)
    if validation.Label.map({"b": 0, "s": 1}).tolist() != rows.target.tolist():
        raise ValueError("Validation labels differ from the verified snapshot.")
    model_path = root / f"models/{report['run_id']}.joblib"
    bundle = load_model(model_path)
    if (
        bundle.get("run_id") != report["run_id"]
        or bundle.get("features") != FEATURES
        or bundle.get("threshold") != metadata["saved_threshold"]
    ):
        raise ValueError("Saved model identity/schema/threshold mismatch.")
    metadata = {**metadata, "model_sha256": hashlib.sha256(model_path.read_bytes()).hexdigest()}
    actual = bundle["pipeline"].predict_proba(validate_features(validation))[:, 1]
    if not np.allclose(actual, rows.signal_score, rtol=1e-7, atol=1e-8):
        raise ValueError("Saved model/source features do not reproduce the validation scores.")
    return train, validation, rows, metadata, bundle

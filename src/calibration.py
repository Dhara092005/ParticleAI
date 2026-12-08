"""Training-only cross-fitted sigmoid candidate; validation diagnostics, no promotion."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.data_loader import validate_features
from src.preprocessing import encode_labels


def reliability(y, scores, bins=10):
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if y.ndim != 1 or scores.shape != y.shape or not len(y) or not np.isin(y, [0, 1]).all():
        raise ValueError("Calibration requires matching nonempty binary labels and scores.")
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores must be finite and in [0, 1].")
    if not isinstance(bins, int) or not 2 <= bins <= 50:
        raise ValueError("Use 2–50 reliability bins.")
    index = np.minimum((scores * bins).astype(int), bins - 1)
    rows = []
    for i in range(bins):
        mask = index == i
        if mask.any():
            rows.append(
                {
                    "bin_lower": i / bins,
                    "bin_upper": (i + 1) / bins,
                    "count": int(mask.sum()),
                    "mean_score": float(scores[mask].mean()),
                    "signal_fraction": float(y[mask].mean()),
                }
            )
    ece = sum(
        row["count"] / len(y) * abs(row["mean_score"] - row["signal_fraction"]) for row in rows
    )
    return {
        "brier_score": float(brier_score_loss(y, scores)),
        "log_loss": float(log_loss(y, np.column_stack([1 - scores, scores]), labels=[0, 1])),
        "ece_10_bins": float(ece),
        "bins": rows,
    }


def _logit(scores):
    clipped = np.clip(np.asarray(scores, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


def calibrate_candidate(train, validation_rows, bundle, seed=42):
    """Fit mapping to train-only out-of-fold predictions, apply to frozen validation scores."""
    y = encode_labels(train.Label)
    if y.value_counts().min() < 3:
        raise ValueError(
            "Three-fold calibration requires at least three training events per class."
        )
    oof = cross_val_predict(
        clone(bundle["pipeline"]),
        validate_features(train),
        y,
        cv=StratifiedKFold(3, shuffle=True, random_state=seed),
        method="predict_proba",
        n_jobs=1,
    )[:, 1]
    mapping = LogisticRegression(C=1e6, max_iter=1000, random_state=seed)
    mapping.fit(_logit(oof), y)
    calibrated = mapping.predict_proba(_logit(validation_rows.signal_score))[:, 1]
    raw = reliability(validation_rows.target, validation_rows.signal_score)
    candidate = reliability(validation_rows.target, calibrated)
    return {
        "scope": "validation_only",
        "method": "3-fold train-only OOF logistic mapping on logit scores",
        "seed": seed,
        "training_rows": len(train),
        "validation_rows": len(validation_rows),
        "raw": raw,
        "candidate": candidate,
        "coefficient": float(mapping.coef_[0, 0]),
        "intercept": float(mapping.intercept_[0]),
        "deployment_changed": False,
        "limitations": "Diagnostic candidate only. Model/hyperparameters were selected using validation; "
        "selection optimism remains. Cross-fitted models use less training data than the frozen model. "
        "Calibration need not improve. Metrics are unweighted and conditional on the simulation class "
        "mixture, not real-detector probabilities. Frozen raw-score threshold is not applied to calibrated scores.",
    }


def calibration_table(result):
    return pd.DataFrame(
        [
            {"scores": name, **{key: value for key, value in result[name].items() if key != "bins"}}
            for name in ["raw", "candidate"]
        ]
    )

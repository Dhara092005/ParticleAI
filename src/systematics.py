"""Paired user-supplied variations with provenance; no invented detector uncertainties."""

import hashlib

import numpy as np
import pandas as pd

from src.data_loader import FEATURES, validate_features
from src.predict import read_uploaded_csv
from src.robustness import slice_metrics


def evaluate_variation(payload, rows, bundle, source_reference, rationale, reviewer=""):
    if len(source_reference.strip()) < 12 or len(rationale.strip()) < 30:
        raise ValueError(
            "Provide a source/citation and a 30-character physical justification for the variation."
        )
    variation = read_uploaded_csv(payload)
    if not set(variation) <= set(FEATURES + ["EventId", "Weight"]) or "EventId" not in variation:
        raise ValueError("Variation requires EventId, the 30 features and optional Weight only.")
    ids = pd.to_numeric(variation.EventId, errors="raise")
    if (
        not np.isfinite(ids).all()
        or not (ids == np.floor(ids)).all()
        or ids.duplicated().any()
        or set(ids) != set(rows.EventId)
    ):
        raise ValueError(
            "Variation must match the exact validation event IDs once each; extra/test IDs are forbidden."
        )
    variation = variation.assign(EventId=ids).set_index("EventId").loc[rows.EventId].reset_index()
    weights = rows.evaluation_weight.to_numpy().copy()
    if "Weight" in variation:
        changed = pd.to_numeric(variation.Weight, errors="raise").to_numpy()
        nominal = rows.physical_weight.to_numpy()
        if not np.isfinite(changed).all() or (changed < 0).any():
            raise ValueError("Variation weights must be finite and nonnegative.")
        # Recover per-class inclusion factors, including zero-weight rows.
        for label in [0, 1]:
            mask = rows.target.to_numpy() == label
            positive = mask & (nominal > 0)
            if not positive.any():
                raise ValueError("Cannot recover class inclusion factor from zero nominal weights.")
            factor = float(np.median(weights[positive] / nominal[positive]))
            weights[mask] = changed[mask] * factor
    scores = bundle["pipeline"].predict_proba(validate_features(variation))[:, 1]
    threshold = bundle["threshold"]
    baseline = slice_metrics(rows.target, rows.signal_score, rows.evaluation_weight, threshold)
    shifted = slice_metrics(rows.target, scores, weights, threshold)
    return {
        "scope": "validation_only_user_supplied_variation",
        "source_reference": source_reference,
        "physical_rationale": rationale,
        "reviewer_attestation": reviewer or None,
        "domain_review_verified_by_software": False,
        "input_sha256": hashlib.sha256(payload).hexdigest(),
        "threshold": threshold,
        "baseline": baseline,
        "variation": shifted,
        "mean_absolute_score_change": float(np.abs(scores - rows.signal_score.to_numpy()).mean()),
        "limitations": "A supplied variation and review statement do not establish detector validity. "
        "The operator must justify correlations, magnitudes, weights and provenance. "
        "No nuisance-parameter likelihood, combined systematic uncertainty or discovery inference is implied. "
        "Only exact validation events are scored with the frozen model/threshold.",
    }

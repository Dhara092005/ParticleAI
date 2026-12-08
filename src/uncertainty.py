"""Conditional, class-stratified event bootstrap on frozen validation predictions."""

import numpy as np
from sklearn.metrics import roc_auc_score

from src.threshold_analysis import _vectors, threshold_metrics

METRICS = ("roc_auc", "precision", "recall", "f1", "ams", "signal_yield", "background_yield")
LIMITATIONS = (
    "Exploratory percentile intervals conditional on the fitted model, fixed threshold and "
    "observed class counts. The model and threshold were selected using this validation set; "
    "these intervals do not correct selection optimism or measure training/threshold-search "
    "variability. They exclude detector/systematic uncertainty, class-prevalence uncertainty "
    "and event dependence. Sparse or highly weighted selections can have poor bootstrap "
    "coverage, including misleading zero-width intervals. These are not discovery significance "
    "intervals or new final test results."
)


def bootstrap_validation(
    y,
    scores,
    weights,
    threshold: float,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """Resample complete event tuples independently within each observed class.

    Each draw has the original class counts, preserving the original inverse-class
    inclusion factors in evaluation weights. Scores and weights always travel
    with their event. No refitting, threshold search or test data access occurs.
    Precision/F1 therefore condition on the observed validation class mixture.
    """
    y, scores, weights = _vectors(y, scores, weights)
    if (
        isinstance(n_resamples, (bool, np.bool_))
        or not isinstance(n_resamples, (int, np.integer))
        or not 200 <= n_resamples <= 5000
    ):
        raise ValueError("Use an integer between 200 and 5000 bootstrap replicates.")
    if (
        isinstance(seed, (bool, np.bool_))
        or not isinstance(seed, (int, np.integer))
        or not 0 <= seed <= 2**32 - 1
    ):
        raise ValueError("Seed must be an integer between 0 and 2**32 - 1.")
    if not np.isfinite(confidence) or not 0.80 <= confidence <= 0.99:
        raise ValueError("Confidence must be between 0.80 and 0.99.")
    point = threshold_metrics(y, scores, weights, threshold)
    point["roc_auc"] = float(roc_auc_score(y, scores))
    groups = [np.flatnonzero(y == label) for label in (0, 1)]
    rng = np.random.default_rng(seed)
    draws = np.empty((n_resamples, len(METRICS)))
    no_background = 0
    for row in draws:
        indices = np.concatenate(
            [rng.choice(group, size=len(group), replace=True) for group in groups]
        )
        sample = threshold_metrics(y[indices], scores[indices], weights[indices], threshold)
        sample["roc_auc"] = float(roc_auc_score(y[indices], scores[indices]))
        no_background += sample["fp"] == 0
        row[:] = [sample[name] for name in METRICS]
    tail = (1 - confidence) / 2
    bounds = np.quantile(draws, [tail, 1 - tail], axis=0, method="linear")
    warnings = []
    if min(len(group) for group in groups) < 20:
        warnings.append("Fewer than 20 validation events in a class; intervals may be unreliable.")
    if min(point["tp"], point["fp"]) < 10:
        warnings.append(
            "Fewer than 10 selected events in at least one class; sparse-tail intervals are fragile."
        )
    if any(low == high for low, high in bounds.T):
        warnings.append(
            "At least one interval has zero width; this does not establish zero uncertainty."
        )
    return {
        "schema_version": 1,
        "scope": "validation_only",
        "method": "class_stratified_paired_event_percentile_bootstrap",
        "threshold": float(threshold),
        "confidence_level": float(confidence),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "class_counts": {str(label): len(group) for label, group in enumerate(groups)},
        "selected_counts": {"signal": point["tp"], "background": point["fp"]},
        "zero_selected_background_fraction": no_background / n_resamples,
        "intervals": [
            {
                "metric": name,
                "estimate": point[name],
                "lower": float(bounds[0, i]),
                "upper": float(bounds[1, i]),
                "bootstrap_std": float(draws[:, i].std(ddof=1)),
            }
            for i, name in enumerate(METRICS)
        ],
        "ams_replicates": draws[:, METRICS.index("ams")].tolist(),
        "warnings": warnings,
        "limitations": LIMITATIONS,
        "deployment_changed": False,
        "final_test_results_changed": False,
    }

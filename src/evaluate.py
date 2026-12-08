"""Classification metrics and official weighted Approximate Median Significance."""

import numpy as np
from scipy.special import xlog1py
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def ams(signal: float, background: float, regularization: float = 10.0) -> float:
    """Official AMS using expected weighted yields, natural logarithm and b_r=10."""
    if not np.isfinite([signal, background, regularization]).all():
        raise ValueError("AMS inputs must be finite.")
    if signal < 0 or background < 0 or regularization <= 0:
        raise ValueError("Yields must be nonnegative and regularization positive.")
    value = 2 * (
        xlog1py(signal + background + regularization, signal / (background + regularization))
        - signal
    )
    return float(np.sqrt(max(value, 0)))


def weighted_ams(y, predicted, weights) -> float:
    """Sum physical signal/background yields passing the selected threshold."""
    y, predicted, weights = np.asarray(y), np.asarray(predicted), np.asarray(weights)
    if y.shape != predicted.shape or y.shape != weights.shape:
        raise ValueError("Labels, predictions and weights must have equal shape.")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Weights must be finite and nonnegative.")
    return ams(weights[(y == 1) & predicted].sum(), weights[(y == 0) & predicted].sum())


def normalised_weights(partition, population: dict):
    """Inverse class inclusion correction to full-release expected event yields.

    population maps class labels to full-release counts. This corrects rounding in
    stratified sample and partition allocation; Weight remains physically scaled.
    """
    counts = partition.Label.value_counts()
    return (
        partition.Weight.to_numpy()
        * partition.Label.map(
            {label: population[label] / counts[label] for label in counts.index}
        ).to_numpy()
    )


def optimise_threshold(y, scores, weights) -> tuple[float, float]:
    """Search 201 score quantiles on validation only, with deterministic ties."""
    candidates = np.unique(np.r_[0, np.quantile(scores, np.linspace(0, 1, 201)), 1.000001])
    results = [weighted_ams(y, scores >= threshold, weights) for threshold in candidates]
    best = int(np.argmax(results))
    return float(candidates[best]), results[best]


def evaluate(y, scores, weights, threshold: float) -> dict:
    """Ordinary classification metrics plus separately identified weighted AMS."""
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y, scores)
    precision, recall, _ = precision_recall_curve(y, scores)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)),
        "pr_auc": float(auc(recall, precision)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "ams": weighted_ams(y, predicted, weights),
        "threshold": threshold,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr": {"recall": recall.tolist(), "precision": precision.tolist()},
        "classification_report": classification_report(
            y, predicted, output_dict=True, zero_division=0
        ),
    }

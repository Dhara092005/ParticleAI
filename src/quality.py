"""Training-reference feature quality and descriptive distribution shift diagnostics."""

import numpy as np
from scipy.stats import ks_2samp

from src.data_loader import FEATURES, validate_features


def quality_summary(frame):
    values = validate_features(frame)
    return {
        "rows": len(frame),
        "duplicate_feature_rows": int(values.duplicated().sum()),
        "features": [
            {
                "feature": name,
                "missing": int(values[name].isna().sum()),
                "missing_fraction": float(values[name].isna().mean()),
                "observed": int(values[name].notna().sum()),
            }
            for name in FEATURES
        ],
    }


def drift_report(reference, incoming):
    """Training-derived quantile bins; KS distance only, no p-value or pass/fail claim."""
    reference, incoming = validate_features(reference), validate_features(incoming)
    results = []
    for name in FEATURES:
        left, right = reference[name].dropna().to_numpy(), incoming[name].dropna().to_numpy()
        row = {
            "feature": name,
            "reference_observed": len(left),
            "incoming_observed": len(right),
            "reference_missing": float(reference[name].isna().mean()),
            "incoming_missing": float(incoming[name].isna().mean()),
            "ks_distance": None,
            "psi": None,
            "outside_training_range": None,
        }
        if len(left) and len(right):
            interior = np.unique(np.quantile(left, np.linspace(0, 1, 11))[1:-1])
            edges = np.r_[-np.inf, interior, np.inf]
            p = np.histogram(left, edges)[0] / len(left)
            q = np.histogram(right, edges)[0] / len(right)
            p, q = (p + 1e-6) / (p + 1e-6).sum(), (q + 1e-6) / (q + 1e-6).sum()
            row.update(
                ks_distance=float(ks_2samp(left, right, method="asymp").statistic),
                psi=float(np.sum((q - p) * np.log(q / p))),
                outside_training_range=float(((right < left.min()) | (right > left.max())).mean()),
            )
        row["missing_fraction_change"] = row["incoming_missing"] - row["reference_missing"]
        results.append(row)
    return {
        "scope": "descriptive_feature_shift",
        "reference_rows": len(reference),
        "incoming_rows": len(incoming),
        "features": results,
        "incoming_quality": quality_summary(incoming),
        "method": "Unweighted KS distance and PSI, training decile bins, 1e-6 additive smoothing.",
        "limitations": "Descriptive screening only; no universal drift threshold or p-values. "
        "Ties, small samples, dependence and class-mixture changes affect interpretation. "
        "Missingness is reported separately. Shift does not establish predictive degradation.",
    }

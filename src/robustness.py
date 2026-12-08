"""Fixed-threshold validation slices and explicitly hypothetical sensitivity checks."""

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

from src.data_loader import validate_features
from src.evaluate import ams


def slice_metrics(y, scores, weights, threshold):
    y, scores, weights = np.asarray(y), np.asarray(scores), np.asarray(weights)
    selected = scores >= threshold
    s, b = weights[selected & (y == 1)].sum(), weights[selected & (y == 0)].sum()
    return {
        "rows": len(y),
        "signal_events": int((y == 1).sum()),
        "background_events": int((y == 0).sum()),
        "selected_signal": int((selected & (y == 1)).sum()),
        "selected_background": int((selected & (y == 0)).sum()),
        "precision": float(precision_score(y, selected, zero_division=0)),
        "recall": float(recall_score(y, selected, zero_division=0)) if (y == 1).any() else None,
        "f1": float(f1_score(y, selected, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, scores)) if len(np.unique(y)) == 2 else None,
        "signal_yield": float(s),
        "background_yield": float(b),
        "ams": ams(float(s), float(b)),
    }


def effective_size(weights):
    weights = np.asarray(weights, dtype=float)
    return float(weights.sum() ** 2 / np.square(weights).sum()) if np.square(weights).sum() else 0.0


def robustness_report(train, validation, rows, bundle):
    values, training = validate_features(validation), validate_features(train)
    y, scores, weights = (
        rows.target.to_numpy(),
        rows.signal_score.to_numpy(),
        rows.evaluation_weight.to_numpy(),
    )
    threshold = bundle["threshold"]
    slices = []
    for feature in ["PRI_jet_num", "PRI_tau_pt", "DER_mass_vis"]:
        if feature == "PRI_jet_num":
            categories = [(f"jets = {i}", values[feature] == i) for i in range(4)]
        else:
            edges = np.unique(training[feature].dropna().quantile([1 / 3, 2 / 3]).to_numpy())
            categories = []
            lower = -np.inf
            for upper in np.r_[edges, np.inf]:
                categories.append(
                    (
                        f"{feature}: ({lower:.3g}, {upper:.3g}]",
                        (values[feature] > lower) & (values[feature] <= upper),
                    )
                )
                lower = upper
        categories.append((f"{feature}: missing", values[feature].isna()))
        for label, mask in categories:
            if mask.any():
                slices.append(
                    {
                        "slice": label,
                        **slice_metrics(y[mask], scores[mask], weights[mask], threshold),
                    }
                )
    baseline = slice_metrics(y, scores, weights, threshold)
    sensitivities = []
    for scale in [0.9, 1.0, 1.1]:
        sensitivities.append(
            {
                "scenario": f"Hypothetical global weight × {scale}",
                **slice_metrics(y, scores, weights * scale, threshold),
            }
        )
    for scale in [0.95, 1.05]:
        altered = values.copy()
        altered["PRI_tau_pt"] *= scale
        changed = bundle["pipeline"].predict_proba(altered)[:, 1]
        sensitivities.append(
            {
                "scenario": f"Hypothetical tau pT × {scale}",
                "mean_absolute_score_change": float(np.abs(changed - scores).mean()),
                **slice_metrics(y, changed, weights, threshold),
            }
        )
    selected = scores >= threshold
    ess = {
        f"{label}_{region}": effective_size(weights[(y == target) & mask])
        for label, target in [("signal", 1), ("background", 0)]
        for region, mask in [("all", np.ones(len(y), dtype=bool)), ("selected", selected)]
    }
    return {
        "scope": "validation_only",
        "threshold": threshold,
        "baseline": baseline,
        "slices": slices,
        "sensitivity": sensitivities,
        "effective_sample_sizes": ess,
        "limitations": "Exploratory slices; small/one-class groups may have undefined AUC/recall. "
        "Original parent-validation weight factors are retained without subgroup renormalization; "
        "subgroup yields are contributions, AMS values are not additive. Cutpoints come from training. "
        "Weight scales and isolated tau-pT shifts are toy stress tests, not detector systematic variations "
        "or physically coherent event reconstructions. No retuning or test scoring occurs.",
    }

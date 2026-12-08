"""Sample-limited model-agnostic explanations using the full trained pipeline."""

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance

from src.data_loader import FEATURES, validate_features
from src.preprocessing import encode_labels


def explain(
    bundle: dict, background: pd.DataFrame, events: pd.DataFrame, sample: int = 80, seed: int = 42
):
    """Permutation SHAP in signal-score space, including imputation/scaling effects."""
    reference = validate_features(background).sample(min(40, len(background)), random_state=seed)
    values = validate_features(events).head(sample)

    def score(array):
        return bundle["pipeline"].predict_proba(pd.DataFrame(array, columns=FEATURES))[:, 1]

    explainer = shap.Explainer(score, reference, algorithm="permutation", seed=seed)
    return explainer(values, max_evals=2 * len(FEATURES) + 1)


def permutation_ranking(bundle: dict, frame: pd.DataFrame, sample: int = 500) -> pd.DataFrame:
    """Held-out ROC-AUC decrease when each feature is randomly shuffled."""
    sample_frame = frame.sample(min(sample, len(frame)), random_state=42)
    result = permutation_importance(
        bundle["pipeline"],
        validate_features(sample_frame),
        encode_labels(sample_frame.Label),
        scoring="roc_auc",
        n_repeats=3,
        random_state=42,
        n_jobs=1,
    )
    return pd.DataFrame(
        {"feature": FEATURES, "importance": result.importances_mean, "std": result.importances_std}
    ).sort_values("importance", ascending=False)


def shap_ranking(explanation) -> pd.DataFrame:
    """Mean absolute contribution; association is not physical causation."""
    return pd.DataFrame(
        {"feature": FEATURES, "importance": np.abs(explanation.values).mean(axis=0)}
    ).sort_values("importance", ascending=False)

"""Training-only imputation and scaling with explicit disjoint partitions."""

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import validate_features


def encode_labels(labels: pd.Series) -> pd.Series:
    """Signal is 1, background is 0; unknown labels are never silently accepted."""
    if not labels.isin(["s", "b"]).all():
        raise ValueError("Expected s/b labels.")
    return labels.map({"s": 1, "b": 0})


def split_data(frame: pd.DataFrame, seed: int = 42) -> tuple:
    """Stratified 70/15/15 split before fitting any learned transform."""
    validate_features(frame)
    train, rest = train_test_split(frame, test_size=0.3, stratify=frame.Label, random_state=seed)
    validation, test = train_test_split(rest, test_size=0.5, stratify=rest.Label, random_state=seed)
    return train, validation, test


def make_pipeline(model, scale: bool = False) -> Pipeline:
    """Median imputation with missing indicators; logistic regression also scales."""
    steps = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))
    ]
    if scale:
        steps.append(("scale", StandardScaler()))
    return Pipeline([*steps, ("model", model)])

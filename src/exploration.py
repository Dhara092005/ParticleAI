"""Read-only scientific data summaries."""

import pandas as pd

from src.data_loader import FEATURES, validate_features


def missing_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Count both sentinel and explicit missing values."""
    values = validate_features(frame)
    return pd.DataFrame(
        {"missing": values.isna().sum(), "percent": values.isna().mean() * 100}
    ).sort_values("percent", ascending=False)


def statistical_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Summarise measured features after masking missing sentinels."""
    return frame[FEATURES].replace(-999, float("nan")).describe().T

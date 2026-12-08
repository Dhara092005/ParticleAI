"""Clearly synthetic fixtures, used exclusively for software tests."""

import numpy as np
import pandas as pd
import pytest

from src.data_loader import FEATURES


@pytest.fixture
def synthetic_events():
    """Not physics: independent normal random values and a simple test label rule."""
    rng = np.random.default_rng(42)
    frame = pd.DataFrame(rng.normal(size=(240, len(FEATURES))), columns=FEATURES)
    frame["PRI_jet_num"] = rng.integers(0, 4, len(frame))
    frame["Label"] = np.where(frame.DER_mass_vis > 0, "s", "b")
    frame.loc[::7, "DER_mass_MMC"] = -999
    frame["Weight"] = rng.uniform(0.1, 2, len(frame))
    frame["KaggleWeight"] = frame.Weight
    frame["KaggleSet"] = "t"
    frame["EventId"] = np.arange(len(frame))
    return frame

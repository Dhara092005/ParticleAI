"""Numerical, leakage and schema regression tests on synthetic data only."""

import math

import numpy as np
import pandas as pd
import pytest

from src.data_loader import FEATURES, validate_dataset, validate_features
from src.evaluate import ams, evaluate, normalised_weights, optimise_threshold, weighted_ams
from src.preprocessing import encode_labels, split_data
from src.train import build_model


def test_schema_and_sentinel(synthetic_events):
    assert validate_dataset(synthetic_events)["rows"] == 240
    clean = validate_features(synthetic_events)
    assert clean.DER_mass_MMC.isna().sum() > 0
    assert list(clean) == FEATURES
    assert "Weight" not in clean


@pytest.mark.parametrize(
    "corruption",
    ["label", "duplicate", "infinity", "weight", "feature", "jet", "nonnumeric", "fractional_id"],
)
def test_invalid_dataset(synthetic_events, corruption):
    frame = synthetic_events.copy()
    if corruption == "label":
        frame.loc[0, "Label"] = "unknown"
    elif corruption == "duplicate":
        frame.loc[0, "EventId"] = frame.loc[1, "EventId"]
    elif corruption == "infinity":
        frame.loc[0, FEATURES[0]] = np.inf
    elif corruption == "weight":
        frame.loc[0, "Weight"] = -1
    elif corruption == "feature":
        frame = frame.drop(columns=FEATURES[0])
    elif corruption == "jet":
        frame.loc[0, "PRI_jet_num"] = 4
    elif corruption == "fractional_id":
        frame["EventId"] = frame.EventId.astype(float)
        frame.loc[0, "EventId"] = 0.5
    else:
        frame[FEATURES[0]] = "bad"
    with pytest.raises(ValueError):
        validate_dataset(frame)


def test_labels():
    assert encode_labels(pd.Series(["s", "b"])).tolist() == [1, 0]
    with pytest.raises(ValueError):
        encode_labels(pd.Series(["unknown"]))


def test_disjoint_reproducible_split(synthetic_events):
    train, validation, test = split_data(synthetic_events)
    assert [len(train), len(validation), len(test)] == [168, 36, 36]
    groups = [set(x.EventId) for x in [train, validation, test]]
    assert not (groups[0] & groups[1] or groups[1] & groups[2] or groups[0] & groups[2])
    for partition in [train, validation, test]:
        assert abs((partition.Label == "s").mean() - (synthetic_events.Label == "s").mean()) < 0.04
    assert train.EventId.tolist() == split_data(synthetic_events)[0].EventId.tolist()


def test_training_only_imputation(synthetic_events):
    train, validation, _ = split_data(synthetic_events)
    train = validate_features(train)
    model = build_model("logistic")
    model.fit(train, encode_labels(synthetic_events.loc[train.index, "Label"]))
    expected = train.DER_mass_MMC.median()
    assert model.named_steps["imputer"].statistics_[0] == pytest.approx(expected)
    before = model.named_steps["imputer"].statistics_.copy()
    validation["DER_mass_MMC"] = 1000000
    model.predict_proba(validate_features(validation))
    np.testing.assert_array_equal(before, model.named_steps["imputer"].statistics_)


def test_official_ams_and_edge_cases():
    expected = math.sqrt(2 * ((20 + 30 + 10) * math.log(1 + 20 / 40) - 20))
    assert ams(20, 30) == pytest.approx(expected)
    assert ams(0, 0) == 0
    assert ams(10, 0) > 0
    assert weighted_ams([1, 0, 1], [True, True, False], [20, 30, 99]) == pytest.approx(expected)
    for args in [(-1, 1), (1, -1), (np.inf, 1)]:
        with pytest.raises(ValueError):
            ams(*args)


def test_normalisation_by_inclusion_probability(synthetic_events):
    _, validation, _ = split_data(synthetic_events)
    counts = synthetic_events.Label.value_counts().to_dict()
    weights = normalised_weights(validation, counts)
    for label in ["s", "b"]:
        mask = validation.Label.to_numpy() == label
        np.testing.assert_allclose(
            weights[mask], validation.Weight.to_numpy()[mask] * counts[label] / mask.sum()
        )


def test_evaluation_and_validation_threshold():
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    threshold, _ = optimise_threshold(y, scores, np.ones(4))
    assert 0.2 < threshold <= 0.8
    result = evaluate(y, scores, np.ones(4), threshold)
    assert result["accuracy"] == result["roc_auc"] == result["pr_auc"] == 1
    assert result["confusion_matrix"] == [[2, 0], [0, 2]]

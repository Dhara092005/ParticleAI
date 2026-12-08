"""Known synthetic distributions verify bootstrap semantics, not physics results."""

import copy
import json

import numpy as np
import pytest

from src.evaluate import ams
from src.uncertainty import bootstrap_validation


def test_perfect_classifier_with_constant_class_weights_has_known_degenerate_distribution():
    result = bootstrap_validation(
        [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], [7, 7, 3, 3], 0.5, n_resamples=200
    )
    expected = {
        "roc_auc": 1,
        "precision": 1,
        "recall": 1,
        "f1": 1,
        "signal_yield": 6,
        "background_yield": 0,
        "ams": ams(6, 0),
    }
    for row in result["intervals"]:
        assert row["estimate"] == pytest.approx(expected[row["metric"]])
        assert row["lower"] == pytest.approx(row["upper"])
        assert row["bootstrap_std"] == pytest.approx(0, abs=1e-12)
    assert result["zero_selected_background_fraction"] == 1
    assert any("zero width" in warning for warning in result["warnings"])
    json.dumps(result, allow_nan=False)


def test_weighted_yield_distribution_matches_analytic_two_event_bootstrap():
    # Signal draw sums are 2, 4, 6 with probabilities 1/4, 1/2, 1/4.
    # All signal rows pass and all background rows fail, so paired weight
    # resampling must produce exactly these AMS values and yield endpoints.
    result = bootstrap_validation(
        [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], [99, 99, 1, 3], 0.5, n_resamples=5000
    )
    rows = {row["metric"]: row for row in result["intervals"]}
    assert rows["signal_yield"]["estimate"] == 4
    assert rows["signal_yield"]["lower"] == 2
    assert rows["signal_yield"]["upper"] == 6
    assert rows["signal_yield"]["bootstrap_std"] == pytest.approx(np.sqrt(2), abs=0.05)
    values, counts = np.unique(result["ams_replicates"], return_counts=True)
    np.testing.assert_allclose(values, [ams(2, 0), ams(4, 0), ams(6, 0)])
    np.testing.assert_allclose(counts / 5000, [0.25, 0.5, 0.25], atol=0.025)


def test_reproducibility_bounds_and_input_immutability():
    inputs = [
        np.array([0, 0, 0, 1, 1]),
        np.array([0.2, 0.8, 0.5, 0.4, 0.9]),
        np.array([1.0, 20.0, 3.0, 4.0, 7.0]),
    ]
    original = copy.deepcopy(inputs)
    first = bootstrap_validation(*inputs, 0.5, n_resamples=200)
    assert first == bootstrap_validation(*inputs, 0.5, n_resamples=200)
    assert (
        first["ams_replicates"]
        != bootstrap_validation(*inputs, 0.5, n_resamples=200, seed=43)["ams_replicates"]
    )
    for before, after in zip(original, inputs):
        np.testing.assert_array_equal(before, after)
    for row in first["intervals"]:
        assert 0 <= row["lower"] <= row["upper"]
        if row["metric"] in ["roc_auc", "precision", "recall", "f1"]:
            assert row["upper"] <= 1
    assert first["class_counts"] == {"0": 3, "1": 2}


def test_all_rejected_is_finite_and_auc_remains_threshold_independent():
    result = bootstrap_validation(
        [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], [1, 1, 1, 1], 1, n_resamples=200
    )
    for row in result["intervals"]:
        assert row["estimate"] == (1 if row["metric"] == "roc_auc" else 0)
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "options",
    [
        {"n_resamples": 0},
        {"n_resamples": 5001},
        {"n_resamples": 200.5},
        {"n_resamples": True},
        {"seed": -1},
        {"seed": 2**32},
        {"seed": 0.5},
        {"seed": True},
        {"confidence": 0.5},
        {"confidence": float("nan")},
        {"confidence": 1},
    ],
)
def test_invalid_bootstrap_settings_fail(options):
    with pytest.raises(ValueError):
        bootstrap_validation([0, 1], [0.2, 0.8], [1, 1], 0.5, **options)


@pytest.mark.parametrize(
    "labels,scores,weights,threshold",
    [
        ([0, 0], [0.1, 0.2], [1, 1], 0.5),
        ([0, 1], [0.1, float("nan")], [1, 1], 0.5),
        ([0, 1], [0.1, 0.8], [1, -1], 0.5),
        ([0, 1], [0.1, 0.8], [1, 1], -1),
    ],
)
def test_invalid_inputs_fail(labels, scores, weights, threshold):
    with pytest.raises(ValueError):
        bootstrap_validation(labels, scores, weights, threshold, n_resamples=200)

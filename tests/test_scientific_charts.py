"""Scientific chart checks on explicitly synthetic, non-physics fixtures only."""

import numpy as np
import pandas as pd
import pytest

from src.scientific_charts import (
    correlation_map,
    cumulative,
    distribution,
    quartiles,
    relationship,
)


@pytest.fixture
def synthetic_chart_rows():
    """Tiny artificial values with analytically known histogram mass."""
    return pd.DataFrame(
        {
            "DER_mass_vis": [10.0, 20.0, -999.0, 10.0, 30.0, np.nan],
            "Label": ["b", "b", "b", "s", "s", "s"],
            "Weight": [2.0, 3.0, 100.0, 1.0, 4.0, 50.0],
        }
    )


def test_distribution_preserves_mass_and_excludes_missing(synthetic_chart_rows):
    original = synthetic_chart_rows.copy(deep=True)
    figure = distribution(synthetic_chart_rows, "DER_mass_vis", bins=2, weighted=True)
    assert len(figure.data) == 2
    by_name = {trace.name: trace for trace in figure.data}
    # Each step repeats its bin height twice; each class has 5 units of defined weight.
    for trace in figure.data:
        assert np.asarray(trace.y).sum() / 2 == pytest.approx(100)
        assert np.asarray(trace.customdata)[:, 2].sum() / 2 == pytest.approx(5)
        assert min(trace.x) == 10
        assert max(trace.x) == 30
    assert max(by_name["Background"].y) == pytest.approx(60)
    assert max(by_name["Higgs signal"].y) == pytest.approx(80)
    assert by_name["Background"].line.dash == "dash"
    pd.testing.assert_frame_equal(original, synthetic_chart_rows)


def test_raw_profiles_count_actual_defined_rows(synthetic_chart_rows):
    figure = distribution(synthetic_chart_rows, "DER_mass_vis", bins=2, normalise=False)
    assert sum(np.asarray(trace.y).sum() / 2 for trace in figure.data) == 4
    boxes = quartiles(synthetic_chart_rows, "DER_mass_vis")
    assert sum(len(trace.x) for trace in boxes.data) == 4
    cumulative_figure = cumulative(synthetic_chart_rows, "DER_mass_vis")
    for trace in cumulative_figure.data:
        assert list(trace.y) == [50, 100]


def test_scatter_sample_is_bounded_and_reproducible(synthetic_events):
    first = relationship(synthetic_events, "DER_mass_vis", "PRI_tau_pt", sample=17)
    second = relationship(synthetic_events, "DER_mass_vis", "PRI_tau_pt", sample=17)
    assert sum(len(trace.x) for trace in first.data) == 17
    for left, right in zip(first.data, second.data):
        np.testing.assert_array_equal(left.x, right.x)
        np.testing.assert_array_equal(left.y, right.y)


def test_correlation_fixed_scale_and_known_linear_relationship():
    artificial = pd.DataFrame(
        {
            "DER_mass_vis": [1.0, 2.0, 3.0, 4.0],
            "PRI_tau_pt": [2.0, 4.0, 6.0, 8.0],
            "Label": ["b", "s", "b", "s"],
            "Weight": 1.0,
        }
    )
    figure = correlation_map(artificial, ["DER_mass_vis", "PRI_tau_pt"])
    assert figure.data[0].z[0, 1] == pytest.approx(1)
    assert figure.data[0].zmin == -1
    assert figure.data[0].zmax == 1
    with pytest.raises(ValueError):
        correlation_map(artificial, ["DER_mass_vis"])


def test_log_weight_axis_and_missing_only_selection():
    artificial = pd.DataFrame(
        {
            "Weight": [0.0, 0.001, 0.001],
            "Label": ["b", "s", "s"],
            "DER_mass_vis": [-999.0, -999.0, np.nan],
        }
    )
    figure = distribution(artificial, "Weight", log_x=True)
    assert all(min(trace.x) > 0 for trace in figure.data)
    assert figure.layout.xaxis.type == "log"
    assert distribution(artificial, "DER_mass_vis").layout.annotations

"""On-demand validation uncertainty, tied to the exact snapshot and operating point."""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.scientific_charts import chart_layout
from src.uncertainty import LIMITATIONS, bootstrap_validation


def render_uncertainty(rows: pd.DataFrame, metadata: dict, threshold: float) -> None:
    st.markdown("#### How stable is this operating point?")
    st.caption(
        "Estimate validation sampling uncertainty at the current preview threshold. "
        "The fitted model and threshold are held fixed in every bootstrap replicate."
    )
    with st.expander("Uncertainty method & limitations"):
        st.write(
            "Sample events with replacement within each class, keeping labels, scores and "
            "physical evaluation weights together. Each replicate retains the original class "
            "counts and weight normalization. ROC-AUC, precision, recall and F1 are unweighted; "
            "AMS and yields use physical evaluation weights (b_r=10). "
            "Intervals are equal-tail percentiles of the replicate metrics."
        )
        st.write(LIMITATIONS)
        st.markdown(
            "[Percentile bootstrap method](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)"
        )
    first, second, third = st.columns(3)
    count = first.selectbox(
        "Bootstrap replicates", [1000, 2000, 5000, 200], key="uncertainty_count"
    )
    confidence = second.selectbox(
        "Confidence level",
        [0.95, 0.90, 0.99],
        format_func=lambda value: f"{value:.0%}",
        key="uncertainty_confidence",
    )
    seed = int(
        third.number_input("Bootstrap seed", min_value=0, max_value=2**32 - 1, value=42, step=1)
    )
    signature = (metadata["run_id"], metadata["csv_sha256"], threshold, count, confidence, seed)
    if st.button("Calculate validation uncertainty", type="primary"):
        with st.spinner("Resampling validation events…"):
            result = bootstrap_validation(
                rows.target,
                rows.signal_score,
                rows.evaluation_weight,
                threshold,
                n_resamples=count,
                confidence=confidence,
                seed=seed,
            )
            result.update(
                {
                    "run_id": metadata["run_id"],
                    "model_name": metadata["model_name"],
                    "snapshot_sha256": metadata["csv_sha256"],
                    "weight_convention": metadata["weight_convention"],
                }
            )
            st.session_state["validation_uncertainty"] = (signature, result)
    stored = st.session_state.get("validation_uncertainty")
    if stored is None:
        return
    if stored[0] != signature:
        st.info(
            "Settings or preview threshold changed. Recalculate to show matching uncertainty estimates."
        )
        return
    result = stored[1]
    st.caption(
        f"{confidence:.0%} exploratory percentile intervals · {count:,} replicates · seed {seed} · threshold {threshold:.6f}"
    )
    for warning in result["warnings"]:
        st.warning(warning)
    st.dataframe(
        pd.DataFrame(result["intervals"]),
        hide_index=True,
        use_container_width=True,
        column_config={
            name: st.column_config.NumberColumn(format="%.4f")
            for name in ["estimate", "lower", "upper", "bootstrap_std"]
        },
    )
    figure = go.Figure(
        go.Histogram(
            x=result["ams_replicates"],
            nbinsx=40,
            marker_color="#4277D4",
            name="Bootstrap replicates",
            hovertemplate="AMS %{x:.3f}<br>Replicates %{y}<extra></extra>",
        )
    )
    interval = next(item for item in result["intervals"] if item["metric"] == "ams")
    figure.add_vrect(
        x0=interval["lower"], x1=interval["upper"], fillcolor="#3B9C86", opacity=0.12, line_width=0
    )
    figure.add_vline(x=interval["estimate"], line_dash="dash", line_color="#243C60")
    figure.update_xaxes(title_text="Weighted validation AMS")
    figure.update_yaxes(title_text="Bootstrap replicate count")
    st.plotly_chart(
        chart_layout(figure, "AMS sampling distribution", 340),
        use_container_width=True,
        config={"displaylogo": False},
    )
    st.caption(
        f"Shading: percentile interval. Dashed line: observed AMS. "
        f"{result['zero_selected_background_fraction']:.1%} of replicates selected no background events. "
        "Event resampling cannot represent unseen tail events. Selection optimism and systematic "
        "uncertainties are excluded; these are exploratory validation results."
    )
    st.download_button(
        "Download validation uncertainty report",
        json.dumps(result, indent=2, allow_nan=False),
        f"{metadata['run_id']}_validation_uncertainty.json",
        "application/json",
    )

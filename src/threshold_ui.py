"""Interactive validation-only operating-point exploration; never deploys a new threshold."""

import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.scientific_charts import chart_layout
from src.threshold_analysis import (
    load_validation_snapshot,
    operating_points,
    prepare_validation_snapshot,
    recall_operating_points,
    threshold_curve,
    threshold_metrics,
)
from src.utils import ROOT
from src.uncertainty_ui import render_uncertainty


def threshold_figures(curve: pd.DataFrame, saved: float, preview: float) -> tuple:
    """Keep AMS and ordinary classification metrics on separate, labelled axes."""
    ams_figure = go.Figure(
        go.Scatter(
            x=curve.threshold,
            y=curve.ams,
            name="Validation AMS",
            mode="lines",
            line=dict(color="#4277D4", width=2.3),
            fill="tozeroy",
            fillcolor="rgba(66,119,212,.07)",
            hovertemplate="Threshold %{x:.4f}<br>Validation AMS %{y:.4f}<extra></extra>",
        )
    )
    quality = go.Figure()
    for name, color, dash in [
        ("precision", "#4277D4", "solid"),
        ("recall", "#3B9C86", "dash"),
        ("f1", "#9B79BC", "dot"),
        ("false_positive_rate", "#C57956", "dashdot"),
    ]:
        quality.add_scatter(
            x=curve.threshold,
            y=curve[name],
            name=name.replace("_", " ").capitalize(),
            mode="lines",
            line=dict(color=color, width=2, dash=dash),
            hovertemplate="Threshold %{x:.4f}<br>%{y:.4f}<extra>%{fullData.name}</extra>",
        )
    for figure in [ams_figure, quality]:
        figure.add_vline(x=saved, line_color="#91A1B8", line_dash="dash", line_width=1.5)
        if abs(preview - saved) > 1e-10:
            figure.add_vline(x=preview, line_color="#3B9C86", line_dash="dot", line_width=1.5)
        figure.update_xaxes(title_text="Validation decision threshold", range=[0, 1])
    ams_figure.update_yaxes(title_text="Weighted AMS", rangemode="tozero")
    quality.update_yaxes(title_text="Unweighted metric", range=[0, 1.02])
    return (
        chart_layout(ams_figure, "Validation AMS", 360),
        chart_layout(quality, "Recall, false positives & precision", 360),
    )


def _reset_threshold(key: str, value: float) -> None:
    st.session_state[key] = value


def render_threshold_analysis(report: dict) -> None:
    """Render diagnostics from a verified validation snapshot, with no model/report writes."""
    st.subheader("Threshold analysis · validation only")
    st.caption(
        "Explore the trade-off between signal sensitivity and classification errors. "
        "The saved model threshold and final test results stay fixed."
    )
    run_id = report["run_id"]
    marker = ROOT / f"reports/validation/{run_id}.json"
    if not marker.exists():
        st.info(
            "Prepare the selected model's exact validation scores to enable this panel. "
            "This reconstructs validation predictions without retraining or evaluating test events."
        )
        if st.button("Prepare validation diagnostics", type="primary"):
            with st.spinner("Reconstructing and checking the saved validation partition…"):
                prepare_validation_snapshot(run_id)
        else:
            return
    rows, metadata = load_validation_snapshot(report)
    y, scores, weights = (
        rows.target.to_numpy(),
        rows.signal_score.to_numpy(),
        rows.evaluation_weight.to_numpy(),
    )
    saved = float(metadata["saved_threshold"])
    st.markdown(
        f"**{metadata['model_name']}** · {len(rows):,} validation events · "
        f"Saved threshold **{saved:.6f}**"
    )
    key = f"validation_threshold_{run_id}"
    if key not in st.session_state:
        st.session_state[key] = min(saved, 1.0)
    st.markdown("#### Explore signal recall targets")
    targets = recall_operating_points(y, scores, weights)
    for column, target in zip(st.columns(len(targets)), targets.to_dict("records")):
        with column:
            st.button(
                f"Preview ≥{target['target_recall']:.0%} recall",
                key=f"{key}_recall_{target['target_recall']}",
                on_click=_reset_threshold,
                args=(key, target["threshold"]),
            )
    st.caption(
        "Each target uses the highest exact validation score cutoff reaching that recall, "
        "retaining whole score ties. It minimizes background acceptance among score cutoffs "
        "meeting the target on these validation rows. This does not guarantee recall on new "
        "data or maximize weighted AMS. Preview buttons do not deploy a threshold."
    )
    preview = st.slider("Validation threshold", 0.0, 1.0, step=0.001, format="%.4f", key=key)
    st.button("Reset to saved threshold", on_click=_reset_threshold, args=(key, min(saved, 1.0)))
    point = threshold_metrics(y, scores, weights, preview)
    curve = threshold_curve(y, scores, weights, saved)
    curve = (
        pd.concat([curve, pd.DataFrame([point])], ignore_index=True)
        .drop_duplicates("threshold")
        .sort_values("threshold")
    )
    comparison = operating_points(y, scores, weights, saved, preview)
    for column, metric, label in zip(
        st.columns(4),
        ["ams", "precision", "recall", "f1"],
        ["Validation AMS", "Precision", "Recall", "F1 score"],
    ):
        column.metric(label, f"{point[metric]:.4f}")
    first, second = st.columns(2, gap="medium")
    with first:
        st.metric("Selected signal yield · s", f"{point['signal_yield']:,.4f}")
        st.caption(f"{point['tp']:,} true signal events selected")
    with second:
        st.metric("Selected background yield · b", f"{point['background_yield']:,.4f}")
        st.caption(f"{point['fp']:,} background events selected")
    st.caption(
        f"Preview threshold {preview:.6f} accepts {point['selected_events']:,} / {len(rows):,} "
        f"validation events ({point['selected_fraction']:.1%}). Yield values are normalized "
        "physical weight sums, not the number of simulated rows."
    )
    figures = threshold_figures(curve, saved, preview)
    with st.container(key="threshold_curves"):
        for column, figure in zip(st.columns(2, gap="medium"), figures):
            with column:
                st.plotly_chart(figure, use_container_width=True, config={"displaylogo": False})
    st.caption(
        "Grey dashed line: frozen saved threshold. Green dotted line: interactive preview. "
        "Curves use 201 score quantiles plus reference and exact preview points; preview metrics are evaluated "
        "exactly at the selected threshold."
    )
    st.markdown("#### Compare validation operating points")
    fields = [
        "operating_point",
        "threshold",
        "ams",
        "precision",
        "recall",
        "f1",
        "false_positive_rate",
        "tp",
        "fp",
        "fn",
        "signal_yield",
        "background_yield",
        "selected_events",
    ]
    st.dataframe(
        comparison[fields],
        hide_index=True,
        use_container_width=True,
        column_config={
            name: st.column_config.NumberColumn(format="%.4f")
            for name in [
                "threshold",
                "ams",
                "precision",
                "recall",
                "f1",
                "false_positive_rate",
                "signal_yield",
                "background_yield",
            ]
        },
    )
    st.markdown("#### Preview confusion matrix · validation events")
    st.dataframe(
        pd.DataFrame(
            [[point["tn"], point["fp"]], [point["fn"], point["tp"]]],
            index=["True background", "True signal"],
            columns=["Predicted background", "Predicted signal"],
        ),
        use_container_width=True,
    )
    if point["recall"] < 0.15:
        st.info(
            "This preview accepts a small fraction of validation signal events. Compare its "
            "weighted sensitivity with its precision/recall trade-off before drawing conclusions."
        )
    st.caption(
        "AMS uses s and b above, natural logarithms and b_r=10. Evaluation weights are "
        "Weight × full-release class count / validation-class count. Precision, recall and F1 "
        "are unweighted. Small-sample AMS can be unstable; calculate exploratory uncertainty below."
    )
    export = {
        "scope": "validation_only",
        "run_id": run_id,
        "model_name": metadata["model_name"],
        "snapshot_sha256": metadata["csv_sha256"],
        "saved_threshold": saved,
        "preview": point,
        "operating_points": comparison.to_dict("records"),
        "recall_targets": targets.to_dict("records"),
        "curve": curve.to_dict("records"),
        "weight_convention": metadata["weight_convention"],
        "deployment_changed": False,
        "final_test_results_changed": False,
    }
    st.download_button(
        "Download validation threshold report",
        json.dumps(export, indent=2, allow_nan=False),
        f"{run_id}_validation_thresholds.json",
        "application/json",
    )
    render_uncertainty(rows, metadata, preview)

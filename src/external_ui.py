"""External-assessment protocol UI: freeze first, upload second, consume explicitly."""

import json
from html import escape

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src.data_loader import FEATURES
from src.external_evaluation import (
    candidate_threshold_plan,
    freeze_external,
    list_external,
    stage_external,
)
from src.jobs import submit
from src.registry import list_models, active_run
from src.security import require


def external_html(result):
    metadata = {
        key: value
        for key, value in result.items()
        if key not in ["metrics", "roc", "pr", "intervals"]
    }
    figure = go.Figure(
        go.Scatter(
            x=result["roc"]["fpr"], y=result["roc"]["tpr"], mode="lines", name="External ROC"
        )
    )
    figure.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Reference", line_dash="dash")
    figure.update_layout(
        title="Frozen external assessment · ROC",
        xaxis_title="False positive rate",
        yaxis_title="True positive rate",
    )
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        "<title>ParticleAI external assessment</title><style>body{font:15px/1.6 Arial;color:#24374f;max-width:1000px;margin:40px auto;padding:24px}"
        "table{border-collapse:collapse;display:block;overflow:auto}td,th{padding:10px;border-bottom:1px solid #dfe5ec}pre{white-space:pre-wrap;overflow-wrap:anywhere}</style>"
        "<h1>ParticleAI · frozen external classification assessment</h1><p>"
        + escape(result["limitations"])
        + "</p><h2>Measured metrics</h2>"
        + pd.DataFrame(
            [{key: value for key, value in result["metrics"].items() if key != "confusion_matrix"}]
        ).to_html(index=False, escape=True)
        + "<h2>Conditional bootstrap intervals</h2>"
        + pd.DataFrame(result["intervals"]).to_html(index=False, escape=True)
        + pio.to_html(figure, include_plotlyjs=True, full_html=False)
        + "<h2>Protocol and provenance</h2><pre>"
        + escape(json.dumps(metadata, indent=2, allow_nan=False))
        + "</pre><footer>Independent educational project. No discovery claim or automatic model activation.</footer></html>"
    )


def render_external(principal):
    manager = principal["role"] == "admin"
    scientist = principal["role"] in ["scientist", "admin"]
    st.markdown("#### Evaluate a separately supplied labeled dataset")
    st.write(
        "Freeze a candidate and objective before uploading. Screening rejects canonical event matches with the entire original release and other admitted external assessments; it cannot certify domain compatibility or independence."
    )
    records = list_models()
    if not records:
        st.info("Register a trusted model before freezing an external protocol.")
        return
    choices = [row["run_id"] for row in records]
    labels = {
        row["run_id"]: f"{row['card']['model']} · {row['run_id']} · {row['status']}"
        for row in records
    }
    current = active_run()
    candidate = st.selectbox(
        "External assessment candidate",
        choices,
        index=choices.index(current) if current in choices else 0,
        format_func=lambda value: labels[value],
    )
    options = {
        "Saved validation AMS threshold": ("saved_ams", None),
        "Validation recall ≥50%": ("validation_recall", 0.5),
        "Validation recall ≥80%": ("validation_recall", 0.8),
        "Validation recall ≥90%": ("validation_recall", 0.9),
    }
    plans = {
        label: candidate_threshold_plan(candidate, objective, target)
        for label, (objective, target) in options.items()
    }
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Threshold objective": label,
                    **{
                        name: plan["validation_metrics"][name]
                        for name in [
                            "threshold",
                            "recall",
                            "precision",
                            "false_positive_rate",
                            "fp",
                            "ams",
                        ]
                    },
                }
                for label, plan in plans.items()
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    selected_objective = st.selectbox("External threshold objective", list(options))
    selection = plans[selected_objective]
    st.caption(
        f"Selected cutoff {selection['threshold']:.6f}. This validation-derived preview "
        "does not guarantee external recall. Freezing binds this candidate, threshold and "
        "validation snapshot before any upload. Primary external acceptance remains ROC-AUC; "
        "recall is a threshold-selection objective, not an external acceptance guarantee."
    )
    st.download_button(
        "Download candidate threshold review",
        json.dumps({"status": "draft_not_frozen", **selection}, indent=2, allow_nan=False),
        f"{candidate}_threshold_review.json",
        "application/json",
        on_click="ignore",
    )
    with st.form("external_freeze"):
        reference = st.text_input("External dataset citation or source reference", max_chars=2000)
        version = st.text_input("External dataset version", max_chars=200)
        rationale = st.text_area("External scientific objective and rationale", max_chars=5000)
        criterion = st.number_input("External minimum ROC-AUC criterion", 0.5, 1.0, 0.80, 0.01)
        seed = int(st.number_input("External bootstrap seed", 0, 2**32 - 1, 2026))
        unused = st.checkbox(
            "I attest this dataset was not used for model development, threshold selection or calibration"
        )
        compatible = st.checkbox(
            "I attest feature units and s/b label definitions match this classifier"
        )
        if st.form_submit_button("Freeze external protocol", disabled=not scientist):
            require(principal, "protocol")
            identifier = freeze_external(
                candidate,
                reference,
                version,
                rationale,
                criterion,
                seed,
                {"unused_for_development": unused, "compatible_labels_and_units": compatible},
                principal["name"],
                objective=options[selected_objective][0],
                recall_target=options[selected_objective][1],
            )
            st.success(
                f"Frozen protocol {identifier}. The candidate and criterion cannot be changed by upload."
            )
    st.download_button(
        "Download external CSV headers",
        pd.DataFrame(columns=["EventId", "Label", *FEATURES]).to_csv(index=False),
        "particleai_external_headers.csv",
        "text/csv",
    )
    protocols = list_external()
    if not protocols:
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    key: row.get(key)
                    for key in [
                        "id",
                        "status",
                        "candidate_run_id",
                        "source_reference",
                        "dataset_version",
                        "rows",
                    ]
                }
                for row in protocols
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    selected = st.selectbox("External protocol details", [row["id"] for row in protocols])
    record = next(row for row in protocols if row["id"] == selected)
    st.json({key: value for key, value in record.items() if key != "result"}, expanded=False)
    if record["status"] in ["frozen", "staged", "admission_rejected"]:
        upload = st.file_uploader("Labeled external assessment CSV", type=["csv"])
        st.caption(
            "Exactly EventId, Label and the 30 canonical features. Use s/b labels; 20–100,000 rows, at least five per class, 25 MiB maximum. Weights/extra metadata are rejected. Local IDs are dataset-specific; screening uses features."
        )
        if st.button(
            "Stage dataset and queue overlap screening",
            disabled=not (scientist and upload is not None),
        ):
            require(principal, "protocol")
            stage_external(selected, upload.getvalue(), principal["name"])
            identifier = submit(
                "external_admission",
                {"anchor_run_id": record["candidate_run_id"], "external_id": selected},
                principal,
            )
            st.success(
                f"Queued screening job {identifier}. Follow progress in Training jobs, then refresh this page."
            )
    if record["status"] == "checking":
        if st.button("Retry interrupted screening only", disabled=not scientist):
            identifier = submit(
                "external_admission",
                {"anchor_run_id": record["candidate_run_id"], "external_id": selected},
                principal,
            )
            st.success(
                f"Queued screening retry {identifier}; no model scores are calculated during screening."
            )
    if record["status"] == "ready":
        confirm = st.checkbox(
            "I understand external scoring consumes this assessment once, including cancellation or failure"
        )
        if st.button("Queue frozen external assessment once", disabled=not (manager and confirm)):
            require(principal, "manage")
            identifier = submit(
                "external_evaluation",
                {"anchor_run_id": record["candidate_run_id"], "external_id": selected},
                principal,
            )
            st.success(
                f"Queued assessment {identifier}. No model/threshold retuning or automatic activation occurs."
            )
    if record.get("result"):
        result = record["result"]
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        key: value
                        for key, value in result["metrics"].items()
                        if key != "confusion_matrix"
                    }
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
        st.dataframe(pd.DataFrame(result["intervals"]), hide_index=True, use_container_width=True)
        st.caption(
            "95% class-stratified paired-event percentile intervals · 1,000 draws · fixed model and threshold. Sparse/boundary metrics can have unreliable coverage or zero-width intervals."
        )
        st.json(result["metrics"]["confusion_matrix"])
        figure = go.Figure(
            go.Scatter(x=result["roc"]["fpr"], y=result["roc"]["tpr"], name="External ROC")
        )
        figure.update_layout(
            title="Frozen external ROC",
            xaxis_title="False positive rate",
            yaxis_title="True positive rate",
        )
        st.plotly_chart(figure, use_container_width=True)
        st.info(result["limitations"])
        st.download_button(
            "Download external assessment JSON",
            json.dumps(result, indent=2, allow_nan=False),
            f"{selected}_external.json",
            "application/json",
        )
        st.download_button(
            "Download standalone external assessment",
            external_html(result),
            f"{selected}_external.html",
            "text/html",
        )
    if st.button("Refresh external protocol status"):
        st.rerun()

"""Focused research tools: calibration, experiments, monitoring, robustness and reports."""

import json
import hashlib

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.calibration import calibrate_candidate, calibration_table
from src.data_loader import DATA_PATH, FEATURES
from src.experiments import compare_runs, stability_summary
from src.predict import read_uploaded_csv
from src.quality import drift_report
from src.research_context import research_context
from src.research_report import research_html
from src.robustness import robustness_report
from src.scientific_charts import chart_layout
from src.threshold_analysis import load_validation_snapshot
from src.train import MODEL_NAMES
from src.utils import ROOT
from src.hosting import public_readonly


@st.cache_data(show_spinner=False, max_entries=2)
def _context(report, data_stamp, model_stamp, snapshot_digest):
    return research_context(report)


def render_research(report):
    rows, metadata = load_validation_snapshot(report)
    model_path = ROOT / f"models/{report['run_id']}.joblib"
    signature = (
        report["run_id"],
        metadata["csv_sha256"],
        model_path.stat().st_mtime_ns,
        DATA_PATH.stat().st_mtime_ns if DATA_PATH.exists() else None,
    )
    store = st.session_state.setdefault("research_diagnostics", {})
    if store.get("signature") != signature:
        store = {"signature": signature, "results": {}}
        st.session_state["research_diagnostics"] = store

    def context():
        if not DATA_PATH.exists():
            raise FileNotFoundError(
                "Official source CSV is required to reconstruct exact development inputs."
            )
        return _context(report, signature[3], signature[2], signature[1])

    def save(name, result, provenance):
        st.session_state.pop("research_html", None)
        result.update(
            run_id=report["run_id"],
            snapshot_sha256=metadata["csv_sha256"],
            model_sha256=provenance["model_sha256"],
        )
        store["results"][name] = result

    st.caption(
        "Development diagnostics use saved training/validation partitions. The current model and final test report remain fixed."
    )
    calibration, experiments, quality, robustness, reports, serving = st.tabs(
        [
            "Calibration",
            "Experiments",
            "Data quality & drift",
            "Robustness",
            "Research report",
            "Prediction API",
        ]
    )
    with calibration:
        st.subheader("Are model scores reliable?")
        st.write(
            "Compare raw validation scores with a sigmoid candidate fitted from three-fold out-of-fold training predictions."
        )
        st.caption(
            "The candidate is diagnostic and is not deployed. The frozen raw-score threshold is not reused on calibrated scores."
        )
        if st.button("Calculate calibration diagnostics", type="primary"):
            with st.spinner(
                "Cross-fitting on training events and checking validation reliability…"
            ):
                train, _, verified, provenance, bundle = context()
                save(
                    "calibration",
                    calibrate_candidate(train, verified, bundle, report["seed"]),
                    provenance,
                )
        if "calibration" in store["results"]:
            result = store["results"]["calibration"]
            st.dataframe(
                calibration_table(result),
                hide_index=True,
                use_container_width=True,
                column_config={
                    "scores": st.column_config.TextColumn("Score source"),
                    "brier_score": st.column_config.NumberColumn("Brier score", format="%.6f"),
                    "log_loss": st.column_config.NumberColumn("Log loss", format="%.6f"),
                    "ece_10_bins": st.column_config.NumberColumn("ECE · 10 bins", format="%.6f"),
                },
            )
            figure = go.Figure()
            figure.add_scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Ideal reference",
                line_dash="dash",
                line_color="#9BAABD",
            )
            for name, label, color in [
                ("raw", "Raw score", "#4277D4"),
                ("candidate", "Calibration candidate", "#3B9C86"),
            ]:
                bins = result[name]["bins"]
                figure.add_scatter(
                    x=[r["mean_score"] for r in bins],
                    y=[r["signal_fraction"] for r in bins],
                    customdata=[r["count"] for r in bins],
                    mode="lines+markers",
                    name=label,
                    line_color=color,
                    hovertemplate="Mean score %{x:.3f}<br>Signal fraction %{y:.3f}<br>Events %{customdata}<extra>%{fullData.name}</extra>",
                )
            figure.update_xaxes(title_text="Mean validation score", range=[0, 1])
            figure.update_yaxes(title_text="Observed signal fraction", range=[0, 1])
            st.plotly_chart(
                chart_layout(figure, "Validation reliability · ten equal-width bins", 410),
                use_container_width=True,
            )
            st.caption(
                "Empty bins are omitted. Brier score and log loss are proper scoring rules; ECE depends on binning. Lower is better, but no improvement is assumed."
            )
            st.info(result["limitations"])
            st.download_button(
                "Download calibration diagnostics",
                json.dumps(result, indent=2, allow_nan=False),
                "particleai_calibration.json",
                "application/json",
            )
    with experiments:
        st.subheader("Compare reproducible experiments")
        table, errors = compare_runs()
        for error in errors:
            st.warning(f"Skipped invalid report: {error}")
        if not table.empty:
            groups = sorted(table.comparison_group.unique())
            if len(groups) > 1 or not table.comparison_basis_recorded.all():
                st.warning(
                    "These runs have different or unverified validation rows/normalization. Metrics across comparison groups are descriptive and must not be presented as a head-to-head ranking."
                )
            group = st.selectbox(
                "Validation comparison group",
                groups + ["Show all groups (descriptive only)"],
                format_func=lambda value: value
                if value.startswith(("unverified:", "Show all"))
                else "Recorded split " + value[:12],
            )
            st.caption(
                "Groups use saved validation event IDs, population counts and weight convention. Matching groups do not prove source compatibility, independence or identical selection history."
            )
            models = st.multiselect(
                "Compare model families",
                sorted(table.model.unique()),
                default=sorted(table.model.unique()),
            )
            view = table[table.model.isin(models)]
            if group != "Show all groups (descriptive only)":
                view = view[view.comparison_group == group]
            st.dataframe(view, hide_index=True, use_container_width=True)
            st.dataframe(
                stability_summary(table[table.model.isin(models)]),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "Validation metrics only. The variation summary describes all selected model runs, including different splits; it is not a matched comparison or confidence interval. Runs may share events; sample sizes and weight normalization matter."
            )
            st.download_button(
                "Download experiment comparison",
                view.to_csv(index=False),
                "particleai_experiments.csv",
                "text/csv",
            )
        with st.expander("Run a development experiment batch"):
            st.write(
                "These runs exclude the original validation and test event IDs, retain unscored development holdouts, and save separate run artifacts. They never promote a model or evaluate a final test set."
            )
            sizes = st.multiselect(
                "Development sample sizes", [12000, 24000, 48000, 96000], default=[12000, 24000]
            )
            seeds = st.multiselect(
                "Development random seeds", [42, 43, 44, 45, 46], default=[42, 43]
            )
            names = st.multiselect("Development model families", MODEL_NAMES, default=["logistic"])
            st.caption(
                "Larger runs and tree ensembles can take substantial time and memory. Calibration is assessed separately."
            )
            if st.button(
                "Run development batch",
                disabled=public_readonly() or not (sizes and seeds and names),
            ):
                from src.jobs import submit
                from src.security import current_principal

                identifier = submit(
                    "development",
                    {
                        "anchor_run_id": report["run_id"],
                        "sizes": sizes,
                        "seeds": seeds,
                        "models": names,
                    },
                    current_principal(st.session_state.get("account_name")),
                )
                st.success(
                    f"Queued development job {identifier}. Follow progress in Project control → Training jobs."
                )
    with quality:
        st.subheader("Inspect incoming feature quality")
        st.write(
            "Compare an incoming sample with the exact training reference. Missing values (-999 or empty) are tracked separately from observed distributions."
        )
        upload = st.file_uploader("Incoming data for drift screening", type=["csv"])
        incoming_digest = (
            hashlib.sha256(upload.getvalue()).hexdigest()
            if upload is not None
            else metadata["csv_sha256"]
        )
        if (
            "drift" in store["results"]
            and store["results"]["drift"]["incoming_sha256"] != incoming_digest
        ):
            store["results"].pop("drift")
            st.session_state.pop("research_html", None)
            st.info("Incoming sample changed. Run the quality check for this sample.")
        st.caption(
            "Without an upload, the comparison uses the saved validation inputs. CSV limits: 25 MB / 100,000 rows. Uploaded data stays in memory."
        )
        if st.button("Check quality and distribution shift", type="primary"):
            with st.spinner("Reconstructing the training reference…"):
                train, validation, _, provenance, _ = context()
                incoming = (
                    read_uploaded_csv(upload.getvalue()) if upload is not None else validation
                )
                result = drift_report(train, incoming)
                result["incoming_source"] = (
                    "uploaded_csv" if upload is not None else "saved_validation"
                )
                result["incoming_sha256"] = incoming_digest
                save("drift", result, provenance)
        if "drift" in store["results"]:
            result = store["results"]["drift"]
            st.caption(
                f"Reference: {result['reference_rows']:,} training events · incoming: {result['incoming_rows']:,} · source: {result['incoming_source']}"
            )
            st.dataframe(
                pd.DataFrame(result["features"]), hide_index=True, use_container_width=True
            )
            st.json(result["incoming_quality"], expanded=False)
            st.info(result["limitations"])
            st.download_button(
                "Download quality and drift report",
                json.dumps(result, indent=2, allow_nan=False),
                "particleai_drift.json",
                "application/json",
            )
    with robustness:
        st.subheader("Check scientific robustness")
        st.write(
            "Inspect fixed-threshold results by jet category, tau transverse momentum and visible mass. Examine weight concentration and hypothetical input/weight shifts."
        )
        if st.button("Calculate validation robustness", type="primary"):
            with st.spinner("Checking saved validation slices and hypothetical shifts…"):
                train, validation, verified, provenance, bundle = context()
                save(
                    "robustness", robustness_report(train, validation, verified, bundle), provenance
                )
        if "robustness" in store["results"]:
            result = store["results"]["robustness"]
            st.dataframe(pd.DataFrame(result["slices"]), hide_index=True, use_container_width=True)
            st.markdown("#### Weight concentration")
            st.dataframe(
                pd.DataFrame([result["effective_sample_sizes"]]),
                hide_index=True,
                use_container_width=True,
            )
            st.caption(
                "Effective sample size = (sum weights)² / sum squared weights. Very small values indicate concentrated weights; this is not a confidence interval."
            )
            st.markdown("#### Hypothetical sensitivity scenarios")
            st.dataframe(
                pd.DataFrame(result["sensitivity"]), hide_index=True, use_container_width=True
            )
            st.warning(result["limitations"])
            st.download_button(
                "Download robustness diagnostics",
                json.dumps(result, indent=2, allow_nan=False),
                "particleai_robustness.json",
                "application/json",
            )
    with reports:
        st.subheader("Create a research report")
        st.write(
            "Export the saved experiment configuration, validation comparison, original final assessment and diagnostics calculated in this session. The standalone HTML includes offline charts and print styling."
        )
        names = list(store["results"])
        st.caption(
            "Available session diagnostics: "
            + (", ".join(names) if names else "none yet; calculate them in the other tabs")
        )
        if st.button("Prepare research report", type="primary"):
            diagnostics = dict(store["results"])
            uncertainty = st.session_state.get("validation_uncertainty")
            if uncertainty and uncertainty[0][:2] == signature[:2]:
                diagnostics["uncertainty"] = uncertainty[1]
            st.session_state["research_html"] = (signature, research_html(report, diagnostics))
        artifact = st.session_state.get("research_html")
        if artifact and artifact[0] == signature:
            st.download_button(
                "Download standalone research report",
                artifact[1],
                f"{report['run_id']}_research.html",
                "text/html",
            )
            st.caption(
                "The report is a snapshot of diagnostics available when prepared. Prepare again after calculating additional results."
            )
    with serving:
        st.subheader("Local prediction API")
        st.write(
            "A bounded local API serves the current trusted model with the same feature validation and prediction pipeline as the dashboard."
        )
        st.code("python -m src.api --port 8000", language="bash")
        st.markdown("**Routes:** GET /health, /ready, /schema, /model · POST /predict")
        st.download_button(
            "Download API request template",
            json.dumps({"events": [{feature: None for feature in FEATURES}]}, indent=2),
            "particleai_request.json",
            "application/json",
        )
        st.code(
            '{"events": [{"DER_mass_MMC": null, "…": "all 30 feature names from /schema"}]}',
            language="json",
        )
        st.caption(
            "Requests require exactly 30 numeric/null features per event; 1,000 events / 1 MiB maximum. Responses include scores, labels, threshold and run identity. No model uploads, training endpoints or input-event logging."
        )
        st.info(
            "Loopback-only local service. Optional bearer token via PARTICLEAI_API_TOKEN. This is not a production internet server; public deployment requires authentication, TLS, isolation and owner approval. Calibration candidates are not served."
        )

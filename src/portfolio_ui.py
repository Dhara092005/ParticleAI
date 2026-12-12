"""Public portfolio surface: bounded inference and analysis with no mutable research controls."""

import pandas as pd
import streamlit as st

from src.data_loader import FEATURES
from src.portfolio_runtime import fetch_runtime
from src.predict import export_predictions, predict_batch, predict_event, read_uploaded_csv
from src.scientific_charts import correlation_map, distribution, feature_title
from src.ui import apply_theme


@st.cache_resource(show_spinner="Loading the verified published research model…")
def runtime():
    return fetch_runtime()


def render():
    st.set_page_config(
        page_title="ParticleAI | Public research portfolio", page_icon="⚛", layout="wide"
    )
    apply_theme()
    st.sidebar.title("ParticleAI")
    page = st.sidebar.radio(
        "Workspace",
        [
            "Overview",
            "Scientific analysis",
            "Model results",
            "Single event",
            "Batch prediction",
            "About",
        ],
    )
    st.sidebar.caption("Public portfolio · Prediction & analysis only")
    st.sidebar.caption("No training, accounts, API tokens or model activation are exposed.")
    st.title("ParticleAI" if page == "Overview" else page)
    st.caption(
        "Simulated ATLAS Higgs signal/background classification · Independent educational project"
    )
    try:
        bundle, frame, report = runtime()
    except Exception:
        st.error(
            "The verified model package could not be loaded. Please retry shortly or report the issue on GitHub."
        )
        st.markdown("[Source and setup instructions](https://github.com/Dhara092005/ParticleAI)")
        return
    st.caption(
        f"Model run {report['run_id']} · Analysis uses {len(frame):,} original training events; no held-out event is included in this sample."
    )
    if page == "Overview":
        st.subheader("Small particles. Clearer insights.")
        st.write(
            "Explore official simulated collision measurements, inspect frozen model results and classify compatible event inputs using the saved pipeline."
        )
        a, b, c = st.columns(3)
        a.metric("Physics features", len(FEATURES))
        b.metric("Analysis sample", f"{len(frame):,}")
        c.metric("Original training run", f"{report['sample']:,} events")
        st.info(
            "Use the sidebar to explore analysis or predictions. The model was trained previously; visiting this app does not train or reevaluate it."
        )
        st.warning(
            "Simulation only. Scores are uncalibrated. No independent dataset has been evaluated and no Higgs discovery is claimed."
        )
    elif page == "Scientific analysis":
        feature = st.selectbox("Scientific feature", FEATURES, format_func=feature_title)
        tabs = st.tabs(["Distributions", "Correlations", "Training sample"])
        with tabs[0]:
            st.plotly_chart(distribution(frame, feature), use_container_width=True)
            st.caption(
                "Class shapes from original training events only. Undefined −999 measurements are excluded; physical weights are not extrapolated to full-release yields."
            )
        with tabs[1]:
            selected = st.multiselect(
                "Correlation features", FEATURES, default=FEATURES[:8], max_selections=12
            )
            if len(selected) >= 2:
                st.plotly_chart(correlation_map(frame, selected), use_container_width=True)
        with tabs[2]:
            st.dataframe(frame.head(100), hide_index=True, use_container_width=True)
    elif page == "Model results":
        test = report.get("test")
        st.subheader("Original frozen held-out assessment")
        if test:
            columns = st.columns(4)
            for col, metric in zip(columns, ["roc_auc", "precision", "recall", "f1"]):
                col.metric(metric.replace("_", " ").upper(), f"{test[metric]:.4f}")
            st.caption(
                f"Saved threshold {bundle['threshold']:.6f} · Weighted AMS {test['ams']:.6f}. Small-sample AMS is unstable and is not discovery significance."
            )
            st.warning(
                "The original operating point misses most signal events. High precision or ROC-AUC does not remove this low-recall limitation."
            )
        else:
            st.info("This selected candidate has no final test assessment.")
        st.subheader("Separate validation comparison")
        st.dataframe(
            pd.DataFrame(report["validation"]).T[
                ["roc_auc", "precision", "recall", "f1", "threshold"]
            ],
            use_container_width=True,
        )
        st.caption(
            "These saved measurements are displayed without scoring test events. Internal held-out assessment is not independent external validation."
        )
    elif page == "Single event":
        index = st.number_input("Official training example", 0, len(frame) - 1, 0)
        edited = st.data_editor(
            frame.iloc[[index]][FEATURES].reset_index(drop=True),
            hide_index=True,
            use_container_width=True,
            num_rows="fixed",
            key=f"public_event_{index}",
        )
        if st.button("Classify event", type="primary"):
            try:
                result = predict_event(edited.iloc[0].to_dict(), bundle)
                st.metric(
                    "Classification", "Signal" if result["prediction"] == "s" else "Background"
                )
                st.metric("Raw signal score", f"{result['signal_score']:.4f}")
                st.caption(f"Fixed validation-selected threshold: {bundle['threshold']:.6f}")
            except ValueError as error:
                st.error(str(error))
        st.caption(
            "Edit only simulated scientific measurements. Use −999 or empty cells for missing values; jet count must be 0–3. Scores are not calibrated detector probabilities."
        )
    elif page == "Batch prediction":
        st.write(
            "Upload a scientific CSV with all 30 physics features. Public hosting limit: 5 MiB and 5,000 rows. Uploaded content is processed in memory and is not intentionally saved by the app; do not upload private or sensitive data."
        )
        st.download_button(
            "Download empty input template",
            pd.DataFrame(columns=FEATURES).to_csv(index=False),
            "particleai_template.csv",
            "text/csv",
        )
        upload = st.file_uploader("Event CSV", type=["csv"])
        if upload is not None:
            try:
                content = upload.getvalue()
                if len(content) > 5 * 1024 * 1024:
                    raise ValueError("Upload exceeds the public 5 MiB limit.")
                values = read_uploaded_csv(content)
                if len(values) > 5000:
                    raise ValueError("Upload exceeds the public 5,000-row limit.")
                st.dataframe(values.head(20), hide_index=True, use_container_width=True)
                if st.button("Classify uploaded events", type="primary"):
                    result = predict_batch(values, bundle)
                    st.dataframe(result.head(100), hide_index=True, use_container_width=True)
                    st.download_button(
                        "Download prediction CSV",
                        export_predictions(result),
                        "particleai_predictions.csv",
                        "text/csv",
                        on_click="ignore",
                    )
            except (ValueError, UnicodeError) as error:
                st.error(str(error))
    else:
        st.write(
            "ParticleAI is an independent student portfolio project, not affiliated with or endorsed by CERN or ATLAS."
        )
        st.markdown(
            "ATLAS collaboration (2014), Dataset from the ATLAS Higgs Boson Machine Learning Challenge 2014. [CERN record 328](https://opendata.cern.ch/record/328), DOI [10.7483/OPENDATA.ATLAS.ZBP2.M5T8](https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8). Data: CC0 1.0; software: MIT."
        )
        st.write(
            "Analysis uses only a genuine subset of the original training partition. The original held-out result is frozen. No independent evaluation, real-detector calibration or complete systematic uncertainty model is claimed."
        )
        st.markdown(
            "[Source, methodology and contribution guide](https://github.com/Dhara092005/ParticleAI)"
        )

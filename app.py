"""ParticleAI: a scientific ML dashboard backed only by measured data."""

import json

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

from src.data_loader import DATA_PATH, FEATURES, download_data, load_data, validate_dataset
from src.explainability import explain, permutation_ranking, shap_ranking
from src.exploration import missing_summary, statistical_summary
from src.predict import (
    export_predictions,
    load_model,
    predict_batch,
    predict_event,
)
from src.scientific_charts import (
    CLASS_NAMES,
    clean_rows,
    correlation_map,
    cumulative,
    distribution,
    feature_title,
    quartiles,
    relationship,
)
from src.train import MODEL_NAMES
from src.threshold_ui import render_threshold_analysis
from src.ui import apply_theme, render_header, render_sidebar
from src.utils import ROOT, settings
from src.security import login_gate, require
from src.registry import report_path
from src.control_ui import render_control
from src.research_ui import render_research
from src.setup_checks import model_check
from src.setup_ui import render_setup
from src.hosting import public_readonly
from src.telemetry import observe, snapshot, record, build_revision
from src.upload_validation import inspect_csv
from src.upload_ui import render_upload_check
from src.visualization import COLORS, curve_figure

st.set_page_config(
    page_title="ParticleAI | ATLAS event intelligence",
    page_icon="⚛",
    layout="wide",
    initial_sidebar_state="expanded",
)

if public_readonly():

    @st.cache_resource(show_spinner="Preparing the verified dashboard data and saved model…")
    def prepare_hosted_dashboard():
        from src.hosted_runtime import ensure_hosted_runtime

        with observe("runtime_startup"):
            ensure_hosted_runtime()

    try:
        prepare_hosted_dashboard()
    except Exception:
        st.error("The verified dashboard runtime is not ready. Please retry shortly.")
        st.stop()

apply_theme()
principal = login_gate()
PAGES = [
    "Home",
    "Dataset Explorer",
    "Scientific Data Analysis",
    "Model Training",
    "Model Performance",
    "Explainable AI",
    "Single Event Prediction",
    "Batch Prediction",
    "Research Tools",
    "Project Control",
    "About",
]
page = render_sidebar(PAGES)
revision = build_revision(ROOT)
st.sidebar.caption(f"Build {revision[:7]}")
st.sidebar.markdown(f'<span data-particleai-build="{revision}"></span>', unsafe_allow_html=True)
render_header(page)


@st.cache_data(show_spinner="Reading and validating official ATLAS data…")
def dataset(sample=20000, modified=0):
    """Cache real data, invalidated when its file changes."""
    return load_data(sample)


def get_data(sample=20000):
    """Show an actionable empty state without substituting artificial events."""
    if not DATA_PATH.exists():
        st.info("Download the official CERN dataset from Dataset Explorer to begin.")
        st.button("Open setup guidance", on_click=navigate, args=("Home",))
        st.stop()
    return dataset(sample, DATA_PATH.stat().st_mtime_ns)


def get_bundle():
    """Use a trusted local model or guide users to training."""
    check, bundle = model_check()
    if not check.ready:
        st.info(
            "Predictions are unavailable until the local model and report pass readiness checks."
        )
        st.text(check.detail)
        st.button("Open setup guidance", on_click=navigate, args=("Home",))
        st.stop()
    return bundle


def get_report():
    """Return actual persisted metrics only."""
    path = report_path()
    if not path.exists():
        st.info(
            "No measured results yet. Follow initial training instructions in Overview → Get started."
        )
        st.button("Open setup guidance", on_click=navigate, args=("Home",))
        st.stop()
    return json.loads(path.read_text())


def explanation_context(bundle):
    """Recreate training/background and held-out rows from the exact selected run."""
    report_path = ROOT / f"reports/metrics/{bundle['run_id']}.json"
    report = json.loads(report_path.read_text())
    from src.research_context import research_context

    train, validation, _, _, _ = research_context(report)
    return train, validation


def home():
    """A compact scientific overview with an illustrative detector and real entry points."""
    with st.container(key="overview_hero"):
        diagram = (ROOT / "assets/detector.svg").read_text(encoding="utf-8")
        st.markdown(
            '<div class="hero-layout"><div class="hero-content">'
            '<div class="hero-eyebrow"><span></span> PARTICLE PHYSICS, MADE EXPLORABLE</div>'
            '<h2 class="hero-heading">Small particles.<br><span>Clearer insights.</span></h2>'
            '<p class="hero-description">Turn open collision data into clear insights with '
            "reproducible machine learning and explainable predictions.</p>"
            '</div><div class="detector-illustration">'
            + diagram
            + "<span>COLLISION SCHEMATIC · ILLUSTRATION ONLY</span></div></div>",
            unsafe_allow_html=True,
        )
        actions = st.columns([1, 1, 2.8])
        actions[0].button(
            "Explore data",
            type="primary",
            use_container_width=True,
            on_click=navigate,
            args=("Dataset Explorer",),
        )
        actions[1].button(
            "View results", use_container_width=True, on_click=navigate, args=("Model Performance",)
        )
    st.markdown(
        '<div class="overview-stats">'
        '<div><span class="stat-icon">↗</span><section><strong>818,238</strong>'
        "<span>Simulated collision events</span></section></div>"
        '<div><span class="stat-icon">⌗</span><section><strong>30</strong>'
        "<span>Scientific input features</span></section></div>"
        '<div><span class="stat-icon">◇</span><section><strong>5</strong>'
        "<span>Model families to compare</span></section></div>"
        '<div><span class="source-mark">A</span><section><strong>ATLAS</strong>'
        "<span>CERN Open Data · CC0</span></section></div></div>",
        unsafe_allow_html=True,
    )
    render_setup(navigate)
    heading, hint = st.columns([1.3, 1])
    with heading:
        st.subheader("Where would you like to start?")
    with hint:
        st.markdown(
            '<p class="section-hint">One workspace. A complete research workflow.</p>',
            unsafe_allow_html=True,
        )
    icons = {
        "data": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v7c0 4 16 4 16 0V5M4 12v7c0 4 16 4 16 0v-7"/>',
        "model": '<path d="M4 18V8m8 10V4m8 14v-7M2 21h20"/><circle cx="4" cy="8" r="2"/><circle cx="12" cy="4" r="2"/><circle cx="20" cy="11" r="2"/>',
        "explain": '<path d="M9 18h6m-5 3h4M8 14a7 7 0 1 1 8 0c-1 1-1 2-1 3H9c0-1 0-2-1-3Z"/>',
    }
    cards = [
        (
            "data",
            "01",
            "Explore the data",
            "Discover the features, distributions and patterns in simulated collisions.",
            "Scientific Data Analysis",
            "Open data analysis",
        ),
        (
            "model",
            "02",
            "Build your experiment",
            "Compare classifiers with reproducible splits and scientific evaluation.",
            "Model Training",
            "Configure an experiment",
        ),
        (
            "explain",
            "03",
            "Understand predictions",
            "See which features shape the model’s decisions, event by event.",
            "Explainable AI",
            "Explore model insights",
        ),
    ]
    for column, (icon, number, title, copy, target, action) in zip(
        st.columns(3, gap="medium"), cards
    ):
        with column, st.container(key=f"start_card_{number}"):
            svg = (
                '<svg width="23" height="23" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">'
                + icons[icon]
                + "</svg>"
            )
            st.markdown(
                f'<div class="start-card-top"><span class="start-icon {icon}">{svg}</span>'
                f'<span class="card-number">{number}</span></div>'
                f'<h3 class="start-card-title">{title}</h3>'
                f'<p class="start-card-copy">{copy}</p>',
                unsafe_allow_html=True,
            )
            st.button(
                action + "  →",
                key=f"start_action_{number}",
                on_click=navigate,
                args=(target,),
                use_container_width=True,
            )
    with st.container(key="method_strip"):
        st.markdown(
            '<div class="method-strip"><span class="method-icon">✓</span><div>'
            "<strong>Built for reproducible research</strong>"
            "<p>Verified source data. Training-only preprocessing. Held-out evaluation.</p>"
            '</div><span class="method-tag">70 / 15 / 15 SPLIT</span></div>',
            unsafe_allow_html=True,
        )
    with st.expander("Scientific context & methodology"):
        st.write(
            "The Higgs boson is associated with the field that gives elementary particles mass. "
            "This independent project distinguishes simulated Higgs signal from background "
            "using reconstructed collision features."
        )
        st.write(
            "Data → stratified split → training-only preprocessing → validation selection → "
            "held-out evaluation → explainability. Event weights are kept out of model inputs "
            "and retained separately for AMS evaluation."
        )
    st.markdown(
        '<p class="overview-disclaimer">Independent educational project · '
        "Not affiliated with CERN or ATLAS · Simulation scores are not discovery evidence.</p>",
        unsafe_allow_html=True,
    )


def navigate(target: str) -> None:
    """Change the sidebar selection using Streamlit's supported callback mechanism."""
    st.session_state["workspace_page"] = target


def explorer():
    st.caption("Official ATLAS release · DOI 10.7483/OPENDATA.ATLAS.ZBP2.M5T8 · CC0")
    st.write("Dataset status: " + ("available locally" if DATA_PATH.exists() else "not downloaded"))
    if st.button("Download / verify official dataset", type="primary", disabled=public_readonly()):
        bar = st.progress(0.0, text="Downloading 65.6 MB official archive…")
        try:
            with st.spinner("Checking checksum, extracting and validating…"):
                download_data(lambda fraction: bar.progress(fraction))
            bar.progress(1.0, text="Download and verification complete")
            st.cache_data.clear()
            st.success(
                "Official archive verified, extracted and validated. Return to Overview for the next step."
            )
        except Exception as error:
            bar.empty()
            st.error(f"Download could not complete: {error}")
            st.info(
                "Check CERN connectivity and available disk space, then retry. Existing valid data is preserved."
            )
    count = st.select_slider("Explorer sample size", [1000, 5000, 20000, 100000], value=20000)
    frame, population = get_data(count)
    labels = st.multiselect("Classes", ["s", "b"], default=["s", "b"])
    filtered = frame[frame.Label.isin(labels)]
    a, b, c = st.columns(3)
    a.metric("Release events", f"{population:,}")
    b.metric("Displayed sample", f"{len(filtered):,}")
    c.metric("Duplicate event IDs", int(frame.EventId.duplicated().sum()))
    st.dataframe(filtered, height=320, use_container_width=True)
    st.download_button(
        "Download filtered sample", filtered.to_csv(index=False), "atlas_sample.csv", "text/csv"
    )
    st.plotly_chart(
        px.bar(
            frame.Label.value_counts().rename_axis("Class").reset_index(name="Events"),
            x="Class",
            y="Events",
            color="Class",
            color_discrete_map=COLORS,
        ),
        use_container_width=True,
    )
    tabs = st.tabs(["Missing measurements", "Statistics", "Feature dictionary", "Validation"])
    with tabs[0]:
        missing = missing_summary(frame)
        st.plotly_chart(
            px.bar(
                missing.reset_index(),
                x="index",
                y="percent",
                labels={"index": "Feature", "percent": "Missing (%)"},
            ),
            use_container_width=True,
        )
        st.caption("-999 means undefined or unavailable; missing jets are often structural.")
    with tabs[1]:
        st.dataframe(statistical_summary(frame), use_container_width=True)
    with tabs[2]:
        st.dataframe(
            pd.read_csv(ROOT / "assets/feature_descriptions.csv"),
            hide_index=True,
            use_container_width=True,
        )
    with tabs[3]:
        st.json(validate_dataset(frame))


def analysis():
    """Explore genuine scientific measurements through focused, readable chart views."""
    frame, _ = get_data()
    filters = st.columns([2.5, 1.3], gap="medium")
    with filters[0]:
        feature = st.selectbox("Scientific feature", FEATURES, format_func=feature_title)
    with filters[1]:
        st.write("")
        with st.popover("Chart options", use_container_width=True):
            labels = st.multiselect(
                "Event classes",
                ["b", "s"],
                default=["b", "s"],
                format_func=lambda label: CLASS_NAMES[label],
            )
            normalise = st.checkbox(
                "Compare class shapes (%)",
                value=True,
                help="Each class independently sums to 100% across the bins.",
            )
            weighted = st.checkbox("Use physical event weights", value=False)
            bins = st.select_slider("Histogram bins", options=[20, 30, 45, 60, 80], value=45)
    frame = frame[frame.Label.isin(labels)]
    if frame.empty:
        st.info("Select at least one event class to display the scientific charts.")
        return
    clean = clean_rows(frame, [feature])
    valid = int(clean[feature].notna().sum())
    signal = int((frame.Label == "s").sum())
    background = int((frame.Label == "b").sum())
    st.markdown(
        '<div class="analysis-context">'
        f'<span><i class="class-dot signal"></i><strong>{signal:,}</strong> Higgs signal</span>'
        f'<span><i class="class-dot background"></i><strong>{background:,}</strong> background</span>'
        f"<span><strong>{valid:,}</strong> defined measurements</span>"
        f"<span><strong>{len(frame) - valid:,}</strong> missing / undefined</span></div>",
        unsafe_allow_html=True,
    )
    st.caption(f"Feature code: `{feature}` · Reproducible sample from the official ATLAS release.")
    tabs = st.tabs(["Distributions", "Relationships", "Physics observables", "Event weights"])
    plot_options = {
        "displaylogo": False,
        "scrollZoom": False,
        "modeBarButtonsToRemove": ["lasso2d", "select2d"],
        "toImageButtonOptions": {"format": "png", "scale": 2},
    }
    with tabs[0]:
        st.plotly_chart(
            distribution(frame, feature, bins, normalise, weighted),
            use_container_width=True,
            config=plot_options,
            key="analysis_profile",
        )
        st.caption(
            "Dashed green: background · Solid blue: Higgs signal. Both use identical bin edges. "
            "Undefined −999 measurements are excluded; no smoothing or tail trimming is applied."
        )
        left, right = st.columns(2, gap="medium")
        with left:
            st.plotly_chart(
                quartiles(frame, feature),
                use_container_width=True,
                config=plot_options,
                key="analysis_quartiles",
            )
        with right:
            st.plotly_chart(
                cumulative(frame, feature),
                use_container_width=True,
                config=plot_options,
                key="analysis_cumulative",
            )
        st.caption(
            "Box plots and cumulative curves are unweighted. Box plots retain outliers; "
            "cumulative curves show the percentage of defined class events at or below a value."
        )
    with tabs[1]:
        comparison = st.selectbox("Compare against", FEATURES, index=2, format_func=feature_title)
        st.plotly_chart(
            relationship(frame, feature, comparison),
            use_container_width=True,
            config=plot_options,
            key="analysis_scatter",
        )
        st.caption(
            "Up to 2,000 randomly sampled events with both measurements defined; seed 42. "
            "Marker shapes distinguish classes as well as color."
        )
        subset = st.multiselect(
            "Features in the correlation map",
            FEATURES,
            default=[
                "DER_mass_MMC",
                "DER_mass_transverse_met_lep",
                "DER_mass_vis",
                "DER_pt_h",
                "PRI_tau_pt",
                "PRI_met",
            ],
            max_selections=10,
            format_func=feature_title,
        )
        if len(subset) >= 2:
            st.plotly_chart(
                correlation_map(frame, subset),
                use_container_width=True,
                config=plot_options,
                key="analysis_correlation",
            )
        else:
            st.info("Choose at least two features to display correlations.")
        st.caption(
            "Pearson correlations use pairwise defined measurements in the filtered sample. "
            "The color scale is fixed from −1 to +1. Correlation is not physical causation."
        )
    with tabs[2]:
        st.caption(
            "Key reconstructed physics quantities · Both profiles are normalized within class."
        )
        left, right = st.columns(2, gap="medium")
        with left:
            st.plotly_chart(
                distribution(frame, "DER_mass_vis"),
                use_container_width=True,
                config=plot_options,
                key="analysis_visible_mass",
            )
            st.caption("Visible invariant mass of the hadronic tau and lepton, in GeV.")
        with right:
            st.plotly_chart(
                distribution(frame, "PRI_tau_pt"),
                use_container_width=True,
                config=plot_options,
                key="analysis_tau_momentum",
            )
            st.caption("Hadronic tau momentum perpendicular to the beam, in GeV.")
    with tabs[3]:
        st.plotly_chart(
            distribution(frame, "Weight", log_x=True),
            use_container_width=True,
            config=plot_options,
            key="analysis_weight_profile",
        )
        st.plotly_chart(
            quartiles(frame, "Weight", log_x=True),
            use_container_width=True,
            config=plot_options,
            key="analysis_weight_spread",
        )
        st.caption(
            f"Logarithmic weight axis; {int((frame.Weight <= 0).sum()):,} nonpositive weights "
            "excluded from these log-axis plots. Physical weights describe simulation yields "
            "and are never passed to the classifier as input features."
        )
    st.caption(
        "Sample histograms are exploratory. Raw sampled weight sums are not full-release yields."
    )


def training():
    if public_readonly():
        st.info(
            "Public viewer access: training runs are available in your local research installation."
        )
    else:
        require(principal, "train")
    if not report_path().exists():
        st.info(
            "This installation needs its first saved experiment before development jobs can be queued."
        )
        render_setup(navigate)
        return
    st.write(
        "Fit transformations on training data only. Compare validation ROC-AUC; "
        "select a validation AMS threshold. New background runs are development candidates; "
        "they never evaluate a final test set or replace the active model."
    )
    mode = st.radio("Experiment mode", ["Development sample", "Full release"], horizontal=True)
    count = st.number_input(
        "Training experiment sample size",
        1000,
        818238,
        12000,
        step=1000,
        disabled=mode == "Full release",
    )
    names = st.multiselect("Models", MODEL_NAMES, default=MODEL_NAMES)
    tune = st.checkbox("Tune hyperparameters using 3-fold training-only cross-validation")
    with st.expander("Advanced model parameters"):
        params = st.text_area(
            "Model parameters (JSON, keyed by model name)",
            json.dumps(settings()["parameters"], indent=2),
            height=200,
        )
    if st.button("Run experiment", type="primary", disabled=not names or public_readonly()):
        get_data(1000)
        parameters = json.loads(params)
        if not isinstance(parameters, dict):
            raise ValueError("Parameters must be a JSON object.")
        from src.jobs import submit

        identifier = submit(
            "training",
            {
                "anchor_run_id": get_report()["run_id"],
                "sample": None if mode == "Full release" else int(count),
                "models": names,
                "tune": tune,
                "parameters": parameters,
                "seed": settings()["seed"],
            },
            principal,
        )
        st.success(
            f"Queued training job {identifier}. Follow progress in Project control → Training jobs."
        )
    if (ROOT / "models/best.joblib").exists():
        bundle = load_model()
        st.caption(f"Saved model: {bundle['model_name']} | run {bundle['run_id']}")
    st.caption(
        "A filesystem lock prevents concurrent UI and CLI training. Full mode uses the available "
        "pool after protected evaluation exclusions and may take substantial time/memory."
    )


def performance():
    report = get_report()
    evaluation, thresholds = st.tabs(["Model evaluation", "Threshold analysis"])
    with evaluation:
        performance_report(report)
    with thresholds:
        render_threshold_analysis(report)


def performance_report(report):
    """Display the frozen measured experiment without recalculating any test results."""
    test = report["test"]
    if test is None:
        st.subheader("Active development candidate · validation only")
        st.info(
            "This model has no final test assessment. Local activation does not create one. Use a predeclared evaluation protocol before making new final claims."
        )
        st.dataframe(
            pd.DataFrame(report["validation"]).T[
                ["roc_auc", "precision", "recall", "f1", "ams", "threshold", "training_seconds"]
            ],
            use_container_width=True,
        )
        st.plotly_chart(curve_figure(report["validation"], "roc"), use_container_width=True)
        st.plotly_chart(curve_figure(report["validation"], "pr"), use_container_width=True)
        st.download_button(
            "Download development experiment report",
            json.dumps(report, indent=2),
            f"{report['run_id']}.json",
            "application/json",
        )
        return
    st.caption(
        f"Run {report['run_id']} · {report['sample']:,} events · selected {report['selected_model']}"
    )
    st.subheader("Selected model · final held-out test")
    columns = st.columns(4)
    for column, metric in zip(columns, ["accuracy", "f1", "roc_auc", "ams"]):
        column.metric(metric.upper().replace("_", " "), f"{test[metric]:.4f}")
    st.dataframe(
        pd.DataFrame(
            [{k: test[k] for k in ["precision", "recall", "pr_auc", "specificity", "threshold"]}]
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.subheader("Validation model comparison")
    comparison = pd.DataFrame(report["validation"]).T
    st.dataframe(
        comparison[
            [
                "accuracy",
                "precision",
                "recall",
                "f1",
                "roc_auc",
                "pr_auc",
                "specificity",
                "ams",
                "threshold",
                "training_seconds",
            ]
        ],
        use_container_width=True,
    )
    st.plotly_chart(
        px.bar(
            comparison.reset_index(),
            x="index",
            y="roc_auc",
            labels={"index": "Model", "roc_auc": "Validation ROC-AUC"},
        ),
        use_container_width=True,
    )
    a, b = st.columns(2)
    with a:
        st.plotly_chart(curve_figure(report["validation"], "roc"), use_container_width=True)
    with b:
        st.plotly_chart(curve_figure(report["validation"], "pr"), use_container_width=True)
    st.plotly_chart(
        px.imshow(
            test["confusion_matrix"],
            text_auto=True,
            x=["Predicted b", "Predicted s"],
            y=["True b", "True s"],
            color_continuous_scale="Blues",
            title="Final test confusion matrix",
        ),
        use_container_width=True,
    )
    for name, metrics in report["validation"].items():
        with st.expander(f"{name} · validation confusion matrix"):
            st.dataframe(
                pd.DataFrame(
                    metrics["confusion_matrix"],
                    index=["True b", "True s"],
                    columns=["Predicted b", "Predicted s"],
                )
            )
    st.plotly_chart(
        px.bar(
            comparison.reset_index(),
            x="index",
            y="training_seconds",
            labels={"index": "Model", "training_seconds": "Training seconds"},
        ),
        use_container_width=True,
    )
    class_rows = {
        name: values
        for name, values in test["classification_report"].items()
        if isinstance(values, dict)
    }
    st.dataframe(pd.DataFrame(class_rows).T, use_container_width=True)
    if test["recall"] < 0.15:
        st.info(
            "The validation AMS-selected threshold has low signal recall on this test split. "
            "Inspect the precision/recall trade-off and small-sample weight variance before "
            "drawing scientific conclusions."
        )
    st.caption(
        "Classification metrics are unweighted. AMS uses physical Weight with inverse "
        "class inclusion scaling to full-release yields and b_r=10. Small-sample AMS is noisy; "
        "it is not a measured discovery significance or a Kaggle leaderboard result."
    )
    st.download_button(
        "Download measured evaluation report",
        json.dumps(report, indent=2),
        "particleai_evaluation.json",
        "application/json",
    )


def explain_ai():
    bundle = get_bundle()
    st.write(
        "Explain signal-score changes using SHAP and permutation importance. "
        "These describe associations learned by a model, not physical causes."
    )
    sample = st.slider("Explanation events", 5, 150, 25)
    if st.button("Calculate explanations", type="primary"):
        with st.spinner("Calculating sample-limited model explanations…"):
            train, validation = explanation_context(bundle)
            values = explain(bundle, train, validation, sample)
            st.plotly_chart(
                px.bar(shap_ranking(values).head(20), x="importance", y="feature", orientation="h"),
                use_container_width=True,
            )
            shap.plots.beeswarm(values, show=False, max_display=15)
            st.pyplot(plt.gcf(), clear_figure=True)
            shap.plots.waterfall(values[0], show=False, max_display=15)
            st.pyplot(plt.gcf(), clear_figure=True)
            st.caption(
                "Waterfall: first held-out event; base score plus SHAP contributions equals score."
            )
            st.subheader("Permutation importance · validation ROC-AUC decrease")
            st.dataframe(
                permutation_ranking(bundle, validation), hide_index=True, use_container_width=True
            )
    with st.expander("Scientific feature descriptions"):
        st.dataframe(pd.read_csv(ROOT / "assets/feature_descriptions.csv"), hide_index=True)


def single():
    bundle = get_bundle()
    prediction_context(bundle)
    frame, _ = get_data(1000)
    index = st.number_input("Example event index (official data)", 0, len(frame) - 1, 0)
    key = f"event_editor_{index}_{st.session_state.get('reset_count', 0)}"
    st.caption(
        "Edit the complete event below. Use -999 for missing measurements. "
        "Jet count must be 0–3. No identifiers or weights enter the classifier."
    )
    edited = st.data_editor(
        frame.iloc[[index]][FEATURES].reset_index(drop=True),
        hide_index=True,
        key=key,
        use_container_width=True,
    )
    if st.button("Reset event"):
        st.session_state.reset_count = st.session_state.get("reset_count", 0) + 1
        st.rerun()
    if st.button("Classify event", type="primary"):
        result = predict_event(edited.iloc[0].to_dict(), bundle)
        a, b, c = st.columns(3)
        a.metric("Classification", "Signal" if result["prediction"] == "s" else "Background")
        b.metric("Model signal score", f"{result['signal_score']:.4f}")
        c.metric("Validation threshold", f"{bundle['threshold']:.4f}")
        with st.spinner("Explaining this event…"):
            train, _ = explanation_context(bundle)
            values = explain(bundle, train, edited, 1)
            shap.plots.waterfall(values[0], show=False, max_display=12)
            st.pyplot(plt.gcf(), clear_figure=True)
    st.warning(
        "The model score is not a verified probability of a real Higgs boson discovery. "
        "Scores have not been calibrated for real detector data."
    )


def batch():
    readiness, bundle = model_check()
    if readiness.ready:
        prediction_context(bundle)
    if not readiness.ready:
        st.info(
            "You can prepare a CSV now. Classification is enabled after model readiness checks pass."
        )
        st.button("Open setup guidance", on_click=navigate, args=("Home",))
    limit = "5 MiB / 5,000 rows" if public_readonly() else "25 MB / 100,000 rows"
    st.write(
        "Upload a CSV with all 30 physics features. Extra columns are retained in output "
        f"but excluded from model inputs. Maximum upload: {limit}."
    )
    st.download_button(
        "Download empty input template",
        pd.DataFrame(columns=FEATURES).to_csv(index=False),
        "particleai_template.csv",
        "text/csv",
    )
    upload = st.file_uploader("Event CSV", type=["csv"])
    if upload is not None:
        content = upload.getvalue()
        checked = inspect_csv(
            content,
            max_bytes=(5 if public_readonly() else 25) * 1024**2,
            max_rows=5000 if public_readonly() else 100000,
        )
        render_upload_check(checked)
        if st.button(
            "Classify uploaded events",
            type="primary",
            disabled=not (readiness.ready and checked.valid),
        ):
            result = predict_batch(checked.frame, bundle)
            st.dataframe(result.head(100), use_container_width=True)
            st.plotly_chart(
                px.histogram(result, x="prediction", color="prediction", color_discrete_map=COLORS),
                use_container_width=True,
            )
            st.download_button(
                "Download prediction CSV",
                export_predictions(result),
                "particleai_predictions.csv",
                "text/csv",
                on_click="ignore",
            )
    st.caption("Files stay in memory and are never executed. Upload scientific CSV data only.")


def prediction_context(bundle):
    st.caption(
        f"Model {bundle.get('model_name', 'unknown')} · Run {bundle.get('run_id', 'unknown')} · Saved threshold {bundle['threshold']:.6f}"
    )
    st.info(
        "Scores are uncalibrated simulation classifier outputs. The saved threshold determines the label; neither the score nor label establishes a real Higgs discovery."
    )


def about():
    with st.expander("Service status"):
        metrics = snapshot()
        st.caption(metrics["scope"])
        st.metric("Server uptime (seconds)", metrics["uptime_seconds"])
        st.metric(
            "Current server RSS (MiB)",
            metrics["rss_mb"] if metrics["rss_mb"] is not None else "Unavailable on this platform",
        )
        if metrics["operations"]:
            st.dataframe(
                pd.DataFrame(metrics["operations"]), hide_index=True, use_container_width=True
            )
        st.caption(
            "Only aggregate operation counts/timings are collected. No uploaded values, filenames, account names, IP addresses or exception messages are retained in these metrics. This is process-local diagnostics, not a persistent alerting service."
        )
    st.subheader("Particle physics, machine learning and reproducible research")
    st.write(
        "ParticleAI is an independent educational project that classifies simulated ATLAS "
        "collision events as Higgs signal or background. It brings data exploration, "
        "model evaluation and explainable predictions into one research workspace."
    )
    for column, label, value in zip(
        st.columns(3),
        ["Data source", "Scientific inputs", "Model families"],
        ["ATLAS", "30", "5"],
    ):
        column.metric(label, value)

    st.markdown("### What you can do")
    capabilities = [
        (
            "Explore the data",
            "Inspect feature distributions, missing measurements and relationships in official open data.",
        ),
        (
            "Evaluate models",
            "Compare classifiers, investigate threshold trade-offs and assess uncertainty, calibration and robustness.",
        ),
        (
            "Explain and reproduce",
            "Inspect SHAP explanations, make event predictions, track model versions and export research reports.",
        ),
    ]
    for column, (title, description) in zip(st.columns(3), capabilities):
        with column:
            with st.container(border=True):
                st.markdown(f"**{title}**")
                st.write(description)

    with st.expander("How the research workflow works"):
        st.markdown(
            "1. **Verify the source:** download the official release and validate its integrity and schema.\n"
            "2. **Fit on training data:** split events before learning imputation, scaling or model parameters.\n"
            "3. **Choose on validation data:** compare ROC-AUC and investigate a weighted AMS decision threshold.\n"
            "4. **Freeze the assessment:** keep final evaluation separate from exploratory diagnostics and model development."
        )
        st.caption(
            "The original experiment uses a stratified 70/15/15 split. New development runs do not overwrite its final test results. External assessments require a frozen protocol and genuine supplied data."
        )

    with st.expander("Scientific scope and limitations"):
        st.write(
            "The data is simulation with a restricted set of background processes. Model scores are "
            "not verified real-detector probabilities, and feature attributions describe associations, "
            "not physical causes. Small samples and concentrated event weights can make AMS unstable."
        )
        st.write(
            "Calibration candidates, bootstrap intervals and stress checks are exploratory. They do "
            "not establish detector systematic uncertainties or independent scientific confirmation. "
            "Repeated tuning against an evaluation set can compromise its independence."
        )
        st.info(
            "Classifying a simulated event as signal does not establish a Higgs boson discovery."
        )

    with st.expander("Technology and reproducibility"):
        st.write(
            "Python 3.12 · Pandas · NumPy · SciPy · scikit-learn · XGBoost · SHAP · Streamlit · Plotly · Matplotlib · Seaborn · Joblib · Pytest · Docker · GitHub Actions"
        )
        st.caption(
            "Recorded seeds, saved event partitions, model/configuration provenance and artifact digests support reproducibility. Local accounts and evaluation protocols help control access and model lifecycle; they do not imply production or security certification."
        )

    st.markdown("### Data and acknowledgements")
    st.write(
        "Built using the ATLAS Higgs Boson Machine Learning Challenge dataset (2014), distributed through CERN Open Data. Credit belongs to the dataset authors and the open-source scientific Python community."
    )
    st.markdown(
        "[ATLAS dataset (2014), CC0](https://opendata.cern.ch/record/328) · "
        "[Challenge documentation](https://opendata.cern.ch/record/329) · "
        "[Dataset DOI](https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8)"
    )
    st.markdown("### Open-source project")
    st.markdown(
        "Source code: [Dhara092005/ParticleAI on GitHub](https://github.com/Dhara092005/ParticleAI)"
    )
    import tomllib

    version = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
        "version"
    ]
    st.caption(f"Project version {version} · Software: MIT license · Dataset: CC0 1.0")
    st.caption("Independent educational project. Not affiliated with or endorsed by CERN or ATLAS.")


try:
    {
        "Home": home,
        "Dataset Explorer": explorer,
        "Scientific Data Analysis": analysis,
        "Model Training": training,
        "Model Performance": performance,
        "Explainable AI": explain_ai,
        "Single Event Prediction": single,
        "Batch Prediction": batch,
        "Research Tools": lambda: render_research(get_report()),
        "Project Control": lambda: render_control(get_report(), principal),
        "About": about,
    }[page]()
except Exception as error:
    record("dashboard_error", False, 0)
    st.error(f"{type(error).__name__}: {error}")
    st.info(
        "Check the input and local dataset/model files, then retry. Service status shows aggregate operational failures."
    )

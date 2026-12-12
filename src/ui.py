"""Shared, presentation-only design system for the scientific workspace."""

from html import escape

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

from src.data_loader import DATA_PATH
from src.utils import ROOT

LABELS = {
    "Home": "Overview",
    "Dataset Explorer": "Data explorer",
    "Scientific Data Analysis": "Scientific analysis",
    "Model Training": "Model training",
    "Model Performance": "Model performance",
    "Explainable AI": "Explainability",
    "Single Event Prediction": "Single event",
    "Batch Prediction": "Batch prediction",
    "Research Tools": "Research tools",
    "Project Control": "Project control",
    "About": "About the project",
}
DESCRIPTIONS = {
    "Home": "A workspace for reproducible particle physics and machine learning.",
    "Dataset Explorer": "Inspect the official release, its features and data quality.",
    "Scientific Data Analysis": "Compare signal and background across reconstructed measurements.",
    "Model Training": "Configure a reproducible experiment and compare candidate classifiers.",
    "Model Performance": "Inspect measured results, operating points and scientific sensitivity.",
    "Explainable AI": "Understand model behaviour through feature contributions.",
    "Single Event Prediction": "Inspect and classify one simulated collision event.",
    "Batch Prediction": "Validate and classify a table of scientific measurements.",
    "Research Tools": "Assess reliability, compare experiments and inspect scientific robustness.",
    "Project Control": "Manage model versions, background jobs, evaluation protocols and access.",
    "About": "Scientific context, methodology, attribution and limitations.",
}


def apply_theme() -> None:
    """Apply shared spacing, navigation and chart styling without altering model logic."""
    st.markdown((ROOT / "assets/styles.css").read_text(encoding="utf-8"), unsafe_allow_html=True)
    pio.templates["particleai"] = go.layout.Template(
        layout=dict(
            font=dict(family="Arial, sans-serif", size=12, color="#526176"),
            title=dict(font=dict(size=15, color="#142A45"), x=0, xanchor="left"),
            colorway=["#3266B1", "#A4B3C5", "#397D75", "#A47C4D", "#7462A3"],
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=55, b=35),
            xaxis=dict(showgrid=False, zeroline=False, linecolor="#DDE3EB", automargin=True),
            yaxis=dict(gridcolor="#E9EDF3", zeroline=False, automargin=True),
            legend=dict(title_text="", orientation="h", y=1.12, x=0),
            hoverlabel=dict(bgcolor="#FFFFFF", font_color="#142A45"),
        )
    )
    pio.templates.default = "plotly_white+particleai"


def render_sidebar(pages: list[str]) -> str:
    """Render a quiet navigation rail with honest local artifact status."""
    st.sidebar.markdown(
        '<div class="brand"><div class="brand-mark">P<span>·</span></div>'
        "<div><strong>ParticleAI</strong><small>SCIENTIFIC WORKSPACE</small></div></div>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown('<p class="nav-section">WORKSPACE</p>', unsafe_allow_html=True)
    page = st.sidebar.radio(
        "Workspace",
        pages,
        key="workspace_page",
        format_func=lambda value: LABELS[value],
        label_visibility="collapsed",
    )
    st.sidebar.markdown(
        '<p class="nav-section status-label">LOCAL STATUS</p>', unsafe_allow_html=True
    )
    from src.registry import active_run

    try:
        active = active_run()
        model_present = (
            ROOT / f"models/{active}.joblib" if active else ROOT / "models/best.joblib"
        ).is_file()
    except Exception:
        model_present = False
    for label, present in [
        ("Official dataset", DATA_PATH.exists()),
        ("Selected model file", model_present),
    ]:
        state = "Found" if present else "Not available"
        color = "ready" if present else "pending"
        st.sidebar.markdown(
            f'<div class="status-row"><span><i class="status-dot {color}"></i>'
            f"{label}</span><small>{state}</small></div>",
            unsafe_allow_html=True,
        )
    st.sidebar.markdown(
        '<div class="sidebar-foot">ATLAS Open Data · CC0<br>Independent educational project</div>',
        unsafe_allow_html=True,
    )
    return page


def render_header(page: str) -> None:
    """Use a consistent compact page hierarchy across all workspace views."""
    label = "Research overview" if page == "Home" else LABELS[page]
    st.markdown(
        f'<div class="page-breadcrumb">WORKSPACE <span>/</span> {escape(label)}</div>',
        unsafe_allow_html=True,
    )
    st.title("ParticleAI" if page == "Home" else page)
    st.markdown(
        f'<p class="page-description">{escape(DESCRIPTIONS[page])}</p>', unsafe_allow_html=True
    )

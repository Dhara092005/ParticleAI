"""Readable scientific figures computed exclusively from supplied event rows."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

CLASS_NAMES = {"s": "Higgs signal", "b": "Background"}
CLASS_COLORS = {"s": "#4277D4", "b": "#3B9C86"}
CLASS_FILLS = {"s": "rgba(66,119,212,0.10)", "b": "rgba(59,156,134,0.07)"}
FEATURE_TITLES = {
    "DER_mass_MMC": "Estimated Higgs candidate mass (GeV)",
    "DER_mass_transverse_met_lep": "Lepton–MET transverse mass (GeV)",
    "DER_mass_vis": "Visible tau–lepton mass (GeV)",
    "DER_pt_h": "Candidate transverse momentum (GeV)",
    "DER_deltaeta_jet_jet": "Jet pseudorapidity separation",
    "DER_mass_jet_jet": "Dijet invariant mass (GeV)",
    "DER_prodeta_jet_jet": "Jet pseudorapidity product",
    "DER_deltar_tau_lep": "Tau–lepton angular separation",
    "DER_pt_tot": "Total transverse momentum (GeV)",
    "DER_sum_pt": "Scalar transverse momentum sum (GeV)",
    "DER_pt_ratio_lep_tau": "Lepton / tau momentum ratio",
    "DER_met_phi_centrality": "MET azimuthal centrality",
    "DER_lep_eta_centrality": "Lepton pseudorapidity centrality",
    "PRI_tau_pt": "Tau transverse momentum (GeV)",
    "PRI_tau_eta": "Tau pseudorapidity",
    "PRI_tau_phi": "Tau azimuth (rad)",
    "PRI_lep_pt": "Lepton transverse momentum (GeV)",
    "PRI_lep_eta": "Lepton pseudorapidity",
    "PRI_lep_phi": "Lepton azimuth (rad)",
    "PRI_met": "Missing transverse energy (GeV)",
    "PRI_met_phi": "MET azimuth (rad)",
    "PRI_met_sumet": "Total detector transverse energy (GeV)",
    "PRI_jet_num": "Jet multiplicity",
    "PRI_jet_leading_pt": "Leading jet momentum (GeV)",
    "PRI_jet_leading_eta": "Leading jet pseudorapidity",
    "PRI_jet_leading_phi": "Leading jet azimuth (rad)",
    "PRI_jet_subleading_pt": "Subleading jet momentum (GeV)",
    "PRI_jet_subleading_eta": "Subleading jet pseudorapidity",
    "PRI_jet_subleading_phi": "Subleading jet azimuth (rad)",
    "PRI_jet_all_pt": "All-jet transverse momentum (GeV)",
    "Weight": "Physical simulation weight",
}


def feature_title(feature: str) -> str:
    """Use readable names with physical units while preserving raw names in hover text."""
    return FEATURE_TITLES.get(feature, feature.replace("_", " "))


def clean_rows(frame: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """Mask undefined -999 measurements without mutating or imputing exploratory data."""
    columns = list(dict.fromkeys([*features, "Label", "Weight"]))
    clean = frame[columns].copy()
    clean[features] = clean[features].replace(-999, np.nan)
    return clean


def chart_layout(fig: go.Figure, title: str, height: int = 390) -> go.Figure:
    """Apply a consistent hierarchy, restrained grid and explicit comparison legend."""
    fig.update_layout(
        title=dict(
            text=title,
            x=0,
            xanchor="left",
            font=dict(size=14, color="#213950"),
            y=0.98,
            yanchor="top",
        ),
        height=height,
        margin=dict(l=20, r=20, t=90, b=55),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Arial, sans-serif", size=11, color="#7B899C"),
        legend=dict(
            title_text="",
            orientation="h",
            x=0,
            y=1.02,
            xanchor="left",
            yanchor="bottom",
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
        hovermode="closest",
        dragmode="zoom",
        hoverlabel=dict(bgcolor="#FFFFFF", font=dict(size=12, color="#213950")),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        showline=True,
        linecolor="#E6EBF2",
        tickfont=dict(size=10),
        title_font=dict(size=11),
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EDF1F6",
        zeroline=False,
        tickfont=dict(size=10),
        title_font=dict(size=11),
        automargin=True,
    )
    return fig


def distribution(
    frame: pd.DataFrame,
    feature: str,
    bins: int = 45,
    normalise: bool = True,
    weighted: bool = False,
    log_x: bool = False,
) -> go.Figure:
    """Shared-bin step histograms; optional percentages sum to 100 within each class.

    No smoothing, imputation or hidden tail trimming is applied. Physical weights are
    summed only when requested. A logarithmic weight axis excludes nonpositive weights.
    """
    clean = clean_rows(frame, [feature]).dropna(subset=[feature])
    if log_x:
        clean = clean[clean[feature] > 0]
    fig = go.Figure()
    if clean.empty:
        fig.add_annotation(text="No defined measurements in this selection", showarrow=False)
        return chart_layout(fig, feature_title(feature))
    low, high = float(clean[feature].min()), float(clean[feature].max())
    if low == high:
        edges = np.array([low / 2, high * 2]) if log_x else np.array([low - 0.5, high + 0.5])
    elif feature == "PRI_jet_num":
        edges = np.arange(-0.5, 4.5, 1)
    elif log_x:
        edges = np.geomspace(low, high, bins + 1)
    else:
        edges = np.linspace(low, high, bins + 1)
    for label in ["b", "s"]:
        rows = clean[clean.Label == label]
        if rows.empty:
            continue
        weights = rows.Weight.to_numpy() if weighted else None
        values, _ = np.histogram(rows[feature].to_numpy(), bins=edges, weights=weights)
        raw = values.astype(float)
        total = raw.sum()
        heights = raw * 100 / total if normalise and total > 0 else raw
        # Explicit duplicated edges produce true steps, rather than a smoothed curve.
        x = np.repeat(edges, 2)[1:-1]
        y = np.repeat(heights, 2)
        custom = np.repeat(np.column_stack([edges[:-1], edges[1:], raw]), 2, axis=0)
        unit = "Class weight" if weighted else "Class events"
        display = "%{y:.2f}%" if normalise else "%{y:,.3g}"
        fig.add_trace(
            go.Scatter(
                x=x,
                y=y,
                name=CLASS_NAMES[label],
                mode="lines",
                fill="tozeroy",
                fillcolor=CLASS_FILLS[label],
                line=dict(
                    color=CLASS_COLORS[label], width=2.3, dash="dash" if label == "b" else "solid"
                ),
                customdata=custom,
                hovertemplate=(
                    f"<b>{CLASS_NAMES[label]}</b><br>"
                    "Bin: %{customdata[0]:.3g} – %{customdata[1]:.3g}<br>"
                    f"{unit}: {display}<br>"
                    "Bin total: %{customdata[2]:,.4g}<extra></extra>"
                ),
            )
        )
    ylabel = (
        ("Class weight (%)" if weighted else "Class events (%)")
        if normalise
        else ("Sample weighted yield" if weighted else "Events")
    )
    fig.update_xaxes(title_text=feature_title(feature), type="log" if log_x else "linear")
    fig.update_yaxes(title_text=ylabel, rangemode="tozero")
    return chart_layout(fig, "Signal and background profiles")


def quartiles(frame: pd.DataFrame, feature: str, log_x: bool = False) -> go.Figure:
    """Horizontal box plots with visible outliers and full class labels."""
    clean = clean_rows(frame, [feature]).dropna(subset=[feature])
    if log_x:
        clean = clean[clean[feature] > 0]
    fig = go.Figure()
    for label in ["b", "s"]:
        values = clean.loc[clean.Label == label, feature]
        if values.empty:
            continue
        fig.add_trace(
            go.Box(
                x=values,
                name=CLASS_NAMES[label],
                orientation="h",
                boxpoints="outliers",
                marker=dict(color=CLASS_COLORS[label], size=3, opacity=0.35),
                line=dict(color=CLASS_COLORS[label], width=1.7),
                fillcolor=CLASS_FILLS[label],
                boxmean=True,
                showlegend=False,
                hovertemplate="%{x:.4g}<extra>" + CLASS_NAMES[label] + "</extra>",
            )
        )
    fig.update_xaxes(title_text=feature_title(feature), type="log" if log_x else "linear")
    fig.update_yaxes(showgrid=False)
    return chart_layout(fig, "Spread, median and outliers", 300)


def cumulative(frame: pd.DataFrame, feature: str) -> go.Figure:
    """Empirical cumulative distributions, without fitting a theoretical density."""
    clean = clean_rows(frame, [feature]).dropna(subset=[feature])
    fig = go.Figure()
    for label in ["b", "s"]:
        values = np.sort(clean.loc[clean.Label == label, feature].to_numpy())
        if not len(values):
            continue
        # Compress repeated observations, preserving the empirical probability mass.
        points, counts = np.unique(values, return_counts=True)
        percentages = np.cumsum(counts) * 100 / len(values)
        fig.add_trace(
            go.Scatter(
                x=points,
                y=percentages,
                name=CLASS_NAMES[label],
                mode="lines",
                line=dict(
                    color=CLASS_COLORS[label],
                    width=2,
                    shape="hv",
                    dash="dash" if label == "b" else "solid",
                ),
                hovertemplate="≤ %{x:.4g}<br>%{y:.1f}% of class events<extra>%{fullData.name}</extra>",
            )
        )
    fig.update_xaxes(title_text=feature_title(feature))
    fig.update_yaxes(title_text="Cumulative events (%)", range=[0, 100])
    return chart_layout(fig, "Cumulative distribution", 300)


def relationship(frame: pd.DataFrame, x: str, y: str, sample: int = 2000) -> go.Figure:
    """Random reproducible scatter sample from rows with both measurements defined."""
    clean = clean_rows(frame, list(dict.fromkeys([x, y]))).dropna(subset=[x, y])
    if len(clean) > sample:
        clean = clean.sample(sample, random_state=42)
    fig = go.Figure()
    for label in ["b", "s"]:
        rows = clean[clean.Label == label]
        if rows.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=rows[x],
                y=rows[y],
                name=CLASS_NAMES[label],
                mode="markers",
                marker=dict(
                    color=CLASS_COLORS[label],
                    size=4.5,
                    opacity=0.45,
                    symbol="diamond" if label == "b" else "circle",
                ),
                hovertemplate=(
                    f"{feature_title(x)}: %{{x:.4g}}<br>"
                    f"{feature_title(y)}: %{{y:.4g}}<extra>{CLASS_NAMES[label]}</extra>"
                ),
            )
        )
    fig.update_xaxes(title_text=feature_title(x))
    fig.update_yaxes(title_text=feature_title(y))
    return chart_layout(fig, f"Feature relationship · {len(clean):,} sampled events", 440)


def correlation_map(frame: pd.DataFrame, features: list[str]) -> go.Figure:
    """Pairwise Pearson correlations with a fixed, zero-centred scientific color scale."""
    if len(features) < 2:
        raise ValueError("Select at least two features for a correlation matrix.")
    clean = clean_rows(frame, features)
    correlation = clean[features].corr()
    compact = {
        "DER_mass_MMC": "Candidate mass",
        "DER_mass_transverse_met_lep": "Transverse mass",
        "DER_mass_vis": "Visible mass",
        "DER_pt_h": "Candidate momentum",
        "PRI_tau_pt": "Tau momentum",
        "PRI_met": "Missing energy",
    }
    labels = [
        compact.get(name, feature_title(name).replace(" (GeV)", "").replace(" (rad)", ""))
        for name in features
    ]
    hover = [
        [[feature_title(row), feature_title(column)] for column in features] for row in features
    ]
    fig = go.Figure(
        go.Heatmap(
            z=correlation.to_numpy(),
            x=labels,
            y=labels,
            zmin=-1,
            zmax=1,
            zmid=0,
            colorscale=[[0, "#5A8FA8"], [0.5, "#FAFBFD"], [1, "#5B78C4"]],
            colorbar=dict(
                title="Pearson r", thickness=10, len=0.75, tickvals=[-1, -0.5, 0, 0.5, 1]
            ),
            xgap=3,
            ygap=3,
            text=correlation.round(2).to_numpy(),
            texttemplate="%{text}",
            textfont=dict(size=11),
            customdata=hover,
            hovertemplate="%{customdata[0]}<br>%{customdata[1]}<br>Pearson r: %{z:.3f}<extra></extra>",
            hoverongaps=False,
        )
    )
    fig.update_xaxes(tickangle=-35, showgrid=False, side="bottom")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return chart_layout(
        fig, "How the selected features move together", max(470, len(features) * 48)
    )

"""Consistent accessible scientific Plotly figures."""

import plotly.express as px
import plotly.graph_objects as go

COLORS = {"b": "#A4B3C5", "s": "#3266B1"}


def histogram(frame, feature, weighted=False):
    """Compare signal and background; optionally sum expected event weights."""
    clean = frame.replace(-999, float("nan"))
    return px.histogram(
        clean,
        x=feature,
        color="Label",
        nbins=50,
        y="Weight" if weighted else None,
        histfunc="sum" if weighted else "count",
        barmode="overlay",
        opacity=0.65,
        color_discrete_map=COLORS,
        labels={"Label": "Class", feature: feature},
        title=f"{feature} · {'weighted yield' if weighted else 'event counts'}",
    )


def curve_figure(results, kind="roc"):
    """Display measured validation ROC or precision-recall curves."""
    fig = go.Figure()
    for name, result in results.items():
        curve = result[kind]
        x, y = ("fpr", "tpr") if kind == "roc" else ("recall", "precision")
        fig.add_scatter(x=curve[x], y=curve[y], name=name, mode="lines")
    fig.update_layout(
        xaxis_title="False positive rate" if kind == "roc" else "Recall",
        yaxis_title="True positive rate" if kind == "roc" else "Precision",
    )
    return fig

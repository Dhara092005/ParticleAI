"""Standalone offline HTML research report, escaping all user/artifact-derived text."""

import json
from html import escape

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from src.uncertainty import LIMITATIONS


def research_html(report, diagnostics=None):
    diagnostics = diagnostics or {}
    selected = report["selected_model"]
    metric_names = ["roc_auc", "precision", "recall", "f1", "ams", "threshold"]
    validation = [
        {"model": name, **{key: metrics[key] for key in metric_names}}
        for name, metrics in report["validation"].items()
    ]
    sections = []

    def table(title, data):
        sections.append(
            f"<h2>{escape(title)}</h2>"
            + pd.DataFrame(data).to_html(
                index=False, escape=True, float_format=lambda x: f"{x:.5g}"
            )
        )

    table("Validation model comparison", validation)
    if report.get("test"):
        table(
            "Original frozen final test assessment",
            [{key: report["test"][key] for key in metric_names}],
        )
    sections.append(
        "<p>Validation selects models and thresholds. Final test values are the original saved assessment; "
        "diagnostics do not update this assessment. Scores describe simulation classification.</p>"
    )
    figures = []
    if "calibration" in diagnostics:
        result = diagnostics["calibration"]
        figure = go.Figure()
        figure.add_scatter(
            x=[0, 1], y=[0, 1], name="Ideal reference", mode="lines", line_dash="dash"
        )
        for name in ["raw", "candidate"]:
            bins = result[name]["bins"]
            figure.add_scatter(
                x=[r["mean_score"] for r in bins],
                y=[r["signal_fraction"] for r in bins],
                name=name,
                mode="lines+markers",
            )
        figure.update_layout(
            title="Validation reliability",
            xaxis_title="Mean score",
            yaxis_title="Observed signal fraction",
        )
        figures.append(figure)
        table(
            "Calibration candidate (not deployed)",
            [
                {"scores": name, **{k: v for k, v in result[name].items() if k != "bins"}}
                for name in ["raw", "candidate"]
            ],
        )
    if "robustness" in diagnostics:
        table("Validation subgroup assessment", diagnostics["robustness"]["slices"])
        table("Hypothetical sensitivity scenarios", diagnostics["robustness"]["sensitivity"])
    if "drift" in diagnostics:
        table("Descriptive feature shift", diagnostics["drift"]["features"])
    if "uncertainty" in diagnostics:
        result = diagnostics["uncertainty"]
        table("Conditional validation bootstrap intervals", result["intervals"])
        figure = go.Figure(go.Histogram(x=result["ams_replicates"], nbinsx=40))
        figure.update_layout(
            title="Validation AMS bootstrap distribution",
            xaxis_title="Weighted AMS",
            yaxis_title="Replicates",
        )
        figures.append(figure)
    for i, figure in enumerate(figures):
        sections.append(
            pio.to_html(figure, include_plotlyjs=True if i == 0 else False, full_html=False)
        )
    metadata = {
        key: report.get(key)
        for key in [
            "run_id",
            "scope",
            "sample",
            "population",
            "seed",
            "split_sizes",
            "parameters",
            "effective_parameters",
            "dependencies",
            "python",
            "weight_convention",
        ]
    }
    sections.append(
        "<h2>Reproducibility</h2><pre>"
        + escape(json.dumps(metadata, indent=2, allow_nan=False))
        + "</pre>"
    )
    for name, result in diagnostics.items():
        sections.append(
            f"<h2>{escape(name.title())} provenance and limitations</h2><pre>"
            + escape(
                json.dumps(
                    {
                        k: result.get(k)
                        for k in [
                            "run_id",
                            "snapshot_sha256",
                            "model_sha256",
                            "method",
                            "threshold",
                            "confidence_level",
                            "n_resamples",
                            "seed",
                            "limitations",
                        ]
                    },
                    indent=2,
                )
            )
            + "</pre>"
        )
    sections.append(
        "<h2>Interpretation limits</h2><p>" + escape(LIMITATIONS) + "</p><p>"
        "Calibration candidates are not deployed. Drift screening does not prove loss of accuracy. "
        "Stress scenarios are hypothetical, not detector systematics. No discovery claim.</p>"
    )
    return (
        '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
        "<title>ParticleAI research report</title><style>body{font:15px/1.6 Arial;color:#24374f;max-width:1100px;margin:40px auto;padding:24px}"
        "h1,h2{color:#142a45}table{border-collapse:collapse;display:block;overflow:auto;width:100%;margin:16px 0}"
        "th,td{padding:10px;border-bottom:1px solid #dfe5ec;text-align:left}th{background:#edf3fa}"
        "pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f7fb;padding:20px}@media print{body{margin:0}table{font-size:10px}}</style>"
        "<h1>ParticleAI · research report</h1><p>Run "
        + escape(str(report["run_id"]))
        + " · selected model "
        + escape(str(selected))
        + "</p>"
        + "".join(sections)
        + "<footer>Independent educational project. ATLAS (2014), CERN Open Data, CC0. "
        '<a href="https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8">Dataset DOI</a>. '
        "Not affiliated with CERN or ATLAS.</footer></html>"
    )

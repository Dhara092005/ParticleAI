"""Write a portfolio-friendly Markdown summary from a measured local report."""

import json

from src.utils import ROOT


def main() -> None:
    """Export measured numbers without inventing or refitting anything."""
    report = json.loads((ROOT / "reports/metrics/latest.json").read_text())
    lines = [
        "# Measured development experiment",
        "",
        f"Run `{report['run_id']}` on Python {report['python']}, seed {report['seed']}.",
        "",
        f"Official ATLAS release: {report['population']:,} events. Stratified experiment "
        f"sample: {report['sample']:,}; train/validation/test sizes: "
        f"{report['split_sizes'][0]:,}/{report['split_sizes'][1]:,}/{report['split_sizes'][2]:,}.",
        "",
        "## Validation comparison",
        "",
        "| Model | ROC-AUC | Accuracy | F1 | Weighted AMS | Training seconds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, result in report["validation"].items():
        lines.append(
            f"| {name} | {result['roc_auc']:.6f} | {result['accuracy']:.6f} | "
            f"{result['f1']:.6f} | {result['ams']:.6f} | {result['training_seconds']:.3f} |"
        )
    lines += [
        "",
        "## Selected model · independent final test",
        "",
        f"Selected by validation ROC-AUC: **{report['selected_model']}**. "
        "Threshold selected using validation AMS only; no refit on validation.",
        "",
        "| Metric | Measured value |",
        "|---|---:|",
    ]
    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
        "specificity",
        "ams",
        "threshold",
    ]:
        lines.append(f"| {metric} | {report['test'][metric]:.6f} |")
    matrix = report["test"]["confusion_matrix"]
    lines += [
        "",
        f"Test confusion matrix (rows true b/s, columns predicted b/s): `{matrix}`.",
        "",
        "Classification metrics are unweighted. PR-AUC is trapezoidal area, not average precision. "
        "AMS uses physical Weight multiplied by full-release class count / evaluation-partition "
        "class count, natural logarithm and b_r=10. Small-sample AMS is a noisy extrapolation "
        "and cannot be presented as a discovery significance or challenge leaderboard score.",
        "",
        "This is a development demonstration, not full-release training. Models were trained "
        "without physical sample weighting; weights were retained separately for AMS. "
        "Full-mode capability is implemented but has not been benchmarked here.",
        "",
        "Raw timestamped JSON includes configuration, actual dependencies, split IDs, curves "
        "and the classification report under `reports/metrics/` (ignored by Git).",
        "",
        "![Official-data visible mass](../assets/figures/visible_mass.png)",
        "",
        "![Selected-model final test confusion matrix](../assets/figures/test_confusion_matrix.png)",
    ]
    (ROOT / "docs/RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

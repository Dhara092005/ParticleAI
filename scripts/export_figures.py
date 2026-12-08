"""Export measured scientific figures using Matplotlib and Seaborn, without refitting."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_loader import load_data
from src.utils import ROOT


def main() -> None:
    """Export a real-data mass distribution and selected-model test confusion matrix."""
    sns.set_theme(style="whitegrid", palette=["#7694B8", "#007BDB"])
    frame, _ = load_data(20000)
    output = ROOT / "reports/figures"
    output.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(9, 5), layout="constrained")
    clean = frame[frame.DER_mass_vis.between(0, 250)]
    sns.histplot(
        data=clean, x="DER_mass_vis", hue="Label", bins=60, element="step", stat="count", ax=axis
    )
    axis.set(
        title="ATLAS simulation · visible invariant mass (20,000-event sample)",
        xlabel="Visible tau–lepton invariant mass (GeV)",
        ylabel="Sample events",
    )
    fig.savefig(output / "visible_mass.png", dpi=160)
    plt.close(fig)
    report = json.loads((ROOT / "reports/metrics/latest.json").read_text())
    fig, axis = plt.subplots(figsize=(6, 5), layout="constrained")
    matrix = pd.DataFrame(
        report["test"]["confusion_matrix"],
        index=["True b", "True s"],
        columns=["Predicted b", "Predicted s"],
    )
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axis)
    axis.set_title(
        f"Final test · {report['selected_model']} · {report['sample']:,} experiment events"
    )
    fig.savefig(output / "test_confusion_matrix.png", dpi=160)
    plt.close(fig)
    print(f"Saved figures in {output}")


if __name__ == "__main__":
    main()

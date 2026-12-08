"""Prepare selected-model validation diagnostics without retraining or evaluating test events."""

import argparse
import json
from src.threshold_analysis import prepare_validation_snapshot
from src.utils import ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id")
    args = parser.parse_args()
    run_id = args.run_id or json.loads((ROOT / "reports/metrics/latest.json").read_text())["run_id"]
    rows, metadata = prepare_validation_snapshot(run_id)
    print(f"Verified {len(rows):,} validation-only scores for {metadata['model_name']} · {run_id}")


if __name__ == "__main__":
    main()

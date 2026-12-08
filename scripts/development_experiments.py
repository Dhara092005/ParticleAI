"""Run unpromoted development experiments, preserving the current evaluation artifacts."""

import argparse
import json

from src.experiments import development_batch
from src.train import MODEL_NAMES
from src.utils import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[12000, 24000])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=["logistic"])
    args = parser.parse_args()
    anchor = json.loads((ROOT / "reports/metrics/latest.json").read_text())
    print(
        json.dumps(
            development_batch(anchor, args.sizes, args.seeds, args.models, progress=print), indent=2
        )
    )


if __name__ == "__main__":
    main()

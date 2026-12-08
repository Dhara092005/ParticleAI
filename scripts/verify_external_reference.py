"""Negative control: original official events must fail external overlap screening.

Does not create an external protocol, stage a dataset or compute model outcomes.
"""

import pandas as pd

from src.data_loader import DATA_PATH
from src.external_evaluation import _overlap_check, feature_fingerprints
from src.utils import ROOT, training_lock, write_json


def main():
    event = pd.read_csv(DATA_PATH, nrows=1, float_precision="round_trip")
    fingerprints = feature_fingerprints(event)
    with training_lock():
        try:
            _overlap_check(
                {"feature_hashes": fingerprints},
                "0" * 32,
                ROOT,
                DATA_PATH,
                lambda message: print(message, flush=True),
            )
        except ValueError as error:
            assert "Overlap screening rejected" in str(error)
            write_json(
                ROOT / "reports/research/external-overlap-negative-control.json",
                {
                    "status": "PASS",
                    "source": "official original ATLAS release",
                    "check": "Original-release event rejected as an external holdout",
                    "external_protocol_created": False,
                    "model_scored": False,
                },
            )
            print(
                "PASS: known original-release event was rejected; no external protocol/results created."
            )
        else:
            raise AssertionError("Known source overlap was not detected.")


if __name__ == "__main__":
    main()

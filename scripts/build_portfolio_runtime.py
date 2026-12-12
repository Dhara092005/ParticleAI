"""Owner-only export of an existing trusted model and its genuine training sample.

No fitting, threshold selection or test scoring occurs. Output belongs outside Git.
"""

import argparse
import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import pandas as pd

from src.data_loader import DATA_PATH, FEATURES, validate_features
from src.registry import report_path
from src.setup_checks import model_check
from src.utils import ROOT


def build_runtime(output, root=ROOT, data_path=DATA_PATH):
    check, bundle = model_check(root)
    if not check.ready:
        raise ValueError(check.detail)
    report = json.loads(report_path(root).read_text(encoding="utf-8"))
    train_ids = report["split_event_ids"]["train"]
    wanted = set(train_ids)
    heldout = set(report["split_event_ids"]["validation"]) | set(report["split_event_ids"]["test"])
    if wanted & heldout or len(wanted) != len(train_ids):
        raise ValueError("Training sample overlaps held-out events or repeats identifiers.")
    parts = []
    for chunk in pd.read_csv(
        data_path, usecols=["EventId", "Label", "Weight", *FEATURES], chunksize=50000
    ):
        selected = chunk[chunk.EventId.isin(wanted)]
        if not selected.empty:
            parts.append(selected)
    frame = pd.concat(parts).set_index("EventId")
    if set(frame.index) != wanted or frame.index.duplicated().any():
        raise ValueError("Exact saved training rows are missing or duplicated.")
    frame = frame.loc[train_ids].reset_index()
    validate_features(frame)
    metrics = {
        key: report[key]
        for key in (
            "run_id",
            "sample",
            "population",
            "seed",
            "split_sizes",
            "selected_model",
            "validation",
            "test",
        )
    }
    metrics["analysis_rows"] = len(frame)
    metrics["analysis_partition"] = "original training events only"
    model_bytes = io.BytesIO()
    import joblib

    joblib.dump(bundle, model_bytes)
    entries = {
        "model.joblib": model_bytes.getvalue(),
        "training.csv.gz": gzip.compress(frame.to_csv(index=False).encode(), mtime=0),
        "metrics.json": json.dumps(metrics, allow_nan=False).encode(),
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, payload in entries.items():
            archive.writestr(name, payload)
    return {
        "sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "bytes": output.stat().st_size,
        "run_id": report["run_id"],
        "analysis_rows": len(frame),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/portfolio/particleai-runtime.zip"
    )
    args = parser.parse_args()
    print(json.dumps(build_runtime(args.output), indent=2))

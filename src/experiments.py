"""Read-only validation comparisons and unpromoted development experiment batches."""

import json
import hashlib
from datetime import datetime, timezone

import pandas as pd

from src.train import MODEL_NAMES, train_experiment
from src.threshold_analysis import _validation_ids
from src.utils import ROOT, write_json


def comparison_identity(report):
    """Group recorded validation IDs/normalization, never assume equal seeds mean equal splits."""
    identifiers = report.get("split_event_ids", {}).get("validation", [])
    recorded = (
        bool(identifiers)
        and all(type(value) is int for value in identifiers)
        and len(identifiers) == len(set(identifiers))
        and bool(report.get("population"))
        and bool(report.get("population_class_counts"))
        and bool(report.get("weight_convention"))
    )
    if not recorded:
        return {
            "comparison_group": "unverified:" + str(report["run_id"]),
            "comparison_basis_recorded": False,
            "validation_rows": len(identifiers),
        }
    basis = {
        "validation_ids": sorted(identifiers),
        "population": report["population"],
        "population_class_counts": report["population_class_counts"],
        "weight_convention": report["weight_convention"],
    }
    return {
        "comparison_group": hashlib.sha256(json.dumps(basis, sort_keys=True).encode()).hexdigest(),
        "comparison_basis_recorded": True,
        "validation_rows": len(identifiers),
    }


def compare_runs(root=ROOT):
    records, errors = [], []
    for path in sorted((root / "reports/metrics").glob("*.json")):
        if path.name == "latest.json":
            continue
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            comparison = comparison_identity(report)
            for name, metrics in report["validation"].items():
                parameters = report.get("effective_parameters", {}).get(name, {})
                configuration = {
                    "parameters": {
                        key: value for key, value in parameters.items() if key != "random_state"
                    },
                    "tuning": report.get("tuning", False),
                    "training_weighting": report.get("training_weighting"),
                }
                configuration_id = hashlib.sha256(
                    json.dumps(configuration, sort_keys=True).encode()
                ).hexdigest()[:12]
                records.append(
                    {
                        "run_id": report["run_id"],
                        "scope": report.get("scope", "historical_final_evaluation"),
                        "sample": report["sample"],
                        "seed": report["seed"],
                        "model": name,
                        "selected": name == report["selected_model"],
                        "configuration_id": configuration_id,
                        **comparison,
                        **{
                            key: metrics[key]
                            for key in [
                                "roc_auc",
                                "precision",
                                "recall",
                                "f1",
                                "ams",
                                "threshold",
                                "training_seconds",
                            ]
                        },
                        "parameters": json.dumps(
                            report.get("effective_parameters", {}).get(name, {}), sort_keys=True
                        ),
                    }
                )
        except (ValueError, KeyError, TypeError) as error:
            errors.append(f"{path.name}: {type(error).__name__}")
    return pd.DataFrame(records), errors


def development_batch(
    anchor,
    sizes=(12000, 24000),
    seeds=(42, 43, 44),
    names=("logistic",),
    root=ROOT,
    progress=None,
    checkpoint=None,
):
    """Reserve original validation and test IDs, run declared grid without testing/promotion."""
    if not sizes or len(sizes) > 4 or any(type(size) is not int or size < 100 for size in sizes):
        raise ValueError("Choose 1–4 integer development sizes of at least 100.")
    if (
        not seeds
        or len(seeds) > 5
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
    ):
        raise ValueError("Choose 1–5 valid integer seeds.")
    if (
        len(set(sizes)) != len(sizes)
        or len(set(seeds)) != len(seeds)
        or not names
        or not set(names) <= set(MODEL_NAMES)
    ):
        raise ValueError("Sizes/seeds must be unique and models known.")
    _validation_ids(anchor)
    protected = sorted(
        set(anchor["split_event_ids"]["validation"]) | set(anchor["split_event_ids"]["test"])
    )
    if not protected:
        raise ValueError("Anchor must identify protected evaluation events.")
    batch_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    manifest = {
        "batch_id": batch_id,
        "anchor_run_id": anchor["run_id"],
        "scope": "development_only",
        "sizes": list(sizes),
        "seeds": list(seeds),
        "models": list(names),
        "runs": [],
        "status": "running",
        "test_evaluated": False,
        "promoted": False,
        "limitations": "Validation comparisons only; runs may overlap and are not independent replicates. "
        "Original validation/test events excluded. No new final assessment. Larger samples cost more time/memory.",
    }
    path = root / f"reports/development/{batch_id}.json"
    write_json(path, manifest)
    try:
        for size in sizes:
            for seed in seeds:
                if progress:
                    progress(f"Development sample {size:,}, seed {seed}")
                report = train_experiment(
                    size,
                    list(names),
                    seed=seed,
                    root=root,
                    development_only=True,
                    protected_event_ids=protected,
                    checkpoint=checkpoint,
                )
                manifest["runs"].append(report["run_id"])
                write_json(path, manifest)
        manifest["status"] = "complete"
    except Exception:
        manifest["status"] = "failed; completed runs retained"
        raise
    finally:
        write_json(path, manifest)
    return manifest


def stability_summary(table):
    """Descriptive mean/std across runs, never a confidence interval of generalization."""
    if table.empty:
        return pd.DataFrame()
    return (
        table.groupby(["scope", "sample", "model", "configuration_id"])
        .agg(
            runs=("run_id", "nunique"),
            seeds=("seed", "nunique"),
            auc_mean=("roc_auc", "mean"),
            auc_std=("roc_auc", "std"),
            ams_mean=("ams", "mean"),
            ams_std=("ams", "std"),
            training_seconds_mean=("training_seconds", "mean"),
        )
        .reset_index()
    )

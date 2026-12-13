"""Monitoring privacy and fair-comparison metadata, using synthetic reports only."""

import io
import json
import logging

import pytest

from src.experiments import compare_runs, comparison_identity
from src.telemetry import build_revision, observe, record, snapshot


def test_monitoring_records_failures_without_exception_or_input_contents():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    logger = logging.getLogger("particleai.operations")
    logger.addHandler(handler)
    try:
        before = {item["operation"]: item["calls"] for item in snapshot()["operations"]}
        with pytest.raises(ValueError):
            with observe("single_prediction"):
                raise ValueError("private-upload-value-test-only")
        entry = json.loads(stream.getvalue().strip().splitlines()[-1])
        assert entry["operation"] == "single_prediction" and not entry["success"]
        assert "private-upload" not in stream.getvalue()
        after = next(
            item for item in snapshot()["operations"] if item["operation"] == "single_prediction"
        )
        assert after["calls"] == before.get("single_prediction", 0) + 1 and after["failures"] >= 1
    finally:
        logger.removeHandler(handler)


def test_monitoring_latency_storage_is_bounded_and_unknown_events_rejected():
    for _ in range(260):
        record("csv_validation", True, 0.001)
    metric = next(
        item for item in snapshot()["operations"] if item["operation"] == "csv_validation"
    )
    assert metric["latency_samples"] <= 256 and metric["recent_p95_ms"] >= 0
    with pytest.raises(ValueError):
        record("untrusted-input-test-only", False, 0)


def report(run="synthetic-run", ids=None):
    return {
        "run_id": run,
        "split_event_ids": {"validation": ids or [3, 5, 7]},
        "population": 100,
        "population_class_counts": {"s": 40, "b": 60},
        "weight_convention": "synthetic-test-convention",
    }


def test_same_seed_does_not_make_different_validation_splits_comparable():
    first = report()
    reordered = report("another-synthetic-run", [7, 3, 5])
    assert (
        comparison_identity(first)["comparison_group"]
        == comparison_identity(reordered)["comparison_group"]
    )
    changed = report("different-synthetic-run", [3, 5, 8])
    assert (
        comparison_identity(first)["comparison_group"]
        != comparison_identity(changed)["comparison_group"]
    )
    changed = report()
    changed["weight_convention"] = "different-synthetic-weighting"
    assert (
        comparison_identity(first)["comparison_group"]
        != comparison_identity(changed)["comparison_group"]
    )


def test_missing_split_provenance_never_merges_different_runs():
    first, second = report(), report("other-synthetic-run")
    first.pop("weight_convention")
    second.pop("weight_convention")
    assert not comparison_identity(first)["comparison_basis_recorded"]
    assert (
        comparison_identity(first)["comparison_group"]
        != comparison_identity(second)["comparison_group"]
    )


def test_comparison_exports_keep_split_group_metadata(tmp_path):
    directory = tmp_path / "reports/metrics"
    directory.mkdir(parents=True)
    for number, ids in enumerate(([3, 5, 7], [3, 5, 8])):
        document = report(f"synthetic-{number}", ids)
        document.update(
            {
                "sample": 20,
                "seed": 42,
                "selected_model": "baseline",
                "validation": {
                    "baseline": {
                        key: 0.5
                        for key in [
                            "roc_auc",
                            "precision",
                            "recall",
                            "f1",
                            "ams",
                            "threshold",
                            "training_seconds",
                        ]
                    }
                },
            }
        )
        (directory / f"synthetic-{number}.json").write_text(json.dumps(document))
    table, errors = compare_runs(tmp_path)
    assert not errors and table.comparison_group.nunique() == 2
    assert table.validation_rows.eq(3).all()


def test_build_revision_works_without_running_git_when_refs_are_available(tmp_path):
    directory = tmp_path / ".git/refs/heads"
    directory.mkdir(parents=True)
    (tmp_path / ".git/HEAD").write_text("ref: refs/heads/main\n")
    revision = "a" * 40
    (directory / "main").write_text(revision + "\n")
    assert build_revision(tmp_path) == revision

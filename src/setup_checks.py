"""Readiness diagnostics; importing this module needs only Python's standard library."""

import math
import sys
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = "data/raw/atlas-higgs-challenge-2014-v2.csv"


@dataclass(frozen=True)
class Check:
    ready: bool
    title: str
    detail: str


def environment_check(root=PROJECT_ROOT):
    """Check Python and applicable locked distribution versions without importing ML libraries."""
    issues = []
    if sys.version_info[:2] != (3, 12):
        issues.append("Use Python 3.12 and recreate the virtual environment.")
    try:
        from packaging.requirements import Requirement

        lines = (root / "requirements-lock.txt").read_text(encoding="utf-8").splitlines()
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            requirement = Requirement(line)
            if requirement.marker and not requirement.marker.evaluate():
                continue
            try:
                installed = version(requirement.name)
            except PackageNotFoundError:
                issues.append(f"Missing dependency: {requirement.name}.")
                continue
            if installed not in requirement.specifier:
                issues.append(
                    f"{requirement.name}: installed {installed}, expected {requirement.specifier}."
                )
    except Exception as error:
        issues.append(f"Cannot inspect dependency lock: {type(error).__name__}: {error}")
    return Check(
        not issues,
        "Python & dependencies",
        "\n".join(issues)
        if issues
        else "Python 3.12 and applicable locked package versions match. Binary imports are checked when used.",
    )


def data_check(root=PROJECT_ROOT):
    """Report file presence honestly; scientific validation is a separate explicit action."""
    try:
        found = (root / DATA_FILE).is_file() and (root / DATA_FILE).stat().st_size > 0
        return Check(
            found,
            "Official dataset",
            "Local CSV found. Use Validate local dataset to check its full schema and rows. "
            "File presence alone does not verify CERN provenance."
            if found
            else "Download the official CERN archive in Data explorer; checksum and schema are checked before saving.",
        )
    except OSError as error:
        return Check(
            False, "Official dataset", f"Cannot read the dataset: {error}. Check file permissions."
        )


def model_check(root=PROJECT_ROOT):
    """Load only the selected trusted local model and check fitted state/report consistency.

    Return the verified bundle alongside its status so callers use the same checked model.
    Never score events, train, activate models or consume evaluation protocols here.
    """
    try:
        import json

        from sklearn.utils.validation import check_is_fitted

        from src.data_loader import FEATURES
        from src.predict import load_model
        from src.registry import report_path
        from src.threshold_analysis import _run_id

        bundle = load_model(root=root)
        if not isinstance(bundle, dict) or bundle.get("features") != FEATURES:
            raise ValueError("The saved model does not declare the canonical 30-feature schema.")
        run = _run_id(bundle.get("run_id"))
        threshold = bundle.get("threshold")
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise ValueError("The saved threshold must be numeric.")
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("The saved threshold must be finite and between 0 and 1.")
        pipeline = bundle.get("pipeline")
        if not callable(getattr(pipeline, "predict_proba", None)):
            raise ValueError("The saved pipeline cannot produce classification scores.")
        check_is_fitted(pipeline)
        if (
            getattr(pipeline, "n_features_in_", None) != len(FEATURES)
            or list(getattr(pipeline, "feature_names_in_", [])) != FEATURES
            or list(getattr(pipeline, "classes_", [])) != [0, 1]
        ):
            raise ValueError(
                "The fitted pipeline's feature order or binary classes are incompatible."
            )
        report = json.loads(report_path(root).read_text(encoding="utf-8"))
        name = bundle.get("model_name")
        if (
            report.get("run_id") != run
            or report.get("selected_model") != name
            or report["validation"][name]["threshold"] != threshold
        ):
            raise ValueError("The selected model and saved report do not match.")
        return Check(
            True,
            "Prediction model",
            f"Trusted local {name} pipeline and report verified · run {run}.",
        ), bundle
    except Exception as error:
        return Check(
            False,
            "Prediction model",
            f"{type(error).__name__}: {error}\n"
            "For a new installation, run initial training below. For an existing run, restore its "
            "matching trusted model/report files and pinned environment; do not delete frozen results "
            "or load models from untrusted sources.",
        ), None

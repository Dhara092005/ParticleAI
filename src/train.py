"""Reproducible model comparison, training-only CV and isolated final testing."""

import argparse
import logging
import math
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from src.data_loader import FEATURES, load_data, validate_features
from src.evaluate import evaluate, normalised_weights, optimise_threshold
from src.preprocessing import encode_labels, make_pipeline, split_data
from src.utils import ROOT, configure_logging, settings, training_lock, write_json
from src.threshold_analysis import save_validation_snapshot

MODEL_NAMES = ["baseline", "logistic", "random_forest", "gradient_boosting", "xgboost"]


def dependency_versions() -> dict:
    """Record actual numerical library versions alongside measured results."""
    result = {}
    for package in [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "xgboost",
        "xgboost-cpu",
        "shap",
        "joblib",
    ]:
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            continue
    return result


def parameter_snapshot(estimator) -> dict:
    """Keep parameter sentinels such as XGBoost missing=NaN JSON-safe."""
    result = {}
    for key, value in estimator.get_params(deep=False).items():
        if isinstance(value, float) and not math.isfinite(value):
            value = repr(value)
        elif value is not None and not isinstance(value, (str, bool, int, float, list, dict)):
            value = repr(value)
        result[key] = value
    return result


def build_model(name: str, seed: int = 42, parameters: dict | None = None):
    """Construct an unfitted estimator with explicitly configured parameters."""
    factories = {
        "baseline": lambda: DummyClassifier(strategy="prior"),
        "logistic": lambda: LogisticRegression(max_iter=1500, random_state=seed),
        "random_forest": lambda: RandomForestClassifier(random_state=seed),
        "gradient_boosting": lambda: GradientBoostingClassifier(random_state=seed),
        "xgboost": lambda: XGBClassifier(
            random_state=seed, eval_metric="logloss", tree_method="hist"
        ),
    }
    if name not in factories:
        raise ValueError(f"Unknown model: {name}")
    estimator = factories[name]()
    estimator.set_params(**(parameters or {}))
    return make_pipeline(estimator, scale=name == "logistic")


def train_experiment(
    sample: int | None = 12000,
    names: list[str] | None = None,
    tune: bool = False,
    parameters: dict | None = None,
    progress=None,
    root=ROOT,
    seed: int = 42,
    development_only: bool = False,
    protected_event_ids: list[int] | None = None,
    checkpoint=None,
) -> dict:
    """Select on validation AUC, optimise validation AMS, test selected model once."""
    with training_lock(root):
        from src.protocols import reserved_ids
        from src.registry import active_run, register

        reserved = reserved_ids(root)
        excluded = set(protected_event_ids or []) | reserved
        if development_only or reserved:
            if development_only and not protected_event_ids:
                raise ValueError("Development experiments require protected evaluation event IDs.")
            frame, population = load_data(None, seed)
            population_counts = frame.Label.value_counts().to_dict()
            frame = frame.loc[~frame.EventId.isin(excluded)].copy()
            if sample is not None:
                if sample < 100 or sample > len(frame):
                    raise ValueError(
                        "Development sample must be between 100 and the unprotected pool size."
                    )
                if sample < len(frame):
                    frame, _ = train_test_split(
                        frame, train_size=sample, stratify=frame.Label, random_state=seed
                    )
        else:
            frame, population = load_data(sample, seed)
        # Obtain population class counts independently of sampled outcome metrics.
        if not development_only and not reserved:
            full, _ = load_data()
            population_counts = full.Label.value_counts().to_dict()
            del full
        train, validation, test = split_data(frame, seed)
        config = settings()
        params = parameters if parameters is not None else config["parameters"]
        comparison, fitted = {}, {}
        names = names or MODEL_NAMES
        for index, name in enumerate(names):
            if checkpoint:
                checkpoint()
            if progress:
                progress(index / len(names), f"Training {name}")
            start = time.perf_counter()
            pipeline = build_model(name, seed, params.get(name, {}))
            if tune and name != "baseline":
                grid = (
                    {"model__C": [0.1, 1, 10]}
                    if name == "logistic"
                    else {"model__max_depth": [3, 6]}
                )
                search = GridSearchCV(
                    pipeline,
                    grid,
                    scoring="roc_auc",
                    cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                    n_jobs=1,
                    error_score="raise",
                )
                search.fit(validate_features(train), encode_labels(train.Label))
                pipeline = search.best_estimator_
                cv = {"best_score": float(search.best_score_), "params": search.best_params_}
            else:
                pipeline.fit(validate_features(train), encode_labels(train.Label))
                cv = None
            duration = time.perf_counter() - start
            if checkpoint:
                checkpoint()
            logging.getLogger(__name__).info(
                "model_trained", extra={"model": name, "training_seconds": duration}
            )
            scores = pipeline.predict_proba(validate_features(validation))[:, 1]
            labels = encode_labels(validation.Label)
            weights = normalised_weights(validation, population_counts)
            threshold, _ = optimise_threshold(labels, scores, weights)
            metrics = evaluate(labels, scores, weights, threshold)
            metrics.update(training_seconds=duration, cross_validation=cv)
            comparison[name], fitted[name] = metrics, pipeline
        best = max(comparison, key=lambda name: comparison[name]["roc_auc"])
        pipeline = fitted[best]
        threshold = comparison[best]["threshold"]
        test_metrics = None
        if not development_only:
            test_scores = pipeline.predict_proba(validate_features(test))[:, 1]
            test_metrics = evaluate(
                encode_labels(test.Label),
                test_scores,
                normalised_weights(test, population_counts),
                threshold,
            )
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        report = {
            "run_id": run_id,
            "scope": "development_only" if development_only else "selected_model_final_evaluation",
            "protected_event_ids": sorted(excluded),
            "test_evaluated": not development_only,
            "promoted": not development_only and active_run(root) is None,
            "sample": len(frame),
            "population": population,
            "population_class_counts": population_counts,
            "seed": seed,
            "split_sizes": [len(train), len(validation), len(test)],
            "split_event_ids": {
                "train": train.EventId.tolist(),
                "validation": validation.EventId.tolist(),
                "test": test.EventId.tolist(),
            },
            "parameters": params,
            "tuning": tune,
            "python": platform.python_version(),
            "dependencies": dependency_versions(),
            "effective_parameters": {
                name: parameter_snapshot(model.named_steps["model"])
                for name, model in fitted.items()
            },
            "validation": comparison,
            "selected_model": best,
            "test": test_metrics,
            "weight_convention": "Weight * population_class_count / partition_class_count",
            "training_weighting": "unweighted; physical weights for AMS evaluation only",
        }
        # Save selected-model validation predictions for future diagnostics, independently
        # of final test results. No test row is scored by this operation.
        validation_scores = pipeline.predict_proba(validate_features(validation))[:, 1]
        if checkpoint:
            checkpoint()
        save_validation_snapshot(report, validation, validation_scores, population_counts, root)
        bundle = {
            "pipeline": pipeline,
            "threshold": threshold,
            "features": FEATURES,
            "model_name": best,
            "run_id": run_id,
            "seed": seed,
        }
        models = root / "models"
        models.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, models / f"{run_id}.joblib")
        if not development_only and active_run(root) is None:
            temporary = models / "best.tmp"
            joblib.dump(bundle, temporary)
            temporary.replace(models / "best.joblib")
        write_json(root / f"reports/metrics/{run_id}.json", report)
        if not development_only and active_run(root) is None:
            write_json(root / "reports/metrics/latest.json", report)
        if active_run(root):
            register(run_id, "training_engine", root)
        if progress:
            progress(1.0, "Training complete")
        return report


def main() -> None:
    """CLI development/full training entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=int, default=12000)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--seed", type=int, default=settings()["seed"])
    parser.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=MODEL_NAMES)
    args = parser.parse_args()
    configure_logging()
    from src.registry import report_path

    anchor_path = report_path()
    protected = None
    if anchor_path.exists():
        import json

        anchor = json.loads(anchor_path.read_text())
        protected = sorted(
            set(anchor["split_event_ids"]["validation"]) | set(anchor["split_event_ids"]["test"])
        )
    report = train_experiment(
        None if args.full else args.sample,
        args.models,
        args.tune,
        progress=lambda fraction, message: print(message, flush=True),
        seed=args.seed,
        development_only=protected is not None,
        protected_event_ids=protected,
    )
    if report["test"] is None:
        print(
            f"Saved development candidate {report['run_id']}; no final test assessment or activation."
        )
    else:
        print(
            f"Selected {report['selected_model']}; final test AUC={report['test']['roc_auc']:.4f}"
        )


if __name__ == "__main__":
    main()

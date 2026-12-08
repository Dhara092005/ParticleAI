"""Repeated inner model/threshold selection assessed on disjoint outer training splits."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data_loader import validate_features
from src.evaluate import evaluate, normalised_weights, optimise_threshold
from src.preprocessing import encode_labels
from src.train import build_model


def training_stability(
    train,
    population_counts,
    names=("baseline", "logistic"),
    repeats=5,
    sample=3000,
    seed=42,
    progress=None,
):
    if (
        type(repeats) is not int
        or not 3 <= repeats <= 20
        or type(sample) is not int
        or not 100 <= sample <= 5000
    ):
        raise ValueError("Use 3–20 repeats and 100–5,000 saved training events.")
    if (
        not names
        or len(set(names)) != len(names)
        or not set(names) <= {"baseline", "logistic", "random_forest"}
    ):
        raise ValueError("Choose unique baseline/logistic/random_forest families (at most three).")
    if type(seed) is not int or not 0 <= seed < 2**32 - 20:
        raise ValueError("Choose an integer seed in [0, 2**32-21].")
    frame = train.copy()
    if len(frame) > sample:
        frame, _ = train_test_split(
            frame, train_size=sample, stratify=frame.Label, random_state=seed
        )
    outcomes = []
    for repeat in range(repeats):
        if progress:
            progress(f"Stability repeat {repeat + 1}/{repeats}: partitioning saved training events")
        current_seed = seed + repeat
        development, assessment = train_test_split(
            frame, test_size=0.2, stratify=frame.Label, random_state=current_seed
        )
        fitting, inner = train_test_split(
            development, test_size=0.25, stratify=development.Label, random_state=current_seed
        )
        # Partition original events first; bootstrap only fitting rows to prevent duplicate leakage.
        assert not set(fitting.EventId) & set(inner.EventId) and not set(development.EventId) & set(
            assessment.EventId
        )
        rng = np.random.default_rng(current_seed)
        boot = pd.concat(
            [
                group.iloc[rng.choice(len(group), len(group), replace=True)]
                for _, group in fitting.groupby("Label")
            ]
        )
        candidates = []
        for name in names:
            if progress:
                progress(f"Stability repeat {repeat + 1}/{repeats}: fitting {name}")
            parameters = (
                {"n_estimators": 50, "max_depth": 6, "n_jobs": 1} if name == "random_forest" else {}
            )
            pipeline = build_model(name, current_seed, parameters)
            pipeline.fit(validate_features(boot), encode_labels(boot.Label))
            scores = pipeline.predict_proba(validate_features(inner))[:, 1]
            labels, weights = (
                encode_labels(inner.Label),
                normalised_weights(inner, population_counts),
            )
            threshold, _ = optimise_threshold(labels, scores, weights)
            metrics = evaluate(labels, scores, weights, threshold)
            candidates.append((metrics["roc_auc"], name, threshold, pipeline))
        _, selected, threshold, pipeline = max(candidates, key=lambda row: row[0])
        if progress:
            progress(f"Stability repeat {repeat + 1}/{repeats}: assessing disjoint outer events")
        outer_scores = pipeline.predict_proba(validate_features(assessment))[:, 1]
        metrics = evaluate(
            encode_labels(assessment.Label),
            outer_scores,
            normalised_weights(assessment, population_counts),
            threshold,
        )
        outcomes.append(
            {
                "repeat": repeat + 1,
                "seed": current_seed,
                "selected_model": selected,
                "threshold": threshold,
                **{key: metrics[key] for key in ["roc_auc", "precision", "recall", "f1", "ams"]},
                "fitting_unique_events": len(fitting),
                "inner_events": len(inner),
                "assessment_events": len(assessment),
            }
        )
    table = pd.DataFrame(outcomes)
    summary = [
        {
            "metric": key,
            "mean": float(table[key].mean()),
            "standard_deviation": float(table[key].std()),
            "empirical_2.5_percentile": float(table[key].quantile(0.025)),
            "empirical_97.5_percentile": float(table[key].quantile(0.975)),
        }
        for key in ["threshold", "roc_auc", "precision", "recall", "f1", "ams"]
    ]
    return {
        "scope": "saved_training_only_selection_stability",
        "seed": seed,
        "repeats": repeats,
        "sample": len(frame),
        "model_families": list(names),
        "outcomes": outcomes,
        "summary": summary,
        "selected_model_counts": table.selected_model.value_counts().to_dict(),
        "limitations": "Empirical variation ranges, not coverage-guaranteed confidence intervals. "
        "Repartitioning, fitting-row bootstrap, model selection and threshold search vary jointly. "
        "All source events are from saved training only; inner and outer splits are disjoint before resampling. "
        "Repeats overlap; prior model-family/hyperparameter knowledge is not removed. Small AMS tails remain fragile. "
        "No original validation/final test or reserved protocol events are evaluated; no model is promoted.",
    }

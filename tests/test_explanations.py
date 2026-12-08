"""Check explanations conserve model score on clearly synthetic test fixtures."""

import numpy as np

from src.data_loader import validate_features
from src.explainability import explain, permutation_ranking, shap_ranking
from src.preprocessing import encode_labels, split_data
from src.train import build_model


def test_shap_pipeline_and_permutation(synthetic_events):
    train, validation, _ = split_data(synthetic_events)
    pipeline = build_model("random_forest", parameters={"n_estimators": 5, "max_depth": 2})
    pipeline.fit(validate_features(train), encode_labels(train.Label))
    bundle = {"pipeline": pipeline, "threshold": 0.5}
    explanation = explain(bundle, train, validation, sample=2)
    scores = pipeline.predict_proba(validate_features(validation.head(2)))[:, 1]
    np.testing.assert_allclose(
        explanation.base_values + explanation.values.sum(axis=1), scores, atol=1e-6
    )
    assert len(shap_ranking(explanation)) == 30
    result = permutation_ranking(bundle, validation)
    assert len(result) == 30
    assert result.importance.notna().all()

"""Training, persistence, prediction and app integration on labeled test fixtures."""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_loader import FEATURES, validate_features
from src.predict import export_predictions, predict_batch, predict_event, read_uploaded_csv
from src.preprocessing import encode_labels, split_data
from src.train import MODEL_NAMES, build_model, train_experiment
from src.utils import training_lock


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_models_persistence_and_predictions(name, synthetic_events, tmp_path):
    train, _, test = split_data(synthetic_events)
    params = {} if name in ["baseline", "logistic"] else {"n_estimators": 5, "max_depth": 2}
    pipeline = build_model(name, parameters=params)
    pipeline.fit(validate_features(train), encode_labels(train.Label))
    bundle = {"pipeline": pipeline, "threshold": 0.5}
    path = tmp_path / "model.joblib"
    joblib.dump(bundle, path)
    bundle = joblib.load(path)
    result = predict_batch(test, bundle)
    assert result.signal_score.between(0, 1).all()
    first = predict_event(test.iloc[0].to_dict(), bundle)
    assert first["signal_score"] == pytest.approx(result.iloc[0].signal_score, abs=1e-12)
    changed = test.copy()
    changed["Weight"] = 1e9
    np.testing.assert_allclose(result.signal_score, predict_batch(changed, bundle).signal_score)
    with pytest.raises(ValueError):
        predict_batch(test.drop(columns=FEATURES[0]), bundle)
    with pytest.raises(ValueError):
        predict_batch(pd.DataFrame(columns=FEATURES), bundle)


def test_experiment_tracks_and_locks(synthetic_events, tmp_path, monkeypatch):
    monkeypatch.setattr("src.train.load_data", lambda *a, **k: (synthetic_events, 240))
    report = train_experiment(240, ["logistic", "baseline"], root=tmp_path, tune=True)
    assert report["selected_model"] in ["logistic", "baseline"]
    assert set(report["validation"]) == {"logistic", "baseline"}
    assert (tmp_path / "reports/metrics/latest.json").exists()
    assert (tmp_path / "models/best.joblib").exists()
    assert report["test"]["roc_auc"] >= 0
    with training_lock(tmp_path):
        with pytest.raises(RuntimeError):
            with training_lock(tmp_path):
                pytest.fail("Lock allowed simultaneous jobs")


def test_xgboost_experiment_json_sentinels(synthetic_events, tmp_path, monkeypatch):
    monkeypatch.setattr("src.train.load_data", lambda *a, **k: (synthetic_events, 240))
    report = train_experiment(
        240, ["xgboost"], root=tmp_path, parameters={"xgboost": {"n_estimators": 3, "max_depth": 2}}
    )
    assert report["effective_parameters"]["xgboost"]["missing"] == "nan"
    assert (tmp_path / "reports/metrics/latest.json").exists()


def test_app_home_smoke():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("app.py").run(timeout=30)
    assert not app.exception
    assert app.title[0].value == "ParticleAI"


def test_csv_upload_and_safe_export(synthetic_events):
    frame = synthetic_events.head(3).copy()
    frame["note"] = ["=1+1", "normal", "@SUM(A1)"]
    parsed = read_uploaded_csv(frame.to_csv(index=False).encode())
    assert len(parsed) == 3
    exported = pd.read_csv(__import__("io").StringIO(export_predictions(parsed)))
    assert exported.note.iloc[0] == "'=1+1"
    assert exported.note.iloc[2] == "'@SUM(A1)"
    assert parsed.note.iloc[0] == "=1+1"
    for invalid in [b"", b"x,x\n1,2", b"unknown\n1", frame.head(0).to_csv(index=False).encode()]:
        with pytest.raises(ValueError):
            read_uploaded_csv(invalid)

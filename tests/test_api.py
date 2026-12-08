"""HTTP request contract, resource bounds, authentication and shared inference semantics."""

import io
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from src.api import MAX_BYTES, api_dispatch, create_app
from src.data_loader import FEATURES, validate_features
from src.predict import predict_batch
from src.preprocessing import make_pipeline


@pytest.fixture
def api_fixture(synthetic_events):
    pipeline = make_pipeline(DummyClassifier()).fit(
        validate_features(synthetic_events), synthetic_events.Label.map({"b": 0, "s": 1})
    )
    bundle = {
        "pipeline": pipeline,
        "threshold": 0.5,
        "run_id": "synthetic_test",
        "model_name": "baseline",
    }
    events = synthetic_events[FEATURES].head(2).to_dict("records")
    events[0]["DER_mass_MMC"] = None
    return bundle, events


def test_api_matches_batch_without_echoing_features(api_fixture):
    bundle, events = api_fixture
    status, payload = api_dispatch(
        "POST",
        "/predict",
        {"content-type": "application/json"},
        json.dumps({"events": events}).encode(),
        bundle,
    )
    assert status == 200 and payload["run_id"] == "synthetic_test"
    expected = predict_batch(pd.DataFrame(events), bundle)
    np.testing.assert_allclose(
        [row["signal_score"] for row in payload["predictions"]], expected.signal_score
    )
    assert set(payload["predictions"][0]) == {"signal_score", "prediction", "threshold"}


@pytest.mark.parametrize(
    "mutation", ["missing", "metadata", "bool", "string", "jets", "empty", "too_many"]
)
def test_api_rejects_bad_schema(api_fixture, mutation):
    bundle, events = api_fixture
    if mutation == "missing":
        del events[0][FEATURES[0]]
    if mutation == "metadata":
        events[0]["Weight"] = 1
    if mutation == "bool":
        events[0][FEATURES[0]] = True
    if mutation == "string":
        events[0][FEATURES[0]] = "hello"
    if mutation == "jets":
        events[0]["PRI_jet_num"] = 7
    if mutation == "empty":
        events = []
    if mutation == "too_many":
        events = [{feature: 0 for feature in FEATURES}] * 1001
    status, _ = api_dispatch(
        "POST",
        "/predict",
        {"content-type": "application/json"},
        json.dumps({"events": events}).encode(),
        bundle,
    )
    assert status == 422


@pytest.mark.parametrize(
    "body", [b'{"events":[],"events":[]}', b'{"events":NaN}', b'{"events":Infinity}', b"bad"]
)
def test_api_bad_json(api_fixture, body):
    assert (
        api_dispatch(
            "POST", "/predict", {"content-type": "application/json"}, body, api_fixture[0]
        )[0]
        == 400
    )


def test_health_readiness_auth_and_limits(api_fixture):
    bundle, _ = api_fixture
    assert api_dispatch("GET", "/health", {}, b"", token="secret")[0] == 200
    assert api_dispatch("GET", "/ready", {}, b"")[0] == 503
    assert api_dispatch("GET", "/ready", {}, b"", bundle, "secret")[0] == 401
    assert (
        api_dispatch("GET", "/ready", {"authorization": "Bearer secret"}, b"", bundle, "secret")[0]
        == 200
    )
    assert api_dispatch("GET", "/schema", {}, b"")[1]["features"] == FEATURES
    assert api_dispatch("GET", "/model", {}, b"", bundle)[1]["threshold"] == 0.5
    assert api_dispatch("DELETE", "/model", {}, b"", bundle)[0] == 405
    assert api_dispatch("GET", "/unknown", {}, b"", bundle)[0] == 404
    assert api_dispatch("POST", "/predict", {}, b"", bundle)[0] == 415
    assert (
        api_dispatch(
            "POST", "/predict", {"content-type": "application/json"}, b"x" * (MAX_BYTES + 1), bundle
        )[0]
        == 413
    )


def test_wsgi_bounds_and_serialization(api_fixture):
    app = create_app(api_fixture[0])
    for length, expected in [("0", 411), ("-1", 413), (str(MAX_BYTES + 1), 413)]:
        response = []
        body = app(
            {
                "REQUEST_METHOD": "POST",
                "PATH_INFO": "/predict",
                "CONTENT_LENGTH": length,
                "wsgi.input": io.BytesIO(b""),
            },
            lambda status, headers: response.append((status, headers)),
        )
        assert response[0][0].startswith(str(expected))
        assert json.loads(b"".join(body))["error"]
        assert ("Cache-Control", "no-store") in response[0][1]

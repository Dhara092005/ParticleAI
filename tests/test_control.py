"""Lifecycle, one-use evaluation and access checks on synthetic fixtures only."""

import io
import json

import pandas as pd
import pytest

from src.api import create_app
from src.control_store import audit_log, transaction
from src.jobs import submit, cancel, jobs, worker, process_alive
from src.predict import load_model
from src.protocols import create_protocol, evaluate_once, list_protocols, reserved_ids
from src.registry import (
    adopt_current,
    active_run,
    review,
    activate,
    rollback,
    verify_registered,
)
from src.security import (
    create_user,
    authenticate,
    current_principal,
    require,
    issue_token,
    token_principal,
    revoke_token,
    change_access,
)
from src.stability import training_stability
from src.systematics import evaluate_variation
from src.threshold_analysis import load_validation_snapshot
from src.train import train_experiment


@pytest.fixture
def synthetic_registry(synthetic_events, monkeypatch, tmp_path):
    monkeypatch.setattr(
        "src.train.load_data", lambda *args: (synthetic_events.copy(), len(synthetic_events))
    )
    report = train_experiment(240, ["logistic"], root=tmp_path)
    adopt_current(root=tmp_path)
    return report, synthetic_events, tmp_path


def test_model_cards_review_activation_rollback_and_integrity(synthetic_registry, monkeypatch):
    original, frame, root = synthetic_registry
    best = (root / "models/best.joblib").read_bytes()
    latest = (root / "reports/metrics/latest.json").read_bytes()
    candidate = train_experiment(
        200, ["baseline"], root=root, development_only=True, protected_event_ids=[0, 1]
    )
    run = candidate["run_id"]
    assert active_run(root) == original["run_id"]
    with pytest.raises(ValueError, match="reviewed"):
        activate(run, root=root, rationale="This activation reason is long enough.")
    review(run, "Synthetic fixture review for controlled activation.", root=root)
    activate(run, root=root, rationale="Synthetic fixture activation to verify pointer behavior.")
    assert load_model(root=root)["run_id"] == run
    rollback(root=root, rationale="Restore original synthetic model after lifecycle check.")
    assert active_run(root) == original["run_id"]
    assert (root / "models/best.joblib").read_bytes() == best
    assert (root / "reports/metrics/latest.json").read_bytes() == latest
    (root / f"models/{run}.joblib").write_bytes(b"tampered synthetic marker")
    with pytest.raises(ValueError, match="digest"):
        verify_registered(run, root)
    history = audit_log(root)
    assert any(row["action"] == "model_activated" for row in history)
    with transaction(root) as connection:
        connection.execute("UPDATE audit SET details='{}' WHERE seq=1")
    with pytest.raises(ValueError, match="integrity"):
        audit_log(root)


def test_live_api_follows_registry_pointer_and_development_view_has_no_fake_final_test(
    synthetic_registry, monkeypatch
):
    report, frame, root = synthetic_registry
    candidate = train_experiment(
        200, ["baseline"], root=root, development_only=True, protected_event_ids=[0, 1]
    )
    app = create_app(root=root, model_provider=lambda: load_model(root=root))

    def model_id():
        response = []
        body = app(
            {"REQUEST_METHOD": "GET", "PATH_INFO": "/model", "wsgi.input": io.BytesIO(b"")},
            lambda status, headers: response.append(status),
        )
        assert response[0].startswith("200")
        return json.loads(b"".join(body))["run_id"]

    assert model_id() == report["run_id"]
    review(candidate["run_id"], "Synthetic candidate reviewed for live API regression.", root=root)
    activate(
        candidate["run_id"],
        root=root,
        rationale="Synthetic activation verifies live provider behavior.",
    )
    assert model_id() == candidate["run_id"]
    from streamlit.testing.v1 import AppTest

    monkeypatch.setattr(
        "src.registry.report_path", lambda: root / f"reports/metrics/{candidate['run_id']}.json"
    )
    ui = AppTest.from_file("app.py", default_timeout=60).run()
    ui.sidebar.radio[0].set_value("Model Performance").run()
    assert not ui.error and not ui.exception
    assert any("no final test assessment" in message.value for message in ui.info)
    rollback(root=root, rationale="Synthetic rollback restores earlier live API selection.")
    assert model_id() == report["run_id"]


def test_worker_recovery_preserves_interrupted_history_without_retraining(
    synthetic_registry, monkeypatch
):
    report, frame, root = synthetic_registry
    principal = current_principal(root=root)
    identifier = submit(
        "development",
        {"anchor_run_id": report["run_id"], "sizes": [100], "seeds": [42], "models": ["baseline"]},
        principal,
        root,
        launch=False,
    )
    with transaction(root) as connection:
        connection.execute("UPDATE jobs SET status='running' WHERE id=?", (identifier,))
        connection.execute("INSERT INTO leases VALUES('worker','dead',999999,0)")
    (root / "models/.training.lock").write_text("999999")
    monkeypatch.setattr("src.jobs.process_alive", lambda pid: False)
    worker(root, once=True)
    assert jobs(root)[0]["status"] == "interrupted"
    assert not (root / "models/.training.lock").exists()


def test_cli_existing_project_defaults_to_protected_development(synthetic_registry, monkeypatch):
    report, frame, root = synthetic_registry
    observed = {}

    def fake_training(*args, **kwargs):
        observed.update(kwargs)
        return {"run_id": "synthetic_cli_result", "selected_model": "baseline", "test": None}

    monkeypatch.setattr("src.registry.report_path", lambda: root / "reports/metrics/latest.json")
    monkeypatch.setattr("src.train.train_experiment", fake_training)
    monkeypatch.setattr("sys.argv", ["train", "--sample", "100", "--models", "baseline"])
    from src.train import main

    main()
    assert observed["development_only"] is True
    assert set(observed["protected_event_ids"]) == set(
        report["split_event_ids"]["validation"]
    ) | set(report["split_event_ids"]["test"])


def test_protocol_reservation_one_use_and_training_exclusion(synthetic_registry, monkeypatch):
    report, original, root = synthetic_registry
    extra = original.copy()
    extra.EventId += 240
    full = pd.concat([original, extra], ignore_index=True)
    source = root / "source.csv"
    full.to_csv(source, index=False)
    identifier = create_protocol(
        report["run_id"],
        20,
        42,
        0.5,
        "Synthetic predeclared evaluation protocol fixture.",
        True,
        root=root,
        path=source,
    )
    reserved = reserved_ids(root)
    assert len(reserved) == 20 and not reserved & set(original.EventId)
    monkeypatch.setattr("src.train.load_data", lambda *args: (full.copy(), len(full)))
    candidate = train_experiment(
        200, ["baseline"], root=root, development_only=True, protected_event_ids=[0, 1]
    )
    assert all(not set(ids) & reserved for ids in candidate["split_event_ids"].values())
    result = evaluate_once(identifier, root=root, path=source)
    assert result["candidate_run_id"] == report["run_id"]
    assert list_protocols(root)[0]["status"] == "complete"
    with pytest.raises(ValueError, match="unused"):
        evaluate_once(identifier, root=root, path=source)
    assert reserved_ids(root) == reserved


def test_protocol_rejects_unattested_history_and_consumes_failures(synthetic_registry):
    report, frame, root = synthetic_registry
    extra = frame.copy()
    extra.EventId += 240
    source = root / "source.csv"
    pd.concat([frame, extra]).to_csv(source, index=False)
    with pytest.raises(ValueError, match="Attest"):
        create_protocol(
            report["run_id"],
            20,
            42,
            0.5,
            "Incomplete history cannot be certified by software.",
            False,
            root=root,
            path=source,
        )
    identifier = create_protocol(
        report["run_id"],
        20,
        42,
        0.5,
        "Synthetic immutable-source protocol fixture.",
        True,
        root=root,
        path=source,
    )
    with source.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="digest"):
        evaluate_once(identifier, root=root, path=source)
    assert list_protocols(root)[0]["status"] == "failed_consumed"
    with pytest.raises(ValueError):
        evaluate_once(identifier, root=root, path=source)


def test_accounts_roles_lockouts_tokens_and_no_plaintext_secrets(tmp_path, monkeypatch):
    password = "Synthetic-password-123"
    create_user("admin", password, "admin", root=tmp_path)
    admin = authenticate("admin", password, tmp_path)
    create_user("viewer", "Another-test-password-123", "viewer", admin, tmp_path)
    viewer = current_principal("viewer", tmp_path)
    with pytest.raises(PermissionError):
        require(viewer, "train")
    with pytest.raises(ValueError, match="administrator"):
        change_access("admin", "viewer", False, admin, tmp_path)
    identifier, token = issue_token("viewer", 1, admin, tmp_path)
    assert token_principal(token, tmp_path)["role"] == "viewer"
    assert token_principal("invalid", tmp_path) is None
    with pytest.raises(PermissionError):
        issue_token("viewer", 1, viewer, tmp_path)
    revoke_token(identifier, admin, tmp_path)
    assert token_principal(token, tmp_path) is None
    raw = (tmp_path / ".state/control.sqlite3").read_bytes()
    assert password.encode() not in raw and token.encode() not in raw
    for _ in range(5):
        assert authenticate("viewer", "wrong password", tmp_path) is None
    assert authenticate("viewer", "Another-test-password-123", tmp_path) is None
    import time

    future = time.time() + 601
    monkeypatch.setattr("src.security.time.time", lambda: future)
    assert authenticate("viewer", "Another-test-password-123", tmp_path)
    history = audit_log(tmp_path)
    assert not any(token in row["details"] or password in row["details"] for row in history)


def test_scoped_api_token_replaces_legacy_bearer_once_accounts_exist(tmp_path):
    create_user("admin", "Synthetic-password-123", "admin", root=tmp_path)
    admin = authenticate("admin", "Synthetic-password-123", tmp_path)
    identifier, token = issue_token("admin", 1, admin, tmp_path)
    app = create_app(token="legacy", root=tmp_path)

    def request(bearer):
        response = []
        body = app(
            {
                "REQUEST_METHOD": "GET",
                "PATH_INFO": "/schema",
                "HTTP_AUTHORIZATION": f"Bearer {bearer}",
                "wsgi.input": io.BytesIO(b""),
            },
            lambda status, headers: response.append(status),
        )
        json.loads(b"".join(body))
        return response[0]

    assert request("legacy").startswith("401")
    assert request(token).startswith("200")
    revoke_token(identifier, admin, tmp_path)
    assert request(token).startswith("401")


def test_durable_jobs_complete_cancel_fail_and_permission_boundaries(
    synthetic_registry, monkeypatch
):
    report, frame, root = synthetic_registry
    principal = current_principal(root=root)
    config = {
        "anchor_run_id": report["run_id"],
        "sizes": [100],
        "seeds": [42],
        "models": ["baseline"],
    }
    submit("development", config, principal, root, launch=False)
    worker(root, once=True)
    assert jobs(root)[0]["status"] == "complete"
    assert json.loads(jobs(root)[0]["result"])["promoted"] is False
    queued = submit("development", config, principal, root, launch=False)
    cancel(queued, principal, root)
    assert jobs(root)[0]["status"] == "cancelled"
    failed = submit("development", {**config, "models": ["unknown"]}, principal, root, launch=False)
    worker(root, once=True)
    assert next(row for row in jobs(root) if row["id"] == failed)["status"] == "failed"
    with pytest.raises(PermissionError):
        submit("development", config, {"name": "viewer", "role": "viewer"}, root, launch=False)
    assert process_alive(__import__("os").getpid())
    assert active_run(root) == report["run_id"]


def test_worker_cancel_checkpoint_never_promotes(synthetic_registry, monkeypatch):
    report, frame, root = synthetic_registry
    principal = current_principal(root=root)
    identifier = submit(
        "development",
        {"anchor_run_id": report["run_id"], "sizes": [100], "seeds": [42], "models": ["baseline"]},
        principal,
        root,
        launch=False,
    )
    original_fit = __import__("src.train", fromlist=["build_model"]).build_model

    def cancelling_model(*args, **kwargs):
        cancel(identifier, principal, root)
        return original_fit(*args, **kwargs)

    monkeypatch.setattr("src.train.build_model", cancelling_model)
    worker(root, once=True)
    assert jobs(root)[0]["status"] == "cancelled"
    assert active_run(root) == report["run_id"]


def test_selection_stability_reproducibility_and_disjoint_outer_inference(
    synthetic_events, monkeypatch
):
    seen = []
    original = __import__("src.stability", fromlist=["build_model"]).build_model

    def spy(name, *args):
        pipeline = original(name, *args)
        fit = pipeline.fit
        predict = pipeline.predict_proba
        fitted_ids = set()

        def fit_spy(x, y):
            fitted_ids.update(x.index)
            return fit(x, y)

        def predict_spy(x):
            assert not fitted_ids & set(x.index)
            seen.append(set(x.index))
            return predict(x)

        pipeline.fit = fit_spy
        pipeline.predict_proba = predict_spy
        return pipeline

    monkeypatch.setattr("src.stability.build_model", spy)
    counts = synthetic_events.Label.value_counts().to_dict()
    first = training_stability(synthetic_events, counts, names=["baseline"], repeats=3, sample=200)
    assert first == training_stability(
        synthetic_events, counts, names=["baseline"], repeats=3, sample=200
    )
    assert len(first["outcomes"]) == 3 and seen
    assert first["scope"] == "saved_training_only_selection_stability"
    with pytest.raises(ValueError):
        training_stability(synthetic_events, counts, repeats=2)


def test_supplied_variation_exact_alignment_identity_weights_and_rejection(synthetic_registry):
    report, frame, root = synthetic_registry
    rows, _ = load_validation_snapshot(report, root)
    events = frame.set_index("EventId").loc[rows.EventId].reset_index()
    from src.data_loader import FEATURES

    variation = events[["EventId", *FEATURES, "Weight"]].iloc[::-1]
    bundle = load_model(root=root)
    result = evaluate_variation(
        variation.to_csv(index=False).encode(),
        rows,
        bundle,
        "Synthetic test reference",
        "Synthetic identity variation validates paired event alignment.",
    )
    assert result["mean_absolute_score_change"] == pytest.approx(0, abs=1e-12)
    assert result["baseline"]["ams"] == pytest.approx(result["variation"]["ams"])
    altered = variation.copy()
    altered.Weight *= 2
    result = evaluate_variation(
        altered.to_csv(index=False).encode(),
        rows,
        bundle,
        "Synthetic test reference",
        "Synthetic weight scaling validates class inclusion factors.",
    )
    assert result["variation"]["signal_yield"] == pytest.approx(
        result["baseline"]["signal_yield"] * 2
    )
    altered.loc[altered.index[0], "EventId"] = 999999
    with pytest.raises(ValueError, match="exact validation"):
        evaluate_variation(
            altered.to_csv(index=False).encode(),
            rows,
            bundle,
            "Synthetic test reference",
            "Synthetic ID injection must be refused before scoring.",
        )

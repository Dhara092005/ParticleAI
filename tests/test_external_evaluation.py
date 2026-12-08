"""Explicitly synthetic fixtures for frozen external assessment safeguards."""

import json

import numpy as np
import pytest

from src.data_loader import FEATURES
from src.external_evaluation import (
    candidate_threshold_plan,
    freeze_external,
    stage_external,
    admit_external,
    consume_external,
    list_external,
    parse_external,
    feature_fingerprints,
)
from src.external_ui import external_html
from src.jobs import submit, worker, jobs
from src.registry import adopt_current, active_run
from src.security import current_principal
from src.train import train_experiment


@pytest.fixture
def external_fixture(synthetic_events, monkeypatch, tmp_path):
    monkeypatch.setattr(
        "src.train.load_data", lambda *args: (synthetic_events.copy(), len(synthetic_events))
    )
    report = train_experiment(240, ["baseline"], root=tmp_path)
    adopt_current(root=tmp_path)
    reference = tmp_path / "reference.csv"
    synthetic_events.to_csv(reference, index=False)
    external = synthetic_events.head(40)[["EventId", "Label", *FEATURES]].copy()
    external.DER_mass_vis += 10  # Deliberately artificial, separated non-physics fixture.
    return report, synthetic_events, external, reference, tmp_path


def freeze(fixture):
    report, _, _, _, root = fixture
    return freeze_external(
        report["run_id"],
        "Synthetic fixture citation <script>bad()</script>",
        "test-v1",
        "Synthetic protocol tests; these rows are not scientific evidence.",
        0.8,
        42,
        {"unused_for_development": True, "compatible_labels_and_units": True},
        root=root,
    )


def test_frozen_candidate_external_one_use_report_and_original_artifacts(external_fixture):
    report, original, external, reference, root = external_fixture
    files = [root / "models/best.joblib", root / "reports/metrics/latest.json"]
    before = [path.read_bytes() for path in files]
    identifier = freeze(external_fixture)
    stage_external(identifier, external.to_csv(index=False).encode(), root=root)
    assert list_external(root)[0]["status"] == "staged"
    admit_external(identifier, root=root, reference_path=reference)
    result = consume_external(identifier, root=root, reference_path=reference)
    assert result["candidate_run_id"] == report["run_id"]
    assert result["metrics"]["roc_auc"] == 0.5  # Fixed-prior synthetic classifier.
    assert result["primary_acceptance_met"] is False
    assert "ams" not in result["metrics"] and "signal_yield" not in result["metrics"]
    assert result["overlap_screen"]["independence_certified"] is False
    assert "feature_hashes" not in json.dumps(result) and "EventId" not in json.dumps(result)
    assert result["bootstrap_replicates"] == 1000
    html = external_html(result)
    assert "<script>bad()</script>" not in html and "&lt;script&gt;" in html
    assert [path.read_bytes() for path in files] == before
    assert active_run(root) == report["run_id"]
    with pytest.raises(ValueError, match="unconsumed"):
        consume_external(identifier, root=root, reference_path=reference)
    with pytest.raises(ValueError, match="replacement"):
        stage_external(identifier, external.to_csv(index=False).encode(), root=root)


def test_recall_protocol_scores_frozen_override_without_changing_model(external_fixture):
    import joblib
    from sklearn.metrics import confusion_matrix
    from src.data_loader import validate_features

    _, _, external, reference, root = external_fixture
    report = train_experiment(240, ["logistic"], root=root)
    run = report["run_id"]
    model_path = root / f"models/{run}.joblib"
    before = model_path.read_bytes()
    active = active_run(root)
    selection = candidate_threshold_plan(run, "validation_recall", 0.8, root)
    assert selection["validation_metrics"]["recall"] >= 0.8
    assert selection["threshold"] != selection["saved_model_threshold"]
    identifier = freeze_external(
        run,
        "Synthetic recall protocol citation",
        "v1",
        "Synthetic recall selection test; not scientific evidence.",
        0.8,
        42,
        {"unused_for_development": True, "compatible_labels_and_units": True},
        root=root,
        objective="validation_recall",
        recall_target=0.8,
    )
    stage_external(identifier, external.to_csv(index=False).encode(), root=root)
    admit_external(identifier, root=root, reference_path=reference)
    bundle = joblib.load(model_path)
    scores = bundle["pipeline"].predict_proba(validate_features(external))[:, 1]
    expected = confusion_matrix(
        external.Label.map({"b": 0, "s": 1}), scores >= selection["threshold"], labels=[0, 1]
    ).tolist()
    result = consume_external(identifier, root=root, reference_path=reference)
    assert result["metrics"]["confusion_matrix"] == expected
    assert result["threshold_selection"] == selection
    assert result["threshold"] == selection["threshold"]
    assert model_path.read_bytes() == before and active_run(root) == active


@pytest.mark.parametrize("tamper", ["threshold", "selection", "snapshot"])
def test_frozen_threshold_provenance_tampering_fails_consumed(external_fixture, tamper):
    from src.control_store import transaction

    report, _, external, reference, root = external_fixture
    identifier = freeze(external_fixture)
    stage_external(identifier, external.to_csv(index=False).encode(), root=root)
    admit_external(identifier, root=root, reference_path=reference)
    if tamper == "snapshot":
        path = root / f"reports/validation/{report['run_id']}.csv"
        path.write_bytes(path.read_bytes() + b"\n")
    else:
        with transaction(root) as c:
            row = c.execute(
                "SELECT document FROM external_evaluations WHERE id=?", (identifier,)
            ).fetchone()
            document = json.loads(row["document"])
            if tamper == "threshold":
                document["threshold"] = 0.123456
            else:
                document["threshold_selection"]["validation_snapshot_sha256"] = "0" * 64
            c.execute(
                "UPDATE external_evaluations SET document=? WHERE id=?",
                (json.dumps(document), identifier),
            )
    with pytest.raises(ValueError, match="selection changed|integrity"):
        consume_external(identifier, root=root, reference_path=reference)
    assert list_external(root)[0]["status"] == "failed_consumed"


def test_legacy_saved_threshold_protocol_remains_supported(external_fixture):
    from src.control_store import transaction

    _, _, external, reference, root = external_fixture
    identifier = freeze(external_fixture)
    with transaction(root) as c:
        row = c.execute(
            "SELECT document FROM external_evaluations WHERE id=?", (identifier,)
        ).fetchone()
        document = json.loads(row["document"])
        document["method_version"] = 1
        document.pop("threshold_selection")
        c.execute(
            "UPDATE external_evaluations SET document=? WHERE id=?",
            (json.dumps(document), identifier),
        )
    stage_external(identifier, external.to_csv(index=False).encode(), root=root)
    admit_external(identifier, root=root, reference_path=reference)
    assert consume_external(identifier, root=root, reference_path=reference)["method_version"] == 1


@pytest.mark.parametrize(
    "objective,target",
    [
        ("unknown", None),
        ("saved_ams", 0.8),
        ("validation_recall", None),
        ("validation_recall", 0.7),
    ],
)
def test_candidate_threshold_rejects_unsupported_objectives(external_fixture, objective, target):
    report, _, _, _, root = external_fixture
    with pytest.raises(ValueError, match="Choose saved_ams"):
        candidate_threshold_plan(report["run_id"], objective, target, root)


def test_original_source_overlap_rejected_even_when_local_ids_and_labels_change(external_fixture):
    report, original, external, reference, root = external_fixture
    identifier = freeze(external_fixture)
    incoming = original.head(40)[["EventId", "Label", *FEATURES]].copy()
    incoming.EventId += 100000
    incoming.Label = incoming.Label.map({"b": "s", "s": "b"})
    stage_external(identifier, incoming.to_csv(index=False).encode(), root=root)
    with pytest.raises(ValueError, match="Overlap screening rejected"):
        admit_external(identifier, root=root, reference_path=reference)
    assert list_external(root)[0]["status"] == "admission_rejected"
    # A rejected input can be corrected without changing the frozen candidate/objective.
    stage_external(identifier, external.to_csv(index=False).encode(), root=root)
    admit_external(identifier, root=root, reference_path=reference)


def test_reused_admitted_external_events_are_not_a_fresh_holdout(external_fixture):
    report, original, external, reference, root = external_fixture
    first = freeze(external_fixture)
    stage_external(first, external.to_csv(index=False).encode(), root=root)
    admit_external(first, root=root, reference_path=reference)
    second = freeze_external(
        report["run_id"],
        "Different synthetic citation",
        "v2",
        "A different citation does not make reused synthetic events independent.",
        0.8,
        99,
        {"unused_for_development": True, "compatible_labels_and_units": True},
        root=root,
    )
    reordered = external.iloc[::-1].copy()
    reordered.EventId += 999
    stage_external(second, reordered.to_csv(index=False).encode(), root=root)
    with pytest.raises(ValueError, match="Overlap screening rejected"):
        admit_external(second, root=root, reference_path=reference)


@pytest.mark.parametrize("which", ["dataset", "model", "reference"])
def test_digest_changes_fail_consumed_and_cannot_retry(external_fixture, which):
    report, original, external, reference, root = external_fixture
    identifier = freeze(external_fixture)
    stage_external(identifier, external.to_csv(index=False).encode(), root=root)
    admit_external(identifier, root=root, reference_path=reference)
    path = {
        "dataset": root / ".evaluation_data" / f"{identifier}.csv",
        "model": root / f"models/{report['run_id']}.joblib",
        "reference": reference,
    }[which]
    with path.open("ab") as stream:
        stream.write(b"\n")
    with pytest.raises(ValueError, match="digest|reference changed"):
        consume_external(identifier, root=root, reference_path=reference)
    assert list_external(root)[0]["status"] == "failed_consumed"
    with pytest.raises(ValueError):
        consume_external(identifier, root=root, reference_path=reference)


def test_canonical_fingerprints_normalize_missing_roundoff_and_signed_zero(external_fixture):
    _, _, frame, _, _ = external_fixture
    first = frame.head(1).copy()
    second = first.copy()
    first["DER_mass_MMC"], second["DER_mass_MMC"] = -999.0, np.nan
    first["PRI_tau_phi"], second["PRI_tau_phi"] = 0.0, -0.0
    second["DER_mass_vis"] += 1e-14
    assert feature_fingerprints(first) == feature_fingerprints(second)
    second["DER_mass_vis"] += 0.1
    assert feature_fingerprints(first) != feature_fingerprints(second)


@pytest.mark.parametrize(
    "mutation",
    [
        "metadata",
        "duplicate_header",
        "duplicate_ids",
        "single_class",
        "bad_label",
        "bad_jet",
        "infinity",
        "too_small",
    ],
)
def test_external_csv_schema_rejection(external_fixture, mutation):
    _, _, frame, _, _ = external_fixture
    frame = frame.copy()
    if mutation == "metadata":
        frame["Weight"] = 1.0
    if mutation == "duplicate_ids":
        frame["EventId"] = 1
    if mutation == "single_class":
        frame["Label"] = "s"
    if mutation == "bad_label":
        frame.loc[frame.index[0], "Label"] = "unknown"
    if mutation == "bad_jet":
        frame["PRI_jet_num"] = 8
    if mutation == "infinity":
        frame["PRI_tau_pt"] = np.inf
    if mutation == "too_small":
        frame = frame.head(10)
    payload = frame.to_csv(index=False).encode()
    if mutation == "duplicate_header":
        payload = b"EventId,EventId\n1,2"
    with pytest.raises(ValueError):
        parse_external(payload)


def test_attestations_freeze_before_upload_and_duplicate_features(external_fixture):
    report, _, frame, _, root = external_fixture
    with pytest.raises(ValueError, match="Attest"):
        freeze_external(
            report["run_id"],
            "Synthetic citation",
            "v1",
            "A sufficiently long synthetic scientific rationale.",
            0.8,
            42,
            {"unused_for_development": False, "compatible_labels_and_units": True},
            root=root,
        )
    identifier = freeze(external_fixture)
    with pytest.raises(ValueError, match="already"):
        freeze(external_fixture)
    duplicate = frame.copy()
    duplicate[FEATURES] = frame[FEATURES].iloc[0].to_numpy()
    with pytest.raises(ValueError, match="identical feature"):
        stage_external(identifier, duplicate.to_csv(index=False).encode(), root=root)


def test_external_worker_permissions_and_state_bindings(external_fixture, monkeypatch):
    report, _, frame, reference, root = external_fixture
    identifier = freeze(external_fixture)
    stage_external(identifier, frame.to_csv(index=False).encode(), root=root)
    principal = current_principal(root=root)
    config = {"anchor_run_id": report["run_id"], "external_id": identifier}
    with pytest.raises(PermissionError):
        submit(
            "external_evaluation",
            config,
            {"name": "scientist", "role": "scientist"},
            root,
            launch=False,
        )
    original = admit_external
    monkeypatch.setattr(
        "src.external_evaluation.admit_external",
        lambda protocol, actor, job_root, progress=None: original(
            protocol, actor, job_root, reference_path=reference, progress=progress
        ),
    )
    submit("external_admission", config, principal, root, launch=False)
    worker(root, once=True)
    assert jobs(root)[0]["status"] == "complete"
    assert list_external(root)[0]["status"] == "ready"
    original_consume = consume_external
    monkeypatch.setattr(
        "src.external_evaluation.consume_external",
        lambda protocol, actor, job_root, progress=None: original_consume(
            protocol, actor, job_root, progress=progress, reference_path=reference
        ),
    )
    submit("external_evaluation", config, principal, root, launch=False)
    worker(root, once=True)
    assert jobs(root)[0]["status"] == "complete"
    assert list_external(root)[0]["status"] == "complete"


def test_external_provider_missing_source_fails_closed(external_fixture):
    _, _, frame, reference, root = external_fixture
    identifier = freeze(external_fixture)
    stage_external(identifier, frame.to_csv(index=False).encode(), root=root)
    with pytest.raises(FileNotFoundError):
        admit_external(identifier, root=root, reference_path=root / "missing.csv")


def test_external_protocol_form_freezes_before_upload_on_isolated_state(
    external_fixture, monkeypatch
):
    _, _, _, _, root = external_fixture
    from streamlit.testing.v1 import AppTest
    from src.registry import list_models

    original_freeze = freeze_external
    original_plan = candidate_threshold_plan
    monkeypatch.setattr(
        "src.external_ui.candidate_threshold_plan",
        lambda *args: original_plan(*args, root=root),
    )
    monkeypatch.setattr("src.external_ui.list_models", lambda: list_models(root))
    monkeypatch.setattr("src.external_ui.list_external", lambda: list_external(root))
    monkeypatch.setattr("src.external_ui.active_run", lambda: active_run(root))
    monkeypatch.setattr(
        "src.external_ui.freeze_external",
        lambda *args, **kwargs: original_freeze(*args, root=root, **kwargs),
    )
    app = AppTest.from_string(
        "from src.external_ui import render_external\n"
        "render_external({'name': 'local_owner', 'role': 'admin', 'mode': 'local_owner_setup'})",
        default_timeout=90,
    ).run()
    assert not app.exception and not app.error
    next(
        widget for widget in app.selectbox if widget.label == "External threshold objective"
    ).set_value("Validation recall ≥80%").run()
    assert not app.exception and not app.error
    assert not list_external(root)  # Reviewing choices never freezes a protocol.
    next(
        widget
        for widget in app.text_input
        if widget.label == "External dataset citation or source reference"
    ).set_value("Synthetic isolated UI test citation")
    next(
        widget for widget in app.text_input if widget.label == "External dataset version"
    ).set_value("test-v1")
    next(
        widget
        for widget in app.text_area
        if widget.label == "External scientific objective and rationale"
    ).set_value("Synthetic UI fixture; freeze protocol before any file upload.")
    for label in [
        "I attest this dataset was not used for model development, threshold selection or calibration",
        "I attest feature units and s/b label definitions match this classifier",
    ]:
        next(widget for widget in app.checkbox if widget.label == label).set_value(True)
    next(
        widget for widget in app.button if widget.label == "Freeze external protocol"
    ).click().run()
    assert not app.exception and not app.error
    assert list_external(root)[0]["status"] == "frozen"
    assert list_external(root)[0].get("rows") is None
    assert list_external(root)[0]["threshold_selection"]["target_recall"] == 0.8

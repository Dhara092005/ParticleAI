"""Hosted original-dashboard boundaries on synthetic software fixtures only."""

import hashlib
import json
import zipfile

import pandas as pd
import pytest

from scripts.build_dashboard_runtime import build_runtime
from src.hosted_runtime import restore_runtime, streaming_sample
from src.security import create_user, current_principal, require
from src.train import train_experiment


@pytest.fixture
def dashboard_package(tmp_path, synthetic_events, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    monkeypatch.setattr("src.train.load_data", lambda *a, **k: (synthetic_events.copy(), 240))
    train_experiment(240, ["baseline"], root=source)
    csv = source / "synthetic-test-only.csv"
    synthetic_events.to_csv(csv, index=False)
    archive = tmp_path / "runtime.zip"
    manifest = build_runtime(archive, source, csv)
    return archive, manifest


def test_runtime_restores_exact_scientific_files_without_private_state(dashboard_package, tmp_path):
    archive, manifest = dashboard_package
    target = tmp_path / "target"
    target.mkdir()
    restore_runtime(archive, manifest, target)
    assert not (target / ".state").exists()
    assert not list(target.rglob("*.sqlite3"))
    for name, info in manifest["files"].items():
        assert hashlib.sha256((target / name).read_bytes()).hexdigest() == info["sha256"]
    report = json.loads((target / "reports/metrics/latest.json").read_text())
    assert report["run_id"] == manifest["run_id"]


@pytest.mark.parametrize("problem", ["archive_digest", "member_digest", "private_member"])
def test_invalid_dashboard_packages_write_no_destination_files(
    dashboard_package, tmp_path, problem
):
    archive, manifest = dashboard_package
    target = tmp_path / "target"
    target.mkdir()
    if problem == "archive_digest":
        archive.write_bytes(archive.read_bytes() + b"tampering")
    elif problem == "member_digest":
        manifest["files"]["models/best.joblib"]["sha256"] = "0" * 64
    else:
        with zipfile.ZipFile(archive, "a") as output:
            output.writestr(".state/control.sqlite3", "private state must never be shipped")
        manifest["sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        manifest["bytes"] = archive.stat().st_size
    with pytest.raises(ValueError):
        restore_runtime(archive, manifest, target)
    assert list(target.iterdir()) == []


def test_public_host_never_grants_local_owner_or_account_bootstrap(tmp_path, monkeypatch):
    monkeypatch.setenv("PARTICLEAI_PUBLIC_READONLY", "1")
    visitor = current_principal("anything", tmp_path)
    assert visitor["role"] == "viewer" and visitor["mode"] == "public_readonly"
    for permission in ("train", "manage", "protocol", "study"):
        with pytest.raises(PermissionError):
            require({"name": "forged", "role": "admin"}, permission)
    require(visitor, "predict")
    with pytest.raises(PermissionError):
        create_user("test-admin", "test-password-only", "admin", root=tmp_path)
    assert not (tmp_path / ".state").exists()


def test_hosted_eda_is_reproducible_genuine_sampling_with_full_population(
    tmp_path, synthetic_events, monkeypatch
):
    from src.data_loader import load_data

    monkeypatch.setenv("PARTICLEAI_PUBLIC_READONLY", "0")
    path = tmp_path / "synthetic-test-only.csv"
    synthetic_events.to_csv(path, index=False)
    first, population = streaming_sample(path, 100, 42)
    repeated, _ = streaming_sample(path, 100, 42)
    different, _ = streaming_sample(path, 100, 43)
    pd.testing.assert_frame_equal(first, repeated)
    assert population == len(synthetic_events) and len(first) == 100
    local, local_population = load_data(100, 42, path)
    pd.testing.assert_frame_equal(first, local)
    assert population == local_population
    assert set(first.EventId).issubset(set(synthetic_events.EventId))
    assert first.Label.nunique() == 2
    assert abs(first.Label.eq("s").sum() - 100 * synthetic_events.Label.eq("s").mean()) <= 1
    assert first.EventId.tolist() != different.EventId.tolist()
    assert not any(column.startswith("_sample") for column in first)


@pytest.mark.parametrize("problem", ["bytes", "rows"])
def test_original_batch_form_enforces_hosted_resource_limits(
    synthetic_events, monkeypatch, problem
):
    from io import BytesIO

    from streamlit.testing.v1 import AppTest

    from src.setup_checks import Check

    monkeypatch.setenv("PARTICLEAI_PUBLIC_READONLY", "1")
    monkeypatch.setattr("src.hosted_runtime.ensure_hosted_runtime", lambda: None)
    monkeypatch.setattr("src.ui.render_sidebar", lambda pages: "Batch Prediction")
    monkeypatch.setattr(
        "src.setup_checks.model_check", lambda: (Check(True, "Model", "OK"), {"threshold": 0.5})
    )
    content = (
        b"x" * (5 * 1024 * 1024 + 1)
        if problem == "bytes"
        else pd.concat([synthetic_events] * 21).head(5001).to_csv(index=False).encode()
    )
    monkeypatch.setattr("streamlit.file_uploader", lambda *a, **k: BytesIO(content))
    app = AppTest.from_file("app.py").run(timeout=30)
    assert not app.exception
    assert "Input checks failed" in app.error[0].value
    issues = next(table.value for table in app.dataframe if "problem" in table.value.columns)
    assert issues.problem.str.contains("Upload exceeds").any()
    assert next(b for b in app.button if b.label == "Classify uploaded events").disabled

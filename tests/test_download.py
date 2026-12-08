"""Downloader failure paths are tested without network or fabricated scientific claims."""

import io
import gzip
import zlib

import pytest

from src.data_loader import download_data


def test_network_failure_is_actionable(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr("urllib.request.urlopen", fail)
    target = tmp_path / "events.csv"
    with pytest.raises(RuntimeError, match="Check connection"):
        download_data(destination=target)
    assert not target.exists()


def test_checksum_rejects_bad_archive(tmp_path, monkeypatch):
    responses = iter([b"{}", b"not a genuine CERN archive"])
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: io.BytesIO(next(responses)))
    target = tmp_path / "events.csv"
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        download_data(destination=target)
    assert not target.exists()
    assert not list(tmp_path.glob("*.part"))


def test_extract_validate_and_progress_with_synthetic_archive(
    tmp_path, monkeypatch, synthetic_events
):
    # Explicitly synthetic archive verifies software; never used as scientific data.
    payload = gzip.compress(synthetic_events.to_csv(index=False).encode())
    responses = iter([b"{}", payload])
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: io.BytesIO(next(responses)))
    monkeypatch.setattr("src.data_loader.ARCHIVE_SIZE", len(payload))
    monkeypatch.setattr("src.data_loader.CHECKSUM", f"{zlib.adler32(payload):08x}")
    target = tmp_path / "synthetic-test.csv"
    progress = []
    assert download_data(progress.append, target) == target
    assert target.exists()
    assert progress[-1] == 1
    assert not list(tmp_path.glob("*.part"))

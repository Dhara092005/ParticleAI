"""Restore digest-pinned scientific files for the unchanged main dashboard on a public host."""

import hashlib
import json
import shutil
import tempfile
import urllib.request
import zipfile

from src.utils import ROOT


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def restore_runtime(archive_path, manifest, root):
    """Verify the complete archive and every allow-listed member before exposing any files."""
    from src.threshold_analysis import _run_id

    run = _run_id(manifest["run_id"])
    allowed = {
        "data/raw/atlas-higgs-challenge-2014-v2.csv",
        "models/best.joblib",
        f"models/{run}.joblib",
        "reports/metrics/latest.json",
        f"reports/metrics/{run}.json",
        f"reports/validation/{run}.csv",
        f"reports/validation/{run}.json",
    }
    if set(manifest["files"]) != allowed:
        raise ValueError("Dashboard runtime contains unexpected files.")
    if (
        archive_path.stat().st_size != manifest["bytes"]
        or digest(archive_path) != manifest["sha256"]
    ):
        raise ValueError("Dashboard runtime archive integrity check failed.")
    with zipfile.ZipFile(archive_path) as archive:
        if len(archive.namelist()) != len(allowed) or set(archive.namelist()) != allowed:
            raise ValueError("Dashboard runtime member list is invalid.")
        if any(
            info.file_size > 250 * 1024 * 1024
            or info.file_size != manifest["files"][info.filename]["bytes"]
            for info in archive.infolist()
        ):
            raise ValueError("Dashboard runtime member size is invalid.")
        with tempfile.TemporaryDirectory(dir=root) as staging:
            from pathlib import Path

            staged = Path(staging)
            for name in sorted(allowed):
                path = staged / name
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(name) as source, path.open("wb") as target:
                    shutil.copyfileobj(source, target, 1024 * 1024)
                if digest(path) != manifest["files"][name]["sha256"]:
                    raise ValueError("Dashboard runtime member integrity check failed.")
            for name in sorted(allowed):
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                (staged / name).replace(target)


def ensure_hosted_runtime(root=ROOT):
    manifest = json.loads((root / "assets/dashboard-runtime.json").read_text(encoding="utf-8"))
    if not manifest["url"].startswith(
        "https://github.com/Dhara092005/ParticleAI/releases/download/"
    ):
        raise ValueError("Dashboard runtime must come from the owner release.")
    if not all(
        (root / name).is_file() and digest(root / name) == info["sha256"]
        for name, info in manifest["files"].items()
    ):
        with tempfile.TemporaryDirectory(dir=root) as directory:
            from pathlib import Path

            archive = Path(directory) / "runtime.zip"
            received = 0
            with (
                urllib.request.urlopen(manifest["url"], timeout=120) as source,
                archive.open("wb") as target,
            ):
                while chunk := source.read(1024 * 1024):
                    received += len(chunk)
                    if received > manifest["bytes"] or received > 100 * 1024 * 1024:
                        raise ValueError("Dashboard runtime download exceeds its limit.")
                    target.write(chunk)
            restore_runtime(archive, manifest, root)
    from src.registry import adopt_current

    # Create fresh serving metadata; never copy the owner's private SQLite state.
    adopt_current(actor="hosted_runtime_bootstrap", root=root)


def streaming_sample(path, sample, seed):
    """Reproduce local stratified EDA samples while bounding feature-table memory.

    Select the same row positions with the same sklearn splitter using only the label
    vector first, then stream the feature rows and restore their original selected order.
    Experiment partitions and measured performance are never changed.
    """
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    from src.data_loader import validate_dataset

    if not 100 <= sample <= 100000:
        raise ValueError("Hosted exploration sample must be between 100 and 100,000 rows.")
    labels = pd.read_csv(path, usecols=["Label"])["Label"]
    population = len(labels)
    if labels.empty or not labels.isin(["s", "b"]).all() or labels.nunique() != 2:
        raise ValueError("Hosted exploration requires both official event classes.")
    positions = np.arange(population)
    if sample < population:
        positions, _ = train_test_split(
            positions, train_size=sample, stratify=labels, random_state=seed
        )
    wanted = set(positions)
    parts = []
    for chunk in pd.read_csv(path, chunksize=50000):
        selected = chunk.loc[chunk.index.isin(wanted)]
        if not selected.empty:
            parts.append(selected)
    frame = pd.concat(parts).loc[positions].reset_index(drop=True)
    validate_dataset(frame)
    return frame, population

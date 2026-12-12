"""Bounded, digest-pinned public runtime loading; no local account or job access."""

import gzip
import hashlib
import io
import json
import math
import urllib.request
import zipfile

import joblib
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from src.data_loader import FEATURES, validate_features
from src.utils import ROOT

MAX_ARCHIVE = 20 * 1024 * 1024
MAX_MEMBER = 20 * 1024 * 1024


def decode_runtime(payload, digest):
    """Verify pinned bytes before deserializing the owner's trusted Joblib artifact."""
    if len(payload) > MAX_ARCHIVE or hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Published runtime integrity check failed.")
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = archive.namelist()
        if len(names) != 3 or set(names) != {"model.joblib", "training.csv.gz", "metrics.json"}:
            raise ValueError("Unexpected runtime members.")
        if any(info.file_size > MAX_MEMBER for info in archive.infolist()):
            raise ValueError("Runtime member exceeds resource limits.")
        report = json.loads(archive.read("metrics.json"))
        with gzip.GzipFile(fileobj=io.BytesIO(archive.read("training.csv.gz"))) as source:
            csv = source.read(MAX_MEMBER + 1)
        if len(csv) > MAX_MEMBER:
            raise ValueError("Training sample exceeds resource limits.")
        frame = pd.read_csv(io.BytesIO(csv), nrows=12001)
        validate_features(frame)
        if (
            len(frame) > 12000
            or len(frame) != report["analysis_rows"]
            or not frame.Label.isin(["s", "b"]).all()
        ):
            raise ValueError("Published analysis sample is incompatible.")
        bundle = joblib.load(io.BytesIO(archive.read("model.joblib")))
    pipeline = bundle["pipeline"]
    check_is_fitted(pipeline)
    if (
        bundle.get("features") != FEATURES
        or list(getattr(pipeline, "feature_names_in_", [])) != FEATURES
        or list(pipeline.classes_) != [0, 1]
        or bundle["run_id"] != report["run_id"]
        or bundle["model_name"] != report["selected_model"]
        or not math.isfinite(bundle["threshold"])
        or not 0 <= bundle["threshold"] <= 1
        or bundle["threshold"] != report["validation"][report["selected_model"]]["threshold"]
    ):
        raise ValueError("Published model/report identity or schema mismatch.")
    return bundle, frame, report


def fetch_runtime(manifest_path=ROOT / "assets/portfolio-runtime.json"):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    url = manifest["url"]
    if not url.startswith("https://github.com/Dhara092005/ParticleAI/releases/download/"):
        raise ValueError("Runtime must come from the owner's configured release.")
    with urllib.request.urlopen(url, timeout=60) as response:
        payload = response.read(MAX_ARCHIVE + 1)
    return decode_runtime(payload, manifest["sha256"])

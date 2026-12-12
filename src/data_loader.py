"""Official CERN gzip download, integrity verification and strict data schema."""

import gzip
import json
import logging
import shutil
import urllib.request
import zlib
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils import ROOT

LOGGER = logging.getLogger(__name__)
RECORD_URL = "https://opendata.cern.ch/api/records/328"
FILE_NAME = "atlas-higgs-challenge-2014-v2.csv.gz"
DATA_URL = f"https://opendata.cern.ch/record/328/files/{FILE_NAME}"
CHECKSUM = "e4717bbe"
ARCHIVE_SIZE = 65630848
DATA_PATH = ROOT / "data/raw/atlas-higgs-challenge-2014-v2.csv"
FEATURES = """DER_mass_MMC DER_mass_transverse_met_lep DER_mass_vis DER_pt_h
DER_deltaeta_jet_jet DER_mass_jet_jet DER_prodeta_jet_jet DER_deltar_tau_lep
DER_pt_tot DER_sum_pt DER_pt_ratio_lep_tau DER_met_phi_centrality
DER_lep_eta_centrality PRI_tau_pt PRI_tau_eta PRI_tau_phi PRI_lep_pt
PRI_lep_eta PRI_lep_phi PRI_met PRI_met_phi PRI_met_sumet PRI_jet_num
PRI_jet_leading_pt PRI_jet_leading_eta PRI_jet_leading_phi PRI_jet_subleading_pt
PRI_jet_subleading_eta PRI_jet_subleading_phi PRI_jet_all_pt""".split()
EXCLUDED = ["EventId", "Weight", "Label", "KaggleSet", "KaggleWeight"]


def download_data(
    progress: Callable[[float], None] | None = None, destination: Path = DATA_PATH
) -> Path:
    """Stream official archive, verify pinned Adler-32, safely decompress atomically."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    archive = destination.with_suffix(".csv.gz.part")
    temporary = destination.with_suffix(".csv.part")
    try:
        with urllib.request.urlopen(RECORD_URL, timeout=60) as response:
            metadata = json.load(response)
        (destination.parent / "record-328.json").write_text(json.dumps(metadata, indent=2))
        total, checksum, received = ARCHIVE_SIZE, 1, 0
        with urllib.request.urlopen(DATA_URL, timeout=120) as response, archive.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
                checksum = zlib.adler32(chunk, checksum)
                received += len(chunk)
                if progress:
                    progress(min(received / total, 1.0))
        if received != total or f"{checksum & 0xFFFFFFFF:08x}" != CHECKSUM:
            raise ValueError("CERN archive size/checksum mismatch; refusing unverified data.")
        with gzip.open(archive, "rb") as source, temporary.open("wb") as out:
            shutil.copyfileobj(source, out)
        validate_dataset(pd.read_csv(temporary))
        temporary.replace(destination)
        LOGGER.info("dataset_downloaded", extra={"bytes": received, "checksum": CHECKSUM})
        return destination
    except (OSError, ValueError) as error:
        raise RuntimeError(f"CERN download failed: {error}. Check connection and retry.") from error
    finally:
        archive.unlink(missing_ok=True)
        temporary.unlink(missing_ok=True)


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return ordered numeric physics inputs, permitting NaN and -999 only as missing."""
    if frame.empty or frame.columns.duplicated().any():
        raise ValueError("Input is empty or contains duplicate columns.")
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}")
    try:
        values = frame[FEATURES].apply(pd.to_numeric, errors="raise").astype(float)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "Physics features must contain numbers or empty missing values."
        ) from error
    if np.isinf(values.to_numpy()).any():
        raise ValueError("Infinite feature values are invalid.")
    jets = values.PRI_jet_num.dropna()
    if not jets.isin([-999, 0, 1, 2, 3]).all():
        raise ValueError("PRI_jet_num must be 0, 1, 2, 3 or missing (-999).")
    return values.replace(-999, np.nan)


def validate_dataset(frame: pd.DataFrame) -> dict:
    """Reject corrupt rows, invalid labels/weights and repeated event identifiers."""
    validate_features(frame)
    if not set(EXCLUDED).issubset(frame):
        raise ValueError("Dataset requires EventId, Weight, Label, KaggleSet and KaggleWeight.")
    if not frame.Label.isin(["s", "b"]).all() or frame.Label.nunique() != 2:
        raise ValueError("Dataset must contain both s and b labels only.")
    for column in ["Weight", "KaggleWeight", "EventId"]:
        values = pd.to_numeric(frame[column], errors="raise")
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid {column} values.")
    ids = pd.to_numeric(frame.EventId)
    if not (ids == np.floor(ids)).all():
        raise ValueError("EventId must contain integer identifiers.")
    duplicates = int(frame.EventId.duplicated().sum())
    if duplicates:
        raise ValueError(f"Found {duplicates} duplicate EventId values.")
    if not frame.KaggleSet.isin(["t", "b", "v", "u"]).all():
        raise ValueError("Invalid KaggleSet values.")
    return {
        "rows": len(frame),
        "features": len(FEATURES),
        "duplicate_events": duplicates,
        "duplicate_feature_rows": int(frame[FEATURES].duplicated().sum()),
        "classes": frame.Label.value_counts().to_dict(),
    }


def load_data(
    sample: int | None = None, seed: int = 42, path: Path = DATA_PATH
) -> tuple[pd.DataFrame, int]:
    """Load genuine data and optionally take a reproducible stratified random sample."""
    if not path.exists():
        raise FileNotFoundError("Official dataset absent. Download it in Dataset Explorer.")
    from src.hosting import public_readonly

    if public_readonly() and sample is not None:
        from src.hosted_runtime import streaming_sample

        return streaming_sample(path, sample, seed)
    frame = pd.read_csv(path)
    validate_dataset(frame)
    population = len(frame)
    if sample is not None and sample < population:
        if sample < 100:
            raise ValueError("Use at least 100 events for stratified experiments.")
        frame, _ = train_test_split(
            frame, train_size=sample, stratify=frame.Label, random_state=seed
        )
    return frame.reset_index(drop=True), population

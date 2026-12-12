"""Package the existing dashboard's public scientific inputs; never private control state."""

import hashlib
import json
import zipfile
from pathlib import Path

from src.data_loader import DATA_PATH
from src.registry import report_path
from src.setup_checks import model_check
from src.utils import ROOT


def file_digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def build_runtime(output, root=ROOT, data_path=DATA_PATH):
    check, bundle = model_check(root)
    if not check.ready:
        raise ValueError(check.detail)
    run = bundle["run_id"]
    sources = {
        "data/raw/atlas-higgs-challenge-2014-v2.csv": data_path,
        "models/best.joblib": root / f"models/{run}.joblib",
        f"models/{run}.joblib": root / f"models/{run}.joblib",
        "reports/metrics/latest.json": report_path(root),
        f"reports/metrics/{run}.json": report_path(root),
        f"reports/validation/{run}.csv": root / f"reports/validation/{run}.csv",
        f"reports/validation/{run}.json": root / f"reports/validation/{run}.json",
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    files = {
        name: {"sha256": file_digest(path), "bytes": path.stat().st_size}
        for name, path in sources.items()
    }
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, path in sources.items():
            archive.write(path, name)
    return {
        "url": "https://github.com/Dhara092005/ParticleAI/releases/download/dashboard-runtime-v1/particleai-dashboard-runtime.zip",
        "run_id": run,
        "sha256": file_digest(output),
        "bytes": output.stat().st_size,
        "files": files,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            build_runtime(ROOT / "reports/portfolio/particleai-dashboard-runtime.zip"), indent=2
        )
    )

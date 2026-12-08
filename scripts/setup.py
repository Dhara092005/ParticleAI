"""Create ignored runtime directories without changing the environment."""

from src.utils import ROOT

if __name__ == "__main__":
    for directory in ["data/raw", "data/processed", "models", "reports/metrics", "reports/figures"]:
        (ROOT / directory).mkdir(parents=True, exist_ok=True)
    print("Runtime directories ready. Install requirements and download the official dataset next.")

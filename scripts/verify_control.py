"""Verify actual local registry adoption and durable worker jobs without promotion/evaluation."""

import argparse
import hashlib
import json

from src.control_store import audit_log
from src.jobs import jobs, submit, start_worker
from src.registry import adopt_current, active_run, register
from src.security import current_principal
from src.utils import ROOT, write_json


def frozen():
    report = json.loads((ROOT / "reports/metrics/latest.json").read_text())
    run = report["run_id"]
    paths = [
        "models/best.joblib",
        f"models/{run}.joblib",
        "reports/metrics/latest.json",
        f"reports/metrics/{run}.json",
        f"reports/validation/{run}.csv",
        f"reports/validation/{run}.json",
    ]
    return run, {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in paths}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    marker = ROOT / "reports/research/control-verification.json"
    if args.submit:
        run, hashes = frozen()
        assert adopt_current() == run
        for path in (ROOT / "reports/metrics").glob("*.json"):
            if path.stem != "latest":
                register(path.stem)
        principal = current_principal()
        identifiers = [
            submit(
                "development",
                {"anchor_run_id": run, "sizes": [1000], "seeds": [2026], "models": ["baseline"]},
                principal,
                launch=False,
            ),
            submit(
                "stability",
                {
                    "anchor_run_id": run,
                    "models": ["baseline", "logistic"],
                    "repeats": 5,
                    "sample": 3000,
                    "seed": 42,
                },
                principal,
                launch=False,
            ),
        ]
        write_json(
            marker,
            {
                "active_run": run,
                "frozen_hashes": hashes,
                "job_ids": identifiers,
                "status": "submitted",
            },
        )
        start_worker()
        print(json.dumps({"job_ids": identifiers, "status": "submitted"}))
    else:
        saved = json.loads(marker.read_text())
        records = {row["id"]: row for row in jobs()}
        states = {identifier: records[identifier]["status"] for identifier in saved["job_ids"]}
        print(json.dumps(states, indent=2))
        if all(state == "complete" for state in states.values()):
            assert active_run() == saved["active_run"]
            assert frozen()[1] == saved["frozen_hashes"]
            assert audit_log()
            saved["status"] = "verified_complete"
            saved["checks"] = [
                "registry adoption",
                "artifact digests unchanged",
                "development background job",
                "training-only selection-stability background job",
                "audit chain",
            ]
            write_json(marker, saved)
            study = next(
                json.loads(records[identifier]["result"])
                for identifier in saved["job_ids"]
                if records[identifier]["kind"] == "stability"
            )
            print(
                json.dumps(
                    {"checks": saved["checks"], "stability_summary": study["summary"]}, indent=2
                )
            )
        elif any(state in ["failed", "interrupted", "cancelled"] for state in states.values()):
            raise RuntimeError(
                json.dumps([records[identifier]["error"] for identifier in saved["job_ids"]])
            )


if __name__ == "__main__":
    main()

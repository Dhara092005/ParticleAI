"""Exercise genuine-data research tools and local HTTP transport without promotion."""

import hashlib
import json
import threading
import urllib.request
from wsgiref.simple_server import make_server

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from src.api import LocalHandler, create_app
from src.data_loader import FEATURES
from src.predict import load_model, predict_batch
from src.research_context import research_context
from src.research_report import research_html
from src.uncertainty import bootstrap_validation
from src.utils import ROOT, write_json


def main():
    report = json.loads((ROOT / "reports/metrics/latest.json").read_text())
    run = report["run_id"]
    frozen = [
        ROOT / path
        for path in [
            "models/best.joblib",
            f"models/{run}.joblib",
            "reports/metrics/latest.json",
            f"reports/metrics/{run}.json",
            f"reports/validation/{run}.csv",
            f"reports/validation/{run}.json",
        ]
    ]
    hashes = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in frozen}
    app = AppTest.from_file("app.py", default_timeout=240).run()
    app.sidebar.radio[0].set_value("Research Tools").run()
    assert not app.exception and not app.error
    assert len(app.tabs) == 6
    for label in [
        "Calculate calibration diagnostics",
        "Check quality and distribution shift",
        "Calculate validation robustness",
    ]:
        next(widget for widget in app.button if widget.label == label).click().run(timeout=240)
        assert not app.exception and not app.error, label
        print(f"PASS: {label}", flush=True)
    next(widget for widget in app.button if widget.label == "Prepare research report").click().run()
    assert not app.exception and not app.error
    results = app.session_state["research_diagnostics"]["results"]
    train, _, rows, meta, _ = research_context(report)
    uncertainty = bootstrap_validation(
        rows.target, rows.signal_score, rows.evaluation_weight, meta["saved_threshold"]
    )
    uncertainty.update(run_id=run, snapshot_sha256=meta["csv_sha256"])
    results = {**results, "uncertainty": uncertainty}
    for name, result in results.items():
        write_json(ROOT / f"reports/research/{run}_{name}.json", result)
    (ROOT.parent / "ParticleAI-research-report.html").write_text(
        research_html(report, results), encoding="utf-8"
    )
    bundle = load_model()
    events = (
        train[FEATURES]
        .head(3)
        .replace(-999, np.nan)
        .astype(object)
        .where(pd.notna(train[FEATURES].head(3).replace(-999, np.nan)), None)
        .to_dict("records")
    )
    server = make_server(
        "127.0.0.1", 0, create_app(bundle, "verification-token"), handler_class=LocalHandler
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        address = f"http://127.0.0.1:{server.server_port}"
        with urllib.request.urlopen(address + "/health", timeout=10) as response:
            assert json.load(response)["status"] == "ok"
        request = urllib.request.Request(
            address + "/predict",
            data=json.dumps({"events": events}, allow_nan=False).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer verification-token",
            },
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            predicted = json.load(response)
        expected = predict_batch(pd.DataFrame(events), bundle)
        np.testing.assert_allclose(
            [row["signal_score"] for row in predicted["predictions"]], expected.signal_score
        )
        assert predicted["run_id"] == run
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=10)
    assert hashes == {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in frozen}
    write_json(
        ROOT / f"reports/research/{run}_verification.json",
        {
            "frozen_artifacts_unchanged": True,
            "checks": [
                "calibration UI",
                "quality/drift UI",
                "robustness UI",
                "HTML export",
                "HTTP health/authenticated predictions",
            ],
            "calibration_summary": {
                name: {
                    key: value
                    for key, value in results["calibration"][name].items()
                    if key != "bins"
                }
                for name in ["raw", "candidate"]
            },
        },
    )
    print(
        "PASS: offline research report, local authenticated HTTP predictions and unchanged frozen artifacts.",
        flush=True,
    )


if __name__ == "__main__":
    main()

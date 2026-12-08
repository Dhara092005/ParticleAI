"""Bounded local prediction API using the standard-library WSGI server.

Run python -m src.api. Loopback-only by design; no public hosting or model uploads.
"""

import argparse
import hmac
import json
import os
from wsgiref.simple_server import WSGIRequestHandler, make_server

import numpy as np
import pandas as pd

from src.data_loader import FEATURES
from src.predict import load_model, predict_batch
from src.utils import ROOT

MAX_BYTES = 1024 * 1024
MAX_EVENTS = 1000


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys are invalid.")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError("JSON NaN/Infinity are invalid; use null for missing features.")


def api_dispatch(method, path, headers, body, bundle=None, token=None):
    """Pure request handler; no input logging, disk writes or supplied model paths."""
    if path == "/health" and method == "GET":
        return 200, {"status": "ok"}
    if token and not hmac.compare_digest(
        headers.get("authorization", "").encode("utf-8"), f"Bearer {token}".encode("utf-8")
    ):
        return 401, {"error": "Bearer token required."}
    if method not in ["GET", "POST"]:
        return 405, {"error": "Method not allowed."}
    if path == "/ready" and method == "GET":
        return (200 if bundle else 503), {"ready": bundle is not None}
    if path == "/schema" and method == "GET":
        return 200, {
            "features": FEATURES,
            "request": {"events": "1–1000 objects with exactly the 30 numeric/null features"},
            "missing_values": [None, -999],
            "max_bytes": MAX_BYTES,
            "score_interpretation": "Uncalibrated simulation classifier output; not real-detector probability.",
        }
    if path == "/model" and method == "GET":
        if bundle is None:
            return 503, {"error": "No model ready."}
        return 200, {
            "run_id": bundle.get("run_id"),
            "model": bundle.get("model_name"),
            "threshold": bundle["threshold"],
            "calibration": "raw; diagnostic calibrator is not deployed",
        }
    if path != "/predict":
        return 404, {"error": "Route not found."}
    if method != "POST":
        return 405, {"error": "Use POST for predictions."}
    if bundle is None:
        return 503, {"error": "No model ready."}
    if headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
        return 415, {"error": "Use application/json."}
    if len(body) > MAX_BYTES:
        return 413, {"error": "Request exceeds 1 MiB."}
    try:
        payload = json.loads(
            body.decode("utf-8"), object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant
        )
    except (ValueError, UnicodeError):
        return 400, {"error": "Invalid UTF-8 JSON or duplicate keys/nonfinite constants."}
    if not isinstance(payload, dict) or set(payload) != {"events"}:
        return 422, {"error": "Expected exactly one events field."}
    events = payload["events"]
    if not isinstance(events, list) or not 1 <= len(events) <= MAX_EVENTS:
        return 422, {"error": "Provide 1–1000 event objects."}
    for event in events:
        if not isinstance(event, dict) or set(event) != set(FEATURES):
            return 422, {"error": "Every event requires exactly the 30 features from /schema."}
        if any(
            value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)))
            for value in event.values()
        ):
            return 422, {"error": "Feature values must be numbers or null."}
    try:
        result = predict_batch(pd.DataFrame(events), bundle)
    except (ValueError, TypeError, OverflowError):
        return 422, {"error": "Invalid numerical features or jet count."}
    scores = result.signal_score.to_numpy()
    if not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        return 500, {"error": "Model produced invalid scores."}
    return 200, {
        "run_id": bundle.get("run_id"),
        "model": bundle.get("model_name"),
        "predictions": result[["signal_score", "prediction", "threshold"]].to_dict("records"),
    }


def create_app(bundle=None, token=None, root=ROOT, model_provider=None):
    def application(environ, start_response):
        method, path = environ.get("REQUEST_METHOD", ""), environ.get("PATH_INFO", "")
        headers = {
            "authorization": environ.get("HTTP_AUTHORIZATION", ""),
            "content-type": environ.get("CONTENT_TYPE", ""),
        }
        from src.security import configured, token_principal

        accounts_enabled = configured(root)
        principal = None
        if accounts_enabled and not (method == "GET" and path == "/health"):
            bearer = headers["authorization"].removeprefix("Bearer ")
            principal = (
                token_principal(bearer, root)
                if headers["authorization"].startswith("Bearer ")
                else None
            )
        denied = accounts_enabled and not principal and not (method == "GET" and path == "/health")
        try:
            size = int(environ.get("CONTENT_LENGTH") or 0)
        except ValueError:
            size = -1
        if denied:
            status, payload = 401, {"error": "An unexpired account API token is required."}
        elif method == "POST" and (size < 0 or size > MAX_BYTES):
            status, payload = 413, {"error": "Invalid or oversized content length."}
        elif method == "POST" and not size:
            status, payload = 411, {"error": "A positive Content-Length is required."}
        else:
            body = environ["wsgi.input"].read(size) if method == "POST" else b""
            try:
                try:
                    current_bundle = (
                        model_provider()
                        if model_provider and path in ["/ready", "/model", "/predict"]
                        else bundle
                    )
                except FileNotFoundError:
                    current_bundle = None
                status, payload = api_dispatch(
                    method, path, headers, body, current_bundle, None if accounts_enabled else token
                )
            except Exception:
                status, payload = 500, {"error": "Prediction service failed."}
        if accounts_enabled and path != "/health":
            from src.control_store import transaction, audit

            with transaction(root) as connection:
                audit(
                    connection,
                    principal["name"] if principal else "unauthenticated",
                    "api_request",
                    {
                        "route": path
                        if path in ["/ready", "/model", "/schema", "/predict"]
                        else "unknown",
                        "status": status,
                    },
                )
        labels = {
            200: "OK",
            400: "Bad Request",
            401: "Unauthorized",
            404: "Not Found",
            405: "Method Not Allowed",
            411: "Length Required",
            413: "Payload Too Large",
            415: "Unsupported Media Type",
            422: "Unprocessable Entity",
            500: "Internal Server Error",
            503: "Service Unavailable",
        }
        output = json.dumps(payload, allow_nan=False).encode()
        start_response(
            f"{status} {labels[status]}",
            [
                ("Content-Type", "application/json"),
                ("Content-Length", str(len(output))),
                ("Cache-Control", "no-store"),
                ("X-Content-Type-Options", "nosniff"),
            ],
        )
        return [output]

    return application


class LocalHandler(WSGIRequestHandler):
    timeout = 10

    def log_message(self, format, *args):
        """Avoid logging request contents, paths or credentials."""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", choices=["127.0.0.1"], default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    try:
        bundle = load_model()
    except FileNotFoundError:
        bundle = None
    with make_server(
        args.host,
        args.port,
        create_app(bundle, os.environ.get("PARTICLEAI_API_TOKEN"), model_provider=load_model),
        handler_class=LocalHandler,
    ) as server:
        print(f"Local ParticleAI API: http://{args.host}:{args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()

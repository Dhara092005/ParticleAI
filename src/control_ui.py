"""Local model lifecycle, durable jobs, frozen evaluation and account administration."""

import json
import hashlib

import pandas as pd
import streamlit as st

from src.control_store import audit_log, transaction
from src.jobs import jobs, submit, cancel, start_worker
from src.protocols import create_protocol, evaluate_once, list_protocols
from src.registry import (
    active_run,
    register,
    review,
    activate,
    rollback,
    list_models,
    adopt_current,
)
from src.research_context import research_context
from src.security import PERMISSIONS, require, create_user, issue_token, revoke_token, change_access
from src.systematics import evaluate_variation
from src.utils import ROOT


@st.cache_data(show_spinner=False, max_entries=1)
def _variation_context(report, modified):
    return research_context(report)


def render_control(report, principal):
    actor = principal["name"]
    manager = principal["role"] == "admin"
    scientist = principal["role"] in ["scientist", "admin"]
    models, queue, evaluation, stability, variations, security = st.tabs(
        [
            "Model registry",
            "Training jobs",
            "Evaluation protocol",
            "Selection stability",
            "Supplied variations",
            "Access & audit",
        ]
    )
    with models:
        st.subheader("Track and review model versions")
        st.caption(
            "Activation changes a local pointer, never the original model/report files. Candidate status is not scientific certification."
        )
        if not active_run():
            if st.button("Adopt existing current model", disabled=not manager):
                require(principal, "manage")
                adopt_current(actor)
                st.rerun()
        records = list_models()
        st.metric("Active local model", active_run() or report["run_id"])
        choices = sorted(
            path.stem for path in (ROOT / "reports/metrics").glob("*.json") if path.stem != "latest"
        )
        selected = st.selectbox("Model run to inspect", choices)
        if st.button("Register model and create card", disabled=not manager):
            require(principal, "manage")
            register(selected, actor)
            st.rerun()
        if records:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            key: row[key]
                            for key in ["run_id", "status", "created", "model_hash", "report_hash"]
                        }
                        for row in records
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
            card = next((row["card"] for row in records if row["run_id"] == selected), None)
            if card:
                st.json(card, expanded=False)
                st.download_button(
                    "Download model card",
                    json.dumps(card, indent=2),
                    f"{selected}_model_card.json",
                    "application/json",
                )
                rationale = st.text_area("Review or activation rationale", max_chars=3000)
                if st.button("Mark candidate reviewed", disabled=not manager):
                    require(principal, "manage")
                    review(selected, rationale, actor)
                    st.rerun()
                acknowledge = st.checkbox(
                    "I intend to switch the active local model to this reviewed run"
                )
                if st.button("Activate reviewed candidate", disabled=not (manager and acknowledge)):
                    require(principal, "manage")
                    activate(selected, actor, rationale=rationale)
                    st.rerun()
                if st.button("Roll back to previous active model", disabled=not manager):
                    require(principal, "manage")
                    rollback(actor, rationale=rationale)
                    st.rerun()
    with queue:
        st.subheader("Background training jobs")
        st.write(
            "Training continues in a hidden local worker while you use the dashboard. Cancellation occurs at a safe checkpoint after the current fit, not by terminating another process."
        )
        st.caption(
            "Submit development jobs from Research tools → Experiments. Selection-stability studies can be submitted in the next tab. Queue limit: ten active/pending jobs."
        )
        if st.button("Refresh job status"):
            st.rerun()
        records = jobs()
        if records:
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            key: row[key]
                            for key in [
                                "id",
                                "kind",
                                "actor",
                                "status",
                                "progress",
                                "created",
                                "updated",
                                "error",
                            ]
                        }
                        for row in records
                    ]
                ),
                hide_index=True,
                use_container_width=True,
            )
            selected = st.selectbox("Job details", [row["id"] for row in records])
            job = next(row for row in records if row["id"] == selected)
            st.json(json.loads(job["config"]))
            if job["result"]:
                result = json.loads(job["result"])
                st.json(result, expanded=False)
                st.download_button(
                    "Download job result",
                    json.dumps(result, indent=2),
                    f"{selected}_result.json",
                    "application/json",
                )
            if st.button(
                "Request job cancellation",
                disabled=not scientist or job["status"] not in ["queued", "running"],
            ):
                cancel(selected, principal)
                st.rerun()
        if st.button("Recover worker for queued jobs", disabled=not scientist):
            require(principal, "train")
            start_worker()
            st.info(
                "Worker started. A live worker is never replaced; interrupted jobs are recorded, not silently retried."
            )
    with evaluation:
        with st.expander("External dataset evaluation · freeze before upload"):
            from src.external_ui import render_external

            render_external(principal)
        st.subheader("Freeze a one-time evaluation protocol")
        st.warning(
            "This reserves events unused by tracked model runs. It cannot prove external independence or undo prior EDA/untracked training. No holdout is reserved or scored until you explicitly act."
        )
        reviewed = [row["run_id"] for row in list_models()]
        if reviewed:
            candidate = st.selectbox("Frozen candidate run", reviewed)
            count = int(
                st.number_input(
                    "Evaluation event count", min_value=20, max_value=100000, value=2000, step=100
                )
            )
            seed = int(
                st.number_input("Protocol seed", min_value=0, max_value=2**32 - 1, value=2026)
            )
            minimum = st.number_input(
                "Predeclared minimum ROC-AUC", min_value=0.5, max_value=1.0, value=0.80, step=0.01
            )
            rationale = st.text_area(
                "Scientific objective and evaluation rationale", max_chars=5000
            )
            attested = st.checkbox(
                "I attest that tracked training histories are complete for this source dataset"
            )
            if st.button("Reserve evaluation protocol", disabled=not (scientist and attested)):
                require(principal, "protocol")
                identifier = create_protocol(
                    candidate, count, seed, minimum, rationale, attested, actor
                )
                st.success(
                    f"Reserved protocol {identifier}. Its IDs are now excluded from future training."
                )
        protocols = list_protocols()
        if protocols:
            public = [
                {key: value for key, value in row.items() if key != "event_ids"}
                for row in protocols
            ]
            st.json(public, expanded=False)
            unused = [row["id"] for row in protocols if row["status"] == "reserved"]
            if unused:
                identifier = st.selectbox("Protocol to consume once", unused)
                confirmed = st.checkbox(
                    "I understand this consumes the evaluation, including if scoring fails"
                )
                if st.button("Run frozen evaluation once", disabled=not (manager and confirmed)):
                    require(principal, "manage")
                    st.json(evaluate_once(identifier, actor))
    with stability:
        st.subheader("Measure training and selection variability")
        st.write(
            "Repeat fitting-row bootstrap and inner model/threshold selection, then assess disjoint outer splits of saved training events. Original validation/test events are not used."
        )
        names = st.multiselect(
            "Stability model families",
            ["baseline", "logistic", "random_forest"],
            default=["baseline", "logistic"],
        )
        repeats = int(st.number_input("Stability repeats", min_value=3, max_value=20, value=5))
        sample = int(
            st.number_input(
                "Maximum saved training events", min_value=100, max_value=5000, value=3000, step=100
            )
        )
        seed = int(st.number_input("Stability seed", min_value=0, max_value=2**32 - 21, value=42))
        if st.button("Queue selection-stability study", disabled=not (scientist and names)):
            identifier = submit(
                "stability",
                {
                    "anchor_run_id": report["run_id"],
                    "models": names,
                    "repeats": repeats,
                    "sample": sample,
                    "seed": seed,
                },
                principal,
            )
            st.success(f"Queued {identifier}. Follow progress in Training jobs.")
        completed = [
            row
            for row in jobs()
            if row["kind"] == "stability"
            and row["status"] == "complete"
            and json.loads(row["result"]).get("run_id") == report["run_id"]
        ]
        if completed:
            result = json.loads(completed[0]["result"])
            st.caption(
                f"Saved-training study for run {result['run_id']} · {result['repeats']} repeats · {result['sample']:,} events"
            )
            st.dataframe(pd.DataFrame(result["summary"]), hide_index=True, use_container_width=True)
            st.dataframe(
                pd.DataFrame(result["outcomes"]), hide_index=True, use_container_width=True
            )
            st.info(result["limitations"])
    with variations:
        st.subheader("Assess a documented supplied variation")
        st.write(
            "Supply a paired CSV containing the exact validation EventIds, all 30 varied features and optional physical Weight. Describe the source and correlated physical assumptions; no detector uncertainty is invented by the app."
        )
        source = st.text_input("Variation source or citation", max_chars=1000)
        rationale = st.text_area(
            "Physical justification and correlation assumptions", max_chars=5000
        )
        reviewer = st.text_input("Domain reviewer attestation (optional)", max_chars=200)
        upload = st.file_uploader("Paired validation variation CSV", type=["csv"])
        if st.button("Assess supplied variation", disabled=not (scientist and upload is not None)):
            require(principal, "study")
            from src.data_loader import DATA_PATH

            _, _, rows, meta, bundle = _variation_context(report, DATA_PATH.stat().st_mtime_ns)
            result = evaluate_variation(
                upload.getvalue(), rows, bundle, source, rationale, reviewer
            )
            result.update(
                run_id=report["run_id"],
                model_sha256=meta["model_sha256"],
                snapshot_sha256=meta["csv_sha256"],
            )
            st.session_state["supplied_variation"] = result
        result = st.session_state.get("supplied_variation")
        current_digest = (
            hashlib.sha256(upload.getvalue()).hexdigest() if upload is not None else None
        )
        if (
            result
            and result["run_id"] == report["run_id"]
            and result["input_sha256"] == current_digest
            and result["source_reference"] == source
            and result["physical_rationale"] == rationale
            and result["reviewer_attestation"] == (reviewer or None)
        ):
            st.json(result, expanded=False)
            st.download_button(
                "Download supplied-variation assessment",
                json.dumps(result, indent=2, allow_nan=False),
                "variation_assessment.json",
                "application/json",
            )
    with security:
        st.subheader("Access controls and audit history")
        if principal.get("mode") == "local_owner_setup":
            st.warning(
                "Local owner mode: accounts are not configured. Create the first administrator before sharing access. No default password is installed."
            )
        if manager:
            with st.form("create_account", clear_on_submit=True):
                name = st.text_input("New account name", max_chars=48)
                password = st.text_input("New account password", type="password", max_chars=128)
                role = st.selectbox("New account role", list(PERMISSIONS), index=2)
                if st.form_submit_button("Create account"):
                    create_user(name, password, role, principal)
                    st.session_state.clear()
                    st.rerun()
            with transaction() as connection:
                accounts = [
                    dict(row) for row in connection.execute("SELECT name,role,enabled FROM users")
                ]
                tokens = [
                    dict(row)
                    for row in connection.execute(
                        "SELECT id,owner,created,expires,revoked FROM tokens"
                    )
                ]
            if accounts:
                st.dataframe(pd.DataFrame(accounts), hide_index=True)
                selected = st.selectbox("Account to manage", [row["name"] for row in accounts])
                role = st.selectbox("Access role", list(PERMISSIONS))
                enabled = st.checkbox("Account enabled", value=True)
                if st.button("Update account access"):
                    change_access(selected, role, enabled, principal)
                    st.rerun()
                days = int(st.number_input("API token lifetime (days)", 1, 90, 30))
                if st.button("Issue scoped API token"):
                    token_id, token = issue_token(selected, days, principal)
                    st.code(token)
                    st.warning(f"Save this token now; it is not shown again. Token ID: {token_id}")
            if tokens:
                st.dataframe(pd.DataFrame(tokens), hide_index=True)
                selected_token = st.selectbox("Token to revoke", [row["id"] for row in tokens])
                if st.button("Revoke API token"):
                    revoke_token(selected_token, principal)
                    st.rerun()
            history = audit_log()
            if history:
                st.dataframe(pd.DataFrame(history), hide_index=True, use_container_width=True)
                st.download_button(
                    "Download audit history",
                    json.dumps(history, indent=2),
                    "particleai_audit.json",
                    "application/json",
                )
        else:
            st.info("Account administration and audit exports require administrator access.")
        st.caption(
            "Audit records are hash linked, not tamper-proof against filesystem administrators. Session sign-in expires after eight hours. API tokens expire/revoke and follow account roles. TLS/rate-limit reverse-proxy templates are in deploy/. Public hosting uses viewer access; owner-only changes remain local."
        )

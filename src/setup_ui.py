"""Guided local setup with explicit checks and supported navigation callbacks."""

import streamlit as st

from src.setup_checks import DATA_FILE, PROJECT_ROOT, data_check, environment_check, model_check


def render_setup(navigate, root=PROJECT_ROOT):
    environment = environment_check(root)
    data = data_check(root)
    model, _ = model_check(root)
    checks = [environment, data, model]
    with st.container(border=True):
        st.subheader("Get started")
        completed = sum(check.ready for check in checks)
        st.progress(completed / len(checks), text=f"{completed} of 3 readiness checks passed")
        st.caption(
            "Local readiness checks support setup; they do not validate scientific performance."
        )
        for index, check in enumerate(checks, 1):
            st.markdown(
                f"**{index}. {check.title} · {'Ready' if check.ready else 'Action needed'}**"
            )
            st.text(check.detail)
        if not environment.ready:
            st.info(
                "Create a Python 3.12 environment, install the pinned packages, then restart Streamlit."
            )
            st.code("python -m pip install -r requirements-lock.txt", language="bash")
            st.caption(
                "If the dashboard cannot start, run python -m scripts.check_setup --environment-only."
            )
        controls = st.columns(2)
        controls[0].button(
            "Open data setup", key="setup_data", on_click=navigate, args=("Dataset Explorer",)
        )
        if controls[1].button("Validate local dataset", disabled=not data.ready):
            try:
                from src.data_loader import load_data

                with st.spinner("Validating all local dataset rows…"):
                    _, population = load_data(path=root / DATA_FILE)
                st.success(
                    f"Schema, labels, weights and event IDs checked for {population:,} rows. "
                    "This check does not establish file provenance or external independence."
                )
            except Exception as error:
                st.error(f"Dataset validation failed: {error}")
                st.info(
                    "Use Download / verify official dataset in Data explorer to replace invalid local data."
                )
        if not model.ready:
            with st.expander("Initial training instructions", expanded=True):
                st.write(
                    "From the project directory, after installing dependencies and downloading data, "
                    "run these commands using your virtual environment's Python:"
                )
                st.code(
                    "python -m scripts.setup\npython -m src.train --sample 12000", language="bash"
                )
                st.caption(
                    "On Windows without activation, replace python with .\\.venv\\Scripts\\python. "
                    "Watch progress in the terminal; return here and click Refresh readiness when it finishes."
                )
                st.warning(
                    "Initial training selects on validation data and assesses the selected model once on "
                    "its held-out test split. If a saved report already exists, the CLI instead creates "
                    "a protected development candidate and does not activate it. Do not remove prior "
                    "reports to repeat initial assessment."
                )
        st.button("Refresh readiness", key="setup_refresh")
        actions = st.columns(2)
        actions[0].button(
            "Open single-event prediction",
            disabled=not (environment.ready and model.ready and data.ready),
            on_click=navigate,
            args=("Single Event Prediction",),
        )
        actions[1].button(
            "Open batch prediction",
            disabled=not (environment.ready and model.ready),
            on_click=navigate,
            args=("Batch Prediction",),
        )
        if model.ready:
            st.caption(
                "Batch inference accepts your own compatible CSV; single-event examples also need local data."
            )

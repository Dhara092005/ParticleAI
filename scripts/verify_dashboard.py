"""Local integration verification against real downloaded data and a trained artifact.

This is deliberately outside routine CI: run python -m scripts.verify_dashboard
after downloading and training. It inspects all nine views and exercises predictions
and SHAP without creating another scientific experiment.
"""

from streamlit.testing.v1 import AppTest

PAGES = [
    "Home",
    "Dataset Explorer",
    "Scientific Data Analysis",
    "Model Training",
    "Model Performance",
    "Explainable AI",
    "Single Event Prediction",
    "Batch Prediction",
    "Research Tools",
    "Project Control",
    "About",
]


def assert_clean(app, label):
    """Streamlit error widgets also matter when app code handles exceptions."""
    assert not app.exception, f"{label}: {app.exception}"
    assert not app.error, f"{label}: {[error.value for error in app.error]}"
    print(f"PASS: {label}", flush=True)


def main():
    """Inspect every view and expensive prediction/explanation action."""
    app = AppTest.from_file("app.py", default_timeout=120).run()
    for page in PAGES:
        app.sidebar.radio[0].set_value(page).run(timeout=120)
        assert_clean(app, page)
        if page == "Single Event Prediction":
            next(button for button in app.button if button.label == "Classify event").click().run(
                timeout=120
            )
            assert_clean(app, "Single-event prediction and SHAP")
        if page == "Explainable AI":
            app.slider[0].set_value(5)
            next(
                button for button in app.button if button.label == "Calculate explanations"
            ).click().run(timeout=120)
            assert_clean(app, "SHAP summary, waterfall and permutation importance")


if __name__ == "__main__":
    main()

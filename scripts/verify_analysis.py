"""Inspect analysis controls using the actual local CERN-data application."""

from streamlit.testing.v1 import AppTest

app = AppTest.from_file("app.py", default_timeout=90).run()
app.sidebar.radio[0].set_value("Scientific Data Analysis").run()
assert not app.exception and not app.error
assert [tab.label for tab in app.tabs] == [
    "Distributions",
    "Relationships",
    "Physics observables",
    "Event weights",
]
assert len(app.get("plotly_chart")) == 9
next(
    widget for widget in app.checkbox if widget.label == "Use physical event weights"
).check().run()
assert not app.exception and not app.error
next(
    widget for widget in app.checkbox if widget.label == "Compare class shapes (%)"
).uncheck().run()
assert not app.exception and not app.error
app.selectbox[0].set_value("PRI_jet_num").run()
assert not app.exception and not app.error
app.multiselect[0].set_value(["s"]).run()
assert not app.exception and not app.error
app.multiselect[0].set_value([]).run()
assert app.info and not app.exception and not app.error
print(
    "PASS: new tabs, nine figures, weighted/raw modes, discrete feature, single class and empty selection."
)

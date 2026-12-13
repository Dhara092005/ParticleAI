"""Actionable upload feedback shared by the original dashboard's batch form."""

import pandas as pd
import streamlit as st

from src.predict import export_predictions


def render_upload_check(check):
    count = len(check.frame) if check.frame is not None else 0
    cols = st.columns(4)
    for column, title, value in zip(
        cols,
        ["Parsed events", "Rows with issues", "Errors", "Missing measurements"],
        [count, len(check.invalid_records), check.error_count, check.missing_cells],
    ):
        column.metric(title, f"{value:,}")
    if check.valid:
        st.success(
            "Input checks passed. All rows will be classified together using the saved pipeline."
        )
    else:
        st.error(
            "Input checks failed. Correct the listed issues and upload the CSV again; no events have been classified."
        )
    if check.issues:
        issues = pd.DataFrame(check.issues)
        issues["record"] = pd.array(issues["record"], dtype="Int64")
        st.dataframe(issues, hide_index=True, use_container_width=True)
        st.download_button(
            "Download validation issues",
            export_predictions(issues),
            "particleai_input_issues.csv",
            "text/csv",
        )
        st.caption(
            "Record 1 is the first event after the header, not a physical file line; quoted multiline fields can span lines. Up to 200 issue details are displayed; counts include all detected issues."
        )
    if check.frame is not None:
        preview = check.frame.head(20)
        cells = {
            (issue["record"], issue["column"])
            for issue in check.issues
            if issue["record"] is not None and issue["severity"] == "error"
        }

        def highlight(values):
            return pd.DataFrame(
                [
                    [
                        "background-color: #FDE8E7; color: #861B16"
                        if (int(index) + 1, column) in cells
                        else ""
                        for column in values.columns
                    ]
                    for index in values.index
                ],
                index=values.index,
                columns=values.columns,
            )

        st.dataframe(preview.style.apply(highlight, axis=None), use_container_width=True)
        st.caption(
            "Preview: first 20 events. Extra columns are retained but never used as model inputs. No invalid rows are silently removed."
        )

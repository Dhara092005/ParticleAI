"""CSV diagnostics without scoring, silent row dropping, or logging event contents."""

import csv
import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.data_loader import FEATURES
from src.telemetry import observe

OUTPUT_COLUMNS = {
    "signal_score",
    "prediction",
    "threshold",
    "model_run_id",
    "model_name",
    "score_interpretation",
}


@dataclass
class UploadCheck:
    frame: pd.DataFrame | None = None
    issues: list = field(default_factory=list)
    error_count: int = 0
    warning_count: int = 0
    invalid_records: set = field(default_factory=set)
    missing_cells: int = 0

    @property
    def valid(self):
        return self.frame is not None and not self.error_count

    def add(self, record, column, problem, correction, severity="error"):
        if severity == "error":
            self.error_count += 1
            if record is not None:
                self.invalid_records.add(record)
        else:
            self.warning_count += 1
        if len(self.issues) < 200:
            self.issues.append(
                {
                    "record": record,
                    "column": column,
                    "problem": problem,
                    "correction": correction,
                    "severity": severity,
                }
            )


def inspect_csv(content, max_bytes=25 * 1024 * 1024, max_rows=100000):
    with observe("csv_validation") as outcome:
        result = _inspect(content, max_bytes, max_rows)
        outcome.succeeded = result.valid
        return result


def _inspect(content, max_bytes, max_rows):
    result = UploadCheck()
    if len(content) > max_bytes:
        result.add(
            None,
            "File",
            f"Upload exceeds {max_bytes // 1024**2} MiB.",
            "Split the file into smaller CSV uploads.",
        )
        return result
    try:
        text = content.decode("utf-8-sig")
    except UnicodeError:
        result.add(
            None, "File", "The file is not UTF-8 text.", "Export as CSV UTF-8, then upload again."
        )
        return result
    try:
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        header = next(reader, [])
        if not header:
            result.add(
                None, "File", "The CSV is empty.", "Use the template and add at least one event."
            )
            return result
        if len(header) > 256:
            result.add(
                None,
                "Header",
                "The CSV has more than 256 columns.",
                "Keep the 30 physics features and only necessary metadata columns.",
            )
            return result
        for name in sorted(set(header)):
            if header.count(name) > 1:
                result.add(
                    None, name, "Duplicate column name.", "Keep exactly one column with this name."
                )
        for name in FEATURES:
            if name not in header:
                result.add(
                    None,
                    name,
                    "Required feature column is missing.",
                    "Use the template's exact feature name; provide numeric or missing cells.",
                )
        for record, row in enumerate(reader, 1):
            if record > max_rows:
                result.add(
                    None,
                    "File",
                    f"Upload exceeds {max_rows:,} rows.",
                    "Split the file; no rows will be silently discarded.",
                )
                return result
            if len(row) != len(header):
                result.add(
                    record,
                    "Row",
                    "Field count does not match the header.",
                    "Check commas and quoted fields; use one value per column.",
                )
        if result.error_count:
            return result
        frame = pd.read_csv(io.StringIO(text), skip_blank_lines=False)
    except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError, ValueError):
        result.add(
            None,
            "File",
            "The CSV structure could not be parsed.",
            "Export a comma-separated UTF-8 CSV with a single header and valid quoted fields.",
        )
        return result
    if frame.empty:
        result.add(
            None,
            "File",
            "The CSV has no event rows.",
            "Add events below the header before classifying.",
        )
        return result
    result.frame = frame
    for column in FEATURES:
        original = frame[column]
        blank = original.isna() | original.astype(str).str.strip().eq("")
        numeric = pd.to_numeric(original.mask(blank), errors="coerce")
        invalid = numeric.isna() & ~blank
        infinite = numeric.isin([np.inf, -np.inf])
        # CSV booleans are not physical measurements, even if a parser inferred bool dtype.
        boolean = original.map(lambda value: isinstance(value, (bool, np.bool_)))
        for index in frame.index[invalid | boolean]:
            result.add(
                int(index) + 1,
                column,
                "A numeric measurement is required.",
                "Enter a finite number, or leave empty/use -999 for missing data.",
            )
        for index in frame.index[infinite]:
            result.add(
                int(index) + 1,
                column,
                "Infinite values are invalid.",
                "Replace infinity with a finite measurement or a missing value.",
            )
        if column == "PRI_jet_num":
            bad_jets = numeric.notna() & ~numeric.isin([-999, 0, 1, 2, 3]) & ~infinite & ~invalid
            for index in frame.index[bad_jets]:
                result.add(
                    int(index) + 1,
                    column,
                    "Jet count must be 0, 1, 2, 3 or missing.",
                    "Use an allowed integer or leave empty/use -999.",
                )
        result.missing_cells += int((blank | numeric.eq(-999)).sum())
        # Preserve invalid cells in the preview; normalize only when all checks pass below.
    for name in sorted(set(frame.columns) & OUTPUT_COLUMNS):
        result.add(
            None,
            name,
            "This column is reserved for prediction output.",
            "Rename it to retain its original values; otherwise prediction output replaces it.",
            "warning",
        )
    if result.missing_cells:
        result.add(
            None,
            "Physics features",
            f"{result.missing_cells:,} missing measurements will use the saved imputer.",
            "No correction is needed if these values are genuinely unavailable.",
            "warning",
        )
    if result.valid:
        for column in FEATURES:
            series = frame[column]
            frame[column] = pd.to_numeric(
                series.mask(series.astype(str).str.strip().eq("")), errors="raise"
            )
    return result

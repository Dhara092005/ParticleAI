"""Streamlit Community Cloud entry point; the local research app remains separate."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.portfolio_ui import render  # noqa: E402

render()

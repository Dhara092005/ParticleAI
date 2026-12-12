"""Host the original app.py dashboard with explicit public viewer permissions."""

import os
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

os.environ["PARTICLEAI_PUBLIC_READONLY"] = "1"
runpy.run_path(str(Path(__file__).resolve().parents[2] / "app.py"), run_name="__main__")

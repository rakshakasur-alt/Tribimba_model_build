import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
# keep tests away from the user's real settings/add-ons/logs
os.environ["APPDATA"] = str(Path(__file__).resolve().parent / ".appdata")
os.environ["XDG_DATA_HOME"] = os.environ["APPDATA"]

import cutout  # noqa: E402
import depth  # noqa: E402

cutout.load = lambda *a: None  # the synthetic scans are cut out by colour: fast, and the same on every PC; test_cutout.py tests the AI
depth.use = lambda *a: None  # likewise: test_depth.py tests it

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# keep tests away from the user's real settings/add-ons/logs
os.environ["APPDATA"] = str(Path(__file__).resolve().parent / ".appdata")
os.environ["XDG_DATA_HOME"] = os.environ["APPDATA"]

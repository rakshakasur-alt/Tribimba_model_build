"""Shared helpers: version, app folders, safe file writes, logging, progress, privacy scrubbing."""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import re
import sys
import tempfile
from pathlib import Path

__version__ = "1.0.0"
APP_NAME = "Photogrammetry"
FORMAT_VERSION = 1  # scan.json layout; bump + migrate in load_scan() when it changes


def app_data_dir() -> Path:
    """Per-user data folder (settings, logs, add-ons, camera profiles, certificate). Never the install folder."""
    base = os.environ.get("APPDATA") if os.name == "nt" else os.environ.get("XDG_DATA_HOME")
    path = Path(base or Path.home() / ".local" / "share") / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_scans_dir() -> Path:
    """Where scans go when the user picked no folder."""
    return Path.home() / "Documents" / "Photogrammetry Scans"


def atomic_write_bytes(path: Path | str, data: bytes) -> None:
    """Write to a temp file in the same folder, then rename: a crash never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path | str, obj) -> None:
    """Write JSON the same safe way: a reader sees the old file or the new one, never half of it."""
    atomic_write_bytes(path, json.dumps(obj, indent=2, default=_json_default).encode("utf-8"))


def _json_default(o):
    """numpy arrays and numbers, and paths, as plain JSON."""
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def read_json(path: Path | str, default=None):
    """Read a JSON file; default when it is missing or damaged."""
    try:
        return json.loads(Path(path).read_text("utf-8"))
    except (OSError, ValueError):
        return default


_BAD_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def safe_name(name: str, fallback: str = "scan") -> str:
    """Turn user text into a folder/file name that cannot escape its folder or hit Windows reserved names."""
    name = _BAD_NAME.sub("_", name).strip(" .")[:80]
    if not name or name.upper() in _RESERVED or set(name) <= {"."}:
        return fallback
    return name


def unique_path(path: Path) -> Path:
    """'Mug.glb' -> 'Mug (2).glb' if it exists."""
    if not path.exists():
        return path
    i = 2
    while True:
        p = path.with_name(f"{path.stem} ({i}){path.suffix}")
        if not p.exists():
            return p
        i += 1


def scrub(text: str) -> str:
    """Remove the user's home path and user name from text before it leaves the PC (problem reports)."""
    home = str(Path.home())
    text = text.replace(home, "~").replace(home.replace("\\", "/"), "~")
    user = os.environ.get("USERNAME") or os.environ.get("USER")
    if user and len(user) > 2:
        text = re.sub(re.escape(user), "<user>", text, flags=re.IGNORECASE)
    return re.sub(r"[?&]t=[A-Za-z0-9_\-]+", "?t=<token>", text)


class _TokenFilter(logging.Filter):
    """Keeps the one-time code of the phone link out of the logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Blank the code out; the line itself is always logged."""
        if isinstance(record.msg, str):
            record.msg = re.sub(r"([?&]t=)[A-Za-z0-9_\-]+", r"\1<token>", record.msg)
        return True


def setup_logging(extra_file: Path | None = None, level=logging.INFO) -> None:
    """Rotating app log (5 x 1 MB) + optional per-scan build.log. Tokens are never written."""
    log_dir = app_data_dir() / "logs"
    log_dir.mkdir(exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    handlers = []
    if not any(getattr(h, "_app_log", False) for h in root.handlers):  # safe to call again to add a build.log
        h = logging.handlers.RotatingFileHandler(log_dir / "app.log", maxBytes=1_000_000, backupCount=5, encoding="utf-8")
        h._app_log = True
        handlers.append(h)
    if extra_file:
        extra_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(extra_file, encoding="utf-8"))
    for h in handlers:
        h.setFormatter(fmt)
        h.addFilter(_TokenFilter())
        root.addHandler(h)


STAGES = ["Loading photos", "Finding features", "Matching photos", "Solving cameras", "Cutting out the item",
          "Carving the shape", "Painting colours", "Saving files"]  # build stages, in order (the window lists them too)


class Progress:
    """Stage progress for humans (one updating line) or the GUI (--progress-json: one JSON object per line)."""

    def __init__(self, total_stages: int, json_mode: bool = False):
        self.total, self.json_mode, self.stage, self.name = total_stages, json_mode, 0, ""
        self.note = ""

    def start(self, stage: int, name: str) -> None:
        """Begin a stage of the build at 0 %."""
        self.stage, self.name, self.note = stage, name, ""
        self.update(0)

    def update(self, pct: float, note: str | None = None) -> None:
        """Show the percentage: a JSON line for the app, a bar in the terminal. note: a few words next to it (None keeps the last)."""
        self.last_pct = pct
        if note is not None:
            self.note = note
        if self.json_mode:
            print(json.dumps({"stage": self.stage, "of": self.total, "name": self.name, "pct": round(pct), "note": self.note}), flush=True)
        else:
            bar = "█" * int(pct / 10) + "░" * (10 - int(pct / 10))
            extra = f" · {self.note}" if self.note else ""
            sys.stdout.write(f"\rStage {self.stage}/{self.total}  {self.name:<22} {bar} {pct:3.0f}%{extra}    ")
            sys.stdout.flush()

    def done(self) -> None:
        """End the bar's line in the terminal."""
        if not self.json_mode:
            print()

    def event(self, **kw) -> None:
        """Extra machine-readable events (warnings, result) for the GUI."""
        if self.json_mode:
            print(json.dumps(kw, default=_json_default), flush=True)


class UserError(Exception):
    """A failure with a plain-language fix; shown to the user without a stack trace."""

"""Update check (at most daily) + verified install.

The only outgoing request the app makes on its own: GET the latest GitHub release. No personal data is sent
(generic User-Agent, no ids). An installer runs only if its SHA-256 matches the release's checksums.txt AND its
Authenticode signature is valid and from our publisher. Any failure: the download is deleted, nothing changes.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from util import UserError, __version__, app_data_dir, atomic_write_json, read_json

log = logging.getLogger(__name__)
UPDATE_REPO = ""  # "owner/repo" on GitHub; empty = update checks disabled (set when the project is published)
PUBLISHER = ""  # expected code-signing certificate subject, e.g. "CN=SignPath Foundation"; empty = refuse all installers
MAX_INSTALLER = 600 * 1024 * 1024
HEADERS = {"User-Agent": "Photogrammetry-updater", "Accept": "application/vnd.github+json"}


def _state_path() -> Path:
    """The file that remembers when the last check was."""
    return app_data_dir() / "update_state.json"


def vtuple(v: str) -> tuple[int, ...]:
    """"v1.2.3-beta" as (1, 2, 3)."""
    v = v.strip().lstrip("vV").split("-")[0]
    return tuple(int(x) if x.isdigit() else 0 for x in v.split("."))


def newer(remote: str, local: str = __version__) -> bool:
    """Is the remote version newer than this one?"""
    return vtuple(remote) > vtuple(local)


def due(hours: float = 24) -> bool:
    """Is it time for the next check?"""
    last = (read_json(_state_path(), {}) or {}).get("last_check", 0)
    return time.time() - last >= hours * 3600


def _get(url: str, limit: int) -> bytes:
    """Download at most `limit` bytes; more raises UserError."""
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise UserError("Update download is larger than expected.")
    return data


def check(force: bool = False) -> dict | None:
    """Newer release info, or None (disabled, not due, offline, or up to date). Never raises for network problems."""
    if not UPDATE_REPO or (not force and not due()):
        return None
    try:
        rel = json.loads(_get(f"https://api.github.com/repos/{UPDATE_REPO}/releases/latest", 1_000_000))
    except Exception as e:  # offline or GitHub down: silently skip, the app never needs internet
        log.info("update check skipped: %s", e)
        return None
    atomic_write_json(_state_path(), {"last_check": time.time()})
    tag = str(rel.get("tag_name", ""))
    if not tag or not newer(tag):
        return None
    prefix = f"https://github.com/{UPDATE_REPO}/releases/download/"
    assets = {a.get("name"): a for a in rel.get("assets", []) if str(a.get("browser_download_url", "")).startswith(prefix)}
    inst = next((a for n, a in assets.items() if n and n.startswith("PhotogrammetrySetup-") and n.endswith(".exe")), None)
    return {"version": tag.lstrip("vV"), "notes_url": rel.get("html_url", f"https://github.com/{UPDATE_REPO}/releases"),
            "installer": inst and {"name": inst["name"], "url": inst["browser_download_url"], "size": inst.get("size", 0)},
            "checksums": assets.get("checksums.txt", {}).get("browser_download_url")}


def parse_checksums(text: str) -> dict[str, str]:
    """'<sha256>  <file>' lines (sha256sum format) -> {file: sha256}."""
    out = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) == 2 and len(parts[0]) == 64:
            out[parts[1].lstrip("*")] = parts[0].lower()
    return out


def signature_ok(path: Path) -> bool:
    """Windows Authenticode: valid signature from our publisher."""
    if os.name != "nt" or not PUBLISHER:
        return False
    cmd = "$s = Get-AuthenticodeSignature -LiteralPath $env:PG_FILE; \"$($s.Status)|$($s.SignerCertificate.Subject)\""
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", cmd], capture_output=True, text=True,
                           timeout=60, env={**os.environ, "PG_FILE": str(path)}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return False
    status, _, subject = r.stdout.strip().partition("|")
    return status == "Valid" and PUBLISHER in subject


def download_and_verify(info: dict, progress=None) -> Path:
    """Download the installer and check it. info: as check() returns it; progress: a function that gets the percentage.

    Returns its path only when the checksum and the signature are both right; else the download is deleted and UserError raised."""
    import hashlib

    if os.name != "nt" or not info.get("installer") or not info.get("checksums"):
        raise UserError("This update must be installed by hand from the release page.")
    work = Path(tempfile.mkdtemp(prefix="pg-update-"))
    path = work / Path(info["installer"]["name"]).name
    try:
        sums = parse_checksums(_get(info["checksums"], 65536).decode("utf-8", "replace"))
        want = sums.get(path.name)
        h, got = hashlib.sha256(), 0
        req = urllib.request.Request(info["installer"]["url"], headers=HEADERS)
        with urllib.request.urlopen(req, timeout=30) as r, open(path, "wb") as f:
            while chunk := r.read(512 * 1024):
                got += len(chunk)
                if got > MAX_INSTALLER:
                    raise UserError("Update download is larger than expected.")
                h.update(chunk)
                f.write(chunk)
                if progress and info["installer"].get("size"):
                    progress(min(99, 100 * got / info["installer"]["size"]))
        if not want or h.hexdigest() != want:
            raise UserError("Update could not be verified (checksum mismatch). Your current version is kept.")
        if not signature_ok(path):
            raise UserError("Update could not be verified (signature). Your current version is kept.")
        return path
    except UserError:
        shutil.rmtree(work, ignore_errors=True)
        raise
    except OSError as e:
        shutil.rmtree(work, ignore_errors=True)
        raise UserError(f"Update download failed ({e}). Your current version is kept.") from None


def run_installer(path: Path) -> None:
    """Silent install; the installer closes this app and starts the new version when done."""
    subprocess.Popen([str(path), "/SILENT", "/NORESTART", "/CLOSEAPPLICATIONS"], close_fds=True)

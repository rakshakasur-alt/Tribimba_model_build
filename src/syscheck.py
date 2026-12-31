"""Specification check for the PC (and the phone when it connects), plus preset recommendation."""

from __future__ import annotations

import importlib.metadata as md
import os
import platform
import shutil
import socket
import sys
from pathlib import Path

GB = 1024**3
# RAM: the highest peaks measured on known dishes and a real scan of 78 photos (0.83, 1.07, 1.42) and a little more; disk: estimates
DISK_NEED_GB = {"draft": 0.3, "normal": 0.5, "high": 1.0}
RAM_NEED_GB = {"draft": 0.9, "normal": 1.1, "high": 1.6}
CARD_RAM_GB = 1.0  # more with the graphics card: its driver keeps a copy of the AI models


def _ver(pkg: str) -> str | None:
    """Installed version of a package, or None."""
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def _ge(v: str | None, need: tuple[int, ...]) -> bool:
    """Is version v at least `need`? None never is."""
    if not v:
        return False
    parts = []
    for p in v.split(".")[: len(need)]:
        digits = "".join(ch for ch in p if ch.isdigit())
        parts.append(int(digits or 0))
    return tuple(parts) >= need


def ram_gb() -> tuple[float, float]:
    """Memory of this PC in GB: (total, free now)."""
    import psutil

    vm = psutil.virtual_memory()
    return vm.total / GB, vm.available / GB


def lan_ip() -> str | None:
    """LAN address of this PC. UDP 'connect' to a private address sends no packet; it only picks the route."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            ip = s.getsockname()[0]
        return None if ip.startswith("127.") or ip == "0.0.0.0" else ip
    except OSError:
        return None


def port_free(port: int, host: str = "") -> bool:
    """Can the phone link listen on this port?"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def check_pc(scans_dir: Path, port: int = 8443, gui_info: dict | None = None) -> list[dict]:
    """Each line: name, status (ok / warn / fail), value, fix."""
    out = []

    def add(name, status, value, fix=""):
        out.append({"name": name, "status": status, "value": value, "fix": fix})

    rel = platform.release()
    if platform.system() == "Windows" and rel == "10" and int((platform.version().split(".") + ["0", "0"])[2]) >= 22000:
        rel = "11"  # Windows 11 still reports release "10"; build 22000+ is 11
    osname = f"{platform.system()} {rel}"
    ok_os = platform.system() in ("Windows", "Linux") and sys.maxsize > 2**32
    add("Operating system", "ok" if ok_os else "fail", f"{osname}, {'64' if sys.maxsize > 2**32 else '32'}-bit",
        "" if ok_os else "Needs 64-bit Windows 10/11 or Linux.")
    py_ok = sys.version_info >= (3, 11)
    add("Python", "ok" if py_ok else "fail", platform.python_version(), "" if py_ok else "Install Python 3.11 or newer.")

    cores = os.cpu_count() or 1
    add("CPU cores", "ok" if cores >= 4 else "warn" if cores >= 2 else "fail", str(cores),
        "" if cores >= 4 else "Builds will be slow; use Draft quality and Cool power." if cores >= 2 else "At least 2 cores needed.")

    total, free = ram_gb()
    add("Memory (RAM)", "ok" if total >= 7.5 else "warn" if total >= 3.5 else "fail", f"{total:.1f} GB total, {free:.1f} GB free",
        "" if total >= 7.5 else "Close other programs while building." if total >= 3.5 else "At least 4 GB RAM needed.")

    probe = scans_dir if scans_dir.exists() else scans_dir.anchor or Path.home()
    disk_free = shutil.disk_usage(probe).free / GB
    add("Free disk space", "ok" if disk_free >= 5 else "warn" if disk_free >= 2 else "fail", f"{disk_free:.1f} GB",
        "" if disk_free >= 5 else "Each scan needs about 0.3–0.5 GB; free some space or move the scans folder.")

    cv = _ver("opencv-python") or _ver("opencv-contrib-python")
    add("OpenCV", "ok" if _ge(cv, (4, 7)) else "fail", cv or "missing", "" if _ge(cv, (4, 7)) else "Reinstall the app (OpenCV 4.7+ needed).")
    if gui_info is not None:
        qt = _ver("PySide6") or _ver("PySide6-Essentials")
        add("Qt (PySide6)", "ok" if _ge(qt, (6, 4)) else "fail", qt or "missing", "" if _ge(qt, (6, 4)) else "PySide6 6.4+ needed for the 3D preview.")
        g = gui_info.get("graphics")
        add("Graphics for 3D preview", "ok" if g else "warn", g or "not available",
            "" if g else "The 3D preview is off; open models in MeshLab or Blender instead.")
        w, h = gui_info.get("screen", (0, 0))
        add("Screen", "ok" if w >= 1366 and h >= 768 else "warn", f"{w} × {h}", "" if w >= 1366 else "Smaller than 1366 × 768: some panels may need scrolling.")

    try:
        import addons

        for a in addons.status():
            if a["installed"]:
                add(f"Add-on: {a['title']}", "ok", f"v{a['installed']}")
    except Exception:
        pass

    ip = lan_ip()
    add("Network for phone", "ok" if ip else "warn", ip or "no Wi-Fi/LAN address",
        ("Windows asks once to allow the app on the network: choose 'Allow on private networks'." if platform.system() == "Windows" else
         f"If the phone can't open the page, allow the port in your firewall, e.g.: sudo ufw allow {port}/tcp") if ip else
        "Connect the PC and the phone to the same Wi-Fi (or the PC to the phone's hotspot).")
    pf = port_free(port)
    add(f"Port {port}", "ok" if pf else "fail", "free" if pf else "in use", "" if pf else "Close the other program using it, or change the port in Settings.")

    profiles = list((_profiles_dir()).glob("*.json"))
    add("Camera calibration", "ok" if profiles else "warn", f"{len(profiles)} profile(s)",
        "" if profiles else "Your camera calibrates itself on its first scan (point it at the mat), or use Tools → Calibrate.")
    return out


def _profiles_dir() -> Path:
    """The folder of the camera profiles; as calibrate.profiles_dir, without loading OpenCV."""
    from util import app_data_dir

    p = app_data_dir() / "cameras"
    p.mkdir(exist_ok=True)
    return p


def recommend() -> dict:
    """Default quality / power from the hardware. High is blocked below 4 GB RAM."""
    total, _ = ram_gb()
    return {
        "quality": "draft" if total < 3 else "normal",  # Normal is made for 4 GB and two cores (docs/targets.md)
        "power": "balanced",
        "high_allowed": total >= 3.5,
        "high_reason": "" if total >= 3.5 else f"High quality needs 4 GB RAM; this PC has {total:.1f} GB.",
    }


def prebuild_check(preset: str, scans_dir: Path, gpu: bool = False) -> list[str]:
    """Problems that would make a build fail; empty list = go. The user may override."""
    issues = []
    probe = scans_dir if scans_dir.exists() else Path.home()
    free_disk = shutil.disk_usage(probe).free / GB
    if free_disk < DISK_NEED_GB[preset] + 0.2:
        issues.append(f"Only {free_disk:.1f} GB free on disk; {preset} needs about {DISK_NEED_GB[preset]} GB. Free space or pick a lower quality.")
    _, free_ram = ram_gb()
    need = RAM_NEED_GB[preset] + CARD_RAM_GB * gpu
    if free_ram < need:
        issues.append(f"Only {free_ram:.1f} GB RAM free; {preset}{' with the graphics card' * gpu} needs about {need:.1f} GB. "
                      f"Close other programs{', untick the graphics card' * gpu} or pick a lower quality.")
    return issues


def check_phone(meta: dict) -> list[dict]:
    """meta from the phone page: width, height, sensors (bool), camera label."""
    w, h = int(meta.get("width", 0)), int(meta.get("height", 0))
    out = [{"name": "Phone camera", "status": "ok" if min(w, h) >= 720 else "warn", "value": f"{w} × {h} · {meta.get('label', '?')}",
            "fix": "" if min(w, h) >= 720 else "Camera stream is small; models will have less detail."}]
    s = bool(meta.get("sensors"))
    out.append({"name": "Phone motion sensors", "status": "ok" if s else "warn", "value": "yes" if s else "no",
                "fix": "" if s else "Coverage ring will be estimated from images instead (less exact)."})
    return out


def format_table(lines: list[dict]) -> str:
    """The checks as text for the terminal, each fix on its own line."""
    sym = {"ok": "✓ OK  ", "warn": "! WARN", "fail": "✗ FAIL"}
    rows = [f"{sym[r['status']]}  {r['name']:<24} {r['value']}" + (f"\n          → {r['fix']}" if r["fix"] else "") for r in lines]
    return "\n".join(rows)

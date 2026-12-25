"""Optional features, downloaded only when the user clicks Install (never bundled in the installer).

Trust: the manifest below is part of the signed app. A download is kept only if its SHA-256 matches the manifest;
the wheel is unpacked with path checks (nothing may land outside its folder) and moved into place atomically.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
import platform
import shutil
import socket
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from util import APP_NAME, UserError, app_data_dir

log = logging.getLogger(__name__)
ALLOWED_HOST = "https://files.pythonhosted.org/"
MANIFEST = {
    "usdz": {
        "title": "USDZ export", "package": "usd-core", "version": "26.11", "import": "pxr",
        "description": "Export USDZ for iPhone/iPad/Mac Quick Look and AR.", "license": "LicenseRef-TOST-1.0 (see the usd-core package)",
        "wheels": {
            "win_amd64": [("https://files.pythonhosted.org/packages/e1/ab/57b59e82faa614ef43f53aaaa0dabe610257474b82638bca461c2cc9c219/usd_core-26.11-cp311-none-win_amd64.whl",
                           "4bbf496be5c71d9e5ac98a91d631b03ea0c401e0c539abe3167cd77ab9742b20", 13069723)],
            "linux_x86_64": [("https://files.pythonhosted.org/packages/cb/3c/1f4161b2368ebb08c44e63620ae65d17c182b5a195db6b667b13545a539d/usd_core-26.11-cp311-none-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
                              "934edc9e11f276e93a45f5cca08fc6fb8f66d94c78ca788975cc62e7fd8b562e", 28836592)],
        },
    },
    "heic": {
        "title": "HEIC photos", "package": "pillow-heif", "version": "1.9.0", "import": "pillow_heif",
        "description": "Import iPhone HEIC photos.", "license": "BSD-3-Clause",
        "wheels": {
            "win_amd64": [("https://files.pythonhosted.org/packages/9e/47/f92066d8e955958c9a7f439e7005c92818f1fc20cf405d8a7dd8e14775cf/pillow_heif-1.9.0-cp311-cp311-win_amd64.whl",
                           "af12d3ac1f22c57878ad1f12283f4319b9d961a444fd896bdf23be2fa4bbb33a", 6633814)],
            "linux_x86_64": [("https://files.pythonhosted.org/packages/b6/30/f6c60d9bcfe712d7dee40a07c0bb9c0c493f89e867815a82a6fc1a9a7466/pillow_heif-1.9.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
                              "416980fbe79dac37ac1c3a7d19e638fde2b36c348748408f2515f3142ba0e945", 5745444)],
        },
    },
    "gpu": {
        "title": "GPU acceleration", "package": "pyopencl", "version": "2026.1.5", "import": "pyopencl",
        "description": "Let the graphics card (NVIDIA, AMD or Intel) do the heaviest build steps.",
        "license": "MIT (pyopencl, pytools, platformdirs), PSF-2.0 (typing_extensions), Apache-2.0 OR LGPL-2.1-or-later (siphash24)",
        "wheels": {  # pyopencl first (its download shows the progress), then what it imports
            "win_amd64": [("https://files.pythonhosted.org/packages/cc/1d/6d3c6a1710e9714ff61431aa0d144da385c0bd6b765797084ede04496c85/pyopencl-2026.1.5-cp311-cp311-win_amd64.whl",
                           "8bfe7455a2b22c5853996b2cfffc9371d1d4188a5506ebffb71bbbdb1b14ebbc", 717925),
                          ("https://files.pythonhosted.org/packages/6e/f2/3aac906223c7cecd04a5956ea8b4ee0a756d6792f2cbba46b76b643ecea8/siphash24-1.9-cp311-cp311-win_amd64.whl",
                           "9ce2d2c076c984696d656fb0ea81aaadfc145de90bf304e64a98bf08c034f47c", 76645)],
            "linux_x86_64": [("https://files.pythonhosted.org/packages/94/b0/858bc863cc15ef92dd1097daccfd9bc7828babd34b2a467739f4bc5460c0/pyopencl-2026.1.5-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl",
                              "9bb95a0ce2a4c4b2d68f1aa8648db1a30621fe10ed9130f4addd543a86e49e58", 825013),
                             ("https://files.pythonhosted.org/packages/39/d6/747742db3b0b23ddfd27135daf7ca6fb3b32a119e69abd492853caafc8ba/siphash24-1.9-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl",
                              "61eb4ba1cfe4950e89ef0bcaf3588fb554efa5b7ab3f75d17648a0582c204874", 103506)],
        },
    },
}
_PURE = [  # platform-independent wheels the GPU add-on also needs
    ("https://files.pythonhosted.org/packages/bb/45/32a4b57ff351213094a533067db1846494db9bba5f3348b75223b94f3d22/pytools-2026.1.1-py3-none-any.whl",
     "1f6d9a39c871b6dc761893373792f10b67886c83e38f2aa09b66e11f8c021436", 99212),
    ("https://files.pythonhosted.org/packages/f3/6a/0fa5bfa0587d7d9285b6d07bfbd1b27bd73cfd934119bd58998e77550c4d/platformdirs-4.16.0-py3-none-any.whl",
     "b1e850499b77dd0c1d949a34c72f54efa964c59e66eb94bcc9ea05ceeb33dc18", 95660),
    ("https://files.pythonhosted.org/packages/49/d3/b8441a820a491ddfc024b0b0cf0393375b75ea13866d9c66727e54c2fc80/typing_extensions-4.16.0-py3-none-any.whl",
     "481caa481374e813c1b176ada14e97f1f67a4539ce9cfeb3f350d78d6370c2e8", 45571),
]
for _w in MANIFEST["gpu"]["wheels"].values():
    _w += _PURE
_dll_handles: list = []  # keep add_dll_directory handles alive
_loaded: set[str] = set()


def addons_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA")
    p = Path(base) / APP_NAME / "addons" if os.name == "nt" and base else app_data_dir() / "addons"
    p.mkdir(parents=True, exist_ok=True)
    return p


def platform_tag() -> str | None:
    if sys.version_info[:2] != (3, 11):  # wheels are pinned to the bundled Python
        return None
    mach = platform.machine().lower()
    if os.name == "nt" and mach in ("amd64", "x86_64"):
        return "win_amd64"
    if sys.platform.startswith("linux") and mach == "x86_64":
        return "linux_x86_64"
    return None


def _versions(name: str) -> list[str]:
    d = addons_dir() / name
    return sorted((p.name for p in d.iterdir() if p.is_dir() and not p.name.startswith(".")), key=_vkey) if d.exists() else []


def _vkey(v: str):
    return tuple(int(x) if x.isdigit() else 0 for x in v.split("."))


def _pip_version(pkg: str) -> str | None:
    """Developer copy: a plain `pip install usd-core` is detected too."""
    try:
        from importlib.metadata import version

        return version(pkg)
    except Exception:
        return None


def _add_path(folder: Path) -> None:
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    if os.name == "nt":
        for d in {p.parent for p in folder.rglob("*.dll")}:
            try:
                _dll_handles.append(os.add_dll_directory(str(d)))
            except OSError:
                pass


def register() -> None:
    """At startup: make installed add-ons importable. A broken add-on is skipped with a log entry, never fatal."""
    for name in MANIFEST:
        try:
            marker = addons_dir() / f".remove-{name}"
            if marker.exists():  # removal asked last session while its files were in use
                shutil.rmtree(addons_dir() / name, ignore_errors=True)
                if not (addons_dir() / name).exists():
                    marker.unlink()
                continue
            vs = _versions(name)
            if vs:
                _add_path(addons_dir() / name / vs[-1])
                _loaded.add(name)
        except Exception:
            log.exception("add-on %s could not be registered; it is disabled", name)


def status() -> list[dict]:
    tag = platform_tag()
    out = []
    for name, m in MANIFEST.items():
        vs = _versions(name)
        inst = vs[-1] if vs else _pip_version(m["package"])
        wheels = m["wheels"].get(tag) if tag else None
        out.append({"name": name, "title": m["title"], "description": m["description"], "license": m["license"],
                    "installed": inst, "pinned": m["version"], "update": bool(vs) and _vkey(vs[-1]) < _vkey(m["version"]),
                    "available": wheels is not None, "size_mb": round(sum(w[2] for w in wheels or []) / 1e6, 1)})
    return out


def online(timeout: float = 3.0) -> bool:
    try:
        socket.create_connection(("files.pythonhosted.org", 443), timeout=timeout).close()
        return True
    except OSError:
        return False


def _open(url: str):
    return urllib.request.urlopen(url, timeout=30)  # honours the system proxy


def download(url: str, sha256: str, size: int, dest: Path, progress=None) -> None:
    """Stream to dest, hashing as it comes; anything that doesn't match the manifest is deleted."""
    if not url.startswith(ALLOWED_HOST):
        raise UserError("Add-on download address is not allowed.")
    h = hashlib.sha256()
    got = 0
    try:
        with _open(url) as r, open(dest, "wb") as f:
            while chunk := r.read(256 * 1024):
                got += len(chunk)
                if got > size:
                    raise UserError("Add-on download is larger than expected; it was discarded.")
                h.update(chunk)
                f.write(chunk)
                if progress:
                    progress.update(90 * got / size)
    except UserError:
        dest.unlink(missing_ok=True)
        raise
    except OSError as e:
        dest.unlink(missing_ok=True)
        raise UserError(f"Download failed ({e}). Check the internet connection and try again.") from None
    if h.hexdigest() != sha256 or got != size:
        dest.unlink(missing_ok=True)
        raise UserError("The add-on download could not be verified (checksum mismatch) and was deleted. Nothing was installed.")


def safe_extract(zip_path: Path, dest: Path, max_total: int = 1_500_000_000) -> None:
    """Unpack with path checks: no absolute paths, drive letters, '..' or links; total size capped (zip bombs)."""
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        infos = z.infolist()
        if sum(i.file_size for i in infos) > max_total:
            raise UserError("Add-on archive is too large; refused.")
        for i in infos:
            p = PurePosixPath(i.filename.replace("\\", "/"))
            if p.is_absolute() or ".." in p.parts or ":" in i.filename or (i.external_attr >> 16) & 0o170000 == 0o120000:
                raise UserError(f"Add-on archive contains an unsafe path ({i.filename}); refused.")
            target = (root / Path(*p.parts)).resolve() if p.parts else root
            if root != target and root not in target.parents:
                raise UserError(f"Add-on archive contains an unsafe path ({i.filename}); refused.")
        z.extractall(root)


def install(name: str, progress=None) -> str:
    if name not in MANIFEST:
        raise UserError(f"Unknown add-on '{name}'. Available: {', '.join(MANIFEST)}")
    m = MANIFEST[name]
    tag = platform_tag()
    if not tag or tag not in m["wheels"]:
        raise UserError(f"The {m['title']} add-on is not available for this system. Developers can run: pip install {m['package']}")
    wheels = m["wheels"][tag]
    size = sum(w[2] for w in wheels)
    base = addons_dir()
    (base / f".remove-{name}").unlink(missing_ok=True)
    if shutil.disk_usage(base).free < size * 5:
        raise UserError(f"Not enough free disk space for {m['title']} (needs about {size * 5 / 1e6:.0f} MB).")
    work = Path(tempfile.mkdtemp(prefix=".tmp-", dir=base))  # same drive -> the final rename is atomic
    try:
        unpacked = work / "unpacked"
        unpacked.mkdir()
        for n, (url, sha, wsize) in enumerate(wheels):  # every wheel checked; one bad one and nothing is installed
            whl = work / f"{n}.whl"
            download(url, sha, wsize, whl, progress if n == 0 else None)
            safe_extract(whl, unpacked)
        final = base / name / m["version"]
        final.parent.mkdir(exist_ok=True)
        if final.exists():
            shutil.rmtree(final)
        os.replace(unpacked, final)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    _add_path(final)
    try:
        importlib.invalidate_caches()
        importlib.import_module(m["import"])
    except Exception as e:
        shutil.rmtree(final, ignore_errors=True)
        raise UserError(f"{m['title']} was downloaded but does not load on this PC ({e}); it was removed.") from None
    for old in _versions(name):
        if old != m["version"]:
            shutil.rmtree(base / name / old, ignore_errors=True)
    _loaded.add(name)
    if progress:
        progress.update(100)
    log.info("installed add-on %s %s", name, m["version"])
    return m["version"]


def remove(name: str) -> str:
    if name not in MANIFEST:
        raise UserError(f"Unknown add-on '{name}'.")
    shutil.rmtree(addons_dir() / name, ignore_errors=True)
    loaded = name in _loaded or MANIFEST[name]["import"] in sys.modules
    if (addons_dir() / name).exists():  # files in use (Windows): finish at next start, never load the leftovers
        (addons_dir() / f".remove-{name}").touch()
    if (addons_dir() / name).exists() or loaded:
        return f"{MANIFEST[name]['title']} will be removed completely after a restart."
    return f"{MANIFEST[name]['title']} removed."


def update_all(progress=None) -> list[str]:
    """After an app update pins newer add-on versions: update the ones the user installed (same checks)."""
    done = []
    if not any(s["update"] for s in status()) or not online():
        return done
    for s in status():
        if s["update"]:
            try:
                install(s["name"], progress)
                done.append(s["name"])
            except UserError as e:
                log.warning("add-on update %s failed: %s", s["name"], e)
    return done

# PyInstaller one-folder build:  pyinstaller installer/photogrammetry.spec   (from the project folder; paths below start at this file)
# The same Photogrammetry.exe runs the window, and (with --cli) the build/export jobs the window starts.
# Add-ons (usd-core, pillow-heif) are deliberately NOT bundled; the app downloads them on request.
import sys

from PyInstaller.utils.hooks import collect_submodules, copy_metadata
from PyInstaller.utils.hooks.qt import pyside6_library_info

hidden = ["main", "lxml.etree", "skimage.measure", "scipy.optimize", "scipy.sparse.csgraph", "xatlas", "fast_simplification", "psutil",
          "PySide6.QtQuick3D", "PySide6.QtQuickWidgets"] + collect_submodules("trimesh.exchange")

# reads the .glb files for the 3D view; only viewer.qml asks for it, and PyInstaller does not look in there: 1.0.0 went out without it
importer = pyside6_library_info.collect_plugins("assetimporters")
if not importer:
    raise SystemExit("Qt's assetimporters plugin was not found: the 3D view would stay empty")

a = Analysis(
    ["../src/app.py"],
    pathex=["../src"],
    binaries=[("../src/core/*.dll" if sys.platform == "win32" else "../src/core/*.so", "core"), *importer],  # python src/native.py compiles them first
    datas=[("../src/viewer.qml", "."), ("../src/phone.html", "."), ("../docs/*.md", "docs"), ("../README.md", "."), ("../LICENSE", "."), ("../THIRD_PARTY_NOTICES.txt", "."),
           ("../src/models/*.onnx*", "models"),  # python src/cutout.py downloads them first
           *copy_metadata("opencv-python"), *copy_metadata("PySide6-Essentials")],  # their versions, for Tools > Check my PC
    hiddenimports=hidden,
    excludes=["tkinter", "pytest", "ruff", "usd", "pxr", "pillow_heif", "matplotlib", "IPython", "sympy", "mpmath",
              "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.Qt3DCore",
              "PySide6.Qt3DRender", "PySide6.QtMultimedia", "PySide6.QtPdf", "PySide6.QtCharts", "PySide6.QtDataVisualization",
              "PySide6.QtBluetooth", "PySide6.QtSensors", "PySide6.QtSerialPort", "PySide6.QtLocation", "PySide6.QtPositioning"],
    noarchive=False,
)
if sys.platform != "win32":  # the graphics drivers of a newer system need its own, newer copies: with ours the window crashes
    a.binaries = [b for b in a.binaries if not b[0].startswith(("libstdc++.", "libgcc_s."))]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="Photogrammetry", console=False, version=None, icon=None)
coll = COLLECT(exe, a.binaries, a.datas, name="Photogrammetry")

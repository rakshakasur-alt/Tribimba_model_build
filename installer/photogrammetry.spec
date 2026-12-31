# PyInstaller one-folder build:  pyinstaller installer/photogrammetry.spec   (from the project folder; paths below start at this file)
# The same Photogrammetry.exe runs the window, and (with --cli) the build/export jobs the window starts.
# Add-ons (usd-core, pillow-heif) are deliberately NOT bundled; the app downloads them on request.
import sys

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

hidden = ["main", "lxml.etree", "skimage.measure", "scipy.optimize", "scipy.sparse.csgraph", "xatlas", "fast_simplification", "psutil",
          "PySide6.QtQuick3D", "PySide6.QtQuickWidgets"] + collect_submodules("trimesh.exchange")

a = Analysis(
    ["../src/app.py"],
    pathex=["../src"],
    binaries=[("../src/core/*.dll" if sys.platform == "win32" else "../src/core/*.so", "core")],  # python src/native.py compiles them first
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

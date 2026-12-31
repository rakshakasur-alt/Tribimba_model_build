"""The heavy arithmetic, compiled from core/*.cpp: runs on any 64-bit processor, needs no graphics card and hardly any memory.

    python src/native.py     compiles it (needs: pip install ziglang, a complete C++ compiler)
"""

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent / "core"
# v2: every 64-bit processor since 2009, also the cheap ones without AVX; v3: those with AVX2 (2013 and later), a third faster
FILES = {v: HERE / f"core_{v}.{'dll' if sys.platform == 'win32' else 'so'}" for v in ("v2", "v3")}
AVX2_FMA3 = 11, 12  # OpenCV's numbers for them
_lib = None


def lib() -> ctypes.CDLL:
    """The compiled library, loaded once: the AVX2 one where the processor can run it. Raises RuntimeError when it is not compiled yet."""
    global _lib
    if _lib is None:
        file = FILES["v3" if all(map(cv2.checkHardwareSupport, AVX2_FMA3)) else "v2"]
        if not file.exists():
            raise RuntimeError(f"{file.name} is missing: run  python src/native.py  once (needs  pip install ziglang).")
        _lib = ctypes.CDLL(str(file))
    return _lib


def ptr(a: np.ndarray | None):
    """Pointer to an array's data. The array must be C-ordered and outlive the call."""
    if a is None:
        return None
    assert a.flags.c_contiguous
    return a.ctypes.data_as(ctypes.POINTER(np.ctypeslib.as_ctypes_type(a.dtype)))


def ptrs(arrays: list, dtype) -> ctypes.Array:
    """An array of pointers, one per array (None: null)."""
    kind = ctypes.POINTER(np.ctypeslib.as_ctypes_type(dtype))
    return (kind * len(arrays))(*[ptr(a) for a in arrays])


def build() -> None:
    """Compile core/*.cpp twice: for processors with AVX2 (v3) and for all others (v2)."""
    import subprocess

    fpic = [] if sys.platform == "win32" else ["-fPIC"]
    for v, file in FILES.items():
        subprocess.run([sys.executable, "-m", "ziglang", "c++", "-O3", "-ffast-math", f"-mcpu=x86_64_{v}", "-shared", "-s", *fpic, "-o", str(file),
                        *map(str, sorted(HERE.glob("*.cpp")))], check=True)
    for f in HERE.iterdir():
        if f.suffix in (".lib", ".pdb"):
            f.unlink()


if __name__ == "__main__":
    build()
    print("ready:", *(f.name for f in FILES.values()))

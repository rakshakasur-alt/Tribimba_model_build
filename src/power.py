"""Keep the PC cool, quiet and usable: thread cap, low priority, work/rest duty cycle, Linux heat pause.

setup() must run BEFORE numpy / cv2 are imported, because their thread pools read these variables at import.
"""

from __future__ import annotations

import glob
import os
import time

MODES = {"full": (1.0, 1.0), "balanced": (None, 0.8), "cool": (0.5, 0.55)}  # (share of cores, duty)
FEW = 2  # cores for a build without the graphics card, also on a big PC: it is made for these, and leaves the rest of the PC free
_duty = 1.0
_cooling = False


def threads_for(mode: str) -> int:
    """How many threads a power mode may use on this PC: "full" all, "balanced" all but one, "cool" half."""
    cores = os.cpu_count() or 1
    share, _ = MODES[mode]
    return max(min(cores, 2), cores - 1) if share is None else max(1, int(cores * share))


def setup(mode: str = "balanced", most: int | None = None) -> int:
    """most: no more cores than this."""
    global _duty
    if mode not in MODES:
        raise ValueError(f"power mode must be one of {', '.join(MODES)}")
    n = min(threads_for(mode), most or os.cpu_count() or 1)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(n)
    os.environ["OPENBLAS_NUM_THREADS"] = str(min(n, 2))  # it reserves ~60 MB per thread; the solver is no faster with more
    os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"  # OpenCV would load the graphics drivers (0.2 GB) and hardly use them
    _duty = MODES[mode][1]
    try:
        import psutil

        p = psutil.Process()
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
        if most:  # xatlas starts a thread for every core it sees, whatever it is told
            mine = p.cpu_affinity()
            p.cpu_affinity(mine[:: max(1, len(mine) // (psutil.cpu_count(logical=False) or len(mine)))][:most])  # real cores, not two halves of one
    except Exception:  # priority is a nicety; never fail a build over it
        pass
    try:
        import cv2

        cv2.setNumThreads(n)
    except Exception:
        pass
    return n


def _cpu_temp_c() -> float | None:
    """The hottest temperature sensor in degrees Celsius, or None when there is none to read."""
    # shortcut: Linux only; Windows needs admin/vendor drivers for temperatures, so duty cycling is used alone there
    temps = []
    for f in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            temps.append(int(open(f).read().strip()) / 1000)
        except (OSError, ValueError):
            pass
    return max(temps) if temps else None


def rest(work_seconds: float, progress=None) -> None:
    """Call between chunks of heavy work. Sleeps so average load matches the mode; pauses while the CPU is too hot."""
    global _cooling
    if _duty < 1.0 and work_seconds > 0:
        time.sleep(work_seconds * (1 / _duty - 1))
    t = _cpu_temp_c()
    if t is not None and t > 85:
        _cooling = True
        if progress:
            progress.update(progress_pct(progress), "cooling pause")
        while (t := _cpu_temp_c()) is not None and t > 70:
            time.sleep(5)
        _cooling = False
        if progress:
            progress.update(progress_pct(progress), "")


def progress_pct(progress) -> float:
    """The percentage shown last, to keep the bar where it is during a pause."""
    return getattr(progress, "last_pct", 0)


class Chunk:
    """with Chunk(progress): ...heavy work...  -> rests afterwards in proportion to the time spent."""

    def __init__(self, progress=None):
        self.progress = progress

    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        rest(time.perf_counter() - self.t0, self.progress)
        return False

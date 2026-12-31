"""Measure real scans, to compare the build before and after a change (not a test: it takes minutes per scan).

    python benchmarks/score_scans.py <scans folder> --work <empty folder> [--quality normal] [--main other/main.py] [--refs <folder>] [--only TEXT]
                                 [--cores 4]

Builds a fresh copy of every scan in --work (the originals are only read) and prints one line each: photos placed, size,
time and peak memory per stage, and how well the cut-outs match hand-made ones (<refs>/<scan>/<photo>.png, white = item).
--cores: like a small PC, only so many processor cores and no graphics card.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

HERE = Path(__file__).resolve().parent


# a small PC: the build sees and gets only the first cores (os.cpu_count sets its thread counts)
FEW_CORES = "import os, runpy, sys; n = int(sys.argv.pop(1)); os.cpu_count = lambda: n; import psutil; psutil.Process().cpu_affinity(list(range(n))); " \
            "sys.argv.pop(0); sys.path.insert(0, os.path.dirname(os.path.abspath(sys.argv[0]))); runpy.run_path(sys.argv[0], run_name='__main__')"


def along_sides(model: Path, height: float) -> list[float] | None:
    """Width and depth measured along the item's own sides, from the middle of its height, in the report's unit."""
    if not model.exists():
        return None
    v = np.load(model)["verts"]
    z = v[:, 2] - v[:, 2].min()
    mid = v[(z > 0.3 * z.max()) & (z < 0.7 * z.max()), :2].astype(np.float32)
    return sorted(round(float(x * height / z.max()), 1) for x in cv2.minAreaRect(mid)[1]) if len(mid) > 3 else None


def widest_gap(frames: list[dict]) -> int | None:
    """Largest turn without a photo, in degrees, over all rounds together."""
    h = sorted(f["heading"] % 360 for f in frames if f.get("heading") is not None)
    return round(max(b - a for a, b in zip(h, [*h[1:], h[0] + 360]))) if len(h) > 1 else None


def peak_run(cmd, log: Path) -> tuple[int, dict[str, float]]:
    """Exit code and, per build stage, the peak memory (GB, with what was swapped out) of a build and its children."""
    peaks: dict[str, int] = {}
    with open(log, "wb") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, "APPDATA": str(HERE / ".appdata"), "XDG_DATA_HOME": str(HERE / ".appdata")})
        while p.poll() is None:
            total = 0
            try:
                running = [psutil.Process(p.pid), *psutil.Process(p.pid).children(recursive=True)]
            except psutil.Error:  # it ended just now
                break
            for q in running:
                try:
                    m = q.memory_info()
                    total += m.private if hasattr(m, "private") else m.rss - m.shared  # Linux: without the libraries, as on Windows
                except psutil.Error:
                    pass
            stage = re.findall(rb'"name": "([^"]+)"', log.read_bytes()[-2000:]) or [b"Starting"]
            peaks[stage[-1].decode()] = max(peaks.get(stage[-1].decode(), 0), total)
            time.sleep(0.25)
    return p.wait(), {k: round(v / 1024**3, 2) for k, v in peaks.items()}


def outline_score(masks: Path, refs: Path) -> dict:
    """Overlap with the hand-made cut-outs (1 = the same) and how much of the cut-out is background."""
    iou, extra = [], []
    for ref in sorted(refs.glob("*.png")):
        r = cv2.imread(str(ref), cv2.IMREAD_GRAYSCALE) > 127
        m = cv2.imread(str(masks / ref.name), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue  # left out by the build (see "photos" and "outlines")
        m = cv2.resize(m, r.shape[::-1], interpolation=cv2.INTER_NEAREST) > 127
        iou.append((m & r).sum() / max((m | r).sum(), 1))
        extra.append((m & ~r).sum() / max(r.sum(), 1))
    return {"iou": round(float(np.mean(iou)), 3), "worst": round(float(np.min(iou)), 3), "extra": round(float(np.mean(extra)), 3), "n": len(iou)} if iou else {}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("scans", type=Path)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--quality", default="normal")
    p.add_argument("--main", default=str(HERE.parent / "src" / "main.py"))
    p.add_argument("--refs", type=Path)
    p.add_argument("--only", default="")
    p.add_argument("--extra", default="", help="more build arguments, e.g. '--until 5'")
    p.add_argument("--cores", type=int, help="imitate a small PC: this many processor cores, no graphics card")
    a = p.parse_args()
    start = [sys.executable, "-c", FEW_CORES, str(a.cores)] if a.cores else [sys.executable]
    few = ["--no-gpu" if a.cores else "--gpu"]
    a.work.mkdir(parents=True, exist_ok=True)
    for src in sorted(d for d in a.scans.iterdir() if (d / "scan.json").is_file() and a.only in d.name):
        dst = a.work / src.name
        dst.mkdir()  # fails if it exists: never build over an earlier result
        shutil.copytree(src / "frames", dst / "frames")
        for f in ("scan.json", "frames.json"):
            shutil.copy2(src / f, dst / f)
        known = json.loads((src / "scan.json").read_text("utf-8")).get("known")
        t0 = time.perf_counter()
        code, peaks = peak_run([*start, a.main, "build", str(dst), "--quality", a.quality, "--power", "full", "--force", "--no-box",
                               "--formats", "glb,stl", "--progress-json", *few, *(["--known", known] if known else []), *a.extra.split()], a.work / f"{src.name}.log")
        row = {"scan": src.name, "exit": code, "gap": widest_gap(json.loads((dst / "frames.json").read_text("utf-8"))),
               "total_s": round(time.perf_counter() - t0), "peak_gb": max(peaks.values()), "peaks": peaks}
        rep = dst / "out" / "report.json"
        if rep.exists():
            r = json.loads(rep.read_text("utf-8"))
            row |= {"photos": f"{r['photos']['used']}/{r['photos']['total']}", "outlines": len(list((dst / "masks").glob("*.png"))), "size": r["size"],
                    "sides": along_sides(dst / "cache" / "model.npz", r["size"]["height"]), "cutout_by": r.get("cutout"),
                    "shape_by": r.get("shape"), "groups": r["photos"].get("groups"),
                    "verdict": r.get("verdict"), "error_px": r["reprojection_px"], "triangles": r["triangles"], "times": r["times_s"]}
        if a.refs and (a.refs / src.name).is_dir():
            row["cutout"] = outline_score(dst / "masks", a.refs / src.name)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()

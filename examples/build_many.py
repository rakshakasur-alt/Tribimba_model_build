"""Build many items in one go, one folder of photos each, and list the results in a table (results.csv).

    python examples/build_many.py <folder with one folder of photos per item> <folder for the scans> [more build options]
    python examples/build_many.py photos scans --quality high --formats glb,stl

The items stand on the printed mat. Without it the app must be told where the item is on the first photo: add --box x,y,width,height (pixels, the same
for all items) and --known height=95mm for the size.

It shows how another program drives the app: start `main.py ... --progress-json`, read one JSON object per line while it works,
look at the exit code, then read out/report.json. The photos are copied, never changed.
"""

import csv
import json
import subprocess
import sys
from pathlib import Path

MAIN = Path(__file__).resolve().parents[1] / "src" / "main.py"


def build(photos: Path, scans: Path, options: list[str]) -> dict:
    """Build one item. Returns its row of the table; a failed one says why instead of stopping the others."""
    row = {"item": photos.name, "result": "failed", "note": ""}
    scan = None
    cmd = [sys.executable, MAIN, "build", photos, "--scans-dir", scans, "--force", "--no-box", "--progress-json", *options]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, encoding="utf-8") as job:
        for line in job.stdout:
            if not line.startswith("{"):
                continue
            d = json.loads(line)
            if "pct" in d:
                print(f"\r{photos.name}: {d['name']} {d['pct']} %          ", end="", flush=True)
            elif d.get("event") == "imported":
                scan = Path(d["scan"])
            elif d.get("event") == "error":
                row["note"] = d["message"]
    print()
    if job.returncode == 0 and scan:
        r = json.loads((scan / "out" / "report.json").read_text("utf-8"))
        row |= {"result": r["verdict"]["status"], "photos": f"{r['photos']['used']}/{r['photos']['total']}", "seconds": r["total_s"], **r["size"],
                "note": " ".join(r["verdict"]["problems"] + r["warnings"]), "folder": str(scan / "out")}
    return row


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    source, scans = Path(sys.argv[1]), Path(sys.argv[2])
    scans.mkdir(parents=True, exist_ok=True)
    rows = [build(d, scans, sys.argv[3:]) for d in sorted(source.iterdir()) if d.is_dir()]
    with open(scans / "results.csv", "w", newline="", encoding="utf-8-sig") as f:  # with a mark, so that Excel reads it as UTF-8
        w = csv.DictWriter(f, ["item", "result", "photos", "seconds", "width", "depth", "height", "unit", "note", "folder"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} items, table: {(scans / 'results.csv').resolve()}")

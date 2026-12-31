"""Try the app without a camera: draw 40 photos of a bowl of curry, build a 3D model from them and show what came out.

    python examples/demo.py                          a full bowl, into ./demo
    python examples/demo.py --item plate --to D:/demo

The item exists only in the computer, so its true shape is known: `python benchmarks/truth.py` measures how close a build comes.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--item", default="curry", help="bowl, mug, box, vase, plate, dinner, curry, thali or white")
p.add_argument("--to", type=Path, default=Path("demo"), help="folder for the photos and the model")
p.add_argument("--quality", default="draft", choices=("draft", "normal", "high"))
a = p.parse_args()

a.to.mkdir(parents=True, exist_ok=True)
print("Drawing the photos ...")
subprocess.run([sys.executable, ROOT / "benchmarks" / "truth.py", "--work", a.to, "--only", a.item, "--make-only"], check=True)
scan = a.to / a.item
built = subprocess.run([sys.executable, ROOT / "src" / "main.py", "build", scan, "--quality", a.quality, "--formats", "glb,obj", "--force", "--no-box"])
if built.returncode:
    sys.exit(built.returncode)

report = json.loads((scan / "out" / "report.json").read_text("utf-8"))
print(f"\nPhotos used: {report['photos']['used']} of {report['photos']['total']}, checked as: {report['verdict']['status']}")
print(f"Open this in any 3D viewer: {(scan / 'out' / 'model.glb').resolve()}")

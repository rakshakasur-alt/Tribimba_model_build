"""Did the installed app build a good model of the photos?  python installer/check_build.py <scan folder>   (used by the release workflow)"""

import json
import sys
from pathlib import Path

out = Path(sys.argv[1]) / "out"
report = json.loads((out / "report.json").read_text("utf-8"))
print({k: report.get(k) for k in ("size", "cutout", "shape", "verdict", "total_s")})
assert (out / "model.glb").stat().st_size > 100_000, "no model"
assert report["cutout"] == "AI" and "AI" in report["shape"], "the AI models did not run"
assert report["verdict"]["status"] == "good", "not a good model"
assert abs(report["size"]["width"] - 154) < 5, "not the true width (154 mm)"

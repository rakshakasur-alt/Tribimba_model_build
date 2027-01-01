"""Command line: check · mat · calibrate · capture · import · build · export · addon.

The desktop app runs build/import/export as a child process of this file with --progress-json, so the window
never freezes and the power settings apply before numpy loads.
"""

from __future__ import annotations

import sys

import power

HEAVY = {"build", "import", "export"}


def _early_power() -> None:
    """Thread caps must be set before numpy/cv2 are imported, so read --power and --gpu straight from argv."""
    if len(sys.argv) < 2 or sys.argv[1] not in HEAVY:
        return
    mode = "balanced"
    for i, a in enumerate(sys.argv):
        if a == "--power" and i + 1 < len(sys.argv):
            mode = sys.argv[i + 1]
        elif a.startswith("--power="):
            mode = a.split("=", 1)[1]
    if mode in power.MODES:
        power.setup(mode, power.FEW if sys.argv[1] == "build" and "--gpu" not in sys.argv else None)


_early_power()

import argparse  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from util import (  # noqa: E402
    FORMAT_VERSION,
    STAGES,
    Progress,
    UserError,
    __version__,
    atomic_write_bytes,
    atomic_write_json,
    default_scans_dir,
    read_json,
    safe_name,
    setup_logging,
)

log = logging.getLogger("main")
import params  # noqa: E402
from params import QUALITY  # noqa: E402

ALGO = 33  # bump when a stage changes its results, so old caches are rebuilt
MESH_ALGO = 28


def _tty(a) -> bool:
    """Is there a person at the keyboard to ask?"""
    return sys.stdin.isatty() and not getattr(a, "progress_json", False)


def _ask(question: str) -> str:
    """The answer in lower case; "" when nobody can give one (Windows takes an empty input for a terminal)."""
    try:
        return input(question).strip().lower()
    except EOFError:
        return ""


def _scans_dir(a) -> Path:
    """The folder of the scans: --scans-dir, else the usual one."""
    return Path(a.scans_dir) if getattr(a, "scans_dir", None) else default_scans_dir()


# ---------------------------------------------------------------- check / mat / calibrate / capture


def cmd_check(a) -> None:
    """`check`: can this PC run the app, and at which settings?"""
    import syscheck

    lines = syscheck.check_pc(_scans_dir(a), a.port)
    print(syscheck.format_table(lines))
    rec = syscheck.recommend()
    print(f"\nRecommended: quality {rec['quality']}, power {rec['power']}." + (f" {rec['high_reason']}" if rec["high_reason"] else ""))


def cmd_mat(a) -> None:
    """`mat`: write the printable mat."""
    import mat

    try:
        out = Path(a.output or f"mat_{safe_name(a.paper)}.pdf")
        _, lay = mat.make_pdf(a.paper, a.margin, out)
    except ValueError as e:
        raise UserError(str(e)) from None
    kind = "1 page (single sheet)" if lay["single"] else f"{lay['pages']} tiles ({lay['rows']} × {lay['cols']}) + cover page"
    print(f"Saved {out} · {kind}\nPrint at 'Actual size / 100%'. Check the 100 mm bar with a ruler; if it is off, "
          f"pass --square-mm (e.g. 49.6) to calibrate/build.")


def _phone_window(sess, port: int, title: str) -> None:
    """QR code until the phone connects, then a live mirror with the same overlay. Closes on Finish or q."""
    import cv2

    import capture
    import phone

    srv = phone.PhoneServer(*phone.session_handlers(sess), port=port)
    try:
        url = srv.start()
    except OSError as e:
        raise UserError(f"Could not start the phone link on port {port} ({e.strerror}). Close other copies of the app or pick another port with --port.") from None
    print("Scan the QR code with your phone (same Wi-Fi). Accept the one-time certificate warning.")
    qr = phone.qr_image(url, 420)
    try:
        while not sess.finished:
            if sess.last_frame is None:
                view = cv2.copyMakeBorder(qr, 0, 50, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                cv2.putText(view, "Waiting for phone...", (20, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
            else:
                view = capture.draw_overlay(sess.last_frame.copy(), dict(sess.state))
                s = 900 / max(view.shape[:2])
                view = cv2.resize(view, None, fx=s, fy=s) if s < 1 else view
            cv2.imshow(title, view)
            if (cv2.waitKey(50) & 0xFF) == ord("q"):
                break
    finally:
        srv.stop()
        cv2.destroyAllWindows()


def cmd_calibrate(a) -> None:
    """`calibrate`: measure a camera's lens, live or from a folder of mat photos."""
    import calibrate
    import capture

    if a.folder:
        prof = calibrate.calibrate_folder(Path(a.folder), a.name, a.square_mm)
    else:
        if a.source == "webcam":
            sess = capture.run_webcam(None, a.camera, "calibrate", a.square_mm, a.name)
        else:
            sess = capture.CaptureSession(None, "phone", "calibrate", a.square_mm, a.name)
            print("Point the camera at the mat and move slowly around it. Photos are taken and the calibration finishes on its own.")
            _phone_window(sess, a.port, "Calibrate (q = stop early)")
        prof = sess.finish_calibration()
    good = "good" if prof["rms_px"] < 1 else "high: retake with sharper photos from more angles"
    print(f"Saved camera profile '{prof['name']}' · accuracy {prof['rms_px']:.2f} px ({good}) · {prof['views']} views")


def cmd_capture(a) -> None:
    """`capture`: scan with a phone or webcam, without the desktop app."""
    import capture
    import ingest

    scans = _scans_dir(a)
    if a.into:
        folder = Path(a.into)
        ingest.load_scan(folder)
    else:
        folder = ingest.create_scan(scans, a.name or time.strftime("Scan %Y-%m-%d %H%M"), {"type": a.source})
    if a.source == "webcam":
        sess = capture.run_webcam(folder, a.camera, "scan", a.square_mm, diagnostics=a.diagnostics)
    else:
        sess = capture.CaptureSession(folder, "phone", "scan", a.square_mm, diagnostics=a.diagnostics)
        _phone_window(sess, a.port, "Capture (q = stop)")
    n = len(ingest.load_frames_meta(folder))
    missing = sess.incomplete_steps()
    print(f"Saved {n} photos in {folder}" + (f" · steps {missing} not complete" if missing else ""))
    print(f'Build it with:  python src/main.py build "{folder}"')


# ---------------------------------------------------------------- import


def _ask_box(folder: Path) -> None:
    """CLI only: draw the item box on the first frame (Enter with no box = rely on the mat)."""
    import cv2

    import ingest

    frames = ingest.load_frames_meta(folder)
    img = ingest.read_image(folder / "frames" / frames[0]["file"])
    s = min(1.0, 1200 / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=s, fy=s) if s < 1 else img
    try:
        x, y, w, h = cv2.selectROI("Draw a box around the item, Enter (Esc = skip if the mat is used)", small, showCrosshair=True)
    finally:
        cv2.destroyAllWindows()
    if w > 0 and h > 0:
        _set_box(folder, [x / s, y / s, w / s, h / s])


def _set_box(folder: Path, rect) -> None:
    """Note the box drawn around the item on the first photo."""
    import ingest

    frames = ingest.load_frames_meta(folder)
    meta = ingest.load_scan(folder)
    meta["box"] = {"file": frames[0]["file"], "rect": [round(float(v), 1) for v in rect]}
    ingest.save_scan(folder, meta)


def _parse_box(text: str | None):
    """"x,y,width,height" as four numbers, None when empty. Raises UserError for anything else."""
    if not text:
        return None
    try:
        box = [float(v) for v in text.split(",")]
    except ValueError:
        box = []
    if len(box) != 4 or box[2] <= 0 or box[3] <= 0:
        raise UserError("--box must be x,y,width,height in pixels of the first photo, e.g. 400,300,800,900")
    return box


def do_import(a, paths: list[Path]) -> Path:
    """Make a scan from photos, a folder or one video, or add photos to the scan --into. Returns its folder.

    A new folder is deleted again when the import fails; the originals are never touched."""
    import ingest

    photos, videos, bad = ingest.split_drop(paths)
    prog = Progress(1, a.progress_json)
    for b in bad:
        prog.event(event="warning", text=f"Skipped {b.name}: not a supported photo or video")
        if not a.progress_json:
            print(f"Skipped {b.name}: not a supported photo or video")
    if photos and videos:
        raise UserError("Drop photos or one video, not both.")
    if len(videos) > 1:
        raise UserError("One video per scan: import the videos one at a time.")
    if not photos and not videos:
        raise UserError("No supported photos (JPG, PNG, TIFF, BMP, HEIC) or videos (MP4, MOV, AVI, MKV) found.")
    box = _parse_box(getattr(a, "box", None))
    if getattr(a, "into", None):
        folder = Path(a.into)
        ingest.load_scan(folder)
        if videos:
            raise UserError("Videos can't be added to an existing scan; import the video as a new scan.")
        prog.start(1, "Adding photos")
        res = ingest.import_photos(folder, photos, prog, min_photos=1)
    else:
        first = paths[0]
        name = a.name or (videos[0].stem if videos else (first.name if first.is_dir() else first.parent.name))
        folder = ingest.create_scan(_scans_dir(a), name, {"type": "video" if videos else "photos"})
        prog.start(1, "Picking keyframes" if videos else "Importing photos")
        try:
            res = ingest.import_video(folder, videos[0], prog) if videos else ingest.import_photos(folder, photos, prog)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)  # a folder we just created: never leave a broken scan behind
            raise
    prog.update(100)
    prog.done()
    if box:
        _set_box(folder, box)
    elif not getattr(a, "into", None) and _tty(a) and not a.no_box:
        _ask_box(folder)
    for w in res["warnings"]:
        prog.event(event="warning", text=w)
    prog.event(event="imported", scan=str(folder), kept=res["kept"], rejected=res["rejected"])
    if not a.progress_json:
        print(f"{res['kept']} photos kept, {res['rejected']} rejected → {folder}")
        for w in res["warnings"]:
            print("Warning:", w)
    return folder


def cmd_import(a) -> None:
    """`import`: make a scan without building it."""
    do_import(a, [Path(p) for p in a.inputs])


# ---------------------------------------------------------------- build helpers


def _key(**kw) -> str:
    """A short fingerprint of all that a step's result depends on. The same key: the cached result is still right."""
    return hashlib.sha256(json.dumps(kw, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _cache_load(path: Path, key: str):
    """A step's saved result, or None when it is missing, damaged or was made from something else."""
    import numpy as np

    if not path.exists():
        return None
    try:
        with np.load(path, allow_pickle=False) as z:  # read and closed: Windows can't replace a file that is open
            return dict(z) if str(z["key"]) == key else None
    except Exception:  # damaged or old cache: just recompute
        return None


def _slot(cache: Path, name: str, key: str) -> Path:
    """One file per settings combination (Quality, step settings), so switching back finds its steps done.
    The 3 most recently used are kept."""
    p = cache / f"{name}-{key}.npz"
    legacy = cache / f"{name}.npz"  # older builds kept one file per step: _cache_load still checks its key
    if not p.exists() and legacy.exists():
        legacy.replace(p)
    if p.exists():
        p.touch()
    else:
        for old in sorted(cache.glob(f"{name}-*.npz"), key=lambda f: f.stat().st_mtime)[:-2]:
            old.unlink(missing_ok=True)
    return p


def _cache_save(path: Path, key: str, **arrays) -> None:
    """Save a step's result with its key."""
    import numpy as np

    buf = io.BytesIO()
    np.savez(buf, key=np.array(key), **arrays)
    atomic_write_bytes(path, buf.getvalue())


def _flat(parts, dtype, width):
    """Lists of different lengths as one array and their lengths, so that numpy can save them. The reverse is _unflat."""
    import numpy as np

    counts = np.array([len(p) for p in parts], np.int64)
    data = np.concatenate([np.asarray(p, dtype).reshape(-1, width) for p in parts]) if parts else np.zeros((0, width), dtype)
    return data, counts


def _unflat(data, counts):
    """The lists back from _flat."""
    import numpy as np

    return np.split(data, np.cumsum(counts)[:-1])


def parse_known(text: str | None):
    """'height=120mm' -> ('height', 120.0). Also width, depth, longest (the longest side). Units mm (default), cm, m."""
    if not text:
        return None
    try:
        dim, val = text.lower().replace(" ", "").split("=")
        mult = 1.0
        for unit, m in (("mm", 1.0), ("cm", 10.0), ("m", 1000.0)):
            if val.endswith(unit):
                val, mult = val[: -len(unit)], m
                break
        v = float(val) * mult
    except ValueError:
        v, dim = -1, ""
    if dim not in ("width", "depth", "height", "longest") or v <= 0:
        raise UserError("--known must look like height=120mm (or width=…, depth=…, longest=…; units mm, cm or m).")
    return dim, v


NO_SIZE = "No mat found, so the model has no real size. Enter a known size (--known height=120mm) or scan on the mat."
NO_AI_NOTE = ("The PC had too little free memory for the AI models, or they are not installed, so parts of this model were made the older, rougher way. "
              "Close other programs and build again.")
NO_CARD_NOTE = ("The graphics card could not run the AI models, so the processor did it. The model is as good, it only took longer. "
                + ("Updating the graphics driver may help." if sys.platform == "win32" else "Only Windows can use the card for this."))


def apply_known(model: dict, report: dict, known) -> dict:
    """Scale the model so one measured side has its real length, and set the report's size to match. Without the mat
    this gives the model its size; with it, the typed size wins over the measured one. The cached model stays as
    built, so a new measurement is applied in seconds without rebuilding."""
    import numpy as np

    sc = report.setdefault("scale", {})
    warns = report.setdefault("warnings", [])
    has_mat = sc.get("source") == "mat" or sc.pop("from_mat", False)  # a size typed over the mat's can be cleared again
    v, clear = model["verts"], model["glass_verts"]
    ext = np.ptp(np.vstack([v, clear]), axis=0)
    side = float(ext.max()) if known and known[0] == "longest" else float(ext[("width", "depth", "height").index(known[0])]) if known else 1.0
    s = known[1] / side if known else 1.0
    real = bool(known) or has_mat
    report["warnings"] = [w for w in warns if w != NO_SIZE] + ([] if real else [NO_SIZE])
    sc.pop("known", None)
    if known:
        model = {**model, "verts": v * s, "glass_verts": clear * s, "uv_verts": model["uv_verts"] * s, "scaled": True}
        sc.update(source="known", known=f"{known[0]}={known[1]:g}mm", **({"from_mat": True} if has_mat else {}))
    else:
        sc["source"] = "mat" if has_mat else "none"
    e = ext * s
    nd = 1 if real else 3  # model units are small numbers
    report["size"] = {"width": round(float(e[0]), nd), "depth": round(float(e[1]), nd), "height": round(float(e[2]), nd), "unit": "mm" if real else "units"}
    report["detail_mm"] = round(report["voxel"] * s, 2) if real and report.get("voxel") else None
    return model


def _file_hash(*paths: Path) -> str:
    """A short fingerprint of these files' names and contents."""
    h = hashlib.sha256()
    for f in paths:
        h.update(f.name.encode() + f.read_bytes())
    return h.hexdigest()[:16]


def _masks_hash(mask_dir: Path) -> str:
    """A fingerprint of the mask pictures: it changes when the user paints on one."""
    return _file_hash(*sorted(mask_dir.glob("*.png"))) if mask_dir.is_dir() else ""


def load_shape(path: Path, verts, faces):
    """A shape edited elsewhere (Blender), back in the build's frame. It was written by shape_obj (Y up), so it is turned
    back to Z up. Refused if it no longer sits where the carved shape was: the photos would then paint the wrong spots."""
    import numpy as np
    import trimesh

    import export

    try:
        m = trimesh.load(str(path), force="mesh", process=False)
    except Exception as e:
        raise UserError(f"Could not read {path.name}: {e}") from e
    if not isinstance(m, trimesh.Trimesh) or len(m.faces) == 0:
        raise UserError(f"{path.name} has no triangles.")
    v = np.asarray(m.vertices, float) @ export.Z_TO_Y
    ext, ext0 = np.ptp(v, 0).max(), np.ptp(verts, 0).max()
    off = np.linalg.norm((v.max(0) + v.min(0)) / 2 - (verts.max(0) + verts.min(0)) / 2)
    if not (ext0 / 3 < ext < ext0 * 3) or off > ext0:
        raise UserError(f"{path.name} is not where the original shape was (size {ext:.0f} vs {ext0:.0f}, moved {off:.0f}). "
                        "In Blender, don't move, rotate or scale the object, and keep the OBJ import/export axes at their defaults.")
    return v, np.asarray(m.faces, np.int64)


def shape_obj(verts, faces) -> bytes:
    """The solid shape for Blender: mm, Y up (same axes as the textured OBJ export)."""
    import trimesh

    import export

    data = trimesh.Trimesh(verts @ export.Z_TO_Y.T, faces, process=False).export(file_type="obj", header="Photogrammetry shape")
    return data.encode() if isinstance(data, str) else data


def shape_glb(verts, faces) -> bytes:
    """Grey preview of a shape that has no texture yet."""
    import trimesh

    import export

    return trimesh.Trimesh(verts @ export.Z_TO_Y.T * 0.001, faces, process=False).export(file_type="glb")


def sparse_glb(points, cams, ks, sizes, region, offset) -> bytes:
    """Live preview after step 4: the solved points (grey, tiny tetrahedra, since a viewer may not draw bare points) and
    the cameras (amber pyramids: the tip is the lens, the base is the picture, facing what was photographed).
    region: the item's box (lo, hi) that sets the marker sizes; stray points far from it are left out so the view frames
    the item. offset moves everything (see preview_offset)."""
    import numpy as np
    import trimesh
    from PIL import Image

    import export

    lo, hi = region
    size = float((hi - lo).max())
    pts = points[np.all(np.abs(points - (lo + hi) / 2) <= 1.5 * size, 1)]
    tet = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) * 0.005 * size
    v = [(pts[:, None] + tet).reshape(-1, 3)]
    f = [(np.arange(len(pts))[:, None, None] * 4 + np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])).reshape(-1, 3)]
    col = [np.zeros(4 * len(pts), int)]  # which colour of the palette below
    n = 4 * len(pts)
    for c, k, (w, h) in zip(cams, ks, sizes):
        if c is None:
            continue
        r, t = c
        corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1.0]]) @ np.linalg.inv(k).T * 0.12 * size
        world = (np.vstack([np.zeros(3), corners, corners]) - t) @ r  # tip, sides' corners, picture's corners
        v.append(world)
        f.append(n + np.array([[0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 1, 4], [5, 6, 7], [5, 7, 8]]))
        col.append(np.array([1] * 5 + [2] * 4))
        n += 9
    # a 3-colour picture instead of vertex colours: only then can the material say "not metal" (metal looks nearly black)
    img = Image.fromarray(np.array([[[215, 215, 215], [255, 160, 20], [255, 235, 190]]], np.uint8))
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, metallicFactor=0.0, roughnessFactor=1.0)
    uv = np.column_stack([(np.concatenate(col) + 0.5) / 3, np.full(n, 0.5)])
    return trimesh.Trimesh((np.vstack(v) + offset) @ export.Z_TO_Y.T * 0.001, np.vstack(f), process=False,
                           visual=trimesh.visual.TextureVisuals(uv=uv, material=mat)).export(file_type="glb")


def preview_offset(region):
    """Without the mat or a table the solved scene hangs from the first camera: stand the item on the grid, centred."""
    import numpy as np

    lo, hi = region
    return -np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])


def _write_sparse_ply(path: Path, points, centres) -> None:
    """The point cloud, with the cameras as red points."""
    import numpy as np
    import trimesh

    pts = np.vstack([points, centres]) if len(centres) else points
    col = np.vstack([np.tile([200, 200, 200, 255], (len(points), 1)), np.tile([255, 40, 40, 255], (len(centres), 1))])
    atomic_write_bytes(path, trimesh.PointCloud(pts, colors=col.astype(np.uint8)).export(file_type="ply"))


class _Span:
    """Maps a sub-task's 0–100 % onto part of the current stage's bar."""

    def __init__(self, prog, a: float, b: float):
        self.prog, self.a, self.b, self.last_pct = prog, a, b, 0.0

    def update(self, pct: float, note: str | None = None) -> None:
        """Pass a stage's percentage on, squeezed into this part's share of it."""
        self.last_pct = pct
        self.prog.update(self.a + (self.b - self.a) * pct / 100, note)


def _fmt_time(s: float) -> str:
    """"45 s" or "3 min 20 s"."""
    return f"{int(s // 60)} min {int(s % 60)} s" if s >= 60 else f"{s:.0f} s"


# ---------------------------------------------------------------- build


def cmd_build(a) -> None:
    """`build`: import first when it is given photos, check the PC, then build."""
    import ingest
    import syscheck

    paths = [Path(p) for p in a.inputs]
    if len(paths) == 1 and ingest.is_scan(paths[0]):
        folder = paths[0]
    elif len(paths) == 1 and paths[0].name == "out" and ingest.is_scan(paths[0].parent):
        folder = paths[0].parent
    else:
        folder = do_import(a, paths)
    setup_logging(folder / "build.log")
    log.info("build %s quality=%s power=%s gpu=%s version=%s", folder.name, a.quality, a.power, a.gpu, __version__)
    issues = syscheck.prebuild_check(a.quality, folder.parent, a.gpu)
    if issues and not a.force:
        msg = "\n".join(issues)
        if _tty(a):
            if _ask(f"{msg}\nBuild anyway? [y/N] ") != "y":
                raise UserError("Build cancelled. (Use --force to build anyway.)")
        else:
            raise UserError(msg + "\n(Use --force to build anyway.)")
    if a.quality == "high" and not syscheck.recommend()["high_allowed"]:
        print("Warning:", syscheck.recommend()["high_reason"])
    import cv2

    cv2.setRNGSeed(0)  # GrabCut/RANSAC draw from OpenCV's shared generator: same photos -> same model, whatever ran before
    build(folder, a)


def photo_check(names: list[str], headings, meta: list[dict], placed: set[str]) -> dict:
    """After the cameras are solved: is anything missing that only more photos can fix? Asked while the item is still there.
    "gap" = widest angle around the item without a usable photo, None without headings (imported photos: nan)."""
    seen = sorted(float(h) for n, h, m in zip(names, headings, meta) if n in placed and h == h and (m.get("elevation") or 0) <= 75)
    gap = round(max(b - a for a, b in zip(seen, [*seen[1:], seen[0] + 360]))) if seen else None
    problems = []
    if len(placed) < 0.8 * len(names):
        problems.append(f"Only {len(placed)} of {len(names)} photos fit together. The others have too little in common with them.")
    if gap is not None and gap >= 45:
        problems.append(f"One side is missing: there is no usable photo over {gap}\u00b0 of the way around.")
    return {"photos": len(names), "placed": len(placed), "gap": gap, "problems": problems, "unplaced": [n for n in names if n not in placed]}


def build(folder: Path, a) -> dict:
    """Build a scan's model in 8 steps and write the ticked formats. a: the options of the command line.

    Every step's result is cached under a key made of all it depends on, so a stopped or changed build goes on where it has to.
    Returns the report (also in out/report.json), {} when stopped early with --until. Raises UserError when the photos can't be used."""
    import cv2
    import numpy as np

    import cutout
    import depth
    import export
    import ground
    import ingest
    import mat
    import mesh
    import quality
    import sfm
    import stereo

    t_start = time.perf_counter()
    P = params.resolve(a.quality, json.loads(a.params) if a.params else None, a.gpu)
    long_side, n_long, tex_size = P["photo_px"], P["voxels"], P["texture"]
    until = a.until or 8
    known = parse_known(a.known)
    prog = Progress(len(STAGES), a.progress_json)
    times: dict[str, float | str] = {}
    warnings: list[str] = []
    cache = folder / "cache"
    cache.mkdir(exist_ok=True)
    out_dir = folder / "out"
    scan = ingest.load_scan(folder)
    fmeta = ingest.load_frames_meta(folder)
    k0 = _key(frames=fmeta, camera=scan.get("camera"), box=scan.get("box"), long=long_side, square=a.square_mm, fv=FORMAT_VERSION, algo=ALGO)

    def kstep(n):  # a step's key changes with its own settings and those of the steps before it; stock settings keep k0
        ov = {k: v for k, v in P.items() if params.STEP_OF[k] <= n and v != params.default(k, a.quality)}
        return _key(k0=k0, ov=ov) if ov else k0

    mask_dir = folder / "masks"
    zm = _cache_load(cache / "masks.npz", kstep(5))
    masks_edit = ""  # mask PNGs painted since step 5 wrote them
    if zm is not None and "png" in zm and str(zm["png"]) != _masks_hash(mask_dir):
        masks_edit = _masks_hash(mask_dir)
    kmesh = _key(k0=kstep(6), n=n_long, faces=P["max_faces"], mesh=MESH_ALGO, **({"masks": masks_edit} if masks_edit else {}))  # a known size is applied after the cache
    edited_path = cache / "edited.npz"
    if a.original_shape and edited_path.exists():
        edited_path.unlink()
    shape_sha = _file_hash(Path(a.mesh)) if a.mesh else ""
    if not a.mesh and edited_path.exists():
        ze = _cache_load(edited_path, kstep(4))  # an edit stays valid while the cameras (its frame) stay the same
        shape_sha = str(ze["sha"]) if ze is not None else ""
    kmodel = _key(k=kmesh, tex=tex_size, **({"shape": shape_sha} if shape_sha else {}))
    model_path = cache / "model.npz"
    report_path = out_dir / "report.json"
    model, before = None, None  # before: the report of an earlier model, made with other settings or photos, that passed the check
    if model_path.exists() and report_path.exists():
        try:
            m = export.load_model(model_path)
            old = read_json(report_path, {})
            if m.get("key") != kmodel:
                before = old if (old.get("verdict") or {}).get("status") != quality.FAILED else None  # one without a verdict is kept too
            elif "verdict" in old and (shape_sha or NO_AI_NOTE not in old.get("warnings", [])):  # else: go through step 7 again, or try the AI again
                model = m
        except Exception:
            model = None

    def stage(n):
        prog.start(n, STAGES[n - 1])
        return time.perf_counter()

    def finish(n, t0, cached=False):
        times[STAGES[n - 1]] = "cached" if cached else round(time.perf_counter() - t0, 1)
        prog.update(100, "cached" if cached else None)

    def show(name, data):  # the app's live 3D view: each step's result as soon as it exists
        atomic_write_bytes(cache / name, data)
        prog.event(event="preview", path=str(cache / name))

    def stopped(n):  # --until: this step is done, the next ones wait
        prog.done()
        prog.event(event="stopped", step=n)
        if not a.progress_json:
            print(f"\nStopped after step {n} ({STAGES[n - 1]}). Run the build again (or --until a later step) to go on.")
        return {}

    if model is not None and until == 8:  # nothing changed since the last build: just export again
        report = read_json(report_path, {})
        report.pop("rejected_build", None)
        for n in range(1, 8):
            times[STAGES[n - 1]] = "cached"
    else:
        # 1 ---------------------------------------------------------- photos + mat corners
        t0 = stage(1)
        fr = ingest.load_frames(folder, long_side)
        images, ks, names, used = fr.pop("images"), fr["K"], fr["names"], fr["meta"]
        n_img = len(images)
        if n_img < 8:
            raise UserError(f"Only {n_img} photos could be read; at least 20 are needed.")
        sizes = [(im.shape[1], im.shape[0]) for im in images]
        to_build = [sizes[i][0] / fr["full_size"][i][0] for i in range(n_img)]
        mat_path = _slot(cache, "mat", kstep(1))
        z = _cache_load(mat_path, kstep(1))
        if z is not None:
            mat_ids, mat_xy = _unflat(z["ids"], z["cnt"]), _unflat(z["xy"], z["cnt"])
        else:
            board = mat.make_board(a.square_mm)
            mat_ids, mat_xy = [], []
            for i, im in enumerate(images):
                with power.Chunk(prog):
                    ids, xy = mat.detect(im, board)
                mat_ids.append(ids)
                mat_xy.append(xy)
                prog.update(100 * (i + 1) / n_img)
            ids_f, cnt = _flat(mat_ids, np.int64, 1)
            xy_f, _ = _flat(mat_xy, np.float32, 2)
            _cache_save(mat_path, kstep(1), ids=ids_f, xy=xy_f, cnt=cnt)
        mat_ids = [np.asarray(i).ravel().astype(int) for i in mat_ids]
        use_mat = sum(len(i) >= 6 for i in mat_ids) >= 3
        mat_obs = [(i, x) if len(i) >= 6 else (np.zeros(0, int), np.zeros((0, 2), np.float32)) for i, x in zip(mat_ids, mat_xy)] if use_mat else None
        if not fr["calibrated"]:
            warnings.append("No calibration for this camera: the focal length was estimated. Calibrate (Tools → Calibrate) for the most accurate size.")
        warnings += scan.get("warnings", [])
        finish(1, t0, z is not None)
        if until == 1:
            return stopped(1)

        # 2 ---------------------------------------------------------- features
        t0 = stage(2)
        feat_path = _slot(cache, "features", kstep(2))
        z = _cache_load(feat_path, kstep(2))
        if z is not None:
            feats = list(zip(_unflat(z["xy"], z["cnt"]), [d.astype(np.float32) for d in _unflat(z["desc"], z["cnt"])]))
            finish(2, t0, True)
        else:
            feats = sfm.extract_features(images, P["features"], progress=prog)
            xy_f, cnt = _flat([f[0] for f in feats], np.float32, 2)
            desc = np.concatenate([np.clip(np.round(f[1]), 0, 255).astype(np.uint8).reshape(-1, 128) for f in feats])  # SIFT values are 0..255
            _cache_save(feat_path, kstep(2), xy=xy_f, desc=desc, cnt=cnt)
            finish(2, t0)
        if until == 2:
            return stopped(2)

        # 3 ---------------------------------------------------------- matching
        t0 = stage(3)
        match_path = _slot(cache, "matches", kstep(3))
        z = _cache_load(match_path, kstep(3))
        if z is not None:
            every = [((int(i), int(j)), m) for (i, j), m in zip(z["pairs"], _unflat(z["m"], z["cnt"]))]
            matches, table = dict(every[:int(z["plain"])]), dict(every[int(z["plain"]):])
            extra = _unflat(z["extra"], z["extra_cnt"])
            head = z["head"]
            finish(3, t0, True)
        else:
            (cache / "check.json").unlink(missing_ok=True)  # was about other photos
            how = {"ratio": P["ratio"], "min_inliers": P["min_inliers"], "ransac_px": P["ransac_px"], "checks": P["flann_checks"]}
            used = sfm.align_compass(feats, ks, used, _Span(prog, 0, 20), **how)
            head = np.array([np.nan if f.get("heading") is None else f["heading"] for f in used], float)
            matches = sfm.match_photos(images, feats, ks, used, _Span(prog, 20, 75), **how)
            table, extra = sfm.link_table(images, feats, ks, matches, used, [f.get("box") and [v * s for v in f["box"]] for f, s in zip(used, to_build)],
                                          _Span(prog, 75, 95))
            high = sfm.link_high(images, [(np.vstack([f[0], e]), f[1]) for f, e in zip(feats, extra)], ks, matches, table, used, _Span(prog, 95, 100), **how)
            extra = [np.vstack(e) for e in zip(extra, high)]
            if not matches:
                raise UserError("No photos overlap enough. Take photos closer together (each should share most of its view with the next).")
            m_f, cnt = _flat([*matches.values(), *table.values()], np.int64, 2)
            _cache_save(match_path, kstep(3), pairs=np.array([*matches, *table], np.int64), plain=np.array(len(matches)), m=m_f, cnt=cnt, head=head,
                        **dict(zip(("extra", "extra_cnt"), _flat(extra, np.float32, 2))))
            finish(3, t0)
        feats = [(np.vstack([f[0], e]), f[1]) for f, e in zip(feats, extra)]
        if until == 3:
            return stopped(3)

        # 4 ---------------------------------------------------------- cameras + scale
        t0 = stage(4)
        sfm_path = _slot(cache, "sfm", kstep(4))
        z = _cache_load(sfm_path, kstep(4))
        if z is not None:
            reg_mask, Rs, Ts, ks = z["reg"], z["R"], z["T"], list(z["K"])
            points, rms = z["points"], float(z["rms"])
            obs_pt, obs_img = z["obs_pt"], z["obs_img"]
            scale_source, align_info, apart = str(z["source"]), json.loads(str(z["align"])), json.loads(str(z["apart"]))
            finish(4, t0, True)
        else:
            both = {k: np.vstack([m[k] for m in (matches, table) if k in m]) for k in {**matches, **table}}
            tracks = sfm.build_tracks(feats, both, mat_obs)
            sensors = [None if np.isnan(h) else (float(h), f.get("elevation") or 0.0) for h, f in zip(head, used)]
            refine = {"auto": not fr["calibrated"], "on": True, "off": False}[P["refine_focal"]]
            rec = sfm.Reconstruction(tracks, ks, sizes, refine_focal=refine, sensors=sensors, pnp_px=P["pnp_px"], pnp_iters=P["pnp_iters"],
                                     boxes=[f.get("box") and [v * s for v in f["box"]] for f, s in zip(used, to_build)])
            rec.run(matches, prog)
            reg = rec.registered()
            atomic_write_json(cache / "check.json", photo_check(names, head, used, {names[i] for i in reg}))
            if len(reg) < 8:
                raise UserError(f"Only {len(reg)} photos could be placed: the item may be too plain, shiny or dark. "
                                "Add light, put something textured near it (the mat helps), and take photos closer together.")
            al = mat.align(rec.mat_points(), a.square_mm) if use_mat else None
            if al:
                rec.transform(al["scale"], al["R"], al["t"])
                scale_source = "mat"
                align_info = {"rms_mm": round(al["rms_mm"], 2), "corners": al["corners"]}
            else:
                r_up, _ = sfm.up_frame(rec)
                rec.transform(1.0, r_up, np.zeros(3))
                scale_source, align_info = "none", {}
                floor = sfm.floor_frame(rec.points)  # the table, when it has texture: a level floor like the mat's
                if floor:
                    rec.transform(1.0, floor[0], floor[1])
                    align_info = {"floor_tol": floor[2]}
                if use_mat:
                    warnings.append("The mat was seen, but in too few photos to set the size. Keep more of the mat in view.")
            rms = rec.reprojection_error()
            reg_mask = np.array([r is not None for r in rec.R])
            Rs = np.array([r if r is not None else np.full((3, 3), np.nan) for r in rec.R])
            Ts = np.array([t if t is not None else np.full(3, np.nan) for t in rec.T])
            ks = rec.ks
            points = rec.points[~np.isnan(rec.points[:, 0])]
            obs_pt, obs_img = rec.observations()
            apart = rec.apart
            _cache_save(sfm_path, kstep(4), reg=reg_mask, R=Rs, T=Ts, K=np.array(ks), points=points, rms=np.array(rms), obs_pt=obs_pt, obs_img=obs_img,
                        source=np.array(scale_source), align=np.array(json.dumps(align_info)), apart=np.array(json.dumps(apart)))
            tracks = rec = None
            finish(4, t0)
        feats = matches = table = both = None  # the camera solving was the last to need them (0.2-0.5 GB)
        cams = [(Rs[i], Ts[i]) if reg_mask[i] else None for i in range(n_img)]
        has_mat = scale_source == "mat"
        floor_tol = align_info.get("floor_tol")
        centres = np.array([-c[0].T @ c[1] for c in cams if c is not None])
        boxes = []
        sbox = scan.get("box") or {}
        for i, f in enumerate(used):
            b = f.get("box") or (sbox.get("rect") if sbox.get("file") == names[i] else None)
            boxes.append(None if b is None else tuple(v * to_build[i] for v in b))

        def find_region():
            return mesh.object_region(points, cams, ks, sizes, boxes, has_mat, floor_tol, box_pad=P["box_pad"], vote=P["vote"], region_pad=P["region_pad"])

        try:
            region = find_region()[1:]
        except UserError:  # step 5 will say so; the points can still be looked at
            region = np.percentile(points, [5, 95], 0)
        offset = np.zeros(3) if has_mat or floor_tol else preview_offset(region)
        show("preview_sparse.glb", sparse_glb(points, cams, ks, sizes, region, offset))
        if until == 4:  # the cameras and points, to look at before going on (written again, shifted, after step 7)
            _write_sparse_ply(cache / "sparse.ply", points + offset, centres + offset)
            return stopped(4)

        # 5 ---------------------------------------------------------- masks
        t0 = stage(5)
        z = _cache_load(cache / "masks.npz", kstep(5))
        masks = None
        if z is not None and str(z["by"]) == cutout.NO_AI and not masks_edit:
            z = None  # made with too little memory: try again
        if z is not None:
            has = z["has"]
            masks = [cv2.imread(str(mask_dir / f"{Path(names[i]).stem}.png"), cv2.IMREAD_GRAYSCALE) if has[i] else None for i in range(n_img)]
            if any(has[i] and masks[i] is None for i in range(n_img)):
                masks = None
            else:
                lo, hi, cut_by, stand = z["lo"], z["hi"], str(z["by"]), z["stand"]
                finish(5, t0, True)
        cut_now = masks is None
        if cut_now:
            level = has_mat or bool(floor_tol)
            try:
                obj_pts, lo, hi = find_region()
            except UserError:  # no matched points on a plain or see-through item: what stands there will do
                obj_pts = None
            stands = None
            if obj_pts is None or cutout.covered(points, obs_pt, obs_img, obj_pts, cams, ks, boxes) < cutout.COVERED:
                stands = depth.use(P["cutout"], depth.stands, images, cams, ks, points, obs_pt, obs_img, boxes, level, _Span(prog, 0, 10))
            if obj_pts is None:
                obj_pts, lo, hi = find_region() if stands is None else (stands[0], stands[0].min(0), stands[0].max(0))  # raises the error again
            masks, lo, hi, cut_by = cutout.best(
                P["cutout"], lambda: mesh.make_masks(images, cams, ks, lo, hi, obj_pts, prog, square_mm=a.square_mm if has_mat else None,
                                                     floor=bool(floor_tol), boxes=boxes, box_pad=P["box_pad"]),
                images, cams, ks, points, obj_pts, level, boxes, _Span(prog, 10, 100), stands, (obs_pt, obs_img))
            # the table once more, now that the item is known: also a plain one, and more exactly than from the few points on it
            found = None if has_mat else ground.find(images, cams, ks, cutout.seen_itself(masks), lo, hi)
            stand = np.zeros((0, 3)) if found is None else np.vstack(found)
            mask_dir.mkdir(exist_ok=True)
            for old in mask_dir.glob("*.png"):
                old.unlink()

        def keep_masks(lo=lo, hi=hi):  # the region as it is now: it is turned below
            for i, m in enumerate(masks):
                if m is not None:
                    atomic_write_bytes(mask_dir / f"{Path(names[i]).stem}.png", cv2.imencode(".png", m)[1].tobytes())
            _cache_save(cache / "masks.npz", kstep(5), has=np.array([m is not None for m in masks]), lo=lo, hi=hi, stand=stand,
                        png=np.array(_masks_hash(mask_dir)), by=np.array(cut_by))

        if cut_now:
            keep_masks()
            finish(5, t0)
        if until == 5:
            return stopped(5)

        on_floor = has_mat or bool(floor_tol)
        if len(stand):  # from here on the table is at Z = 0
            r, t = stand[:3], stand[3]
            cams = [None if c is None else (c[0] @ r.T, c[1] - c[0] @ r.T @ t) for c in cams]
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ r.T + t
            points, lo, hi, on_floor = points @ r.T + t, np.append(corners.min(0)[:2], 0), corners.max(0), True

        # 6 ---------------------------------------------------------- carve + mesh
        t0 = stage(6)
        mesh_path = _slot(cache, "mesh", kmesh)
        z = _cache_load(mesh_path, kmesh)
        if z is not None and str(z["by"]) == depth.NO_AI and not edited_path.exists():
            z = None  # made with too little memory: try again
        if z is not None:
            clear = z["glass_verts"], z["glass_faces"]
            verts, faces, voxel, s, shift = z["verts"], z["faces"], float(z["voxel"]), float(z["s"]), z["shift"]
            turn, shape_by = z["turn"], str(z["by"])
            finish(6, t0, True)
        else:
            shape_by = "matching"

            def form(*what):  # for plain items only, where the photos have too little to compare
                nonlocal shape_by
                found = depth.use(P["cutout"], depth.form, images, cams, ks, masks, *what, _Span(prog, 60, 70))
                shape_by = "matching and AI form" if found else depth.NO_AI
                return found

            were = list(masks)
            views = stereo.measure(images, cams, ks, masks, lo, hi, P["depth_px"], P["depth_views"], form, _Span(prog, 0, 80), on_floor and not masks_edit)
            if views is None:
                raise UserError("Too few photos could be used for the shape (need at least 5).")
            images = None  # the texture is painted from the full-size photos, loaded one at a time
            if any(m is not w for m, w in zip(masks, were)):  # a napkin under the item was taken out: for the colours, the verdict and the next build too
                keep_masks()
            were = None
            looks = {i: v.cam for i, v in enumerate(views) if v.sure is not None}
            turn = np.eye(3) if has_mat else mesh.stand({i: (np.where(views[i].known(), views[i].depth, np.nan), views[i].k, None) for i in looks}, looks, on_floor)[0]
            field, origin, voxel = stereo.solid(views, n_long, 0.0 if on_floor else None, _Span(prog, 80, 95))
            floor_z = 0.0 if on_floor else stereo.bottom(views, turn, voxel)
            stereo.shut_foot(views, field, origin, voxel, turn, floor_z)
            mm = mesh.to_mesh(field, origin, voxel, flat_bottom=True, max_faces=P["max_faces"], floor_z=floor_z, turn=turn)
            del field
            stereo.even_out(mm, views, turn)
            views = None
            clear, _ = mesh.glass(mm, cutout.seen_itself(masks), cams, ks, lo, hi, turn, floor_z)
            verts, faces = np.asarray(mm.vertices), np.asarray(mm.faces)
            s, shift = 1.0, np.zeros(3)
            if not has_mat:  # centre on the item with its lowest point at 0
                b = mm.bounds
                shift = -np.array([(b[0][0] + b[1][0]) / 2, (b[0][1] + b[1][1]) / 2, b[0][2]])
            verts = s * (verts + shift)
            clear = (np.zeros((0, 3)), np.zeros((0, 3), int)) if clear is None else (s * (clear[0] + shift), clear[1])
            _cache_save(mesh_path, kmesh, verts=verts, faces=faces, glass_verts=clear[0], glass_faces=clear[1],
                        voxel=np.array(voxel), s=np.array(s), shift=shift, turn=turn, by=np.array(shape_by))
            finish(6, t0)
        edited = bool(shape_sha)
        if a.mesh:  # a shape edited in Blender takes the carved one's place from here on
            verts, faces = load_shape(Path(a.mesh), verts, faces)
            _cache_save(edited_path, kstep(4), verts=verts, faces=faces, sha=np.array(shape_sha))
        elif edited:
            verts, faces = ze["verts"], ze["faces"]
        atomic_write_bytes(cache / "shape.obj", shape_obj(verts, faces))  # the app copies it to out/ only when asked (never over an edit)
        show("preview_shape.glb", shape_glb(verts, faces))
        if until == 6:
            return stopped(6)
        has_outline = [m is not None for m in masks]
        outlines = cutout.seen_itself(masks)
        images = masks = None
        t_sim = s * np.asarray(shift)  # X' = s Q X + t  ->  R' = R Q^T, T' = s T - R' t (projection ignores the overall scale)
        cams = [(c[0] @ turn.T, s * c[1] - c[0] @ turn.T @ t_sim) if c is not None else None for c in cams]
        voxel *= s

        # 7 ---------------------------------------------------------- colour + texture
        t0 = stage(7)
        import trimesh

        tm = trimesh.Trimesh(verts, faces, process=False)

        def get_image(i):
            img, _, _ = ingest.load_full(folder, scan, names[i])
            if img is None:
                return None, None
            return img, mesh.scaled_k(ks[i], img.shape[1] / sizes[i][0])  # refined K at build size -> full size

        # is it any good? Before painting, so a bad one never replaces an earlier model that is
        prog.update(0, "checking the shape")
        n_used = sum(c is not None for c in cams)
        whole = np.vstack([verts, clear[0]])  # with the part one can see through
        verdict = quality.verdict(quality.photo_fit(whole, np.vstack([faces, clear[1] + len(verts)]), cams, get_image, outlines, [f.get("box") for f in used]), n_used, n_img,
                                  sum(c is not None and o for c, o in zip(cams, has_outline)), mesh.coverage_warning(cams, verts.min(0), verts.max(0)))
        if edited and verdict["status"] == quality.FAILED:  # the user's own shape may differ from the photos on purpose
            verdict["status"] = quality.USABLE
        prog.update(0, "")
        log.info("check: %s", json.dumps(verdict))
        if verdict["status"] == quality.FAILED and before is not None:
            before["rejected_build"] = {"date": time.strftime("%Y-%m-%d %H:%M"), "quality": a.quality, **verdict}
            atomic_write_json(report_path, before)
            if (cache / "preview.glb").exists():
                (cache / "preview.glb").touch()  # the app shows the newest preview: the kept model again, not the failed shape
            finish(7, t0)
            prog.done()
            prog.event(event="done", report=before, files=[], preview=str(cache / "preview.glb"))
            if not a.progress_json:
                print("\nThe new model failed the check, so your earlier model was kept.", *verdict["problems"], sep="\n- ")
            return before

        if model is not None:  # --until on a scan whose texture is already up to date
            finish(7, t0, True)
        else:
            vcol, v2, ind, uvs, tex8 = mesh.bake_texture(tm, cams, get_image, voxel, tex_size, prog, outlines)
            outlines = None
            model = {"verts": verts, "faces": faces, "vcol": vcol, "uv_verts": v2, "uv_faces": ind,
                     "glass_verts": clear[0], "glass_faces": clear[1], "uvs": uvs, "texture": tex8, "scaled": scale_source != "none", "key": kmodel}
            export.save_model(model, model_path)
            finish(7, t0)
        if NO_AI_NOTE not in warnings and (cut_by == cutout.NO_AI or shape_by == depth.NO_AI):
            warnings.append(NO_AI_NOTE)
        if cutout.Net.fault:
            warnings.append(NO_CARD_NOTE)

        # report (written before exporting, so a failed export never loses it)
        ext = whole.max(0) - whole.min(0)
        unit = "mm" if scale_source != "none" else "units"
        if scale_source == "none":
            warnings.append(NO_SIZE)
        rejected = list(scan.get("rejected", []))
        in_group = {i: len(g) for g in apart for i in g}
        rejected += [{"source": names[i], "reason": f"fits {in_group[i] - 1} other photos, but there is a gap between them and the rest: take photos in between"
                      if i in in_group else "could not be placed (item lost or too little overlap)"} for i in range(n_img) if cams[i] is None]
        rejected += [{"source": names[i], "reason": "item outline not found, or it does not fit the others"} for i in range(n_img) if cams[i] is not None and not has_outline[i]]
        report = {
            "app_version": __version__, "scan": folder.name, "date": time.strftime("%Y-%m-%d %H:%M"),
            "quality": a.quality, "power": a.power,
            "size": {"width": round(float(ext[0]), 1), "depth": round(float(ext[1]), 1), "height": round(float(ext[2]), 1), "unit": unit},
            "detail_mm": round(float(voxel), 2) if scale_source != "none" else None,
            "scale": {"source": scale_source, **align_info}, "voxel": float(voxel),
            "photos": {"used": n_used, "total": len(fmeta) + len(scan.get("rejected", [])), "rejected": rejected, "groups": 1 + len(apart)},
            "calibrated": bool(fr["calibrated"]), "reprojection_px": round(rms, 2),
            "triangles": int(len(faces)), "texture": tex_size, "verdict": verdict, "cutout": cut_by, "shape": shape_by, "warnings": warnings, "edited_shape": edited,
            "params": {k: v for k, v in P.items() if v != params.resolve(a.quality, gpu=a.gpu)[k]},
        }
        cam_list = []
        for i in range(n_img):
            if cams[i] is not None:
                kf = mesh.scaled_k(ks[i], 1 / to_build[i])  # K for the full-size photo
                cam_list.append({"file": names[i], "R": cams[i][0].round(6), "t": cams[i][1].round(4), "K": kf.round(3),
                                 "center": (-cams[i][0].T @ cams[i][1]).round(3)})
        atomic_write_json(cache / "cameras.json", cam_list)  # shortcut: no-mat scans keep model units here even with a known size
        _write_sparse_ply(cache / "sparse.ply", s * (points @ turn.T + shift), np.array([c["center"] for c in cam_list]))

    model = apply_known(model, report, known)
    show("preview.glb", export.preview_glb(model))
    if until == 7:
        atomic_write_json(report_path, report)
        return stopped(7)

    # 8 -------------------------------------------------------------- export
    t0 = stage(8)
    if a.formats:
        formats = export.parse_formats(a.formats)
    elif _tty(a):
        formats = export.ask_formats()
    else:
        formats = list(export.DEFAULT)
    if a.output:
        target, base = Path(a.output), safe_name(folder.name)
    else:
        target, base = out_dir, "model"
        # the scan's own out/ holds only the ticked formats (any other can be exported again from the cache) and no helper
        # files; out/shape.obj is left alone: it may be an edit from Blender
        for f in sorted(set(export.FORMATS) - set(formats)):
            for n in export.file_names(f, base):
                (out_dir / n).unlink(missing_ok=True)
        for n in ("sparse.ply", "cameras.json"):
            (out_dir / n).unlink(missing_ok=True)
    written = export.export(model, formats, target, base, conflict="keep_both" if a.output else "replace")
    finish(8, t0)
    prog.done()
    total = time.perf_counter() - t_start
    report["times_s"] = {**report.get("times_s", {}), **{k: v for k, v in times.items() if v != "cached"}}
    report["total_s"] = round(total, 1)
    report["exported"] = [str(p) for p in written]
    atomic_write_json(report_path, report)
    log.info("build done in %.1f s: %s", total, json.dumps({k: v for k, v in report.items() if k != "photos"}, default=str))
    prog.event(event="done", report=report, files=[str(p) for p in written], preview=str(cache / "preview.glb"))
    if not a.progress_json:
        sz = report.get("size", {})
        check = report["verdict"]
        print(f"\n{'The model FAILED the check' if check['status'] == quality.FAILED else 'Done'} in {_fmt_time(total)} ({a.quality}, {a.power})")
        print("Check:  " + "\n        ".join([check["status"].capitalize(), *check["problems"]]))
        print(f"Model:  {report.get('triangles', 0):,} triangles · texture {report.get('texture')}² → " + " · ".join(p.name for p in written))
        print(f"        in {target}")
        print(f"Size:   W {sz.get('width')} · D {sz.get('depth')} · H {sz.get('height')} {sz.get('unit')}   (scale from {report.get('scale', {}).get('source')})")
        ph = report.get("photos", {})
        print(f"Detail: ~{report.get('detail_mm')} mm   Photos: {ph.get('used')} of {ph.get('total')} used   Reprojection error {report.get('reprojection_px')} px")
        for w in report.get("warnings", []):
            print("Warning:", w)
    return report


# ---------------------------------------------------------------- export / addon


def _scan_of(path: Path) -> Path:
    """The scan folder, also when its out/ folder was given."""
    import ingest

    if ingest.is_scan(path):
        return path
    if ingest.is_scan(path.parent):
        return path.parent
    raise UserError(f"{path} is not a scan folder (or its out/ folder).")


def cmd_export(a) -> None:
    """`export`: write a built model in other formats, without building again."""
    import export

    folder = _scan_of(Path(a.path))
    model = export.load_model(folder / "cache" / "model.npz")
    rep = read_json(folder / "out" / "report.json", {}) or {}
    if rep.get("scale", {}).get("known"):  # the cached model is unscaled: apply the measured size again
        model = apply_known(model, rep, parse_known(rep["scale"]["known"]))
    formats = export.parse_formats(a.formats) if a.formats else (export.ask_formats() if _tty(a) else list(export.DEFAULT))
    if a.to:
        target, base = Path(a.to), safe_name(folder.name)
    else:
        target, base = folder / "out", "model"
    conflict = a.conflict
    clash = [n for f in formats for n in export.file_names(f, base) if (target / n).exists()]
    if conflict == "ask":
        if clash and _tty(a) and a.to:
            ans = _ask(f"{', '.join(clash)} already exist. [r]eplace, [k]eep both, [c]ancel? ")
            if ans.startswith("c") or not ans:
                raise UserError("Export cancelled.")
            conflict = "replace" if ans.startswith("r") else "keep_both"
        else:  # never overwrite silently outside the scan's own folder
            conflict = "keep_both" if a.to else "replace"
    written = export.export(model, formats, target, base, conflict)
    Progress(1, a.progress_json).event(event="exported", files=[str(p) for p in written])
    if not a.progress_json:
        print(f"Saved {len(written)} files to {target}: " + ", ".join(p.name for p in written))


def cmd_addon(a) -> None:
    """`addon`: list, install or remove optional features."""
    import addons

    if a.action == "list":
        for s in addons.status():
            state = f"installed v{s['installed']}" + (" · update available" if s["update"] else "") if s["installed"] else "not installed"
            print(f"{s['name']:<6} {s['title']:<14} {state:<32} ~{s['size_mb']} MB  {s['description']}")
    elif not a.name:
        raise UserError("Name the add-on, e.g.: python src/main.py addon install usdz")
    elif a.action == "install":
        prog = Progress(1, a.progress_json)
        prog.start(1, f"Installing {a.name}")
        addons.install(a.name, progress=prog)
        prog.done()
        print(f"Installed {a.name}.")
    elif a.action == "remove":
        print(addons.remove(a.name))


# ---------------------------------------------------------------- argument parsing


def parser() -> argparse.ArgumentParser:
    """All commands and their options."""
    p = argparse.ArgumentParser(prog="photogrammetry", description="Photos or video of an object → measured 3D model, on a normal PC.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, scans=True):
        if scans:
            sp.add_argument("--scans-dir", help="folder that holds the scans (default: Documents/Photogrammetry Scans)")
        sp.add_argument("--progress-json", action="store_true", help=argparse.SUPPRESS)

    s = sub.add_parser("check", help="check this PC")
    s.add_argument("--port", type=int, default=8443)
    common(s)

    s = sub.add_parser("mat", help="make the printable scale mat (PDF)")
    s.add_argument("--paper", default="A4", help="A4, Letter, A3, A1 or WxH in mm (e.g. 500x500)")
    s.add_argument("--margin", type=float, default=8.0, help="printer margin in mm (3–30)")
    s.add_argument("-o", "--output", help="PDF file to write")

    s = sub.add_parser("calibrate", help="calibrate a camera with the mat")
    s.add_argument("folder", nargs="?", help="folder of 15–20 photos of the empty mat")
    s.add_argument("--source", choices=["webcam", "phone"], default="webcam")
    s.add_argument("--camera", type=int, default=0, help="webcam number")
    s.add_argument("--name", default="camera", help="profile name")
    s.add_argument("--port", type=int, default=8443)
    s.add_argument("--square-mm", type=float, default=50.0)

    s = sub.add_parser("capture", help="guided live capture from the phone or a webcam")
    s.add_argument("--source", choices=["phone", "webcam"], default="phone")
    s.add_argument("--camera", type=int, default=0)
    s.add_argument("--name")
    s.add_argument("--into", help="add photos to this existing scan")
    s.add_argument("--port", type=int, default=8443)
    s.add_argument("--square-mm", type=float, default=50.0)
    s.add_argument("--diagnostics", action="store_true", help="save a guidance log + a small picture every 2 s in <scan>/diagnostics (stays on this PC)")
    common(s)

    def importing(sp):
        sp.add_argument("--name", help="scan name (default: folder or video name)")
        sp.add_argument("--box", help="x,y,w,h around the item on the first photo (pixels)")
        sp.add_argument("--no-box", action="store_true", help="don't ask for a box (rely on the mat)")
        sp.add_argument("--into", help=argparse.SUPPRESS)

    s = sub.add_parser("import", help="make a scan from photos, a folder or a video (no build)")
    s.add_argument("inputs", nargs="+")
    importing(s)
    s.add_argument("--power", choices=list(power.MODES), default="balanced")
    common(s)

    s = sub.add_parser("build", help="build the 3D model of a scan (or of photos / a video)")
    s.add_argument("inputs", nargs="+", help="a scan folder, photos, a folder of photos, or one video")
    importing(s)
    s.add_argument("--quality", choices=list(QUALITY), default="normal")
    s.add_argument("--power", choices=list(power.MODES), default="balanced")
    s.add_argument("--gpu", action=argparse.BooleanOptionalAction, default=False,
                   help="run the AI models on the graphics card and the rest on as many cores as --power allows (sooner). "
                        "Without it the card is not touched, and a build takes two cores at most")
    s.add_argument("--formats", help="ply,glb,obj,usdz,stl,3mf or all")
    s.add_argument("-o", "--output", help="export to this folder (files named after the scan)")
    s.add_argument("--known", help="real size when there is no mat, e.g. height=120mm or longest=15cm")
    s.add_argument("--square-mm", type=float, default=50.0, help="measured mat square size if the print was scaled")
    s.add_argument("--force", action="store_true", help="build even if disk/RAM look too low")
    s.add_argument("--params", help='step settings to change, as JSON, e.g. {"voxels": 300, "ratio": 0.75} (see params.py)')
    s.add_argument("--until", type=int, choices=range(1, 9), metavar="STEP", help="stop after this step (1-8), to check or edit its result")
    s.add_argument("--mesh", help="use this shape (e.g. out/shape.obj smoothed in Blender) instead of the carved one, then texture it")
    s.add_argument("--original-shape", action="store_true", help="forget an edited shape and use the carved one again")
    common(s)

    s = sub.add_parser("export", help="export a built scan again in other formats (no rebuild)")
    s.add_argument("path", help="scan folder (or its out/ folder)")
    s.add_argument("--formats")
    s.add_argument("--to", help="any folder; files are named after the scan")
    s.add_argument("--conflict", choices=["ask", "replace", "keep_both"], default="ask")
    s.add_argument("--power", choices=list(power.MODES), default="balanced")
    common(s, scans=False)

    s = sub.add_parser("addon", help="optional features: list | install NAME | remove NAME")
    s.add_argument("action", choices=["list", "install", "remove"])
    s.add_argument("name", nargs="?")
    common(s, scans=False)
    return p


def main(argv=None) -> int:
    """Run a command. Returns the exit code: 0 done, 1 unexpected error, 2 something the user can put right, 130 stopped with Ctrl+C."""
    a = parser().parse_args(argv)
    # the installed Windows app has no console: when a script starts it there is nowhere to write to and nobody to ask
    sys.stdin = sys.stdin or io.StringIO()
    sys.stdout, sys.stderr = (stream or open(os.devnull, "w", encoding="utf-8") for stream in (sys.stdout, sys.stderr))
    for stream in (sys.stdout, sys.stderr):  # output piped to a file on Windows is cp1252: "·", "²", "✓" must not crash a build
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    setup_logging()
    json_mode = getattr(a, "progress_json", False)
    try:
        import addons

        addons.register()  # installed add-ons (USDZ, HEIC) become importable
        {"check": cmd_check, "mat": cmd_mat, "calibrate": cmd_calibrate, "capture": cmd_capture, "import": cmd_import,
         "build": cmd_build, "export": cmd_export, "addon": cmd_addon}[a.cmd](a)
        return 0
    except UserError as e:
        log.warning("user error: %s", e)
        if json_mode:
            print(json.dumps({"event": "error", "message": str(e)}), flush=True)
        print(f"\n{e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped. Finished stages are kept; run the same command again to resume.", file=sys.stderr)
        return 130
    except Exception as e:
        log.exception("unexpected error")
        if isinstance(e, MemoryError) or getattr(e, "code", None) == -4:  # -4: OpenCV's "insufficient memory"
            msg = "This PC ran out of free memory. Close other programs or pick a lower quality, then build again: finished steps are kept."
        else:
            msg = f"Something went wrong ({type(e).__name__}: {e}). Your scan is safe. Details are in the log file."
        if json_mode:
            print(json.dumps({"event": "error", "message": msg}), flush=True)
        print(f"\n{msg}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())

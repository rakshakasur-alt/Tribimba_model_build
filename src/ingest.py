"""Scans on disk, importing photos / video into a scan, and loading frames for the build.

Originals are never modified: photos are copied, video frames are saved as new JPEGs.
"""

from __future__ import annotations

import logging
import shutil
import time
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from util import FORMAT_VERSION, UserError, atomic_write_bytes, atomic_write_json, read_json, safe_name, unique_path

log = logging.getLogger(__name__)
PHOTO_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".heic", ".heif"}
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
MAX_FRAMES = 100  # from a video, evenly spread: 40 give a true model already, and matching takes longer with every one


# ---------------------------------------------------------------- scans


def create_scan(scans_dir: Path, name: str, source: dict) -> Path:
    """Make an empty scan folder. source says where its photos come from. A name already taken gets a number."""
    folder = unique_path(Path(scans_dir) / safe_name(name))
    (folder / "frames").mkdir(parents=True)
    atomic_write_json(folder / "scan.json", {"format_version": FORMAT_VERSION, "name": folder.name, "created": time.strftime("%Y-%m-%d %H:%M"),
                                             "source": source, "camera": {}, "rejected": []})
    atomic_write_json(folder / "frames.json", [])
    return folder


def load_scan(folder: Path) -> dict:
    """Read scan.json. Raises UserError when it is missing, damaged or from a newer version of the app."""
    meta = read_json(Path(folder) / "scan.json")
    if not meta:
        raise UserError(f"{folder} is not a scan folder (scan.json missing or damaged).")
    if meta.get("format_version", 0) > FORMAT_VERSION:
        raise UserError("This scan was made by a newer version of the app. Please update.")
    # future migrations: if meta["format_version"] < FORMAT_VERSION: upgrade fields here, then save
    return meta


def save_scan(folder: Path, meta: dict) -> None:
    """Write scan.json."""
    atomic_write_json(Path(folder) / "scan.json", meta)


def load_frames_meta(folder: Path) -> list[dict]:
    """Only plain file names inside frames/ are accepted (a scan folder from elsewhere can't point outside itself)."""
    frames = read_json(Path(folder) / "frames.json", []) or []
    return [f for f in frames if isinstance(f, dict) and isinstance(f.get("file"), str)
            and not any(c in f["file"] for c in "/\\:") and f["file"] not in ("", ".", "..")]


def save_frames_meta(folder: Path, frames: list[dict]) -> None:
    """Write frames.json: one entry per photo, in the order they were taken."""
    atomic_write_json(Path(folder) / "frames.json", frames)


def is_scan(folder: Path) -> bool:
    """Is this a scan folder?"""
    return (Path(folder) / "scan.json").is_file()


# ---------------------------------------------------------------- reading images


def read_image(path: Path) -> np.ndarray | None:
    """BGR image with EXIF orientation applied (OpenCV does it for JPEG); HEIC via the HEIC add-on."""
    if path.suffix.lower() in {".heic", ".heif"}:
        try:
            import pillow_heif
        except ImportError:
            raise UserError("iPhone HEIC photos need the 'HEIC photos' add-on (Tools → Add-ons, or: python src/main.py addon install heic).") from None
        from PIL import Image, ImageOps

        pillow_heif.register_heif_opener()
        with Image.open(path) as im:
            return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(im).convert("RGB")), cv2.COLOR_RGB2BGR)
    data = np.fromfile(str(path), np.uint8)  # np.fromfile + imdecode handles non-ASCII Windows paths
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def exif_info(path: Path) -> dict:
    """Camera model + 35 mm-equivalent focal length from EXIF, when present."""
    try:
        from PIL import Image

        if path.suffix.lower() in {".heic", ".heif"}:
            import pillow_heif

            pillow_heif.register_heif_opener()
        with Image.open(path) as im:
            ex = im.getexif()
            sub = ex.get_ifd(0x8769)
            return {"model": str(ex.get(0x0110, "")).strip("\x00 "), "focal35": float(sub.get(41989) or 0) or None}
    except Exception:
        return {}


def sharpness(gray: np.ndarray) -> float:
    """How sharp a photo is: the variance of its Laplacian at 800 px, so photos of different sizes compare. Higher is sharper."""
    if max(gray.shape) > 800:
        s = 800 / max(gray.shape)
        gray = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# ---------------------------------------------------------------- import


def split_drop(paths: list[Path]) -> tuple[list[Path], list[Path], list[Path]]:
    """Dropped/selected paths -> (photos, videos, unsupported). Folders contribute their photos."""
    photos, videos, bad = [], [], []
    for p in paths:
        p = Path(p)
        if p.is_dir():
            photos += sorted(q for q in p.iterdir() if q.suffix.lower() in PHOTO_EXT)
        elif p.suffix.lower() in PHOTO_EXT:
            photos.append(p)
        elif p.suffix.lower() in VIDEO_EXT:
            videos.append(p)
        else:
            bad.append(p)
    return photos, videos, bad


def import_photos(folder: Path, photos: list[Path], progress=None, min_photos: int = 8) -> dict:
    """Copy sharp photos into the scan (originals untouched). Returns {'kept', 'rejected', 'warnings'}.
    min_photos=1 when adding photos to an existing scan."""
    if len(photos) < min_photos:
        raise UserError(f"Only {len(photos)} photos; at least 20 from all around the item are needed (8 is the absolute minimum).")
    meta = load_scan(folder)
    frames = load_frames_meta(folder)
    scores, infos = [], []
    for i, p in enumerate(photos):
        img = read_image(p)
        if img is None:
            meta["rejected"].append({"source": p.name, "reason": "could not be read"})
            continue
        scores.append((p, sharpness(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), img.shape[1], img.shape[0]))
        infos.append(exif_info(p))
        if progress:
            progress.update(100 * (i + 1) / len(photos) * 0.6)
    if not scores:
        raise UserError("None of the photos could be read.")
    med = float(np.median([s for _, s, _, _ in scores]))
    warnings = []
    models = {i.get("model") for i in infos if i.get("model")}
    sizes = {(w, h) if w >= h else (h, w) for _, _, w, h in scores}
    focals = {i.get("focal35") for i in infos if i.get("focal35")}
    if len(models) > 1 or len(sizes) > 1 or len(focals) > 1:
        warnings.append("Photos come from different cameras, sizes or zoom levels; results may be less accurate. Use one camera at a fixed zoom.")
    n0 = len(frames)
    for k, (p, s, _w, _h) in enumerate(scores):
        if s < 0.35 * med:
            meta["rejected"].append({"source": p.name, "reason": "blurry"})
            continue
        idx = len(frames) + 1
        if p.suffix.lower() in {".heic", ".heif"}:
            img = read_image(p)
            name = f"{idx:04d}.jpg"
            atomic_write_bytes(folder / "frames" / name, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
        else:
            name = f"{idx:04d}{p.suffix.lower()}"
            shutil.copy2(p, folder / "frames" / name)
        frames.append({"file": name, "source": p.name, "sharpness": round(s, 1), "order": None})
        if progress:
            progress.update(60 + 40 * (k + 1) / len(scores))
    if focals and not meta["camera"].get("focal35"):
        meta["camera"]["focal35"] = sorted(focals)[len(focals) // 2]
    meta["source"].setdefault("type", "photos")
    meta.setdefault("warnings", []).extend(warnings)
    save_frames_meta(folder, frames)
    save_scan(folder, meta)
    return {"kept": len(frames) - n0, "rejected": len(scores) - (len(frames) - n0), "warnings": warnings}


def import_video(folder: Path, video: Path, progress=None, max_frames: int = MAX_FRAMES) -> dict:
    """Pick sharp keyframes when the camera has moved enough since the last one."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise UserError(f"Can't read {video.name}. Try an MP4 (H.264) video, or import photos instead.")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    meta = load_scan(folder)
    frames = load_frames_meta(folder)
    lk = {"winSize": (21, 21), "maxLevel": 3}
    last_gray, last_pts, buffer, med = None, None, [], None
    sharp_hist, n_read, saved = [], 0, 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            n_read += 1
            small = cv2.resize(img, None, fx=480 / max(img.shape[:2]), fy=480 / max(img.shape[:2]), interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            s = sharpness(gray)
            sharp_hist.append(s)
            med = float(np.median(sharp_hist[-60:]))
            if last_gray is None:
                motion = 1e9
            elif last_pts is None or len(last_pts) < 20:
                motion = 1e9
            else:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(last_gray, gray, last_pts, None, **lk)
                good = st.ravel() == 1
                motion = float(np.median(np.linalg.norm((nxt - last_pts)[good].reshape(-1, 2), axis=1))) if good.sum() > 10 else 1e9
            if s >= 0.5 * med:
                buffer.append((s, img, gray))
                buffer = buffer[-6:]
            if motion > 0.06 * min(gray.shape) and buffer:
                s_best, best, g_best = max(buffer, key=lambda b: b[0])
                idx = len(frames) + 1
                name = f"{idx:04d}.jpg"
                atomic_write_bytes(folder / "frames" / name, cv2.imencode(".jpg", best, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
                frames.append({"file": name, "source": f"{video.name}#{n_read}", "sharpness": round(s_best, 1), "order": saved})
                saved += 1
                last_gray, buffer = g_best, []
                last_pts = cv2.goodFeaturesToTrack(g_best, 300, 0.01, 8)
            if progress and n_read % 10 == 0:
                progress.update(min(99, 100 * n_read / total))
    finally:
        cap.release()
    if saved < 8:
        raise UserError(f"Only {saved} usable frames in the video. Walk slowly all the way around the item, keeping it sharp and in view.")
    if saved > max_frames:  # keep an even spread
        keep = set(np.linspace(0, saved - 1, max_frames).round().astype(int))
        for k, f in enumerate(list(frames[-saved:])):
            if k not in keep:
                (folder / "frames" / f["file"]).unlink(missing_ok=True)
                frames.remove(f)
    meta["source"] = {"type": "video", "path": str(video)}
    save_frames_meta(folder, frames)
    save_scan(folder, meta)
    return {"kept": min(saved, max_frames), "rejected": 0, "warnings": []}


# ---------------------------------------------------------------- loading for the build


def camera_K(meta: dict, width: int, height: int) -> tuple[np.ndarray, np.ndarray | None, bool]:
    """(K, dist, calibrated?) for full-resolution frames of this scan."""
    import calibrate

    prof_name = meta.get("camera", {}).get("profile")
    if prof_name and (prof := calibrate.load_profile(prof_name)):
        kd = calibrate.K_for_size(prof, width, height)
        if kd:
            return kd[0], kd[1], True
        log.warning("calibration profile %s does not match %dx%d; guessing focal length", prof_name, width, height)
    return calibrate.guess_K(width, height, meta.get("camera", {}).get("focal35")), None, False


class Photos(Sequence):
    """The photos of a build, kept as JPEG (about 0.6 instead of 3.7 MB each) and unpacked when one is looked at: 90 of them took a third of a
    small PC's memory. The last few stay unpacked."""

    def __init__(self):
        self._packed: list = []
        self._open = lru_cache(maxsize=6)(lambda i: cv2.imdecode(self._packed[i], cv2.IMREAD_COLOR))

    def append(self, img: np.ndarray) -> None:
        """Add a photo; it is kept packed as a high-quality JPEG in memory."""
        self._packed.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 97, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1])

    def __len__(self) -> int:
        return len(self._packed)

    def __getitem__(self, i: int) -> np.ndarray:
        return self._open(range(len(self))[i])


def load_frames(folder: Path, long_side: int) -> dict:
    """Frames for the build: undistorted, downscaled to the preset, with K for that size."""
    meta = load_scan(folder)
    fmeta = load_frames_meta(folder)
    if len(fmeta) < 8:
        raise UserError(f"This scan has only {len(fmeta)} photos; at least 20 are needed.")
    images, full_size, ks, used = Photos(), [], [], []
    calibrated = True
    for f in fmeta:
        img, k, cal = load_full(folder, meta, f["file"])
        if img is None:
            continue
        calibrated &= cal
        h, w = img.shape[:2]
        s = min(1.0, long_side / max(w, h))
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ks_ = k.copy()
        ks_[:2] *= s
        images.append(img)
        ks.append(ks_)
        full_size.append((w, h))
        used.append(f)
    return {"images": images, "K": ks, "full_size": full_size, "names": [f["file"] for f in used], "meta": used, "scan": meta,
            "calibrated": calibrated}


def load_full(folder: Path, meta: dict, file: str) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    """One frame at full resolution, undistorted, with its K (used by the texture stage for full detail)."""
    img = read_image(Path(folder) / "frames" / file)
    if img is None:
        return None, None, False
    h, w = img.shape[:2]
    k, dist, cal = camera_K(meta, w, h)
    if dist is not None and np.any(dist):
        img = cv2.undistort(img, k, dist)
    return img, k, cal

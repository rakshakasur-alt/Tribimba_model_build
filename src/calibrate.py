"""Camera calibration with the printed mat, and camera profiles (K + lens distortion) per camera."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

import mat
from util import UserError, app_data_dir, atomic_write_json, read_json, safe_name

CALIB_VIEWS = 15  # views kept before calibrating on its own


def profiles_dir() -> Path:
    """The folder of the camera profiles (made when missing)."""
    p = app_data_dir() / "cameras"
    p.mkdir(exist_ok=True)
    return p


def list_profiles() -> list[dict]:
    """All camera profiles on this PC, by name; damaged files are left out."""
    return [p for f in sorted(profiles_dir().glob("*.json")) if (p := read_json(f))]


def load_profile(name: str) -> dict | None:
    """The profile of this name, or None."""
    return read_json(profiles_dir() / f"{safe_name(name)}.json")


def delete_profile(name: str) -> None:
    """Delete a profile; no error when it is not there."""
    (profiles_dir() / f"{safe_name(name)}.json").unlink(missing_ok=True)


def K_for_size(profile: dict, width: int, height: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Profile K scaled to another resolution of the same camera (same aspect ratio), else None."""
    pw, ph = profile["width"], profile["height"]
    if (pw > ph) != (width > height):
        pw, ph = ph, pw  # shortcut: assumes a portrait frame is the landscape calibration rotated; recalibrate per orientation if sizes look off
        if abs(pw / ph - width / height) > 0.01:
            return None
        k = np.array(profile["K"], float)
        k = np.array([[k[1, 1], 0, k[1, 2]], [0, k[0, 0], k[0, 2]], [0, 0, 1]])
    else:
        if abs(pw / ph - width / height) > 0.01:
            return None
        k = np.array(profile["K"], float)
    s = width / pw
    k = k.copy()
    k[:2] *= s
    return k, np.array(profile["dist"], float).ravel()


def guess_K(width: int, height: int, focal35: float | None = None) -> np.ndarray:
    """No calibration: focal from EXIF 35 mm-equivalent if known, else a typical phone/webcam (~0.8 x long side).
    The bundle adjustment refines it when no calibration exists."""
    long_side = max(width, height)
    f = focal35 / 36.0 * long_side if focal35 else 0.8 * long_side
    return np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], float)


class Collector:
    """Collects views of the mat (the item may stay on it); keeps a frame only when it shows the mat from a new angle."""

    def __init__(self, square_mm: float = mat.SQUARE_MM):
        self.board = mat.make_board(square_mm)
        self.obj, self.img, self.rvecs, self.size = [], [], [], None

    def add(self, frame: np.ndarray) -> tuple[bool, str]:
        """Look at one picture of the mat. Returns (kept, what to tell the user); kept only when it shows enough of the mat from a new angle."""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if self.size and self.size != (w, h):
            return False, "Camera resolution changed; restart calibration."
        ids, pts = mat.detect(gray, self.board)
        if len(ids) < 12:
            return False, "Point the camera at the mat (show at least a quarter of it)"
        obj, img = self.board.matchImagePoints(pts.reshape(-1, 1, 2), ids.reshape(-1, 1))
        k = guess_K(w, h)
        ok, rvec, _ = cv2.solvePnP(obj, img, k, None)
        if not ok:
            return False, "Hold still"
        for prev in self.rvecs:  # need a clearly different angle from every kept view
            r = cv2.Rodrigues(prev)[0].T @ cv2.Rodrigues(rvec)[0]
            if np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))) < 12:
                return False, "Move slowly around the mat, higher and lower"
        self.size = (w, h)
        self.obj.append(obj)
        self.img.append(img)
        self.rvecs.append(rvec)
        return True, f"Photo {len(self.obj)} taken"

    @property
    def count(self) -> int:
        """How many views are kept so far."""
        return len(self.obj)

    def finish(self, name: str, label: str = "") -> dict:
        """Work out the camera's lens from the kept views and save it as a profile. Returns the profile; raises UserError below 8 views."""
        if self.count < 8:
            raise UserError(f"Only {self.count} good views of the mat; take at least {CALIB_VIEWS} from different angles.")
        rms, k, dist, _, _ = cv2.calibrateCamera(self.obj, self.img, self.size, None, None)
        profile = {
            "name": safe_name(name, "camera"), "label": label or name, "width": self.size[0], "height": self.size[1],
            "K": k.tolist(), "dist": dist.ravel().tolist(), "rms_px": float(rms), "views": self.count,
            "date": time.strftime("%Y-%m-%d"),
        }
        atomic_write_json(profiles_dir() / f"{profile['name']}.json", profile)
        return profile


def calibrate_folder(folder: Path, name: str, square_mm: float = mat.SQUARE_MM) -> dict:
    """Calibrate from a folder of mat photos. square_mm: size of a printed square, as measured."""
    col = Collector(square_mm)
    files = [p for p in sorted(Path(folder).iterdir()) if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}]
    for f in files:
        img = cv2.imread(str(f))
        if img is not None:
            col.add(img)
    return col.finish(name, label=name)

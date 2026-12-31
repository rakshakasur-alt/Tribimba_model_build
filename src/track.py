"""Capture guidance rules and finding the item in the fixed guide frame (live), and GrabCut masks (offline, used by the build)."""

from __future__ import annotations

from collections import Counter, deque

import cv2
import numpy as np

# ---------------------------------------------------------------- guidance

PRIORITY = ["distance", "blurry", "light", "mat"]
TEXT = {
    "blurry": "Hold steady", "dark": "Too dark: turn on a light, or tap Flash on the phone", "glare": "Glare: avoid direct light",
    "mat": "Keep the mat in view", "lower": "Lower the camera a little", "higher": "Raise the camera above the item",
}
LINK_FROM = 35  # step 3 takes photos from this height up (degrees above level)
MIN_FILL = {1: 0.30, 2: 0.55, 3: 0.30}  # the item's longest side over the frame's (step 1 with the mat: 0.18, the mat measures distance)


class Guide:
    """Sharpness, light (on the item's box), height and mat checks, as the single most urgent instruction
    (smoothed over 5 frames). Whether the item is in the frame, and big enough, is checked by capture.py."""

    def __init__(self):
        self.sharp_hist = deque(maxlen=60)
        self.recent = deque(maxlen=5)
        self.mat_seen_at = None
        self.last_sharpness = 0.0

    def check(self, frame: np.ndarray, box, step: int, elevation: float | None, mat_corners: int, now: float) -> dict:
        """What to tell the user about this frame. Returns {"ok", "level": "green" or "amber", "message"}.

        box: the item (x, y, w, h) in pixels; step: 1 to 3; elevation: degrees above level, None when unknown; mat_corners: how many corners of the
        mat are seen; now: seconds. A fault is told only when 3 of the last 5 frames have it, the most important one first."""
        issues = {}
        if elevation is not None and step < 3 and elevation > 45:
            issues["distance"] = TEXT["lower"]
        elif elevation is not None and step == 3 and elevation < LINK_FROM:
            issues["distance"] = TEXT["higher"]
        x, y, bw, bh = box
        crop = frame[max(0, int(y)):int(y + bh), max(0, int(x)):int(x + bw)]
        if crop.size:
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
            if max(g.shape) > 300:
                g = cv2.resize(g, None, fx=300 / max(g.shape), fy=300 / max(g.shape), interpolation=cv2.INTER_AREA)
            s = float(cv2.Laplacian(g, cv2.CV_64F).var())
            if len(self.sharp_hist) >= 5 and s < 0.5 * float(np.median(self.sharp_hist)):
                issues["blurry"] = TEXT["blurry"]
            self.sharp_hist.append(s)
            self.last_sharpness = s
            mean = float(g.mean())
            gh, gw = g.shape
            core = g[gh // 5:gh - gh // 5, gw // 5:gw - gw // 5]  # the middle of the box: the item, not the mat around it
            if mean < 50 and frame.mean() < 70:  # both: a black item in a bright room is not too dark
                issues["light"] = TEXT["dark"]
            elif mean > 230 or (core.size and float(np.mean(core > 250)) > 0.05):  # shortcut: clipped share, not true highlight blobs
                issues["light"] = TEXT["glare"]
        if mat_corners >= 6:
            self.mat_seen_at = now
        elif self.mat_seen_at is not None and now - self.mat_seen_at > 2.0:
            issues["mat"] = TEXT["mat"]
        self.recent.append(set(issues))
        counts = Counter(k for s in self.recent for k in s)
        active = [k for k in PRIORITY if k in issues and counts[k] >= 3]  # in 3 of the last 5 frames: no flicker
        if not active:
            return {"ok": True, "level": "green", "message": "Good: keep moving slowly"}
        return {"ok": False, "level": "amber", "message": issues[active[0]]}


# ---------------------------------------------------------------- finding the item (no tapping)

BACK = "Move back: the whole item must fit in the picture"
GUIDE = {1: 0.65, 2: 0.85, 3: 0.80}  # guide frame: centred, frame-shaped, this share of the view (the step's best size)


def guide_rect(w: int, h: int, step: int) -> tuple[float, float, float, float]:
    """The white frame of a capture step as (x, y, w, h) in a picture of w x h pixels."""
    f = GUIDE[step]
    return (1 - f) / 2 * w, (1 - f) / 2 * h, f * w, f * h


def iou(a, b) -> float:
    """Overlap of two boxes (x, y, w, h): 0 = apart, 1 = the same."""
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw, ih = max(0.0, min(ax1, bx1) - max(a[0], b[0])), max(0.0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    return inter / max(1e-9, a[2] * a[3] + b[2] * b[3] - inter)


def find_item(frame: np.ndarray, rect, bg_hint: np.ndarray | None = None) -> tuple[tuple | None, str]:
    """The item inside the guide frame: (box, "") or (None, why). An item that spills over the frame is fine as long as the
    picture holds all of it: what is not found inside the frame is looked for in the whole picture."""
    box, why = _find_in(frame, rect, bg_hint)
    if box is None:
        h, w = frame.shape[:2]
        box, why2 = _find_in(frame, (0.01 * w, 0.01 * h, 0.98 * w, 0.98 * h), bg_hint)
        why = "" if box else BACK if BACK in (why, why2) else why
    return box, why


def _find_in(frame: np.ndarray, rect, bg_hint: np.ndarray | None = None) -> tuple[tuple | None, str]:
    """GrabCut with everything outside rect as background."""
    h, w = frame.shape[:2]
    s = min(1.0, 320 / max(w, h))
    small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
    x0, y0, rw, rh = (int(round(v * s)) for v in rect)
    gm = np.full(small.shape[:2], cv2.GC_BGD, np.uint8)
    gm[y0:y0 + rh, x0:x0 + rw] = cv2.GC_PR_FGD
    if bg_hint is not None:
        hint = cv2.resize(bg_hint.astype(np.uint8), (gm.shape[1], gm.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
        gm[hint & (gm == cv2.GC_PR_FGD)] = cv2.GC_PR_BGD
    try:
        cv2.grabCut(small, gm, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)  # 5 passes: tight on busy mats (~0.2 s)
    except cv2.error:
        return None, "Point the camera at the item: all of it must be in the picture"
    m = ((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None, "Point the camera at the item: all of it must be in the picture"
    bx, by, bw, bh, area = stats[1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))]
    if area < 0.06 * rw * rh or bw < 6 or bh < 6:
        return None, "Point the camera at the item: all of it must be in the picture"
    touch = sum((bx <= x0 + 1, by <= y0 + 1, bx + bw >= x0 + rw - 1, by + bh >= y0 + rh - 1))
    if touch >= 2:  # the item spills over the frame (or the background was not told apart)
        return None, BACK
    return (bx / s, by / s, bw / s, bh / s), ""


def item_features(frame: np.ndarray, box):
    """ORB descriptors of the item (to recognise the same item again after losing it), or None."""
    x, y, w, h = (int(v) for v in box)
    c = frame[max(0, y):y + h, max(0, x):x + w]
    if c.size == 0:
        return None
    c = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY) if c.ndim == 3 else c
    s = 480 / max(c.shape) if max(c.shape) > 480 else 1
    c = cv2.resize(c, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else c
    return cv2.ORB_create(600).detectAndCompute(c, None)[1]


def same_item(desc, gallery, min_good: int = 15) -> bool:
    """Does this picture show the item? desc: its ORB descriptors; gallery: those of the photos taken so far. One of them has to match."""
    if desc is None or len(desc) < 2:
        return False
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    for g in gallery:
        if g is None or len(g) < 2:
            continue
        good = [p for p in bf.knnMatch(desc, g, k=2) if len(p) == 2 and p[0].distance < 0.75 * p[1].distance]
        if len(good) >= min_good:
            return True
    return False


# ---------------------------------------------------------------- offline masks


def grabcut_mask(img: np.ndarray, rect, fg_points: np.ndarray | None = None, max_side: int = 640, iters: int = 4,
                 bg_hint: np.ndarray | None = None, outside: np.ndarray | None = None) -> np.ndarray:
    """Item-vs-background mask (0/255) seeded by a box (+ optional sure-item points). Falls back to the box.
    bg_hint: pixels known to look like background (e.g. the visible mat); marked 'probably background', never 'sure',
    so a dark item standing on black squares is not cut away. outside: pixels that are certainly not the item."""
    h, w = img.shape[:2]
    x, y, rw, rh = rect
    x0, y0 = int(max(0, x - 0.25 * rw)), int(max(0, y - 0.25 * rh))
    x1, y1 = int(min(w, x + 1.25 * rw)), int(min(h, y + 1.25 * rh))
    full = np.zeros((h, w), np.uint8)
    bx0, by0, bx1, by1 = int(max(0, x)), int(max(0, y)), int(min(w, x + rw)), int(min(h, y + rh))
    if bx1 <= bx0 or by1 <= by0:
        return full
    crop = img[y0:y1, x0:x1]
    s = min(1.0, max_side / max(crop.shape[:2]))
    small = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop
    gm = np.full(small.shape[:2], cv2.GC_BGD, np.uint8)
    rx0, ry0 = int((bx0 - x0) * s), int((by0 - y0) * s)
    rx1, ry1 = int((bx1 - x0) * s), int((by1 - y0) * s)
    gm[ry0:ry1, rx0:rx1] = cv2.GC_PR_FGD
    if bg_hint is not None:
        hint = bg_hint[y0:y1, x0:x1].astype(np.uint8)
        hint = cv2.resize(hint, (gm.shape[1], gm.shape[0]), interpolation=cv2.INTER_NEAREST) if s < 1 else hint
        gm[(hint > 0) & (gm == cv2.GC_PR_FGD)] = cv2.GC_PR_BGD
    if outside is not None:
        out = outside[y0:y1, x0:x1].astype(np.uint8)
        gm[(cv2.resize(out, (gm.shape[1], gm.shape[0]), interpolation=cv2.INTER_NEAREST) if s < 1 else out) > 0] = cv2.GC_BGD
    if fg_points is not None and len(fg_points):
        p = ((fg_points - [x0, y0]) * s).astype(int)
        p = p[(p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < gm.shape[1]) & (p[:, 1] < gm.shape[0])]
        for px, py in p:
            cv2.circle(gm, (int(px), int(py)), 2, cv2.GC_FGD, -1)
    fallback = full.copy()
    fallback[by0:by1, bx0:bx1] = 255
    if not np.any(gm == cv2.GC_BGD):  # item fills the whole view: nothing known as background
        return fallback
    try:
        bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
        cv2.grabCut(small, gm, None, bg, fg, iters, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return fallback
    m = np.where((gm == cv2.GC_FGD) | (gm == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:  # keep the biggest blob, fill its holes
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = np.where(lab == big, 255, 0).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(m, cnts, -1, 255, -1)
    if m.sum() < 0.05 * 255 * (rx1 - rx0) * (ry1 - ry0):  # GrabCut collapsed: trust the box instead
        return fallback
    m = cv2.resize(m, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR) if s < 1 else m
    full[y0:y1, x0:x1] = np.where(m > 127, 255, 0).astype(np.uint8)
    return full

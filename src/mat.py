"""Scale mat: 500 x 500 mm ChArUco board (10 x 10 squares of 50 mm), PDF generator (one sheet or taped tiles),
detection, and the scale + floor alignment used by the 3D build.

One make_board() is used for printing, detection and calibration, so they can never disagree.
"""

from __future__ import annotations

import math
import zlib
from pathlib import Path

import cv2
import numpy as np

from util import atomic_write_bytes

SQUARES = 10
SQUARE_MM = 50.0
MARKER_RATIO = 0.7  # 35 mm marker in a 50 mm square
DICT_ID = cv2.aruco.DICT_5X5_100
BOARD_MM = SQUARES * SQUARE_MM
CORNERS_PER_ROW = SQUARES - 1  # 9 x 9 inner corners, id = row * 9 + col
PAPERS = {"A4": (210.0, 297.0), "Letter": (215.9, 279.4), "A3": (297.0, 420.0), "A1": (594.0, 841.0)}
STRIP_MM = 16.0  # label + 100 mm check bar under each tile


def make_board(square_mm: float = SQUARE_MM) -> cv2.aruco.CharucoBoard:
    """The mat's pattern. The one place it is defined: printing, detection and calibration all use it."""
    d = cv2.aruco.getPredefinedDictionary(DICT_ID)
    return cv2.aruco.CharucoBoard((SQUARES, SQUARES), square_mm, square_mm * MARKER_RATIO, d)


def board_rects(board: cv2.aruco.CharucoBoard | None = None) -> list[tuple[float, float, float, float]]:
    """All black areas of the board as (x, y, w, h) in board mm, y down (same as OpenCV board coordinates)."""
    board = board or make_board()
    sq = board.getSquareLength()
    d = board.getDictionary()
    rects = []
    marker_cells = set()
    for corners, mid in zip(board.getObjPoints(), board.getIds().ravel()):
        c = np.asarray(corners)[:, :2]
        x0, y0 = c.min(axis=0)
        size = c.max(axis=0)[0] - x0
        marker_cells.add((int((x0 + size / 2) // sq), int((y0 + size / 2) // sq)))
        bits = cv2.aruco.generateImageMarker(d, int(mid), d.markerSize + 2, borderBits=1)
        cell = size / bits.shape[0]
        for r, row in enumerate(bits):
            for col, v in enumerate(row):
                if v < 128:
                    rects.append((x0 + col * cell, y0 + r * cell, cell, cell))
    for j in range(SQUARES):
        for i in range(SQUARES):
            if (i, j) not in marker_cells:
                rects.append((i * sq, j * sq, sq, sq))
    return rects


def render_board(px_per_mm: float = 4.0, board=None) -> np.ndarray:
    """Raster image of exactly what the PDF prints (used by tests and the on-screen preview)."""
    board = board or make_board()
    size = int(round(BOARD_MM * px_per_mm))
    img = np.full((size, size), 255, np.uint8)
    for x, y, w, h in board_rects(board):
        x0, y0 = int(round(x * px_per_mm)), int(round(y * px_per_mm))
        x1, y1 = int(round((x + w) * px_per_mm)), int(round((y + h) * px_per_mm))
        img[y0:y1, x0:x1] = 0
    return img


# ---------------------------------------------------------------- tile layout


def paper_size(paper: str) -> tuple[float, float]:
    """"A4" or "500x500" as (width, height) in mm. Raises ValueError for anything else."""
    if paper in PAPERS:
        return PAPERS[paper]
    try:
        w, h = (float(v) for v in paper.lower().replace("mm", "").split("x"))
    except ValueError:
        raise ValueError(f"paper must be one of {', '.join(PAPERS)} or WxH in mm, e.g. 500x500") from None
    if not (100 <= w <= 2000 and 100 <= h <= 2000):
        raise ValueError("custom paper must be between 100 and 2000 mm per side")
    return w, h


def layout(paper: str, margin: float = 8.0) -> dict:
    """Split the 10 x 10 board into page tiles snapped to whole squares; picks the orientation with fewer pages."""
    if not 3 <= margin <= 30:
        raise ValueError("margin must be 3–30 mm")
    pw, ph = paper_size(paper)
    best = None
    if min(pw, ph) >= BOARD_MM:  # one sheet (A1, or a print shop's 500 x 500 mm): no tiles, portrait
        best = {"page_mm": (min(pw, ph), max(pw, ph)), "per_col": SQUARES, "per_row": SQUARES, "cols": 1, "rows": 1,
                "pages": 1, "margin": margin}
    for w, h in ((pw, ph), (ph, pw)) if best is None else ():
        per_c = int((w - 2 * margin) // SQUARE_MM)
        per_r = int((h - 2 * margin - STRIP_MM) // SQUARE_MM)
        if per_c < 1 or per_r < 1:
            continue
        per_c, per_r = min(per_c, SQUARES), min(per_r, SQUARES)
        nc, nr = math.ceil(SQUARES / per_c), math.ceil(SQUARES / per_r)
        cand = {"page_mm": (w, h), "per_col": per_c, "per_row": per_r, "cols": nc, "rows": nr, "pages": nc * nr, "margin": margin}
        if best is None or cand["pages"] < best["pages"]:
            best = cand
    if best is None:
        raise ValueError("paper too small for a 50 mm square")
    best["tiles"] = [
        {"row": r, "col": c, "sx0": c * best["per_col"], "sy0": r * best["per_row"],
         "sx1": min((c + 1) * best["per_col"], SQUARES), "sy1": min((r + 1) * best["per_row"], SQUARES)}
        for r in range(best["rows"]) for c in range(best["cols"])
    ]
    best["single"] = best["pages"] == 1
    return best


# ---------------------------------------------------------------- minimal PDF writer


class _Page:
    """One page of the PDF. Everything is given in mm from the top left corner; PDF itself counts in points from the bottom."""

    def __init__(self, w_mm: float, h_mm: float):
        self.w, self.h, self.ops = w_mm, h_mm, []

    def _p(self, v: float) -> str:
        """Millimetres as PDF points."""
        return f"{v * 72 / 25.4:.3f}"

    def rect(self, x, y, w, h, fill=True):
        """A rectangle, filled or only its outline."""
        self.ops.append(f"{self._p(x)} {self._p(self.h - y - h)} {self._p(w)} {self._p(h)} re {'f' if fill else 'S'}")

    def line(self, x0, y0, x1, y1, width=0.3, dash=None):
        """A line; dash: length of the dashes in mm."""
        d = f"[{self._p(dash)} {self._p(dash)}] 0 d" if dash else "[] 0 d"
        self.ops.append(f"{self._p(width)} w {d} {self._p(x0)} {self._p(self.h - y0)} m {self._p(x1)} {self._p(self.h - y1)} l S")

    def poly(self, pts):
        """A filled shape through these points."""
        path = " ".join(f"{self._p(x)} {self._p(self.h - y)} {'m' if i == 0 else 'l'}" for i, (x, y) in enumerate(pts))
        self.ops.append(path + " h f")

    def text(self, x, y, s, size=9):
        """A line of text; only plain ASCII, since the built-in font has no more."""
        s = s.encode("ascii", "replace").decode().replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        self.ops.append(f"BT /F1 {size} Tf {self._p(x)} {self._p(self.h - y)} Td ({s}) Tj ET")


def _write_pdf(pages: list[_Page]) -> bytes:
    """The pages as a PDF file (written by hand: no PDF package needed)."""
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>", None, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for pg in pages:
        stream = zlib.compress("\n".join(pg.ops).encode("ascii"))
        objs.append(b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(stream) + stream + b"\nendstream")
        content_id = len(objs)
        w, h = pg.w * 72 / 25.4, pg.h * 72 / 25.4
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.3f} {h:.3f}] /Contents {content_id} 0 R "
                    f"/Resources << /Font << /F1 3 0 R >> >> >>".encode())
        kids.append(len(objs))
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>".encode()
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def _check_bar(pg: _Page, x, y):
    """The 100 mm bar with which the user checks the printer."""
    pg.rect(x, y, 100, 2.5)
    for k in range(11):
        pg.line(x + 10 * k, y + 2.5, x + 10 * k, y + (5 if k % 5 == 0 else 4), 0.25)
    pg.text(x + 103, y + 3, "This bar must measure exactly 100 mm. If not, enter what it measures in the app.", 6.5)


def _front_mark(pg: _Page, cx, y):
    """The arrow at the edge that faces the user."""
    pg.poly([(cx - 5, y), (cx + 5, y), (cx, y + 5)])
    pg.text(cx + 8, y + 4.5, "FRONT EDGE - this side faces you", 9)


def make_pdf(paper: str = "A4", margin: float = 8.0, path: Path | str | None = None) -> tuple[bytes, dict]:
    """The mat as a PDF: one sheet when it fits, else a cover page and tiles to tape together.

    paper: a name or "WxH" in mm; margin: what the printer leaves white, in mm; path: also save it there. Returns (the PDF, the layout)."""
    lay = layout(paper, margin)
    rects = board_rects()
    w, h = lay["page_mm"]
    pages = []

    def draw_tile(pg, t, ox, oy):
        x0, y0, x1, y1 = (v * SQUARE_MM for v in (t["sx0"], t["sy0"], t["sx1"], t["sy1"]))
        for rx, ry, rw, rh in rects:
            if x0 - 1e-6 <= rx and rx + rw <= x1 + 1e-6 and y0 - 1e-6 <= ry and ry + rh <= y1 + 1e-6:
                pg.rect(ox + rx - x0, oy + ry - y0, rw, rh)
        return x1 - x0, y1 - y0

    if lay["single"]:
        pg = _Page(w, h)
        ox = (w - BOARD_MM) / 2
        if h - BOARD_MM >= margin + 8 + 22:  # room for title, FRONT mark and check bar
            pg.text(ox, margin + 4, "Photogrammetry scale mat - 50 mm squares - print at 100% (Actual size)", 10)
            oy = margin + 8
            draw_tile(pg, lay["tiles"][0], ox, oy)
            _front_mark(pg, ox + BOARD_MM / 2, oy + BOARD_MM + 3)
            _check_bar(pg, ox, oy + BOARD_MM + 12)
        else:  # sheet barely bigger than the mat (print shop): board only; its bottom edge is the FRONT
            draw_tile(pg, lay["tiles"][0], ox, (h - BOARD_MM) / 2)
        pages.append(pg)
    else:
        cover = _Page(w, h)
        m = margin + 4
        cover.text(m, m + 6, "Photogrammetry scale mat (50 x 50 cm, 50 mm squares)", 14)
        steps = [
            f"1. Print all {lay['pages']} tile pages at 100% / 'Actual size' (no 'fit to page').",
            "2. Check the 100 mm bar below with a ruler. If it is not 100 mm, enter what it measures in the app.",
            "3. Cut along the dashed lines only (outer edges stay as printed).",
            "4. Lay the tiles out like the map below (Row 1 at the back, FRONT row nearest you).",
            "5. Butt the edges together so black and white corners line up; tape on the back.",
            "6. Keep the mat flat on a table. Put the item in the middle.",
        ]
        for i, s in enumerate(steps):
            cover.text(m, m + 16 + 6 * i, s, 9)
        cell = min((w - 2 * m) / lay["cols"], 22.0)
        my = m + 60
        for t in lay["tiles"]:
            cx, cy = m + t["col"] * cell, my + t["row"] * cell
            for a, b, c2, d in ((cx, cy, cx + cell, cy), (cx + cell, cy, cx + cell, cy + cell), (cx, cy + cell, cx + cell, cy + cell), (cx, cy, cx, cy + cell)):
                cover.line(a, b, c2, d, 0.3)
            cover.text(cx + 2, cy + cell / 2 + 1.5, f"R{t['row'] + 1}C{t['col'] + 1}", 7)
        _front_mark(cover, m + lay["cols"] * cell / 2, my + lay["rows"] * cell + 3)
        _check_bar(cover, m, my + lay["rows"] * cell + 14)
        pages.append(cover)
        for t in lay["tiles"]:
            pg = _Page(w, h)
            ox = oy = margin
            tw, th = draw_tile(pg, t, ox, oy)
            # dashed cut lines only where this tile meets a neighbour
            if t["col"] > 0:
                pg.line(ox, oy - 3, ox, oy + th + 3, 0.25, dash=1.5)
            if t["col"] < lay["cols"] - 1:
                pg.line(ox + tw, oy - 3, ox + tw, oy + th + 3, 0.25, dash=1.5)
            if t["row"] > 0:
                pg.line(ox - 3, oy, ox + tw + 3, oy, 0.25, dash=1.5)
            if t["row"] < lay["rows"] - 1:
                pg.line(ox - 3, oy + th, ox + tw + 3, oy + th, 0.25, dash=1.5)
            for cx, cy in ((ox, oy), (ox + tw, oy), (ox, oy + th), (ox + tw, oy + th)):  # corner ticks
                pg.line(cx - 2, cy, cx + 2, cy, 0.2)
                pg.line(cx, cy - 2, cx, cy + 2, 0.2)
            label_y = oy + th + 5
            pg.text(ox, label_y, f"Row {t['row'] + 1} - Col {t['col'] + 1} (of {lay['rows']} x {lay['cols']})", 9)
            if t["row"] == lay["rows"] - 1:
                _front_mark(pg, ox + tw / 2 + 25, label_y - 3.5)
            _check_bar(pg, ox, label_y + 3)
            pages.append(pg)
    data = _write_pdf(pages)
    if path:
        atomic_write_bytes(path, data)
    return data, lay


# ---------------------------------------------------------------- detection + alignment


_detector_cache: dict = {}


def detect(gray: np.ndarray, board=None) -> tuple[np.ndarray, np.ndarray]:
    """ChArUco corners in an image -> (ids (N,), pixel xy (N, 2)). Works with half the mat hidden."""
    board = board or make_board()
    key = id(board)
    if key not in _detector_cache:
        _detector_cache.clear()
        _detector_cache[key] = cv2.aruco.CharucoDetector(board)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    corners, ids, _, _ = _detector_cache[key].detectBoard(gray)
    if ids is None or len(ids) == 0:
        return np.zeros(0, int), np.zeros((0, 2), np.float32)
    return ids.ravel().astype(int), corners.reshape(-1, 2).astype(np.float32)


def corner_board_xy(ids: np.ndarray, square_mm: float = SQUARE_MM) -> np.ndarray:
    """Board coordinates (OpenCV: x right, y towards the FRONT edge) of corner ids, in mm."""
    r, c = np.divmod(np.asarray(ids), CORNERS_PER_ROW)
    return np.stack([(c + 1) * square_mm, (r + 1) * square_mm], axis=1).astype(np.float64)


def board_to_world(xy: np.ndarray, square_mm: float = SQUARE_MM) -> np.ndarray:
    """World frame: origin at mat centre, X along the front edge, Y away from the front (front = -Y), Z up."""
    half = SQUARES * square_mm / 2
    return np.stack([xy[:, 0] - half, half - xy[:, 1], np.zeros(len(xy))], axis=1)


def _kabsch(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t minimising |R a + t - b|."""
    ca, cb = a.mean(0), b.mean(0)
    u, _, vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    return r, cb - r @ ca


def align(points_by_id: dict[int, np.ndarray], square_mm: float = SQUARE_MM) -> dict | None:
    """Model-space mat corners -> similarity transform into the mat world frame (mm).

    Scale = median over neighbouring corner pairs (tape errors at seams only spoil a few pairs);
    rotation/translation from a rigid fit, refitted once without outliers.
    """
    ids = np.array(sorted(points_by_id))
    if len(ids) < 6:
        return None
    pts = np.array([points_by_id[i] for i in ids], float)
    index = {int(i): k for k, i in enumerate(ids)}
    ratios = []
    for i in ids:
        r, c = divmod(int(i), CORNERS_PER_ROW)
        for j in ((i + 1) if c < CORNERS_PER_ROW - 1 else None, i + CORNERS_PER_ROW):
            if j is not None and int(j) in index:
                d = np.linalg.norm(pts[index[int(i)]] - pts[index[int(j)]])
                if d > 0:
                    ratios.append(square_mm / d)
    if len(ratios) < 3:
        return None
    s = float(np.median(ratios))
    world = board_to_world(corner_board_xy(ids, square_mm), square_mm)
    keep = np.ones(len(ids), bool)
    for _ in range(2):
        rot, t = _kabsch(s * pts[keep], world[keep])
        res = np.linalg.norm((s * pts) @ rot.T + t - world, axis=1)
        keep = res <= max(3 * np.median(res), 2.0)
    return {"scale": s, "R": rot, "t": t, "rms_mm": float(np.sqrt(np.mean(res[keep] ** 2))), "corners": int(keep.sum())}

"""Around the shape: pick the item's region, cut it out in every photo (GrabCut), carve a rough block from the outlines, stand the
item upright and mesh what stereo.py measured, then colour it: vertex colours + a photo texture (core/paint.cpp).
"""

from __future__ import annotations

import ctypes
import logging

import cv2
import numpy as np
from scipy.ndimage import binary_erosion, gaussian_filter, label
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from scipy.spatial import cKDTree

import native
import power
import syscheck
import track
from util import UserError

log = logging.getLogger(__name__)


def workers(gb_each: float) -> int:
    """How many photos to work on at once: the power mode's threads, fewer when they would not fit in the free memory
    (a full PC starts swapping, which is far slower, or the build crashes). The results don't depend on it."""
    return max(1, min(cv2.getNumThreads(), int(syscheck.ram_gb()[1] * 0.8 / gb_each)))


def project(pts: np.ndarray, r: np.ndarray, t: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points -> pixels + camera depth. K's last row is (0, 0, 1), so the 3rd row of K[R|t] gives the depth.
    cv2.transform: about 2x faster than numpy for this (SIMD, threads)."""
    if len(pts) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    pts = np.ascontiguousarray(pts, np.float32 if pts.dtype == np.float32 else np.float64)  # float32 texels stay float32 (1e-4 px)
    h = cv2.transform(pts.reshape(-1, 1, 3), k @ np.column_stack([r, t])).reshape(-1, 3)
    z = h[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = h[:, :2] / z[:, None]
    return uv, z


def scaled_k(k: np.ndarray, s: float) -> np.ndarray:
    """K for a photo resized by s. Pixel centres sit at whole numbers, so x -> (x + 0.5) s - 0.5: with x -> x s alone,
    everything measured in the small photo is up to half of its pixels off."""
    return np.array([[s, 0, (s - 1) / 2], [0, s, (s - 1) / 2], [0, 0, 1]]) @ k


# ---------------------------------------------------------------- which points are the item


def object_region(points, cams, ks, sizes, boxes, has_mat: bool, floor_tol: float | None = None, box_pad: float = 0.1,
                  vote: float = 0.5, region_pad: float = 0.08):
    """Item points + padded bounding box. Mat: points above the mat. No mat but a textured table (floor_tol from
    sfm.floor_frame): points above the table. Boxes (live tracker / first-frame box): points inside the box in at
    least half the frames that see them."""
    p = points[~np.isnan(points[:, 0])]
    sel = np.ones(len(p), bool)
    if has_mat:
        sel &= (p[:, 2] > 3) & (np.abs(p[:, 0]) < 270) & (np.abs(p[:, 1]) < 270)
    elif floor_tol:
        sel &= p[:, 2] > 3 * floor_tol  # drop the table, which sits inside the item box in many views
    box_imgs = [i for i, b in enumerate(boxes) if b is not None and cams[i] is not None]
    if box_imgs:
        votes, seen = np.zeros(len(p)), np.zeros(len(p))
        for i in box_imgs:
            uv, z = project(p, *cams[i], ks[i])
            w, h = sizes[i]
            infront = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < w) & (uv[:, 1] < h)
            x, y, bw, bh = boxes[i]
            x, y, bw, bh = x - box_pad * bw, y - box_pad * bh, (1 + 2 * box_pad) * bw, (1 + 2 * box_pad) * bh
            inside = infront & (uv[:, 0] >= x) & (uv[:, 0] <= x + bw) & (uv[:, 1] >= y) & (uv[:, 1] <= y + bh)
            votes += inside
            seen += infront
        sel &= votes >= vote * np.maximum(seen, 1)
        if len(box_imgs) == 1 and not has_mat:  # one box only: the item is the nearest cluster in that view
            _, z = project(p, *cams[box_imgs[0]], ks[box_imgs[0]])
            if np.any(sel):
                sel &= z <= np.median(z[sel]) * 1.25
    elif not has_mat:
        raise UserError("No mat was found, so the item must be marked: draw a box around it on the first photo.")
    q = p[sel]
    if len(q) < 30:
        raise UserError("Too few points on the item. Make sure it has visible texture, and that the box (or mat) is right.")
    med = np.median(q, axis=0)
    mad = np.median(np.abs(q - med), axis=0) + 1e-9
    q = q[np.all(np.abs(q - med) <= 6 * mad, axis=1)]
    lo, hi = np.percentile(q, 1, axis=0), np.percentile(q, 99, axis=0)
    pad = region_pad * float((hi - lo).max())
    lo, hi = lo - pad, hi + pad
    if has_mat or floor_tol:
        lo[2] = 0.0
    return q, lo, hi


def box_corners(lo, hi) -> np.ndarray:
    """The 8 corners of a box from its lowest and highest corner."""
    return np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def make_masks(images, cams, ks, lo, hi, obj_pts, progress=None, square_mm: float | None = None, floor: bool = False,
               boxes=None, box_pad: float = 0.1) -> tuple[list[np.ndarray | None], np.ndarray, np.ndarray]:
    """GrabCut per photo, seeded by the item's box projected from 3D and its sparse points.
    boxes (the live tracker's box per photo, or None): the search is kept inside it (10 % padding). The projected
    3D box is much looser, and what stands under the item (a stand, a draped cloth) then got cut out with it in
    nearly every photo, so carving kept it as a wedge under the item.
    square_mm (mat scans): the visible mat is predicted from the camera pose and marked as probable background.
    floor (no mat, table found at Z = 0): table pixels that look the same from the neighbouring photos likewise.
    Each photo is cut out alone (at a smaller size: only a start), then twice more knowing the rough shape most photos
    agree on (what is well outside it is background: a bag or door behind the item is not there from the other sides).
    Outlines that still don't fit that shape are left out (None).
    Returns (masks, lo, hi): the region comes from the few matched points, which can stop short of a plain lid or side
    and would slice it off, so the search starts wider and the region is then set by the shape that was found."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    grow = 0.2 * float((hi - lo).max())
    wide = lo - [grow, grow, 0], hi + grow  # not downwards: only what the item stands on is there
    corners = box_corners(lo, hi)
    jobs = []  # per-photo setup here in this thread: numpy's maths library (OpenBLAS) crashes when threads call it at once
    for i, img in enumerate(images):
        if cams[i] is None:
            continue
        h, w = img.shape[:2]
        uv, z = project(corners, *cams[i], ks[i])
        if np.any(z <= 0):
            continue
        x0, y0 = np.clip(uv.min(0), 0, [w, h])
        x1, y1 = np.clip(uv.max(0), 0, [w, h])
        if boxes is not None and boxes[i] is not None:
            bx, by, bw, bh = boxes[i]
            x0, y0 = max(x0, bx - box_pad * bw), max(y0, by - box_pad * bh)
            x1, y1 = min(x1, bx + (1 + box_pad) * bw), min(y1, by + (1 + box_pad) * bh)
        if x1 - x0 < 8 or y1 - y0 < 8:
            continue
        puv, pz = project(obj_pts, *cams[i], ks[i])
        fg = puv[(pz > 0) & (puv[:, 0] >= x0) & (puv[:, 0] < x1) & (puv[:, 1] >= y0) & (puv[:, 1] < y1)]
        hint = mat_background(img, *cams[i], ks[i], square_mm) if square_mm else floor_background(i, images, cams, ks) if floor else None
        jobs.append((i, (x0, y0, x1 - x0, y1 - y0), fg, hint))

    def one(job, rough=None):  # GrabCut only (OpenCV, safe to run on several threads; it releases the GIL)
        i, rect, fg, hint = job
        with power.Chunk(progress):
            cv2.setRNGSeed(1000 + i)  # GrabCut's random start, per photo: same masks whichever thread runs it
            outside = None
            if rough is not None:
                pad = max(3, round(MARGIN * np.sqrt((rough > 0).sum())))
                disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1,) * 2)
                near = cv2.dilate(rough, disc)
                outside, (x, y, w, h), (nx, ny, nw, nh), (bx, by, bw, bh) = near == 0, cv2.boundingRect(rough), cv2.boundingRect(near), rect
                # the box can cut a side off: where the rough shape clearly reaches past it, search as far as that shape
                x0, y0 = nx if x < bx - pad else bx, ny if y < by - pad else by
                x1, y1 = nx + nw if x + w > bx + bw + pad else bx + bw, ny + nh if y + h > by + bh + pad else by + bh
                rect = (x0, y0, x1 - x0, y1 - y0)
                fg = fg[cv2.erode(rough, disc, borderValue=255)[fg[:, 1].astype(int), fg[:, 0].astype(int)] > 0]  # a point a little off the edge would force background in
                hint = rough == 0 if hint is None else hint | (rough == 0)  # starting from the known outline needs half the iterations
            side, iters = (400, 4) if rough is None and len(jobs) >= MIN_AGREE else (640, 2 if rough is not None else 4)
            m = track.grabcut_mask(images[i], rect, fg, side, iters, bg_hint=hint, outside=outside)
            return cv2.dilate(m, np.ones((3, 3), np.uint8))  # a little generous: never cut real parts

    def cut(rough, start):
        masks: list = [None] * len(images)
        with ThreadPoolExecutor(workers(0.1)) as ex:
            running = {ex.submit(one, job, rough and rough[job[0]]): job[0] for job in jobs}
            for n_done, fut in enumerate(as_completed(running), 1):
                masks[running[fut]] = fut.result()
                if progress:
                    progress.update(start + 33 * n_done / max(1, len(jobs)))
        return masks

    masks = cut(None, 0)
    if len(jobs) < MIN_AGREE:
        return masks, lo, hi
    for start in (33, 66):  # the second time the rough shape is already much cleaner
        rough = rough_outlines(masks, cams, ks, *wide)
        if rough is None:
            return masks, lo, hi
        masks = cut(rough, start)
    return keep_agreeing(masks, rough, cams, ks, *wide)


def keep_agreeing(masks, rough: dict, cams, ks, lo, hi) -> tuple[list[np.ndarray | None], np.ndarray, np.ndarray]:
    """Leave out the outlines that don't fit the shape most of them agree on; (masks, lo, hi) with the region that shape fills."""
    wide = lo, hi
    for i, m in rough.items():
        fit = ((masks[i] > 0) & (m > 0)).sum() / max(((masks[i] > 0) | (m > 0)).sum(), 1)
        if fit < MIN_FIT:
            log.info("photo %d: its outline does not fit the other photos (%.2f), left out", i, fit)
            masks[i] = None
    if sum(m is not None for m in masks) >= 5:
        occ, origin, v = carve(masks, cams, ks, *wide, 96, tol_share=0.2)  # as in rough_outlines: some outlines lack a part
        if occ.any():
            idx = np.argwhere(occ)
            lo, hi = np.maximum(origin + (idx.min(0) - 2) * v, wide[0]), np.minimum(origin + (idx.max(0) + 3) * v, wide[1])
    return masks, lo, hi


MIN_AGREE = 8  # photos: with fewer, one bad outline is too large a share of the vote
MARGIN = 0.06  # of the item's size in the photo: how far outside the rough shape the item may still reach
MIN_FIT = 0.6
SOFT = 0.7  # voxels: how far the grid is smoothed before the surface is taken from it


def rough_outlines(masks, cams, ks, lo, hi, sizes: dict | None = None, tol_share: float = 0.2, n_long: int = 96) -> dict | None:
    """{photo: outline of the coarse shape that most outlines agree on}, None when they agree on nothing.
    sizes: {photo: (width, height)} to draw it in, instead of the photos that have an outline."""
    occ, origin, v = carve(masks, cams, ks, lo, hi, n_long, tol_share=tol_share)
    if occ.sum() < 50:
        return None
    return _drawn(origin + (np.argwhere(occ & ~binary_erosion(occ)) + 0.5) * v, v, cams, ks, sizes or {i: m.shape[::-1] for i, m in enumerate(masks) if m is not None})


def _drawn(pts, v: float, cams, ks, sizes: dict) -> dict:
    """{photo: outline of the voxels (size v) around pts}; of a camera that stands among them, what is in front of it."""
    out = {}
    for i, (w, h) in sizes.items():
        uv, z = project(pts, *cams[i], ks[i])
        uv, z = uv[z > 0], z[z > 0]
        if not len(z):
            out[i] = np.zeros((h, w), np.uint8)
            continue
        s = min(1.0, 2 * float(np.median(z)) / (v * ks[i][0, 0]))  # one voxel = 2 pixels: the drawn points leave no gaps
        small = np.zeros((int(np.ceil(h * s)), int(np.ceil(w * s))), np.uint8)
        q = np.floor(uv * s).astype(int)
        q = q[(q >= 0).all(1) & (q[:, 0] < small.shape[1]) & (q[:, 1] < small.shape[0])]
        small[q[:, 1], q[:, 0]] = 255
        small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        out[i] = np.where(cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR) > 127, 255, 0).astype(np.uint8)
    return out


def floor_background(i, images, cams, ks, n_nbrs: int = 3, thresh: float = 14.0) -> np.ndarray:
    """No mat: pixels whose ray meets the table (Z = 0) at a spot that has the same colour in the nearest photos.
    The raised item has parallax, so its pixels don't line up through the floor plane; the table does."""
    h, w = images[i].shape[:2]
    s = 0.5
    r, t = cams[i]
    c = -r.T @ t
    others = sorted((j for j, cj in enumerate(cams) if cj is not None and j != i), key=lambda j: np.linalg.norm(-cams[j][0].T @ cams[j][1] - c))
    uu, vv = np.meshgrid((np.arange(int(w * s)) + 0.5) / s - 0.5, (np.arange(int(h * s)) + 0.5) / s - 0.5)  # small-pixel centres in full-size pixels
    rays = np.stack([uu.ravel(), vv.ravel(), np.ones(uu.size)], 1) @ np.linalg.inv(ks[i]).T @ r  # world directions
    lam = -c[2] / np.where(np.abs(rays[:, 2]) < 1e-9, 1e-9, rays[:, 2])
    pts = c + lam[:, None] * rays
    small = lambda im: cv2.GaussianBlur(cv2.resize(im, (uu.shape[1], uu.shape[0]), interpolation=cv2.INTER_AREA), (0, 0), 1.0).astype(np.float32)
    ref = small(images[i])
    agree = np.zeros(uu.size, np.int8)
    for j in others[:n_nbrs]:
        uv, z = project(pts, *cams[j], ks[j])
        m = (lam > 0) & (z > 0)
        mx, my = (((uv + 0.5) * s - 0.5).astype(np.float32).reshape(*uu.shape, 2).transpose(2, 0, 1))
        col = cv2.remap(small(images[j]), mx, my, cv2.INTER_LINEAR, borderValue=(-999, -999, -999))
        diff = np.abs(col - ref).mean(axis=2).ravel()
        agree += (m & (diff < thresh)).astype(np.int8)
    bg = (agree >= 2).reshape(uu.shape).astype(np.uint8)
    bg = cv2.erode(bg, np.ones((3, 3), np.uint8))
    return cv2.resize(bg, (w, h), interpolation=cv2.INTER_NEAREST) > 0


# ---------------------------------------------------------------- carving


def carve(masks, cams, ks, lo, hi, n_long: int, min_voxel: float = 0.0, progress=None, tol_share: float = 0.05):
    """Visual hull: a voxel survives unless it falls outside the item's outline in more than a few photos
    (the tolerance absorbs a few bad masks). Plane sweep: one Z layer of the grid is a plane, so its picture in a photo
    is a homography and a single warpPerspective reads the outline for the whole layer (~40x faster than per voxel).
    Then only the item is kept: where few photos look, no outline cuts anything off, and scraps stay around it."""
    views = [i for i, m in enumerate(masks) if m is not None]
    if len(views) < 5:
        raise UserError("Too few photos could be used for the shape (need at least 5).")
    size = hi - lo
    v = max(float(size.max()) / n_long, min_voxel)
    dims = np.maximum(1, np.ceil(size / v).astype(int))
    tol = max(1, round(tol_share * len(views)))
    occ, looks = np.zeros(dims, bool), np.zeros(dims, np.uint8)
    rows, cols = np.arange(dims[0])[:, None], np.arange(dims[1])
    for z0 in range(dims[2]):
        with power.Chunk(progress):
            votes = np.zeros(dims[:2], np.uint8)
            for i in views:
                r, t = cams[i]
                corner = r @ np.array([lo[0] + 0.5 * v, lo[1] + 0.5 * v, lo[2] + (z0 + 0.5) * v]) + t
                to_cam = np.column_stack([v * r[:, 1], v * r[:, 0], corner])  # layer pixel (col j, row i, 1) -> camera xyz
                seen = cv2.warpPerspective(masks[i], ks[i] @ to_cam, (int(dims[1]), int(dims[0])),
                                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=1)  # off the photo: no vote
                out = seen == 0
                looks[:, :, z0] += seen != 1
                zc = to_cam[2]
                if zc[2] + min(0, zc[0] * (dims[1] - 1)) + min(0, zc[1] * (dims[0] - 1)) <= 0:  # layer partly behind this camera
                    out &= zc[1] * rows + zc[0] * cols + zc[2] > 0
                votes += out
            occ[:, :, z0] = votes <= tol
        if progress:
            progress.update(100 * (z0 + 1) / dims[2])
    piece = label(occ, np.ones((3, 3, 3)))[0].ravel()
    size = np.bincount(piece)
    if len(size) > 2:
        size[0] = 0
        looks = np.bincount(piece, looks.ravel()) / np.maximum(size, 1)
        main = (size * (looks > 0.5 * looks[size >= min(50, size.max())].max())).argmax()
        occ = ((size > 0.001 * size[main]) & (looks > 0.5 * looks[main]))[piece].reshape(dims)
    return occ, lo.copy(), v


def mat_background(img, r, t, k, square_mm: float) -> np.ndarray:
    """Pixels that look exactly like the printed mat should look from this camera: known background, used as a hint
    for the cut-out (only where the world frame is the mat's)."""
    import mat

    if "board" not in _MAT_CACHE:
        _MAT_CACHE["board"] = mat.render_board(2.0)
    board = _MAT_CACHE["board"]
    h, w = img.shape[:2]
    s, half = square_mm / mat.SQUARE_MM, mat.SQUARES * square_mm / 2
    a = np.array([[s / 2.0, 0, -half], [0, -s / 2.0, half], [0, 0, 1]])  # board image px -> world X, Y (front = -Y)
    hm = k @ np.column_stack([r[:, 0], r[:, 1], t]) @ a
    exp = cv2.warpPerspective(board, hm, (w, h), flags=cv2.INTER_LINEAR, borderValue=128)
    inside = cv2.warpPerspective(np.full_like(board, 255), hm, (w, h), flags=cv2.INTER_NEAREST) > 0
    if inside.sum() < 100:
        return np.zeros((h, w), bool)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thr, _ = cv2.threshold(gray[inside].reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k5 = np.ones((5, 5), np.uint8)
    exp_black = cv2.erode((exp < 60).astype(np.uint8), k5) > 0  # stay away from square edges
    exp_white = cv2.erode((exp > 195).astype(np.uint8), k5) > 0
    dark = gray < thr
    m = ((exp_black & dark) | (exp_white & ~dark)).astype(np.uint8)
    return cv2.erode(m, np.ones((3, 3), np.uint8)) > 0


_MAT_CACHE: dict = {}


def stand(depths: dict, cams, on_floor: bool = False) -> tuple[np.ndarray, float]:
    """How the item stands, from the measured surface: the turn that makes it upright (and lines up straight sides with
    the axes, or a box would be measured across its corners), and the height of its lowest point.
    The solved cameras leave it leaning a few degrees. Upright, its walls line up seen from above, and its rim, top and base
    each lie at one height: the least spread-out (lowest entropy) pair of histograms, within ~7 degrees. A small cost per
    degree keeps an item without such parts as it is.
    No photo looks under an item, so below the lowest measured point the outlines leave a cone, which made the item too
    tall (and, scaled to a typed height, too narrow).
    on_floor: it already stands upright on Z = 0 (the table was found), so only its sides are lined up."""
    x = []
    for i, (d, k, _) in depths.items():
        ys, xs = np.nonzero(np.isfinite(d))
        p = np.stack([xs, ys, np.ones_like(xs)], 1) @ np.linalg.inv(k).T * d[ys, xs, None]
        x.append((p - cams[i][1]) @ cams[i][0])
    x = np.concatenate(x)
    few = x[np.random.default_rng(0).permutation(len(x))[:20_000]]
    few = few - np.median(few, 0)
    size = 1.2 * np.percentile(np.linalg.norm(few, axis=1), 98)

    def turn(tilt):
        up = np.array([*np.sin(np.radians(tilt)), 0])
        up[2] = np.sqrt(1 - up @ up)
        right = np.cross([0, 1, 0], up)
        right /= np.linalg.norm(right)
        return np.stack([right, np.cross(up, right), up])

    def spread(p, bins):
        h = gaussian_filter(np.histogramdd(p, bins=bins, range=[(-size, size)] * p.shape[1])[0], 1)
        h = h[h > 0] / h.sum()
        return -np.sum(h * np.log(h))

    def cost(tilt):
        p = few @ turn(tilt).T
        return spread(p[:, 2:], 300) + spread(p[:, :2], 150) + 0.0005 * (tilt @ tilt)

    tilt = np.zeros(2)  # degrees towards x and y
    for step in () if on_floor else (2, 1, 0.5, 0.25):
        tilt = min((tilt + step * np.array([i, j]) for i in range(-2, 3) for j in range(-2, 3)), key=cost)
    r = turn(tilt)

    def spin(deg):
        a = np.radians(deg)
        return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]) @ r

    def footprint(deg):  # of the smallest rectangle around it, without the odd stray point
        return np.prod(np.ptp(np.percentile(few @ spin(deg)[:2].T, [1, 99], axis=0), axis=0))

    best = min(range(-45, 45), key=footprint)
    if footprint(best) < 0.92 * footprint(0):  # round items keep the front they have
        r = spin(best)
        log.info("the model's sides lined up: turned %d degrees", best)
    log.info("the model leaned %.1f degrees: straightened", np.degrees(np.arccos(min(1.0, r[2, 2]))))
    return r, 0.0 if on_floor else float(np.percentile(x @ r[2], 0.5))  # not the very lowest: a few depths are wrong


def to_mesh(occ: np.ndarray, origin: np.ndarray, v: float, flat_bottom: bool, max_faces: int = 0, floor_z: float = 0.0,
            turn: np.ndarray | None = None):
    """Marching cubes over the carved grid (occupancy, or 0..1 from fuse(); padded so the surface closes), largest
    piece only, turned upright by `turn` (from stand()), flat bottom at floor_z. max_faces: above it, decimated (the texture carries the fine detail; a dense mesh
    mostly costs time in the UV unwrap and texture stages). Decimating keeps thin walls such as a bowl's; meshing on
    every 2nd voxel instead stepped right over them and left holes."""
    import trimesh
    from skimage import measure

    turn = np.eye(3) if turn is None else turn
    if occ.sum() < 50:
        raise UserError("The carved shape came out empty. The item outline could not be found reliably; try a plainer background.")
    vol = np.pad(occ.astype(np.float32), 1)
    vol[:, :, 0] = vol[:, :, 1]  # the item goes on below the grid: smoothed against nothing there, thin floors got holes
    vol = gaussian_filter(vol, SOFT)
    vol[:, :, 0] = 0  # closed
    if flat_bottom:  # cut the grid at the floor: squashing vertices onto it instead folded the bottom (holes after decimating)
        x, y, z = (turn[2, i] * (origin[i] + (np.arange(n) - 0.5) * v) for i, n in enumerate(vol.shape))
        for k in range(vol.shape[2]):  # 0..1 across the voxels the floor passes through: a smooth cut, also when it is tilted
            np.minimum(vol[:, :, k], np.clip((x[:, None] + y + z[k] - floor_z) / v + 0.5, 0, 1), out=vol[:, :, k])
    verts, faces, _, _ = measure.marching_cubes(vol, 0.5, spacing=(v, v, v))
    verts = verts + origin - v  # undo the padding (voxel i centre = origin + (i + 0.5) v)
    verts += 0.5 * v
    m = trimesh.Trimesh(verts @ turn.T, faces, process=True)
    for decimate in (True, False):
        parts = m.split(only_watertight=False)
        if len(parts) > 1:
            m = max(parts, key=lambda p: len(p.faces))
        if not (decimate and max_faces and len(m.faces) > max_faces):
            break
        m = m.simplify_quadric_decimation(face_count=max_faces, aggression=5)  # can leave a few crumbs: the largest piece again
        # it folds some thin walls into back-to-back copies of one triangle (they flicker in viewers): drop both copies.
        # shortcut: a few pinched edges (4 faces) stay on thin walls (~10 in 80k on a bowl), no holes; fixing those needs a remesher
        _, inv, n = np.unique(np.sort(m.faces, 1), axis=0, return_inverse=True, return_counts=True)
        m.update_faces(n[inv.ravel()] == 1)
        m.remove_unreferenced_vertices()
    m.fix_normals()
    if m.volume < 0:  # fix_normals can turn a mesh that isn't quite closed inside out; then no photo colours it
        m.invert()
    return m


def glass(m, masks, cams, ks, lo, hi, turn: np.ndarray, floor_z: float):
    """(the see-through part (a glass dome) of an item as a surface of its own, or None; how much of the outlines m lacks). The depths go
    through it to what stands inside, so m lacks it, while the outlines agree that it is there: their shape, where it is well away from m."""
    occ, origin, v = carve(masks, cams, ks, lo, hi, 128, tol_share=0.1)
    if occ.sum() < 50:
        return None, 0.0
    some = [i for i, k in enumerate(masks) if k is not None]
    sizes = {i: masks[i].shape[::-1] for i in some[:: max(1, len(some) // 10)]}
    whole = _drawn(origin + (np.argwhere(occ) + 0.5) * v, v, cams, ks, sizes)
    points = np.vstack([m.vertices, m.triangles_center]) @ turn  # as before to_mesh turned them
    solid = _drawn(points, 2 * v, cams, ks, sizes)
    seen = {i: masks[i] > 0 for i in sizes}
    agree = np.median([(seen[i] & (whole[i] > 0)).sum() / max((seen[i] | (whole[i] > 0)).sum(), 1) for i in sizes])
    bare = float(np.median([(seen[i] & (solid[i] == 0)).sum() / max(seen[i].sum(), 1) for i in sizes]))
    log.info("the outlines agree %.2f on one shape, %.2f of it is not in the measured one", agree, bare)
    if agree < 0.85 or bare < 0.3:  # leaves reach 0.2, a dome 0.5
        return None, bare
    shell = to_mesh(gaussian_filter(occ.astype(np.float32), 1.5), origin, v, True, 20000, floor_z, turn)
    away = cKDTree(np.asarray(m.vertices)).query(shell.triangles_center)[0] > 3 * v
    shell.update_faces(away)
    shell.remove_unreferenced_vertices()
    return ((np.asarray(shell.vertices), np.asarray(shell.faces)) if away.any() else None), bare


# ---------------------------------------------------------------- colour


class _Photo(ctypes.Structure):  # as `struct Photo` in core/paint.cpp
    """A photo as core/paint.cpp wants it; the fields must stay as in its `struct Photo`."""

    _fields_ = [(n, ctypes.c_void_p) for n in ("img", "low", "zbuf", "edge", "sharp")] + [(n, ctypes.c_int32) for n in ("w", "h", "lw", "lh", "zw", "zh")] \
        + [("P", ctypes.c_float * 12), ("C", ctypes.c_float * 3)] + [(n, ctypes.c_float) for n in ("focal", "ls", "zs", "voxel", "margin", "whole")]


def _view(img, r, t, k, verts, faces, voxel, outline=None) -> _Photo:
    """What painting from one photo needs: the model's depth picture, how near each of its pixels is to an outline or an
    overlap, the photo's low band and how sharp it is. outline: the item's own in this photo."""
    h, w = img.shape[:2]
    zs = min(0.5, 1000 / max(w, h))
    zw, zh = int(np.ceil(w * zs)), int(np.ceil(h * zs))
    kz = scaled_k(k, zs)
    uv, z = project(verts, r, t, kz)
    uvz = np.ascontiguousarray(np.column_stack([uv, z]), np.float32)
    zbuf = np.full((zh, zw), 1e30, np.float32)
    native.lib().depth_raster(native.ptr(uvz), native.ptr(faces), len(faces), zw, zh, native.ptr(zbuf))
    on = zbuf < 1e29
    zmed = float(np.median(zbuf[on])) if on.any() else 1.0
    foot = zmed / kz[0, 0]  # one pixel of zbuf on the item
    box = np.ones((3, 3), np.uint8)
    jump = cv2.dilate(zbuf, box) - cv2.erode(zbuf, box) > max(5 * voxel, 6 * foot)
    margin = float(np.clip(2 * voxel / foot, 3, 12))
    # colour comes from the item only: in places the model is a hair larger, and the table showed on the foot of a bowl
    if outline is not None:  # 2 px inside it: a pixel of the low band below is that wide, and on the outline it holds both
        on &= cv2.erode(cv2.resize(outline, (zw, zh), interpolation=cv2.INTER_NEAREST), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    edge = np.minimum(cv2.distanceTransform((~jump if outline is None else on & ~jump).astype(np.uint8), cv2.DIST_L2, 3) * 8, 255).astype(np.uint8)
    if outline is not None:
        zbuf[~on] = 0  # nothing is in front of that: it gives no colour
    # low band: blurred inside the item only, so the background does not glow into its rim
    lw, lh = max(2, w // 4), max(2, h // 4)
    inside = cv2.resize(on.astype(np.uint8), (lw, lh), interpolation=cv2.INTER_NEAREST).astype(np.float32)
    small = cv2.resize(img, (lw, lh), interpolation=cv2.INTER_AREA).astype(np.float32)
    sigma = 8 * max(w, h) / 2000 * lw / w
    weight = cv2.GaussianBlur(inside, (0, 0), sigma)[..., None]
    blurred = cv2.GaussianBlur(small * inside[..., None], (0, 0), sigma) / np.maximum(weight, 1e-6)
    low = np.where(weight > 0.02, blurred, small).round().clip(0, 255).astype(np.uint8)
    # local sharpness: how strong the finest detail around a spot is, on the item only. The photos of one spot show the same
    # pattern, so the stronger one is the better focused and less shaken
    half = cv2.cvtColor(cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    core = cv2.erode(cv2.resize(on.astype(np.uint8), (w // 2, h // 2), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)).astype(np.float32)
    box2 = (max(3, w // 80) | 1,) * 2
    detail = cv2.Laplacian(half, cv2.CV_32F)
    whole = float(detail[core > 0].std()) + 1 if core.sum() > 100 else 1.0  # a shaken photo, as a whole
    detail = cv2.boxFilter(np.abs(detail) * core, -1, box2)
    detail /= np.maximum(cv2.boxFilter(core, -1, box2), 1e-3)
    sharp = cv2.resize(detail, (lw, lh), interpolation=cv2.INTER_AREA).clip(0, 255).round().astype(np.uint8)
    ph = _Photo(img.ctypes.data, low.ctypes.data, zbuf.ctypes.data, edge.ctypes.data, sharp.ctypes.data, w, h, lw, lh, zw, zh)
    ph.P[:] = (k @ np.column_stack([r, t])).ravel().tolist()
    ph.C[:] = (-r.T @ t).tolist()
    ph.focal, ph.ls, ph.zs, ph.voxel, ph.margin, ph.whole = float(k[0, 0]), lw / w, zs, voxel, margin, whole
    ph.keep = img, low, zbuf, edge, sharp  # the pointers above stay valid as long as ph
    return ph


def colour_points(tri, bary, corners, verts, normals, faces, cams, get_image, voxel, progress=None, pct=(0, 100), outlines=None):
    """Colour points, each given as corner weights (bary: 2nd and 3rd, in 1/65535) on triangle tri of `corners`, from the photos
    that see them (core/paint.cpp): weighted by how many photo pixels a point gets, less near outlines, the photo's edge and
    where the photo (or that part of it) is blurred; low frequencies averaged, fine detail from the best one or two. A point never takes colour from a photo
    in which it faces away, another part of the model (verts, faces) hides it or it lies beside the item (outlines: its own per photo or None). Returns (colours 0-255, seen)."""
    from concurrent.futures import ThreadPoolExecutor

    lib, n = native.lib(), len(tri)
    faces = np.ascontiguousarray(faces, np.int32)
    code, low, high = np.zeros((n, 5), np.uint16), np.zeros((n, 5, 3), np.uint8), np.zeros((n, 3, 3), np.int8)
    colours, seen = np.zeros((n, 3), np.uint8), np.zeros(n, bool)
    cuts = list(range(0, n, 100_000)) + [n]
    ranges = list(zip(cuts[:-1], cuts[1:]))
    fixed = [native.ptr(a) for a in (tri, bary, corners, verts, normals, code, low, high)]
    outlines = outlines if sum(m is not None for m in outlines or []) >= MIN_AGREE else None  # then only the photos that have one paint
    reg = [i for i, c in enumerate(cams) if c is not None and (outlines is None or outlines[i] is not None)]
    with ThreadPoolExecutor(max(1, cv2.getNumThreads())) as ex:
        for k_i, i in enumerate(reg):
            with power.Chunk(progress):
                img, kf = get_image(i)
                if img is None:
                    continue
                ph = _view(np.ascontiguousarray(img), *cams[i], kf, verts, faces, voxel, outlines and outlines[i])
                list(ex.map(lambda r: lib.paint_photo(ctypes.byref(ph), *r, *fixed), ranges))  # list: raises a thread's error here
                ph = img = None  # freed before the next photo is read
            if progress:
                progress.update(pct[0] + (pct[1] - pct[0]) * (k_i + 1) / len(reg))
        list(ex.map(lambda r: lib.blend(*r, *[native.ptr(a) for a in (code, low, high, colours)], native.ptr(seen.view(np.uint8))), ranges))
    return colours, seen


def _unwrap(verts, faces, part: int = 4000):
    """UV-unwrap (xatlas) in compact pieces of at most `part` triangles, packed on one texture: its time grows far faster than
    the number of triangles (80k at once: 21 s, in pieces: 1.5 s), and smaller pieces are stretched less."""
    import xatlas

    centre = verts[faces].mean(1)
    todo, atlas, used = [np.arange(len(faces))], xatlas.Atlas(), []
    while todo:
        ids = todo.pop()
        if len(ids) > part:  # halve it across its longest side
            ids = ids[np.argsort(centre[ids, np.ptp(centre[ids], 0).argmax()], kind="stable")]
            todo += [ids[len(ids) // 2:], ids[:len(ids) // 2]]
            continue
        u, local = np.unique(faces[ids], return_inverse=True)
        atlas.add_mesh(verts[u], local.reshape(-1, 3).astype(np.uint32))
        used.append(u)
    atlas.generate()
    vmap, ind, uvs, n = [], [], [], 0
    for k, u in enumerate(used):
        m, i, uv = atlas[k]
        vmap.append(u[m])
        ind.append(i + n)
        uvs.append(uv)
        n += len(m)
    return np.concatenate(vmap), np.concatenate(ind).astype(np.int64), np.concatenate(uvs).astype(np.float32)


def bake_texture(m, cams, get_image, voxel, size: int, progress=None, outlines=None):
    """UV-unwrap, then paint each vertex and each texel from the photos (one pass, so each photo is opened once). What no
    photo sees takes a mix of the colours around it. Returns (vertex colours, UV vertices, UV faces, UVs, texture)."""
    verts, normals = np.asarray(m.vertices, np.float32), np.asarray(m.vertex_normals, np.float32)
    nv = len(verts)
    a, b = m.edges_unique.T
    near = coo_matrix((np.ones(2 * len(a), np.float32), (np.r_[a, b], np.r_[b, a])), (nv, nv)).tocsr()
    for _ in range(5):  # small bumps must not switch the colour from photo to photo
        normals = normals + near @ normals
        normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
    vmap, ind, uvs = _unwrap(verts, np.asarray(m.faces))
    uv_px = np.stack([uvs[:, 0] * size, (1 - uvs[:, 1]) * size], 1)  # OpenGL UV (v up) -> image rows
    tri, bary = _rasterise(uv_px, ind, size)
    filled = tri >= 0
    n = int(filled.sum())
    # one list of points: every vertex (as a triangle that is only that vertex), then every texel
    corners = np.concatenate([np.repeat(np.arange(nv, dtype=np.int32)[:, None], 3, 1), vmap[ind].astype(np.int32)])
    ids = np.concatenate([np.arange(nv, dtype=np.int32), tri[filled] + nv])
    weights = np.zeros((nv + n, 2), np.uint16)
    weights[nv:] = bary[filled]
    del tri, bary
    col, seen = colour_points(ids, weights, corners, verts, np.ascontiguousarray(normals, np.float32), m.faces, cams, get_image, voxel, progress, (5, 90), outlines)
    if not np.any(seen[:nv]):
        raise UserError("No photo could colour the model; the cameras may not see the item.")
    if not np.all(seen):  # bottom and hidden crevices
        known, colour = seen[:nv], col[:nv].astype(np.float32)
        _, j = cKDTree(verts[known]).query(verts[~known], workers=max(1, cv2.getNumThreads()))
        start, links = colour[known][j], near[~known]
        # a smooth passage between the colours around it: with just the nearest one, hidden sides were a patchwork with hard edges
        pull = 1e-4  # to the nearest colour, for a piece that no photo sees at all
        flow = diags(np.asarray(links.sum(1)).ravel() + pull) - links[:, ~known]
        for c in range(3):
            colour[~known, c] = cg(flow, links[:, known] @ colour[known, c] + pull * start[:, c], start[:, c], maxiter=300)[0]
        col[:nv] = colour.round().clip(0, 255)
        miss = ~seen
        b1, b2 = (weights[miss, k, None].astype(np.float32) / 65535 for k in (0, 1))
        a, b, c = (col[corners[ids[miss], k]].astype(np.float32) for k in (0, 1, 2))
        col[miss] = (a + b1 * (b - a) + b2 * (c - a)).round()
    tex = np.zeros((size, size, 3), np.uint8)
    tex[filled] = col[nv:]
    # the rest of the picture takes the nearest painted colour: viewers shrink the texture for a distant model, and black
    # between the pieces then showed as dark specks along their edges
    _, near = cv2.distanceTransformWithLabels((~filled).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    colour = np.zeros((near.max() + 1, 3), np.uint8)
    colour[near[filled]] = tex[filled]
    tex = colour[near]
    if progress:
        progress.update(100)
    return col[:nv], verts[vmap], ind, uvs, tex


def _rasterise(uv_px: np.ndarray, faces: np.ndarray, size: int):
    """Which triangle each texel's centre is on (-1: none) and its weights of the 2nd and 3rd corner, in 1/65535."""
    tri, bary = np.full((size, size), -1, np.int32), np.zeros((size, size, 2), np.uint16)
    uv_px, faces = np.ascontiguousarray(uv_px, np.float32), np.ascontiguousarray(faces, np.int32)
    native.lib().uv_raster(native.ptr(uv_px), native.ptr(faces), len(faces), size, native.ptr(tri), native.ptr(bary))
    return tri, bary


# ---------------------------------------------------------------- report helpers


SIDES = ["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"]

HALF = 180  # degrees without photos, from which the model is a guess on more than one side
LOW, FLAT = 35, 0.2  # a photo looking down by less sees the foot of a bowl; an item flatter than this share of its width has no outside to miss


def coverage_warning(cams, lo, hi) -> tuple[int, str | None]:
    """Largest angle around the item with no photos (0° = front, counter-clockwise seen from above), and what to tell about the photos that are
    missing: from one side, or from low down. lo, hi: corners of the standing model."""
    away = np.array([-c[0].T @ c[1] for c in cams if c is not None]).reshape(-1, 3) - (lo + hi) / 2
    if len(away) < 4:
        return 0, None
    az = np.degrees(np.arctan2(away[:, 0], -away[:, 1])) % 360
    low = np.degrees(np.arcsin(away[:, 2] / np.linalg.norm(away, axis=1))) < LOW
    hist = np.zeros(36, bool)
    hist[(az // 10).astype(int) % 36] = True
    best, start, run = 0, 0, 0
    for k in range(72):  # twice round to catch gaps that wrap past 0°
        if not hist[k % 36]:
            run += 1
            if run > best:
                best, start = run, k - run + 1
        else:
            run = 0
    say = []
    if best >= 4:
        a0, a1 = (start * 10) % 360, ((start + best) * 10) % 360
        side = SIDES[int(((a0 + best * 5) % 360 + 22.5) // 45) % 8]
        say.append(f"No photos of the {side} side (heading {a0}–{a1}°): the model is only a guess there. Add photos of that side." if best * 10 >= HALF else
                   f"Few photos of the {side} side (heading {a0}–{a1}°). Rescan that side for a sharper result.")
    if len(set(az[low] // 45)) < 4 and hi[2] - lo[2] > FLAT * max(hi[:2] - lo[:2]):
        say.append("Hardly any photos from low down: the lower part of the outside is only estimated. Add a round with the camera low, nearly level with the item.")
    return best * 10, " ".join(say) or None

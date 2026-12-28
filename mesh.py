"""Dense shape + colour: pick the item's region, cut it out in every photo (GrabCut), carve a voxel grid from the
outlines (visual hull), sharpen it with small depth maps searched inside that hull (fused as a signed distance),
mesh it with a flat bottom, then colour it: vertex colours + a photo texture.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, grey_opening
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree

import gpu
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
        occ, origin, v = carve(masks, cams, ks, *wide, 96)
        if occ.any():
            idx = np.argwhere(occ)
            lo, hi = np.maximum(origin + (idx.min(0) - 2) * v, wide[0]), np.minimum(origin + (idx.max(0) + 3) * v, wide[1])
    return masks, lo, hi


MIN_AGREE = 8  # photos: with fewer, one bad outline is too large a share of the vote
MARGIN = 0.06  # of the item's size in the photo: how far outside the rough shape the item may still reach
MIN_FIT = 0.6


def rough_outlines(masks, cams, ks, lo, hi, sizes: dict | None = None, tol_share: float = 0.2) -> dict | None:
    """{photo: outline of the coarse shape that most outlines agree on}, None when they agree on nothing.
    sizes: {photo: (width, height)} to draw it in, instead of the photos that have an outline."""
    from scipy.ndimage import binary_erosion

    occ, origin, v = carve(masks, cams, ks, lo, hi, 96, tol_share=tol_share)
    if occ.sum() < 50:
        return None
    return _drawn(origin + (np.argwhere(occ & ~binary_erosion(occ)) + 0.5) * v, v, cams, ks, sizes or {i: m.shape[::-1] for i, m in enumerate(masks) if m is not None})


def tolerance(masks, cams, ks, lo, hi, least: float) -> float:
    """The share of outlines a point may lie outside of (see carve()) that suits this scan: with it, the shape matches them best.
    Strict keeps the gap under a handle open; where outlines or cameras are less sure, it would cut parts off."""
    some = [i for i, m in enumerate(masks) if m is not None]
    sizes = {i: masks[i].shape[::-1] for i in some[:: max(1, len(some) // 12)]}
    score = {}
    for tol in (least, 0.1, 0.15, 0.2):
        drawn = rough_outlines(masks, cams, ks, lo, hi, sizes, tol) if tol >= least else None
        if drawn:
            both = [((masks[i] > 0) & (m > 0)).sum() / max(((masks[i] > 0) | (m > 0)).sum(), 1) for i, m in drawn.items()]
            score.setdefault(tol, float(np.median(both)))
    log.info("outline match by tolerance: %s", {t: round(s, 3) for t, s in score.items()})
    return max((t for t, k in score.items() if k > max(score.values()) - 0.005), default=least)  # as good as equal: the one that cuts less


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
    is a homography and a single warpPerspective reads the outline for the whole layer (~40x faster than per voxel)."""
    views = [i for i, m in enumerate(masks) if m is not None]
    if len(views) < 5:
        raise UserError("Too few photos could be used for the shape (need at least 5).")
    size = hi - lo
    v = max(float(size.max()) / n_long, min_voxel)
    dims = np.maximum(1, np.ceil(size / v).astype(int))
    tol = max(1, round(tol_share * len(views)))
    occ = np.zeros(dims, bool)
    rows, cols = np.arange(dims[0])[:, None], np.arange(dims[1])
    for z0 in range(dims[2]):
        with power.Chunk(progress):
            votes = np.zeros(dims[:2], np.uint8)
            for i in views:
                r, t = cams[i]
                corner = r @ np.array([lo[0] + 0.5 * v, lo[1] + 0.5 * v, lo[2] + (z0 + 0.5) * v]) + t
                to_cam = np.column_stack([v * r[:, 1], v * r[:, 0], corner])  # layer pixel (col j, row i, 1) -> camera xyz
                seen = cv2.warpPerspective(masks[i], ks[i] @ to_cam, (int(dims[1]), int(dims[0])),
                                           flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=255)  # off the photo: no vote
                out = seen == 0
                zc = to_cam[2]
                if zc[2] + min(0, zc[0] * (dims[1] - 1)) + min(0, zc[1] * (dims[0] - 1)) <= 0:  # layer partly behind this camera
                    out &= zc[1] * rows + zc[0] * cols + zc[2] > 0
                votes += out
            occ[:, :, z0] = votes <= tol
        if progress:
            progress.update(100 * (z0 + 1) / dims[2])
    return occ, lo.copy(), v


def free_space(occ, origin, v, points, obs_pt, obs_img, cams, min_hits: int = 3, coarse: int = 4):
    """Open what outlines can't: a bowl's inside, a cup's hollow. Every matched point was seen from its cameras, so the
    line from each camera to the point is air. Lines are counted on a grid of coarse x coarse x coarse voxel cells
    (each point is seen by only a few photos: one-voxel lines would just pepper the hollow) and a cell is cleared when
    at least min_hits lines cross it, so one wrong point can't tunnel through a wall. Each line stops two cells short
    of its point: the surface layer stays, and refine() peels what is left of the air there."""
    cv = coarse * v
    shape = -(-np.array(occ.shape) // coarse)
    hits = np.zeros(shape, np.uint16)
    centres = {i: -c[0].T @ c[1] for i, c in enumerate(cams) if c is not None}
    keep = np.array([i in centres for i in obs_img], bool)
    obs_pt, obs_img = obs_pt[keep], obs_img[keep]
    lo, hi = origin, origin + shape * cv
    for s in range(0, len(obs_pt), 4000):
        p = points[obs_pt[s:s + 4000]]
        c = np.array([centres[i] for i in obs_img[s:s + 4000]])
        d = p - c
        length = np.linalg.norm(d, axis=1)
        d /= length[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):  # only the part of each line inside the grid
            t0, t1 = (lo - c) / d, (hi - c) / d
        t_in = np.nanmax(np.minimum(t0, t1), 1).clip(0)
        t_out = np.minimum(np.nanmin(np.maximum(t0, t1), 1), length - 2 * cv)  # a cell's diagonal is 1.7 cells
        n = np.ceil(np.maximum(t_out - t_in, 0) / (0.5 * cv)).astype(int)
        if n.sum() == 0:
            continue
        line = np.repeat(np.arange(len(p)), n)
        step = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
        q = c[line] + d[line] * (t_in[line] + (step + 0.5) * 0.5 * cv)[:, None]
        idx = np.floor((q - origin) / cv).astype(int)
        ok = np.all((idx >= 0) & (idx < shape), 1)
        key = np.unique(np.ravel_multi_index(idx[ok].T, shape) * 4000 + line[ok])  # each line once per cell
        np.add.at(hits.reshape(-1), key // 4000, 1)
    from scipy.ndimage import binary_erosion

    # a line grazing an edge clears the whole cell holding the corner; keep only cells with free cells all round
    free = binary_erosion(hits >= min_hits, np.ones((3, 3, 3), bool), border_value=1)
    for ax in range(3):
        free = np.repeat(free, coarse, axis=ax)
    free = free[: occ.shape[0], : occ.shape[1], : occ.shape[2]]
    log.debug("free space: cleared %d of %d voxels", int((occ & free).sum()), int(occ.sum()))
    return occ & ~free


def depth_maps(images, cams, ks, masks, occ, origin, v, long_side: int, n_planes: int, max_views: int, progress=None,
               win: int = 7, min_cover: float = 0.15) -> dict:
    """Small per-photo depth maps (plane sweep, ZNCC), searched only over the outline hull's own depth range: that is
    what makes them cheap (tens of planes instead of hundreds, at ~480 px) while still giving every pixel a depth.
    A depth is kept when it matches 2 of 4 neighbouring photos well and 2 of the 4 nearest depth maps agree with it.
    Returns {photo: (depth at long_side px, K at that size, weight per pixel)}; {} when too little of the item could be matched
    (plain, shiny or dark items), and the caller falls back to refine()."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from scipy.ndimage import binary_erosion

    views = [i for i, c in enumerate(cams) if c is not None and masks[i] is not None and masks[i].any()]
    if len(views) < 5:
        return {}
    refs = views[:: max(1, round(len(views) / max_views))]
    lo, hi = origin, origin + np.array(occ.shape) * v
    centre = (lo + hi) / 2
    dirs = {i: (-cams[i][0].T @ cams[i][1]) - centre for i in views}
    dirs = {i: d / np.linalg.norm(d) for i, d in dirs.items()}

    def nearest(i, pool, n):  # by angle around the item, at least 4 degrees apart (some baseline)
        ang = {j: float(np.degrees(np.arccos(np.clip(dirs[i] @ dirs[j], -1, 1)))) for j in pool if j != i}
        return [j for j in sorted(ang, key=ang.get) if ang[j] > 4][:n]

    s = {i: long_side / max(images[i].shape[:2]) for i in views}
    gray = {i: cv2.resize(cv2.cvtColor(images[i], cv2.COLOR_BGR2GRAY), None, fx=s[i], fy=s[i], interpolation=cv2.INTER_AREA).astype(np.float32) for i in views}
    kd = {i: scaled_k(ks[i], s[i]) for i in views}
    surf = origin + (np.argwhere(occ & ~binary_erosion(occ)) + 0.5) * v
    ones = {g.shape: np.ones(g.shape, np.float32) for g in gray.values()}
    box = lambda a: cv2.boxFilter(a, -1, (win, win))

    jobs = []  # matrix work here in this thread: numpy's maths library (OpenBLAS) crashes when threads call it at once
    for i in refs:
        r, t = cams[i]
        h, w = gray[i].shape
        m = cv2.resize(masks[i], (w, h), interpolation=cv2.INTER_NEAREST) > 0
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            continue
        x0, y0 = max(xs.min() - win, 0), max(ys.min() - win, 0)
        x1, y1 = min(xs.max() + win + 1, w), min(ys.max() + win + 1, h)
        _, zs = project(surf, r, t, kd[i])
        if not np.any(zs > 0):
            continue
        planes = 1 / np.linspace(1 / max(zs[zs > 0].min() - 2 * v, 1e-6), 1 / (zs.max() + 2 * v), n_planes)  # even in 1/depth
        kinv = np.linalg.inv(kd[i]) @ np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1.0]])  # crop pixel -> ray
        hs = []
        for j in nearest(i, views, 4):
            rel = cams[j][0] @ r.T
            hs.append((j, [kd[j] @ (rel + np.outer(cams[j][1] - rel @ t, [0, 0, 1]) / d) @ kinv for d in planes]))
        zf = _zbuffer(surf, r, t, kd[i], w, h, v)[y0:y1, x0:x1]  # the hull's front: no surface can be nearer
        jobs.append((i, (x0, y0, x1, y1), m[y0:y1, x0:x1], planes, hs, zf))

    def one(job):  # OpenCV and element-wise numpy only (both release the GIL)
        i, (x0, y0, x1, y1), m, planes, hs, zf = job
        with power.Chunk(progress):
            size = (x1 - x0, y1 - y0)
            ref = gray[i][y0:y1, x0:x1]
            mr = box(ref)
            vr = box(ref * ref) - mr * mr
            cost = np.empty((len(planes), size[1], size[0]), np.float32)
            for p_i, dep in enumerate(planes):
                sc = []
                for j, hm in hs:
                    flags = cv2.WARP_INVERSE_MAP
                    wj = cv2.warpPerspective(gray[j], hm[p_i], size, flags=cv2.INTER_LINEAR | flags)
                    inside = cv2.warpPerspective(ones[gray[j].shape], hm[p_i], size, flags=cv2.INTER_NEAREST | flags)
                    mw = box(wj)
                    ncc = (box(ref * wj) - mr * mw) / np.sqrt(np.maximum(vr * (box(wj * wj) - mw * mw), 1e-6))
                    sc.append(np.where(box(inside) > 0.999, ncc, -1))  # (a NaN border would spread through boxFilter's running sums)
                sc = np.sort(np.stack(sc), 0)[-2:].mean(0) if len(sc) > 1 else sc[0]  # best 2: a neighbour may be blocked
                sc[dep < zf - 3 * v] = -1
                cost[p_i] = sc
            best = cost.argmax(0)
            b = np.clip(best, 1, len(planes) - 2)
            c0, c1, c2 = (np.take_along_axis(cost, (b + o)[None], 0)[0] for o in (-1, 0, 1))
            off = np.clip(0.5 * (c0 - c2) / np.minimum(c0 - 2 * c1 + c2, -1e-6), -0.5, 0.5)  # parabola through the peak
            depth = 1 / np.interp(b + off, np.arange(len(planes)), 1 / planes)
            ok = m & (np.take_along_axis(cost, best[None], 0)[0] > 0.5) & np.isfinite(zf) & (vr > 4)  # textured, matched
            full = np.full(gray[i].shape, np.nan, np.float32)
            full[y0:y1, x0:x1] = np.where(ok, depth, np.nan)
            return full

    dep: dict = {}
    biggest = max((len(j[3]) * j[2].size * 4 for j in jobs), default=0)  # bytes: one score per depth plane and pixel
    with ThreadPoolExecutor(workers(1.2 * biggest / 1024**3 + 0.02)) as ex:
        running = {ex.submit(one, job): job[0] for job in jobs}
        for n_done, fut in enumerate(as_completed(running), 1):
            dep[running[fut]] = fut.result()
            if progress:
                progress.update(90 * n_done / max(1, len(jobs)))
    out, kept, total = {}, 0, 0
    for i in dep:  # keep depths that 2 of the 4 nearest other depth maps agree with (within 1 %)
        d = dep[i]
        ys, xs = np.nonzero(np.isfinite(d))
        x = np.stack([xs, ys, np.ones_like(xs)], 1) @ np.linalg.inv(kd[i]).T * d[ys, xs, None]
        xw = (x - cams[i][1]) @ cams[i][0]
        agree = np.zeros(len(xs), int)
        for j in nearest(i, list(dep), 4):
            uv, z = project(xw, *cams[j], kd[j])
            u, w_ = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            inb = (z > 0) & (u >= 0) & (w_ >= 0) & (u < dep[j].shape[1]) & (w_ < dep[j].shape[0])
            dj = np.full(len(xs), np.nan)
            dj[inb] = dep[j][w_[inb], u[inb]]
            agree += np.abs(dj - z) < 0.01 * z
        f = np.full_like(d, np.nan)
        f[ys[agree >= 2], xs[agree >= 2]] = d[ys[agree >= 2], xs[agree >= 2]]
        out[i] = (f, kd[i], np.ones_like(f))
        kept += int((agree >= 2).sum())
        total += int((cv2.resize(masks[i], d.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0).sum())
    if progress:
        progress.update(100)
    log.debug("depth maps: %d photos, %.0f %% of the item's pixels kept", len(out), 100 * kept / max(total, 1))
    return out if kept >= min_cover * total else {}


def fuse(occ, origin, v, depths: dict, cams, empty_weight: float = 0.3, progress=None) -> np.ndarray:
    """Average the depth maps into a truncated signed distance on the hull's grid (+ = air, - = inside, ±1 = 4 voxels),
    one Z layer at a time like carve(): a layer is a plane, so a single warpPerspective reads its depths in a photo.
    A voxel seen through (well in front of a depth) is air, but counts empty_weight only, so a few depths that are
    too deep can't punch holes in a thin wall. Then smoothed together with its weights, so noise, printed
    text and steps between areas seen by different photos don't show as bumps. The hull always counts as one photo: it
    fills what no photo measured and keeps thin walls closed (a bowl: about 17 holes before, 1 after). At most 4 photos
    count per voxel, or a well-covered area would bulge into its neighbours. Never outside the hull.
    shortcut: where the hull is loose it pulls the surface out by ~1 voxel (the bowl's wall: ~1 mm thicker); a lower hull
    weight brings the holes back, so better depths are needed first."""
    from concurrent.futures import ThreadPoolExecutor

    trunc = 4 * v
    dims = occ.shape
    rows, cols = np.arange(dims[0], dtype=np.float32)[:, None], np.arange(dims[1], dtype=np.float32)
    per_view = []  # a layer's homography and depths are linear in its Z index: worked out once, here (BLAS thread rule)
    for i, (d, k, w) in depths.items():
        r, t = cams[i]
        corner = r @ (origin + 0.5 * v) + t
        to_cam = np.column_stack([v * r[:, 1], v * r[:, 0], corner])  # layer pixel (col, row, 1) -> camera xyz, layer 0
        plane = (to_cam[2, 0] * cols + to_cam[2, 1] * rows + to_cam[2, 2]).astype(np.float32)  # camera depth of layer 0
        per_view.append((d, w, k @ to_cam, k @ (v * r[:, 2]), plane, float(v * r[2, 2])))
    field, weight = np.empty(dims, np.float32), np.empty(dims, np.float32)

    def layer(z0):
        with power.Chunk(progress):
            tsdf = np.zeros(dims[:2], np.float32)
            wt = np.zeros(dims[:2], np.float32)
            sdf, sure = np.empty((2, *dims[:2]), np.float32)  # worked on in place: new arrays per photo made this 7x slower
            for d, w, h0, dh, plane, dz in per_view:
                hm = h0.copy()
                hm[:, 2] += z0 * dh
                cv2.warpPerspective(d, hm, (dims[1], dims[0]), sdf, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderValue=np.nan)
                cv2.warpPerspective(w, hm, (dims[1], dims[0]), sure, flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
                sdf -= plane
                sdf -= z0 * dz
                sdf /= trunc
                near = (sdf >= -1) & (sdf <= 1)  # NaN (no depth) compares False
                empty = sdf > 1
                sdf *= sure
                np.add(tsdf, sdf, out=tsdf, where=near)
                np.add(wt, sure, out=wt, where=near)
                sure *= empty_weight
                np.add(tsdf, sure, out=tsdf, where=empty)
                np.add(wt, sure, out=wt, where=empty)
            weight[:, :, z0] = np.minimum(wt, 4)
            field[:, :, z0] = tsdf * (weight[:, :, z0] / np.maximum(wt, 1e-6))

    with ThreadPoolExecutor(max(1, cv2.getNumThreads())) as ex:
        for n_done, _ in enumerate(ex.map(layer, range(dims[2])), 1):
            if progress and n_done % 8 == 0:
                progress.update(100 * n_done / dims[2])
    sigma = max(2.0, max(dims) / 128)  # voxels: about the same real distance on High's finer grid
    gaussian_filter(field, sigma, truncate=3, output=field)
    gaussian_filter(weight, sigma, truncate=3, output=weight)
    hull = occ.astype(np.float32)
    gaussian_filter(hull, 1.0, output=hull)
    hull *= -2
    hull += 1  # a cheap signed distance of the hull (+ outside)
    field += hull
    weight += 1
    field /= weight
    field = grey_opening(field, (2 * round(sigma) + 1,) * 3)  # closes pinholes that narrow in thin walls, leaves the rest as it is
    return np.maximum(field, hull, out=field)


def add_strands(solid: np.ndarray, hull: np.ndarray) -> None:
    """Put back, in place, what is long and thin in the shape of the outlines (a cable, a stem, a leaf) and missing from the
    measured one (solid, 0..1 from fuse(), whose smoothing wipes out anything a few voxels thick). Outlines from many sides
    show just such parts exactly, while a hollow they can't see into is thick and stays out."""
    from scipy.ndimage import find_objects, label, maximum_filter, minimum_filter

    r = max(3, round(0.015 * max(hull.shape)))  # voxels: thinner than twice this is thin
    thin = hull.astype(np.uint8)
    thin &= maximum_filter(minimum_filter(thin, 2 * r + 1), 2 * r + 1) ^ 1
    solid_now = (solid > 0.5).astype(np.uint8)
    near = maximum_filter(solid_now, 2 * r + 1)  # there the outlines only stick out past an edge that was rounded off
    piece, _ = label(thin & (near ^ 1), np.ones((3, 3, 3)))
    off = np.bincount(piece[maximum_filter(solid_now, 6 * r + 1) == 0], minlength=1)  # a sliver in a jar's neck never gets this far away
    long = [k for k, box in enumerate(find_objects(piece), 1) if max(s.stop - s.start for s in box) >= 6 * r and k < len(off) and off[k]]
    solid[(maximum_filter(np.isin(piece, long).astype(np.uint8), 2 * r + 3) & thin) > 0] = 1  # reaches back to what it hangs on


def refine(occ, origin, v, cams, ks, images, max_depth_mm: float, thresh: float = 12.0, passes: int = 25, progress=None):
    """Photo-consistency carving on the hull's surface (space carving). Outlines alone can't remove the air above a
    flat top (every camera looks down onto it) or the bulges in front of flat faces; air projects onto different spots
    of the item in each photo, so its colours disagree, while a real surface point looks the same from every side.
    Peels a surface voxel only if the colours agree clearly better somewhere deeper along its normal (air in front of a
    surface improves inwards; a real surface gets worse inside the object, so the peeling can't run away into it).
    Robust spread (median absolute deviation) so a highlight in a few photos doesn't count; never deeper than
    max_depth_mm below the outline hull; uniform-coloured areas stay as they are.
    """
    from scipy.ndimage import binary_dilation, binary_erosion, distance_transform_edt, generate_binary_structure

    depth_ok = distance_transform_edt(np.pad(occ, 1))[1:-1, 1:-1, 1:-1] * v <= max_depth_mm
    blur = [cv2.GaussianBlur(im, (0, 0), 1.0) if c is not None else None for im, c in zip(images, cams)]
    views = [i for i, c in enumerate(cams) if c is not None]
    centres = {i: -cams[i][0].T @ cams[i][1] for i in views}
    struct = generate_binary_structure(3, 1)

    def surface(box):  # occupied voxels with an empty 6-neighbour, inside box (worked out on a 1-voxel larger crop)
        big = tuple(slice(max(s.start - 1, 0), min(s.stop + 1, n)) for s, n in zip(box, occ.shape))
        sub = occ[big]
        return (sub & ~binary_erosion(sub, struct, border_value=0))[tuple(slice(s.start - b.start, s.stop - b.start) for s, b in zip(box, big))]

    card = None
    if gpu.on():
        try:
            card = gpu.Refiner(blur, cams, ks, views, DEPTHS)
        except Exception as e:
            gpu.fail(e)
    occ = occ.copy()
    surf = surface(tuple(slice(0, n) for n in occ.shape))
    active = np.ones_like(occ)  # after the first pass only voxels near a change are tested again
    for it in range(passes):
        with power.Chunk(progress):
            all_idx = np.argwhere(surf)
            idx = np.argwhere(surf & depth_ok & active)
            if len(idx) == 0:
                break
            gb = _box(idx, 5, occ.shape)  # the smoothing reaches 4 voxels, the gradient 1 more: same values as on the whole grid
            off = np.array([s.start for s in gb])
            g = gaussian_filter(occ[gb].astype(np.float32), 1.0)
            grad = np.stack([d[tuple((idx - off).T)] for d in np.gradient(g)], 1)
            nrm = -grad / (np.linalg.norm(grad, axis=1, keepdims=True) + 1e-9)  # occupancy grows inwards
            pts = origin + (idx + 0.5) * v
            occluders = origin + (all_idx + 0.5) * v
            res = card.spread(occluders, pts, nrm, v) if card and gpu.on() else None  # None: CPU (no card, or it failed)
            n_seen, mad = res if res is not None else _spread(occluders, pts, nrm, v, views, cams, ks, blur, centres)
            deeper = np.nanmin(np.where(np.isnan(mad[1:]), np.inf, mad[1:]), 0)
            bad = (n_seen >= 4) & (mad[0] > thresh) & (deeper < 0.8 * mad[0])
            gone = idx[bad]
            occ[tuple(gone.T)] = False
            active = np.zeros_like(occ)
            if len(gone):  # the surface changes 1 voxel around a removal, the next candidates are 2 around it
                box = _box(gone, 2, occ.shape)
                removed = np.zeros(occ[box].shape, bool)
                removed[tuple((gone - [s.start for s in box]).T)] = True
                active[box] = binary_dilation(removed, struct, iterations=2)
                surf[_box(gone, 1, occ.shape)] = surface(_box(gone, 1, occ.shape))
        if progress:
            progress.update(100 * (it + 1) / passes)
        log.debug("refine pass %d: removed %d of %d surface voxels", it, int(bad.sum()), len(idx))
        if bad.sum() < max(5, 0.0005 * len(idx)):
            break
    return occ


DEPTHS = (0, 1, 2, 4, 6)  # voxels inwards along the normal, for the "does it agree better deeper?" test


def _spread(occluders, pts, nrm, v, views, cams, ks, blur, centres):
    """Per surface voxel: how many photos see it (n_seen), and the colour spread (median absolute deviation, mean of
    B, G, R) at each depth along its normal (mad, depth x voxel). gpu.Refiner.spread does the same on the card."""
    zbs = {}
    for i in views:  # what each photo sees of the current shape (half resolution)
        kz = ks[i].copy()
        kz[:2] *= 0.5
        h, w = blur[i].shape[:2]
        zbs[i] = _zbuffer(occluders, *cams[i], kz, max(1, w // 2), max(1, h // 2), v)
    n_seen = np.zeros(len(pts), int)
    mad = np.zeros((len(DEPTHS), len(pts)), np.float32)
    for s in range(0, len(pts), 15000):  # chunks keep the sample array small (~45 MB)
        sl = slice(s, s + 15000)
        p, n_ = pts[sl], nrm[sl]
        samples = np.full((len(DEPTHS), len(p), len(views), 3), np.nan, np.float32)
        for k_i, i in enumerate(views):
            r, t = cams[i]
            h, w = blur[i].shape[:2]
            zb = zbs[i]
            uv, z = project(p, r, t, ks[i])
            view = centres[i] - p
            cos = np.sum(n_ * view, 1) / (np.linalg.norm(view, axis=1) + 1e-9)
            ok = (z > 0) & (cos > 0.15) & (uv[:, 0] >= 1) & (uv[:, 1] >= 1) & (uv[:, 0] < w - 2) & (uv[:, 1] < h - 2)
            zu = np.clip((uv[:, 0] * 0.5).astype(int), 0, zb.shape[1] - 1)
            zv = np.clip((uv[:, 1] * 0.5).astype(int), 0, zb.shape[0] - 1)
            rows = np.flatnonzero(ok & (z <= zb[zv, zu] + 1.5 * v))
            if len(rows) == 0:
                continue
            for d_i, d in enumerate(DEPTHS):  # the photos that see this voxel, looked at deeper along the normal
                uvq, _ = project(p[rows] - n_[rows] * (d * v), r, t, ks[i])
                inside = (uvq[:, 0] >= 1) & (uvq[:, 1] >= 1) & (uvq[:, 0] < w - 2) & (uvq[:, 1] < h - 2)
                if np.any(inside):
                    samples[d_i, rows[inside], k_i] = _sample(blur[i], uvq[inside])
        n_seen[sl] = np.sum(~np.isnan(samples[0, :, :, 0]), 1)
        med = _nanmedian(samples, 2)
        mad[:, sl] = _nanmedian(np.abs(samples - med), 2)[:, :, 0].mean(2)
    return n_seen, mad


def _box(idx: np.ndarray, pad: int, shape) -> tuple[slice, ...]:
    """Bounding box of voxel indices, grown by pad and clipped to the grid."""
    lo, hi = np.maximum(idx.min(0) - pad, 0), np.minimum(idx.max(0) + pad + 1, shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def _nanmedian(a: np.ndarray, axis: int) -> np.ndarray:
    """np.nanmedian(a, axis, keepdims=True) with one sort (NaNs sort last): several times faster on many short rows."""
    s = np.sort(a, axis=axis)
    n = np.sum(~np.isnan(a), axis=axis, keepdims=True)
    return (np.take_along_axis(s, np.maximum(n - 1, 0) // 2, axis) + np.take_along_axis(s, n // 2, axis)) / 2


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
    occ = occ.astype(np.float32)  # a copy: the caller's grid is left as it was
    if flat_bottom:  # cut the grid at the floor: squashing vertices onto it instead folded the bottom (holes after decimating)
        x, y, z = (turn[2, i] * (origin[i] + (np.arange(n) + 0.5) * v) for i, n in enumerate(occ.shape))
        for k in range(occ.shape[2]):  # 0..1 across the voxels the floor passes through: a smooth cut, also when it is tilted
            np.minimum(occ[:, :, k], np.clip((x[:, None] + y + z[k] - floor_z) / v + 0.5, 0, 1), out=occ[:, :, k])
    vol = gaussian_filter(np.pad(occ, 1), 0.7)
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


def snap(m, depths: dict, cams, v: float, turn: np.ndarray, floor_z: float | None = None, outlines=()) -> None:
    """Move the finished surface onto the measured depths, and its edges onto the outlines in the photos (outlines: (mask, camera, K)).
    fuse() lets the outlines pull it outwards to keep thin walls closed (about 1 voxel, on every side of every item); here only the
    points move, so no hole can open. Each point goes by the median over the photos that see it, evened out with its neighbours, which
    also carry it over spots without a depth."""
    import trimesh
    from scipy import sparse

    verts, n = np.array(m.vertices), len(m.vertices)
    normals = trimesh.Trimesh(verts, m.faces, process=False).vertex_normals  # m may still hold those from before to_mesh turned its faces
    gaps, sure = np.full((len(depths) + len(outlines), n), np.nan, np.float32), np.zeros((len(depths) + len(outlines), n), np.float32)

    def seen(cam, k, shape):
        """Pixels and distances of the points, the ones in the photo, and how each faces it (< 0: towards the camera)."""
        r, t = cam[0] @ turn.T, cam[1]
        uv, z = project(verts, r, t, k)
        with np.errstate(divide="ignore", invalid="ignore"):
            facing = (normals * (verts + r.T @ t)).sum(1) / z
        u, w = np.nan_to_num(np.floor(uv + 0.5), nan=-1, posinf=-1, neginf=-1).astype(int).T
        return r, z, facing, u, w, (z > 0) & (u >= 0) & (w >= 0) & (u < shape[1]) & (w < shape[0])

    for row, weigh, (i, (d, k, w8)) in zip(gaps, sure, depths.items()):
        _, z, facing, u, w, ok = seen(cams[i], k, d.shape)
        ok = np.flatnonzero(ok & (facing < -0.35))
        gap = (d[w[ok], u[ok]] - z[ok]) * facing[ok]
        near = np.abs(gap) < 4 * v  # farther: something in front of it was measured (NaN, no depth, compares False)
        row[ok[near]] = gap[near]
        weigh[ok[near]] = w8[w[ok[near]], u[ok[near]]]
    skin = trimesh.sample.sample_surface(m, int(m.area / v**2) + 1, seed=0)[0] if len(outlines) else verts  # corners lie far apart on flat parts
    for row, weigh, (m8, cam, k) in zip(gaps[len(depths):], sure[len(depths):], outlines):
        inside = cv2.distanceTransform((m8 > 0).astype(np.uint8), cv2.DIST_L2, 5) - cv2.distanceTransform((m8 == 0).astype(np.uint8), cv2.DIST_L2, 5)
        r, z, facing, u, w, ok = seen(cam, k, m8.shape)
        edge = 2 + 0.02 * max(m8.shape)  # no outline ends where the photo does
        own = _drawn(skin, 2 * v, [(cam[0] @ turn.T, cam[1])], [k], {0: m8.shape[::-1]})[0]  # seen flat from the side, all of a lid
        rim = cv2.distanceTransform(np.pad(own, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]  # faces like an edge, but only its far rim is one
        ok[ok] = rim[w[ok], u[ok]] * z[ok] < 2 * v * k[0, 0]
        ok = np.flatnonzero(ok & (np.abs(facing) < 0.2) & (np.minimum(u, w) > edge) & (u < m8.shape[1] - edge) & (w < m8.shape[0] - edge))
        gy, gx = cv2.Sobel(inside, -1, 0, 1, scale=1 / 8), cv2.Sobel(inside, -1, 1, 0, scale=1 / 8)
        out = -(np.stack([gx, gy], -1)[w[ok], u[ok]] * (normals[ok] @ r.T)[:, :2]).sum(1)  # 1: this point's normal leads straight out of the outline
        gap = (inside[w[ok], u[ok]] - 1.5) * z[ok] / k[0, 0]  # 1.5: the outlines are drawn a little generous
        near = (out > 0.8) & (np.abs(gap) < 8 * v)  # farther: an edge inside of the item's picture
        row[ok[near]] = gap[near]
        weigh[ok[near]] = 1
    measured = (sure > 0.5).sum(0) >= 3  # then what is only the depth model's word has no say
    gaps[(sure <= 0.5) & measured] = np.nan
    known = np.isfinite(gaps).sum(0) >= 3
    if not known.any():
        return
    weight, move = known + 1e-3, np.zeros((n, 3))
    move[known] = np.nanmedian(gaps[:, known], axis=0)[:, None] * normals[known]
    move *= weight[:, None]
    a, b = np.vstack([m.edges_unique, m.edges_unique[:, ::-1], np.repeat(np.arange(n)[:, None], 2, 1)]).T
    around = sparse.csr_matrix((np.ones(len(a)), (a, b)), (n, n))
    for _ in range(20):
        move, weight = around @ move, around @ weight
        top = weight.max()
        move, weight = move / top, weight / top
    move /= np.maximum(weight, 1e-300)[:, None]
    # the two sides of a thin wall may come closer, down to 1 voxel, but never cross
    dist, other = cKDTree(verts).query(verts, k=32, distance_upper_bound=5 * v)
    found = np.isfinite(dist)
    other[~found] = 0
    behind = np.einsum("nkd,nd->nk", verts[other] - verts[:, None], -normals)
    behind[~found | (np.einsum("nkd,nd->nk", normals[other], normals) > -0.5) | (behind < 0.7 * dist)] = np.inf
    room = np.clip((behind.min(1) - v) / 2, 0, 2 * v)
    out_by = (move * normals).sum(1)
    move += normals * (np.clip(out_by, -room, (4 if outlines else 2) * v) - out_by)[:, None]
    if floor_z is not None:  # the flat bottom follows the sides but stays at its height
        above = verts[:, 2] - (floor_z + 0.5 * v)
        move[:, 2] = np.where(above < 0, 0, np.maximum(move[:, 2], -above))
    out = verts + move
    m.vertices = out


# ---------------------------------------------------------------- colour


def _zbuffer(verts, r, t, k, w, h, tol_scale):
    """Depth of the nearest surface per pixel at reduced size, from splatted vertices (for visibility tests)."""
    uv, z = project(verts, r, t, k)
    ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < w) & (uv[:, 1] < h)
    buf = np.full((h, w), np.inf, np.float32)
    np.minimum.at(buf, (uv[ok, 1].astype(int), uv[ok, 0].astype(int)), z[ok].astype(np.float32))
    return cv2.erode(buf, np.ones((3, 3), np.uint8))  # fill pinholes between splats


def _sample(img, uv):
    n = len(uv)
    if n == 0:
        return np.zeros((0, 3), img.dtype)
    cols = 1024
    rows = -(-n // cols)
    pad = np.zeros((rows * cols, 2), np.float32)
    pad[:n] = uv
    mx, my = pad[:, 0].reshape(rows, cols), pad[:, 1].reshape(rows, cols)
    out = cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return out.reshape(-1, 3)[:n]


def colour_points(pts, nrm, cams, get_image, verts, voxel, progress=None, pct=(0, 100)):
    """Colour each point from the 3 cameras that see it most head-on (weighted by angle; hides seams).
    Hidden or back-facing points never take colour from a photo. Returns (colours 0-255, seen).
    With the GPU on, the per-photo update runs on the card; if the card fails, this pass starts again on the CPU."""
    pts, nrm = np.asarray(pts, np.float32), np.asarray(nrm, np.float32)
    if gpu.on():
        try:
            parts = [slice(s, s + 2_000_000) for s in range(0, len(pts), 2_000_000)]
            cards = [gpu.Painter(pts[sl], nrm[sl]) for sl in parts]

            _each_photo(cams, get_image, verts, voxel, progress, pct, lambda *photo: [c.add(*photo) for c in cards])
            return _blend(parts, lambda k: cards[k].result(), len(pts))
        except gpu.Failed:
            pass
        except Exception as e:  # the card could not take the points (e.g. out of memory)
            gpu.fail(e)
    from concurrent.futures import ThreadPoolExecutor

    parts = [slice(s, s + 200_000) for s in range(0, len(pts), 200_000)]  # small enough for the processor's own fast memory
    best = [(np.zeros((len(pts[sl]), 3), np.float32), np.zeros((len(pts[sl]), 3, 3), np.uint8)) for sl in parts]
    with ThreadPoolExecutor(max(1, cv2.getNumThreads())) as ex:

        def paint(*photo):
            for _ in ex.map(lambda k: _paint(pts[parts[k]], nrm[parts[k]], *best[k], *photo), range(len(parts))):
                pass  # reading the results raises a thread's error here

        _each_photo(cams, get_image, verts, voxel, progress, pct, paint)
    return _blend(parts, lambda k: best[k], len(pts))


def _each_photo(cams, get_image, verts, voxel, progress, pct, paint):
    reg = [i for i, c in enumerate(cams) if c is not None]
    for k_i, i in enumerate(reg):
        with power.Chunk(progress):
            img, kf = get_image(i)
            if img is None:
                continue
            r, t = cams[i]
            h, w = img.shape[:2]
            zs = 0.25 * min(1.0, 1280 / max(w, h))
            kz = kf.copy()
            kz[:2] *= zs
            zbuf = _zbuffer(verts, r, t, kz, max(1, int(w * zs)), max(1, int(h * zs)), voxel)
            seen = zbuf[np.isfinite(zbuf)]  # hidden: further behind the nearest surface than one of zbuf's coarse pixels can explain
            paint(img, r, t, kf, zbuf, zs, max(2.5 * voxel, 2 * float(np.median(seen)) / kz[0, 0]) if len(seen) else 2.5 * voxel)
        if progress:
            progress.update(pct[0] + (pct[1] - pct[0]) * (k_i + 1) / len(reg))


def _paint(pts, nrm, best_w, best_c, img, r, t, k, zbuf, zs, tol):
    """One photo's update of the 3 best (most head-on) colours per point, in place."""
    h, w = img.shape[:2]
    view = (-r.T @ t).astype(np.float32) - pts
    idx = np.flatnonzero(np.einsum("ij,ij->i", nrm, view) > 0)  # facing the camera: about half, the rest needs no more work
    view = view[idx]
    cos = np.einsum("ij,ij->i", nrm[idx], view) / (np.sqrt(np.einsum("ij,ij->i", view, view)) + 1e-12)
    uv, z = project(pts[idx], r, t, k)
    ok = (z > 0) & (cos > 0.1) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] < h - 1)
    idx, uv, z, w_new = idx[ok], uv[ok], z[ok], cos[ok]
    zu = np.minimum((uv[:, 0] * zs).astype(int), zbuf.shape[1] - 1)
    zv = np.minimum((uv[:, 1] * zs).astype(int), zbuf.shape[0] - 1)
    ok = (z <= zbuf[zv, zu] + tol) & (best_w[idx, 2] < w_new)  # not hidden, and better than the 3rd best so far
    idx, uv, w_new = idx[ok], uv[ok], w_new[ok]
    c_new, bw, bc = _sample(img, uv), best_w[idx], best_c[idx]
    pos = (bw >= w_new[:, None]).sum(1)[:, None]  # where this camera ranks among the 3 best so far
    slot = np.arange(3)
    best_w[idx] = np.where(pos > slot, bw, np.where(pos == slot, w_new[:, None], bw[:, [0, 0, 1]]))  # [0, 0, 1]: what slides down one place
    best_c[idx] = np.where((pos > slot)[..., None], bc, np.where((pos == slot)[..., None], c_new[:, None], bc[:, [0, 0, 1]]))


def _blend(parts, best, n):
    """The 3 best colours of each point mixed by their weights."""
    colours, seen = np.zeros((n, 3), np.uint8), np.zeros(n, bool)
    for k, sl in enumerate(parts):
        w, c = best(k)
        tot = w.sum(1)
        seen[sl] = tot > 0
        colours[sl] = np.rint(np.einsum("nk,nkd->nd", w, c, dtype=np.float32) / np.maximum(tot, 1e-12)[:, None])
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


def bake_texture(m, cams, get_image, voxel, size: int, progress=None):
    """UV-unwrap, then paint each vertex and each texel from the photos (one pass, so each photo is opened once). What no
    photo sees takes the nearest seen vertex colour. Returns (vertex colours, UV vertices, UV faces, UVs, texture)."""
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
    f, b = vmap[ind][tri[filled]], bary[filled]
    del tri, bary
    pts, nrm = np.empty((nv + len(f), 3), np.float32), np.empty((nv + len(f), 3), np.float32)
    pts[:nv], nrm[:nv] = verts, normals
    np.einsum("nk,nkd->nd", b, verts[f], out=pts[nv:])
    np.einsum("nk,nkd->nd", b, normals[f], out=nrm[nv:])
    del f, b
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    col, seen = colour_points(pts, nrm, cams, get_image, verts, voxel, progress, (5, 90))
    if not np.any(seen[:nv]):
        raise UserError("No photo could colour the model; the cameras may not see the item.")
    if not np.all(seen):  # bottom and hidden crevices
        _, j = cKDTree(verts[seen[:nv]]).query(pts[~seen], workers=max(1, cv2.getNumThreads()))
        col[~seen] = col[:nv][seen[:nv]][j]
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
    """Triangle id + barycentric weights per texel, in batches of triangles of similar size; very big ones drawn one by one."""
    tri = np.full((size, size), -1, np.int32)
    bary = np.zeros((size, size, 3), np.float32)
    a, b, c = uv_px[faces[:, 0]], uv_px[faces[:, 1]], uv_px[faces[:, 2]]
    mn = np.floor(np.minimum(np.minimum(a, b), c)).astype(int)
    mx = np.ceil(np.maximum(np.maximum(a, b), c)).astype(int)
    ext = (mx - mn).max(1)

    def fill(ids, px, py):
        v0, v1 = b[ids] - a[ids], c[ids] - a[ids]
        d00 = np.sum(v0 * v0, -1)
        d01 = np.sum(v0 * v1, -1)
        d11 = np.sum(v1 * v1, -1)
        den = d00 * d11 - d01 * d01
        good = np.abs(den) > 1e-12
        den = np.where(good, den, 1)
        v2x, v2y = px - a[ids, 0][:, None], py - a[ids, 1][:, None]
        d20 = v2x * v0[:, 0][:, None] + v2y * v0[:, 1][:, None]
        d21 = v2x * v1[:, 0][:, None] + v2y * v1[:, 1][:, None]
        lv = (d11[:, None] * d20 - d01[:, None] * d21) / den[:, None]
        lw = (d00[:, None] * d21 - d01[:, None] * d20) / den[:, None]
        lu = 1 - lv - lw
        e = -1e-4
        ins = (lu >= e) & (lv >= e) & (lw >= e) & good[:, None] & (px >= 0) & (py >= 0) & (px < size) & (py < size)
        r, k = np.nonzero(ins)
        X, Y = px[r, k].astype(int), py[r, k].astype(int)
        tri[Y, X] = ids[r]
        bary[Y, X] = np.stack([lu[r, k], lv[r, k], lw[r, k]], 1)

    lo = 0
    for side in (6, 12, 20, 32, 64):
        batch = np.flatnonzero((ext > lo) & (ext <= side))
        lo = side
        oy, ox = np.mgrid[0:side, 0:side]
        n = 2_000_000 // side**2
        for s in range(0, len(batch), n):
            ids = batch[s:s + n]
            fill(ids, mn[ids, 0][:, None] + ox.ravel() + 0.5, mn[ids, 1][:, None] + oy.ravel() + 0.5)
    for f_i in np.flatnonzero(ext > lo):  # rare large triangles
        x0, y0 = mn[f_i]
        x1, y1 = mx[f_i]
        gy, gx = np.mgrid[y0:y1 + 1, x0:x1 + 1]
        fill(np.array([f_i]), gx.reshape(1, -1) + 0.5, gy.reshape(1, -1) + 0.5)
    return tri, bary


# ---------------------------------------------------------------- report helpers


SIDES = ["front", "front-right", "right", "back-right", "back", "back-left", "left", "front-left"]

HALF = 180  # degrees without photos, from which the model is a guess on more than one side


def coverage_warning(cams, centre) -> tuple[int, str | None]:
    """Largest angle around the item with no photos (0° = front, counter-clockwise seen from above), and what to tell about it."""
    az = []
    for c in cams:
        if c is None:
            continue
        p = -c[0].T @ c[1] - centre
        az.append(np.degrees(np.arctan2(p[0], -p[1])) % 360)
    if len(az) < 4:
        return 0, None
    hist = np.zeros(36, bool)
    hist[(np.array(az) // 10).astype(int) % 36] = True
    best, start, run = 0, 0, 0
    for k in range(72):  # twice round to catch gaps that wrap past 0°
        if not hist[k % 36]:
            run += 1
            if run > best:
                best, start = run, k - run + 1
        else:
            run = 0
    if best < 4:
        return best * 10, None
    a0, a1 = (start * 10) % 360, ((start + best) * 10) % 360
    side = SIDES[int(((a0 + best * 5) % 360 + 22.5) // 45) % 8]
    if best * 10 >= HALF:
        return best * 10, f"No photos of the {side} side (heading {a0}–{a1}°): the model is only a guess there. Add photos of that side."
    return best * 10, f"Few photos of the {side} side (heading {a0}–{a1}°). Rescan that side for a sharper result."

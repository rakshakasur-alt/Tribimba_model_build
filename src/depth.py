"""How far every spot of the item is from the camera, also on plain, shiny or dark items.

First it finds what stands on the table (stands), which tells the cut-out model what to cut out, then it gives the item's overall form
where comparing photos finds nothing to compare (form). A small AI model (Depth Anything 3 Small, Apache-2.0) looks at 4 photos and
their solved cameras at a time: it knows what a bowl looks like. Its depths are a few percent off, differently in every photo, so they
are pulled into agreement with each other and with what was measured. It is only asked about plain, shiny and see-through items:
all others are measured by stereo.py alone. All of it happens in cameras turned straight at the item, so every pixel is spent on it.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

import cutout
import mesh
import power

log = logging.getLogger(__name__)
FILE = "depth_anything_3_small_392_8bit.onnx"
SIDE = 504  # px, the depths
LOOKS = 392  # px, what the model looks at (504: more than twice the time and memory)
NEEDS = 0.6  # GB of free memory (measured: 0.5)
NO_AI = "matching, the AI model could not run"
GROUP = 4  # photos it looks at together
APART = 28  # degrees between them: closer ones show too little of the form, farther ones too little in common
GRID = 84  # px, side of the corrections
FULL = 5.0  # slope (about 80 degrees) from which a depth is only the blur between a near and a far part


class Model:
    """The depth model. It looks at a few photos of the item together with where they were taken from."""

    def __init__(self, gpu: bool = False):
        self.net = cutout.Net(FILE, gpu)

    def look(self, photos: list[np.ndarray], cams, ks) -> np.ndarray:
        """Depths (photo x SIDE x SIDE) in the unit of the cameras, a few percent off; cams must look straight at the item."""
        poses = [np.vstack([np.column_stack(c), [0, 0, 0, 1]]) for c in cams]
        c2w = np.linalg.inv(np.array(poses) @ np.linalg.inv(poses[0]))
        unit = max(float(np.median(np.linalg.norm(c2w[:, :3, 3], axis=1))), 1e-9)
        fov = np.array([2 * np.arctan(SIDE / 2 / k[0, 0]) for k in ks])
        pose = np.column_stack([c2w[:, :3, 3] / unit, Rotation.from_matrix(c2w[:, :3, :3]).as_quat(canonical=True), fov, fov])

        small = (cv2.resize(p, (LOOKS, LOOKS), interpolation=cv2.INTER_AREA) for p in photos)
        x = np.stack([cutout.normalised(p) for p in small])[None]
        found = self.net.run(["depth"], {"photos": x, "pose": pose.astype(np.float32)[None]})[0][0]
        return np.stack([cv2.resize(d, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR) for d in found]) * unit


def use(how: str, what, *args):
    """what(model, *args), with what this PC has (how: the "cutout" setting). None: no model file, no memory, or too little to go by."""
    if how == "colour" or not cutout.ready([FILE], NEEDS, "depth"):
        return None
    try:
        return what(Model(how == "auto"), *args)
    except Exception:  # out of memory, a driver fault: the older way needs neither
        log.exception("the depth model failed")
        return None


def aim(cam, k, centre, radius: float, side: int = SIDE):
    """((R, t), K) of a camera at the same place, turned straight at the item, which fills 80 % of its picture. Only a turn: exact."""
    r, t = cam
    c = r @ centre + t
    dist = np.linalg.norm(c)
    z = c / dist
    x = np.cross([0, 1.0, 0], z)
    x /= np.linalg.norm(x)
    turn = np.stack([x, np.cross(z, x), z])
    f = 0.8 * side / 2 / np.tan(np.arcsin(min(0.95, radius / dist)))
    return (turn @ r, turn @ t), np.array([[f, 0, (side - 1) / 2], [0, f, (side - 1) / 2], [0, 0, 1.0]])


def turned(img, cam, k, cam2, k2, side: int, fill=(104, 116, 124)) -> np.ndarray:
    """img as the turned camera sees it. fill: beyond the photo's edge (grey: nothing the model could take for a part)."""
    shrink = k2[0, 0] / k[0, 0]
    if shrink < 0.8:
        img = cv2.GaussianBlur(img, (0, 0), 0.4 / shrink)
    return cv2.warpPerspective(img, k2 @ cam2[0] @ cam[0].T @ np.linalg.inv(k), (side, side), flags=cv2.INTER_LINEAR, borderValue=fill)


def groups(look: dict, want: int) -> list[list[int]]:
    """Groups of photos about APART degrees from each other, so that `want` photos spread around the item are in one.
    look (at least GROUP of them): {photo: direction from the item}."""
    ids = sorted(look)
    d = np.array([look[i] for i in ids])
    deg = np.degrees(np.arccos(np.clip(d @ d.T, -1, 1)))
    spread, far = [0], deg[0].copy()
    while len(spread) < min(want, len(ids)):
        spread.append(int(far.argmax()))
        far = np.minimum(far, deg[spread[-1]])
    todo, out = list(spread), []
    while todo:
        g = [todo.pop(0)]
        while len(g) < GROUP:
            near = deg[g].min(0)
            cost = np.abs(near - APART) + 4 * np.maximum(0.6 * APART - near, 0) + 12 * ~np.isin(np.arange(len(ids)), todo)
            cost[g] = np.inf
            g.append(int(cost.argmin()))
            if g[-1] in todo:
                todo.remove(g[-1])
        out.append([ids[k] for k in g])
    return out


def _slope(d: np.ndarray, f: float) -> np.ndarray:
    """How steeply the surface runs away from the camera at each pixel. d: depths; f: focal length in pixels."""
    gy, gx = np.gradient(d)
    return np.hypot(gx, gy) * f / d


def _rays(k: np.ndarray, side: int, n: int) -> np.ndarray:
    """Directions (z = 1) through the middle of n x n cells of a side x side picture."""
    at = (np.arange(n) + 0.5) * side / n - 0.5
    x, y = np.meshgrid((at - k[0, 2]) / k[0, 0], (at - k[1, 2]) / k[1, 1])
    return np.stack([x, y, np.ones_like(x)], -1).astype(np.float32)


def _fits(off: np.ndarray, by: np.ndarray) -> np.ndarray:
    """Which log offsets are no farther off than those in `by` usually are."""
    return np.abs(off) < max(0.02, 4.4 * np.median(np.abs(by)))


class View:
    """One photo with a depth: its turned camera, the depth, its smooth correction and what holds that in place."""

    def __init__(self, cam, k, depth, mask, pts_uv, pts_off, centre):
        self.cam, self.k, self.depth, self.mask = cam, k, depth, mask
        self.centre = -cam[0].T @ cam[1]
        self.dist = float(np.linalg.norm(self.centre - centre))
        self.small = cv2.resize(depth, (GRID, GRID), interpolation=cv2.INTER_AREA)
        self.on = (cv2.resize(mask, (GRID, GRID), interpolation=cv2.INTER_AREA) > 200) & (_slope(self.small, k[0, 0] * GRID / SIDE) < 3)
        self.rays = _rays(k, SIDE, GRID)
        self.fix = np.zeros((GRID, GRID), np.float32)  # log(true depth / depth)
        self.held, self.hold = np.zeros((2, GRID, GRID), np.float32)  # sum of weight x log offset, and of weights
        good = _fits(pts_off, pts_off) if len(pts_off) else np.zeros(0, bool)
        u = (pts_uv[good] * GRID / SIDE).astype(int).clip(0, GRID - 1)
        np.add.at(self.held, (u[:, 1], u[:, 0]), 2 * pts_off[good])
        np.add.at(self.hold, (u[:, 1], u[:, 0]), 2)

    def fixed(self) -> np.ndarray:
        """The depths with the correction laid over them that brings them into line with the other photos."""
        return self.depth * np.exp(cv2.resize(self.fix, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR))


def agree(views: list[View], centre, radius: float, rounds: int = 6, others: int = 8) -> None:
    """Pull the depths of all photos into agreement. Each photo gets a smooth correction, from where the photos around it see the
    same surface and from what holds it in place (matched points and patches)."""
    look = np.array([(v.centre - centre) / v.dist for v in views])
    around = np.argsort(-look @ look.T, axis=1)[:, 1:others + 1]
    smooth = lambda a: cv2.GaussianBlur(a, (0, 0), 0.12 * GRID)
    for n in range(rounds):
        now = [v.small * np.exp(v.fix) for v in views]
        pts = [((v.rays * z[..., None])[v.on] - v.cam[1]) @ v.cam[0] for v, z in zip(views, now)]
        fixes = []
        for a, v in enumerate(views):
            tol = (0.18 if n < 2 else 0.1) * radius / v.dist  # farther apart than this: two different surfaces
            off, weight = v.held - v.hold * v.fix, v.hold.copy()
            for b in around[a]:
                uv, z = mesh.project(pts[b], *v.cam, v.k)
                u = np.floor((uv + 0.5) * GRID / SIDE).astype(int)
                ok = (z > 0) & ((u >= 0) & (u < GRID)).all(1)
                u, z = u[ok].T, z[ok]
                e = np.log(z / now[a][u[1], u[0]])
                w = np.where(v.on[u[1], u[0]], np.maximum(1 - (e / tol) ** 2, 0) ** 2, 0)
                np.add.at(off, (u[1], u[0]), w * e)
                np.add.at(weight, (u[1], u[0]), w)
            cap = np.minimum(weight, 6)  # no spot counts more than a few photos
            fixes.append(v.fix + 0.7 * smooth(off * cap / np.maximum(weight, 1e-9)) / (smooth(cap) + 0.15))
        for v, f in zip(views, fixes):
            v.fix = f


def _views(model: Model, images, cams, ks, points, obs_pt, obs_img, centre, radius: float, look: dict, want: int, mask, progress=None, share: float = 100, sure=None):
    """{photo: View} for `want` photos spread around the item, in agreement with each other. mask(photo, cam, K, depth): its item's outline.
    sure: per point, whether it is on the item's front for certain; the others then count only where they fit as well as those."""
    views, todo = {}, groups(look, want)
    for n, g in enumerate(todo, 1):
        aimed = [aim(cams[i], ks[i], centre, radius) for i in g]
        with power.Chunk(progress):
            depths = model.look([turned(images[i], cams[i], ks[i], *a, SIDE) for i, a in zip(g, aimed)], *zip(*aimed))
        for i, (cam, k), d in zip(g, aimed, depths):
            if i in views:  # it was in a group before
                continue
            at = obs_pt[obs_img == i]
            uv, z = mesh.project(points[at], *cam, k)
            ok = (np.linalg.norm(points[at] - centre, axis=1) < 2 * radius) & (z > 0) & ((uv > 1) & (uv < SIDE - 2)).all(1)
            uv, z, at = uv[ok], z[ok], at[ok]
            if len(z) < 10 or not (d > 0).all():
                continue
            u = np.round(uv).astype(int)
            off = np.log(z / d[u[:, 1], u[:, 0]])
            first = np.zeros(len(at), bool) if sure is None else sure[at]
            by = off[first] if first.sum() >= 10 else off
            base = float(np.median(by))
            d = np.float32(d * np.exp(base))
            keep = first | _fits(off - base, by - base) if by is not off else slice(None)
            views[i] = View(cam, k, d, mask(i, cam, k, d), uv[keep], off[keep] - base, centre)
        if progress:
            progress.update(share * n / len(todo))
    if len(views) >= 5:
        agree(list(views.values()), centre, radius)
    return views


def form(model: Model, images, cams, ks, masks, photos: list[int], centre, radius: float, look: dict, at: dict, rim: dict, progress=None) -> dict:
    """{photo: (camera, K, depth)}: the item's overall form for these photos, held in place by the points `rim` that its outlines leave no
    doubt about, and the points `at` that were measured in each photo. Not by those that do not fit the rim: through the front of a clear
    bottle its back is measured, and pulled the front in."""
    pts, obs, sure = [], [], []
    for i in photos:
        for p, certain in ((at[i], False), (rim.get(i, ()), True)):
            if len(p):
                pts.append(p)
                obs.append(np.full(len(p), i))
                sure.append(np.full(len(p), certain))
    if not pts:
        return {}
    obs = np.concatenate(obs)
    views = _views(model, images, cams, ks, np.vstack(pts), np.arange(len(obs)), obs, centre, radius, {i: look[i] for i in photos}, len(photos),
                   lambda i, cam, k, d: turned(masks[i], cams[i], ks[i], cam, k, SIDE, 0), progress, sure=np.concatenate(sure))
    return {i: (v.cam, v.k, v.fixed()) for i, v in views.items()}


def _directions(cams, ids, centre) -> dict:
    """From which direction each photo ids looks at the centre, as unit vectors."""
    d = {i: -cams[i][0].T @ cams[i][1] - centre for i in ids}
    return {i: v / np.linalg.norm(v) for i, v in d.items()}


def _table(p, up, centre, r: float):
    """(normal, height) of a table that was not found from its matched points (a plain one), or None. p, up: surface points and how
    much each faces up. It must reach around the item: the top of a stool that the item covers can't be told from the item's own top."""
    q = p[(up > 0.8) & (p[:, 2] < centre[2]) & (p[:, 2] > centre[2] - 1.5 * r)]
    if len(q) < 500:
        return None
    rng, best = np.random.default_rng(0), np.zeros(len(q), bool)
    for _ in range(200):
        a, b, c = q[rng.choice(len(q), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if abs(n[2]) > 0.95 * np.linalg.norm(n) > 0:
            on = np.abs((q - a) @ n) < 0.04 * r * np.linalg.norm(n)
            best = on if on.sum() > best.sum() else best
    away = (q[best] - centre)[:, :2]
    away = away[np.linalg.norm(away, axis=1) > r]
    sides = np.histogram(np.arctan2(away[:, 1], away[:, 0]), 8, (-np.pi, np.pi))[0]
    if best.sum() < 0.5 * len(q) or (sides > 0.02 * best.sum()).sum() < 6:
        return None
    m = q[best].mean(0)
    n = np.linalg.svd(q[best] - m, full_matrices=False)[2][2]
    n = n * np.sign(n[2])
    return n, float(m @ n)


def stands(model: Model, images, cams, ks, points, obs_pt, obs_img, boxes, floor: bool, progress=None):
    """(points on the item's surface, is there a table) by looking at everything around the spot that all cameras point at: the item is
    what stands on the table there. Works on what has no matched points of its own: plain, shiny and see-through items.
    boxes: the live tracker's; without a table they say how far the item reaches. floor: the table is Z = 0."""
    ids = [i for i, c in enumerate(cams) if c is not None]
    planes = [np.eye(3) - np.outer(cams[i][0][2], cams[i][0][2]) for i in ids]
    c = np.linalg.lstsq(sum(planes), sum(p @ (-cams[i][0].T @ cams[i][1]) for p, i in zip(planes, ids)), rcond=None)[0]
    boxed = [i for i in ids if boxes and boxes[i] is not None]
    half = [np.hypot(*boxes[i][2:]) / 2 / ks[i][0, 0] * (cams[i][0] @ c + cams[i][1])[2] for i in boxed]
    r = float(np.median(half if half else np.linalg.norm(points - c, axis=1)))

    def around(i, cam, k, d):  # what is near that spot, and inside the photo
        inside = turned(np.full(images[i].shape[:2], 255, np.uint8), cams[i], ks[i], cam, k, SIDE, 0) > 250
        at = (_rays(k, SIDE, SIDE) * d[..., None] - cam[1]) @ cam[0]
        return np.where(inside & (np.linalg.norm(at - c, axis=-1) < 2.2 * r), 255, 0).astype(np.uint8)

    views = _views(model, images, cams, ks, points, obs_pt, obs_img, c, 1.35 * r, _directions(cams, ids, c), 16, around, progress)
    if len(views) < 5:
        return None
    seen, up = [], []
    for v in views.values():
        d = v.fixed()
        on = (v.mask > 0) & (_slope(d, v.k[0, 0]) < FULL)
        at = _rays(v.k, SIDE, SIDE) * cv2.GaussianBlur(d, (0, 0), 3)[..., None]
        n = np.cross(cv2.Sobel(at, -1, 0, 1), cv2.Sobel(at, -1, 1, 0))
        up.append((n @ v.cam[0][:, 2] / (np.linalg.norm(n, axis=-1) + 1e-12))[on][::3])
        seen.append(((_rays(v.k, SIDE, SIDE) * d[..., None])[on][::3] - v.cam[1]) @ v.cam[0])
    table = (np.array([0, 0, 1.0]), 0.0) if floor else _table(np.vstack(seen)[::20], np.concatenate(up)[::20], c, r)
    side, lo, n = 3.6 * r / 72, c - 1.8 * r, 72
    votes = np.zeros((n, n, n), np.int16)
    for p in seen:
        if table:
            p = p[p @ table[0] - table[1] > 0.05 * r]
        k = np.unique(np.floor((p - lo) / side).astype(int), axis=0)
        votes[tuple(k[((k >= 0) & (k < n)).all(1)].T)] += 1
    fill = (votes > 0) & (ndimage.grey_dilation(votes, size=3) >= max(3, 0.2 * len(views)))
    cells = np.argwhere(fill)
    at = lo + (cells + 0.5) * side
    held, sees = np.zeros((2, len(at)))
    for i in boxed:
        uv, z = mesh.project(at, *cams[i], ks[i])
        x, y, w, h = boxes[i]
        ok = (z > 0) & (uv >= 0).all(1) & (uv < images[i].shape[1::-1]).all(1)
        sees += ok
        held += ok & (uv >= [x - 0.05 * w, y - 0.05 * h]).all(1) & (uv <= [x + 1.05 * w, y + 1.05 * h]).all(1)
    out = held < 0.6 * sees
    if table and not out.all():  # a tall leaf or a glass dome is outside of many boxes; bumps of the cloth next to the item are low
        height = at @ table[0] - table[1]
        out &= (height < 0.5 * height[~out].max()) | (held < 0.3 * sees)
    fill[tuple(cells[out].T)] = False
    piece, count = ndimage.label(fill, np.ones((3, 3, 3)))
    if not count:
        return None
    at = lo + (np.argwhere(fill) + 0.5) * side
    # the pieces around the spot they all point at: a thin neck or stem can be missing between a vase and its flowers
    near = np.bincount(piece[fill], np.exp(-((at - c) ** 2).sum(1) / (0.72 * r * r)))
    pts = at[near[piece[fill]] > 0.1 * near.max()]
    if len(pts) < 50:
        return None
    if table:  # what is left out just above the table belongs to it
        height = pts @ table[0] - table[1]
        low = height < 0.05 * r + 2 * side
        pts = np.vstack([pts, pts[low] - height[low, None] * table[0]])
    log.info("what stands there: %d spots, %s", len(pts), "on a table" if table else "no table found, going by the boxes of the scan")
    return pts, table is not None


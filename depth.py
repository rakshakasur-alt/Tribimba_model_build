"""How far every spot of the item is from the camera, also on plain, shiny or dark items.

First it finds what stands on the table (stands), which tells the cut-out model what to cut out, then it measures the item (measure).
A small AI model (Depth Anything 3 Small, Apache-2.0) looks at 4 photos and their solved cameras at a time and gives the overall
form: it knows what a bowl looks like, where comparing small patches between photos finds nothing to compare. Its depths are a few
percent off, differently in every photo, so they are pulled into agreement with each other and with the matched points. Then
patches are compared between photos, but only close to that form, and only where the answers agree among themselves (real texture)
they add the fine detail. All of it happens in cameras turned straight at the item, so every pixel is spent on it.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy import ndimage
from scipy.spatial.transform import Rotation

import cutout
import mesh
import power

log = logging.getLogger(__name__)
FILE = "depth_anything_3_small_{}.onnx"  # one per size, with the weights in one file
SIDE = 504  # px, the depths
DATA = "depth_anything_3_small.onnx_data"
LOOKS = 504, 392  # px, what the model looks at with and without a graphics card (there: 1.6 s and 0.9 GB instead of 3.9 s and 1.9 GB)
NEEDS = 0.8, 1.1  # GB of free memory, with and without a graphics card (measured: 0.65 and 0.9)
NO_AI = "matching, the AI model could not run"
GROUP = 4  # photos it looks at together
PHOTOS = 40, 24  # it looks at in all, with and without a graphics card
APART = 28  # degrees between them: closer ones show too little of the form, farther ones too little in common
GRID = 84  # px, side of the corrections
LEVELS = ((0.1, 25, 168), (0.06, 21, 168), (0.03, 13, 252), (0.015, 11, 504))  # patches: how far from the form (of the item's size), in how many steps, picture side
PLAIN = 3.0, 7.0  # grey levels a patch varies by, without shading: camera noise below (plastic, leather: 1 to 2), real texture above (8 to 20)
GUESS = 0.25  # how much a depth of the model alone counts against a measured one
FULL = 5.0  # slope (about 80 degrees) from which a depth is only the blur between a near and a far part


class Model:
    def __init__(self, use_gpu: bool = True):
        import onnxruntime as ort

        ort.set_default_logger_severity(3)  # errors only
        self.ort, self.gpu = ort, use_gpu and "DmlExecutionProvider" in ort.get_available_providers()
        self._open()

    def _open(self) -> None:
        self.side = LOOKS[not self.gpu]
        self.net = cutout.session(self.ort, FILE.format(self.side), self.gpu)

    def look(self, photos: list[np.ndarray], cams, ks) -> np.ndarray:
        """Depths (photo x SIDE x SIDE) in the unit of the cameras, a few percent off; cams must look straight at the item."""
        poses = [np.vstack([np.column_stack(c), [0, 0, 0, 1]]) for c in cams]
        c2w = np.linalg.inv(np.array(poses) @ np.linalg.inv(poses[0]))
        unit = max(float(np.median(np.linalg.norm(c2w[:, :3, 3], axis=1))), 1e-9)
        fov = np.array([2 * np.arctan(SIDE / 2 / k[0, 0]) for k in ks])
        pose = np.column_stack([c2w[:, :3, 3] / unit, Rotation.from_matrix(c2w[:, :3, :3]).as_quat(canonical=True), fov, fov])

        def run():
            small = (cv2.resize(p, (self.side, self.side), interpolation=cv2.INTER_AREA) for p in photos)
            x = np.stack([cutout.normalised(p) for p in small])[None]
            found = self.net.run(["depth"], {"photos": x, "pose": pose.astype(np.float32)[None]})[0][0]
            return np.stack([cv2.resize(d, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR) for d in found]) * unit

        try:
            return run()
        except Exception as e:
            if not self.gpu:
                raise
            log.warning("the graphics card could not run the depth model (%s): using the processor", str(e)[:200])
            self.gpu = False
            self._open()
            return run()


def use(how: str, what, *args):
    """what(model, *args), with what this PC has (how: the "cutout" setting). None: no model file, no memory, or too little to go by."""
    gpu = cutout.on_gpu(how)
    if how == "colour" or not cutout.ready([FILE.format(LOOKS[not gpu]), DATA], NEEDS[not gpu], "depth"):
        return None
    try:
        return what(Model(gpu), *args)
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
    gy, gx = np.gradient(d)
    return np.hypot(gx, gy) * f / d


def _rays(k: np.ndarray, side: int, n: int) -> np.ndarray:
    """Directions (z = 1) through the middle of n x n cells of a side x side picture."""
    at = (np.arange(n) + 0.5) * side / n - 0.5
    x, y = np.meshgrid((at - k[0, 2]) / k[0, 0], (at - k[1, 2]) / k[1, 1])
    return np.stack([x, y, np.ones_like(x)], -1).astype(np.float32)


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
        ys, xs = np.nonzero(cv2.dilate(mask, np.ones((9, 9), np.uint8)))
        self.crop = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1) if len(ys) else (0, SIDE, 0, SIDE)  # of the picture, around the item
        self.trust = np.zeros((SIDE, SIDE), np.float32)  # 1: measured from matched patches, 0: the model's word for it
        self.held, self.hold = np.zeros((2, GRID, GRID), np.float32)  # sum of weight x log offset, and of weights
        good = np.abs(pts_off) < max(0.02, 4.4 * np.median(np.abs(pts_off))) if len(pts_off) else np.zeros(0, bool)
        u = (pts_uv[good] * GRID / SIDE).astype(int).clip(0, GRID - 1)
        np.add.at(self.held, (u[:, 1], u[:, 0]), 2 * pts_off[good])
        np.add.at(self.hold, (u[:, 1], u[:, 0]), 2)

    def fixed(self) -> np.ndarray:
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


def match(form: np.ndarray, on: np.ndarray, grey: np.ndarray, others: list, reach: float, steps: int, scale: float, win: int = 7):
    """(offset from `form` along the camera's axis, how far to trust it 0..1), by comparing patches with other photos
    (others: from _pairs()) on `steps` copies of the form up to `reach` nearer and farther. scale: picture side / SIDE. Real texture gives neighbours the same
    answer; on a plain surface the answers scatter over the whole search, and are not trusted.
    Element-wise numpy and OpenCV only: safe on several threads."""
    box = lambda a: cv2.boxFilter(a, -1, (win, win))
    z0 = np.where(np.isfinite(form), form, 0).astype(np.float32)
    mean = box(grey)
    var = box(grey * grey) - mean * mean
    offs = np.linspace(-reach, reach, steps, dtype=np.float32)
    cost = np.empty((steps, *form.shape), np.float32)
    for n, off in enumerate(offs):
        z, best = z0 + off, []
        for a, b, g in others:  # pixel in the other photo = (a + b / depth), dehomogenised
            w = a[..., 2] * z + b[2]
            seen = cv2.remap(g, (a[..., 0] * z + b[0]) / w, (a[..., 1] * z + b[1]) / w, cv2.INTER_LINEAR)
            m = box(seen)
            ncc = (box(grey * seen) - mean * m) / np.sqrt(np.maximum(var * (box(seen * seen) - m * m), 1e-6))
            best.append(np.where(cv2.erode(seen, np.ones((win, win), np.uint8)) > 1, ncc, -1))
        best = np.sort(np.stack(best), 0)
        cost[n] = best[-2:].mean(0)  # the best 2: another may be blocked
    top = cost.argmax(0)
    mid = np.clip(top, 1, steps - 2)
    c0, c1, c2 = (np.take_along_axis(cost, (mid + o)[None], 0)[0] for o in (-1, 0, 1))
    e = offs[mid] + np.clip(0.5 * (c0 - c2) / np.minimum(c0 - 2 * c1 + c2, -1e-6), -0.5, 0.5) * (offs[1] - offs[0])
    ok = on & (c1 > 0.6) & (var > PLAIN[0] ** 2) & (top > 0) & (top < steps - 1)
    texture = np.clip((np.sqrt(np.maximum(var, 0)) - PLAIN[0]) / (PLAIN[1] - PLAIN[0]), 0, 1)
    w, e = ok * texture.astype(np.float32), np.where(ok, e, 0).astype(np.float32)
    blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
    n = blur(w, 3) + 1e-6
    m = blur(e * w, 3) / n
    scatter = np.sqrt(np.maximum(blur(e * e * w, 3) / n - m * m, 0)) / (0.58 * reach)  # 1: evenly spread over the search
    good = w * np.clip((0.75 - scatter) / 0.3, 0, 1)
    # real texture covers an area; a lone line is a rim, or the edge of a glare or shadow, which wander over the item with the phone's flash
    wide = 0.05 * SIDE * scale
    around = blur(good, wide) / (blur(on.astype(np.float32), wide) + 1e-6)
    return e, good * np.clip((around - 0.25) / 0.2, 0, 1)


def _pairs(cam, k, side, others, crop):
    """What match() needs of the other photos (matrix work: only in the caller's thread, see mesh.make_masks)."""
    rays, out = _rays(k, side, side)[crop], []
    for cam2, k2, g in others:
        rel = cam2[0] @ cam[0].T
        out.append((rays @ (k2 @ rel).T.astype(np.float32), (k2 @ (cam2[1] - rel @ cam[1])).astype(np.float32), g))
    return out


def _matched(views: dict, aimed: dict, look: dict, reach: float, steps: int, side: int, progress, start: float, share: float) -> dict:
    """match() for every photo with a depth, at `side` px."""
    f = side / SIDE
    greys = {}
    for i, (_, _, g) in aimed.items():
        g = cv2.resize(g, (side, side), interpolation=cv2.INTER_AREA) if side < SIDE else g
        greys[i] = np.where(g > 0, g - cv2.GaussianBlur(g, (0, 0), 2.5) + 256, 0)  # without the shading; 0: outside of the photo
    ks = {i: mesh.scaled_k(k, f) for i, (_, k, _) in aimed.items()}
    ids = list(aimed)
    d = np.array([look[i] for i in ids])
    crops = {i: tuple(slice(int(a * f), int(np.ceil(b * f))) for a, b in zip(v.crop[::2], v.crop[1::2])) for i, v in views.items()}

    def job(i):
        deg = np.degrees(np.arccos(np.clip(d @ look[i], -1, 1)))
        near = [ids[n] for n in np.argsort(deg) if deg[n] > 4][:4]
        v = views[i]
        form = v.fixed()
        on = (v.mask > 127) & (_slope(form, v.k[0, 0]) < FULL)
        if side < SIDE:
            form, on = cv2.resize(form, (side, side), interpolation=cv2.INTER_AREA), cv2.resize(on.astype(np.uint8), (side, side)) > 0
        c = crops[i]
        return form[c], on[c], greys[i][c], _pairs(v.cam, ks[i], side, [(aimed[j][0], ks[j], greys[j]) for j in near], c)

    def one(a):
        with power.Chunk(progress):
            return match(*a, reach, steps, f)

    out, todo = {}, list(views)
    n = mesh.workers(steps * side * side * 8 / 1024**3 + 0.05)
    with ThreadPoolExecutor(n) as ex:
        for s in range(0, len(todo), n):  # as many at a time as there are threads: their inputs take memory too
            part = todo[s:s + n]
            for i, found in zip(part, ex.map(one, [job(i) for i in part])):
                out[i] = [np.zeros((side, side), np.float32) for _ in found]
                for whole, a in zip(out[i], found):
                    whole[crops[i]] = a
            if progress:
                progress.update(start + share * min(1, (s + n) / len(todo)))
    return out


def _views(model: Model, images, cams, ks, points, obs_pt, obs_img, centre, radius: float, look: dict, want: int, mask, progress=None, share: float = 100):
    """{photo: View} for `want` photos spread around the item, in agreement with each other. mask(photo, cam, K, depth): its item's outline."""
    views, todo = {}, groups(look, want)
    for n, g in enumerate(todo, 1):
        aimed = [aim(cams[i], ks[i], centre, radius) for i in g]
        with power.Chunk(progress):
            depths = model.look([turned(images[i], cams[i], ks[i], *a, SIDE) for i, a in zip(g, aimed)], *zip(*aimed))
        for i, (cam, k), d in zip(g, aimed, depths):
            if i in views:  # it was in a group before
                continue
            p = points[obs_pt[obs_img == i]]
            uv, z = mesh.project(p[np.linalg.norm(p - centre, axis=1) < 2 * radius], *cam, k)
            ok = (z > 0) & ((uv > 1) & (uv < SIDE - 2)).all(1)
            uv, z = uv[ok], z[ok]
            if len(z) < 10 or not (d > 0).all():
                continue
            u = np.round(uv).astype(int)
            off = np.log(z / d[u[:, 1], u[:, 0]])
            base = float(np.median(off))
            d = d * np.exp(base)
            views[i] = View(cam, k, d, mask(i, cam, k, d), uv, off - base, centre)
        if progress:
            progress.update(share * n / len(todo))
    if len(views) >= 5:
        agree(list(views.values()), centre, radius)
    return views


def _directions(cams, ids, centre) -> dict:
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


def measure(model: Model, images, cams, ks, masks, points, obs_pt, obs_img, lo, hi, floor: bool, progress=None):
    """{photo: (depth, K, weight)}, {photo: (R, t)} of the turned cameras they belong to, and the (lo, hi) they fill; None when too few
    photos can be used. floor: the item stands on Z = 0."""
    ids = [i for i, m in enumerate(masks) if m is not None and m.any() and cams[i] is not None]
    if len(ids) < 5:
        return None
    occ, origin, v = mesh.carve(masks, cams, ks, lo, hi, 96)
    if occ.sum() < 50:
        return None
    pts = origin + (np.argwhere(occ) + 0.5) * v
    centre = (pts.min(0) + pts.max(0)) / 2
    radius = 1.1 * float(np.linalg.norm(pts - centre, axis=1).max())
    size = 2 * radius / 1.1
    look = _directions(cams, ids, centre)
    aimed = {}
    for i in ids:
        cam, k = aim(cams[i], ks[i], centre, radius)
        aimed[i] = cam, k, turned(cv2.cvtColor(images[i], cv2.COLOR_BGR2GRAY), cams[i], ks[i], cam, k, SIDE, 0).astype(np.float32)
    views = _views(model, images, cams, ks, points, obs_pt, obs_img, centre, radius, look, PHOTOS[not model.gpu],
                   lambda i, cam, k, d: turned(masks[i], cams[i], ks[i], cam, k, SIDE, 0), progress, 60)
    if len(views) < 5:
        return None
    every = list(views.values())
    # where patches can be compared, they measure better than the model: first roughly, to set the form right, then closer and closer
    blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)
    trusted = []
    for n, (far, steps, side) in enumerate(LEVELS):
        for i, (e, w) in _matched(views, aimed, look, far * size, steps, side, progress, 60 + 40 * n / len(LEVELS), 40 / len(LEVELS)).items():
            view = views[i]
            now = cv2.resize(view.fixed(), (side, side), interpolation=cv2.INTER_AREA)
            if n == 0:
                to = np.log(np.maximum(1 + e / now, 0.5)) + cv2.resize(view.fix, (side, side), interpolation=cv2.INTER_LINEAR)
                view.held += 4 * cv2.resize(w * to, (GRID, GRID), interpolation=cv2.INTER_AREA)
                view.hold += 4 * cv2.resize(w, (GRID, GRID), interpolation=cv2.INTER_AREA)
            else:
                sure = blur(w, 1.5)
                view.depth = view.depth * cv2.resize(1 + blur(e * w, 1.5) / (sure + 0.15) / now, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
                view.trust = np.maximum(view.trust, cv2.resize(sure / (sure + 0.15), (SIDE, SIDE), interpolation=cv2.INTER_LINEAR))
                trusted.append((sure > 0.15).sum() / max((cv2.resize(view.mask, (side, side)) > 127).sum(), 1))
        if n == 0:
            agree(every, centre, radius)
    out = {}
    for i, view in views.items():
        d = view.fixed()
        on = (cv2.erode(view.mask, np.ones((3, 3), np.uint8)) > 127) & (_slope(d, view.k[0, 0]) < FULL)
        out[i] = np.where(on, d, np.nan).astype(np.float32), view.k, np.maximum(view.trust, GUESS)
    log.info("depth: %d photos, fine detail from matched patches on %.0f %% of the item", len(out), 100 * np.mean(trusted[-len(views):]))
    looks = {i: view.cam for i, view in views.items()}
    room = _reach(out, looks, floor)
    if room:  # between leaves the depths are those of the wall behind: never far beyond the space that the outlines agree on
        spare = 0.25 * float((hi - lo).max())
        room = np.maximum(room[0], lo - spare), np.minimum(room[1], hi + spare)
    return room and (out, looks, room)


def _reach(depths: dict, cams: dict, floor: bool) -> tuple[np.ndarray, np.ndarray] | None:
    """(lo, hi) of the space the measured surface fills, with some room around it."""
    lo, hi = [], []
    for i, (d, k, _) in depths.items():
        ys, xs = np.nonzero(np.isfinite(d))
        if len(xs) < 50:
            continue
        p = np.stack([xs, ys, np.ones_like(xs)], 1) @ np.linalg.inv(k).T * d[ys, xs, None]
        p = (p - cams[i][1]) @ cams[i][0]
        lo.append(np.percentile(p, 1, axis=0))
        hi.append(np.percentile(p, 99, axis=0))
    if len(lo) < 5:
        return None
    lo, hi = np.percentile(lo, 20, axis=0), np.percentile(hi, 80, axis=0)
    pad = 0.12 * float((hi - lo).max())
    lo, hi = lo - pad, hi + pad
    if floor:
        lo[2] = 0.0
    return lo, hi

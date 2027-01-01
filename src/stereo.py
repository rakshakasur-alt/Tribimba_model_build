"""The shape, measured from the photos: no graphics card, little memory. The arithmetic is in core/shape.cpp.

Every photo is cropped to the item. For each pixel the distance and the slope of the surface are searched for at which the photos
around it show the same thing there (PatchMatch: good answers spread to their neighbours, so few are tried). First on small pictures,
then finer ones, and at last each photo's distances must also agree with those of the others. Only what other photos confirm counts, and only where
there is something to compare. An item that is mostly plain also gets a form from the AI model (depth.py), pinned to what was measured and to the
spots where the outlines touch it. Then all of it is put together in a grid: solid behind a surface, air where photos look through, outlines cut off the rest.
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_float

import cv2
import numpy as np
from scipy.ndimage import (
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter,
    grey_closing,
    label,
    map_coordinates,
)
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg, spsolve
from scipy.spatial import cKDTree
from skimage.measure import block_reduce

import mesh
import native
import power

log = logging.getLogger(__name__)
LEVELS = ((0.25, 6, 0), (0.5, 3, 0), (1, 1, 0), (1, 1, 0.12))  # picture size, sweeps, how much the other photos' distances count
SOURCES = 6  # photos each one is compared with; the best half counts, the others may be blocked
SAME = 0.003  # distances this close (as a share) confirm each other: half a pixel at the usual angles
SURE = 2  # photos that must confirm a distance
UNKNOWN = 128  # in an outline: beyond the photo's edge
UNSEEN = 128  # in the grid: hardly any photo can tell
OWN = 0.5  # share of the detail compared that must lie at the spot itself; else a form says more there (plain spots beside an edge were up to 5 mm off)
MATCH = 0.3, 0.6  # how unlike the photos are at a measured spot (0 the same, 1 nothing in common): surely right below, only noise above
OPEN = 0.1  # share of the item with nothing measured around it, from which the AI model has to say what is there (the inside of a plain mug)
GUESS = 0.25  # how much a distance of the AI model counts against a measured one
VAGUE = 0.02  # and how far off it may be, as a share of the item's size: only what is farther in front of it is surely air
AT_ONCE, REACH = 32, 10  # layers of the grid worked on together, and how far the smoothing looks beyond them
BARELY = 0.03  # of the item's size: an outline this close to what was measured is explained by it (their errors reach 0.02)
CUT = 0.12  # share of the photos that must see past a spot before it is cut off
WALL = 0.05, 0.1  # of the item's size: a guess this close to the far side of a wall is its inside, one from the second on is what lies in the bowl
HOLE = 0.05  # of the item's size: narrower holes right through it are closed, unless photos look through them
SPECK = 0.01  # of the item's size: holes smaller than this are closed in any case, outlines are not exact enough to tell
ROUND, TOLD = 0.8, 0.08  # share of the edge that lies on a circle, seen from above; and of a ring that photos must see to speak for all of it
EVEN = 0.055  # of the item's size: lumps up to about this wide are taken out of what was only guessed
FLAT, BROAD = 0.017, 0.03  # of the item's size: what is no higher above the table and at least this broad lies under the item (paper: 0.3 to 2 % by the measurements)


class View:
    """One photo cropped to the item, as a camera turned straight at it (only a turn: exact)."""

    def __init__(self, image, mask, cam, k, side: int):
        x, y, w, h = cv2.boundingRect(mask)
        back = np.linalg.inv(k)
        z = back @ [x + w / 2, y + h / 2, 1]
        z /= np.linalg.norm(z)
        right = np.cross([0, 1.0, 0], z)
        right /= np.linalg.norm(right)
        turn = np.stack([right, np.cross(z, right), z])
        corners = np.array([[a, b, 1] for a in (x, x + w) for b in (y, y + h)]) @ back.T @ turn.T
        f = 0.46 * side / np.abs(corners[:, :2] / corners[:, 2:]).max()
        self.k = np.array([[f, 0, (side - 1) / 2], [0, f, (side - 1) / 2], [0, 0, 1.0]])
        self.cam = turn @ cam[0], turn @ cam[1]
        self.centre = -cam[0].T @ cam[1]
        warp = self.k @ turn @ back
        grey = np.maximum(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), 1)  # 0: beyond the photo
        if f / k[0, 0] < 0.8:
            grey = cv2.GaussianBlur(grey, (0, 0), 0.4 * k[0, 0] / f)
        self.grey = cv2.warpPerspective(grey, warp, (side, side), flags=cv2.INTER_LINEAR)
        there = cv2.warpPerspective(np.full(mask.shape, 255, np.uint8), warp, (side, side), flags=cv2.INTER_NEAREST) > 0
        item = cv2.warpPerspective(mask, warp, (side, side), flags=cv2.INTER_LINEAR) > 127
        self.mask = np.where(there, np.where(item, 255, 0), UNKNOWN).astype(np.uint8)
        self.witness = mask.max() == 255  # not an outline passed on from other photos (cutout.PASSED_ON)
        # without the shading, which looks alike everywhere: then plain spots hold only camera noise, and noise never matches
        g = self.grey.astype(np.float32)
        g = np.clip(3 * (g - cv2.GaussianBlur(g, (0, 0), 0.01 * side)) + 128, 1, 255).astype(np.uint8)
        self.grey = np.where(cv2.erode(there.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0, g, 0).astype(np.uint8)
        self.depth = self.normal = self.match = self.sure = self.form = None  # sure: how many other photos confirm the depth; form: a guess of the depth
        self.own = None  # how much of the detail compared lies at the spot itself
        self.rim = np.zeros((0, 3))  # spots of the item that other photos' outlines touch and this photo sees

    def known(self) -> np.ndarray:
        """Where the depth is measured: confirmed by other photos that show the same there."""
        return (self.sure >= SURE) & (self.match < 0.5 * sum(MATCH)) & (self.mask == 255)

    def firm(self) -> np.ndarray:
        """Where the measured depth is taken, not the form."""
        return self.known() if self.form is None else self.known() & ((self.own > OWN) | (self.form <= 0))

    def carry_on(self) -> None:
        """No AI: carry the measured surface on over the spots without a match. A flat face is linear in 1 / depth, so a line fitted to the
        measured spots around gives it exactly. No guess where they lie on two different surfaces (at a rim)."""
        n, side = 160, len(self.grey)
        ok = self.known()
        w = cv2.resize(ok.astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
        q = cv2.resize(np.where(ok, 1 / np.maximum(self.depth, 1e-9), 0).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)  # weight x value
        y, x = np.mgrid[:n, :n].astype(np.float32) / n
        out, todo = np.zeros((n, n), np.float32), cv2.resize((self.mask == 255).astype(np.uint8), (n, n), interpolation=cv2.INTER_AREA) > 0
        qq = cv2.resize(np.where(ok, 1 / np.maximum(self.depth, 1e-9) ** 2, 0).astype(np.float32), (n, n), interpolation=cv2.INTER_AREA)
        for sigma in (2, 4, 8):
            blur = lambda a: cv2.GaussianBlur(a, (0, 0), sigma)
            m = np.stack([blur(a) for a in (w, w * x, w * y, w * x * x, w * x * y, w * y * y, q, q * x, q * y, qq)], -1).astype(np.float64)
            a = m[..., [0, 1, 2, 1, 3, 4, 2, 4, 5]].reshape(n, n, 3, 3) + 1e-6 * np.eye(3)
            fit = np.linalg.solve(a, m[..., 6:9, None])[..., 0]
            value = fit[..., 0] + fit[..., 1] * x + fit[..., 2] * y
            left = np.maximum(m[..., 9] - np.einsum("...k,...k", fit, m[..., 6:9]), 0) / np.maximum(m[..., 0], 1e-9)  # what the line does not explain
            good = todo & (m[..., 0] > 0.15) & (value > 0) & (left < (0.01 * value) ** 2)
            out[good], todo = 1 / value[good], todo & ~good
        size = lambda a: cv2.resize(a, (side, side), interpolation=cv2.INTER_LINEAR)
        whole = size((out > 0).astype(np.float32)) > 0.999  # no mix of a guess and nothing
        self.form = np.where(whole, size(out), 0).astype(np.float32)

    def take_form(self, cam, k, depth: np.ndarray) -> None:
        """The AI model's depth from a camera at the same place that is turned a little differently."""
        side = len(self.grey)
        y, x = np.mgrid[:side, :side].astype(np.float32)
        ray = np.stack([(x - self.k[0, 2]) / self.k[0, 0], (y - self.k[1, 2]) / self.k[1, 1], np.ones_like(x)], -1)
        to = (ray @ (k @ cam[0] @ self.cam[0].T).T).astype(np.float32)
        d = cv2.remap(np.float32(depth), to[..., 0] / to[..., 2], to[..., 1] / to[..., 2], cv2.INTER_LINEAR)
        self.form = np.where(to[..., 2] > 0, d / to[..., 2], 0).astype(np.float32)

    def points(self, on: np.ndarray, step: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """The measured surface at the pixels `on`, in the world, and which way it faces."""
        ys, xs = (a[::step] for a in np.nonzero(on))
        p = np.column_stack([xs, ys, np.ones(len(xs))]) @ np.linalg.inv(self.k).T * self.depth[ys, xs, None]
        return (p - self.cam[1]) @ self.cam[0], self.normal[ys, xs] @ self.cam[0]


def _own(grey: np.ndarray) -> np.ndarray:
    """How much of the detail that a pixel's patch compared tells the depth of that pixel (0..1). In a plain area it all lies off to one side, at the
    area's edge: that fixes the depth over there, and here only as well as the slope is known."""
    g = grey.astype(np.float32)
    detail = (cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2 + cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2) / 64
    detail[cv2.erode(grey, np.ones((3, 3), np.uint8)) == 0] = 0  # the photo's edge
    r = np.arange(-9, 10, dtype=np.float32)
    near = np.exp(-r * r / 18)
    near /= near.sum()
    m, x, y, xx, xy, yy = (cv2.sepFilter2D(detail, -1, near * r**i, near * r**j) for i, j in ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)))
    xx, yy = xx + 3, yy + 3  # 3: camera noise
    return np.maximum(m - (yy * x * x - 2 * xy * x * y + xx * y * y) / (xx * yy - xy * xy), 0) / (m + 3)


def _between(a: View, b: View, ka, kb) -> tuple[np.ndarray, np.ndarray]:
    """(A, b): pixel of b ~ A (x, y, 1) + b / depth, for a pixel (x, y) of a."""
    r = b.cam[0] @ a.cam[0].T
    return kb @ r @ np.linalg.inv(ka), kb @ (b.cam[1] - r @ a.cam[1])


def _pack(pairs) -> tuple[np.ndarray, np.ndarray]:
    """Pairs of (matrix, shift) as two arrays the C++ code can read."""
    return tuple(np.ascontiguousarray(np.array(a), np.float32) for a in zip(*pairs))


def spread(angle: np.ndarray, want: int) -> list[int]:
    """`want` photos spread as evenly as possible around the item."""
    out, far = [0], angle[0].copy()
    while len(out) < min(want, len(angle)):
        out.append(int(far.argmax()))
        far = np.minimum(far, angle[out[-1]])
    return out


def measure(images, cams, ks, masks, lo, hi, side: int, want: int, form=None, progress=None, table: bool = False) -> list[View] | None:
    """All usable photos as Views, about `want` of them with a depth. None: fewer than 5 photos have an outline.
    table: it is at Z = 0; what lies flat on it is then taken out of `masks` as well.
    form: for a mostly plain item, form(photos, centre, radius, directions, measured points per photo, those of the outlines) ->
    {photo: (camera, K, depth)} or None."""
    ids = [i for i, m in enumerate(masks) if m is not None and cams[i] is not None and m.any()]
    if len(ids) < 5:
        return None
    occ, origin, v = mesh.carve(masks, cams, ks, lo, hi, 96, tol_share=0.2)
    if occ.sum() < 50:
        return None
    room = origin + (np.argwhere(occ) + 0.5) * v
    centre = (room.min(0) + room.max(0)) / 2
    radius = 1.15 * float(np.linalg.norm(room - centre, axis=1).max())
    views = [View(images[i], masks[i], cams[i], ks[i], side) for i in ids]
    look = np.array([v.centre - centre for v in views])
    dist = np.linalg.norm(look, axis=1)
    look /= dist[:, None]
    angle = np.degrees(np.arccos(np.clip(look @ look.T, -1, 1)))
    reach = [(max(d - radius, 0.05 * d), d + radius) for d in dist]
    own = [i for i, v in enumerate(views) if v.witness]  # the others' outlines are loose: what lies behind the item was measured and guessed as part of it
    own = own if len(own) >= min(want, 12) else list(range(len(views)))
    chosen = [own[i] for i in spread(angle[np.ix_(own, own)], want)]
    with ThreadPoolExecutor(max(1, cv2.getNumThreads())) as pool:
        for n, level in enumerate(LEVELS):
            if n == len(LEVELS) - 1:
                _confirm(views, angle, pool)
                settle(views)
                log.info("measured on %.0f %% of the item, nothing near on %.0f %%", 100 * share(views), 100 * bare(views))
                rim = edges(views, lo, hi, reach)
                for i in chosen:
                    views[i].own, views[i].rim = _own(views[i].grey), rim.get(i, views[i].rim)
                if form and bare(views) > OPEN:
                    at = {ids[i]: views[i].points(views[i].known(), 3)[0] for i in range(len(views)) if views[i].depth is not None}
                    for i, found in (form(list(at), centre, radius, {ids[i]: look[i] for i in range(len(ids))}, at, {ids[i]: p for i, p in rim.items()}) or {}).items():
                        views[ids.index(i)].take_form(*found)
                for i in [i for i in chosen if views[i].form is None and views[i].depth is not None]:
                    views[i].carry_on()
            t = time.process_time()
            _round(views, chosen, angle, reach, *level, n, pool, progress)
            log.debug("level %s: %.0f s of processor time", level, time.process_time() - t)
            if progress:
                progress.update((5, 20, 60, 95)[n])
        _confirm(views, angle, pool)
        settle(views)
    for v in views:
        v.grey = None  # done with
    if table:
        to = [v.k @ v.cam[0] @ cams[i][0].T @ np.linalg.inv(ks[i]) for v, i in zip(views, ids)]  # photo -> view: both cameras stand at the same place
        for i, off in lay_aside(views, lambda i: cv2.warpPerspective(images[ids[i]], to[i], (side, side), flags=cv2.INTER_AREA)).items():
            off = cv2.warpPerspective(off, to[i], masks[ids[i]].shape[::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            masks[ids[i]] = np.where(off > 127, 0, masks[ids[i]]).astype(np.uint8)
    return views


def lay_aside(views: list[View], picture=None) -> dict[int, np.ndarray]:
    """What lies flat on the table (at Z = 0) under the item, such as a napkin, paper or a shadow, is taken out of the outlines: {view: 255 where
    something was}. Every photo notes on a map of the table where such a thing sticks out; what three photos note, and is broad on the map, goes.
    picture(view) in colour: then it goes as far as its colour does."""
    seen = [i for i, v in enumerate(views) if v.sure is not None]
    p = np.vstack([np.zeros((0, 3)), *(views[i].points(views[i].known(), 9)[0] for i in seen)])
    if len(p) < 100:
        return {}
    size = float(np.ptp(np.percentile(p, [1, 99], axis=0), axis=0).max())
    side, cell, notes = len(views[0].mask), 0.01 * size, []
    y, x = np.mgrid[:side, :side].astype(np.float32)

    def heights(v):  # made twice: kept for all photos it would take 0.2 GB
        ray = np.stack([(x - v.k[0, 2]) / v.k[0, 0], (y - v.k[1, 2]) / v.k[1, 1], np.ones_like(x)], -1) @ v.cam[0].astype(np.float32)
        known = v.known()
        far = np.where(known | (v.form is None), v.depth, 0 if v.form is None else v.form)
        return ray, far, np.where((v.mask == 255) & (far > 0), v.centre[2] + far * ray[..., 2], np.inf) / size, known

    def out_there(v, low):  # what sticks out from under the item: not the thin floor of a bowl or a plate
        piece = cv2.connectedComponents(low)[1]
        beside = cv2.dilate((v.mask == 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        return np.isin(piece, np.setdiff1d(piece[(low > 0) & beside], 0))

    for v in (views[i] for i in seen):
        ray, far, high, _ = heights(v)
        low = out_there(v, (high < FLAT).astype(np.uint8))
        notes.append(np.unique(np.floor((v.centre[:2] + far[low, None] * ray[low, :2]) / cell).astype(int), axis=0))
    spots, times = np.unique(np.vstack(notes), axis=0, return_counts=True)
    spots = spots[times > SURE]
    if not len(spots):
        return {}
    broad = int(100 * BROAD)
    corner = spots.min(0) - broad
    table = np.zeros(spots.max(0) - corner + broad + 1, np.uint8)
    table[tuple((spots - corner).T)] = 1
    table = cv2.morphologyEx(cv2.morphologyEx(table, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)), cv2.MORPH_OPEN, np.ones((broad, broad), np.uint8))  # not the foot of a wall
    out = {}
    for i in seen:
        ray, _, high, known = heights(views[i])
        down = np.minimum(ray[..., 2:], -1e-3)
        at = np.clip(np.floor((views[i].centre[:2] - views[i].centre[2] * ray[..., :2] / down) / cell - corner), 0, np.array(table.shape) - 1).astype(int)  # the border is empty
        off = ((table[at[..., 0], at[..., 1]] > 0) & (high < np.where(known, 1.5, 2) * FLAT)).astype(np.uint8)  # a form is smeared where the item begins
        out[i] = out_there(views[i], cv2.morphologyEx(off, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))).astype(np.uint8) * 255
    share = float(np.median([(o > 0).sum() / max((views[i].mask == 255).sum(), 1) for i, o in out.items()]))
    log.info("%.1f %% of the outlines is something flat on the table", 100 * share)
    if share > 0.4:  # the item itself is that flat
        return {}
    if picture:
        _same_colour(views, out, picture)
    for i, o in out.items():
        views[i].mask[o > 0] = 0
    return {i: o for i, o in out.items() if o.any()}


def _same_colour(views: list[View], off: dict[int, np.ndarray], picture) -> None:
    """Heights are smeared where a plain thing under the item meets it, its colour is not: each area grows as far as its colour goes. Where that has no
    end (a white napkin under a white plate) it stays as it was."""
    lab = lambda i: cv2.cvtColor(cv2.GaussianBlur(picture(i), (0, 0), 1), cv2.COLOR_BGR2LAB).astype(np.float32)  # noqa: E731
    some = [i for i, o in off.items() if o.any()]
    if not some:
        return
    usual = np.median(np.vstack([lab(i)[off[i] > 0][::7] for i in some]), 0)
    cross, most = np.ones((3, 3), np.uint8), int(0.15 * len(views[0].mask))
    for i in some:
        c = lab(i)
        light = c[..., :1] + 16  # changes from photo to photo and in the item's shadow, the tint in proportion to it does not
        tint = np.linalg.norm((c[..., 1:] - 128) * (usual[0] + 16) / light - (usual[1:] - 128), axis=2) < 15
        spots = c[(off[i] > 0) & tint]
        if len(spots) < 25:
            continue
        same = (tint & (np.abs(c[..., 0] - np.median(spots[:, 0]) + 25) < 65) & (views[i].mask == 255)).astype(np.uint8)
        area, sizes = off[i] // 255, []
        for _ in range(most):
            area, was = area | (cv2.dilate(area, cross) & same), int(area.sum())
            sizes.append(int(area.sum()) - was)
            if not sizes[-1]:
                break
        if sizes[-1] <= 0.1 * max(sizes):
            area = cv2.morphologyEx(area, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
            _, piece, stats, _ = cv2.connectedComponentsWithStats(((views[i].mask == 255) & (area == 0)).astype(np.uint8))
            scraps = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] < 0.05 * stats[1:, cv2.CC_STAT_AREA].max(initial=0))
            scraps = np.intersect1d(scraps[scraps > 0], piece[cv2.dilate(area, cross) > 0])
            off[i] = (area | np.isin(piece, scraps).astype(np.uint8)) * 255


def _around(i: int, among, angle: np.ndarray) -> list[int]:
    """Photos to compare photo i with: near, but not from the same spot, and from different sides."""
    out = []
    for j in sorted(among, key=lambda j: angle[i, j]):
        if angle[i, j] > 8 and all(angle[j, o] > 6 for o in out):
            out.append(j)
    return out[:SOURCES]


def _round(views, chosen, angle, reach, scale: float, sweeps: int, geo: float, n: int, pool, progress) -> None:
    """One level of the search for all chosen photos. geo: how much the other photos' distances count."""
    side = len(views[0].grey)
    s = int(side * scale)
    small = lambda a, how: a if len(a) == s else cv2.resize(a, (s, s), interpolation=how)
    grey = [np.ascontiguousarray(small(v.grey, cv2.INTER_AREA)) for v in views]
    k = [mesh.scaled_k(v.k, s / side) for v in views]
    others = {i: _around(i, chosen if geo else range(len(views)), angle) for i in chosen}
    before = [v.depth for v in views]  # all compare with the last round, whichever is done first
    jobs = [(i, _pack([_between(views[i], views[j], k[i], k[j]) for j in others[i]]), _pack([_between(views[j], views[i], k[j], k[i]) for j in others[i]]))
            for i in chosen if others[i]]  # matrix work in this thread only (OpenBLAS)

    def one(job):
        i, (a, b), (a2, b2) = job
        view = views[i]
        with power.Chunk(progress):
            on = ((small((view.mask == 255).astype(np.uint8) * 255, cv2.INTER_AREA) > 100) * 255).astype(np.uint8)
            start = view.depth if view.form is None else np.where(view.known() | (view.form <= 0), view.depth, view.form)
            d = np.zeros((s, s), np.float32) if start is None else np.array(small(start, cv2.INTER_NEAREST), np.float32, order="C")
            nrm = np.zeros((s, s, 3), np.float32) if start is None else np.array(small(view.normal, cv2.INTER_NEAREST), np.float32, order="C")
            f = np.array([k[i][0, 0], k[i][1, 1], k[i][0, 2], k[i][1, 2]], np.float32)
            cost, match = np.empty((2, s, s), np.float32)
            known = native.ptrs([before[j] for j in others[i]], np.float32) if geo else None
            assert all(len(x) == s for x in (on, d, nrm, *(before[j] for j in others[i] if geo), *(grey[j] for j in others[i])))  # C++ checks no sizes
            native.lib().pm_depth(s, native.ptr(grey[i]), native.ptr(on), native.ptr(f), len(others[i]), native.ptrs([grey[j] for j in others[i]], np.uint8),
                                  native.ptr(a), native.ptr(b), known, native.ptr(a2), native.ptr(b2), native.ptr(view.form), c_float(1.0), c_float(geo),
                                  c_float(reach[i][0]), c_float(reach[i][1]), sweeps, (len(others[i]) + 1) // 2, 10 * i + n + 1,
                                  native.ptr(d), native.ptr(nrm), native.ptr(cost), native.ptr(match))
        return i, d, nrm, match

    for i, *found in list(pool.map(one, jobs)):
        views[i].depth, views[i].normal, views[i].match = found


def _confirm(views, angle, pool) -> None:
    """Count for every depth how many of the photos around it measured the same spot."""
    chosen, side = [i for i, v in enumerate(views) if v.depth is not None], len(views[0].grey)
    near = {i: sorted((j for j in chosen if j != i), key=lambda j: angle[i, j])[:8] for i in chosen}
    jobs = []
    for i in chosen:
        rel = [(views[j].cam[0] @ views[i].cam[0].T, views[j]) for j in near[i]]
        jobs.append((i, _pack([(w.k @ r @ np.linalg.inv(views[i].k), w.k @ (w.cam[1] - r @ views[i].cam[1])) for r, w in rel])))

    def check(job):
        i, (a, b) = job
        sure = np.zeros((side, side), np.uint8)
        native.lib().confirm(side, native.ptr(views[i].depth), len(near[i]), native.ptrs([views[j].depth for j in near[i]], np.float32), native.ptr(a),
                             native.ptr(b), c_float(SAME), native.ptr(sure))
        return i, np.where(views[i].mask == 255, sure, 0).astype(np.uint8)

    for i, sure in pool.map(check, jobs):
        views[i].sure = sure


def share(views: list[View]) -> float:
    """How much of the item's picture is measured (middle photo)."""
    return float(np.median([v.known().sum() / max((v.mask == 255).sum(), 1) for v in views if v.sure is not None]))


def bare(views: list[View]) -> float:
    """How much of the item's picture has hardly anything measured around it (middle photo)."""
    out = []
    for v in views:
        if v.sure is not None:
            size = (2 * int(0.04 * len(v.mask)) + 1,) * 2
            item = (v.mask == 255).astype(np.float32)
            near = cv2.blur(v.known().astype(np.float32), size) / np.maximum(cv2.blur(item, size), 1e-6)
            out.append((near[item > 0] < 0.2).mean() if item.any() else 1)
    return float(np.median(out))


def settle(views: list[View]) -> None:
    """An outline can lack a part of the item, or hold some of the chair it stands on. Every measured spot goes by most of the photos that
    see it, and all outlines are corrected where measured spots say otherwise."""
    found = [v.points((v.sure > SURE) & (v.match < 0.5 * sum(MATCH)) & (v.mask != 0), 23) for v in views if v.sure is not None]
    p, facing = (np.concatenate(a) for a in zip(*found))
    if sum(v.witness for v in views) < 5 or not len(p):
        return
    n = len(views[0].mask) // 4
    yes, no, seen = np.zeros(len(p)), np.zeros(len(p)), []
    for v in views:
        uv, z = mesh.project(p, *v.cam, v.k)
        to = v.centre - p
        cell = np.floor((uv + 0.5) / 4).astype(int)
        at = np.flatnonzero((z > 0) & ((cell >= 0) & (cell < n)).all(1))
        near = np.full((n, n), np.inf, np.float32)
        np.minimum.at(near, (cell[at, 1], cell[at, 0]), z[at].astype(np.float32))
        near = cv2.erode(near, np.ones((3, 3), np.uint8))
        at = at[(z[at] < 1.01 * near[cell[at, 1], cell[at, 0]]) & ((to[at] * facing[at]).sum(1) > 0.2 * np.linalg.norm(to[at], axis=1))]
        seen.append((at, cell[at]))
        if v.witness:
            says = v.mask[np.clip(4 * cell[at, 1] + 2, 0, len(v.mask) - 1), np.clip(4 * cell[at, 0] + 2, 0, len(v.mask) - 1)]
            yes[at] += says == 255
            no[at] += says == 0
    sure, item = yes + no >= 3, yes >= no
    for v, (at, cell) in zip(views, seen):
        vote = np.zeros((n, n), np.float32)
        ok = sure[at]
        np.add.at(vote, (cell[ok, 1], cell[ok, 0]), np.where(item[at[ok]], 1, -1))
        vote = cv2.resize(cv2.blur(np.sign(vote), (3, 3)), v.mask.shape[::-1], interpolation=cv2.INTER_LINEAR)
        for wrong, right in (((v.mask == 0) & (vote > 0.4), 255), ((v.mask == 255) & (vote < -0.4), 0)):
            v.mask[cv2.morphologyEx(wrong.astype(np.uint8), cv2.MORPH_OPEN, np.ones((9, 9), np.uint8)) > 0] = right  # a part, not the edge: spots are 4 pixels wide here


def edges(views: list[View], lo, hi, reach) -> dict[int, np.ndarray]:
    """{view: spots it sees that are on the item's surface for sure, although nothing can be matched there}. The outline in a photo is where its
    rays just touch the item, and the block that all outlines leave says how far away that is. Photos from the side see these spots full on."""
    witness = [v for v in views if v.witness]
    if len(witness) < 5:
        return {}
    hull, origin, size = mesh.carve([v.mask for v in witness], [v.cam for v in witness], [v.k for v in witness], lo, hi, 128, tol_share=0.1)
    if not hull.any():
        return {}
    fat = np.pad(cv2.dilate(hull.astype(np.uint8).reshape(len(hull), -1), np.ones((3, 1), np.uint8)).reshape(hull.shape) > 0, 1)
    room = 0.3 * float((hi - lo).max())
    p, facing = [], []
    for v, (near, far) in zip(views, reach):
        if not v.witness:
            continue
        m = cv2.GaussianBlur((v.mask == 255).astype(np.float32), (0, 0), 3)
        gy, gx = np.gradient(m)
        ys, xs = np.nonzero((v.mask == 255) & (cv2.erode(v.mask, np.ones((3, 3), np.uint8)) == 0))  # next to background, not to the photo's edge
        ys, xs = ys[::4], xs[::4]
        ray = np.column_stack([(xs - v.k[0, 2]) / v.k[0, 0], (ys - v.k[1, 2]) / v.k[1, 1], np.ones(len(xs))])
        out = np.column_stack([-gx[ys, xs], -gy[ys, xs], np.zeros(len(xs))])
        out -= ray * ((out * ray).sum(1) / (ray * ray).sum(1))[:, None]
        z = np.linspace(near, far, 256)
        q = ((ray[:, None] * z[:, None] - v.cam[1]) @ v.cam[0] - origin) / size + 1
        cell = np.clip(np.floor(q).astype(int), 0, np.array(fat.shape) - 1)
        inside = fat[tuple(np.moveaxis(cell, -1, 0))]
        first, last = inside.argmax(1), 255 - inside[:, ::-1].argmax(1)
        ok = inside.any(1) & (inside.sum(1) == last - first + 1) & (z[last] - z[first] < room)
        middle = (z[first] + z[last]) / 2
        p.append((ray[ok] * middle[ok, None] - v.cam[1]) @ v.cam[0])
        facing.append(out[ok] / np.maximum(np.linalg.norm(out[ok], axis=1), 1e-9)[:, None] @ v.cam[0])
    p, facing = np.concatenate(p), np.concatenate(facing)
    skin = origin + (np.argwhere(hull) + 0.5) * size
    found = {}
    for i, v in enumerate(views):
        s = 2 / (size * v.k[0, 0] / np.median(mesh.project(skin[::50], *v.cam, v.k)[1]))  # 2 pixels per voxel
        n = int(len(v.mask) * min(s, 1)) + 1
        near = np.full((n, n), np.inf, np.float32)
        uv, z = mesh.project(skin, *v.cam, v.k)
        c = np.clip((uv * min(s, 1)).astype(int), 0, n - 1)
        np.minimum.at(near, (c[:, 1], c[:, 0]), z.astype(np.float32))
        near = cv2.erode(near, np.ones((3, 3), np.uint8))
        uv, z = mesh.project(p, *v.cam, v.k)
        c = np.clip((uv * min(s, 1)).astype(int), 0, n - 1)
        to = v.centre - p
        found[i] = p[(z < near[c[:, 1], c[:, 0]] + 3 * size) & ((to * facing).sum(1) > 0.5 * np.linalg.norm(to, axis=1))]
    return found


def bottom(views: list[View], turn: np.ndarray, v: float) -> float:
    """Height at which the item ends, for an item on something that was not recognised as a table. First the lowest measured spot of its
    walls (the floor of a hollow, such as a bowl's, is only just above it). The last bit is often too dark to measure, but the outlines
    show it: in a photo from low down, the item's lowest edge is where its foot ends. Not that of a plate, whose rim hides its foot."""
    p, up = [], []
    for w in views:
        if w.sure is not None:
            q, n = w.points(w.known() & (w.sure > SURE), 5)
            cell = np.unique(np.floor(q / (2 * v)).astype(int), axis=0, return_index=True)[1]  # by area, not by how often it was photographed
            p.append(q[cell] @ turn.T)
            up.append(n[cell] @ turn[2])
    p, up = np.concatenate(p), np.concatenate(up)
    wall, flat = p[up < 0.5], p[up >= 0.5]
    if len(wall) < 200:
        return float(np.percentile(p[:, 2], 1) - 2 * v)
    least = np.percentile(wall[:, 2], 0.5)
    low = min(least, np.percentile(flat[:, 2], 1) - 2 * v if len(flat) > 200 else np.inf)
    height = np.percentile(p[:, 2], 99.5) - low
    centre = np.median(p, 0)
    size = np.ptp(np.percentile(p, [1, 99], axis=0), axis=0).max()
    found = []  # per photo: how steeply it looks down along the item's lowest edge; how high that line is at the item's middle; the wall above that edge
    for w in [w for w in views if w.witness]:
        edge = np.vstack([c[:, 0] for c in cv2.findContours((w.mask == 255).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]])
        ray = np.column_stack([edge, np.ones(len(edge))]) @ np.linalg.inv(w.k).T @ w.cam[0] @ turn.T
        dips = -ray[:, 2] / np.linalg.norm(ray[:, :2], axis=1)
        dip, (x, y) = dips.max(), edge[dips.argmax()]
        if dip <= 0 or (w.mask[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4] == UNKNOWN).any():
            continue  # the photo ends there, not the item
        eye = turn @ w.centre
        to = (eye - centre)[:2] / np.linalg.norm((eye - centre)[:2])
        line = eye[2] - (eye - centre)[:2] @ to * dip
        reach = (p - centre)[:, :2] @ to  # how far each spot reaches towards this camera
        if np.percentile(p[:, 2] - reach * dip, 0.2) - line < BARELY * size * np.hypot(1, dip):
            found.append((dip, None, None))  # something measured, such as a rim, is that edge
            continue
        near = (up < 0.5) & (reach > 0.5 * np.linalg.norm((p - centre)[:, :2], axis=1))
        a, b = (near & (p[:, 2] >= least + f * height) & (p[:, 2] < least + g * height) for f, g in ((-1, 0.1), (0.1, 0.3)))
        known = min(a.sum(), b.sum()) >= 20 and least - low < 0.1 * height
        (r0, z0), (r1, z1) = ((np.percentile(reach[k], 95), np.median(p[k, 2])) if known else (0, 0) for k in (a, b))
        found.append((dip, line, (r0, z0, (r1 - r0) / max(z1 - z0, 1e-9)) if known else None))
    if len(found) >= 8:
        slope = np.median([f[2][2] for f in found if f[2]] or [0])  # a bowl gets narrower towards its foot. Of all photos: a few show a handle there
        ends = []
        for dip, line, side in sorted(found, key=lambda f: f[0])[:max(5, len(found) // 4)]:  # the lowest photos: least depends on the foot's width
            if line is None:
                ends.append(low)
            elif side is None:  # not known how far the foot reaches: the middle of what can be
                ends.append((low + min(line, low)) / 2)
            else:  # where the wall, going on as it does, meets the line
                s = np.clip(slope, 0, 0.7 / dip)
                ends.append((line + dip * (side[0] - s * side[1])) / (1 - dip * s))
        shown = float(np.median(ends))
        log.info("the item ends %.1f %% of its height below its lowest measured spot, by the outlines", 100 * (low - shown) / height)
        low = np.clip(shown, low - 0.3 * height, low)
    return float(low)


def _within(views: list[View], p: np.ndarray, cut: float = CUT) -> np.ndarray:
    """Which of the spots p lie inside the outlines (of all but a share `cut` of the photos)."""
    past, known = np.zeros((2, len(p)))
    for w in [w for w in views if w.witness]:
        uv, z = mesh.project(p, *w.cam, w.k)
        cell = np.floor(uv + 0.5).astype(int)
        here = (z > 0) & ((cell >= 0) & (cell < len(w.mask))).all(1)
        says = np.zeros(len(p), np.uint8)
        says[here] = w.mask[cell[here, 1], cell[here, 0]]
        past += says == 0
        known += says != UNKNOWN
    return past <= cut * known


def fasten(w: View, tol: float) -> None:
    """Shift the form of a photo onto what is known, and carry the shift on smoothly over the spots in between: the measured spots count by how
    much of their detail is their own, and so do the spots that other photos' outlines touch, but not near this photo's own outline, where forms are
    worst. What is farther from the form than tol is another surface. blind: what comes out where the spots around are not used: how good a guess is."""
    side, n = len(w.form), 120
    ok = w.known() & (w.form > 0) & (np.abs(w.depth - w.form) < 2 * tol)
    weight = np.where(ok, w.own**2, 0).astype(np.float32)
    shift = np.where(ok, np.log(np.maximum(w.depth, 1e-9) / np.maximum(w.form, 1e-9)), 0).astype(np.float32)
    small = lambda a: cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)
    weight, pull = small(weight), small(weight * shift)
    uv, z = mesh.project(w.rim, *w.cam, w.k)
    inner = cv2.erode(w.mask, np.ones((2 * (side // 50) + 1,) * 2, np.uint8)) == 255
    x, y = np.clip(np.round(uv).astype(int), 0, side - 1).T
    ok = inner[y, x] & (w.form[y, x] > 0) & (np.abs(z - w.form[y, x]) < tol)
    x, y, z = x[ok], y[ok], z[ok]
    touch, by = np.zeros((2, n, n), np.float32)
    np.add.at(touch, (y * n // side, x * n // side), 1)
    np.add.at(by, (y * n // side, x * n // side), np.log(z / w.form[y, x]))
    weight += 0.3 * np.minimum(touch, 1)
    pull += 0.3 * by / np.maximum(touch, 1)
    item = cv2.dilate(small(((w.mask == 255) & (w.form > 0)).astype(np.float32)), np.ones((5, 5), np.uint8)) > 0

    def moved(use):
        shift = np.zeros((n, n), np.float32)
        shift[item] = _sheet(30 * (weight * use)[item], 30 * (pull * use)[item], item)
        return (w.form * np.exp(cv2.resize(shift, (side, side), interpolation=cv2.INTER_LINEAR))).astype(np.float32)

    y, x = np.mgrid[:n, :n] * 4 // n
    odd = (x + y) % 2
    w.blind = np.where(cv2.resize(odd.astype(np.uint8), (side, side), interpolation=cv2.INTER_NEAREST) > 0, moved(1 - odd), moved(odd))
    w.form = moved(1)


def _sheet(weight: np.ndarray, pull: np.ndarray, item: np.ndarray) -> np.ndarray:
    """The smoothest sheet over the cells of `item` that stays near pull / weight where there is a weight (against 1 between neighbours)."""
    at = np.full(item.shape, -1)
    at[item] = np.arange(len(weight))
    pairs = np.hstack([np.stack([a, b])[:, (a >= 0) & (b >= 0)] for a, b in ((at[:, :-1], at[:, 1:]), (at[:-1], at[1:]))])
    link = coo_matrix((np.ones(pairs.shape[1]), pairs), (len(weight),) * 2).tocsr()
    link += link.T
    return spsolve((diags(np.asarray(link.sum(1)).ravel() + weight + 1e-6) - link).tocsc(), pull)


def _square_on(w: View, d: np.ndarray) -> np.ndarray:
    """How squarely the photo looks at a surface with the depths d: 1 straight at it, 0 along it."""
    gy, gx = np.gradient(d)
    y, x = np.mgrid[: len(d), : len(d)]
    x, y, a, b = (x - w.k[0, 2]) / w.k[0, 0], (y - w.k[1, 2]) / w.k[1, 1], gx * w.k[0, 0], gy * w.k[1, 1]
    return d / np.maximum(np.sqrt((a * a + b * b + (d + a * x + b * y) ** 2) * (x * x + y * y + 1)), 1e-9)


def _map(p, w: View, n: int, how=np.maximum, none: float = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(how far the farthest of the spots p is in each of the n x n cells of a photo, which of them are in the photo, their cells, how far they are)."""
    uv, z = mesh.project(p, *w.cam, w.k)
    cell = np.floor((uv + 0.5) * n / len(w.mask)).astype(int)
    on = np.flatnonzero((z > 0) & ((cell >= 0) & (cell < n)).all(1))
    cell, z = cell[on, 1] * n + cell[on, 0], z[on].astype(np.float32)
    out = np.full(n * n, none, np.float32)
    how.at(out, cell, z)
    return out.reshape(n, n), on, cell, z


def hold_back(views: list[View], lo, hi) -> None:
    """What a photo shows lies in front of the item's far side. The outlines tell where that is, so no guess lies behind it, or closer to it than
    a guess can be told: else the inside of a thin wall was guessed behind its outside, and there was a hole. Where photos see that far side from
    outside, it is a wall, and the spots measured on its inside tell how thick it is. If that says better where they are than the AI form does, then
    guesses near a wall go by it: the inside of a plain bowl was guessed 3 % too shallow. What lies farther in front of the wall is the food in it."""
    says, guessed = [w for w in views if w.witness], [w for w in views if w.form is not None]
    if len(says) < 5 or not guessed:
        return
    occ, lo, v = mesh.carve([w.mask for w in says], [w.cam for w in says], [w.k for w in says], lo, hi, 128, tol_share=CUT)
    size, n, block, cross = float((hi - lo).max()), len(views[0].mask) // 4, np.pad(occ, 1), np.ones((3, 3), np.uint8)
    deep = distance_transform_edt(block) * v / size
    skin = lambda on: np.argwhere(on & ~binary_erosion(on))  # noqa: E731
    full = lambda a: cv2.resize(np.float32(a), guessed[0].form.shape[::-1], interpolation=cv2.INTER_LINEAR)  # noqa: E731
    closed = lambda a: cv2.morphologyEx(a, cv2.MORPH_CLOSE, cross)  # noqa: E731
    even = lambda a: np.where(a > 0, cv2.bilateralFilter(a, 5, 0.015 * size, 1.5), 0)  # noqa: E731 without the steps of the grid
    at = skin(block)
    p = lo + (at - 0.5) * v
    out = -np.stack(np.gradient(gaussian_filter(block.astype(np.float32), 2)), -1)[tuple(at.T)]
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-9
    seen = np.zeros(len(p))
    for w in says:
        near, on, cell, z = _map(p, w, n, np.minimum, 1e9)
        to = w.centre - p[on]
        seen[on] += (z < cv2.erode(near, cross).ravel()[cell] + 2 * v) & ((to * out[on]).sum(1) > 0.1 * np.linalg.norm(to, axis=1))
    sides, thick, wrong = [], [], []
    for w in guessed:
        (far, on, cell, z), near = _map(p, w, n), _map(p, w, n, np.minimum, 1e9)[0]
        last = z > far.ravel()[cell] - v
        wall, across = np.zeros(n * n, np.uint8), np.ones(n * n, np.float32)
        wall[cell[last & (seen[on] >= 2)]] = 1
        far = closed(far)
        wall = closed(wall.reshape(n, n)) & (far - near > 0.08 * size)
        sides.append((np.where(near < 1e9, (near + far) / 2, 0).astype(np.float32), wall))
        if w.sure is None:
            continue
        far, to = full(even(far)), p[on[last]] - w.centre
        across[cell[last]] = np.clip((to * out[on[last]]).sum(1) / np.linalg.norm(to, axis=1), 0.2, 1)  # straight through the wall, not along the line of sight
        across = full(cv2.GaussianBlur(across.reshape(n, n), (0, 0), 1.5)) / size
        inner = cv2.erode(w.mask, np.ones((2 * (len(w.mask) // 40) + 1,) * 2, np.uint8)) == 255
        ok = inner & w.known() & (w.own > 0.6) & (w.blind > 0) & (full(wall) == 1) & (far - w.blind < WALL[1] * size) & (np.abs(far - w.depth - 0.05 * size) < 0.07 * size)
        thick.append(((far - w.depth) * across)[ok])
        wrong.append(((w.blind - w.depth) * across)[ok])
    thick, wrong, trust, wide = np.concatenate(thick), np.concatenate(wrong), 0.0, 0.02
    if len(thick) >= 100:
        a, b = (np.ptp(np.percentile(x, [16, 84])) ** 4 for x in (wrong, thick))
        trust, wide = a / (a + b), np.clip(np.median(thick), 0.01, 0.03)
    log.info("%d spots on the inside of walls: %.0f %% goes by the walls, %.1f %% of the size thick", len(thick), 100 * trust, 100 * wide)
    edge, inside = (lo + (skin(deep > x) - 0.5) * v for x in (VAGUE / 2, wide))
    for w, (middle, wall) in zip(guessed, sides):
        far = closed(_map(edge, w, n)[0])
        far = full(even(np.where(far > 0, far, middle)))  # a handle is thinner than that: at least not behind its middle
        form = np.where(far > 0, np.minimum(w.form, far), w.form)
        if trust > 0.1:
            far = closed(_map(inside, w, n)[0])
            off = full(even(far)) - form
            near = np.clip((WALL[1] - off / size) / (WALL[1] - WALL[0]), 0, 1)
            form = np.where((full(far > 0) == 1) & (form > 0), form + full(cv2.GaussianBlur(np.float32(wall), (0, 0), 2)) * trust * near * near * (3 - 2 * near) * off, form)
        w.form = form.astype(np.float32)


def solid(views: list[View], n_long: int, floor: float | None = None, progress=None) -> tuple[np.ndarray, np.ndarray, float]:
    """(0..1 per voxel, 1 = item; corner; voxel size). floor: the table's height, if it is known."""
    seen = [v.points(v.known() & (v.sure > SURE), 7)[0] for v in views if v.sure is not None]
    for v in views:
        if v.form is not None:
            measured, v.depth = v.depth, v.form
            seen.append(v.points((v.mask == 255) & (v.form > 0), 7)[0])
            v.depth = measured
    seen = np.vstack(seen)
    inside = _within(views, seen)  # a few guesses far off on the table made the box four times too large, and the grid that much too coarse
    lo, hi = np.percentile(seen[inside] if inside.mean() > 0.3 else seen, [0.3, 99.7], axis=0)
    pad = 0.06 * float((hi - lo).max())
    lo, hi = lo - pad, hi + pad
    if floor is not None:
        lo[2] = floor  # not higher: a foot too dark to measure was cut off
    v = float((hi - lo).max()) / n_long
    for w in [w for w in views if w.form is not None]:
        fasten(w, 2 * VAGUE * n_long * v)
    hold_back(views, lo, hi)
    dims = np.ceil((hi - lo) / v).astype(int)
    side = views[0].mask.shape[0]
    depth, weight = [], []
    for w in views:
        if w.sure is None:
            depth.append(None), weight.append(None)
            continue
        ok = w.firm()
        form = np.zeros_like(w.depth) if w.form is None else w.form
        depth.append(np.where(ok, w.depth, form))
        fits = np.clip((MATCH[1] - w.match) / (MATCH[1] - MATCH[0]), 0, 1)
        # along a surface a form falls away behind it: counted in full, that made round items thinner
        weight.append(np.where(ok, np.minimum(w.sure, 4) / 4 * fits, np.where((form > 0) & (w.mask == 255), -GUESS * _square_on(w, form), 0)).astype(np.float32))
    no_vote = np.full_like(views[0].mask, UNKNOWN)
    d, wt, m = native.ptrs(depth, np.float32), native.ptrs(weight, np.float32), native.ptrs([w.mask if w.witness else no_vote for w in views], np.uint8)
    out, lib = np.empty(dims, np.float32), native.lib()

    def grid(v, dims):
        """One layer of a grid with cells of size v: the photos' votes."""
        p = np.ascontiguousarray(np.array([np.column_stack([w.k @ w.cam[0] * v, w.k @ (w.cam[0] @ (lo + 0.5 * v) + w.cam[1])]) for w in views]), np.float32)

        def layer(z):
            with power.Chunk(progress):
                o, inside = np.empty((3, dims[0], dims[1]), np.float32), np.empty(dims[:2], np.uint8)
                lib.fuse_layer(int(dims[0]), int(dims[1]), int(z), len(views), side, native.ptr(p), d, wt, m, c_float(3 * v), c_float(max(3 * v, VAGUE * n_long * v)),
                               c_float(CUT), *[native.ptr(a) for a in (*o, inside)])
                return *o, inside
        return layer

    layer = grid(v, dims)
    layers: dict = {}  # a few at a time: all of them would take 0.5 GB
    with ThreadPoolExecutor(max(1, cv2.getNumThreads())) as pool:
        big = 3 * v
        rings = _rings(*(np.stack(a, -1) for a in list(zip(*pool.map(grid(big, dims // 3), range(dims[2] // 3))))[::3]))
        for z in range(0, dims[2], AT_ONCE):
            low, high = max(z - REACH, 0), min(z + AT_ONCE + REACH, dims[2])
            layers = {n: a for n, a in layers.items() if n >= low}
            new = range(max(layers, default=low - 1) + 1, high)
            layers |= zip(new, pool.map(layer, new))
            field, sure, measured, hull = (np.stack([layers[n][k] for n in range(low, high)], -1) for k in range(4))
            if rings is not None:
                (mx, my), air = rings
                x, y, h = ((np.arange(a, b, dtype=np.float32) + 0.5) / 3 - 0.5 for a, b in ((0, dims[0]), (0, dims[1]), (low, high)))
                away = np.hypot(x[:, None] - mx, y - my)
                for n, at in enumerate(h):
                    hull[..., n][(hull[..., n] == UNSEEN) & (map_coordinates(air, [np.full_like(away, at), away], order=1, mode="nearest") > 0.5)] = 0
            hull[hull == UNSEEN] = 255
            out[:, :, z:z + AT_ONCE] = _smooth(field, sure, measured, hull)[:, :, z - low:z - low + AT_ONCE]
            if progress:
                progress.update(100 * high / dims[2])
    if any(w.form is not None for w in views):
        for _ in range(3):  # what closes one line of sight can leave the next one just open
            if not _close(views, out, lo, v):
                break
    _skins(views, out, lo, v)
    return out, lo, v


def _rings(field, hull) -> tuple[np.ndarray, np.ndarray] | None:
    """For an item that is round from above, a bowl, a cup or a plate: (its middle, (height, distance from it) -> 1 where there is air all round). Photos from low
    down on one side show how it narrows towards its foot, on the other sides no photo can tell: it was as wide there as its rim. None: it is not round."""
    top = (hull > 0).any(2)
    edge = np.argwhere(top & ~binary_erosion(top)).astype(float)
    if len(edge) < 20:
        return None
    on = edge
    for _ in range(10):
        a, b, c = np.linalg.lstsq(np.column_stack([2 * on, np.ones(len(on))]), (on**2).sum(1), rcond=None)[0]
        r = np.sqrt(max(c + a * a + b * b, 1e-9))
        off = np.abs(np.hypot(*(edge - (a, b)).T) - r)
        on = edge[off <= max(np.percentile(off, 80), 1)]
    if (off < 0.04 * r).mean() < ROUND:
        return None
    away = np.hypot(*(np.indices(top.shape) - np.array([a, b])[:, None, None]))
    ring, n = np.round(away).astype(int).ravel(), int(away.max()) + 2
    count = lambda x: np.stack([np.bincount(ring, layer.ravel(), n) for layer in np.moveaxis(x, 2, 0)])  # noqa: E731 per height and ring
    air, item, whole = count((hull == 0) | (field > 0.3)), count((hull == 255) & (field < 0)), np.bincount(ring, minlength=n)
    high = np.flatnonzero((count(hull > 0) > 0.5 * whole)[:, max(int(0.95 * r) - 1, 0)])  # where it is as wide as its rim: above that is what lies in it
    free = (air > item) & (air > TOLD * whole) | (whole == 0)
    free = np.logical_and.accumulate(free[:, ::-1], 1)[:, ::-1]  # air comes in from outside: no bubbles in the food
    free[(high.max() if len(high) else 0):] = False
    return np.array([a, b]), free.astype(np.float32)


def shut_foot(views: list[View], field: np.ndarray, lo, v: float, turn: np.ndarray, floor: float) -> None:
    """Where the inside of a thin plate reaches down to its foot (at the height `floor` once turned upright), the flat cut there would leave a hole:
    two layers above the cut and some below it are filled, unless the photos see through."""
    x, y, z = ((turn[2, i] * (lo[i] + (np.arange(n) + 0.5) * v)).astype(np.float32) for i, n in enumerate(field.shape))
    high, up = x[:, None, None] + y[:, None] + z - floor, int(np.abs(turn[2]).argmax())
    foot = ((high > 0) & (high < 2 * v) & (field > 0.5)).any(up)
    at = np.argwhere(np.expand_dims(binary_fill_holes(foot) & ~foot, up) & (np.abs(high) < 2 * v))
    field[tuple(at[_within(views, lo + (at + 0.5) * v)].T)] = 1


def _holes(shown: np.ndarray, first: np.ndarray, reach: float) -> np.ndarray:
    """Where a photo measured a surface (distance `shown`, 0: nothing), but the first solid thing in the line of sight (`first`) lies more than `reach` behind it,
    with the wall all around: at the rim of a bowl the next thing is the far side, and that is no hole."""
    behind = (shown > 0) & (first > shown + reach)
    piece, near = cv2.connectedComponents(behind.astype(np.uint8))[1], np.ones((3, 3), np.uint8)
    around = np.where(behind, 0, cv2.dilate(piece.astype(np.float32), near)).astype(int)
    loose = first > cv2.dilate(np.where(behind, shown, 0), near) + reach
    count = np.bincount(around.ravel(), minlength=piece.max() + 1)
    return behind & (np.bincount(around.ravel(), loose.ravel(), len(count)) < 0.1 * count)[piece]


def _close(views: list[View], field: np.ndarray, lo, v: float) -> bool:
    """Where a photo shows the item, something solid is in the line of sight, and where it measured a surface, that is where it is: through a hole
    in a bowl's side the line still meets the far side. A thin wall can be air from both sides: then it is where the line comes closest to solid,
    and all around there the field is raised by what is missing. Lines without any sign of a wall stay open: there the photos measured
    something behind. False: nothing to close."""
    n, reach = len(views[0].mask) // 2, BARELY * max(field.shape) * v
    likely = gaussian_filter(field, mesh.SOFT)  # as the surface will be made from it: single solid cells are no wall
    solid, maybe = likely > 0.5, (likely > 0.1) & (likely <= 0.5)
    wall, thin = ((lo + (np.argwhere(a) + 0.5) * v).astype(np.float32) for a in (solid & ~binary_erosion(solid), maybe))
    has, lacks = likely[maybe], np.zeros((2, len(thin)), np.float32)  # what each spot lacks by the outlines, and by the measured surfaces
    del likely

    def cells(p, w):
        uv, z = mesh.project(p, *w.cam, w.k)
        c = np.floor((uv + 0.5) / 2).astype(np.int32)
        ok = np.flatnonzero((z > 0) & ((c >= 0) & (c < n)).all(1))
        return ok, c[ok, 1] * n + c[ok, 0], z[ok]

    for w in [w for w in views if w.witness]:
        hit, first = np.zeros(n * n, np.uint8), np.full(n * n, np.inf, np.float32)
        _, c, z = cells(wall, w)
        hit[c] = 1
        np.minimum.at(first, c, z.astype(np.float32))
        hit = cv2.morphologyEx(hit.reshape(n, n), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        item = (w.mask[::2, ::2] == 255).astype(np.uint8)
        piece = cv2.connectedComponents(1 - hit, connectivity=4)[1]
        hole = (hit == 0) & ~np.isin(piece, piece[(item == 0) & (hit == 0)])  # all around it is the item: a hole of any size, not a slit at its edge
        slit = cv2.erode(item, np.ones((5, 5), np.uint8)) & (1 - cv2.morphologyEx(hit, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)))
        gap = cv2.dilate(cv2.morphologyEx(slit, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)) | hole.astype(np.uint8), np.ones((3, 3), np.uint8)).ravel() > 0
        shown = np.zeros((n, n), np.float32) if w.sure is None else np.where(w.firm(), w.depth, 0)[::2, ::2].astype(np.float32)
        behind = _holes(shown, cv2.erode(first.reshape(n, n), np.ones((3, 3), np.uint8)), reach).ravel()
        shown = shown.ravel()
        if gap.any() or behind.any():
            ok, c, z = cells(thin, w)
            for lack, on in zip(lacks, (gap[c], behind[c] & (np.abs(z - shown[c]) < reach))):
                spot, line, most = ok[on], c[on], np.zeros(n * n, np.float32)
                np.maximum.at(most, line, has[spot])
                lack[spot] = np.maximum(lack[spot], np.where(has[spot] > most[line] - 0.05, 0.6 - most[line], 0))
    for lack, cut in zip(lacks, (0.03, CUT)):  # the gap under a handle: only the few photos that look through it tell. Nobody measures a surface there
        at = np.flatnonzero(lack)
        lack[at] *= _within(views, thin[at], cut)
    lacks = lacks.max(0)
    if not lacks.any():
        return False
    more = np.zeros_like(field)
    more[maybe] = lacks
    near = gaussian_filter((more > 0).astype(np.float32), 1.5, truncate=3)
    more = gaussian_filter(more, 1.5, truncate=3) / np.maximum(near, 1e-6)
    field += more * np.clip(4 * near, 0, 1) * (field > 0.05)
    return True


def _skins(views: list[View], field: np.ndarray, lo, v: float) -> None:
    """Close the small holes that go right through a wall: its two sides are guessed from different photos, and where it is thin they can miss each
    other. Every place that a ball of the size HOLE cannot get into is filled up, and emptied again but for a skin over each hole."""
    likely = gaussian_filter(field, mesh.SOFT)  # as the surface will be made from it
    on = likely > 0.5
    r = HOLE / 2 * max(on.shape) / 2  # half the resolution is enough for this
    k = int(r) + 2
    # one cell more than the ball leaves empty: through a hole with thin edges it reaches from both sides
    full = distance_transform_edt(distance_transform_edt(np.pad(~block_reduce(on, 2, np.max), k, constant_values=True)) <= r)[(slice(k, -k),) * 3] > r - 1
    state = np.zeros(np.add(on.shape, 2), np.uint8)
    state[1:-1, 1:-1, 1:-1] = on.astype(np.uint8) + (on | full.repeat(2, 0).repeat(2, 1).repeat(2, 2)[tuple(map(slice, on.shape))])
    likely = np.pad(likely, 1)
    native.lib().skin(*state.shape, native.ptr(likely), native.ptr(state))
    skin, cube = state[1:-1, 1:-1, 1:-1] == 1, np.ones((3, 3, 3), bool)
    at = np.argwhere(skin)
    if not len(at):
        return
    part = label(skin, cube)[0][skin]
    count = np.bincount(part)
    shut = (np.bincount(part, _within(views, lo + (at + 0.5) * v)) > 0.5 * count) | (count < (SPECK * max(on.shape)) ** 2)
    shut[0] = False  # not a part
    skin[skin] = shut[part]
    log.info("%d holes in walls closed, %d left: photos look through them", shut.sum(), len(shut) - 1 - shut.sum())
    field[binary_dilation(skin, cube)] = 1


def _smooth(field, sure, measured, hull) -> np.ndarray:
    """Fine where it was measured, smoother where it was not."""
    wide, wide_sure = gaussian_filter(field, 2.5, truncate=2.5), gaussian_filter(sure, 2.5, truncate=2.5)
    wide /= wide_sure
    for a in (field, sure, measured):
        gaussian_filter(a, 1.0, truncate=3, output=a)
    field /= sure
    np.clip(2 * measured, 0, 1, out=measured)
    field *= measured
    field += wide * (1 - measured)
    field *= -0.5
    field += 0.5
    np.maximum(field, grey_closing(field, 5) * (field > 0.2), out=field)  # pinholes in thin walls, not the gap in a handle
    # the outlines cut last: as part of the sum above, their sure "air" would pull every surface next to it inwards
    return np.minimum(field, gaussian_filter(hull, 1.0, truncate=3) / np.float32(255), out=field)


def even_out(m, views: list[View], turn: np.ndarray) -> None:
    """The finished surface as smooth as what is known about it allows: spots measured in two photos hold it, those that outlines touch less so, and
    what was only guessed in between is stretched evenly from one to the other, without its lumps."""
    p, f = np.asarray(m.vertices), np.asarray(m.faces)
    n, size, world = len(p), np.ptp(p, axis=0).max(), p @ turn
    hold = np.zeros(n)
    for w in [w for w in views if w.sure is not None]:
        uv, z = mesh.project(world, *w.cam, w.k)
        cell = np.floor(uv + 0.5).astype(int)
        on = np.flatnonzero((z > 0) & ((cell >= 0) & (cell < len(w.mask))).all(1))
        x, y = cell[on].T
        hold[on] += w.own[y, x] * (w.firm()[y, x] & (np.abs(w.depth[y, x] - z[on]) < 0.6 * VAGUE * size))
    hold = np.minimum(hold / 2, 1)
    rim = np.vstack([w.rim for w in views])
    if len(rim) >= 3:
        hold[cKDTree(rim).query(world, k=3)[0][:, 2] < 0.6 * VAGUE * size] += 0.3
    hold[p[:, 2] < p[:, 2].min() + 0.002 * size] = 1  # the flat bottom stays flat
    hold = np.clip(hold, 0.02, 1)
    a, b = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).T
    link = coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr()
    link.data[:] = 1
    bend = diags(np.ones(n)) - diags(1 / np.maximum(np.asarray(link.sum(1)).ravel(), 1)) @ link  # how far each spot is from the middle of those around it
    stiff = 0.02 * (EVEN * size / np.linalg.norm(p[a] - p[b], axis=1).mean()) ** 4
    lines = (diags(hold) + stiff * (bend.T @ bend)).tocsr()
    m.vertices = np.column_stack([cg(lines, hold * p[:, k], x0=p[:, k], maxiter=300, rtol=1e-5)[0] for k in range(3)])

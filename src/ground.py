"""Where the table is, also a plain one.

A table without print gives no points to match, yet its photos still show stains, grain, folds and the item's shadow. All of that lies on the table:
laid onto the table's plane, two photos show the same picture around the item, and laid onto any other plane they don't. So planes are tried until
the photos agree. What the outlines hold is not looked at: a bowl's rim and a heap of food are as flat as a table.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

import mesh

log = logging.getLogger(__name__)
SIDE = 100  # px, long side of the photos compared: 200 finds no better height, and folds of a cloth count more
PHOTOS, NEAR = 14, 2  # this many photos, each compared with this many others
APART = 16  # degrees between two photos: from nearer ones every height looks alike
REACH = 0.9  # of the item's width: how far from its middle the table is looked at. Farther away a cloth hangs down
WINDOW = 9  # px
LEAN = 12  # degrees: the cameras tell what is up to about 5
ENOUGH, MATCH = 25, 0.3  # a pair sees the table when there is this much to see (an empty one: under 10, real ones: 100 and more) and it looks this much alike
BACKED = 0.7  # of the pairs must see it: right ones 0.82 and more, a table's edge or the folds of a cloth 0.63 and less


class _Pair:
    """Two photos as grey pictures: what is on a plane is turned from the second into the first."""

    def __init__(self, a, b):
        (self.a, self.free_a, self.ka, self.ra, self.ta), (self.b, self.free_b, kb, rb, tb) = a, b
        self.r = rb @ self.ra.T
        self.t = tb - self.r @ self.ta
        self.kb, self.back = kb, np.linalg.inv(self.ka)

    def match(self, up, height: float, ring) -> tuple[float, float]:
        """(sum of how alike the two are on the plane up . x = height inside the ring of spots on it, sum of the weights)"""
        n = self.ra @ up
        far = height + n @ self.ta
        uv, z = mesh.project(ring, self.ra, self.ta, self.ka)
        if abs(far) < 1e-9 or (z <= 0).any() or np.abs(uv).max() > 1e4:
            return 0.0, 0.0
        size = self.a.shape[::-1]
        how = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        move = self.kb @ (self.r + np.outer(self.t, n) / far) @ self.back
        on = cv2.fillConvexPoly(np.zeros_like(self.a), np.round(uv).astype(np.int32), 1.0)
        on *= self.free_a * (cv2.warpPerspective(self.free_b, move, size, flags=how) > 0.99)
        b = cv2.warpPerspective(self.b, move, size, flags=how) * on
        a, box = self.a * on, lambda x: cv2.boxFilter(x, -1, (WINDOW, WINDOW), normalize=False, borderType=cv2.BORDER_CONSTANT)
        count = box(on)
        full = count > 0.6 * WINDOW**2
        if not full.any():
            return 0.0, 0.0
        count = count[full]
        ma, mb = box(a)[full] / count, box(b)[full] / count
        both = np.sqrt(np.maximum(box(a * a)[full] / count - ma * ma, 0) * np.maximum(box(b * b)[full] / count - mb * mb, 0))
        weight = both / (both + 64)  # grey levels squared: a plain spot says nothing
        return float((weight * (box(a * b)[full] / count - ma * mb) / (both + 1)).sum()), float(weight.sum())


def _level(up) -> np.ndarray:
    """The turn that makes `up` the Z axis and keeps X close to the old X."""
    x = np.array([1.0, 0, 0]) - up * up[0]
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(up, x), up])


def find(images, cams, ks, outlines, lo, hi) -> tuple[np.ndarray, np.ndarray] | None:
    """(R, t): the turn and shift that put the table under the item at Z = 0, or None. Z must point up already, within a few degrees.
    outlines: the item in each photo, or None; lo, hi: the space it fills."""
    middle, size = (lo + hi) / 2, float((hi - lo)[:2].max())
    seen = {}
    for i, m in enumerate(outlines):
        if m is None or cams[i] is None or not m.any():
            continue
        f = SIDE / max(m.shape)
        grey = cv2.cvtColor(cv2.resize(images[i], None, fx=f, fy=f, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        edge = 2 * max(1, round(0.02 * f * max(cv2.boundingRect(m)[2:]))) + 1
        held = cv2.dilate(cv2.resize(m, grey.shape[::-1], interpolation=cv2.INTER_AREA), np.ones((edge, edge), np.uint8))
        seen[i] = grey, (held == 0).astype(np.float32), mesh.scaled_k(ks[i], f), *cams[i]
    look = {i: middle + s[3].T @ s[4] for i, s in seen.items()}
    look = {i: v / np.linalg.norm(v) for i, v in look.items()}
    ids, pairs = list(seen), []
    for i in ids[:: max(1, len(ids) // PHOTOS)]:
        angle = {j: np.degrees(np.arccos(np.clip(look[i] @ look[j], -1, 1))) for j in ids}
        pairs += [_Pair(seen[i], seen[j]) for j in sorted((j for j in ids if angle[j] > APART), key=angle.get)[:NEAR]]
    if len(pairs) < 8:
        return None
    round_ = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    ring = REACH * size * np.column_stack([np.cos(round_), np.sin(round_), 0 * round_])

    def plane(x):  # x: lean towards two sides, height at the item's middle
        up = np.array([x[0], x[1], 1.0]) / np.sqrt(1 + x[0] ** 2 + x[1] ** 2)
        return up, up @ middle + x[2] * up[2]

    def match(x):
        up, height = plane(x)
        return np.array([p.match(up, height, ring @ _level(up) + [*middle[:2], middle[2] + x[2]]) for p in pairs])

    share = lambda m: m[:, 0].sum() / max(m[:, 1].sum(), 1e-6)  # noqa: E731
    now, height = max((share(match((0, 0, h))), h) for h in np.arange(lo[2] - middle[2] - 0.4 * size, hi[2] - middle[2], 0.02 * size))
    x, step = np.array([0, 0, height]), np.array([0.05, 0.05, 0.01 * size])
    while step[0] > 0.002:
        moves = [x + s * step * e for e in np.eye(3) for s in (1, -1)]
        found = [share(match(m)) for m in moves]
        if max(found) > now:
            x, now = moves[int(np.argmax(found))], max(found)
        else:
            step /= 2
    each = match(x)
    backed = float(np.mean((each[:, 0] > MATCH * each[:, 1]) & (each[:, 1] > ENOUGH)))
    up, height = plane(x)
    lean = np.degrees(np.arccos(up[2]))
    log.info("table: %.2f of the photo pairs see it, alike to %.2f, it leans %.1f degrees", backed, now, lean)
    if backed < BACKED or lean > LEAN:
        return None
    return _level(up), np.array([0, 0, -height])

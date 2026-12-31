"""How true is the model? Synthetic scans of items with exactly known shapes, built by the app and measured (not a pytest test).

    python benchmarks/truth.py --work <empty folder> [--only TEXT] [--quality normal] [--cores 2] [--make-only]
    python benchmarks/truth.py --self-check      (seconds: does the scorer itself tell right from wrong)

Renders 40 phone-like photos per item (no graphics card), writes them as a scan folder with the app's frames.json, builds each
in turn and prints one JSON line: accurate (share of model points within 2 % of the item's largest side of the truth), complete
(share of truth points that close to the model), score (their harmonic mean), the same at 1 %, mean error, how uneven the surface is (degrees
it is tilted against the true one: half of it, 90 % of it), holes through it (a handle counts as one; none: it is not closed), size, verdict, time.
"""

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

# ruff: noqa: E402
OWN_BLAS = "OPENBLAS_NUM_THREADS" not in os.environ
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # its threads inside ours crash with an access violation

import cv2
import numpy as np
import trimesh
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from score_scans import FEW_CORES, peak_run

HERE = Path(__file__).resolve().parent
LIGHT = np.array([-0.4, -0.55, 0.73], np.float32) / np.linalg.norm([-0.4, -0.55, 0.73])
RINGS = ((16, 25, 30), (14, 50, 50), (10, 70, 70))  # photos, elevation from, to
TOL, FINE = 0.02, 0.01  # of the item's largest side


# ---- shapes (mm, standing on Z = 0)

def lathe(profile, seg: int = 240, step: float = 1.5, filling=None) -> trimesh.Trimesh:
    """Solid of revolution of an (r, z) outline that starts on the axis below and ends on it above. filling: what lies in it,
    (x, y) -> (height, ...); the upper side is raised to it."""
    p = np.asarray(profile, float)
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    at = np.union1d(along, np.arange(0, along[-1], step))  # keeps the corners
    p = np.column_stack([np.interp(at, along, p[:, 0]), np.interp(at, along, p[:, 1])])
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    v = np.stack([np.outer(p[:, 0], np.cos(a)), np.outer(p[:, 0], np.sin(a)), np.repeat(p[:, 1:], seg, axis=1)], axis=2)
    if filling:
        inner = v[p[:, 1].argmax():]
        inner[..., 2] = np.maximum(inner[..., 2], filling(inner[..., :2].reshape(-1, 2))[0].reshape(inner.shape[:2]))
    v = v.reshape(-1, 3)
    i = np.arange((len(p) - 1) * seg).reshape(len(p) - 1, seg)
    j = np.roll(i, -1, axis=1)
    f = np.concatenate([np.stack([i, j, j + seg], -1), np.stack([i, j + seg, i + seg], -1)]).reshape(-1, 3)
    m = trimesh.Trimesh(v, f)  # merges the points on the axis
    m.update_faces(m.nondegenerate_faces())
    if m.volume < 0:
        m.invert()
    return m


def bowl_outline(hollow: bool = True) -> list:
    z = np.linspace(0, 75, 40)
    r = 30 + 40 * np.sqrt(1 - (1 - z / 75) ** 2)  # rounded base, 140 wide at the rim
    outer = [(0, 0), *zip(r, z, strict=True)]
    if not hollow:
        return [*outer, (0, 75)]
    zi = np.linspace(75, 4, 40)
    return [*outer, (68, 76), *zip(30 + 40 * np.sqrt(1 - (1 - zi / 75) ** 2) - 4, zi, strict=True), (0, 4)]


def mug() -> trimesh.Trimesh:
    body = lathe([(0, 0), (38, 0), (40, 2), (40, 94), (39, 95), (37, 95), (36, 94), (36, 6), (0, 6)])
    t = np.linspace(-np.pi / 2, np.pi / 2, 50)
    path = np.column_stack([38 + 26 * np.cos(t), 0 * t, 50 + 28 * np.sin(t)])  # open handle, ends hidden in the wall
    a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    d = np.gradient(path, axis=0)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    side = np.array([0.0, 1, 0])
    v = (path[:, None] + 5 * (np.cos(a)[:, None] * side + np.sin(a)[:, None] * np.cross(d, side)[:, None])).reshape(-1, 3)
    i = np.arange((len(t) - 1) * len(a)).reshape(len(t) - 1, len(a))
    j = np.roll(i, -1, axis=1)
    f = np.concatenate([np.stack([i, j, j + len(a)], -1), np.stack([i, j + len(a), i + len(a)], -1)]).reshape(-1, 3)
    handle = trimesh.Trimesh(v, f, process=False)
    if np.sum((handle.triangles_center - path.mean(0)) * handle.face_normals) < 0:
        handle.invert()
    return trimesh.util.concatenate([body, handle])


def box() -> trimesh.Trimesh:
    m = trimesh.creation.box((120, 80, 100))
    m.apply_translation((0, 0, 50))
    return m.subdivide_to_size(8)


def vase() -> trimesh.Trimesh:
    z = np.linspace(0, 165, 80)
    r = PchipInterpolator([0, 12, 35, 55, 80, 105, 125, 140, 155, 165], [30, 42, 50, 52, 45, 28, 18, 17, 22, 28])(z)
    return lathe([(0, 0), *zip(r, z, strict=True), (24, 167), (0, 167)])


# ---- dishes: what a restaurant serves

def soup_bowl() -> trimesh.Trimesh:
    z = np.linspace(0, 56, 40)
    r = PchipInterpolator([0, 3, 14, 30, 45, 56], [38, 44, 54, 63, 69, 72])(z)  # 14 cm wide, walls of 2 mm
    return lathe([(0, 0), *zip(r, z, strict=True), (71, 57.2), *zip(r[:2:-1] - 2.2, z[:2:-1], strict=True), (38, 2.5), (0, 2.5)], 360)


PLATE = [(0, 0), (85, 0), (95, 4), (133, 22), (135, 24.5), (133.5, 26), (130, 25.5), (93, 8.5), (84, 5), (0, 5)]  # 27 cm, 4 mm thick
CUP = [(0, 0), (30, 0), (38, 6), (42, 34), (43, 36), (41, 36), (36, 8), (28, 2.5), (0, 2.5)]  # the small bowl of a thali
TRAY = [(0, 0), (144, 0), (149, 6), (150, 20), (148, 20), (146, 7), (142, 2.5), (0, 2.5)]
CUPS = ((82, 15, 24, 0), (12, 84, 26, 1), (-78, 38, 22, 2))  # where they stand: x, y, how high they are filled, with what
RICE, CURRY, RED, GREEN, BREAD = range(5)


def heap(xy, parts, seed: int = 0):
    """(height, kind) of the topmost of some lumps of food; -1 where there is none. A part: kind, x, y, its two half-widths, turn, the height it
    stands on, its own height, how flat its top is (0.5: an egg, 0.1: a slice), how rough it is."""
    top, kind = np.zeros(len(xy)), np.full(len(xy), -1)
    p = np.column_stack([xy, np.zeros(len(xy))])
    coarse, fine = noise(p, 9, 40 + seed) - 0.5, noise(p, 3, 41 + seed) - 0.5
    for what, x, y, a, b, turn, base, high, flat, rough in parts:
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        d = xy - (x, y)
        left = np.maximum(1 - ((d @ (c, s)) / a) ** 2 - ((d @ (-s, c)) / b) ** 2, 0)
        z = np.where(left > 0, base + high * left ** flat + rough * np.minimum(4 * left, 1) * (coarse + 0.6 * fine), 0)
        kind = np.where(z > top, what, kind)
        top = np.maximum(top, z)
    return top, kind


@lru_cache
def helping() -> list:
    """Rice, chicken in sauce, slices of tomato and cucumber."""
    rng = np.random.default_rng(3)
    lumps = [(CURRY, 38 + 27 * np.cos(t) * k, -22 + 22 * np.sin(t) * k, rng.uniform(13, 19), rng.uniform(10, 14), rng.uniform(0, 180), 7, rng.uniform(13, 20), 0.4, 5)
             for t, k in ((0.3, 1), (1.5, 1), (2.8, 1), (4.0, 1), (5.2, 1), (0, 0))]
    slices = [(RED if i % 2 else GREEN, 62 * np.cos(t), 62 * np.sin(t), 17, 17, 0, 5 + 1.5 * (i % 3), 7, 0.12, 0.6) for i, t in enumerate(np.radians([48, 66, 84, 102, 120]))]
    return [(RICE, -36, -14, 46, 40, 20, 5, 34, 0.55, 5), (CURRY, 36, -22, 47, 40, 0, 5, 5, 0.2, 0.5), *lumps, *slices]


def dinner(xy):
    return heap(xy, helping())


def gravy(xy):
    """A bowl of curry: the sauce stands level, a few pieces look out of it."""
    rng = np.random.default_rng(5)
    parts = [(RED if i % 3 == 0 else GREEN if i % 3 == 1 else CURRY, r * np.cos(t), r * np.sin(t), a, 0.75 * a, 60 * i, 48, 7, 0.45, 2)
             for i, (r, t, a) in enumerate(zip(rng.uniform(8, 46, 9), np.arange(9) * 2.4, rng.uniform(8, 13, 9)))]
    return heap(xy, [(CURRY, 0, 0, 90, 90, 0, 50, 0.01, 0.1, 0.8), *parts])


def served(xy):
    """On the tray: a heap of rice and two flatbreads, one half on the other."""
    return heap(xy, [(RICE, -10, -28, 44, 36, 0, 2.5, 30, 0.55, 5), (BREAD, 74, -76, 46, 44, 0, 2.5, 4, 0.1, 1.5), (BREAD, 28, -96, 45, 42, 0, 4, 5, 0.1, 1.5)])


def cupful(k: int):
    return lambda xy: heap(xy, [((CURRY, RED, RICE)[k], 0, 0, 90, 90, 0, CUPS[k][2], 0.01, 0.1, (3, 4, 1)[k])], k)


def thali() -> trimesh.Trimesh:
    tray = lathe(TRAY, 480, 1.2, served)
    under = [np.hypot(*(tray.triangles_center[:, :2] - (x, y)).T) < 30 for x, y, _, _ in CUPS]
    tray.update_faces(~(np.any(under, axis=0) & (tray.face_normals[:, 2] > 0)))  # no photo sees what the cups stand on
    out = [tray]
    for x, y, _, k in CUPS:
        cup = lathe(CUP, 240, 1.2, cupful(k))
        cup.update_faces(~((cup.triangles_center[:, 2] < 0.1) & (cup.face_normals[:, 2] < -0.9)))
        cup.apply_translation((x, y, 2.5))
        out.append(cup)
    return trimesh.util.concatenate(out)


# ---- colours (BGR, from the 3D position, so every photo sees the same print)

def noise(p: np.ndarray, cell: float, seed: int = 0) -> np.ndarray:
    """Smooth random values 0..1, one per point, changing every `cell` mm."""
    table = lattice(seed)
    q = (p / cell + 31.7 * (seed + 1)).astype(np.float32)
    i = np.floor(q).astype(np.int32)
    f = q - i
    f *= f * (3 - 2 * f)
    x0, y0, z0 = ((i[:, k] & 63) << (12 - 6 * k) for k in range(3))
    x1, y1, z1 = ((i[:, k] + 1 & 63) << (12 - 6 * k) for k in range(3))

    def mix(a, b, k):
        lo = table.take(a) if k < 0 else a
        hi = table.take(b) if k < 0 else b
        return lo + (hi - lo) * f[:, k]

    def edge(xy):
        lo = table.take(xy + z0)
        return lo + (table.take(xy + z1) - lo) * f[:, 2]

    near, far = edge(x0 + y0), edge(x1 + y0)
    near += (edge(x0 + y1) - near) * f[:, 1]
    far += (edge(x1 + y1) - far) * f[:, 1]
    return near + (far - near) * f[:, 0]


@lru_cache
def lattice(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).random((64, 64, 64), np.float32)


@lru_cache
def artwork(seed: int, w: int, h: int) -> np.ndarray:
    """A printed label: a coloured ground, shapes like a picture and lines of text."""
    rng = np.random.default_rng(seed)
    col = lambda: [int(c) for c in rng.integers(20, 235, 3)]
    at = lambda: (int(rng.integers(0, w)), int(rng.integers(0, h)))
    img = np.full((h, w, 3), rng.integers(140, 230, 3), np.uint8)
    for _ in range(w * h // 9000):
        if rng.random() < 0.5:
            cv2.ellipse(img, at(), (int(rng.integers(5, 60)), int(rng.integers(5, 40))), int(rng.integers(0, 180)), 0, 360, col(), -1, cv2.LINE_AA)
        else:
            cv2.fillPoly(img, [np.array([at()]) + rng.integers(-60, 60, (4, 2))], col(), cv2.LINE_AA)
    for y in range(30, h, 70):
        word = "".join(chr(c) for c in rng.integers(65, 91, w // 20))
        cv2.putText(img, word, (int(rng.integers(0, 40)), y), int(rng.integers(0, 5)), float(rng.uniform(0.6, 1.3)), col(), 2, cv2.LINE_AA)
    return img


def label(img: np.ndarray, u: np.ndarray, v: np.ndarray, per_mm: float) -> np.ndarray:
    return img[(v * per_mm).astype(int) % img.shape[0], (u * per_mm).astype(int) % img.shape[1]].astype(np.float32)


def speckled(p, n):
    out = np.array([120, 118, 25], np.float32) + 30 * (noise(p, 14, 1)[:, None] - 0.5)
    for cell, seed, over in ((9, 2, 0.72), (4, 3, 0.74), (1.8, 4, 0.76)):
        out[noise(p, cell, seed) > over] = (225, 232, 230)
    return out


def mug_print(p, n):
    out = np.array([205, 222, 232], np.float32) + 2 * (noise(p, 2, 5)[:, None] - 0.5)
    r = np.hypot(p[:, 0], p[:, 1])
    band = (p[:, 2] > 28) & (p[:, 2] < 68) & (r > 39) & (r < 40.5) & (np.abs(n[:, 2]) < 0.5)
    q = p[band]
    out[band] = label(artwork(7, 1508, 240), (np.arctan2(q[:, 1], q[:, 0]) + np.pi) * 40, 68 - q[:, 2], 6)
    return out


def printed_box(p, n):
    out = np.zeros((len(p), 3), np.float32)
    axis = np.abs(n).argmax(axis=1)
    for k in range(3):
        for s in (-1, 1):
            on = (axis == k) & (np.sign(n[:, k]) == s)
            a, b = [i for i in range(3) if i != k]
            out[on] = label(artwork(10 + 2 * k + (s > 0), 720, 600), p[on, a] * (-s if k == 1 else s) + 60, 110 - p[on, b], 5.5)
    return out


def marble(p, n):
    wave = np.sin(p[:, 0] / 7 + p[:, 2] / 11 + 7 * noise(p, 22, 8) + 2 * noise(p, 7, 9))
    dark = np.clip(1 - np.abs(wave) * 2.2, 0, 1) + 0.5 * np.clip(noise(p, 2.2, 10) - 0.5, 0, 1)
    return np.array([190, 205, 215], np.float32) - dark[:, None] * np.array([140, 140, 120], np.float32) + 35 * (noise(p, 30, 11)[:, None] - 0.5)


def plain(p, n):
    return np.array([150, 175, 200], np.float32) + 3.5 * (noise(p, 1.2, 12)[:, None] - 0.5)


def glazed(p, n):
    return np.array([222, 230, 233], np.float32) + 2 * (noise(p, 1.2, 12)[:, None] - 0.5)


def steel(p, n):
    return np.array([98, 96, 94], np.float32) + 5 * (noise(p * np.array([0.1, 1, 1], np.float32), 0.8, 13)[:, None] - 0.5)


def food(p, kind) -> np.ndarray:
    """Colours of the kinds of heap()."""
    out = np.zeros((len(p), 3), np.float32)
    looks = {RICE: ((205, 226, 234), 60, 2.2), CURRY: ((28, 78, 158), 95, 4), RED: ((38, 42, 186), 60, 5), GREEN: ((70, 150, 105), 70, 5), BREAD: ((120, 175, 214), 70, 9)}
    for k, (colour, strong, cell) in looks.items():
        on = kind == k
        q = p[on]
        rough = 0.6 * (noise(q, cell, 50 + k) - 0.5) + 0.4 * (noise(q, cell / 2.5, 60 + k) - 0.5)
        out[on] = np.array(colour, np.float32) + strong * rough[:, None]
        if k == CURRY:  # herbs and drops of oil
            out[np.flatnonzero(on)[noise(q, 3, 70) > 0.8]] = (45, 95, 50)
            out[np.flatnonzero(on)[noise(q, 4, 71) > 0.82]] = (30, 120, 215)
    return out


def on_top(p, n, filling, dish) -> tuple[np.ndarray, np.ndarray]:
    """(colour, is it food) for a dish of one colour with something in it."""
    top, kind = filling(p[:, :2])
    is_food = (kind >= 0) & (np.abs(p[:, 2] - top) < 0.8 + 2 * (n[:, 2] < 0.7)) & (n[:, 2] > 0)
    out = dish(p, n)
    out[is_food] = food(p[is_food], kind[is_food])
    return out, is_food


def dinner_colour(p, n):
    out, is_food = on_top(p, n, dinner, glazed)
    return out, np.where(is_food, 0.015, 0.05)


def gravy_colour(p, n):
    out, is_food = on_top(p, n, gravy, glazed)
    return out, np.where(is_food, 0.03, 0.05)


def thali_colour(p, n):
    out, is_food = on_top(p, n, served, steel)
    for x, y, _, k in CUPS:
        near = np.hypot(p[:, 0] - x, p[:, 1] - y) < 43.5
        q = p[near] - np.array([x, y, 2.5], np.float32)
        out[near], is_food[near] = on_top(q, n[near], cupful(k), steel)
    return out, np.where(is_food, 0.015, 0.5)


def wood(p: np.ndarray) -> np.ndarray:
    s = p * np.array([0.12, 1, 1], np.float32)  # grain along X
    g = 0.5 * np.sin(p[:, 1] / 4 + 9 * noise(s, 25, 20)) + 2 * (noise(s, 3, 21) - 0.5) + 1.5 * (noise(p, 1.5, 22) - 0.5)
    return np.array([70, 110, 150], np.float32) + g[:, None] * np.array([18, 24, 30], np.float32)


@lru_cache
def scenery() -> tuple[np.ndarray, np.ndarray]:
    """The table (1000 x 760 mm, 2 px per mm) and the room around it (all directions), painted once."""
    y, x = np.mgrid[0:1520, 0:2000].reshape(2, -1).astype(np.float32) / 2
    table = wood(np.column_stack([x, y, 0 * x])).reshape(1520, 2000, 3)
    el, az = np.mgrid[0:512, 0:2048].reshape(2, -1).astype(np.float32)
    az, el = az / 2048 * 2 * np.pi, el / 511 * np.pi - np.pi / 2
    d = 900 * np.column_stack([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]).astype(np.float32)
    room = np.array([165, 180, 188], np.float32) + 50 * (noise(d, 130, 30)[:, None] - 0.5) + 10 * (noise(d, 25, 31)[:, None] - 0.5)
    room *= 1 - 0.3 * np.clip((noise(d * np.array([1, 1, 0.4], np.float32), 120, 32) - 0.62) * 8, 0, 1)[:, None]  # dim shapes, like furniture
    return table, room.reshape(512, 2048, 3)


def around_us(d: np.ndarray) -> np.ndarray:
    """What the room looks like in the directions d."""
    az = np.arctan2(d[:, 1], d[:, 0]) % (2 * np.pi) / (2 * np.pi) * 2047
    el = (np.arctan2(d[:, 2], np.hypot(d[:, 0], d[:, 1])) / np.pi + 0.5) * 511
    return scenery()[1][el.astype(int), az.astype(int)]


ITEMS = {  # name: (mesh, colour, hollow); a colour that also says how much of the light is mirrored (glaze 0.05, steel 0.5) makes it shine
    "bowl": (lambda: lathe(bowl_outline()), speckled, True),
    "mug": (mug, mug_print, True),
    "box": (box, printed_box, False),
    "vase": (vase, marble, False),
    "plain": (vase, plain, False),
    "plate": (lambda: lathe(PLATE, 360), lambda p, n: (glazed(p, n), np.full(len(p), 0.05)), False),
    "dinner": (lambda: lathe(PLATE, 480, 1.2, dinner), dinner_colour, False),
    "curry": (lambda: lathe([(r * 1.1, z) for r, z in bowl_outline()], 360, 1.2, gravy), gravy_colour, False),
    "thali": (thali, thali_colour, False),
    "white": (soup_bowl, lambda p, n: (glazed(p, n), np.full(len(p), 0.05)), True),
}


# ---- the photos

def rasterise(uv: np.ndarray, z: np.ndarray, faces: np.ndarray, w: int, h: int):
    """Z-buffer: per covered pixel its index, face and perspective-true corner weights."""
    t, tz = uv[faces], z[faces]
    lo = np.clip(np.ceil(t.min(1)), 0, [w, h]).astype(np.int64)
    span = np.clip(np.floor(t.max(1)).astype(np.int64) + 1, 0, [w, h]) - lo
    d1, d2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    area = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    count = np.where(area < 0, np.prod(np.maximum(span, 0), axis=1), 0)  # only faces turned to the camera
    total = np.cumsum(count)
    best = np.full(w * h, np.inf, np.float32)
    face, weights = np.zeros(w * h, np.int32), np.zeros((w * h, 3), np.float32)
    start = 0
    while start < len(faces):
        end = max(start + 1, int(np.searchsorted(total, (total[start - 1] if start else 0) + 1_000_000)))
        c = count[start:end]
        f = np.repeat(np.arange(start, end), c)
        k = np.arange(len(f)) - np.repeat(np.cumsum(c) - c, c)
        y, x = np.divmod(k, np.maximum(span[f, 0], 1))
        x, y = x + lo[f, 0], y + lo[f, 1]
        ex, ey = x - t[f, 0, 0], y - t[f, 0, 1]
        b1, b2 = (ex * d2[f, 1] - ey * d2[f, 0]) / area[f], (d1[f, 0] * ey - d1[f, 1] * ex) / area[f]
        b = np.column_stack([1 - b1 - b2, b1, b2])
        inside = (b >= -1e-6).all(1)
        b, f, pix = b[inside] / tz[f[inside]], f[inside], (y * w + x)[inside]
        depth = (1 / b.sum(1)).astype(np.float32)
        order = np.lexsort((depth, pix))
        first = order[np.r_[True, pix[order][1:] != pix[order][:-1]]] if len(order) else order
        first = first[depth[first] < best[pix[first]]]
        best[pix[first]], face[pix[first]] = depth[first], f[first]
        weights[pix[first]] = b[first] * depth[first, None]
        start = end
    pix = np.flatnonzero(np.isfinite(best))
    return pix, face[pix], weights[pix]


def cameras(mesh: trimesh.Trimesh, rng) -> list[dict]:
    """40 camera poses in three rounds; every fifth photo landscape."""
    size = float(np.max(mesh.extents))
    centre = np.r_[mesh.bounds.mean(0)[:2], mesh.extents[2] / 2]
    cams, start = [], rng.uniform(0, 360)
    for step, (n, e0, e1) in enumerate(RINGS, 1):
        for i in range(n):
            heading, elev = (start + 360 * (i + 0.3 * step) / n + rng.uniform(-4, 4)) % 360, rng.uniform(e0, e1) + rng.uniform(-1.5, 1.5)
            w, h = (1920, 1080) if len(cams) % 5 == 4 else (1080, 1920)
            f = 0.87 * max(w, h)
            a, e = np.radians(heading), np.radians(elev)
            away = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])  # same convention as sfm._sensor_axes
            pos = centre + away * f * size / (0.6 * min(w, h)) * rng.uniform(0.93, 1.1) + rng.normal(0, 0.02 * size, 3)
            look = centre + rng.normal(0, 0.05 * size, 3) - pos
            look /= np.linalg.norm(look)
            right = np.cross(look, (0, 0, 1))
            right /= np.linalg.norm(right)
            roll = np.radians(rng.normal(0, 1.5))
            right = right * np.cos(roll) + np.cross(look, right) * np.sin(roll)
            cams.append({"R": np.stack([right, np.cross(look, right), look]), "pos": pos, "w": w, "h": h, "f": f,
                         "heading": heading, "elevation": elev, "step": step})
    return cams


def photo(mesh, colour, hollow: bool, cam: dict, seed: int):
    """One rendered photo and the item's box (x, y, w, h) in it."""
    w, h, f, R = cam["w"], cam["h"], cam["f"], cam["R"].astype(np.float32)
    pos = cam["pos"].astype(np.float32)
    local = (mesh.vertices - cam["pos"]) @ cam["R"].T
    uv = local[:, :2] / local[:, 2:] * f + (w / 2, h / 2)
    img = np.empty((h * w, 3), np.float32)
    lo, hi = mesh.bounds
    mid, half = (lo + hi)[:2] / 2, (hi - lo)[:2] / 2
    for y0 in range(0, h, 240):  # table and room, in bands to save memory
        gy, gx = np.mgrid[y0:min(y0 + 240, h), 0:w].astype(np.float32)
        ray = np.column_stack([(gx.ravel() - w / 2) / f, (gy.ravel() - h / 2) / f, np.ones(gx.size, np.float32)]) @ R
        band = img[y0 * w:y0 * w + len(ray)]
        t = -pos[2] / np.minimum(ray[:, 2], -1e-6)
        hit = pos + ray * t[:, None]
        table = (ray[:, 2] < 0) & (np.abs(hit[:, 0]) < 500) & (np.abs(hit[:, 1]) < 380)
        p = hit[table]
        outside = np.linalg.norm(np.maximum(np.abs(p[:, :2] - mid) - 0.8 * half, 0), axis=1)
        shadow = 1 - 0.45 * np.exp(-outside / (0.18 * mesh.extents.max()))
        top = scenery()[0]
        row, col = (np.minimum((p[:, k] + half_k) * 2, 4 * half_k - 1).astype(int) for k, half_k in ((1, 380), (0, 500)))
        band[table] = top[row, col] * shadow[:, None]
        band[~table] = around_us(ray[~table])
    pix, face, b = rasterise(uv, local[:, 2], mesh.faces, w, h)
    p = np.einsum("ni,nij->nj", b, mesh.vertices[mesh.faces[face]].astype(np.float32))
    n = mesh.face_normals[face].astype(np.float32)
    shade = 0.45 + 0.6 * np.maximum(n @ LIGHT, 0)
    if hollow:
        r = np.hypot(p[:, 0], p[:, 1])
        inner = (np.sum(n[:, :2] * p[:, :2], axis=1) < 0) | ((n[:, 2] > 0.9) & (p[:, 2] < hi[2] - 3))
        inner &= r < (40 if mesh.extents[2] > 90 else 70)
        shade[inner] *= 0.62 + 0.38 * np.clip(p[inner, 2] / hi[2], 0, 1)
    shade *= 1 - 0.25 * np.exp(-p[:, 2] / 8) * (n[:, 2] < 0.5)  # darker close to the table
    paint = colour(p, n)
    shiny = isinstance(paint, tuple)
    img[pix] = (paint[0] if shiny else paint) * shade[:, None]
    if shiny:  # the room and a lamp, mirrored: they move over the item from photo to photo
        s = np.einsum("ni,nij->nj", b, mesh.vertex_normals[mesh.faces[face]].astype(np.float32))
        s /= np.linalg.norm(s, axis=1, keepdims=True) + 1e-9
        ray = (p - pos) / np.linalg.norm(p - pos, axis=1, keepdims=True)
        head_on = np.minimum((ray * s).sum(1), 0)
        mirror = ray - 2 * head_on[:, None] * s
        share = (paint[1] + (1 - paint[1]) * (1 + head_on) ** 5).astype(np.float32)[:, None]
        shown = np.where(mirror[:, 2:] < 0, np.array([70, 110, 150], np.float32), around_us(mirror))
        lamp = np.clip((mirror @ LIGHT - np.cos(np.radians(13))) / (np.cos(np.radians(8)) - np.cos(np.radians(13))), 0, 1)
        img[pix] = img[pix] * (1 - share) + share * (shown + 1200 * lamp[:, None])
    img = cv2.GaussianBlur(img.reshape(h, w, 3), (0, 0), 0.6)
    img += np.random.default_rng(seed).normal(0, 2, img.shape).astype(np.float32)
    y, x = np.divmod(pix, w)
    bw, bh = x.max() - x.min(), y.max() - y.min()
    bx, by = max(x.min() - 0.025 * bw, 0), max(y.min() - 0.025 * bh, 0)
    frame = [float(round(v)) for v in (bx, by, min(1.05 * bw, w - bx), min(1.05 * bh, h - by))]
    return np.clip(img + 0.5, 0, 255).astype(np.uint8), frame


def make_scan(name: str, folder: Path) -> None:
    mesh_of, colour, hollow = ITEMS[name]
    mesh = mesh_of()
    geo = SimpleNamespace(**{k: np.array(getattr(mesh, k)) for k in ("vertices", "faces", "face_normals", "vertex_normals", "bounds", "extents")})
    scenery()
    rng = np.random.default_rng(list(ITEMS).index(name))
    cams = cameras(mesh, rng)
    (folder / "frames").mkdir(parents=True)  # fails if it exists: never write over an earlier result
    zero = cams[0]["heading"]  # the phone's compass counts from the first photo
    notes = [(rng.normal(0, 2), rng.normal(0, 2)) for _ in cams]

    def one(i: int) -> dict:
        c = cams[i]
        img, frame = photo(geo, colour, hollow, c, 1000 * list(ITEMS).index(name) + i)
        file = f"{i + 1:04d}.jpg"
        cv2.imwrite(str(folder / "frames" / file), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        return {"file": file, "source": "phone", "step": c["step"], "heading": round(float((c["heading"] - zero + notes[i][0]) % 360), 1),
                "elevation": round(float(c["elevation"] + notes[i][1]), 1), "distance_mm": None,
                "sharpness": round(float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1), "box": frame, "order": i}

    with ThreadPoolExecutor(3) as pool:
        frames = list(pool.map(one, range(len(cams))))
    scan = {"format_version": 1, "name": name, "created": time.strftime("%Y-%m-%d %H:%M"), "source": {"type": "phone"},
            "camera": {"label": "synthetic", "width": 1080, "height": 1920, "profile": None}, "rejected": [],
            "known": f"height={mesh.extents[2]:g}mm"}
    (folder / "scan.json").write_text(json.dumps(scan, indent=2), "utf-8")
    (folder / "frames.json").write_text(json.dumps(frames, indent=2), "utf-8")


# ---- the score

def cloud(mesh: trimesh.Trimesh, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Points spread over the surface by area, without the underside, which no photo sees, and which way the surface faces there."""
    p, f = trimesh.sample.sample_surface(mesh, n, seed=seed)
    seen = ~((p[:, 2] < 1.5) & (mesh.face_normals[f, 2] < -0.7))
    return np.asarray(p)[seen], mesh.face_normals[f][seen]


def fit(a: np.ndarray, b: np.ndarray):
    """Scale, turn and shift that bring points a onto their partners b (Umeyama)."""
    ca, cb = a.mean(0), b.mean(0)
    u, s, vt = np.linalg.svd((b - cb).T @ (a - ca))
    d = np.array([1, 1, np.sign(np.linalg.det(u @ vt))])
    R = (u * d) @ vt
    k = (s * d).sum() / ((a - ca) ** 2).sum()
    return k, R, cb - k * R @ ca


def align(model: np.ndarray, truth: np.ndarray):
    """ICP from 12 turns about Z, matching both ways (one way only would let the scale shrink onto a patch)."""
    tree = cKDTree(truth)

    def icp(m, t, t_tree, k, R, shift, rounds):
        for _ in range(rounds):
            x = k * m @ R.T + shift
            d1, i = t_tree.query(x)
            d2, j = cKDTree(x).query(t)
            a, b = d1 <= np.quantile(d1, 0.9), d2 <= np.quantile(d2, 0.9)
            k, R, shift = fit(np.vstack([m[a], m[j[b]]]), np.vstack([t[i[a]], t[b]]))
        x = k * m @ R.T + shift
        return np.minimum(t_tree.query(x)[0], 0.2 * np.ptp(t)).mean() + np.minimum(cKDTree(x).query(t)[0], 0.2 * np.ptp(t)).mean(), k, R, shift

    m, t = model[::8], truth[::8]
    small = cKDTree(t)
    middle = lambda p: np.r_[(p.min(0) + p.max(0))[:2] / 2, p[:, 2].min()]
    tries = []
    for turn in range(0, 360, 30):
        R = trimesh.transformations.rotation_matrix(np.radians(turn), (0, 0, 1))[:3, :3]
        tries.append(icp(m, t, small, 1.0, R, middle(truth) - middle(model @ R.T), 25))
    _, k, R, shift = min(tries, key=lambda r: r[0])
    return icp(model, truth, tree, k, R, shift, 15)[1:]


def score(model: trimesh.Trimesh, truth: trimesh.Trimesh) -> dict:
    size = float(np.max(truth.extents))
    t, (t_all, t_faces) = cloud(truth, 30_000, 1)[0], cloud(truth, 250_000, 2)
    m = cloud(model, 30_000, 3)[0]
    k, R, shift = align(m, t)
    placed = model.copy()
    placed.vertices = k * model.vertices @ R.T + shift
    (m, m_faces), m_all = cloud(placed, 30_000, 3), cloud(placed, 250_000, 4)[0]
    (d_model, near), d_truth = cKDTree(t_all).query(m), cKDTree(m_all).query(t)[0]
    off = np.degrees(np.arccos(np.clip((m_faces * t_faces[near]).sum(1), -1, 1)))  # lumps and dents tilt the surface even where it is in place
    out = {}
    for suffix, tol in (("", TOL), ("_1pc", FINE)):
        a, c = float(np.mean(d_model <= tol * size)), float(np.mean(d_truth <= tol * size))
        out |= {f"accurate{suffix}": round(100 * a, 1), f"complete{suffix}": round(100 * c, 1), f"score{suffix}": round(200 * a * c / max(a + c, 1e-9), 1)}
    own = np.ptp(model.vertices @ R.T, axis=0)  # the size the app gave it, along the true item's sides
    return out | {"error_mm": round(float((d_model.mean() + d_truth.mean()) / 2), 2), "uneven_deg": np.round(np.percentile(off, [50, 90]), 1).tolist(),
                  "holes": (2 - model.euler_number) // 2 if model.is_watertight else None, "true_wdh": np.round(truth.extents, 1).tolist(),
                  "model_wdh": np.round(own, 1).tolist(), "fit_scale": round(float(k), 3)}


def self_check() -> None:
    bowl = lathe(bowl_outline())
    assert bowl.is_watertight and abs(bowl.extents[0] - 140) < 1 and abs(bowl.extents[2] - 76) < 1.5
    moved = bowl.copy()
    moved.apply_transform(trimesh.transformations.rotation_matrix(np.radians(77), (0, 0, 1)))
    moved.apply_scale(1.04)
    moved.apply_translation((30, -20, 3))
    same, lump = score(moved, bowl), score(lathe(bowl_outline(hollow=False)), bowl)
    print(json.dumps({"itself": same}), json.dumps({"lump": lump}), sep="\n")
    assert same["score"] > 99 and same["score_1pc"] > 97 and same["error_mm"] < 0.5, same
    assert lump["score"] < 70, lump
    print("self-check passed")


def built_model(dst: Path, report: dict) -> trimesh.Trimesh:
    """The cached model (see-through parts too), in the report's millimetres."""
    z = np.load(dst / "cache" / "model.npz", allow_pickle=False)
    v = np.vstack([z["verts"], z["glass_verts"]])
    f = np.vstack([z["faces"], z["glass_faces"] + len(z["verts"])])
    return trimesh.Trimesh(v * (report["size"]["height"] / np.ptp(v[:, 2])), f, process=False)


def build(name: str, a: argparse.Namespace) -> dict:
    dst = a.work / name
    known = json.loads((dst / "scan.json").read_text("utf-8"))["known"]
    t0 = time.perf_counter()
    code, peaks = peak_run([sys.executable, "-c", FEW_CORES, str(a.cores), str(HERE.parent / "src" / "main.py"), "build", str(dst), "--quality", a.quality,
                            "--power", "full", "--force", "--no-box", "--formats", "glb,stl", "--progress-json", "--no-gpu", "--known", known],
                           a.work / f"{name}.log")
    row = {"item": name, "exit": code, "total_s": round(time.perf_counter() - t0), "peak_gb": max(peaks.values(), default=0), "peaks": peaks}
    rep = dst / "out" / "report.json"
    if not (rep.exists() and (dst / "cache" / "model.npz").exists()):
        return row | {"score": 0.0}
    r = json.loads(rep.read_text("utf-8"))
    mesh = ITEMS[name][0]()
    return row | score(built_model(dst, r), mesh) | {"verdict": (r.get("verdict") or {}).get("status"), "size": r["size"], "times": r.get("times_s"),
                                                     "photos": f"{r['photos']['used']}/{r['photos']['total']}"}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path)
    p.add_argument("--only", default="")
    p.add_argument("--quality", default="normal")
    p.add_argument("--cores", type=int, default=2)
    p.add_argument("--make-only", action="store_true")
    p.add_argument("--self-check", action="store_true")
    a = p.parse_args()
    if a.self_check:
        return self_check()
    if not a.work:
        p.error("--work is needed")
    a.work = a.work.resolve()
    cv2.setNumThreads(1)
    if OWN_BLAS:
        del os.environ["OPENBLAS_NUM_THREADS"]  # read by numpy already; the build must not inherit it
    scores = {}
    for name in (n for n in ITEMS if a.only in n):
        t0 = time.perf_counter()
        if not (a.work / name / "scan.json").exists():
            make_scan(name, a.work / name)
        print(f"{name}: photos made in {time.perf_counter() - t0:.0f} s", file=sys.stderr, flush=True)
        if not a.make_only:
            row = build(name, a)
            scores[name] = row.get("score", 0.0)
            print(json.dumps(row), flush=True)
    if scores:
        worst = min(scores, key=scores.get)
        print(json.dumps({"mean_score": round(float(np.mean(list(scores.values()))), 1), "worst_score": scores[worst], "worst": worst}))


if __name__ == "__main__":
    main()

import cv2
import numpy as np
import pytest

import cutout
import depth
import mesh

K = np.array([[700.0, 0, 320], [0, 700, 240], [0, 0, 1]])
BALL = np.array([0.0, 0, 1])  # radius 1, on the table Z = 0


def look_at(c, target):
    z = (target - c) / np.linalg.norm(target - c)
    x = np.cross(z, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    r = np.stack([x, np.cross(z, x), z])
    return r, -r @ c


def trace(cam, k, w, h):
    """(depth, on the ball) of a ball on a table."""
    r, t = cam
    ys, xs = np.mgrid[:h, :w]
    ray = np.stack([(xs - k[0, 2]) / k[0, 0], (ys - k[1, 2]) / k[1, 1], np.ones(xs.shape)], -1) @ r
    c = -r.T @ t
    with np.errstate(invalid="ignore", divide="ignore"):
        a, b = (ray**2).sum(-1), ray @ (c - BALL)
        ball = (-b - np.sqrt(b * b - a * (((c - BALL) ** 2).sum() - 1))) / a
        table = np.where(ray[..., 2] < 0, -c[2] / ray[..., 2], 50)
    return np.where(ball > 0, ball, np.minimum(table, 50)), ball > 0


class Fake:
    """Sees the true depths, but bent and in a scale of its own in every photo, like the real model."""

    gpu = False

    def __init__(self):
        self.n = 0

    def look(self, photos, cams, ks):
        out = []
        for cam, k in zip(cams, ks):
            self.n += 1
            ys, xs = np.mgrid[:depth.SIDE, :depth.SIDE] / depth.SIDE
            bend = 0.03 * np.sin(3 * xs + self.n) * np.cos(2 * ys + 2 * self.n)
            out.append((trace(cam, k, depth.SIDE, depth.SIDE)[0] * np.exp(bend) * (0.5 + 0.1 * (self.n % 5))).astype(np.float32))
        return np.stack(out)


@pytest.fixture(scope="module")
def scene():
    cams = [look_at(np.array([6 * np.cos(a) * np.cos(e), 6 * np.sin(a) * np.cos(e), 1 + 6 * np.sin(e)]), BALL)
            for e in (0.3, 0.8) for a in np.linspace(0, 2 * np.pi, 10, endpoint=False)]
    ks = [K] * len(cams)
    points, obs_pt, obs_img = [], [], []  # matched points: on the table only, as with a plain ball
    rng = np.random.default_rng(0)
    for i, cam in enumerate(cams):
        d, on = trace(cam, K, 640, 480)
        for y, x in rng.permutation(np.argwhere(~on & (d < 9)))[:60]:
            obs_pt.append(len(points))
            obs_img.append(i)
            points.append((np.linalg.inv(K) @ [x, y, 1] * d[y, x] - cam[1]) @ cam[0])
    images = [np.full((480, 640, 3), 120, np.uint8)] * len(cams)  # nothing at all to match
    masks = [trace(c, K, 640, 480)[1].astype(np.uint8) * 255 for c in cams]
    return images, cams, ks, masks, np.array(points), np.array(obs_pt), np.array(obs_img)


def test_a_turned_camera_sees_the_same_points(scene):
    images, cams, ks, masks, *_ = scene
    cam, k = depth.aim(cams[3], K, BALL, 1.0)
    m = depth.turned(masks[3], cams[3], K, cam, k, depth.SIDE, 0) > 127
    true = trace(cam, k, depth.SIDE, depth.SIDE)[1]
    assert (m & true).sum() / (m | true).sum() > 0.98
    assert np.allclose(mesh.project(BALL[None], *cam, k)[0], (depth.SIDE - 1) / 2)


@pytest.mark.parametrize("n", [5, 7, 40])
def test_every_photo_gets_a_full_group(n):
    v = np.random.default_rng(n).normal(size=(n, 3))
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    found = depth.groups(dict(enumerate(v)), 24)
    assert all(len(set(g)) == depth.GROUP for g in found) and len({i for g in found for i in g}) >= min(n, 24)


@pytest.mark.parametrize("floor", [True, False])
def test_finds_a_plain_item_on_its_table(scene, floor):
    images, cams, ks, masks, *points = scene
    boxes = [cv2.boundingRect(m) for m in masks]
    pts, table = depth.stands(Fake(), images, cams, ks, *points, boxes, floor)
    assert table  # also when it was not known where it is
    assert np.abs(np.linalg.norm(pts[pts[:, 2] > 0.3] - BALL, axis=1) - 1).max() < 0.25
    assert pts[:, 2].max() > 1.8 and -0.05 < pts[:, 2].min() < 0.5 and np.abs(pts[:, :2]).max() < 1.3


def form_of_the_ball(scene, back=0, rim=0):
    """How far off its form is, held by 20 measured spots per photo, `back` of them seen through it on its far side, and `rim` sure ones."""
    images, cams, ks, masks, *_ = scene
    rng, at, sure = np.random.default_rng(0), {}, {}
    for i, cam in enumerate(cams):
        d, on = trace(cam, K, 640, 480)
        ys, xs = rng.permutation(np.argwhere(on))[:20 + rim].T
        p = (np.column_stack([xs, ys, np.ones(20 + rim)]) @ np.linalg.inv(K).T * d[ys, xs, None] - cam[1]) @ cam[0]
        eye = -cam[0].T @ cam[1]
        ray = (p - eye) / np.linalg.norm(p - eye, axis=1)[:, None]
        far = p - 2 * ((p - BALL) * ray).sum(1)[:, None] * ray  # where the line of sight leaves the ball
        at[i], sure[i] = np.vstack([far[:back], p[back:20]]), p[20:]
    look = {i: (-c[0].T @ c[1] - BALL) / np.linalg.norm(-c[0].T @ c[1] - BALL) for i, c in enumerate(cams)}
    found = depth.form(Fake(), images, cams, ks, masks, list(range(len(cams))), BALL, 1.2, look, at, sure)
    off = []
    for cam, k, d in found.values():
        true, on = trace(cam, k, *d.shape[::-1])
        off.append(np.nanmedian(np.where(on & (d > 0), np.abs(d - true), np.nan)))
    assert len(found) >= 12
    return np.median(off)


def test_gives_a_plain_item_its_form(scene):
    assert form_of_the_ball(scene) < 0.06  # 3 % of its size; the model alone is up to 3 % of the distance (0.18) off


def test_the_back_of_a_clear_item_does_not_pull_its_front_in(scene):
    """Real clear bottle: its back was measured through its front, the form was pulled in there by 13 % of its size, and the base was torn."""
    assert form_of_the_ball(scene, back=18, rim=12) < 0.03


@pytest.mark.parametrize("fails", ["open", "run"])
def test_a_graphics_card_that_fails_hands_over_to_the_processor(monkeypatch, fails):
    ort = pytest.importorskip("onnxruntime")
    opened = []

    class Session:
        def __init__(self, file, options, providers, **how):
            self.card = providers != ["CPUExecutionProvider"]
            opened.append(self.card)
            if self.card and fails == "open":
                raise RuntimeError("no memory")

        def run(self, names, given):
            if self.card:
                raise RuntimeError("driver fault")
            return ["answer"]

    monkeypatch.setattr(ort, "InferenceSession", Session)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    monkeypatch.setattr(cutout.Net, "fault", "")
    assert cutout.Net("a model", False).run(None, {}) == ["answer"] and opened == [False] and not cutout.Net.fault  # box not ticked: the card is not asked
    assert cutout.Net("a model", True).run(None, {}) == ["answer"] and opened == [False, True, False] and cutout.Net.fault
    cutout.Net("the next model", True)  # it is not tried again in this build
    assert opened[3:] == [False]


def test_a_full_pc_or_a_missing_file_is_no_crash(monkeypatch):
    monkeypatch.setattr(cutout.syscheck, "ram_gb", lambda: (4.0, 0.3))
    assert not cutout.ready([], 0.6, "depth") and cutout.ready([], 0.2, "depth")
    assert not cutout.ready(["no such file"], 0.0, "depth")

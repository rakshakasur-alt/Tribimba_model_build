"""The AI cut-out: which of the model's answers is taken, how the photos correct each other, and the way back to colour."""

import cv2
import numpy as np
import pytest
from test_pipeline import _texture
from test_sfm import look_at

import cutout
import mesh

W, H = 640, 480
K = np.array([[600.0, 0, W / 2], [0, 600, H / 2], [0, 0, 1]])


def _ball(r, t, radius):
    z = np.linalg.norm(t)
    c = K @ t
    return cv2.circle(np.zeros((H, W), np.uint8), (round(c[0] / c[2]), round(c[1] / c[2])), round(600 * radius / np.sqrt(z * z - radius * radius)), 255, -1)


class Fake:
    """Answers like the real model: a part, the whole item, the item with the table; in some photos the "whole" is wrong."""

    gpu = False

    def __init__(self, wrong=()):
        self.n, self.wrong = 0, wrong

    def look(self, crop):
        return {"crop": crop}

    def cut(self, seen, box, points, size):
        red = np.where(seen["crop"][..., 2] > 200, 255, 0).astype(np.uint8)
        part = red.copy()
        part[: red.shape[0] // 2] = 0
        self.n += 1
        table = np.full_like(red, 255)
        return [table, table, table] if self.n in self.wrong else [part, red, table]


@pytest.fixture
def scene():
    rng, cams, images = np.random.default_rng(0), [], []
    for i, az in enumerate(np.linspace(0, 2 * np.pi, 16, endpoint=False)):
        e = np.radians(15 + 30 * (i % 2))
        r, t = look_at(6 * np.array([np.cos(e) * np.sin(az), -np.cos(e) * np.cos(az), np.sin(e)]), np.zeros(3))
        img = np.full((H, W, 3), 90, np.uint8)
        img[_ball(r, t, 1.0) > 0] = (0, 0, 255)
        cams.append((r, t))
        images.append(img)
    p = rng.normal(size=(900, 3))
    ball = p / np.linalg.norm(p, axis=1)[:, None]
    stray = rng.uniform([-3, -3, -1.2], [3, 3, -1], (60, 3))  # on the table, taken for the item
    return images, cams, [K] * len(cams), np.vstack([ball, stray])


def test_takes_the_whole_item_and_corrects_a_wrong_photo(scene):
    images, cams, ks, pts = scene
    masks, lo, hi = cutout.make_masks(Fake(wrong=(3, 9)), images, cams, ks, pts, pts, floor=False)
    for m, c in zip(masks, cams):
        assert cutout._iou(m, _ball(*c, 1.0)) > 0.9
    assert (np.abs(lo + 1) < 0.35).all() and (np.abs(hi - 1) < 0.35).all(), (lo, hi)
    assert cutout.agreement(masks, cams, ks, lo, hi) > 0.85


def test_falls_back_to_colour(scene, monkeypatch):
    images, cams, ks, pts = scene
    right = [_ball(*c, 1.0) for c in cams]
    ask = lambda how="auto": cutout.best(how, lambda: (right, np.full(3, -1.2), np.full(3, 1.2)), images, cams, ks, pts, pts, False)[3]  # noqa: E731
    assert ask() == "colour"  # no model on this PC (conftest)
    monkeypatch.setattr(cutout, "load", lambda gpu: Fake())
    assert ask().startswith("AI") and ask("colour") == "colour"

    class Broken(Fake):
        def look(self, crop):
            raise MemoryError

    monkeypatch.setattr(cutout, "load", lambda gpu: Broken())
    assert ask() == "colour"

    class Guessing(Fake):
        def cut(self, seen, box, points, size):
            self.n += 1
            m = np.zeros(size[::-1], np.uint8)
            m[:, (self.n % 4) * size[0] // 4 :][:, : size[0] // 4] = 255
            return [m] * 3

    monkeypatch.setattr(cutout, "load", lambda gpu: Guessing())  # something else in every photo
    assert ask() == "colour"


@pytest.mark.skipif(not (cutout.folder() / "vision_encoder.onnx_data").exists(), reason="run python cutout.py first")
def test_the_real_model_finds_a_patterned_ball():
    rng = np.random.default_rng(0)
    img = cv2.resize(_texture(rng), (W, H)) // 4 + 40
    ball = cv2.circle(np.zeros((H, W), np.uint8), (330, 220), 110, 255, -1)
    img[ball > 0] = (60, 90, 220)
    m = cutout.Model(use_gpu=False)
    answers = m.cut(m.look(img), np.array([200.0, 90, 460, 350]), np.array([[330.0, 220], [300, 200], [360, 250], [330, 180]]), (W, H))
    assert max(cutout._iou(a, ball) for a in answers) > 0.95


def test_the_vote_leaves_out_what_does_not_fit(scene):
    images, cams, ks, _ = scene
    masks = [_ball(*c, 1.0) for c in cams]
    masks[4] = np.full((H, W), 255, np.uint8)
    lo, hi = np.full(3, -1.5), np.full(3, 1.5)
    out, _, _ = mesh.keep_agreeing(list(masks), mesh.rough_outlines(masks, cams, ks, lo, hi), cams, ks, lo, hi)
    assert out[4] is None and sum(m is None for m in out) == 1

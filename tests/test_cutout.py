"""The AI cut-out: which of the model's answers is taken, how the photos correct each other, and the way back to colour."""

import os
import subprocess
import sys
from pathlib import Path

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

    def __init__(self, wrong=()):
        self.n, self.looks, self.wrong = 0, 0, wrong

    def look(self, crop):
        self.looks += 1
        return {"crop": crop}

    def cut(self, seen, box, points, size):
        red = np.where(seen["crop"][..., 2] > 200, 255, 0).astype(np.uint8)
        part = red.copy()
        part[: red.shape[0] // 2] = 0
        self.n += 1
        table = np.full_like(red, 255)
        return [table, table, table] if self.n in self.wrong else [part, red, table], np.array([0.9, 0.9, 0.9])


@pytest.fixture
def scene():
    return _scene(16)


def _scene(n):
    rng, cams, images = np.random.default_rng(0), [], []
    for i, az in enumerate(np.linspace(0, 2 * np.pi, n, endpoint=False)):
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


def test_the_points_on_the_item_choose_the_answers(scene):
    """In 7 of 16 photos the model is surest of a scrap and offers the item only when it is told what belongs to it, in 3 it is surest of the
    table. The outlines alone would agree on scraps; the points matched on the item and on the table tell which answers are right."""
    images, cams, ks, pts = scene
    rng = np.random.default_rng(1)
    pts = np.vstack([pts[:900], np.column_stack([rng.uniform(-3, 3, (600, 2)), np.full(600, -1.0)])])
    seen = []
    for i, (r, t) in enumerate(cams):
        uv = mesh.project(pts, r, t, K)[0]
        away = np.linalg.norm(pts - (-r.T @ t), axis=1)
        ball = _ball(r, t, 1.0)[tuple(np.clip(uv.astype(int), 0, [W - 1, H - 1]).T[::-1])] > 0
        shown = ((uv >= 0) & (uv < [W, H])).all(1) & np.where(np.arange(len(pts)) < 900, away < 5.9, ~ball)
        seen.append(np.column_stack([np.flatnonzero(shown), np.full(shown.sum(), i)]))
    boxes = [cv2.boundingRect(_ball(*c, 1.0)) for c in cams]

    class Unsure(Fake):
        def cut(self, seen, box, points, size, beside=()):
            red = np.where(seen["crop"][..., 2] > 200, 255, 0).astype(np.uint8)
            if len(points) and len(beside):
                return [red], np.array([0.9])
            self.n += 1
            scrap, photo = red.copy(), (self.n - 1) // 2  # each photo is asked twice, with its box and with a wider one
            scrap[: int(0.7 * red.shape[0])] = 0
            table = np.full_like(red, 255)
            return ([scrap] * 3 if photo % 2 and photo < 14 else [table, red, scrap]), np.array([0.95, 0.5 if photo % 5 == 0 else 0.95, 0.4])

    masks, lo, hi = cutout.make_masks(Unsure(), images, cams, ks, pts, pts[:900], floor=False, boxes=boxes, seen_in=np.vstack(seen).T)
    assert min(cutout._iou(m, _ball(*c, 1.0)) for m, c in zip(masks, cams)) > 0.9
    assert (np.abs(lo + 1) < 0.35).all() and (np.abs(hi - 1) < 0.35).all(), (lo, hi)


def test_a_plain_lid_is_not_cut_off(scene):
    """The model also offers the item without its lid, which holds all the 3D points: the scan's boxes know better."""
    images, cams, ks, pts = scene
    body = pts[pts[:, 2] < 0.45]  # nothing to see on the top quarter
    boxes = [cv2.boundingRect(_ball(*c, 1.0)) for c in cams]

    class Lidless(Fake):
        def cut(self, seen, box, points, size):
            (_, red, table), sure = super().cut(seen, box, points, size)
            ys = np.flatnonzero(red.any(1))
            lidless = red.copy()
            lidless[: ys[0] + int(0.25 * len(ys))] = 0
            return [lidless, red, table], sure

    masks, _, _ = cutout.make_masks(Lidless(), images, cams, ks, body, body, floor=False, boxes=boxes)
    assert min(cutout._iou(m, _ball(*c, 1.0)) for m, c in zip(masks, cams)) > 0.9


def test_a_plain_item_on_a_patterned_cloth(scene):
    """A real mug: every 3D point was on the cloth, so the cloth was cut out with it."""
    images, cams, ks, _ = scene
    cloth = np.random.default_rng(0).uniform([-2, -2, -1.1], [2, 2, -1], (500, 3))
    boxes = [cv2.boundingRect(_ball(*c, 1.0)) for c in cams]
    model, asked = Fake(), []
    cut = model.cut
    model.cut = lambda seen, box, points, size: asked.append((box, points, size)) or cut(seen, box, points, size)
    masks, _, _ = cutout.make_masks(model, images, cams, ks, cloth, cloth, floor=False, boxes=boxes)
    assert not any(len(points) for _, points, _ in asked[:32])  # nothing on the cloth is pointed at
    for (box, _, _), (_, _, w, h) in zip(asked[::2], boxes):  # and the photo's own box is asked about, not the wider space of them all
        assert box[2] - box[0] < 1.18 * w and box[3] - box[1] < 1.18 * h
    assert min(cutout._iou(m, _ball(*c, 1.0)) for m, c in zip(masks, cams)) > 0.9


class Dish(Fake):
    """Real chicken on a red plate: the model also offers the food alone, and the plate without the food, whose box is that of the full one."""

    def cut(self, seen, box, points, size, beside=()):
        plate, food = (np.where(seen["crop"][..., k] > 200, 255, 0).astype(np.uint8) for k in (2, 1))
        return [food, plate, plate | food], np.array([0.9, 0.95, 0.85])


def _dish(cams, images):
    rng = np.random.default_rng(0)
    food = np.column_stack([rng.uniform(-0.3, 1.2, 900), rng.uniform(-0.4, 0.4, 900), rng.uniform(0.2, 0.3, 900)])  # flat, but not on the table
    food = food[np.linalg.norm(food, axis=1) < 0.99]  # up to the rim: the plate without it is no ring, but a crescent
    for (r, t), img in zip(cams, images):
        img[cv2.fillConvexPoly(np.zeros((H, W), np.uint8), cv2.convexHull(mesh.project(food, r, t, K)[0].astype(np.int32)), 255) > 0] = (0, 255, 0)
    return food


def test_a_plate_is_cut_out_with_its_food(scene):
    images, cams, ks, _ = scene
    food = _dish(cams, images)
    boxes = [cv2.boundingRect(_ball(*c, 1.0)) for c in cams]
    masks, _, _ = cutout.make_masks(Dish(), images, cams, ks, food, food, floor=False, boxes=boxes)
    assert min(cutout._iou(m, _ball(*c, 1.0)) for m, c in zip(masks, cams)) > 0.9


@pytest.mark.parametrize("lost", [False, True])
def test_one_drawn_box_is_followed_round(scene, lost):
    """An imported video: one box, drawn on the first photo, which sometimes could not be placed. The points on the food alone left out the plate."""
    images, cams, ks, _ = scene
    food = _dish(cams, images)
    drawn = [cv2.boundingRect(_ball(*cams[0], 1.0))] + [None] * (len(cams) - 1)
    placed = [None if lost and i == 0 else c for i, c in enumerate(cams)]
    masks, _, _ = cutout.make_masks(Dish(), images, placed, ks, food, food, floor=False, boxes=drawn)
    assert min(cutout._iou(m, _ball(*c, 1.0)) for m, c in zip(masks, placed) if c) > 0.9


def test_what_one_photo_loses_the_next_one_finds_again(scene):
    """Real potatoes in a steel bowl: the model stops just short of its box. Each photo was asked with the bounds of the last outline, and the
    bowl's rim was lost bit by bit, until only the potatoes were left."""
    class Short(Dish):
        def cut(self, seen, box, points, size, beside=()):
            (x0, y0, x1, y1), short = box, 0.015 * (box[2:] - box[:2]).max()
            held = cv2.rectangle(np.zeros(size[::-1], np.uint8), (int(x0 + short), int(y0 + short)), (int(x1 - short), int(y1 - short)), 255, -1)
            answers, sure = super().cut(seen, box, points, size)
            return [a & held for a in answers], sure

    images, cams, ks, _ = scene
    food = _dish(cams, images)
    drawn = [tuple(np.array(cv2.boundingRect(_ball(*cams[0], 1.0))) + [-5, -5, 10, 10])] + [None] * (len(cams) - 1)
    masks, _, _ = cutout.make_masks(Short(), images, cams, ks, food, food, floor=False, boxes=drawn)
    assert min(cutout._iou(m, _ball(*c, 1.0)) for m, c in zip(masks, cams)) > 0.93


def test_a_photo_whose_box_misses_a_part_takes_another_answer(scene):
    """Real tub from above: the live box ended above its base, and so did the outline. The others know better."""
    images, cams, ks, _ = scene
    cloth = np.random.default_rng(0).uniform([-2, -2, -1.1], [2, 2, -1], (500, 3))
    boxes = [cv2.boundingRect(_ball(*c, 1.0)) for c in cams]
    for i in (2, 9):
        x, y, w, h = boxes[i]
        boxes[i] = x, y, w, int(0.85 * h)

    class InBox(Fake):  # answers with what is inside the box
        def cut(self, seen, box, points, size):
            (_, red, _), sure = super().cut(seen, box, points, size)
            red[int(box[3]) + 1:] = 0
            return [red] * 3, sure

    model = InBox()
    masks, _, _ = cutout.make_masks(model, images, cams, ks, cloth, cloth, floor=False, boxes=boxes)
    assert min(cutout._iou(m, _ball(*c, 1.0)) for m, c in zip(masks, cams)) > 0.9
    assert model.looks == len(cams) and model.n == 4 * len(cams)  # looked at once each, although each is asked about four times


def test_a_box_around_only_a_part_cuts_nothing_off_the_others(scene):
    """Real medicine box: in 3 photos from above the live box held just the lid. Their outlines ended there, the check against the
    others was cut to the same box and saw nothing wrong, and the model lost a corner."""
    images, cams, ks, _ = scene
    cloth = np.random.default_rng(0).uniform([-2, -2, -1.1], [2, 2, -1], (500, 3))
    boxes = [cv2.boundingRect(_ball(*c, 1.0)) for c in cams]
    for i in (2, 9, 12):
        x, y, w, h = boxes[i]
        boxes[i] = x, y, w, int(0.55 * h)

    class InBox(Fake):
        def cut(self, seen, box, points, size):
            (_, red, _), sure = super().cut(seen, box, points, size)
            red[int(box[3]) + 1:] = 0
            return [red] * 3, sure

    masks, _, _ = cutout.make_masks(InBox(), images, cams, ks, cloth, cloth, floor=False, boxes=boxes)
    assert min(cutout._iou(m, _ball(*c, 1.0)) for m, c in zip(masks, cams)) > 0.9


def test_the_phones_white_frame_does_not_cut_the_item(scene):
    """Real tub from above: its base reached out of the phone's white frame, the live boxes ended on that frame, and with them the
    outlines: the model's base was torn off. Asked with a wider box, the model says more: that answer fits the other photos."""
    images, cams, ks, _ = scene
    cloth = np.random.default_rng(0).uniform([-2, -2, -1.1], [2, 2, -1], (500, 3))
    boxes, frame_end = [cv2.boundingRect(_ball(*c, 1.0)) for c in cams], 0.65
    low = K.copy()
    low[1, 2] += 0.5 * H * (1 + frame_end) - (boxes[0][1] + 0.88 * boxes[0][3])  # the item a bit lower, so the frame cuts its base off
    images, ks, whole = list(images), list(ks), {}
    for i in (2, 9, 12):
        ks[i] = low
        shift = np.float32([[1, 0, 0], [0, 1, low[1, 2] - K[1, 2]]])
        images[i] = cv2.warpAffine(images[i], shift, (W, H), borderValue=(90, 90, 90))
        whole[i] = (images[i][..., 2] > 200).astype(np.uint8)
        x, y, w, h = cv2.boundingRect(whole[i])
        boxes[i] = x, y, w, int(0.5 * H * (1 + frame_end)) - y
        assert 0.8 * h < boxes[i][3] < 0.93 * h and cutout._open_sides(boxes[i], (W, H)).tolist() == [False, False, False, True]

    class Boxed(Fake):
        def cut(self, seen, box, points, size):
            answers, sure = super().cut(seen, box, points, size)
            for m in answers:
                m[int(box[3] + 0.02 * (box[3] - box[1])):] = 0
            return answers, sure

    masks, _, _ = cutout.make_masks(Boxed(), images, cams, ks, cloth, cloth, floor=False, boxes=boxes)
    for i, m in whole.items():
        assert cutout._iou(masks[i], m) > 0.93


def _right(masks, cams):
    """The photos the model looked at have the ball's outline; that of the others only says where to look, so it holds all of it."""
    itself = cutout.seen_itself(masks)
    true = [_ball(*c, 1.0) for c in cams]
    assert min(cutout._iou(m, t) for m, t in zip(itself, true) if m is not None) > 0.9
    assert min(((m > 0) & (t > 0)).sum() / (t > 0).sum() for m, t in zip(masks, true)) > 0.98
    assert min(cutout._iou(m, t) for m, t in zip(masks, true)) > 0.7


def test_a_few_photos_tell_that_the_live_boxes_miss_a_part():
    """Real ornament under a glass dome, 49 photos: the boxes held one part or another of it. The 12 photos tried were counted as if all
    49 had been, so what stands there never won."""
    images, cams, ks, pts = _scene(48)
    boxes = []
    for i, c in enumerate(cams):
        x, y, w, h = cv2.boundingRect(_ball(*c, 1.0))
        boxes.append([(x, y, w, h // 2), (x, y + h // 2, w, h // 2), (x, y, w // 2, h), (x + w // 2, y, w // 2, h)][i // 4 % 4])

    class InBox(Fake):
        def cut(self, seen, box, points, size):
            (_, red, _), sure = super().cut(seen, box, points, size)
            inside = np.zeros_like(red)
            x0, y0, x1, y1 = np.maximum(box, 0).astype(int)
            inside[y0:y1 + 1, x0:x1 + 1] = red[y0:y1 + 1, x0:x1 + 1]
            return [inside] * 3, sure

    masks, _, _ = cutout.make_masks(InBox(), images, cams, ks, pts, pts, floor=False, boxes=boxes, stands=(pts[:900], True))
    _right(masks, cams)


def test_what_stands_there_is_not_exact():
    """Real clear bottle: the depths ended at its neck and the live boxes from above were far too wide, so the AI was asked about a
    bottle without its cap, and only once."""
    images, cams, ks, pts = _scene(24)
    boxes = [(x - 2 * w, y - h, 5 * w, 3 * h) for x, y, w, h in (cv2.boundingRect(_ball(*c, 1.0)) for c in cams)]
    model, asked = Fake(), []
    cut = model.cut
    model.cut = lambda seen, box, points, size: asked.append(box[3] - box[1]) or cut(seen, box, points, size)
    low = pts[:900][pts[:900, 2] < 0.75]
    masks, _, _ = cutout.make_masks(model, images, cams, ks, pts, pts, floor=False, boxes=boxes, stands=(low, True))
    full = np.median([cv2.boundingRect(_ball(*c, 1.0))[3] for c in cams])
    assert np.median(asked[::2]) > full and np.median(asked[1::2]) > 1.3 * full
    _right(masks, cams)


def test_the_answer_the_model_is_sure_of(scene):
    """Real headphones: with the cloth inside their loop they fill the box just as well, but the model itself had doubts."""
    _, cams, ks, _ = scene
    cloth = np.random.default_rng(0).uniform([-2, -2, -1.1], [2, 2, -1], (500, 3))
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, 200), np.linspace(0, 2 * np.pi, 40))
    ring = np.stack([(0.8 + 0.2 * np.cos(b)) * np.cos(a), (0.8 + 0.2 * np.cos(b)) * np.sin(a), 0.2 * np.sin(b)], -1).reshape(-1, 3)
    loops = [np.zeros((H, W), np.uint8) for _ in cams]
    for m, c in zip(loops, cams):
        for x, y in mesh.project(ring, *c, K)[0].astype(int):
            cv2.circle(m, (int(x), int(y)), 3, 255, -1)
    images = [np.where(m[..., None] > 0, (0, 0, 255), (90, 90, 90)).astype(np.uint8) for m in loops]

    class Unsure(Fake):
        def cut(self, seen, box, points, size):
            (_, red, _), _ = super().cut(seen, box, points, size)
            return [cutout._filled(red), red, cutout._filled(red)], np.array([0.8, 0.9, 0.7])

    masks, _, _ = cutout.make_masks(Unsure(), images, cams, ks, cloth, cloth, floor=False, boxes=[cv2.boundingRect(m) for m in loops])
    assert min(cutout._iou(m, loop) for m, loop in zip(masks, loops)) > 0.92  # closed in the photos from above: 0.8


def test_leaves_the_photos_cannot_agree_on_stay(scene):
    """Real plant in a bottle: leaves are too thin and move, so all photos agreed on the bottle alone."""
    _, cams, ks, pts = scene
    rng, images, right = np.random.default_rng(3), [], []
    for r, t in cams:
        m = _ball(r, t, 1.0)
        x, y, w, h = cv2.boundingRect(m)
        way = rng.uniform(0, 2 * np.pi)
        cv2.line(m, (x + w // 2, y + h // 2), (int(x + w // 2 + 1.3 * w * np.cos(way)), int(y + h // 2 + 1.3 * w * np.sin(way))), 255, 24)
        images.append(np.where(m[..., None] > 0, (0, 0, 255), (90, 90, 90)).astype(np.uint8))
        right.append(m)

    class Two(Fake):
        def cut(self, seen, box, points, size):
            (_, red, _), _ = super().cut(seen, box, points, size)
            ball = cv2.morphologyEx(red, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61)))
            return [ball, red, ball], np.array([0.9, 0.9, 0.9])

    masks, _, _ = cutout.make_masks(Two(), images, cams, ks, pts, pts, floor=False, boxes=[cv2.boundingRect(m) for m in right])
    assert np.median([cutout._iou(m, whole) for m, whole in zip(masks, right) if m is not None]) > 0.94  # the ball alone: 0.89


def test_photos_that_agree_on_the_room_keep_their_first_outlines(scene, monkeypatch):
    """Real bag, 14 photos, all from one side: no photo told where it ends, so the shape they agreed on grew with every round until the
    walls of the room were a part of the model."""
    images, cams, ks, pts = scene
    monkeypatch.setattr(cutout, "_best", lambda kept, now, shape, photo: (np.full((H, W), 255, np.uint8), 0.9, 0.0))
    ball = pts[:900]
    masks, _, _ = cutout.make_masks(Fake(), images, cams, ks, ball, ball, floor=False, boxes=[cv2.boundingRect(_ball(*c, 1.0)) for c in cams])
    right = [cutout._iou(m, _ball(*c, 1.0)) for m, c in zip(masks, cams) if m is not None]
    assert len(right) == len(cams) and min(right) > 0.9  # without the check no outline is left


def test_a_loop_stays_open_and_a_plain_label_is_filled():
    """The brown curry in a white bowl on a brown table was taken for a hole through which the table shows, and the gap in a mug's handle for a part of it."""
    rng = np.random.default_rng(0)
    table, item = np.array([40, 80, 140]), np.array([200, 210, 220])
    ring = cv2.circle(np.zeros((400, 400), np.uint8), (200, 200), 150, 255, -1)
    cv2.circle(ring, (200, 200), 80, 0, -1)
    cv2.circle(ring, (320, 200), 4, 0, -1)  # a speck
    none = np.zeros((0, 2))

    def shows(inside, pts=none):
        photo = np.where(ring[..., None] > 0, item, table)
        photo[cv2.circle(np.zeros((400, 400), np.uint8), (200, 200), 79, 255, -1) > 0] = inside
        return cutout._whole(ring, pts, np.clip(photo + rng.normal(0, 3, photo.shape), 0, 255).astype(np.uint8))

    whole = shows(table)
    assert whole[200, 200] == 0 and whole[200, 320] == 255  # the opening stays, the speck goes
    assert shows([30, 60, 170])[200, 200] == 255 and shows([200, 60, 60])[200, 200] == 255 and shows(item)[200, 200] == 255  # a curry, a label, plain
    ys, xs = np.nonzero(ring >= 0)
    on = rng.permutation(len(xs))[:900]
    assert shows(table, np.column_stack([xs, ys])[on].astype(float))[200, 200] == 255  # as brown as the table, but points of the item are in it


def test_a_hole_is_filled_when_another_good_answer_does_so():
    """Brown bread on a steel tray, on a brown table: its colours say it is a hole. In another answer about the same photo it is not."""
    photo = np.full((400, 400, 3), 90, np.uint8)
    tray = cv2.circle(np.zeros((400, 400), np.uint8), (200, 200), 150, 255, -1)
    holed = cv2.circle(tray.copy(), (240, 200), 50, 0, -1)
    half = tray.copy()
    half[:, :200] = 0

    def said(*ms):
        packed = [np.packbits(m > 0, axis=1) for m in ms]
        return np.array([0, 0]), np.array([400, 400]), packed, [0.95, 0.9][: len(ms)], packed

    assert cutout._best(said(holed, tray), (None, 0), tray, photo)[0][200, 240] == 255
    assert cutout._best(said(holed, half), (None, 0), tray, photo)[0][200, 240] == 0  # only a bad answer fills it
    m, sure, _ = cutout._best(said(cv2.bitwise_not(tray)), (None, 0), tray, photo)  # it only showed what is around the item
    assert cutout._iou(m, tray) > 0.97 and sure == 0.5


def test_evened_light_takes_a_shadow_out():
    img = np.random.default_rng(0).integers(120, 180, (400, 400, 3)).astype(np.uint8)
    img[:, 200:] = img[:, 200:] // 3  # the flash's shadow
    apart = lambda x: abs(float(x[:, :150].mean()) - float(x[:, 250:].mean()))  # noqa: E731
    assert apart(cutout.evened(img)) < 0.65 * apart(img)


def test_the_space_the_boxes_leave_ends_at_the_table(scene):
    """Without photos from below, it reaches far under the item: cloth was cut out with a tumbler."""
    images, cams, ks, _ = scene
    boxes = [cv2.boundingRect(_ball(*c, 1.0)) for c in cams]
    up = [(r, t + r @ np.array([0, 0, -1.0])) for r, t in cams]  # the ball now stands on Z = 0
    cloth = np.random.default_rng(0).uniform([-2, -2, 0], [2, 2, 0.05], (500, 3))
    sizes = [(W, H)] * len(cams)
    assert cutout._item(cloth, cloth, up, ks, sizes, boxes, False)[1][:, 2].min() < 0
    core, space = cutout._item(cloth, cloth, up, ks, sizes, boxes, True)
    assert core is None and space[:, 2].min() > 0 and space[:, 2].max() > 1.8


def test_a_small_pc_asks_about_some_photos_only(scene, monkeypatch):
    images, cams, ks, pts = scene
    monkeypatch.setattr(cutout, "ASK", 9)
    model = Fake()
    masks, _, _ = cutout.make_masks(model, images, cams, ks, pts, pts, floor=False)
    assert model.looks == 9
    _right(masks, cams)


def test_falls_back_to_colour(scene, monkeypatch):
    images, cams, ks, pts = scene
    right = [_ball(*c, 1.0) for c in cams]
    ask = lambda how="auto": cutout.best(how, lambda: (right, np.full(3, -1.2), np.full(3, 1.2)), images, cams, ks, pts, pts, False)[3]  # noqa: E731
    assert ask() == cutout.NO_AI and ask("colour") == "colour"  # no model on this PC (conftest)
    monkeypatch.setattr(cutout, "load", lambda *_: Fake())
    assert ask().startswith("AI") and ask("colour") == "colour"

    class Broken(Fake):
        def look(self, crop):
            raise MemoryError

    monkeypatch.setattr(cutout, "load", lambda *_: Broken())
    assert ask() == "colour"

    class Guessing(Fake):
        def cut(self, seen, box, points, size):
            self.n += 1
            m = np.zeros(size[::-1], np.uint8)
            m[:, (self.n % 4) * size[0] // 4 :][:, : size[0] // 4] = 255
            return [m] * 3

    monkeypatch.setattr(cutout, "load", lambda *_: Guessing())  # something else in every photo
    assert ask() == "colour"


@pytest.mark.skipif(not all((cutout.folder() / f).exists() for f in cutout.FILES), reason="run python src/cutout.py first")
def test_the_real_model_finds_a_patterned_ball():
    rng = np.random.default_rng(0)
    img = cv2.resize(_texture(rng), (W, H)) // 4 + 40
    ball = cv2.circle(np.zeros((H, W), np.uint8), (330, 220), 110, 255, -1)
    img[ball > 0] = (60, 90, 220)
    m = cutout.Model()
    answers, sure = m.cut(m.look(img), np.array([200.0, 90, 460, 350]), np.array([[330.0, 220], [300, 200], [360, 250], [330, 180]]), (W, H))
    fits = [cutout._iou(a, ball) for a in answers]
    assert max(fits) > 0.95 and fits[int(np.argmax(sure))] > 0.85 and 0 < sure.max() <= 1.05  # the surest answer is not always its best: make_masks asks the other photos


@pytest.mark.skipif(sys.platform != "linux" or not all((cutout.folder() / f).exists() for f in cutout.FILES), reason="Linux with the AI files only")
def test_the_real_model_reads_no_memory_it_gave_back():
    """Linux fills such memory with junk when asked to (MALLOC_PERTURB_): the answer must stay the same. It was garbage in one start of four."""
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import cutout, numpy as np; "
            "print([float(np.abs(a).mean()) for a in cutout.Model().encoder.run(None, {'pixel_values': np.zeros((1, 3, 896, 896), np.float32)})])")
    said = [subprocess.run([sys.executable, "-c", code, str(Path(cutout.__file__).parent)], env={**os.environ, "MALLOC_PERTURB_": junk},
                           capture_output=True, text=True, check=True).stdout.splitlines()[-1] for junk in ("0", "90", "255")]
    assert len(set(said)) == 1 and "nan" not in said[0], said


def test_the_vote_leaves_out_what_does_not_fit(scene):
    images, cams, ks, _ = scene
    masks = [_ball(*c, 1.0) for c in cams]
    masks[4] = np.full((H, W), 255, np.uint8)
    lo, hi = np.full(3, -1.5), np.full(3, 1.5)
    out, _, _ = mesh.keep_agreeing(list(masks), mesh.rough_outlines(masks, cams, ks, lo, hi), cams, ks, lo, hi)
    assert out[4] is None and sum(m is None for m in out) == 1

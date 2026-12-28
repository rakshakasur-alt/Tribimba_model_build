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
    assert min(cutout._iou(m, _ball(*c, 1.0)) for m, c in zip(masks, cams)) > 0.9 and model.n == 2 * len(cams)  # nothing asked again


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


def test_where_the_phone_stopped_looking_the_other_photos_decide(scene):
    """Real tub from above: its base reached out of the phone's white frame, the live boxes ended on that frame, and with them the
    outlines: the model's base was torn off."""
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

        images[i][y + boxes[i][3]:, :, 2] = 90  # what the model answers ends there too, whatever box it is asked with
    masks, _, _ = cutout.make_masks(Fake(), images, cams, ks, cloth, cloth, floor=False, boxes=boxes)
    for i, m in whole.items():
        assert cutout._iou(masks[i], m) > 0.93


def test_a_few_photos_tell_that_the_live_boxes_miss_a_part():
    """Real ornament under a glass dome, 49 photos: the boxes held one part or another of it. The 12 photos tried were counted as if all
    49 had been, so what stands there never won."""
    images, cams, ks, pts = _scene(48)
    boxes = []
    for i, c in enumerate(cams):
        x, y, w, h = cv2.boundingRect(_ball(*c, 1.0))
        boxes.append([(x, y, w, h // 2), (x, y + h // 2, w, h // 2), (x, y, w // 2, h), (x + w // 2, y, w // 2, h)][i // 4 % 4])

    class InBox(Fake):
        gpu = True

        def cut(self, seen, box, points, size):
            (_, red, _), sure = super().cut(seen, box, points, size)
            inside = np.zeros_like(red)
            x0, y0, x1, y1 = np.maximum(box, 0).astype(int)
            inside[y0:y1 + 1, x0:x1 + 1] = red[y0:y1 + 1, x0:x1 + 1]
            return [inside] * 3, sure

    masks, _, _ = cutout.make_masks(InBox(), images, cams, ks, pts, pts, floor=False, boxes=boxes, stands=(pts[:900], True))
    assert min(cutout._iou(m, _ball(*c, 1.0)) for m, c in zip(masks, cams)) > 0.9


def test_what_stands_there_is_not_exact():
    """Real clear bottle: the depths ended at its neck and the live boxes from above were far too wide, so the AI was asked about a
    bottle without its cap, and only once."""
    images, cams, ks, pts = _scene(24)
    boxes = [(x - 2 * w, y - h, 5 * w, 3 * h) for x, y, w, h in (cv2.boundingRect(_ball(*c, 1.0)) for c in cams)]
    model, asked = Fake(), []
    model.gpu = True
    cut = model.cut
    model.cut = lambda seen, box, points, size: asked.append(box[3] - box[1]) or cut(seen, box, points, size)
    low = pts[:900][pts[:900, 2] < 0.75]
    masks, _, _ = cutout.make_masks(model, images, cams, ks, pts, pts, floor=False, boxes=boxes, stands=(low, True))
    full = np.median([cv2.boundingRect(_ball(*c, 1.0))[3] for c in cams])
    assert np.median(asked[::2]) > full and np.median(asked[1::2]) > 1.3 * full
    assert min(cutout._iou(m, _ball(*c, 1.0)) for m, c in zip(masks, cams)) > 0.9


def test_the_answer_the_model_is_sure_of(scene):
    """Real headphones: with the cloth inside their loop they fill the box just as well, but the model itself had doubts."""
    images, cams, ks, _ = scene
    cloth = np.random.default_rng(0).uniform([-2, -2, -1.1], [2, 2, -1], (500, 3))
    boxes = [cv2.boundingRect(_ball(*c, 1.0)) for c in cams]

    class Unsure(Fake):
        def cut(self, seen, box, points, size):
            (_, red, _), _ = super().cut(seen, box, points, size)
            notched = red.copy()  # open on one side, as a loop is
            x, y, w, h = cv2.boundingRect(red)
            notched[y + h // 3:y + h // 2, x + w // 2:] = 0
            return [red, notched, red], np.array([0.8, 0.9, 0.7])

    masks, _, _ = cutout.make_masks(Unsure(), images, cams, ks, cloth, cloth, floor=False, boxes=boxes)
    open_ = [cutout._iou(m, _ball(*c, 1.0)) < 0.96 for m, c in zip(masks, cams)]
    assert sum(open_) > 12


def test_a_loop_stays_open_and_a_plain_label_is_filled():
    ring = cv2.circle(np.zeros((400, 400), np.uint8), (200, 200), 150, 255, -1)
    cv2.circle(ring, (200, 200), 80, 0, -1)
    cv2.circle(ring, (320, 200), 4, 0, -1)  # a speck
    ys, xs = np.nonzero(ring)
    on = np.random.default_rng(0).permutation(len(xs))[:400]
    pts = np.column_stack([xs, ys])[on].astype(float)
    none = np.zeros(ring.shape, bool)
    whole = cutout._whole(ring, pts, none)
    assert whole[200, 200] == 0 and whole[200, 320] == 255  # the opening stays, the speck goes
    assert cutout._whole(ring, np.vstack([pts, [[200 + a, 200 + b] for a in range(-40, 41, 8) for b in range(-40, 41, 8)]]), none)[200, 200] == 255  # points in it
    assert cutout._whole(ring, pts[:5], none)[200, 200] == 255  # too few points to tell
    assert cutout._whole(ring, pts[:0], ~none)[200, 200] == 0  # but the table shows in it (plain headphones on a cloth)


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
    assert 9 <= model.n < len(cams)
    assert min(cutout._iou(m, _ball(*c, 1.0)) for m, c in zip(masks, cams)) > 0.85  # the others get the shape's outline


def test_falls_back_to_colour(scene, monkeypatch):
    images, cams, ks, pts = scene
    right = [_ball(*c, 1.0) for c in cams]
    ask = lambda how="auto": cutout.best(how, lambda: (right, np.full(3, -1.2), np.full(3, 1.2)), images, cams, ks, pts, pts, False)[3]  # noqa: E731
    assert ask() == cutout.NO_AI and ask("colour") == "colour"  # no model on this PC (conftest)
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
    answers, sure = m.cut(m.look(img), np.array([200.0, 90, 460, 350]), np.array([[330.0, 220], [300, 200], [360, 250], [330, 180]]), (W, H))
    fits = [cutout._iou(a, ball) for a in answers]
    assert max(fits) > 0.95 and fits[int(np.argmax(sure))] > 0.95 and 0 < sure.max() <= 1.05


def test_the_vote_leaves_out_what_does_not_fit(scene):
    images, cams, ks, _ = scene
    masks = [_ball(*c, 1.0) for c in cams]
    masks[4] = np.full((H, W), 255, np.uint8)
    lo, hi = np.full(3, -1.5), np.full(3, 1.5)
    out, _, _ = mesh.keep_agreeing(list(masks), mesh.rough_outlines(masks, cams, ks, lo, hi), cams, ks, lo, hi)
    assert out[4] is None and sum(m is None for m in out) == 1

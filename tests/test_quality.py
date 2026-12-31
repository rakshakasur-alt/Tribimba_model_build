"""The check of a finished model: right models pass, wrong ones are caught, and what the user is told."""

import cv2
import numpy as np
import pytest
import trimesh
from test_pipeline import BOX, K, _render, _texture
from test_sfm import look_at

import quality


@pytest.fixture(scope="module")
def shots():
    """A box photographed from 24 places, its exact shape, cameras and cut-outs."""
    rng = np.random.default_rng(3)
    cloth, textures = np.full((1000, 1000), 128, np.uint8), [_texture(rng) for _ in range(5)]
    box = trimesh.creation.box(BOX)
    box.apply_translation([0, 0, BOX[2] / 2])
    target, cams, photos, masks = np.array([0, 0, 50.0]), [], [], []
    for elev, n in ((15, 14), (45, 10)):
        for az in np.radians(np.linspace(0, 360, n, endpoint=False) + elev):
            e = np.radians(elev)
            r, t = look_at(target + 450 * np.array([np.cos(e) * np.sin(az), -np.cos(e) * np.cos(az), np.sin(e)]), target)
            cams.append((r, t))
            photos.append(_render(r, t, cloth, textures, rng))
            pc = box.vertices @ r.T + t
            hull = cv2.convexHull((pc[:, :2] / pc[:, 2:] * K[0, 0] + K[:2, 2]).astype(np.float32)).astype(np.int32)
            masks.append(cv2.fillConvexPoly(np.zeros(photos[0].shape[:2], np.uint8), hull, 255))
    return np.array(box.vertices), np.array(box.faces), cams, lambda i: (photos[i], K), masks


def check(shots, verts=None, cams=None, get_image=None):
    v, f, c, g, m = shots
    fit = quality.photo_fit(v if verts is None else verts, f, cams or c, get_image or g, m)
    return quality.verdict(fit, len(c), len(c), len(c))


def test_the_right_shape_is_good(shots):
    v = check(shots)
    assert v["status"] == quality.GOOD and not v["problems"] and v["fit"] > 0.85 and v["outline"] > 0.93, v


@pytest.mark.parametrize("wrong", ["swollen", "half", "turned", "elsewhere"])
def test_wrong_models_are_never_good(shots, wrong):
    verts, _, cams, _, _ = shots
    mid = verts.mean(0)
    if wrong == "swollen":
        v = check(shots, verts=(verts - mid) * 1.2 + mid)
    elif wrong == "half":
        v = check(shots, verts=verts * [1, 1, 0.5])
    elif wrong == "elsewhere":
        v = check(shots, verts=verts + [0, 0, 5000])
    else:  # half of the photos placed 6° round the item: each half agrees with itself
        q = cv2.Rodrigues(np.array([0, 0, np.radians(6)]))[0]
        v = check(shots, cams=[(r @ q, t) if i % 2 else (r, t) for i, (r, t) in enumerate(cams)])
    assert v["status"] != quality.GOOD and v["problems"], v
    if wrong != "turned":
        assert v["status"] == quality.FAILED, v


def test_a_model_you_can_see_through_is_failed(shots):
    """Everything that is left matches the photos: only the missing part gives it away (a bowl built without its base)."""
    v, f, cams, get_image, masks = shots
    sides = np.abs(trimesh.Trimesh(v, f, process=False).face_normals[:, 1]) < 0.5
    fit = quality.photo_fit(v, f[sides], cams, get_image, masks)
    assert fit["hole"] > 0.15 and quality.photo_fit(v, f, cams, get_image, masks)["hole"] < 0.02
    assert "hole" in " ".join(quality.verdict({**fit, "fit": 0.9, "worst": 0.9, "outline": 0.95}, 24, 24, 24)["problems"])


def test_the_boxes_of_the_scan_show_a_missing_lid_and_added_background(shots):
    """Two real scans were called usable: a jar without its lid (every cut-out lacked it too) and a bag with the wall behind it."""
    verts, faces, cams, get_image, masks = shots
    boxes = [cv2.boundingRect(m) for m in masks]

    def ask(shape):  # the cut-outs made the same mistake as the model
        own = []
        for r, t in cams:
            pc = shape @ r.T + t
            hull = cv2.convexHull((pc[:, :2] / pc[:, 2:] * K[0, 0] + K[:2, 2]).astype(np.float32)).astype(np.int32)
            own.append(cv2.fillConvexPoly(np.zeros_like(masks[0]), hull, 255))
        fit = quality.photo_fit(shape, faces, cams, get_image, own, boxes)
        return quality.verdict({**fit, "fit": 0.9, "worst": 0.9, "outline": 0.95, "hole": 0.0}, 24, 24, 24)

    assert ask(verts)["status"] == quality.GOOD
    lidless = ask(verts * [1, 1, 0.7])
    assert lidless["status"] == quality.USABLE and "less high" in lidless["problems"][0]
    bare = ask((verts - verts.mean(0)) * 0.4 + verts.mean(0))
    assert bare["status"] == quality.FAILED and "More than half" in bare["problems"][0]
    big = ask((verts - verts.mean(0)) * 1.5 + verts.mean(0))
    assert big["status"] == quality.FAILED and "much larger" in big["problems"][0]


def test_a_missing_cable_does_not_fail_the_item(shots):
    """A real mouse with its cable round it: the mouse was fine and the model was called failed."""
    v, f, cams, get_image, masks = shots
    cabled = []
    for m in masks:
        x, y, w, h = cv2.boundingRect(m)
        loop = cv2.ellipse(np.zeros_like(m), (x + w // 2, y + h // 2), (int(1.4 * w), int(1.2 * h)), 0, 0, 360, 255, max(3, w // 12))
        cabled.append(cv2.line(loop, (x + w // 2, y + h // 2), (x + int(1.9 * w), y + h // 2), 255, max(3, w // 12)) | m)
    fit = quality.photo_fit(v, f, cams, get_image, cabled)
    assert fit["outline"] < quality.OUTLINE[0] < 0.9 < fit["body"]
    said = quality.verdict(fit, 24, 24, 24)
    assert said["status"] == quality.USABLE and "cable" in said["problems"][0]


def test_a_plain_item_is_not_called_good(shots):
    v = check(shots, get_image=lambda i: (np.full((960, 1280, 3), 200, np.uint8), K))
    assert v["fit"] is None and v["status"] == quality.USABLE and "too plain" in v["problems"][0]


def test_verdict_counts_photos_and_cut_outs():
    fit = {"fit": 0.9, "worst": 0.85, "outline": 0.96, "checked": 0.8, "tested": 12, "hole": 0.01}
    assert quality.verdict(fit, 60, 62, 60)["status"] == quality.GOOD
    few = quality.verdict(fit, 29, 92, 17)
    assert few["status"] == quality.FAILED and "29 of 92" in few["problems"][0]
    assert quality.verdict(fit, 50, 92, 50)["status"] == quality.USABLE
    assert quality.verdict(fit, 60, 62, 25)["status"] == quality.FAILED  # mostly without a cut-out
    gap = quality.verdict(fit, 60, 62, 60, (90, "Few photos of the back side. Rescan that side for a sharper result."))
    assert gap["status"] == quality.USABLE and len(gap["problems"]) == 1
    assert quality.verdict(fit, 60, 62, 60, (230, "No photos of the back side."))["status"] == quality.FAILED
    mesh_cup = {**fit, "fit": 0.3, "worst": 0.25}  # a wire mesh: only the picture disagrees
    assert quality.verdict(mesh_cup, 60, 62, 60)["status"] == quality.USABLE
    assert quality.verdict({**mesh_cup, "outline": 0.8}, 60, 62, 60)["status"] == quality.FAILED
    assert quality.verdict({**mesh_cup, "size": [0.87, 0.87]}, 60, 62, 60)["status"] == quality.FAILED  # a real mug without its handle
    assert quality.verdict({**mesh_cup, "fit": 0.13, "size": [0.43, 1.03]}, 60, 62, 60)["status"] == quality.USABLE  # a real clear bottle, in a box far too wide
    assert quality.verdict({**fit, "worst": 0.2}, 60, 62, 60)["status"] == quality.USABLE
    assert quality.verdict({**fit, "checked": 0.44}, 60, 62, 60)["status"] == quality.USABLE  # a known plain mug, its inside too shallow

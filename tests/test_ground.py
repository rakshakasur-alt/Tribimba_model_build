import cv2
import numpy as np
from test_sfm import look_at

import ground
import mesh

K = np.array([[500.0, 0, 200], [0, 500, 150], [0, 0, 1]])
CAMS = [look_at(8 * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]), np.zeros(3)) for e in (0.5, 0.9) for a in np.arange(0, 6.2, 0.45)]
LEAN = np.radians(5)  # what the cameras said was up is this far off, and the table is not at 0
TURN, SHIFT = np.array([[1, 0, 0], [0, np.cos(LEAN), -np.sin(LEAN)], [0, np.sin(LEAN), np.cos(LEAN)]]), np.array([0.3, -0.2, 4.0])


def photos(stains: float):
    """A plate of food, level and full of detail, 0.7 above a table with faint, wide stains. A patch of the table right beside it is in its shadow."""
    rng = np.random.default_rng(0)
    blur = lambda n, by: cv2.GaussianBlur(rng.normal(0, 1, (n, n)).astype(np.float32), (0, 0), by) * by * 3.5  # noqa: E731
    table, food = 150 + stains * blur(600, 9), 128 + 60 * blur(600, 2)
    table[330:440, 250:400] -= 2 * stains
    images, outlines, at = [], [], np.array([[0, 0], [600, 0], [600, 600], [0, 600]], np.float32)
    for n, cam in enumerate(CAMS):
        to = lambda z, half: mesh.project(np.array([[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]]), *cam, K)[0].astype(np.float32)  # noqa: E731,B023
        seen = cv2.warpPerspective(table, cv2.getPerspectiveTransform(at, to(0.0, 4)), (400, 300), borderValue=60)
        a = np.linspace(0, 2 * np.pi, 60)
        rims = np.vstack([np.column_stack([r * np.cos(a), r * np.sin(a), 0 * a + z]) for z, r in ((0.0, 0.7), (0.7, 1.2))])
        outline = cv2.fillConvexPoly(np.zeros((300, 400), np.uint8), cv2.convexHull(np.round(mesh.project(rims, *cam, K)[0]).astype(np.int32)), 255)
        seen = np.where(outline > 0, cv2.warpPerspective(food, cv2.getPerspectiveTransform(at, to(0.7, 1.5)), (400, 300)), seen)
        seen = seen + np.random.default_rng(n).normal(0, 1, seen.shape)
        images.append(cv2.cvtColor(np.clip(seen, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)), outlines.append(outline)
    return images, outlines


def found(stains):
    images, outlines = photos(stains)
    cams = [(r @ TURN.T, t - r @ TURN.T @ SHIFT) for r, t in CAMS]
    corners = np.array([[x, y, z] for x in (-1.2, 1.2) for y in (-1.2, 1.2) for z in (0, 0.7)]) @ TURN.T + SHIFT
    return ground.find(images, cams, [K] * len(cams), outlines, corners.min(0), corners.max(0))


def test_a_plain_table_is_found_by_its_faint_stains():
    """4 of 5 real dishes stood on a table without points: shadow and cloth were taken for the item, plates ended too low, bowls too high."""
    r, t = found(6)
    assert np.degrees(np.arccos(r[2] @ TURN[:, 2])) < 0.5
    assert abs((r @ SHIFT + t)[2]) < 0.024  # 1 % of the plate's width


def test_without_anything_to_see_no_table_is_claimed():
    """And above all not the food, which is level and has the most detail."""
    assert found(0) is None

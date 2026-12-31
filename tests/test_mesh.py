import cv2
import numpy as np
import pytest
import trimesh
from test_sfm import look_at

import mesh

R_MM = 50.0
CENTRE = np.array([0, 0, R_MM])
K = np.array([[800.0, 0, 320], [0, 800, 240], [0, 0, 1]])
FULL = np.ones((480, 640), np.float32)  # every depth counts fully


def _sphere_mask(r, t):
    """Exact silhouette of the sphere: fill the hull of many projected surface points."""
    u = np.random.default_rng(0).normal(size=(4000, 3))
    pts = CENTRE + R_MM * u / np.linalg.norm(u, axis=1, keepdims=True)
    uv, _ = mesh.project(pts, r, t, K)
    m = np.zeros((480, 640), np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.int32)), 255)
    return m


def test_carving_a_sphere():
    cams = []
    for elev, n in ((15, 12), (45, 8), (75, 4)):
        for az in np.linspace(0, 2 * np.pi, n, endpoint=False):
            e = np.radians(elev)
            c = CENTRE + 400 * np.array([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)])
            cams.append(look_at(c, CENTRE))
    masks = [_sphere_mask(r, t) for r, t in cams]
    lo, hi = CENTRE - 60, CENTRE + 60
    occ, origin, v = mesh.carve(masks, cams, [K] * len(cams), lo, hi, 64)
    m = mesh.to_mesh(occ, origin, v, flat_bottom=False)
    assert m.is_watertight
    vol = 4 / 3 * np.pi * R_MM**3
    assert vol * 0.9 < m.volume < vol * 1.3  # visual hull from 24 views is a little larger than the sphere
    assert np.allclose(m.bounds.mean(0), CENTRE, atol=3)
    assert np.allclose(m.bounds[1] - m.bounds[0], 2 * R_MM, rtol=0.1)
    # far from the item few photos look, so no outline cuts anything off there: the scraps are not the item
    occ, origin, v = mesh.carve(masks, cams, [K] * len(cams), CENTRE - 250, CENTRE + 250, 64)
    assert np.allclose(origin + np.argwhere(occ).min(0) * v, CENTRE - R_MM, atol=2 * v)
    assert np.allclose(origin + (np.argwhere(occ).max(0) + 1) * v, CENTRE + R_MM, atol=2 * v)


def test_flat_bottom_stays_watertight():
    """The outline hull goes on below the table top, as it does on real scans: the floor cuts it into a flat cap with no
    folds (squashing the part below onto the floor left ~150 broken edges, the holes users saw)."""
    v, n = 1.0, 80
    origin = np.array([0, 0, -20.0])  # z = 0 lies 20 voxels up the grid
    g = (np.mgrid[0:n, 0:n, 0:n].transpose(1, 2, 3, 0) + 0.5) * v + origin
    occ = (np.linalg.norm(g[..., :2] - [40, 40], axis=-1) < 25) & (g[..., 2] > -15) & (g[..., 2] < 30)  # upright cylinder
    m = mesh.to_mesh(occ, origin, v, flat_bottom=True, max_faces=5000)
    _, counts = np.unique(m.edges_sorted, axis=0, return_counts=True)
    assert m.is_watertight and np.all(counts == 2) and len(m.faces) <= 5000
    assert -v < m.bounds[0][2] < v  # the bottom sits on the floor
    bottom = m.vertices[:, 2] < m.bounds[0][2] + 0.01
    assert np.ptp(m.vertices[bottom, :2], 0).min() > 40  # a wide flat cap, not a point


def test_a_thin_floor_stays_closed():
    """Real tray: solid in the grid, but its floor was smoothed against the nothing below the table and tore."""
    occ = np.zeros((60, 60, 20))
    occ[5:55, 5:55, :2] = occ[5:55, 5:8, :9] = 1  # 2 voxels thin, and one side wall
    m = mesh.to_mesh(occ, np.zeros(3), 1.0, flat_bottom=True)
    assert m.is_watertight and m.euler_number == 2 and 1.5 < m.vertices[(np.abs(m.vertices[:, :2] - 30) < 15).all(1), 2].max() < 2.5


def _sphere_photo(r, t):
    """Ray-traced sphere with a smooth random 3D pattern on it (features ~5 mm, a few pixels at this distance)."""
    rng = np.random.default_rng(1)
    waves, phase = rng.normal(0, 0.6, (12, 3)), rng.uniform(0, 6.3, 12)
    ys, xs = np.mgrid[0:480, 0:640]
    rays = (np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], 1) @ np.linalg.inv(K).T) @ r  # world directions
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    c = -r.T @ t
    b = rays @ (c - CENTRE)
    disc = b * b - (np.sum((c - CENTRE) ** 2) - R_MM**2)
    hit = disc > 0
    p = c + (-b - np.sqrt(np.maximum(disc, 0)))[:, None] * rays
    val = 128 + 100 * np.tanh(np.sin(p @ waves.T + phase).sum(1) / 2)
    img = np.where(hit, val, 30).reshape(480, 640).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), hit.reshape(480, 640).astype(np.uint8) * 255


def test_unwrap_covers_every_triangle_once():
    import trimesh

    m = trimesh.creation.icosphere(subdivisions=5)  # 20,480 triangles: several pieces
    verts, faces = np.asarray(m.vertices, np.float32), np.asarray(m.faces)
    vmap, ind, uvs = mesh._unwrap(verts, faces)
    centres = lambda v, f: v[f].mean(1)[np.lexsort(v[f].mean(1).round(5).T)]
    assert len(ind) == len(faces) and np.allclose(centres(verts[vmap], ind), centres(verts, faces), atol=1e-4)
    assert uvs.min() >= 0 and uvs.max() <= 1
    q = uvs[ind]
    area = np.abs(np.linalg.det(q[:, 1:] - q[:, :1])).sum() / 2
    tri, _ = mesh._rasterise(uvs * 1024, ind, 1024)
    assert 0.4 < area < 1 and abs((tri >= 0).mean() - area) < 0.03  # nothing overlaps on the texture


@pytest.mark.parametrize("degrees, on_floor", [(4, False), (0, True)])
def test_a_leaning_or_turned_box_is_measured_along_its_sides(degrees, on_floor):
    """A box measured 4 degrees off level and turned 30: made level and square to the axes, its base cut flat and level, its
    true size kept. The same when the table was found: then it is level, but a real 89 x 40 box was reported as 80 x 86."""
    a, b = np.radians([degrees, 30])
    lean = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])  # upright -> as measured
    lean = lean @ np.array([[np.cos(b), -np.sin(b), 0], [np.sin(b), np.cos(b), 0], [0, 0, 1]])
    s = np.arange(-20, 20.1, 0.5)
    sides = [np.stack([g.ravel() for g in np.meshgrid(s, [e], np.arange(0, 60, 0.5))], 1) for e in (-20, 20)]
    top = np.stack([g.ravel() for g in np.meshgrid(s, s, [60.0])], 1)
    pts = np.concatenate([*sides, *(q[:, [1, 0, 2]] for q in sides), top]) @ lean.T
    cams, depths = [], {}
    for i, az in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False)):
        r, t = look_at(np.array([300 * np.cos(az), 300 * np.sin(az), 200]), np.array([0, 0, 30.0]))
        uv, z = mesh.project(pts, r, t, K)
        far = np.argsort(-z)  # nearest last: what is hidden behind it is overwritten
        d = np.full((480, 640), np.nan, np.float32)
        d[uv[far, 1].astype(int), uv[far, 0].astype(int)] = z[far]
        cams.append((r, t))
        depths[i] = (d, K, FULL)
    turn, low = mesh.stand(depths, cams, on_floor)
    assert np.degrees(np.arccos((turn @ lean)[2, 2])) < 0.5
    g = (np.mgrid[0:70, 0:70, 0:90].transpose(1, 2, 3, 0) + 0.5) - [35, 35, 20]
    q = g @ lean  # the same box, going on below its base as an outline shape does
    occ = (np.abs(q[..., :2]) < 20).all(-1) & (q[..., 2] < 60)
    m = mesh.to_mesh(occ, np.array([-35.0, -35, -20]), 1.0, flat_bottom=True, max_faces=5000, floor_z=low, turn=turn)
    base = m.vertices[m.vertices[:, 2] < m.bounds[0][2] + 0.3]
    assert m.is_watertight and np.ptp(base[:, :2], 0).min() > 35 and np.allclose(m.extents, [40, 40, 60], atol=1.5), m.extents


def test_painting_leaves_no_black():
    """Photos of a grey ball (200): every vertex and every texel, also those between the pieces, ends up that grey."""
    import trimesh

    m = trimesh.creation.icosphere(subdivisions=5, radius=R_MM)
    m.apply_translation(CENTRE)
    cams = [look_at(CENTRE + 400 * np.array([np.cos(a), np.sin(a), 0.4]), CENTRE) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
    grey = np.full((480, 640, 3), 200, np.uint8)
    vcol, verts, faces, uvs, tex = mesh.bake_texture(m, cams, lambda i: (grey, K), 0.5, 256)
    assert tex.shape == (256, 256, 3) and len(uvs) == len(verts) and len(faces) == len(m.faces)
    assert vcol.min() == 200 and tex.min() == 200 and tex.max() == 200


def test_a_hidden_side_has_no_hard_patches():
    """A ball, blue on its left and red on its right, seen from above only: its lower half passes smoothly from one to the other."""
    m = trimesh.creation.icosphere(subdivisions=5, radius=R_MM)
    m.apply_translation(CENTRE)
    cams = [look_at(CENTRE + 400 * np.array([np.cos(a), np.sin(a), 2.0]), CENTRE) for a in np.linspace(0, 2 * np.pi, 8, endpoint=False)]

    def get_image(i):
        r, t = cams[i]
        u, v = np.meshgrid(np.arange(640), np.arange(480))
        rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(K).T @ r
        c = -r.T @ t
        x = (c + rays * (np.linalg.norm(CENTRE - c) / np.linalg.norm(rays, axis=-1))[..., None])[..., 0]
        return np.where(x[..., None] < 0, np.uint8([200, 40, 40]), np.uint8([40, 40, 200])), K

    vcol, *_ = mesh.bake_texture(m, cams, get_image, 0.5, 256)
    low = m.vertices[:, 2] < CENTRE[2] - 0.6 * R_MM
    a, b = m.edges_unique[low[m.edges_unique].all(1)].T
    assert np.ptp(vcol[low, 0].astype(int)) > 60 and np.abs(vcol[a].astype(int) - vcol[b]).max() < 25


def test_a_photo_does_not_paint_what_another_part_hides():
    """A small plate in front of a big one, seen head-on: the big one's middle gets no colour from that photo."""
    def plate(half, x):
        g = np.linspace(-half, half, 21)
        y, z = (a.ravel() for a in np.meshgrid(g, g))
        i = np.arange(441).reshape(21, 21)
        a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[:-1, 1:], i[1:, :-1], i[1:, 1:]))
        return np.column_stack([np.full(441, x), y, z + 50]), np.concatenate([np.column_stack([a, b, c]), np.column_stack([b, d, c])])

    (v0, f0), (v1, f1) = plate(60, 0.0), plate(20, 30.0)
    verts, faces = np.vstack([v0, v1]).astype(np.float32), np.vstack([f0, f1 + len(v0)]).astype(np.int32)
    normals = np.tile(np.float32([1, 0, 0]), (len(verts), 1))
    n = len(verts)
    ids, corners = np.arange(n, dtype=np.int32), np.repeat(np.arange(n, dtype=np.int32)[:, None], 3, 1)
    cam = look_at(CENTRE + np.array([400.0, 0, 0]), CENTRE)
    photo = np.full((480, 640, 3), 200, np.uint8)
    _, seen = mesh.colour_points(ids, np.zeros((n, 2), np.uint16), corners, verts, normals, faces, [cam], lambda i: (photo, K), 0.5)
    y, z = v0[:, 1], v0[:, 2] - 50
    assert not seen[:len(v0)][(np.abs(y) < 18) & (np.abs(z) < 18)].any()  # behind the small plate
    assert seen[:len(v0)][(np.abs(y) > 30) | (np.abs(z) > 30)].all() and seen[len(v0):].all()


def test_the_rim_does_not_take_the_background():
    """A grey ball on red, its photos a little smaller than the model (as camera and shape errors make them): where another
    photo sees a spot, the red next to an outline does not get onto it."""
    m = trimesh.creation.icosphere(subdivisions=5, radius=R_MM)
    m.apply_translation(CENTRE)
    cams = [look_at(CENTRE + 400 * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]), CENTRE)
            for e in (0.2, 0.9) for a in np.linspace(0, 2 * np.pi, 10, endpoint=False) + e]

    def get_image(i):
        img = np.full((480, 640, 3), (0, 0, 255), np.uint8)
        img[cv2.erode(_sphere_mask(*cams[i]), np.ones((5, 5), np.uint8)) > 0] = 128
        return img, K

    vcol, *_ = mesh.bake_texture(m, cams, get_image, 0.5, 256)
    top = m.vertices[:, 2] > CENTRE[2]  # seen well by the cameras, all from above or level
    red = vcol[top, 2].astype(int) - vcol[top, 0]
    assert np.percentile(red, 99.5) < 12, np.percentile(red, [50, 99, 99.5, 100])


def test_colour_comes_from_the_item_only():
    """A plain bowl's foot took the table's colour: the model is a hair larger than the item there, and every photo shows the table beside it."""
    m = trimesh.creation.icosphere(subdivisions=5, radius=R_MM)
    m.apply_translation(CENTRE)
    cams = [look_at(CENTRE + 400 * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]), CENTRE)
            for e in (0.2, 0.9) for a in np.linspace(0, 2 * np.pi, 10, endpoint=False) + e]
    items = [cv2.erode(_sphere_mask(*c), np.ones((13, 13), np.uint8)) for c in cams]
    red = {}
    for outlines in (None, items):
        vcol, *_ = mesh.bake_texture(m, cams, lambda i: (np.where(items[i][..., None] > 0, 128, np.uint8([[[0, 0, 255]]])).astype(np.uint8), K), 0.5, 256, outlines=outlines)
        red[outlines is None] = (vcol[:, 2].astype(int) - vcol[:, 0] > 12).mean()
    assert red[True] > 0.02 and red[False] < 0.001, red


BOX = np.array([-40.0, -40, -30]), np.array([40.0, 40, 30])


def test_missing_low_photos_are_told():
    """Real bowls in videos: 104 photos, but only 10 from low down and all from one side. The app said nothing, and their feet were wrong."""
    around = lambda e, turns: [look_at(300 * np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]), np.zeros(3)) for a in turns]  # noqa: E731
    high, full = around(0.9, np.arange(0, 6.2, 0.2)), np.arange(0, 6.2, 0.5)
    assert "low down" in mesh.coverage_warning(high + around(0.4, full[:3]), *BOX)[1]
    assert mesh.coverage_warning(high + around(0.4, full), *BOX)[1] is None
    assert mesh.coverage_warning(high, BOX[0] * [1, 1, 0.1], BOX[1] * [1, 1, 0.1])[1] is None  # a wallet


def test_coverage_warning_finds_the_gap():
    cams = []
    for az in range(0, 360, 10):
        if 180 <= az < 260:
            continue  # nothing photographed from the back-left
        a = np.radians(az)
        c = np.array([500 * np.sin(a), -500 * np.cos(a), 200])
        cams.append(look_at(c, np.zeros(3)))
    degrees, w = mesh.coverage_warning(cams, *BOX)
    assert degrees < mesh.HALF and "back-left" in w and w.startswith("Few")
    degrees, w = mesh.coverage_warning(cams[:15], *BOX)
    assert degrees >= mesh.HALF and "only a guess" in w


def test_background_that_leaks_into_one_cut_out_is_removed_by_the_others(monkeypatch):
    """A bag of the item's own colour stands right behind it in one photo, and a solved point sits beside the item."""
    rng = np.random.default_rng(0)
    cams = [look_at(CENTRE + 400 * np.array([np.cos(np.radians(e)) * np.cos(a), np.cos(np.radians(e)) * np.sin(a), np.sin(np.radians(e))]), CENTRE)
            for e, n in ((20, 8), (55, 4)) for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]
    true = [_sphere_mask(r, t) > 0 for r, t in cams]
    images = []
    for i, m in enumerate(true):
        item = m.copy()
        if i == 2:
            ys, xs = np.nonzero(m)
            item[ys.min() + 20:ys.max() - 60, xs.max() - 30:xs.max() + 45] = True  # the bag
        images.append(np.clip(np.where(item[..., None], (190, 120, 40), (200, 205, 200)) + rng.normal(0, 6, (480, 640, 3)), 0, 255).astype(np.uint8))
    u = rng.normal(size=(60, 3))
    pts = np.vstack([CENTRE + R_MM * u / np.linalg.norm(u, axis=1, keepdims=True), CENTRE + [58, 0, 0]])
    ks, lo, hi = [K] * len(cams), CENTRE - 62, CENTRE + 62
    iou = lambda m, i: float(((m > 0) & true[i]).sum() / ((m > 0) | true[i]).sum())
    together, low, high = mesh.make_masks(images, cams, ks, lo + [0, 0, 5], hi - [0, 0, 25], pts)  # a region that stops short of the top
    assert high[2] > 2 * R_MM and np.all(low[:2] < -R_MM) and np.all(high[:2] > R_MM)  # is widened to the whole item
    monkeypatch.setattr(mesh, "MIN_AGREE", 99)  # each photo on its own
    alone, *_ = mesh.make_masks(images, cams, ks, lo, hi, pts)
    assert iou(alone[2], 2) < 0.85 < 0.9 < iou(together[2], 2)  # a bag of exactly the item's colour can still fill the margin next to it
    assert min(iou(m, i) for i, m in enumerate(together) if i != 2) > 0.95


def test_the_model_ends_at_the_lowest_surface_the_photos_measured():
    """No photo looks under the item: the outlines leave a cone there, which must not count as height."""
    r, t = look_at(np.array([400.0, 0, 100]), np.zeros(3))
    uv, z = mesh.project(np.array([[0, y, h] for y in np.arange(-20, 21, 0.4) for h in np.arange(0, 40, 0.4)]), r, t, K)  # a wall from z = 0 up
    d = np.full((480, 640), np.nan, np.float32)
    d[uv[:, 1].astype(int), uv[:, 0].astype(int)] = z
    _, low = mesh.stand({0: (d, K, FULL)}, [(r, t)])
    assert abs(low) < 1
    g = (np.mgrid[0:60, 0:60, 0:70].transpose(1, 2, 3, 0) + 0.5) - [30, 30, 25]
    rad = np.linalg.norm(g[..., :2], axis=-1)
    occ = (rad < 20 + np.minimum(g[..., 2], 0)) & (g[..., 2] < 40)  # a cylinder with a cone under it
    m = mesh.to_mesh(occ, np.array([-30.0, -30, -25]), 1.0, flat_bottom=True, floor_z=low)
    assert abs(np.ptp(m.vertices[:, 2]) - 40) < 1.5


def test_a_shrunk_photo_keeps_its_points_in_place():
    k = np.array([[1000.0, 0, 640], [0, 1000, 480], [0, 0, 1]])
    img = np.zeros((960, 1280), np.float32)
    img[400:408, 800:808] = 255  # its centre: (803.5, 403.5)
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(small)
    ray = np.linalg.inv(k) @ [803.5, 403.5, 1]
    assert mesh.scaled_k(k, 0.25) @ ray == pytest.approx([xs.mean(), ys.mean(), 1])


def test_a_glass_dome_the_depths_look_through_becomes_a_part_of_its_own():
    import trimesh

    k = np.array([[300.0, 0, 160], [0, 300, 120], [0, 0, 1]])
    cams = [look_at(np.array([300 * np.cos(a), 300 * np.sin(a), h])) for h in (40, 160) for a in np.linspace(0, 2 * np.pi, 10, endpoint=False)]
    masks = [np.where(np.hypot(*np.mgrid[-120:120, -160:160]) < 300 * 40 / np.sqrt(300 ** 2 + h ** 2 - 40 ** 2), 255, 0).astype(np.uint8)
             for h in (40, 160) for _ in range(10)]  # a ball of glass, radius 40
    lo, hi = np.full(3, -48.0), np.full(3, 48.0)
    inside = trimesh.creation.icosphere(3, 15)
    (verts, faces), bare = mesh.glass(inside, masks, cams, [k] * 20, lo, hi, np.eye(3), -48.0)
    assert len(faces) and abs(np.median(np.linalg.norm(verts, axis=1)) - 40) < 3
    assert mesh.glass(trimesh.creation.icosphere(3, 39), masks, cams, [k] * 20, lo, hi, np.eye(3), -48.0)[0] is None and bare > 0.5  # nothing is missing there

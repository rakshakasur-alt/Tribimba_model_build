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


def test_depth_maps_sharpen_the_hull():
    cams = []  # few photos: the outline hull alone stays visibly faceted (median error ~0.66 mm, fused ~0.37 mm)
    for elev, n in ((25, 6), (65, 3)):
        for az in np.linspace(0, 2 * np.pi, n, endpoint=False):
            e = np.radians(elev)
            cams.append(look_at(CENTRE + 400 * np.array([np.cos(e) * np.cos(az), np.cos(e) * np.sin(az), np.sin(e)]), CENTRE))
    images, masks = zip(*(_sphere_photo(r, t) for r, t in cams))
    ks = [K] * len(cams)
    occ, origin, v = mesh.carve(list(masks), cams, ks, CENTRE - 60, CENTRE + 60, 80)
    depths = mesh.depth_maps(list(images), cams, ks, list(masks), occ, origin, v, 640, 48, 22)
    assert depths, "a well-textured item must give depth maps"
    hull = mesh.to_mesh(occ, origin, v, flat_bottom=False)
    fused = mesh.to_mesh((1 - mesh.fuse(occ, origin, v, depths, cams)) / 2, origin, v, flat_bottom=False, max_faces=20_000)
    err = lambda m: np.median(np.abs(np.linalg.norm(m.vertices - CENTRE, axis=1) - R_MM))
    assert fused.is_watertight and len(fused.faces) <= 20_000
    assert err(fused) < 0.75 * err(hull) and err(fused) < 0.45, (err(fused), err(hull))  # 1.5 mm voxels
    plain = [cv2.cvtColor(np.where(m > 0, 150, 30).astype(np.uint8), cv2.COLOR_GRAY2BGR) for m in masks]
    assert not mesh.depth_maps(plain, cams, ks, list(masks), occ, origin, v, 640, 48, 22)  # nothing to match: build falls back to refine()


def test_fusing_smooths_noise_and_fills_gaps():
    """A flat top at z = 25 under an outline hull that reaches 28: noisy depths give a flat surface, a spot no photo could
    measure is bridged instead of standing up as a 3-voxel step."""
    rng, origin = np.random.default_rng(0), np.zeros(3)
    occ = np.zeros((60, 60, 40), bool)
    occ[5:55, 5:55, 5:28] = True
    cams, depths = [], {}
    for i, c in enumerate(np.array([[30, 20, 400], [60, 30, 400], [30, 60, 400], [0, 20, 400.0]])):
        r, t = look_at(c, np.array([30, 30, 25.0]))
        ys, xs = np.mgrid[0:480, 0:640]
        rays = np.stack([xs.ravel(), ys.ravel(), np.ones(xs.size)], 1) @ np.linalg.inv(K).T @ r
        z = (25 - c[2]) / rays[:, 2]  # depth where each pixel's ray meets the top
        hit = c + z[:, None] * rays
        z += rng.normal(0, 0.8, z.shape)
        z[(np.linalg.norm(hit[:, :2] - 30, axis=1) < 4) | (np.abs(hit[:, :2] - 30).max(1) > 25)] = np.nan
        cams.append((r, t))
        depths[i] = (z.reshape(480, 640).astype(np.float32), K, FULL)
    f = mesh.fuse(occ, origin, 1.0, depths, cams)[12:48, 12:48]
    top = f.shape[2] - 1 - np.argmax(f[:, :, ::-1] < 0, axis=2)
    a, b = (np.take_along_axis(f, (top + k)[..., None], 2)[..., 0] for k in (0, 1))
    height = top + 0.5 + a / (a - b)
    mid = np.median(height)  # the hull pulls it up a little
    assert 25 < mid < 26.7 and height.std() < 0.3 and height.max() - mid < 1.5, (mid, height.std(), height.max())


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


def test_coverage_warning_finds_the_gap():
    cams = []
    for az in range(0, 360, 10):
        if 180 <= az < 260:
            continue  # nothing photographed from the back-left
        a = np.radians(az)
        c = np.array([500 * np.sin(a), -500 * np.cos(a), 200])
        cams.append(look_at(c, np.zeros(3)))
    degrees, w = mesh.coverage_warning(cams, np.zeros(3))
    assert degrees < mesh.HALF and "back-left" in w and w.startswith("Few")
    degrees, w = mesh.coverage_warning(cams[:15], np.zeros(3))
    assert degrees >= mesh.HALF and "only a guess" in w


def test_free_space_opens_a_bowl_but_one_bad_point_cannot_tunnel():
    occ = np.ones((40, 40, 40), bool)  # the outline hull of a bowl: a solid block, 1 mm voxels from (0, 0, 0)
    rng = np.random.default_rng(0)
    floor = np.column_stack([rng.uniform(12, 28, 300), rng.uniform(12, 28, 300), np.full(300, 15.0)])  # inside floor at z=15
    bad = np.array([[20.0, 5.0, 5.0]])  # a wrong point deep in the solid side
    pts = np.vstack([floor, bad])
    cams = [look_at(np.array([20 + 30 * np.cos(a), 20 + 30 * np.sin(a), 120.0]), np.array([20, 20, 15.0])) for a in np.linspace(0, 6.28, 6, endpoint=False)]
    obs_pt = np.repeat(np.arange(len(pts)), len(cams))
    obs_img = np.tile(np.arange(len(cams)), len(pts))
    out = mesh.free_space(occ, np.zeros(3), 1.0, pts, obs_pt, obs_img, cams)
    assert out[18:22, 18:22, 26:40].mean() < 0.05  # air above the floor is cleared (lines stop 2 cells short)
    assert out[18:22, 18:22, :13].all()  # the floor and what's under it stay
    assert out[20, 3:8, 3:8].all()  # the lone bad point punched no tunnel at its own end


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


def test_snap_moves_a_swollen_surface_onto_the_depths():
    k, v = np.array([[300.0, 0, 160], [0, 300, 120], [0, 0, 1]]), 0.02
    cams, depths = [], {}
    ys, xs = np.mgrid[:240, :320]
    ray = np.stack([(xs - 160) / 300, (ys - 120) / 300, np.ones(xs.shape)], -1)
    for i, az in enumerate(np.linspace(0, 2 * np.pi, 16, endpoint=False)):
        r, t = look_at(np.array([4 * np.sin(az), -4 * np.cos(az), 1.0]), np.zeros(3))
        cams.append((r, t))
        b, a = ray @ t, (ray**2).sum(-1)  # exact depth of a sphere of radius 1
        with np.errstate(invalid="ignore"):
            depths[i] = (((b - np.sqrt(b * b - a * (t @ t - 1))) / a).astype(np.float32), k, FULL[:240, :320])
    turn = cv2.Rodrigues(np.array([0.1, 0.2, 0.0]))[0]
    m = trimesh.creation.icosphere(subdivisions=4, radius=1 + 1.5 * v)
    before = m.faces.copy()
    m._cache["vertex_normals"] = -np.asarray(m.vertex_normals)  # what trimesh can still hold after to_mesh turned the faces round
    mesh.snap(m, depths, cams, v, turn)
    off = np.linalg.norm(m.vertices, axis=1) - 1
    assert np.percentile(np.abs(off), 90) < 0.2 * v and off.max() < 1.6 * v, off  # only the underside, that no photo saw, stays as it was
    assert (m.faces == before).all() and m.is_watertight
    m = trimesh.creation.box((1, 1, 1))
    was = m.vertices.copy()
    mesh.snap(m, {0: (np.full((240, 320), np.nan, np.float32), k, FULL[:240, :320])}, cams, v, np.eye(3))
    assert (m.vertices == was).all()  # nothing measured: nothing moves


def test_a_shrunk_photo_keeps_its_points_in_place():
    k = np.array([[1000.0, 0, 640], [0, 1000, 480], [0, 0, 1]])
    img = np.zeros((960, 1280), np.float32)
    img[400:408, 800:808] = 255  # its centre: (803.5, 403.5)
    small = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    ys, xs = np.nonzero(small)
    ray = np.linalg.inv(k) @ [803.5, 403.5, 1]
    assert mesh.scaled_k(k, 0.25) @ ray == pytest.approx([xs.mean(), ys.mean(), 1])


def test_snap_moves_the_edges_onto_the_outlines():
    """A see-through bottle's neck came out too thin: no depth there, but every photo shows how wide it is."""
    k, v = np.array([[300.0, 0, 160], [0, 300, 120], [0, 0, 1]]), 0.02
    ys, xs = np.mgrid[:240, :320]
    ray = np.stack([(xs - 160) / 300, (ys - 120) / 300, np.ones(xs.shape)], -1)
    outlines = []
    for az in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        r, t = look_at(np.array([4 * np.sin(az), -4 * np.cos(az), 1.0]), np.zeros(3))
        ball = ((ray @ t) ** 2 > (ray**2).sum(-1) * (t @ t - 1)).astype(np.uint8) * 255
        outlines.append((cv2.dilate(ball, np.ones((3, 3), np.uint8)), (r, t), k))  # generous by a pixel, as the cut-outs are
    outlines[5][0][:] = 255  # a wrong one
    turn = cv2.Rodrigues(np.array([0.1, 0.2, 0.0]))[0]
    m = trimesh.creation.icosphere(subdivisions=4, radius=1 - 3 * v)
    mesh.snap(m, {}, [], v, turn, None, outlines)
    off = np.abs(np.linalg.norm(m.vertices, axis=1) - 1)
    assert np.percentile(off, 80) < 0.75 * v and m.is_watertight, np.percentile(off, [50, 80, 100]) / v  # 3 voxels before


def test_a_flat_lid_seen_from_the_side_stays_flat():
    """Real jar: from low photos all of its lid faces them like an edge does. It was lifted to the outline, except for a dent in the middle."""
    k, v = np.array([[300.0, 0, 160], [0, 300, 120], [0, 0, 1]]), 0.02
    m = trimesh.creation.cylinder(1, 1, sections=64).subdivide_to_size(0.1)
    skin, outlines = trimesh.sample.sample_surface(m, 40000, seed=0)[0], []
    for az in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        cam = look_at(np.array([4 * np.sin(az), -4 * np.cos(az), 1.0]), np.zeros(3))
        ball = mesh._drawn(skin, 0.01, [cam], [k], {0: (320, 240)})[0]
        outlines.append((cv2.dilate(ball, np.ones((3, 3), np.uint8)), cam, k))
    lid = (m.vertices[:, 2] > 0.49) & (np.linalg.norm(m.vertices[:, :2], axis=1) < 0.7)
    mesh.snap(m, {}, [], v, np.eye(3), None, outlines)
    assert np.abs(m.vertices[lid, 2] - 0.5).max() < 1.5 * v  # 4 before; the outlines are a pixel generous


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

    # on a small PC the depths showed the glass in some photos and what is behind it in others: rags of a dome
    (ys, xs), depths = np.mgrid[:240, :320], {}
    ray = np.stack([(xs - 160) / 300, (ys - 120) / 300, np.ones(xs.shape)], -1)
    for i, (_, t) in enumerate(cams):
        b, a = ray @ t, (ray**2).sum(-1)
        with np.errstate(invalid="ignore"):
            near, inner = ((b - np.sqrt(b * b - a * (t @ t - rad * rad))) / a for rad in (40, 15))
        behind = np.where(np.isfinite(inner), inner, np.where(np.isfinite(near), 360, np.nan))
        depths[i] = (near if i % 5 < 3 else behind).astype(np.float32), k, FULL[:240, :320]
    occ, origin, v = mesh.carve(masks, cams, [k] * 20, lo, hi, 96)
    found = []
    for through in (0.3, 1.0):
        rags = mesh.to_mesh(0.5 - 0.5 * mesh.fuse(occ, origin, v, depths, cams, through), origin, v, False)
        found.append(mesh.glass(rags, masks, cams, [k] * 20, lo, hi, np.eye(3), -48.0))
    assert found[0][0] is None and found[0][1] > 0.1 and found[1][0] is not None, [f[1] for f in found]  # main.py: then once more, with 1.0


def test_a_cable_lost_in_the_smoothing_is_put_back_but_a_hollow_is_not():
    hull = np.zeros((128, 128, 40), bool)
    hull[20:60, 20:60, :30] = True  # a box, hollow inside: the outlines can't see that
    hull[60:120, 38:41, 3:6] = True  # its cable
    solid = np.zeros(hull.shape, np.float32)
    solid[20:60, 20:60, :30] = 1
    solid[26:54, 26:54, 6:] = 0
    before = solid.copy()
    mesh.add_strands(solid, hull)
    assert solid[60:120, 38:41, 3:6].all()
    assert (solid[:60] == before[:60]).all()

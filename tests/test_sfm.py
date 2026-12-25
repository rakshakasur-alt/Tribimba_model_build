"""Synthetic structure-from-motion check: known cameras + points -> recovered poses (up to scale)."""

import numpy as np

import sfm


def look_at(center, target=np.zeros(3), up=np.array([0, 0, 1.0])):
    z = target - center
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    r = np.stack([x, y, z])
    return r, -r @ center


def make_scene(n_cam=16, n_pts=600, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.normal(size=(n_pts, 3)) * [60, 60, 40] + [0, 0, 60]
    k = np.array([[900.0, 0, 640], [0, 900, 360], [0, 0, 1]])
    cams = []
    # like the guided capture: far ring, close ring, high ring
    for radius, height, count in ((600, 250, n_cam), (350, 150, n_cam), (300, 450, max(4, n_cam // 3))):
        for a in np.linspace(0, 2 * np.pi, count, endpoint=False) + radius:
            c = np.array([radius * np.cos(a), radius * np.sin(a), height])
            cams.append(look_at(c, np.array([0, 0, 60.0])))
    feats = []
    for r, t in cams:
        pc = pts @ r.T + t
        uv = pc[:, :2] / pc[:, 2:] * 900 + [640, 360] + rng.normal(scale=noise, size=(n_pts, 2))
        feats.append((uv.astype(np.float32), np.zeros((n_pts, 128), np.float32)))
    return pts, cams, feats, k


def neighbour_matches(n, n_pts):
    """Feature index == point index; each camera matched to its 3 neighbours and one across the rings."""
    ident = np.stack([np.arange(n_pts)] * 2, axis=1)
    return {(min(i, (i + d) % n), max(i, (i + d) % n)): ident for i in range(n) for d in (1, 2, 3, n // 2)}


def test_reconstruction_recovers_cameras():
    pts, cams, feats, k = make_scene()
    n = len(cams)
    matches = neighbour_matches(n, len(pts))
    tracks = sfm.build_tracks(feats, matches)
    assert tracks["n_tracks"] == len(pts)
    rec = sfm.Reconstruction(tracks, [k] * n, [(1280, 720)] * n, refine_focal=False)
    rec.run(matches)
    assert len(rec.registered()) == n
    assert rec.reprojection_error() < 1.0
    est = np.array([-rec.R[i].T @ rec.T[i] for i in range(n)])
    true = np.array([-r.T @ t for r, t in cams])
    # similarity-align estimate to truth (Umeyama) and compare camera centres
    me, mt = est.mean(0), true.mean(0)
    u, s, vt = np.linalg.svd((true - mt).T @ (est - me))
    d = np.diag([1, 1, np.sign(np.linalg.det(u @ vt))])
    r = u @ d @ vt
    scale = np.trace(np.diag(s) @ d) / np.sum((est - me) ** 2)
    aligned = scale * (est - me) @ r.T + mt
    assert np.max(np.linalg.norm(aligned - true, axis=1)) < 5.0  # mm, cameras 300-600 mm away


def test_exact_derivatives_match_small_steps():
    import cv2

    rng = np.random.default_rng(3)
    n = 50
    r = np.array([cv2.Rodrigues(v)[0] for v in rng.normal(size=(n, 3))])
    x, f = rng.normal(size=(n, 3)), rng.uniform(800, 1000, (n, 2))
    t = np.array([0, 0, 8.0]) + rng.normal(size=(n, 3)) * 0.3
    c, xy, h = np.full((n, 2), 500.0), rng.uniform(0, 1000, (n, 2)), 1e-6
    res, by_turn, by_shift, by_point, by_focal = sfm.residuals(r, t, x, f, c, xy, jac=True)
    for a in range(3):
        d = np.eye(3)[a] * h
        for exact, moved in ((by_turn, (cv2.Rodrigues(d)[0] @ r, t, x)), (by_shift, (r, t + d, x)), (by_point, (r, t, x + d))):
            np.testing.assert_allclose(exact[:, :, a], (sfm.residuals(*moved, f, c, xy) - res) / h, rtol=1e-3, atol=0.02)
    np.testing.assert_allclose(by_focal, (sfm.residuals(r, t, x, f * (1 + h), c, xy) - res) / h, rtol=1e-3, atol=0.02)


def test_focal_refinement_fixes_a_wrong_guess():
    pts, cams, feats, k = make_scene(seed=1)
    n = len(cams)
    matches = neighbour_matches(n, len(pts))
    wrong = k.copy()
    wrong[0, 0] = wrong[1, 1] = 800.0
    rec = sfm.Reconstruction(sfm.build_tracks(feats, matches), [wrong] * n, [(1280, 720)] * n, refine_focal=True)
    rec.run(matches)
    assert abs(rec.ks[0][0, 0] - 900) < 20  # 800 guess -> within ~2% of the true 900
    assert rec.reprojection_error() < 1.0


def test_photos_from_opposite_sides_are_not_paired():
    # look-alike front and back (printed box) would match and fold the solve; heading keeps them apart
    imgs = [np.zeros((64, 64), np.uint8)] * 4
    meta = [{"order": 0, "heading": 0, "elevation": 20}, {"order": 1, "heading": 10, "elevation": 20},
            {"order": 2, "heading": 180, "elevation": 20}, {"order": 3, "heading": 190, "elevation": 89}]
    pairs = sfm.select_pairs(imgs, meta)
    assert (0, 1) in pairs and (0, 2) not in pairs and (1, 2) not in pairs
    assert (1, 3) in pairs  # a straight-down photo has no meaningful heading


def test_compass_rejects_a_photo_placed_facing_the_wrong_way():
    pts, cams, feats, k = make_scene()
    n = len(cams)
    sensors = []
    for r, t in cams:  # true heading + elevation of each camera, as the phone would report it
        c = -r.T @ t
        sensors.append((float(np.degrees(np.arctan2(c[1], c[0])) % 360), float(np.degrees(np.arctan2(c[2] - 60, np.hypot(c[0], c[1]))))))
    bad = 5
    sensors[bad] = ((sensors[bad][0] + 180) % 360, sensors[bad][1])  # compass says the opposite side
    matches = neighbour_matches(n, len(pts))
    rec = sfm.Reconstruction(sfm.build_tracks(feats, matches), [k] * n, [(1280, 720)] * n, refine_focal=False, sensors=sensors)
    rec.run(matches)
    assert bad not in rec.registered()
    assert len(rec.registered()) == n - 1  # the honest photos all still fit


def test_a_photo_with_few_placed_points_is_placed_if_all_its_matches_agree():
    """Edge of a gap: the last photo shares many spots with one placed photo, but only 12 of them are solved points."""
    pts, cams, feats, k = make_scene()
    n, last = len(cams), len(cams) - 1
    rest = np.r_[0:12, 200:len(pts)]
    matches = {key: m[rest] for key, m in neighbour_matches(n - 1, len(pts)).items()}
    matches[(last - 1, last)] = np.stack([np.arange(200)] * 2, 1)
    rec = sfm.Reconstruction(sfm.build_tracks(feats, matches), [k] * n, [(1280, 720)] * n, refine_focal=False)
    rec.run(matches)
    assert last in rec.registered() and rec.reprojection_error() < 1.0
    r, t = rec.R[last], rec.T[last]
    assert rec.agrees_with_matches(last, r, t)
    assert not rec.agrees_with_matches(last, sfm.cv2.Rodrigues(np.array([0, 0.3, 0]))[0] @ r, t)


def test_a_photo_turned_down_early_gets_another_chance(monkeypatch):
    pts, cams, feats, k = make_scene()
    n, tried, place = len(cams), [], sfm.Reconstruction.register
    monkeypatch.setattr(sfm.Reconstruction, "register", lambda self, i: (i != 7 or bool(tried.append(i)) or len(tried) > 1) and place(self, i))
    matches = neighbour_matches(n, len(pts))
    rec = sfm.Reconstruction(sfm.build_tracks(feats, matches), [k] * n, [(1280, 720)] * n, refine_focal=False)
    rec.run(matches)
    assert len(tried) == 2 and 7 in rec.registered()


def test_photos_from_above_are_matched_by_stretching_them():
    import cv2

    rng = np.random.default_rng(0)
    side = cv2.resize(rng.integers(0, 255, (100, 60), np.uint8), (600, 1000), interpolation=cv2.INTER_CUBIC)  # the item's printed side
    k = np.array([[900.0, 0, 480], [0, 900, 360], [0, 0, 1]])
    images, maps, meta = [], [], []
    for heading, elev in ((0, 20), (6, 22), (2, 64)):
        a, e = np.radians(heading), np.radians(elev)
        r, t = look_at(400 * np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]))
        h = k @ np.column_stack([r[:, 0], r[:, 2], t]) @ np.array([[0.2, 0, -60], [0, -0.2, 100], [0, 0, 1]])  # the side: plane y = 0
        images.append(cv2.warpPerspective(side, h, (960, 720), borderValue=128))
        maps.append(h)
        meta.append({"heading": heading, "elevation": elev})
    feats = sfm.extract_features(images)
    plain = len(sfm.match_pairs(feats, [k] * 3, [(0, 2)]).get((0, 2), ()))
    matches = sfm.match_pairs(feats, [k] * 3, [(0, 1)])
    extra = sfm.link_high(images, feats, [k] * 3, matches, meta)
    m = matches[(0, 2)]
    assert len(m) > max(100, 1.5 * plain) and len(extra[2]) and not len(extra[0])
    p = cv2.perspectiveTransform(feats[0][0][m[:, 0]][None], maps[2] @ np.linalg.inv(maps[0]))[0]
    assert np.median(np.linalg.norm(p - np.vstack([feats[2][0], extra[2]])[m[:, 1]], axis=1)) < 1.5  # the right spots


def test_headings_from_a_restarted_compass_are_brought_together():
    """The phone's page was reloaded halfway: its compass counts from another direction (a real scan lost 63 of 92 photos)."""
    pts, cams, feats, k = make_scene()
    rng = np.random.default_rng(1)
    desc = rng.integers(0, 256, (len(pts), 128)).astype(np.float32)  # every spot looks different, and the same in all photos
    feats = [(xy, desc) for xy, _ in feats]
    meta = []
    for r, _ in cams:
        look = r[2]
        meta.append({"heading": float(np.degrees(np.arctan2(-look[0], look[1])) % 360), "elevation": float(np.degrees(np.arcsin(-look[2]))), "step": 1})
    true = [m["heading"] for m in meta]
    for m in meta[20:]:
        m.update(heading=(m["heading"] + 127) % 360, zero=5.0)
    out = sfm.align_compass(feats, [k] * len(cams), meta)
    assert max(abs((o["heading"] - h + 180) % 360 - 180) for o, h in zip(out, true)) < 3
    blank = [(xy, np.zeros((0, 128), np.float32)) for xy, _ in feats]
    out = sfm.align_compass(blank, [k] * len(cams), meta)  # nothing matches: the smaller part's headings are not used
    assert [o["heading"] is None for o in out] == [i < 20 for i in range(len(cams))] or [o["heading"] is None for o in out] == [i >= 20 for i in range(len(cams))]
    assert all(o["heading"] is not None for o in sfm.align_compass(blank, [k] * len(cams), [{**m, "zero": 5.0} for m in meta]))


def test_compass_starts():
    assert sfm.compass_starts([{"step": 1}, {"step": 2}, {"step": 1}, {"step": 3}]) == [0, 0, 1, 1]  # old scans: step went down
    assert sfm.compass_starts([{"step": 2}, {"step": 1, "zero": 1.0}, {"step": 2, "zero": 1.0}, {"step": 2, "zero": 2.0}]) == [0, 1, 1, 2]

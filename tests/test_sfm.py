"""Synthetic structure-from-motion check: known cameras + points -> recovered poses (up to scale)."""

import cv2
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
    extra = sfm.link_high(images, feats, [k] * 3, matches, {}, meta)
    m = matches[(0, 2)]
    assert len(m) > max(100, 1.5 * plain) and len(extra[2]) and not len(extra[0])
    p = cv2.perspectiveTransform(feats[0][0][m[:, 0]][None], maps[2] @ np.linalg.inv(maps[0]))[0]
    assert np.median(np.linalg.norm(p - np.vstack([feats[2][0], extra[2]])[m[:, 1]], axis=1)) < 1.5  # the right spots


def test_photos_far_apart_are_linked_through_the_table():
    import cv2

    rng = np.random.default_rng(0)
    cloth = cv2.resize(rng.integers(0, 255, (120, 120), np.uint8), (1200, 1200), interpolation=cv2.INTER_CUBIC)
    k = np.array([[900.0, 0, 480], [0, 900, 360], [0, 0, 1]])
    images, maps, meta = [], [], []
    for heading, elev, far in ((0, 25, 400), (50, 30, 700), (20, 28, 400)):
        a, e = np.radians(heading), np.radians(elev)
        r, t = look_at(far * np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)]))
        h = k @ np.column_stack([r[:, 0], r[:, 1], t]) @ np.array([[0.5, 0, -300], [0, -0.5, 300], [0, 0, 1]])  # the table: plane z = 0
        images.append(cv2.warpPerspective(cloth, h, (960, 720), borderValue=128))
        maps.append(h)
        meta.append({"heading": heading, "elevation": elev})
    meta[2]["heading"] = -40  # a compass that says otherwise: such a link is not to be trusted
    feats = sfm.extract_features(images)
    size = [900 * 120 / far for far in (400, 700, 400)]  # an item of 120 in the middle
    out, extra = sfm.link_table(images, feats, [k] * 3, {}, meta, [(480 - s / 2, 360 - s / 2, s, s) for s in size])
    assert set(out) == {(0, 1)}
    m = out[0, 1]
    assert len(m) > 2 * len(sfm.match_pairs(feats, [k] * 3, [(0, 1)]).get((0, 1), ())) and len(m) > 40
    a, b = (np.vstack([feats[i][0], extra[i]])[m[:, i]] for i in (0, 1))
    p = cv2.perspectiveTransform(a[None], maps[1] @ np.linalg.inv(maps[0]))[0]
    assert np.median(np.linalg.norm(p - b, axis=1)) < 1.5  # the right spots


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


def phone_sensors(cams):
    """What a phone at these cameras would report: (heading, elevation)."""
    return [(float(np.degrees(np.arctan2(-r[2][0], r[2][1])) % 360), float(np.degrees(np.arcsin(-r[2][2])))) for r, _ in cams]


def two_groups(link, boxes=None):
    """Photos of the two halves of a ring share nothing, but for 60 spots that only the two photos beside the gap see."""
    pts, cams, feats, k = make_scene()
    cams, feats = cams[:32], feats[:32]
    left = [i for i in range(32) if i % 16 < 8]
    right = [i for i in range(32) if i % 16 >= 8]
    matches = {}
    for g, seen in ((left, np.arange(270)), (right, np.arange(270, 540))):
        for a, i in enumerate(g):
            for j in g[a + 1:a + 10]:
                matches[i, j] = np.stack([seen] * 2, 1)
    matches[7, 8] = np.stack([np.arange(540, 600), link(np.arange(540, 600))], 1)
    rec = sfm.Reconstruction(sfm.build_tracks(feats, matches), [k] * 32, [(1280, 720)] * 32, refine_focal=False, sensors=phone_sensors(cams),
                             boxes=boxes and boxes(cams, k, right))
    rec.run(matches)
    return rec, cams, left, right


def item_boxes(shift):
    """The tracker's box around the item in each photo; in the right half, `shift` boxes beside it."""
    def of(cams, k, right):
        out = []
        for i, (r, t) in enumerate(cams):
            p = k @ (r @ np.array([0, 0, 60.0]) + t)
            size = 100 * k[0, 0] / p[2]
            out.append((p[0] / p[2] - size / 2 + shift * size * (i in right), p[1] / p[2] - size / 2, size, size))
        return out
    return of


def test_two_groups_of_photos_are_joined():
    rec, cams, left, right = two_groups(lambda x: x)
    assert len(rec.registered()) == 32 and not rec.apart and rec.reprojection_error() < 1.0
    est = np.array([sfm._center(r, t) for r, t in zip(rec.R, rec.T)])
    true = np.array([sfm._center(r, t) for r, t in cams])
    size = [np.linalg.norm(c[left].mean(0) - c[right].mean(0)) / np.linalg.norm(c[left[0]] - c[left[4]]) for c in (est, true)]
    assert abs(size[0] / size[1] - 1) < 0.03
    size = [np.linalg.norm(c[right[0]] - c[right[4]]) / np.linalg.norm(c[left[0]] - c[left[4]]) for c in (est, true)]
    assert abs(size[0] / size[1] - 1) < 0.03


def test_groups_linked_by_wrong_matches_stay_apart():
    rec, _, left, right = two_groups(lambda x: np.random.default_rng(0).permutation(x))
    assert sorted(map(sorted, [rec.registered(), *rec.apart])) == [left, right]
    assert rec.reprojection_error() < 1.0


def test_groups_that_show_the_item_elsewhere_stay_apart():
    """A real scan: five photos were joined one mug width beside the others, and the cut-out took the table for the mug."""
    assert not two_groups(lambda x: x, item_boxes(0))[0].apart
    assert len(two_groups(lambda x: x, item_boxes(1))[0].apart) == 1


def test_matches_against_the_compass_are_dropped():
    pts, cams, feats, k = make_scene()
    desc = np.random.default_rng(1).integers(0, 256, (len(pts), 128)).astype(np.float32)
    feats, n = [(xy, desc) for xy, _ in feats[:16]], 16
    meta = [{"heading": h, "elevation": e, "order": i} for i, (h, e) in enumerate(phone_sensors(cams[:n]))]
    good = sfm.match_photos(None, feats, [k] * n, meta)
    assert len(good) >= n and all(len(m) > 500 for m in good.values())
    feats[3] = feats[11]  # photo 3 shows a look-alike side: it fits its neighbours only turned another way
    assert not any(3 in pair for pair in sfm.match_photos(None, feats, [k] * n, meta))


def test_compass_starts():
    assert sfm.compass_starts([{"step": 1}, {"step": 2}, {"step": 1}, {"step": 3}]) == [0, 0, 1, 1]  # old scans: step went down
    assert sfm.compass_starts([{"step": 2}, {"step": 1, "zero": 1.0}, {"step": 2, "zero": 1.0}, {"step": 2, "zero": 2.0}]) == [0, 1, 1, 2]


def test_a_dark_photo_keeps_enough_points():
    """A real plate in somebody's shadow: 36 to 100 points were found, and half of the photos could not be placed."""
    rng = np.random.default_rng(0)
    bright = cv2.GaussianBlur(rng.integers(0, 256, (720, 960), np.uint8), (0, 0), 3)
    bright = cv2.normalize(bright, None, 20, 235, cv2.NORM_MINMAX)
    dark = np.clip(60 + (bright.astype(float) - 128) * 0.22 + rng.normal(0, 0.5, bright.shape), 0, 255).astype(np.uint8)
    many, few = (len(f[0]) for f in sfm.extract_features([bright, dark]))
    assert many > 2000 and few >= 500

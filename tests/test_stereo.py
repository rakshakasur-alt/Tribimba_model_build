from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import trimesh
from scipy.ndimage import gaussian_filter
from test_sfm import look_at

import cutout
import mesh
import native
import stereo

K = np.array([[700.0, 0, 320], [0, 700, 240], [0, 0, 1]])
OUT, IN, RIM = 50.0, 45.0, 10.0  # a bowl: the lower part of a hollow ball around (0, 0, 0), open above z = RIM
WAVES = np.random.default_rng(0).normal(0, 0.45, (24, 3))
PHASE = np.random.default_rng(1).uniform(0, 6.28, 24)


def photo(cam, plain=False):
    """(picture, outline, depth) of the bowl."""
    r, t = cam
    ys, xs = np.mgrid[:480, :640]
    ray = np.stack([(xs - 320) / 700, (ys - 240) / 700, np.ones(xs.shape)], -1) @ r
    c = -r.T @ t
    a, b = (ray**2).sum(-1), ray @ c
    best = np.full(xs.shape, np.inf)
    with np.errstate(invalid="ignore", divide="ignore"):
        for radius, side in ((OUT, -1), (IN, 1)):  # the outside is hit going in, the inside going out
            d = (-b + side * np.sqrt(b * b - a * (c @ c - radius**2))) / a
            best = np.where((d > 0) & (c[2] + d * ray[..., 2] < RIM) & (d < best), d, best)
        d = (RIM - c[2]) / ray[..., 2]
        rho = np.hypot(c[0] + d * ray[..., 0], c[1] + d * ray[..., 1])
        best = np.where((d > 0) & (rho < np.sqrt(OUT**2 - RIM**2)) & (rho > np.sqrt(IN**2 - RIM**2)) & (d < best), d, best)
    on = np.isfinite(best)
    p = c + np.where(on, best, 0)[..., None] * ray
    look = np.full(xs.shape, 150.0) if plain else 128 + 100 * np.tanh(np.sin(p @ WAVES.T + PHASE).sum(-1) / 2)
    grey = np.where(on, look, 30) + np.random.default_rng(0).normal(0, 1.5, xs.shape)
    return cv2.cvtColor(np.clip(grey, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR), on.astype(np.uint8) * 255, best


CAMS = [look_at(300 * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]) + [0, 0, -15], np.array([0, 0, -15.0]))
        for e, n in ((0.25, 12), (0.75, 12), (1.2, 5)) for a in np.linspace(0, 2 * np.pi, n, endpoint=False)]
LO, HI = np.array([-55.0, -55, -55]), np.array([55.0, 55, 15])


def measured(plain, form=None, spoil=lambda i, mask: mask):
    images, masks, _ = zip(*(photo(c, plain) for c in CAMS))
    masks = [spoil(i, m) for i, m in enumerate(masks)]
    return stereo.measure(images, CAMS, [K] * len(CAMS), list(masks), LO, HI, 256, 20, form)


def test_a_bowl_comes_out_hollow_and_true():
    views = measured(False)
    assert stereo.share(views) > 0.7
    field, origin, v = stereo.solid(views, 110)
    assert abs(stereo.bottom(views, np.eye(3), v) + OUT) < 1.5  # no photo sees its underside
    m = mesh.to_mesh(field, origin, v, flat_bottom=False)
    assert m.is_watertight
    p = m.triangles_center[m.triangles_center[:, 2] > -40]  # the underside is not seen
    far = np.linalg.norm(p, axis=1)
    off = np.minimum(np.minimum(np.abs(far - OUT), np.abs(far - IN)), np.abs(p[:, 2] - RIM))
    assert np.percentile(off, 90) < 1.0, np.percentile(off, [50, 90, 99])  # 1 % of its width
    at = lambda z: field[tuple(((np.array([0, 0, z]) - origin) / v).astype(int))]
    assert max(at(z) for z in range(-40, 0, 2)) < 0.25 and at(-(IN + OUT) / 2) > 0.5  # air inside, down to a closed bottom, although only 2 photos look in there


def test_outlines_that_lack_a_part_or_hold_too_much_are_put_right():
    """Real shoe: 4 of 20 outlines ended below its collar, and the model had none. Real bowl: some outlines held the chair."""
    def spoil(i, mask):
        ys = np.nonzero(mask.any(1))[0]
        if i % 5 in (0, 2):
            mask[: ys[0] + len(ys) // 3] = 0  # without its rim
        elif i % 5 == 1:
            mask[ys[-1] - 20:, 200:440] = 255  # with what is under it
        return mask

    views = measured(False, spoil=spoil)
    field, origin, v = stereo.solid(views, 110)
    z = np.flatnonzero((field > 0.5).sum((0, 1)) > 30) * v + origin[2]
    assert z.max() > RIM - 3 and z.min() > -OUT - 3, (z.min(), z.max())


def guessed(photos, *_):
    """What the AI model would say of a plain bowl: up to 6 off, more than its wall is thick, and here and there the table behind it."""
    rng, out = np.random.default_rng(0), {}
    for i in photos:
        depth = photo(CAMS[i], True)[2]
        off = cv2.resize(rng.uniform(-6, 6, (4, 5)).astype(np.float32), (640, 480), interpolation=cv2.INTER_CUBIC)
        depth = np.where(np.isfinite(depth), depth + off, 600)
        if i % 3 == 0:
            y, x = rng.integers(200, 290), rng.integers(260, 380)
            depth[y - 25:y + 25, x - 25:x + 25] += 400
        out[i] = CAMS[i], K, depth.astype(np.float32)
    return out


def test_a_thin_wall_that_is_only_guessed_has_no_holes():
    """Real plain bowl: the guessed inside of its 2 mm wall lay behind the outside, and guesses far off on the table made the grid so coarse
    that the base was lost."""
    views = measured(True, guessed)
    field, origin, v = stereo.solid(views, 110)
    assert v < 1.3, v  # the grid is about the bowl, not about the stray guesses
    a, z = np.meshgrid(np.linspace(0, 2 * np.pi, 90), np.linspace(-46, 4, 40))
    solid = np.zeros(a.shape, bool)
    for mid in np.linspace(IN - 3, OUT, 9):  # somewhere through the wall
        ring = np.sqrt(np.maximum(mid**2 - z**2, 0))
        at = np.floor((np.stack([ring * np.cos(a), ring * np.sin(a), z], -1) - origin) / v).astype(int)
        solid |= field[tuple(at.reshape(-1, 3).T)].reshape(a.shape) > 0.5
    assert solid.mean() > 0.98, solid.mean()
    hollow = np.floor((np.array([0, 0, -20]) - origin) / v).astype(int)
    assert field[tuple(hollow)] < 0.5


def drawn(m, cam, k, w, h):
    """The distance picture of a mesh, 0 beside it."""
    uv, z = mesh.project(np.asarray(m.vertices), *cam, k)
    buf, uvz, faces = np.full((h, w), 1e30, np.float32), np.ascontiguousarray(np.column_stack([uv, z]), np.float32), np.ascontiguousarray(m.faces, np.int32)
    native.lib().depth_raster(native.ptr(uvz), native.ptr(faces), len(faces), w, h, native.ptr(buf))
    return np.where(buf < 1e29, buf, 0)


def exact(item, dark, elevations):
    """Views of an item, a mesh or the (radius, height) profile of a round one, with its true distances. Nothing is measured below the height `dark`."""
    m = item if isinstance(item, trimesh.Trimesh) else trimesh.creation.revolve(np.array(item, float), sections=64)
    middle, views = m.bounds.mean(0), []
    for e in elevations:
        for a in np.linspace(0, 2 * np.pi, 12, endpoint=False) + e:
            cam = look_at(middle + 2.4 * m.extents.max() * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]), middle)
            w = stereo.View(np.full((480, 640, 3), 99, np.uint8), (drawn(m, cam, K, 640, 480) > 0).astype(np.uint8) * 255, cam, K, 256)
            w.depth, w.match = drawn(m, w.cam, w.k, 256, 256), np.zeros((256, 256), np.float32)
            ys, xs = np.mgrid[:256, :256]
            p = np.stack([xs, ys, np.ones(xs.shape)], -1) @ np.linalg.inv(w.k).T * w.depth[..., None]
            n = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1))
            n *= -np.sign((n * p).sum(-1, keepdims=True)) / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12)
            w.normal = n.astype(np.float32)
            w.sure = np.where((w.depth > 0) & (w.mask == 255) & (((p - w.cam[1]) @ w.cam[0])[..., 2] > dark), 4, 0).astype(np.uint8)
            views.append(w)
    return views


BOWL = [(0, 0), (40, 0), (55, 20), (65, 40), (70, 76), (66, 76), (61, 42), (50, 22), (36, 6), (0, 6)]
PLATE = [(0, 0), (85, 0), (100, 8), (135, 24), (135, 26), (98, 12), (0, 6)]


@pytest.mark.parametrize("profile, dark, off", [(BOWL, 20, 8), (BOWL, 0, 4), (PLATE, 0, 5.4)], ids=["dark foot", "seen foot", "rim hides the foot"])
def test_where_an_item_without_a_table_ends(profile, dark, off):
    """Known curry bowl: its dark foot was cut off 16 mm too high. Known plate: ended 4 mm below its foot, as if its rim were its foot.
    Known white bowl: no wall spots near the lowest one, and the build ended with an error."""
    views = exact(profile, dark, (0.35, 0.7))  # from 20 degrees up nothing below 7 mm is seen of the plate: 2 % of its width is what can be asked
    assert abs(stereo.bottom(views, np.eye(3), 1.0)) < off


def test_the_space_under_a_belly_stays_empty():
    """Real orange bowl on a small foot: only the few photos from that side see past it down there. The others, which have the bowl in the way,
    were counted as if they saw something solid, and the bowl stood on a block as wide as itself."""
    belly = [(0, 0), (30, 0), (30, 8), (62, 24), (72, 60), (68, 60), (58, 28), (0, 14)]
    views = exact(belly, 0, (0.6, 0.8, 1.0, 1.2))
    field, origin, v = stereo.solid(views, 110, 0.0)
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    at = lambda r, z: field[tuple(((np.column_stack([r * np.cos(a), r * np.sin(a), 0 * a + z]) - origin) / v).astype(int).T)]  # noqa: E731
    assert (at(44, 3) < 0.5).mean() > 0.9 and (at(20, 4) > 0.5).all()
    assert (at(66, 40) > 0.5).mean() > 0.9  # the wall itself


def test_a_round_bowl_narrows_on_the_side_without_low_photos_too():
    """Real salad bowl: three photos from low down, all from one side. There the wall got a dent, everywhere else it stayed as wide as the rim."""
    narrow = [(0, 0), (20, 0), (45, 40), (72, 80), (68, 80), (41, 42), (16, 6), (0, 6)]
    views = exact(narrow, 0, (1.2, 1.3, 1.4)) + exact(narrow, 0, (0.35,))[:3]
    field, origin, v = stereo.solid(views, 110, 0.0)
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    at = lambda r, z: field[tuple(((np.column_stack([r * np.cos(a), r * np.sin(a), 0 * a + z]) - origin) / v).astype(int).T)]  # noqa: E731
    assert (at(38, 14) < 0.5).mean() > 0.95 and (at(50, 35) < 0.5).mean() > 0.95, [(at(r, z) < 0.5).mean() for r, z in ((38, 14), (50, 35))]
    assert (at(16, 5) > 0.5).all() and (at(24, 16) > 0.5).mean() > 0.95


def test_no_air_all_round_inside_the_food():
    """Between two leaves some photos saw past a spot well inside the salad: that is no air all round, or the food gets bubbles."""
    away = np.hypot(*(np.indices((40, 40)) - 19.5))[..., None].repeat(20, 2)
    field, hull = np.where((away < 15) & ~((away > 5) & (away < 7)), -1.0, 1.0), np.where(away < 15, 255, 0).astype(np.uint8)
    (x, y), air = stereo._rings(field, hull)
    assert abs(x - 19.5) < 0.5 and abs(y - 19.5) < 0.5 and air[5, 17] == 1 and not air[5, :14].any()
    square = np.where(np.abs(np.indices((40, 40)) - 19.5).max(0) < 12, 255, 0).astype(np.uint8)[..., None].repeat(20, 2)
    assert stereo._rings(field, square) is None  # a box: one side says nothing about the others


@pytest.mark.parametrize("inner, holes", [(0, 0), (25, 1)], ids=["plate", "ring"])
def test_a_thin_plate_has_no_hole_where_it_is_cut_flat(inner, holes):
    """Real salad on a steel plate, no table found: its inside hung a little below the cut, which left a hole 6 % of its width wide."""
    item, corner = trimesh.creation.annulus(inner, 60, 3), np.array([-65.0, -65, -10])
    x, y, z = np.mgrid[-65:65, -65:65, -10:14]
    far = np.hypot(x, y)
    field = ((far >= inner) & (far < 60) & np.where(far < 35, (z >= -4) & (z < -1), (z >= 0) & (z < 8))).astype(np.float32)
    views = [stereo.View(np.zeros((480, 640, 3), np.uint8), (drawn(item, c, K, 640, 480) > 0).astype(np.uint8) * 255, c, K, 256) for c in CAMS[12:]]
    stereo.shut_foot(views, field, corner, 1.0, np.eye(3), 0.0)
    m = mesh.to_mesh(field, corner, 1.0, flat_bottom=True)
    assert m.is_watertight and (2 - m.euler_number) // 2 == holes


@pytest.mark.parametrize("paper_colour", [(200, 120, 30), (225, 225, 225)], ids=["blue", "white like the plate"])
def test_paper_under_a_plate_is_not_the_plate(paper_colour):
    plate = trimesh.creation.revolve(np.array(PLATE, float), sections=64)
    paper = trimesh.creation.box((150, 330, 1))
    paper.apply_translation((0, 0, 0.5))
    views = exact(trimesh.util.concatenate([plate, paper]), 0, (0.5, 0.9))
    alone = [drawn(plate, w.cam, w.k, 256, 256) > 0 for w in views]
    before = np.mean([(w.mask == 255).sum() / a.sum() for w, a in zip(views, alone)])
    taken = stereo.lay_aside(views, lambda i: np.where(alone[i][..., None], 225, paper_colour).astype(np.uint8))
    after = np.array([((w.mask == 255) & ~a).sum() / a.sum() for w, a in zip(views, alone)])
    assert before > 1.05 and len(taken) == len(views) and after.max() < 0.03, (before, after)  # a pixel along the edge is 0.02 here
    assert min(((w.mask == 255) & a).sum() / a.sum() for w, a in zip(views, alone)) > 0.98


@pytest.mark.parametrize("item", [BOWL, PLATE, trimesh.creation.box((85, 54, 1), trimesh.transformations.translation_matrix((0, 0, 0.5)))], ids=["bowl", "plate", "card"])
def test_an_item_on_a_bare_table_keeps_its_outline(item):
    views = exact(item, 0, (0.5, 0.9))
    assert not stereo.lay_aside(views) and all((w.mask == 255).any() for w in views)
    for w in views:
        w.sure[:] = 0
    assert not stereo.lay_aside(views)  # nothing could be measured


def test_a_thin_floor_on_a_napkin_stays():
    """Known white bowl: its floor is 2 mm thick, so it lies as flat on the table as paper does, and holes were cut into it."""
    bowl = trimesh.creation.revolve(np.array([(0, 0), (40, 0), (70, 57), (67, 57), (38, 2), (0, 2)], float), sections=64)
    napkin = trimesh.creation.box((70, 220, 0.5))
    views = exact(trimesh.util.concatenate([bowl, napkin]), 0, (0.6, 1.1))
    alone = [drawn(bowl, w.cam, w.k, 256, 256) > 0 for w in views]
    assert len(stereo.lay_aside(views)) == len(views)
    assert min(((w.mask == 255) & a).sum() / a.sum() for w, a in zip(views, alone)) > 0.98
    assert max(((w.mask == 255) & ~a).sum() / a.sum() for w, a in zip(views, alone)) < 0.03


def test_a_form_is_fastened_to_what_is_known():
    """Real wallet: its plain cover, guessed 1 % too close, stood out in patches between the measured spots. Known plate: its plain well was bent by
    spots read off the edges around it, and stayed bent where nothing was measured."""
    known, own, depth = np.zeros((256, 256), bool), np.zeros((256, 256), np.float32), np.full((256, 256), 100, np.float32)
    known[:128:3, ::3], own[:128] = True, 1  # spots all over the upper half
    depth[39, 39] = 60  # another surface: a handle in front
    known[140:150, :], depth[140:150, :] = True, 103  # read off an edge beside them
    k, rim = np.array([[256, 0, 127.5], [0, 256, 127.5], [0, 0, 1.0]]), np.zeros((0, 3))
    view = SimpleNamespace(depth=depth, known=lambda: known, own=own, mask=np.full(known.shape, 255, np.uint8), k=k, cam=(np.eye(3), np.zeros(3)))
    touch = np.column_stack([np.arange(100, 157), np.full(57, 220), np.ones(57)]) @ np.linalg.inv(k).T * 102  # another photo's outline touches the lower half here
    for view.rim, there in ((rim, 100), (touch, 102)):
        view.form = np.full(known.shape, 99, np.float32)
        stereo.fasten(view, 4)
        assert np.abs(view.form[20:100] - 100).max() < 0.1 and np.abs(view.form[218:222, 126:130] - there).max() < 0.2, view.form[::16, 128]


def test_a_weak_spot_in_a_measured_wall_is_closed_though_the_far_side_is_behind_it():
    """Real empty bowl, built without the graphics card: 9 x 12 % of its size, measured from both sides by 14 photos, a bit under half solid. The single solid
    cells in it passed for a wall, or the far side behind it did, and it was too wide for the small holes. Built with the card it was a little narrower."""
    views = measured(False)
    field, origin, v = stereo.solid(views, 110)
    x, y, z = np.meshgrid(*(origin[i] + (np.arange(n) + 0.5) * v for i, n in enumerate(field.shape)), indexing="ij", sparse=True)
    weak = (x > 30) & (np.hypot(y, z + 20) < 6)
    field[weak] *= 0.45 / field[weak].max()
    field[weak & (field > 0.3) & (np.random.default_rng(0).random(field.shape) < 0.3)] = 0.55
    through = lambda: (gaussian_filter(field, mesh.SOFT).max(0, where=np.broadcast_to(x > 30, field.shape), initial=0) > 0.5)[np.hypot(y, z + 20)[0] < 5].mean()  # noqa: E731
    assert through() < 0.1
    for _ in range(3):
        stereo._close(views, field, origin, v)
    assert through() > 0.9, through()


def wall():
    field = np.zeros((120, 120, 60), np.float32)
    field[10:110, 10:110, 28:31] = 1
    field[40:44, 40:44] = field[60:64, 20:24] = 0.3  # two small holes
    field[70:100, 70:100] = field[20:24, 80:84, 30] = 0  # a wide one, and a dent
    return field


def test_small_holes_in_a_wall_are_closed():
    """Real plain bowl: 2 pinholes through its side. Real pen holder: 9."""
    field, before = wall(), wall()
    stereo._skins([], field, np.zeros(3), 1.0)
    assert field[40:44, 40:44].max(2).min() == field[60:64, 20:24].max(2).min() == 1
    assert (field[65:] == before[65:]).all() and (field[:, 60:] == before[:, 60:]).all()


def test_a_small_hole_with_thin_edges_is_closed():
    """A bowl of curry: 4 x 9 mm right under the rim, the wall running out to nothing around it."""
    field = np.zeros((240, 240, 40), np.float32)
    field[20:220, 20:220, 20] = 1
    field[100:107, 100:107] = 0
    stereo._skins([], field, np.zeros(3), 1.0)
    assert field[100:107, 100:107].max(2).min() == 1


def test_a_hole_that_photos_look_through_stays(monkeypatch):
    monkeypatch.setattr(stereo, "_within", lambda views, p: p[:, 0] < 50)
    field, before = wall(), wall()
    stereo._skins([], field, np.zeros(3), 1.0)
    assert field[42, 42].max() == 1 and (field[50:] == before[50:]).all()


def test_a_speck_is_closed_though_outlines_say_otherwise(monkeypatch):
    """Real empty bowl: 15 holes of 1 or 2 cells stayed open, by outlines that were one pixel off."""
    monkeypatch.setattr(stereo, "_within", lambda views, p: np.zeros(len(p), bool))
    field = np.zeros((300, 300, 20), np.float32)
    field[10:290, 10:290, 8:11] = 1
    field[100:102, 100:102] = field[200:210, 200:210] = 0
    stereo._skins([], field, np.zeros(3), 1.0)
    assert field[100:102, 100:102].max(2).min() == 1 and field[204, 204].max() == 0


def test_the_far_side_behind_a_rim_is_no_hole():
    """Real empty bowl: with the far side counted as a hole behind it, the rim grew by 2 % of the height."""
    shown, first = np.zeros((60, 60), np.float32), np.full((60, 60), 100, np.float32)  # the far side, all over
    shown[30:] = first[30:] = 50  # the near wall, up to its rim
    first[28:33] = 100  # the rim is measured a little higher than it was built
    shown[28:30] = 50
    first[44:48, 20:26] = 100  # a hole in the wall
    found = stereo._holes(shown, first, 5)
    assert found[44:48, 20:26].all() and found.sum() == 24


def test_lumps_are_taken_out_of_what_is_only_guessed():
    """A ball with lumps of 5 % of its size all over, but only its right half is measured: there they stay, the other half gets smooth."""
    ball = trimesh.creation.icosphere(subdivisions=5, radius=OUT)
    p = np.asarray(ball.vertices)
    waves = WAVES[:6] / np.linalg.norm(WAVES[:6], axis=1, keepdims=True) * 2 * np.pi / (0.1 * 2 * OUT)
    lumpy = p * (1 + 0.01 * np.sin(p @ waves.T + PHASE[:6]).sum(1))[:, None]
    views = []
    for a in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        cam, k = look_at(300 * np.array([np.cos(a), np.sin(a), 0.4]), np.zeros(3)), np.array([[600, 0, 127.5], [0, 600, 127.5], [0, 0, 1.0]])
        depth, right = np.zeros((2, 256, 256), np.float32)
        uv, z = mesh.project(lumpy, *cam, k)
        for i in np.argsort(-z):  # nearest last
            x, y = np.round(uv[i]).astype(int)
            depth[y - 2:y + 3, x - 2:x + 3], right[y - 2:y + 3, x - 2:x + 3] = z[i], p[i, 0] > 0
        views.append(SimpleNamespace(cam=cam, k=k, mask=np.full((256, 256), 255, np.uint8), sure=1, depth=depth, own=right, firm=lambda on=right > 0: on, rim=np.zeros((0, 3))))
    m = trimesh.Trimesh(lumpy, ball.faces, process=False)
    stereo.even_out(m, views, np.eye(3))
    left, right = ([np.std(np.linalg.norm(q[on & (p[:, 2] > -40)], axis=1)) for q in (m.vertices, lumpy)] for on in (p[:, 0] < -15, p[:, 0] > 15))
    assert left[0] < 0.5 * left[1] and right[0] > 0.75 * right[1], (left, right)  # measured 0.42 and 0.85


def test_only_detail_at_the_spot_itself_is_its_own():
    grey = np.full((96, 96), 128, np.uint8)
    grey[:, :48] = np.random.default_rng(0).integers(60, 200, (96, 48))  # a pattern that ends at an edge
    own = stereo._own(grey)
    assert own[20:76, 10:40].min() > 0.5 and own[20:76, 53:56].max() < 0.2 and own[20:76, 70:].max() < 0.01


def test_a_plain_item_asks_for_a_form_and_nothing_counts_as_measured():
    asked = []
    views = measured(True, lambda *what: asked.append(what))
    assert asked and stereo.share(views) < 0.2


def test_too_few_photos():
    assert stereo.measure([None] * 4, CAMS[:4], [K] * 4, [None] * 4, LO, HI, 256, 20) is None


@pytest.mark.parametrize("n, enough", [(2000, True), (6, False)])
def test_matched_points_all_over_the_item_make_the_ai_look_unneeded(n, enough):
    rng = np.random.default_rng(0)
    p = rng.normal(size=(n, 3))
    p = OUT * p / np.linalg.norm(p, axis=1, keepdims=True)
    p = p[p[:, 2] < RIM]
    obs_pt, obs_img = np.repeat(np.arange(len(p)), len(CAMS)), np.tile(np.arange(len(CAMS)), len(p))
    assert (cutout.covered(p, obs_pt, obs_img, p, CAMS, [K] * len(CAMS), [(200, 120, 240, 240)] * len(CAMS)) >= cutout.COVERED) == enough

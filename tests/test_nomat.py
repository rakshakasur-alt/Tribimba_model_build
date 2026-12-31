"""No mat: the table is found as the floor, and one ruler measurement gives the real size (instantly, no rebuild)."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import trimesh
from test_pipeline import BOX, F, K, W, _render, _texture
from test_sfm import look_at

import ingest
import main
import sfm
from util import read_json


def test_floor_is_found_under_a_tilted_scene():
    rng = np.random.default_rng(0)
    table = np.column_stack([rng.uniform(-3, 3, 3000), rng.uniform(-3, 3, 3000), rng.normal(0, 0.003, 3000)])
    item = rng.uniform([-0.5, -0.4, 0.05], [0.5, 0.4, 1.0], (800, 3))
    tilt = cv2.Rodrigues(np.array([0.15, -0.1, 0.0]))[0]  # up_frame is only roughly level
    pts = np.vstack([table, item]) @ tilt.T + [0.3, -0.2, 2.0]
    r, t, tol = sfm.floor_frame(pts)
    out = pts @ r.T + t
    assert np.abs(out[:3000, 2]).max() < 0.02 and out[3000:, 2].min() > 0.03 and tol > 0
    assert sfm.floor_frame(item) is None  # plain table: no floor points, no floor


def test_up_is_up_with_no_photos_from_one_side():
    """Real dishes filmed from above, three quarters of the way round: the mean of the photos' own 'up' leaned 15 to 30 degrees, and so did the base."""
    rng = np.random.default_rng(0)
    rs = []
    for a in np.radians(np.arange(0, 270, 9)):
        r, _ = look_at(np.array([0.5 * np.cos(a), 0.5 * np.sin(a), 0.87]))  # 60 degrees up
        rs.append(cv2.Rodrigues(np.array([0, 0, np.radians(rng.normal(0, 4))]))[0] @ r)  # nobody holds a phone quite level
    r, _ = sfm.up_frame(SimpleNamespace(R=rs, registered=lambda: list(range(len(rs)))))
    assert np.degrees(np.arccos(r[2, 2])) < 4 and np.allclose(r @ r.T, np.eye(3)) and np.linalg.det(r) > 0


def test_a_layer_of_the_food_is_not_the_table():
    """Real chicken curry on a red plate, on a plain floor: the best level patch went through the middle of the heap, and the plate was cut off."""
    rng = np.random.default_rng(0)
    a, h = rng.uniform(0, 2 * np.pi, 6000), rng.normal(0.15, 0.05, 6000)
    r = np.sqrt(rng.random(6000)) * (1 - 2 * h)
    heap = np.column_stack([r * np.cos(a), r * np.sin(a), h])
    assert sfm.floor_frame(heap) is None


def test_a_flat_salad_on_a_plain_table_is_not_the_table():
    """Real salad on a steel plate: 9700 points on the food, 900 on the wood below. The table was put right through the salad, and what lay lower was cut off."""
    rng = np.random.default_rng(0)
    a, r = rng.uniform(0, 2 * np.pi, 7000), 2.4 * np.sqrt(rng.random(7000))
    salad = np.column_stack([r * np.cos(a), r * np.sin(a), np.where(rng.random(7000) < 0.6, rng.normal(0, 0.11, 7000), rng.normal(0, 0.25, 7000))])
    a, r = rng.uniform(0, 2 * np.pi, 900), rng.uniform(2.6, 6, 900)
    wood = np.column_stack([r * np.cos(a), r * np.sin(a), rng.normal(-0.36, 0.1, 900)])
    found = sfm.floor_frame(np.vstack([salad, wood]))
    assert found is None or found[1][2] > 0.25  # none, or the wood


def test_a_sagging_surface_is_the_floor_but_a_lid_is_not():
    rng = np.random.default_rng(0)
    xy = rng.uniform(-1.5, 1.5, (3000, 2))
    sag = np.column_stack([xy, 0.05 * xy[:, 0] ** 2])  # a magazine on a chair: its sides stand 0.11 higher
    item = rng.uniform([-0.4, -0.4, 0.1], [0.4, 0.4, 1.2], (2500, 3))
    out = sfm.floor_frame(np.vstack([sag, item]))
    assert out is not None and out[0][2, 2] > 0.99
    assert np.median((item @ out[0].T + out[1])[:, 2]) > 0.5
    lid = np.column_stack([rng.uniform(-1, 1, (900, 2)), 1 + rng.normal(0, 0.012, 900)])
    sides = rng.uniform([-1, -1, 0], [1, 1, 0.9], (3000, 3))
    assert sfm.floor_frame(np.vstack([lid, sides])) is None


def test_a_cloth_that_hangs_down_all_round_is_the_floor():
    """A real shoe on a stool: half of all points were on the hanging sides, and the top was taken for a lid."""
    rng = np.random.default_rng(0)
    top = np.column_stack([rng.uniform(-1, 1, (2600, 2)), rng.normal(0, 0.012, 2600)])
    a, down = rng.uniform(-1, 1, 5000), rng.uniform(-1.5, -0.1, 5000)
    side = np.where(rng.random(5000) < 0.5, 1, -1)
    hang = np.where((rng.random(5000) < 0.5)[:, None], np.column_stack([a, side, down]), np.column_stack([side, a, down]))
    shoe = rng.uniform([-0.7, -0.25, 0.05], [0.7, 0.25, 0.6], (2200, 3))
    out = sfm.floor_frame(np.vstack([top, hang, shoe]))
    assert out is not None and abs(np.median((top @ out[0].T + out[1])[:, 2])) < 0.02


def test_the_bottom_inside_a_bowl_is_not_the_floor():
    """On a plain table no point lies outside the bowl: taking its own bottom for the table cut the base off."""
    rng = np.random.default_rng(0)
    a, h = rng.uniform(0, 2 * np.pi, 3000), rng.uniform(0, 0.9, 3000)
    wall = np.column_stack([(0.7 + 0.35 * h) * np.cos(a), (0.7 + 0.35 * h) * np.sin(a), h])
    r, a = 0.7 * np.sqrt(rng.random(1200)), rng.uniform(0, 2 * np.pi, 1200)
    bottom = np.column_stack([r * np.cos(a), r * np.sin(a), rng.normal(0, 0.003, 1200)])
    assert sfm.floor_frame(np.vstack([wall, bottom])) is None
    r = np.sqrt(rng.uniform(0.7**2, 2.5**2, 1200))  # the same bowl on a patterned table
    table = np.column_stack([r * np.cos(a), r * np.sin(a), rng.normal(-0.05, 0.003, 1200)])
    out = sfm.floor_frame(np.vstack([wall, bottom[:200], table]))
    assert out is not None and abs(np.median((table @ out[0].T + out[1])[:, 2])) < 0.02


def test_known_size_scales_and_unscales():
    model = {"verts": np.array([[0, 0, 0], [2.0, 1.0, 0.5]]), "uv_verts": np.array([[0, 0, 0], [2.0, 1.0, 0.5]]), "scaled": False,
             "glass_verts": np.zeros((0, 3))}
    rep = {"scale": {"source": "none"}, "voxel": 0.01, "warnings": [main.NO_SIZE]}
    m = main.apply_known(model, rep, main.parse_known("height=10cm"))
    assert rep["size"] == {"width": 400.0, "depth": 200.0, "height": 100.0, "unit": "mm"} and rep["detail_mm"] == 2.0
    assert rep["scale"] == {"source": "known", "known": "height=100mm"} and main.NO_SIZE not in rep["warnings"] and m["scaled"]
    main.apply_known(model, rep, main.parse_known("longest=200mm"))
    assert rep["size"]["width"] == 200.0
    main.apply_known(model, rep, None)  # built again without a measurement: back to model units
    assert rep["size"]["unit"] == "units" and rep["scale"] == {"source": "none"} and main.NO_SIZE in rep["warnings"]
    mat = {"scale": {"source": "mat", "rms_mm": 0.3}, "voxel": 0.5, "warnings": []}  # a typed size also resizes a mat scan...
    m = main.apply_known(model, mat, ("height", 5.0))
    assert m["verts"][1, 2] == 5.0 and mat["scale"]["source"] == "known" and mat["size"]["unit"] == "mm" and not mat["warnings"]
    assert main.apply_known(model, mat, None) is not m  # ...and clearing it gives the mat's size back
    assert mat["scale"] == {"source": "mat", "rms_mm": 0.3} and mat["size"]["height"] == 0.5 and mat["detail_mm"] == 0.5


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    """Like a phone capture without the mat: a patterned tablecloth, the tracker's box and the compass heading per photo."""
    rng = np.random.default_rng(1)
    cloth = cv2.GaussianBlur(cv2.resize(rng.integers(40, 220, (125, 125), dtype=np.uint8), (1000, 1000), interpolation=cv2.INTER_CUBIC), (5, 5), 0)
    textures = [_texture(rng) for _ in range(5)]
    folder = ingest.create_scan(tmp_path_factory.mktemp("scans"), "cup", {"type": "phone"})
    w, d, h = BOX
    corners = np.array([[x, y, z] for x in (-w / 2, w / 2) for y in (-d / 2, d / 2) for z in (0, h)])
    target, frames = np.array([0, 0, 40.0]), []
    for step, (dist, elev, n) in enumerate([(650, 20, 16), (420, 30, 10), (380, 62, 6)], 1):
        for az in np.linspace(0, 360, n, endpoint=False) + 7 * elev:
            e, a = np.radians(elev), np.radians(az)
            r, t = look_at(target + dist * np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)]), target)
            pc = corners @ r.T + t
            uv = pc[:, :2] / pc[:, 2:] * F + K[:2, 2]
            name = f"{len(frames) + 1:04d}.jpg"
            cv2.imwrite(str(folder / "frames" / name), _render(r, t, cloth, textures, rng), [cv2.IMWRITE_JPEG_QUALITY, 92])
            frames.append({"file": name, "source": "phone", "order": len(frames), "step": step, "heading": float(az % 360),
                           "elevation": float(elev), "box": [*uv.min(0).tolist(), *(uv.max(0) - uv.min(0)).tolist()]})
    ingest.save_frames_meta(folder, frames)
    meta = ingest.load_scan(folder)
    meta["camera"]["focal35"] = F / W * 36
    ingest.save_scan(folder, meta)
    return folder


def test_build_without_mat_then_one_measurement(scan, tmp_path):
    args = ["build", str(scan), "--quality", "draft", "--power", "full", "--formats", "ply", "--force"]
    assert main.main(args + ["--known", "height=100mm"]) == 0
    rep = read_json(scan / "out" / "report.json")
    assert rep["scale"]["source"] == "known" and rep["scale"].get("floor_tol"), rep["scale"]  # the table was found
    assert rep["size"]["height"] == 100.0, rep["size"]
    # without the mat the item's turn about Z is arbitrary (here ~14°), so measure its footprint in its own frame
    v = trimesh.load(scan / "out" / "cup.ply" if (scan / "out" / "cup.ply").exists() else scan / "out" / "model.ply", process=False).vertices
    width, depth = sorted(cv2.minAreaRect(v[:, :2].astype(np.float32))[1], reverse=True)
    assert abs(width - BOX[0]) / BOX[0] < 0.06 and abs(depth - BOX[1]) / BOX[1] < 0.08, (width, depth)  # measured about +2 / +3 %

    assert main.main(args + ["--known", "longest=240mm"]) == 0  # a new measurement: cached, only rescaled
    rep = read_json(scan / "out" / "report.json")
    assert not {"Finding features", "Solving cameras", "Carving the shape"} & set(rep["times_s"]), rep["times_s"]
    assert abs(max(rep["size"]["width"], rep["size"]["depth"]) - 240) < 0.1  # which side is the width is arbitrary too
    assert main.main(["export", str(scan), "--formats", "ply", "--to", str(tmp_path)]) == 0
    v = trimesh.load(tmp_path / "cup.ply", process=False).vertices
    assert abs(np.ptp(v[:, :2], axis=0).max() - 240) < 0.5  # re-export keeps the measured size

    assert main.main(args) == 0  # no measurement: model units and the warning again
    rep = read_json(scan / "out" / "report.json")
    assert rep["size"]["unit"] == "units" and main.NO_SIZE in rep["warnings"]


def test_a_failed_build_never_replaces_a_good_model(scan, monkeypatch, capsys):
    """Continues from the test above: the scan holds a finished model."""
    args = ["build", str(scan), "--quality", "draft", "--power", "full", "--formats", "ply", "--force"]
    model, report = scan / "cache" / "model.npz", scan / "out" / "report.json"
    good, was = read_json(report), model.read_bytes()
    assert good["verdict"]["status"] == "good", good["verdict"]
    monkeypatch.setattr("quality.photo_fit", lambda *a, **k: {"fit": 0.1, "worst": 0.05, "outline": 0.5, "checked": 0.8, "tested": 12, "hole": 0.0})
    other = ["--params", '{"texture": 512}']
    assert main.main(args + other) == 0
    rep = read_json(report)
    assert "earlier model was kept" in capsys.readouterr().out
    assert model.read_bytes() == was and rep["verdict"] == good["verdict"] and rep["texture"] == good["texture"]
    assert rep["rejected_build"]["status"] == "failed" and rep["rejected_build"]["problems"]

    assert main.main(args) == 0  # the old settings again: the good model, and no more talk of the failed one
    assert "rejected_build" not in read_json(report)
    model.unlink()  # nothing to lose: the failed model is kept so it can be looked at, and named as failed
    assert main.main(args + other) == 0
    assert read_json(report)["verdict"]["status"] == "failed" and "FAILED the check" in capsys.readouterr().out

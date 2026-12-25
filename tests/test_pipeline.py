"""End to end: render a textured box standing on the printed mat from a guided-capture-like set of views,
run `main.py build` on it, and check the measured size, the files and resume-from-cache."""

import cv2
import numpy as np
import pytest
from test_sfm import look_at

import ingest
import main
import mat
from util import read_json

W, H, F = 1280, 960, 1000.0
K = np.array([[F, 0, W / 2], [0, F, H / 2], [0, 0, 1]])
BOX = (120.0, 80.0, 100.0)  # width (X), depth (Y), height (Z) in mm
PPM = 2.0  # mat texture px per mm


def _texture(rng, size=256):
    noise = rng.integers(0, 255, (size // 8, size // 8, 3), dtype=np.uint8)
    t = cv2.resize(noise, (size, size), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(t, (3, 3), 0)


def _faces():
    w, d, h = BOX
    x0, x1, y0, y1 = -w / 2, w / 2, -d / 2, d / 2
    c = lambda x, y, z: np.array([x, y, z], float)  # noqa: E731
    return [  # corners in order around each face, normal pointing out
        ([c(x0, y0, 0), c(x1, y0, 0), c(x1, y0, h), c(x0, y0, h)], c(0, -1, 0)),
        ([c(x1, y1, 0), c(x0, y1, 0), c(x0, y1, h), c(x1, y1, h)], c(0, 1, 0)),
        ([c(x1, y0, 0), c(x1, y1, 0), c(x1, y1, h), c(x1, y0, h)], c(1, 0, 0)),
        ([c(x0, y1, 0), c(x0, y0, 0), c(x0, y0, h), c(x0, y1, h)], c(-1, 0, 0)),
        ([c(x0, y0, h), c(x1, y0, h), c(x1, y1, h), c(x0, y1, h)], c(0, 0, 1)),
    ]


def _render(r, t, board_img, textures, rng):
    img = np.full((H, W, 3), 110, np.uint8) + rng.integers(0, 20, (H, W, 3), dtype=np.uint8)  # table
    a = np.array([[1 / PPM, 0, -250], [0, -1 / PPM, 250], [0, 0, 1]])  # mat texture px -> world X, Y (front = -Y)
    hmat = K @ np.column_stack([r[:, 0], r[:, 1], t]) @ a
    warped = cv2.warpPerspective(board_img, hmat, (W, H), flags=cv2.INTER_AREA, borderValue=0)
    m = cv2.warpPerspective(np.full(board_img.shape[:2], 255, np.uint8), hmat, (W, H), flags=cv2.INTER_NEAREST)
    img[m > 0] = cv2.cvtColor(warped, cv2.COLOR_GRAY2BGR)[m > 0]
    centre = -r.T @ t
    for (corners, normal), tex in zip(_faces(), textures):
        if normal @ (centre - np.mean(corners, axis=0)) <= 0:
            continue  # back face
        pc = np.array(corners) @ r.T + t
        uv = (pc[:, :2] / pc[:, 2:] * F + K[:2, 2]).astype(np.float32)
        s = tex.shape[0]
        hf = cv2.getPerspectiveTransform(np.float32([[0, s], [s, s], [s, 0], [0, 0]]), uv)
        wf = cv2.warpPerspective(tex, hf, (W, H), flags=cv2.INTER_LINEAR)
        mf = cv2.warpPerspective(np.full((s, s), 255, np.uint8), hf, (W, H), flags=cv2.INTER_NEAREST)
        img[mf > 0] = wf[mf > 0]
    return img


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    rng = np.random.default_rng(1)
    board_img = mat.render_board(PPM)
    textures = [_texture(rng) for _ in range(5)]
    root = tmp_path_factory.mktemp("scans")
    folder = ingest.create_scan(root, "box", {"type": "photos"})
    frames = []
    target = np.array([0, 0, 40.0])
    rings = [(650, 20, 24), (420, 30, 16), (380, 62, 8)]  # distance, elevation, shots: like the 3 guided steps
    for dist, elev, n in rings:
        for _k, az in enumerate(np.linspace(0, 360, n, endpoint=False) + 7 * elev):
            e, a = np.radians(elev), np.radians(az)
            c = target + dist * np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)])
            r, t = look_at(c, target)
            name = f"{len(frames) + 1:04d}.jpg"
            cv2.imwrite(str(folder / "frames" / name), _render(r, t, board_img, textures, rng), [cv2.IMWRITE_JPEG_QUALITY, 92])
            frames.append({"file": name, "source": "synthetic", "order": len(frames)})
    ingest.save_frames_meta(folder, frames)
    meta = ingest.load_scan(folder)
    meta["camera"]["focal35"] = F / W * 36  # like EXIF: focal known roughly, refined by bundle adjustment
    ingest.save_scan(folder, meta)
    return folder


def test_build_measures_the_box(scan):
    args = ["build", str(scan), "--quality", "draft", "--power", "full", "--formats", "ply,glb,stl", "--force", "--no-box"]
    assert main.main(args) == 0
    rep = read_json(scan / "out" / "report.json")
    assert rep["scale"]["source"] == "mat"
    size = rep["size"]
    # draft preset (1.4 mm voxels), flat faces with soft texture: ~1.5 voxels per side remain (measured about +5/+8/+2 %)
    for got, want in zip((size["width"], size["depth"], size["height"]), BOX):
        assert abs(got - want) / want < 0.10, (size, BOX)
    assert rep["photos"]["used"] >= 40
    assert rep["reprojection_px"] < 1.5
    for f in ("model.ply", "model.glb", "model.stl"):
        assert (scan / "out" / f).stat().st_size > 0
    for f in ("sparse.ply", "cameras.json", "shape.obj", "preview_sparse.glb", "preview_shape.glb", "preview.glb"):  # helpers stay out of out/
        assert (scan / "cache" / f).stat().st_size > 0
    assert not (scan / "out" / "shape.obj").exists()

    # second run: everything comes from the cache, only the export runs, and out/ holds only the ticked format
    assert main.main(args[:6] + ["--formats", "obj", "--force", "--no-box"]) == 0
    assert (scan / "out" / "model.obj").exists() and (scan / "out" / "model_texture.png").exists()
    assert not any((scan / "out" / f).exists() for f in ("model.ply", "model.glb", "model.stl"))


def test_re_export_without_rebuild(scan, tmp_path):
    assert main.main(["export", str(scan), "--formats", "3mf", "--to", str(tmp_path), "--conflict", "keep_both"]) == 0
    assert (tmp_path / "box.3mf").exists()


def test_step_by_step_with_a_shape_edited_elsewhere(scan, tmp_path):
    import trimesh

    import export

    base = ["build", str(scan), "--quality", "draft", "--power", "full", "--formats", "ply", "--force", "--no-box"]
    cache = scan / "cache"
    (feats,) = cache.glob("features-*.npz")
    feats_t, model_t = feats.stat().st_mtime_ns, (cache / "model.npz").stat().st_mtime_ns
    meshes = set(cache.glob("mesh-*.npz"))
    # a step-6 setting: steps 1-5 stay cached, the shape is carved again (next to the stock one), nothing is textured
    assert main.main(base + ["--params", '{"voxels": 100}', "--until", "6"]) == 0
    assert set(cache.glob("features-*.npz")) == {feats} and (cache / "model.npz").stat().st_mtime_ns == model_t
    assert feats.stat().st_mtime_ns >= feats_t  # only touched (kept as recently used), not rewritten
    assert meshes < set(cache.glob("mesh-*.npz"))
    assert (cache / "shape.obj").stat().st_size > 0

    # "Blender": smooth the shape, save it as OBJ, bring it back to be textured
    m = trimesh.load(str(cache / "shape.obj"), force="mesh", process=False)
    trimesh.smoothing.filter_taubin(m, iterations=10)
    m.export(str(tmp_path / "smooth.obj"))
    assert main.main(base + ["--params", '{"voxels": 100}', "--mesh", str(tmp_path / "smooth.obj")]) == 0
    rep = read_json(scan / "out" / "report.json")
    assert rep["edited_shape"] and rep["params"] == {"voxels": 100}
    for got, want in zip((rep["size"]["width"], rep["size"]["depth"], rep["size"]["height"]), BOX):
        assert abs(got - want) / want < 0.12, (rep["size"], BOX)
    model = export.load_model(cache / "model.npz")
    assert len(model["faces"]) == len(m.faces) and model["texture"].std() > 10

    # a shape moved away in Blender is refused; then back to the stock build
    m.apply_translation([500, 0, 0])
    m.export(str(tmp_path / "moved.obj"))
    assert main.main(base + ["--mesh", str(tmp_path / "moved.obj")]) == 2
    assert main.main(base + ["--original-shape"]) == 0
    assert not read_json(scan / "out" / "report.json")["edited_shape"]

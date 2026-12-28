import numpy as np
import pytest
import trimesh

import export
from util import UserError


def cube_model():
    """A 100 mm textured cube standing on the floor (Z from 0 to 100)."""
    m = trimesh.creation.box((100, 100, 100))
    m.apply_translation((0, 0, 50))
    v = np.asarray(m.vertices)
    f = np.asarray(m.faces)
    uvs = (v[:, :2] - v[:, :2].min(0)) / 100.0
    tex = np.zeros((64, 64, 3), np.uint8)
    tex[:, :, 2] = 200  # red in BGR
    return {"verts": v, "faces": f, "vcol": np.tile([0, 0, 200], (len(v), 1)).astype(np.uint8),
            "uv_verts": v, "uv_faces": f, "uvs": uvs.astype(np.float32), "texture": tex, "scaled": True,
            "glass_verts": np.zeros((0, 3)), "glass_faces": np.zeros((0, 3), int)}


def test_all_formats_round_trip(tmp_path):
    model = cube_model()
    fmts = [f for f in export.FORMATS if f != "usdz"]
    written = export.export(model, fmts, tmp_path)
    names = {p.name for p in written}
    assert {"model.ply", "model.glb", "model.obj", "model.mtl", "model_texture.png", "model.stl", "model.3mf"} <= names
    assert "model_texture.png" in (tmp_path / "model.mtl").read_text()
    for f, size, up in [("ply", 100, 2), ("stl", 100, 2), ("3mf", 100, 2), ("obj", 100, 1), ("glb", 0.1, 1)]:
        m = trimesh.load(tmp_path / f"model.{f}", force="mesh")
        ext = m.bounds[1] - m.bounds[0]
        assert np.allclose(ext, size, rtol=1e-3), (f, ext)
        assert m.bounds[0][up] == pytest.approx(0, abs=1e-6 * size), (f, m.bounds)  # floor at 0 on the up axis
        assert len(m.faces) == 12


def test_glb_material_is_matte_and_full_brightness(tmp_path):
    import json
    import struct

    export.export(cube_model(), ["glb"], tmp_path)
    d = (tmp_path / "model.glb").read_bytes()
    gltf = json.loads(d[20:20 + struct.unpack("<I", d[12:16])[0]])
    pbr = gltf["materials"][0]["pbrMetallicRoughness"]
    assert pbr.get("metallicFactor") == 0 and pbr.get("baseColorFactor", [1, 1, 1, 1]) == [1, 1, 1, 1]
    assert "baseColorTexture" in pbr


def test_a_glass_part_is_see_through_and_survives_the_cache(tmp_path):
    model = cube_model()
    model["glass_verts"], model["glass_faces"] = model["verts"] * 2, model["faces"]
    export.save_model(model, tmp_path / "model.npz")
    export.export(export.load_model(tmp_path / "model.npz"), ["glb", "stl"], tmp_path)
    parts = trimesh.load(tmp_path / "model.glb").geometry.values()
    assert sorted(p.visual.material.alphaMode or "OPAQUE" for p in parts) == ["BLEND", "OPAQUE"]
    assert len(trimesh.load(tmp_path / "model.stl").faces) == 12  # a print gets the solid part only



@pytest.mark.skipif(not export.usdz_available(), reason="USDZ add-on not installed")
def test_usdz(tmp_path):
    from pxr import Usd, UsdGeom

    out = export.export(cube_model(), ["usdz"], tmp_path)
    st = Usd.Stage.Open(str(out[0]))
    assert UsdGeom.GetStageUpAxis(st) == UsdGeom.Tokens.y and len(UsdGeom.Mesh(st.GetPrimAtPath("/Model/Mesh")).GetPointsAttr().Get()) == 8


def test_keep_both_and_names(tmp_path):
    model = cube_model()
    export.export(model, ["glb", "obj"], tmp_path, base="Mug")
    second = export.export(model, ["glb", "obj"], tmp_path, base="Mug", conflict="keep_both")
    assert {p.name for p in second} == {"Mug (2).glb", "Mug (2).obj", "Mug (2).mtl", "Mug (2)_texture.png"}


def test_cache_round_trip(tmp_path):
    model = cube_model()
    export.save_model(model, tmp_path / "model.npz")
    back = export.load_model(tmp_path / "model.npz")
    assert np.array_equal(back["texture"], model["texture"]) and np.allclose(back["verts"], model["verts"])


def test_parse_formats():
    assert export.parse_formats("1,2,5") == ["ply", "glb", "stl"]
    assert export.parse_formats("all") == export.FORMATS
    with pytest.raises(UserError):
        export.parse_formats("fbx")

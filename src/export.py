"""Write the model in the formats the user picks. All come from one mesh + texture.

Units / axes per format: PLY, STL, 3MF in mm with Z up; OBJ in mm with Y up; GLB and USDZ in metres with Y up
(real size in AR). Every file is written atomically (never half-written).
"""

from __future__ import annotations

import io
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from util import UserError, atomic_write_bytes

FORMATS = ["ply", "glb", "obj", "usdz", "stl", "3mf"]
DEFAULT = ["ply", "glb", "stl"]
LABELS = {"ply": "PLY", "glb": "GLB", "obj": "OBJ", "usdz": "USDZ", "stl": "STL", "3mf": "3MF"}
Z_TO_Y = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # (x, y, z) -> (x, z, -y)


def parse_formats(text: str) -> list[str]:
    """"glb,stl", "1,3" or "all" as a list of formats, without repeats. Raises UserError for an unknown one."""
    if text.strip().lower() == "all":
        return list(FORMATS)
    out = []
    for t in text.replace(" ", "").lower().split(","):
        if t.isdigit() and 1 <= int(t) <= len(FORMATS):
            t = FORMATS[int(t) - 1]
        if t not in FORMATS:
            raise UserError(f"Unknown format '{t}'. Choose from: {', '.join(FORMATS)} (or 'all').")
        if t not in out:
            out.append(t)
    return out


def ask_formats() -> list[str]:
    """Terminal menu when --formats is not given."""
    menu = " ".join(f"{i + 1} {LABELS[f]}" for i, f in enumerate(FORMATS))
    try:
        ans = input(f"Export formats [{menu}] (Enter = 1,2,5): ").strip()
    except EOFError:
        ans = ""
    return parse_formats(ans) if ans else list(DEFAULT)


def usdz_available() -> bool:
    """Is the USDZ add-on installed?"""
    try:
        import pxr  # noqa: F401  (from the USDZ add-on)

        return True
    except ImportError:
        return False


def _textured(model, rot, scale):
    """The model as a trimesh mesh with its photo texture. rot turns it into the format's axes, scale into its unit."""
    import trimesh
    from PIL import Image

    v = model["uv_verts"] @ rot.T * scale
    img = Image.fromarray(model["texture"][:, :, ::-1])  # BGR -> RGB
    # explicit matte material: trimesh's default darkens the photo (0.4 factor) and glTF treats a missing metallic as metal
    mat = trimesh.visual.material.PBRMaterial(baseColorTexture=img, baseColorFactor=[255, 255, 255, 255], metallicFactor=0.0, roughnessFactor=0.9)
    vis = trimesh.visual.TextureVisuals(uv=model["uvs"], material=mat)
    m = trimesh.Trimesh(v, model["uv_faces"], visual=vis, process=False)
    # without normals glTF viewers must shade every triangle flat (facets show); take them from the welded mesh so the
    # UV seams, where vertices are split, don't show as creases. uv_verts are copies of verts, so the lookup is exact.
    weld = trimesh.Trimesh(model["verts"], model["faces"], process=False)
    _, j = cKDTree(model["verts"]).query(model["uv_verts"])
    m.vertex_normals = weld.vertex_normals[j] @ rot.T
    return m


def _glb(model) -> bytes:
    """GLB: the only format that gets the see-through part (a glass dome) as well.
    shortcut: the others hold just the solid one, OBJ and USDZ could carry it as a second material."""
    import trimesh

    parts = [_textured(model, Z_TO_Y, 0.001)]
    if len(model["glass_faces"]):
        clear = trimesh.visual.material.PBRMaterial(baseColorFactor=[225, 235, 240, 60], alphaMode="BLEND", doubleSided=True, metallicFactor=0.0, roughnessFactor=0.1)
        parts.append(trimesh.Trimesh(model["glass_verts"] @ Z_TO_Y.T * 0.001, model["glass_faces"], process=False,
                                     visual=trimesh.visual.TextureVisuals(uv=np.zeros((len(model["glass_verts"]), 2)), material=clear)))
    return trimesh.Scene(parts).export(file_type="glb", include_normals=True)


def _plain(model, colours: bool):
    """The model as a trimesh mesh without a texture, in mm with Z up; colours: with a colour per point."""
    import trimesh

    kw = {"vertex_colors": np.column_stack([model["vcol"][:, ::-1], np.full(len(model["vcol"]), 255)]).astype(np.uint8)} if colours else {}
    return trimesh.Trimesh(model["verts"], model["faces"], process=False, **kw)


def file_names(fmt: str, base: str) -> list[str]:
    """The files a format is written to: OBJ needs three, all others one."""
    return [f"{base}.obj", f"{base}.mtl", f"{base}_texture.png"] if fmt == "obj" else [f"{base}.{fmt}"]


def export(model: dict, formats: list[str], out_dir: Path, base: str = "model", conflict: str = "replace") -> list[Path]:
    """conflict: 'replace' or 'keep_both' (adds ' (2)' to new files)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if "usdz" in formats and not usdz_available():
        raise UserError("USDZ needs the 'USDZ export' add-on: Tools → Add-ons, or: python src/main.py addon install usdz")
    if conflict == "keep_both":
        stem, i = base, 2
        while any((out_dir / n).exists() for f in formats for n in file_names(f, base)):
            base, i = f"{stem} ({i})", i + 1
    written = []
    for f in formats:
        if f == "ply":
            data = _plain(model, True).export(file_type="ply")
        elif f == "stl":
            data = _plain(model, False).export(file_type="stl")
        elif f == "3mf":
            data = _plain(model, False).export(file_type="3mf")
        elif f == "glb":
            data = _glb(model)
        elif f == "obj":
            from trimesh.exchange.obj import export_obj

            text, files = export_obj(_textured(model, Z_TO_Y, 1.0), include_texture=True, return_texture=True,
                                     mtl_name=f"{base}.mtl", header="Photogrammetry")
            tex_name = next(k for k in files if k.endswith(".png"))
            mtl = files[f"{base}.mtl"].decode() if isinstance(files[f"{base}.mtl"], bytes) else files[f"{base}.mtl"]
            atomic_write_bytes(out_dir / f"{base}_texture.png", files[tex_name])
            atomic_write_bytes(out_dir / f"{base}.mtl", mtl.replace(tex_name, f"{base}_texture.png").encode())
            atomic_write_bytes(out_dir / f"{base}.obj", text.encode())
            written += [out_dir / f"{base}.obj", out_dir / f"{base}.mtl", out_dir / f"{base}_texture.png"]
            continue
        elif f == "usdz":
            written.append(_write_usdz(model, out_dir / f"{base}.usdz"))
            continue
        else:
            raise UserError(f"Unknown format {f}")
        atomic_write_bytes(out_dir / f"{base}.{f}", data)
        written.append(out_dir / f"{base}.{f}")
    return written


def _write_usdz(model: dict, path: Path) -> Path:
    """USD mesh + UVs + UsdPreviewSurface texture, packed for iPhone/iPad/Mac Quick Look (metres, Y up)."""
    from PIL import Image
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdUtils, Vt

    tmp = Path(tempfile.mkdtemp(prefix="usdz_"))
    try:
        Image.fromarray(model["texture"][:, :, ::-1]).save(tmp / "texture.png")
        stage = Usd.Stage.CreateNew(str(tmp / "model.usdc"))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
        UsdGeom.SetStageMetersPerUnit(stage, 1.0)
        root = UsdGeom.Xform.Define(stage, "/Model")
        stage.SetDefaultPrim(root.GetPrim())
        mesh = UsdGeom.Mesh.Define(stage, "/Model/Mesh")
        v = model["uv_verts"] @ Z_TO_Y.T * 0.001
        f = model["uv_faces"]
        mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in v]))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(f)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(f.ravel().tolist()))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        lo, hi = v.min(0), v.max(0)
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
        st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
        st.Set(Vt.Vec2fArray([Gf.Vec2f(float(a), float(b)) for a, b in model["uvs"]]))
        mat = UsdShade.Material.Define(stage, "/Model/Material")
        sh = UsdShade.Shader.Define(stage, "/Model/Material/Surface")
        sh.CreateIdAttr("UsdPreviewSurface")
        sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
        reader = UsdShade.Shader.Define(stage, "/Model/Material/stReader")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, "/Model/Material/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("texture.png")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
        tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
        sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(tex.ConnectableAPI(), "rgb")
        mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
        stage.GetRootLayer().Save()
        out_tmp = tmp / "out.usdz"
        if not UsdUtils.CreateNewARKitUsdzPackage(Sdf.AssetPath(str(tmp / "model.usdc")), str(out_tmp)):
            raise UserError("USDZ packaging failed.")
        os.replace(out_tmp, path) if Path(out_tmp).drive == path.drive else shutil.move(str(out_tmp), path)
        return path
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def preview_glb(model: dict) -> bytes:
    """Textured GLB for the in-app 3D preview (always written to the scan cache)."""
    return _glb(model)


def save_model(model: dict, path: Path) -> None:
    """Cache the mesh + texture so formats can be exported later without rebuilding."""
    import cv2

    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: model[k] for k in ("verts", "faces", "vcol", "uv_verts", "uv_faces", "uvs", "glass_verts", "glass_faces")},
                        texture_png=np.frombuffer(cv2.imencode(".png", model["texture"])[1].tobytes(), np.uint8),
                        scaled=np.array(model.get("scaled", True)), key=np.array(model.get("key", "")))
    atomic_write_bytes(path, buf.getvalue())


def load_model(path: Path) -> dict:
    """Read cache/model.npz: the points, triangles and texture of a built model, in mm with Z up. Raises UserError when there is none."""
    import cv2

    if not Path(path).exists():
        raise UserError("This scan has no built model yet. Build it first.")
    z = np.load(path, allow_pickle=False)  # never unpickle: a cache file could have been tampered with
    m = {k: z[k] for k in ("verts", "faces", "vcol", "uv_verts", "uv_faces", "uvs")}
    m.update({"glass_verts": z["glass_verts"], "glass_faces": z["glass_faces"]} if "glass_verts" in z.files
             else {"glass_verts": np.zeros((0, 3)), "glass_faces": np.zeros((0, 3), int)})  # built before there was glass
    m["texture"] = cv2.imdecode(z["texture_png"], cv2.IMREAD_COLOR)
    m["scaled"] = bool(z["scaled"])
    m["key"] = str(z["key"]) if "key" in z.files else ""
    return m

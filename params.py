"""Every build-step setting in one table. The defaults are the values the build always used; a dict of overrides
(Tools → Step settings…, `build --params`) changes only the keys it names. Empty overrides = the stock build."""

from __future__ import annotations

from typing import NamedTuple

QUALITY = {"draft": (960, 128, 1024), "normal": (1280, 256, 2048), "high": (1600, 384, 4096)}  # image px, voxels, texture
# the texture carries the fine detail
MAX_FACES = {"draft": 30_000, "normal": 80_000, "high": 160_000}
DEPTH = {"draft": (360, 48, 24), "normal": (480, 64, 40), "high": (640, 80, 60)}  # depth map px, planes, photos (cost ~ product)


class Param(NamedTuple):
    key: str
    label: str
    default: object  # a dict {quality: value} follows the Quality preset
    lo: float | None
    hi: float | None
    tip: str
    advanced: bool = False
    choices: tuple = ()


def _q(table, i=None):
    return {q: (v if i is None else v[i]) for q, v in table.items()}


PARAMS: dict[int, list[Param]] = {
    1: [Param("photo_px", "Photo size (px)", _q(QUALITY, 0), 480, 4000, "Long side the photos are shrunk to for steps 1–6. Bigger: more detail, slower.")],
    2: [Param("features", "Features per photo", 4000, 500, 20000, "SIFT points looked for in each photo. More helps plain items, costs time.")],
    3: [Param("ratio", "Match strictness (ratio)", 0.8, 0.5, 0.95, "Lower = stricter matches (fewer, surer). Higher = more matches, more mistakes."),
        Param("min_inliers", "Min matches per pair", 30, 8, 200, "A photo pair needs this many agreeing matches to count.", True),
        Param("ransac_px", "RANSAC tolerance (px)", 1.5, 0.3, 10.0, "How far a match may be from the solved camera motion.", True),
        Param("flann_checks", "Matcher search effort", 48, 8, 512, "FLANN checks: higher = more exact nearest neighbours, slower.", True)],
    4: [Param("refine_focal", "Refine focal length", "auto", None, None, "auto: only when the camera is not calibrated.", False, ("auto", "on", "off")),
        Param("pnp_px", "Camera placing tolerance (px)", 4.0, 0.5, 20.0, "PnP reprojection error allowed when adding a photo.", True),
        Param("pnp_iters", "Camera placing tries", 300, 50, 5000, "PnP RANSAC iterations per photo.", True)],
    5: [Param("cutout", "Cutting out", "auto", None, None, "auto: the AI model, on the graphics card if it can. processor: the AI model without the "
              "graphics card. colour: without any AI (faster without a graphics card, but rougher and mixes up colours).", False, ("auto", "processor", "colour")),
        Param("box_pad", "Box padding", 0.1, 0.0, 0.5, "Extra room around the item's box, as a share of its size."),
        Param("region_pad", "Region padding", 0.08, 0.0, 0.5, "Extra room around the item's 3D region.", True),
        Param("vote", "Inside-box vote share", 0.5, 0.1, 1.0, "A 3D point belongs to the item if it is inside the box in this share of photos.", True)],
    6: [Param("voxels", "Voxels (long side)", _q(QUALITY, 1), 32, 768, "Shape grid resolution. Memory and time grow with the cube of this."),
        Param("max_faces", "Max triangles", MAX_FACES, 2000, 1_000_000, "Above this the mesh is simplified. More: finer shape, bigger files."),
        Param("depth_px", "Depth map size (px)", _q(DEPTH, 0), 120, 1600, "Long side of each depth map.", True),
        Param("depth_planes", "Depth planes", _q(DEPTH, 1), 8, 256, "Depth steps searched per pixel.", True),
        Param("depth_views", "Depth map photos", _q(DEPTH, 2), 4, 300, "Most photos that get a depth map.", True),
        Param("carve_tol", "Carve tolerance", 0.05, 0.0, 0.5, "Share of photos whose outline may wrongly cut a voxel (absorbs bad masks).", True),
        Param("free_hits", "Free-space hits", 3, 1, 50, "Camera rays needed to open a hollow (bowls, cups).", True),
        Param("refine_thresh", "Colour-carve threshold", 12.0, 1.0, 60.0, "Plain items only: colour spread that counts as air.", True),
        Param("refine_passes", "Colour-carve passes", 25, 1, 200, "Plain items only: peeling passes.", True),
        Param("fuse_empty", "Depth fuse air weight", 0.3, 0.0, 1.0, "How much 'seen as air' counts against the hull.", True)],
    7: [Param("texture", "Texture size (px)", _q(QUALITY, 2), 256, 8192, "Width and height of the texture image.")],
}
BY_KEY = {p.key: p for ps in PARAMS.values() for p in ps}
STEP_OF = {p.key: n for n, ps in PARAMS.items() for p in ps}


def default(key: str, quality: str):
    d = BY_KEY[key].default
    return d[quality] if isinstance(d, dict) else d


def resolve(quality: str, overrides: dict | None = None) -> dict:
    """All settings for one build. Unknown keys and None are ignored; numbers are kept inside each field's range."""
    out = {k: default(k, quality) for k in BY_KEY}
    for k, v in (overrides or {}).items():
        p = BY_KEY.get(k)
        if p is None or v is None:
            continue
        if p.choices:
            if v in p.choices:
                out[k] = v
            continue
        d = out[k]
        v = type(d)(v)  # int stays int
        out[k] = min(max(v, type(d)(p.lo)), type(d)(p.hi))
    return out


def step(n: int, values: dict) -> dict:
    """The settings of one step (they go into that step's cache key)."""
    return {p.key: values[p.key] for p in PARAMS.get(n, [])}

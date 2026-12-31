"""Is the finished model any good? Measured on the photos themselves, so a bad build is never presented as a good one.

The main check predicts some photos from other photos through the 3D model: a pixel of the item is a spot on the model, and
the neighbouring photos must show the same thing there. A wrong shape or a wrongly placed camera shifts the picture, and the
two no longer match. The build never sees this score, so it can't be fooled by a model that only looks finished.
"""

from __future__ import annotations

import cv2
import numpy as np

import mesh

GOOD, USABLE, FAILED = "good", "usable", "failed"
TEST_PHOTOS = 12
SIDE = 320  # px, long side of the item where it is compared (whatever its size in the photo)
THIN = 39  # px there: parts thinner than this (a mouse's cable) may be missing without the whole model being called failed
SAME = 0.6  # match (-1..1) from which two photos show the same thing
# (failed below, good from), set with benchmarks/score_scans.py: good builds against bad ones and models damaged on purpose
FIT = (0.4, 0.7)
SURE_OUTLINE = 0.82  # from here the shape is right even where the picture on it can't be compared
OUTLINE = (0.75, 0.87)
CLOSED = (0.85, 0.94)  # 1 - hole
CHECKED = 0.5  # of the surface: with less, a model can be wrong and nothing shows it (a known plain mug: 0.44, its inside 1 cm too shallow)
TOO_BIG = 1.25  # times the box the item had during the scan, both ways: background was built too
TOO_LOW = 0.9  # of that box's height: a part is missing (a real mug without its handle: 0.88; complete models: 0.93 and up)


def _surface(verts, faces, n: int = 400_000) -> np.ndarray:
    """Points spread evenly over the model."""
    rng = np.random.default_rng(0)
    tri = verts[faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    k = rng.choice(len(faces), n, p=area / area.sum())
    u = np.sqrt(rng.random(n))
    v = rng.random(n)
    return np.einsum("nk,nkd->nd", np.column_stack([1 - u, u * (1 - v), u * v]), tri[k])


def _depth(pts, r, t, k, w: int, h: int) -> np.ndarray:
    """Distance to the model per pixel, inf where the photo looks past it."""
    uv, z = mesh.project(pts, r, t, k)
    uv += 0.5  # pixel centres sit at whole numbers
    ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 1] >= 0) & (uv[:, 0] < w) & (uv[:, 1] < h)
    buf = np.full((h, w), np.inf, np.float32)
    np.minimum.at(buf, (uv[ok, 1].astype(int), uv[ok, 0].astype(int)), z[ok].astype(np.float32))
    near = cv2.erode(buf, np.ones((3, 3), np.uint8))  # the nearest around: holes between the points, and points of the far side shining through
    near[near > 1e30] = np.inf  # erode turns inf into the largest number
    gap = np.isfinite(near)
    gap[gap] = buf[gap] > 1.02 * near[gap]
    return np.where(gap, near, buf)


def _match(a, b, inside, win: int = 11) -> np.ndarray:
    """How alike two pictures are around each pixel (-1..1, 1 = the same but for brightness), nan where the first is plain."""
    a, b, m = a.astype(np.float32), b.astype(np.float32), inside.astype(np.float32)
    box = lambda x: cv2.boxFilter(x * m, -1, (win, win), normalize=False)  # noqa: E731
    n = np.maximum(cv2.boxFilter(m, -1, (win, win), normalize=False), 1)
    ma, mb = box(a) / n, box(b) / n
    va, vb = box(a * a) / n - ma * ma, box(b * b) / n - mb * mb
    z = (box(a * b) / n - ma * mb) / np.sqrt(np.maximum(va * vb, 1e-6))
    return np.where(inside & (n > 0.5 * win * win) & (va > 25), z, np.nan)  # va: about 5 grey levels of detail


def photo_fit(verts, faces, cams, get_image, masks=None, boxes=None) -> dict:
    """cams: [(R, t) or None] per photo; get_image(i) -> (picture, K); masks: cut-outs (any size) or None per photo.
    Over TEST_PHOTOS spread around the item: "fit" = share of the item's surface that looks the same from the neighbouring photos
    (median photo), "worst" = that of the 20 % worst photos, "outline" = overlap of the model's outline with the cut-outs, "body" = the same without thin parts such as a cable,
    "checked" = share of the surface with enough detail to compare, "hole" = share of the item where the photos look straight through
    the model, "size" = the model's (width, height) in the photos compared with the item's box there (boxes: (x, y, w, h) per photo, from
    the scan; the build does not make them, so they also show a part that every cut-out lacks). None = could not be measured."""
    placed = [i for i, c in enumerate(cams) if c is not None]
    test = [i for i in placed if masks is not None and masks[i] is not None]
    test = test if len(test) >= TEST_PHOTOS else placed
    verts = np.asarray(verts, float)
    pts = _surface(verts, np.asarray(faces))
    centre = (pts.max(0) + pts.min(0)) / 2
    dirs = {i: -cams[i][0].T @ cams[i][1] - centre for i in placed}
    dirs = {i: d / np.linalg.norm(d) for i, d in dirs.items()}
    cache: dict = {}

    def view(i):
        """The item cut from photo i: (grey picture, its K, distance to the model, cut-out), or None."""
        if i not in cache:
            cache[i] = None
            img, k = get_image(i)
            uv, z = mesh.project(pts[::40], *cams[i], k)
            if img is None or not (z > 0).any():
                return None
            size = np.array(img.shape[1::-1])
            corners = [uv[z > 0].min(0), uv[z > 0].max(0)]
            mask = masks[i] if masks is not None else None
            if mask is not None and mask.any():  # also what the model misses
                x, y, w, h = cv2.boundingRect(mask)
                corners += list(np.array([[x, y], [x + w, y + h]]) * size / mask.shape[1::-1])
            lo = np.clip(np.floor(np.min(corners, axis=0)) - 8, 0, size).astype(int)
            hi = np.clip(np.ceil(np.max(corners, axis=0)) + 8, 0, size).astype(int)
            if (hi - lo).min() < 16:
                return None
            s = min(1.0, SIDE / (hi - lo).max())
            small = cv2.resize(cv2.cvtColor(img[lo[1]:hi[1], lo[0]:hi[0]], cv2.COLOR_BGR2GRAY), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            to_small = mesh.scaled_k(np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]]), s)
            if mask is not None:
                full = np.diag([*(size / mask.shape[1::-1]), 1.0])
                mask = cv2.warpAffine(mask, (to_small @ full)[:2], small.shape[::-1], flags=cv2.INTER_NEAREST) > 0
            k = to_small @ k
            cache[i] = small, k, _depth(pts, *cams[i], k, *small.shape[::-1]), mask
        return cache[i]

    fit, checked, outline, body, hole, size = [], [], [], [], [], []
    no_thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (THIN, THIN))
    for i in test[:: max(1, round(len(test) / TEST_PHOTOS))]:
        if view(i) is None:
            if get_image(i)[0] is not None:
                fit.append(0.0), checked.append(0.0)  # the camera does not even see the model
            continue
        img, k, dep, mask = view(i)
        h, w = img.shape
        if boxes is not None and boxes[i] is not None and np.isfinite(dep).any():
            full, k_full = get_image(i)
            uv = np.clip(mesh.project(verts, *cams[i], k_full)[0], 0, full.shape[1::-1])  # a box ends at the photo's edge too
            size.append(np.ptp(uv, axis=0) / boxes[i][2:])
        ys, xs = np.nonzero(np.isfinite(dep))
        if len(xs) < 200:
            fit.append(0.0), checked.append(0.0)
            continue
        x = np.column_stack([xs, ys, np.ones(len(xs))]) @ np.linalg.inv(k).T * dep[ys, xs, None]
        world = (x - cams[i][1]) @ cams[i][0]
        angle = {j: float(np.degrees(np.arccos(np.clip(dirs[i] @ dirs[j], -1, 1)))) for j in placed if j != i}
        total, count = np.zeros((h, w)), np.zeros((h, w))
        for j in [j for j in sorted(angle, key=angle.get) if angle[j] >= 8][:3]:  # some angle: else a wrong shape would hardly show
            if angle[j] > 40 or view(j) is None:
                continue
            other, kj, dj, _ = view(j)
            uv, z = mesh.project(world, *cams[j], kj)
            u, v = np.floor(uv + 0.5).astype(int).T
            ok = (z > 0) & (u >= 0) & (v >= 0) & (u < other.shape[1]) & (v < other.shape[0])
            ok[ok] = z[ok] <= 1.02 * dj[v[ok], u[ok]]  # not hidden there
            mx, my, seen = np.full((h, w), -1, np.float32), np.full((h, w), -1, np.float32), np.zeros((h, w), bool)
            mx[ys, xs], my[ys, xs], seen[ys, xs] = uv[:, 0], uv[:, 1], ok
            z = _match(img, cv2.remap(other, mx, my, cv2.INTER_LINEAR), seen)
            total += np.nan_to_num(z)  # all of them, not the best one: photos with the same mistake agree with each other
            count += np.isfinite(z)
        some = count > 0
        checked.append(some.sum() / len(xs))
        if some.sum() > max(200, 0.05 * len(xs)):
            fit.append(float((total[some] / count[some] > SAME).mean()))
        if mask is not None:
            shown = np.isfinite(dep)
            outline.append((mask & shown).sum() / max((mask | shown).sum(), 1))
            thick = [cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, no_thin) > 0 for m in (mask, shown)]
            body.append((thick[0] & thick[1]).sum() / max((thick[0] | thick[1]).sum(), 1))
            inside = cv2.erode(mask.astype(np.uint8), np.ones((17, 17), np.uint8), borderValue=1) > 0  # well inside the item, not at its edge
            hole.append((inside & ~shown).sum() / max(mask.sum(), 1))
    mid = lambda v, q=50: round(float(np.percentile(v, q)), 3) if v else None  # noqa: E731
    return {"fit": mid(fit), "worst": mid(fit, 20), "outline": mid(outline), "body": mid(body), "checked": mid(checked), "tested": len(fit),
            "hole": round(float(np.sort(hole)[-2]), 3) if len(hole) > 1 else None,  # the 2nd worst photo: one bad cut-out is no hole
            "size": [round(float(v), 2) for v in np.median(size, axis=0)] if len(size) >= 5 else None}


def verdict(fit: dict, used: int, total: int, outlines: int, gap: tuple[int, str | None] = (0, None)) -> dict:
    """{"status": good / usable / failed, "problems": [what is wrong and what to do]}. fit: from photo_fit; used of total photos
    were placed, `outlines` of them have a cut-out; gap: mesh.coverage_warning."""
    bad, weak = [], []

    def judge(value, fail, good, text):
        if value is not None and value < good:
            (bad if value < fail else weak).append(text)

    judge(used / max(total, 1), 0.35, 0.65, f"Only {used} of {total} photos could be lined up. Scan again in small, slow steps, keep the item still, and "
          "put it on the mat or on something with a pattern.")
    judge(outlines / max(used, 1), 0.5, 0.7, f"The item could be cut out of its background in only {outlines} of {used} photos. Use a plain background in a "
          "colour different from the item, in even light.")
    thin_only = (fit.get("body") or 0) >= OUTLINE[0]  # a cable is missing, the item itself is fine
    judge(fit["outline"], 0 if thin_only else OUTLINE[0], OUTLINE[1], "The model's outline differs from the photos: a part is missing (often a thin one, "
          "such as a cable), or some background was built with it. Scan again with more photos from low and high up, and nothing else touching the item.")
    judge(None if fit["hole"] is None else 1 - fit["hole"], *CLOSED, "The model has a hole where the photos show the item. Scan again with more photos "
          "that look into that place, for example from above.")
    if fit.get("size") and min(fit["size"]) > TOO_BIG:
        bad.append("The model is much larger than the item was during the scan: some background was built with it. Scan again with nothing else near "
                   "the item, and walk all the way round.")
    elif fit.get("size") and (fit["size"][1] < 0.5 or fit["size"][0] < 0.35):  # the box is often too wide, hardly ever too high
        bad.append("More than half of the item is missing: thin or moving parts, such as leaves, are cut away when the photos don't agree on them. "
                   "Keep the item completely still and scan again in small steps.")
    elif fit.get("size") and fit["size"][1] < TOO_LOW:
        weak.append("The model is less high than the item was during the scan: a plain or see-through part, such as a lid, may be missing. "
                    "Compare it with the real item.")
    if fit["fit"] is not None and fit["fit"] < FIT[1]:
        # through a wire mesh or glass the photos never match, however right the shape: it only fails a model that is not sure to have the right outline
        # and height either (a clear bottle, right all over: 0.13)
        if fit["fit"] < FIT[0] and (bad or fit["outline"] is None or fit["outline"] < SURE_OUTLINE or (fit.get("size") or [1, 1])[1] < TOO_LOW):
            bad.append("The model does not match the photos. That happens when the item or the light moved, or with shiny or see-through parts. "
                       "Keep both still, dust shiny parts with washable matte spray or powder if that is safe, and scan again.")
        else:
            weak.append("Parts of the model do not match the photos. That is normal where you can see through the item, such as a wire mesh, "
                        "or where it shines: the model is solid there, with the picture painted on. Compare it with the real item.")
    if fit["fit"] is not None and not bad and not weak and fit["worst"] < FIT[0]:
        weak.append("One side of the model does not match the photos. Turn the model to find it, then scan that side again.")
    if gap[1]:
        (bad if gap[0] >= mesh.HALF else weak).append(gap[1])
    if not bad and (fit["fit"] is None or fit["checked"] < CHECKED):
        weak.append("Much of the item is too plain to measure or to check: the shape is an estimate there, most of all inside a deep plain item. "
                    "Compare it with the real item yourself.")
    return {"status": FAILED if bad else USABLE if weak else GOOD, "problems": bad + weak, **fit}

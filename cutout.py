"""Cut the item out of its background with a small AI model (SAM 2.1 tiny, Apache-2.0), told where the item is by the solved
cameras: they all point at it, and its 3D points show in every photo. The colour method (mesh.make_masks) is the backup:
without the model file, or when the photos agree better on its outlines.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

import mesh
import power
import syscheck
import track

log = logging.getLogger(__name__)
SOURCE = "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/b9034919d2d898944252ac8984061e0efa48ed21/onnx/"
FILES = {  # sha256
    "vision_encoder.onnx": "4f30aacd3aaefbca81a0b7fe4c1fc96345570ea0a6f80ced599493d1b3be2e8c",
    "vision_encoder.onnx_data": "e83df9866a5afe68ea7f0f721f18f65137fc3acbf0da1c74e946d363e09c69cc",
    "prompt_encoder_mask_decoder.onnx": "874414704c5d686db7d206a35f6e15d26563d50c8c4468fccc6739bd7e491dcf",
    "prompt_encoder_mask_decoder.onnx_data": "e9874d900dd4134ed60eab1e97910327c2419e0b2954485d8fd6e7f1a1470f47",
}
# for depth.py: made by tools/export_depth.py, one set of weights and a graph per picture size
DEPTH_SOURCE = "https://raw.githubusercontent.com/rakshakasur-alt/photogrammetry/models-1/"  # a branch that holds only these files
DEPTH_FILES = {
    "depth_anything_3_small_504.onnx": "8509d91a6e3b492d82bf1a97027072f8301f921433a4054249b0887210f99ddd",
    "depth_anything_3_small_392.onnx": "0b3e73008c4af8f73f9772b5011f00884dea98ea910d983cd9cdb2baf88f674e",
    "depth_anything_3_small.onnx_data": "35809ba7986d2a73fdcde4849921cf176ca4276011316516598e00bf0c6e974d",
}
SIDE = 1024  # px, what the model looks at
ASK = 30  # photos: without a graphics card the model looks at no more than this many, spread around the item
NO_AI = "colour, the AI model could not run"
NEEDS = 0.6, 1.1  # GB of free memory, with and without a graphics card (measured: 0.45 and 0.9)
SURE = 0.8  # overlap with the shape the photos agree on, from which an outline is right


def folder() -> Path:
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) / "models"


def fetch() -> None:
    """Download the model files that are missing (to run from source and to build the installer; the app itself ships them)."""
    import urllib.request

    folder().mkdir(exist_ok=True)
    for name, sha, source in [(n, s, SOURCE) for n, s in FILES.items()] + [(n, s, DEPTH_SOURCE) for n, s in DEPTH_FILES.items()]:
        f = folder() / name
        if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == sha:
            continue
        print("Downloading", name, flush=True)
        with urllib.request.urlopen(source + name, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"{name}: wrong checksum, not saved.")
        f.write_bytes(data)


def session(ort, name: str, gpu: bool):
    """A model file, ready to run on the graphics card or the processor."""
    o = ort.SessionOptions()
    o.intra_op_num_threads = max(1, cv2.getNumThreads())  # the power mode's
    o.enable_mem_pattern = not gpu  # DirectML needs it off
    o.enable_cpu_mem_arena = False  # 0.9 GB at most instead of 2.3, and no slower
    return ort.InferenceSession(str(folder() / name), o, providers=["DmlExecutionProvider"] * gpu + ["CPUExecutionProvider"])


def normalised(img: np.ndarray) -> np.ndarray:
    """A photo the way the models were trained on (3 x height x width)."""
    x = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return x.astype(np.float32).transpose(2, 0, 1)


class Model:
    def __init__(self, use_gpu: bool = True):
        import onnxruntime as ort

        ort.set_default_logger_severity(3)  # errors only
        self.ort, self.gpu = ort, use_gpu and "DmlExecutionProvider" in ort.get_available_providers()
        self._open()

    def _open(self) -> None:
        self.encoder = session(self.ort, "vision_encoder.onnx", self.gpu)
        self.decoder = session(self.ort, "prompt_encoder_mask_decoder.onnx", False)  # 0.05 s on the processor

    def look(self, crop: np.ndarray) -> dict:
        """The slow part, once per photo (0.3 s on a graphics card, 2 to 3 s on a processor)."""
        x = cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_AREA if max(crop.shape) > SIDE else cv2.INTER_LINEAR)
        feed = {"pixel_values": normalised(x)[None]}
        try:
            out = self.encoder.run(None, feed)
        except Exception as e:
            if not self.gpu:
                raise
            log.warning("the graphics card could not run the cut-out model (%s): using the processor", str(e)[:200])
            self.gpu = False
            self._open()
            out = self.encoder.run(None, feed)
        return {o.name: a for o, a in zip(self.encoder.get_outputs(), out)}

    def cut(self, seen: dict, box: np.ndarray, points: np.ndarray, size: tuple[int, int]) -> tuple[list[np.ndarray], np.ndarray]:
        """Its three answers (a part, more, the whole thing) as masks of `size`, and how sure it is of each (0 to 1); box (x0, y0, x1, y1) and points in crop pixels.
        Without points the box alone says what is meant."""
        f = SIDE / np.array(size, float)
        labels = np.ones((1, 1, len(points)), np.int64) if len(points) else np.full((1, 1, 1), -10, np.int64)  # -10: no point
        points = points if len(points) else np.zeros((1, 2))
        m, sure = self.decoder.run(["pred_masks", "iou_scores"], {
            **seen, "input_points": (points * f)[None, None].astype(np.float32), "input_labels": labels,
            "input_boxes": (box.reshape(2, 2) * f).reshape(1, 1, 4).astype(np.float32)})
        smooth = (cv2.GaussianBlur(x, (0, 0), 1) for x in m[0, 0])  # where the model is unsure it leaves a grid of dots, which tied the wall to the item
        return [np.where(cv2.resize(x, size, interpolation=cv2.INTER_LINEAR) > 0, 255, 0).astype(np.uint8) for x in smooth], sure.ravel()


def on_gpu(how: str) -> bool:
    """Can the models run on the graphics card? how: the "cutout" setting."""
    try:
        import onnxruntime as ort
    except Exception:
        return False
    return how == "auto" and "DmlExecutionProvider" in ort.get_available_providers()


def ready(files, needs: float, what: str) -> bool:
    """Are the model's files there, and `needs` GB of memory free? With less, the PC would swap for minutes per photo."""
    if not all((folder() / n).exists() for n in files):
        log.warning("the %s model is not installed (python cutout.py downloads it)", what)
        return False
    free = syscheck.ram_gb()[1]
    if free < needs:
        log.warning("too little free memory for the %s model: %.1f GB, it needs %.1f", what, free, needs)
    return free >= needs


def load(use_gpu: bool = True) -> Model | None:
    if not ready(FILES, NEEDS[not use_gpu], "cut-out"):
        return None
    try:
        return Model(use_gpu)
    except Exception:
        log.exception("the cut-out model could not be started: cutting out by colour")
        return None


def _whole(m: np.ndarray, pts: np.ndarray, table: np.ndarray) -> np.ndarray:
    """The largest piece. An opening (a handle, a cable loop) stays open when the table (a mask) shows in it, or when points of the
    item (pts, pixels in m) are all around it but not in it; a hole that is small, or that nothing tells apart from a plain label, is filled."""
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    if not cnts:
        return out
    cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    _, piece, stats, _ = cv2.connectedComponentsWithStats(((out > 0) & (m == 0)).astype(np.uint8), connectivity=4)
    item = (out > 0) & (m > 0)
    q = pts.astype(int)
    q = q[((q >= 0) & (q < m.shape[::-1])).all(1)]
    per_px = item[q[:, 1], q[:, 0]].sum() / max(item.sum(), 1)
    inside = np.bincount(piece[q[:, 1], q[:, 0]], minlength=len(stats))
    for k in range(1, len(stats)):
        expected = per_px * stats[k, cv2.CC_STAT_AREA]
        open_ = expected >= 5 and inside[k] < 0.2 * expected or table[piece == k].mean() > 0.3
        if stats[k, cv2.CC_STAT_AREA] > 0.005 * item.sum() and open_:
            out[piece == k] = 0
    return out


def _spread(cams, placed: list[int], n: int) -> list[int]:
    """n of the placed photos that look from as different directions as possible."""
    look = np.array([cams[i][0][2] for i in placed])
    chosen, near = [0], look @ look[0]
    while len(chosen) < min(n, len(placed)):
        chosen.append(int(np.argmin(near)))
        near = np.maximum(near, look @ look[chosen[-1]])
        near[chosen] = np.inf
    return sorted(placed[k] for k in chosen)


def _hull(m: np.ndarray) -> np.ndarray:
    """m without its hollows and openings."""
    at = cv2.findNonZero(m)
    return m if at is None else cv2.fillConvexPoly(np.zeros_like(m), cv2.convexHull(at), 255)


def _iou(a, b) -> float:
    return float(((a > 0) & (b > 0)).sum() / max(((a > 0) | (b > 0)).sum(), 1))


def _item(points, obj_pts, cams, ks, sizes, boxes, floor):
    """(points surely on the item or None, points around the space it fills). The cameras all point at the item, so what lies close
    around that spot is it; loose points are not. The live tracker's boxes add what has no points (a plain lid): a spot counts when
    it is inside most of the boxes that can see it. On a plain item all points may lie on the cloth under it: then only the boxes count."""
    placed = [i for i, c in enumerate(cams) if c is not None]
    planes = [np.eye(3) - np.outer(cams[i][0][2], cams[i][0][2]) for i in placed]
    centre = np.linalg.lstsq(sum(planes), sum(p @ (-cams[i][0].T @ cams[i][1]) for p, i in zip(planes, placed)), rcond=None)[0]
    away = np.linalg.norm((obj_pts - centre)[:, :2], axis=1)
    reach = float(np.median(away))
    core = obj_pts[away < 2 * reach]
    have = [i for i in placed if boxes and boxes[i] is not None]

    def in_boxes(pts):
        inside, seen = np.zeros(len(pts)), np.zeros(len(pts))
        for i in have:
            uv, z = mesh.project(pts, *cams[i], ks[i])
            x, y, w, h = boxes[i]
            sees = (z > 0) & (uv >= 0).all(1) & (uv < sizes[i]).all(1)
            seen += sees
            inside += sees & (uv >= [x, y]).all(1) & (uv <= [x + w, y + h]).all(1)
        return pts[(seen >= 0.6 * len(have)) & (inside >= 0.75 * seen) & ((pts[:, 2] > 0) | (not floor))]

    boxed = None
    if len(have) >= mesh.MIN_AGREE:
        e = np.linspace(-4 * reach, 4 * reach, 56)
        boxed = in_boxes(centre + np.stack(np.meshgrid(e, e, e, indexing="ij"), -1).reshape(-1, 3))
        if len(boxed) >= 30:
            core = in_boxes(core)  # not the cloth or stool around it
            flat = np.linalg.svd(core - core.mean(0), full_matrices=False)[2][2] if len(core) >= 30 else None  # across a sheet of points
            if flat is None or np.ptp(np.percentile(core @ flat, [5, 95])) < 0.5 * np.ptp(boxed @ flat):
                log.info("hardly any points on the item itself: going by the boxes of the scan")
                return None, boxed
    if len(core) >= 30:
        gap = cKDTree(core).query(core, k=9)[0][:, 8]
        core = core[gap < 3 * np.median(gap)]
    if len(core) < 30:
        return None
    space = [core[((core >= np.percentile(core, 2, axis=0)) & (core <= np.percentile(core, 98, axis=0))).all(1)]]
    if boxed is not None:
        space.append(boxed)
    return core, np.vstack(space)


def _open_sides(box, size) -> np.ndarray:
    """(left, top, right, bottom): does the live tracker's box end on the phone's white frame there? It looks for the item inside
    that frame, so this may be where it stopped looking, not where the item ends."""
    (x, y, w, h), (pw, ph) = box, size
    gaps = np.array([x / pw, y / ph, 1 - (x + w) / pw, 1 - (y + h) / ph])
    edges = np.array([(1 - f) / 2 for f in (*track.GUIDE.values(), 0.98)])  # 0.98: its second look, in the whole picture
    return (np.abs(gaps[:, None] - edges) < 0.01).any(1)


def make_masks(model: Model, images, cams, ks, points, obj_pts, floor: bool, boxes=None, progress=None, stands=None):
    """Like mesh.make_masks: (masks, lo, hi), or None when there is too little to go by. floor: the item stands on Z = 0.
    stands: (points all over the item, is there a table) from depth.stands."""
    sizes = [im.shape[1::-1] for im in images]
    item = (stands[0], stands[0]) if stands else _item(points, obj_pts, cams, ks, sizes, boxes, floor)
    if item is None:
        return None
    core, space = item
    lo, hi = space.min(0), space.max(0)
    grow = 0.2 * float((np.percentile(space, 98, axis=0) - np.percentile(space, 2, axis=0)).max())
    wide = lo - grow, hi + grow
    if floor:
        wide[0][2] = 0.0
    whole = False  # go by where the item stands, not by the photos' own boxes
    some = np.zeros((0, 3)) if core is None else core[np.random.default_rng(0).permutation(len(core))[:3000]]

    def limits(i, pad):
        """The space the item fills reaches too far down and back when no photo looks there: a photo's own box is closer."""
        uv, z = mesh.project(space, *cams[i], ks[i])
        a, b = uv.min(0), uv.max(0)
        front, more = bool((z > 0).all()), pad * (b - a) if not stands or stands[1] else 0  # neither the space nor the box is exact, but
        a, b = a - more, b + more  # without a table the space already goes on into what the item stands on
        if not whole and front and boxes and boxes[i] is not None:
            box = np.array(boxes[i], float)
            c, d = np.maximum(a, box[:2] - pad * box[2:]), np.minimum(b, box[:2] + (1 + pad) * box[2:])
            if (d - c > 0.5 * box[2:]).all():  # else the box is of something else
                return c, d, True
        return a, b, front and bool(whole or stands and stands[1])

    def one(i, rough=None):
        size = np.array(sizes[i])
        pts, _ = mesh.project(some, *cams[i], ks[i])
        pts = pts[((pts >= 0) & (pts < size)).all(1)]
        if rough is None:
            uv, z = mesh.project(space, *cams[i], ks[i])
            if (z <= 0).any() or (len(some) and len(pts) < 4):
                return None
            a, b, own = limits(i, 0.05)
            hints = pts[:0]  # its own box says it best: some points are on bumps of the cloth
            if not own and len(pts):
                cv2.setRNGSeed(0)
                hints = cv2.kmeans(pts.astype(np.float32), 4, None, (3, 20, 0.5), 1, cv2.KMEANS_PP_CENTERS)[2]  # one stray point is no hint
        else:
            x, y, w, h = cv2.boundingRect(rough)
            a, b = np.array([x, y], float), np.array([x + w, y + h], float)
            deep = cv2.distanceTransform(cv2.copyMakeBorder(rough, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
            ys, xs = np.nonzero(deep > 0.5 * deep.max())
            hints = np.column_stack([xs, ys])[np.linspace(0, len(xs) - 1, 4).astype(int)]
        pad = 0.03 * (b - a).max()
        a, b = np.clip(a - pad, 0, size), np.clip(b + pad, 0, size)
        pad = 0.3 * (b - a).max()
        c0, c1 = np.clip(a - pad, 0, size).astype(int), np.clip(b + pad, 0, size).astype(int)
        if (b - a).min() < 8:
            return None
        crop = images[i][c0[1]:c1[1], c0[0]:c1[0]]
        table = mesh.floor_background(i, images, cams, ks)[c0[1]:c1[1], c0[0]:c1[0]] if floor else np.zeros(crop.shape[:2], bool)
        seen, wh = model.look(crop), tuple(int(v) for v in c1 - c0)
        answers, sure = model.cut(seen, np.r_[a - c0, b - c0], hints - c0, wh)
        answers = [_whole(m, pts - c0, table) for m in answers]
        if rough is None and own:  # the box may miss a part: what a wider one gives is kept for when the photos have agreed on a shape
            wider = np.clip(np.concatenate(limits(i, 0.25)[:2]) - np.tile(c0, 2), 0, np.tile(c1 - c0, 2))
            more, sure2 = model.cut(seen, wider, hints - c0, wh)
            kept[i] = c0, c1, [np.packbits(m > 0, axis=1) for m in [*answers, *(_whole(m, pts - c0, table) for m in more)]], [*sure, *sure2]
        if rough is None:  # the answer it is sure of that reaches as far as the item does: not only its body without the lid, and not the table
            q = ((pts[:0] if own else pts) - c0).astype(int)
            q = q[((q >= 0) & (q < c1 - c0)).all(1)]
            held = np.array([(m[q[:, 1], q[:, 0]] > 0).mean() if len(q) else 1.0 for m in answers])
            fills = cv2.fillConvexPoly(np.zeros(crop.shape[:2], np.uint8), cv2.convexHull((uv - c0).astype(np.int32)), 255)
            (x0, y0), (x1, y1) = np.maximum(a - c0, 0).astype(int), np.maximum(b - c0, 0).astype(int)
            fills = cv2.copyMakeBorder(fills[y0:y1, x0:x1], y0, fills.shape[0] - y1, x0, fills.shape[1] - x1, cv2.BORDER_CONSTANT)
            if stands and not stands[1]:  # without a table those points go on into what the item stands on: they say too much, never too little
                good = [((m > 0) & (fills > 0)).sum() / max((m > 0).sum(), 1) * min(1, 4 * (m > 0).sum() / max((fills > 0).sum(), 1)) for m in answers]
            else:
                good = [_iou(_hull(m), fills) * (held[k] >= 0.9 * held.max()) for k, m in enumerate(answers)]
            best = int(np.argmax(sure * good))
        else:
            best = int(np.argmax([_iou(m, rough[c0[1]:c1[1], c0[0]:c1[0]]) for m in answers]))
        full = np.zeros(images[i].shape[:2], np.uint8)
        full[c0[1]:c1[1], c0[0]:c1[0]] = answers[best]
        return cv2.dilate(full, np.ones((3, 3), np.uint8)) if answers[best].any() else None  # a little generous, as in mesh.make_masks

    placed = [i for i, c in enumerate(cams) if c is not None]
    masks: list = [None] * len(images)
    ends = {i: _open_sides(boxes[i], sizes[i]) for i in placed if boxes and boxes[i] is not None}
    kept: dict = {}  # photo: every answer about it (1 bit per pixel) and how sure the model was
    ask = placed if model.gpu else _spread(cams, placed, ASK)
    if stands and stands[1] and boxes:  # a box can miss a glass dome, what stands there can include a bump of the cloth: a few photos tell
        tried, sample = [], _spread(cams, ask, 12)
        shown = [c if i in sample else None for i, c in enumerate(cams)]  # agreement() counts every camera it gets
        for whole in (True, False):  # noqa: B007 one() reads it
            few: list = [None] * len(images)
            kept.clear()
            for i in sample:
                with power.Chunk(progress):
                    few[i] = one(i)
            tried.append((agreement(few, shown, ks, *wide), few, dict(kept)))
        whole = tried[0][0] > max(0.6, 1.2 * tried[1][0])  # when both agree badly, the difference says nothing
        _, masks, kept = tried[not whole]
        log.info("outlines agree %.2f going by what stands there, %.2f by the live boxes", tried[0][0], tried[1][0])
    for n, i in enumerate(ask, 1):
        with power.Chunk(progress):
            masks[i] = one(i) if masks[i] is None else masks[i]
        if progress:
            progress.update(85 * n / len(ask))
    if sum(m is not None for m in masks) < mesh.MIN_AGREE:
        return None
    if stands and not stands[1] and agreement(masks, cams, ks, *wide) * len(placed) < 0.7 * len(ask):  # seen from one side
        # only, the shape they agree on would reach into the wall or the stool, and spoil the answers that are right
        return masks, *wide
    for last in (False, True):
        rough = mesh.rough_outlines(masks, cams, ks, *wide)
        if rough is None:
            return None
        def inside(i, pad):
            a, b, own = limits(i, pad)
            if own and i in ends:
                a, b = np.where(ends[i][:2], 0, a), np.where(ends[i][2:], sizes[i], b)
            (x0, y0), (x1, y1) = np.maximum([a, b], 0).astype(int)
            m = np.zeros_like(rough[i])
            m[y0:y1, x0:x1] = rough[i][y0:y1, x0:x1]
            return m

        over = {i: 1 - inside(i, 0.05).astype(bool).sum() / max(m.astype(bool).sum(), 1) for i, m in rough.items()}
        # the shape may reach out of all boxes where no photo looks; out of only this one, its box holds just a part of the item
        short = {i for i in over if over[i] > np.median(list(over.values())) + 0.15}
        rough = {i: m if i in short else inside(i, 0.25) for i, m in rough.items()}  # room for a lid that this photo's box misses
        fit = {i: _iou(masks[i], m) for i, m in rough.items()}
        if last:
            for i in [i for i in rough if i in ends and ends[i].any()]:  # past the white frame this photo's box, and so its outline, says
                x, y, w, h = boxes[i]  # nothing: there the others do. The outline follows the box's side only roughly, so from 5 % inside it
                left, top, right, bottom = ends[i]
                own = np.zeros_like(rough[i], bool)
                own[int(y + 0.05 * h) if top else 0:int(y + 0.95 * h) if bottom else None, int(x + 0.05 * w) if left else 0:int(x + 0.95 * w) if right else None] = True
                masks[i] = np.where(own, masks[i], masks[i] | rough[i])
            break
        for i in [i for i in kept if i in fit and fit[i] < 0.95]:
            c0, c1, answers, sure = kept[i]
            best = 0.0
            for m, s in zip(answers, sure):
                full = np.zeros_like(rough[i])
                full[c0[1]:c1[1], c0[0]:c1[0]] = 255 * np.unpackbits(m, axis=1, count=int(c1[0] - c0[0]))
                full = cv2.dilate(full, np.ones((3, 3), np.uint8))
                if s * (f := _iou(full, rough[i])) > best:
                    best, choice = s * f, (f, full)
            if best and choice[0] > fit[i] + 0.02:
                fit[i], masks[i] = choice
        for i in [i for i in fit if (fit[i] < SURE or i in short) and rough[i].any()]:  # ask again, now knowing where the others see it
            with power.Chunk(progress):
                m = one(i, rough[i])
            if m is not None and _iou(m, rough[i]) > fit[i]:
                masks[i] = m
    masks, lo, hi = mesh.keep_agreeing(masks, rough, cams, ks, *wide)
    rest = {i: sizes[i] for i in placed if i not in set(ask)}
    if rest and sum(m is not None for m in masks) >= 5:
        for i, m in (mesh.rough_outlines(masks, cams, ks, lo, hi, rest, 0.05) or {}).items():
            masks[i] = cv2.dilate(m, np.ones((5, 5), np.uint8)) if m.any() else None  # generous: it must not carve what the others kept
    return masks, lo, hi


def agreement(masks, cams, ks, lo, hi) -> float:
    """How well the outlines fit the one shape that most of them agree on: 1 = exactly, photos without an outline count as 0."""
    rough = mesh.rough_outlines(masks, cams, ks, lo, hi) if sum(m is not None for m in masks) >= 5 else None
    return sum(_iou(masks[i], m) for i, m in (rough or {}).items()) / max(sum(c is not None for c in cams), 1)


def best(how: str, by_colour, images, cams, ks, points, obj_pts, floor: bool, boxes=None, progress=None, stands=None):
    """(masks, lo, hi, name of the method). how: the "cutout" setting. by_colour(): mesh.make_masks for this scan."""
    found = score = None
    model = load(on_gpu(how)) if how != "colour" else None
    if model:
        try:
            found = make_masks(model, images, cams, ks, points, obj_pts, floor, boxes, progress, stands)
        except Exception:  # out of memory, a driver fault: the colour method needs neither
            log.exception("the AI cut-out failed: cutting out by colour")
        score = agreement(found[0], cams, ks, *found[1:]) if found else 0.0
        name = "AI, " + ("graphics card" if model.gpu else "processor")
        log.info("cut out with %s: agreement %.2f", name, score)
        if found and stands and not stands[1] or score >= (0.5 if stands else 0.75):  # leaves and wires never agree much, and the colour method's blobs around them agree better
            return *found, name
        model = None  # frees about 1 GB
    without = how != "colour" and score is None
    colour = by_colour()
    other = agreement(colour[0], cams, ks, *colour[1:])
    log.info("cut out by colour: agreement %.2f", other)
    return (*found, name) if found and score > other else (*colour, NO_AI if without else "colour")


if __name__ == "__main__":
    fetch()

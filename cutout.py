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

log = logging.getLogger(__name__)
SOURCE = "https://huggingface.co/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/b9034919d2d898944252ac8984061e0efa48ed21/onnx/"
FILES = {  # sha256
    "vision_encoder.onnx": "4f30aacd3aaefbca81a0b7fe4c1fc96345570ea0a6f80ced599493d1b3be2e8c",
    "vision_encoder.onnx_data": "e83df9866a5afe68ea7f0f721f18f65137fc3acbf0da1c74e946d363e09c69cc",
    "prompt_encoder_mask_decoder.onnx": "874414704c5d686db7d206a35f6e15d26563d50c8c4468fccc6739bd7e491dcf",
    "prompt_encoder_mask_decoder.onnx_data": "e9874d900dd4134ed60eab1e97910327c2419e0b2954485d8fd6e7f1a1470f47",
}
SIDE = 1024  # px, what the model looks at
SURE = 0.8  # overlap with the shape the photos agree on, from which an outline is right


def folder() -> Path:
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) / "models"


def fetch() -> None:
    """Download the model files that are missing (to run from source and to build the installer; the app itself ships them)."""
    import urllib.request

    folder().mkdir(exist_ok=True)
    for name, sha in FILES.items():
        f = folder() / name
        if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == sha:
            continue
        print("Downloading", name, flush=True)
        with urllib.request.urlopen(SOURCE + name, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"{name}: wrong checksum, not saved.")
        f.write_bytes(data)


class Model:
    def __init__(self, use_gpu: bool = True):
        import onnxruntime as ort

        ort.set_default_logger_severity(3)  # errors only
        self.ort, self.gpu = ort, use_gpu and "DmlExecutionProvider" in ort.get_available_providers()
        self._open()

    def _open(self) -> None:
        def session(name, gpu):
            o = self.ort.SessionOptions()
            o.intra_op_num_threads = max(1, cv2.getNumThreads())  # the power mode's
            o.enable_mem_pattern = not gpu  # DirectML needs it off
            return self.ort.InferenceSession(str(folder() / name), o, providers=["DmlExecutionProvider"] * gpu + ["CPUExecutionProvider"])

        self.encoder = session("vision_encoder.onnx", self.gpu)
        self.decoder = session("prompt_encoder_mask_decoder.onnx", False)  # 0.05 s on the processor

    def look(self, crop: np.ndarray) -> dict:
        """The slow part, once per photo (0.3 s on a graphics card, 2 to 3 s on a processor)."""
        x = cv2.resize(crop, (SIDE, SIDE), interpolation=cv2.INTER_AREA if max(crop.shape) > SIDE else cv2.INTER_LINEAR)
        x = (cv2.cvtColor(x, cv2.COLOR_BGR2RGB) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
        feed = {"pixel_values": x.astype(np.float32).transpose(2, 0, 1)[None]}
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

    def cut(self, seen: dict, box: np.ndarray, points: np.ndarray, size: tuple[int, int]) -> list[np.ndarray]:
        """Its three answers (a part, more, the whole thing) as masks of `size`; box (x0, y0, x1, y1) and points in crop pixels."""
        f = SIDE / np.array(size, float)
        r = self.decoder.run(["pred_masks"], {
            **seen, "input_points": (points * f)[None, None].astype(np.float32), "input_labels": np.ones((1, 1, len(points)), np.int64),
            "input_boxes": (box.reshape(2, 2) * f).reshape(1, 1, 4).astype(np.float32)})[0]
        return [_whole(np.where(cv2.resize(m, size, interpolation=cv2.INTER_LINEAR) > 0, 255, 0).astype(np.uint8)) for m in r[0, 0]]


def load(use_gpu: bool = True) -> Model | None:
    if not all((folder() / n).exists() for n in FILES):
        log.warning("the cut-out model is not installed (python cutout.py downloads it): cutting out by colour")
        return None
    if syscheck.ram_gb()[1] < 1.5:  # it takes about 2 GB: on a full PC that means minutes of swapping per photo
        log.warning("too little free memory for the cut-out model: cutting out by colour")
        return None
    try:
        return Model(use_gpu)
    except Exception:
        log.exception("the cut-out model could not be started: cutting out by colour")
        return None


def _whole(m: np.ndarray) -> np.ndarray:
    """The largest piece without holes. shortcut: fills the opening of a handle too, as the colour method does; the depths carve it."""
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    if cnts:
        cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    return out


def _iou(a, b) -> float:
    return float(((a > 0) & (b > 0)).sum() / max(((a > 0) | (b > 0)).sum(), 1))


def _item(points, obj_pts, cams, ks, sizes, boxes):
    """(points surely on the item, points around the space it fills). The cameras all point at the item, so what lies close
    around that spot is it; loose points are not. The live tracker's boxes add what has no points (a plain lid): a spot counts when
    it is inside most of the boxes that can see it."""
    placed = [i for i, c in enumerate(cams) if c is not None]
    planes = [np.eye(3) - np.outer(cams[i][0][2], cams[i][0][2]) for i in placed]
    centre = np.linalg.lstsq(sum(planes), sum(p @ (-cams[i][0].T @ cams[i][1]) for p, i in zip(planes, placed)), rcond=None)[0]
    away = np.linalg.norm((obj_pts - centre)[:, :2], axis=1)
    reach = float(np.median(away))
    core = obj_pts[away < 2 * reach]
    if len(core) >= 30:
        gap = cKDTree(core).query(core, k=9)[0][:, 8]
        core = core[gap < 3 * np.median(gap)]
    if len(core) < 30:
        return None
    space = [core[((core >= np.percentile(core, 2, axis=0)) & (core <= np.percentile(core, 98, axis=0))).all(1)]]
    have = [i for i in placed if boxes and boxes[i] is not None]
    if len(have) >= mesh.MIN_AGREE:
        e = np.linspace(-4 * reach, 4 * reach, 56)
        grid = centre + np.stack(np.meshgrid(e, e, e, indexing="ij"), -1).reshape(-1, 3)
        inside, seen = np.zeros(len(grid)), np.zeros(len(grid))
        for i in have:
            uv, z = mesh.project(grid, *cams[i], ks[i])
            x, y, w, h = boxes[i]
            sees = (z > 0) & (uv >= 0).all(1) & (uv < sizes[i]).all(1)
            seen += sees
            inside += sees & (uv >= [x, y]).all(1) & (uv <= [x + w, y + h]).all(1)
        space.append(grid[(seen >= 0.6 * len(have)) & (inside >= 0.75 * seen)])
    return core, np.vstack(space)


def make_masks(model: Model, images, cams, ks, points, obj_pts, floor: bool, boxes=None, progress=None):
    """Like mesh.make_masks: (masks, lo, hi), or None when there is too little to go by. floor: the item stands on Z = 0."""
    sizes = [im.shape[1::-1] for im in images]
    item = _item(points, obj_pts, cams, ks, sizes, boxes)
    if item is None:
        return None
    core, space = item
    lo, hi = space.min(0), space.max(0)
    grow = 0.2 * float((np.percentile(core, 98, axis=0) - np.percentile(core, 2, axis=0)).max())
    wide = lo - grow, hi + grow
    if floor:
        wide[0][2] = 0.0
    some = core[np.random.default_rng(0).permutation(len(core))[:3000]]

    def one(i, rough=None):
        size = np.array(sizes[i])
        if rough is None:
            uv, z = mesh.project(space, *cams[i], ks[i])
            pts, _ = mesh.project(some, *cams[i], ks[i])
            pts = pts[((pts >= 0) & (pts < size)).all(1)]
            if (z <= 0).any() or len(pts) < 4:
                return None
            a, b = uv.min(0), uv.max(0)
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
        answers = model.cut(model.look(crop), np.r_[a - c0, b - c0], hints - c0, tuple(int(v) for v in c1 - c0))
        if rough is None:  # the smallest answer that holds (nearly) all of the item's points: not only its lid, and not the table
            q = (pts - c0).astype(int)
            q = q[((q >= 0) & (q < c1 - c0)).all(1)]
            held = np.array([(m[q[:, 1], q[:, 0]] > 0).mean() for m in answers])
            best = min((k for k in range(len(answers)) if held[k] >= 0.9 * held.max()), key=lambda k: (answers[k] > 0).sum())
        else:
            best = int(np.argmax([_iou(m, rough[c0[1]:c1[1], c0[0]:c1[0]]) for m in answers]))
        full = np.zeros(images[i].shape[:2], np.uint8)
        full[c0[1]:c1[1], c0[0]:c1[0]] = answers[best]
        return cv2.dilate(full, np.ones((3, 3), np.uint8)) if answers[best].any() else None  # a little generous, as in mesh.make_masks

    placed = [i for i, c in enumerate(cams) if c is not None]
    masks: list = [None] * len(images)
    for n, i in enumerate(placed, 1):
        with power.Chunk(progress):
            masks[i] = one(i)
        if progress:
            progress.update(85 * n / len(placed))
    if sum(m is not None for m in masks) < mesh.MIN_AGREE:
        return None
    for last in (False, True):
        rough = mesh.rough_outlines(masks, cams, ks, *wide)
        if rough is None:
            return None
        fit = {i: _iou(masks[i], m) for i, m in rough.items()}
        if last:
            break
        for i in [i for i in fit if fit[i] < SURE and rough[i].any()]:  # ask again, now knowing where the others see it
            with power.Chunk(progress):
                m = one(i, rough[i])
            if m is not None and _iou(m, rough[i]) > fit[i]:
                masks[i] = m
    return mesh.keep_agreeing(masks, rough, cams, ks, *wide)


def agreement(masks, cams, ks, lo, hi) -> float:
    """How well the outlines fit the one shape that most of them agree on: 1 = exactly, photos without an outline count as 0."""
    rough = mesh.rough_outlines(masks, cams, ks, lo, hi) if sum(m is not None for m in masks) >= 5 else None
    return sum(_iou(masks[i], m) for i, m in (rough or {}).items()) / max(sum(c is not None for c in cams), 1)


def best(how: str, by_colour, images, cams, ks, points, obj_pts, floor: bool, boxes=None, progress=None):
    """(masks, lo, hi, name of the method). how: the "cutout" setting. by_colour(): mesh.make_masks for this scan."""
    found = None
    model = load(how != "processor") if how != "colour" else None
    if model:
        try:
            found = make_masks(model, images, cams, ks, points, obj_pts, floor, boxes, progress)
        except Exception:  # out of memory, a driver fault: the colour method needs neither
            log.exception("the AI cut-out failed: cutting out by colour")
        score = agreement(found[0], cams, ks, *found[1:]) if found else 0.0
        name = "AI, " + ("graphics card" if model.gpu else "processor")
        log.info("cut out with %s: agreement %.2f", name, score)
        if score >= 0.75:
            return *found, name
        model = None  # frees about 1 GB
    colour = by_colour()
    other = agreement(colour[0], cams, ks, *colour[1:])
    log.info("cut out by colour: agreement %.2f", other)
    return (*found, name) if found and score > other else (*colour, "colour")


if __name__ == "__main__":
    fetch()

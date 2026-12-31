"""Cut the item out of its background with a small AI model (SAM 2.1 tiny, 46 MB, Apache-2.0), told where the item is by the solved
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
OURS = "https://raw.githubusercontent.com/rakshakasur-alt/Tribimba_model_build/models-1/"  # a branch that holds only the files made with tools/
FILES = {  # sha256; by tools/export_cutout.py
    "sam21_tiny_896_encoder_2.onnx": "5ebc807c675bcfc95c0195f9a5dfcbfb1cbaf2727124e00803c2175962d870c2",
    "sam21_tiny_896_decoder.onnx": "b123171f289817c14626f08e74a64a1d3e1a96ee020182695071e5edfa4ce5c9",
}
DEPTH_FILES = {  # for depth.py, by tools/export_depth.py
    "depth_anything_3_small_392_8bit.onnx": "538ed7b109cee10964831b125e887c841f2d21fff6737bdeae2b5387e5b5fdb7",
}
SIDE = 896  # px, what the model looks at
ASK = 30  # photos the model looks at, spread around the item; the shape these agree on tells the rest where to look (with 12, background got in)
COVERED = 0.3  # share of the item's box with matched points, from which they say well enough where it is (print, wood, cloth: 0.35 and up; plain, shiny, clear: 0.25 and below)
PASSED_ON = 200  # instead of 255: the outline of a photo the model did not look at. It says where to look for the item, not where it ends
NO_AI = "colour, the AI model could not run"
NEEDS = 0.5  # GB of free memory (measured: 0.4)
SURE = 0.8  # overlap with the shape the photos agree on, from which an outline is right


def folder() -> Path:
    """Where the model files lie: next to this file, or inside the packaged app."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent)) / "models"


def fetch() -> None:
    """Download the model files that are missing (to run from source and to build the installer; the app itself ships them)."""
    import urllib.request

    folder().mkdir(exist_ok=True)
    for name, sha in (FILES | DEPTH_FILES).items():
        f = folder() / name
        if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest() == sha:
            continue
        print("Downloading", name, flush=True)
        with urllib.request.urlopen(OURS + name, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != sha:
            raise SystemExit(f"{name}: wrong checksum, not saved.")
        f.write_bytes(data)


class Net:
    """A model file, run on the graphics card or on the processor. When the card fails, the processor does the rest of the build."""

    fault = ""  # why the card did not do its part, for the report
    CARD = {"performance_preference": "high_performance", "device_filter": "gpu"}  # not the weak graphics inside a laptop's processor, which Windows lists first

    def __init__(self, name: str, gpu: bool):
        self.name, self.gpu = name, gpu and not Net.fault
        try:
            self._open()
        except Exception as e:
            self._give_up(e)

    def _open(self) -> None:
        """Start the model on the graphics card or on the processor, set for little memory."""
        import onnxruntime as ort

        ort.set_default_logger_severity(4 if self.gpu else 3)  # errors only; those of the card are handled here
        o = ort.SessionOptions()
        o.intra_op_num_threads = max(1, cv2.getNumThreads())  # the power mode's
        o.enable_mem_pattern = not self.gpu  # DirectML needs it off
        o.enable_cpu_mem_arena = False  # 0.9 GB at most instead of 2.3, and no slower
        o.enable_mem_reuse = self.gpu  # else a buffer is kept until its last re-use, many layers on: 0.4 GB instead of 0.7, and no slower
        where: list = ["CPUExecutionProvider"]
        if self.gpu:
            if "DmlExecutionProvider" not in ort.get_available_providers():
                raise RuntimeError("no graphics card with DirectX 12")
            o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC  # with more, the cut-out model does not fit on a card of 4 GB
            where.insert(0, ("DmlExecutionProvider", self.CARD))
        self.net = ort.InferenceSession(str(folder() / self.name), o, providers=where, enable_fallback=0)
        log.info("%s runs on the %s", self.name, "graphics card" if self.gpu else "processor")

    def _give_up(self, why: Exception) -> None:
        """The card failed: go on with the processor, and remember why. A failure of the processor itself is raised."""
        if not self.gpu:
            raise why
        Net.fault = str(why)[:200] or type(why).__name__
        log.warning("the graphics card could not run %s (%s): using the processor", self.name, Net.fault)
        self.gpu = False
        self._open()

    def run(self, names, given: dict) -> list:
        """The model's answers (names: which ones, None = all) to the inputs `given`."""
        try:
            return self.net.run(names, given)
        except Exception as e:
            self._give_up(e)
            return self.net.run(names, given)


def normalised(img: np.ndarray) -> np.ndarray:
    """A photo the way the models were trained on (3 x height x width)."""
    x = (cv2.cvtColor(img, cv2.COLOR_BGR2RGB) / 255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    return x.astype(np.float32).transpose(2, 0, 1)


def evened(img: np.ndarray) -> np.ndarray:
    """A photo with its light evened out: the shiny and the dull side of an item look alike, and a flash's shadow is no edge."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    lab[..., 0] = cv2.createCLAHE(4, (8, 8)).apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


class Model:
    """1.6 seconds per photo on two cores, 0.4 on a graphics card."""

    def __init__(self, gpu: bool = False):
        self.encoder, self.decoder = (Net(name, gpu) for name in FILES)

    def look(self, crop: np.ndarray) -> dict:
        """The slow part, once per photo."""
        x = cv2.resize(evened(crop), (SIDE, SIDE), interpolation=cv2.INTER_AREA if max(crop.shape) > SIDE else cv2.INTER_LINEAR)
        out = self.encoder.run(None, {"pixel_values": normalised(x)[None]})
        return {o.name: a for o, a in zip(self.encoder.net.get_outputs(), out)}

    def cut(self, seen: dict, box: np.ndarray, points: np.ndarray, size: tuple[int, int], beside: np.ndarray = np.zeros((0, 2))) -> tuple[list[np.ndarray], np.ndarray]:
        """Its three answers (a part, more, the whole thing) as masks of `size`, and how sure it is of each (0 to 1); box (x0, y0, x1, y1) and points on it in
        crop pixels; beside: points that are not on it. Without points the box alone says what is meant."""
        f = SIDE / np.array(size, float)
        labels = np.array([[[1] * len(points) + [0] * len(beside) or [-10]]], np.int64)  # -10: no point
        points = np.vstack([points, beside]) if labels[0, 0, 0] >= 0 else np.zeros((1, 2))
        m, sure = self.decoder.run(["pred_masks", "iou_scores"], {
            **seen, "input_points": (points * f)[None, None].astype(np.float32), "input_labels": labels,
            "input_boxes": (box.reshape(2, 2) * f).reshape(1, 1, 4).astype(np.float32)})
        smooth = (cv2.GaussianBlur(x, (0, 0), 1) for x in m[0, 0])  # where the model is unsure it leaves a grid of dots, which tied the wall to the item
        return [np.where(cv2.resize(x, size, interpolation=cv2.INTER_LINEAR) > 0, 255, 0).astype(np.uint8) for x in smooth], sure.ravel()


def ready(files, needs: float, what: str) -> bool:
    """Are the model's files there, and `needs` GB of memory free? With less, the PC would swap for minutes per photo."""
    if not all((folder() / n).exists() for n in files):
        log.warning("the %s model is not installed (python src/cutout.py downloads it)", what)
        return False
    free = syscheck.ram_gb()[1]
    if free < needs:
        log.warning("too little free memory for the %s model: %.1f GB, it needs %.1f", what, free, needs)
    return free >= needs


def load(gpu: bool = False) -> Model | None:
    """The cut-out model, or None when it can't run here (files missing, too little memory): then colour does the cutting."""
    if not ready(FILES, NEEDS, "cut-out"):
        return None
    try:
        return Model(gpu)
    except Exception:
        log.exception("the cut-out model could not be started: cutting out by colour")
        return None


def _filled(m: np.ndarray) -> np.ndarray:
    """m without its holes."""
    return cv2.drawContours(np.zeros_like(m), cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, 255, -1)


def _whole(m: np.ndarray, pts: np.ndarray, photo: np.ndarray) -> np.ndarray:
    """The largest piece. A hole in it stays open (a handle, a cable loop) when it looks just like what is beside the item and not like the
    item around it. All others are filled: small ones, a plain label, a curry, and those with points of the item (pts, pixels in m) in them."""
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = np.zeros_like(m)
    if not cnts:
        return out
    cv2.drawContours(out, [max(cnts, key=cv2.contourArea)], -1, 255, -1)
    small = lambda x: np.ascontiguousarray(x[::2, ::2])  # noqa: E731 half the size is enough to judge the holes
    full, item = small(out), small(cv2.bitwise_and(out, m)) > 0
    _, piece, stats, _ = cv2.connectedComponentsWithStats(cv2.subtract(out, m), connectivity=4)
    holes = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] > 0.02 * item.sum()) + 1  # 0.5 % of the item
    if not len(holes):
        return out
    q = pts.astype(int) // 2
    q = q[((q >= 0) & (q < item.shape[::-1])).all(1)]
    per_px = item[q[:, 1], q[:, 0]].sum() / max(item.sum(), 1)
    lab, small_piece = cv2.cvtColor(small(photo), cv2.COLOR_BGR2LAB).astype(np.float32), small(piece)
    inside = np.bincount(small_piece[q[:, 1], q[:, 0]], minlength=len(stats))
    wider = lambda x, n: cv2.dilate(x.astype(np.uint8), np.ones((n, n), np.uint8)) > 0  # noqa: E731
    some = lambda x: lab[x][np.linspace(0, x.sum() - 1, 300).astype(int)]  # noqa: E731
    beside = wider(full, 21) & ~wider(full, 5)
    for k in holes if beside.any() else []:
        hole = small_piece == k
        around = wider(hole, 7) & ~wider(hole, 3) & item
        if hole.any() and around.any() and inside[k] < max(0.2 * per_px * hole.sum(), 1):
            like_item, like_table = (np.median(cKDTree(some(x)).query(some(hole))[0]) for x in (around, beside))
            if like_table < 4 and like_item > max(4 * like_table, 8):  # an opening: 1 to 2, a brown curry on a brown table: 5 and more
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


GROWN = 1.8  # times the room of the first outlines: then it is not the item any more
MANY = 200  # points: food has thousands. Where the boxes hold fewer, half of them can lie on the cloth right beside a plain item


def _iou(a, b) -> float:
    """Overlap of two masks: 0 = apart, 1 = the same."""
    return float(((a > 0) & (b > 0)).sum() / max(((a > 0) | (b > 0)).sum(), 1))


def _centre(cams, placed) -> np.ndarray:
    """The spot all cameras point at."""
    planes = [np.eye(3) - np.outer(cams[i][0][2], cams[i][0][2]) for i in placed]
    return np.linalg.lstsq(sum(planes), sum(p @ (-cams[i][0].T @ cams[i][1]) for p, i in zip(planes, placed)), rcond=None)[0]


def _item(points, obj_pts, cams, ks, sizes, boxes, floor):
    """(points surely on the item or None, points around the space it fills). The cameras all point at the item, so what lies close
    around that spot is it; loose points are not. The live tracker's boxes add what has no points (a plain lid): a spot counts when
    it is inside most of the boxes that can see it. On a plain item all points may lie on the cloth under it: then only the boxes count."""
    placed = [i for i, c in enumerate(cams) if c is not None]
    centre = _centre(cams, placed)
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
            food = len(core) >= MANY and np.median(core[:, 2]) > boxed[:, 2].min() + 0.2 * np.ptp(boxed[:, 2])  # lies flat too, but not at the bottom
            if flat is None or not food and np.ptp(np.percentile(core @ flat, [5, 95])) < 0.5 * np.ptp(boxed @ flat):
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


def covered(points, obs_pt, obs_img, obj_pts, cams, ks, boxes) -> float:
    """How much of the item has matched points (share of an 8 x 8 grid over its box, middle photo): little on a plain item. 0 without boxes."""
    item = cKDTree(obj_pts).query(points)[0] == 0
    found = []
    for i in [i for i, b in enumerate(boxes or []) if b is not None and cams[i] is not None]:
        p = obs_pt[obs_img == i]
        x, y, w, h = boxes[i]
        cell = np.floor((mesh.project(points[p[item[p]]], *cams[i], ks[i])[0] - [x, y]) / [w / 8, h / 8]).astype(int)
        found.append(len(np.unique(cell[((cell >= 0) & (cell < 8)).all(1)], axis=0)) / 64)
    return float(np.median(found)) if found else 0.0


def _open_sides(box, size) -> np.ndarray:
    """(left, top, right, bottom): does the live tracker's box end on the phone's white frame there? It looks for the item inside
    that frame, so this may be where it stopped looking, not where the item ends."""
    (x, y, w, h), (pw, ph) = box, size
    gaps = np.array([x / pw, y / ph, 1 - (x + w) / pw, 1 - (y + h) / ph])
    edges = np.array([(1 - f) / 2 for f in (*track.GUIDE.values(), 0.98)])  # 0.98: its second look, in the whole picture
    return (np.abs(gaps[:, None] - edges) < 0.01).any(1)


def make_masks(model: Model, images, cams, ks, points, obj_pts, floor: bool, boxes=None, progress=None, stands=None, seen_in=None):
    """Like mesh.make_masks: (masks, lo, hi), or None when there is too little to go by. floor: the item stands on Z = 0.
    stands: (points all over the item, is there a table) from depth.stands. seen_in: (point, photo) numbers of every place where a point was matched."""
    sizes = [im.shape[1::-1] for im in images]
    placed = [i for i, c in enumerate(cams) if c is not None]
    ask = _spread(cams, placed, ASK)  # with a graphics card too: the same photos give the same model
    looked: dict = {}  # photo: the crop the model looked at and what it saw. Looking takes seconds, another question about it 0.1

    def look(i, a, b):
        """(corners of the crop around the box a..b, what the model sees in it). It looks again only when an earlier crop does not show the box well."""
        size, long = np.array(sizes[i]), (b - a).max()
        c0, c1, seen = looked.get(i, (a, a, None))
        if (c0 > np.maximum(a - 0.1 * long, 0)).any() or (c1 < np.minimum(b + 0.1 * long, size)).any() or long < 0.4 * (c1 - c0).max():
            c0, c1 = np.clip(a - 0.3 * long, 0, size).astype(int), np.clip(b + 0.3 * long, 0, size).astype(int)
            seen = {k: v.astype(np.float16) for k, v in model.look(images[i][c0[1]:c1[1], c0[0]:c1[0]]).items()}
            looked[i] = c0, c1, seen
        return c0, c1, {k: v.astype(np.float32) for k, v in seen.items()}

    def asked(i, crop, a, b, hints=np.zeros((0, 2)), beside=None):
        """What the model takes for the item in the box a..b of photo i: (corners of the crop, outlines with 1 bit per pixel, how sure it is of each,
        and just as it said them)."""
        c0, c1, seen = crop
        guessed = stands or cams[i] is None  # what stands there was guessed: its points fill a handle's gap
        pts = np.zeros((0, 2)) if guessed else mesh.project(some, *cams[i], ks[i])[0] - c0
        answers, sure = model.cut(seen, np.r_[a - c0, b - c0], hints - c0, tuple(int(v) for v in c1 - c0), *([] if beside is None else [beside - c0]))
        whole = [_whole(m, pts, images[i][c0[1]:c1[1], c0[0]:c1[0]]) for m in answers]
        return c0, c1, [np.packbits(m > 0, axis=1) for m in whole], [*sure], [np.packbits(m > 0, axis=1) for m in answers]

    def followed(i, ask):
        """A box in every photo that is asked, as a scan with the phone has, from the only one somebody drew (on photo i). The outline found in it moves to
        the nearest photo as the points on the item do, what is found there moves on to the next one, and so on. The points themselves
        lie on the food, hardly any on the rim of its plate: going by them, the plate was left out."""
        way, out, guessed = {j: cams[j][0][2] for j in ask}, [None] * len(images), stands and obj_pts is stands[0]
        start = min(ask, key=lambda j: abs(j - i))
        chain = [*range(i, start, 1 if start > i else -1), start]  # a photo that could not be placed: on to the next one in time, where the item is almost the same
        if len(chain) > 10:
            return None
        x, y, w, h = boxes[i]
        line, lines, on, centre = np.array([[x, y], [x + w, y + h]], float), {}, np.ones(len(some)), _centre(cams, placed)[None]
        while len(lines) < len(way):
            if chain:
                j, ways = chain.pop(0), [line]
            else:  # from an outline that was found, not from one that was only expected: its error would grow from photo to photo
                j, n = max(((j, n) for j in way for n in [n for n in lines if n in first] or lines if j not in lines), key=lambda jn: way[jn[0]] @ way[jn[1]])
                (old, (at0,), z0), (new, (at1,), z1) = ((mesh.project(some, *cams[m], ks[m])[0], *mesh.project(centre, *cams[m], ks[m])) for m in (n, j))
                turn = np.linalg.lstsq(np.column_stack([old, np.ones(len(old))]), new, rcond=None)[0]
                flat = np.column_stack([lines[n], np.ones(len(lines[n]))]) @ turn  # a plate moves as the points on its food do,
                ways = [flat, (lines[n] - at0) * (z0 / z1 * ks[j][0, 0] / ks[n][0, 0]) + at1]  # a deep bowl looks much the same from all round
            at = np.clip(mesh.project(some, *cams[j], ks[j])[0], 0, np.array(sizes[j]) - 1).astype(int) if j in way else np.zeros((0, 2), int)
            best, take = 0.0, None
            for line in ways:
                # room around it, as somebody who draws a box leaves: an answer never reaches out of its box, so what was lost once, the rim of
                # a full bowl, never came back, and from photo to photo a little more was lost
                room = 0.03 * np.ptp(line, axis=0).max() if len(line) > 2 else 0
                a, b = np.clip([line.min(0) - room, line.max(0) + room], 0, sizes[j])
                if (b - a).min() < 8:
                    continue
                want = cv2.fillPoly(np.zeros(sizes[j][::-1], np.uint8), [line.astype(np.int32)], 255) if len(line) > 2 else None
                for _ in range(2):
                    with power.Chunk(progress):
                        more = asked(j, look(j, a, b), a, b)  # no wider: in a box that is 8 % too wide the model takes the shadow for the item
                    full = [_full(more, k, sizes[j]) for k in range(len(more[2]))]
                    inside = np.array([m[at[:, 1], at[:, 0]] > 0 for m in full])
                    held = inside @ on if len(at) >= MANY and not guessed else np.ones(len(full))  # the box of an empty plate is that of the full one
                    for k, m in enumerate(full):
                        if cnts := cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
                            c = max(cnts, key=cv2.contourArea).reshape(-1, 2)
                            same, least = (track.iou((*c.min(0), *np.ptp(c, axis=0)), (*a, *(b - a))), 0.3) if want is None else (_iou(m, want), 0.75)
                            if same > least and same * more[3][k] * held[k] > best:  # else what was expected stands
                                best, take, found, line, outline, hit = same * more[3][k] * held[k], k, more, c.astype(float), m, inside[k]
                    near = 0.01 * (b - a).max()  # an outline that runs along a side of its box was cut off there
                    along = [(np.ptp(c, axis=0)[1 - d] if len(c := line[np.abs(line[:, d] - e[d]) < near]) else 0) > 0.4 * (b - a)[1 - d] for e in (a, b) for d in (0, 1)]
                    if take is None or want is None or not any(along):
                        break
                    grow = 0.1 * (b - a)
                    a, b = np.maximum(a - grow * along[:2], 0), np.minimum(b + grow * along[2:], sizes[j])
                if take is not None:
                    break
            else:
                line = ways[0]
            if j in way:
                lines[j], out[j] = line, (*line.min(0), *np.ptp(line, axis=0))
                if take is not None:
                    kept[j], first[j], masks[j] = found, take, np.where(outline > 0, 255, 0).astype(np.uint8)
                    on = on + hit
            if progress:
                progress.update(70 * len(lines) / len(way))
        return out

    masks: list = [None] * len(images)
    kept: dict = {}  # photo: every answer about it (1 bit per pixel) and how sure the model was
    first: dict = {}  # photo: which of them was taken
    drawn, exact = [i for i, b in enumerate(boxes or []) if b is not None], None
    if 0 < len(drawn) < mesh.MIN_AGREE:
        some = obj_pts[:: len(obj_pts) // 1000 + 1]
        ask = sorted({*ask, min(placed, key=lambda j: abs(j - drawn[0]))})
        exact = followed(drawn[0], ask)
        boxes = exact or boxes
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

    def one(i, told=None):
        """Photo i's outline. told: (spots on the item, spots beside it): all answers instead."""
        size = np.array(sizes[i])
        pts, _ = mesh.project(some, *cams[i], ks[i])
        pts = pts[((pts >= 0) & (pts < size)).all(1)]
        uv, z = mesh.project(space, *cams[i], ks[i])
        if (z <= 0).any() or (len(some) and len(pts) < 4):
            return None
        a, b, own = limits(i, 0.0 if exact else 0.05)
        hints, beside = pts[:0], None  # its own box says it best: some points are on bumps of the cloth
        if told:
            hints, beside = (_apart(p) for p in told)
            a, b = np.minimum(a, told[0].min(0)), np.maximum(b, told[0].max(0))
        elif not own and len(pts):
            cv2.setRNGSeed(0)
            hints = cv2.kmeans(pts.astype(np.float32), 4, None, (3, 20, 0.5), 1, cv2.KMEANS_PP_CENTERS)[2]  # one stray point is no hint
        pad = 0.0 if exact else 0.03 * (b - a).max()
        a, b = np.clip(a - pad, 0, size), np.clip(b + pad, 0, size)
        if (b - a).min() < 8:
            return None
        crop = look(i, a, b)
        found = asked(i, crop, a, b, hints, beside)
        if told:
            return found
        kept[i] = found
        if own:  # the box may miss a part: what a wider one gives is kept for when the photos have agreed on a shape
            kept[i] = _joined(found, asked(i, crop, *np.clip(limits(i, 0.25)[:2], *crop[:2]), hints))
        # the answer it is sure of that reaches as far as the item does: not only its body without the lid, and not the table
        full = [_full(found, k, sizes[i]) > 0 for k in range(len(found[2]))]
        q = (pts[:0] if own and len(some) < MANY else pts).astype(int)
        held = np.array([m[q[:, 1], q[:, 0]].mean() if len(q) else 1.0 for m in full])
        fills = cv2.fillConvexPoly(np.zeros(size[::-1], np.uint8), cv2.convexHull(uv.astype(np.int32)), 255)
        (x0, y0), (x1, y1) = a.astype(int), b.astype(int)
        fills = cv2.copyMakeBorder(fills[y0:y1, x0:x1], y0, size[1] - y1, x0, size[0] - x1, cv2.BORDER_CONSTANT)
        if stands and not stands[1]:  # without a table those points go on into what the item stands on: they say too much, never too little
            good = [(m & (fills > 0)).sum() / max(m.sum(), 1) * min(1, 4 * m.sum() / max((fills > 0).sum(), 1)) for m in full]
        else:
            good = [_iou(_hull(m.astype(np.uint8)), fills) * (held[k] >= 0.9 * held.max()) for k, m in enumerate(full)]
        first[i] = best = int(np.argmax(np.array(found[3]) * good))
        return np.where(full[best], 255, 0).astype(np.uint8) if full[best].any() else None

    ends = {i: _open_sides(boxes[i], sizes[i]) for i in placed if boxes and boxes[i] is not None}
    if stands and stands[1] and boxes and not exact:  # a box can miss a glass dome, what stands there can include a bump of the cloth: a few photos tell
        tried, sample = [], _spread(cams, ask, 8)
        shown = [c if i in sample else None for i, c in enumerate(cams)]  # agreement() counts every camera it gets
        for whole in (True, False):  # noqa: B007 one() reads it
            few: list = [None] * len(images)
            kept.clear()
            for i in sample:
                with power.Chunk(progress):
                    few[i] = one(i)
            tried.append((agreement(few, shown, ks, *wide), few, dict(kept), dict(first)))
        whole = tried[0][0] > max(0.6, tried[1][0] + 0.05)  # when both agree badly, the difference says nothing
        _, masks, kept, first = tried[not whole]
        log.info("outlines agree %.2f going by what stands there, %.2f by the live boxes", tried[0][0], tried[1][0])
    for n, i in enumerate(ask, 1):
        with power.Chunk(progress):
            masks[i] = one(i) if masks[i] is None else masks[i]
        if progress:
            progress.update(70 + 10 * n / len(ask) if exact else 80 * n / len(ask))
    if seen_in is not None:
        _go_by_points(masks, kept, first, points, seen_in, cams, ks, sizes, None if whole else boxes, lambda i, *told: one(i, told=told), progress)
    if sum(m is not None for m in masks) < mesh.MIN_AGREE:
        return None
    if stands and not stands[1] and agreement(masks, cams, ks, *wide) * len(placed) < 0.7 * len(ask):  # seen from one side
        # only, the shape they agree on would reach into the wall or the stool, and spoil the answers that are right
        return masks, *wide

    def agreed(n):
        """{photo: outline of the shape most photos agree on, as far as this photo's own box allows}, the same without its box, and how well the
        outlines fit it (1 = exactly)."""
        def inside(i, pad):
            a, b, own = limits(i, pad)
            if own and i in ends:
                a, b = np.where(ends[i][:2], 0, a), np.where(ends[i][2:], sizes[i], b)
            (x0, y0), (x1, y1) = np.maximum([a, b], 0).astype(int)
            m = np.zeros_like(rough[i])
            m[y0:y1, x0:x1] = rough[i][y0:y1, x0:x1]
            return m

        rough, fit = None, 0.0
        for tol in (0.1, 0.2, 0.3):  # the fewer may differ, the closer the shape; but several wrong outlines, a thin band or leaves need more room
            found = mesh.rough_outlines(masks, cams, ks, *wide, {i: sizes[i] for i in ask}, tol, n)
            good = np.mean([_iou(masks[i], m) for i, m in found.items() if masks[i] is not None]) if found else 0.0
            if good > fit:
                rough, fit = found, good
            if fit > 0.9:
                break
        if rough is None:
            return None
        over = {i: 1 - inside(i, 0.05).astype(bool).sum() / max(m.astype(bool).sum(), 1) for i, m in rough.items()}
        # the shape may reach out of all boxes where no photo looks; out of only this one, its box holds just a part of the item
        short = np.median(list(over.values())) + 0.15
        return {i: m if over[i] > short else inside(i, 0.25) for i, m in rough.items()}, rough, fit  # room for a lid that this photo's box misses

    before, taken = (list(masks), wide), {}  # taken: how sure the model is of a photo's outline, and how much of it misses the shape the others agree on
    for step in range(6):
        if step == 3:
            wide = mesh.keep_agreeing(masks, {}, cams, ks, *wide)[1:]  # from here on just the space the item fills: finer steps
        if (found := agreed(96 if step < 4 else 128)) is None:
            return None
        rough, unboxed, fit = found
        for i, m in rough.items():
            if step == 3 and m.any():  # ask again, now knowing where exactly the others see it: with a box alone, and with spots on the item
                with power.Chunk(progress):
                    x, y, w, h = cv2.boundingRect(m)
                    a, b = np.clip(np.array([[x, y], [x + w, y + h]]) + [[-0.02 * max(w, h)], [0.02 * max(w, h)]], 0, sizes[i])
                    crop = look(i, a, b)
                    more = _joined(asked(i, crop, a, b), asked(i, crop, a, b, _spots(m)))
                    kept[i] = _joined(kept[i], more) if i in kept and np.array_equal(kept[i][:2], more[:2]) else more
            if step < 5 and i in kept and m.any():
                masks[i], *taken[i] = _best(kept[i], (masks[i], taken.get(i, [0])[0]), m, images[i])
    room = lambda m: np.prod(cv2.boundingRect(m)[2:])  # noqa: E731
    now = np.median([room(masks[i]) / room(m) for i, m in enumerate(before[0]) if m is not None and masks[i] is not None])
    if not 0.6 < now < GROWN:
        log.info("the photos agree on %.1f times the room of their first outlines (%s): those stay", now,
                 "only a part of the item, leaves or wires" if now < 1 else "photos from one side do not tell where it ends")
        (masks, wide), taken = before, {}
        rough, unboxed, fit = agreed(128)
    limit = max(0.08, 4 * np.median([off for _, off in taken.values()] or [0]))  # right ones miss it by up to 0.04, wrong ones by 0.09 and more
    wrong = {i for i, (_, off) in taken.items() if off > limit}  # a part of the background that no answer leaves out, or a camera in the wrong place
    log.info("the outlines fit the shape they agree on: %.2f, %d of %d left out", fit, len(wrong), len(taken))
    for i, m in unboxed.items():
        if i in wrong:
            masks[i] = None
        elif masks[i] is not None and fit > 0.9:  # cut off what clearly no other photo backs: a shadow, something behind the item
            near, speck = (cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(f * max(cv2.boundingRect(m)[2:])) + 1,) * 2) for f in (0.01, 0.004))
            masks[i] = cv2.morphologyEx(np.where(cv2.dilate(m, near) > 0, masks[i], 0).astype(np.uint8), cv2.MORPH_OPEN, speck)
    masks, lo, hi = mesh.keep_agreeing(masks, {i: m for i, m in rough.items() if masks[i] is not None}, cams, ks, *wide)
    rest = {i: sizes[i] for i in placed if i not in set(ask)}
    if rest and sum(m is not None for m in masks) >= 5:
        for i, m in (mesh.rough_outlines(masks, cams, ks, lo, hi, rest) or {}).items():
            masks[i] = np.where(cv2.dilate(m, np.ones((5, 5), np.uint8)) > 0, PASSED_ON, 0).astype(np.uint8) if m.any() else None
    return masks, lo, hi


def _apart(p: np.ndarray, n: int = 4) -> np.ndarray:
    """n of the spots, spread over all of them."""
    if len(p) <= n:
        return p
    cv2.setRNGSeed(0)
    return p[cKDTree(p).query(cv2.kmeans(p.astype(np.float32), n, None, (3, 20, 0.5), 1, cv2.KMEANS_PP_CENTERS)[2])[1]]


def _spots(m: np.ndarray, n: int = 4) -> np.ndarray:
    """n spots well inside the outline m, spread over all of it."""
    deep = cv2.distanceTransform(cv2.copyMakeBorder(m, 1, 1, 1, 1, cv2.BORDER_CONSTANT), cv2.DIST_L2, 5)[1:-1, 1:-1]
    p = np.argwhere(m)[:: max(1, np.count_nonzero(m) // 4000), ::-1]
    if len(p) <= n:
        return p.astype(float)
    cv2.setRNGSeed(0)
    part = cv2.kmeans(p.astype(np.float32), n, None, (3, 20, 0.5), 1, cv2.KMEANS_PP_CENTERS)[1].ravel()
    return np.array([p[part == k][deep[tuple(p[part == k].T[::-1])].argmax()] for k in np.unique(part)], float)


def _joined(a, b) -> tuple:
    """The answers to two questions about the same crop."""
    return *a[:2], *(x + y for x, y in zip(a[2:], b[2:]))


def _full(kept, k: int, size) -> np.ndarray:
    """Answer k of a photo as an outline of the whole photo (width, height)."""
    c0, c1, answers = kept[:3]
    full = np.zeros(size[::-1], np.uint8)
    full[c0[1]:c1[1], c0[0]:c1[0]] = 255 * np.unpackbits(answers[k], axis=1, count=int(c1[0] - c0[0]))
    return cv2.dilate(full, np.ones((3, 3), np.uint8))


def _best(kept, now, shape: np.ndarray, photo: np.ndarray) -> tuple[np.ndarray, float, float]:
    """The outline that fits the shape the photos agree on (as outlined in this photo), out of all answers and the one taken now; how sure the model
    is of it, and how much of it misses that shape.
    That shape is a little too wide, as a few photos may always differ: only what clearly sticks out or is missing counts. A hole is no
    fault, but is filled when another good answer does so: brown bread on a steel tray looks just like the table through a hole."""
    small = lambda x: np.ascontiguousarray(x[::2, ::2])  # noqa: E731 half the size is enough to compare
    s, size = small(shape), photo.shape[1::-1]
    long, beyond = max(cv2.boundingRect(s)[2:]), lambda m: cv2.distanceTransform(255 - m, cv2.DIST_L2, 5)  # noqa: E731
    outside = beyond(s) > 0.01 * long

    def fault(m):
        m = small(m)
        return (np.count_nonzero(m[outside]) + np.count_nonzero(beyond(_filled(m))[s > 0] > 0.025 * long)) / max(np.count_nonzero(s), 1)

    answers = [(_full(kept, k, size), sure) for k, sure in enumerate(kept[3])] + ([now] if now[0] is not None else [])
    faults = [fault(m) for m, _ in answers]
    if min(faults) > 0.02:  # nothing good: an answer that shows what is around the item, turned inside out
        c0, c1 = kept[:2]
        at = (slice(c0[1], c1[1]), slice(c0[0], c1[0]))
        item = shape[at] > 0
        for bits in kept[4]:
            m = np.unpackbits(bits, axis=1, count=item.shape[1])
            _, piece, stats, _ = cv2.connectedComponentsWithStats(1 - m, connectivity=4)
            held = np.bincount(piece.ravel(), item.ravel(), len(stats)) * (np.arange(len(stats)) > 0)
            k = int(held.argmax())
            if held[k] > 0.5 * item.sum() and stats[k, cv2.CC_STAT_AREA] < 1.3 * item.sum():
                m = _whole(np.where(piece == k, np.uint8(255), 0), np.zeros((0, 2)), photo[at])
                answers.append((_full((c0, c1, [np.packbits(m > 0, axis=1)]), 0, size), 0.5))
                faults.append(fault(answers[-1][0]))
    sure, faults = np.array([a[1] for a in answers]), np.array(faults)
    best = int(np.argmax(sure - 10 * faults))
    m = answers[best][0]
    _, piece, stats, _ = cv2.connectedComponentsWithStats(cv2.subtract(_filled(m), m), connectivity=4)
    for k in np.flatnonzero((faults < faults[best] + 0.01) & (sure > 0.8)) if len(stats) > 1 else []:
        solid = np.bincount(piece.ravel(), (answers[k][0] > 0).ravel(), len(stats)) > 0.8 * stats[:, cv2.CC_STAT_AREA]
        solid[0] = False
        m = np.where(solid[piece], np.uint8(255), m)
    return m, sure[best], faults[best]


def _go_by_points(masks, kept, first, points, seen_in, cams, ks, sizes, boxes, ask, progress=None) -> None:
    """In some photos the model takes a part of the item, or some of the table with it. The matched points tell which: a point is on the item
    when most of the photos that see it say so, and in each photo the answer that fits these points best is right. Without one, the model is asked
    again, with some points on the item and some beside it. Changes masks. Does nothing on a plain item, which has too few points."""
    at = {i: (p, mesh.project(points[p], *cams[i], ks[i])[0]) for i in kept for p in [seen_in[0][seen_in[1] == i]]}
    said, choice = {}, {}

    def answers(i, found):
        p, uv = at[i]
        c = np.floor(uv - found[0]).astype(int)
        ok = ((c >= 0) & (c < found[1] - found[0])).all(1)
        out = np.zeros((len(found[2]), len(p)), bool)
        for k, m in enumerate(found[2]):
            out[k, ok] = np.unpackbits(m, axis=1)[c[ok, 1], c[ok, 0]] > 0
        return out

    def vote():
        yes, seen = np.zeros((2, len(points)))
        for i, s in said.items():
            np.add.at(yes, at[i][0], s[choice[i]])
            np.add.at(seen, at[i][0], 1)
        return np.where(seen > 1, 2 * yes / np.maximum(seen, 1) - 1, 0) * beyond  # 1: on the item for sure, -1: beside it for sure

    def fits(i, s):
        """How much of what is on the item each answer holds, and how much of what is beside it it leaves out (their mean)."""
        w = side[at[i][0]]
        on, off = np.maximum(w, 0), np.maximum(-w, 0)
        return ((s @ on) / max(on.sum(), 1e-9) + (~s @ off) / max(off.sum(), 1e-9) if off.sum() > 3 else 2 * (s @ on) / max(on.sum(), 1e-9)) / 2

    beyond = np.ones(len(points))
    if boxes:
        inside, seen = np.zeros((2, len(points)))
        for i in [i for i in at if boxes[i] is not None]:
            p, uv = at[i]
            x, y, w, h = boxes[i]
            np.add.at(inside, p, ((uv >= [x - 0.05 * w, y - 0.05 * h]) & (uv <= [x + 1.05 * w, y + 1.05 * h])).all(1))
            np.add.at(seen, p, 1)
        beyond[inside < 0.5 * seen] = 0  # outside most of the live boxes: whatever the answers say, not the item
    for i in kept:
        said[i], choice[i] = answers(i, kept[i]), first[i]
    side = vote()
    if (side > 0).sum() < 100 or np.median([(side[at[i][0]] > 0).sum() for i in at]) < 15:
        return
    for _ in range(8):
        before = dict(choice)
        for i, s in said.items():
            f = fits(i, s)  # the first choice went by the box and by how sure the model is: it stays unless the points clearly say otherwise.
            choice[i] = first[i] if f[first[i]] > f.max() - 0.05 else int(f.argmax())  # A plain cloth has no points: they can't tell it from the item
        side = vote()
        if choice == before:
            break
    side[beyond == 0] = -1
    fit = {i: fits(i, s)[choice[i]] for i, s in said.items()}
    poor = [i for i in fit if fit[i] < 0.93 and (side[at[i][0]] > 0.3).sum() >= 8]
    for n, i in enumerate(poor, 1):
        p, uv = at[i]
        found = ask(i, uv[side[p] > 0.3], uv[side[p] < -0.3])
        if found is not None and (s := fits(i, answers(i, found))).max() > fit[i]:
            kept[i], choice[i], fit[i] = found, int(s.argmax()), s.max()
        if progress:
            progress.update(80 + 8 * n / len(poor))
    for i in fit:
        good = fit[i] > 0.8 or (side[at[i][0]] > 0.3).sum() < 8
        full = _full(kept[i], choice[i], sizes[i])
        masks[i] = full if good and full.any() else None
    log.info("the points on the item chose the outlines: %d changed, %d asked again, %d left out", sum(choice[i] != first[i] for i in fit), len(poor),
             sum(masks[i] is None for i in fit))


def seen_itself(masks) -> list:
    """Only the outlines that were made from their own photo: the others say nothing new."""
    return [m if m is not None and m.max(initial=0) == 255 else None for m in masks]


def agreement(masks, cams, ks, lo, hi) -> float:
    """How well the outlines fit the one shape that most of them agree on: 1 = exactly, photos without an outline count as 0."""
    rough = mesh.rough_outlines(masks, cams, ks, lo, hi) if sum(m is not None for m in masks) >= 5 else None
    return sum(_iou(masks[i], m) for i, m in (rough or {}).items()) / max(sum(c is not None for c in cams), 1)


def best(how: str, by_colour, images, cams, ks, points, obj_pts, floor: bool, boxes=None, progress=None, stands=None, seen_in=None):
    """(masks, lo, hi, name of the method). how: the "cutout" setting. by_colour(): mesh.make_masks for this scan."""
    found = score = None
    model = load(how == "auto") if how != "colour" else None
    if model:
        try:
            found = make_masks(model, images, cams, ks, points, obj_pts, floor, boxes, progress, stands, seen_in)
        except Exception:  # out of memory, a driver fault: the colour method needs neither
            log.exception("the AI cut-out failed: cutting out by colour")
        score = agreement(found[0], cams, ks, *found[1:]) if found else 0.0
        log.info("cut out with AI: agreement %.2f", score)
        if found and stands and not stands[1] or score >= (0.5 if stands else 0.75):  # leaves and wires never agree much, and the colour method's blobs around them agree better
            return *found, "AI"
        model = None  # frees about 1 GB
    without = how != "colour" and score is None
    colour = by_colour()
    other = agreement(colour[0], cams, ks, *colour[1:])
    log.info("cut out by colour: agreement %.2f", other)
    return (*found, "AI") if found and score > other else (*colour, NO_AI if without else "colour")


if __name__ == "__main__":
    fetch()

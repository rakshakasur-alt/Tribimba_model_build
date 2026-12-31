"""Incremental structure from motion, written for this project.

OpenCV gives the building blocks (SIFT, essential matrix, PnP); the pipeline, track building, triangulation rules
and bundle adjustment (Levenberg-Marquardt on scipy sparse matrices) are ours. Camera convention: x_cam = R @ X + t, pixels = K @ x_cam.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from scipy.linalg import solve
from scipy.sparse import bsr_matrix, coo_matrix, csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

import power
from util import UserError

log = logging.getLogger(__name__)
MIN_INLIERS = 30
MIN_ANGLE_DEG = 2.0
FEW = 8  # points: fewer can't place a photo; below 20 good ones its matches must agree too
ROBUST = cv2.USAC_ACCURATE  # not cv2.RANSAC: in OpenCV 5 it throws on a third of real photo pairs, and those good pairs were lost


# ---------------------------------------------------------------- features + matching


STRONG = 0.04 / 3  # contrast of a feature point that always counts (OpenCV's usual limit, which it divides by its 3 layers)
AT_LEAST = 1000  # points: a photo with fewer strong ones takes its best weak ones too. A dish in somebody's shadow had 36, and half of the photos were lost


def extract_features(images: list[np.ndarray], nfeatures: int = 4000, progress=None) -> list[tuple[np.ndarray, np.ndarray]]:
    """SIFT points of every photo: a list of (positions, descriptors), strongest first; a plain photo keeps its weak ones too."""
    sift = cv2.SIFT_create(nfeatures, contrastThreshold=0.02)
    feats = []
    for i, img in enumerate(images):
        with power.Chunk(progress):
            gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            kps, desc = sift.detectAndCompute(gray, None)
            xy, how = np.array([k.pt for k in kps], np.float32).reshape(-1, 2), np.array([k.response for k in kps])
            best = np.argsort(-how, kind="stable")[:max(AT_LEAST, (how >= STRONG).sum())]
            feats.append((xy[best], desc[best] if desc is not None else np.zeros((0, 128), np.float32)))
        if progress:
            progress.update(100 * (i + 1) / len(images))
    return feats


def prematch(images: list[np.ndarray], k: int = 8) -> set[tuple[int, int]]:
    """Quick all-pairs overlap guess on small images (ORB) -> each image's k best partners."""
    orb = cv2.ORB_create(500)
    descs = []
    for img in images:
        s = 640 / max(img.shape[:2])
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else img
        gray = small if small.ndim == 2 else cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        descs.append(orb.detectAndCompute(gray, None)[1])
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    n = len(images)
    score = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            if descs[i] is None or descs[j] is None:
                continue
            m = bf.match(descs[i], descs[j])
            score[i, j] = score[j, i] = sum(1 for x in m if x.distance < 50)
    pairs = set()
    for i in range(n):
        for j in np.argsort(-score[i])[:k]:
            if score[i, j] > 15:
                pairs.add((min(i, int(j)), max(i, int(j))))
    return pairs


def _sensor_axes(heading, elevation) -> tuple[np.ndarray, np.ndarray]:
    """Looking and right-hand directions (n, 3) of photos from the phone's heading and elevation (held roughly level)."""
    h, e = np.radians(np.asarray(heading, float)), np.radians(np.asarray(elevation, float))
    return np.column_stack([-np.sin(h) * np.cos(e), np.cos(h) * np.cos(e), -np.sin(e)]), np.column_stack([np.cos(h), np.sin(h), 0 * h])


def _off_compass(r: np.ndarray, a: dict, b: dict) -> np.ndarray:
    """Rotation left over between the turn r from photo a to photo b and the one their sensors say (identity: they agree)."""
    look, right = _sensor_axes([a["heading"], b["heading"]], [a.get("elevation") or 0.0, b.get("elevation") or 0.0])
    si, sj = (np.column_stack([right[k], np.cross(look[k], right[k]), look[k]]) for k in (0, 1))  # camera -> sensors' world
    return sj @ r @ si.T


def compass_starts(frames_meta: list[dict]) -> list[int]:
    """Which compass start each photo's heading counts from: phones call another direction 0 after the page is reloaded.
    Scans from before "zero" was saved: reopening a scan began again at step 1, so the step going down gives it away."""
    out = [0] * len(frames_meta)
    for n in range(1, len(out)):
        a, b = frames_meta[n - 1], frames_meta[n]
        old = a.get("zero") is None and b.get("zero") is None
        out[n] = out[n - 1] + int((b.get("step") or 0) < (a.get("step") or 0) if old else a.get("zero") != b.get("zero"))
    return out


def align_compass(feats, ks, frames_meta: list[dict], progress=None, **match) -> list[dict]:
    """Photos with their headings all counted from the same compass start (see compass_starts), measured from the photos.
    Headings that can't be brought together are dropped (None): a wrong one is worse than none, it hides true matches."""
    parts: dict[int, list[int]] = {}
    for i, (p, m) in enumerate(zip(compass_starts(frames_meta), frames_meta)):
        if m.get("heading") is not None:
            parts.setdefault(p, []).append(i)
    if len(parts) < 2 or any(m.get("mat") for m in frames_meta):  # with the mat, headings already count from the mat
        return frames_meta
    out = [dict(m) for m in frames_meta]
    done, *rest = sorted(parts.values(), key=len, reverse=True)
    for part in rest:
        turn = _compass_turn(feats, ks, out, done, part, progress, **match)
        log.info("the phone's compass started again at photo %d: %s", part[0],
                 "could not tell by how much, its headings are not used" if turn is None else f"headings corrected by {-turn:.0f} degrees")
        for i in part:
            out[i]["heading"] = None if turn is None else (out[i]["heading"] - turn) % 360
        if turn is not None:
            done = done + part
    return out


def _compass_turn(feats, ks, frames_meta, a: list[int], b: list[int], progress=None, n_pairs: int = 120, **match) -> float | None:
    """Degrees by which the headings of photos b are ahead of those of photos a, None when unclear. Each photo pair that
    matches gives a turn; where the pair also agrees on which way is up, it votes (repeating patterns match wrongly in
    every direction, and hardly ever keep up as up)."""
    head, elev = [m.get("heading") for m in frames_meta], [m.get("elevation") or 0.0 for m in frames_meta]

    def measure(pairs):  # -> turn (radians), good matches and photo of b, per pair that keeps up as up
        out = []
        for (i, j), m in match_pairs(feats, ks, pairs, progress, **match).items():
            x, y = _normalise(feats[i][0][m[:, 0]], ks[i]), _normalise(feats[j][0][m[:, 1]], ks[j])
            try:
                e, mask = cv2.findEssentialMat(x, y, np.eye(3), ROBUST, 0.999, 1.5 / ks[i][0, 0])
                if e is None:
                    continue
                n, r, _, _ = cv2.recoverPose(e[:3], x, y, np.eye(3), mask=mask)
            except cv2.error:  # degenerate pair
                continue
            g = _off_compass(r, frames_meta[i], frames_meta[j])
            if g[2, 2] > np.cos(np.radians(20)):
                out.append((np.arctan2(g[1, 0] - g[0, 1], g[0, 0] + g[1, 1]), n, j))
        return np.array(out, float).reshape(-1, 3).T

    pairs = sorted(((i, j) for i in a for j in b), key=lambda p: abs(elev[p[0]] - elev[p[1]]))  # like heights match best
    turns, good, _ = measure(pairs[: n_pairs // 2] + pairs[n_pairs // 2:: max(1, len(pairs) // (n_pairs // 2))])
    if len(turns) < 3:
        return None
    gap = np.abs(np.angle(np.exp(1j * (turns[:, None] - turns))))
    votes = (gap < np.radians(15)) @ good
    top = int(votes.argmax())
    near = gap[top] < np.radians(15)
    if near.sum() < 3 or votes[top] < 2 * votes[gap[top] > np.radians(30)].max(initial=0):
        return None
    rough = float(np.angle(np.sum(good[near] * np.exp(1j * turns[near]))))
    # single photos can be 15 degrees off: measure again with pairs from all around, every photo of b counting the same
    ahead = lambda p: abs((head[p[1]] - head[p[0]] - np.degrees(rough) + 180) % 360 - 180)
    same_way = [p for j in b for p in sorted((p for p in pairs if p[1] == j), key=ahead)[: max(3, n_pairs // len(b))]]
    turns, _, photo = measure(same_way)
    off = np.angle(np.exp(1j * (turns - rough)))
    each = [np.median(off[(photo == j) & (np.abs(off) < np.radians(40))]) for j in np.unique(photo[np.abs(off) < np.radians(40)])]
    return float(np.degrees(rough + (np.median(each) if len(each) >= 3 else 0.0)))


def select_pairs(images, frames_meta: list[dict]) -> list[tuple[int, int]]:
    """Pre-match neighbours + video/save order neighbours + same-direction frames from other capture steps."""
    pairs = prematch(images)
    n = len(images)
    order = [m.get("order") for m in frames_meta]
    if all(o is not None for o in order):
        idx = np.argsort(order)
        for a in range(n):
            for b in range(a + 1, min(n, a + 4)):
                i, j = int(idx[a]), int(idx[b])
                pairs.add((min(i, j), max(i, j)))
    head = [m.get("heading") for m in frames_meta]
    if any(h is not None for h in head):
        elev = [m.get("elevation") or 0.0 for m in frames_meta]
        dh = lambda i, j: None if head[i] is None or head[j] is None else abs((head[i] - head[j] + 180) % 360 - 180)
        for i in range(n):
            for j in range(i + 1, n):
                if dh(i, j) is not None and dh(i, j) <= 15:
                    pairs.add((i, j))
        # an item that looks the same front and back (printed box) matches across opposite sides and folds the solve
        # onto itself; heading is meaningless looking straight down, so those photos keep all their pairs
        pairs = {(i, j) for i, j in pairs if dh(i, j) is None or dh(i, j) <= MAX_PAIR_TURN or max(elev[i], elev[j]) > 75}
    return sorted(pairs)


MAX_PAIR_TURN = 58  # degrees of heading: sparse scans need ~45-55° pairs; at 59-90° a look-alike back face still matched


def _normalise(xy: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Pixels as directions from the camera (without lens and focal length)."""
    return (xy - k[:2, 2]) / np.array([k[0, 0], k[1, 1]])


def match_pairs(feats, ks, pairs, progress=None, ratio: float = 0.8, min_inliers: int = MIN_INLIERS, ransac_px: float = 1.5,
                checks: int = 48) -> dict[tuple[int, int], np.ndarray]:
    """SIFT ratio-test matches, kept only if they fit one camera motion (essential matrix RANSAC)."""
    flann = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": checks})
    out = {}
    for n, (i, j) in enumerate(pairs):
        with power.Chunk(progress):
            (x1, d1), (x2, d2) = feats[i], feats[j]
            if len(d1) < 20 or len(d2) < 20:
                continue
            knn = flann.knnMatch(d1, d2, k=2)
            m = np.array([(a.queryIdx, a.trainIdx) for a, *b in knn if b and a.distance < ratio * b[0].distance], int).reshape(-1, 2)
            if len(m) < min_inliers:
                continue
            n1, n2 = _normalise(x1[m[:, 0]], ks[i]), _normalise(x2[m[:, 1]], ks[j])
            f = (ks[i][0, 0] + ks[j][0, 0]) / 2
            try:
                e, mask = cv2.findEssentialMat(n1, n2, np.eye(3), ROBUST, 0.999, ransac_px / f)
            except cv2.error:  # degenerate sample (e.g. all points on the flat mat): skip this pair
                continue
            if e is None or mask is None:
                continue
            m = m[mask.ravel() > 0]
            if len(m) >= min_inliers:
                out[(i, j)] = m
        if progress:
            progress.update(100 * (n + 1) / len(pairs))
    return out


NEAR_TURN = 25.0  # degrees of heading between two photos: farther apart link_table() does better
OFF_COMPASS = 25.0  # degrees by which the turn between two photos may differ from the compass
ENOUGH = 6  # strong links (100 matches) to other photos: with that many on both sides, comparing two photos adds only time


def match_photos(images, feats, ks, frames_meta: list[dict], progress=None, ratio: float = 0.8, min_inliers: int = MIN_INLIERS,
                 ransac_px: float = 1.5, checks: int = 48) -> dict[tuple[int, int], np.ndarray]:
    """Matches between the photos of a scan. Where the compass says which photos look the same way, all of those are compared, and
    less strictly: a true match on a pattern that repeats (a checked cloth) has many near-equals, and the strict test threw most of
    them out. Matches that are wrong together would turn the camera another way than the compass says, so they are found out.
    Photos without a heading, or looking straight down, are paired and matched by looks alone."""
    clear = [m.get("heading") is not None and (m.get("elevation") or 0.0) <= 75 for m in frames_meta]
    n = len(feats)
    turn = lambda i, j: abs((frames_meta[i]["heading"] - frames_meta[j]["heading"] + 180) % 360 - 180)  # noqa: E731
    near = sorted((turn(i, j), i, j) for i in range(n) for j in range(i + 1, n) if clear[i] and clear[j] and turn(i, j) <= NEAR_TURN)
    rest = [] if all(clear) else [(i, j) for i, j in select_pairs(images, frames_meta) if not (clear[i] and clear[j])]
    if len(near) < n:  # hardly any headings
        return match_pairs(feats, ks, select_pairs(images, frames_meta), progress, ratio, min_inliers, ransac_px, checks)
    out = match_pairs(feats, ks, rest, None, ratio, min_inliers, ransac_px, checks)
    ratio, least = min(ratio + 0.1, 0.95), max(8, round(0.6 * min_inliers))

    def fits_one_motion(i, j, m):  # OpenCV only: numpy's maths library crashes when threads call it at once
        x, y = _normalise(feats[i][0][m[:, 0]], ks[i]), _normalise(feats[j][0][m[:, 1]], ks[j])
        try:
            e, mask = cv2.findEssentialMat(x, y, np.eye(3), ROBUST, 0.999, ransac_px * 2 / (ks[i][0, 0] + ks[j][0, 0]))
            if e is None or mask is None or np.count_nonzero(mask) < least:
                return None
            in_front, r = cv2.recoverPose(e[:3], x, y, np.eye(3), mask=mask.copy())[:2]
        except cv2.error:  # degenerate pair
            return None
        return (m[mask.ravel() > 0], r) if in_front else None

    def take(k):
        for (i, j), f in list(waiting.items())[:k]:
            del waiting[i, j]
            if (found := f.result()) is not None:
                off = _off_compass(found[1], frames_meta[i], frames_meta[j])
                if np.trace(off) >= 1 + 2 * np.cos(np.radians(OFF_COMPASS)):
                    out[i, j] = found[0]
                    strong[[i, j]] += len(found[0]) >= 100

    waiting: dict = {}
    strong = np.zeros(n, int)
    with ThreadPoolExecutor(max(1, cv2.getNumThreads())) as ex:
        for done, (_, i, j) in enumerate(near, 1):  # the most alike first
            with power.Chunk(progress):
                if min(len(feats[i][1]), len(feats[j][1])) >= 20 and min(strong[i], strong[j]) < ENOUGH:
                    m = _match_exact(_root(feats[i][1]), _root(feats[j][1]), ratio)
                    if len(m) >= least:
                        waiting[i, j] = ex.submit(fits_one_motion, i, j, m)
                take(len(waiting) - 32)  # keeps few in memory, and the progress honest
            if progress:
                progress.update(100 * done / len(near))
        take(len(waiting))
    return out


def _root(desc: np.ndarray) -> np.ndarray:
    """RootSIFT: compared this way, one strong edge no longer drowns out the rest of the spot."""
    d = desc.astype(np.float32)
    return np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-6))


def _match_exact(a: np.ndarray, b: np.ndarray, ratio: float) -> np.ndarray:
    """(index in a, index in b) of spots that are each other's best match, and clearly better than a's second best."""
    s = a @ b.T  # cosine; squared distance = 2 - 2 s
    row = np.arange(len(a))
    best = s.argmax(1)
    v1, top = s[row, best], s.max(0)
    s[row, best] = -1
    ok = (1 - v1 < ratio * ratio * (1 - s.max(1))) & (v1 >= top[best])
    return np.column_stack([row[ok], best[ok]])


def link_high(images, feats, ks, matches, table, frames_meta: list[dict], progress=None, **match) -> list[np.ndarray]:
    """Second try for photos from above that hardly match the ones from the side: from high up the item's sides look
    squashed, so features are looked for again in a copy stretched back to how the lower photos see them. Not needed where
    the table links them (table: from link_table()). Adds to matches; returns the new feature positions per photo, numbered after feats[i]'s own.
    shortcut: needs each photo's height and direction (phone sensors or mat); imported photos keep the plain matches."""
    extra = [np.zeros((0, 2), np.float32) for _ in feats]
    known = [i for i, m in enumerate(frames_meta) if m.get("heading") is not None and m.get("elevation") is not None]
    head, elev = {i: frames_meta[i]["heading"] for i in known}, {i: frames_meta[i]["elevation"] for i in known}
    for n, i in enumerate(known):
        turn = {j: abs((head[i] - head[j] + 180) % 360 - 180) for j in known if elev[j] <= elev[i] - 20}
        low = sorted((j for j in turn if turn[j] <= 15), key=turn.get)[:4]
        if not low or elev[i] > 75 or sum(len(m.get((min(i, j), max(i, j)), ())) >= 50 for j in low for m in (matches, table)) >= 2:
            continue
        with power.Chunk(progress):
            s = float(np.cos(np.radians(np.median([elev[j] for j in low]))) / np.cos(np.radians(elev[i])))
            xy, desc = extract_features([cv2.resize(images[i], None, fx=1, fy=s, interpolation=cv2.INTER_LINEAR)], max(len(feats[i][0]), 1000))[0]
            if len(xy) == 0:
                continue
            xy[:, 1] = (xy[:, 1] + 0.5) / s - 0.5
            # the same spot found again keeps its old number: two numbers for one spot would make its track ambiguous
            dist, near = cKDTree(feats[i][0]).query(xy) if len(feats[i][0]) else (np.full(len(xy), np.inf), np.zeros(len(xy), int))
            ids = np.where(dist < 1.5, near, len(feats[i][0]) + np.arange(len(xy)))
            found = match_pairs([(xy, desc), *(feats[j] for j in low)], [ks[i], *(ks[j] for j in low)], [(0, k + 1) for k in range(len(low))], **match)
            for (_, k), m in found.items():
                j = low[k - 1]
                m = np.column_stack([ids[m[:, 0]], m[:, 1]])
                m = m[np.unique(m[:, 0], return_index=True)[1]]
                key = (min(i, j), max(i, j))
                if len(m) > len(matches.get(key, ())):
                    matches[key] = m if i < j else m[:, ::-1]
                    extra[i] = xy
        if progress:
            progress.update(100 * (n + 1) / len(known))
    return extra


def link_table(images, feats, ks, matches, frames_meta: list[dict], boxes, progress=None) -> tuple[dict[tuple[int, int], np.ndarray], list[np.ndarray]]:
    """More matches, on what the item stands on. The phone's tilt says how to turn a photo into a view straight down on the table.
    There all photos see the same flat picture, only turned, moved and scaled, so photos from far apart match too, where the
    plain matching leaves whole sides of the item held by a few points. Links that turn otherwise than the compass says are wrong.
    Returns the matches, and the new feature positions per photo, numbered after feats[i]'s own."""
    extra = [np.zeros((0, 2), np.float32) for _ in feats]
    n = 900  # pixels: width of that view
    head, elev = ([m.get(name) for m in frames_meta] for name in ("heading", "elevation"))
    ids = [i for i in range(len(feats)) if head[i] is not None and elev[i] is not None and elev[i] > 12]
    flat = {}
    for done, i in enumerate(ids, 1):
        with power.Chunk(progress):
            s, c = np.sin(np.radians(elev[i])), np.cos(np.radians(elev[i]))
            # shown each way from the middle, in distances from the phone to there: more in a close-up, so the table has one scale in all
            span = 0.6 if boxes[i] is None else float(np.clip(1.2 * np.hypot(*boxes[i][2:]) / ks[i][0, 0], 0.4, 1.2))
            to_photo = ks[i] @ np.array([[1, 0, 0], [0, -s, c], [0, c, s]]) @ np.array([[2 * span / n / s, 0, -span / s], [0, -2 * span / n / s, (c + span) / s], [0, 0, 1]])
            down, inside = (cv2.warpPerspective(im, to_photo, (n, n), flags=how | cv2.WARP_INVERSE_MAP) for im, how in (
                (images[i], cv2.INTER_LINEAR), (np.full(images[i].shape[:2], 255, np.uint8), cv2.INTER_NEAREST)))
            gray = down if down.ndim == 2 else cv2.cvtColor(down, cv2.COLOR_BGR2GRAY)
            kps, desc = cv2.SIFT_create(1500, contrastThreshold=0.02).detectAndCompute(gray, cv2.erode(inside, np.ones((9, 9), np.uint8)))
            if len(kps) < 20:
                continue
            xy = np.array([k.pt for k in kps], np.float32)
            extra[i] = cv2.perspectiveTransform(xy[None].astype(np.float64), to_photo)[0].astype(np.float32)
            flat[i] = xy, _root(desc)
        if progress:
            progress.update(50 * done / len(ids))

    def link(pair):
        i, j = pair
        m = _match_exact(flat[i][1], flat[j][1], 0.9)
        if len(m) < 15:
            return None
        move, ok = cv2.estimateAffinePartial2D(flat[i][0][m[:, 0]], flat[j][0][m[:, 1]], method=cv2.RANSAC, ransacReprojThreshold=5, maxIters=2000, confidence=0.999)
        if move is None or ok.sum() < 20:
            return None
        turn = np.degrees(np.arctan2(move[1, 0], move[0, 0])) - (head[j] - head[i])
        if abs((turn + 180) % 360 - 180) > 20 or not 0.5 < np.hypot(move[0, 0], move[1, 0]) < 2:
            return None
        return m[ok.ravel() > 0] + [len(feats[i][0]), len(feats[j][0])]

    out = {}
    pairs = [(i, j) for i in flat for j in flat if i < j and abs((head[i] - head[j] + 180) % 360 - 180) <= 60 and len(matches.get((i, j), ())) < 100]
    for done, pair in enumerate(pairs, 1):
        with power.Chunk(progress):
            if (m := link(pair)) is not None:
                out[pair] = m
        if progress:
            progress.update(50 + 50 * done / len(pairs))
    log.info("%d more links between photos on the table", len(out))
    return out, extra


# ---------------------------------------------------------------- tracks


def build_tracks(feats, matches, mat_obs: list[tuple[np.ndarray, np.ndarray]] | None = None) -> dict:
    """Join pairwise matches into tracks (one 3D point seen in many images). Mat corners join by their id.

    Returns flat observation arrays: obs_track, obs_img, obs_xy and track_mat (corner id or -1).
    """
    n_img = len(feats)
    counts = [len(f[0]) + (len(mat_obs[i][0]) if mat_obs else 0) for i, f in enumerate(feats)]
    offset = np.concatenate([[0], np.cumsum(counts)])
    n_mat_nodes = (mat_obs is not None) * 81
    n_nodes = int(offset[-1]) + n_mat_nodes
    rows, cols = [], []
    for (i, j), m in matches.items():
        rows.append(offset[i] + m[:, 0])
        cols.append(offset[j] + m[:, 1])
    node_img = np.repeat(np.arange(n_img), counts)
    node_xy = np.zeros((int(offset[-1]), 2), np.float32)
    for i, f in enumerate(feats):
        node_xy[offset[i]:offset[i] + len(f[0])] = f[0]
    if mat_obs:
        for i, (ids, xy) in enumerate(mat_obs):
            base = offset[i] + len(feats[i][0])
            node_xy[base:base + len(ids)] = xy
            rows.append(base + np.arange(len(ids)))
            cols.append(offset[-1] + ids)
    if not rows:
        raise UserError("No photos overlap. Take photos with more overlap (each new photo should share most of the view with the previous one).")
    r, c = np.concatenate(rows), np.concatenate(cols)
    graph = coo_matrix((np.ones(len(r)), (r, c)), shape=(n_nodes, n_nodes))
    _, label = connected_components(graph, directed=False)
    used = np.zeros(n_nodes, bool)
    used[r] = used[c] = True
    real = np.flatnonzero(used[: offset[-1]])
    lab = label[real]
    img = node_img[real]
    # tracks that hit the same image twice are ambiguous -> drop them
    key = lab.astype(np.int64) * n_img + img
    uk, cnt = np.unique(key, return_counts=True)
    bad_labels = np.unique(uk[cnt > 1] // n_img)
    ok = ~np.isin(lab, bad_labels)
    real, lab, img = real[ok], lab[ok], img[ok]
    ul, inv, cnt = np.unique(lab, return_inverse=True, return_counts=True)
    keep = cnt[inv] >= 2
    real, inv, img = real[keep], inv[keep], img[keep]
    ul2, obs_track = np.unique(inv, return_inverse=True)
    track_mat = np.full(len(ul2), -1)
    if mat_obs:
        mat_label = label[offset[-1]:offset[-1] + 81]
        lab_of_track = ul[ul2]
        for cid in range(81):
            hit = np.flatnonzero(lab_of_track == mat_label[cid])
            if len(hit):
                track_mat[hit] = cid
    return {"obs_track": obs_track, "obs_img": img, "obs_xy": node_xy[real].astype(np.float64), "track_mat": track_mat,
            "n_tracks": len(ul2), "feat_xy": [f[0] for f in feats]}


# ---------------------------------------------------------------- geometry helpers


def triangulate(r: np.ndarray, t: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Linear multi-view triangulation of many points at once, each seen in the same number of photos.
    r (n, views, 3, 3), t (n, views, 3), x (n, views, 2) normalised -> (n, 3), nan where it is at infinity."""
    p = np.concatenate([r, t[..., None]], -1)
    a = np.concatenate([x[..., :1, None] * p[..., 2:, :] - p[..., :1, :], x[..., 1:, None] * p[..., 2:, :] - p[..., 1:2, :]], -2)
    xh = np.linalg.svd(a.reshape(len(r), -1, 4), full_matrices=False)[2][:, -1]
    w = np.where(np.abs(xh[:, 3:]) > 1e-12, xh[:, 3:], np.nan)
    return xh[:, :3] / w


def residuals(r: np.ndarray, t: np.ndarray, x: np.ndarray, f: np.ndarray, c: np.ndarray, xy: np.ndarray, jac: bool = False):
    """Reprojection errors in pixels (m, 2): camera r, t and point x of each observation, focal lengths f, centre c.
    jac: also the exact derivatives by a small turn of the camera (about its own axes), its shift, the point, and a common
    focal length factor: (m, 2, 3), (m, 2, 3), (m, 2, 3), (m, 2)."""
    rx = np.einsum("mij,mj->mi", r, x)
    pc = rx + t
    z = np.where(np.abs(pc[:, 2]) < 1e-9, 1e-9, pc[:, 2])
    uv = f * pc[:, :2] / z[:, None]
    res = uv + c - xy
    if not jac:
        return res
    d = np.zeros((len(x), 2, 3))
    d[:, 0, 0], d[:, 1, 1] = f[:, 0] / z, f[:, 1] / z
    d[:, :, 2] = -uv / z[:, None]
    return res, np.cross(rx[:, None], d), d, d @ r, uv


def _center(r, t):
    """Where a camera with rotation r and shift t stands."""
    return -r.T @ t


# ---------------------------------------------------------------- reconstruction


class Reconstruction:
    """The cameras and 3D points, solved step by step from the tracks.

    tracks: from build_tracks; ks, sizes: camera matrix and (width, height) of each photo; refine_focal: also solve for the focal length;
    sensors: the phone's (heading, elevation) per photo; pnp_px, pnp_iters: tolerance and tries when placing a photo; boxes: the item's box per photo.
    After run(), R[i] and T[i] hold photo i's place (None: could not be placed) and points the 3D points (nan: not solved)."""

    def __init__(self, tracks: dict, ks: list[np.ndarray], sizes: list[tuple[int, int]], refine_focal: bool,
                 sensors: list[tuple[float, float] | None] | None = None, pnp_px: float = 4.0, pnp_iters: int = 300,
                 boxes: list | None = None):
        self.t = tracks
        self.boxes = boxes or [None] * len(ks)  # (x, y, w, h) of the item in each photo, from the live tracker
        self.sensors = sensors or [None] * len(ks)  # phone (heading, elevation) per photo, degrees
        self.ks = [k.copy() for k in ks]
        self.sizes = sizes
        self.refine_focal = refine_focal
        self.pnp_px, self.pnp_iters = pnp_px, pnp_iters
        self.n_img = len(ks)
        self.R = [None] * self.n_img
        self.T = [None] * self.n_img
        self.points = np.full((tracks["n_tracks"], 3), np.nan)
        self.obs_ok = np.ones(len(tracks["obs_track"]), bool)
        self.by_img = [np.flatnonzero(tracks["obs_img"] == i) for i in range(self.n_img)]
        self.anchored = False
        self.apart: list[list[int]] = []  # groups of photos that fit together but could not be joined to the others

    # -- helpers
    def registered(self) -> list[int]:
        """The photos placed so far."""
        return [i for i in range(self.n_img) if self.R[i] is not None]

    def norm_obs(self, o) -> np.ndarray:
        """Normalised image positions of observations o."""
        k = np.array(self.ks)[self.t["obs_img"][o]]
        return (self.t["obs_xy"][o] - k[:, :2, 2]) / np.stack([k[:, 0, 0], k[:, 1, 1]], 1)

    def triangulate_new(self, imgs: list[int] | None = None, max_err_px: float = 4.0) -> int:
        """Place the points not placed yet that at least two placed photos see (all at once per number of photos)."""
        placed = np.array([r is not None for r in self.R])
        todo = np.zeros(self.t["n_tracks"], bool)
        todo[self.t["obs_track"][np.concatenate([self.by_img[i] for i in (imgs or self.registered())])]] = True
        todo &= np.isnan(self.points[:, 0])
        o = np.flatnonzero(self.obs_ok & placed[self.t["obs_img"]] & todo[self.t["obs_track"]])
        o = o[np.argsort(self.t["obs_track"][o], kind="stable")]
        tracks, start, count = np.unique(self.t["obs_track"][o], return_index=True, return_counts=True)
        rs = np.array([r if r is not None else np.zeros((3, 3)) for r in self.R])
        ts = np.array([t if t is not None else np.zeros(3) for t in self.T])
        ks, n_new = np.array(self.ks), 0
        for n in np.unique(count[count >= 2]):
            sel = count == n
            obs = o[start[sel][:, None] + np.arange(n)]  # (points, photos)
            img = self.t["obs_img"][obs]
            r, t, k = rs[img], ts[img], ks[img]
            x = triangulate(r, t, self.norm_obs(obs.ravel()).reshape(*obs.shape, 2))
            pc = np.einsum("pvij,pj->pvi", r, x) + t
            with np.errstate(divide="ignore", invalid="ignore"):
                uv = np.stack([k[..., 0, 0], k[..., 1, 1]], -1) * pc[..., :2] / pc[..., 2:] + k[..., :2, 2]
                rays = x[:, None] + np.einsum("pvji,pvj->pvi", r, t)  # from each camera's centre to the point
                rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
                widest = np.einsum("pvi,pwi->pvw", rays, rays).min((1, 2))
                ok = np.isfinite(x).all(1) & (pc[..., 2] > 0).all(1) & (np.linalg.norm(uv - self.t["obs_xy"][obs], axis=-1) <= max_err_px).all(1)
            ok &= widest <= np.cos(np.radians(MIN_ANGLE_DEG))  # nearly parallel rays give a bad depth
            self.points[tracks[sel][ok]] = x[ok]
            n_new += int(ok.sum())
        return n_new

    # -- start from two views
    def initialise(self, matches: dict) -> None:
        """Start from the pair of photos with the most matches and enough angle between them. Raises UserError when there is none."""
        ranked = sorted(matches.items(), key=lambda kv: -len(kv[1]))[:25]
        best = None
        for (i, j), _ in ranked:
            shared = self._shared(i, j)
            if len(shared) < 50:
                continue
            n1, n2 = (self.norm_obs(np.array(o)) for o in zip(*shared))
            try:
                e, mask = cv2.findEssentialMat(n1, n2, np.eye(3), ROBUST, 0.999, 1.5 / self.ks[i][0, 0])
                if e is None:
                    continue
                e = e[:3]
                _, r, t, mask = cv2.recoverPose(e, n1, n2, np.eye(3), mask=mask)
            except cv2.error:  # degenerate configuration: try the next pair
                continue
            inl = mask.ravel() > 0
            if inl.sum() < 40:
                continue
            c2 = _center(r, t.ravel())
            x = triangulate(np.tile([np.eye(3), r], (inl.sum(), 1, 1, 1)), np.tile([np.zeros(3), t.ravel()], (inl.sum(), 1, 1)), np.stack([n1[inl], n2[inl]], 1))
            x = x[np.isfinite(x).all(1) & (x[:, 2] > 0)]
            u, v = x / np.linalg.norm(x, axis=1)[:, None], (x - c2) / np.linalg.norm(x - c2, axis=1)[:, None]
            ang = np.degrees(np.arccos(np.clip(np.sum(u * v, 1), -1, 1)))
            if len(ang) < 40:
                continue
            med = float(np.median(ang))
            cand = (med >= 4.0, inl.sum() * min(med, 10.0), i, j, r, t.ravel())
            if best is None or cand[:2] > best[:2]:
                best = cand
        if best is None:
            raise UserError("Could not find two photos to start from. Photos need more overlap and the item needs visible texture.")
        _, _, i, j, r, t = best
        self.R[i], self.T[i] = np.eye(3), np.zeros(3)
        self.R[j], self.T[j] = r, t
        self.triangulate_new([i, j])
        log.info("initial pair %d-%d, %d points", i, j, int(np.sum(~np.isnan(self.points[:, 0]))))

    def _shared(self, i, j):
        """The points photos i and j both see, as pairs of observations."""
        a = {int(self.t["obs_track"][o]): o for o in self.by_img[i] if self.obs_ok[o]}
        return [(a[int(self.t["obs_track"][o])], o) for o in self.by_img[j] if self.obs_ok[o] and int(self.t["obs_track"][o]) in a]

    # -- add a view
    def candidates(self) -> list[tuple[int, int]]:
        """(solved points in it, photo) for every photo not placed yet, the best first."""
        have = ~np.isnan(self.points[:, 0])
        out = []
        for i in range(self.n_img):
            if self.R[i] is None:
                o = self.by_img[i]
                out.append((int(np.sum(have[self.t["obs_track"][o]] & self.obs_ok[o])), i))
        return sorted(out, reverse=True)

    def register(self, i: int) -> bool:
        """Place photo i from the points already solved. False when too few fit, or the compass or its matches say otherwise."""
        o = self.by_img[i]
        o = o[self.obs_ok[o] & ~np.isnan(self.points[self.t["obs_track"][o], 0])]
        if len(o) < FEW:
            return False
        obj = self.points[self.t["obs_track"][o]]
        img = self.t["obs_xy"][o]
        ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, self.ks[i], None, iterationsCount=self.pnp_iters, reprojectionError=self.pnp_px,
                                                 confidence=0.999, flags=cv2.SOLVEPNP_EPNP)
        if not ok or inl is None or len(inl) < 6:
            return False
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], self.ks[i], None, rvec, tvec)
        r = cv2.Rodrigues(rvec)[0]
        if not self.agrees_with_compass(i, r) or (len(inl) < 20 and not self.agrees_with_matches(i, r, tvec.ravel())):
            return False
        self.R[i], self.T[i] = r, tvec.ravel()
        return True

    def agrees_with_matches(self, i: int, r: np.ndarray, t: np.ndarray) -> bool:
        """A place found from only a few points must also fit photo i's matches with the placed photos: each match has to
        lie near the line where the other photo says it must be (epipolar distance)."""
        d = []
        for j in self.registered():
            pairs = self._shared(i, j)
            if not pairs:
                continue
            a, b = (np.column_stack([self.norm_obs(np.array(o)), np.ones(len(pairs))]) for o in zip(*pairs))
            rel = self.R[j] @ r.T
            line = np.cross(self.T[j] - rel @ t, a @ rel.T)
            d.append(np.abs(np.sum(line * b, 1)) / (np.hypot(line[:, 0], line[:, 1]) + 1e-12) * self.ks[j][0, 0])
        d = np.concatenate(d) if d else np.zeros(0)
        return len(d) >= MIN_INLIERS and float(np.median(d)) < self.pnp_px

    def agrees_with_compass(self, i: int, r: np.ndarray, tol: float = 25.0) -> bool:
        """A look-alike side (a printed box) can place a photo facing the wrong way. The phone's sensors say where every
        photo looked: turn that picture onto the photos placed so far, and see if photo i looks the way it should.
        Photos without sensors, or looking straight down (no clear direction), are not checked."""
        clear = [j for j in range(self.n_img) if self.sensors[j] is not None and self.sensors[j][1] <= 75]
        placed = [j for j in clear if self.R[j] is not None]
        if i not in clear or not placed:
            return True
        turn = self._turn_to_sensors(placed)
        off = [float(np.degrees(np.arccos(np.clip(v[0] @ turn @ axis, -1, 1)))) for v, axis in zip(self._views([i]), (r[2], r[0]))]
        ok = off[0] <= tol and off[1] <= 60  # the right-hand side too (looser: phones get tilted): from high up a quarter turn hardly moves the view
        if not ok:
            log.info("photo %d rejected: it looks %.0f deg away from where the phone's sensors say (sideways %.0f)", i, *off)
        return ok

    # -- bundle adjustment
    def bundle_adjust(self, max_nfev: int = 40, drop_px: float = 4.0, ftol: float = 1e-4) -> float:
        """Move all cameras and points together until they fit the photos best (Levenberg-Marquardt).

        max_nfev: most steps; drop_px: observations further off than this are left out from then on; ftol: stop when a step gains less than this share.
        Returns the remaining error in pixels, nan with too little to go on."""
        reg = self.registered()
        cam_index = {c: k for k, c in enumerate(reg)}
        o = np.flatnonzero(self.obs_ok & ~np.isnan(self.points[self.t["obs_track"], 0]) &
                           np.isin(self.t["obs_img"], reg))
        if len(o) < 20:
            return float("nan")
        tr_used, tr_idx = np.unique(self.t["obs_track"][o], return_inverse=True)
        cam_of = np.array([cam_index[c] for c in self.t["obs_img"][o]])
        xy, pts, per_px = self.t["obs_xy"][o], self.points[tr_used], np.ones((len(o), 1))
        boxed = [c for c in reg if self.boxes[c] is not None]
        if self.anchored and len(boxed) >= 3:  # joined parts are weakly linked: the boxes' middles, showing one spot give or take 10 %, hold them
            b = np.array([self.boxes[c] for c in boxed], float)
            tr_idx, cam_of = np.r_[tr_idx, np.full(len(b), len(pts))], np.r_[cam_of, [cam_index[c] for c in boxed]]
            xy, pts, per_px = np.vstack([xy, b[:, :2] + b[:, 2:] / 2]), np.vstack([pts, self._aim()[0]]), np.vstack([per_px, 10 / b[:, 3:]])
        n_cam, n_pt = len(reg), len(pts)
        k = np.array([self.ks[c] for c in reg])[cam_of]
        f0, cxy = np.stack([k[:, 0, 0], k[:, 1, 1]], 1) * per_px, k[:, :2, 2] * per_px
        xy = xy * per_px
        rs, ts, fs = np.array([self.R[c] for c in reg]), np.array([self.T[c] for c in reg]), 1.0
        m, nf = len(xy), int(self.refine_focal)
        n_par = 6 * (n_cam - 1) + nf  # the first camera stays where it is; the points are solved for separately (Schur complement)
        rows = np.arange(2 * m).reshape(m, 2, 1)
        moves = cam_of > 0
        cam_col = 6 * (cam_of[moves] - 1)[:, None, None] + np.arange(6)
        pt_col = 3 * tr_idx[:, None, None] + np.arange(3)

        def errors(rs, ts, pts, fs, jac=False):
            return residuals(rs[cam_of], ts[cam_of], pts[tr_idx], fs * f0, cxy, xy, jac)

        def cost(res):  # Huber: squared up to 2 px, straight beyond, so a wrong match can't pull a camera away
            a = np.abs(res)
            return float(np.where((a <= 2) | plain, a * a, 4 * a - 4)[use].sum()) / 2

        use, plain = np.ones(m, bool), False
        damp, best, fresh = 1e-4, cost(errors(rs, ts, pts, fs)), True
        for _ in range(max_nfev):  # Levenberg-Marquardt
            if fresh:
                res, jw, jt, jx, jf = errors(rs, ts, pts, fs, True)
                w = (use[:, None] * (1.0 if plain else np.sqrt(np.minimum(1, 2 / np.maximum(np.abs(res), 1e-12)))) * np.ones((1, 2)))[..., None]
                jc = np.concatenate([jw, jt], 2) * w
                val, row, col = [jc[moves].ravel()], [np.broadcast_to(rows[moves], (len(cam_col), 2, 6)).ravel()], [np.broadcast_to(cam_col, (len(cam_col), 2, 6)).ravel()]
                if nf:
                    val, row, col = [*val, (jf * w[..., 0] / fs).ravel()], [*row, rows.ravel()], [*col, np.full(2 * m, n_par - 1)]
                jc = csr_matrix((np.concatenate(val), (np.concatenate(row), np.concatenate(col))), shape=(2 * m, n_par))
                jp = csr_matrix(((jx * w).ravel(), (np.broadcast_to(rows, (m, 2, 3)).ravel(), np.broadcast_to(pt_col, (m, 2, 3)).ravel())), shape=(2 * m, 3 * n_pt))
                e = (res * w[..., 0]).ravel()
                u, cross, gc, gp = (jc.T @ jc).toarray(), (jc.T @ jp).tocsr(), jc.T @ e, jp.T @ e
                bb = np.einsum("mki,mkj->mij", jx * w, jx * w).reshape(m, 9)
                v = np.stack([np.bincount(tr_idx, bb[:, c], n_pt) for c in range(9)], 1).reshape(n_pt, 3, 3)
            eye = np.arange(3)
            vd, ud = v.copy(), u.copy()
            vd[:, eye, eye] = vd[:, eye, eye] * (1 + damp) + 1e-12
            ud[np.diag_indices(n_par)] = ud.diagonal() * (1 + damp) + 1e-12
            try:
                vi = bsr_matrix((np.linalg.inv(vd), np.arange(n_pt), np.arange(n_pt + 1)), shape=(3 * n_pt, 3 * n_pt)).tocsr()
                y = cross @ vi
                dc = solve(ud - (y @ cross.T).toarray(), y @ gp - gc, assume_a="pos", check_finite=False)
            except np.linalg.LinAlgError:
                damp, fresh = damp * 10, False
                continue
            dp = -(vi @ (gp + cross.T @ dc))
            step = np.vstack([np.zeros(6), dc[: 6 * (n_cam - 1)].reshape(-1, 6)])
            turn = np.array([cv2.Rodrigues(d)[0] for d in step[:, :3]])
            new = turn @ rs, ts + step[:, 3:], pts + dp.reshape(-1, 3), fs + (dc[-1] if nf else 0.0)
            c_new = cost(errors(*new))
            fresh = c_new < best  # worse (or nan): stay here and take a shorter step
            if fresh:
                gain = (best - c_new) / best
                (rs, ts, pts, fs), best, damp = new, c_new, max(damp / 5, 1e-8)
                if not plain and gain < 0.03:  # nearly there: plain least squares without the wrong matches, 10x fewer steps
                    good = np.hypot(*errors(rs, ts, pts, fs).T) <= drop_px
                    good &= np.bincount(tr_idx[good], minlength=n_pt)[tr_idx] >= 2
                    if np.bincount(cam_of[good], minlength=n_cam).min() >= FEW:  # every photo is still held in place
                        plain, use = True, good
                        best = cost(errors(rs, ts, pts, fs))
                elif gain < ftol:
                    break
            else:
                damp *= 5
                if damp > 1e8:
                    break
        err = np.hypot(*errors(rs, ts, pts, fs).T)[: len(o)]
        for c, r, t in zip(reg, rs, ts):
            self.R[c], self.T[c] = r, t
        self.points[tr_used] = pts[: len(tr_used)]
        if nf:
            for k in self.ks:
                k[0, 0] *= fs
                k[1, 1] *= fs
        self.obs_ok[o[err > drop_px]] = False
        # points left with fewer than 2 good observations are removed
        good_counts = np.bincount(self.t["obs_track"][self.obs_ok & np.isin(self.t["obs_img"], reg)], minlength=self.t["n_tracks"])
        self.points[good_counts < 2] = np.nan
        return float(np.sqrt(np.mean(err[err <= drop_px] ** 2))) if np.any(err <= drop_px) else float("nan")

    def run(self, matches, progress=None) -> float:
        """Solve everything: the first part, the photos left over, then the fine adjustment. Returns the error in pixels."""
        first_ks = [k.copy() for k in self.ks]
        self.solve(matches, progress)
        self.join_rest(matches, first_ks, progress)
        self.bundle_adjust(max_nfev=100, ftol=1e-5)
        return self.bundle_adjust(max_nfev=30, drop_px=2.0)  # final pass keeps only observations within 2 px

    def solve(self, matches, progress=None) -> None:
        """Build one connected part: a pair to start from, then photo by photo. Photos that ended up against the compass are taken out and tried again."""
        self.initialise(matches)
        self.bundle_adjust()
        self.grow(progress)
        for again in (True, False):
            self.triangulate_new()
            self.bundle_adjust(max_nfev=100, ftol=1e-5)
            wrong = [i for i in self.registered() if not self.agrees_with_compass(i, self.R[i], 15)]  # pulled away by
            # look-alike matches; stricter now: in real scans the right ones end up within 11 degrees, the wrong one was 23 off
            for i in wrong:
                self.R[i] = self.T[i] = None
                self.obs_ok[self.by_img[i]] = True
            if wrong:
                self.bundle_adjust()
            # photos turned down while the solve was still rough get another chance now
            if not again or not self.grow(progress):
                break

    # -- photos on the other side of a gap
    def join_rest(self, matches, first_ks, progress=None) -> None:
        """Photos left over because too few points reach across a gap: solve them on their own, then join all parts to the largest."""
        parts, left = [], set(range(self.n_img)) - set(self.registered())
        own_focal = self.refine_focal and len(self.registered()) < 8  # else what the first part found out, a small one can't
        while len(left) >= 3:
            part = Reconstruction(self.t, first_ks if own_focal else self.ks, self.sizes, own_focal, self.sensors, self.pnp_px, self.pnp_iters, self.boxes)
            part.obs_ok = np.isin(self.t["obs_img"], list(left))
            try:
                part.solve({k: m for k, m in matches.items() if k[0] in left and k[1] in left})
            except UserError:  # nothing more fits together
                break
            left -= set(part.registered())
            if len(part.registered()) >= 3:
                parts.append(part)
        largest = max(parts, key=lambda p: len(p.registered()), default=self)
        if len(largest.registered()) > len(self.registered()):
            self._swap(largest)
        parts.sort(key=lambda p: -len(p.registered()))
        more = bool(parts)
        while more:  # a part may only reach the largest by way of another one
            joined = [p for p in parts if self._join(p, matches)]
            parts = [p for p in parts if p not in joined]
            more = bool(self.grow(progress) + len(joined)) and bool(parts)
        self.apart = [g for p in parts if len(g := [i for i in p.registered() if self.R[i] is None]) >= 3]
        for g in self.apart:
            log.info("photos %s fit together, but could not be joined to the others", g)

    def _swap(self, part: Reconstruction) -> None:
        """Exchange the solved cameras and points with those of another part, to go on with the larger one."""
        its_photos = np.isin(self.t["obs_img"], part.registered())
        self.obs_ok, part.obs_ok = part.obs_ok | ~its_photos, self.obs_ok  # what a part has thrown out counts only for its own photos
        for name in ("R", "T", "points", "ks"):
            mine, its = getattr(self, name), getattr(part, name)
            setattr(self, name, its)
            setattr(part, name, mine)

    def _views(self, js: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Looking and right-hand directions of photos js, by the phone's sensors."""
        return _sensor_axes(*np.array([self.sensors[j] for j in js], float).T)

    def _to_sensors(self) -> np.ndarray | None:
        """The turn that lines the solved cameras up with the phone's sensors; None without usable ones."""
        js = [j for j in self.registered() if self.sensors[j] is not None and self.sensors[j][1] <= 75]
        return self._turn_to_sensors(js) if js else None

    def _turn_to_sensors(self, js: list[int]) -> np.ndarray:
        """Turn from the solved directions of photos js to those of the phone's sensors (Kabsch)."""
        look, right = self._views(js)
        rs = np.array([self.R[j] for j in js])
        u, _, vt = np.linalg.svd(look.T @ rs[:, 2] + 0.3 * right.T @ rs[:, 0])
        return u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt

    def _meet(self, imgs: list[int], xy: np.ndarray) -> np.ndarray:
        """The spot where the lines of sight through xy (one per photo) come closest together; wrong ones count less and less."""
        look = np.array([_normalise(p[None], self.ks[i])[0] for i, p in zip(imgs, xy)])
        d = np.einsum("nji,nj->ni", np.array([self.R[i] for i in imgs]), np.column_stack([look, np.ones(len(imgs))]))
        d /= np.linalg.norm(d, axis=1)[:, None]
        c = np.array([_center(self.R[i], self.T[i]) for i in imgs])
        side, w = np.eye(3) - d[:, :, None] * d[:, None, :], np.ones(len(imgs))
        for _ in range(20):
            spot = np.linalg.lstsq(np.einsum("n,nij->ij", w, side), np.einsum("n,nij,nj->i", w, side, c), rcond=None)[0]
            w = 1 / np.maximum(np.linalg.norm(np.einsum("nij,nj->ni", side, spot - c), axis=1), 0.02 * np.median(np.linalg.norm(c - spot, axis=1)))
        return spot

    def _aim(self) -> tuple[np.ndarray, float, float]:
        """The spot all placed photos show the item at, how high the item is there, and how well that spot is known (share of the
        height). From the tracker's boxes, else from where the cameras point, with their usual distance as the height."""
        reg = self.registered()
        boxed = [i for i in reg if self.boxes[i] is not None]
        if len(boxed) < 3:
            spot = self._meet(reg, np.array([self.ks[i][:2, 2] for i in reg]))
            return spot, float(np.median([np.linalg.norm(_center(self.R[i], self.T[i]) - spot) for i in reg])), 0.05
        b = np.array([self.boxes[i] for i in boxed], float)
        spot = self._meet(boxed, b[:, :2] + b[:, 2:] / 2)
        return spot, float(np.median([self.boxes[i][3] * (self.R[i][2] @ spot + self.T[i][2]) / self.ks[i][1, 1] for i in boxed])), 0.1

    def _shows_item_at(self, spot: np.ndarray, imgs: list[int]) -> bool:
        """Do most of the photos imgs have their box around this spot?"""
        off = []
        for i in imgs:
            if self.boxes[i] is not None:
                x, y, w, h = self.boxes[i]
                p = self.ks[i] @ (self.R[i] @ spot + self.T[i])
                off.append(max(abs(p[0] / p[2] - x - w / 2) / w, abs(p[1] / p[2] - y - h / 2) / h) if p[2] > 0 else 1.0)
        return not off or float(np.median(off)) < 0.25

    def _join(self, part: Reconstruction, matches) -> bool:
        """Bring another solved part into this one: its turn from the sensors and the matches across the gap, its place and size from
        those matches (each says: the two lines of sight meet) and from both looking at the same item. Kept only if the matches
        then really meet; otherwise nothing changes."""
        a_turn, b_turn = self._to_sensors(), part._to_sensors()
        if a_turn is None or b_turn is None:
            return False
        across = [(i, j, m) if self.R[i] is not None and part.R[j] is not None else (j, i, m[:, ::-1]) for (i, j), m in matches.items()
                  if (self.R[i] is not None and part.R[j] is not None) or (self.R[j] is not None and part.R[i] is not None)]
        q = a_turn.T @ b_turn
        ways, rays = [], []
        for i, j, m in across:
            x, y = (_normalise(self.t["feat_xy"][k][m[:, c]], ks[k]) for c, (k, ks) in enumerate(((i, self.ks), (j, part.ks))))
            try:
                e, mask = cv2.findEssentialMat(x, y, np.eye(3), ROBUST, 0.999, 2 / self.ks[i][0, 0])
                n, r = cv2.recoverPose(e[:3], x, y, np.eye(3), mask=mask)[:2]
            except (cv2.error, TypeError):  # degenerate, or no motion found
                continue
            if n < FEW:
                continue
            way = self.R[i].T @ r.T @ part.R[j]
            if np.trace(way.T @ q) > 1 + 2 * np.cos(np.radians(15)):
                ways.append(len(m) * way)
                rays.append((i, j, x, y))
        if not ways:
            return False
        u, _, vt = np.linalg.svd(sum(ways))
        q = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
        (spot, size, known), (its_spot, its_size, _) = self._aim(), part._aim()
        far = float(np.median([np.linalg.norm(_center(self.R[i], self.T[i]) - spot) for i in self.registered()]))
        rows, rhs = [], []
        for i, j, x, y in rays:
            to = [np.column_stack([v, np.ones(len(v))]) @ rot for v, rot in ((x, self.R[i]), (y, part.R[j] @ q.T))]
            n = np.cross(*(v / np.linalg.norm(v, axis=1)[:, None] for v in to)) * self.ks[i][0, 0] / far  # about pixels
            rows.append(np.column_stack([n @ q @ _center(part.R[j], part.T[j]), n]))
            rhs.append(n @ _center(self.R[i], self.T[i]))
        n_seen = sum(map(len, rows))
        near = 1 / (known * size)  # both parts show the same item, at one place and in one size (within 15 %)
        rows += [near * np.column_stack([q @ its_spot, np.eye(3)]), [[its_size / size / 0.15, 0, 0, 0]]]
        rhs += [near * spot, [1 / 0.15]]
        rows, rhs, w = np.vstack(rows), np.concatenate(rhs), 1.0
        for _ in range(30):  # a wrong match counts less and less
            sol = np.linalg.lstsq(rows * np.sqrt(w)[:, None] if np.ndim(w) else rows, rhs * np.sqrt(w), rcond=None)[0]
            w = 1 / np.maximum(np.abs(rows @ sol - rhs), 1)
            w[n_seen:] = 1
        if sol[0] <= 0:
            return False
        here = self.registered()
        was, self.anchored = self.anchored, True
        before = list(self.R), list(self.T), self.points.copy(), self.obs_ok.copy(), [k.copy() for k in self.ks]
        group = part.registered()
        part.transform(float(sol[0]), q, sol[1:])
        for i in group:
            self.R[i], self.T[i] = part.R[i], part.T[i]
            self.obs_ok[self.by_img[i]] = part.obs_ok[self.by_img[i]]
        fresh = np.isnan(self.points[:, 0])
        self.points[fresh] = part.points[fresh]
        for px in (40.0, 10.0, 4.0):  # the first guess is a few percent off
            self.triangulate_new(max_err_px=px)
            self.bundle_adjust(max_nfev=60, drop_px=px)
        ok = self.obs_ok & ~np.isnan(self.points[self.t["obs_track"], 0])
        in_part = np.isin(self.t["obs_img"], group)
        both = np.zeros((2, self.t["n_tracks"]), bool)
        for side, sel in zip(both, (in_part, ~in_part & np.isin(self.t["obs_img"], here))):
            side[self.t["obs_track"][ok & sel]] = True
        met, total = int((both[0] & both[1]).sum()), sum(len(m) for *_, m in across)
        if (met >= max(12, 0.3 * total) and all(self.agrees_with_compass(i, self.R[i], 15) for i in group)
                and self._shows_item_at(self._aim()[0], group) and self._shows_item_at(self._aim()[0], here)):
            return True
        self.R, self.T, self.points, self.obs_ok, self.ks = before
        self.anchored = was
        return False

    def grow(self, progress=None) -> int:
        """Place every photo that can be placed, best first; returns how many were."""
        start = last_ba = len(self.registered())
        failed: dict[int, int] = {}  # photo -> how many placed points it saw then; tried again once it sees clearly more
        while True:
            cands = [c for c in self.candidates() if c[0] >= max(FEW, 1.2 * failed.get(c[1], 0))]
            if not cands:
                break
            n = len(self.registered())
            if cands[0][0] < 25 and last_ba < n:  # few points left to go by: make them as good as they get first
                self.bundle_adjust()
                self.triangulate_new()
                last_ba = n
                continue
            with power.Chunk(progress):
                seen, i = cands[0]
                if self.register(i):
                    self.triangulate_new([i])
                    if n + 1 >= last_ba * 1.25 or n + 1 - last_ba >= 8:
                        self.bundle_adjust()
                        self.triangulate_new()
                        last_ba = n + 1
                else:
                    failed[i] = seen
            if progress:
                progress.update(90 * len(self.registered()) / self.n_img)
        return len(self.registered()) - start

    # -- outputs
    def transform(self, s: float, r: np.ndarray, t: np.ndarray) -> None:
        """Move the whole reconstruction into another frame: X' = s R X + t."""
        ok = ~np.isnan(self.points[:, 0])
        self.points[ok] = s * self.points[ok] @ r.T + t
        for i in self.registered():
            rc, tc = self.R[i], self.T[i]
            self.R[i] = rc @ r.T
            self.T[i] = s * tc - rc @ r.T @ t

    def mat_points(self) -> dict[int, np.ndarray]:
        """The solved mat corners, by their number on the mat."""
        tm = self.t["track_mat"]
        return {int(tm[k]): self.points[k] for k in np.flatnonzero(tm >= 0) if not np.isnan(self.points[k, 0])}

    def observations(self) -> tuple[np.ndarray, np.ndarray]:
        """(point, photo) of every good observation; point indexes points[~isnan] (the order main.py saves them in)."""
        valid = ~np.isnan(self.points[:, 0])
        new_id = np.cumsum(valid) - 1
        reg = np.array([r is not None for r in self.R])
        o = np.flatnonzero(self.obs_ok & valid[self.t["obs_track"]] & reg[self.t["obs_img"]])
        return new_id[self.t["obs_track"][o]], self.t["obs_img"][o]

    def reprojection_error(self) -> float:
        """How far the points land from where the photos show them, in pixels (root mean square)."""
        errs = []
        for i in self.registered():
            o = self.by_img[i]
            o = o[self.obs_ok[o] & ~np.isnan(self.points[self.t["obs_track"][o], 0])]
            if len(o) == 0:
                continue
            pc = self.points[self.t["obs_track"][o]] @ self.R[i].T + self.T[i]
            uv = pc[:, :2] / pc[:, 2:] * np.diag(self.ks[i])[:2] + self.ks[i][:2, 2]
            errs.append(np.linalg.norm(uv - self.t["obs_xy"][o], axis=1))
        return float(np.sqrt(np.mean(np.concatenate(errs) ** 2))) if errs else float("nan")


def up_frame(rec: Reconstruction) -> tuple[np.ndarray, np.ndarray]:
    """No mat: Z = up, X = average camera 'right'. People hold a camera level however steeply it looks down, so up is square to the 'right' of all
    photos. Their own 'up' leans towards a side without photos (15 degrees for a dish seen from above); it only decides what the others leave open."""
    reg = rec.registered()
    right, down = np.array([rec.R[i][:2] for i in reg]).transpose(1, 0, 2)  # camera y points down in the image
    z = np.linalg.solve(right.T @ right / len(reg) + 0.03 * np.eye(3), -down.mean(axis=0))
    z /= np.linalg.norm(z)
    x = right.mean(axis=0)
    x -= z * (x @ z)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z]), np.zeros(3)


def floor_frame(points: np.ndarray, min_share: float = 0.15) -> tuple[np.ndarray, np.ndarray, float] | None:
    """No mat: the table under the item is usually the biggest level, flat patch of points (call after up_frame).
    Returns (R, t, tol) putting it at Z = 0 with Z up, or None (plain table: no points on it)."""
    p = points[~np.isnan(points[:, 0])]
    if len(p) < 100:
        return None
    size = float(np.median(np.linalg.norm(p - np.median(p, axis=0), axis=1)))
    # a sagging cloth or magazine is no plane: look again less strictly, but then most points must be above it, or at least the item (not a lid)
    return _level_plane(p, 0.01 * size, min_share, 1.0) or _level_plane(p, 0.03 * size, min_share, 0.25)


def _level_plane(p: np.ndarray, tol: float, min_share: float, max_below: float) -> tuple[np.ndarray, np.ndarray, float] | None:
    """The largest level flat layer of points p with the item on it, as (R, t, tol) that puts it at Z = 0; None when there is none.

    tol: how thick the layer may be; min_share: share of the points it must hold; max_below: share that may lie below it."""
    rng = np.random.default_rng(0)
    best, best_n = None, 0
    for _ in range(400):  # RANSAC over level planes only (up_frame is already roughly level)
        a, b, c = p[rng.choice(len(p), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn == 0 or abs(n[2]) / nn < np.cos(np.radians(30)):
            continue
        inl = np.abs((p - a) @ (n / nn)) < tol
        if inl.sum() > best_n:
            best, best_n = inl, int(inl.sum())
    if best is None or best_n < min_share * len(p):
        return None
    q = p[best]
    c = q.mean(axis=0)
    n = np.linalg.svd(q - c, full_matrices=False)[2][2]  # the 3x3 part only: the full U would be (points x points)
    n = n if n[2] > 0 else -n
    height = (p - c) @ n
    if np.mean(height < -tol) > max_below and np.mean(height > tol) < 0.1:  # a cloth may hang down all round, but then the item stands on it
        return None
    # hardly anything is right below a table (30 real ones: up to 0.66 of what is on it, a salad: 1.28): else this is a layer inside the item, a heap of food
    if np.sum((height < -2 * tol) & (height > -12 * tol)) > 0.8 * best_n:
        return None
    above = p[height > tol] @ (np.eye(3) - np.outer(n, n))
    if len(above) >= 50:  # a table reaches out from under the item; a level patch inside it is its own (the bottom of a bowl)
        out = lambda x: np.median(np.linalg.norm(x - np.median(above, axis=0), axis=1))  # noqa: E731
        if out(q @ (np.eye(3) - np.outer(n, n))) < out(above):
            return None
    x = np.array([1.0, 0, 0]) - n * n[0]  # keep X close to the old X
    x /= np.linalg.norm(x)
    r = np.stack([x, np.cross(n, x), n])
    return r, -r @ c, tol

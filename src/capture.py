"""Live capture: guided 3-step scan (or calibration) from a phone or webcam.

Frames are checked in memory and thrown away; only auto-saved keyframes are written (original JPEG bytes when the
phone sent them), with their measurements in frames.json. No video is ever recorded.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import calibrate
import ingest
import mat
import track
from util import UserError, atomic_write_bytes, read_json

log = logging.getLogger(__name__)
STEPS = {
    1: {"name": "Overall shape", "bins": 36, "hint": "Walk around the item at arm's length (50–70 cm)", "orient": "portrait"},
    2: {"name": "Detail", "bins": 36, "hint": "Move closer: the item should nearly fill the frame", "orient": "landscape"},
    3: {"name": "Top", "bins": 8, "hint": "Raise the camera halfway up and go around, then again from above", "orient": "landscape"},
}
# phone only: upright for the far ring (the whole item and the mat fit), sideways for the near rings (more pixels on the item)
TURN = {"portrait": "Hold the phone upright (portrait)", "landscape": "Turn the phone sideways (landscape)"}
MIN_HEADING_STEP = 8.0
FILL_STEP = 4.0  # a part of the ring that is still empty takes a photo this close to its neighbours: else it could stay empty for ever
RING_DONE = {1: 32, 2: 32, 3: 7}  # bins needed before moving on (~90%)
TOP_FROM = 50  # degrees above level: from here up a photo counts for the top ring
LINKS, LINK_STEP = 6, 40.0  # step 3 first takes this many photos from halfway up (track.LINK_FROM to TOP_FROM), this far apart: matching
# can't bridge the jump from step 2 (~20 degrees) to the top, so without them all the photos from above were lost
CAL_INTERVAL = 0.5  # seconds between calibration checks (mat detection on a full frame)
LOCK_INTERVAL = 0.25  # seconds between looks for the item in the frame while a photo is due (each look ~0.2 s of GrabCut)
CHECK_EVERY = 1.0  # seconds between looks while no photo is due (keeps the message current at little CPU cost)
SAME_SPOT = 25.0  # degrees walked since the item was last recognised: it is still the same one, however different a plain or shiny side looks
SAY_WHY_AFTER = 4.0  # seconds without a photo until the screen says why
MIN_PHOTOS = 20  # fewer can't show an item from all round: no build is offered
OLD_VIEWS = 36  # earlier photos that a new view is compared with, to find out where on the ring it is
CLOSER = "Move closer: the item should fill the white frame"
RELOCK_ANY_AFTER = 5.0  # not seen this long: accept whatever item is in the frame again (it may show an unseen side)


def _ang(a: float, b: float) -> float:
    """Degrees between two compass directions, 0 to 180."""
    return abs((a - b + 180) % 360 - 180)


class CaptureSession:
    """One live session. process() is called per frame (any thread); it returns the state shown on phone/PC."""

    def __init__(self, scan_dir: Path | None, source: str, mode: str = "scan", square_mm: float = mat.SQUARE_MM, profile_name: str = "",
                 diagnostics: bool = False):
        self.dir, self.source, self.mode = scan_dir, source, mode
        self.lock = threading.Lock()
        self.board = mat.make_board(square_mm)
        self.guide = track.Guide()
        self.step, self.paused, self.finished = 1, False, False
        self.bins = {s: [False] * STEPS[s]["bins"] for s in STEPS}
        self.top_shot = False
        self.links: list[float] = []  # headings of the photos from halfway up (step 3)
        self.saved: list[dict] = ingest.load_frames_meta(scan_dir) if scan_dir else []
        self.step_headings: dict[int, list[float]] = {1: [], 2: [], 3: []}
        self.last_saved_frame = None
        self.last_photo = 0.0  # when the last photo was taken
        self.refused: dict[str, set] = {}  # why photos were not taken -> the directions (step, part of the ring) they were due in
        self.heading_offset = None  # mat heading - compass, so compass headings line up with the mat when it is hidden
        self.zero = None  # which compass start the headings count from (new after the phone's page is reloaded)
        self.est_heading = 0.0  # webcam without mat: accumulated from image motion
        self.camera_label, self.size = "", None
        self.last_frame, self.state = None, {"message": "Point the camera so the item sits inside the frame", "level": "amber"}
        self.square_mm = square_mm
        self.collector = calibrate.Collector(square_mm) if mode == "calibrate" else None
        self.calib_result, self.calib_skipped, self.profile_name = None, False, profile_name
        self._last_cal = 0.0
        self.flash_until = 0.0
        self.camera_changed = False
        self.gallery: list = []  # ORB descriptors of the item from the lock and every saved photo (recognise it again)
        self.lock_prev, self._last_lock, self.lost_since, self.frame_size = None, 0.0, None, None
        self.item = None  # last look inside the fixed frame: (box, why, features); box None = not there
        self.sure = True  # the last two looks said the same
        self.seen_at = None  # heading at which the item was last recognised
        self.seen = None  # features from the last look that recognised the item (its look changes as you walk around)
        self.diag_dir, self._diag_snap = (scan_dir / "diagnostics") if diagnostics and scan_dir else None, 0.0
        if self.diag_dir:
            self.diag_dir.mkdir(exist_ok=True)
        self.old_views = None  # features of earlier photos, being read: where is the ring, seen from the phone's new compass start?
        self.line_up_tries = 0
        unusable = set((read_json(scan_dir / "cache" / "check.json", {}) or {}).get("unplaced", [])) if scan_dir else set()
        for f in self.saved:  # adding photos to an existing scan: pre-fill its coverage ring, but for photos the build could not use
            if f.get("step") in STEPS and f.get("heading") is not None and f["file"] not in unusable:
                self._fill(f["step"], f["heading"], f.get("elevation"))
        if self.saved:
            self._read_old_views()

    # ---------------------------------------------------------- controls

    def set_camera(self, label: str, width: int, height: int) -> None:
        """The phone or webcam says which camera it uses. Another one than before pauses the scan; a new one is calibrated first."""
        if self.camera_label and (label != self.camera_label or (width, height) not in (self.size, self.size[::-1])):  # turning is fine
            self.camera_changed, self.paused = True, True
            self.state = {"message": "Camera changed, tap to resume", "level": "red"}
        self.camera_label, self.size = label, (width, height)
        self._save_camera()
        if self.mode == "scan" and self.collector is None and not self.calib_result and not self.calib_skipped and not self._profile():
            self.collector = calibrate.Collector(self.square_mm)  # new camera: calibrate first, on the same connection

    def _profile(self) -> dict | None:
        """The saved calibration of this camera, or None."""
        return next((p for p in calibrate.list_profiles() if p.get("label") == self.camera_label), None)

    def _save_camera(self) -> None:
        """Note the camera and its profile in scan.json, for the build."""
        if self.dir and self.mode == "scan" and self.camera_label:
            meta = ingest.load_scan(self.dir)
            prof = self._profile()
            meta["camera"].update({"label": self.camera_label, "width": self.size[0], "height": self.size[1], "profile": prof["name"] if prof else None})
            ingest.save_scan(self.dir, meta)

    def skip_calibration(self) -> None:
        """Scan without calibrating; sizes are estimated then."""
        if self.mode == "scan":  # a calibrate-only session has nothing else to do
            self.collector, self.calib_skipped = None, True

    def finish_calibration(self) -> dict:
        """Calibrate from the views so far and save the profile (runs on its own at CALIB_VIEWS). Raises UserError."""
        if self.calib_result is None:
            name = self.profile_name or self.camera_label or "camera"
            self.calib_result = self.collector.finish(name, label=self.camera_label or name)
            self.collector = None
            self._save_camera()  # the scan now points at the new profile
        return self.calib_result

    def pause(self, on: bool = True) -> None:
        """Pause or resume. Resuming also accepts a changed camera."""
        self.paused = on
        if not on:
            self.camera_changed = False

    def next_step(self) -> None:
        """On to the next of the three steps; after the last one the scan is finished."""
        with self.lock:
            if self.step < 3:
                self.step += 1
            else:
                self.finished = True

    def incomplete_steps(self) -> list[int]:
        """The steps whose ring still has too many gaps."""
        return [s for s in STEPS if sum(self.bins[s]) < RING_DONE[s]]

    # ---------------------------------------------------------- per frame

    def _K(self, w: int, h: int) -> np.ndarray:
        """The camera matrix for a picture of w x h pixels: from the profile, else a usual phone's."""
        prof = self._profile()
        if prof and (kd := calibrate.K_for_size(prof, w, h)):
            return kd[0]
        return calibrate.guess_K(w, h)

    def _mat_hint(self, frame, pose):
        """Mask of the visible mat, which is surely not the item; None when the mat is not seen."""
        if not pose:
            return None
        import mesh  # the visible mat is background: helps on the busy black-and-white squares

        return mesh.mat_background(frame, pose["r"], pose["t"], pose["k"], self.square_mm)

    def _lock_item(self, frame, now) -> dict:
        """First shot: find the item in the fixed frame by itself; lock when two looks in a row agree."""
        prefix = "Camera calibrated ✓ · " if self.calib_result else ""
        if now - self._last_lock < LOCK_INTERVAL:
            return self._state(self.state.get("message", ""), self.state.get("level", "amber"))
        self._last_lock = now
        h, w = frame.shape[:2]
        _, pose = self._mat_pose(frame)
        box, why = track.find_item(frame, track.guide_rect(w, h, self.step), self._mat_hint(frame, pose))
        prev, self.lock_prev = self.lock_prev, box
        if box is None:
            return self._state(prefix + why, "amber")
        if prev is None or track.iou(prev, box) < 0.6:
            return self._state(prefix + "Hold still: finding the item…", "amber", item=box)
        feats = track.item_features(frame, box)
        self.gallery, self.item, self.lost_since = [feats], (box, "", feats), None
        self.flash_until, self.last_photo = now + 0.3, now
        return self._state("Item locked ✓ · walk slowly around it", "green", item=box)

    def _look(self, frame, pose, now, heading=None) -> tuple:
        """A fresh look inside the fixed frame (nothing is followed from frame to frame, so nothing drifts):
        (box, why, features) when the locked item sits there whole (why = "" when it is also big enough for a photo),
        else (None, why, None)."""
        h, w = frame.shape[:2]
        box, why = track.find_item(frame, track.guide_rect(w, h, self.step), self._mat_hint(frame, pose))
        if box is None:
            return None, why, None
        feats = track.item_features(frame, box)
        known = [g for g in [*self.gallery, self.seen] if g is not None]
        any_item = not known or (self.lost_since is not None and now - self.lost_since >= RELOCK_ANY_AFTER)  # may be an unseen side
        near = heading is not None and self.seen_at is not None and _ang(heading, self.seen_at) < SAME_SPOT
        if not (near or track.same_item(feats, known) or self._at_mat_centre(box, pose)):
            if not any_item:
                return None, "This doesn't look like the same item: point at the item again", None
            self.gallery = (self.gallery + [feats])[-12:]  # accepted as a side not seen yet: recognise it from now on
        self.seen, self.seen_at = feats, heading
        if max(box[2] / w, box[3] / h) < (0.18 if self.step == 1 and pose else track.MIN_FILL[self.step]):
            return box, CLOSER, feats
        return box, "", feats

    @staticmethod
    def _at_mat_centre(box, pose) -> bool:
        """Is the middle of the mat inside this box (with 10 % room)?"""
        if not pose:
            return False
        uv, _ = cv2.projectPoints(np.zeros((1, 3)), cv2.Rodrigues(pose["r"])[0], pose["t"], pose["k"], None)
        u, v = uv.ravel()
        x, y, bw, bh = box
        return x - 0.1 * bw <= u <= x + 1.1 * bw and y - 0.1 * bh <= v <= y + 1.1 * bh

    def _mat_pose(self, frame) -> tuple[int, dict | None]:
        """Detect the mat on a ~960 px copy; camera position in mat world -> heading, elevation, distance."""
        h, w = frame.shape[:2]
        s = min(1.0, 960 / max(w, h))
        small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
        ids, pts = mat.detect(small, self.board)
        if len(ids) < 6:
            return len(ids), None
        obj = mat.board_to_world(mat.corner_board_xy(ids, self.board.getSquareLength()), self.board.getSquareLength())
        k = self._K(w, h)
        ok, rvec, tvec = cv2.solvePnP(obj, pts / s, k, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return len(ids), None
        r = cv2.Rodrigues(rvec)[0]
        c = (-r.T @ tvec).ravel()
        return len(ids), {"heading": float(np.degrees(np.arctan2(c[0], -c[1])) % 360),
                          "elevation": float(np.degrees(np.arctan2(c[2], np.hypot(c[0], c[1])))), "distance": float(np.linalg.norm(c)),
                          "ids": ids.tolist(), "pts": (pts / s).round(1).tolist(), "r": r, "t": tvec.reshape(3, 1), "k": k}

    def process(self, frame: np.ndarray, jpeg: bytes | None = None, sensors: dict | None = None) -> dict:
        """Look at one live frame and take a photo when it is worth one. Thread-safe.

        frame: BGR picture; jpeg: the phone's own bytes, saved unchanged; sensors: its compass and tilt. Returns what to show (see _state)."""
        with self.lock:
            st = self._process(frame, jpeg, sensors)
            if self.diag_dir:
                self._diagnose(frame, sensors, st)
            return st

    def _diagnose(self, frame, sensors, st) -> None:
        """Troubleshooting (Settings → Save capture diagnostics, off by default): every frame's guidance as one JSON line,
        and every 2 s a small picture with the overlay, in the scan's diagnostics/ folder. Never sent anywhere."""
        now = time.time()
        h, w = frame.shape[:2]
        rec = {"t": round(now, 2), "size": [w, h], "sensors": sensors or {},
               **{k: st.get(k) for k in ("step", "message", "level", "locked", "item", "guide", "turn", "dist_mm", "saved", "paused")}}
        try:
            if now - self._diag_snap >= 2.0:
                self._diag_snap = now
                s = min(1.0, 640 / max(w, h))
                small = cv2.resize(draw_overlay(frame, st), None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                rec["picture"] = f"{int(now * 10)}.jpg"
                atomic_write_bytes(self.diag_dir / rec["picture"], cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes())
            with open(self.diag_dir / "capture_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=float) + "\n")
        except OSError:
            self.diag_dir = None  # disk full or folder gone: stop logging, never stop the capture

    def _process(self, frame: np.ndarray, jpeg: bytes | None, sensors: dict | None) -> dict:
        """The checks in their order: paused, calibrating, held the right way, item found, view known, then guidance and maybe a photo."""
        now = time.time()
        self.last_frame = frame
        if self.paused or self.finished:
            return self._state(self.state.get("message", "Paused"), self.state.get("level", "amber"))
        if self.collector is not None:
            return self._process_calibration(frame, now)
        h, w = frame.shape[:2]
        if self.frame_size and self.frame_size != (w, h):  # phone turned: look for the item afresh
            self.lock_prev, self.item = None, None
        self.frame_size = (w, h)
        want = STEPS[self.step]["orient"] if self.source == "phone" else None
        if want and (h > w) != (want == "portrait"):
            return self._state(f"{TURN[want]} for step {self.step}", "amber", turn=want)
        if not self.gallery:
            return self._lock_item(frame, now)
        n_mat, pose = self._mat_pose(frame)
        heading = elevation = None
        s_heading, s_elevation = sensor_view(sensors)
        if (zero := (sensors or {}).get("zero")) != self.zero:
            if self.zero is not None and self.saved:  # the page was reloaded: its compass counts from another direction now
                self._read_old_views()
            self.zero, self.heading_offset, self.seen_at = zero, None, None
        if pose:
            heading, elevation = pose["heading"], pose["elevation"]
            if s_heading is not None:
                self.heading_offset = (heading - s_heading) % 360  # both grow anticlockwise seen from above
        else:
            heading = None if s_heading is None else (s_heading + (self.heading_offset or 0.0)) % 360
            elevation = s_elevation
        if self.old_views is not None and (pose or s_heading is None):
            self.old_views = None  # the mat gives the direction, or nothing does
        if self.old_views is not None:
            if not self._line_up(frame, s_heading, s_elevation):
                return self._state("Hold still: finding where you left off…", "amber", item=self.item[0] if self.item else None)
            heading = (s_heading + (self.heading_offset or 0.0)) % 360
        # the frame never moves: the item has to come into it. Sharpness and light are measured on the item as last seen there
        seen = self.item[0] if self.item and self.item[0] is not None else track.guide_rect(w, h, self.step)
        g = self.guide.check(frame, seen, self.step, elevation, n_mat, now)
        self.state["dist_mm"] = round(pose["distance"]) if pose else None
        due = self._due_heading(frame, heading, elevation) if g["ok"] or heading is not None else None
        save_at = due if g["ok"] else None
        if self.item is None or now - self._last_lock >= (LOCK_INTERVAL if save_at is not None else CHECK_EVERY):
            self._last_lock = now
            before = self.item[1] if self.item else ""
            self.item = self._look(frame, pose, now, heading)
            self.sure = self.item[1] == before  # one odd look must not send anybody back or closer
            self.lost_since = None if self.item[0] is not None else (self.lost_since or now)
            box, why, feats = self.item
            if box is not None and not why and save_at is not None:  # saved only from a frame the item was just seen in
                self._save(frame, jpeg, box, save_at, elevation, pose, feats)
        if self.step == 3 and g["ok"] and elevation is not None:
            if elevation < TOP_FROM:
                g = {**g, "message": f"Go around halfway up: {len(self.links)} of {LINKS} photos" if len(self.links) < LINKS else track.TEXT["higher"], "level": "amber"}
            elif len(self.links) < LINKS and sum(self.bins[3]) >= RING_DONE[3]:
                g = {**g, "message": "Lower the camera halfway and go around again", "level": "amber"}
        ring = self.bins[self.step]
        if g["ok"] and due is None and heading is not None and self.step < 3 and not all(ring) and now - self.last_photo > SAY_WHY_AFTER:
            g = {**g, "message": "Photos from here are done: walk on to a grey part of the ring", "level": "amber"}
        if (why := self.item[1]) and (self.sure or not why.startswith("Move")):
            g = {**g, "message": why, "level": "red" if why.startswith("Point") else "amber"}
        if due is not None and (why or not g["ok"]):
            self._refuse(why or g["message"], due)
        if sum(ring) >= RING_DONE[self.step] and (self.step != 3 or elevation is None or (self.top_shot and len(self.links) >= LINKS)):
            if self.step < 3:
                self.step += 1
                self.item = None  # the frame size changes with the step
                turn = f"{TURN[STEPS[self.step]['orient']]}. " if self.source == "phone" else ""
                g = {**g, "message": f"Step {self.step}: {turn}{STEPS[self.step]['hint']}", "level": "amber"}
            else:
                self.finished = True
                g = {**g, "message": "All steps done: tap Finish", "level": "green"}
        return self._state(g["message"], g["level"], item=self.item[0] if self.item else None)

    def _read_old_views(self) -> None:
        """Read some earlier photos again, to find out how a restarted compass is turned against the old one."""
        old = sorted((f for f in self.saved if f.get("heading") is not None and (f.get("elevation") or 0) <= 60), key=lambda f: f["heading"])
        old = [old[i] for i in np.unique(np.linspace(0, len(old) - 1, min(OLD_VIEWS, len(old))).astype(int))] if len(old) >= 3 else []
        self.line_up_tries = 0
        if old and not any(f.get("mat") for f in old):
            with ThreadPoolExecutor(1) as ex:  # in the background: the picture stays live
                self.old_views = ex.submit(lambda: [(*self._view(cv2.imread(str(self.dir / "frames" / f["file"]))), f) for f in old])
                ex.shutdown(wait=False)

    def _view(self, frame) -> tuple:
        """(features, camera matrix) of a frame, made smaller."""
        import sfm

        h, w = frame.shape[:2]
        s = min(1.0, 960 / max(w, h))
        small = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
        return sfm.extract_features([small], 2000)[0], self._K(*small.shape[1::-1])

    def _line_up(self, frame, heading, elevation) -> bool:
        """The phone's compass counts from a new direction each time its page opens. Find how far that is turned against the
        photos of before, so that the ring shows the right parts as done. False: ask again with the next frame."""
        import sfm

        if not self.old_views.done():
            return False
        feats, ks, meta = map(list, zip(*self.old_views.result()))
        new, k = self._view(frame)
        meta = [*meta, {"heading": heading, "elevation": elevation or 0.0}]
        turn = sfm._compass_turn([*feats, new], [*ks, k], meta, list(range(len(feats))), [len(feats)])
        self.line_up_tries += 1
        if turn is None and self.line_up_tries < 5:
            return False
        if turn is None:  # an empty ring asks for more photos than needed; a wrongly turned one for the wrong ones
            log.info("could not tell where the earlier photos were taken: starting an empty ring")
            self.bins, self.links, self.top_shot = {s: [False] * STEPS[s]["bins"] for s in STEPS}, [], False
            self.step_headings = {s: [] for s in STEPS}
        self.heading_offset, self.old_views = -(turn or 0.0), None
        return True

    def _due_heading(self, frame, heading, elevation) -> float | None:
        """The heading to save this frame at, or None when no photo is due (too close to one already taken)."""
        if heading is None:  # webcam, no mat, no sensors: estimate turn from image motion
            if self.last_saved_frame is None:
                return 0.0
            turn = _rotation_deg(self.last_saved_frame, frame, self._K(frame.shape[1], frame.shape[0]))
            if turn is None:
                return None
            heading = (self.est_heading + turn) % 360
        if self.step == 3 and elevation is not None and elevation < TOP_FROM:
            return None if elevation < track.LINK_FROM or any(_ang(heading, h) < LINK_STEP for h in self.links) else heading
        near = min((_ang(heading, h) for h in self.step_headings[self.step]), default=360.0)
        ring = self.bins[self.step]
        empty = self.step < 3 and not ring[int(heading / (360 / len(ring))) % len(ring)]
        return heading if near >= (FILL_STEP if empty else MIN_HEADING_STEP) else None

    def _refuse(self, why: str, heading: float) -> None:
        """Keep count of why photos were not taken (in scan.json): a scan with gaps can then be explained afterwards."""
        spot = (self.step, int(heading / 10) % 36)
        if spot in self.refused.setdefault(why, set()):
            return
        self.refused[why].add(spot)
        if self.dir:
            meta = ingest.load_scan(self.dir)
            meta["refused"] = {k: len(v) for k, v in self.refused.items()}
            ingest.save_scan(self.dir, meta)

    def _save(self, frame, jpeg, box, heading, elevation, pose, feats) -> None:
        """Save this frame as a photo, with all that is known about it in frames.json, and mark its part of the ring as done."""
        idx = len(self.saved) + 1
        name = f"{idx:04d}.jpg"
        data = jpeg if jpeg is not None else cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        atomic_write_bytes(self.dir / "frames" / name, data)
        rec = {"file": name, "source": self.source, "step": self.step, "heading": round(heading, 1),
               "elevation": None if elevation is None else round(elevation, 1),
               "distance_mm": round(pose["distance"]) if pose else None,
               "sharpness": round(self.guide.last_sharpness, 1), "box": [round(v, 1) for v in box], "order": idx - 1}
        if self.zero is not None:
            rec["zero"] = self.zero  # sfm.align_compass brings the headings of different starts together
        if pose:
            rec["mat"] = {"ids": pose["ids"], "pts": pose["pts"]}
        self.saved.append(rec)
        ingest.save_frames_meta(self.dir, self.saved)
        if not (self.step == 3 and elevation is not None and elevation < TOP_FROM):  # those keep their own list (self.links)
            self.step_headings[self.step].append(heading)
        self._fill(self.step, heading, elevation)
        self.est_heading = heading
        self.last_saved_frame, self.last_photo = frame, time.time()
        if feats is not None:
            self.gallery = (self.gallery + [feats])[-12:]
        self.flash_until = time.time() + 0.3

    def _fill(self, step, heading, elevation):
        """Mark the part of the ring a photo was taken from. In step 3, photos from halfway up go to a list of their own."""
        if step == 3 and elevation is not None and elevation < TOP_FROM:
            self.links.append(heading)
            return
        n = STEPS[step]["bins"]
        self.bins[step][int(heading / (360 / n)) % n] = True
        if step == 3 and elevation is not None and elevation >= 75:
            self.top_shot = True

    def _process_calibration(self, frame, now) -> dict:
        """One frame while calibrating: keep it when it shows the mat from a new angle, and finish by itself after enough of them."""
        if now - self._last_cal < CAL_INTERVAL:
            return self._state(self.state.get("message", ""), self.state.get("level", "amber"))
        self._last_cal = now
        kept, msg = self.collector.add(frame)
        if kept:
            self.flash_until = now + 0.3
        if self.collector.count < calibrate.CALIB_VIEWS:
            return self._state(f"{msg} · {self.collector.count}/{calibrate.CALIB_VIEWS} photos", "green" if kept else "amber")
        try:
            prof = self.finish_calibration()
        except (UserError, cv2.error) as e:
            log.warning("calibration failed: %s", e)
            self.collector = calibrate.Collector(self.square_mm)
            return self._state("Calibration did not work; starting again. Keep the mat sharp and well lit", "red")
        self.finished = self.mode == "calibrate"
        note = "" if prof["rms_px"] < 1 else " (high: recalibrate later with sharper views)"
        return self._state(f"Camera calibrated ✓ accuracy {prof['rms_px']:.2f} px{note}", "green")

    def _state(self, message, level, item=None, turn=None) -> dict:
        """What the phone and the window show now: message and colour, step, ring, counts, the item's box as shares of the picture."""
        h, w = (self.last_frame.shape[:2] if self.last_frame is not None else (1, 1))
        total_bins = sum(STEPS[s]["bins"] for s in STEPS)
        done = sum(min(sum(self.bins[s]), RING_DONE[s]) for s in STEPS)
        self.state.update({
            "mode": "calibrate" if self.collector is not None else self.mode, "can_skip": self.mode == "scan",
            "step": self.step, "step_name": STEPS[self.step]["name"], "message": message, "level": level,
            "item": [item[0] / w, item[1] / h, item[2] / w, item[3] / h] if item else None,  # where the item was seen (green frame)
            "ring": self.bins[self.step], "saved": len(self.saved), "step_saved": len(self.step_headings[self.step]),
            "overall": round(100 * done / sum(RING_DONE.values())) if total_bins else 0, "flash": time.time() < self.flash_until,
            "paused": self.paused, "finished": self.finished,
            "calib_views": self.collector.count if self.collector else None, "calib_target": calibrate.CALIB_VIEWS,
            "turn": turn, "locked": bool(self.gallery) and self.lost_since is None,
            "guide": None if self.collector is not None else [(1 - track.GUIDE[self.step]) / 2] * 2 + [track.GUIDE[self.step]] * 2,
        })
        return dict(self.state)


def sensor_view(sensors: dict | None) -> tuple[float | None, float | None]:
    """Where the phone's camera looks, from its tilt sensor: (heading, elevation) in degrees, either may be None.
    Heading grows anticlockwise seen from above (like alpha); elevation is degrees below the horizon. Right however the
    phone is held: alpha alone is 90 degrees off when the phone is sideways, and beta alone gives no elevation then."""
    if not sensors or sensors.get("beta") is None:
        return None, None
    a, b, g = (np.radians(float(sensors.get(k) or 0.0)) for k in ("alpha", "beta", "gamma"))
    # W3C device -> earth rotation is Rz(alpha) Rx(beta) Ry(gamma); the camera looks along the device's -z axis
    x = -np.cos(a) * np.sin(g) - np.sin(a) * np.sin(b) * np.cos(g)
    y = -np.sin(a) * np.sin(g) + np.cos(a) * np.sin(b) * np.cos(g)
    elevation = float(np.clip(np.degrees(np.arcsin(np.clip(np.cos(b) * np.cos(g), -1, 1))), 0, 90))
    if sensors.get("alpha") is None:
        return None, elevation
    if np.hypot(x, y) < 0.3:  # looking nearly straight down: the camera's direction is unclear, use the phone's top
        return float(sensors["alpha"]) % 360, elevation
    return float(np.degrees(np.arctan2(-x, y))) % 360, elevation


def _rotation_deg(a: np.ndarray, b: np.ndarray, k: np.ndarray) -> float | None:
    """Camera turn between two frames (degrees) from ORB matches + essential matrix (webcam without mat/sensors)."""
    orb = cv2.ORB_create(1000)
    ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY) if a.ndim == 3 else a
    gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY) if b.ndim == 3 else b
    ka, da = orb.detectAndCompute(ga, None)
    kb, db = orb.detectAndCompute(gb, None)
    if da is None or db is None:
        return None
    m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    if len(m) < 30:
        return None
    pa = np.float32([ka[x.queryIdx].pt for x in m])
    pb = np.float32([kb[x.trainIdx].pt for x in m])
    e, mask = cv2.findEssentialMat(pa, pb, k, cv2.RANSAC, 0.999, 1.0)
    if e is None:
        return None
    _, r, _, _ = cv2.recoverPose(e[:3], pa, pb, k, mask=mask)
    return float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))


# ---------------------------------------------------------------- overlay (PC mirror + webcam window)

COLORS = {"green": (80, 196, 52), "amber": (61, 179, 242), "red": (91, 91, 239)}


def draw_overlay(frame: np.ndarray, st: dict) -> np.ndarray:
    """A copy of the frame with the guidance drawn on it: frame corners, message bar and ring. st: as CaptureSession.process returns it."""
    out = frame.copy()
    h, w = out.shape[:2]
    col = COLORS.get(st.get("level", "amber"), COLORS["amber"])
    cv2.rectangle(out, (0, 0), (w - 1, h - 1), col, max(6, w // 120))
    if st.get("guide"):  # where the item should sit: corner brackets, green while the item is seen inside
        gx, gy, gw, gh = st["guide"]
        fc = COLORS["green"] if st.get("item") else (255, 255, 255)
        x0, y0, x1, y1 = int(gx * w), int(gy * h), int((gx + gw) * w), int((gy + gh) * h)
        L = max(12, int(0.08 * min(x1 - x0, y1 - y0)))
        for cx, cy, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            cv2.line(out, (cx, cy), (cx + dx * L, cy), fc, 3, cv2.LINE_AA)
            cv2.line(out, (cx, cy), (cx, cy + dy * L), fc, 3, cv2.LINE_AA)
    if st.get("turn"):
        txt = "Turn the phone sideways" if st["turn"] == "landscape" else "Hold the phone upright"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2)
        cv2.putText(out, txt, ((w - tw) // 2, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.drawMarker(out, (w // 2, h // 2), (255, 255, 255), cv2.MARKER_CROSS, 30, 2)
    bar = np.zeros((70, w, 3), np.uint8)
    top = f"Step {st.get('step', 1)} of 3 · {st.get('step_name', '')}" if st.get("mode") != "calibrate" else "Calibration"
    if st.get("dist_mm"):
        top += f"   {st['dist_mm'] / 10:.0f} cm"
    top += f"   Saved {st.get('saved', 0)}" if st.get("mode") != "calibrate" else f"   Photos {st.get('calib_views') or 0}/{st.get('calib_target', 15)}"
    cv2.putText(bar, top, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, st.get("message", ""), (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2, cv2.LINE_AA)
    out[:70] = cv2.addWeighted(out[:70], 0.3, bar, 0.7, 0)
    ring = st.get("ring") or []
    if ring:
        c, r = (w - 60, h - 60), 40
        for i, on in enumerate(ring):
            a0, a1 = -90 + 360 * i / len(ring), -90 + 360 * (i + 1) / len(ring) - 2
            cv2.ellipse(out, c, (r, r), 0, a0, a1, COLORS["green"] if on else (90, 90, 90), 8)
    if st.get("flash"):
        out = cv2.addWeighted(out, 0.7, np.full_like(out, 255), 0.3, 0)
    return out


def run_webcam(scan_dir: Path | None, camera_index: int = 0, mode: str = "scan", square_mm: float = mat.SQUARE_MM, profile_name: str = "",
               diagnostics: bool = False) -> CaptureSession:
    """CLI capture window. Keys: n = next step, p = pause, f = finish, q = quit."""
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Webcam {camera_index} could not be opened.")
    sess = CaptureSession(scan_dir, "webcam", mode, square_mm, profile_name, diagnostics)
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("Webcam gave no picture.")
    sess.set_camera(f"webcam-{camera_index}", frame.shape[1], frame.shape[0])
    try:
        while not sess.finished:
            ok, frame = cap.read()
            if not ok:
                break
            st = sess.process(frame)
            cv2.imshow("Capture (n next step, s skip calibration, p pause, f finish, q quit)", draw_overlay(frame, st))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("s"):
                sess.skip_calibration()
            elif key == ord("n"):
                sess.next_step()
            elif key == ord("p"):
                sess.pause(not sess.paused)
            elif key in (ord("f"), ord("q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return sess

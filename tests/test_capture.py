import cv2
import numpy as np
import pytest
from test_pipeline import PPM, F, H, W, _render, _texture
from test_sfm import look_at

import calibrate
import capture
import ingest
import mat
import phone


@pytest.fixture
def profiles(tmp_path, monkeypatch):
    d = tmp_path / "cameras"
    d.mkdir()
    monkeypatch.setattr(calibrate, "profiles_dir", lambda: d)
    monkeypatch.setattr(capture, "CAL_INTERVAL", 0)
    return d


def _views(n=40):
    rng = np.random.default_rng(3)
    board, tex = mat.render_board(PPM), [_texture(rng) for _ in range(5)]  # the item stays on the mat
    for i in range(n):
        e, a = np.radians(25 + 25 * (i % 2)), np.radians(i * 360 / n)
        c = 600 * np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)])
        yield _render(*look_at(c, np.array([0, 0, 30.0])), board, tex, rng)


def test_new_camera_calibrates_itself_on_the_same_connection(tmp_path, profiles):
    folder = ingest.create_scan(tmp_path, "s", {"type": "phone"})
    sess = capture.CaptureSession(folder, "phone", "scan")
    on_frame, on_event = phone.session_handlers(sess)
    on_event({"type": "hello", "label": "Back Camera", "width": W, "height": H})
    st = None
    for img in _views():
        st = on_frame(img, None, {})
        if sess.calib_result:
            break
    prof = sess.calib_result
    assert prof and prof["views"] == calibrate.CALIB_VIEWS and "calibrated" in st["message"]
    assert abs(prof["K"][0][0] - F) / F < 0.03
    assert st["mode"] == "scan" and not sess.finished  # scanning continues without a new QR code
    assert ingest.load_scan(folder)["camera"]["profile"] == prof["name"]
    sess2 = capture.CaptureSession(folder, "phone", "scan")  # the next scan with this phone skips calibration
    sess2.set_camera("Back Camera", W, H)
    assert sess2.collector is None


def test_skip_calibration_and_calibrate_only_sessions(tmp_path, profiles):
    sess = capture.CaptureSession(ingest.create_scan(tmp_path, "s", {}), "phone", "scan")
    on_frame, on_event = phone.session_handlers(sess)
    on_event({"type": "hello", "label": "cam", "width": W, "height": H})
    assert sess.collector is not None
    on_event({"type": "skip_calibration"})
    assert sess.collector is None and sess.calib_skipped
    on_event({"type": "hello", "label": "cam", "width": W, "height": H})  # reconnecting does not start it again
    assert sess.collector is None
    only = capture.CaptureSession(None, "phone", "calibrate")
    only.skip_calibration()  # nothing else to do in a calibrate-only session
    assert only.collector is not None


def test_phone_page_shows_the_camera():
    page = phone.PAGE.read_text("utf-8")
    assert "[hidden] { display:none !important; }" in page  # else the start screen covers the live view
    assert 'id="rec"' in page and 'id="v"' in page


def test_phone_page_flash_is_off_first_and_keeps_the_other_camera_settings():
    page = phone.PAGE.read_text("utf-8")
    assert '<button id="torch" aria-pressed="false" hidden>Flash off</button>' in page  # shown only if the phone can
    assert "torchWanted = false" in page and '$("torch").hidden = !caps.torch' in page
    assert page.count("applyConstraints({") == 1  # one place, always the full set: a second call would drop zoom or focus
    assert "torchWanted && !paused" in page


# ---------------------------------------------------------------- the item is found and locked by itself

def _scene(textures_seed, mat_board=True, n=6, az0=30.0):
    """Frames walking slowly around a textured box (on the mat or on a patterned cloth), with the true item boxes."""
    rng = np.random.default_rng(textures_seed)
    tex = [_texture(rng) for _ in range(5)]
    floor = mat.render_board(PPM) if mat_board else cv2.GaussianBlur(
        cv2.resize(np.random.default_rng(9).integers(40, 220, (125, 125), dtype=np.uint8), (1000, 1000)), (5, 5), 0)
    corners = np.array([[x, y, z] for x in (-60, 60) for y in (-40, 40) for z in (0, 100.0)])
    out = []
    for i in range(n):
        e, a = np.radians(25), np.radians(az0 + 2 * i)
        r, t = look_at(600 * np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)]) + [0, 0, 40], np.array([0, 0, 40.0]))
        pc = corners @ r.T + t
        uv = pc[:, :2] / pc[:, 2:] * F + np.array([W / 2, H / 2])
        out.append((_render(r, t, floor, tex, rng), (*uv.min(0), *(uv.max(0) - uv.min(0)))))
    return out


@pytest.fixture
def quick_lock(monkeypatch):
    monkeypatch.setattr(capture, "LOCK_INTERVAL", 0)


def test_item_is_found_and_locked_without_tapping(tmp_path, profiles, quick_lock):
    sess = capture.CaptureSession(ingest.create_scan(tmp_path, "s", {}), "webcam", "scan")
    sess.skip_calibration()
    frames = _scene(1)
    st = sess.process(frames[0][0])
    assert not st["locked"] and st["guide"] == [0.175, 0.175, 0.65, 0.65]
    st = sess.process(frames[1][0])  # two tries agree -> locked
    assert st["locked"] and "locked" in st["message"], st["message"]
    import track
    assert track.iou(sess.item[0], frames[1][1]) > 0.6, (sess.item[0], frames[1][1])
    assert st["item"] and st["guide"] == [0.175, 0.175, 0.65, 0.65]  # the frame stays put; the item is seen inside it


def test_phone_upright_for_step_1_and_sideways_after(tmp_path, profiles, quick_lock):
    sess = capture.CaptureSession(ingest.create_scan(tmp_path, "s", {}), "phone", "scan")
    sess.skip_calibration()
    img = _scene(1, n=1)[0][0]  # landscape picture
    st = sess.process(img)
    assert st["turn"] == "portrait" and "upright" in st["message"] and not st["locked"]
    upright = np.ascontiguousarray(np.rot90(img))
    sess.process(upright)
    assert sess.process(upright)["locked"]
    sess.step = 2
    st = sess.process(upright)
    assert st["turn"] == "landscape" and "sideways" in st["message"]
    st = sess.process(img)  # turned: the old box is dropped and the item is found again
    assert not st["turn"] and not st["locked"]


def test_after_losing_it_only_the_same_item_is_locked_again(tmp_path, profiles, quick_lock, monkeypatch):
    monkeypatch.setattr(capture, "CHECK_EVERY", 0)  # look inside the frame on every test frame
    sess = capture.CaptureSession(ingest.create_scan(tmp_path, "s", {}), "webcam", "scan")
    sess.skip_calibration()
    item, other = _scene(1, mat_board=False), _scene(2, mat_board=False)
    sess.process(item[0][0])
    assert sess.process(item[1][0])["locked"]
    import time

    sess.lost_since = time.time()  # lost it
    for img, _ in other[:3]:
        st = sess.process(img)
    assert not st["locked"] and "same item" in st["message"], st["message"]
    sess.process(item[2][0])
    assert sess.process(item[3][0])["locked"]
    sess.lost_since = time.time() - capture.RELOCK_ANY_AFTER - 1  # lost for long
    sess.process(other[0][0])
    assert sess.process(other[1][0])["locked"]  # it may be a side not seen yet: accept it


def test_step_1_takes_photos_by_itself_then_asks_to_turn(tmp_path, profiles, quick_lock):
    """Phone upright, walking once around the item on the mat: locked without a tap, photos saved automatically."""
    rng = np.random.default_rng(1)
    tex, board = [_texture(rng) for _ in range(5)], mat.render_board(PPM)
    folder = ingest.create_scan(tmp_path, "s", {})
    sess = capture.CaptureSession(folder, "phone", "scan")
    sess.skip_calibration()
    st = None
    for i in range(130):  # ~3 degrees per frame, like walking slowly at 8-10 frames/s
        e, a = np.radians(25), np.radians(10 + 3 * i)
        r, t = look_at(560 * np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)]) + [0, 0, 40], np.array([0, 0, 40.0]))
        st = sess.process(np.ascontiguousarray(np.rot90(_render(r, t, board, tex, rng), -1)), None, {})  # upright = portrait
    assert st["saved"] >= 30 and len(ingest.load_frames_meta(folder)) == st["saved"]
    assert st["step"] == 2 and st["turn"] == "landscape"  # step 2 wants the phone sideways


def test_a_plain_item_gets_photos_too(tmp_path, profiles, quick_lock):
    """A white box on a patterned cloth: the cloth places the photos. They used to be refused without a word."""
    rng = np.random.default_rng(1)
    plain = [np.full((40, 40, 3), 215 - 15 * i, np.uint8) for i in range(5)]
    cloth = cv2.GaussianBlur(cv2.resize(rng.integers(20, 150, (125, 125), dtype=np.uint8), (1000, 1000)), (5, 5), 0)
    folder = ingest.create_scan(tmp_path, "s", {})
    sess = capture.CaptureSession(folder, "webcam", "scan")
    sess.skip_calibration()
    for i in range(40):
        e, a = np.radians(25), np.radians(10 + 3 * i)
        r, t = look_at(420 * np.array([np.cos(e) * np.sin(a), -np.cos(e) * np.cos(a), np.sin(e)]) + [0, 0, 40], np.array([0, 0, 40.0]))
        # held upright and tilted down 25 degrees; alpha follows the walk
        sess.process(_render(r, t, cloth, plain, rng), None, {"alpha": (10 + 3 * i) % 360, "beta": 65, "gamma": 0, "zero": 1})
    turns = np.diff([f["heading"] for f in ingest.load_frames_meta(folder)])
    assert len(turns) >= 9 and turns.max() <= 15, (turns, ingest.load_scan(folder).get("refused"))


def test_a_reopened_scan_shows_the_right_parts_as_missing(tmp_path, profiles):
    """Each time the phone's page opens, its compass counts from another direction: the ring is turned back by looking at the
    earlier photos. Photos that the check could not use count as missing."""
    rng = np.random.default_rng(3)
    cloth, sides = cv2.resize(rng.integers(0, 255, (125, 125), dtype=np.uint8), (1000, 1000)), [_texture(rng) for _ in range(5)]
    folder = ingest.create_scan(tmp_path, "s", {})

    def shot(heading):
        a = np.radians(heading)
        return _render(*look_at(np.array([500 * np.sin(a), -500 * np.cos(a), 250]), np.array([0, 0, 40.0])), cloth, sides, rng)

    meta = []
    for i, h in enumerate(range(5, 250, 10)):  # the last third is missing
        cv2.imwrite(str(folder / "frames" / f"{i:04d}.jpg"), shot(h))
        meta.append({"file": f"{i:04d}.jpg", "step": 1, "heading": float(h), "elevation": 25.0, "zero": 1, "order": i})
    ingest.save_frames_meta(folder, meta)
    (folder / "cache").mkdir(exist_ok=True)
    (folder / "cache" / "check.json").write_text('{"unplaced": ["0002.jpg"]}')
    sess = capture.CaptureSession(folder, "phone", "scan")
    assert sum(sess.bins[1]) == 24 and not sess.bins[1][2]
    sess.old_views.result()
    assert sess._line_up(shot(100), (100 + 77) % 360, 25.0)  # the same place, but the new compass is 77 degrees ahead
    assert abs((sess.heading_offset + 77 + 180) % 360 - 180) < 6 and sum(sess.bins[1]) == 24
    sess._read_old_views()
    sess.old_views.result()
    blank = np.full((960, 1280, 3), 90, np.uint8)
    assert [sess._line_up(blank, 0.0, 25.0) for _ in range(5)] == [False] * 4 + [True] and not any(sess.bins[1])  # no idea: start afresh


def test_the_ring_can_always_be_finished(tmp_path, profiles):
    """However the photos fall, an empty part of the ring still takes one (5 real scans were stuck below the 32 needed)."""
    frame = np.zeros((160, 90, 3), np.uint8)
    for seed in range(20):
        sess = capture.CaptureSession(ingest.create_scan(tmp_path, "s", {}), "phone", "scan")
        for h in np.random.default_rng(seed).uniform(0, 360, 60 * 36):
            if sess._due_heading(frame, h, 25) is not None:
                sess.step_headings[1].append(h)
                sess._fill(1, h, 25)
        assert all(sess.bins[1]), seed
        near = np.diff(sorted(sess.step_headings[1]))
        assert near.min() >= capture.FILL_STEP and len(near) < 60  # and never a pile of photos in one place


def test_why_a_photo_was_not_taken_is_written_down(tmp_path, profiles):
    folder = ingest.create_scan(tmp_path, "s", {})
    sess = capture.CaptureSession(folder, "phone", "scan")
    for h in (3, 4, 50):  # 3 and 4: the same part of the ring, counted once
        sess._refuse("Hold steady", h)
    assert ingest.load_scan(folder)["refused"] == {"Hold steady": 2}


def test_a_black_item_in_a_bright_room_is_not_too_dark():
    import track

    def message(item, room):
        frame, guide = np.full((90, 160, 3), room, np.uint8), track.Guide()
        frame[30:60, 60:100] = item
        return [guide.check(frame, (60, 30, 40, 30), 1, 25, 0, 0.0) for _ in range(5)][-1]["message"]

    assert message(20, 130).startswith("Good") and "Flash" in message(20, 50)


@pytest.mark.parametrize("step", [1, 2, 3])
def test_no_move_back_while_the_whole_item_is_in_the_picture(step):
    """The white frame is only where the item sits best. Close to it people kept being sent back and closer in turn."""
    import track

    h, w = (640, 360) if step == 1 else (360, 640)
    for share in (0.6, 0.75, 0.9):  # of the picture, up to well outside the white frame
        frame, bw, bh = np.full((h, w, 3), (90, 140, 170), np.uint8), int(share * w), int(share * h)
        frame += np.random.default_rng(0).integers(0, 12, frame.shape, np.uint8)
        x, y = (w - bw) // 2, (h - bh) // 2
        frame[y:y + bh, x:x + bw] = (150, 60, 30)
        box, why = track.find_item(frame, track.guide_rect(w, h, step))
        assert why == "" and track.iou(box, (x, y, bw, bh)) > 0.9 and share >= track.MIN_FILL[step]
    frame[:] = (150, 60, 30)
    frame[:20] = (90, 140, 170)  # really too close: three sides are cut off
    box, why = track.find_item(frame, track.guide_rect(w, h, step))
    assert box is None and "in the picture" in why


def test_one_odd_look_sends_nobody_back(tmp_path, profiles, monkeypatch):
    sess = capture.CaptureSession(ingest.create_scan(tmp_path, "s", {}), "phone", "scan")
    sess.gallery, box = [None], (30.0, 40.0, 60.0, 60.0)
    looks = iter([(box, "", None), (None, capture.track.BACK, None), (box, "", None), (None, capture.track.BACK, None), (None, capture.track.BACK, None)])
    monkeypatch.setattr(sess, "_look", lambda *a: next(looks))
    monkeypatch.setattr(capture, "LOCK_INTERVAL", 0)
    monkeypatch.setattr(capture, "CHECK_EVERY", 0)
    said = [sess._process(np.full((160, 90, 3), 128, np.uint8), None, None)["message"] for _ in range(5)]
    assert [m == capture.track.BACK for m in said] == [False, False, False, False, True]


def test_step_3_links_the_sides_to_the_top(tmp_path, profiles):
    """Photos from halfway up are taken too, are counted on their own, and are asked for before the step is done."""
    sess = capture.CaptureSession(ingest.create_scan(tmp_path, "s", {}), "phone", "scan")
    sess.step, frame = 3, np.zeros((90, 160, 3), np.uint8)
    assert sess._due_heading(frame, 0.0, 20) is None  # still at the height of step 2
    assert sess._due_heading(frame, 0.0, 40) == 0.0
    sess._fill(3, 0.0, 40)
    assert sess.links == [0.0] and not any(sess.bins[3])  # not a photo from above
    assert sess._due_heading(frame, 20.0, 40) is None and sess._due_heading(frame, 45.0, 40) == 45.0
    assert sess._due_heading(frame, 5.0, 60) == 5.0  # a link never blocks the photo above it
    import track
    seen = track.Guide().check
    msgs = [seen(np.full((90, 160, 3), 128, np.uint8), (0, 0, 160, 90), 3, e, 0, 0.0)["message"] for e in [20] * 5 + [40] * 5]
    assert msgs[4] == track.TEXT["higher"] and msgs[-1].startswith("Good")


def test_diagnostics_log_stays_in_the_scan_folder(tmp_path, profiles, quick_lock):
    import json
    folder = ingest.create_scan(tmp_path, "s", {})
    sess = capture.CaptureSession(folder, "webcam", "scan", diagnostics=True)
    sess.skip_calibration()
    for img, _ in _scene(1, n=3):
        sess.process(img)
    lines = [json.loads(x) for x in (folder / "diagnostics" / "capture_log.jsonl").read_text("utf-8").splitlines()]
    assert len(lines) == 3 and lines[-1]["locked"] and lines[0]["guide"] == [0.175, 0.175, 0.65, 0.65]
    pics = list((folder / "diagnostics").glob("*.jpg"))
    assert len(pics) == 1 and max(cv2.imread(str(pics[0])).shape[:2]) <= 640  # one small picture per 2 s
    assert not (tmp_path / "t" / "diagnostics").exists()
    off = capture.CaptureSession(ingest.create_scan(tmp_path, "t", {}), "webcam", "scan")
    assert off.diag_dir is None and not (tmp_path / "t" / "diagnostics").exists()


def test_sensor_view_is_right_upright_and_sideways():
    h, e = capture.sensor_view({"alpha": 30, "beta": 90, "gamma": 0})  # upright, looking level
    assert abs(h - 30) < 1e-6 and abs(e) < 1e-6
    h, e = capture.sensor_view({"alpha": 30, "beta": 60, "gamma": 0})  # upright, tilted down 30 degrees
    assert abs(h - 30) < 1e-6 and abs(e - 30) < 1e-6
    h, e = capture.sensor_view({"alpha": 120, "beta": 0, "gamma": -90})  # sideways (top to the left): alpha is 90 off
    assert abs(h - 30) < 1e-6 and abs(e) < 1e-6
    h, e = capture.sensor_view({"alpha": 120, "beta": 0, "gamma": -60})  # sideways, tilted down 30 degrees
    assert abs(h - 30) < 1e-6 and abs(e - 30) < 1e-6
    h, e = capture.sensor_view({"alpha": None, "beta": 90, "gamma": 0})
    assert h is None and abs(e) < 1e-6
    assert capture.sensor_view({}) == (None, None)

"""The points-and-cameras preview (after step 4), the viewer's lights and the size button."""

import io
import os
import time

import numpy as np
import pytest
import trimesh
from test_sfm import look_at

import main

K = np.array([[1000.0, 0, 640], [0, 1000.0, 360], [0, 0, 1]])


def _scene():
    """An item 2 units wide hanging 3 below the first camera, strays far away, 8 cameras around it (as without the mat)."""
    rng = np.random.default_rng(0)
    lo, hi = np.array([4.0, -1, -4]), np.array([6.0, 1, -3])
    pts = np.vstack([rng.uniform(lo, hi, (500, 3)), [[5, 0, -60], [90, 0, -3]]])
    cams = [look_at((lo + hi) / 2 + [4 * np.cos(a), 4 * np.sin(a), 2], (lo + hi) / 2) for a in np.linspace(0, 6, 8)]
    return pts, [*cams, None], (lo, hi)


def test_preview_stands_on_the_grid_with_small_markers_that_face_the_item():
    pts, cams, region = _scene()
    data = main.sparse_glb(pts, cams, [K] * 9, [(1280, 720)] * 9, region, main.preview_offset(region))
    m = trimesh.load(io.BytesIO(data), file_type="glb", force="mesh", process=False)
    v = np.asarray(m.vertices) * 1000 @ np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0.0]]).T  # back to Z up
    item, pyramids = v[: 4 * 500].reshape(-1, 4, 3), v[4 * 500:].reshape(-1, 9, 3)
    assert len(pyramids) == 8  # the strays and the photo that was not placed are left out
    assert abs(item[..., 2].min()) < 0.03 and np.abs(item.mean((0, 1))[:2]).max() < 0.1  # on the grid, over its centre
    assert np.ptp(item, axis=1).max() < 0.012 * 2  # ~1 % of the item, whatever the strays do
    for p in pyramids:
        tip, face = p[0], p[5:].mean(0)
        assert (face - tip) @ ([0, 0, 0.5] - tip) > 0.99 * np.linalg.norm(face - tip) * np.linalg.norm([0, 0, 0.5] - tip)
        assert np.linalg.norm(p[5] - p[6]) / np.linalg.norm(p[6] - p[7]) == pytest.approx(1280 / 720, rel=1e-3)  # the picture's shape
    solid = trimesh.Trimesh(*[a for a in (v[4 * 500:4 * 500 + 9], np.asarray(m.faces)[4 * 500:4 * 500 + 6] - 4 * 500)])
    assert solid.is_watertight and solid.volume > 0  # faces look outwards: none is hidden by the viewer


@pytest.fixture
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_real_size_button_opens_the_dialog(qapp, monkeypatch):
    import app

    asked = []
    monkeypatch.setattr(app.MainWindow, "enter_known", lambda self, intro="": asked.append(intro))
    w = app.MainWindow()
    w.known_btn.setEnabled(True)
    w.known_btn.click()  # Qt passes "checked" (a bool) along with every click
    assert asked == [""]
    w.deleteLater()


def test_viewer_loads_with_no_more_lights_than_qt_draws(qapp):
    from PySide6.QtCore import QUrl
    from PySide6.QtQuickWidgets import QQuickWidget

    import app

    w = QQuickWidget()
    w.setSource(QUrl.fromLocalFile(str(app.HERE / "viewer.qml")))
    assert not w.errors(), [e.toString() for e in w.errors()]
    assert (app.HERE / "viewer.qml").read_text("utf-8").count(" DirectionalLight {") == 4  # Qt leaves out any more than that
    root = w.rootObject()
    for i in range(3):
        root.setProperty("lighting", i)
        assert root.property("ambient") > 0


def test_viewer_shows_a_model_and_the_log_says_when_it_cannot(qapp, tmp_path, caplog):
    import app

    good, bad = tmp_path / "good.glb", tmp_path / "bad.glb"
    trimesh.creation.box((0.1, 0.1, 0.1)).export(good)
    bad.write_bytes(b"not a model")
    w = app.MainWindow()
    assert w.preview_ok
    for glb, status in ((good, "ok"), (bad, "error")):
        w.show_model(glb)
        for _ in range(100):
            qapp.processEvents()
            if w.preview.rootObject().property("status") == status:
                break
            time.sleep(0.05)
        assert w.preview.rootObject().property("status") == status
    assert "3D view: could not load the model" in caplog.text
    w.deleteLater()


def test_the_app_never_calls_a_failed_model_done(qapp, tmp_path):
    import app

    bad = {"status": "failed", "problems": ["Only 29 of 92 photos could be lined up."], "date": "2026-12-25 12:03"}
    assert app.outcome({"verdict": {"status": "good"}}) == ("Done", False)
    assert app.outcome({"verdict": bad})[1] and "Done" not in app.outcome({"verdict": bad})[0]
    kept = {"verdict": {"status": "good", "problems": []}, "rejected_build": bad}
    assert app.outcome(kept)[1] and "kept" in app.outcome(kept)[0] and app.problems(kept) == bad["problems"]
    assert "12:03" in app.verdict_html(kept)
    w = app.MainWindow()
    w.show_info(tmp_path, {"verdict": bad, "warnings": ["No size"]})
    assert "Failed" in w.info.text() and "29 of 92" in w.warn_box.text() and "No size" in w.warn_box.text()
    w.show_info(tmp_path, {"size": {}})  # built before there was a check
    assert "Not checked" in w.info.text()
    w.deleteLater()


def test_the_photo_check_finds_what_only_more_photos_can_fix():
    names, around = [f"{i:04d}.jpg" for i in range(36)], [10.0 * i for i in range(36)]
    meta = [{"elevation": 25}] * 36
    assert main.photo_check(names, around, meta, set(names))["problems"] == []
    c = main.photo_check(names, around, meta, set(names[:26]))  # nothing usable from 250 to 360 degrees
    assert c["gap"] == 110 and len(c["problems"]) == 2 and c["unplaced"] == names[26:]
    assert main.photo_check(names, [float("nan")] * 36, meta, set(names)) == {"photos": 36, "placed": 36, "gap": None, "problems": [], "unplaced": []}


def test_after_a_scan_the_photos_are_checked_before_the_item_is_put_away(qapp, tmp_path, monkeypatch):
    import json

    import app

    p = tmp_path / "mug"
    (p / "cache").mkdir(parents=True)
    offered, started = [], []
    monkeypatch.setattr(app.MainWindow, "_offer_photos", lambda self, p, found, build: offered.append((found, build)))
    monkeypatch.setattr(app.MainWindow, "_start_build", lambda self, p, extra: started.append(extra))
    monkeypatch.setattr(app.MainWindow, "refresh_scans", lambda self, p=None: None)
    monkeypatch.setattr(app.QMessageBox, "warning", lambda *a: pytest.fail("a second message"))
    w = app.MainWindow()

    def scan(n):
        (p / "frames.json").write_text(json.dumps([{"file": f"{i}.jpg"} for i in range(n)]))
        (p / "scan.json").write_text('{"source": {"type": "phone"}}')
        w._check_photos(p)

    scan(7)
    assert not started and offered.pop() == (["Only 7 photos: at least 20 from all around are needed for a model."], False) and w._too_few(p)
    scan(40)
    assert started == [["--until", "4"]] and w.checking and not w._too_few(p)

    def ended(code, check, err=""):
        (p / "cache" / "check.json").write_text(json.dumps(check))
        w.checking, w.building, w.stopped_at = True, p, 4 if code == 0 else 0
        w.build_job = type("Job", (), {"cancelled": False})()
        w._build_done(code, err)

    ended(0, {"photos": 40, "placed": 39, "problems": []})
    assert not offered and "39 of 40" in w.stage_lbl.text()
    ended(0, {"photos": 40, "placed": 20, "problems": ["One side is missing"]})
    assert offered.pop() == (["One side is missing"], True)
    ended(1, {"photos": 40, "placed": 5, "problems": ["Only 5 of 40"]}, "Only 5 photos could be placed")
    assert offered.pop() == (["Only 5 of 40"], False)
    ended(1, {}, "No photos overlap enough.")
    assert offered.pop() == (["No photos overlap enough."], False)
    w.deleteLater()


def test_a_new_scan_asks_what_the_item_is_like(qapp):
    import app

    d = app.CaptureDialog(None, "scan")
    tips = []
    for b in d.kinds.buttons():
        b.setChecked(True)
        tips.append(d.kind_tip.text())
    assert tips[0] == "" and "newspaper" in tips[1] and "powder" in tips[2] and "powder" in tips[3]
    d.deleteLater()


def test_the_documents_the_window_opens_are_there():
    import app

    for f in ("docs/user-guide.md", "THIRD_PARTY_NOTICES.txt"):  # from source they lie one folder above src/, packaged next to the program
        assert (app.ROOT / f).is_file()
    packed = (app.ROOT / "installer" / "photogrammetry.spec").read_text("utf-8")
    assert '("../docs/*.md", "docs")' in packed and '("../THIRD_PARTY_NOTICES.txt", ".")' in packed


def test_the_graphics_card_box_is_off_where_it_can_do_nothing(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings

    import app

    s = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    s.setValue("use_gpu", "true")
    s.setValue("scans_dir", str(tmp_path))
    monkeypatch.setattr(app, "settings", lambda: s)
    for works in (True, False):  # Windows, Linux
        monkeypatch.setattr(app, "GPU_WORKS", works)
        w = app.MainWindow()
        w.update_buttons()
        assert w.gpu_box.isChecked() is works and w.gpu_box.isEnabled() is works
        w.deleteLater()

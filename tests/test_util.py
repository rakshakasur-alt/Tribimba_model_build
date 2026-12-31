import logging
import os
import sys
from pathlib import Path

import cv2
import numpy as np

import ingest
import main
import power
import syscheck
import util


def test_atomic_write_replaces_and_leaves_no_temp(tmp_path):
    p = tmp_path / "a" / "report.json"
    util.atomic_write_json(p, {"x": 1})
    util.atomic_write_json(p, {"x": 2})
    assert util.read_json(p) == {"x": 2}
    assert [f.name for f in p.parent.iterdir()] == ["report.json"]


def test_safe_name_blocks_escapes_and_reserved():
    assert util.safe_name("../../etc/passwd") == "_.._etc_passwd"
    assert util.safe_name("CON") == "scan"
    assert util.safe_name("   ...  ") == "scan"
    assert util.safe_name('a<b>c:"d|e?*') == "a_b_c__d_e__"
    assert len(util.safe_name("x" * 300)) == 80


def test_unique_path(tmp_path):
    (tmp_path / "Mug.glb").write_text("")
    assert util.unique_path(tmp_path / "Mug.glb").name == "Mug (2).glb"


def test_scrub_removes_home_user_and_token():
    home = str(Path.home())
    user = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    text = f"open {home}{os.sep}scan https://192.168.1.5:8443/?t=SECRETtoken123 by {user}"
    out = util.scrub(text)
    assert home not in out and "SECRETtoken123" not in out
    if len(user) > 2:
        assert user.lower() not in out.lower()


def test_log_filter_hides_tokens():
    rec = logging.LogRecord("x", logging.INFO, "", 0, "GET /?t=abcDEF123_-x HTTP", None, None)
    util._TokenFilter().filter(rec)
    assert "abcDEF123" not in rec.msg


def test_frames_meta_refuses_paths_outside_the_scan(tmp_path):
    import ingest

    util.atomic_write_json(tmp_path / "frames.json", [{"file": "0001.jpg"}, {"file": "../../secret.jpg"}, {"file": "C:\\x.jpg"}, {"file": 5}, "bad"])
    assert [f["file"] for f in ingest.load_frames_meta(tmp_path)] == ["0001.jpg"]


def test_running_out_of_memory_is_explained(monkeypatch, capsys):
    import cv2

    import main

    full = cv2.error("Insufficient memory")
    full.code = -4
    for e in (MemoryError("Unable to allocate 1 MiB"), full):

        def fail(a, e=e):
            raise e

        monkeypatch.setattr(main, "cmd_check", fail)
        assert main.main(["check"]) == 1 and "out of free memory" in capsys.readouterr().err


def test_photos_are_packed_and_come_back_the_same():
    rng, photos = np.random.default_rng(0), ingest.Photos()
    real = [cv2.GaussianBlur(rng.integers(0, 256, (300, 400, 3), np.uint8), (0, 0), 1.5) for _ in range(9)]
    for img in real:
        photos.append(img)
    assert len(photos) == 9 and len(list(photos)) == 9
    assert max(np.abs(a.astype(int) - b).mean() for a, b in zip(real, photos)) < 1.5
    assert np.array_equal(photos[-1], photos[8]) and sum(len(p) for p in photos._packed) < 0.5 * sum(i.nbytes for i in real)


def test_a_landscape_video_gives_as_many_photos_as_an_upright_one(tmp_path):
    """Real videos of dishes: landscape ones gave a photo only every 25 degrees, and most of these could not be placed."""
    rng = np.random.default_rng(0)
    scene = cv2.GaussianBlur(rng.integers(0, 256, (480, 1000, 3), np.uint8), (0, 0), 2)
    scene = cv2.normalize(scene, None, 0, 255, cv2.NORM_MINMAX)
    kept = []
    for w, h in ((480, 270), (270, 480)):
        video, folder = tmp_path / f"{w}.avi", ingest.create_scan(tmp_path, f"{w}", {})
        out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 30, (w, h))
        for x in range(0, 500, 4):
            out.write(scene[:h, x : x + w])
        out.release()
        kept.append(ingest.import_video(folder, video)["kept"])
    assert abs(kept[0] - kept[1]) <= 2 and kept[0] >= 20


def test_a_small_pc_is_not_held_back(monkeypatch, tmp_path):
    """The PCs the app is made for (two cores, 4 GB) got Draft on one core that rested half of the time."""
    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    monkeypatch.setattr(syscheck, "ram_gb", lambda: (3.8, 2.0))
    rec = syscheck.recommend()
    assert rec["quality"] == "normal" and power.threads_for(rec["power"]) == 2 and rec["high_allowed"]
    assert not syscheck.prebuild_check("normal", tmp_path) and not syscheck.prebuild_check("high", tmp_path)
    monkeypatch.setattr(syscheck, "ram_gb", lambda: (1.9, 1.0))
    assert syscheck.recommend()["quality"] == "draft" and not syscheck.recommend()["high_allowed"]
    assert not syscheck.prebuild_check("draft", tmp_path) and syscheck.prebuild_check("normal", tmp_path)


def test_a_build_without_the_graphics_card_takes_two_cores(monkeypatch):
    asked = []
    monkeypatch.setattr(power, "setup", lambda mode, most=None: asked.append((mode, most)))
    for more in ([], ["--no-gpu"], ["--gpu"]):
        monkeypatch.setattr(sys, "argv", ["main.py", "build", "a scan", "--power", "full", *more])
        main._early_power()
    assert asked == [("full", 2), ("full", 2), ("full", None)]
    assert not main.parser().parse_args(["build", "a scan"]).gpu


def test_a_question_nobody_can_answer(monkeypatch):
    """Windows takes an empty input for a terminal: the build ended with an EOFError."""
    def nobody(_):
        raise EOFError

    monkeypatch.setattr("builtins.input", nobody)
    assert main._ask("Build anyway?") == ""


def test_commands_work_without_a_console(monkeypatch):
    """The installed Windows app has none: a script that ran `Photogrammetry.exe --cli build` got an error at the first line of progress."""
    for stream in ("stdin", "stdout", "stderr"):
        monkeypatch.setattr(sys, stream, None)
    assert main.main(["check"]) == 0
    util.Progress(8).start(1, "Loading photos")
    assert not main._tty(None)

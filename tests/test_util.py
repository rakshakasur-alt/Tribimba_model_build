import logging
import os
from pathlib import Path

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

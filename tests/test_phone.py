import http.client
import json
import ssl

import cv2
import numpy as np
import pytest

import phone
import syscheck

IP = "127.0.0.1"


@pytest.fixture()
def server():
    port = next(p for p in range(18443, 18500) if syscheck.port_free(p, IP))
    got = []
    srv = phone.PhoneServer(lambda img, jpeg, s: got.append((img.shape, s)) or {"message": "ok"},
                            lambda ev: {"echo": ev["type"]}, port=port, host_ip=IP)
    srv.start()
    srv.got = got
    yield srv
    srv.stop()


def _req(srv, method, path, body=None, headers=None, source=None):
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE  # self-signed, like the phone's one-time warning
    c = http.client.HTTPSConnection(IP, srv.port, context=ctx, timeout=10, source_address=(source, 0) if source else None)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    c.close()
    return r, data


def _jpeg(w=320, h=240):
    return cv2.imencode(".jpg", np.full((h, w, 3), 128, np.uint8))[1].tobytes()


def test_no_token_is_forbidden(server):
    assert _req(server, "GET", "/")[0].status == 403
    assert _req(server, "GET", "/?t=wrong")[0].status == 403
    assert _req(server, "POST", "/frame", _jpeg())[0].status == 403


def test_page_has_strict_headers(server):
    r, body = _req(server, "GET", f"/?t={server.token}")
    assert r.status == 200
    csp = r.getheader("Content-Security-Policy")
    assert "script-src 'nonce-" in csp and "frame-ancestors 'none'" in csp
    nonce = csp.split("'nonce-")[1].split("'")[0]
    assert f'nonce="{nonce}"'.encode() in body
    assert r.getheader("X-Frame-Options") == "DENY" and r.getheader("Cache-Control") == "no-store"
    assert _req(server, "GET", f"/phone.py?t={server.token}")[0].status == 404  # no files from disk


def test_frame_and_event(server):
    r, data = _req(server, "POST", f"/frame?t={server.token}", _jpeg(), {"X-Meta": json.dumps({"alpha": 90, "beta": "evil", "gamma": 500, "zero": 1700000000000})})
    assert r.status == 200 and json.loads(data) == {"message": "ok"}
    assert server.got[0] == ((240, 320, 3), {"alpha": 90.0, "beta": None, "gamma": None, "zero": 1.7e12})  # out of range = dropped
    r, data = _req(server, "POST", f"/event?t={server.token}", json.dumps({"type": "pause"}))
    assert json.loads(data) == {"echo": "pause"}
    assert _req(server, "POST", f"/event?t={server.token}", b"[1,2]")[0].status == 400


def test_bad_images_are_refused(server):
    t = server.token
    assert _req(server, "POST", f"/frame?t={t}", b"not an image")[0].status == 400
    png = cv2.imencode(".png", np.zeros((10, 10, 3), np.uint8))[1].tobytes()
    assert _req(server, "POST", f"/frame?t={t}", png)[0].status == 400  # JPEG only
    big = _jpeg(5000, 16)  # tiny file, too many pixels on one side
    assert _req(server, "POST", f"/frame?t={t}", big)[0].status == 400
    r, _ = _req(server, "POST", f"/frame?t={t}", b"x", {"Content-Length": str(phone.MAX_FRAME + 1)})
    assert r.status == 413


def test_second_device_is_rejected(server):
    assert _req(server, "POST", f"/event?t={server.token}", json.dumps({"type": "hello"}))[0].status == 200
    try:
        r, _ = _req(server, "POST", f"/event?t={server.token}", json.dumps({"type": "hello"}), source="127.0.0.2")
    except OSError:
        pytest.skip("this OS can't send from a second loopback address")
    assert r.status == 409


def test_stop_invalidates_the_qr(server):
    old = server.token
    server.stop()
    assert server.token != old


def test_the_network_hint_fits_the_system(monkeypatch, tmp_path):
    monkeypatch.setattr(syscheck, "lan_ip", lambda: "192.168.1.2")
    for system, word in (("Windows", "Allow on private networks"), ("Linux", "ufw allow 8443/tcp")):
        monkeypatch.setattr(syscheck.platform, "system", lambda system=system: system)
        (hint,) = (r["fix"] for r in syscheck.check_pc(tmp_path) if r["name"] == "Network for phone")
        assert word in hint

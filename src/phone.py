"""Phone pairing: a small HTTPS server on the LAN. The phone opens the page from a QR code and streams camera frames;
each reply carries the guidance to draw. Nothing goes to the internet.

Security: LAN address only, private-network clients only, random one-time token in the QR, first phone to connect
owns the session, strict size limits and timeouts, no files served from disk, strict browser security headers.
"""

from __future__ import annotations

import datetime
import hmac
import io
import ipaddress
import json
import logging
import secrets
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

import syscheck
from util import app_data_dir, atomic_write_bytes

log = logging.getLogger(__name__)
PAGE = Path(__file__).with_name("phone.html")
MAX_FRAME = 8 * 1024 * 1024
MAX_EVENT = 64 * 1024


def ensure_cert(ip: str) -> tuple[Path, Path]:
    """Self-signed certificate for this LAN IP (phones require HTTPS for camera access). Renewed when the IP changes."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    d = app_data_dir() / "cert"
    d.mkdir(exist_ok=True)
    cert_p, key_p = d / "cert.pem", d / "key.pem"
    now = datetime.datetime.now(datetime.UTC)
    if cert_p.exists() and key_p.exists():
        try:
            c = x509.load_pem_x509_certificate(cert_p.read_bytes())
            ips = c.extensions.get_extension_for_class(x509.SubjectAlternativeName).value.get_values_for_type(x509.IPAddress)
            if ipaddress.ip_address(ip) in ips and c.not_valid_after_utc > now + datetime.timedelta(days=7):
                return cert_p, key_p
        except Exception:
            pass
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Photogrammetry (this PC)")])
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=365))
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address(ip))]), critical=False)
            .sign(key, hashes.SHA256()))
    atomic_write_bytes(key_p, key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
    atomic_write_bytes(cert_p, cert.public_bytes(serialization.Encoding.PEM))
    return cert_p, key_p


def _jpeg_size_ok(data: bytes, max_side: int = 4096) -> bool:
    """Is it a JPEG of a sensible size? Only the header is read, so a hostile picture can't fill the memory."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as im:  # reads the header only
            return im.format == "JPEG" and 0 < max(im.size) <= max_side
    except Exception:
        return False


def _num(v, lo, hi):
    """A number from the phone, or None when it is none or outside lo to hi."""
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if lo <= f <= hi and np.isfinite(f) else None


class PhoneServer:
    """on_frame(bgr, jpeg_bytes, sensors) -> dict and on_event(dict) -> dict are called from server threads."""

    def __init__(self, on_frame, on_event, port: int = 8443, host_ip: str | None = None):
        self.on_frame, self.on_event, self.port = on_frame, on_event, port
        self.ip = host_ip or syscheck.lan_ip()
        self.token = secrets.token_urlsafe(16)
        self.owner: str | None = None
        self.httpd: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None
        self.connected = False

    @property
    def url(self) -> str:
        """The address in the QR code, with the one-time code."""
        return f"https://{self.ip}:{self.port}/?t={self.token}"

    def start(self) -> str:
        """Start listening on the local network. Returns the address; raises RuntimeError without a network."""
        if not self.ip:
            raise RuntimeError("No Wi-Fi/LAN address found. Connect the PC and the phone to the same Wi-Fi.")
        cert, key = ensure_cert(self.ip)
        handler = type("Handler", (_Handler,), {"app": self})
        self.httpd = ThreadingHTTPServer((self.ip, self.port), handler)  # bound to the LAN address only
        self.httpd.daemon_threads = True
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(cert, key)
        self.httpd.socket = ctx.wrap_socket(self.httpd.socket, server_side=True)
        self.thread = threading.Thread(target=self.httpd.serve_forever, name="phone-server", daemon=True)
        self.thread.start()
        log.info("phone server on %s:%d", self.ip, self.port)
        return self.url

    def stop(self) -> None:
        """Stop listening, and make the old QR code useless."""
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()
            self.httpd = None
        self.owner, self.connected = None, False
        self.token = secrets.token_urlsafe(16)  # old QR codes stop working


class _Handler(BaseHTTPRequestHandler):
    """Answers the phone: the page itself, camera frames and button presses. Every request is checked first."""

    app: PhoneServer
    server_version = "Photogrammetry"
    sys_version = ""
    timeout = 15  # drop slow / stuck connections

    def log_message(self, fmt, *args):  # never log the token (it is in the query string)
        """Log the path only, never the one-time code."""
        log.debug("phone %s %s", self.command, urlsplit(self.path).path)

    def end_headers(self):
        """Add the security headers to every answer."""
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Permissions-Policy", "camera=(self), microphone=(), geolocation=()")
        super().end_headers()

    def _send(self, code: int, body: bytes, ctype: str = "application/json", extra: dict | None = None):
        """Send an answer with its length and type."""
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        """Send an object as JSON."""
        self._send(code, json.dumps(obj).encode())

    def _allowed(self) -> bool:
        """Private network, right code, and the same phone as before? If not, the refusal is already sent."""
        client = self.client_address[0]
        try:
            if not ipaddress.ip_address(client).is_private:
                self._json({"error": "forbidden"}, 403)
                return False
        except ValueError:
            self._json({"error": "forbidden"}, 403)
            return False
        token = parse_qs(urlsplit(self.path).query).get("t", [""])[0]
        if not hmac.compare_digest(token.encode(), self.app.token.encode()):
            self._json({"error": "forbidden"}, 403)
            return False
        if self.app.owner is None:
            self.app.owner = client
        elif self.app.owner != client:
            self._json({"error": "Another phone is already connected"}, 409)
            return False
        return True

    def _body(self, limit: int) -> bytes | None:
        """The request's body, or None (refusal sent) when it is larger than `limit` or its length is missing."""
        try:
            n = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._json({"error": "length required"}, 411)
            return None
        if not 0 < n <= limit:
            self._json({"error": "too large"}, 413)
            return None
        return self.rfile.read(n)

    def do_GET(self):
        """The capture page, the only page there is."""
        if urlsplit(self.path).path != "/":
            self._json({"error": "not found"}, 404)
            return
        if not self._allowed():
            return
        nonce = secrets.token_urlsafe(12)
        html = PAGE.read_text("utf-8").replace("<script>", f'<script nonce="{nonce}">')
        csp = (f"default-src 'self'; script-src 'nonce-{nonce}'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; "
               "media-src 'self' blob: mediastream:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self._send(200, html.encode("utf-8"), "text/html; charset=utf-8", {"Content-Security-Policy": csp})

    def do_POST(self):
        """/frame: a camera picture, answered with the guidance. /event: a button on the phone was pressed."""
        path = urlsplit(self.path).path
        if path not in ("/frame", "/event"):
            self._json({"error": "not found"}, 404)
            return
        if not self._allowed():
            return
        self.app.connected = True
        try:
            if path == "/frame":
                data = self._body(MAX_FRAME)
                if data is None:
                    return
                raw_meta = self.headers.get("X-Meta", "{}")[:4096]
                try:
                    m = json.loads(raw_meta)
                except ValueError:
                    m = {}
                sensors = {"alpha": _num(m.get("alpha"), 0, 360), "beta": _num(m.get("beta"), -180, 180), "gamma": _num(m.get("gamma"), -90, 90),
                           "zero": _num(m.get("zero"), 0, 1e15)}
                if not _jpeg_size_ok(data):  # check the header before decoding: no decompression bombs
                    self._json({"error": "bad image"}, 400)
                    return
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None or max(img.shape[:2]) > 4096:
                    self._json({"error": "bad image"}, 400)
                    return
                self._json(self.app.on_frame(img, data, sensors))
            else:
                data = self._body(MAX_EVENT)
                if data is None:
                    return
                try:
                    ev = json.loads(data)
                except ValueError:
                    self._json({"error": "bad json"}, 400)
                    return
                if not isinstance(ev, dict) or not isinstance(ev.get("type"), str):
                    self._json({"error": "bad event"}, 400)
                    return
                self._json(self.app.on_event(ev) or {})
        except Exception:
            log.exception("phone request failed")
            self._json({"error": "internal"}, 500)


def session_handlers(sess, on_hello=None):
    """Glue a CaptureSession to the server callbacks (shared by the CLI and the desktop app)."""

    def on_frame(img, jpeg, sensors):
        return sess.process(img, jpeg, sensors)

    def on_event(ev):
        t = ev["type"]
        if t == "hello":
            w, h = int(_num(ev.get("width"), 1, 8192) or 0), int(_num(ev.get("height"), 1, 8192) or 0)
            label = str(ev.get("label", ""))[:120]
            sess.set_camera(label, w, h)
            check = syscheck.check_phone({"width": w, "height": h, "sensors": bool(ev.get("sensors")), "label": label})
            if on_hello:
                on_hello(check)
            return {"check": check}
        if t == "pause":
            sess.pause(True)
        elif t == "resume":
            sess.pause(False)
        elif t == "next":
            sess.next_step()
        elif t == "skip_calibration":
            sess.skip_calibration()
        elif t == "finish":
            missing = sess.incomplete_steps() if sess.mode == "scan" else []
            if missing and not ev.get("force"):
                return {"confirm": f"Steps {', '.join(map(str, missing))} are not complete. Finish anyway?"}
            sess.finished = True
        return {"ok": True}

    return on_frame, on_event


def qr_image(text: str, size: int = 360) -> np.ndarray:
    """QR code as a BGR image (no PIL needed)."""
    import qrcode

    q = qrcode.QRCode(border=2, error_correction=qrcode.constants.ERROR_CORRECT_M)
    q.add_data(text)
    q.make(fit=True)
    m = np.array(q.get_matrix(), np.uint8)
    img = np.where(m, 0, 255).astype(np.uint8)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

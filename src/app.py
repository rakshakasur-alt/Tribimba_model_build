"""Desktop app (PySide6). A front end over main.py: builds, imports and exports run as child processes
(--progress-json), so the window never freezes and a crash in the heavy work can't take it down.
Live capture runs inside the app (phone server threads / a webcam QThread); the view is refreshed by a timer.
"""

from __future__ import annotations

import sys

if len(sys.argv) > 1 and sys.argv[1] == "--cli":  # packaged app: the same exe runs the command line for child jobs
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    import main as _cli

    sys.exit(_cli.main())

import hashlib  # noqa: E402
import json  # noqa: E402
import logging  # noqa: E402
import os  # noqa: E402
import shutil  # noqa: E402
import struct  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
import zipfile  # noqa: E402
from pathlib import Path  # noqa: E402

os.environ["OPENBLAS_NUM_THREADS"] = "2"  # before numpy loads (live capture): ~60 MB per thread saved; builds set their own
os.environ["OPENCV_OPENCL_RUNTIME"] = "disabled"  # see power.setup

from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QRect, QSettings, QSize, Qt, QThread, QTimer, QUrl, Signal, qVersion  # noqa: E402
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QImage, QImageReader, QKeySequence, QPainter, QPixmap, QVector3D  # noqa: E402
from PySide6.QtNetwork import QLocalServer, QLocalSocket  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QRubberBand,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QSystemTrayIcon,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

import addons  # noqa: E402
import params  # noqa: E402
import syscheck  # noqa: E402
import updater  # noqa: E402
from util import APP_NAME, STAGES, __version__, app_data_dir, atomic_write_bytes, atomic_write_json, default_scans_dir, read_json, safe_name, scrub, setup_logging  # noqa: E402

log = logging.getLogger("app")
HERE = Path(getattr(sys, "_MEIPASS", Path(__file__).parent))
GPU_WORKS = sys.platform == "win32"  # the AI models reach the graphics card through DirectX
ROOT = HERE if getattr(sys, "frozen", False) else HERE.parent  # the documents: packed next to the program, or one folder above src/
FORMATS = ["ply", "glb", "obj", "usdz", "stl", "3mf"]
DEFAULT_FORMATS = ["ply", "glb", "stl"]  # same as export.DEFAULT (the app does not import export at start)
# minutes for 80 photos: a fast PC with its graphics card, the same on two cores without the card, a slow PC (measured, Normal and full power: 2.4 and 3.7)
EST_MIN = {("draft", "full"): (2, 3, 6), ("draft", "balanced"): (3, 3, 8), ("draft", "cool"): (4, 5, 12),
           ("normal", "full"): (3, 4, 9), ("normal", "balanced"): (4, 5, 11), ("normal", "cool"): (6, 7, 18),
           ("high", "full"): (4, 5, 12), ("high", "balanced"): (5, 6, 15), ("high", "cool"): (8, 9, 24)}
STATUS_TEXT = {"ok": "✓ OK", "warn": "! Check", "fail": "✗ Problem"}


def settings() -> QSettings:
    """The app's saved settings (in the registry on Windows)."""
    return QSettings(APP_NAME, APP_NAME)


def scans_dir() -> Path:
    """The folder of the scans, as picked in Settings (made when missing)."""
    p = Path(settings().value("scans_dir", str(default_scans_dir())))
    p.mkdir(parents=True, exist_ok=True)
    return p


def square_mm() -> float:
    """Size of a printed mat square, from the bar the user measured."""
    return float(settings().value("square_mm", 50.0))


def port() -> int:
    """The port the phone link listens on."""
    return int(settings().value("port", 8443))


def cli(args: list[str]) -> tuple[str, list[str]]:
    """Program and arguments that run a command of main.py: with Python from source, with this same .exe when packaged."""
    if getattr(sys, "frozen", False):
        return sys.executable, ["--cli", *args]
    return sys.executable, [str(Path(__file__).with_name("main.py")), *args]


def open_path(p: Path) -> None:
    """Open a file or folder with the program the system has for it."""
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))


def to_pixmap(bgr) -> QPixmap:
    """An OpenCV picture (BGR) as a Qt one."""
    import cv2

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())


def thumb(path: Path, size: int = 160) -> QIcon:
    """A small picture of a photo, turned the right way up. Read at that size, so a long list stays quick."""
    r = QImageReader(str(path))
    r.setAutoTransform(True)
    s = r.size()
    if s.isValid() and s.width() > 0:
        r.setScaledSize(s.scaled(size, size, Qt.AspectRatioMode.KeepAspectRatio))
    return QIcon(QPixmap.fromImage(r.read()))


def is_scan(p: Path) -> bool:
    """Is this a scan folder? As ingest.is_scan, without loading OpenCV."""
    return (p / "scan.json").is_file()


def titled(title: str, w: QWidget) -> QWidget:
    """A panel with its name on top (Projects, Images, 3D view)."""
    box = QWidget()
    lay = QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(QLabel(f"<b>{title}</b>"))
    lay.addWidget(w, 1)
    return box


# ---------------------------------------------------------------- background work


VERDICTS = {  # report["verdict"]["status"] -> in the scan list, above the size, its colour (readable on light and dark)
    "good": ("✓ Good", "✓ Good: matches the photos", "#2e9e4f"),
    "usable": ("! Usable", "! Usable, with the problems below", "#c98500"),
    "failed": ("✗ Failed", "✗ Failed: this model is not right", "#e0483e"),
    None: ("Built", "Not checked: build it again to check it", "#888888"),  # built before the check existed
}


def problems(rep: dict) -> list[str]:
    """What the check found, first in the latest build if that one was thrown away."""
    return (rep.get("rejected_build") or rep.get("verdict") or {}).get("problems", [])


def verdict_html(rep: dict) -> str:
    """The check's verdict in its colour, for the panel next to the model."""
    _, text, colour = VERDICTS[(rep.get("verdict") or {}).get("status")]
    kept = f"<br>The build of {rep['rejected_build']['date']} failed, so this earlier model was kept." if rep.get("rejected_build") else ""
    return f"<b style='color:{colour}'>{text}</b>{kept}<br><br>"


def outcome(rep: dict) -> tuple[str, bool]:
    """After a build: the line to show, and whether it went wrong."""
    if rep.get("rejected_build"):
        return "The new model failed the check. Your earlier model was kept.", True
    status = (rep.get("verdict") or {}).get("status")
    if status == "failed":
        return "The model failed the check.", True
    return ("Done, with problems to look at" if status == "usable" else "Done"), False


class Job(QObject):
    """One child process running main.py with --progress-json. Emits each JSON line."""

    line = Signal(dict)
    finished = Signal(int, str)  # exit code, error message

    def __init__(self, args: list[str], parent=None):
        super().__init__(parent)
        self.p = QProcess(self)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        self.p.setProcessEnvironment(env)
        self.p.readyReadStandardOutput.connect(self._read)
        self.p.finished.connect(self._done)
        self.p.errorOccurred.connect(lambda e: log.warning("job error %s", e))
        self.error, self.buf, self.args = "", b"", args
        self.cancelled = False

    def start(self) -> None:
        """Start the process."""
        prog, args = cli(self.args + ["--progress-json"])
        self.p.start(prog, args)

    def pid(self) -> int:
        """Its process id, for the memory shown in the status bar."""
        return int(self.p.processId())

    def cancel(self) -> None:
        """Stop it at once. Finished stages are on the disk, so the next run goes on from there."""
        self.cancelled = True
        self.p.kill()  # finished stages are cached on disk; the next run resumes

    def _read(self):
        """Take the finished lines from the pipe and pass each JSON one on. A half line waits for its rest."""
        self.buf += bytes(self.p.readAllStandardOutput())
        *lines, self.buf = self.buf.split(b"\n")
        for raw in lines:
            raw = raw.strip()
            if raw.startswith(b"{"):
                try:
                    d = json.loads(raw)
                except ValueError:
                    continue
                if d.get("event") == "error":
                    self.error = d.get("message", "")
                self.line.emit(d)

    def _done(self, code, _status):
        """The process ended: without a message of its own, the last line of its errors is the reason."""
        self._read()
        if code != 0 and not self.error and not self.cancelled:
            err = bytes(self.p.readAllStandardError()).decode("utf-8", "replace").strip().splitlines()
            self.error = err[-1] if err else "The job stopped unexpectedly. Details are in the log."
        self.finished.emit(code, self.error)


class Worker(QThread):
    """Runs one function outside the window's thread: done carries its result, failed its error."""

    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, *args):
        super().__init__()
        self.fn, self.args = fn, args

    def run(self):
        """Called by Qt in the new thread."""
        try:
            self.done.emit(self.fn(*self.args))
        except Exception as e:
            log.exception("background task failed")
            self.failed.emit(str(e))


def run_job_dialog(parent, args: list[str], title: str) -> list[dict] | None:
    """Modal progress for short jobs (import, export, add-on install). Returns the events, or None on failure."""
    dlg = QProgressDialog(title, "Cancel", 0, 100, parent)
    dlg.setWindowTitle(APP_NAME)
    dlg.setWindowModality(Qt.WindowModality.WindowModal)
    dlg.setMinimumDuration(0)
    events, result = [], {}
    job = Job(args, parent)
    job.line.connect(lambda d: (dlg.setValue(int(d["pct"])), dlg.setLabelText(f"{title}\n{d.get('name', '')}")) if "pct" in d else events.append(d))
    def finished(code, err):
        result.update(code=code, err=err)
        dlg.canceled.disconnect(job.cancel)  # closing a QProgressDialog emits 'canceled'; this is not a user cancel
        dlg.close()

    job.finished.connect(finished)
    dlg.canceled.connect(job.cancel)
    job.start()
    dlg.exec()
    while "code" not in result:
        QApplication.processEvents()
        time.sleep(0.02)
    if result["code"] != 0:
        if not job.cancelled:
            QMessageBox.warning(parent, APP_NAME, result["err"] or "That did not work.")
        return None
    return events


# ---------------------------------------------------------------- live view (capture + calibrate)


class WebcamThread(QThread):
    """Feeds the webcam's pictures to a capture session."""

    failed = Signal(str)

    def __init__(self, sess, index: int):
        super().__init__()
        self.sess, self.index = sess, index

    def run(self):
        """Called by Qt in the new thread; ends with the session, the camera or the window."""
        import cv2

        cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            self.failed.emit(f"Webcam {self.index} could not be opened. Is another program using it?")
            return
        try:
            ok, frame = cap.read()
            if ok:
                self.sess.set_camera(f"webcam-{self.index}", frame.shape[1], frame.shape[0])
            while ok and not self.isInterruptionRequested() and not self.sess.finished:
                self.sess.process(frame)
                ok, frame = cap.read()
        finally:
            cap.release()


class LiveView(QLabel):
    """Shows the QR code or the mirrored camera view; dragging a box marks the item (imports only: live capture
    finds the item by itself)."""

    boxed = Signal(tuple)

    def __init__(self, drag: bool = True):
        super().__init__()
        self.drag = drag
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(640, 400)
        self.setStyleSheet("background:#1e2228;color:#ddd")
        self.band = QRubberBand(QRubberBand.Shape.Rectangle, self)
        self.origin = None
        self.frame_rect = QRect()
        self.frame_size = (1, 1)

    def show_frame(self, pix: QPixmap, frame_size):
        """Show a picture as large as it fits. frame_size: its real size, to turn mouse positions into its pixels."""
        scaled = pix.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.frame_size = frame_size
        x, y = (self.width() - scaled.width()) // 2, (self.height() - scaled.height()) // 2
        self.frame_rect = QRect(x, y, scaled.width(), scaled.height())
        self.setPixmap(scaled)

    def mousePressEvent(self, e):
        """Begin to draw a box."""
        if not self.drag:
            return
        self.origin = e.position().toPoint()
        self.band.setGeometry(QRect(self.origin, QSize()))
        self.band.show()

    def mouseMoveEvent(self, e):
        """Draw it out."""
        if self.origin is not None:
            self.band.setGeometry(QRect(self.origin, e.position().toPoint()).normalized())

    def mouseReleaseEvent(self, e):
        """Report the box in pixels of the picture. A plain click means a box around that spot."""
        if self.origin is None or self.frame_rect.isEmpty():
            return
        r = self.band.geometry().intersected(self.frame_rect)
        self.band.hide()
        self.origin = None
        fx = self.frame_size[0] / self.frame_rect.width()
        if r.width() < 5 or r.height() < 5:  # a click: box of 30% of the view around it
            side = 0.3 * min(self.frame_rect.width(), self.frame_rect.height())
            c = e.position().toPoint()
            r = QRect(int(c.x() - side / 2), int(c.y() - side / 2), int(side), int(side)).intersected(self.frame_rect)
        self.boxed.emit(((r.x() - self.frame_rect.x()) * fx, (r.y() - self.frame_rect.y()) * fx, r.width() * fx, r.height() * fx))


ITEM_KINDS = {
    "Normal": "",
    "Plain": "One colour, hardly any print: put the mat, a newspaper or other printed paper under it, and don't move the two against each other. "
             "The pattern shows the app where each photo was taken.",
    "Shiny": "Polished metal, glazed or lacquered: reflections move as you walk, so the surface comes out rough. A thin coat of washable matte spray or "
             "baby powder fixes that, if the item can take it. Without it, expect the overall shape only. Use soft light and no flash.",
    "See-through": "Glass or clear plastic: the camera sees what is behind it, so without a thin coat of washable matte spray or powder expect the "
                   "outer shape at best, often less. Put printed paper under it.",
}


class CaptureDialog(QDialog):
    """New scan / Add photos / Calibrate: pick Phone or Webcam, then a live mirror with the guidance overlay."""

    def __init__(self, parent, mode: str = "scan", into: Path | None = None):
        super().__init__(parent)
        import capture

        self.capture_mod, self.mode, self.into = capture, mode, into
        self.sess = self.srv = self.thread = None
        self.folder, self.result_text = into, ""
        self.phone_check = None
        self.setWindowTitle({"scan": "New scan", "calibrate": "Calibrate camera"}[mode] if not into else f"Add photos to {into.name}")
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.name = QLineEdit(time.strftime("Scan %Y-%m-%d %H%M"))
        if mode == "scan" and not into:
            form.addRow("Scan name", self.name)
        self.no_mat = QCheckBox("I don't have the mat (no calibration; type one measurement after the build)")
        self.no_mat.setChecked(settings().value("no_mat", "false") == "true")
        if mode == "scan":
            form.addRow("", self.no_mat)
        self.src_phone, self.src_cam = QRadioButton("Phone (scan a QR code)"), QRadioButton("Webcam")
        self.src_phone.setChecked(True)
        self.cam_index = QSpinBox()
        self.cam_index.setRange(0, 9)
        row = QHBoxLayout()
        for w in (self.src_phone, self.src_cam, QLabel("number"), self.cam_index):
            row.addWidget(w)
        row.addStretch()
        form.addRow("Source", row)
        self.kind_tip = QLabel(wordWrap=True)
        self.kind_tip.hide()
        if mode == "scan" and not into:
            kinds, self.kinds = QHBoxLayout(), QButtonGroup(self)
            for text, tip in ITEM_KINDS.items():
                b = QRadioButton(text, checked=not tip)
                b.toggled.connect(lambda on, tip=tip: on and (self.kind_tip.setText(tip), self.kind_tip.setVisible(bool(tip))))
                self.kinds.addButton(b)
                kinds.addWidget(b)
            kinds.addStretch()
            form.addRow("The item is", kinds)
        lay.addLayout(form)
        lay.addWidget(self.kind_tip)
        hint = ("Point the camera at the mat and move slowly around it. Photos are taken and the calibration finishes on its own." if mode == "calibrate" else
                "Put the item in the middle of the mat. A new camera calibrates itself first (point it at the mat). "
                "Then point the camera so the item sits inside the white frame (it never moves; it turns green when the item is recognised). "
                "Step 1 with the phone upright, steps 2–3 sideways; photos are taken automatically.")
        lay.addWidget(QLabel(hint))
        self.view = LiveView(drag=False)
        self.view.setText("Press Start")
        lay.addWidget(self.view, 1)
        self.banner = QLabel()
        self.banner.setWordWrap(True)
        self.banner.hide()
        self.cal_btn = QPushButton("Skip calibration")
        self.cal_btn.setToolTip("Sizes will be estimated instead (a note goes in the report)")
        self.cal_btn.hide()
        self.cal_btn.clicked.connect(lambda: self.sess and self.sess.skip_calibration())
        brow = QHBoxLayout()
        brow.addWidget(self.banner, 1)
        brow.addWidget(self.cal_btn)
        lay.addLayout(brow)
        self.status = QLabel("")
        lay.addWidget(self.status)
        btns = QHBoxLayout()
        self.start_btn, self.pause_btn = QPushButton("Start"), QPushButton("Pause")
        self.finish_btn, self.close_btn = QPushButton("Finish"), QPushButton("Disconnect")
        self.pause_btn.setEnabled(False)
        self.finish_btn.setEnabled(False)
        for b in (self.start_btn, self.pause_btn, self.finish_btn, self.close_btn):
            btns.addWidget(b)
        lay.addLayout(btns)
        self.start_btn.clicked.connect(self.start)
        self.pause_btn.clicked.connect(self._pause)
        self.finish_btn.clicked.connect(self.finish)
        self.close_btn.clicked.connect(self.reject)
        self.timer = QTimer(self, interval=60, timeout=self._tick)
        self.resize(900, 720)

    def start(self):
        """Make the scan and start the phone link or the webcam."""
        import ingest
        import phone

        try:
            if self.mode == "scan" and not self.folder:
                self.folder = ingest.create_scan(scans_dir(), self.name.text() or "Scan", {"type": "phone" if self.src_phone.isChecked() else "webcam"})
            source = "phone" if self.src_phone.isChecked() else "webcam"
            self.sess = self.capture_mod.CaptureSession(self.folder, source, self.mode, square_mm(),
                                                        diagnostics=settings().value("diagnostics", "false") == "true")
            if self.mode == "scan":
                settings().setValue("no_mat", "true" if self.no_mat.isChecked() else "false")
                if self.no_mat.isChecked():
                    self.sess.skip_calibration()  # calibration needs the mat
            if source == "phone":
                self.srv = phone.PhoneServer(*phone.session_handlers(self.sess, on_hello=self._hello), port=port())
                url = self.srv.start()
                self.qr = to_pixmap(phone.qr_image(url, 360))
            else:
                self.thread = WebcamThread(self.sess, self.cam_index.value())
                self.thread.failed.connect(lambda m: QMessageBox.warning(self, APP_NAME, m))
                self.thread.start()
        except (OSError, RuntimeError) as e:
            QMessageBox.warning(self, APP_NAME, f"Could not start: {e}\nTry Tools → Check my PC.")
            return
        self.start_btn.setEnabled(False)
        self.no_mat.setEnabled(False)
        self.src_phone.setEnabled(False)
        self.src_cam.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.finish_btn.setEnabled(True)
        self.timer.start()

    def _hello(self, check):
        """The phone said what it can do."""
        self.phone_check = check  # from a server thread; shown by the timer

    def _pause(self):
        """Pause or resume."""
        self.sess.pause(not self.sess.paused)
        self.pause_btn.setText("Resume" if self.sess.paused else "Pause")

    def _tick(self):
        """Refresh the picture, the ring and the message, several times a second."""
        s = self.sess
        if s is None:
            return
        frame = s.last_frame
        if frame is None:
            if self.srv:
                self.view.setPixmap(self.qr)
                self.status.setText("Waiting for phone… Scan the QR code (same Wi-Fi) and accept the one-time certificate warning.")
            else:
                self.status.setText("Starting camera…")
            return
        st = dict(s.state)
        if self.srv and self.srv.connected and hasattr(self.parent(), "phone_lbl"):
            self.parent().phone_lbl.setText(f"Phone: connected {time.strftime('%H:%M')}")
        self.view.show_frame(to_pixmap(self.capture_mod.draw_overlay(frame.copy(), st)), (frame.shape[1], frame.shape[0]))
        phone_txt = ""
        if self.phone_check:
            phone_txt = " · Phone: " + ", ".join(c["value"] for c in self.phone_check)
        calibrating = st.get("mode") == "calibrate"
        if calibrating:
            self.status.setText(f"Calibration · {st.get('message', '')}{phone_txt}")
        else:
            self.status.setText(f"Step {st.get('step')} of 3 · {st.get('step_name')} · {st.get('message', '')} · saved {st.get('saved', 0)} · "
                                f"overall {st.get('overall', 0)}%{phone_txt}" + (" · Connected" if self.srv and self.srv.connected else ""))
        if self.mode == "scan":
            just_done = bool(s.calib_result) and not s.gallery
            self.banner.setVisible(calibrating or just_done)
            self.cal_btn.setVisible(calibrating)
            if calibrating:
                self.banner.setText("New camera: calibrating it first, on this connection. Point it at the mat and move slowly around it "
                                    f"(the item can stay). {st.get('calib_views') or 0} of {st.get('calib_target')} photos, taken automatically.")
            elif just_done:
                self.banner.setText(f"Camera calibrated ✓ accuracy {s.calib_result['rms_px']:.2f} px. Now point it so the item sits inside the white frame.")
        if s.finished:
            self.finish(confirmed=True)

    def finish(self, confirmed=False):
        """End the scan or calibration. Asks first when a step is not complete, unless confirmed."""
        if self.sess is None:
            return self.reject()
        if self.mode == "scan" and not confirmed:
            missing = self.sess.incomplete_steps()
            if missing and QMessageBox.question(self, APP_NAME, f"Steps {', '.join(map(str, missing))} are not complete. Finish anyway?") != QMessageBox.StandardButton.Yes:
                return
        self.timer.stop()
        self._stop()
        if self.mode == "calibrate":
            from util import UserError

            try:
                prof = self.sess.finish_calibration()
            except UserError as e:
                QMessageBox.warning(self, APP_NAME, str(e))
                return self.reject()
            good = "✓ (good < 1 px)" if prof["rms_px"] < 1 else "— high, retake with sharper photos"
            self.result_text = f"Accuracy {prof['rms_px']:.2f} px {good}. Saved as profile '{prof['name']}'."
            QMessageBox.information(self, APP_NAME, self.result_text)
        self.accept()

    def _stop(self):
        """Switch the phone link or the webcam off."""
        if self.srv:
            self.srv.stop()
            self.srv = None
            if hasattr(self.parent(), "phone_lbl"):
                self.parent().phone_lbl.setText("Phone: not connected · Pair…")
        if self.thread:
            self.thread.requestInterruption()
            self.thread.wait(3000)
            self.thread = None

    def reject(self):
        """The window is closed: switch everything off too."""
        self.timer.stop()
        self._stop()
        super().reject()


# ---------------------------------------------------------------- dialogs


class KnownSizeDialog(QDialog):
    """One ruler measurement gives the model its real size (without the mat), or replaces the mat's size."""

    UNITS = {"cm": 10.0, "mm": 1.0, "inch": 25.4}
    CLEAR = 2  # exec() result: forget the typed size

    def __init__(self, parent, intro: str = "", can_clear: bool = False):
        super().__init__(parent)
        self.setWindowTitle("Real size")
        lay = QVBoxLayout(self)
        text = QLabel(intro + "Measure one side of the real item with a ruler and type it here. Other sizes follow from the model.\n"
                      "Width and depth follow the red (X) and green (Y) axes in the 3D view. Without the mat these may not line up "
                      "with the item's sides, so height or the longest side is safer.")
        text.setWordWrap(True)
        lay.addWidget(text)
        row = QHBoxLayout()
        self.dim = QComboBox()
        for label, key in (("height", "height"), ("longest side", "longest"), ("width (X, red axis)", "width"), ("depth (Y, green axis)", "depth")):
            self.dim.addItem(label, key)
        self.val = QDoubleSpinBox()
        self.val.setRange(0.1, 10000.0)
        self.val.setDecimals(1)
        self.val.setValue(10.0)
        self.unit = QComboBox()
        self.unit.addItems(list(self.UNITS))
        for w in (self.dim, self.val, self.unit):
            row.addWidget(w)
        lay.addLayout(row)
        bb = QDialogButtonBox()
        bb.addButton("Apply", QDialogButtonBox.ButtonRole.AcceptRole)
        if can_clear:
            clear = bb.addButton("Clear the typed size", QDialogButtonBox.ButtonRole.ResetRole)
            clear.clicked.connect(lambda: self.done(self.CLEAR))
        bb.addButton("Later", QDialogButtonBox.ButtonRole.RejectRole)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def known(self) -> str:
        """What was typed, as the build wants it: "height=120mm"."""
        return f"{self.dim.currentData()}={self.val.value() * self.UNITS[self.unit.currentText()]:g}mm"


class BoxDialog(QDialog):
    """Drag a box around the item on the first frame (imports have no live tracker)."""

    def __init__(self, parent, image_path: Path):
        super().__init__(parent)
        import ingest

        self.setWindowTitle("Mark the item")
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Drag a box around the item. Skip if the item stands on the mat."))
        self.view = LiveView()
        img = ingest.read_image(image_path)
        self.size_px = (img.shape[1], img.shape[0])
        self.box = None
        self.view.boxed.connect(self._set)
        lay.addWidget(self.view, 1)
        bb = QDialogButtonBox()
        bb.addButton("Use this box", QDialogButtonBox.ButtonRole.AcceptRole)
        bb.addButton("Skip", QDialogButtonBox.ButtonRole.RejectRole)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self.pix = to_pixmap(img)
        self.resize(900, 700)
        QTimer.singleShot(0, lambda: self.view.show_frame(self.pix, self.size_px))

    def _set(self, b):
        """Show the box the user drew."""
        self.box = b
        p = self.pix.copy()
        with QPainter(p) as qp:
            qp.setPen(QColor(80, 220, 120))
            qp.drawRect(*map(int, b))
        self.view.show_frame(p, self.size_px)


class MatDialog(QDialog):
    """Print mat: paper, margin, a preview of the tiles, and what the 100 mm bar really measures."""

    def __init__(self, parent):
        super().__init__(parent)
        import mat

        self.mat = mat
        self.setWindowTitle("Print mat")
        lay = QHBoxLayout(self)
        left = QFormLayout()
        self.paper = QComboBox()
        self.paper.addItems(["A4", "Letter", "A3", "A1", "Custom"])
        self.cw, self.ch = QDoubleSpinBox(), QDoubleSpinBox()
        for s, v in ((self.cw, 500), (self.ch, 500)):
            s.setRange(100, 2000)
            s.setValue(v)
            s.setSuffix(" mm")
        self.margin = QDoubleSpinBox()
        self.margin.setRange(3, 30)
        self.margin.setValue(8)
        self.margin.setSuffix(" mm")
        left.addRow("Paper", self.paper)
        left.addRow("Custom width", self.cw)
        left.addRow("Custom height", self.ch)
        left.addRow("Printer margin", self.margin)
        self.info = QLabel()
        left.addRow(self.info)
        left.addRow(QLabel("Print at 100% / 'Actual size'.\nCut along the dashed lines, tape the tiles\nin number order on the back, keep it flat."))
        self.bar = QDoubleSpinBox()
        self.bar.setRange(90, 110)
        self.bar.setDecimals(1)
        self.bar.setValue(square_mm() * 2)
        self.bar.setSuffix(" mm")
        left.addRow("Your 100 mm bar measures", self.bar)
        b_save, b_open = QPushButton("Save PDF…"), QPushButton("Open PDF")
        b_save.clicked.connect(self.save)
        b_open.clicked.connect(lambda: self.last and open_path(self.last))
        left.addRow(b_save, b_open)
        self.last = None
        w = QWidget()
        w.setLayout(left)
        lay.addWidget(w)
        self.preview = QLabel()
        self.preview.setFixedSize(360, 360)
        lay.addWidget(self.preview)
        for s in (self.paper.currentTextChanged, self.cw.valueChanged, self.ch.valueChanged, self.margin.valueChanged):
            s.connect(self.update_preview)
        self.update_preview()

    def paper_text(self):
        """The paper as mat.paper_size reads it."""
        return f"{self.cw.value():g}x{self.ch.value():g}" if self.paper.currentText() == "Custom" else self.paper.currentText()

    def update_preview(self):
        """Draw the mat with the tiles this paper needs."""
        custom = self.paper.currentText() == "Custom"
        self.cw.setEnabled(custom)
        self.ch.setEnabled(custom)
        try:
            lay = self.mat.layout(self.paper_text(), self.margin.value())
        except ValueError as e:
            self.info.setText(str(e))
            return
        self.info.setText("1 page (single sheet)" if lay["single"] else f"{lay['pages']} tiles ({lay['rows']} × {lay['cols']}) + cover page")
        img = QPixmap(360, 360)
        img.fill(Qt.GlobalColor.white)
        with QPainter(img) as p:
            s = 340 / 500
            board = self.mat.render_board(0.68)
            p.drawImage(10, 10, QImage(board.data, board.shape[1], board.shape[0], board.shape[1], QImage.Format.Format_Grayscale8).copy())
            p.setPen(QColor(220, 40, 40))
            for n, t in enumerate(lay["tiles"]):
                r = QRect(10 + int(t["sx0"] * 50 * s), 10 + int(t["sy0"] * 50 * s), int((t["sx1"] - t["sx0"]) * 50 * s), int((t["sy1"] - t["sy0"]) * 50 * s))
                p.drawRect(r)
                p.drawText(r, Qt.AlignmentFlag.AlignCenter, str(n + 1))
        self.preview.setPixmap(img)

    def save(self):
        """Save the PDF where the user wants it."""
        path, _ = QFileDialog.getSaveFileName(self, "Save mat PDF", str(Path.home() / f"mat_{safe_name(self.paper_text())}.pdf"), "PDF (*.pdf)")
        if path:
            self.mat.make_pdf(self.paper_text(), self.margin.value(), path)
            self.last = Path(path)
            QMessageBox.information(self, APP_NAME, f"Saved {path}")

    def done(self, r):
        """Keep the measured bar when the window closes."""
        settings().setValue("square_mm", round(self.bar.value() / 2, 2))  # 100 mm bar = 2 squares
        super().done(r)


class TableDialog(QDialog):
    """A table of checks, each with what to do about it."""

    def __init__(self, parent, title, lines: list[dict], footer: str = ""):
        super().__init__(parent)
        self.setWindowTitle(title)
        lay = QVBoxLayout(self)
        t = QTableWidget(len(lines), 4)
        t.setHorizontalHeaderLabels(["Check", "Status", "Value", "What to do"])
        for r, ln in enumerate(lines):
            for c, v in enumerate((ln["name"], STATUS_TEXT[ln["status"]], ln["value"], ln["fix"])):
                it = QTableWidgetItem(v)
                if c == 1:
                    it.setForeground(QColor({"ok": "#2e7d32", "warn": "#b26a00", "fail": "#c62828"}[ln["status"]]))
                t.setItem(r, c, it)
        t.resizeColumnsToContents()
        t.horizontalHeader().setStretchLastSection(True)
        lay.addWidget(t)
        if footer:
            lay.addWidget(QLabel(footer))
        copy = QPushButton("Copy")
        copy.clicked.connect(lambda: QApplication.clipboard().setText(syscheck.format_table(lines) + "\n" + footer))
        lay.addWidget(copy)
        self.resize(860, 480)


class AddonsDialog(QDialog):
    """Optional features: install, update or remove them."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("Add-ons")
        self.lay = QVBoxLayout(self)
        self.lay.addWidget(QLabel("Optional features are downloaded only when you click Install (checked against a built-in fingerprint)."))
        self.grid = QGridLayout()
        self.lay.addLayout(self.grid)
        self.online = addons.online()
        self.refresh()

    def refresh(self):
        """Fill the list again."""
        while self.grid.count():
            self.grid.takeAt(0).widget().deleteLater()
        for r, s in enumerate(addons.status()):
            state = f"Installed v{s['installed']}" + (" · update available" if s["update"] else "") if s["installed"] else "Not installed"
            self.grid.addWidget(QLabel(f"<b>{s['title']}</b><br>{s['description']}<br><small>Licence: {s['license']}</small>"), r, 0)
            self.grid.addWidget(QLabel(f"~{s['size_mb']} MB"), r, 1)
            self.grid.addWidget(QLabel(state), r, 2)
            if s["installed"] and not s["update"]:
                b = QPushButton("Remove")
                b.clicked.connect(lambda _=False, n=s["name"]: (QMessageBox.information(self, APP_NAME, addons.remove(n)), self.refresh()))
            else:
                b = QPushButton("Update" if s["update"] else "Install")
                b.setEnabled(self.online and s["available"])
                b.setToolTip("" if self.online else "Needs internet")
                if not s["available"]:
                    b.setToolTip("Not available for this system")
                b.clicked.connect(lambda _=False, n=s["name"], mb=s["size_mb"]: self.install(n, mb))
            self.grid.addWidget(b, r, 3)

    def install(self, name, mb):
        """Ask, then download and install in a process of its own."""
        if QMessageBox.question(self, APP_NAME, f"This needs a ~{mb} MB download. Install now?") != QMessageBox.StandardButton.Yes:
            return
        if run_job_dialog(self, ["addon", "install", name], f"Installing {name}…") is not None:
            addons.register()
            QMessageBox.information(self, APP_NAME, "Installed. Ready to use, no restart needed.")
        self.refresh()


class SettingsDialog(QDialog):
    """The settings that hold for all scans."""

    def __init__(self, parent):
        super().__init__(parent)
        import calibrate

        self.calibrate = calibrate
        self.setWindowTitle("Settings")
        s = settings()
        form = QFormLayout(self)
        self.quality = QComboBox()
        self.quality.addItems(["draft", "normal", "high"])
        self.quality.setCurrentText(s.value("quality", "normal"))
        self.power = QComboBox()
        self.power.addItems(["full", "balanced", "cool"])
        self.power.setCurrentText(s.value("power", "balanced"))
        form.addRow("Default quality", self.quality)
        form.addRow("Default power", self.power)
        self.scans = QLabel(str(scans_dir()))
        b = QPushButton("Change…")
        b.clicked.connect(self.change_scans)
        row = QHBoxLayout()
        row.addWidget(self.scans, 1)
        row.addWidget(b)
        form.addRow("Scans folder", row)
        self.export_mode = QComboBox()
        self.export_mode.addItems(["Scan's out folder", "A fixed folder", "Ask every time"])
        self.export_mode.setCurrentIndex(int(s.value("export_mode", 0)))
        self.export_dir = QLineEdit(s.value("export_dir", ""))
        b2 = QPushButton("Choose…")
        b2.clicked.connect(lambda: self.export_dir.setText(QFileDialog.getExistingDirectory(self, "Export folder") or self.export_dir.text()))
        row2 = QHBoxLayout()
        row2.addWidget(self.export_mode)
        row2.addWidget(self.export_dir, 1)
        row2.addWidget(b2)
        form.addRow("Export location", row2)
        self.port = QSpinBox()
        self.port.setRange(1024, 65535)
        self.port.setValue(port())
        form.addRow("Phone link port", self.port)
        self.profiles = QListWidget()
        for p in calibrate.list_profiles():
            self.profiles.addItem(f"{p['name']} · {p['label']} · {p['width']}×{p['height']} · {p['rms_px']:.2f} px · {p['date']}")
        del_p = QPushButton("Delete selected profile")
        del_p.clicked.connect(self.delete_profile)
        form.addRow("Camera profiles", self.profiles)
        form.addRow("", del_p)
        self.updates = QCheckBox("Check for updates automatically (once a day)")
        self.updates.setChecked(s.value("updates", "true") == "true")
        chk = QPushButton("Check now")
        chk.clicked.connect(lambda: parent.check_updates(force=True))
        row3 = QHBoxLayout()
        row3.addWidget(self.updates)
        row3.addWidget(chk)
        form.addRow("Updates", row3)
        self.diag = QCheckBox("Save capture diagnostics (a guidance log and a small picture every 2 s, in the scan's diagnostics folder)")
        self.diag.setChecked(s.value("diagnostics", "false") == "true")
        self.diag.setToolTip("For troubleshooting capture guidance. Stays on this PC and is deleted with the scan.")
        form.addRow("Troubleshooting", self.diag)
        form.addRow(QLabel("<small>Privacy: everything runs on this PC. The only request the app makes by itself is the update check "
                           "(no personal data). Add-ons download only when you click Install.</small>"))
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.save)
        bb.rejected.connect(self.reject)
        form.addRow(bb)

    def delete_profile(self):
        """Delete the selected camera profile."""
        it = self.profiles.currentItem()
        if it and QMessageBox.question(self, APP_NAME, "Delete this camera profile?") == QMessageBox.StandardButton.Yes:
            self.calibrate.delete_profile(it.text().split(" · ")[0])
            self.profiles.takeItem(self.profiles.row(it))

    def change_scans(self):
        """Pick another folder for the scans, and move the scans there when wanted."""
        new = QFileDialog.getExistingDirectory(self, "New scans folder", str(scans_dir()))
        if not new or Path(new) == scans_dir():
            return
        old, new = scans_dir(), Path(new)
        scans = [p for p in old.iterdir() if is_scan(p)] if old.exists() else []
        if scans and QMessageBox.question(self, APP_NAME, f"Move the {len(scans)} existing scans there too?") == QMessageBox.StandardButton.Yes:
            if not move_scans(self, scans, new):
                return
        settings().setValue("scans_dir", str(new))
        self.scans.setText(str(new))

    def save(self):
        """Keep all settings."""
        s = settings()
        s.setValue("quality", self.quality.currentText())
        s.setValue("power", self.power.currentText())
        s.setValue("export_mode", self.export_mode.currentIndex())
        s.setValue("export_dir", self.export_dir.text())
        s.setValue("port", self.port.value())
        s.setValue("updates", "true" if self.updates.isChecked() else "false")
        s.setValue("diagnostics", "true" if self.diag.isChecked() else "false")
        self.accept()


def step_params() -> dict:
    """The changed step settings (global), as passed to `build --params`. Empty = stock build."""
    try:
        v = json.loads(settings().value("params", "") or "{}")
        return v if isinstance(v, dict) else {}
    except ValueError:
        return {}


class StepSettingsDialog(QDialog):
    """One tab per build step: its key settings, and the rest under Advanced. Only changed values are saved."""

    def __init__(self, parent, quality: str, step: int = 1):
        super().__init__(parent)
        self.setWindowTitle(f"Step settings ({quality} quality)")
        self.quality, self.fields = quality, {}
        cur = params.resolve(quality, step_params())
        lay = QVBoxLayout(self)
        self.tabs = QTabWidget()
        for n, ps in params.PARAMS.items():
            page = QWidget()
            pl = QVBoxLayout(page)
            for adv in (False, True):
                group = [p for p in ps if p.advanced == adv]
                if not group:
                    continue
                box = QWidget()
                form = QFormLayout(box)
                for p in group:
                    w = self._field(p, cur[p.key])
                    label = QLabel(p.label)
                    tip = f"{p.tip}\nDefault: {params.default(p.key, quality)}"
                    label.setToolTip(tip)
                    w.setToolTip(tip)
                    form.addRow(label, w)
                    self.fields[p.key] = (w, label)
                    self._mark(p.key)
                if adv:
                    t = QToolButton(text="Advanced ▾", checkable=True)
                    t.toggled.connect(lambda on, b=box, t=t: (b.setVisible(on), t.setText("Advanced ▴" if on else "Advanced ▾")))
                    box.setVisible(any(params.STEP_OF.get(k) == n and params.BY_KEY[k].advanced for k in step_params()))
                    t.setChecked(box.isVisible())
                    pl.addWidget(t)
                pl.addWidget(box)
            pl.addStretch()
            self.tabs.addTab(page, f"{n}. {STAGES[n - 1]}")
        self.tabs.setCurrentIndex(max(0, min(step, len(params.PARAMS)) - 1))
        lay.addWidget(self.tabs)
        lay.addWidget(QLabel("<small>Changed values are <b>bold</b>. A change reruns its step and the ones after it; "
                             "earlier steps stay cached. Hover a setting for what it does and its default.</small>"))
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        reset = bb.addButton("Reset to defaults…", QDialogButtonBox.ButtonRole.ResetRole)
        reset.clicked.connect(lambda: parent.reset_defaults() and self.reject())
        bb.accepted.connect(self.save)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)

    def _field(self, p, value):
        """The input that fits a setting: a list, a whole number or a decimal one."""
        if p.choices:
            w = QComboBox()
            w.addItems(list(p.choices))
            w.setCurrentText(str(value))
            w.currentTextChanged.connect(lambda _: self._mark(p.key))
            return w
        if isinstance(value, int):
            w = QSpinBox()
            w.setRange(int(p.lo), int(p.hi))
            w.setSingleStep(max(1, int(p.hi - p.lo) // 100))
        else:
            w = QDoubleSpinBox()
            w.setDecimals(3)
            w.setRange(p.lo, p.hi)
            w.setSingleStep(0.05 if p.hi <= 2 else 0.5)
        w.setValue(value)
        w.valueChanged.connect(lambda _: self._mark(p.key))
        return w

    def _value(self, key):
        """What the input of this setting holds."""
        w = self.fields[key][0]
        return w.currentText() if isinstance(w, QComboBox) else w.value()

    def _mark(self, key):
        """Show a changed setting in bold."""
        if key in self.fields:
            f = self.fields[key][1].font()
            f.setBold(self._value(key) != params.default(key, self.quality))
            self.fields[key][1].setFont(f)

    def save(self):
        """Keep only the changed settings; all others follow the stock values."""
        changed = {k: self._value(k) for k in self.fields if self._value(k) != params.default(k, self.quality)}
        settings().setValue("params", json.dumps(changed))
        self.accept()


def move_scans(parent, scans: list[Path], new: Path) -> bool:
    """Same drive: instant rename. Other drive: copy, verify every file's size, and only then delete the original."""
    new.mkdir(parents=True, exist_ok=True)
    dlg = QProgressDialog("Moving scans…", None, 0, len(scans), parent)
    dlg.setWindowModality(Qt.WindowModality.WindowModal)
    from util import unique_path

    for i, src in enumerate(scans):
        dst = unique_path(new / src.name)
        try:
            if os.stat(src).st_dev == os.stat(new).st_dev:
                os.replace(src, dst)
            else:
                shutil.copytree(src, dst)
                a = {p.relative_to(src): p.stat().st_size for p in src.rglob("*") if p.is_file()}
                b = {p.relative_to(dst): p.stat().st_size for p in dst.rglob("*") if p.is_file()}
                if a != b:
                    shutil.rmtree(dst, ignore_errors=True)
                    raise OSError(f"copy of {src.name} could not be verified")
                shutil.rmtree(src)
        except OSError as e:
            QMessageBox.warning(parent, APP_NAME, f"Stopped moving scans: {e}. The original is untouched.")
            return False
        dlg.setValue(i + 1)
        QApplication.processEvents()
    return True


# ---------------------------------------------------------------- main window


def _glb_json(data: bytes) -> tuple[dict, int]:
    """The JSON part of a GLB file, and its length. Raises ValueError when it is no GLB."""
    if data[:4] != b"glTF" or data[16:20] != b"JSON":
        raise ValueError("not a GLB file")
    n = struct.unpack_from("<I", data, 12)[0]
    return json.loads(data[20:20 + n]), n


def glb_bounds(path: Path):
    """The model's corners (min, max) from a GLB's own header: glTF stores them for every list of positions."""
    try:
        with open(path, "rb") as f:
            head = f.read(20)
            doc, _ = _glb_json(head + f.read(struct.unpack_from("<I", head, 12)[0]))
        acc = [doc["accessors"][p["attributes"]["POSITION"]] for m in doc.get("meshes", []) for p in m.get("primitives", [])]
        return [min(a["min"][i] for a in acc) for i in range(3)], [max(a["max"][i] for a in acc) for i in range(3)]
    except (OSError, ValueError, KeyError, IndexError, struct.error):
        return None


def solid_glb(data: bytes) -> bytes:
    """A plain grey copy of a GLB (for the Solid view): only its JSON part changes, the mesh data is kept as is."""
    doc, n = _glb_json(data)
    for m in doc.get("materials", []):
        pbr = m.setdefault("pbrMetallicRoughness", {})
        pbr.pop("baseColorTexture", None)
        see_through = pbr.get("baseColorFactor", [1.0] * 4)[3]  # glass stays glass: the item is inside
        pbr["baseColorFactor"] = [0.38, 0.38, 0.38, see_through]  # clay grey; brighter washes out under the lights
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)  # chunks are 4-byte aligned
    rest = data[20 + n:]
    return struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + len(rest)) + struct.pack("<I4s", len(js), b"JSON") + js + rest


def _secs(v: float) -> str:
    """"45 s" or "3 min 20 s"."""
    v = round(v)
    return f"{v} s" if v < 60 else f"{v // 60} min {v % 60:02d} s"


class StagePanel(QWidget):
    """Every build stage on its own line: waiting, its own bar while it runs, then the time it took (or "cached").
    Each line can run the build up to that step (▶), open that step's settings (⚙) and, where a step makes something
    you can change by hand, offer it (✎): run(n), settings(n) and edits {step: [(text, fn)]} come from the window."""

    def __init__(self, run=None, settings_fn=None, edits=None):
        super().__init__()
        g = QGridLayout(self)
        g.setContentsMargins(0, 8, 0, 0)
        g.setVerticalSpacing(1)
        g.addWidget(QLabel("<b>Build stages</b>"), 0, 0, 1, 3)
        self.rows, self.buttons = [], []
        for i, name in enumerate(STAGES):
            mark, label, took, bar = QLabel(""), QLabel(f"{i + 1}. {name}"), QLabel(""), QProgressBar()
            mark.setFixedWidth(16)
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            took.setAlignment(Qt.AlignmentFlag.AlignRight)
            g.addWidget(mark, 2 * i + 1, 0)
            g.addWidget(label, 2 * i + 1, 1)
            g.addWidget(took, 2 * i + 1, 2)
            g.addWidget(bar, 2 * i + 2, 1, 1, 2)
            col = 3
            for text, tip, fn, show in (("▶", f"Run the build up to step {i + 1} and stop there (earlier steps come from the cache)", run, run),
                                        ("⚙", f"Settings of step {i + 1}", settings_fn, settings_fn and i + 1 in params.PARAMS)):
                if show:
                    b = QToolButton(text=text, toolTip=tip, autoRaise=True)
                    b.clicked.connect(lambda _=False, n=i + 1, fn=fn: fn(n))
                    g.addWidget(b, 2 * i + 1, col)
                    self.buttons.append(b)
                col += 1
            if edits and edits.get(i + 1):
                b = QToolButton(text="✎", toolTip=f"Look at or change what step {i + 1} made", autoRaise=True)
                b.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
                m = QMenu(b)
                for text, fn in edits[i + 1]:
                    m.addAction(text, fn)
                b.setMenu(m)
                g.addWidget(b, 2 * i + 1, col)
                self.buttons.append(b)
            self.rows.append((mark, label, took, bar))
        self.cur, self.t0, self.cached = 0, 0.0, False
        self.timer = QTimer(self, interval=1000, timeout=self._tick)
        self.show_times(None)

    def _set(self, i, mark, took, pct, tip=""):
        """Fill row i: mark, time, bar and the text shown on hover."""
        m, label, t, bar = self.rows[i]
        m.setText(mark)
        t.setText(took)
        bar.setValue(int(pct))
        label.setToolTip(tip)

    def show_times(self, times: dict | None):
        """Not building: the last build's time per stage (from its report), or all empty."""
        self.timer.stop()
        for i, name in enumerate(STAGES):
            v = (times or {}).get(name)
            self._set(i, "✓" if v is not None else "", "" if v is None else "cached" if v == "cached" else _secs(v), 100 if v is not None else 0)

    def start(self):
        """All stages waiting: a build begins."""
        for i in range(len(STAGES)):
            self._set(i, "", "waiting", 0)
        self.cur, self.cached = 0, False
        self.setVisible(True)
        self.timer.start()

    def line(self, d: dict):
        """One progress line of the build. Stages that were skipped are marked as cached."""
        n = int(d.get("stage", 0))
        if not 1 <= n <= len(STAGES):
            return
        if n != self.cur:  # a new stage: the ones before it are done
            if self.cur:
                self._close(self.cur - 1)
            for i in range(self.cur, n - 1):  # skipped (nothing changed since the last build)
                self._set(i, "✓", "cached", 100)
            self.cur, self.t0 = n, time.monotonic()
        self.cached = d.get("note") == "cached"
        self._set(n - 1, "▶", "cached" if self.cached else _secs(time.monotonic() - self.t0), d.get("pct", 0), d.get("note", ""))

    def _close(self, i):
        """Mark stage i as done, with the time it took."""
        self._set(i, "✓", "cached" if self.cached else _secs(time.monotonic() - self.t0), 100)

    def _tick(self):
        """Let the running stage's time count up."""
        if self.cur and not self.cached:
            self.rows[self.cur - 1][2].setText(_secs(time.monotonic() - self.t0))

    def set_busy(self, busy: bool):
        """No buttons while a build runs."""
        for b in self.buttons:
            b.setEnabled(not busy)

    def done(self, ok: bool, cancelled: bool, until: int = 0):
        """The build ended: mark the last stage as done, stopped or failed. until: the step it was meant to stop after, 0 = all."""
        self.timer.stop()
        if ok:
            if self.cur:
                self._close(self.cur - 1)
            for i in range(until or len(STAGES)):
                if not self.rows[i][0].text():
                    self._set(i, "✓", "cached", 100)
            for i in range(until or len(STAGES), len(STAGES)):
                self._set(i, "", "", 0)
        elif self.cur:
            m, _, t, _ = self.rows[self.cur - 1]
            m.setText("■" if cancelled else "✗")
            t.setText("stopped" if cancelled else "failed")


class MainWindow(QMainWindow):
    """The main window: scans, their photos and the 3D view, with the build underneath. The heavy work runs in a Job, never in here."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)
        self.current: Path | None = None
        self.build_job: Job | None = None
        self.building: Path | None = None
        self.build_pct = 0
        self.last_export_dir: Path | None = None
        self.pending_update = None
        self.stopped_at, self.kept_stages, self.checking = 0, None, False
        self.shown_glb: Path | None = None  # what the 3D view shows (it follows the build live)
        self._build_menus()
        self._build_ui()
        self._status_bar()
        self.refresh_scans()
        self.tray = QSystemTrayIcon(self.windowIcon(), self) if QSystemTrayIcon.isSystemTrayAvailable() else None
        if self.tray:
            self.tray.show()
        QTimer.singleShot(500, self._startup_tasks)

    # -------------------------------------------------- menus + layout
    def _act(self, menu, text, fn, shortcut=None, tip=""):
        """Add an entry to a menu."""
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.setToolTip(tip or text)
        a.triggered.connect(fn)
        menu.addAction(a)
        return a

    def _build_menus(self):
        """All menus."""
        mb = self.menuBar()
        f = mb.addMenu("&File")
        self._act(f, "New scan…", self.new_scan, "Ctrl+N")
        imp = f.addMenu("Import")
        self.import_menu = imp
        self._act(imp, "Photos…", lambda: self.import_dialog("photos"), "Ctrl+I")
        self._act(imp, "Folder…", lambda: self.import_dialog("folder"))
        self._act(imp, "Video…", lambda: self.import_dialog("video"))
        self._act(imp, "Edited shape from Blender…", self.use_edited_shape, tip="Texture a shape you edited in Blender (OBJ, PLY, STL or GLB)")
        self.recent_menu = imp.addMenu("Recent folders")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        self._act(f, "Print mat…", lambda: MatDialog(self).exec())
        f.addSeparator()
        self._act(f, "Exit", self.close, "Ctrl+Q")
        s = mb.addMenu("&Scan")
        self._act(s, "Build", self.build_clicked, "Ctrl+B")
        self._act(s, "Export", self.export_clicked, "Ctrl+E")
        self._act(s, "Export to…", self.export_to)
        self._act(s, "Add photos (capture)…", lambda: self.add_photos("capture"))
        self._act(s, "Add photos (files)…", lambda: self.add_photos("files"))
        self._act(s, "Rename…", self.rename_scan, "F2")
        self._act(s, "Open folder", lambda: self.current and open_path(self.current))
        self._act(s, "Clear cache…", self.clear_cache)
        self._act(s, "Delete", self.delete_scan, "Del")
        v = mb.addMenu("&View")
        dark = self._act(v, "Dark mode", self._set_dark)
        dark.setCheckable(True)
        dark.setChecked(QApplication.styleHints().colorScheme() == Qt.ColorScheme.Dark)
        t = mb.addMenu("&Tools")
        self._act(t, "Calibrate camera…", self.calibrate)
        self._act(t, "Check my PC", self.check_pc)
        self._act(t, "Add-ons…", lambda: (AddonsDialog(self).exec(), self.update_export_boxes()))
        self._act(t, "Step settings…", lambda: self.open_step_settings(1))
        self._act(t, "Reset to defaults…", self.reset_defaults)
        self._act(t, "Settings…", self.open_settings, "Ctrl+,")
        h = mb.addMenu("&Help")
        self._act(h, "User guide", lambda: open_path(ROOT / "docs" / "user-guide.md"), "F1")
        self._act(h, "Report a problem…", self.report_problem)
        self._act(h, "About", self.about)

        tb = self.addToolBar("Main")
        tb.setMovable(False)
        tb.addAction("+ New scan", self.new_scan)
        ib = QToolButton()
        ib.setText("Import photos/video ▾")
        ib.setMenu(self.import_menu)
        ib.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        tb.addWidget(ib)
        tb.addAction("Print mat", lambda: MatDialog(self).exec())
        tb.addAction("Calibrate", self.calibrate)
        tb.addAction("⚙ Settings", self.open_settings)

    def _build_ui(self):
        """All panels, once at the start."""
        root = QWidget()
        outer = QVBoxLayout(root)
        self.banner = QFrame()
        self.banner.setStyleSheet("background:#fff4d6;color:#3d2e00;border:1px solid #e0c060")  # own text colour: readable in dark mode
        bl = QHBoxLayout(self.banner)
        self.banner_text = QLabel()
        bl.addWidget(self.banner_text, 1)
        self.banner_btns = []
        for text, fn in (("What's new", self._update_notes), ("Update now", self._update_now), ("Later", lambda: self.banner.hide())):
            b = QPushButton(text)
            b.clicked.connect(fn)
            bl.addWidget(b)
        self.banner.hide()
        outer.addWidget(self.banner)

        vsplit = QSplitter(Qt.Orientation.Vertical)  # like Meshroom: Projects | Images | 3D view, the build underneath
        outer.addWidget(vsplit, 1)
        split = QSplitter()
        vsplit.addWidget(split)
        self.scan_list = QListWidget()
        self.scan_list.setIconSize(QSize(48, 48))
        self.scan_list.currentItemChanged.connect(lambda cur, _: self.select_scan(Path(cur.data(Qt.ItemDataRole.UserRole)) if cur else None))
        self.scan_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.scan_list.customContextMenuRequested.connect(self._scan_menu)
        split.addWidget(titled("Projects", self.scan_list))
        self.gallery = QListWidget()
        self.gallery.setViewMode(QListWidget.ViewMode.IconMode)
        self.gallery.setIconSize(QSize(120, 90))
        self.gallery.setResizeMode(QListWidget.ResizeMode.Adjust)
        self.gallery.setMovement(QListWidget.Movement.Static)
        self.gallery.itemDoubleClicked.connect(lambda it: open_path(Path(it.data(Qt.ItemDataRole.UserRole))))
        self.gallery_key = None
        split.addWidget(titled("Images", self.gallery))

        self.stack = QStackedWidget()
        self.checklist = QLabel("<h2>Welcome</h2><ol><li><b>Print the mat</b> (File → Print mat)</li>"
                                "<li><b>Scan</b> (+ New scan) or import photos/video. A new phone or webcam calibrates itself first: point it at the mat</li></ol>"
                                "<p>Tip: drop photos, a folder or a video anywhere on this window.</p>")
        self.checklist.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview, self.preview_ok = self._make_preview()
        self.no_preview = QWidget()
        npl = QVBoxLayout(self.no_preview)
        npl.addWidget(QLabel("3D preview is not available on this PC's graphics.\nOpen the model in MeshLab or Blender instead."))
        ob = QPushButton("Open folder")
        ob.clicked.connect(self.open_export_folder)
        npl.addWidget(ob)
        for w in (self.checklist, self.preview or QWidget(), self.no_preview):
            self.stack.addWidget(w)
        split.addWidget(titled("3D view", self.stack))
        split.setSizes([200, 300, 800])

        controls = QWidget()
        cl = QVBoxLayout(controls)
        rec, s = syscheck.recommend(), settings()
        self.q_group, self.p_group = QButtonGroup(self), QButtonGroup(self)
        q = QHBoxLayout()
        q.addWidget(QLabel("Quality"))
        for name in ("draft", "normal", "high"):
            rb = QRadioButton(name.capitalize())
            rb.setProperty("v", name)
            rb.setToolTip({"draft": "Fastest; 960 px photos, coarse shape", "normal": "Balanced; 1280 px photos",
                           "high": rec["high_reason"] or "Most detail; slow"}[name])
            if name == "high" and not rec["high_allowed"]:
                rb.setEnabled(False)
            self.q_group.addButton(rb)
            q.addWidget(rb)
        q.addStretch()
        cl.addLayout(q)
        pw = QHBoxLayout()
        pw.addWidget(QLabel("Power"))
        for name in ("full", "balanced", "cool"):
            rb = QRadioButton(name.capitalize())
            rb.setProperty("v", name)
            rb.setToolTip({"full": "No pauses (good cooling)", "balanced": "Short pauses, ~80% load (most PCs)", "cool": "Long pauses, ~55% load (thin laptops, battery)"}[name]
                          + "\nWithout the graphics card a build takes two cores at most.")
            self.p_group.addButton(rb)
            pw.addWidget(rb)
        self._check(self.q_group, s.value("quality", rec["quality"]))
        self._check(self.p_group, s.value("power", rec["power"]))
        self.q_group.buttonClicked.connect(lambda _: self.update_buttons())
        self.p_group.buttonClicked.connect(lambda _: self.update_buttons())
        pw.addSpacing(12)
        self.gpu_box = QCheckBox("Use graphics card (GPU)")
        self.gpu_box.setChecked(GPU_WORKS and s.value("use_gpu", "false") == "true")
        self.gpu_box.toggled.connect(lambda on: (settings().setValue("use_gpu", "true" if on else "false"), self.update_buttons()))  # the time needed changes with it
        self.gpu_box.setToolTip("Ticked: the AI models run on the graphics card (DirectX 12) and the rest on all cores the power setting allows. Quicker, needs 1 GB more memory.\n"
                                "Only for PCs with a card of their own (NVIDIA, AMD): graphics built into the processor are slower than the processor.\n"
                                "Not ticked: the graphics card is not touched, and the build takes two cores at most." if GPU_WORKS else
                                "Only on Windows: it needs DirectX 12. Here the AI models run on the processor.")
        pw.addWidget(self.gpu_box)
        pw.addStretch()
        cl.addLayout(pw)

        b = QHBoxLayout()
        self.build_btn = QPushButton("Build")
        self.build_btn.setToolTip("Build the 3D model (Ctrl+B)")
        self.build_btn.clicked.connect(self.build_clicked)
        self.progress = QProgressBar()
        self.progress.setFormat("")
        self.stage_lbl = QLabel("")
        self.clear_btn = QToolButton(text="Clear cache", toolTip="Forget this scan's finished steps, so the next build starts from scratch")
        self.clear_btn.clicked.connect(self.clear_cache)
        b.addWidget(self.build_btn)
        b.addWidget(self.clear_btn)
        b.addWidget(self.progress, 1)
        cl.addLayout(b)
        cl.addWidget(self.stage_lbl)

        e = QHBoxLayout()
        e.addWidget(QLabel("Export"))
        self.fmt_boxes = {}
        saved = (s.value("formats", ",".join(DEFAULT_FORMATS)) or "").split(",")
        for f in FORMATS:
            cb = QCheckBox(f.upper())
            cb.setChecked(f in saved)
            cb.toggled.connect(self._save_formats)
            self.fmt_boxes[f] = cb
            e.addWidget(cb)
        self.usdz_install = QPushButton("add-on [Install]")
        self.usdz_install.setFlat(True)
        self.usdz_install.clicked.connect(lambda: (AddonsDialog(self).exec(), self.update_export_boxes()))
        e.addWidget(self.usdz_install)
        e.addStretch()
        cl.addLayout(e)
        eb = QHBoxLayout()
        self.export_btn = QPushButton("Export")
        self.export_btn.clicked.connect(self.export_clicked)
        exp_more = QToolButton()
        exp_more.setText("Export to… ▾")
        exp_more.clicked.connect(self.export_to)
        self.open_btn = QPushButton("Open folder")
        self.open_btn.clicked.connect(self.open_export_folder)
        for w in (self.export_btn, exp_more, self.open_btn):
            eb.addWidget(w)
        eb.addStretch()
        cl.addLayout(eb)
        cl.addStretch()

        out = lambda name: lambda: self._open_result(name)  # noqa: E731
        self.stages = StagePanel(self.run_until, self.open_step_settings, {
            4: [("Open the point cloud and cameras (sparse.ply)", out("cache/sparse.ply"))],
            5: [("Open the masks folder (white = item; paint fixes, then run step 6)", out("masks"))],
            6: [("Edit the shape in Blender (out/shape.obj)", self.edit_shape), ("Show shape.obj in its folder", out("out")),
                ("Use an edited shape and texture it…", self.use_edited_shape), ("Go back to the original shape", self.use_original_shape)],
        })

        details = QWidget()
        rl = QVBoxLayout(details)
        self.info = QLabel()
        self.info.setTextFormat(Qt.TextFormat.RichText)
        self.info.setWordWrap(True)
        self.info.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.info.linkActivated.connect(self._info_link)
        rl.addWidget(self.info)
        self.known_btn = QPushButton("Set the real size…")  # right under the size, never scrolled away by long warnings
        self.known_btn.setToolTip("Type one real measurement; the model is resized in seconds, without rebuilding")
        self.known_btn.clicked.connect(lambda: self.enter_known())  # clicked sends a bool, which is not an intro
        rl.addWidget(self.known_btn)
        self.warn_box = QLabel()
        self.warn_box.setWordWrap(True)
        self.warn_box.setStyleSheet("background:#fff4d6;color:#3d2e00;padding:6px")  # own text colour: readable in dark mode
        rl.addWidget(self.warn_box)
        self.rescan_btn = QPushButton("Rescan that side")
        self.rescan_btn.clicked.connect(lambda: self.add_photos("capture"))
        rl.addWidget(self.rescan_btn)
        rl.addStretch()
        scroll = QScrollArea()  # long warnings scroll instead of squashing the panel
        scroll.setWidgetResizable(True)
        scroll.setWidget(details)

        bottom = QSplitter()
        for w in (controls, self.stages, scroll):
            bottom.addWidget(w)
        bottom.setSizes([470, 340, 500])
        vsplit.addWidget(bottom)
        vsplit.setStretchFactor(0, 1)
        vsplit.setSizes([600, 290])
        self.setCentralWidget(root)
        self.update_export_boxes()
        g = QApplication.primaryScreen().availableGeometry()
        self.resize(min(1400, g.width()), min(920, g.height()))

    def _make_preview(self):
        """The 3D view, and whether it works. Without it (old graphics driver) the rest of the app runs as usual."""
        try:
            from PySide6.QtQuickWidgets import QQuickWidget

            w = QQuickWidget()
            w.setResizeMode(QQuickWidget.ResizeMode.SizeRootObjectToView)
            w.setSource(QUrl.fromLocalFile(str(HERE / "viewer.qml")))
            if w.status() == QQuickWidget.Status.Error:
                log.warning("preview disabled: %s", [e.toString() for e in w.errors()])
                return None, False
            w.rootObject().solidWanted.connect(self._solid_preview)
            w.rootObject().loaded.connect(lambda ok, why: log.info("3D view: model loaded") if ok else log.warning("3D view: could not load the model: %s", why))
            return w, True
        except Exception:
            log.exception("preview disabled")
            return None, False

    def _solid_preview(self):
        """The Solid view's grey copy of the shown preview, remade only when the model is newer."""
        glb = self.shown_glb
        if not glb or not glb.exists():
            return
        out = glb.with_name(f"{glb.stem}_solid.glb")
        try:
            if not out.exists() or out.stat().st_mtime < glb.stat().st_mtime:
                atomic_write_bytes(out, solid_glb(glb.read_bytes()))
        except (OSError, ValueError) as e:
            log.warning("solid preview: %s", e)
            return
        self.preview.rootObject().setProperty("solidSource", QUrl.fromLocalFile(str(out)))

    @staticmethod
    def _check(group, value):
        """Select the button with this value; the first usable one when it is greyed out."""
        for b in group.buttons():
            if b.property("v") == value and b.isEnabled():
                b.setChecked(True)
                return
        next(b for b in group.buttons() if b.isEnabled()).setChecked(True)

    def quality(self):
        """The selected quality."""
        return self.q_group.checkedButton().property("v")

    def power(self):
        """The selected power mode."""
        return self.p_group.checkedButton().property("v")

    def _save_formats(self):
        """Remember the ticked formats."""
        settings().setValue("formats", ",".join(f for f, cb in self.fmt_boxes.items() if cb.isChecked()))

    def formats(self):
        """The ticked formats that can be written."""
        return [f for f, cb in self.fmt_boxes.items() if cb.isChecked() and cb.isEnabled()]

    def update_export_boxes(self):
        """USDZ can be ticked only with its add-on."""
        have = any(s["name"] == "usdz" and s["installed"] for s in addons.status())
        self.fmt_boxes["usdz"].setEnabled(have)
        self.fmt_boxes["usdz"].setText("USDZ" if have else "USDZ ·")
        self.usdz_install.setVisible(not have)

    # -------------------------------------------------- status bar
    def _status_bar(self):
        """The bar at the bottom: phone, power, processor and memory."""
        sb = self.statusBar()
        self.phone_lbl = QPushButton("Phone: not connected · Pair…")
        self.phone_lbl.setFlat(True)
        self.phone_lbl.setToolTip("Scan the QR code with your phone to start a new scan")
        self.phone_lbl.clicked.connect(self.new_scan)
        self.power_lbl = QLabel("")
        self.res_lbl = QLabel("")
        sb.addWidget(self.phone_lbl)
        sb.addWidget(self.power_lbl)
        sb.addPermanentWidget(self.res_lbl)
        import psutil

        self.psutil = psutil
        psutil.cpu_percent(None)
        self.res_timer = QTimer(self, interval=2000, timeout=self._resources)
        self.res_timer.start()

    def _resources(self):
        """Refresh processor and memory use, with the running build's share."""
        ps = self.psutil
        vm = ps.virtual_memory()
        txt = f"CPU {ps.cpu_percent(None):.0f} % · RAM {(vm.total - vm.available) / 1e9:.1f} / {vm.total / 1e9:.0f} GB"
        if self.build_job:
            try:
                p = ps.Process(self.build_job.pid())
                txt += f" · Build {sum(c.memory_info().rss for c in [p, *p.children(recursive=True)]) / 1e9:.1f} GB"
            except (ps.Error, ValueError):
                pass
        self.res_lbl.setText(txt)
        self.res_lbl.setStyleSheet("color:#b26a00;font-weight:bold" if vm.percent > 90 else "")
        self.power_lbl.setText(f"Power: {self.power()}")

    # -------------------------------------------------- scans
    def refresh_scans(self, select: Path | None = None):
        """Read the list of scans again, the newest first. select: the one to show, else the one shown now."""
        select = select or self.current
        self.scan_list.blockSignals(True)
        self.scan_list.clear()
        d = scans_dir()
        folders = sorted((p for p in d.iterdir() if is_scan(p)), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in folders:
            it = QListWidgetItem(self._scan_status(p))
            it.setData(Qt.ItemDataRole.UserRole, str(p))
            frames = read_json(p / "frames.json", []) or []
            if frames:
                it.setIcon(thumb(p / "frames" / frames[0]["file"], 48))
            self.scan_list.addItem(it)
            if select and p == select:
                self.scan_list.setCurrentItem(it)
        self.scan_list.blockSignals(False)
        if not folders:
            self.stack.setCurrentWidget(self.checklist)
            self.gallery.clear()
            self.gallery_key = None
            self.current = None
            self.update_buttons()
        elif self.scan_list.currentItem() is None:
            self.scan_list.setCurrentRow(0)
        else:
            self.select_scan(Path(self.scan_list.currentItem().data(Qt.ItemDataRole.UserRole)))

    def _scan_status(self, p: Path) -> str:
        """A scan's name and state, for the list."""
        if self.building == p:
            return f"{p.name}\nBuilding {self.build_pct}%"
        rep = read_json(p / "out" / "report.json")
        if rep and (p / "cache" / "model.npz").exists():
            return f"{p.name}\n{VERDICTS[(rep.get('verdict') or {}).get('status')][0]} · {int(rep.get('total_s', 0) // 60)} min"
        n = len(read_json(p / "frames.json", []) or [])
        return f"{p.name}\n{n} photos · not built"

    def select_scan(self, p: Path | None):
        """Show this scan: photos, model, size and verdict. None: nothing."""
        self.current = p
        if p != self.kept_stages:
            self.kept_stages = None
        if p is None:
            return
        rep = read_json(p / "out" / "report.json")
        self._fill_gallery(p, rep)
        shown = [f for f in (p / "cache" / n for n in ("preview.glb", "preview_shape.glb", "preview_sparse.glb")) if f.exists()]
        glb = max(shown, key=lambda f: f.stat().st_mtime) if shown else None  # the newest: the last step that ran
        self.show_model(glb, bool(glb) and glb.name == "preview.glb" and ((rep or {}).get("scale") or {}).get("source") != "none")
        self.show_info(p, rep)
        self.update_buttons()

    def show_model(self, glb: Path | None, scaled: bool = False):
        """The 3D view. During a build it follows the steps: points and cameras, then the shape, then the textured model."""
        self.shown_glb = glb
        if not self.preview_ok:
            self.stack.setCurrentWidget(self.no_preview)
            return
        root = self.preview.rootObject()
        root.setProperty("scaled", scaled)
        lo, hi = (glb_bounds(glb) if glb else None) or ([0, 0, 0], [0, 0, 0])
        root.setProperty("bmin", QVector3D(*lo))
        root.setProperty("bmax", QVector3D(*hi))
        root.setProperty("solidSource", QUrl())
        if glb and root.property("shading") == 1:
            self._solid_preview()
        root.setProperty("source", QUrl())  # set twice: the same file name, rewritten, loads again
        if glb:
            root.setProperty("source", QUrl.fromLocalFile(str(glb)))
        else:
            root.setProperty("status", "empty")  # "No model yet — press Build."
        self.stack.setCurrentWidget(self.preview)

    def _fill_gallery(self, p: Path, rep: dict | None):
        """The Images panel: every photo of the scan; the ones the last build could not use are marked."""
        frames = p / "frames.json"
        key = (p, frames.stat().st_mtime if frames.exists() else 0, (rep or {}).get("date"))
        if key == self.gallery_key:  # thumbnails take a moment: only when the photos or the build changed
            return
        self.gallery_key = key
        why = {r["source"]: r["reason"] for r in (rep or {}).get("photos", {}).get("rejected", [])}
        self.gallery.clear()
        for f in read_json(frames, []) or []:
            name = f["file"]
            it = QListWidgetItem(thumb(p / "frames" / name, 120), name + ("\n✗ not used" if name in why else ""))
            it.setData(Qt.ItemDataRole.UserRole, str(p / "frames" / name))
            it.setToolTip(f"{name}: {why[name]}" if name in why else f"{name} (double-click to open)")
            self.gallery.addItem(it)

    def show_info(self, p: Path, rep: dict | None):
        """Fill the panel next to the model from the report. rep: None when the scan is not built."""
        if p not in (self.building, self.kept_stages):
            self.stages.show_times((rep or {}).get("times_s"))
        if not rep:
            n = len(read_json(p / "frames.json", []) or [])
            self.info.setText(f"<h3>{p.name}</h3>{n} photos<br>Not built yet.")
            self.warn_box.hide()
            self.known_btn.hide()
            self.rescan_btn.hide()
            return
        sz, ph, sc = rep.get("size", {}), rep.get("photos", {}), rep.get("scale", {})
        u = sz.get("unit", "mm")
        self.info.setText(
            f"<h3>{p.name}</h3>{verdict_html(rep)}<b>Size</b><br>W {sz.get('width')} {u}<br>D {sz.get('depth')} {u}<br>H {sz.get('height')} {u}<br>"
            f"Detail ~{rep.get('detail_mm')} mm<br>Scale: {sc.get('source')}<br><br>"
            f"<a href='photos'>Photos {ph.get('used')}/{ph.get('total')}</a><br>"
            f"<span title='under 1 px is good'>Accuracy {rep.get('reprojection_px')} px</span><br>"
            f"{rep.get('triangles', 0):,} triangles · texture {rep.get('texture')}²<br>Built {rep.get('date', '')} ({rep.get('quality')})")
        warns = problems(rep) + rep.get("warnings", [])
        self.warn_box.setText("<br>".join(f"⚠ {w}" for w in warns))
        self.warn_box.setVisible(bool(warns))
        self.known_btn.setVisible(True)  # with or without the mat: a typed size resizes the model
        self.known_btn.setText("Change the real size…" if sc.get("source") == "known" else "Set the real size…")
        self.rescan_btn.setVisible(any("Rescan that side" in w for w in warns))

    def _info_link(self, link):
        """"Photos" was clicked: show all of them, with why some could not be used."""
        if link == "photos" and self.current:
            rep = read_json(self.current / "out" / "report.json", {})
            rejected = rep.get("photos", {}).get("rejected", [])
            dlg = QDialog(self)
            dlg.setWindowTitle("Photos")
            lay = QVBoxLayout(dlg)
            g = QListWidget()
            g.setViewMode(QListWidget.ViewMode.IconMode)
            g.setIconSize(QSize(160, 120))
            g.setResizeMode(QListWidget.ResizeMode.Adjust)
            why = {r["source"]: r["reason"] for r in rejected}
            for f in read_json(self.current / "frames.json", []) or []:
                it = QListWidgetItem(thumb(self.current / "frames" / f["file"]), f["file"] + (f"\n✗ {why[f['file']]}" if f["file"] in why else ""))
                g.addItem(it)
            lay.addWidget(g)
            others = [f"{r['source']}: {r['reason']}" for r in rejected if not (self.current / "frames" / r["source"]).exists()]
            if others:
                lay.addWidget(QLabel("Not imported:\n" + "\n".join(others)))
            dlg.resize(900, 600)
            dlg.exec()

    def update_buttons(self):
        """Switch buttons on and off, and name the Build button by what it will do."""
        busy = self.build_job is not None
        for b in self.q_group.buttons() + self.p_group.buttons():
            b.setEnabled(not busy and not (b.property("v") == "high" and not syscheck.recommend()["high_allowed"]))
        self.gpu_box.setEnabled(GPU_WORKS and not busy)
        p = self.current
        if busy:
            self.build_btn.setText("Cancel")
        elif p is None:
            self.build_btn.setText("Build")
        else:
            rep = read_json(p / "out" / "report.json")
            if rep and rep.get("quality") and rep["quality"] != self.quality():
                self.build_btn.setText(f"Rebuild ({rep['quality'].capitalize()} → {self.quality().capitalize()})")
            elif any((p / "cache").glob("sfm*.npz")) and not (p / "cache" / "model.npz").exists():
                self.build_btn.setText("Resume build")
            else:
                self.build_btn.setText("Rebuild" if rep else "Build")
        few = p is not None and not busy and self._too_few(p)
        if few:
            self.build_btn.setText("Too few photos: add more")
        self.build_btn.setEnabled((p is not None or busy) and not few)
        self.clear_btn.setEnabled(p is not None and not busy)
        self.stages.set_busy(busy or p is None)
        if p is not None and not busy:
            n = len(read_json(p / "frames.json", []) or [])
            card, two, hi = EST_MIN[(self.quality(), self.power())]
            lo = card if self.gpu_box.isChecked() else two
            f = 0.4 + 0.6 * n / 80  # measured: 40 photos 230 s, 78 photos 322 s
            self.stage_lbl.setText(f"≈ {round(lo * f)}–{round(hi * f)} min")
        built = p is not None and (p / "cache" / "model.npz").exists()
        self.export_btn.setEnabled(built and not busy)
        self.open_btn.setEnabled(p is not None)

    @staticmethod
    def _too_few(p: Path) -> bool:
        """A scan from the phone or webcam that stopped early. Imported photos and scans built before are left to the user."""
        from capture import MIN_PHOTOS

        kind = ((read_json(p / "scan.json", {}) or {}).get("source") or {}).get("type")
        return kind in ("phone", "webcam") and not (p / "out" / "report.json").exists() and len(read_json(p / "frames.json", []) or []) < MIN_PHOTOS

    def _scan_menu(self, pos):
        """The right-click menu of a scan."""
        it = self.scan_list.itemAt(pos)
        if not it:
            return
        m = QMenu(self)
        m.addAction("Rename…", self.rename_scan)
        m.addAction("Add photos (capture)…", lambda: self.add_photos("capture"))
        m.addAction("Add photos (files)…", lambda: self.add_photos("files"))
        m.addAction("Open folder", lambda: open_path(self.current))
        m.addAction("Clear cache…", self.clear_cache)
        m.addSeparator()
        m.addAction("Delete", self.delete_scan)
        m.exec(self.scan_list.mapToGlobal(pos))

    def rename_scan(self):
        """Rename the scan and its folder."""
        p = self.current
        if not p or p == self.building:
            return
        name, ok = QInputDialog.getText(self, "Rename scan", "New name", text=p.name)
        if not ok or not name.strip():
            return
        new = p.with_name(safe_name(name))
        if new.exists():
            QMessageBox.warning(self, APP_NAME, "A scan with that name already exists.")
            return
        try:
            p.rename(new)
            meta = read_json(new / "scan.json", {})
            meta["name"] = new.name
            atomic_write_json(new / "scan.json", meta)
        except OSError as e:
            QMessageBox.warning(self, APP_NAME, f"Could not rename: {e}")
            return
        self.refresh_scans(new)

    def delete_scan(self):
        """Move the scan to the Recycle Bin, after asking."""
        from PySide6.QtCore import QFile

        p = self.current
        if not p or p == self.building:
            return
        if QMessageBox.question(self, APP_NAME, f"Delete the scan '{p.name}'? It goes to the Recycle Bin.") != QMessageBox.StandardButton.Yes:
            return
        if not QFile.moveToTrash(str(p)):
            QMessageBox.warning(self, APP_NAME, "Could not move the scan to the Recycle Bin; nothing was deleted.")
            return
        self.current = None
        self.refresh_scans()

    # -------------------------------------------------- capture / import
    def _check_photos(self, p: Path):
        """Right after a scan, while the item is still there: do the photos fit together, and is a side missing? These are the
        first steps of the build, which goes on from there."""
        from capture import MIN_PHOTOS

        n = len(read_json(p / "frames.json", []) or [])
        if n < MIN_PHOTOS:
            self._offer_photos(p, [f"Only {n} photos: at least {MIN_PHOTOS} from all around are needed for a model."], build=False)
        elif not self.build_job:
            self.checking = True
            self._start_build(p, ["--until", "4"])

    def _offer_photos(self, p: Path, found: list[str], build: bool):
        """Say what is missing and offer to go on scanning. found: the reasons; build: also offer to build anyway."""
        box = QMessageBox(QMessageBox.Icon.Warning, APP_NAME, "Leave the item where it is: more photos are needed.\n\n" + "\n".join(found) +
                          "\n\nAdd photos opens the scan again: the grey parts of the ring show where they are missing.", parent=self)
        add = box.addButton("Add photos", QMessageBox.ButtonRole.AcceptRole)
        go = box.addButton("Build anyway", QMessageBox.ButtonRole.DestructiveRole) if build else None
        box.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(add)
        box.exec()
        if p != self.current:
            return
        if box.clickedButton() is add:
            self.add_photos("capture")
        elif go is not None and box.clickedButton() is go:
            self._ask_build([])

    def new_scan(self):
        """Scan an item, then check at once whether the photos fit together."""
        dlg = CaptureDialog(self, "scan")
        dlg.exec()
        if dlg.folder and not (read_json(dlg.folder / "frames.json", []) or []):
            shutil.rmtree(dlg.folder, ignore_errors=True)  # the empty scan this dialog just created
            dlg.folder = None
        if dlg.folder and (dlg.folder / "frames.json").exists():
            self.refresh_scans(dlg.folder)
            self.build_btn.setFocus()
            self._check_photos(dlg.folder)

    def calibrate(self):
        """Calibrate a camera."""
        CaptureDialog(self, "calibrate").exec()

    def add_photos(self, how):
        """Add photos to this scan. how: "capture" with the camera, "files" from the disk."""
        if not self.current or self.current == self.building:
            return
        if how == "capture":
            p, before = self.current, len(read_json(self.current / "frames.json", []) or [])
            CaptureDialog(self, "scan", into=p).exec()
            self.refresh_scans(p)
            if len(read_json(p / "frames.json", []) or []) > before:
                self._check_photos(p)
        else:
            files, _ = QFileDialog.getOpenFileNames(self, "Add photos", settings().value("last_import", str(Path.home())), self._photo_filter())
            if files:
                self.import_paths([Path(f) for f in files], into=self.current)

    def _photo_filter(self):
        """The photo types for the file window."""
        return "Photos (*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.heic *.heif)"

    def _remember(self, folder: Path):
        """Put this folder first in the list of recent ones."""
        s = settings()
        s.setValue("last_import", str(folder))
        recent = [r for r in (s.value("recent", "") or "").split("|") if r and r != str(folder)]
        s.setValue("recent", "|".join([str(folder), *recent][:8]))

    def _fill_recent(self):
        """Fill the menu of recent folders."""
        self.recent_menu.clear()
        for r in (settings().value("recent", "") or "").split("|"):
            if r and Path(r).is_dir():
                self.recent_menu.addAction(r, lambda r=r: self.import_paths([Path(r)]))

    def import_dialog(self, kind):
        """Pick what to import. kind: "photos", "folder" or "video"."""
        start = settings().value("last_import", str(Path.home()))
        if kind == "photos":
            files, _ = QFileDialog.getOpenFileNames(self, "Import photos", start, self._photo_filter())
            paths = [Path(f) for f in files]
        elif kind == "folder":
            d = QFileDialog.getExistingDirectory(self, "Import a folder of photos", start)
            paths = [Path(d)] if d else []
        else:
            f, _ = QFileDialog.getOpenFileName(self, "Import a video", start, "Videos (*.mp4 *.mov *.avi *.mkv *.m4v)")
            paths = [Path(f)] if f else []
        if paths:
            self.import_paths(paths)

    def import_paths(self, paths: list[Path], into: Path | None = None):
        """Import photos or one video, as a new scan or into an existing one. Explains what is skipped and why."""
        import ingest

        photos, videos, bad = ingest.split_drop(paths)
        if bad:
            QMessageBox.information(self, APP_NAME, "Skipped (not a supported photo or video):\n" + "\n".join(b.name for b in bad[:20]))
        if photos and videos:
            return QMessageBox.warning(self, APP_NAME, "Drop photos or one video, not both.")
        if not photos and not videos:
            return
        if any(p.suffix.lower() in (".heic", ".heif") for p in photos) and not any(s["name"] == "heic" and s["installed"] for s in addons.status()):
            if QMessageBox.question(self, APP_NAME, "iPhone HEIC photos need the 'HEIC photos' add-on. Open Add-ons to install it?") == QMessageBox.StandardButton.Yes:
                AddonsDialog(self).exec()
            if not any(s["name"] == "heic" and s["installed"] for s in addons.status()):
                return
        self._remember(paths[0] if paths[0].is_dir() else paths[0].parent)
        if into:
            if videos:
                return QMessageBox.warning(self, APP_NAME, "Videos can't be added to an existing scan; import the video as a new scan.")
            if run_job_dialog(self, ["import", *map(str, photos), "--into", str(into), "--no-box", "--scans-dir", str(scans_dir())], "Adding photos…") is not None:
                self.refresh_scans(into)
            return
        groups = [[v] for v in videos] if len(videos) > 1 else [photos or videos]
        if len(videos) > 1 and QMessageBox.question(self, APP_NAME, f"Create {len(videos)} scans, one per video?") != QMessageBox.StandardButton.Yes:
            return
        for g in groups:
            first = g[0]
            default = first.stem if first in videos else (paths[0].name if paths[0].is_dir() else first.parent.name)
            name, ok = (default, True) if len(groups) > 1 else QInputDialog.getText(self, "New scan", "Scan name", text=default)
            if not ok:
                return
            events = run_job_dialog(self, ["import", *map(str, g), "--name", name, "--no-box", "--scans-dir", str(scans_dir())],
                                    "Picking keyframes…" if first in videos else "Importing photos…")
            if events is None:
                continue
            done = next((e for e in events if e.get("event") == "imported"), None)
            warns = [e["text"] for e in events if e.get("event") == "warning"]
            if done:
                folder = Path(done["scan"])
                frames = read_json(folder / "frames.json", []) or []
                if frames:
                    box = BoxDialog(self, folder / "frames" / frames[0]["file"])
                    if box.exec() and box.box:
                        meta = read_json(folder / "scan.json", {})
                        meta["box"] = {"file": frames[0]["file"], "rect": [round(float(v), 1) for v in box.box]}
                        atomic_write_json(folder / "scan.json", meta)
                msg = f"{done['kept']} photos kept, {done['rejected']} rejected."
                if warns:
                    msg += "\n\n" + "\n".join(warns)
                self.statusBar().showMessage(msg, 10000)
                if warns:
                    QMessageBox.information(self, APP_NAME, msg)
                self.refresh_scans(folder)

    # drag & drop
    def dragEnterEvent(self, e):
        """Files are dragged over the window."""
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.statusBar().showMessage("Drop to create a new scan (or drop on a scan in the list to add photos)")

    def dropEvent(self, e):
        """Files were dropped: on a scan in the list they are added to it, elsewhere they make a new one."""
        paths = [Path(u.toLocalFile()) for u in e.mimeData().urls() if u.isLocalFile()]
        self.statusBar().clearMessage()
        pos = self.scan_list.mapFrom(self, e.position().toPoint())
        it = self.scan_list.itemAt(pos) if self.scan_list.rect().contains(pos) else None
        if it:
            target = Path(it.data(Qt.ItemDataRole.UserRole))
            if QMessageBox.question(self, APP_NAME, f"Add these photos to {target.name}?") == QMessageBox.StandardButton.Yes:
                self.import_paths(paths, into=target)
            return
        self.import_paths(paths)

    # -------------------------------------------------- build
    def build_clicked(self):
        """Build, or cancel the running build."""
        if self.build_job:
            if QMessageBox.question(self, APP_NAME, "Stop build? Finished stages are kept.") == QMessageBox.StandardButton.Yes:
                self.build_job.cancel()
            return
        self._ask_build([])

    def run_until(self, n: int):
        """Build up to step n and stop there."""
        self._ask_build(["--until", str(n)])

    def _ask_build(self, extra: list[str]):
        """Check memory and disk first, and ask when they are short. extra: more options for the command line."""
        p = self.current
        if not p or self.build_job:
            return
        issues = syscheck.prebuild_check(self.quality(), p.parent, self.gpu_box.isChecked())
        if issues and QMessageBox.question(self, APP_NAME, "\n".join(issues) + "\n\nBuild anyway?") != QMessageBox.StandardButton.Yes:
            return
        self._start_build(p, extra)

    def _start_build(self, p: Path, extra: list[str] | None = None):
        """Start the build as a child process, with everything set in the window as its options."""
        args = ["build", str(p), "--quality", self.quality(), "--power", self.power(), "--square-mm", str(square_mm()), "--force", "--no-box"]
        if step_params():
            args += ["--params", json.dumps(step_params())]
        args += extra or []
        args.append("--gpu" if self.gpu_box.isChecked() else "--no-gpu")
        known = (read_json(p / "scan.json", {}) or {}).get("known")
        if known:
            args += ["--known", known]
        fmts = self.formats()
        args += ["--formats", ",".join(fmts) if fmts else "glb"]
        out = self._export_target(p, for_build=True)
        if out:
            args += ["-o", str(out)]
        self.build_job = Job(args, self)
        self.building, self.build_pct, self.stopped_at = p, 0, 0
        self.stages.start()
        self.build_job.line.connect(self._build_line)
        self.build_job.finished.connect(self._build_done)
        self.build_job.start()
        self.update_buttons()

    def _build_line(self, d):
        """One JSON line of the build: progress, a new preview, stopped or done."""
        if "pct" in d:
            self.stages.line(d)
            stage_pct = (d["stage"] - 1 + d["pct"] / 100) / d["of"]
            self.build_pct = round(100 * stage_pct)
            self.progress.setValue(self.build_pct)
            note = f" · {d['note']}" if d.get("note") else ""
            self.stage_lbl.setText(f"Checking the photos, leave the item where it is · {d['name']}{note}" if self.checking else
                                   f"Stage {d['stage']}/{d['of']} {d['name']}{note}")
            self.setWindowTitle(f"{self.build_pct}% · {APP_NAME}")
            for i in range(self.scan_list.count()):
                it = self.scan_list.item(i)
                if Path(it.data(Qt.ItemDataRole.UserRole)) == self.building:
                    it.setText(self._scan_status(self.building))
        elif d.get("event") == "preview":
            if self.building == self.current:
                self.show_model(Path(d["path"]))
        elif d.get("event") == "stopped":
            self.stopped_at = int(d.get("step", 0))
        elif d.get("event") == "done":
            files = d.get("files", [])
            if files:
                self.last_export_dir = Path(files[0]).parent

    def _build_done(self, code, err):
        """The build ended: show the result, or say in plain words why there is none. code: the exit code; err: its last message."""
        p, job, checking = self.building, self.build_job, self.checking
        self.build_job, self.building, self.checking = None, None, False
        check = (read_json(p / "cache" / "check.json", {}) or {}) if checking and not job.cancelled else {}
        if code != 0 and checking and not job.cancelled and not check.get("problems"):  # nothing fitted together at all
            check = {"problems": [err or "The photos could not be used."]}
        rep = read_json(p / "out" / "report.json", {}) or {}
        self.stages.done(code == 0, job.cancelled, self.stopped_at)
        self.setWindowTitle(APP_NAME)
        self.progress.setValue(100 if code == 0 else 0)
        self.kept_stages = p if code == 0 and self.stopped_at else None  # keep this run's marks, not the last full build's
        if check.get("problems"):
            self.stage_lbl.setText("More photos are needed")
        elif check:
            self.stage_lbl.setText(f"The photos are fine: {check['placed']} of {check['photos']} fit together. Press Build.")
        elif code == 0 and self.stopped_at:
            self.stage_lbl.setText(f"Stopped after step {self.stopped_at} · ▶ a later step to go on")
        elif code == 0:
            head, bad = outcome(rep)
            self.stage_lbl.setText(head)
            if self.tray:
                self.tray.showMessage(APP_NAME, f"{p.name}: {head}", QSystemTrayIcon.MessageIcon.Warning if bad else QSystemTrayIcon.MessageIcon.Information, 5000)
        elif job.cancelled:
            self.stage_lbl.setText("Stopped · finished stages kept")
        else:
            self.stage_lbl.setText("Build failed")
            QMessageBox.warning(self, APP_NAME, err or "The build failed. Details are in the scan's build.log.")
        note = self.stage_lbl.text()
        self.refresh_scans(p)
        if check:
            self.stage_lbl.setText(note)  # not the build time estimate
            if check["problems"]:
                self._offer_photos(p, check["problems"], build=code == 0)
        elif code == 0 and not self.stopped_at and outcome(rep)[1]:
            QMessageBox.warning(self, APP_NAME, outcome(rep)[0] + "\n\n" + "\n\n".join(problems(rep)))
        elif code == 0 and not self.stopped_at and p == self.current and rep.get("scale", {}).get("source") == "none":
            self.enter_known(intro="No mat was used, so the model has the right shape but not its real size.\n")
        if self.pending_update:
            self._show_update_banner(self.pending_update)

    # -------------------------------------------------- export
    def _export_target(self, p: Path, for_build=False) -> Path | None:
        """None = the scan's own out/ folder."""
        mode = int(settings().value("export_mode", 0))
        if mode == 1 and settings().value("export_dir"):
            return Path(settings().value("export_dir"))
        if mode == 2 and not for_build:
            d = QFileDialog.getExistingDirectory(self, "Export to", str(self.last_export_dir or Path.home()))
            return Path(d) if d else False
        return None

    def export_clicked(self, to: Path | None = None):
        """Export the built model in the ticked formats. to: a folder, else the one from Settings."""
        p = self.current
        if not p or not (p / "cache" / "model.npz").exists():
            return
        fmts = self.formats()
        if not fmts:
            return QMessageBox.information(self, APP_NAME, "Tick at least one format.")
        target = to if to else self._export_target(p)
        if target is False:
            return
        args = ["export", str(p), "--formats", ",".join(fmts)]
        if target:
            import export

            base = safe_name(p.name)
            clash = [n for f in fmts for n in export.file_names(f, base) if (target / n).exists()]
            conflict = "replace"
            if clash:
                box = QMessageBox(QMessageBox.Icon.Question, APP_NAME, f"{', '.join(clash)} already exist in {target}.", parent=self)
                rep = box.addButton("Replace", QMessageBox.ButtonRole.AcceptRole)
                keep = box.addButton("Keep both", QMessageBox.ButtonRole.AcceptRole)
                box.addButton(QMessageBox.StandardButton.Cancel)
                box.exec()
                if box.clickedButton() not in (rep, keep):
                    return
                conflict = "replace" if box.clickedButton() is rep else "keep_both"
            args += ["--to", str(target), "--conflict", conflict]
        else:
            args += ["--conflict", "replace"]
        events = run_job_dialog(self, args, "Exporting…")
        if events is not None:
            files = next((e["files"] for e in events if e.get("event") == "exported"), [])
            if files:
                self.last_export_dir = Path(files[0]).parent
                settings().setValue("last_export", str(self.last_export_dir))
            self.statusBar().showMessage(f"Saved {len(files)} files to {self.last_export_dir}", 10000)

    def export_to(self):
        """Export to a folder picked now."""
        d = QFileDialog.getExistingDirectory(self, "Export to", settings().value("last_export", str(Path.home())))
        if d:
            self.export_clicked(Path(d))

    def open_export_folder(self):
        """Open the folder of the last export, else the scan's own."""
        if self.last_export_dir and self.last_export_dir.exists():
            open_path(self.last_export_dir)
        elif self.current:
            open_path(self.current / "out" if (self.current / "out").exists() else self.current)

    def enter_known(self, intro: str = ""):
        """Ask for one real measurement and resize the model by it. intro: why it is asked."""
        if not self.current or self.build_job:
            return
        meta = read_json(self.current / "scan.json", {})
        dlg = KnownSizeDialog(self, intro, bool(meta.get("known")))
        r = dlg.exec()
        if not r:
            return
        if r == KnownSizeDialog.CLEAR:
            meta.pop("known", None)
        else:
            meta["known"] = dlg.known()
        atomic_write_json(self.current / "scan.json", meta)
        self._start_build(self.current)  # the model is cached: only rescales and exports (seconds)

    # -------------------------------------------------- tools / help
    # -------------------------------------------------- step by step
    def open_step_settings(self, step: int):
        """The settings of a step."""
        StepSettingsDialog(self, self.quality(), step).exec()

    def reset_defaults(self) -> bool:
        """Every build setting back to the stock values: step settings, quality, power, GPU, export formats.
        Scans, folders, camera profiles and the mat size are left alone (they describe your setup, not an experiment)."""
        if self.build_job:
            QMessageBox.information(self, APP_NAME, "Wait for the build to finish (or stop it), then reset.")
            return False
        if QMessageBox.question(self, APP_NAME, "Put every build setting back to its default?\n\nStep settings, quality, power, GPU and "
                                "export formats are reset. Scans, folders, camera profiles and the mat size are kept.") != QMessageBox.StandardButton.Yes:
            return False
        rec, s = syscheck.recommend(), settings()
        s.remove("params")
        s.setValue("quality", rec["quality"])
        s.setValue("power", rec["power"])
        self._check(self.q_group, rec["quality"])
        self._check(self.p_group, rec["power"])
        self.gpu_box.setChecked(False)
        for f, cb in self.fmt_boxes.items():
            cb.setChecked(f in DEFAULT_FORMATS)
        self.update_buttons()
        self.statusBar().showMessage("All build settings are back to their defaults.", 8000)
        return True

    def clear_cache(self):
        """Move the finished steps to the Recycle Bin; photos and exports stay."""
        from PySide6.QtCore import QFile

        p = self.current
        if not p or p == self.building:
            return
        if QMessageBox.question(self, APP_NAME, f"Clear the cache of '{p.name}'?\n\nIts finished steps, masks and edited shape go to the "
                                "Recycle Bin, so the next build starts from scratch. Photos and exported files are kept.") != QMessageBox.StandardButton.Yes:
            return
        failed = [t.name for t in (p / "cache", p / "masks", p / "out" / "report.json") if t.exists() and not QFile.moveToTrash(str(t))]
        if failed:
            QMessageBox.warning(self, APP_NAME, f"Could not move {', '.join(failed)} to the Recycle Bin (is a file open in another program?).")
        self.kept_stages = None
        self.refresh_scans(p)

    def _open_result(self, rel: str):
        """Open a step's result in the program it belongs to. rel: its path inside the scan."""
        t = self.current / rel if self.current else None
        if not t or not t.exists():
            return QMessageBox.information(self, APP_NAME, f"There is no {rel} yet: run the build up to this step first (▶).")
        open_path(t)

    def edit_shape(self):
        """out/shape.obj for Blender: a copy of the build's shape, made only when asked, so an edit there is never overwritten."""
        from PySide6.QtCore import QFile

        p = self.current
        src = p / "cache" / "shape.obj" if p else None
        if not src or not src.exists():
            return QMessageBox.information(self, APP_NAME, "There is no shape yet: run the build up to step 6 first (▶).")
        dst = p / "out" / "shape.obj"
        if dst.exists():
            box = QMessageBox(QMessageBox.Icon.Question, APP_NAME, "out/shape.obj already exists (it may hold your edit).", parent=self)
            new = box.addButton("Replace it with the built shape", QMessageBox.ButtonRole.AcceptRole)
            keep = box.addButton("Open the existing file", QMessageBox.ButtonRole.AcceptRole)
            box.addButton(QMessageBox.StandardButton.Cancel)
            box.exec()
            if box.clickedButton() not in (new, keep):
                return
            if box.clickedButton() is new and not QFile.moveToTrash(str(dst)):  # the old one goes to the Recycle Bin, not lost
                return QMessageBox.warning(self, APP_NAME, "Could not move the old shape.obj to the Recycle Bin (is it open in Blender?).")
        if not dst.exists():
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(src, dst)
        open_path(dst)

    def use_edited_shape(self):
        """Pick a shape edited in Blender and have it textured."""
        p = self.current
        if not p:
            return
        f, _ = QFileDialog.getOpenFileName(self, "Edited shape", str(p / "out"), "3D shapes (*.obj *.ply *.stl *.glb)")
        if f:
            self._ask_build(["--mesh", f])

    def use_original_shape(self):
        """Go back from an edited shape to the measured one."""
        if self.current and (self.current / "cache" / "edited.npz").exists():
            self._ask_build(["--original-shape"])
        else:
            QMessageBox.information(self, APP_NAME, "This scan already uses the original shape.")

    def _set_dark(self, on: bool):
        """Dark or light, and remember it."""
        settings().setValue("theme", "dark" if on else "light")
        QApplication.styleHints().setColorScheme(Qt.ColorScheme.Dark if on else Qt.ColorScheme.Light)

    def open_settings(self):
        """The settings window; its quality and power are taken over at once."""
        if SettingsDialog(self).exec():
            self._check(self.q_group, settings().value("quality", "normal"))
            self._check(self.p_group, settings().value("power", "balanced"))
            self.refresh_scans()

    def gui_info(self):
        """What only the window knows, for the PC check: graphics and screen."""
        scr = QApplication.primaryScreen().size()
        return {"graphics": f"Qt Quick 3D ({qVersion()})" if self.preview_ok else None, "screen": (scr.width(), scr.height())}

    def check_pc(self):
        """Show whether this PC is good enough, and which settings suit it."""
        lines = syscheck.check_pc(scans_dir(), port(), self.gui_info())
        rec = syscheck.recommend()
        TableDialog(self, "Check my PC", lines, f"Recommended: quality {rec['quality']}, power {rec['power']}. {rec['high_reason']}").exec()

    def about(self):
        """Version and licence."""
        notices = ROOT / "THIRD_PARTY_NOTICES.txt"
        QMessageBox.about(self, f"About {APP_NAME}",
                          f"<h3>{APP_NAME} {__version__}</h3><p>Photos or video of an object → measured 3D model, on a normal PC.</p>"
                          "<p>MIT licence. Everything runs on this PC; no telemetry. The only automatic network request is the daily "
                          "update check; add-ons download only when you click Install.</p>"
                          f"<p>Third-party software: see {notices.name} in the install folder.</p>")

    def report_problem(self):
        """Save a zip for a bug report: logs and reports, without photos, user name or paths. Nothing is sent."""
        desk = Path.home() / "Desktop"
        out = (desk if desk.exists() else Path.home()) / f"Photogrammetry-problem-{time.strftime('%Y%m%d-%H%M')}.zip"
        if QMessageBox.question(self, "Report a problem",
                                f"Save a zip to {out.parent.name} with the app logs, the selected scan's report, build log and capture log, and the PC check?\n\n"
                                "No photos are included, and your user name and folder paths are removed. Nothing is sent: "
                                "you choose whether to send the file.") != QMessageBox.StandardButton.Yes:
            return
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted((app_data_dir() / "logs").glob("app.log*")):
                z.writestr(f"logs/{f.name}", scrub(f.read_text("utf-8", "replace")))
            if self.current:
                for name in ("out/report.json", "build.log", "diagnostics/capture_log.jsonl"):  # the log is text only: its pictures stay out
                    f = self.current / name
                    if f.exists():
                        z.writestr(f"scan/{Path(name).name}", scrub(f.read_text("utf-8", "replace")))
            z.writestr("pc_check.txt", scrub(syscheck.format_table(syscheck.check_pc(scans_dir(), port(), self.gui_info()))) + f"\nversion {__version__}\n")
        QMessageBox.information(self, APP_NAME, f"Saved {out}")
        open_path(out.parent)

    # -------------------------------------------------- updates / startup
    def _startup_tasks(self):
        """After the window is up: the first PC check, the update check, newer add-ons."""
        s = settings()
        if s.value("first_run_done", "false") != "true":
            s.setValue("first_run_done", "true")
            self.check_pc()
        if s.value("updates", "true") == "true":
            self.check_updates()
        if any(a["update"] for a in addons.status()):
            self._addon_worker = Worker(addons.update_all)
            self._addon_worker.done.connect(lambda done: done and self.statusBar().showMessage(f"Add-ons updated: {', '.join(done)}", 8000))
            self._addon_worker.start()

    def check_updates(self, force=False):
        """Look for a new version in the background. force: also when it is not due yet, and say so when there is none."""
        self._upd_worker = Worker(updater.check, force)
        self._upd_worker.done.connect(lambda info: self._update_found(info, force))
        self._upd_worker.start()

    def _update_found(self, info, force):
        """There may be a new version (info, or None). A running build is never interrupted by it."""
        if not info:
            if force:
                QMessageBox.information(self, APP_NAME, "You have the latest version." if updater.UPDATE_REPO else "Update checks are not set up in this copy.")
            return
        if self.build_job:  # never interrupt a build: show the banner when it ends
            self.pending_update = info
        else:
            self._show_update_banner(info)

    def _show_update_banner(self, info):
        """Offer the new version at the top of the window."""
        self.pending_update = info
        self.banner_text.setText(f"Version {info['version']} available")
        self.banner.show()

    def _update_notes(self):
        """Open the new version's release page."""
        if self.pending_update:
            QDesktopServices.openUrl(QUrl(self.pending_update["notes_url"]))

    def _update_now(self):
        """Download the new version, check it, start its installer and close the app."""
        info = self.pending_update
        if not info or self.build_job:
            return
        dlg = QProgressDialog("Downloading update…", None, 0, 100, self)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.show()
        w = Worker(updater.download_and_verify, info)
        w.done.connect(lambda path: (dlg.close(), updater.run_installer(path), QApplication.quit()))
        w.failed.connect(lambda m: (dlg.close(), QMessageBox.warning(self, APP_NAME, m)))
        self._dl_worker = w
        w.start()

    def closeEvent(self, e):
        """Closing while a build runs asks first, then stops it."""
        if self.build_job:
            if QMessageBox.question(self, APP_NAME, "Build running: stop it? Progress is kept.") != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self.build_job.cancel()
            self.build_job.p.waitForFinished(5000)
        e.accept()


# ---------------------------------------------------------------- startup


def _excepthook(et, ev, tb):
    """An error nobody caught: log it and tell the user, and go on."""
    log.error("unhandled error", exc_info=(et, ev, tb))
    details = scrub("".join(traceback.format_exception(et, ev, tb)))
    box = QMessageBox(QMessageBox.Icon.Warning, APP_NAME, f"Something went wrong. Your scans are safe.\n\n{ev}")
    copy = box.addButton("Copy details", QMessageBox.ButtonRole.ActionRole)
    logs = box.addButton("Open log", QMessageBox.ButtonRole.ActionRole)
    box.addButton(QMessageBox.StandardButton.Close)
    box.exec()
    if box.clickedButton() is copy:
        QApplication.clipboard().setText(details)
    elif box.clickedButton() is logs:
        open_path(app_data_dir() / "logs")


def _qt_messages(mode, ctx, msg):
    """Qt's own messages go to the log."""
    log.debug("qt: %s", msg)


def run() -> int:
    """Start the app. A second start brings the window that is already open to the front. Returns the exit code."""
    from PySide6.QtCore import qInstallMessageHandler

    setup_logging()
    addons.register()
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    theme = settings().value("theme")  # View → Dark mode; nothing saved = follow Windows
    if theme in ("dark", "light"):
        app.styleHints().setColorScheme(Qt.ColorScheme.Dark if theme == "dark" else Qt.ColorScheme.Light)
    user = os.environ.get("USERNAME") or os.environ.get("USER") or "user"
    name = f"{APP_NAME}-{hashlib.sha256(user.encode()).hexdigest()[:10]}"
    sock = QLocalSocket()
    sock.connectToServer(name)
    if sock.waitForConnected(300):  # already running: bring that window forward instead
        sock.write(b"raise")
        sock.flush()
        sock.waitForBytesWritten(300)
        return 0
    QLocalServer.removeServer(name)
    server = QLocalServer()
    server.setSocketOptions(QLocalServer.SocketOption.UserAccessOption)  # only this user can talk to it
    server.listen(name)
    sys.excepthook = _excepthook
    qInstallMessageHandler(_qt_messages)
    win = MainWindow()

    def bring_front():
        c = server.nextPendingConnection()
        if c:
            c.close()
        win.showNormal()
        win.raise_()
        win.activateWindow()

    server.newConnection.connect(bring_front)
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(run())

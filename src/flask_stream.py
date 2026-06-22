"""Optional Flask MJPEG preview stream."""

from __future__ import annotations

import atexit
import os
import re
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Generator
from urllib.parse import urlsplit, urlunsplit

import cv2
import requests
from flask import Flask, Response

from config import LIVE_FRAME_WIDTH, LIVE_SOURCE

try:
    from config import DRAW_CHAIR_BOXES
except ImportError:
    DRAW_CHAIR_BOXES = False

try:
    from config import STREAM_FPS
except ImportError:
    STREAM_FPS = 15.0

# Min seconds between drawing/encoding a stream frame (0 = uncapped).
_STREAM_MIN_DT = 1.0 / STREAM_FPS if STREAM_FPS and STREAM_FPS > 0 else 0.0

from src.drawing import draw_annotations
from src.live_camera import AsyncFaceRecognitionWorker, _parse_source, make_grabber, resize_keep_aspect


app = Flask(__name__)
STREAM_SOURCE = _parse_source(sys.argv[1]) if len(sys.argv) > 1 else LIVE_SOURCE
SNAPSHOT_DIR = Path("data") / "connection_snapshots"
FLASK_HOST = os.environ.get("FLASK_STREAM_HOST", "127.0.0.1")
FLASK_PORT = int(os.environ.get("FLASK_STREAM_PORT", "3003"))
EXPECTED_SERVER_PUBLIC_IP = os.environ.get("EXPECTED_SERVER_PUBLIC_IP", "3.109.74.250")
PUBLIC_IP_CHECK_URL = os.environ.get("PUBLIC_IP_CHECK_URL", "https://api.ipify.org")


def _mask_source(source: int | str) -> str:
    raw = str(source)
    if "://" not in raw:
        return raw
    try:
        parts = urlsplit(raw)
    except ValueError:
        return raw

    if not parts.username and not parts.password:
        return raw

    host = parts.hostname or ""
    if parts.port is not None:
        host = f"{host}:{parts.port}"
    netloc = f"{parts.username or 'user'}:***@{host}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


print(f"using stream source: {_mask_source(STREAM_SOURCE)}", flush=True)


def log_server_public_ip() -> None:
    print(f"camera allowlist expected server ip: {EXPECTED_SERVER_PUBLIC_IP}", flush=True)
    print(f"public ip check request sent: {PUBLIC_IP_CHECK_URL}", flush=True)
    try:
        response = requests.get(PUBLIC_IP_CHECK_URL, timeout=5)
        response.raise_for_status()
    except Exception as exc:
        print(f"server public ip check failed: {exc}", flush=True)
        return

    public_ip = response.text.strip()
    print(f"server public ip detected: {public_ip}", flush=True)
    if public_ip == EXPECTED_SERVER_PUBLIC_IP:
        print("server ip allowlist match", flush=True)
    else:
        print("server ip allowlist mismatch: camera may block this server", flush=True)


def _source_slug(source: int | str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(source)).strip("_")
    return slug[:80] or "camera"


def save_connection_snapshot(frame, source: int | str = STREAM_SOURCE) -> None:
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    source_slug = _source_slug(_mask_source(source))
    path = SNAPSHOT_DIR / f"{timestamp}_{source_slug}.jpg"
    if cv2.imwrite(str(path), frame):
        print(f"snapshot saved: {path}", flush=True)
    else:
        print(f"snapshot save failed: {path}", flush=True)


class CameraService:
    def __init__(self, source: int | str) -> None:
        self.source = source
        self.lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.grabber: Any | None = None
        self.worker: AsyncFaceRecognitionWorker | None = None
        self.latest_frame = None
        self.last_error = ""
        self.snapshot_saved = False

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.worker is not None:
            self.worker.stop()
        if self.grabber is not None:
            self.grabber.stop()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def _run(self) -> None:
        retry_seconds = 5.0
        while not self.stop_event.is_set():
            try:
                print("camera service starting", flush=True)
                print(f"connection request sent: {_mask_source(self.source)}", flush=True)
                self.grabber = make_grabber(self.source).start()
                print(f"connection successful: {_mask_source(self.source)}", flush=True)
                self.worker = AsyncFaceRecognitionWorker(self.grabber, LIVE_FRAME_WIDTH).start()
                self.last_error = ""
                got_visuals_logged = False
                last_draw = 0.0
                last_frame_id = -1

                while not self.stop_event.is_set():
                    # Cap draw/encode rate to STREAM_FPS to save CPU.
                    if _STREAM_MIN_DT:
                        wait = _STREAM_MIN_DT - (time.time() - last_draw)
                        if wait > 0:
                            time.sleep(min(wait, 0.05))
                            continue

                    frame, frame_id = self.grabber.read_latest()
                    if frame is None:
                        time.sleep(0.02)
                        continue
                    if frame_id == last_frame_id:
                        time.sleep(0.02)
                        continue
                    last_draw = time.time()
                    last_frame_id = frame_id

                    if not got_visuals_logged:
                        print(f"Got visuals: {_mask_source(self.source)}", flush=True)
                        got_visuals_logged = True

                    frame = resize_keep_aspect(frame, LIVE_FRAME_WIDTH)
                    annotated = draw_annotations(
                        frame,
                        self.worker.read_results(),
                        chairs=self.worker.read_chairs(),
                        draw_chairs=DRAW_CHAIR_BOXES,
                        empty_chairs=self.worker.read_empty_chairs(),
                        occupied_chairs=self.worker.read_occupied_chairs(),
                        on_hold_chairs=self.worker.read_on_hold_chairs(),
                        person_polygons=self.worker.read_person_polygons(),
                        chair_polygons=self.worker.read_chair_polygons(),
                        empty_chairs_conf=self.worker.read_empty_chairs_conf(),
                        occupied_chairs_conf=self.worker.read_occupied_chairs_conf(),
                        on_hold_chairs_conf=self.worker.read_on_hold_chairs_conf(),
                    )

                    with self.lock:
                        self.latest_frame = annotated.copy()

                    if not self.snapshot_saved:
                        save_connection_snapshot(annotated, self.source)
                        self.snapshot_saved = True
            except Exception as exc:
                self.last_error = str(exc)
                print(f"connection failed: {exc}", flush=True)
                print(f"camera service error: {exc}", flush=True)
            finally:
                if self.worker is not None:
                    self.worker.stop()
                    self.worker = None
                if self.grabber is not None:
                    self.grabber.stop()
                    self.grabber = None

            if not self.stop_event.is_set():
                print(f"camera retrying in {retry_seconds:.0f}s", flush=True)
                self.stop_event.wait(retry_seconds)

    def read_frame(self):
        with self.lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()


camera_service = CameraService(STREAM_SOURCE)
atexit.register(camera_service.stop)


def generate_frames() -> Generator[bytes, None, None]:
    """Yield annotated JPEG frames as MJPEG chunks."""
    camera_service.start()
    last_encode = 0.0
    while True:
        # The annotated frame only changes at STREAM_FPS, so re-encoding faster
        # just burns CPU. Pace the encode/yield to the same rate.
        if _STREAM_MIN_DT:
            wait = _STREAM_MIN_DT - (time.time() - last_encode)
            if wait > 0:
                time.sleep(min(wait, 0.05))
                continue

        frame = camera_service.read_frame()
        if frame is None:
            time.sleep(0.2)
            continue
        last_encode = time.time()

        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )


@app.route("/")
def index() -> str:
    """Return simple browser preview page."""
    return """
<!doctype html>
<html>
  <head>
    <title>Local Face Recognition</title>
    <style>
      body { margin: 0; background: #111; display: grid; place-items: center; min-height: 100vh; }
      img { max-width: 100vw; max-height: 100vh; }
    </style>
  </head>
  <body>
    <img src="/video_feed" alt="Local face recognition stream">
  </body>
</html>
"""


@app.route("/video_feed")
def video_feed() -> Response:
    """Return MJPEG stream response."""
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


if __name__ == "__main__":
    log_server_public_ip()
    camera_service.start()
    app.run(host=FLASK_HOST, port=FLASK_PORT, threaded=True)

"""Live webcam, RTSP or HTTP-snapshot face recognition with threaded capture."""

from __future__ import annotations

import os
import threading
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import cv2
import numpy as np
import requests
from requests.auth import HTTPBasicAuth, HTTPDigestAuth

from config import (
    CTX_ID,
    DET_SIZE,
    ENABLE_FACE_RECOGNITION,
    FACE_DB_PATH,
    LIVE_FRAME_WIDTH,
    LIVE_SOURCE,
    LOG_COOLDOWN_SECONDS,
    LOG_CSV_PATH,
    MODEL_NAME,
    PROCESS_EVERY_N_FRAMES,
    RECOGNITION_THRESHOLD,
    RTSP_TRANSPORT,
    TRACKER_TYPE,
)

try:
    from config import (
        CHAIR_DETECT_INTERVAL_SECONDS,
        MAX_INFERENCE_THREADS,
        TARGET_INFERENCE_FPS,
    )
except ImportError:
    TARGET_INFERENCE_FPS = 0.0
    CHAIR_DETECT_INTERVAL_SECONDS = 0.0
    MAX_INFERENCE_THREADS = 0

try:
    from config import (
        EMPLOYEE_EMAIL_FILENAME,
        ENABLE_LOGIN_EMAIL,
        LOGIN_ATTACH_SNAPSHOT,
        LOGIN_CONFIRM_FRAMES,
        LOGIN_CONFIRM_WINDOW_SECONDS,
        LOGIN_LOG_PATH,
        LOGIN_MIN_SCORE,
        LOGIN_SNAPSHOT_DIR,
        REFERENCE_DIR,
        SMTP_FROM,
        SMTP_FROM_NAME,
        SMTP_HOST,
        SMTP_PASS,
        SMTP_PORT,
        SMTP_USE_TLS,
        SMTP_USER,
    )
except ImportError:
    ENABLE_LOGIN_EMAIL = False

from src.perf import configure_inference_threads

if ENABLE_LOGIN_EMAIL:
    from src.email_notifier import EmailNotifier
    from src.login_notifier import LoginNotifier, load_employee_emails

try:
    from config import (
        SNAPSHOT_AUTH,
        SNAPSHOT_PASS,
        SNAPSHOT_POLL_INTERVAL,
        SNAPSHOT_USER,
    )
except ImportError:
    SNAPSHOT_USER = ""
    SNAPSHOT_PASS = ""
    SNAPSHOT_AUTH = "digest"
    SNAPSHOT_POLL_INTERVAL = 0.1

try:
    from config import FFMPEG_BIN, FFPROBE_BIN
except ImportError:
    FFMPEG_BIN = "ffmpeg"
    FFPROBE_BIN = "ffprobe"

try:
    from config import (
        ABSENCE_LOG_PATH,
        ABSENCE_SCREENSHOT_DIR,
        ABSENCE_THRESHOLD_SECONDS,
        CHAIR_CENTER_DIST_RATIO,
        CHAIR_CLASS_IDS,
        CHAIR_HORIZONTAL_OVERLAP,
        CHAIR_IOU_THRESHOLD,
        DRAW_CHAIR_BOXES,
        ENABLE_ABSENCE_SCREENSHOTS,
        ENABLE_CHAIR_MONITORING,
        FACE_IN_PERSON_RATIO,
        PERSON_CLASS_IDS,
        SEAT_MAP_PATH,
        USE_SEAT_MAP,
        VALIDATE_WITH_REFERENCE_SEATS,
        YOLO_CHAIR_CONF,
        YOLO_MODEL_PATH,
        YOLO_PERSON_CONF,
    )
except ImportError:
    ENABLE_CHAIR_MONITORING = False
    DRAW_CHAIR_BOXES = False
    USE_SEAT_MAP = False
    VALIDATE_WITH_REFERENCE_SEATS = False
    SEAT_MAP_PATH = ""
    ENABLE_ABSENCE_SCREENSHOTS = True  # safe default

from src.drawing import draw_annotations

if ENABLE_CHAIR_MONITORING:
    from src.chair_monitor import ChairMonitor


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


def log_connection_step(step: str, source: int | str | None = None) -> None:
    suffix = f": {_mask_source(source)}" if source is not None else ""
    print(f"{step}{suffix}", flush=True)


def open_video_capture(source: int | str) -> cv2.VideoCapture:
    """Open camera/RTSP source with options that reduce RTSP decode issues."""
    if isinstance(source, str) and source.lower().startswith("rtsp://"):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
            f"rtsp_transport;{RTSP_TRANSPORT}|"
            "stimeout;10000000|"
            "max_delay;500000"
        )
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    else:
        cap = cv2.VideoCapture(source)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class FrameGrabber:
    """Read frames on a background thread and keep only the latest frame."""

    def __init__(self, source: int | str) -> None:
        self.source = source
        self.cap = open_video_capture(source)
        self.lock = threading.Lock()
        self.latest_frame: np.ndarray | None = None
        self.latest_frame_id = 0
        self.running = False
        self.thread: threading.Thread | None = None
        self._got_visuals_logged = False

    def start(self) -> "FrameGrabber":
        """Start capture thread."""
        log_connection_step("connection request sent", self.source)
        if not self.cap.isOpened():
            log_connection_step("connection failed", self.source)
            raise RuntimeError(f"cannot open camera source: {self.source}")

        log_connection_step("connection successful", self.source)
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self) -> None:
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.02)
                continue

            if not self._got_visuals_logged:
                log_connection_step("Got visuals", self.source)
                self._got_visuals_logged = True

            with self.lock:
                self.latest_frame = frame
                self.latest_frame_id += 1

    def read(self) -> np.ndarray | None:
        """Return a copy of the latest frame, or None if none is ready."""
        with self.lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def read_latest(self) -> tuple[np.ndarray | None, int]:
        """Return ``(frame copy, frame_id)`` for duplicate-frame suppression."""
        with self.lock:
            if self.latest_frame is None:
                return None, self.latest_frame_id
            return self.latest_frame.copy(), self.latest_frame_id

    def stop(self) -> None:
        """Stop capture and release camera."""
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        self.cap.release()


class HttpSnapshotGrabber:
    """Poll an HTTP JPEG snapshot URL and keep only the latest decoded frame."""

    def __init__(
        self,
        url: str,
        user: str = "",
        password: str = "",
        auth_kind: str = "digest",
        poll_interval: float = 0.1,
    ) -> None:
        self.url = url
        self.poll_interval = poll_interval
        self.session = requests.Session()
        if user:
            if auth_kind.lower() == "basic":
                self.session.auth = HTTPBasicAuth(user, password)
            else:
                self.session.auth = HTTPDigestAuth(user, password)
        self.lock = threading.Lock()
        self.latest_frame: np.ndarray | None = None
        self.latest_frame_id = 0
        self.running = False
        self.thread: threading.Thread | None = None
        self._got_visuals_logged = False

    def start(self) -> "HttpSnapshotGrabber":
        log_connection_step("connection request sent", self.url)
        try:
            r = self.session.get(self.url, timeout=10)
            r.raise_for_status()
            log_connection_step("connection successful", self.url)
            frame = self._decode(r.content)
            if frame is None:
                raise RuntimeError("first snapshot did not decode")
            log_connection_step("Got visuals", self.url)
            self._got_visuals_logged = True
        except Exception as exc:
            log_connection_step(f"connection failed: {exc}", self.url)
            raise RuntimeError(f"cannot open snapshot source {self.url}: {exc}") from exc

        with self.lock:
            self.latest_frame = frame
            self.latest_frame_id += 1

        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    @staticmethod
    def _decode(data: bytes) -> np.ndarray | None:
        arr = np.frombuffer(data, dtype=np.uint8)
        if arr.size == 0:
            return None
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)

    def _run(self) -> None:
        while self.running:
            try:
                r = self.session.get(self.url, timeout=10)
                if r.status_code == 200 and r.content:
                    frame = self._decode(r.content)
                    if frame is not None:
                        with self.lock:
                            self.latest_frame = frame
                            self.latest_frame_id += 1
            except Exception:
                time.sleep(0.5)
                continue
            if self.poll_interval > 0:
                time.sleep(self.poll_interval)

    def read(self) -> np.ndarray | None:
        with self.lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def read_latest(self) -> tuple[np.ndarray | None, int]:
        with self.lock:
            if self.latest_frame is None:
                return None, self.latest_frame_id
            return self.latest_frame.copy(), self.latest_frame_id

    def stop(self) -> None:
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        self.session.close()


class FFmpegRtspGrabber:
    """Read raw BGR frames from an RTSP stream via system ffmpeg (handles H.265)."""

    def __init__(
        self,
        url: str,
        ffmpeg_bin: str = "ffmpeg",
        ffprobe_bin: str = "ffprobe",
        transport: str = "tcp",
    ) -> None:
        self.url = url
        self.ffmpeg_bin = ffmpeg_bin
        self.ffprobe_bin = ffprobe_bin
        self.transport = transport
        self.width = 0
        self.height = 0
        self.lock = threading.Lock()
        self.latest_frame: np.ndarray | None = None
        self.latest_frame_id = 0
        self.running = False
        self.thread: threading.Thread | None = None
        self.proc = None
        self._got_visuals_logged = False

    def _probe_dimensions(self) -> tuple[int, int]:
        import subprocess
        cmd = [
            self.ffprobe_bin,
            "-v", "error",
            "-rtsp_transport", self.transport,
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "csv=s=x:p=0",
            self.url,
        ]
        try:
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"ffprobe timeout on {self.url}") from exc
        if out.returncode != 0:
            raise RuntimeError(f"ffprobe failed: {out.stderr.strip()}")
        parts = out.stdout.strip().split("x")
        if len(parts) != 2:
            raise RuntimeError(f"ffprobe unexpected output: {out.stdout!r}")
        return int(parts[0]), int(parts[1])

    def start(self) -> "FFmpegRtspGrabber":
        import subprocess
        log_connection_step("connection request sent", self.url)
        try:
            self.width, self.height = self._probe_dimensions()
        except Exception as exc:
            log_connection_step(f"connection failed: {exc}", self.url)
            raise
        log_connection_step("connection successful", self.url)
        print(f"ffmpeg stream {self.width}x{self.height}")

        cmd = [
            self.ffmpeg_bin,
            "-loglevel", "error",
            "-rtsp_transport", self.transport,
            "-fflags", "nobuffer",
            "-flags", "low_delay",
            "-i", self.url,
            "-an",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-vsync", "passthrough",
            "-",
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )

        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self) -> None:
        frame_bytes = self.width * self.height * 3
        stdout = self.proc.stdout
        while self.running:
            buf = stdout.read(frame_bytes)
            if not buf or len(buf) < frame_bytes:
                break
            frame = np.frombuffer(buf, dtype=np.uint8).reshape((self.height, self.width, 3))
            if not self._got_visuals_logged:
                log_connection_step("Got visuals", self.url)
                self._got_visuals_logged = True
            with self.lock:
                self.latest_frame = frame
                self.latest_frame_id += 1

    def read(self) -> np.ndarray | None:
        with self.lock:
            if self.latest_frame is None:
                return None
            return self.latest_frame.copy()

    def read_latest(self) -> tuple[np.ndarray | None, int]:
        with self.lock:
            if self.latest_frame is None:
                return None, self.latest_frame_id
            return self.latest_frame.copy(), self.latest_frame_id

    def stop(self) -> None:
        self.running = False
        if self.proc is not None:
            try:
                self.proc.kill()
            except Exception:
                pass
            self.proc = None
        if self.thread is not None:
            self.thread.join(timeout=2.0)


def make_grabber(source: int | str) -> Any:
    """Pick the right grabber for the source (HTTP snapshot, RTSP via ffmpeg, or webcam)."""
    if isinstance(source, str):
        lower = source.lower()
        if lower.startswith(("http://", "https://")):
            return HttpSnapshotGrabber(
                source,
                user=SNAPSHOT_USER,
                password=SNAPSHOT_PASS,
                auth_kind=SNAPSHOT_AUTH,
                poll_interval=SNAPSHOT_POLL_INTERVAL,
            )
        if lower.startswith("rtsp://"):
            return FFmpegRtspGrabber(
                source,
                ffmpeg_bin=FFMPEG_BIN,
                ffprobe_bin=FFPROBE_BIN,
                transport=RTSP_TRANSPORT,
            )
    return FrameGrabber(source)


def _make_chair_monitor(source: int | str | None = None) -> "ChairMonitor | None":
    """Build a ChairMonitor from config, or return None if monitoring is off."""
    if not ENABLE_CHAIR_MONITORING:
        return None

    import re
    resolved_path = SEAT_MAP_PATH
    exclude_regions = []
    channel_id = None
    if source is not None:
        raw = str(source)
        if raw.isdigit():
            channel_id = raw
        else:
            # Match Hikvision /channels/101 or similar
            match = re.search(r'/channels?/(\d+)', raw, re.IGNORECASE)
            if match:
                channel_id = match.group(1)
            else:
                # Match pattern like camera_101 or seat_map_101 or just any 3-4 digit number
                match = re.search(r'(?:camera|seat_map|channel|ch)?_?(\d{3,4})', raw, re.IGNORECASE)
                if match:
                    channel_id = match.group(1)
        if channel_id:
            resolved_path = f"logs/seat_map_{channel_id}.json"

    # Try to load custom interactive mask JSON first
    mask_loaded = False
    if channel_id:
        mask_path = f"logs/mask_{channel_id}.json"
        if os.path.exists(mask_path):
            try:
                import json
                with open(mask_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict) and "exclude_regions" in data:
                        exclude_regions = data["exclude_regions"]
                        mask_loaded = True
                        print(f"[ChairMonitor] Loaded {len(exclude_regions)} custom mask regions from {mask_path}", flush=True)
            except Exception as e:
                print(f"[ChairMonitor] Warning: Failed to load mask JSON from {mask_path} ({e})", flush=True)

    if not mask_loaded:
        try:
            from config import EXCLUDE_CHAIR_REGIONS
            if channel_id and isinstance(EXCLUDE_CHAIR_REGIONS, dict):
                exclude_regions = EXCLUDE_CHAIR_REGIONS.get(channel_id, [])
            elif isinstance(EXCLUDE_CHAIR_REGIONS, list):
                exclude_regions = EXCLUDE_CHAIR_REGIONS
        except (ImportError, AttributeError):
            pass

    return ChairMonitor(
        model_path=YOLO_MODEL_PATH,
        person_class_ids=PERSON_CLASS_IDS,
        chair_class_ids=CHAIR_CLASS_IDS,
        person_conf=YOLO_PERSON_CONF,
        chair_conf=YOLO_CHAIR_CONF,
        iou_threshold=CHAIR_IOU_THRESHOLD,
        center_dist_ratio=CHAIR_CENTER_DIST_RATIO,
        horizontal_overlap=CHAIR_HORIZONTAL_OVERLAP,
        face_in_person_ratio=FACE_IN_PERSON_RATIO,
        absence_threshold_seconds=ABSENCE_THRESHOLD_SECONDS,
        absence_log_path=ABSENCE_LOG_PATH,
        absence_screenshot_dir=ABSENCE_SCREENSHOT_DIR,
        enable_absence_screenshots=ENABLE_ABSENCE_SCREENSHOTS,
        use_seat_map=USE_SEAT_MAP,
        seat_map_path=resolved_path,
        exclude_regions=exclude_regions,
        validate_with_reference_seats=VALIDATE_WITH_REFERENCE_SEATS,
    )



def _make_login_notifier() -> "LoginNotifier | None":
    """Build a LoginNotifier (+ async EmailNotifier) from config, or None if off."""
    if not ENABLE_LOGIN_EMAIL:
        return None
    email_map = load_employee_emails(REFERENCE_DIR, EMPLOYEE_EMAIL_FILENAME)
    print(f"login email enabled; {len(email_map)} employee email(s) loaded.", flush=True)
    notifier = EmailNotifier(
        host=SMTP_HOST,
        port=SMTP_PORT,
        user=SMTP_USER,
        password=SMTP_PASS,
        sender=SMTP_FROM,
        sender_name=SMTP_FROM_NAME,
        use_tls=SMTP_USE_TLS,
    )
    return LoginNotifier(
        notifier=notifier,
        email_map=email_map,
        log_path=LOGIN_LOG_PATH,
        snapshot_dir=LOGIN_SNAPSHOT_DIR,
        confirm_frames=LOGIN_CONFIRM_FRAMES,
        confirm_window_seconds=LOGIN_CONFIRM_WINDOW_SECONDS,
        min_score=LOGIN_MIN_SCORE,
        attach_snapshot=LOGIN_ATTACH_SNAPSHOT,
        from_name=SMTP_FROM_NAME,
    )


class AsyncFaceRecognitionWorker:
    """Process latest camera frame on a worker thread and publish latest results."""

    def __init__(
        self,
        grabber: FrameGrabber,
        width: int = LIVE_FRAME_WIDTH,
    ) -> None:
        self.grabber = grabber
        self.width = width
        self.lock = threading.Lock()
        self.latest_results: list[dict[str, Any]] = []
        self.latest_chairs: list[list[int]] = []
        self.latest_empty_chairs: list[list[int]] = []
        self.latest_occupied_chairs: list[list[int]] = []
        self.latest_on_hold_chairs: list[list[int]] = []
        self.latest_person_polygons: list[list[list[int]]] = []
        self.latest_chair_polygons: list[list[list[int]]] = []
        # Parallel confidence lists (index-aligned with the bbox lists above).
        self.latest_empty_chairs_conf: list[float] = []
        self.latest_occupied_chairs_conf: list[float] = []
        self.latest_on_hold_chairs_conf: list[float] = []
        self.latest_persons_conf: list[float] = []
        self.running = False
        self.thread: threading.Thread | None = None
        self.chair_thread: threading.Thread | None = None
        # Latest frame shared between recognition thread → chair thread.
        self._latest_frame: np.ndarray | None = None
        self._latest_frame_id = 0
        self._frame_lock = threading.Lock()

    def start(self) -> "AsyncFaceRecognitionWorker":
        """Start recognition thread and dedicated chair-detection thread."""
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self) -> None:
        # Cap OpenCV/torch thread pools before any model loads (BLAS/OMP caps
        # are already applied via env vars in config.py).
        configure_inference_threads(MAX_INFERENCE_THREADS)

        if ENABLE_FACE_RECOGNITION:
            print("[RecognitionWorker] Face recognition is ENABLED.", flush=True)
            from src.face_model import FaceModel
            from src.recognizer import FaceRecognizer
            from src.tracker import MultiFaceTracker
            from src.event_logger import RecognitionLogger
            
            face_model = FaceModel(MODEL_NAME, CTX_ID, DET_SIZE)
            recognizer = FaceRecognizer(face_model, FACE_DB_PATH, RECOGNITION_THRESHOLD)
            tracker = MultiFaceTracker(TRACKER_TYPE)
            logger = RecognitionLogger(LOG_CSV_PATH, LOG_COOLDOWN_SECONDS)
        else:
            print("[RecognitionWorker] Face recognition is DISABLED (running chair detection only).", flush=True)
            face_model = None
            recognizer = None
            tracker = None
        source = getattr(self.grabber, "source", None) or getattr(self.grabber, "url", None)
        chair_monitor = _make_chair_monitor(source)
        login_notifier = _make_login_notifier()

        # Start dedicated chair-detection thread (YOLO is too slow to run inline).
        if chair_monitor is not None:
            self.chair_thread = threading.Thread(
                target=self._run_chair_detection,
                args=(chair_monitor,),
                daemon=True,
            )
            self.chair_thread.start()

        # Throttle inferences/sec; capture + display stay at full framerate.
        min_dt = 1.0 / TARGET_INFERENCE_FPS if TARGET_INFERENCE_FPS and TARGET_INFERENCE_FPS > 0 else 0.0
        last_infer = 0.0

        frame_idx = 0
        last_processed_frame_id = -1
        while self.running:
            # Pace the loop to TARGET_INFERENCE_FPS without busy-waiting.
            if min_dt:
                wait = min_dt - (time.time() - last_infer)
                if wait > 0:
                    time.sleep(min(wait, 0.05))
                    continue

            frame, frame_id = self.grabber.read_latest()
            if frame is None:
                time.sleep(0.01)
                continue
            if frame_id == last_processed_frame_id:
                time.sleep(0.01)
                continue

            last_infer = time.time()
            last_processed_frame_id = frame_id
            frame = resize_keep_aspect(frame, self.width)

            # Share latest frame with the chair-detection thread.
            with self._frame_lock:
                self._latest_frame = frame
                self._latest_frame_id = frame_id

            if ENABLE_FACE_RECOGNITION:
                if frame_idx % PROCESS_EVERY_N_FRAMES == 0:
                    results: list[dict[str, Any]] = recognizer.process_frame(frame)
                    tracker.reset(frame, results)
                    # Map recognized faces to YOLO persons and update absence tracking.
                    if chair_monitor is not None:
                        results = chair_monitor.process_recognition(frame, results)
                    if login_notifier is not None:
                        login_notifier.process(results, frame)
                else:
                    results = tracker.update(frame)
                    if chair_monitor is not None:
                        results = chair_monitor.apply_cached_status(results)

                with self.lock:
                    self.latest_results = [
                        {
                            **result,
                            "bbox": list(result["bbox"]),
                        }
                        for result in results
                    ]

                logger.log_results(results, frame)
            else:
                with self.lock:
                    self.latest_results = []

            frame_idx += 1

    def read_results(self) -> list[dict[str, Any]]:
        """Return latest recognition results."""
        with self.lock:
            return [
                {
                    **result,
                    "bbox": list(result["bbox"]),
                }
                for result in self.latest_results
            ]

    def read_chairs(self) -> list[list[int]]:
        """Return latest detected chair boxes (empty if monitoring is off)."""
        with self.lock:
            return [list(c) for c in self.latest_chairs]

    def read_empty_chairs(self) -> list[list[int]]:
        """Return chairs with no person currently sitting."""
        with self.lock:
            return [list(c) for c in self.latest_empty_chairs]

    def read_occupied_chairs(self) -> list[list[int]]:
        """Return chairs that have a person sitting on them."""
        with self.lock:
            return [list(c) for c in self.latest_occupied_chairs]

    def read_person_polygons(self) -> list[list[list[int]]]:
        """Return polygons of currently active tracks."""
        with self.lock:
            return [list(p) for p in self.latest_person_polygons]

    def read_chair_polygons(self) -> list[list[list[int]]]:
        """Return polygons of currently detected chairs."""
        with self.lock:
            return [list(p) for p in self.latest_chair_polygons]

    def read_empty_chairs_conf(self) -> list[float]:
        """Return confidence scores aligned with read_empty_chairs()."""
        with self.lock:
            return list(self.latest_empty_chairs_conf)

    def read_occupied_chairs_conf(self) -> list[float]:
        """Return confidence scores aligned with read_occupied_chairs()."""
        with self.lock:
            return list(self.latest_occupied_chairs_conf)

    def read_on_hold_chairs(self) -> list[list[int]]:
        """Return chairs with personal belongings."""
        with self.lock:
            return [list(c) for c in self.latest_on_hold_chairs]

    def read_on_hold_chairs_conf(self) -> list[float]:
        """Return confidence scores aligned with read_on_hold_chairs()."""
        with self.lock:
            return list(self.latest_on_hold_chairs_conf)

    def read_persons_conf(self) -> list[float]:
        """Return confidence scores aligned with latest detected persons."""
        with self.lock:
            return list(self.latest_persons_conf)

    def _run_chair_detection(self, chair_monitor: Any) -> None:
        """Dedicated thread: run YOLO chair detection continuously.

        Reads the latest camera frame from the shared ``_latest_frame`` buffer,
        runs ``chair_monitor.process()``, then sleeps until the next interval.
        Because this runs in its own thread, face recognition is never blocked.
        """
        interval = max(1.0, float(CHAIR_DETECT_INTERVAL_SECONDS))
        next_scan = 0.0
        last_processed_frame_id = -1
        while self.running:
            now = time.time()
            if now < next_scan:
                time.sleep(min(next_scan - now, 0.05))
                continue

            # Grab the latest frame.
            with self._frame_lock:
                frame = self._latest_frame
                frame_id = self._latest_frame_id

            if frame is None:
                time.sleep(0.5)
                continue
            if frame_id == last_processed_frame_id:
                time.sleep(0.05)
                continue

            try:
                # process_detection() runs YOLO + occupancy and updates chair_monitor caches.
                chair_monitor.process_detection(frame)
                last_processed_frame_id = frame_id
                # Publish results under main lock.
                with self.lock:
                    self.latest_chairs = [
                        list(c) for c in chair_monitor.latest_chairs
                    ]
                    self.latest_empty_chairs = [
                        list(c) for c in chair_monitor.latest_empty_chairs
                    ]
                    self.latest_occupied_chairs = [
                        list(c) for c in chair_monitor.latest_occupied_chairs
                    ]
                    self.latest_on_hold_chairs = [
                        list(c) for c in chair_monitor.latest_on_hold_chairs
                    ]
                    self.latest_person_polygons = [
                        list(p) for p in chair_monitor.latest_person_polygons
                    ]
                    self.latest_chair_polygons = [
                        list(p) for p in chair_monitor.latest_chair_polygons
                    ]
                    self.latest_empty_chairs_conf = list(chair_monitor.latest_empty_chairs_conf)
                    self.latest_occupied_chairs_conf = list(chair_monitor.latest_occupied_chairs_conf)
                    self.latest_on_hold_chairs_conf = list(chair_monitor.latest_on_hold_chairs_conf)
                    self.latest_persons_conf = list(chair_monitor.latest_persons_conf)
            except Exception as exc:
                print(f"[ChairThread] error: {exc}", flush=True)

            # Wait before the next scan (chairs don't change every second).
            next_scan = time.time() + interval

    def stop(self) -> None:
        """Stop recognition and chair-detection threads."""
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=2.0)
        if self.chair_thread is not None:
            self.chair_thread.join(timeout=2.0)


def resize_keep_aspect(frame: np.ndarray, width: int) -> np.ndarray:
    """Resize a frame to a target width while preserving aspect ratio."""
    if width <= 0:
        return frame

    height, current_width = frame.shape[:2]
    if current_width == width:
        return frame

    scale = width / float(current_width)
    new_height = int(height * scale)
    return cv2.resize(frame, (width, new_height), interpolation=cv2.INTER_AREA)


def run_live(source: int | str | None = None) -> None:
    """Run live recognition until q is pressed."""
    grabber = make_grabber(LIVE_SOURCE if source is None else source).start()
    worker = AsyncFaceRecognitionWorker(grabber, LIVE_FRAME_WIDTH).start()

    target_display_fps = 20.0
    min_redraw_dt = 1.0 / target_display_fps
    last_draw = 0.0
    last_frame_id = -1

    try:
        while True:
            now = time.time()
            if now - last_draw < min_redraw_dt:
                if cv2.waitKey(int(min_redraw_dt * 1000)) & 0xFF == ord("q"):
                    break
                continue

            frame, frame_id = grabber.read_latest()
            if frame is None:
                if cv2.waitKey(10) & 0xFF == ord("q"):
                    break
                continue

            results = worker.read_results()
            if frame_id == last_frame_id and not results:
                if cv2.waitKey(15) & 0xFF == ord("q"):
                    break
                continue

            frame = resize_keep_aspect(frame, LIVE_FRAME_WIDTH)
            annotated = draw_annotations(
                frame,
                results,
                chairs=worker.read_chairs(),
                draw_chairs=DRAW_CHAIR_BOXES,
                empty_chairs=worker.read_empty_chairs(),
                occupied_chairs=worker.read_occupied_chairs(),
                on_hold_chairs=worker.read_on_hold_chairs(),
                person_polygons=worker.read_person_polygons(),
                chair_polygons=worker.read_chair_polygons(),
                empty_chairs_conf=worker.read_empty_chairs_conf(),
                occupied_chairs_conf=worker.read_occupied_chairs_conf(),
                on_hold_chairs_conf=worker.read_on_hold_chairs_conf(),
            )
            cv2.imshow("Live Face Recognition", annotated)
            last_draw = now
            last_frame_id = frame_id

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        worker.stop()
        grabber.stop()
        cv2.destroyAllWindows()


def test_video_source(source: int | str, timeout_seconds: float = 10.0) -> bool:
    """Return True if OpenCV can read at least one frame from a source."""
    cap = open_video_capture(source)
    deadline = time.time() + timeout_seconds

    try:
        while time.time() < deadline:
            ret, frame = cap.read()
            if ret and frame is not None:
                return True
            time.sleep(0.1)
        return False
    finally:
        cap.release()


def _parse_source(raw: str) -> int | str:
    """Accept channel ID (101 or rtsp:101), full URL, or webcam index."""
    from urllib.parse import quote

    prefer_rtsp = False
    if raw.startswith("rtsp:") and not raw.startswith("rtsp://"):
        prefer_rtsp = True
        raw = raw[len("rtsp:"):]

    if raw.isdigit() and 3 <= len(raw) <= 4:
        ch = raw
        if "://" in LIVE_SOURCE:
            ip = LIVE_SOURCE.split("//", 1)[-1].split("/", 1)[0].split("@")[-1]
        else:
            ip = "192.168.2.51"
        if prefer_rtsp:
            user = quote(SNAPSHOT_USER, safe="")
            pwd = quote(SNAPSHOT_PASS, safe="")
            return f"rtsp://{user}:{pwd}@{ip}:554/Streaming/Channels/{ch}"
        return f"http://{ip}/ISAPI/Streaming/channels/{ch}/picture"
    if raw.startswith(("http://", "https://", "rtsp://")):
        return raw
    if raw.lstrip("-").isdigit():
        return int(raw)
    return raw


if __name__ == "__main__":
    import sys

    src: int | str | None = None
    if len(sys.argv) > 1:
        src = _parse_source(sys.argv[1])
        print(f"using source: {src}")

    try:
        run_live(src)
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc

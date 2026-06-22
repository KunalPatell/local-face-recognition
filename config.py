import os as _os

# --- CPU thread caps -------------------------------------------------------
# InsightFace (onnxruntime) and YOLO (torch) each default their thread pools to
# ALL cores; run together they oversubscribe and peg the CPU at 100%. Capping
# threads here keeps recognition identical (same model/inputs) but stops the
# thrash. Set 0 to use library defaults. A good start is ~half your physical
# cores. These env vars MUST be set before onnxruntime/torch initialize, which
# is why this lives at the very top of config.py (the earliest project import).
MAX_INFERENCE_THREADS = 4   # give YOLO more CPU for better detection
if MAX_INFERENCE_THREADS and MAX_INFERENCE_THREADS > 0:
    for _var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        _os.environ.setdefault(_var, str(MAX_INFERENCE_THREADS))

MODEL_NAME = "buffalo_l"
DET_SIZE = (640, 640)
FACE_DETECTION_THRESHOLD = 0.20
CTX_ID = -1

REFERENCE_DIR = "reference_images"
FACE_DB_PATH = "data/face_db.pkl"

# --- Face detection / recognition switch ---
# Set to False to completely disable face detection and recognition, leaving only
# chair monitoring active.
ENABLE_FACE_RECOGNITION = False

RECOGNITION_THRESHOLD = 0.40

PROCESS_EVERY_N_FRAMES = 6   # run face+YOLO less often to save CPU for chair detection

INPUT_VIDEO_PATH = "input/test_video.mp4"
OUTPUT_VIDEO_PATH = "output/output_annotated.mp4"

# LIVE_SOURCE = 0
LIVE_SOURCE = "http://192.168.2.51/ISAPI/Streaming/channels/101/picture"
LIVE_FRAME_WIDTH = 640

SNAPSHOT_USER = "Khelan"
SNAPSHOT_PASS = "abcd1234"
SNAPSHOT_AUTH = "digest"
SNAPSHOT_POLL_INTERVAL = 0.1

FFMPEG_BIN = r"C:\Users\ADMIN\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.1-full_build\bin\ffmpeg.exe"
FFPROBE_BIN = r"C:\Users\ADMIN\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-8.1.1-full_build\bin\ffprobe.exe"

TRACKER_TYPE = "KCF"

LOG_CSV_PATH = "data/log.csv"
LOG_COOLDOWN_SECONDS = 30

RTSP_TRANSPORT = "tcp"

# --- Chair-occupancy monitoring (YOLOv8 person + chair detection) ---
# Master switch. If ultralytics is not installed or the model fails to load,
# the feature self-disables and the rest of the app keeps running unchanged.
ENABLE_CHAIR_MONITORING = True

# YOLOv8 weights. Measured chair recall on this office camera (dim, ~15-20 black
# chairs, heavily occluded), at conf>=0.15 / imgsz 640:
#   yolov8n: ~1   yolov8s: 3   yolov8l: 7   yolov8x: 12  (and x reports the
#   correct person count instead of mistaking empty chairs for people).
# yolov8x is the clear winner for detecting empty chairs. It is heavier on CPU,
# but chairs are static so it runs on a longer interval (CHAIR_DETECT_INTERVAL_
# SECONDS) which keeps the average cost low. Drop to "yolov8l.pt"/"yolov8m.pt"
# if you need less CPU and can accept fewer detected chairs.
# Auto-downloads on first use; point at a local .pt to run fully offline.
# --- Fixed seat map (assigned chairs) ---
# Best, most reliable approach for a fixed camera with assigned chairs: detect
# chairs ONCE into a seat map, then at runtime use that map (100% stable) and
# only detect people each frame. Build it with:
#     python scripts/calibrate_seats.py 201
# If the map file is missing, the system falls back to live chair detection.
# Seeded auto-learn seat map: seed = chairs YOLO sees on an empty room; the rest
# are learned from where people sit. SEATED via person segmentation, EMPTY = rest.
USE_SEAT_MAP = False
SEAT_MAP_PATH = ""   # empty = no manual seat map, fully automatic YOLO-only detection

# Validation filter using reference_seats (if reference seats exist)
# Set to False to disable filtering live chair detections against the manual/reference seat map.
VALIDATE_WITH_REFERENCE_SEATS = False

# Enable tiled chair detection (splits frame into overlapping tiles to find small
# or occluded chairs). If False, runs a single full-frame YOLO pass.
TILED_DETECTION = False

# Runtime model.
# "yolov8x-seg.pt"          — Best accuracy, ~4600ms/frame on this CPU (TOO SLOW)
# "yolov8s-seg.pt"          — 5x faster: ~900ms/frame, still full masks.
# "yolov8s-seg_openvino_model" — Intel OpenVINO optimized: ~400ms/frame.
# "yolov8x-seg.onnx"        — ONNX runtime, slightly faster but weaker masks.
# "opencv"                  — OpenCV HOG, zero-dependency CPU fallback (no chairs).
YOLO_MODEL_PATH = "yolov8x-seg_openvino_model"
YOLO_IMGSZ = 640
YOLO_PERSON_CONF = 0.05    # lowered to catch corner/partial persons
YOLO_CHAIR_CONF = 0.20 
    # raised to filter out false-positive table pads and table tops

# Minimum times a chair must be seen before it is shown on the live view.
# Set to 1 to show chairs instantly on first detection (live mode).
CHAIR_MIN_HITS = 2
CHAIR_MERGE_IOU = 0.25       # boxes overlapping more than this are merged (higher = kills more duplicate chairs)
CHAIR_CONTAINMENT_THRESHOLD = 0.40  # boxes overlapping in area by more than this fraction are merged
CHAIR_ROW_DIFFERENCE_THRESHOLD = 0.30  # bottom coordinates can differ by up to 30% of height before being split into rows
CHAIR_MEMORY_SECONDS = 30.0   # forget a chair not re-seen for 30 seconds (removes ghost chairs quickly)

# Seated = a person who stays roughly in place this long (filters out walkers).
SEATED_DWELL_SECONDS = 3.0
SEATED_MOVE_FRAC = 0.06   # max centroid drift (fraction of frame width) to count as seated


# Minimum dimensions (width, height in pixels) for YOLO detections to filter out
# tiny background noise (like table legs, partitions, and floor tiles).
MIN_CHAIR_WIDTH = 10
MIN_CHAIR_HEIGHT = 15
MIN_PERSON_WIDTH = 20
MIN_PERSON_HEIGHT = 30

# Aspect ratio filter for chairs: width / height must be between these values.
# Real office chairs are roughly square (0.40+). PC towers, trash bins and
# monitor stands are much taller than wide (w/h ~ 0.15-0.35) — reject them.
# Wide horizontal tables, monitors and desks are wider than high — reject them.
MIN_CHAIR_ASPECT_RATIO = 0.18   # chairs must be ≥18% as wide as tall (far-row chairs appear narrower due to perspective)
MAX_CHAIR_ASPECT_RATIO = 1.30   # chairs must be ≤130% as wide as tall (ignores table tops, monitors, and desks)

# COCO class ids: person=0, chair=56, couch=57.
PERSON_CLASS_IDS = (0,)
CHAIR_CLASS_IDS = (56,)
# To watch raw detections + confidences live, set DEBUG_DETECTIONS = True at the
# top of src/person_chair_detector.py (it logs every YOLO detection to stdout).

# Sitting heuristic thresholds (person box vs chair box).
CHAIR_IOU_THRESHOLD = 0.04        # IoU(person, chair) above this => seated
CHAIR_CENTER_DIST_RATIO = 0.75    # center dist / person diagonal — slightly wider to catch corner persons
CHAIR_HORIZONTAL_OVERLAP = 0.20   # fraction of chair width covered by person x-range

# Chair-occupancy overlap thresholds.
# PERSON_CHAIR_MASK_MIN_OVERLAP: min fraction of the CHAIR area that must be covered
# by the person mask for the chair to count as occupied.
# Raise this if empty chairs near people are wrongly flagged as occupied.
PERSON_CHAIR_MASK_MIN_OVERLAP = 0.05  # normal gate: min fraction of CHAIR covered by person mask

# PERSON_CHAIR_PERSON_FRACTION: min fraction of the PERSON area that must overlap
# the chair region.
PERSON_CHAIR_PERSON_FRACTION = 0.02  # lowered — catch seated at any small overlap

# HIGH CONFIDENCE RELAXATION: when a person is detected with >= this confidence,
# use softer overlap thresholds. A clearly-visible person (conf >= 0.70) sitting
# near a chair should be flagged SEATED even if the mask doesn't perfectly overlap.
# Set HIGH_CONF_PERSON_THRESHOLD = 1.1 to disable this relaxation entirely.
HIGH_CONF_PERSON_THRESHOLD = 0.05    # almost all persons use the relaxed gate
HIGH_CONF_CHAIR_OVERLAP    = 0.03    # relaxed gate: near-zero mask overlap is enough
HIGH_CONF_PERSON_OVERLAP   = 0.005   # relaxed gate: any touch counts

# Face -> person matching: min fraction of the face box that must lie inside a
# candidate person box for them to be considered the same individual.
FACE_IN_PERSON_RATIO = 0.35       # relaxed from 0.55 to catch partial overlaps

# Absence tracking.
ABSENCE_THRESHOLD_SECONDS = 60    # off-chair this long => log an absence
ABSENCE_LOG_PATH = "logs/absence_log.csv"
ABSENCE_SCREENSHOT_DIR = "logs/screenshots"
# Disable screenshot capture during absence events — saves disk I/O and CPU.
ENABLE_ABSENCE_SCREENSHOTS = False

# Draw faint chair boxes on the live overlay (status colors are always drawn).
DRAW_CHAIR_BOXES = True

# Draw green person segmentation masks on the preview stream. Set False to save CPU.
DRAW_PERSON_MASKS = False

# --- Performance / CPU pacing ----------------------------------------------
# Max inferences per second on the recognition worker. Capture + display stay
# at full framerate (the KCF tracker fills the gaps), so video stays smooth
# while CPU drops. Quality is unchanged: each recognition uses the same model
# and inputs, we just run fewer per second. Set 0 to disable throttling.
TARGET_INFERENCE_FPS = 3.0   # slow down inference loop — YOLO gets more CPU time per frame

# Run YOLO person/chair detection at most this often (seconds).
# yolov8s-seg.pt takes ~900ms on this CPU, so 1.5s gives comfortable headroom.
# (yolov8x-seg.pt takes ~4600ms — would need 5s+ interval)
CHAIR_DETECT_INTERVAL_SECONDS = 1.5

# Flask MJPEG output rate. The stream re-draws and re-encodes JPEG at this rate;
# lowering it cuts CPU on the server with no effect on recognition. 0 = uncapped.
STREAM_FPS = 15.0

# --- Login email notifications (DISABLED for chair-detection focus) ---
ENABLE_LOGIN_EMAIL = False   # <-- disabled to reduce CPU/network load

# SMTP transport. Secrets come from environment variables so they are never
# committed. Set them before launch, e.g.:
#   $env:SMTP_USER = "you@gmail.com"; $env:SMTP_PASS = "app-password"
SMTP_HOST = _os.environ.get("SMTP_HOST", "smtp.gmail.com")
SMTP_PORT = int(_os.environ.get("SMTP_PORT", "587"))
SMTP_USE_TLS = _os.environ.get("SMTP_USE_TLS", "true").lower() != "false"  # STARTTLS
SMTP_USER = _os.environ.get("SMTP_USER", "")
SMTP_PASS = _os.environ.get("SMTP_PASS", "")
SMTP_FROM = _os.environ.get("SMTP_FROM", "") or SMTP_USER or "noreply@capermint.com"
SMTP_FROM_NAME = _os.environ.get("SMTP_FROM_NAME", "Attendance System")

# Where each employee's email lives: reference_images/<Name>/email.txt
EMPLOYEE_EMAIL_FILENAME = "email.txt"

# "Sustained match" gate: need this many confident hits within the window before
# a login is confirmed, so a single misrecognition cannot email the wrong person.
LOGIN_CONFIRM_FRAMES = 3
LOGIN_CONFIRM_WINDOW_SECONDS = 5.0
LOGIN_MIN_SCORE = 0.45  # >= RECOGNITION_THRESHOLD; stricter for emails

# Audit + dedup log (one login per person per day, survives restarts).
LOGIN_LOG_PATH = "logs/login_log.csv"
LOGIN_SNAPSHOT_DIR = "logs/login_snapshots"
LOGIN_ATTACH_SNAPSHOT = True

# --- Exclusion Zones ---
# Manual bounding boxes [x1, y1, x2, y2] to block false chair detections.
# Set to {} for fully automatic detection (no manual zones).
# False positives are handled automatically by MIN_CHAIR_ASPECT_RATIO.
EXCLUDE_CHAIR_REGIONS = {
    "401": [[515, 0, 640, 9999]]
}

# --- Advanced Dynamic Accuracy Settings ---
# Enable/disable classical background subtraction on the dynamic table ROI
# to identify belongings/objects on empty chairs/desks.
ENABLE_BELONGINGS_DETECTION = True

# Number of consecutive cycles a chair must be ABSENT before flipping back to EMPTY.
# OCCUPIED is set instantly (no counter). Only the EMPTY debounce uses this.
# 2 = chair goes EMPTY after 2 consecutive frames with no person detected.
STATE_TRANSITION_THRESHOLD = 2
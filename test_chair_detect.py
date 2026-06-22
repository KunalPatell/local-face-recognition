"""
Standalone chair-detection test script.

Grabs ONE snapshot from the camera, runs the configured ChairMonitor
and drawing pipeline, and saves the result to test_chair_detect_output.jpg.

Usage (with venv active):
    python test_chair_detect.py
    python test_chair_detect.py 201       # camera channel 201
"""
import sys
import time

import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth

# Load production settings
from config import (
    YOLO_MODEL_PATH,
    USE_SEAT_MAP,
    SEAT_MAP_PATH,
    YOLO_PERSON_CONF,
    YOLO_CHAIR_CONF,
    CHAIR_IOU_THRESHOLD,
    CHAIR_CENTER_DIST_RATIO,
    CHAIR_HORIZONTAL_OVERLAP,
    FACE_IN_PERSON_RATIO,
    ABSENCE_THRESHOLD_SECONDS,
    ABSENCE_LOG_PATH,
    ABSENCE_SCREENSHOT_DIR,
    ENABLE_ABSENCE_SCREENSHOTS,
    PERSON_CLASS_IDS,
    CHAIR_CLASS_IDS,
    DRAW_CHAIR_BOXES,
    LIVE_FRAME_WIDTH,
    EXCLUDE_CHAIR_REGIONS
)
from src.chair_monitor import ChairMonitor
from src.drawing import draw_annotations
from src.live_camera import resize_keep_aspect

# Standalone configuration parameters
CAMERA_URL = "http://192.168.2.51/ISAPI/Streaming/channels/{ch}/picture"
CAMERA_USER = "Khelan"
CAMERA_PASS = "abcd1234"
CHANNEL    = "201"
SAVE_IMAGE   = "test_chair_detect_output.jpg"

def fetch_frame(channel: str) -> np.ndarray:
    url = CAMERA_URL.format(ch=channel)
    print(f"Fetching frame from: {url}")
    session = requests.Session()
    session.auth = HTTPDigestAuth(CAMERA_USER, CAMERA_PASS)
    r = session.get(url, timeout=10)
    r.raise_for_status()
    arr = np.frombuffer(r.content, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError("cv2.imdecode returned None — bad JPEG?")
    print(f"Frame shape: {frame.shape}  ({frame.shape[1]}x{frame.shape[0]})")
    return frame

def run_yolo(frame: np.ndarray, channel: str) -> None:
    # Resize frame to target width (640) matching live camera stream to ensure coordinates align
    frame = resize_keep_aspect(frame, LIVE_FRAME_WIDTH)

    # Resolve the correct seat map file based on the camera channel
    resolved_path = SEAT_MAP_PATH
    if channel:
        resolved_path = f"logs/seat_map_{channel}.json"

    # Resolve exclusion regions from configuration (check logs/mask_{channel}.json first)
    exclude_regions = []
    mask_loaded = False
    if channel:
        mask_path = f"logs/mask_{channel}.json"
        import os
        if os.path.exists(mask_path):
            try:
                import json
                with open(mask_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict) and "exclude_regions" in data:
                        exclude_regions = data["exclude_regions"]
                        mask_loaded = True
                        print(f"Loaded custom exclusion zones from: {mask_path}")
            except Exception as e:
                print(f"Warning: Failed to load mask JSON from {mask_path} ({e})")

    if not mask_loaded:
        if channel and isinstance(EXCLUDE_CHAIR_REGIONS, dict):
            exclude_regions = EXCLUDE_CHAIR_REGIONS.get(channel, [])
        elif isinstance(EXCLUDE_CHAIR_REGIONS, list):
            exclude_regions = EXCLUDE_CHAIR_REGIONS

    print(f"\nInitializing ChairMonitor...")
    print(f"  Model Path: {YOLO_MODEL_PATH}")
    print(f"  Use Seat Map: {USE_SEAT_MAP}")
    print(f"  Seat Map Path: {resolved_path}")
    print(f"  Exclude Regions: {exclude_regions}")

    # Override state transition threshold and min hits to 1 for immediate seating confirmation on single frame
    import config
    config.STATE_TRANSITION_THRESHOLD = 1
    config.CHAIR_MIN_HITS = 1
    import src.chair_monitor
    src.chair_monitor.CHAIR_MIN_HITS = 1

    monitor = ChairMonitor(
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
        exclude_regions=exclude_regions
    )

    print("\nRunning inference & occupancy assignment...")
    t0 = time.perf_counter()
    monitor.process_detection(frame)
    elapsed = (time.perf_counter() - t0) * 1000
    print(f"Process execution time: {elapsed:.1f} ms\n")

    print(f"=== DETECTED PEOPLES ({len(monitor.latest_persons)}) ===")
    for p_box, conf in zip(monitor.latest_persons, monitor.latest_persons_conf):
        print(f"  conf={conf:.3f}  bbox={p_box}")

    print(f"\n=== SEATED CHAIRS ({len(monitor.latest_occupied_chairs)}) ===")
    for c_box, conf in zip(monitor.latest_occupied_chairs, monitor.latest_occupied_chairs_conf):
        print(f"  conf={conf:.3f}  bbox={c_box}")

    print(f"\n=== ON-HOLD CHAIRS ({len(monitor.latest_on_hold_chairs)}) ===")
    for c_box, conf in zip(monitor.latest_on_hold_chairs, monitor.latest_on_hold_chairs_conf):
        print(f"  conf={conf:.3f}  bbox={c_box}")

    print(f"\n=== EMPTY CHAIRS ({len(monitor.latest_empty_chairs)}) ===")
    for c_box, conf in zip(monitor.latest_empty_chairs, monitor.latest_empty_chairs_conf):
        print(f"  conf={conf:.3f}  bbox={c_box}")

    # Draw full annotations using the production draw_annotations
    annotated = draw_annotations(
        frame,
        results=[],
        chairs=monitor.latest_chairs,
        draw_chairs=DRAW_CHAIR_BOXES,
        empty_chairs=monitor.latest_empty_chairs,
        occupied_chairs=monitor.latest_occupied_chairs,
        on_hold_chairs=monitor.latest_on_hold_chairs,
        person_polygons=monitor.latest_person_polygons,
        chair_polygons=monitor.latest_chair_polygons,
        empty_chairs_conf=monitor.latest_empty_chairs_conf,
        occupied_chairs_conf=monitor.latest_occupied_chairs_conf,
        on_hold_chairs_conf=monitor.latest_on_hold_chairs_conf,
    )

    cv2.imwrite(SAVE_IMAGE, annotated)
    print(f"\n[SUCCESS] Annotated image saved -> {SAVE_IMAGE}")
    print("    Open it to visually verify the Seated/Empty chair status mapping.")

if __name__ == "__main__":
    ch = sys.argv[1] if len(sys.argv) > 1 else CHANNEL
    try:
        frame = fetch_frame(ch)
        run_yolo(frame, ch)
    except Exception as e:
        print(f"Error: {e}")

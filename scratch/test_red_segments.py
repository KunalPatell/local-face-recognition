import sys
import os
import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.chair_monitor import ChairMonitor
from src.drawing import draw_annotations

def test_segments():
    channel = "201"
    ip = "192.168.2.51"
    url = f"http://{ip}/ISAPI/Streaming/channels/{channel}/picture"
    user = config.SNAPSHOT_USER
    pwd = config.SNAPSHOT_PASS
    
    print(f"Fetching image from {url}...", flush=True)
    session = requests.Session()
    session.auth = HTTPDigestAuth(user, pwd)
    r = session.get(url, timeout=10)
    r.raise_for_status()
    
    arr = np.frombuffer(r.content, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = frame.shape[:2]
    
    # Resize to config width
    if w != config.LIVE_FRAME_WIDTH:
        scale = config.LIVE_FRAME_WIDTH / w
        frame = cv2.resize(frame, (config.LIVE_FRAME_WIDTH, int(h * scale)))
        
    print(f"Frame loaded successfully. Shape: {frame.shape}", flush=True)
    
    # Initialize ChairMonitor
    print("Initializing ChairMonitor...", flush=True)
    seat_map_path = f"logs/seat_map_{channel}.json"
    monitor = ChairMonitor(
        model_path=config.YOLO_MODEL_PATH,
        person_class_ids=config.PERSON_CLASS_IDS,
        chair_class_ids=config.CHAIR_CLASS_IDS,
        person_conf=config.YOLO_PERSON_CONF,
        chair_conf=config.YOLO_CHAIR_CONF,
        iou_threshold=config.CHAIR_IOU_THRESHOLD,
        center_dist_ratio=config.CHAIR_CENTER_DIST_RATIO,
        horizontal_overlap=config.CHAIR_HORIZONTAL_OVERLAP,
        face_in_person_ratio=config.FACE_IN_PERSON_RATIO,
        absence_threshold_seconds=config.ABSENCE_THRESHOLD_SECONDS,
        absence_log_path=config.ABSENCE_LOG_PATH,
        absence_screenshot_dir=config.ABSENCE_SCREENSHOT_DIR,
        enable_absence_screenshots=config.ENABLE_ABSENCE_SCREENSHOTS,
        use_seat_map=config.USE_SEAT_MAP,
        seat_map_path=seat_map_path,
    )
    
    print("Processing frame with ChairMonitor...", flush=True)
    monitor.process(frame, [])
    
    # Extract person polygons from seated tracks (seg model only)
    person_polygons = [
        list(t.polygon) for t in monitor.seated_tracker.tracks if t.polygon is not None
    ]
    # Chair polygons are no longer drawn (removed to save CPU); use empty list
    chair_polygons: list = []
    print(f"Detected {len(monitor.latest_persons)} person(s) and {len(monitor.latest_chairs)} chair(s) in seat map.", flush=True)
    
    # Annotate frame
    annotated = draw_annotations(
        frame,
        [],
        chairs=monitor.latest_chairs,
        draw_chairs=config.DRAW_CHAIR_BOXES,
        empty_chairs=monitor.latest_empty_chairs,
        occupied_chairs=monitor.latest_occupied_chairs,
    )
    
    output_path = "logs/blue_segments_test.jpg"
    cv2.imwrite(output_path, annotated)
    print(f"Saved annotated preview to {output_path}", flush=True)

if __name__ == "__main__":
    test_segments()

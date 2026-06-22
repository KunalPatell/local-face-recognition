import sys
import time
import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import config
from src.chair_monitor import ChairMonitor

CAMERA_URL = "http://192.168.2.51/ISAPI/Streaming/channels/801/picture"
CAMERA_USER = "Khelan"
CAMERA_PASS = "abcd1234"

def fetch_frame():
    print(f"Fetching frame from: {CAMERA_URL}")
    session = requests.Session()
    session.auth = HTTPDigestAuth(CAMERA_USER, CAMERA_PASS)
    r = session.get(CAMERA_URL, timeout=10)
    r.raise_for_status()
    arr = np.frombuffer(r.content, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame

def debug_801():
    frame = fetch_frame()
    h, w = frame.shape[:2]
    print(f"Frame shape: {w}x{h}")
    
    # Initialize the monitor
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
        use_seat_map=False,
        seat_map_path=""
    )
    
    # Process several frames to accumulate chairs and see if duplicate chairs appear
    for step in range(3):
        print(f"\n--- STEP {step+1} ---")
        monitor.process_detection(frame)
        print(f"Chairs in memory: {len(monitor._chair_memory)}")
        for idx, mem in enumerate(monitor._chair_memory):
            print(f"  Chair {idx+1}: bbox={mem['bbox']} conf={mem['conf']:.3f} hits={mem['hits']} last_seen={mem['last_seen']}")
            
        # Let's inspect the unique chairs returned by _accumulate_and_deduplicate_chairs
        # which is the same logic
        detected_persons, detected_chairs = monitor.detector.detect(frame)
        print(f"Detected this frame: {len(detected_chairs)} chairs")
        
        # Let's check pairwise overlaps for all chairs in memory
        for i in range(len(monitor._chair_memory)):
            for j in range(i + 1, len(monitor._chair_memory)):
                boxA = monitor._chair_memory[i]["bbox"]
                boxB = monitor._chair_memory[j]["bbox"]
                ov = monitor._box_overlap_fraction(boxA, boxB) # percent of boxA inside boxB
                ov_rev = monitor._box_overlap_fraction(boxB, boxA) # percent of boxB inside boxA
                from src.occupancy import iou
                iou_val = iou(boxA, boxB)
                print(f"  Overlap memory[{i}] & memory[{j}]: IoU={iou_val:.3f} contain_A={ov:.3f} contain_B={ov_rev:.3f}")

if __name__ == "__main__":
    debug_801()

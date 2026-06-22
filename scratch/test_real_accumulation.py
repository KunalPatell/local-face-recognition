import sys
import time
import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth
from pathlib import Path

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

def main():
    print(f"Initializing real ChairMonitor with {config.YOLO_MODEL_PATH}...")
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
        seat_map_path="logs/seat_map_801.json"  # triggers channel 801 mode
    )
    
    # Process 8 different frames with delay
    for step in range(8):
        try:
            frame = fetch_frame()
            t0 = time.perf_counter()
            monitor.process_detection(frame)
            elapsed = (time.perf_counter() - t0) * 1000
            print(f"  Step {step+1}: Processed frame in {elapsed:.1f}ms. Chairs in memory: {len(monitor._chair_memory)}")
            time.sleep(1.5)
        except Exception as e:
            print(f"  Step {step+1} error: {e}")
            time.sleep(1.0)
            
    print(f"\nFinal chairs in memory: {len(monitor._chair_memory)}")
    from src.occupancy import iou
    mem_list = list(monitor._chair_memory)
    overlap_count = 0
    for i in range(len(mem_list)):
        for j in range(i + 1, len(mem_list)):
            boxA = mem_list[i]["bbox"]
            boxB = mem_list[j]["bbox"]
            iou_val = iou(boxA, boxB)
            ovA = monitor._box_overlap_fraction(boxA, boxB)
            ovB = monitor._box_overlap_fraction(boxB, boxA)
            max_ov = max(ovA, ovB)
            if iou_val > 0.05 or max_ov > 0.15:
                print(f"    Overlap mem[{i}] & mem[{j}]: IoU={iou_val:.3f} max_contain={max_ov:.3f} A={boxA} B={boxB}")
                overlap_count += 1
    print(f"Number of overlapping chair pairs: {overlap_count}")

if __name__ == "__main__":
    main()

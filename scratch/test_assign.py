import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth
import config
from src.person_chair_detector import PersonChairDetector
from src.chair_monitor import ChairMonitor
import src.person_chair_detector as pcd

CAMERA_URL = "http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
CAMERA_USER = "Khelan"
CAMERA_PASS = "abcd1234"

def fetch_frame():
    session = requests.Session()
    session.auth = HTTPDigestAuth(CAMERA_USER, CAMERA_PASS)
    r = session.get(CAMERA_URL, timeout=10)
    r.raise_for_status()
    arr = np.frombuffer(r.content, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def main():
    frame = fetch_frame()
    pcd.TILED_DETECTION = False
    
    print("Initializing ChairMonitor...")
    cm = ChairMonitor(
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
        absence_log_path="logs/_test_assign_absence.csv",
        absence_screenshot_dir="logs/_test_assign_shots",
        enable_absence_screenshots=False,
        use_seat_map=config.USE_SEAT_MAP,
        seat_map_path="logs/seat_map_201.json"
    )
    
    # Process twice with a sleep to satisfy CHAIR_MIN_HITS = 2 and dwell time
    cm.process(frame, [])
    import time
    time.sleep(3.5)
    cm.process(frame, [])
    
    print(f"Total chairs in memory: {len(cm.latest_chairs)}")
    print(f"Occupied chairs: {len(cm.latest_occupied_chairs)}")
    print(f"Empty chairs: {len(cm.latest_empty_chairs)}")
    
    # Save the output image
    from src.drawing import draw_annotations
    annotated = draw_annotations(
        frame,
        [],
        chairs=cm.latest_chairs,
        draw_chairs=True,
        empty_chairs=cm.latest_empty_chairs,
        occupied_chairs=cm.latest_occupied_chairs
    )
    cv2.imwrite("scratch/test_assign_result.jpg", annotated)
    print("Saved result image to scratch/test_assign_result.jpg")

if __name__ == "__main__":
    main()

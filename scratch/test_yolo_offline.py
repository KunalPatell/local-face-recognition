import sys
import os
import cv2
import numpy as np

# Ensure project src is in path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.person_chair_detector import PersonChairDetector
from src.chair_monitor import ChairMonitor

def run_test():
    image_path = "test_empty_chairs.jpg"
    if not os.path.exists(image_path):
        print(f"❌ Test image {image_path} not found!")
        sys.exit(1)
        
    print(f"Loading image: {image_path}")
    frame = cv2.imread(image_path)
    if frame is None:
        print("❌ Failed to read image")
        sys.exit(1)
        
    print("Initializing PersonChairDetector with yolov8s.pt...")
    detector = PersonChairDetector(
        model_path="yolov8s.pt",
        person_class_ids=[0],
        chair_class_ids=[56],
        person_conf=0.40,
        chair_conf=0.05
    )
    
    print("Running detect() on image...")
    persons, chairs = detector.detect(frame)
    print(f"Detected {len(persons)} persons and {len(chairs)} chairs.")
    for p in persons:
        print(f" - Person bbox: {p.bbox}, conf: {p.conf:.3f}, poly: {p.polygon}")
    for c in chairs:
        print(f" - Chair bbox: {c.bbox}, conf: {c.conf:.3f}, poly: {c.polygon}")
        
    print("\nInitializing ChairMonitor...")
    monitor = ChairMonitor(
        model_path="yolov8s.pt",
        person_class_ids=[0],
        chair_class_ids=[56],
        person_conf=0.40,
        chair_conf=0.05,
        iou_threshold=0.04,
        center_dist_ratio=0.90,
        horizontal_overlap=0.20,
        face_in_person_ratio=0.35,
        absence_threshold_seconds=60,
        absence_log_path="logs/test_absence_log.csv",
        absence_screenshot_dir="logs/test_screenshots",
        enable_absence_screenshots=False,
        use_seat_map=False,
        seat_map_path="logs/seat_map.json"
    )
    
    print("Running process_detection()...")
    monitor.process_detection(frame)
    
    print("ChairMonitor states after process:")
    print(f" - latest_persons: {len(monitor.latest_persons)}")
    print(f" - latest_seated: {len(monitor.latest_seated)}")
    print(f" - latest_chairs: {len(monitor.latest_chairs)}")
    print(f" - latest_occupied_chairs: {len(monitor.latest_occupied_chairs)}")
    print(f" - latest_empty_chairs: {len(monitor.latest_empty_chairs)}")
    
    print("\n✅ Verification script ran successfully without exceptions!")

if __name__ == "__main__":
    run_test()

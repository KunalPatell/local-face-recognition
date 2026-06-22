import sys
import os
sys.path.append(os.getcwd())
import time
from src.chair_monitor import ChairMonitor
from config import (
    PERSON_CLASS_IDS,
    CHAIR_CLASS_IDS,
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
    YOLO_MODEL_PATH
)

print("--- Test 1: Load existing seat map logs/seat_map_201.json ---")
monitor_201 = ChairMonitor(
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
    use_seat_map=True,
    seat_map_path="logs/seat_map_201.json"
)
print(f"monitor_201.use_seat_map: {monitor_201.use_seat_map}")
print(f"Number of loaded chairs: {len(monitor_201._chair_memory)}")

print("\n--- Test 2: Fallback when seat map is missing (logs/seat_map_101.json) ---")
monitor_101 = ChairMonitor(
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
    use_seat_map=True,
    seat_map_path="logs/seat_map_101.json"
)
print(f"monitor_101.use_seat_map: {monitor_101.use_seat_map}")
print(f"Number of loaded chairs: {len(monitor_101._chair_memory)}")

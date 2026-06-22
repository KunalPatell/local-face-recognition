import sys
import os
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.chair_monitor import ChairMonitor

IMAGE_PATH = "test_empty_chairs.jpg"

if not os.path.exists(IMAGE_PATH):
    print(f"Error: {IMAGE_PATH} not found.")
    exit(1)

frame = cv2.imread(IMAGE_PATH)
h, w = frame.shape[:2]

# Scale to live frame width
scale = config.LIVE_FRAME_WIDTH / w
frame_resized = cv2.resize(frame, (config.LIVE_FRAME_WIDTH, int(h * scale)))

print("Initializing ChairMonitor in LIVE DETECTION mode (USE_SEAT_MAP = False)...")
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
    use_seat_map=False, # Force live detection
    exclude_regions=config.EXCLUDE_CHAIR_REGIONS.get("201", [])
)

print("\nRunning detection on empty room image...")
monitor.process_detection(frame_resized)

print(f"\n=== DETECTED CHAIRS IN MEMORY ({len(monitor._chair_memory)}) ===")
for idx, c in enumerate(monitor._chair_memory):
    print(f"  Chair {idx+1}: bbox={c['bbox']}  conf={c['conf']:.3f}  hits={c['hits']}")

# Save the visualization to verify
from src.drawing import draw_annotations
annotated = draw_annotations(
    frame_resized,
    results=[],
    chairs=monitor.latest_chairs,
    draw_chairs=True,
    empty_chairs=monitor.latest_empty_chairs,
    occupied_chairs=monitor.latest_occupied_chairs,
    person_polygons=monitor.latest_person_polygons,
    chair_polygons=monitor.latest_chair_polygons,
    empty_chairs_conf=monitor.latest_empty_chairs_conf,
    occupied_chairs_conf=monitor.latest_occupied_chairs_conf,
)

cv2.imwrite("scratch/test_live_empty_output.jpg", annotated)
print("\n✅ Verification image saved to scratch/test_live_empty_output.jpg")

import sys
import os
sys.path.append(os.getcwd())
import cv2
import numpy as np
from src.chair_monitor import ChairMonitor
from src.occupancy import occupancy_score
from config import *


# Load frame from live camera
import requests
from requests.auth import HTTPDigestAuth
url = "http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
session = requests.Session()
session.auth = HTTPDigestAuth("Khelan", "abcd1234")
r = session.get(url, timeout=10)
arr = np.frombuffer(r.content, dtype=np.uint8)
img = cv2.imdecode(arr, cv2.IMREAD_COLOR)

print("Initializing ChairMonitor...")
monitor = ChairMonitor(
    model_path="yolov8m-seg_openvino_model",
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
    use_seat_map=False
)

# Run detector
persons, chairs = monitor.detector.detect(img)
print(f"Detected {len(persons)} persons and {len(chairs)} chairs.")

h, w = img.shape[:2]
seated_count = 0

for p_idx, person in enumerate(persons):
    p_conf = float(person.conf)
    
    # Select appropriate gate
    if p_conf >= HIGH_CONF_PERSON_THRESHOLD:
        min_chair_frac = HIGH_CONF_CHAIR_OVERLAP
        min_person_frac = HIGH_CONF_PERSON_OVERLAP
        gate_name = f"RELAXED (conf {p_conf:.3f} >= {HIGH_CONF_PERSON_THRESHOLD})"
    else:
        min_chair_frac = PERSON_CHAIR_MASK_MIN_OVERLAP
        min_person_frac = PERSON_CHAIR_PERSON_FRACTION
        gate_name = f"NORMAL (conf {p_conf:.3f} < {HIGH_CONF_PERSON_THRESHOLD})"

    for c_idx, chair_det in enumerate(chairs):
        # Build chair dict for occupancy_score
        chair_dict = {"bbox": list(chair_det.bbox), "polygon": chair_det.polygon}
        
        chair_frac, person_frac = monitor._person_chair_overlap_dual(
            person, chair_dict, (h, w)
        )
        
        seated_geom, geom_score = occupancy_score(
            person.bbox,
            chair_dict["bbox"],
            CHAIR_IOU_THRESHOLD,
            CHAIR_CENTER_DIST_RATIO,
            CHAIR_HORIZONTAL_OVERLAP,
        )
        
        # Decision paths
        mask_passes = chair_frac >= min_chair_frac and person_frac >= min_person_frac
        mask_mix = chair_frac >= 0.005 and person_frac >= 0.001
        geom_only = seated_geom and geom_score >= 0.25
        
        final_seated = mask_passes or (mask_mix and seated_geom) or geom_only
        
        if final_seated:
            seated_count += 1
            print(f"\n[SEATED] Person {p_idx} (conf={p_conf:.3f}, bbox={person.bbox}) -> Chair {c_idx} (conf={chair_det.conf:.3f}, bbox={list(chair_det.bbox)})")
            print(f"   Gate: {gate_name}")
            print(f"   chair_frac={chair_frac:.4f}, person_frac={person_frac:.4f}")
            print(f"   seated_geom={seated_geom}, geom_score={geom_score:.4f}")
            print(f"   mask_passes={mask_passes}, mask_mix+geom={mask_mix and seated_geom}, geom_only={geom_only}")
        else:
            # Only show near-misses (close calls)
            if geom_score > 0.1 or chair_frac > 0.02:
                print(f"\n[NEAR MISS] Person {p_idx} (conf={p_conf:.3f}) vs Chair {c_idx}")
                print(f"   chair_frac={chair_frac:.4f} (need {min_chair_frac}), person_frac={person_frac:.4f} (need {min_person_frac})")
                print(f"   seated_geom={seated_geom}, geom_score={geom_score:.4f} (geom_only needs >= 0.25)")
                print(f"   mask_passes={mask_passes}, mask_mix={mask_mix}, geom_only={geom_only}")

print(f"\n=== SUMMARY: {seated_count} seated detections total from {len(persons)} persons x {len(chairs)} chairs ===")

# Also run full process_detection to see what live monitor produces
print("\n--- Running full process_detection ---")
monitor.process_detection(img)
print(f"  Occupied chairs: {len(monitor.latest_occupied_chairs)}")
print(f"  Empty chairs:    {len(monitor.latest_empty_chairs)}")
print(f"  Seated persons:  {len(monitor.latest_seated)}")
print(f"  Total persons:   {len(monitor.latest_persons)}")

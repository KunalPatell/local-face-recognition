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

def test_thresholds(merge_iou, containment_thresh, nested_thresh):
    print(f"\n==========================================")
    print(f"Testing with: CHAIR_MERGE_IOU={merge_iou}, ContainmentThresh={containment_thresh}, NestedThresh={nested_thresh}")
    print(f"==========================================")
    
    # Temporarily override config variables for the test
    config.CHAIR_MERGE_IOU = merge_iou
    
    # We will subclass ChairMonitor to override thresholds or pass them dynamically if needed.
    # But wait, containment threshold is hardcoded as 0.48 in chair_monitor.py:
    # Let's dynamically patch ChairMonitor._accumulate_and_deduplicate_chairs to use containment_thresh!
    
    # Also patch src.person_chair_detector._filter_nested_boxes to use nested_thresh!
    import src.person_chair_detector
    original_filter = src.person_chair_detector._filter_nested_boxes
    src.person_chair_detector._filter_nested_boxes = lambda detections, threshold=nested_thresh: original_filter(detections, threshold)
    
    # Save original _box_overlap_fraction or implement a wrapper
    from src.chair_monitor import ChairMonitor
    original_accumulate = ChairMonitor._accumulate_and_deduplicate_chairs
    
    def patched_accumulate(self, detected_chairs, frame_shape):
        now = time.time()
        h, w = frame_shape[:2]
        
        # --- Merge new detections into memory ---
        for c in detected_chairs:
            bbox = list(c.bbox)
            conf = float(c.conf)
            poly = c.polygon

            best_i = -1
            best_score = 0.0

            for i, mem in enumerate(self._chair_memory):
                ov = iou(bbox, mem["bbox"])
                contain1 = self._box_overlap_fraction(bbox, mem["bbox"])
                contain2 = self._box_overlap_fraction(mem["bbox"], bbox)
                max_contain = max(contain1, contain2)
                
                score = ov
                if max_contain >= containment_thresh:
                    score = max(score, max_contain)

                if poly is not None and mem.get("polygon") is not None:
                    mask_ov = self._mask_iou(poly, mem["polygon"], (h, w))
                    score = max(score, mask_ov)

                if score > best_score:
                    best_score = score
                    best_i = i

            merge_threshold = merge_iou

            if best_i >= 0 and best_score >= merge_threshold:
                mem = self._chair_memory[best_i]
                mem["last_seen"] = now
                mem["hits"] += 1
                if poly is not None:
                    mem["polygon"] = poly
                if not mem.get("is_static"):
                    if conf >= mem["conf"]:
                        mem["bbox"] = bbox
                        mem["conf"] = conf
            else:
                if not self.use_seat_map:
                    self._chair_memory.append({
                        "bbox": bbox,
                        "polygon": poly,
                        "conf": conf,
                        "last_seen": now,
                        "hits": 1,
                    })

        # --- Consolidate ---
        consolidated = []
        for mem in self._chair_memory:
            merged = False
            for existing in consolidated:
                if mem.get("is_static") and existing.get("is_static"):
                    continue

                ov = iou(mem["bbox"], existing["bbox"])
                contain1 = self._box_overlap_fraction(mem["bbox"], existing["bbox"])
                contain2 = self._box_overlap_fraction(existing["bbox"], mem["bbox"])
                max_contain = max(contain1, contain2)
                
                score = ov
                if max_contain >= containment_thresh:
                    score = max(score, max_contain)

                if mem.get("polygon") and existing.get("polygon"):
                    mask_ov = self._mask_iou(mem["polygon"], existing["polygon"], (h, w))
                    score = max(score, mask_ov)

                if score >= merge_iou:
                    existing["last_seen"] = max(existing["last_seen"], mem["last_seen"])
                    existing["hits"] = max(existing["hits"], mem["hits"])
                    if mem.get("is_static") or existing.get("is_static"):
                        existing["is_static"] = True
                    if mem.get("polygon") and not existing.get("polygon"):
                        existing["polygon"] = mem["polygon"]
                    if mem["conf"] > existing["conf"]:
                        existing["bbox"] = mem["bbox"]
                        existing["polygon"] = mem["polygon"] or existing.get("polygon")
                        existing["conf"] = mem["conf"]
                    merged = True
                    break
            if not merged:
                consolidated.append(mem)

        self._chair_memory = [
            m for m in consolidated
            if m.get("is_static") or (now - m["last_seen"] <= config.CHAIR_MEMORY_SECONDS)
        ]
        return [m for m in self._chair_memory if m["hits"] >= config.CHAIR_MIN_HITS]

    # Apply patch
    ChairMonitor._accumulate_and_deduplicate_chairs = patched_accumulate
    
    from src.occupancy import iou
    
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
    
    # Process 5 different frames with delay to see if duplicates accumulate
    for step in range(5):
        frame = fetch_frame()
        t0 = time.perf_counter()
        monitor.process_detection(frame)
        elapsed = (time.perf_counter() - t0) * 1000
        print(f"  Step {step+1}: Processed frame in {elapsed:.1f}ms. Chairs in memory: {len(monitor._chair_memory)}")
        time.sleep(1.5)
        
    print(f"Final chairs in memory: {len(monitor._chair_memory)}")
    # Print details of overlapping chairs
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
    
    # Restore original functions
    ChairMonitor._accumulate_and_deduplicate_chairs = original_accumulate
    src.person_chair_detector._filter_nested_boxes = original_filter

if __name__ == "__main__":
    # Test a few configurations
    # 1. Baseline: merge_iou=0.20, containment_thresh=0.48, nested_thresh=0.40
    test_thresholds(merge_iou=0.20, containment_thresh=0.48, nested_thresh=0.40)
    
    # 2. More aggressive: merge_iou=0.15, containment_thresh=0.38, nested_thresh=0.32
    test_thresholds(merge_iou=0.15, containment_thresh=0.38, nested_thresh=0.32)
    
    # 3. Even more aggressive: merge_iou=0.12, containment_thresh=0.35, nested_thresh=0.30
    test_thresholds(merge_iou=0.12, containment_thresh=0.35, nested_thresh=0.30)

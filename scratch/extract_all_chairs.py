import sys
import cv2
import numpy as np
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from src.person_chair_detector import PersonChairDetector
from src.occupancy import iou
from src.seat_map import save_seat_map

VIDEO_PATH = "input/test_video.mp4"
OUT_JSON = "logs/seat_map_201.json"

def box_overlap_fraction(det_box, excl_box):
    ix1 = max(det_box[0], excl_box[0])
    iy1 = max(det_box[1], excl_box[1])
    ix2 = min(det_box[2], excl_box[2])
    iy2 = min(det_box[3], excl_box[3])
    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    det_area = (det_box[2] - det_box[0]) * (det_box[3] - det_box[1])
    return inter / float(det_area) if det_area > 0 else 0.0

def main():
    print(f"Loading YOLO detector {config.YOLO_MODEL_PATH} for calibration...")
    # Use yolov8x-seg.pt for calibration to get the best possible recall
    detector = PersonChairDetector(
        model_path="yolov8x-seg.pt",
        person_class_ids=config.PERSON_CLASS_IDS,
        chair_class_ids=config.CHAIR_CLASS_IDS,
        person_conf=0.35,
        chair_conf=0.10,  # low threshold to catch all chair candidates
    )

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print(f"Error: Cannot open video {VIDEO_PATH}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Video loaded: {total_frames} frames at {fps:.1f} FPS")

    aggregated_chairs = []  # entries: {"bbox", "conf"}
    exclude_regions = config.EXCLUDE_CHAIR_REGIONS.get("201", [])

    frame_idx = 0
    step = 60  # check every 60th frame (~2.4s interval)
    
    t0 = time.time()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        if frame_idx % step == 0:
            print(f"Processing frame {frame_idx}/{total_frames}...", end="\r")
            
            # Resize frame to match live frame size (640 width)
            h, w = frame.shape[:2]
            scale = config.LIVE_FRAME_WIDTH / w
            frame_resized = cv2.resize(frame, (config.LIVE_FRAME_WIDTH, int(h * scale)))
            h_new, w_new = frame_resized.shape[:2]
            
            # Detect
            _, chairs = detector.detect(frame_resized)
            
            for c in chairs:
                bbox = list(c.bbox)
                conf = float(c.conf)
                
                # Check exclude regions
                exclude = False
                for excl_box in exclude_regions:
                    if box_overlap_fraction(bbox, excl_box) >= 0.50:
                        exclude = True
                        break
                if exclude:
                    continue
                
                # Merge into aggregated chairs
                best_i = -1
                best_iou = 0.0
                for i, existing in enumerate(aggregated_chairs):
                    ov = iou(bbox, existing["bbox"])
                    contain1 = box_overlap_fraction(bbox, existing["bbox"])
                    contain2 = box_overlap_fraction(existing["bbox"], bbox)
                    score = max(ov, contain1, contain2)
                    if score > best_iou:
                        best_iou = score
                        best_i = i
                        
                if best_i >= 0 and best_iou >= 0.35:
                    # Update existing chair
                    existing = aggregated_chairs[best_i]
                    existing["hits"] += 1
                    if conf > existing["conf"]:
                        existing["bbox"] = bbox
                        existing["conf"] = conf
                else:
                    aggregated_chairs.append({
                        "bbox": bbox,
                        "conf": conf,
                        "hits": 1
                    })
                    
        frame_idx += 1

    cap.release()
    print(f"\nProcessing complete in {time.time() - t0:.1f}s")
    print(f"Total raw chairs accumulated: {len(aggregated_chairs)}")

    # Filter: keep chairs seen at least 2 times to filter out transient false positives
    min_hits = 2
    final_chairs = [
        c["bbox"] for c in aggregated_chairs
        if c["hits"] >= min_hits
    ]
    
    print(f"Chairs after hit filtering (hits >= {min_hits}): {len(final_chairs)}")

    # Save to seat_map_201.json
    save_seat_map(OUT_JSON, final_chairs, source="201", frame_size=(config.LIVE_FRAME_WIDTH, int(h * scale)))
    print(f"Saved {len(final_chairs)} calibrated chairs to {OUT_JSON}")

if __name__ == "__main__":
    main()

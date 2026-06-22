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
from src.person_chair_detector import PersonChairDetector, _clip_bbox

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

def debug_detections():
    frame = fetch_frame()
    orig_h, orig_w = frame.shape[:2]
    print(f"Frame dimensions: {orig_w}x{orig_h}")
    
    # Initialize the detector with very low thresholds to see everything
    detector = PersonChairDetector(
        model_path=config.YOLO_MODEL_PATH,
        person_class_ids=config.PERSON_CLASS_IDS,
        chair_class_ids=(56, 57), # include couch
        person_conf=0.01,
        chair_conf=0.01
    )
    
    # Run the native OpenVINO preprocessing and inference manually or use detector
    # Let's inspect what happens inside detector.detect(frame) by printing debug info
    # We will temporarily enable DEBUG_DETECTIONS in detector
    import src.person_chair_detector as pcd
    pcd.DEBUG_DETECTIONS = True
    
    print("\nRunning detector.detect(frame)...")
    persons, chairs = detector.detect(frame)
    
    print(f"\nReturned detections: {len(persons)} persons, {len(chairs)} chairs")
    
    # Let's also do a raw inference and inspect all class 56/57 boxes before filtering
    padded_img, ratio, (dw, dh) = detector._letterbox(frame)
    rgb_img = cv2.cvtColor(padded_img, cv2.COLOR_BGR2RGB)
    blob = rgb_img.transpose((2, 0, 1))[np.newaxis, :, :, :].astype(np.float32) / 255.0
    results = detector.compiled_model([blob])
    
    out0, out1 = None, None
    for output_node in detector.compiled_model.outputs:
        shape = list(output_node.shape)
        if len(shape) == 3 and shape[1] == 116:
            out0 = results[output_node]
        elif len(shape) == 4 and shape[1] == 32:
            out1 = results[output_node]
            
    preds = out0[0].T  # (8400, 116)
    
    print("\n=== RAW YOLO CHAIR DETECTIONS (before NMS & filters) ===")
    raw_chairs = []
    for idx, row in enumerate(preds):
        box_coords = row[0:4]
        p_conf = row[4]
        c_conf = row[60] # class 56 (chair)
        couch_conf = row[61] # class 57 (couch)
        
        max_conf = max(c_conf, couch_conf)
        if max_conf < 0.01:
            continue
            
        cid = 56 if c_conf >= couch_conf else 57
        conf = max_conf
        
        cx, cy, w_box, h_box = box_coords
        x = cx - w_box / 2
        y = cy - h_box / 2
        
        # Map back to original frame coords
        pad_x, pad_y = dw, dh
        rx1 = int(round((x - pad_x) / ratio))
        ry1 = int(round((y - pad_y) / ratio))
        rx2 = int(round((x + w_box - pad_x) / ratio))
        ry2 = int(round((y + h_box - pad_y) / ratio))
        
        raw_chairs.append({
            "bbox_raw": [rx1, ry1, rx2, ry2],
            "conf": conf,
            "class_id": cid
        })
        
    # Run NMS on raw_chairs
    boxes_nms = [[c["bbox_raw"][0], c["bbox_raw"][1], c["bbox_raw"][2]-c["bbox_raw"][0], c["bbox_raw"][3]-c["bbox_raw"][1]] for c in raw_chairs]
    scores_nms = [c["conf"] for c in raw_chairs]
    class_ids_nms = [c["class_id"] for c in raw_chairs]
    
    keep = cv2.dnn.NMSBoxes(boxes_nms, scores_nms, 0.02, 0.45)
    print(f"Found {len(raw_chairs)} raw detections, {len(keep)} after NMS")
    
    print("\n=== AFTER NMS - FILTERS ANALYSIS ===")
    for idx in keep.flatten():
        box = raw_chairs[idx]["bbox_raw"]
        conf = raw_chairs[idx]["conf"]
        cid = raw_chairs[idx]["class_id"]
        
        # Clip bbox
        bbox = _clip_bbox(box, orig_w, orig_h)
        w_px = bbox[2] - bbox[0]
        h_px = bbox[3] - bbox[1]
        aspect = w_px / max(1, h_px)
        
        is_excl = False
        # Check exclusion
        try:
            from config import EXCLUDE_CHAIR_REGIONS
            excl_list = EXCLUDE_CHAIR_REGIONS.get("201", [])
            for excl_box in excl_list:
                # Calculate overlap fraction
                ix1 = max(bbox[0], excl_box[0])
                iy1 = max(bbox[1], excl_box[1])
                ix2 = min(bbox[2], excl_box[2])
                iy2 = min(bbox[3], excl_box[3])
                if ix1 < ix2 and iy1 < iy2:
                    inter = (ix2 - ix1) * (iy2 - iy1)
                    det_area = w_px * h_px
                    if inter / float(det_area) >= 0.50:
                        is_excl = True
                        break
        except Exception:
            pass
            
        status = "KEEP"
        reasons = []
        if conf < config.YOLO_CHAIR_CONF:
            status = "FILTERED"
            reasons.append(f"conf={conf:.3f} < threshold={config.YOLO_CHAIR_CONF}")
        if w_px < config.MIN_CHAIR_WIDTH:
            status = "FILTERED"
            reasons.append(f"w_px={w_px} < {config.MIN_CHAIR_WIDTH}")
        if h_px < config.MIN_CHAIR_HEIGHT:
            status = "FILTERED"
            reasons.append(f"h_px={h_px} < {config.MIN_CHAIR_HEIGHT}")
        if aspect < config.MIN_CHAIR_ASPECT_RATIO:
            status = "FILTERED"
            reasons.append(f"aspect={aspect:.3f} < {config.MIN_CHAIR_ASPECT_RATIO:.3f} (raw_w={box[2]-box[0]}, raw_h={box[3]-box[1]}, raw_aspect={(box[2]-box[0])/(box[3]-box[1]):.3f})")
        if is_excl:
            status = "FILTERED"
            reasons.append("excluded zone")
            
        print(f"Box {box} (clipped to {bbox}) conf={conf:.3f} class={cid}: {status}")
        if reasons:
            print(f"  Reasons: {', '.join(reasons)}")

if __name__ == "__main__":
    debug_detections()

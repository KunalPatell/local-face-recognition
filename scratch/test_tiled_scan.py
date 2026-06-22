"""
Test fine-grained tiled chair detection on a single frame.
Uses overlapping crops to zoom in on sides, corners, and distant rows.
"""
import sys, os, json, cv2, numpy as np, requests
from requests.auth import HTTPDigestAuth
from pathlib import Path
import torch
from torchvision.ops import nms as tv_nms

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

CAMERA_URL  = "http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
CAMERA_USER = "Khelan"
CAMERA_PASS = "abcd1234"
LIVE_WIDTH  = config.LIVE_FRAME_WIDTH
MODEL_PATH  = "yolov8x.pt"

session = requests.Session()
session.auth = HTTPDigestAuth(CAMERA_USER, CAMERA_PASS)

def fetch():
    r = session.get(CAMERA_URL, timeout=10)
    r.raise_for_status()
    arr = np.frombuffer(r.content, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = frame.shape[:2]
    if w != LIVE_WIDTH:
        scale = LIVE_WIDTH / w
        frame = cv2.resize(frame, (LIVE_WIDTH, int(h * scale)))
    return frame

def iou_calc(a, b):
    ix1=max(a[0],b[0]); iy1=max(a[1],b[1])
    ix2=min(a[2],b[2]); iy2=min(a[3],b[3])
    iw=max(0,ix2-ix1); ih=max(0,iy2-iy1)
    inter=iw*ih
    aA=(a[2]-a[0])*(a[3]-a[1]); bA=(b[2]-b[0])*(b[3]-b[1])
    union=aA+bA-inter
    return inter/union if union>0 else 0

def group_boxes(boxes, confs, iou_thresh=0.45):
    """Group overlapping boxes across tiles and average them."""
    if not boxes:
        return []
    
    # Sort by confidence descending
    sorted_indices = np.argsort(confs)[::-1]
    groups = [] # list of lists of box indices
    
    for idx in sorted_indices:
        box = boxes[idx]
        # Find if this box belongs to any existing group
        matched_group_idx = -1
        best_iou = 0
        for g_idx, group in enumerate(groups):
            # Compare with the average box of the group
            avg_box = np.mean([boxes[i] for i in group], axis=0)
            iou_val = iou_calc(box, avg_box)
            if iou_val > iou_thresh and iou_val > best_iou:
                best_iou = iou_val
                matched_group_idx = g_idx
                
        if matched_group_idx >= 0:
            groups[matched_group_idx].append(idx)
        else:
            groups.append([idx])
            
    # Compute average box and confidence for each group
    merged = []
    for group in groups:
        avg_box = np.mean([boxes[i] for i in group], axis=0).astype(int).tolist()
        avg_conf = float(np.mean([confs[i] for i in group]))
        merged.append((avg_box, avg_conf))
        
    return merged

print("Loading YOLO model...", flush=True)
from ultralytics import YOLO
model = YOLO(MODEL_PATH)

print("Fetching frame...", flush=True)
frame = fetch()
h, w = frame.shape[:2]
print(f"Frame size: {w}x{h}", flush=True)

# Define tiled regions [x1, y1, x2, y2]
tiles = [
    ("full",           [0, 0, w, h]),
    ("left-half",      [0, 0, w//2 + 50, h]),
    ("right-half",     [w//2 - 50, 0, w, h]),
    ("far-left-col",   [0, 0, w//4 + 30, h]),
    ("left-mid-col",   [w//6, 0, w//2 + 40, h]),
    ("right-mid-col",  [w//2 - 40, 0, 5*w//6, h]),
    ("far-right-col",  [3*w//4 - 30, 0, w, h]),
    ("top-left-quad",  [0, 0, w//2 + 40, h//2 + 40]),
    ("top-right-quad", [w//2 - 40, 0, w, h//2 + 40]),
    ("bottom-left",    [0, h//3, w//2 + 40, h]),
    ("bottom-right",   [w//2 - 40, h//3, w, h]),
]

raw_boxes = []
raw_confs = []

for name, [tx1, ty1, tx2, ty2] in tiles:
    # Ensure coordinates are within bounds
    tx1 = max(0, min(tx1, w-1))
    ty1 = max(0, min(ty1, h-1))
    tx2 = max(0, min(tx2, w))
    ty2 = max(0, min(ty2, h))
    
    tile = frame[ty1:ty2, tx1:tx2]
    if tile.size == 0:
        continue
        
    # Run prediction on the tile with low confidence threshold
    results = model.predict(tile, conf=0.03, classes=[56], imgsz=640, verbose=False)
    boxes = results[0].boxes
    if boxes is None or not len(boxes):
        continue
        
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    
    for (bx1, by1, bx2, by2), cf in zip(xyxy, confs):
        # Map back to full-frame coords
        fx1 = int(bx1) + tx1
        fy1 = int(by1) + ty1
        fx2 = int(bx2) + tx1
        fy2 = int(by2) + ty1
        
        bw = fx2 - fx1
        bh = fy2 - fy1
        
        # Filter out extremely small boxes
        if bw < 18 or bh < 24:
            continue
            
        raw_boxes.append([fx1, fy1, fx2, fy2])
        raw_confs.append(cf)

print(f"Total raw tile detections: {len(raw_boxes)}", flush=True)

# Group/cluster overlapping detections
grouped = group_boxes(raw_boxes, raw_confs, iou_thresh=0.40)
print(f"After grouping/clustering: {len(grouped)} chairs", flush=True)

# Draw on frame and save
preview = frame.copy()
for i, (box, conf) in enumerate(grouped):
    x1, y1, x2, y2 = box
    cv2.rectangle(preview, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.putText(preview, f"{i+1} ({conf:.2f})", (x1+3, y1+15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 0, 0), 2)

cv2.imwrite("scratch/test_tiled_scan.jpg", preview)
print("Saved: scratch/test_tiled_scan.jpg", flush=True)

"""
Scan the LEFT portion of the frame (missed during calibration) and
add any found chairs to the existing seat_map.json.

Runs YOLO on:
  - Full frame (low conf)
  - Left-half tile (find small chairs in the corner)
  - Top-left quadrant tile (deepest zoom into corner)

Then merges new chairs with existing seat map and saves.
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
SEAT_MAP    = config.SEAT_MAP_PATH
LIVE_WIDTH  = config.LIVE_FRAME_WIDTH
MODEL_PATH  = "yolov8x.pt"

# ── fetch frame ───────────────────────────────────────────────────────────────
session = requests.Session()
session.auth = HTTPDigestAuth(CAMERA_USER, CAMERA_PASS)

def fetch():
    r = session.get(CAMERA_URL, timeout=10)
    r.raise_for_status()
    arr = np.frombuffer(r.content, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = frame.shape[:2]
    if w != LIVE_WIDTH:
        frame = cv2.resize(frame, (LIVE_WIDTH, int(h * LIVE_WIDTH / w)))
    return frame

def iou_calc(a, b):
    ix1=max(a[0],b[0]); iy1=max(a[1],b[1])
    ix2=min(a[2],b[2]); iy2=min(a[3],b[3])
    iw=max(0,ix2-ix1); ih=max(0,iy2-iy1)
    inter=iw*ih
    aA=(a[2]-a[0])*(a[3]-a[1]); bA=(b[2]-b[0])*(b[3]-b[1])
    union=aA+bA-inter
    return inter/union if union>0 else 0

def overlaps_existing(box, existing, thr=0.25):
    for e in existing:
        if iou_calc(box, e) > thr:
            return True
    return False

# ── load YOLO ─────────────────────────────────────────────────────────────────
print("Loading YOLO...", flush=True)
from ultralytics import YOLO
model = YOLO(MODEL_PATH)

# ── load existing seat map ────────────────────────────────────────────────────
with open(SEAT_MAP) as f:
    data = json.load(f)
existing_boxes = [s["bbox"] for s in data["seats"]]
frame_wh = data["frame_size"]
print(f"Existing seats: {len(existing_boxes)}", flush=True)

# ── fetch multiple frames and accumulate ──────────────────────────────────────
import time
print("\nScanning 5 frames for new chairs in left corner...", flush=True)

all_new_boxes = []

for i in range(5):
    frame = fetch()
    h, w = frame.shape[:2]

    # Define scan regions (all in original frame coords)
    regions = [
        ("full",     frame,                           0,        0),
        ("left-half",frame[:, :w//2+60],              0,        0),
        ("top-left", frame[:h//2+80, :w//2+80],       0,        0),
        ("left-col", frame[:, :w//3+40],               0,        0),
    ]

    for name, tile, ox, oy in regions:
        # Scale tile to 640 for YOLO
        th, tw = tile.shape[:2]
        scale = 640 / max(th, tw)
        tile_r = cv2.resize(tile, (int(tw*scale), int(th*scale)))

        results = model.predict(tile_r, conf=0.04, classes=[56], verbose=False)
        boxes = results[0].boxes
        if boxes is None or not len(boxes):
            continue

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()

        for (bx1,by1,bx2,by2), cf in zip(xyxy, confs):
            if cf < 0.05:
                continue
            # Map back to original frame coords
            x1 = int(bx1/scale) + ox
            y1 = int(by1/scale) + oy
            x2 = int(bx2/scale) + ox
            y2 = int(by2/scale) + oy
            ww, hh = x2-x1, y2-y1
            if ww < 35 or hh < 40:
                continue
            all_new_boxes.append([x1,y1,x2,y2])

    print(f"  Frame {i+1}/5 done", flush=True)
    time.sleep(0.5)

# ── NMS on collected new boxes ────────────────────────────────────────────────
print(f"\nTotal raw new candidates: {len(all_new_boxes)}", flush=True)

if all_new_boxes:
    # Global NMS
    bt = torch.tensor([[b[0],b[1],b[2],b[3]] for b in all_new_boxes], dtype=torch.float32)
    st = torch.ones(len(all_new_boxes), dtype=torch.float32)
    keep = tv_nms(bt, st, iou_threshold=0.35).numpy()
    merged = [all_new_boxes[i] for i in keep]

    # Filter out boxes that overlap existing seats
    truly_new = [b for b in merged if not overlaps_existing(b, existing_boxes, thr=0.20)]
    print(f"After NMS + dedup: {len(merged)} merged → {len(truly_new)} new (not in existing map)", flush=True)
else:
    truly_new = []

# ── add new seats and save ─────────────────────────────────────────────────────
if truly_new:
    max_id = max((s["id"] for s in data["seats"]), default=0)
    for i, box in enumerate(truly_new):
        data["seats"].append({
            "id": max_id + i + 1,
            "bbox": [int(v) for v in box],
            "label": "left-corner",
            "assigned_to": ""
        })
    with open(SEAT_MAP, "w") as f:
        json.dump(data, f, indent=2)
    print(f"\nAdded {len(truly_new)} new seats. Total: {len(data['seats'])}", flush=True)
else:
    print("\nNo new seats found to add.", flush=True)

# ── draw and save debug image ──────────────────────────────────────────────────
frame = fetch()
for s in data["seats"]:
    x1,y1,x2,y2 = s["bbox"]
    color = (0,200,0) if s.get("label","") != "left-corner" else (255,100,0)
    cv2.rectangle(frame, (x1,y1),(x2,y2), color, 2)
    cv2.putText(frame, str(s["id"]), (x1+3,y1+14),
               cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)

cv2.imwrite("scratch/left_corner_added.jpg", frame)
cv2.imwrite("logs/seat_map_preview.jpg", frame)
print("\nSaved: scratch/left_corner_added.jpg", flush=True)
print("Saved: logs/seat_map_preview.jpg", flush=True)

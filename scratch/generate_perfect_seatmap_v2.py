"""
Generate a high-accuracy, noise-free seat map (version 2) with optimized thresholds.
"""
import sys, os, json, cv2, numpy as np, requests, time
from requests.auth import HTTPDigestAuth
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

CAMERA_URL  = "http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
CAMERA_USER = "Khelan"
CAMERA_PASS = "abcd1234"
SEAT_MAP    = config.SEAT_MAP_PATH
LIVE_WIDTH  = config.LIVE_FRAME_WIDTH
MODEL_PATH  = "yolov8x.pt"
NUM_FRAMES  = 15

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

def group_boxes(boxes, confs, frame_indices, iou_thresh=0.45):
    """Group overlapping boxes across frames/tiles, counting unique frame hits."""
    if not boxes:
        return []
    
    sorted_indices = np.argsort(confs)[::-1]
    groups = [] # list of lists of box indices
    
    for idx in sorted_indices:
        box = boxes[idx]
        matched_group_idx = -1
        best_iou = 0
        for g_idx, group in enumerate(groups):
            avg_box = np.mean([boxes[i] for i in group], axis=0)
            iou_val = iou_calc(box, avg_box)
            if iou_val > iou_thresh and iou_val > best_iou:
                best_iou = iou_val
                matched_group_idx = g_idx
                
        if matched_group_idx >= 0:
            groups[matched_group_idx].append(idx)
        else:
            groups.append([idx])
            
    merged = []
    for group in groups:
        avg_box = np.mean([boxes[i] for i in group], axis=0).astype(int).tolist()
        avg_conf = float(np.mean([confs[i] for i in group]))
        unique_frames = len(set(frame_indices[i] for i in group))
        merged.append((avg_box, avg_conf, unique_frames))
        
    return merged

def nms_merge(boxes, thresh=0.25):
    """Keep largest box when two overlap > thresh."""
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: (b[2]-b[0])*(b[3]-b[1]), reverse=True)
    keep, used = [], set()
    for i, a in enumerate(boxes):
        if i in used: continue
        keep.append(a)
        for j in range(i+1, len(boxes)):
            if j in used: continue
            if iou_calc(a, boxes[j]) > thresh:
                used.add(j)
    return keep

print("Loading YOLO model...", flush=True)
from ultralytics import YOLO
model = YOLO(MODEL_PATH)

print(f"\nScanning {NUM_FRAMES} frames with overlapping tiles...", flush=True)
raw_boxes = []
raw_confs = []
frame_indices = []

for f_idx in range(NUM_FRAMES):
    try:
        frame = fetch()
    except Exception as e:
        print(f"Error fetching frame {f_idx+1}: {e}", flush=True)
        time.sleep(1)
        continue
        
    h, w = frame.shape[:2]
    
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
    
    for name, [tx1, ty1, tx2, ty2] in tiles:
        tx1 = max(0, min(tx1, w-1))
        ty1 = max(0, min(ty1, h-1))
        tx2 = max(0, min(tx2, w))
        ty2 = max(0, min(ty2, h))
        
        tile = frame[ty1:ty2, tx1:tx2]
        if tile.size == 0:
            continue
            
        # Lower conf slightly to 0.05 to capture the distant side chairs
        results = model.predict(tile, conf=0.05, classes=[56], imgsz=640, verbose=False)
        boxes = results[0].boxes
        if boxes is None or not len(boxes):
            continue
            
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        
        for (bx1, by1, bx2, by2), cf in zip(xyxy, confs):
            fx1 = int(bx1) + tx1
            fy1 = int(by1) + ty1
            fx2 = int(bx2) + tx1
            fy2 = int(by2) + ty1
            
            bw = fx2 - fx1
            bh = fy2 - fy1
            aspect = bw / bh
            
            # Adjusted dimensions: allow thin/distant chairs (width >= 20, height >= 35)
            if bw < 20 or bw > 105 or bh < 35 or bh > 140:
                continue
                
            # Aspect ratio check: allow narrow vertical chairs (0.32 to 0.95)
            if aspect < 0.32 or aspect > 0.95:
                continue
                
            raw_boxes.append([fx1, fy1, fx2, fy2])
            raw_confs.append(cf)
            frame_indices.append(f_idx)
            
    print(f"  Frame {f_idx+1}/{NUM_FRAMES} processed", flush=True)
    time.sleep(0.3)

print(f"\nTotal raw filtered detections: {len(raw_boxes)}", flush=True)
grouped = group_boxes(raw_boxes, raw_confs, frame_indices, iou_thresh=0.40)
print(f"After clustering/averaging: {len(grouped)} chairs.", flush=True)

# Keep chairs seen in at least 3 frames
stable_chairs = [box for box, conf, hits in grouped if hits >= 3]
print(f"Stable chairs (hits >= 3): {len(stable_chairs)}", flush=True)

# Apply strict NMS to remove overlapping duplicates (IoU > 0.25)
final_seats = nms_merge(stable_chairs, thresh=0.25)
print(f"After strict NMS overlap suppression: {len(final_seats)} chairs", flush=True)

# Sort seats by top-left (y, then x) to have intuitive IDs
final_seats.sort(key=lambda b: (b[1] // 45, b[0]))

# Save to seat_map.json
seats_list = [
    {"id": i+1, "bbox": [int(x1), int(y1), int(x2), int(y2)], "label": "", "assigned_to": ""}
    for i, (x1, y1, x2, y2) in enumerate(final_seats)
]
data = {"source": "201", "frame_size": [w, h], "seats": seats_list}
with open(SEAT_MAP, "w") as f:
    json.dump(data, f, indent=2)
print(f"Saved total of {len(seats_list)} perfect seats to {SEAT_MAP}", flush=True)

# Save visualization
frame = fetch()
for s in seats_list:
    x1, y1, x2, y2 = s["bbox"]
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
    cv2.putText(frame, str(s["id"]), (x1+3, y1+15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)

cv2.imwrite("logs/seat_map_preview.jpg", frame)
cv2.imwrite("scratch/seat_map_perfect.jpg", frame)
print("\nPerfect preview saved to logs/seat_map_preview.jpg", flush=True)
print("Perfect preview saved to scratch/seat_map_perfect.jpg", flush=True)

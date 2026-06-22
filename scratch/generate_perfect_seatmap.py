import sys, os, json, cv2, numpy as np, requests, time
from requests.auth import HTTPDigestAuth
from pathlib import Path
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent.parent))
import config

CAMERA_URL  = "http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
CAMERA_USER = "Khelan"
CAMERA_PASS = "abcd1234"
SEAT_MAP    = "logs/seat_map_201.json"
LIVE_WIDTH  = config.LIVE_FRAME_WIDTH
MODEL_PATH  = "yolov8x.pt"
NUM_FRAMES  = 20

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
    if not boxes:
        return []
    sorted_indices = np.argsort(confs)[::-1]
    groups = []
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
model = YOLO(MODEL_PATH)

print(f"\nScanning {NUM_FRAMES} frames to map all seats (empty and occupied)...", flush=True)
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
    
    # Run YOLO to detect both persons (0) and chairs (56)
    results = model.predict(frame, conf=0.15, classes=[0, 56], imgsz=640, verbose=False)
    boxes = results[0].boxes
    if boxes is not None:
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        
        for (bx1, by1, bx2, by2), cf, cls in zip(xyxy, confs, class_ids):
            fx1, fy1, fx2, fy2 = int(bx1), int(by1), int(bx2), int(by2)
            bw = fx2 - fx1
            bh = fy2 - fy1
            aspect = bw / bh
            
            if cls == 0:
                # For sitting people, map their seated region as a seat box.
                # Sitting people have aspect ratio closer to 0.45 - 0.95.
                if aspect < 0.35 or aspect > 1.2:
                    continue
                # Adjust y1 downward to cover only the seated area (ignore head/neck)
                seated_y1 = fy1 + int(0.25 * bh)
                seated_bh = fy2 - seated_y1
                
                # Check size
                if bw < 25 or bw > 120 or seated_bh < 35 or seated_bh > 140:
                    continue
                raw_boxes.append([fx1, seated_y1, fx2, fy2])
                raw_confs.append(cf)
                frame_indices.append(f_idx)
            elif cls == 56:
                # For empty chairs
                if bw < 20 or bw > 105 or bh < 35 or bh > 140:
                    continue
                if aspect < 0.32 or aspect > 0.95:
                    continue
                raw_boxes.append([fx1, fy1, fx2, fy2])
                raw_confs.append(cf)
                frame_indices.append(f_idx)

    print(f"  Frame {f_idx+1}/{NUM_FRAMES} processed", flush=True)
    time.sleep(0.3)

print(f"\nTotal raw seat candidates: {len(raw_boxes)}", flush=True)
grouped = group_boxes(raw_boxes, raw_confs, frame_indices, iou_thresh=0.35)
print(f"After clustering/averaging: {len(grouped)} seats.", flush=True)

# Keep seats seen in at least 3 frames
stable_seats = [box for box, conf, hits in grouped if hits >= 3]
print(f"Stable seats (hits >= 3): {len(stable_seats)}", flush=True)

# Apply strict NMS to remove overlapping duplicates (IoU > 0.22)
final_seats = nms_merge(stable_seats, thresh=0.22)
print(f"After strict NMS overlap suppression: {len(final_seats)} chairs", flush=True)

# Sort seats by top-left (y, then x) to have intuitive IDs
final_seats.sort(key=lambda b: (b[1] // 45, b[0]))

# Save to logs/seat_map_201.json
seats_list = [
    {"id": i+1, "bbox": [int(x1), int(y1), int(x2), int(y2)], "label": "", "assigned_to": ""}
    for i, (x1, y1, x2, y2) in enumerate(final_seats)
]
data = {"source": "201", "frame_size": [w, h], "seats": seats_list}
with open(SEAT_MAP, "w") as f:
    json.dump(data, f, indent=2)
print(f"Saved total of {len(seats_list)} perfect seats to {SEAT_MAP}", flush=True)

# Save visualization
try:
    frame = fetch()
    for s in seats_list:
        x1, y1, x2, y2 = s["bbox"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 0), 2)
        cv2.putText(frame, str(s["id"]), (x1+3, y1+15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 220, 0), 2)

    cv2.imwrite("logs/seat_map_201_preview.jpg", frame)
    cv2.imwrite("logs/seat_map_accumulated_preview.jpg", frame)
    print("\nPreviews updated successfully!")
except Exception as e:
    print(f"Error saving previews: {e}")

"""
Auto-clean seat_map.json:
1. Remove boxes that are too small (noise from calibration)
2. Remove heavily overlapping duplicates (keep the larger one)
3. Show what was removed
"""
import json
import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth

CAMERA_URL = "http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
CAMERA_USER = "Khelan"
CAMERA_PASS = "abcd1234"

def fetch_frame():
    s = requests.Session()
    s.auth = HTTPDigestAuth(CAMERA_USER, CAMERA_PASS)
    r = s.get(CAMERA_URL, timeout=10)
    r.raise_for_status()
    arr = np.frombuffer(r.content, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def iou(a, b):
    ax1,ay1,ax2,ay2 = a
    bx1,by1,bx2,by2 = b
    ix1 = max(ax1,bx1); iy1 = max(ay1,by1)
    ix2 = min(ax2,bx2); iy2 = min(ay2,by2)
    iw = max(0, ix2-ix1); ih = max(0, iy2-iy1)
    inter = iw*ih
    aA = (ax2-ax1)*(ay2-ay1); bA = (bx2-bx1)*(by2-by1)
    union = aA + bA - inter
    return inter/union if union > 0 else 0

with open("logs/seat_map.json") as f:
    data = json.load(f)

orig_seats = data["seats"]
print(f"Original: {len(orig_seats)} seats")

# Step 1: Remove too-small boxes (width<40 or height<45)
MIN_W, MIN_H = 40, 45
filtered = []
removed_small = []
for s in orig_seats:
    x1,y1,x2,y2 = s["bbox"]
    w,h = x2-x1, y2-y1
    if w >= MIN_W and h >= MIN_H:
        filtered.append(s)
    else:
        removed_small.append(s["id"])

print(f"Removed small (w<{MIN_W} or h<{MIN_H}): IDs {removed_small}")

# Step 2: Remove duplicates (IoU > 0.35 → keep larger box)
IOU_THRESH = 0.35
keep = []
used = set()
# Sort by area descending so we keep the larger box
filtered_sorted = sorted(filtered, key=lambda s: (s["bbox"][2]-s["bbox"][0])*(s["bbox"][3]-s["bbox"][1]), reverse=True)
for i, s in enumerate(filtered_sorted):
    if i in used:
        continue
    keep.append(s)
    for j, s2 in enumerate(filtered_sorted):
        if j == i or j in used:
            continue
        if iou(s["bbox"], s2["bbox"]) > IOU_THRESH:
            used.add(j)
            print(f"  Merging ID {s2['id']} into ID {s['id']} (IoU={iou(s['bbox'],s2['bbox']):.2f})")

# Re-number
for i, s in enumerate(keep):
    s["id"] = i + 1

data["seats"] = keep
with open("logs/seat_map.json", "w") as f:
    json.dump(data, f, indent=2)

print(f"\nFinal: {len(keep)} seats saved to logs/seat_map.json")

# Save visual
frame = fetch_frame()
h, w = frame.shape[:2]
scale = 704 / w
frame_r = cv2.resize(frame, (704, int(h * scale)))
for s in keep:
    x1,y1,x2,y2 = s["bbox"]
    xs = int(x1*scale/w*w); ys = int(y1*scale/h*h)
    # Rescale to display
    fw, fh = data["frame_size"]
    rx1 = int(x1 / fw * 704)
    ry1 = int(y1 / fh * (int(h*scale)))
    rx2 = int(x2 / fw * 704)
    ry2 = int(y2 / fh * (int(h*scale)))
    cv2.rectangle(frame_r, (rx1,ry1), (rx2,ry2), (0,200,0), 2)
    cv2.putText(frame_r, str(s["id"]), (rx1+3, ry1+15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
cv2.imwrite("scratch/seat_map_cleaned.jpg", frame_r)
print("Preview -> scratch/seat_map_cleaned.jpg")

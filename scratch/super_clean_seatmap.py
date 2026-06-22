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

# Load seat map
with open("logs/seat_map_201.json") as f:
    data = json.load(f)

# The 6 verified true physical office chairs
true_boxes = [
    [68, 181, 104, 263],     # Far left corridor chair
    [130, 202, 189, 303],   # Mid-left row chair
    [278, 346, 355, 463],   # Bottom-center mesh chair
    [455, 264, 507, 366],   # Right row, middle chair
    [498, 305, 537, 367],   # Right row, front chair
    [407, 427, 492, 521]    # Bottom-right black leather chair
]

filtered_seats = []
seat_id = 1
for box in true_boxes:
    # Find matching bbox in original map (allowing small variations)
    best_match = None
    best_iou = 0
    for s in data["seats"]:
        # calculate IoU
        ax1, ay1, ax2, ay2 = box
        bx1, by1, bx2, by2 = s["bbox"]
        ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
        ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
        iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
        inter = iw * ih
        aA = (ax2 - ax1) * (ay2 - ay1); bA = (bx2 - bx1) * (by2 - by1)
        union = aA + bA - inter
        iou_val = inter / union if union > 0 else 0
        if iou_val > 0.8:
            best_match = s
            break
    
    if best_match:
        filtered_seats.append({
            "id": seat_id,
            "bbox": best_match["bbox"],
            "label": "",
            "assigned_to": ""
        })
        seat_id += 1
    else:
        # If not found exactly, add it manually
        filtered_seats.append({
            "id": seat_id,
            "bbox": box,
            "label": "",
            "assigned_to": ""
        })
        seat_id += 1

data["seats"] = filtered_seats

# Write back
with open("logs/seat_map_201.json", "w") as f:
    json.dump(data, f, indent=2)

print(f"Saved {len(filtered_seats)} true physical seats to logs/seat_map_201.json")

# Generate visual preview
try:
    frame = fetch_frame()
    h, w = frame.shape[:2]
    fw, fh = data["frame_size"]

    for s in filtered_seats:
        x1, y1, x2, y2 = s["bbox"]
        cv2.rectangle(frame, (int(x1 / fw * w), int(y1 / fh * h)), (int(x2 / fw * w), int(y2 / fh * h)), (0, 255, 0), 2)
        cv2.putText(frame, str(s["id"]), (int(x1 / fw * w) + 5, int(y1 / fh * h) + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Save the previews
    cv2.imwrite("logs/seat_map_201_preview.jpg", frame)
    cv2.imwrite("logs/seat_map_accumulated_preview.jpg", frame)
    print("Updated previews saved to logs/seat_map_201_preview.jpg and logs/seat_map_accumulated_preview.jpg")
except Exception as e:
    print(f"Error fetching frame or saving preview: {e}")

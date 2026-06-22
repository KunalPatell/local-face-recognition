"""
Visual debug: overlay all 20 seat map boxes with IDs onto the live camera frame
so we can see exactly which ones are wrong.
"""
import cv2
import numpy as np
import json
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

frame = fetch_frame()
# Resize to match seat map (640 wide)
h, w = frame.shape[:2]
scale = 640 / w
frame_r = cv2.resize(frame, (640, int(h * scale)))

with open("logs/seat_map.json") as f:
    seat_map = json.load(f)

for seat in seat_map["seats"]:
    x1, y1, x2, y2 = seat["bbox"]
    sid = seat["id"]
    w_px, h_px = x2 - x1, y2 - y1
    color = (0, 220, 0)
    # Flag very small or very large boxes
    if w_px < 35 or h_px < 45:
        color = (0, 0, 255)  # red = too small, likely noise
    elif w_px > 200 or h_px > 250:
        color = (255, 0, 255)  # magenta = too large
    cv2.rectangle(frame_r, (x1, y1), (x2, y2), color, 2)
    cv2.putText(frame_r, str(sid), (x1 + 3, y1 + 15),
               cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv2.putText(frame_r, f"{w_px}x{h_px}", (x1 + 3, y2 - 5),
               cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1)

cv2.imwrite("scratch/seat_map_debug.jpg", frame_r)
print("Saved scratch/seat_map_debug.jpg")
print("\nAll seat IDs and dimensions:")
for seat in seat_map["seats"]:
    x1, y1, x2, y2 = seat["bbox"]
    w_px, h_px = x2 - x1, y2 - y1
    flag = " <-- SMALL" if w_px < 35 or h_px < 45 else ""
    flag = flag or (" <-- LARGE" if w_px > 200 or h_px > 250 else "")
    print(f"  ID {seat['id']:2d}: bbox={seat['bbox']}  size={w_px}x{h_px}{flag}")

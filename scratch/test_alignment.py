import os
import sys
import json
import cv2
import requests
from requests.auth import HTTPDigestAuth
import numpy as np

# Load current 15 seats
with open("logs/seat_map_201.json", "r", encoding="utf-8") as f:
    data = json.load(f)
seats = data["seats"]

# Fetch current camera frame
url = "http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
session = requests.Session()
session.auth = HTTPDigestAuth("Khelan", "abcd1234")
r = session.get(url, timeout=10)
r.raise_for_status()
arr = np.frombuffer(r.content, dtype=np.uint8)
frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

# Resize to LIVE_FRAME_WIDTH (640) matching runtime
nh, nw = frame.shape[:2]
scale = 640.0 / float(nw)
frame_resized = cv2.resize(frame, (640, int(round(nh * scale))), interpolation=cv2.INTER_AREA)

# Draw the 15 seat boxes
for s in seats:
    x1, y1, x2, y2 = s["bbox"]
    sid = s["id"]
    cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 0, 255), 2)
    cv2.putText(frame_resized, f"S{sid}", (x1 + 2, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)

# Save output
cv2.imwrite("logs/current_15_seats_overlay.jpg", frame_resized)
print("Successfully generated logs/current_15_seats_overlay.jpg")

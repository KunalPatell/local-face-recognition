import os
import sys
import json
import cv2
import requests
from requests.auth import HTTPDigestAuth
import numpy as np

# Load original backup seats (which have the original correct coordinates)
with open("logs/seat_map_201.json.bak_fixedmap", "r", encoding="utf-8") as f:
    data = json.load(f)
seats = data["seats"]

# Shift X coordinates by -70
shift_x = -70
width_limit = 640

shifted_seats = []
for s in seats:
    x1, y1, x2, y2 = s["bbox"]
    
    # Apply shift
    new_x1 = max(0, min(x1 + shift_x, width_limit - 1))
    new_x2 = max(0, min(x2 + shift_x, width_limit - 1))
    
    # Ensure x1 < x2
    if new_x1 > new_x2:
        new_x1, new_x2 = new_x2, new_x1
        
    # If the seat is shifted completely off screen (e.g. width is 0), skip or keep at boundary
    if new_x1 == new_x2:
        new_x2 = min(new_x1 + 10, width_limit - 1)
        
    s["bbox"] = [new_x1, y1, new_x2, y2]
    shifted_seats.append(s)

data["seats"] = shifted_seats

# Write updated map to logs/seat_map_201.json
with open("logs/seat_map_201.json", "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)
print("Updated logs/seat_map_201.json with -70 X-shift.")

# Generate new preview overlay
url = "http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
session = requests.Session()
session.auth = HTTPDigestAuth("Khelan", "abcd1234")
r = session.get(url, timeout=10)
r.raise_for_status()
arr = np.frombuffer(r.content, dtype=np.uint8)
frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

nh, nw = frame.shape[:2]
scale = 640.0 / float(nw)
frame_resized = cv2.resize(frame, (640, int(round(nh * scale))), interpolation=cv2.INTER_AREA)

for s in shifted_seats:
    x1, y1, x2, y2 = s["bbox"]
    sid = s["id"]
    cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(frame_resized, f"S{sid}", (x1 + 2, max(12, y1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1, cv2.LINE_AA)

cv2.imwrite("logs/current_15_seats_overlay.jpg", frame_resized)
print("Successfully generated new logs/current_15_seats_overlay.jpg")

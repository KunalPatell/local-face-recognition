"""
Interactive Seat Map Editor
- Click and drag to draw a seat box
- Press D to delete the last box
- Press S to save and exit
- Press Q to quit without saving
- Press C to clear all boxes

Usage: python scratch/draw_seats.py
"""
import cv2
import numpy as np
import json
import requests
from requests.auth import HTTPDigestAuth
import sys
import os

CAMERA_URL = "http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
CAMERA_USER = "Khelan"
CAMERA_PASS = "abcd1234"
SEAT_MAP_OUT = "logs/seat_map.json"
DISPLAY_WIDTH = 1100

drawing = False
ix, iy = -1, -1
ex, ey = -1, -1
seats = []
frame_display = None
frame_orig = None
scale = 1.0

def fetch_frame():
    s = requests.Session()
    s.auth = HTTPDigestAuth(CAMERA_USER, CAMERA_PASS)
    r = s.get(CAMERA_URL, timeout=10)
    r.raise_for_status()
    arr = np.frombuffer(r.content, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def redraw(base, seats, tmp_rect=None):
    img = base.copy()
    for i, seat in enumerate(seats):
        x1, y1, x2, y2 = seat
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(img, str(i+1), (x1+4, y1+16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    if tmp_rect is not None:
        x1, y1, x2, y2 = tmp_rect
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 100, 255), 2)
    cv2.putText(img, f"Seats: {len(seats)}  |  DRAG=draw  D=delete  C=clear  S=save  Q=quit",
               (8, img.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img

def mouse_cb(event, x, y, flags, param):
    global drawing, ix, iy, ex, ey, frame_display

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        ex, ey = x, y

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        ex, ey = x, y
        frame_display = redraw(frame_orig.copy(), seats,
                               tmp_rect=(min(ix,ex), min(iy,ey), max(ix,ex), max(iy,ey)))
        cv2.imshow("Seat Map Editor", frame_display)

    elif event == cv2.EVENT_LBUTTONUP and drawing:
        drawing = False
        x1, y1 = min(ix, ex), min(iy, ey)
        x2, y2 = max(ix, ex), max(iy, ey)
        if (x2 - x1) > 15 and (y2 - y1) > 15:
            seats.append((x1, y1, x2, y2))
            print(f"Added seat {len(seats)}: [{x1},{y1},{x2},{y2}]")
        frame_display = redraw(frame_orig.copy(), seats)
        cv2.imshow("Seat Map Editor", frame_display)

print("Fetching frame from camera...")
raw = fetch_frame()
h, w = raw.shape[:2]
scale = DISPLAY_WIDTH / w
display_h = int(h * scale)
frame_orig = cv2.resize(raw, (DISPLAY_WIDTH, display_h))
frame_display = redraw(frame_orig.copy(), seats)

cv2.namedWindow("Seat Map Editor", cv2.WINDOW_NORMAL)
cv2.resizeWindow("Seat Map Editor", DISPLAY_WIDTH, display_h)
cv2.setMouseCallback("Seat Map Editor", mouse_cb)
cv2.imshow("Seat Map Editor", frame_display)

print("\n  DRAG = draw a seat box")
print("  D    = delete last seat")
print("  C    = clear all seats")
print("  S    = SAVE and exit")
print("  Q    = quit without saving")

while True:
    key = cv2.waitKey(20) & 0xFF
    if key == ord('d') or key == ord('D'):
        if seats:
            removed = seats.pop()
            print(f"Deleted seat {len(seats)+1}: {removed}")
            frame_display = redraw(frame_orig.copy(), seats)
            cv2.imshow("Seat Map Editor", frame_display)
    elif key == ord('c') or key == ord('C'):
        seats.clear()
        print("Cleared all seats.")
        frame_display = redraw(frame_orig.copy(), seats)
        cv2.imshow("Seat Map Editor", frame_display)
    elif key == ord('s') or key == ord('S'):
        # Convert display coords back to original coords
        inv_scale = w / DISPLAY_WIDTH
        seat_list = []
        for i, (x1, y1, x2, y2) in enumerate(seats):
            ox1 = int(x1 * inv_scale)
            oy1 = int(y1 * inv_scale)
            ox2 = int(x2 * inv_scale)
            oy2 = int(y2 * inv_scale)
            seat_list.append({"id": i+1, "bbox": [ox1, oy1, ox2, oy2], "label": "", "assigned_to": ""})
        data = {"source": "201", "frame_size": [w, h], "seats": seat_list}
        with open(SEAT_MAP_OUT, "w") as f:
            json.dump(data, f, indent=2)
        print(f"\nSaved {len(seat_list)} seats to {SEAT_MAP_OUT}")
        # Save preview
        preview = frame_orig.copy()
        inv_scale = w / DISPLAY_WIDTH
        for i, (x1, y1, x2, y2) in enumerate(seats):
            ox1 = int(x1 * inv_scale); oy1 = int(y1 * inv_scale)
            ox2 = int(x2 * inv_scale); oy2 = int(y2 * inv_scale)
            preview_s = cv2.resize(raw, (DISPLAY_WIDTH, display_h))
            cv2.rectangle(frame_display, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.imwrite("logs/seat_map_preview.jpg", frame_display)
        break
    elif key == ord('q') or key == ord('Q') or key == 27:
        print("Quit without saving.")
        break

cv2.destroyAllWindows()

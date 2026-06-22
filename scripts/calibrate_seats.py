"""
Seat map calibration utility.

Pre-populates chair boxes using YOLOv8, opens an interactive OpenCV window,
and allows you to manually draw, edit, and delete chair boxes to build a perfect
seat map (especially for 1st-row or occluded chairs that YOLO misses).

Usage:
    python scripts/calibrate_seats.py 201

Controls:
    - Left Click & Drag: Draw a new chair bounding box
    - Right Click: Remove the box under the cursor
    - 's' key: Save the seat map to logs/seat_map_<channel>.json
    - 'r' key: Clear all boxes and reset
    - 'q' key: Quit without saving
"""
import sys
import os
import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth
from ultralytics import YOLO

# Import configuration details
try:
    from config import (
        CAMERA_URL,
        CAMERA_USER,
        CAMERA_PASS,
        CHANNEL,
        YOLO_MODEL_PATH
    )
except ImportError:
    CAMERA_URL = "http://192.168.2.51/ISAPI/Streaming/channels/{ch}/picture"
    CAMERA_USER = "Khelan"
    CAMERA_PASS = "abcd1234"
    CHANNEL = "201"
    YOLO_MODEL_PATH = "yolov8s-seg_openvino_model"

# List of bounding boxes [x1, y1, x2, y2]
boxes = []
drawing = False
ix, iy = -1, -1
tx, ty = -1, -1

def fetch_frame(channel: str) -> np.ndarray:
    url = CAMERA_URL.format(ch=channel)
    print(f"Fetching calibration frame from: {url}")
    try:
        session = requests.Session()
        session.auth = HTTPDigestAuth(CAMERA_USER, CAMERA_PASS)
        r = session.get(url, timeout=10)
        r.raise_for_status()
        arr = np.frombuffer(r.content, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("Decoded frame is None")
        return frame
    except Exception as e:
        print(f"Warning: Could not connect to camera ({e}). Loading test_empty_chairs.jpg instead.")
        if os.path.exists("test_empty_chairs.jpg"):
            return cv2.imread("test_empty_chairs.jpg")
        else:
            raise FileNotFoundError("Could not connect to camera and test_empty_chairs.jpg is missing.")

def mouse_callback(event, x, y, flags, param):
    global boxes, drawing, ix, iy, tx, ty

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        tx, ty = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            tx, ty = x, y

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        x1, y1 = min(ix, x), min(iy, y)
        x2, y2 = max(ix, x), max(iy, y)
        # Only add boxes of reasonable size
        if (x2 - x1) > 10 and (y2 - y1) > 10:
            boxes.append([x1, y1, x2, y2])
            print(f"Added box: {[x1, y1, x2, y2]}")

    elif event == cv2.EVENT_RBUTTONDOWN:
        # Delete box under mouse cursor
        removed = False
        for box in list(boxes):
            if box[0] <= x <= box[2] and box[1] <= y <= box[3]:
                boxes.remove(box)
                print(f"Removed box: {box}")
                removed = True
                break
        if not removed:
            print("No box found under cursor to remove.")

def run_calibration(ch: str):
    global boxes, drawing, ix, iy, tx, ty
    
    frame = fetch_frame(ch)
    h, w = frame.shape[:2]

    # Try to load existing seat map first
    save_path = f"logs/seat_map_{ch}.json"
    loaded = False
    if os.path.exists(save_path):
        try:
            with open(save_path, "r", encoding="utf-8") as f:
                import json
                data = json.load(f)
                if isinstance(data, dict) and "seats" in data:
                    for s in data["seats"]:
                        if "bbox" in s:
                            boxes.append(s["bbox"])
                    print(f"Loaded {len(boxes)} existing chairs from {save_path} for editing.")
                    loaded = True
        except Exception as e:
            print(f"Failed to load existing seat map: {e}")
            boxes = []

    if not loaded:
        # Pre-populate using YOLOv8
        print(f"Running YOLO chair auto-detection on the calibration frame...")
        try:
            model = YOLO(YOLO_MODEL_PATH)
            # Class 56 is chair in COCO
            res = model.predict(frame, conf=0.10, classes=[56], verbose=False)
            if res and res[0].boxes is not None:
                xyxy = res[0].boxes.xyxy.cpu().numpy()
                for box in xyxy:
                    bx1, by1, bx2, by2 = (int(round(v)) for v in box)
                    boxes.append([bx1, by1, bx2, by2])
                print(f"YOLO pre-populated {len(boxes)} chairs.")
        except Exception as e:
            print(f"YOLO pre-population failed: {e}. Starting with an empty list.")

    # Deduplicate boxes initially
    unique_boxes = []
    for b in boxes:
        if b not in unique_boxes:
            unique_boxes.append(b)
    boxes = unique_boxes

    cv2.namedWindow("Seat Calibration")
    cv2.setMouseCallback("Seat Calibration", mouse_callback)

    print("\nInteractive Editor Opened:")
    print("  - CLICK and DRAG with the Left Mouse Button to draw new chairs.")
    print("  - RIGHT CLICK inside any box to delete it.")
    print("  - Press 's' to Save the seat map.")
    print("  - Press 'r' to Reset and clear all boxes.")
    print("  - Press 'q' to Quit without saving.")

    while True:
        temp_img = frame.copy()
        
        # Draw current boxes
        for i, box in enumerate(boxes):
            cv2.rectangle(temp_img, (box[0], box[1]), (box[2], box[3]), (0, 165, 255), 2)
            cv2.putText(temp_img, f"Seat {i+1}", (box[0], max(12, box[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 165, 255), 1, cv2.LINE_AA)

        # Draw the active box being dragged
        if drawing:
            cv2.rectangle(temp_img, (ix, iy), (tx, ty), (0, 255, 0), 1)

        # Draw header overlay instructions
        cv2.rectangle(temp_img, (0, 0), (w, 35), (30, 30, 30), -1)
        cv2.putText(temp_img, "Drag Left-Click: Add | Right-Click: Delete | 's': Save & Exit | 'q': Cancel", 
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("Seat Calibration", temp_img)
        key = cv2.waitKey(30) & 0xFF

        if key == ord('q'):
            print("Calibration cancelled without saving.")
            break
        elif key == ord('r'):
            boxes = []
            print("Cleared all boxes.")
        elif key == ord('s'):
            # Save final results
            save_path = f"logs/seat_map_{ch}.json"
            seats_list = []
            for i, box in enumerate(boxes):
                seats_list.append({
                    "id": i + 1,
                    "bbox": box,
                    "polygon": None,
                    "label": "",
                    "assigned_to": ""
                })
            output_data = {
                "source": ch,
                "frame_size": [w, h],
                "seats": seats_list
            }
            os.makedirs("logs", exist_ok=True)
            with open(save_path, "w") as f:
                import json
                json.dump(output_data, f, indent=2)
            print(f"\n✅ SUCCESS: Seat map saved containing {len(boxes)} chairs to {save_path}!")
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    ch = sys.argv[1] if len(sys.argv) > 1 else CHANNEL
    run_calibration(ch)

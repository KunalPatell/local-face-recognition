"""
Interactive camera polygon mask calibration utility.

Allows you to visually draw exclusion zones (polygon ignore masks) for a camera channel.
You click points/vertices on the screen, and the script connects them to define custom mask shapes.

Usage:
    python scripts/calibrate_mask.py <channel>
    python scripts/calibrate_mask.py 401

Controls:
    - Left Click: Add a vertex (point) to the active polygon.
    - Click near the first point (within 15 pixels) to close/finish the polygon.
    - Press 'c' or 'Enter' key: Close/finish the active polygon.
    - Right Click: Delete the mask under the cursor or cancel/clear the active drawing.
    - Press 's' key: Save the configured masks to logs/mask_<channel>.json
    - Press 'r' key: Clear all masks.
    - Press 'q' key: Quit/exit.
"""
import sys
import os
import cv2
import json
import numpy as np
import requests
from requests.auth import HTTPDigestAuth

# Try to import camera settings from config
try:
    from config import (
        CAMERA_URL,
        CAMERA_USER,
        CAMERA_PASS,
        CHANNEL
    )
except ImportError:
    CAMERA_URL = "http://192.168.2.51/ISAPI/Streaming/channels/{ch}/picture"
    CAMERA_USER = "Khelan"
    CAMERA_PASS = "abcd1234"
    CHANNEL = "201"

# State variables
exclude_regions = []  # Can contain [x1, y1, x2, y2] or list of [x, y] points
current_polygon = []  # Active list of points for the polygon being drawn
tx, ty = -1, -1       # Current mouse position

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

def distance(p1, p2):
    return ((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)**0.5

def mouse_callback(event, x, y, flags, param):
    global exclude_regions, current_polygon, tx, ty

    if event == cv2.EVENT_LBUTTONDOWN:
        # If there are vertices and user clicks close to the first vertex, close the polygon
        if len(current_polygon) >= 3 and distance((x, y), current_polygon[0]) < 15:
            # Complete the polygon
            exclude_regions.append(list(current_polygon))
            print(f"Closed and added polygon mask with {len(current_polygon)} vertices.")
            current_polygon.clear()
        else:
            current_polygon.append([x, y])
            print(f"Added vertex: {[x, y]}")

    elif event == cv2.EVENT_MOUSEMOVE:
        tx, ty = x, y

    elif event == cv2.EVENT_RBUTTONDOWN:
        # If currently drawing a polygon, cancel/clear it
        if current_polygon:
            current_polygon.clear()
            print("Cancelled current polygon drawing.")
        else:
            # Delete mask under mouse cursor
            removed = False
            for excl in list(exclude_regions):
                # Check if exclusion is a rectangle [x1, y1, x2, y2]
                if len(excl) == 4 and not isinstance(excl[0], list):
                    x1, y1, x2, y2 = excl
                    if x1 <= x <= x2 and y1 <= y <= y2:
                        exclude_regions.remove(excl)
                        print(f"Removed rectangular mask: {excl}")
                        removed = True
                        break
                else:
                    # Treat as polygon [[x1, y1], [x2, y2], ...]
                    pts = np.array(excl, dtype=np.int32)
                    dist = cv2.pointPolygonTest(pts, (x, y), False)
                    if dist >= 0:
                        exclude_regions.remove(excl)
                        print(f"Removed polygon mask with {len(excl)} vertices.")
                        removed = True
                        break
            if not removed:
                print("No exclusion mask found under cursor to remove.")

def run_calibration(ch: str):
    global exclude_regions, current_polygon, tx, ty

    # 1. Fetch camera frame
    try:
        frame = fetch_frame(ch)
    except Exception as e:
        print(f"Error: {e}")
        return

    # Resize keeping aspect ratio to 640 width so coordinates match live camera resolution
    h_orig, w_orig = frame.shape[:2]
    target_w = 640
    scale = target_w / float(w_orig)
    target_h = int(h_orig * scale)
    frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]

    # Try to load existing mask configuration
    save_path = f"logs/mask_{ch}.json"
    os.makedirs("logs", exist_ok=True)
    if os.path.exists(save_path):
        try:
            with open(save_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict) and "exclude_regions" in data:
                    exclude_regions = data["exclude_regions"]
                    print(f"Loaded {len(exclude_regions)} existing exclusion zones for editing.")
        except Exception as e:
            print(f"Failed to load existing mask config: {e}")

    # Set up OpenCV window and callbacks
    cv2.namedWindow("Mask Calibration")
    cv2.setMouseCallback("Mask Calibration", mouse_callback)

    print("\n=================================================================")
    print(f"Detection Area (ROI) Mask Calibration Utility - Camera: {ch}")
    print("=================================================================")
    print("Instructions:")
    print("  - LEFT CLICK to place points and connect lines for the detection zone (ROI).")
    print("  - Click near the first point (yellow dot) to close/finish the area.")
    print("  - Or press 'c' / 'Enter' to close the area.")
    print("  - RIGHT CLICK inside any area to delete it.")
    print("  - Press 's' to Save the detection masks.")
    print("  - Press 'r' to Clear all masks.")
    print("  - Press 'q' to Quit/Close.")
    print("  Note: Only the areas you select will undergo detection. Outside areas are ignored.")
    print("=================================================================\n")

    while True:
        temp_img = frame.copy()

        # Draw all existing exclude regions
        for excl in exclude_regions:
            mask_overlay = temp_img.copy()
            if len(excl) == 4 and not isinstance(excl[0], list):
                # Rectangle
                x1, y1, x2, y2 = excl
                cv2.rectangle(mask_overlay, (x1, y1), (x2, y2), (0, 0, 255), -1)
                cv2.addWeighted(mask_overlay, 0.4, temp_img, 0.6, 0, temp_img)
                cv2.rectangle(temp_img, (x1, y1), (x2, y2), (0, 0, 255), 2)
            else:
                # Polygon
                pts = np.array(excl, dtype=np.int32)
                cv2.fillPoly(mask_overlay, [pts], (0, 0, 255))
                cv2.addWeighted(mask_overlay, 0.4, temp_img, 0.6, 0, temp_img)
                cv2.polylines(temp_img, [pts], True, (0, 0, 255), 2)

        # Draw active polygon being drawn
        if current_polygon:
            pts = np.array(current_polygon, dtype=np.int32)
            # Draw lines connecting current points
            cv2.polylines(temp_img, [pts], False, (0, 255, 255), 2)
            # Draw starting point with a larger circle so user knows where to click to close
            cv2.circle(temp_img, tuple(current_polygon[0]), 6, (0, 255, 255), -1)
            # Draw other points
            for pt in current_polygon[1:]:
                cv2.circle(temp_img, tuple(pt), 4, (0, 255, 0), -1)
            # Draw preview line to current mouse position
            if tx != -1 and ty != -1:
                cv2.line(temp_img, tuple(current_polygon[-1]), (tx, ty), (0, 255, 255), 1, cv2.LINE_AA)

        # Draw overlay instructions on frame
        cv2.putText(temp_img, f"Camera {ch} - Detection Area (ROI) Mode", (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(temp_img, "Left-Click: Add Point | Click Start or 'c': Close Area", (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(temp_img, "Right-Click: Delete Mask | 's': Save | 'q': Quit", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cv2.imshow("Mask Calibration", temp_img)
        key = cv2.waitKey(30) & 0xFF

        if key in (ord('c'), 13):  # 'c' or Enter key
            if len(current_polygon) >= 3:
                exclude_regions.append(list(current_polygon))
                print(f"Closed and added polygon mask with {len(current_polygon)} vertices.")
                current_polygon.clear()
            else:
                print("Need at least 3 points to close a polygon.")

        elif key == ord('s'):
            # Save the exclude regions
            out_data = {
                "source": ch,
                "frame_size": [w, h],
                "exclude_regions": exclude_regions
            }
            try:
                with open(save_path, "w", encoding="utf-8") as f:
                    json.dump(out_data, f, indent=2)
                print(f"[SUCCESS] Detection mask regions saved -> {save_path}")
            except Exception as e:
                print(f"Error saving mask configuration: {e}")

        elif key == ord('r'):
            exclude_regions.clear()
            current_polygon.clear()
            print("Cleared all mask regions.")

        elif key == ord('q'):
            print("Closing calibration utility.")
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    ch_arg = sys.argv[1] if len(sys.argv) > 1 else CHANNEL
    run_calibration(ch_arg)

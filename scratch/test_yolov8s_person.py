import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth
from ultralytics import YOLO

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

def main():
    frame = fetch_frame()
    h, w = frame.shape[:2]
    print(f"Frame loaded: {w}x{h}")
    
    # Resize frame as in live_camera
    scale = 640 / w
    frame_resized = cv2.resize(frame, (640, int(h * scale)))
    rh, rw = frame_resized.shape[:2]
    print(f"Resized frame: {rw}x{rh}")
    
    model = YOLO("yolov8s.pt")
    results = model.predict(frame_resized, conf=0.15, classes=[0], imgsz=640, verbose=False)
    boxes = results[0].boxes
    
    print(f"\nyolov8s.pt person detections (conf >= 0.15):")
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = box.xyxy.cpu().numpy()[0].astype(int)
        conf = float(box.conf.cpu().numpy()[0])
        bw = x2 - x1
        bh = y2 - y1
        aspect = bw / bh
        print(f"[{idx}] conf={conf:.3f} | bbox=[{x1}, {y1}, {x2}, {y2}] | size={bw}x{bh} | aspect={aspect:.2f}")

if __name__ == "__main__":
    main()

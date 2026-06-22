import time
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
    try:
        frame = fetch_frame()
    except Exception as e:
        print(f"Error fetching frame: {e}")
        return
        
    h, w = frame.shape[:2]
    frame_resized = cv2.resize(frame, (640, int(h * (640 / w))))
    
    print("\n--- Benchmarking Bounding Box vs Instance Segmentation ---")
    
    # 1. Standard Bounding Box model (yolov8s.pt)
    print("Loading yolov8s.pt...")
    det_model = YOLO("yolov8s.pt")
    # Warmup
    det_model.predict(frame_resized, imgsz=640, verbose=False)
    
    t0 = time.time()
    for _ in range(5):
        det_model.predict(frame_resized, imgsz=640, verbose=False)
    det_time = (time.time() - t0) / 5.0
    print(f"Standard Detection (yolov8s.pt) Avg Time: {det_time*1000:.1f}ms")
    
    # 2. Instance Segmentation model (yolov8s-seg.pt)
    print("\nLoading yolov8s-seg.pt...")
    try:
        seg_model = YOLO("yolov8s-seg.pt")
        # Warmup
        seg_model.predict(frame_resized, imgsz=640, verbose=False)
        
        t0 = time.time()
        for _ in range(5):
            seg_model.predict(frame_resized, imgsz=640, verbose=False)
        seg_time = (time.time() - t0) / 5.0
        print(f"Instance Segmentation (yolov8s-seg.pt) Avg Time: {seg_time*1000:.1f}ms")
        print(f"Slowdown Factor: {seg_time / det_time:.2f}x")
    except Exception as e:
        print(f"Failed to load or run segmentation model: {e}")

if __name__ == "__main__":
    main()

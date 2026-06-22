import sys
import time
import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth
from ultralytics import YOLO

# Standalone configuration parameters
CAMERA_URL = "http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
CAMERA_USER = "Khelan"
CAMERA_PASS = "abcd1234"

def fetch_frame() -> np.ndarray:
    print(f"Fetching frame from: {CAMERA_URL}")
    session = requests.Session()
    session.auth = HTTPDigestAuth(CAMERA_USER, CAMERA_PASS)
    r = session.get(CAMERA_URL, timeout=10)
    r.raise_for_status()
    arr = np.frombuffer(r.content, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return frame

try:
    frame = fetch_frame()
    print("Loading yolov8m-seg_openvino_model...")
    model = YOLO("yolov8m-seg_openvino_model")
    
    print("Running inference at conf=0.15...")
    results = model.predict(frame, conf=0.15, imgsz=640, verbose=False)
    
    boxes = results[0].boxes
    class_ids = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    
    chairs = []
    persons = []
    for i, cid in enumerate(class_ids):
        if cid == 56:
            chairs.append((confs[i], xyxy[i].tolist()))
        elif cid == 0:
            persons.append((confs[i], xyxy[i].tolist()))
            
    print(f"Detected {len(persons)} people and {len(chairs)} chairs.")
    print("Chairs details:")
    for i, (conf, bbox) in enumerate(chairs):
        print(f"  Chair {i+1}: conf={conf:.3f} bbox={[int(x) for x in bbox]}")
except Exception as e:
    print(f"Error: {e}")

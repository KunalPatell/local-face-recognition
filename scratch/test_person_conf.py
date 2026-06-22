import cv2
import requests
from requests.auth import HTTPDigestAuth
import numpy as np
from ultralytics import YOLO

CAMERA_URL = "http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
CAMERA_USER = "Khelan"
CAMERA_PASS = "abcd1234"

print("Fetching live frame...")
session = requests.Session()
session.auth = HTTPDigestAuth(CAMERA_USER, CAMERA_PASS)
r = session.get(CAMERA_URL, timeout=10)
r.raise_for_status()
arr = np.frombuffer(r.content, dtype=np.uint8)
frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

print("Loading model...")
model = YOLO("yolov8s-seg_openvino_model")

print("Running predict...")
results = model.predict(frame, conf=0.01, verbose=False)
boxes = results[0].boxes

if boxes is not None:
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy().astype(int)
    for box, conf, cls in zip(xyxy, confs, clss):
        name = model.names.get(cls, str(cls))
        if name in ["person", "chair"]:
            print(f"Class: {name:<10s} conf={conf:.3f} bbox={[int(v) for v in box]}")
else:
    print("No detections.")

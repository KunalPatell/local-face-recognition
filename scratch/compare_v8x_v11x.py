"""
Compare YOLOv8x vs YOLO11x on the live camera frame.
Tests both models at low confidence and saves annotated output images.
"""
import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth
from ultralytics import YOLO
import time

CAMERA_URL = "http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
CAMERA_USER = "Khelan"
CAMERA_PASS = "abcd1234"

def fetch_frame():
    session = requests.Session()
    session.auth = HTTPDigestAuth(CAMERA_USER, CAMERA_PASS)
    r = session.get(CAMERA_URL, timeout=10)
    r.raise_for_status()
    arr = np.frombuffer(r.content, dtype=np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def test_model(model_name, frame, person_conf=0.15, chair_conf=0.03):
    model = YOLO(model_name)
    t0 = time.time()
    results = model.predict(frame, conf=0.03, verbose=False)
    elapsed = time.time() - t0
    
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return 0, 0, elapsed
    
    class_ids = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    
    annotated = frame.copy()
    persons, chairs = 0, 0
    
    for (x1,y1,x2,y2), conf, cid in zip(xyxy, confs, class_ids):
        w, h = int(x2-x1), int(y2-y1)
        if cid == 0 and conf >= person_conf and w >= 30 and h >= 40:
            persons += 1
            cv2.rectangle(annotated, (int(x1),int(y1)), (int(x2),int(y2)), (0,200,0), 2)
            cv2.putText(annotated, f"P{conf:.2f}", (int(x1), int(y1)-4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,200,0), 1)
        elif cid == 56 and conf >= chair_conf and w >= 35 and h >= 45:
            chairs += 1
            cv2.rectangle(annotated, (int(x1),int(y1)), (int(x2),int(y2)), (0,165,255), 2)
            cv2.putText(annotated, f"C{conf:.2f}", (int(x1), int(y1)-4),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,165,255), 1)
    
    cv2.putText(annotated, f"P={persons} C={chairs} {elapsed:.1f}s",
               (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
    short = model_name.replace(".pt","")
    cv2.imwrite(f"scratch/compare_{short}.jpg", annotated)
    return persons, chairs, elapsed

frame = fetch_frame()
print(f"Frame size: {frame.shape[1]}x{frame.shape[0]}\n")

for model_name in ["yolov8x.pt", "yolo11x.pt"]:
    try:
        p, c, t = test_model(model_name, frame)
        print(f"{model_name}: persons={p} chairs={c} time={t:.2f}s → scratch/compare_{model_name.replace('.pt','')}.jpg")
    except Exception as e:
        print(f"{model_name}: ERROR - {e}")

import time
import cv2
import numpy as np
import requests
from requests.auth import HTTPDigestAuth
from src.person_chair_detector import PersonChairDetector
import src.person_chair_detector as pcd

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

def main():
    frame = fetch_frame()
    
    # 1. Tiled
    pcd.TILED_DETECTION = True
    print("Testing yolov8x.pt WITH tiling...")
    detector = PersonChairDetector(
        model_path="yolov8x.pt",
        person_class_ids=(0,),
        chair_class_ids=(56,),
        person_conf=0.35,
        chair_conf=0.15
    )
    detector.detect(frame) # warmup
    t0 = time.time()
    persons, chairs = detector.detect(frame)
    t1 = time.time()
    print(f"Tiled | Persons: {len(persons)} | Chairs: {len(chairs)} | Time: {t1-t0:.2f}s\n")
    
    # 2. Non-Tiled
    pcd.TILED_DETECTION = False
    print("Testing yolov8x.pt WITHOUT tiling...")
    detector = PersonChairDetector(
        model_path="yolov8x.pt",
        person_class_ids=(0,),
        chair_class_ids=(56,),
        person_conf=0.35,
        chair_conf=0.15
    )
    detector.detect(frame) # warmup
    t0 = time.time()
    persons, chairs = detector.detect(frame)
    t1 = time.time()
    print(f"Non-Tiled | Persons: {len(persons)} | Chairs: {len(chairs)} | Time: {t1-t0:.2f}s\n")

if __name__ == "__main__":
    main()

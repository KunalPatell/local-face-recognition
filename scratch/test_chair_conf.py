"""
Quick test: how many chairs does YOLO detect at different confidence levels?
"""
import sys, time, cv2, numpy as np, requests
from pathlib import Path
from requests.auth import HTTPDigestAuth

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.person_chair_detector import PersonChairDetector

CAMERA_URL = f"http://192.168.2.51/ISAPI/Streaming/channels/201/picture"

session = requests.Session()
session.auth = HTTPDigestAuth(config.SNAPSHOT_USER, config.SNAPSHOT_PASS)

r = session.get(CAMERA_URL, timeout=10)
r.raise_for_status()
arr = np.frombuffer(r.content, dtype=np.uint8)
frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
h, w = frame.shape[:2]
if w != config.LIVE_FRAME_WIDTH:
    scale = config.LIVE_FRAME_WIDTH / w
    frame = cv2.resize(frame, (config.LIVE_FRAME_WIDTH, int(h * scale)))

print(f"Frame: {frame.shape[1]}x{frame.shape[0]}")

# Test at different confidence levels
for conf in [0.05, 0.08, 0.10, 0.15, 0.20, 0.30]:
    det = PersonChairDetector(
        model_path="yolov8x-seg.pt",
        person_class_ids=(0,),
        chair_class_ids=(56,),
        person_conf=0.35,
        chair_conf=conf,
    )
    persons, chairs = det.detect(frame)
    print(f"  chair_conf={conf:.2f} → {len(chairs)} chairs, {len(persons)} persons")
    for c in chairs:
        print(f"    bbox={c.bbox} conf={c.conf:.3f}")

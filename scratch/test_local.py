import cv2
import sys
import os
from ultralytics import YOLO

# Model path from config or direct
MODEL_PATH = "yolov8s-seg_openvino_model"
IMAGE_PATH = "snapshot_test.jpg"

if not os.path.exists(IMAGE_PATH):
    IMAGE_PATH = "test_empty_chairs.jpg"

print(f"Loading model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)

print(f"Loading image: {IMAGE_PATH}")
frame = cv2.imread(IMAGE_PATH)
if frame is None:
    print(f"Error: Could not load image {IMAGE_PATH}")
    sys.exit(1)

print("Running predict...")
results = model.predict(frame, conf=0.05, verbose=True)

boxes = results[0].boxes
if boxes is None or len(boxes) == 0:
    print("No detections found.")
else:
    xyxy = boxes.xyxy.cpu().numpy()
    confs = boxes.conf.cpu().numpy()
    clss = boxes.cls.cpu().numpy()
    for box, conf, cls in zip(xyxy, confs, clss):
        name = model.names.get(int(cls), str(cls))
        print(f"Class: {name} ({int(cls)}), Conf: {conf:.3f}, Bbox: {box.tolist()}")

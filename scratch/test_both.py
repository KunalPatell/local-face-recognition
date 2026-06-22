import cv2
import sys
import os
from ultralytics import YOLO

img_path = "test_empty_chairs.jpg"
if not os.path.exists(img_path):
    print("Error: test_empty_chairs.jpg not found!")
    sys.exit(1)

frame = cv2.imread(img_path)
print(f"Loaded image {img_path} shape={frame.shape}")

# Test 1: yolov8s-seg.pt (PyTorch)
print("\n--- Running with PyTorch model (yolov8s-seg.pt) ---")
try:
    model_pt = YOLO("yolov8s-seg.pt")
    res_pt = model_pt.predict(frame, conf=0.05, verbose=False)
    boxes_pt = res_pt[0].boxes
    if boxes_pt is None or len(boxes_pt) == 0:
        print("PyTorch: No detections found.")
    else:
        for box in boxes_pt:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            name = model_pt.names.get(cls, str(cls))
            print(f"  Class: {name:<10s} conf={conf:.3f} bbox={box.xyxy[0].tolist()}")
except Exception as e:
    print(f"PyTorch error: {e}")

# Test 2: yolov8s-seg_openvino_model (OpenVINO)
print("\n--- Running with OpenVINO model (yolov8s-seg_openvino_model) ---")
try:
    model_ov = YOLO("yolov8s-seg_openvino_model")
    res_ov = model_ov.predict(frame, conf=0.05, verbose=False)
    boxes_ov = res_ov[0].boxes
    if boxes_ov is None or len(boxes_ov) == 0:
        print("OpenVINO: No detections found.")
    else:
        for box in boxes_ov:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            name = model_ov.names.get(cls, str(cls))
            print(f"  Class: {name:<10s} conf={conf:.3f} bbox={box.xyxy[0].tolist()}")
except Exception as e:
    print(f"OpenVINO error: {e}")

import time
import cv2
import numpy as np
from ultralytics import YOLO

# Generate dummy image
img = np.zeros((640, 640, 3), dtype=np.uint8)

models = [
    "yolov8x-seg.pt",
    "yolov8x-seg.onnx",
    "yolov8s-seg.pt",
    "yolov8s-seg.onnx",
]

for m_path in models:
    try:
        print(f"Loading {m_path}...")
        model = YOLO(m_path)
        # Warmup
        model.predict(img, verbose=False)
        
        # Benchmark
        t0 = time.time()
        for _ in range(5):
            model.predict(img, verbose=False)
        dt = (time.time() - t0) / 5.0
        print(f"  {m_path} average time: {dt*1000:.1f} ms\n")
    except Exception as e:
        print(f"  Failed for {m_path}: {e}\n")

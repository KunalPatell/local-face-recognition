import time
import cv2
import numpy as np
from ultralytics import YOLO

print("Loading yolov8x-seg_openvino_model...")
t0 = time.time()
model = YOLO("yolov8x-seg_openvino_model")
print(f"Loaded in {time.time() - t0:.2f} seconds.")

# Create a dummy BGR frame
dummy_frame = np.zeros((640, 640, 3), dtype=np.uint8)

print("Running warmup inference...")
model.predict(dummy_frame, verbose=False)

print("Running 5 timed inferences...")
latencies = []
for i in range(5):
    t_start = time.time()
    results = model.predict(dummy_frame, verbose=False)
    t_end = time.time()
    latencies.append(t_end - t_start)
    print(f"  Inference {i+1}: {latencies[-1]*1000:.1f} ms")

print(f"Average latency: {np.mean(latencies)*1000:.1f} ms")

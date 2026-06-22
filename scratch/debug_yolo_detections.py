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
    print("Fetching frame from camera...")
    frame = fetch_frame()
    h, w = frame.shape[:2]
    print(f"Frame loaded: {w}x{h}")
    
    print("Loading YOLOv8x model...")
    model = YOLO("yolov8x.pt")
    
    # Run prediction at conf=0.05
    results = model.predict(frame, conf=0.05, classes=[0, 56], imgsz=640, verbose=False)
    boxes = results[0].boxes
    
    print(f"\nDetections found: {len(boxes)}")
    annotated = frame.copy()
    
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = box.xyxy.cpu().numpy()[0].astype(int)
        conf = float(box.conf.cpu().numpy()[0])
        cls = int(box.cls.cpu().numpy()[0])
        label = model.names[cls]
        
        bw = x2 - x1
        bh = y2 - y1
        aspect = bw / bh
        
        print(f"[{idx}] {label} | conf={conf:.3f} | bbox=[{x1}, {y1}, {x2}, {y2}] | size={bw}x{h} | aspect={aspect:.2f}")
        
        color = (0, 255, 0) if cls == 0 else (255, 0, 0)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(annotated, f"{idx}:{label} {conf:.2f}", (x1+3, y1+15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        
    cv2.imwrite("scratch/yolo_debug_output.jpg", annotated)
    print("\nVisual saved to scratch/yolo_debug_output.jpg")

if __name__ == "__main__":
    main()

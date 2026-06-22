import sys
import os
import cv2
import time
from pathlib import Path
from ultralytics import YOLO

def main():
    img_path = "test_empty_chairs.jpg"
    if not os.path.exists(img_path):
        print(f"Error: {img_path} not found")
        return
        
    frame = cv2.imread(img_path)
    print(f"Loaded image: {img_path} ({frame.shape[1]}x{frame.shape[0]})")
    
    models = [
        "yolov8s.pt",
        "yolov8s-seg.pt",
        "yolov8x.pt",
        "yolov8x-seg.pt",
        "yolo11x.pt"
    ]
    
    for m_path in models:
        if not os.path.exists(m_path):
            print(f"Skipping {m_path} (does not exist)")
            continue
            
        print(f"\n--- Testing {m_path} ---")
        try:
            t0 = time.time()
            model = YOLO(m_path)
            results = model.predict(frame, conf=0.05, classes=[0, 56], imgsz=640, verbose=False)
            dt = time.time() - t0
            
            boxes = results[0].boxes
            persons = 0
            chairs = 0
            
            if boxes is not None and len(boxes) > 0:
                class_ids = boxes.cls.cpu().numpy().astype(int)
                confs = boxes.conf.cpu().numpy()
                for cid, conf in zip(class_ids, confs):
                    if cid == 0:
                        persons += 1
                    elif cid == 56:
                        chairs += 1
            print(f"Loaded and ran in {dt:.3f}s")
            print(f"Detections: Persons={persons}, Chairs={chairs}")
            
            # Print high confidence chairs (conf >= 0.15)
            if boxes is not None and len(boxes) > 0:
                for idx, box in enumerate(boxes):
                    cls = int(box.cls.cpu().numpy()[0])
                    conf = float(box.conf.cpu().numpy()[0])
                    if cls == 56 and conf >= 0.10:
                        xy = box.xyxy.cpu().numpy()[0]
                        print(f"  Chair {idx}: conf={conf:.3f}, bbox={list(xy.astype(int))}")
                        
        except Exception as e:
            print(f"Error testing {m_path}: {e}")

if __name__ == "__main__":
    main()

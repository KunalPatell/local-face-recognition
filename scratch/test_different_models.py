import cv2
from ultralytics import YOLO

# Let's test on test_empty_chairs.jpg if it exists, otherwise we'll try snapshot_test.jpg or other images
img_path = "test_empty_chairs.jpg"

print(f"Loading image {img_path}...")
img = cv2.imread(img_path)
if img is None:
    print("Failed to load test_empty_chairs.jpg, trying snapshot_test.jpg")
    img_path = "snapshot_test.jpg"
    img = cv2.imread(img_path)

if img is None:
    print("No test image found.")
    exit(1)

models = {
    "yolov8s-seg": YOLO("yolov8s-seg_openvino_model"),
    "yolov8m-seg": YOLO("yolov8m-seg_openvino_model"),
    "yolov8x-seg": YOLO("yolov8x-seg_openvino_model")
}

for name, model in models.items():
    print(f"\n=================== {name} ===================")
    results = model.predict(img, conf=0.05, imgsz=640, verbose=False)
    boxes = results[0].boxes
    class_ids = boxes.cls.cpu().numpy().astype(int)
    confs = boxes.conf.cpu().numpy()
    xyxy = boxes.xyxy.cpu().numpy()
    
    chairs_found = []
    for i, cid in enumerate(class_ids):
        if cid == 56: # chair
            chairs_found.append((confs[i], xyxy[i].tolist()))
            
    print(f"Total chairs detected: {len(chairs_found)}")
    # Sort by confidence descending
    chairs_found.sort(key=lambda x: x[0], reverse=True)
    for idx, (conf, bbox) in enumerate(chairs_found[:15]):
        bbox_str = f"[{int(bbox[0])}, {int(bbox[1])}, {int(bbox[2])}, {int(bbox[3])}]"
        print(f"  Chair {idx+1}: conf={conf:.3f} bbox={bbox_str}")

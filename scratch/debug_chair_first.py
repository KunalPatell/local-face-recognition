"""
Diagnostic: chair-first detection.
Captures a frame, runs YOLO to detect chairs + persons,
shows dedup results and occupancy assignment.
Saves annotated image.
"""
import sys, json, time, cv2, numpy as np, requests
from pathlib import Path
from requests.auth import HTTPDigestAuth

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.person_chair_detector import PersonChairDetector
from src.occupancy import iou

CAMERA_URL = f"http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
OUT_IMAGE = "scratch/debug_chair_first.jpg"

session = requests.Session()
session.auth = HTTPDigestAuth(config.SNAPSHOT_USER, config.SNAPSHOT_PASS)

def fetch():
    r = session.get(CAMERA_URL, timeout=10)
    r.raise_for_status()
    arr = np.frombuffer(r.content, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    h, w = frame.shape[:2]
    if w != config.LIVE_FRAME_WIDTH:
        scale = config.LIVE_FRAME_WIDTH / w
        frame = cv2.resize(frame, (config.LIVE_FRAME_WIDTH, int(h * scale)))
    return frame


def mask_iou(poly_a, poly_b, h, w):
    mask_a = np.zeros((h, w), dtype=np.uint8)
    mask_b = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(mask_a, [np.array(poly_a, dtype=np.int32)], 255)
    cv2.fillPoly(mask_b, [np.array(poly_b, dtype=np.int32)], 255)
    inter = float(np.sum((mask_a > 0) & (mask_b > 0)))
    union = float(np.sum((mask_a > 0) | (mask_b > 0)))
    return inter / union if union > 0 else 0.0


def mask_on_chair_overlap(p_poly, c_poly, c_bbox, h, w):
    p_mask = np.zeros((h, w), dtype=np.uint8)
    c_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(p_mask, [np.array(p_poly, dtype=np.int32)], 255)
    cv2.fillPoly(c_mask, [np.array(c_poly, dtype=np.int32)], 255)
    x1, y1, x2, y2 = c_bbox
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x1 >= x2 or y1 >= y2:
        return 0.0
    c_roi = c_mask[y1:y2, x1:x2]
    p_roi = p_mask[y1:y2, x1:x2]
    c_area = float(np.sum(c_roi > 0))
    if c_area <= 0:
        return 0.0
    return float(np.sum((p_roi > 0) & (c_roi > 0))) / c_area


# ---- Init detector ----
print(f"Model: {config.YOLO_MODEL_PATH}")
print(f"Chair conf: {config.YOLO_CHAIR_CONF}")
print(f"Person conf: {config.YOLO_PERSON_CONF}")
detector = PersonChairDetector(
    model_path=config.YOLO_MODEL_PATH,
    person_class_ids=config.PERSON_CLASS_IDS,
    chair_class_ids=config.CHAIR_CLASS_IDS,
    person_conf=config.YOLO_PERSON_CONF,
    chair_conf=config.YOLO_CHAIR_CONF,
)

# ---- Fetch and detect ----
print("\nFetching frame...")
frame = fetch()
h, w = frame.shape[:2]
print(f"Frame size: {w}x{h}")

print("\nRunning YOLO detection...")
t0 = time.time()
persons, chairs = detector.detect(frame)
dt = time.time() - t0
print(f"Detection took {dt:.2f}s")
print(f"  Raw chairs: {len(chairs)}")
print(f"  Raw persons: {len(persons)}")

# ---- Show all raw chair detections ----
print("\n=== RAW CHAIR DETECTIONS ===")
for i, c in enumerate(chairs):
    print(f"  Chair {i+1}: bbox={c.bbox} conf={c.conf:.3f} has_mask={'YES' if c.polygon else 'NO'}")

# ---- Check for duplicate chairs ----
print("\n=== CHAIR PAIR OVERLAPS (duplicate check) ===")
for i in range(len(chairs)):
    for j in range(i+1, len(chairs)):
        ov = iou(chairs[i].bbox, chairs[j].bbox)
        if chairs[i].polygon and chairs[j].polygon:
            m_ov = mask_iou(chairs[i].polygon, chairs[j].polygon, h, w)
        else:
            m_ov = 0.0
        if ov > 0.05 or m_ov > 0.05:
            print(f"  Chair {i+1} vs {j+1}: bbox_IoU={ov:.3f} mask_IoU={m_ov:.3f}")

# ---- Show all person detections ----
print(f"\n=== PERSON DETECTIONS ===")
for i, p in enumerate(persons):
    print(f"  Person {i+1}: bbox={p.bbox} conf={p.conf:.3f} has_mask={'YES' if p.polygon else 'NO'}")

# ---- Person-Chair overlap assignment ----
print(f"\n=== PERSON→CHAIR ASSIGNMENT ===")
MIN_OVERLAP = 0.08
pairs = []
for p_idx, p in enumerate(persons):
    for c_idx, c in enumerate(chairs):
        if p.polygon and c.polygon:
            ov = mask_on_chair_overlap(p.polygon, c.polygon, c.bbox, h, w)
            method = "MASK"
        elif p.polygon:
            # person mask vs chair bbox
            p_mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(p_mask, [np.array(p.polygon, dtype=np.int32)], 255)
            x1, y1, x2, y2 = c.bbox
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            c_area = max(1, (x2-x1)*(y2-y1))
            ov = float(np.sum(p_mask[y1:y2, x1:x2] > 0)) / c_area
            method = "MASK→BBOX"
        else:
            ix1 = max(c.bbox[0], p.bbox[0])
            iy1 = max(c.bbox[1], p.bbox[1])
            ix2 = min(c.bbox[2], p.bbox[2])
            iy2 = min(c.bbox[3], p.bbox[3])
            if ix1 < ix2 and iy1 < iy2:
                inter = (ix2-ix1)*(iy2-iy1)
                c_area = max(1, (c.bbox[2]-c.bbox[0])*(c.bbox[3]-c.bbox[1]))
                ov = inter / c_area
            else:
                ov = 0.0
            method = "BBOX"

        if ov >= MIN_OVERLAP:
            pairs.append((ov, p_idx, c_idx, method))
            print(f"  Person {p_idx+1} → Chair {c_idx+1}: overlap={ov:.3f} ({method})")

# Greedy exclusive assignment
pairs.sort(reverse=True)
used_persons, occupied = set(), set()
for ov, p_idx, c_idx, method in pairs:
    if p_idx in used_persons or c_idx in occupied:
        continue
    used_persons.add(p_idx)
    occupied.add(c_idx)
    print(f"  ✅ ASSIGNED Person {p_idx+1} → Chair {c_idx+1} (overlap={ov:.3f})")

print(f"\n  OCCUPIED: {len(occupied)}  EMPTY: {len(chairs)-len(occupied)}  TOTAL CHAIRS: {len(chairs)}")

# ---- Draw annotated image ----
out = frame.copy()

# Draw chair masks
for i, c in enumerate(chairs):
    color = (0, 200, 0) if i in occupied else (0, 165, 255)
    label = f"C{i+1} SEATED" if i in occupied else f"C{i+1} EMPTY"

    if c.polygon:
        overlay = out.copy()
        cv2.fillPoly(overlay, [np.array(c.polygon, dtype=np.int32)], color)
        cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)

    x1, y1, x2, y2 = c.bbox
    cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
    cv2.putText(out, label, (x1+2, max(10, y1-4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

# Draw person bboxes
for i, p in enumerate(persons):
    x1, y1, x2, y2 = p.bbox
    cv2.rectangle(out, (x1, y1), (x2, y2), (255, 200, 0), 1)
    if p.polygon:
        overlay = out.copy()
        cv2.fillPoly(overlay, [np.array(p.polygon, dtype=np.int32)], (255, 200, 0))
        cv2.addWeighted(overlay, 0.10, out, 0.90, 0, out)

cv2.imwrite(OUT_IMAGE, out)
print(f"\nSaved → {OUT_IMAGE}")

"""
Debug chair assignment: shows each seat, every person mask overlap score,
and which seat ends up occupied vs empty. Saves annotated image.
"""
import sys, os, json, time, cv2, numpy as np, requests
from pathlib import Path
from requests.auth import HTTPDigestAuth

sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from src.person_chair_detector import PersonChairDetector
from src.seated_tracker import SeatedTracker

CAMERA_URL = f"http://192.168.2.51/ISAPI/Streaming/channels/201/picture"
SEAT_MAP   = "logs/seat_map_201.json"
OUT_IMAGE  = "scratch/debug_chair_assignment.jpg"

DWELL_SECS = 1.0   # short dwell so test sees seated people immediately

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

def polygon_box_overlap(poly, box, frame_shape):
    mask = np.zeros(frame_shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [np.array(poly, dtype=np.int32)], 255)
    x1, y1, x2, y2 = box
    x1, x2 = max(0, x1), min(mask.shape[1], x2)
    y1, y2 = max(0, y1), min(mask.shape[0], y2)
    if x1 >= x2 or y1 >= y2:
        return 0.0
    chair_mask = mask[y1:y2, x1:x2]
    chair_area = max(1, (x2-x1)*(y2-y1))
    return float(np.sum(chair_mask > 0)) / chair_area

def seat_overlap_bbox(chair_box, p_box):
    ix1 = max(chair_box[0], p_box[0])
    iy1 = max(chair_box[1], p_box[1])
    ix2 = min(chair_box[2], p_box[2])
    iy2 = min(chair_box[3], p_box[3])
    if ix1 >= ix2 or iy1 >= iy2:
        return 0.0
    inter = (ix2-ix1)*(iy2-iy1)
    chair_area = max(1, (chair_box[2]-chair_box[0])*(chair_box[3]-chair_box[1]))
    return inter / chair_area

# ---- Load seat map ----
data = json.loads(Path(SEAT_MAP).read_text(encoding="utf-8"))
seats = [s["bbox"] for s in data["seats"]]
print(f"Loaded {len(seats)} seats from {SEAT_MAP}")

# ---- Print ALL pairwise overlaps to find duplicates ----
print("\n=== SEAT PAIR OVERLAPS (checking for duplicates) ===")
from src.occupancy import iou
for i, a in enumerate(seats):
    for j, b in enumerate(seats):
        if j <= i:
            continue
        iv = iou(a, b)
        w1,h1 = a[2]-a[0], a[3]-a[1]
        w2,h2 = b[2]-b[0], b[3]-b[1]
        cx1,cy1=(a[0]+a[2])/2,(a[1]+a[3])/2
        cx2,cy2=(b[0]+b[2])/2,(b[1]+b[3])/2
        dist = ((cx1-cx2)**2+(cy1-cy2)**2)**0.5
        max_diag = max((w1**2+h1**2)**.5,(w2**2+h2**2)**.5)
        inter_a = (max(0,min(a[2],b[2])-max(a[0],b[0])) *
                   max(0,min(a[3],b[3])-max(a[1],b[1])))
        a_area = max(1, w1*h1)
        b_area = max(1, w2*h2)
        ov_a = inter_a / a_area
        ov_b = inter_a / b_area
        if iv > 0.05 or ov_a > 0.20 or ov_b > 0.20 or dist < 0.40*max_diag:
            print(f"  Seat {i+1} vs {j+1}: IoU={iv:.3f}  ov_a={ov_a:.3f}  ov_b={ov_b:.3f}  dist/diag={dist/max_diag:.2f}")

# ---- Detect people with segmentation ----
print("\n=== DETECTING PEOPLE ===")
detector = PersonChairDetector(
    model_path=config.YOLO_MODEL_PATH,
    person_class_ids=config.PERSON_CLASS_IDS,
    chair_class_ids=config.CHAIR_CLASS_IDS,
    person_conf=config.YOLO_PERSON_CONF,
    chair_conf=config.YOLO_CHAIR_CONF,
)
tracker = SeatedTracker(dwell_seconds=DWELL_SECS, move_frac=config.SEATED_MOVE_FRAC)

frame = fetch()
persons1, _ = detector.detect(frame)
tracker.update(persons1, frame.shape[1])
print(f"Frame 1: {len(persons1)} persons detected")

time.sleep(DWELL_SECS + 0.5)

frame = fetch()
persons2, _ = detector.detect(frame)
seated_tracks = tracker.update(persons2, frame.shape[1])
print(f"Frame 2: {len(persons2)} persons detected, {len(seated_tracks)} seated")

# ---- Per-seat overlap analysis ----
print("\n=== SEAT ASSIGNMENT DETAIL ===")
MIN_OVERLAP = 0.10
pairs = []
for p_idx, track in enumerate(seated_tracks):
    for s_idx, seat_box in enumerate(seats):
        if track.polygon is not None:
            ov = polygon_box_overlap(track.polygon, seat_box, (frame.shape[0], frame.shape[1]))
            method = "MASK"
        else:
            ov = seat_overlap_bbox(seat_box, track.box)
            method = "BBOX"
        if ov >= MIN_OVERLAP:
            pairs.append((ov, p_idx, s_idx, method))
            print(f"  Person {p_idx+1} → Seat {s_idx+1}  overlap={ov:.3f} ({method})")

pairs.sort(reverse=True)
used_persons, occupied = set(), set()
for ov, p_idx, s_idx, method in pairs:
    if p_idx in used_persons or s_idx in occupied:
        continue
    used_persons.add(p_idx)
    occupied.add(s_idx)
    print(f"  ✅ ASSIGNED  Person {p_idx+1} → Seat {s_idx+1}  ({ov:.3f})")

print(f"\nOccupied: {len(occupied)}  Empty: {len(seats)-len(occupied)}")

# ---- Draw annotated image ----
out = frame.copy()

# Draw all seated person bboxes + masks
for t in seated_tracks:
    if t.polygon:
        overlay = out.copy()
        cv2.fillPoly(overlay, [np.array(t.polygon, dtype=np.int32)], (0, 200, 0))
        cv2.addWeighted(overlay, 0.25, out, 0.75, 0, out)
    x1,y1,x2,y2 = t.box
    cv2.rectangle(out, (x1,y1),(x2,y2),(0,200,0),2)

# Draw all seats
for s_idx, seat_box in enumerate(seats):
    x1,y1,x2,y2 = seat_box
    if s_idx in occupied:
        color = (0, 200, 0)
        label = f"S{s_idx+1} SEATED"
    else:
        color = (0, 165, 255)
        label = f"S{s_idx+1} EMPTY"
    overlay = out.copy()
    cv2.rectangle(overlay, (x1,y1),(x2,y2), color, -1)
    cv2.addWeighted(overlay, 0.20, out, 0.80, 0, out)
    cv2.rectangle(out, (x1,y1),(x2,y2), color, 2)
    cv2.putText(out, label, (x1+2, max(10, y1-4)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

cv2.imwrite(OUT_IMAGE, out)
print(f"\nSaved debug image → {OUT_IMAGE}")
print("Open it to see exactly which seats are detected and how they overlap with people.")

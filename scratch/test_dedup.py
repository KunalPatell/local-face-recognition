import json
from pathlib import Path

def _iou(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)

def _overlap_fraction(a, b):
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(min(area_a, area_b))

def should_merge_custom(a, b, iou_thresh=0.15, overlap_thresh=0.40, dist_coef=0.30):
    if _iou(a, b) >= iou_thresh:
        return True, "iou"
    if _overlap_fraction(a, b) >= overlap_thresh:
        return True, "overlap"
    
    # Center distance check
    w1, h1 = a[2] - a[0], a[3] - a[1]
    w2, h2 = b[2] - b[0], b[3] - b[1]
    cx1, cy1 = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    cx2, cy2 = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    dist = ((cx1 - cx2)**2 + (cy1 - cy2)**2)**0.5
    max_diag = max((w1**2 + h1**2)**0.5, (w2**2 + h2**2)**0.5)
    if dist <= dist_coef * max_diag:
        return True, f"dist({dist/max_diag:.2f})"
    return False, ""

def test_dedup():
    path = Path("logs/seat_map_201.json")
    if not path.exists():
        print("Seat map not found!")
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    seats = data["seats"]
    print(f"Loaded {len(seats)} seats.")
    
    # Try different configurations
    configs = [
        {"iou": 0.30, "overlap": 0.50, "dist": 0.0, "name": "Current Logic"},
        {"iou": 0.15, "overlap": 0.40, "dist": 0.28, "name": "Proposed Logic 1 (dist=0.28)"},
        {"iou": 0.12, "overlap": 0.35, "dist": 0.35, "name": "Proposed Logic 2 (dist=0.35)"},
        {"iou": 0.10, "overlap": 0.30, "dist": 0.45, "name": "Proposed Logic 3 (dist=0.45)"},
    ]
    
    for config in configs:
        print(f"\n--- Testing {config['name']} ---")
        clean_seats = []
        merges = []
        for s in seats:
            duplicate = False
            for existing in clean_seats:
                merge, reason = should_merge_custom(
                    s["bbox"], existing["bbox"],
                    iou_thresh=config["iou"],
                    overlap_thresh=config["overlap"],
                    dist_coef=config["dist"]
                )
                if merge:
                    merges.append(f"Merge {s['id']} into {existing['id']} via {reason}")
                    duplicate = True
                    break
            if not duplicate:
                clean_seats.append(s)
        print(f"Remaining seats: {len(clean_seats)}")
        print("Merges:")
        for m in merges:
            print("  ", m)

if __name__ == "__main__":
    test_dedup()

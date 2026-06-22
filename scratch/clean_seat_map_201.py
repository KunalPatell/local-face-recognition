import json
import os

SEAT_MAP_PATH = "logs/seat_map_201.json"

# The 11 verified true physical office chairs coordinates (in frame size 640x523)
# Note: we use 640x523 as the base coordinate space of the current logs/seat_map_201.json.
true_chairs = [
    # 6 True chairs from previous manual investigations
    {"bbox": [68, 181, 104, 263], "label": "far-left-corridor"},
    {"bbox": [130, 202, 189, 303], "label": "mid-left-row"},
    {"bbox": [278, 346, 355, 463], "label": "bottom-center-mesh"},
    {"bbox": [455, 264, 507, 366], "label": "right-row-middle"},
    {"bbox": [498, 305, 537, 367], "label": "right-row-front"},
    {"bbox": [366, 418, 466, 520], "label": "bottom-right-leather"}, # Match for bottom-right leather chair
    
    # 5 Occupied chairs verified in the current stream frame
    {"bbox": [495, 233, 575, 327], "label": "right-row-seated"},
    {"bbox": [238, 166, 282, 218], "label": "middle-row-seated-1"},
    {"bbox": [285, 143, 335, 190], "label": "middle-row-seated-2"},
    {"bbox": [315, 105, 350, 158], "label": "middle-row-seated-3"},
    {"bbox": [438, 142, 473, 200], "label": "middle-row-seated-4"}
]

def calculate_iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0

if not os.path.exists(SEAT_MAP_PATH):
    print(f"Error: {SEAT_MAP_PATH} not found.")
    exit(1)

with open(SEAT_MAP_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

original_seats = data.get("seats", [])
print(f"Original seat count: {len(original_seats)}")

cleaned_seats = []
for idx, target in enumerate(true_chairs):
    target_box = target["bbox"]
    best_match = None
    best_iou = 0.0
    
    for s in original_seats:
        iou_val = calculate_iou(target_box, s["bbox"])
        if iou_val > best_iou:
            best_iou = iou_val
            best_match = s
            
    # If we find a good match (IoU > 0.40), we preserve it (keeps polygon mask!)
    if best_match and best_iou > 0.40:
        print(f"Matched '{target['label']}' to existing ID {best_match['id']} (IoU={best_iou:.2f})")
        cleaned_seats.append({
            "id": idx + 1,
            "bbox": target_box,
            "polygon": best_match.get("polygon"),
            "label": target["label"],
            "assigned_to": best_match.get("assigned_to", "")
        })
    else:
        # Otherwise, add it manually
        print(f"No match for '{target['label']}'. Adding manually.")
        cleaned_seats.append({
            "id": idx + 1,
            "bbox": target_box,
            "polygon": None,
            "label": target["label"],
            "assigned_to": ""
        })

# Save the cleaned seat map back
data["seats"] = cleaned_seats
with open(SEAT_MAP_PATH, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2)

print(f"Cleaned seat map saved to {SEAT_MAP_PATH} containing {len(cleaned_seats)} chairs.")

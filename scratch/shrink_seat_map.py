"""
Shrink seat map bboxes from center by a given percentage to reduce visual overlap.
Keeps the same center position, just makes each box more compact.
"""
import json
import sys

SHRINK = 0.72  # Keep 72% of the size (shrink by 28%)
INPUT = "logs/seat_map_201.json"

with open(INPUT, "r") as f:
    seat_map = json.load(f)

print(f"Loaded {len(seat_map['seats'])} seats from {INPUT}")
print(f"Shrinking all bboxes to {int(SHRINK*100)}% of original size (keeping centers)...")

for seat in seat_map["seats"]:
    x1, y1, x2, y2 = seat["bbox"]
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = (x2 - x1) * SHRINK / 2.0
    h = (y2 - y1) * SHRINK / 2.0
    seat["bbox"] = [int(cx - w), int(cy - h), int(cx + w), int(cy + h)]

with open(INPUT, "w") as f:
    json.dump(seat_map, f, indent=2)

print("Done. Updated seat map saved.")
for seat in seat_map["seats"]:
    print(f"  Seat {seat['id']}: {seat['bbox']}")

import json
with open("logs/seat_map_201.json") as f:
    data = json.load(f)
for s in data["seats"]:
    print(f"ID: {s['id']}, bbox: {s['bbox']}")

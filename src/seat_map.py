"""Fixed seat-map storage.

A seat map is the set of chair boxes for a fixed camera, captured once by
scripts/calibrate_seats.py. Because assigned chairs do not move, using this map
is more reliable than detecting chairs every frame.

JSON schema:
    {
      "source": "201",
      "frame_size": [width, height],
      "seats": [
        {"id": 1, "bbox": [x1, y1, x2, y2], "label": "", "assigned_to": ""},
        ...
      ]
    }

``label`` / ``assigned_to`` are optional and hand-editable (e.g. name the desk or
the employee assigned to it).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


def camera_key(source: str | int) -> str:
    """Stable per-camera key. Matches the runtime logic in _make_chair_monitor:
    a bare channel number, or the channel id parsed from a .../channels/<id>/...
    URL, else a sanitized slug."""
    raw = str(source)
    if raw.isdigit():
        return raw
    m = re.search(r"/channels/(\d+)", raw, re.IGNORECASE)
    if m:
        return m.group(1)
    return (re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_")[:48]) or "cam"


def path_for(source: str | int, base: str = "logs/seat_map.json") -> str:
    """Per-camera seat-map path, e.g. logs/seat_map_201.json. Calibration and
    runtime resolve the same key so each camera keeps its own chairs."""
    p = Path(base)
    return str(p.with_name(f"{p.stem}_{camera_key(source)}{p.suffix}"))


def save_seat_map(
    path: str | Path,
    boxes: list[list[int]],
    source: str | int = "",
    frame_size: tuple[int, int] | None = None,
) -> None:
    """Write chair boxes to a seat-map JSON file."""
    seats = [
        {"id": i + 1, "bbox": [int(v) for v in box], "label": "", "assigned_to": ""}
        for i, box in enumerate(boxes)
    ]
    data: dict[str, Any] = {
        "source": str(source),
        "frame_size": list(frame_size) if frame_size else None,
        "seats": seats,
    }
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_seat_map(path: str | Path) -> list[dict[str, Any]]:
    """Load seats from a seat-map JSON file, or [] if missing/invalid."""
    p = Path(path)
    if not p.exists():
        return []
    try:
        with p.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return []
    seats = data.get("seats") if isinstance(data, dict) else None
    if not isinstance(seats, list):
        return []
    out: list[dict[str, Any]] = []
    for s in seats:
        bbox = s.get("bbox") if isinstance(s, dict) else None
        if isinstance(bbox, list) and len(bbox) == 4:
            # Include polygon if present — enables mask-vs-mask overlap in chair_monitor.
            polygon = s.get("polygon") or None
            if isinstance(polygon, list) and len(polygon) >= 3:
                # Ensure all points are [int, int] pairs
                polygon = [
                    [int(pt[0]), int(pt[1])]
                    for pt in polygon
                    if isinstance(pt, (list, tuple)) and len(pt) == 2
                ]
            else:
                polygon = None
            out.append(
                {
                    "id": s.get("id"),
                    "bbox": [int(v) for v in bbox],
                    "polygon": polygon,
                    "label": s.get("label", ""),
                    "assigned_to": s.get("assigned_to", ""),
                }
            )
    return out


def seat_boxes(seats: list[dict[str, Any]]) -> list[list[int]]:
    """Extract just the bounding boxes from loaded seats."""
    return [s["bbox"] for s in seats]

"""Seeded, auto-learning seat map.

Chair auto-detection is unreliable on this dim fisheye camera (every YOLO model,
segmentation, tiling and enhancement caps at ~5 of ~15 chairs). PEOPLE, however,
detect reliably — and people sit ON chairs. So:

  - SEED the map with the few chairs YOLO *can* see on an empty room.
  - LEARN the rest: when a person sits (stationary), the lower part of their body
    marks a chair. That seat is added to the map and persists.

Result: every chair that is ever used becomes an accurate seat (from the reliable
person signal), plus the seed chairs are shown from the start.

  - person on a seat -> SEATED
  - seat with nobody  -> EMPTY
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

# A seat box derives from a seated person's LOWER body (hips/seat), where the
# chair actually is — not the whole tall person box.
SEAT_BODY_TOP_FRAC = 0.55
SEAT_SHRINK_X = 0.15

SEAT_MERGE_IOU = 0.30          # two seats this close are the same chair
SEAT_CONFIRM_HITS = 3          # confirm a candidate this many times before it's a seat
MIN_SEAT_PERSON_W = 45         # ignore tiny/far person detections as seat sources
MIN_SEAT_PERSON_H = 90
CAND_TTL = 30.0                # drop unconfirmed candidates after this many seconds


def _iou(a: list[int], b: list[int]) -> float:
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(area_a + area_b - inter)


def _overlap_fraction(a: list[int], b: list[int]) -> float:
    """Return the fraction of the smaller box's area covered by the overlap."""
    ix1 = max(a[0], b[0]); iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2]); iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1); ih = max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    smaller_area = min(area_a, area_b)
    return inter / float(smaller_area)


def _should_merge(a: list[int], b: list[int]) -> bool:
    """Decide whether box a and box b represent the same physical chair."""
    if _iou(a, b) >= 0.15 or _overlap_fraction(a, b) >= 0.40 or _overlap_fraction(b, a) >= 0.40:
        return True
    
    # Check center distance relative to bbox diagonal
    w1, h1 = a[2] - a[0], a[3] - a[1]
    w2, h2 = b[2] - b[0], b[3] - b[1]
    cx1, cy1 = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    cx2, cy2 = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    dist = ((cx1 - cx2)**2 + (cy1 - cy2)**2)**0.5
    max_diag = max((w1**2 + h1**2)**0.5, (w2**2 + h2**2)**0.5)
    return dist <= 0.32 * max_diag


def seat_box_from_person(p_box: list[int]) -> list[int]:
    """Derive a chair box from a seated person's body box (lower-body region)."""
    x1, y1, x2, y2 = p_box
    h = y2 - y1
    w = x2 - x1
    top = y1 + int(h * SEAT_BODY_TOP_FRAC)
    dx = int(w * SEAT_SHRINK_X)
    return [x1 + dx, top, x2 - dx, y2]


class LearnedSeats:
    """Seeded seat map that grows from where people actually sit; persisted."""

    def __init__(self, path: str | Path, frame_size: tuple[int, int] | None = None) -> None:
        self.path = Path(path)
        self.frame_size = frame_size
        self.seats: list[dict[str, Any]] = []      # {"id","bbox","hits","seed"?}
        self._cand: list[dict[str, Any]] = []       # {"bbox","hits","last_seen"}
        self._next_id = 1
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return
        
        raw_seats = []
        for s in data.get("seats", []):
            bbox = s.get("bbox")
            if isinstance(bbox, list) and len(bbox) == 4:
                sid = int(s.get("id", self._next_id))
                raw_seats.append({"id": sid, "bbox": [int(v) for v in bbox],
                                   "hits": int(s.get("hits", SEAT_CONFIRM_HITS)),
                                   "seed": bool(s.get("seed", False))})
                self._next_id = max(self._next_id, sid + 1)
        
        # Deduplicate seats upon loading
        clean_seats = []
        merged_any = False
        for s in raw_seats:
            duplicate = False
            for existing in clean_seats:
                if _should_merge(s["bbox"], existing["bbox"]):
                    # Keep the seed seat or the one with higher hits
                    if s["seed"] and not existing["seed"]:
                        existing["bbox"] = s["bbox"]
                        existing["seed"] = True
                    existing["hits"] = max(existing["hits"], s["hits"])
                    duplicate = True
                    merged_any = True
                    break
            if not duplicate:
                clean_seats.append(s)
        
        self.seats = clean_seats
        
        # Re-index clean_seats consecutively from 1 to N
        ids_changed = False
        for idx, s in enumerate(self.seats, 1):
            if s["id"] != idx:
                s["id"] = idx
                ids_changed = True
        self._next_id = len(self.seats) + 1

        if self.seats:
            n_seed = sum(1 for s in self.seats if s.get("seed"))
            print(f"seat map: {len(self.seats)} seats loaded "
                  f"({n_seed} seed, {len(self.seats)-n_seed} learned) from {self.path}",
                  flush=True)
                  
        if merged_any or ids_changed:
            print(f"Deduplicated/re-indexed seat map: saving {len(self.seats)} seats back to {self.path}...", flush=True)
            self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        data = {"frame_size": list(self.frame_size) if self.frame_size else None,
                "seats": self.seats}
        self.path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def learn(self, seated_boxes: list[list[int]]) -> bool:
        """Feed this tick's SEATED person boxes; grow the map. True if a seat added."""
        now = time.time()
        added = False
        for p_box in seated_boxes:
            if (p_box[2] - p_box[0]) < MIN_SEAT_PERSON_W or (p_box[3] - p_box[1]) < MIN_SEAT_PERSON_H:
                continue
            sb = seat_box_from_person(p_box)
            if any(_should_merge(sb, s["bbox"]) for s in self.seats):
                continue  # already a known seat here
            matched = next((c for c in self._cand if _should_merge(sb, c["bbox"])), None)
            if matched is None:
                self._cand.append({"bbox": sb, "hits": 1, "last_seen": now})
            else:
                matched["hits"] += 1
                matched["last_seen"] = now
                matched["bbox"] = [(a + b) // 2 for a, b in zip(matched["bbox"], sb)]
                if matched["hits"] >= SEAT_CONFIRM_HITS:
                    self.seats.append({"id": self._next_id, "bbox": matched["bbox"],
                                       "hits": matched["hits"], "seed": False})
                    self._next_id += 1
                    self._cand.remove(matched)
                    added = True
        self._cand = [c for c in self._cand if now - c["last_seen"] <= CAND_TTL]
        if added:
            self.save()
        return added

    def boxes(self) -> list[list[int]]:
        return [s["bbox"] for s in self.seats]

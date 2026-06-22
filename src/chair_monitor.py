"""Chair-occupancy orchestrator — CHAIR-FIRST approach.

Workflow:
  1. Detect CHAIRS with YOLO (class 56) segmentation — this is ground truth.
  2. Deduplicate chairs so one physical chair = one detection.
  3. Detect PERSONS with YOLO (class 0) segmentation.
  4. Check which chairs have a person's mask overlapping → OCCUPIED.
  5. One person = one chair only (exclusive greedy assignment).
  6. Remaining chairs → EMPTY.

Designed to fail soft: if ultralytics/the model is unavailable, ``available`` is
False and ``process()`` returns the face results untouched.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import cv2
import numpy as np

from enum import Enum

class SeatStatus(Enum):
    EMPTY = "Empty"
    OCCUPIED = "Occupied"
    ON_HOLD = "On Hold"

from src.absence_monitor import AbsenceMonitor
from src.occupancy import iou, match_face_to_person, occupancy_score

STATUS_ON_CHAIR = "On Chair"
STATUS_OFF_CHAIR = "Not On Chair"

try:
    from config import CHAIR_MEMORY_SECONDS
except ImportError:
    CHAIR_MEMORY_SECONDS = 90.0

try:
    from config import CHAIR_MERGE_IOU
except ImportError:
    CHAIR_MERGE_IOU = 0.30

try:
    from config import CHAIR_MIN_HITS
except ImportError:
    CHAIR_MIN_HITS = 1

# Chair-occupancy overlap thresholds (overrideable in config.py).
# PERSON_CHAIR_MASK_MIN_OVERLAP: min fraction of the CHAIR that the person must cover.
# PERSON_CHAIR_PERSON_FRACTION: min fraction of the PERSON that must be inside the chair.
# Both gates must pass for a chair to count as occupied. This dual-gate prevents a person
# standing nearby (but not on) a small chair from falsely triggering it.
try:
    from config import PERSON_CHAIR_MASK_MIN_OVERLAP
except ImportError:
    PERSON_CHAIR_MASK_MIN_OVERLAP = 0.15

try:
    from config import PERSON_CHAIR_PERSON_FRACTION
except ImportError:
    PERSON_CHAIR_PERSON_FRACTION = 0.10

try:
    from config import (
        HIGH_CONF_PERSON_THRESHOLD,
        HIGH_CONF_CHAIR_OVERLAP,
        HIGH_CONF_PERSON_OVERLAP,
    )
except ImportError:
    HIGH_CONF_PERSON_THRESHOLD = 0.70
    HIGH_CONF_CHAIR_OVERLAP    = 0.05
    HIGH_CONF_PERSON_OVERLAP   = 0.05


class ChairMonitor:
    """Detect chairs first, then check which are occupied by a person."""

    def __init__(
        self,
        model_path: str,
        person_class_ids,
        chair_class_ids,
        person_conf: float,
        chair_conf: float,
        iou_threshold: float,
        center_dist_ratio: float,
        horizontal_overlap: float,
        face_in_person_ratio: float,
        absence_threshold_seconds: float,
        absence_log_path: str,
        absence_screenshot_dir: str,
        enable_absence_screenshots: bool = True,
        use_seat_map: bool = False,
        seat_map_path: str = "",
        exclude_regions: list[list[int]] | None = None,
        validate_with_reference_seats: bool = False,
    ) -> None:
        self.exclude_regions = exclude_regions or []
        self.iou_threshold = iou_threshold
        self.center_dist_ratio = center_dist_ratio
        self.horizontal_overlap = horizontal_overlap
        self.face_in_person_ratio = face_in_person_ratio

        self.detector = None
        self.available = False
        self.detection_lock = threading.Lock()

        # Latest detections, cached for the overlay between detection frames.
        self.latest_persons: list[list[int]] = []
        self.latest_chairs: list[list[int]] = []
        self.latest_empty_chairs: list[list[int]] = []
        self.latest_occupied_chairs: list[list[int]] = []
        self.latest_on_hold_chairs: list[list[int]] = []
        self.latest_chair_polygons: list[list[list[int]]] = []
        self.latest_seated: list[list[int]] = []  # person boxes that are on a chair
        self.latest_person_polygons: list[list[list[int]]] = []
        self._status_by_name: dict[str, str] = {}
        # Confidence scores — parallel lists matching latest_*_chairs and latest_persons.
        # Format: list of float, index-aligned with the bbox lists above.
        self.latest_empty_chairs_conf: list[float] = []
        self.latest_occupied_chairs_conf: list[float] = []
        self.latest_on_hold_chairs_conf: list[float] = []
        self.latest_persons_conf: list[float] = []

        # Chair memory: persists chair detections across frames so that a
        # chair briefly occluded (e.g. person walking past) doesn't vanish.
        # Each entry: {"bbox", "polygon", "conf", "last_seen", "hits"}
        self._chair_memory: list[dict[str, Any]] = []

        try:
            from config import (
                ENABLE_BELONGINGS_DETECTION,
                STATE_TRANSITION_THRESHOLD,
                MIN_CHAIR_ASPECT_RATIO,
                CHAIR_CONTAINMENT_THRESHOLD,
                CHAIR_ROW_DIFFERENCE_THRESHOLD,
            )
        except ImportError:
            ENABLE_BELONGINGS_DETECTION = True
            STATE_TRANSITION_THRESHOLD = 3
            MIN_CHAIR_ASPECT_RATIO = 0.18
            CHAIR_CONTAINMENT_THRESHOLD = 0.35
            CHAIR_ROW_DIFFERENCE_THRESHOLD = 0.30

        self.enable_belongings_detection = ENABLE_BELONGINGS_DETECTION
        self.state_transition_threshold = STATE_TRANSITION_THRESHOLD
        self.chair_min_aspect_ratio = MIN_CHAIR_ASPECT_RATIO
        self.chair_containment_threshold = CHAIR_CONTAINMENT_THRESHOLD
        self.chair_row_difference_threshold = CHAIR_ROW_DIFFERENCE_THRESHOLD

        # Resolve camera-specific thresholds
        self.channel_id = None
        if seat_map_path:
            import re
            match = re.search(r'seat_map_(\d+)\.json', seat_map_path)
            if match:
                self.channel_id = match.group(1)
            elif "801" in seat_map_path:
                self.channel_id = "801"

        self.chair_merge_iou = CHAIR_MERGE_IOU
        self.chair_containment_threshold = CHAIR_CONTAINMENT_THRESHOLD
        self.chair_nested_threshold = 0.15

        # SeatedTracker placeholder — kept so live_camera.py can reference
        # seated_tracker.tracks without crashing.
        self.seated_tracker = _DummyTracker()

        try:
            from src.person_chair_detector import PersonChairDetector

            self.detector = PersonChairDetector(
                model_path=model_path,
                person_class_ids=person_class_ids,
                chair_class_ids=chair_class_ids,
                person_conf=person_conf,
                chair_conf=chair_conf,
            )
            self.detector.nested_threshold = self.chair_nested_threshold
            self.available = True
            print(f"chair monitoring enabled (YOLO model: {model_path})", flush=True)
        except Exception as exc:
            print(
                "chair monitoring disabled "
                f"(could not load YOLO detector: {exc}). "
                "Install 'ultralytics' to enable it.",
                flush=True,
            )
            self.detector = None
            self.available = False

        self.absence = AbsenceMonitor(
            threshold_seconds=absence_threshold_seconds,
            log_path=absence_log_path,
            screenshot_dir=absence_screenshot_dir,
            enable_screenshots=enable_absence_screenshots,
        )

        self.use_seat_map = use_seat_map
        self.seat_map_path = seat_map_path
        if self.use_seat_map and self.seat_map_path:
            try:
                from src.seat_map import load_seat_map
                loaded_seats = load_seat_map(self.seat_map_path)
                if not loaded_seats:
                    print(f"[ChairMonitor] Warning: Seat map file '{self.seat_map_path}' is empty or missing. Falling back to live chair detection.", flush=True)
                    self.use_seat_map = False
                else:
                    for s in loaded_seats:
                        # Load the polygon from the seat map if available — this
                        # enables accurate mask-vs-mask overlap instead of bbox math.
                        polygon = s.get("polygon") or None
                        self._chair_memory.append({
                            "bbox": s["bbox"],
                            "polygon": polygon,
                            "conf": 1.0,
                            "last_seen": time.time(),
                            "hits": CHAIR_MIN_HITS,
                            "is_static": True
                        })
                    print(f"Loaded {len(loaded_seats)} static chairs from seat map {self.seat_map_path}", flush=True)
            except Exception as e:
                print(f"[ChairMonitor] Failed to load seat map: {e}. Falling back to live chair detection.", flush=True)
                self.use_seat_map = False



    # ------------------------------------------------------------------
    # Core: Chair-first detection
    # ------------------------------------------------------------------

    def _is_different_row(self, boxA: list[int], boxB: list[int]) -> bool:
        """Return True if two chair bounding boxes are in different rows (bottom coordinate check)."""
        bottomA = boxA[3]
        bottomB = boxB[3]
        hA = boxA[3] - boxA[1]
        hB = boxB[3] - boxB[1]
        min_h = min(hA, hB)
        if min_h <= 0:
            return False
        # If the bottoms differ by more than row difference threshold of the minimum height, they belong to different rows
        return abs(bottomA - bottomB) > self.chair_row_difference_threshold * min_h

    def _get_table_roi(self, bbox: list[int], frame_shape: tuple[int, ...]) -> list[int]:
        """Project a table ROI directly above the chair box."""
        x1, y1, x2, y2 = bbox
        cw = x2 - x1
        ch = y2 - y1
        tx1 = max(0, x1)
        ty1 = max(0, int(y1 - 0.60 * ch))
        tx2 = min(frame_shape[1], x2)
        ty2 = min(frame_shape[0], y1)
        return [tx1, ty1, tx2, ty2]

    def process_detection(self, frame: np.ndarray) -> None:
        """Detect chairs → detect persons → assign occupancy.

        Step 1: YOLO detects chairs (class 56) with segmentation masks.
        Step 2: Deduplicate chairs (one physical chair = one detection).
        Step 3: YOLO detects persons (class 0) with segmentation masks.
                (Both come from the same predict() call.)
        Step 4: For each chair, compute mask overlap with each person.
        Step 5: Exclusive greedy assignment (one person → one chair).
        Step 6: Update state machine for each chair (smoothing and belongings tracking).
        Step 7: Separate occupied, on-hold, and empty chairs.
        """
        # --- Step 1 + 3: Single YOLO pass detects both persons and chairs ---
        persons, chairs = self.detector.detect(frame)

        # Filter out chairs/persons NOT in the selected inclusion regions (keep only those whose center is inside)
        if self.exclude_regions:
            filtered_chairs = []
            for c in chairs:
                cx = (c.bbox[0] + c.bbox[2]) / 2.0
                cy = (c.bbox[1] + c.bbox[3]) / 2.0
                keep = False
                for excl in self.exclude_regions:
                    if len(excl) == 4 and not isinstance(excl[0], list):
                        x1, y1, x2, y2 = excl
                        if x1 <= cx <= x2 and y1 <= cy <= y2:
                            keep = True
                            break
                    else:
                        pts = np.array(excl, dtype=np.int32)
                        if cv2.pointPolygonTest(pts, (float(cx), float(cy)), False) >= 0:
                            keep = True
                            break
                if keep:
                    filtered_chairs.append(c)
            chairs = filtered_chairs

            filtered_persons = []
            for p in persons:
                cx = (p.bbox[0] + p.bbox[2]) / 2.0
                cy = (p.bbox[1] + p.bbox[3]) / 2.0
                keep = False
                for excl in self.exclude_regions:
                    if len(excl) == 4 and not isinstance(excl[0], list):
                        x1, y1, x2, y2 = excl
                        if x1 <= cx <= x2 and y1 <= cy <= y2:
                            keep = True
                            break
                    else:
                        pts = np.array(excl, dtype=np.int32)
                        if cv2.pointPolygonTest(pts, (float(cx), float(cy)), False) >= 0:
                            keep = True
                            break
                if keep:
                    filtered_persons.append(p)
            persons = filtered_persons

        # --- Step 2: Deduplicate chairs ---
        # Accumulate into memory (persists across frames) then deduplicate.
        unique_chairs = self._accumulate_and_deduplicate_chairs(chairs, frame)

        # --- Step 4 + 5: Assign persons to chairs via mask overlap ---
        occupied_idx, person_on_chair, person_conf_for_chair = self._assign_persons_to_chairs(
            persons, unique_chairs, frame.shape
        )

        # --- Step 6 & 7: Classify chairs as occupied or empty ---
        # A chair is SEATED right now if a person overlaps it THIS frame (occupied_idx).
        # We do NOT wait for a state machine counter — immediate update.
        # The state machine only debounces the EMPTY transition (prevents flickering when
        # someone briefly stands up). Once SEATED, a chair stays SEATED until the person
        # has been absent for STATE_TRANSITION_THRESHOLD consecutive frames.
        now = time.time()
        for i, chair_entry in enumerate(unique_chairs):
            person_present = (i in occupied_idx)
            p_counter = chair_entry.get("person_counter", 0)

            if person_present:
                chair_entry["last_seen"] = now
                chair_entry["status"] = SeatStatus.OCCUPIED  # Instantly flip to OCCUPIED
                chair_entry["person_counter"] = self.state_transition_threshold  # Reset counter
            else:
                if p_counter > 0:
                    p_counter -= 1
                if p_counter == 0:
                    chair_entry["status"] = SeatStatus.EMPTY
                chair_entry["person_counter"] = p_counter

        occupied_chairs = []
        occupied_confs = []
        empty_chairs = []
        empty_confs = []
        all_chair_boxes = []
        all_chair_polys = []

        for i, chair_entry in enumerate(unique_chairs):
            c_box = chair_entry["bbox"]
            all_chair_boxes.append(c_box)
            if chair_entry.get("polygon"):
                all_chair_polys.append(chair_entry["polygon"])

            status = chair_entry.get("status", SeatStatus.EMPTY)
            if status == SeatStatus.OCCUPIED:
                occupied_chairs.append(c_box)
                occupied_confs.append(person_conf_for_chair.get(i, 0.0))
            else:
                empty_chairs.append(c_box)
                empty_confs.append(float(chair_entry.get("conf", 0.0)))

        # Publish results
        with self.detection_lock:
            self.latest_persons = [p.bbox for p in persons]
            self.latest_persons_conf = [float(p.conf) for p in persons]
            self.latest_seated = [persons[pi].bbox for pi in person_on_chair]
            self.latest_occupied_chairs = occupied_chairs
            self.latest_occupied_chairs_conf = occupied_confs
            self.latest_empty_chairs = empty_chairs
            self.latest_empty_chairs_conf = empty_confs
            self.latest_on_hold_chairs = []   # on-hold state removed — always empty
            self.latest_on_hold_chairs_conf = []
            self.latest_chairs = all_chair_boxes
            self.latest_chair_polygons = all_chair_polys
            self.latest_person_polygons = [p.polygon for p in persons if p.polygon is not None]

    # ------------------------------------------------------------------
    # Chair deduplication with memory
    # ------------------------------------------------------------------

    def _accumulate_and_deduplicate_chairs(
        self, detected_chairs: list[Any], frame: np.ndarray
    ) -> list[dict[str, Any]]:
        """Merge this frame's chair detections into persistent memory.

        Returns a deduplicated list of chair entries, each with:
        {"bbox": [...], "polygon": [...] or None, "conf": float, "status": SeatStatus, ...}
        """
        now = time.time()
        h, w = frame.shape[:2]

        # --- Merge new detections into memory ---
        for c in detected_chairs:
            bbox = list(c.bbox)
            conf = float(c.conf)
            poly = c.polygon

            # Extra aspect ratio filter check as a secondary defense
            cw = bbox[2] - bbox[0]
            ch = bbox[3] - bbox[1]
            aspect = cw / max(1, ch)
            if aspect < self.chair_min_aspect_ratio:
                continue

            best_i = -1
            best_score = 0.0

            for i, mem in enumerate(self._chair_memory):
                # Check bbox IoU first
                ov = iou(bbox, mem["bbox"])

                # Row check to prevent merging front/back row chairs (only if overlap is low)
                if ov < 0.20 and self._is_different_row(bbox, mem["bbox"]):
                    continue
                # Only use containment for duplicate/nested box detection
                contain1 = self._box_overlap_fraction(bbox, mem["bbox"])
                contain2 = self._box_overlap_fraction(mem["bbox"], bbox)
                max_contain = max(contain1, contain2)
                
                score = ov
                if max_contain >= self.chair_containment_threshold:
                    score = max(score, max_contain)

                # If masks are available, use mask IoU for higher accuracy
                if poly is not None and mem.get("polygon") is not None:
                    mask_ov = self._mask_iou(poly, mem["polygon"], (h, w))
                    score = max(score, mask_ov)

                if score > best_score:
                    best_score = score
                    best_i = i

            merge_threshold = self.chair_merge_iou  # Use configured merge threshold (prevent row merge)

            if best_i >= 0 and best_score >= merge_threshold:
                mem = self._chair_memory[best_i]
                mem["last_seen"] = now
                mem["hits"] += 1
                # Attach polygon mask if detected
                if poly is not None:
                    mem["polygon"] = poly
                # Update bbox and confidence if not static
                if not mem.get("is_static"):
                    if conf >= mem["conf"]:
                        mem["bbox"] = bbox
                        mem["conf"] = conf
            else:
                # Do not dynamically add new chairs if we are strictly using the seat map
                if not self.use_seat_map:
                    self._chair_memory.append({
                        "bbox": bbox,
                        "polygon": poly,
                        "conf": conf,
                        "last_seen": now,
                        "hits": 1,
                        "status": SeatStatus.EMPTY,
                        "person_counter": 0,
                        "object_counter": 0,
                        "bg_subtractor": None,
                    })

        # --- Consolidate: merge any overlapping entries in memory ---
        consolidated: list[dict[str, Any]] = []
        for mem in self._chair_memory:
            merged = False
            for existing in consolidated:
                # Do not merge two static pre-calibrated seats
                if mem.get("is_static") and existing.get("is_static"):
                    continue

                ov = iou(mem["bbox"], existing["bbox"])

                # Row check to prevent merging different rows (only if overlap is low)
                if ov < 0.20 and self._is_different_row(mem["bbox"], existing["bbox"]):
                    continue

                # Only use containment for duplicate/nested box detection
                contain1 = self._box_overlap_fraction(mem["bbox"], existing["bbox"])
                contain2 = self._box_overlap_fraction(existing["bbox"], mem["bbox"])
                max_contain = max(contain1, contain2)
                
                score = ov
                if max_contain >= self.chair_containment_threshold:
                    score = max(score, max_contain)

                if mem.get("polygon") and existing.get("polygon"):
                    mask_ov = self._mask_iou(
                        mem["polygon"], existing["polygon"],
                        (h, w)
                    )
                    score = max(score, mask_ov)

                if score >= self.chair_merge_iou:
                    existing["last_seen"] = max(existing["last_seen"], mem["last_seen"])
                    existing["hits"] = max(existing["hits"], mem["hits"])
                    if mem.get("is_static") or existing.get("is_static"):
                        existing["is_static"] = True
                    if mem.get("polygon") and not existing.get("polygon"):
                        existing["polygon"] = mem["polygon"]
                    if mem["conf"] > existing["conf"]:
                        existing["bbox"] = mem["bbox"]
                        existing["polygon"] = mem["polygon"] or existing.get("polygon")
                        existing["conf"] = mem["conf"]
                    
                    # Propagate occupancy and other state variables
                    if mem.get("person_counter", 0) > existing.get("person_counter", 0):
                        existing["person_counter"] = mem["person_counter"]
                        existing["status"] = mem.get("status", SeatStatus.EMPTY)
                        existing["object_counter"] = mem.get("object_counter", 0)
                        existing["bg_subtractor"] = mem.get("bg_subtractor")
                    
                    merged = True
                    break
            if not merged:
                # Ensure keys are initialized if missing (e.g. static seats loaded from maps)
                if "status" not in mem:
                    mem["status"] = SeatStatus.EMPTY
                if "person_counter" not in mem:
                    mem["person_counter"] = 0
                if "object_counter" not in mem:
                    mem["object_counter"] = 0
                if "bg_subtractor" not in mem:
                    mem["bg_subtractor"] = None
                consolidated.append(mem)

        # Drop stale chairs (never drop static ones)
        self._chair_memory = [
            m for m in consolidated
            if m.get("is_static") or (now - m["last_seen"] <= CHAIR_MEMORY_SECONDS)
        ]

        # Only confirmed chairs (seen enough times) count
        return [
            m for m in self._chair_memory
            if m["hits"] >= CHAIR_MIN_HITS
        ]

    # ------------------------------------------------------------------
    # Person → Chair assignment via mask overlap
    # ------------------------------------------------------------------

    def _assign_persons_to_chairs(
        self,
        persons: list[Any],
        chairs: list[dict[str, Any]],
        frame_shape: tuple[int, ...],
    ) -> tuple[set[int], set[int], dict[int, float]]:
        """Assign each person to at most one chair using simple overlap and distance.

        Seated if person's segment mask overlaps the chair, or if their boxes overlap.
        Proximity guard restricts matching to nearby objects.

        Returns:
            occupied_idx: set of chair indices that are occupied
            person_on_chair: set of person indices that are sitting
            person_conf_for_chair: dict mapping chair_idx -> matched person conf
        """
        h, w = frame_shape[:2]
        pairs: list[tuple[float, int, int, float]] = []  # (score, p_idx, c_idx, p_conf)

        for p_idx, person in enumerate(persons):
            p_conf = float(person.conf)
            px1, py1, px2, py2 = person.bbox
            pcx = (px1 + px2) / 2.0
            pcy = (py1 + py2) / 2.0

            for c_idx, chair in enumerate(chairs):
                cx1, cy1, cx2, cy2 = chair["bbox"]
                ccx = (cx1 + cx2) / 2.0
                ccy = (cy1 + cy2) / 2.0

                # Compute Euclidean distance between person center and chair center
                dist = ((pcx - ccx) ** 2 + (pcy - ccy) ** 2) ** 0.5
                chair_diag = ((cx2 - cx1) ** 2 + (cy2 - cy1) ** 2) ** 0.5
                
                # Proximity guard: skip if too far
                if dist > max(chair_diag * 1.5, 120.0):
                    continue

                # Compute mask overlap fractions
                chair_frac, person_frac = self._person_chair_overlap_dual(
                    person, chair, (h, w)
                )

                # Compute bounding box IoU
                box_iou = iou(person.bbox, chair["bbox"])

                # Seated if there is mask overlap OR box IoU overlap
                if chair_frac >= 0.01 or person_frac >= 0.005 or box_iou >= 0.05:
                    # Score represents confidence/overlap mixture
                    score = max(chair_frac, box_iou)
                    pairs.append((score, p_idx, c_idx, p_conf))

        # Greedy exclusive assignment: highest overlap score first.
        pairs.sort(reverse=True)
        used_persons: set[int] = set()
        occupied_chairs: set[int] = set()
        person_on_chair: set[int] = set()
        person_conf_for_chair: dict[int, float] = {}  # chair_idx -> person conf

        for score, p_idx, c_idx, p_conf in pairs:
            if p_idx in used_persons or c_idx in occupied_chairs:
                continue
            used_persons.add(p_idx)
            occupied_chairs.add(c_idx)
            person_on_chair.add(p_idx)
            person_conf_for_chair[c_idx] = p_conf

        return occupied_chairs, person_on_chair, person_conf_for_chair
    def _person_chair_overlap_dual(
        self, person: Any, chair: dict[str, Any] | Any, frame_hw: tuple[int, int]
    ) -> tuple[float, float]:
        """Return (chair_fraction, person_fraction) of the overlap.

        chair_fraction = intersection_pixels / chair_area
        person_fraction = intersection_pixels / person_area

        Uses segmentation masks when both are available (most accurate).
        Falls back to bounding box overlap.
        """
        h, w = frame_hw
        
        # Resolve fields depending on whether chair is a dict or a Detection object
        if isinstance(chair, dict):
            c_poly = chair.get("polygon")
            c_bbox = chair["bbox"]
        else:
            c_poly = getattr(chair, "polygon", None)
            c_bbox = getattr(chair, "bbox", None)

        p_poly = getattr(person, "polygon", None) if not isinstance(person, dict) else person.get("polygon")
        p_bbox = getattr(person, "bbox", None) if not isinstance(person, dict) else person.get("bbox")

        # Best case: both have masks — pixel-level overlap
        if p_poly is not None and c_poly is not None:
            return self._mask_overlap_dual(p_poly, c_poly, c_bbox, (h, w))

        # Person has mask, chair only has bbox
        if p_poly is not None and c_bbox is not None:
            return self._polygon_box_overlap_dual(p_poly, c_bbox, p_bbox, (h, w))

        # Fallback: pure bbox overlap
        if c_bbox is not None and p_bbox is not None:
            return self._seat_overlap_dual(c_bbox, p_bbox)
            
        return 0.0, 0.0

    def _mask_on_box_overlap(
        self,
        person_poly: list[list[int]],
        chair_poly: list[list[int]],
        chair_bbox: list[int],
        frame_hw: tuple[int, int],
    ) -> float:
        """(Legacy single-value wrapper) Fraction of chair mask covered by person mask."""
        chair_frac, _ = self._mask_overlap_dual(person_poly, chair_poly, chair_bbox, frame_hw)
        return chair_frac

    def _mask_overlap_dual(
        self,
        person_poly: list[list[int]],
        chair_poly: list[list[int]],
        chair_bbox: list[int],
        frame_hw: tuple[int, int],
    ) -> tuple[float, float]:
        """Return (chair_fraction, person_fraction) at mask level.

        Renders both masks as binary images, crops to the chair bbox region
        for speed, then computes:
          chair_fraction = intersection / chair_mask_area
          person_fraction = intersection / person_mask_area
        """
        h, w = frame_hw
        # Render person mask
        p_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(p_mask, [np.array(person_poly, dtype=np.int32)], 255)

        # Render chair mask
        c_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(c_mask, [np.array(chair_poly, dtype=np.int32)], 255)

        # Crop to chair bbox region for speed
        x1, y1, x2, y2 = chair_bbox
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x1 >= x2 or y1 >= y2:
            return 0.0, 0.0

        p_roi = p_mask[y1:y2, x1:x2]
        c_roi = c_mask[y1:y2, x1:x2]

        chair_area = float(np.sum(c_roi > 0))
        person_area_roi = float(np.sum(p_roi > 0))
        if chair_area <= 0:
            return 0.0, 0.0

        intersection = float(np.sum((p_roi > 0) & (c_roi > 0)))
        chair_frac = intersection / chair_area
        person_frac = intersection / person_area_roi if person_area_roi > 0 else 0.0
        return chair_frac, person_frac

    def _polygon_box_overlap(
        self, poly: list[list[int]], box: list[int], frame_hw: tuple[int, int]
    ) -> float:
        """(Legacy single-value wrapper) Fraction of chair bbox area covered by person mask."""
        chair_frac, _ = self._polygon_box_overlap_dual(poly, box, None, frame_hw)
        return chair_frac

    def _polygon_box_overlap_dual(
        self,
        poly: list[list[int]],
        chair_box: list[int],
        person_bbox: list[int] | None,
        frame_hw: tuple[int, int],
    ) -> tuple[float, float]:
        """Return (chair_fraction, person_fraction) — person has mask, chair only bbox."""
        h, w = frame_hw
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [np.array(poly, dtype=np.int32)], 255)

        # Chair fraction: how much of the chair bbox is covered by person mask
        x1, y1, x2, y2 = chair_box
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x1 >= x2 or y1 >= y2:
            return 0.0, 0.0

        chair_roi = mask[y1:y2, x1:x2]
        chair_area = max(1, (x2 - x1) * (y2 - y1))
        intersection = float(np.sum(chair_roi > 0))
        chair_frac = intersection / chair_area

        # Person fraction: how much of the full person mask is inside the chair bbox
        person_mask_area = float(np.sum(mask > 0))
        person_frac = intersection / person_mask_area if person_mask_area > 0 else 0.0

        return chair_frac, person_frac

    def _seat_overlap_dual(
        self, chair_box: list[int], p_box: list[int]
    ) -> tuple[float, float]:
        """Return (chair_fraction, person_fraction) via pure bbox overlap."""
        ix1 = max(chair_box[0], p_box[0])
        iy1 = max(chair_box[1], p_box[1])
        ix2 = min(chair_box[2], p_box[2])
        iy2 = min(chair_box[3], p_box[3])
        if ix1 >= ix2 or iy1 >= iy2:
            return 0.0, 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        chair_area = max(1, (chair_box[2] - chair_box[0]) * (chair_box[3] - chair_box[1]))
        person_area = max(1, (p_box[2] - p_box[0]) * (p_box[3] - p_box[1]))
        return inter / chair_area, inter / person_area

    def _seat_overlap(self, chair_box: list[int], p_box: list[int]) -> float:
        """(Legacy single-value wrapper) Fraction of chair bbox covered by person bbox."""
        chair_frac, _ = self._seat_overlap_dual(chair_box, p_box)
        return chair_frac

    def _mask_iou(
        self,
        poly_a: list[list[int]],
        poly_b: list[list[int]],
        frame_hw: tuple[int, int],
    ) -> float:
        """IoU between two segmentation mask polygons."""
        h, w = frame_hw
        mask_a = np.zeros((h, w), dtype=np.uint8)
        mask_b = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask_a, [np.array(poly_a, dtype=np.int32)], 255)
        cv2.fillPoly(mask_b, [np.array(poly_b, dtype=np.int32)], 255)

        intersection = float(np.sum((mask_a > 0) & (mask_b > 0)))
        union = float(np.sum((mask_a > 0) | (mask_b > 0)))
        return intersection / union if union > 0 else 0.0

    # ------------------------------------------------------------------
    # Face recognition mapping (unchanged interface)
    # ------------------------------------------------------------------

    def process_recognition(
        self,
        frame: np.ndarray,
        face_results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Map face recognition results to YOLO persons and update absence monitor."""
        if not self.available:
            return face_results

        with self.detection_lock:
            latest_persons = list(self.latest_persons)
            latest_seated = list(self.latest_seated)

            # Ensure any face detected marks its closest empty chair as occupied
            for result in face_results:
                face_box = result["bbox"]
                fx1, fy1, fx2, fy2 = face_box
                fcx = (fx1 + fx2) / 2.0
                fcy = (fy1 + fy2) / 2.0
                
                best_idx = -1
                min_dist = float("inf")
                
                for idx, chair in enumerate(self.latest_empty_chairs):
                    cx1, cy1, cx2, cy2 = chair
                    ccx = (cx1 + cx2) / 2.0
                    ccy = (cy1 + cy2) / 2.0
                    cw = max(1, cx2 - cx1)
                    ch = max(1, cy2 - cy1)
                    
                    dx = abs(fcx - ccx)
                    dy = ccy - fcy
                    
                    # Check bounds: face must be horizontally aligned and vertically close to the chair
                    if dx <= 1.2 * cw and -0.5 * ch <= dy <= 3.0 * ch:
                        dist = (dx * dx + dy * dy) ** 0.5
                        if dist < min_dist:
                            min_dist = dist
                            best_idx = idx
                            
                if best_idx >= 0:
                    matched_chair = self.latest_empty_chairs.pop(best_idx)
                    conf = self.latest_empty_chairs_conf.pop(best_idx) if best_idx < len(self.latest_empty_chairs_conf) else 1.0
                    self.latest_occupied_chairs.append(matched_chair)
                    self.latest_occupied_chairs_conf.append(conf)

        def _is_seated(pbox: list[int]) -> bool:
            return any(iou(pbox, sb) >= 0.5 for sb in latest_seated)

        for result in face_results:
            face_box = result["bbox"]

            person_idx = match_face_to_person(
                face_box, latest_persons, self.face_in_person_ratio
            )

            if person_idx is not None:
                pbox = latest_persons[person_idx]
                result["person_bbox"] = list(pbox)
            
            # Simple logic: if person's face is detected, they are seated on a chair
            result["status"] = STATUS_ON_CHAIR

        # Drive absence timers.
        seen_names = {
            r["name"] for r in face_results if r.get("name") and r["name"] != "Unknown"
        }
        on_chair_names = {
            r["name"]
            for r in face_results
            if r.get("status") == STATUS_ON_CHAIR
            and r.get("name")
            and r["name"] != "Unknown"
        }
        absence = self.absence.update(seen_names, on_chair_names, frame)

        for result in face_results:
            name = result.get("name")
            if name and name != "Unknown":
                self._status_by_name[name] = result.get("status", STATUS_OFF_CHAIR)
                event = absence.get(name)
                if event is not None:
                    result["absent_seconds"] = round(event.absent_seconds, 1)
                    result["absence_logged"] = event.logged

        return face_results

    def process(
        self,
        frame: np.ndarray,
        face_results: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Detect and then run recognition mapping (compatible interface)."""
        self.process_detection(frame)
        return self.process_recognition(frame, face_results)

    def apply_cached_status(self, face_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Attach the last known status to tracked (non-recognition) frames."""
        if not self.available:
            return face_results
        for result in face_results:
            name = result.get("name")
            if name and name in self._status_by_name:
                result["status"] = self._status_by_name[name]
        return face_results

    def _box_overlap_fraction(self, det_box: list[int], excl_box: list[int]) -> float:
        ix1 = max(det_box[0], excl_box[0])
        iy1 = max(det_box[1], excl_box[1])
        ix2 = min(det_box[2], excl_box[2])
        iy2 = min(det_box[3], excl_box[3])
        if ix1 >= ix2 or iy1 >= iy2:
            return 0.0
        inter = (ix2 - ix1) * (iy2 - iy1)
        det_area = (det_box[2] - det_box[0]) * (det_box[3] - det_box[1])
        return inter / float(det_area) if det_area > 0 else 0.0


class _DummyTracker:
    """Placeholder so live_camera.py can access seated_tracker.tracks without crashing."""
    def __init__(self) -> None:
        self.tracks: list[Any] = []

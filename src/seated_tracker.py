"""Detect SEATED people by dwell.

A seated chair == a person who stays roughly in one place for a few seconds.
This is far more reliable on a dim/occluded office camera than detecting the
chair itself, because person detection is strong and sitting people are
stationary (walkers/standers move and are filtered out).

Phase 1 of the seated/empty feature: it only reports seated people. Their
stable positions also become the learned "seat" anchors that Phase 2 uses to
find EMPTY chairs (a known seat with nobody on it).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from src.occupancy import center, iou

Box = list[int]


@dataclass
class _Track:
    box: Box
    first_seen: float
    last_seen: float
    start_center: tuple[float, float]
    max_disp: float = 0.0          # max centroid displacement since first_seen
    seated: bool = False
    polygon: list[list[int]] | None = None


class SeatedTracker:
    """Track people across frames and flag the stationary ones as seated."""

    def __init__(
        self,
        dwell_seconds: float = 3.0,
        move_frac: float = 0.06,     # max allowed centroid drift (fraction of frame width)
        match_iou: float = 0.30,
        timeout_seconds: float = 5.0,
    ) -> None:
        self.dwell_seconds = dwell_seconds
        self.move_frac = move_frac
        self.match_iou = match_iou
        self.timeout_seconds = timeout_seconds
        self.tracks: list[_Track] = []

    def update(self, person_dets: list[Any], frame_width: int, now: float | None = None) -> list[_Track]:
        """Feed this frame's person detections; return tracks of people deemed seated."""
        now = time.time() if now is None else now
        move_limit = self.move_frac * max(1, frame_width)

        person_boxes = [d.bbox for d in person_dets]

        # We will keep track of matches: box_idx -> track_idx
        unmatched_tracks = set(range(len(self.tracks)))
        unmatched_boxes = list(range(len(person_boxes)))
        matches: dict[int, int] = {}

        # 1st Pass: Greedy IoU match each detection to an existing track.
        for b_idx in list(unmatched_boxes):
            box = person_boxes[b_idx]
            best_i, best_iou = -1, 0.0
            for i in unmatched_tracks:
                ov = iou(box, self.tracks[i].box)
                if ov > best_iou:
                    best_i, best_iou = i, ov
            if best_i >= 0 and best_iou >= self.match_iou:
                matches[b_idx] = best_i
                unmatched_tracks.discard(best_i)
                unmatched_boxes.remove(b_idx)

        # 2nd Pass: Distance-based matching for remaining unmatched boxes and tracks.
        # Captures rapid movement (e.g. standing up and walking away) where IoU drops to 0.
        max_dist_threshold = 0.20 * frame_width  # 20% of frame width (e.g., 128px for 640px frame)
        for b_idx in list(unmatched_boxes):
            box = person_boxes[b_idx]
            bx, by = center(box)
            best_i, best_dist = -1, float("inf")
            for i in unmatched_tracks:
                tx, ty = center(self.tracks[i].box)
                dist = ((bx - tx) ** 2 + (by - ty) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_i = i
            if best_i >= 0 and best_dist <= max_dist_threshold:
                matches[b_idx] = best_i
                unmatched_tracks.discard(best_i)
                unmatched_boxes.remove(b_idx)

        # Process all matched tracks
        for b_idx, t_idx in matches.items():
            box = person_boxes[b_idx]
            poly = person_dets[b_idx].polygon
            t = self.tracks[t_idx]
            t.box = box
            t.polygon = poly
            t.last_seen = now
            cx, cy = center(box)
            disp = ((cx - t.start_center[0]) ** 2 + (cy - t.start_center[1]) ** 2) ** 0.5
            t.max_disp = max(t.max_disp, disp)
            # Seated once it has dwelled long enough without drifting away.
            if now - t.first_seen >= self.dwell_seconds and t.max_disp <= move_limit:
                t.seated = True
            elif t.max_disp > move_limit:
                # Started moving -> reset the dwell anchor (walking, not seated).
                t.first_seen = now
                t.start_center = (cx, cy)
                t.max_disp = 0.0
                t.seated = False

        # Create new tracks for remaining unmatched boxes
        for b_idx in unmatched_boxes:
            box = person_boxes[b_idx]
            poly = person_dets[b_idx].polygon
            cx, cy = center(box)
            self.tracks.append(
                _Track(
                    box=box, first_seen=now, last_seen=now, start_center=(cx, cy),
                    polygon=poly
                )
            )

        # Drop stale tracks (person left).
        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.timeout_seconds]
        return [t for t in self.tracks if t.seated]

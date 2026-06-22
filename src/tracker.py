"""OpenCV tracker helpers for skipped frames."""

from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np


def _get_tracker_factory(tracker_type: str) -> Callable[[], Any]:
    """Find the right tracker constructor across OpenCV versions."""
    tracker_name = tracker_type.upper()
    constructor_name = f"Tracker{tracker_name}_create"

    if hasattr(cv2, constructor_name):
        return getattr(cv2, constructor_name)

    legacy = getattr(cv2, "legacy", None)
    if legacy is not None and hasattr(legacy, constructor_name):
        return getattr(legacy, constructor_name)

    raise ValueError(
        f"Tracker '{tracker_type}' is not available. "
        "Install opencv-contrib-python or switch TRACKER_TYPE."
    )


def create_tracker(tracker_type: str = "KCF") -> Any:
    """Create one OpenCV object tracker."""
    if tracker_type.upper() not in {"KCF", "CSRT", "MOSSE"}:
        raise ValueError("tracker_type must be one of: KCF, CSRT, MOSSE")
    return _get_tracker_factory(tracker_type)()


def _bbox_to_tracker_box(bbox: list[int]) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    width = max(1, x2 - x1)
    height = max(1, y2 - y1)
    return x1, y1, width, height


def _tracker_box_to_bbox(box: tuple[float, float, float, float], frame: np.ndarray) -> list[int]:
    x, y, width, height = box
    frame_height, frame_width = frame.shape[:2]
    x1 = max(0, min(int(x), frame_width - 1))
    y1 = max(0, min(int(y), frame_height - 1))
    x2 = max(0, min(int(x + width), frame_width - 1))
    y2 = max(0, min(int(y + height), frame_height - 1))
    return [x1, y1, x2, y2]


class MultiFaceTracker:
    """Track multiple recognized faces between full recognition frames."""

    def __init__(self, tracker_type: str = "KCF") -> None:
        self.tracker_type = tracker_type
        self.trackers: list[Any] = []
        self.labels: list[dict[str, Any]] = []

    def reset(self, frame: np.ndarray, recognition_results: list[dict[str, Any]]) -> None:
        """Clear existing trackers and initialize from fresh recognition results."""
        self.trackers = []
        self.labels = []

        for result in recognition_results:
            tracker = create_tracker(self.tracker_type)
            tracker_box = _bbox_to_tracker_box(result["bbox"])
            ok = tracker.init(frame, tracker_box)
            if ok is False:
                continue

            self.trackers.append(tracker)
            self.labels.append(
                {
                    "name": result.get("name", "Unknown"),
                    "score": float(result.get("score", 0.0)),
                }
            )

    def update(self, frame: np.ndarray) -> list[dict[str, Any]]:
        """Update trackers and return recognition-like tracked results."""
        active_trackers: list[Any] = []
        active_labels: list[dict[str, Any]] = []
        results: list[dict[str, Any]] = []

        for tracker, label in zip(self.trackers, self.labels):
            ok, box = tracker.update(frame)
            if not ok:
                continue

            active_trackers.append(tracker)
            active_labels.append(label)
            results.append(
                {
                    "bbox": _tracker_box_to_bbox(box, frame),
                    "name": label["name"],
                    "score": label["score"],
                    "tracked": True,
                }
            )

        self.trackers = active_trackers
        self.labels = active_labels
        return results

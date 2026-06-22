"""OpenCV drawing helpers for recognized faces and chair-occupancy status."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


# --- Colors (BGR) ---
KNOWN_COLOR        = (255, 0, 0)       # blue   – recognized face
UNKNOWN_COLOR      = (0, 0, 255)       # red    – unknown face
ON_CHAIR_COLOR     = (255, 0, 0)       # blue   – person on chair
OFF_CHAIR_COLOR    = (0, 0, 255)       # red    – person not on chair
EMPTY_CHAIR_COLOR  = (0, 165, 255)     # orange – chair with nobody
OCCUPIED_CHAIR_COLOR = (0, 200, 0)     # green  – chair with someone
ON_HOLD_CHAIR_COLOR  = (0, 255, 255)    # yellow – chair with belongings
TEXT_COLOR         = (255, 255, 255)
TEXT_BG_COLOR      = (0, 0, 0)

try:
    from config import DRAW_PERSON_MASKS
except ImportError:
    DRAW_PERSON_MASKS = True





def _status_color(result: dict[str, Any]) -> tuple[int, int, int]:
    """Pick a box color: blue if person is detected (identified), else red (unknown)."""
    name = result.get("name", "Unknown")
    return UNKNOWN_COLOR if name == "Unknown" else KNOWN_COLOR


def _label_for(result: dict[str, Any]) -> str:
    name  = result.get("name", "Unknown")
    score = float(result.get("score", 0.0))
    parts = [f"{name} {score:.2f}"]

    status = result.get("status")
    if status:
        parts.append(status)
        # Show a live countdown for off-chair employees not yet logged.
        if status == "Not On Chair":
            secs = float(result.get("absent_seconds", 0.0))
            if secs > 0:
                parts.append(f"{int(secs // 60)}:{int(secs % 60):02d}")
            if result.get("absence_logged"):
                parts.append("LOGGED")
    return " | ".join(parts)


def _draw_label(
    annotated: np.ndarray,
    x1: int,
    y1: int,
    label: str,
    color: tuple[int, int, int] = TEXT_BG_COLOR,
) -> None:
    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.55
    thickness  = 1
    (text_width, text_height), baseline = cv2.getTextSize(
        label, font, font_scale, thickness
    )

    text_top    = max(0, y1 - text_height - baseline - 4)
    text_bottom = text_top + text_height + baseline + 4
    text_right  = min(annotated.shape[1] - 1, x1 + text_width + 6)

    cv2.rectangle(annotated, (x1, text_top), (text_right, text_bottom), color, -1)
    cv2.putText(
        annotated,
        label,
        (x1 + 3, text_bottom - baseline - 2),
        font,
        font_scale,
        TEXT_COLOR,
        thickness,
        cv2.LINE_AA,
    )


def draw_annotations(
    frame: np.ndarray,
    results: list[dict[str, Any]],
    chairs: list[list[int]] | None = None,
    draw_chairs: bool = True,
    empty_chairs: list[list[int]] | None = None,
    occupied_chairs: list[list[int]] | None = None,
    on_hold_chairs: list[list[int]] | None = None,
    person_polygons: list[list[list[int]]] | None = None,
    chair_polygons: list[list[list[int]]] | None = None,
    empty_chairs_conf: list[float] | None = None,
    occupied_chairs_conf: list[float] | None = None,
    on_hold_chairs_conf: list[float] | None = None,
) -> np.ndarray:
    """Draw chair boxes, employee status boxes, names, scores, and absence timers.

    Chair drawing priority:
    - If ``empty_chairs`` / ``occupied_chairs`` / ``on_hold_chairs`` are supplied they are drawn with
      distinct colors (orange = empty, green = occupied, yellow = on hold).
    - Otherwise falls back to the legacy ``chairs`` list drawn in gray.

    ``results`` carries per-face recognition + occupancy data.
    """
    annotated = frame.copy()

    # Draw person segmentation mask overlays if present (adds premium visual feedback)
    if DRAW_PERSON_MASKS and person_polygons:
        overlay = annotated.copy()
        for poly in person_polygons:
            if len(poly) >= 3:
                cv2.fillPoly(overlay, [np.array(poly, dtype=np.int32)], (0, 255, 0))
        cv2.addWeighted(overlay, 0.15, annotated, 0.85, 0, annotated)

    if draw_chairs:
        if empty_chairs is not None or occupied_chairs is not None or on_hold_chairs is not None:
            # Preferred path: draw empty, occupied, and on-hold separately.
            for idx, chair in enumerate(empty_chairs or []):
                cx1, cy1, cx2, cy2 = chair
                ccx = (cx1 + cx2) // 2
                ccy = (cy1 + cy2) // 2
                box_w, box_h = 45, 45
                bx1 = max(0, ccx - box_w // 2)
                by1 = max(0, ccy - box_h // 2)
                bx2 = min(annotated.shape[1] - 1, ccx + box_w // 2)
                by2 = min(annotated.shape[0] - 1, ccy + box_h // 2)
                
                # Filled semi-transparent overlay to make empty chairs pop.
                overlay = annotated.copy()
                cv2.rectangle(overlay, (bx1, by1), (bx2, by2), EMPTY_CHAIR_COLOR, -1)
                cv2.addWeighted(overlay, 0.20, annotated, 0.80, 0, annotated)
                cv2.rectangle(annotated, (bx1, by1), (bx2, by2), EMPTY_CHAIR_COLOR, 2)
                conf = empty_chairs_conf[idx] if empty_chairs_conf and idx < len(empty_chairs_conf) else None
                label = f"EMPTY c={conf:.2f}" if (conf is not None and conf < 0.999) else "EMPTY"
                _draw_label(annotated, bx1, by1, label, EMPTY_CHAIR_COLOR)

            for idx, chair in enumerate(occupied_chairs or []):
                cx1, cy1, cx2, cy2 = chair
                ccx = (cx1 + cx2) // 2
                ccy = (cy1 + cy2) // 2
                box_w, box_h = 45, 45
                bx1 = max(0, ccx - box_w // 2)
                by1 = max(0, ccy - box_h // 2)
                bx2 = min(annotated.shape[1] - 1, ccx + box_w // 2)
                by2 = min(annotated.shape[0] - 1, ccy + box_h // 2)
                
                cv2.rectangle(
                    annotated, (bx1, by1), (bx2, by2), OCCUPIED_CHAIR_COLOR, 2
                )
                # Show the PERSON's detection confidence (not the static chair 1.00)
                conf = occupied_chairs_conf[idx] if occupied_chairs_conf and idx < len(occupied_chairs_conf) else None
                # Only show if it's a real person detection (conf < 1.0 means live detection)
                label = f"SEATED p={conf:.2f}" if (conf is not None and conf < 0.999) else "SEATED"
                _draw_label(annotated, bx1, by1, label, OCCUPIED_CHAIR_COLOR)



        elif chairs:
            # Legacy path: all chairs in faint gray.
            for chair in chairs:
                cx1, cy1, cx2, cy2 = chair
                cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), (180, 180, 180), 1)
                cv2.putText(
                    annotated,
                    "chair",
                    (cx1, max(12, cy1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (180, 180, 180),
                    1,
                    cv2.LINE_AA,
                )

    for result in results:
        x1, y1, x2, y2 = result["bbox"]
        color = _status_color(result)

        person_bbox = result.get("person_bbox")
        if isinstance(person_bbox, (list, tuple)) and len(person_bbox) == 4:
            px1, py1, px2, py2 = (int(v) for v in person_bbox)
            cv2.rectangle(annotated, (px1, py1), (px2, py2), color, 2)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 1)
            label_anchor = (px1, py1)
        else:
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            label_anchor = (x1, y1)

        _draw_label(annotated, label_anchor[0], label_anchor[1], _label_for(result), color)

    # --- Draw Seated / Empty Chair Counter Overlay ---
    seated_count = len(occupied_chairs) if occupied_chairs is not None else 0
    empty_count = len(empty_chairs) if empty_chairs is not None else 0

    # Overlay card coordinates (top-left, height adjusted to 80 for 2 fields)
    cx1, cy1, cx2, cy2 = 15, 15, 185, 80

    # Draw semi-transparent background card
    overlay = annotated.copy()
    cv2.rectangle(overlay, (cx1, cy1), (cx2, cy2), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.70, annotated, 0.30, 0, annotated)
    cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), (60, 60, 60), 1)

    # Draw count text inside card
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        annotated,
        f"SEATED: {seated_count}",
        (cx1 + 15, cy1 + 25),
        font,
        0.55,
        OCCUPIED_CHAIR_COLOR,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        f"EMPTY: {empty_count}",
        (cx1 + 15, cy1 + 50),
        font,
        0.55,
        EMPTY_CHAIR_COLOR,
        2,
        cv2.LINE_AA,
    )

    return annotated

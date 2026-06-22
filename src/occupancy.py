"""Pure spatial geometry for chair occupancy and face-to-person matching.

No OpenCV / YOLO imports here so this stays trivially unit-testable. All boxes
are ``[x1, y1, x2, y2]`` in pixel coordinates.
"""

from __future__ import annotations

import math

Box = list[int]


def area(box: Box) -> float:
    w = max(0, box[2] - box[0])
    h = max(0, box[3] - box[1])
    return float(w * h)


def center(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def intersection_area(a: Box, b: Box) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    return float(iw * ih)


def iou(a: Box, b: Box) -> float:
    inter = intersection_area(a, b)
    if inter <= 0:
        return 0.0
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0


def diagonal(box: Box) -> float:
    return math.hypot(box[2] - box[0], box[3] - box[1])


def horizontal_overlap_ratio(person: Box, chair: Box) -> float:
    """Fraction of the chair's width that is covered by the person's x-range."""
    overlap = max(0, min(person[2], chair[2]) - max(person[0], chair[0]))
    chair_width = max(1, chair[2] - chair[0])
    return overlap / chair_width


def contained_fraction(inner: Box, outer: Box) -> float:
    """Fraction of ``inner``'s area that lies inside ``outer``."""
    inner_area = area(inner)
    if inner_area <= 0:
        return 0.0
    return intersection_area(inner, outer) / inner_area


def occupancy_score(
    person: Box,
    chair: Box,
    iou_threshold: float,
    center_dist_ratio: float,
    horizontal_overlap: float,
) -> tuple[bool, float]:
    """Decide whether ``person`` is seated on ``chair``.

    Optimised for overhead/oblique office cameras where the chair seat is
    behind or below the person box, so raw IoU is very low even for clearly
    seated workers.  Uses four complementary cues:

    1. **IoU** – classic overlap check (catches close-range seats).
    2. **Expanded-zone containment** – the person's *sitting anchor* (bottom
       75 % of the person box) must fall inside the chair box extended
       upward and sideways.
    3. **Proximity + horizontal alignment** – fallback for small chairs in
       the far rows where both boxes are small and IoU is always near zero.
    4. **Lower-body touch** – person's bottom reaches the chair top with
       sufficient horizontal alignment.

    Hard guard: person center must be within 1.8x chair diagonal of chair
    center — prevents distant standing persons from matching any chair.

    Returns ``(is_seated, score)`` where ``score`` ranks competing claims.
    """
    box_iou = iou(person, chair)

    # Person's horizontal center and a point 75% down their height
    # approximates where their waist/seat would be for this camera angle.
    pcx = (person[0] + person[2]) / 2.0
    ph  = max(1, person[3] - person[1])
    pcy_sit = person[1] + 0.75 * ph          # sitting anchor (waist level)

    # Chair geometry.
    ccx, ccy = center(chair)
    cw = max(1, chair[2] - chair[0])
    ch = max(1, chair[3] - chair[1])
    chair_diag = diagonal(chair)

    # HARD DISTANCE GUARD: no match if person center is too far from chair.
    # Prevents standing persons elsewhere in the room from matching this chair.
    raw_dist = math.hypot(pcx - ccx, pcy_sit - ccy)
    max_match_dist = max(chair_diag * 2.0, 130.0)   # slightly wider for small far-row chairs
    if raw_dist > max_match_dist:
        return False, 0.0

    # Expanded chair zone – stretch upward by 90% of chair height
    # (for oblique cameras: person torso sits above the chair seat box)
    # and sideways by 30% only (tight enough to reject non-seated persons).
    zone_x1 = chair[0] - 0.30 * cw
    zone_y1 = chair[1] - 0.90 * ch
    zone_x2 = chair[2] + 0.30 * cw
    zone_y2 = chair[3] + 0.25 * ch

    # Cue 2: sitting anchor inside expanded zone.
    anchor_in_zone = (zone_x1 <= pcx <= zone_x2 and zone_y1 <= pcy_sit <= zone_y2)

    # Cue 4: person's bottom half reaches the chair top (oblique cam).
    # Requires meaningful horizontal alignment to avoid false vertical matches.
    person_bottom = person[3]
    h_align_frac = max(0, min(person[2], chair[2]) - max(person[0], chair[0])) / cw
    person_lower_in_chair = (
        person_bottom >= chair[1]           # person bottom reaches at least chair top
        and h_align_frac >= 0.20            # at least 20% horizontal alignment
    )

    # Cue 3: classical proximity + horizontal alignment.
    h_overlap = horizontal_overlap_ratio(person, chair)
    dist = math.hypot(pcx - ccx, pcy_sit - ccy)
    norm = diagonal(person) or 1.0
    dist_ratio = dist / norm

    # Vertical sanity: chair must not start far above the person's head.
    person_top = person[1]
    chair_top  = chair[1]
    chair_below_head = chair_top >= person_top - 0.60 * ph
    v_overlap  = max(0, min(person[3], chair[3]) - max(person[1], chair[1]))
    chair_vertically_close = v_overlap > 0 or chair_top >= person_top

    seated_by_iou  = box_iou >= iou_threshold
    # Cue 2: zone containment — needs minimal h_overlap (>=7%) to reject pure-vertical false matches
    seated_by_zone = (
        anchor_in_zone
        and h_overlap >= 0.07
        and (chair_below_head or chair_vertically_close)
    )
    seated_by_proximity = (
        h_overlap >= horizontal_overlap
        and dist_ratio <= center_dist_ratio
        and (chair_below_head or chair_vertically_close)
    )
    # Cue 4: lower body touch — needs 10% h_overlap
    seated_by_lower_body = (
        person_lower_in_chair
        and h_overlap >= 0.10
        and (chair_below_head or chair_vertically_close)
    )
    is_seated = bool(seated_by_iou or seated_by_zone or seated_by_proximity or seated_by_lower_body)

    # Unified score: higher = more confident match.
    closeness = max(0.0, 1.0 - dist_ratio)
    score = max(box_iou, 0.5 * closeness + 0.5 * h_overlap)
    return is_seated, score


def assign_chairs(
    persons: list[Box],
    chairs: list[Box],
    iou_threshold: float,
    center_dist_ratio: float,
    horizontal_overlap: float,
) -> list[int | None]:
    """For each person, return the index of the chair they occupy, or ``None``.

    Each chair is given to at most one person (the highest-scoring claimant), so
    two people are not both reported as sitting on the same chair.
    """
    # Collect every (score, person_idx, chair_idx) where seating holds.
    claims: list[tuple[float, int, int]] = []
    for pi, person in enumerate(persons):
        for ci, chair in enumerate(chairs):
            seated, score = occupancy_score(
                person, chair, iou_threshold, center_dist_ratio, horizontal_overlap
            )
            if seated:
                claims.append((score, pi, ci))

    claims.sort(reverse=True)  # best matches first
    assignment: list[int | None] = [None] * len(persons)
    used_chairs: set[int] = set()
    for _score, pi, ci in claims:
        if assignment[pi] is not None or ci in used_chairs:
            continue
        assignment[pi] = ci
        used_chairs.add(ci)
    return assignment


def match_face_to_person(
    face_box: Box,
    persons: list[Box],
    min_contained_fraction: float,
) -> int | None:
    """Return the index of the person box that best contains ``face_box``.

    A face matches a person when most of the face area falls inside the person
    box. Among candidates, the smallest (tightest) person box wins, which avoids
    attributing a face to a large background figure.
    """
    best_idx: int | None = None
    best_area = float("inf")
    for idx, person in enumerate(persons):
        frac = contained_fraction(face_box, person)
        if frac >= min_contained_fraction:
            person_area = area(person)
            if person_area < best_area:
                best_area = person_area
                best_idx = idx
    return best_idx

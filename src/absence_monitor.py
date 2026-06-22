"""Per-employee absence tracking with screenshot capture and CSV logging.

Mirrors the threading/CSV conventions of src.event_logger.RecognitionLogger.

State machine per employee (keyed by recognized name):
  present  --(off chair)-->  pending  --(>= threshold)-->  absent (logged once)
  absent   --(back on chair)-->  present (logged as "returned")

"Off chair" includes both standing in frame and having left the frame entirely,
so an employee that disappears still accrues absence time.
"""

from __future__ import annotations

import csv
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


@dataclass
class _EmployeeState:
    status: str = "On Chair"          # "On Chair" | "Not On Chair"
    absent_since: float | None = None  # monotonic-ish epoch when they left
    absent_logged: bool = False        # absence event already written
    last_event: str = ""               # "absent" | "returned" | ""


@dataclass
class AbsenceEvent:
    """Returned to the caller so the live overlay can show absence timers."""

    name: str
    status: str
    absent_seconds: float = 0.0
    logged: bool = False


class AbsenceMonitor:
    """Track which recognized employees are off their chair and for how long."""

    def __init__(
        self,
        threshold_seconds: float,
        log_path: str,
        screenshot_dir: str,
        enable_screenshots: bool = True,
    ) -> None:
        self.threshold_seconds = float(threshold_seconds)
        self.log_path = Path(log_path)
        self.screenshot_dir = Path(screenshot_dir)
        self.enable_screenshots = enable_screenshots
        self.lock = threading.Lock()
        self.states: dict[str, _EmployeeState] = {}

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if self.enable_screenshots:
            self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def _ensure_header(self) -> None:
        if self.log_path.exists() and self.log_path.stat().st_size > 0:
            return
        with self.log_path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                ["time", "name", "event", "duration_seconds", "screenshot"]
            )

    @staticmethod
    def _safe_name(value: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "person"

    def update(
        self,
        seen_names: set[str],
        on_chair_names: set[str],
        frame: np.ndarray | None = None,
    ) -> dict[str, AbsenceEvent]:
        """Advance every tracked employee's state by one detection tick.

        ``seen_names``     -- recognized employees visible this tick (not Unknown)
        ``on_chair_names`` -- subset of employees confirmed seated this tick
        ``frame``          -- current frame, used for the absence screenshot

        Returns a snapshot of every tracked employee's absence state.
        """
        now = time.time()
        rows: list[list[str]] = []

        with self.lock:
            # Register employees the first time we ever see them.
            for name in seen_names:
                self.states.setdefault(name, _EmployeeState())

            for name, state in self.states.items():
                on_chair = name in on_chair_names

                if on_chair:
                    if state.absent_logged:
                        duration = now - (state.absent_since or now)
                        rows.append(
                            [
                                datetime.now().isoformat(timespec="seconds"),
                                name,
                                "returned",
                                f"{duration:.1f}",
                                "",
                            ]
                        )
                        state.last_event = "returned"
                    state.status = "On Chair"
                    state.absent_since = None
                    state.absent_logged = False
                    continue

                # Off chair (standing or out of frame).
                state.status = "Not On Chair"
                if state.absent_since is None:
                    state.absent_since = now
                elapsed = now - state.absent_since
                if not state.absent_logged and elapsed >= self.threshold_seconds:
                    shot = self._save_screenshot(name, frame, now)
                    rows.append(
                        [
                            datetime.now().isoformat(timespec="seconds"),
                            name,
                            "absent",
                            f"{elapsed:.1f}",
                            shot,
                        ]
                    )
                    state.absent_logged = True
                    state.last_event = "absent"

            if rows:
                with self.log_path.open("a", newline="", encoding="utf-8") as file:
                    csv.writer(file).writerows(rows)

            return {
                name: AbsenceEvent(
                    name=name,
                    status=state.status,
                    absent_seconds=(now - state.absent_since) if state.absent_since else 0.0,
                    logged=state.absent_logged,
                )
                for name, state in self.states.items()
            }

    def _save_screenshot(self, name: str, frame: np.ndarray | None, now: float) -> str:
        if not self.enable_screenshots or frame is None:
            return ""
        stamp = datetime.now().isoformat(timespec="seconds").replace(":", "-")
        filename = f"{stamp}_{self._safe_name(name)}.jpg"
        path = self.screenshot_dir / filename
        if cv2.imwrite(str(path), frame):
            return str(path)
        return ""

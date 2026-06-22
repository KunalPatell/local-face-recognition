"""CSV event logging for recognized people."""

from __future__ import annotations

import csv
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class RecognitionLogger:
    """Append known-person sightings to a CSV file with per-name cooldown."""

    def __init__(self, path: str, cooldown_seconds: int = 30) -> None:
        self.path = Path(path)
        self.capture_dir = self.path.parent / "captures"
        self.cooldown_seconds = cooldown_seconds
        self.lock = threading.Lock()
        self.last_logged_at: dict[str, float] = {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.capture_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_header()

    def _ensure_header(self) -> None:
        if self.path.exists() and self.path.stat().st_size > 0:
            return

        with self.path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["time", "name"])

    @staticmethod
    def _safe_name(value: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "person"

    def _save_capture(self, frame: np.ndarray, result: dict[str, Any], timestamp: str) -> None:
        name = str(result.get("name", "person"))
        image = frame.copy()
        bbox = result.get("bbox")

        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            h, w = image.shape[:2]
            x1, y1, x2, y2 = [int(v) for v in bbox]
            x1, x2 = sorted((max(0, min(x1, w - 1)), max(0, min(x2, w - 1))))
            y1, y2 = sorted((max(0, min(y1, h - 1)), max(0, min(y2, h - 1))))
            cv2.rectangle(image, (x1, y1), (x2, y2), (40, 180, 80), 2)
            label = f"{name} {float(result.get('score', 0.0)):.2f}"
            cv2.putText(
                image,
                label,
                (x1, max(18, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (40, 180, 80),
                2,
                cv2.LINE_AA,
            )

        stamp = timestamp.replace(":", "-")
        filename = f"{stamp}_{self._safe_name(name)}.jpg"
        cv2.imwrite(str(self.capture_dir / filename), image)

    def log_results(self, results: list[dict[str, Any]], frame: np.ndarray | None = None) -> None:
        """Log each known name at most once per cooldown window."""
        known_results: dict[str, dict[str, Any]] = {}
        for result in results:
            name = str(result.get("name") or "")
            if name and name != "Unknown" and name not in known_results:
                known_results[name] = result

        if not known_results:
            return

        now = time.time()
        timestamp = datetime.now().isoformat(timespec="seconds")

        with self.lock:
            rows: list[list[str]] = []
            for name, result in sorted(known_results.items()):
                last_seen = self.last_logged_at.get(name, 0.0)
                if now - last_seen < self.cooldown_seconds:
                    continue

                self.last_logged_at[name] = now
                rows.append([timestamp, name])
                if frame is not None:
                    self._save_capture(frame, result, timestamp)

            if not rows:
                return

            with self.path.open("a", newline="", encoding="utf-8") as file:
                writer = csv.writer(file)
                writer.writerows(rows)

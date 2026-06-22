"""Confirmed-login detection + login email dispatch.

Watches recognition results and, the first time an employee is *confidently and
repeatedly* recognized on a given day, records a login and sends them a
"login successful" email (asynchronously, via EmailNotifier).

Guards:
  * sustained match  -- needs N confident hits within a short window, so a single
                        misrecognition cannot trigger a login for the wrong person
  * once per day     -- one login email per employee per calendar day, persisted
                        to a CSV so restarts do not re-send
"""

from __future__ import annotations

import csv
import re
import threading
import time
from collections import deque
from datetime import date, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.email_notifier import EmailNotifier


def load_employee_emails(reference_dir: str, email_filename: str) -> dict[str, str]:
    """Read reference_images/<Name>/<email_filename> into a {name: email} map."""
    emails: dict[str, str] = {}
    root = Path(reference_dir)
    if not root.exists():
        return emails
    for person_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        email_file = person_dir / email_filename
        if not email_file.exists():
            continue
        try:
            text = email_file.read_text(encoding="utf-8").strip()
        except Exception:
            continue
        # Take the first line that looks like an address.
        for line in text.splitlines():
            candidate = line.strip()
            if "@" in candidate and "." in candidate.split("@")[-1]:
                emails[person_dir.name] = candidate
                break
    return emails


class LoginNotifier:
    """Detect a confirmed first-of-day login per employee and email them."""

    def __init__(
        self,
        notifier: EmailNotifier,
        email_map: dict[str, str],
        log_path: str,
        snapshot_dir: str,
        confirm_frames: int,
        confirm_window_seconds: float,
        min_score: float,
        attach_snapshot: bool = True,
        from_name: str = "Attendance System",
    ) -> None:
        self.notifier = notifier
        self.email_map = email_map
        self.log_path = Path(log_path)
        self.snapshot_dir = Path(snapshot_dir)
        self.confirm_frames = max(1, int(confirm_frames))
        self.confirm_window = float(confirm_window_seconds)
        self.min_score = float(min_score)
        self.attach_snapshot = attach_snapshot
        self.from_name = from_name

        self.lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}
        # name -> ISO date string of the day they already logged in
        self._logged_in: dict[str, str] = {}

        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self._ensure_header()
        self._load_today_logins()

    def _ensure_header(self) -> None:
        if self.log_path.exists() and self.log_path.stat().st_size > 0:
            return
        with self.log_path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(["time", "name", "email", "score", "event", "snapshot"])

    def _load_today_logins(self) -> None:
        """Re-load today's logins so a restart does not resend emails."""
        if not self.log_path.exists() or self.log_path.stat().st_size == 0:
            return
        today = date.today().isoformat()
        try:
            with self.log_path.open("r", newline="", encoding="utf-8-sig") as file:
                for row in csv.DictReader(file):
                    ts = (row.get("time") or "")[:10]
                    name = (row.get("name") or "").strip()
                    if name and ts == today and (row.get("event") or "") == "login":
                        self._logged_in[name] = today
        except Exception:
            pass

    @staticmethod
    def _safe_name(value: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_") or "person"

    def _save_snapshot(self, name: str, frame: np.ndarray, bbox: Any, stamp: str) -> str:
        if frame is None:
            return ""
        image = frame
        if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = (int(v) for v in bbox)
            # Pad the face box a little so the crop shows head + shoulders.
            pad_x = int(0.4 * (x2 - x1))
            pad_y = int(0.6 * (y2 - y1))
            x1 = max(0, x1 - pad_x); y1 = max(0, y1 - pad_y)
            x2 = min(w, x2 + pad_x); y2 = min(h, y2 + pad_y)
            if x2 > x1 and y2 > y1:
                image = frame[y1:y2, x1:x2]
        filename = f"{stamp.replace(':', '-')}_{self._safe_name(name)}.jpg"
        path = self.snapshot_dir / filename
        if cv2.imwrite(str(path), image):
            return str(path)
        return ""

    def process(
        self,
        results: list[dict[str, Any]],
        frame: np.ndarray | None = None,
        now: float | None = None,
    ) -> None:
        """Feed one tick of recognition results; emails on confirmed first login.

        Call on recognition frames only (scores must be real, not tracker-carried).
        """
        now = time.time() if now is None else now
        today = date.today().isoformat()

        with self.lock:
            for result in results:
                name = str(result.get("name") or "")
                if not name or name == "Unknown":
                    continue
                score = float(result.get("score", 0.0))
                if score < self.min_score:
                    continue
                if self._logged_in.get(name) == today:
                    continue  # already logged in today

                hits = self._hits.setdefault(name, deque())
                hits.append(now)
                # Drop hits older than the confirmation window.
                while hits and now - hits[0] > self.confirm_window:
                    hits.popleft()

                if len(hits) >= self.confirm_frames:
                    self._confirm_login(name, score, result.get("bbox"), frame, now)
                    self._logged_in[name] = today
                    hits.clear()

    def _confirm_login(
        self,
        name: str,
        score: float,
        bbox: Any,
        frame: np.ndarray | None,
        now: float,
    ) -> None:
        timestamp = datetime.now().isoformat(timespec="seconds")
        email = self.email_map.get(name, "")

        snapshot = ""
        if self.attach_snapshot and frame is not None:
            snapshot = self._save_snapshot(name, frame, bbox, timestamp)

        with self.log_path.open("a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                [timestamp, name, email, f"{score:.3f}", "login", snapshot]
            )

        if not email:
            print(f"LoginNotifier: {name} logged in but has no email on file.", flush=True)
            return

        pretty_time = datetime.now().strftime("%I:%M %p on %d %b %Y").lstrip("0")
        subject = f"Login successful - {name}"
        body = (
            f"Hi {name},\n\n"
            f"You were recognized and logged in at {pretty_time}.\n"
            f"Match confidence: {score:.2f}.\n\n"
            f"If this was not you, please contact your administrator.\n\n"
            f"- {self.from_name}"
        )
        self.notifier.enqueue(email, subject, body, attachment=snapshot or None)

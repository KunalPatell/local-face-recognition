"""Brute-force test RTSP stream paths on a Hikvision-style camera using OpenCV."""

from __future__ import annotations

import os

os.environ["OPENCV_FFMPEG_LOGLEVEL"] = "-8"
os.environ["OPENCV_LOG_LEVEL"] = "OFF"

import sys
import time
from urllib.parse import quote

import cv2

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except Exception:
    pass

IP = "192.168.2.51"
USER = "Khelan"
PASS = "abcd1234"

CANDIDATE_PATHS = (
    "Streaming/Channels/102",
    "Streaming/Channels/101",
)


def build_url(path: str) -> str:
    user = quote(USER, safe="")
    pwd = quote(PASS, safe="")
    return f"rtsp://{user}:{pwd}@{IP}:554/{path}"


def try_url(url: str, timeout_s: float = 30.0) -> bool:
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        "rtsp_transport;tcp"
        "|stimeout;10000000"
        "|max_delay;500000"
        "|probesize;10000000"
        "|analyzeduration;10000000"
        "|fflags;nobuffer+discardcorrupt"
        "|flags;low_delay"
    )
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    deadline = time.time() + timeout_s
    try:
        if not cap.isOpened():
            print("  not opened")
            return False
        attempts = 0
        good = 0
        while time.time() < deadline:
            ret, frame = cap.read()
            attempts += 1
            if ret and frame is not None:
                good += 1
                if good >= 3:
                    h, w = frame.shape[:2]
                    print(f"  OK frame {w}x{h} (got {good} good frames in {attempts} attempts)")
                    return True
            else:
                time.sleep(0.05)
        print(f"  timeout (attempts={attempts}, good={good})")
        return False
    finally:
        cap.release()


def main() -> None:
    for path in CANDIDATE_PATHS:
        url = build_url(path)
        print(f"trying {url}")
        if try_url(url):
            print(f"\nWORKING URL: {url}")
            sys.exit(0)
    print("\nno working URL found")
    sys.exit(1)


if __name__ == "__main__":
    main()

"""Run recognition on an MP4 file and write an annotated MP4."""

from __future__ import annotations

from pathlib import Path

import cv2

from config import (
    CTX_ID,
    DET_SIZE,
    FACE_DB_PATH,
    INPUT_VIDEO_PATH,
    MODEL_NAME,
    OUTPUT_VIDEO_PATH,
    PROCESS_EVERY_N_FRAMES,
    RECOGNITION_THRESHOLD,
    TRACKER_TYPE,
)
from src.drawing import draw_annotations
from src.face_model import FaceModel
from src.recognizer import FaceRecognizer
from src.tracker import MultiFaceTracker


def process_video() -> None:
    """Process configured input MP4 and save annotated output MP4."""
    input_path = Path(INPUT_VIDEO_PATH)
    output_path = Path(OUTPUT_VIDEO_PATH)
    face_db_path = Path(FACE_DB_PATH)

    if not input_path.exists():
        raise FileNotFoundError(f"input video not found: {input_path}")
    if not face_db_path.exists():
        raise FileNotFoundError(f"face database not found: {face_db_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"cannot create output video: {output_path}")

    frame_idx = 0
    try:
        face_model = FaceModel(MODEL_NAME, CTX_ID, DET_SIZE)
        recognizer = FaceRecognizer(face_model, FACE_DB_PATH, RECOGNITION_THRESHOLD)
        tracker = MultiFaceTracker(TRACKER_TYPE)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % PROCESS_EVERY_N_FRAMES == 0:
                results = recognizer.process_frame(frame)
                tracker.reset(frame, results)
            else:
                results = tracker.update(frame)

            annotated = draw_annotations(frame, results)
            writer.write(annotated)

            frame_idx += 1
            if frame_idx % 100 == 0:
                if total_frames > 0:
                    print(f"Processed {frame_idx}/{total_frames} frames")
                else:
                    print(f"Processed {frame_idx} frames")
    finally:
        cap.release()
        writer.release()

    print(f"Done. Output saved to {output_path}")


if __name__ == "__main__":
    try:
        process_video()
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc

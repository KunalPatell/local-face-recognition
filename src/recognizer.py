"""Face recognition logic and pure frame processing."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.database import load_face_db
from src.face_model import FaceModel, normalize_embedding


def _clip_bbox(bbox: np.ndarray, width: int, height: int) -> list[int]:
    """Clip a bbox to image bounds and return int coordinates."""
    x1, y1, x2, y2 = bbox.astype(np.int32).tolist()
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(0, min(x2, width - 1))
    y2 = max(0, min(y2, height - 1))
    return [x1, y1, x2, y2]


class FaceRecognizer:
    """Recognize detected faces against a local embedding database."""

    def __init__(
        self,
        face_model: FaceModel,
        face_db_path: str,
        threshold: float,
    ) -> None:
        self.face_model = face_model
        self.threshold = threshold

        db = load_face_db(face_db_path)
        self.names: list[str] = db["names"]
        self.db_embeddings: np.ndarray = db["embeddings"].astype(np.float32)

    def recognize_embedding(self, embedding: np.ndarray) -> tuple[str, float]:
        """Return the best matching name and cosine similarity score."""
        live_embedding = normalize_embedding(embedding)
        similarities = np.dot(self.db_embeddings, live_embedding)
        best_idx = int(np.argmax(similarities))
        best_score = float(similarities[best_idx])

        if best_score >= self.threshold:
            return self.names[best_idx], best_score
        return "Unknown", best_score

    def process_frame(self, frame: np.ndarray) -> list[dict[str, Any]]:
        """
        Detect and recognize faces in one OpenCV BGR frame.

        Drawing is intentionally left to src.drawing.draw_annotations().
        """
        height, width = frame.shape[:2]
        faces = self.face_model.get_faces(frame)
        results: list[dict[str, Any]] = []

        for face in faces:
            if not hasattr(face, "bbox") or not hasattr(face, "embedding"):
                continue

            bbox = _clip_bbox(np.asarray(face.bbox), width, height)
            name, score = self.recognize_embedding(face.embedding)
            result: dict[str, Any] = {
                "bbox": bbox,
                "name": name,
                "score": score,
            }

            detection_score = getattr(face, "det_score", None)
            if detection_score is not None:
                result["det_score"] = float(detection_score)

            results.append(result)

        return results

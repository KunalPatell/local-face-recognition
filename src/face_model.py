"""InsightFace model wrapper."""

from __future__ import annotations

from typing import Any

import numpy as np
from insightface.app import FaceAnalysis


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """Return a float32 L2-normalized embedding."""
    embedding_array = np.asarray(embedding, dtype=np.float32)
    norm = np.linalg.norm(embedding_array)
    if norm == 0:
        return embedding_array
    return embedding_array / norm


class FaceModel:
    """Load InsightFace once and expose face detection helpers."""

    def __init__(
        self,
        model_name: str,
        ctx_id: int,
        det_size: tuple[int, int],
        allowed_modules: tuple[str, ...] | None = ("detection", "recognition"),
    ) -> None:
        # buffalo_l ships 5 models (detection, recognition, 2D + 3D landmarks,
        # gender/age). We only read bbox + embedding + det_score, so loading just
        # detection + recognition skips three per-face inferences and cuts CPU
        # with no effect on recognition. Pass allowed_modules=None to load all.
        kwargs: dict[str, Any] = {"name": model_name}
        if allowed_modules is not None:
            kwargs["allowed_modules"] = list(allowed_modules)
        self.app = FaceAnalysis(**kwargs)
        
        try:
            from config import FACE_DETECTION_THRESHOLD
            det_thresh = float(FACE_DETECTION_THRESHOLD)
        except ImportError:
            det_thresh = 0.20

        self.app.prepare(ctx_id=ctx_id, det_size=det_size, det_thresh=det_thresh)

    def get_faces(self, frame: np.ndarray) -> list[Any]:
        """Detect faces in one OpenCV BGR frame."""
        if frame is None:
            raise ValueError("frame cannot be None")
        return list(self.app.get(frame) or [])

    def get_embedding(self, face: Any) -> np.ndarray:
        """Extract and normalize an embedding from an InsightFace face object."""
        if not hasattr(face, "embedding") or face.embedding is None:
            raise ValueError("face object does not contain an embedding")
        return normalize_embedding(face.embedding)

"""Build a local face database from reference_images/person_name/*.jpg."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CTX_ID, DET_SIZE, FACE_DB_PATH, MODEL_NAME, REFERENCE_DIR
from src.database import save_face_db
from src.face_model import FaceModel, normalize_embedding


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


def _largest_face(faces: list[object]) -> object:
    """Select the largest detected face by bounding box area."""
    return max(
        faces,
        key=lambda face: max(0.0, float(face.bbox[2] - face.bbox[0]))
        * max(0.0, float(face.bbox[3] - face.bbox[1])),
    )


def _iter_image_paths(person_dir: Path) -> list[Path]:
    """Return supported image paths inside one person folder."""
    return sorted(
        path
        for path in person_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )


def build_face_db() -> None:
    """Build and save a normalized face database."""
    reference_dir = Path(REFERENCE_DIR)
    if not reference_dir.exists():
        raise FileNotFoundError(f"reference folder not found: {reference_dir}")

    person_dirs = sorted(path for path in reference_dir.iterdir() if path.is_dir())
    if not person_dirs:
        raise RuntimeError(f"no person folders found in {reference_dir}")

    face_model = FaceModel(MODEL_NAME, CTX_ID, DET_SIZE)
    names: list[str] = []
    embeddings: list[np.ndarray] = []

    for person_dir in person_dirs:
        person_embeddings: list[np.ndarray] = []

        for image_path in _iter_image_paths(person_dir):
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Warning: could not read image: {image_path}")
                continue

            faces = face_model.get_faces(image)
            if not faces:
                print(f"Warning: no faces found in image: {image_path}")
                continue

            if len(faces) > 1:
                print(f"Warning: multiple faces in {image_path}; using largest face")

            face = _largest_face(faces)
            if not hasattr(face, "embedding") or face.embedding is None:
                print(f"Warning: no embedding returned for image: {image_path}")
                continue

            person_embeddings.append(normalize_embedding(face.embedding))

        if not person_embeddings:
            print(f"Warning: no valid images for {person_dir.name}; skipping")
            continue

        averaged_embedding = normalize_embedding(np.mean(person_embeddings, axis=0))
        names.append(person_dir.name)
        embeddings.append(averaged_embedding)
        print(f"Loaded person: {person_dir.name}, images used: {len(person_embeddings)}")

    if not names:
        raise RuntimeError("no valid people found; database not created")

    save_face_db(names, np.vstack(embeddings), FACE_DB_PATH)
    print(f"Saved database to {FACE_DB_PATH}")
    print(f"Total identities: {len(names)}")


if __name__ == "__main__":
    try:
        build_face_db()
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc

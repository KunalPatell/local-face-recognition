"""Pickle-backed local face database helpers."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

import numpy as np


def _normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    """Return a float32 L2-normalized embedding."""
    embedding_array = np.asarray(embedding, dtype=np.float32)
    norm = np.linalg.norm(embedding_array)
    if norm == 0:
        return embedding_array
    return embedding_array / norm


def _normalize_embedding_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Normalize each row in a 2D embedding matrix."""
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("embeddings must be a 2D NumPy array")

    normalized_rows = [_normalize_embedding(row) for row in matrix]
    return np.vstack(normalized_rows).astype(np.float32)


def validate_face_db(db: dict[str, Any]) -> bool:
    """Validate the in-memory face database schema."""
    if not isinstance(db, dict):
        raise ValueError("face database must be a dictionary")

    if "names" not in db:
        raise ValueError("face database missing 'names'")
    if "embeddings" not in db:
        raise ValueError("face database missing 'embeddings'")

    names = db["names"]
    embeddings = db["embeddings"]

    if not isinstance(names, list):
        raise ValueError("'names' must be a list")
    if not all(isinstance(name, str) for name in names):
        raise ValueError("all names must be strings")
    if not isinstance(embeddings, np.ndarray):
        raise ValueError("'embeddings' must be a NumPy array")
    if embeddings.ndim != 2:
        raise ValueError("'embeddings' must be a 2D NumPy array")
    if len(names) != embeddings.shape[0]:
        raise ValueError("names and embeddings must have the same length")
    if len(names) == 0:
        raise ValueError("face database is empty")

    return True


def save_face_db(names: list[str], embeddings: np.ndarray, path: str | Path) -> None:
    """Save names and normalized embeddings to a pickle file."""
    db = {
        "names": list(names),
        "embeddings": _normalize_embedding_matrix(embeddings),
    }
    validate_face_db(db)

    db_path = Path(path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with db_path.open("wb") as file:
        pickle.dump(db, file)


def load_face_db(path: str | Path) -> dict[str, Any]:
    """Load and validate a pickle face database."""
    db_path = Path(path)
    if not db_path.exists():
        raise FileNotFoundError(f"face database not found: {db_path}")

    with db_path.open("rb") as file:
        db = pickle.load(file)

    validate_face_db(db)
    db["embeddings"] = _normalize_embedding_matrix(db["embeddings"])
    return db

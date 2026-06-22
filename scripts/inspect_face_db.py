"""Inspect the local pickle face database."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import FACE_DB_PATH
from src.database import load_face_db


def inspect_face_db() -> None:
    """Print face database information."""
    db = load_face_db(FACE_DB_PATH)

    print(f"Face DB path: {FACE_DB_PATH}")
    print(f"Total identities: {len(db['names'])}")
    print(f"Embedding shape: {db['embeddings'].shape}")
    print("Names:")
    for name in db["names"]:
        print(f"- {name}")


if __name__ == "__main__":
    try:
        inspect_face_db()
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc

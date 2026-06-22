"""Build a face database with photometric augmentations to improve robustness.

For each reference image, generate variants that simulate runtime conditions
(brightness/contrast/gamma shifts, blur, JPEG compression, downscale-upscale).
Extract an embedding from each variant. Average all embeddings per person.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import CTX_ID, DET_SIZE, FACE_DB_PATH, MODEL_NAME, REFERENCE_DIR
from src.database import save_face_db
from src.face_model import FaceModel, normalize_embedding


SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def aug_identity(img: np.ndarray) -> np.ndarray:
    return img


def aug_flip(img: np.ndarray) -> np.ndarray:
    return cv2.flip(img, 1)


def aug_brightness(delta: int) -> Callable[[np.ndarray], np.ndarray]:
    def _fn(img: np.ndarray) -> np.ndarray:
        return np.clip(img.astype(np.int16) + delta, 0, 255).astype(np.uint8)
    return _fn


def aug_contrast(alpha: float) -> Callable[[np.ndarray], np.ndarray]:
    def _fn(img: np.ndarray) -> np.ndarray:
        mean = img.mean()
        return np.clip((img.astype(np.float32) - mean) * alpha + mean, 0, 255).astype(np.uint8)
    return _fn


def aug_gamma(gamma: float) -> Callable[[np.ndarray], np.ndarray]:
    inv = 1.0 / gamma
    table = np.array([((i / 255.0) ** inv) * 255 for i in range(256)], dtype=np.uint8)
    def _fn(img: np.ndarray) -> np.ndarray:
        return cv2.LUT(img, table)
    return _fn


def aug_blur(ksize: int) -> Callable[[np.ndarray], np.ndarray]:
    def _fn(img: np.ndarray) -> np.ndarray:
        return cv2.GaussianBlur(img, (ksize, ksize), 0)
    return _fn


def aug_jpeg(quality: int) -> Callable[[np.ndarray], np.ndarray]:
    def _fn(img: np.ndarray) -> np.ndarray:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            return img
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return _fn


def aug_downscale(factor: float) -> Callable[[np.ndarray], np.ndarray]:
    def _fn(img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        sw, sh = max(32, int(w * factor)), max(32, int(h * factor))
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return _fn


def aug_noise(sigma: float) -> Callable[[np.ndarray], np.ndarray]:
    def _fn(img: np.ndarray) -> np.ndarray:
        noise = np.random.normal(0, sigma, img.shape)
        return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return _fn


AUGMENTATIONS: list[tuple[str, Callable[[np.ndarray], np.ndarray]]] = [
    ("orig", aug_identity),
    ("flip", aug_flip),
    ("bright+25", aug_brightness(25)),
    ("bright-25", aug_brightness(-25)),
    ("contrast+", aug_contrast(1.25)),
    ("contrast-", aug_contrast(0.80)),
    ("gamma0.7", aug_gamma(0.7)),
    ("gamma1.4", aug_gamma(1.4)),
    ("blur3", aug_blur(3)),
    ("blur5", aug_blur(5)),
    ("jpeg30", aug_jpeg(30)),
    ("downscale0.25", aug_downscale(0.25)),
    ("downscale0.4", aug_downscale(0.4)),
    ("noise8", aug_noise(8.0)),
]


def _largest_face(faces: list) -> object:
    return max(
        faces,
        key=lambda f: max(0.0, float(f.bbox[2] - f.bbox[0]))
        * max(0.0, float(f.bbox[3] - f.bbox[1])),
    )


def _iter_image_paths(person_dir: Path) -> Iterable[Path]:
    return sorted(
        p for p in person_dir.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS
    )


def extract_embeddings_with_augs(
    face_model: FaceModel,
    image: np.ndarray,
    image_label: str,
) -> list[np.ndarray]:
    embeddings: list[np.ndarray] = []
    for aug_name, aug_fn in AUGMENTATIONS:
        variant = aug_fn(image)
        faces = face_model.get_faces(variant)
        if not faces:
            print(f"    [{image_label}/{aug_name}] no face")
            continue
        face = _largest_face(faces)
        if not hasattr(face, "embedding") or face.embedding is None:
            continue
        embeddings.append(normalize_embedding(face.embedding))
    return embeddings


def build() -> None:
    np.random.seed(0)
    ref_dir = Path(REFERENCE_DIR)
    if not ref_dir.exists():
        raise FileNotFoundError(f"reference folder not found: {ref_dir}")

    person_dirs = sorted(p for p in ref_dir.iterdir() if p.is_dir())
    if not person_dirs:
        raise RuntimeError(f"no person folders in {ref_dir}")

    face_model = FaceModel(MODEL_NAME, CTX_ID, DET_SIZE)
    names: list[str] = []
    mean_embeddings: list[np.ndarray] = []

    for person_dir in person_dirs:
        person_embeddings: list[np.ndarray] = []
        image_paths = list(_iter_image_paths(person_dir))
        print(f"\n=== {person_dir.name} ({len(image_paths)} source images) ===")

        for image_path in image_paths:
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"  skip unreadable: {image_path.name}")
                continue
            print(f"  {image_path.name}")
            variants = extract_embeddings_with_augs(face_model, image, image_path.stem)
            print(f"    embeddings extracted: {len(variants)} / {len(AUGMENTATIONS)}")
            person_embeddings.extend(variants)

        if not person_embeddings:
            print(f"  no embeddings for {person_dir.name}, skipping")
            continue

        mean = normalize_embedding(np.mean(person_embeddings, axis=0))
        names.append(person_dir.name)
        mean_embeddings.append(mean)
        print(f"  total embeddings for {person_dir.name}: {len(person_embeddings)}")

    if not names:
        raise RuntimeError("no valid people")

    save_face_db(names, np.vstack(mean_embeddings), FACE_DB_PATH)
    print(f"\nSaved {FACE_DB_PATH}  identities={len(names)}")


if __name__ == "__main__":
    try:
        build()
    except Exception as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc

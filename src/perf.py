"""Runtime CPU pacing helpers.

The BLAS/OpenMP thread caps are set via environment variables in config.py
(they must precede library import). These two pools — OpenCV and PyTorch — can
be capped at runtime instead, so they live here and are called by the worker
before it loads any models.
"""

from __future__ import annotations


def configure_inference_threads(max_threads: int) -> None:
    """Cap OpenCV and PyTorch thread pools. No-op when ``max_threads`` <= 0."""
    if not max_threads or max_threads <= 0:
        return

    try:
        import cv2

        cv2.setNumThreads(int(max_threads))
    except Exception:
        pass

    try:
        import torch

        torch.set_num_threads(int(max_threads))
    except Exception:
        pass

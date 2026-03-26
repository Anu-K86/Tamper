from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image


def load_rgb_image(path: str | Path) -> Image.Image:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")
    return Image.open(p).convert("RGB")


def pil_to_numpy_rgb(img: Image.Image) -> np.ndarray:
    arr = np.array(img)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image, got shape={arr.shape}")
    return arr


def safe_path_exists(path: Optional[str]) -> bool:
    return bool(path) and Path(path).exists()


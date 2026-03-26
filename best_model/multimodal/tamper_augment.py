from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class TamperAugmentConfig:
    min_patch_frac: float = 0.12
    max_patch_frac: float = 0.35
    feather: int = 7
    p_copy_move: float = 0.6
    p_splice_noise: float = 0.4


def _rand_rect(h: int, w: int, min_frac: float, max_frac: float) -> Tuple[int, int, int, int]:
    area = h * w
    frac = random.uniform(min_frac, max_frac)
    patch_area = max(1, int(area * frac))
    ph = max(8, int(np.sqrt(patch_area)))
    pw = max(8, int(patch_area / ph))
    ph = min(ph, h - 1)
    pw = min(pw, w - 1)
    y0 = random.randint(0, max(0, h - ph))
    x0 = random.randint(0, max(0, w - pw))
    return y0, x0, ph, pw


def _feather_mask(mask: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return mask
    try:
        import cv2  # type: ignore
    except Exception:
        return mask
    k = int(k)
    if k % 2 == 0:
        k += 1
    blurred = cv2.GaussianBlur(mask.astype(np.float32), (k, k), 0)
    mx = float(blurred.max()) if blurred.size else 1.0
    return (blurred / (mx + 1e-6)).clip(0.0, 1.0)


def synthesize_tamper_rgb(img_rgb_uint8: np.ndarray, cfg: TamperAugmentConfig) -> tuple[np.ndarray, np.ndarray]:
    """
    Create a synthetic tampered image + pixel mask (1=tampered).
    This gives you *paired supervision* for segmentation and a reliable tampered class for GAN/classifier training.
    """
    if img_rgb_uint8.dtype != np.uint8:
        raise ValueError("Expected uint8 RGB image")
    if img_rgb_uint8.ndim != 3 or img_rgb_uint8.shape[2] != 3:
        raise ValueError("Expected HxWx3 RGB image")

    h, w, _ = img_rgb_uint8.shape
    y0, x0, ph, pw = _rand_rect(h, w, cfg.min_patch_frac, cfg.max_patch_frac)

    out = img_rgb_uint8.copy()
    mask = np.zeros((h, w), dtype=np.float32)
    mask[y0 : y0 + ph, x0 : x0 + pw] = 1.0

    mode_r = random.random()
    if mode_r < cfg.p_copy_move:
        # Copy-move inside the same image (common forgery).
        sy0, sx0, _, _ = _rand_rect(h, w, cfg.min_patch_frac, cfg.max_patch_frac)
        patch = img_rgb_uint8[sy0 : sy0 + ph, sx0 : sx0 + pw].copy()
        out[y0 : y0 + ph, x0 : x0 + pw] = patch
    else:
        # Splice-like noise/artifact patch.
        patch = img_rgb_uint8[y0 : y0 + ph, x0 : x0 + pw].astype(np.float32)
        noise = np.random.normal(0.0, 18.0, size=patch.shape).astype(np.float32)
        patch = np.clip(patch + noise, 0, 255)
        # Add mild blocky compression artifact simulation
        patch = (np.round(patch / 8.0) * 8.0).clip(0, 255)
        out[y0 : y0 + ph, x0 : x0 + pw] = patch.astype(np.uint8)

    mask = _feather_mask(mask, cfg.feather)
    return out, mask


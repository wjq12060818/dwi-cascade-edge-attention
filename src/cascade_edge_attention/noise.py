from __future__ import annotations

import numpy as np
import cv2


def estimate_foreground_mask(image_u8: np.ndarray) -> np.ndarray:
    blur = cv2.GaussianBlur(image_u8, (3, 3), 0)
    _, threshold = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((5, 5), np.uint8)
    threshold = cv2.morphologyEx(threshold, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = threshold > 0
    if mask.sum() < image_u8.size * 0.01:
        return np.ones_like(image_u8, dtype=bool)
    return mask


def add_rician_noise(image_u8: np.ndarray, target_snr: float, seed: int | None = None) -> np.ndarray:
    """Add Rician magnitude noise, matching the paper's simulation principle."""

    rng = np.random.default_rng(seed)
    image = image_u8.astype(np.float32) / 255.0
    mask = estimate_foreground_mask(image_u8)
    signal = max(float(np.mean(image[mask])), 1e-4)
    sigma = signal / max(float(target_snr), 1e-6)

    real = image + rng.normal(0.0, sigma, image.shape).astype(np.float32)
    imag = rng.normal(0.0, sigma, image.shape).astype(np.float32)
    noisy = np.sqrt(real * real + imag * imag)
    noisy = np.clip(noisy, 0.0, 1.0)
    return (noisy * 255.0).round().astype(np.uint8)


def estimate_snr(image_u8: np.ndarray, background_size: int = 10) -> float:
    image = image_u8.astype(np.float32) / 255.0
    mask = estimate_foreground_mask(image_u8)
    signal = float(np.mean(image[mask]))

    h, w = image.shape
    p = min(background_size, h // 4, w // 4)
    if p <= 1:
        noise_region = image.reshape(-1)
    else:
        noise_region = np.concatenate(
            [image[:p, :p].reshape(-1), image[:p, -p:].reshape(-1), image[-p:, :p].reshape(-1)]
        )
    sigma = float(np.std(noise_region)) / 0.655
    if sigma <= 1e-6:
        return 0.0
    return signal / sigma


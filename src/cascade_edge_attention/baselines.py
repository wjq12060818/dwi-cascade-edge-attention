from __future__ import annotations

import numpy as np


def nlm_denoise_uint8(
    image_u8: np.ndarray,
    h: float = 10.0,
    template_window_size: int = 5,
    search_window_size: int = 15,
) -> np.ndarray:
    import cv2

    return cv2.fastNlMeansDenoising(
        image_u8,
        h=float(h),
        templateWindowSize=int(template_window_size),
        searchWindowSize=int(search_window_size),
    )


def estimate_sigma_mad_corners(image_f01: np.ndarray, patch: int = 32) -> float:
    h, w = image_f01.shape
    p = int(max(4, min(patch, h, w)))
    corners = [
        image_f01[:p, :p],
        image_f01[:p, -p:],
        image_f01[-p:, :p],
        image_f01[-p:, -p:],
    ]
    flat = np.concatenate([x.reshape(-1) for x in corners], axis=0)
    median = np.median(flat)
    sigma = 1.4826 * np.median(np.abs(flat - median))
    return float(max(sigma, 0.0))


def bm4d_denoise_f01(
    image_f01: np.ndarray,
    sigma_f01: float | None = None,
    depth: int = 8,
    profile: str = "np",
) -> np.ndarray:
    try:
        from bm4d import bm4d
    except Exception as exc:
        raise ImportError("Install the optional BM4D dependency with `pip install bm4d`.") from exc

    sigma = estimate_sigma_mad_corners(image_f01) if sigma_f01 is None else float(sigma_f01)
    high = max(float(np.percentile(image_f01, 99.5)), 1e-3)
    scale = 255.0 / high
    image_f255 = np.clip(image_f01 * scale, 0.0, 255.0).astype(np.float32)
    sigma_f255 = sigma * scale

    volume_depth = max(8, int(depth))
    volume = np.repeat(image_f255[..., None], volume_depth, axis=2)
    denoised_volume = bm4d(volume, sigma_f255, profile=profile)
    denoised = denoised_volume[..., volume_depth // 2].astype(np.float32) / scale
    return np.clip(denoised, 0.0, 1.0).astype(np.float32)


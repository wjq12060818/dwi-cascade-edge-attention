from __future__ import annotations

from math import exp

import numpy as np
import torch
import torch.nn.functional as F


def psnr(denoised: torch.Tensor, reference: torch.Tensor, data_range: float = 1.0) -> torch.Tensor:
    mse = F.mse_loss(denoised, reference)
    if mse.item() == 0:
        return torch.tensor(float("inf"), device=denoised.device)
    return 20 * torch.log10(torch.tensor(data_range, device=denoised.device) / torch.sqrt(mse))


def _gaussian_window(window_size: int, channel: int, device) -> torch.Tensor:
    values = [exp(-(x - window_size // 2) ** 2 / float(2 * 1.5**2)) for x in range(window_size)]
    window_1d = torch.tensor(values, dtype=torch.float32, device=device)
    window_2d = window_1d[:, None] * window_1d[None, :]
    window = window_2d[None, None, :, :]
    window = window / window.sum()
    return window.expand(channel, 1, window_size, window_size)


def ssim(
    img1: torch.Tensor,
    img2: torch.Tensor,
    data_range: float = 1.0,
    window_size: int = 11,
    size_average: bool = True,
) -> torch.Tensor:
    channel = img1.size(1) if img1.dim() == 4 else 1
    window = _gaussian_window(window_size, channel, img1.device)

    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / (
        (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    )
    if size_average:
        return ssim_map.mean()
    return ssim_map.mean(1).mean(1).mean(1)


def vif_frequency(reference: np.ndarray, distorted: np.ndarray) -> float:
    """A compact frequency-domain VIF-style score used for experiment logging."""

    ref = np.clip(reference.astype(np.float64), 0.0, 1.0)
    dist = np.clip(distorted.astype(np.float64), 0.0, 1.0)

    ref_fft = np.fft.fftshift(np.fft.fft2(ref))
    dist_fft = np.fft.fftshift(np.fft.fft2(dist))

    ref_mag = np.abs(ref_fft).reshape(-1)
    dist_mag = np.abs(dist_fft).reshape(-1)
    ref_phase = np.angle(ref_fft)
    dist_phase = np.angle(dist_fft)

    corr = np.corrcoef(ref_mag, dist_mag)[0, 1]
    if np.isnan(corr):
        corr = 0.0
    mag_similarity = (corr + 1.0) / 2.0

    phase_diff = np.abs(ref_phase - dist_phase)
    phase_diff = np.mod(phase_diff, 2 * np.pi)
    phase_diff = np.minimum(phase_diff, 2 * np.pi - phase_diff)
    phase_similarity = float(np.mean(1.0 - phase_diff / np.pi))

    return float(max(0.0, 0.6 * mag_similarity + 0.4 * phase_similarity))


def vif_frequency_torch(reference: torch.Tensor, distorted: torch.Tensor) -> torch.Tensor:
    values = []
    for ref, dist in zip(reference.detach().cpu(), distorted.detach().cpu()):
        values.append(vif_frequency(ref.squeeze().numpy(), dist.squeeze().numpy()))
    return torch.tensor(float(np.mean(values)), device=reference.device)


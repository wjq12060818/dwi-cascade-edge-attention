from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
import torch


def load_gray_tensor(path: str | Path, image_size: tuple[int, int] | None = None) -> torch.Tensor:
    image = Image.open(path).convert("L")
    if image_size is not None:
        image = image.resize((image_size[1], image_size[0]), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).unsqueeze(0).unsqueeze(0)


def save_gray_tensor(tensor: torch.Tensor, path: str | Path) -> None:
    out = tensor.detach().cpu().squeeze().clamp(0, 1).numpy()
    image = Image.fromarray((out * 255.0).round().astype(np.uint8), mode="L")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def save_gray_array(array: np.ndarray, path: str | Path) -> None:
    image = Image.fromarray((np.clip(array, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="L")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


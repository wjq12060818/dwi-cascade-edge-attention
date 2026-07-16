from __future__ import annotations

from pathlib import Path
from typing import Optional
import random

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


def _resolve_path(path_value: str, root: Path) -> Path:
    path = Path(str(path_value))
    if path.is_absolute():
        return path
    return root / path


def _load_grayscale(path: Path, image_size: Optional[tuple[int, int]], value_range) -> torch.Tensor:
    image = Image.open(path).convert("L")
    if image_size is not None:
        image = image.resize((image_size[1], image_size[0]), Image.BILINEAR)
    array = np.asarray(image, dtype=np.float32)
    low, high = value_range
    array = (array - float(low)) / max(float(high - low), 1.0)
    array = np.clip(array, 0.0, 1.0)
    return torch.from_numpy(array).unsqueeze(0)


class ManifestDWIDataset(Dataset):
    """Dataset backed by a private CSV manifest.

    Required columns:
    - low_b
    - noisy_high_b
    - target
    """

    def __init__(
        self,
        csv_file: str | Path,
        root: str | Path = "",
        image_size: Optional[tuple[int, int]] = (256, 256),
        value_range=(0, 255),
    ):
        self.csv_file = Path(csv_file)
        self.root = Path(root)
        self.image_size = tuple(image_size) if image_size is not None else None
        self.value_range = value_range
        self.table = pd.read_csv(self.csv_file)

        required = {"low_b", "noisy_high_b", "target"}
        missing = required - set(self.table.columns)
        if missing:
            raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, index: int):
        row = self.table.iloc[index]
        low_b = _load_grayscale(_resolve_path(row["low_b"], self.root), self.image_size, self.value_range)
        noisy = _load_grayscale(
            _resolve_path(row["noisy_high_b"], self.root), self.image_size, self.value_range
        )
        target = _load_grayscale(_resolve_path(row["target"], self.root), self.image_size, self.value_range)
        return torch.cat([low_b, noisy], dim=0), target


class HPDenoiseDataset(Dataset):
    """Compatibility dataset for the original trainmain/hpdataset CSV format.

    Supported column aliases:
    - target: `original_b800` or `target`
    - noisy input: `noisy_b800` or `noisy_high_b`
    - auxiliary low-b input: configurable `aux_col`, default `b0_path`, or `low_b`
    """

    def __init__(
        self,
        csv_file: str | Path,
        value_range=(0, 255),
        random_flip: int = 1,
        is_train: bool = True,
        target_size: tuple[int, int] = (256, 256),
        root_dir: str | Path | None = None,
        aux_col: str = "b0_path",
        aux_missing_strategy: str = "zeros",
        return_extra_paths: bool = False,
    ):
        self.csv_file = Path(csv_file)
        self.root = Path(root_dir) if root_dir else Path("")
        self.value_range = tuple(value_range)
        self.random_flip = bool(random_flip)
        self.is_train = bool(is_train)
        self.target_size = tuple(target_size)
        self.aux_col = aux_col
        self.aux_missing_strategy = aux_missing_strategy
        self.return_extra_paths = return_extra_paths
        self.table = pd.read_csv(self.csv_file, keep_default_na=False, encoding="utf-8-sig").fillna("")

        self.target_col = self._first_existing(["original_b800", "target"])
        self.noisy_col = self._first_existing(["noisy_b800", "noisy_high_b"])
        if self.aux_col not in self.table.columns and "low_b" in self.table.columns:
            self.aux_col = "low_b"
        if self.aux_col not in self.table.columns and self.aux_missing_strategy != "zeros":
            raise KeyError(f"Missing aux column `{self.aux_col}` in {self.csv_file}.")

    def _first_existing(self, candidates: list[str]) -> str:
        for name in candidates:
            if name in self.table.columns:
                return name
        raise KeyError(f"CSV must contain one of these columns: {candidates}.")

    def __len__(self) -> int:
        return len(self.table)

    def _load_optional(self, value: str, fallback: torch.Tensor | None = None) -> torch.Tensor:
        value = str(value).strip()
        if value:
            return _load_grayscale(_resolve_path(value, self.root), self.target_size, self.value_range)
        if self.aux_missing_strategy == "use_noisy" and fallback is not None:
            return fallback.clone()
        if self.aux_missing_strategy == "zeros" and fallback is not None:
            return torch.zeros_like(fallback)
        raise FileNotFoundError("Auxiliary low-b image is missing.")

    def __getitem__(self, index: int):
        row = self.table.iloc[index]
        noisy = _load_grayscale(_resolve_path(row[self.noisy_col], self.root), self.target_size, self.value_range)
        reference = _load_grayscale(_resolve_path(row[self.target_col], self.root), self.target_size, self.value_range)

        aux_value = row[self.aux_col] if self.aux_col in self.table.columns else ""
        aux = self._load_optional(aux_value, fallback=noisy)

        if self.is_train and self.random_flip and random.random() > 0.5:
            noisy = torch.flip(noisy, dims=[2])
            reference = torch.flip(reference, dims=[2])
            aux = torch.flip(aux, dims=[2])

        name = str(row.get("data_name", row.get("case_id", Path(str(row[self.noisy_col])).name)))
        sample = {
            "combined_input": torch.cat([aux, noisy], dim=0),
            "noisy_b800": noisy,
            "reference_b800": reference,
            "aux": aux,
            "data_name": name,
        }
        if self.return_extra_paths:
            for col in self.table.columns:
                if col.endswith("_path") or col in {self.target_col, self.noisy_col, self.aux_col}:
                    sample[col] = row[col]
        return sample

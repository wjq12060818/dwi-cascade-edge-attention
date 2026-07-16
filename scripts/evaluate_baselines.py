from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from PIL import Image
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from cascade_edge_attention.baselines import bm4d_denoise_f01, nlm_denoise_uint8
from cascade_edge_attention.metrics import psnr, ssim, vif_frequency
from cascade_edge_attention.io import save_gray_array


def resolve_path(value: str, root: Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else root / path


def load_image_f01(path: Path, image_size: tuple[int, int]) -> np.ndarray:
    image = Image.open(path).convert("L").resize((image_size[1], image_size[0]), Image.BILINEAR)
    return np.asarray(image, dtype=np.float32) / 255.0


def tensor4(array: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(array).float().unsqueeze(0).unsqueeze(0)


def calc_metrics(output: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    output_t = tensor4(output)
    reference_t = tensor4(reference)
    return {
        "psnr": float(psnr(output_t, reference_t).item()),
        "ssim": float(ssim(output_t, reference_t).item()),
        "vif": float(vif_frequency(reference, output)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate traditional denoising baselines.")
    parser.add_argument("--config", default="configs/baselines.yaml")
    parser.add_argument("--method", choices=["nlm", "bm4d"], default="nlm")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    root = Path(data_cfg.get("root", ""))
    image_size = tuple(data_cfg.get("image_size", [256, 256]))
    table = pd.read_csv(data_cfg["val_csv"])
    output_dir = Path(cfg.get("output_dir", "outputs/baselines")) / args.method
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for idx, row in table.iterrows():
        noisy = load_image_f01(resolve_path(row["noisy_high_b"], root), image_size)
        reference = load_image_f01(resolve_path(row["target"], root), image_size)

        if args.method == "nlm":
            params = cfg.get("nlm", {})
            noisy_u8 = (noisy * 255.0).round().astype(np.uint8)
            denoised_u8 = nlm_denoise_uint8(noisy_u8, **params)
            denoised = denoised_u8.astype(np.float32) / 255.0
        else:
            params = cfg.get("bm4d", {})
            denoised = bm4d_denoise_f01(
                noisy,
                sigma_f01=params.get("sigma_f01"),
                depth=int(params.get("depth", 8)),
                profile=str(params.get("profile", "np")),
            )

        stem = Path(str(row.get("case_id", f"case_{idx:05d}"))).stem
        save_gray_array(denoised, output_dir / f"{stem}_{args.method}.png")
        values = calc_metrics(denoised, reference)
        rows.append({"case_id": stem, "method": args.method, **values})

    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "metrics.csv", index=False)
    print(result[["psnr", "ssim", "vif"]].mean().to_string())


if __name__ == "__main__":
    main()


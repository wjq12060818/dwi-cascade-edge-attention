from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from cascade_edge_attention import CascadeEdgeAttentionDenoiser
from cascade_edge_attention.io import load_gray_tensor, save_gray_tensor


def resolve_path(value: str, root: Path) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else root / path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Cascade Edge-Attention DWI denoising.")
    parser.add_argument("--config", default="configs/paper_default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output_dir", default="outputs/inference")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = CascadeEdgeAttentionDenoiser(**cfg["model"]).to(device)
    model.load_state_dict(checkpoint.get("model_state", checkpoint))
    model.eval()

    table = pd.read_csv(args.manifest)
    data_root = Path(cfg.get("data", {}).get("root", ""))
    image_size = tuple(cfg.get("data", {}).get("image_size", [256, 256]))
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        for idx, row in table.iterrows():
            low_b = load_gray_tensor(resolve_path(row["low_b"], data_root), image_size).to(device)
            noisy = load_gray_tensor(resolve_path(row["noisy_high_b"], data_root), image_size).to(device)
            final, coarse = model(noisy, low_b, return_stage1=True)
            stem = Path(str(row.get("case_id", f"case_{idx:05d}"))).stem
            save_gray_tensor(final, output_dir / f"{stem}_final.png")
            save_gray_tensor(coarse, output_dir / f"{stem}_coarse.png")


if __name__ == "__main__":
    main()


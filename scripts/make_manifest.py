from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def collect_images(folder: Path) -> dict[str, Path]:
    images = {}
    for path in folder.rglob("*"):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
            images[path.stem] = path
    return images


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a private training manifest from paired folders.")
    parser.add_argument("--low_b_dir", required=True)
    parser.add_argument("--noisy_high_b_dir", required=True)
    parser.add_argument("--target_dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    low_b = collect_images(Path(args.low_b_dir))
    noisy = collect_images(Path(args.noisy_high_b_dir))
    target = collect_images(Path(args.target_dir))
    shared = sorted(set(low_b) & set(noisy) & set(target))

    rows = [
        {
            "case_id": key,
            "low_b": str(low_b[key]),
            "noisy_high_b": str(noisy[key]),
            "target": str(target[key]),
        }
        for key in shared
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Wrote {len(rows)} paired rows to {output}")


if __name__ == "__main__":
    main()

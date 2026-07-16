from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image
import tqdm
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from cascade_edge_attention.data import HPDenoiseDataset
from cascade_edge_attention.metrics import ssim, vif_frequency_torch
from cascade_edge_attention.model import TwoStageMSELoss, modeltrain


def get_config(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(opts, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(opts, f, allow_unicode=True, sort_keys=False)


def psnr(denoised, reference, data_range=1.0):
    mse = F.mse_loss(denoised, reference)
    if mse.item() == 0:
        return float("inf")
    return (20 * torch.log10(torch.tensor(data_range, device=denoised.device) / torch.sqrt(mse))).item()


def setup_dataloader(opts, mode="train"):
    ds_cfg = opts.get("dataset", {}) or {}
    if isinstance(ds_cfg, dict) and (mode in ds_cfg) and isinstance(ds_cfg[mode], dict):
        dataset_opts = ds_cfg[mode]
    else:
        dataset_type = ds_cfg.get("dataset_type", mode)
        dataset_opts = ds_cfg.get(dataset_type, ds_cfg)

    target_size = (opts["image_size"]["height"], opts["image_size"]["width"])
    dataset = HPDenoiseDataset(
        csv_file=dataset_opts["csv_file"],
        value_range=tuple(dataset_opts.get("range", [0, 255])),
        random_flip=1 if mode == "train" else 0,
        is_train=(mode == "train"),
        target_size=target_size,
        root_dir=dataset_opts.get("root_dir", None),
        aux_col=dataset_opts.get("aux_col", "b0_path"),
        aux_missing_strategy=dataset_opts.get("aux_missing_strategy", "zeros"),
        return_extra_paths=False,
    )

    return DataLoader(
        dataset,
        batch_size=opts["batch_size"],
        num_workers=opts["num_workers"],
        shuffle=(mode == "train"),
        pin_memory=True,
        drop_last=False,
    )


def build_loss(opts, device):
    cfg = (opts.get("loss", {}) or {}).get("two_stage", {}) or {}
    return TwoStageMSELoss(**cfg).to(device)


@torch.no_grad()
def eval_mean_metrics(model, loader, device, split: str, epoch: int):
    assert split in ("train", "test")
    model.eval()

    init_psnr_list, init_ssim_list, init_vif_list = [], [], []
    s2_psnr_list, s2_ssim_list, s2_vif_list = [], [], []
    s1_psnr_list, s1_ssim_list, s1_vif_list = [], [], []

    for batch in loader:
        noisy = batch["noisy_b800"].to(device)
        ref = batch["reference_b800"].to(device)
        x = batch["combined_input"].to(device)

        pred = model(x, return_stage1=True)
        if isinstance(pred, (tuple, list)):
            stage2 = pred[0]
            stage1 = pred[1] if len(pred) > 1 else None
        else:
            stage2 = pred
            stage1 = None

        noisy_c = noisy.clamp(0, 1)
        ref_c = ref.clamp(0, 1)
        stage2_c = stage2.clamp(0, 1)
        stage1_c = stage1.clamp(0, 1) if stage1 is not None else None

        bsz = noisy_c.size(0)
        for i in range(bsz):
            init_psnr_list.append(psnr(noisy_c[i], ref_c[i]))
            init_ssim_list.append(ssim(noisy_c[i].unsqueeze(0), ref_c[i].unsqueeze(0)).item())
            init_vif_list.append(vif_frequency_torch(ref_c[i].unsqueeze(0), noisy_c[i].unsqueeze(0)).item())

            s2_psnr_list.append(psnr(stage2_c[i], ref_c[i]))
            s2_ssim_list.append(ssim(stage2_c[i].unsqueeze(0), ref_c[i].unsqueeze(0)).item())
            s2_vif_list.append(vif_frequency_torch(ref_c[i].unsqueeze(0), stage2_c[i].unsqueeze(0)).item())

            if stage1_c is not None:
                s1_psnr_list.append(psnr(stage1_c[i], ref_c[i]))
                s1_ssim_list.append(ssim(stage1_c[i].unsqueeze(0), ref_c[i].unsqueeze(0)).item())
                s1_vif_list.append(vif_frequency_torch(ref_c[i].unsqueeze(0), stage1_c[i].unsqueeze(0)).item())

    out = {
        "epoch": int(epoch),
        "split": split,
        "init_psnr": float(np.mean(init_psnr_list)) if init_psnr_list else np.nan,
        "init_ssim": float(np.mean(init_ssim_list)) if init_ssim_list else np.nan,
        "init_vif": float(np.mean(init_vif_list)) if init_vif_list else np.nan,
        "stage2_psnr": float(np.mean(s2_psnr_list)) if s2_psnr_list else np.nan,
        "stage2_ssim": float(np.mean(s2_ssim_list)) if s2_ssim_list else np.nan,
        "stage2_vif": float(np.mean(s2_vif_list)) if s2_vif_list else np.nan,
    }
    if s1_psnr_list:
        out.update(
            {
                "stage1_psnr": float(np.mean(s1_psnr_list)),
                "stage1_ssim": float(np.mean(s1_ssim_list)),
                "stage1_vif": float(np.mean(s1_vif_list)),
            }
        )
    return out


def plot_total_curves(history_df: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)

    def _plot(ycol: str, title: str | None = None):
        if ycol not in history_df.columns:
            return
        plt.figure()
        plt.plot(history_df["epoch"].values, history_df[ycol].values, label=ycol)
        plt.xlabel("epoch")
        plt.ylabel(ycol)
        if title:
            plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / f"curve_{ycol}.png")
        plt.close()

    _plot("train_total", "Train total loss")
    for metric in [
        "stage2_psnr",
        "stage2_ssim",
        "stage2_vif",
        "init_psnr",
        "init_ssim",
        "init_vif",
        "stage1_psnr",
        "stage1_ssim",
        "stage1_vif",
    ]:
        _plot(metric)


@torch.no_grad()
def export_best_epoch_test_outputs(best_epoch: int, model, test_loader, device, run_dir: Path):
    model.eval()
    out_dir = run_dir / "best_epoch_test"
    stage1_dir = out_dir / "stage1"
    stage2_dir = out_dir / "stage2"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    stage2_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    name_counts = {}
    for batch in tqdm.tqdm(test_loader, desc=f"Export BEST epoch={best_epoch} test outputs"):
        noisy = batch["noisy_b800"].to(device)
        ref = batch["reference_b800"].to(device)
        x = batch["combined_input"].to(device)
        names = batch.get("data_name", [f"sample_{i}" for i in range(noisy.size(0))])

        pred = model(x, return_stage1=True)
        if isinstance(pred, (tuple, list)):
            stage2 = pred[0]
            stage1 = pred[1] if len(pred) > 1 else None
        else:
            stage2 = pred
            stage1 = None

        noisy_c = noisy.clamp(0, 1)
        ref_c = ref.clamp(0, 1)
        stage2_c = stage2.clamp(0, 1)
        stage1_c = stage1.clamp(0, 1) if stage1 is not None else None

        for i in range(noisy.size(0)):
            base = Path(str(names[i])).name
            if Path(base).suffix == "":
                base = base + ".png"

            count = name_counts.get(base, 0)
            name_counts[base] = count + 1
            out_name = base if count == 0 else f"{Path(base).stem}_{count}{Path(base).suffix}"

            if stage1_c is not None:
                save_image(stage1_c[i].detach().cpu(), stage1_dir / out_name)
            save_image(stage2_c[i].detach().cpu(), stage2_dir / out_name)

            row = {
                "best_epoch": int(best_epoch),
                "filename": out_name,
                "init_psnr": psnr(noisy_c[i], ref_c[i]),
                "init_ssim": ssim(noisy_c[i].unsqueeze(0), ref_c[i].unsqueeze(0)).item(),
                "init_vif": vif_frequency_torch(ref_c[i].unsqueeze(0), noisy_c[i].unsqueeze(0)).item(),
                "stage2_psnr": psnr(stage2_c[i], ref_c[i]),
                "stage2_ssim": ssim(stage2_c[i].unsqueeze(0), ref_c[i].unsqueeze(0)).item(),
                "stage2_vif": vif_frequency_torch(ref_c[i].unsqueeze(0), stage2_c[i].unsqueeze(0)).item(),
            }
            if stage1_c is not None:
                row.update(
                    {
                        "stage1_psnr": psnr(stage1_c[i], ref_c[i]),
                        "stage1_ssim": ssim(stage1_c[i].unsqueeze(0), ref_c[i].unsqueeze(0)).item(),
                        "stage1_vif": vif_frequency_torch(ref_c[i].unsqueeze(0), stage1_c[i].unsqueeze(0)).item(),
                    }
                )
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "per_image_best_test.csv", index=False)

    summary = {"best_epoch": int(best_epoch)}
    for col in df.columns:
        if col not in ("best_epoch", "filename"):
            summary[col] = float(df[col].mean())
    with open(out_dir / "summary_best_test.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)


def train_model(opts, run_dir: Path, device):
    train_loader = setup_dataloader(opts, "train")
    test_loader = setup_dataloader(opts, "test")

    model = modeltrain(opts["learn"], opts["loss"], **opts["model"]).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=opts["learn"]["lr"],
        weight_decay=opts["learn"].get("weight_decay", 0.0001),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)
    loss_fn = build_loss(opts, device)

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "curves").mkdir(parents=True, exist_ok=True)
    (run_dir / "history").mkdir(parents=True, exist_ok=True)

    history_rows = []
    best_epoch = -1
    best_psnr = -1.0
    best_state = None
    best_ckpt_path = run_dir / "model_best.pt"

    num_epochs = int(opts["num_epochs"])
    test_every = int(opts.get("test_every", opts.get("test_interval", 1)))

    for epoch in range(1, num_epochs + 1):
        model.train()
        total_loss_sum = 0.0

        pbar = tqdm.tqdm(train_loader, desc=f"Train epoch {epoch}/{num_epochs}")
        for batch in pbar:
            ref = batch["reference_b800"].to(device)
            x = batch["combined_input"].to(device)

            stage2, stage1 = model(x, return_stage1=True)
            optimizer.zero_grad(set_to_none=True)
            loss_dict = loss_fn(stage2, stage1, ref)
            loss = loss_dict["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss_sum += float(loss.item())
            pbar.set_postfix({"total": float(loss.item())})

        train_total = total_loss_sum / max(len(train_loader), 1)
        scheduler.step(train_total)
        row = {"epoch": int(epoch), "train_total": float(train_total)}

        if (epoch % test_every == 0) or (epoch == num_epochs):
            test_metrics = eval_mean_metrics(model, test_loader, device, split="test", epoch=epoch)
            for key, value in test_metrics.items():
                if key not in ("epoch", "split"):
                    row[key] = value
            cur_test_psnr = float(test_metrics.get("stage2_psnr", -1.0))
            print(f"[Epoch {epoch}] train_total={train_total:.6f} | TEST stage2_psnr={cur_test_psnr:.4f}")

            if cur_test_psnr > best_psnr:
                best_psnr = cur_test_psnr
                best_epoch = int(epoch)
                best_state = copy.deepcopy(model.state_dict())
                torch.save(
                    {
                        "epoch": best_epoch,
                        "best_stage2_psnr": best_psnr,
                        "model_state_dict": best_state,
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    best_ckpt_path,
                )
        else:
            print(f"[Epoch {epoch}] train_total={train_total:.6f} (skip test eval)")

        history_rows.append(row)
        pd.DataFrame(history_rows).sort_values("epoch").to_csv(
            run_dir / "history" / "train_history.csv", index=False
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    history_df = pd.DataFrame(history_rows).sort_values("epoch")
    plot_total_curves(history_df, run_dir / "curves")
    print(f"[Done] Best epoch = {best_epoch}, best TEST stage2_psnr = {best_psnr:.4f}")
    return best_epoch, best_ckpt_path if best_ckpt_path.exists() else None, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    parser.add_argument("--config", default="configs/paper_default.yaml")
    parser.add_argument("--run_name", default="denoise_result")
    args = parser.parse_args()

    opts = get_config(args.config)
    run_dir = Path(opts["checkpoints_dir"]) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(opts, run_dir / "options.yaml")

    device = torch.device("cuda:0" if opts.get("use_gpu", True) and torch.cuda.is_available() else "cpu")
    test_loader = setup_dataloader(opts, "test")

    if args.mode == "train":
        best_epoch, _, model = train_model(opts, run_dir, device)
        export_best_epoch_test_outputs(best_epoch, model, test_loader, device, run_dir)
    else:
        best_ckpt = run_dir / "model_best.pt"
        if not best_ckpt.exists():
            raise FileNotFoundError(f"Missing checkpoint: {best_ckpt}")
        ckpt = torch.load(best_ckpt, map_location="cpu")
        best_epoch = int(ckpt.get("epoch", -1))
        model = modeltrain(opts["learn"], opts["loss"], **opts["model"]).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        export_best_epoch_test_outputs(best_epoch, model, test_loader, device, run_dir)


if __name__ == "__main__":
    main()

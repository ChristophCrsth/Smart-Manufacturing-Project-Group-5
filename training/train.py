from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.dataset_crpd_imgs import ToolWearSegmentationDataset, SegDatasetConfig  # entropy-cropping dataset
from model.unetpp import build_model
from training.train_loop import fit, validate
from utils import grouped_split_by_edge_id


def list_pairs(images_dir: str | Path, masks_dir: str | Path) -> Tuple[List[str], List[str]]:
    """
    Pair images with masks by filename (same name in both folders).
    Example:
      images_dir/img_001.png
      masks_dir/img_001.png
    """
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)

    img_paths = sorted([p for p in images_dir.glob("*") if p.is_file()])
    if not img_paths:
        raise FileNotFoundError(f"No images found in: {images_dir}")

    imgs: List[str] = []
    msks: List[str] = []

    for img_p in img_paths:
        msk_p = masks_dir / img_p.name
        if not msk_p.exists():
            raise FileNotFoundError(f"Mask missing for image '{img_p.name}' (expected {msk_p})")
        imgs.append(str(img_p))
        msks.append(str(msk_p))

    return imgs, msks


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train U-Net++ and evaluate on test split (grouped by edge_id).")

    # data
    p.add_argument("--images_dir", type=str, default="data/processed/images", help="Folder containing ALL images")
    p.add_argument("--masks_dir", type=str, default="data/processed/masks", help="Folder containing ALL masks")
    p.add_argument("--image_size", type=int, default=512, help="Crop size (square). Must match training setup.")
    p.add_argument("--num_classes", type=int, default=6)

    # split
    p.add_argument("--train_ratio", type=float, default=0.8)
    p.add_argument("--val_ratio", type=float, default=0.1)
    p.add_argument("--test_ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)

    # model
    p.add_argument("--encoder_name", type=str, default="efficientnet-b0")
    p.add_argument("--encoder_weights", type=str, default="imagenet", help="'imagenet' or 'None'")

    # training
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--num_workers", type=int, default=4)

    # outputs
    p.add_argument("--outputs_dir", type=str, default="outpiuts")  # keep your current folder name
    p.add_argument("--run_name", type=str, default=None)

    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) Load all pairs
    all_imgs, all_msks = list_pairs(args.images_dir, args.masks_dir)

    # 2) Split by edge_id (no leakage across angles of same edge)
    splits = grouped_split_by_edge_id(
        all_imgs,
        all_msks,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )
    train_imgs, train_msks = splits["train"]
    val_imgs, val_msks = splits["val"]
    test_imgs, test_msks = splits["test"]

    print("Split sizes (images):")
    print(f"  train: {len(train_imgs)}")
    print(f"  val:   {len(val_imgs)}")
    print(f"  test:  {len(test_imgs)}")

    # 3) Datasets / loaders (entropy crop -> fixed size)
    ds_cfg = SegDatasetConfig(
        image_size=(args.image_size, args.image_size),
        num_classes=args.num_classes,
        background_id=0,
        normalize=True,
    )

    train_ds = ToolWearSegmentationDataset(train_imgs, train_msks, ds_cfg)
    val_ds = ToolWearSegmentationDataset(val_imgs, val_msks, ds_cfg)
    test_ds = ToolWearSegmentationDataset(test_imgs, test_msks, ds_cfg)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.startswith("cuda"),
    )

    # 4) Build model
    enc_w = None if args.encoder_weights.lower() == "none" else args.encoder_weights
    model = build_model(
        num_classes=args.num_classes,
        encoder_name=args.encoder_name,
        encoder_weights=enc_w,
        in_channels=3,
    ).to(device)

    # 5) Loss/optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    scaler = torch.cuda.amp.GradScaler() if device.startswith("cuda") else None

    # 6) Outputs
    run_name = args.run_name or time.strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = Path(args.outputs_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # 7) Train with val each epoch (saves best.pt + last.pt)
    fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        num_classes=args.num_classes,
        epochs=args.epochs,
        run_dir=run_dir,
        scaler=scaler,
        scheduler=None,
    )

    # 8) Evaluate best checkpoint on TEST split
    best_ckpt = run_dir / "checkpoints" / "best.pt"
    if not best_ckpt.exists():
        raise FileNotFoundError(f"Expected best checkpoint at: {best_ckpt}")

    state = torch.load(best_ckpt, map_location=device)
    model.load_state_dict(state["model_state"], strict=True)

    test_metrics = validate(
        model=model,
        loader=test_loader,
        criterion=criterion,
        device=device,
        num_classes=args.num_classes,
    )

    print("\n=== TEST RESULTS (best.pt) ===")
    print(f"test_loss: {test_metrics['val_loss']:.4f}")
    print(f"test_mIoU: {test_metrics['miou']:.4f}")
    print("test_IoU_per_class:")
    for i, v in enumerate(test_metrics["iou_per_class"]):
        print(f"  class {i}: {v:.4f}" if v == v else f"  class {i}: nan")

    # Also write to a file for the report
    with open(run_dir / "test_metrics.txt", "w") as f:
        f.write("=== TEST RESULTS (best.pt) ===\n")
        f.write(f"test_loss: {test_metrics['val_loss']:.6f}\n")
        f.write(f"test_mIoU: {test_metrics['miou']:.6f}\n")
        f.write("test_IoU_per_class:\n")
        for i, v in enumerate(test_metrics["iou_per_class"]):
            f.write(f"  class {i}: {v:.6f}\n")

    print(f"\nSaved run to: {run_dir}")


if __name__ == "__main__":
    main()

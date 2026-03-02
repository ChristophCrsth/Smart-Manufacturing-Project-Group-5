from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _nanmean(x: torch.Tensor) -> torch.Tensor:
    mask = ~torch.isnan(x)
    if mask.sum() == 0:
        return torch.tensor(float("nan"), device=x.device)
    return x[mask].mean()


@torch.no_grad()
def _iou_micro_sums(
    preds: torch.Tensor, targets: torch.Tensor, num_classes: int
) -> tuple[torch.Tensor, torch.Tensor]:
    inter = torch.zeros(num_classes, device=preds.device, dtype=torch.float32)
    union = torch.zeros(num_classes, device=preds.device, dtype=torch.float32)
    for c in range(num_classes):
        p = preds == c
        t = targets == c
        inter[c] += (p & t).sum().float()
        union[c] += (p | t).sum().float()
    return inter, union


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
) -> float:
    model.train()
    total_loss = 0.0
    n_batches = 0
    use_amp = scaler is not None and device.startswith("cuda")

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.cuda.amp.autocast():
                logits = model(images)
                loss = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: str,
    num_classes: int,
) -> Dict[str, object]:
    model.eval()
    total_loss = 0.0
    n_batches = 0

    inter_total = torch.zeros(num_classes, device=device, dtype=torch.float32)
    union_total = torch.zeros(num_classes, device=device, dtype=torch.float32)

    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, masks)

        total_loss += float(loss.item())
        n_batches += 1

        preds = torch.argmax(logits, dim=1)  # [B,H,W]
        inter, union = _iou_micro_sums(preds, masks, num_classes)
        inter_total += inter
        union_total += union

    val_loss = total_loss / max(n_batches, 1)

    iou = torch.full((num_classes,), float("nan"), device=device, dtype=torch.float32)
    present = union_total > 0
    iou[present] = inter_total[present] / union_total[present]
    miou = float(_nanmean(iou).item())

    return {
        "val_loss": val_loss,
        "miou": miou,
        "iou_per_class": [float(x) for x in iou.detach().cpu().tolist()],
    }


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: str,
    num_classes: int,
    epochs: int,
    run_dir: str | Path,
    scaler: Optional[torch.cuda.amp.GradScaler] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
) -> None:
    """
    Regular training loop:
      for epoch in 1..epochs:
        train
        validate
        save metrics
        checkpoint best by val mIoU
      save last
    """
    run_dir = Path(run_dir)
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = run_dir / "metrics.csv"
    if not metrics_path.exists():
        with open(metrics_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                ["epoch", "train_loss", "val_loss", "val_mIoU"]
                + [f"val_IoU_class_{i}" for i in range(num_classes)]
            )

    best_miou = -1.0

    for epoch in range(1, epochs + 1):
        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            criterion=criterion,
            device=device,
            scaler=scaler,
        )

        val_metrics = validate(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            num_classes=num_classes,
        )

        if scheduler is not None:
            # common patterns:
            # - StepLR: scheduler.step()
            # - ReduceLROnPlateau: scheduler.step(val_metrics["val_loss"]) or miou
            try:
                scheduler.step(val_metrics["miou"])
            except TypeError:
                scheduler.step()

        val_loss = float(val_metrics["val_loss"])
        miou = float(val_metrics["miou"])
        iou_per_class: List[float] = list(val_metrics["iou_per_class"])

        # Console logging (simple)
        iou_str = ", ".join([f"{x:.3f}" if x == x else "nan" for x in iou_per_class])
        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | val_mIoU={miou:.4f} | "
            f"IoU=[{iou_str}]"
        )

        # Write metrics
        with open(metrics_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, val_loss, miou] + iou_per_class)

        # Save best checkpoint by mIoU
        if miou > best_miou:
            best_miou = miou
            torch.save(
                {"epoch": epoch, "model_state": model.state_dict(), "val_mIoU": best_miou},
                ckpt_dir / "best.pt",
            )

    # Save last checkpoint
    torch.save(
        {"epoch": epochs, "model_state": model.state_dict(), "val_mIoU": best_miou},
        ckpt_dir / "last.pt",
    )

    print(f"Training finished. Best val mIoU: {best_miou:.4f}")

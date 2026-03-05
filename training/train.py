from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import sys
sys.path.insert(0, "/home/andrii/Documents/Smart_Manufacturing_Group_5_Project/Smart-Manufacturing-Project-Group-5")
from data.dataset import ToolWearSegmentationDataset, make_image_mask_pairs
from data.augmentations import SimpleSegAugment
from model.unetpp import build_model
from training.train_loop import fit, validate


def take(lst, idxs):
    return [lst[i] for i in idxs]

def main() -> None:
    
    # 1) Config
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("Using CPU")

    images_dir = "/home/andrii/Documents/Smart_Manufacturing_Group_5_Project/Data/images"

    masks_dir = "/home/andrii/Documents/Smart_Manufacturing_Group_5_Project/Data/seg_masks"

    num_classes = 3  
    batch_size = 6
    num_epochs = 30
    learning_rate = 0.001

    # 2) Make pairs
    imgs, masks = make_image_mask_pairs(images_dir, mask_dir=masks_dir)

    # 3) Split by indices (so each split can have its own transform)
    splits = (0.7, 0.15, 0.15)
    seed = 42

    n = len(imgs)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=g).tolist()

    n_train = int(splits[0] * n)
    n_val   = int(splits[1] * n)

    train_idx = perm[:n_train]
    val_idx   = perm[n_train:n_train + n_val]
    test_idx  = perm[n_train + n_val:]

    train_tf = SimpleSegAugment()  # make this your rotation/jitter/gamma/noise/blur

    train_ds = ToolWearSegmentationDataset(
        take(imgs, train_idx),
        take(masks, train_idx),
        transform=train_tf,
        repeat=10,      
    )

    val_ds = ToolWearSegmentationDataset(
        take(imgs, val_idx),
        take(masks, val_idx),
        transform=None
    )

    test_ds = ToolWearSegmentationDataset(
        take(imgs, test_idx),
        take(masks, test_idx),
        transform=None
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False)
    """
    imgs, masks = make_image_mask_pairs(images_dir, mask_dir=masks_dir)
    dataset = ToolWearSegmentationDataset(imgs, masks, normalize=True)

    # 3) Split into train/val/test
    splits = (0.7,0.15,0.15)

    train_ds, val_ds, test_ds = random_split(dataset, [int(splits[0]*len(dataset)), int(splits[1]*len(dataset)), len(dataset) - int(splits[0]*len(dataset)) - int(splits[1]*len(dataset))], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds,batch_size=batch_size,shuffle=True)
    val_loader = DataLoader(val_ds,batch_size=batch_size,shuffle=False)
    test_loader = DataLoader(test_ds,batch_size=batch_size,shuffle=False)
    """
    # 4) Build model
    model = build_model(num_classes= num_classes, in_channels=3).to(device)

    # 5) Loss/optimizer
    weights = torch.tensor([1.0, 2.0, 20.0], device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    # 6) Outputs
    run_name = "Unetpp_pretrained"
    run_dir = Path("/home/andrii/Documents/Smart_Manufacturing_Group_5_Project/model") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        num_classes=num_classes,
        epochs=num_epochs,
        run_dir=run_dir,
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
        num_classes=3,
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
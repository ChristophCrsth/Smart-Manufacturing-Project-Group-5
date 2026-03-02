# data/dataset.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class SegDatasetConfig:
    image_size: Tuple[int, int] = (512, 512)  # (H, W)
    normalize: bool = True
    mean: Tuple[float, float, float] = IMAGENET_MEAN
    std: Tuple[float, float, float] = IMAGENET_STD


class ToolWearSegmentationDataset(Dataset):
    """
    Minimal segmentation dataset.

    Expects:
      - images: RGB images
      - masks: single-channel masks with integer class IDs (0..K-1)

    Returns:
      image: FloatTensor [3, H, W]
      mask:  LongTensor  [H, W]
    """

    def __init__(
        self,
        image_paths: List[str | Path],
        mask_paths: List[str | Path],
        cfg: Optional[SegDatasetConfig] = None,
    ) -> None:
        if len(image_paths) != len(mask_paths):
            raise ValueError("image_paths and mask_paths must have the same length.")

        self.image_paths = [Path(p) for p in image_paths]
        self.mask_paths = [Path(p) for p in mask_paths]
        self.cfg = cfg or SegDatasetConfig()

    def __len__(self) -> int:
        return len(self.image_paths)

    def _load_image(self, path: Path) -> Image.Image:
        # Convert to RGB to guarantee 3 channels
        return Image.open(path).convert("RGB")

    def _load_mask(self, path: Path) -> Image.Image:
        # IMPORTANT: do NOT convert mask to RGB
        # If your mask is stored as single-channel PNG with class IDs,
        # this keeps values intact.
        return Image.open(path)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]
        msk_path = self.mask_paths[idx]

        img = self._load_image(img_path)
        msk = self._load_mask(msk_path)

        H, W = self.cfg.image_size

        # Resize:
        # - image: bilinear is fine
        # - mask: nearest is REQUIRED to keep integer class IDs
        img = img.resize((W, H), resample=Image.BILINEAR)
        msk = msk.resize((W, H), resample=Image.NEAREST)

        # To numpy
        img_np = np.array(img, dtype=np.float32) / 255.0  # [H,W,3] float
        msk_np = np.array(msk, dtype=np.int64)            # [H,W] int

        # If a mask accidentally loads as RGB (H,W,3), fix it early
        if msk_np.ndim == 3:
            raise ValueError(
                f"Mask at {msk_path} has 3 channels. "
                "Expected a single-channel mask with class IDs."
            )

        # Normalize image
        if self.cfg.normalize:
            mean = np.array(self.cfg.mean, dtype=np.float32)
            std = np.array(self.cfg.std, dtype=np.float32)
            img_np = (img_np - mean) / std

        # HWC -> CHW
        img_np = np.transpose(img_np, (2, 0, 1))

        image = torch.from_numpy(img_np).float()      # [3,H,W]
        mask = torch.from_numpy(msk_np).long()        # [H,W]

        return image, mask
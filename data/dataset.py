# data/dataset.py
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


IMAGE_SIZE = (768,768)  


def make_image_mask_pairs(
    image_dir: str | Path,
    mask_dir: Optional[str | Path] = None,
    mask_suffix: str = "_segmask",
    image_exts: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".tif", ".tiff"),
) -> Tuple[List[Path], List[Path]]:
    """Scan `image_dir` for images and find corresponding masks in `mask_dir`.

    The mask for an image named `NAME.ext` is expected to be named
    `NAME{mask_suffix}{ext}` (or with a different ext). Images without a
    matching mask are skipped.
    """
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir) if mask_dir is not None else image_dir

    images = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in image_exts and p.is_file())

    image_paths: List[Path] = []
    mask_paths: List[Path] = []

    for img in images:
        stem = img.stem
        # mask stem is image stem plus suffix
        mask_stem = stem + mask_suffix

        # try same extension as image first, then common ones
        candidates = [mask_dir / (mask_stem + img.suffix)] + [mask_dir / (mask_stem + ext) for ext in image_exts]

        found: Optional[Path] = None
        for cand in candidates:
            if cand.exists() and cand.is_file():
                found = cand
                break

        if found is not None:
            image_paths.append(img)
            mask_paths.append(found)

    return image_paths, mask_paths


class ToolWearSegmentationDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None,repeat=1):
        self.image_paths = [Path(p) for p in image_paths]
        self.mask_paths = [Path(p) for p in mask_paths]
        self.transform = transform
        self.repeat = repeat

    def __len__(self) -> int:
        return len(self.image_paths) *self.repeat

    def _load_image(self, path: Path) -> Image.Image:
        return Image.open(path).convert("RGB")

    def _load_mask(self, path: Path) -> Image.Image:
        mask_rgb = Image.open(path).convert("RGB")
        mask_np = np.array(mask_rgb)
        class_ids = np.zeros(mask_np.shape[0:2], dtype=np.uint8)
        class_ids[np.all(mask_np == [0, 255, 0], axis=-1)] = 1
        class_ids[np.all(mask_np == [255, 0, 0], axis=-1)] = 2
        
        return Image.fromarray(class_ids, mode="L")


    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:

        reaL_idx = idx % len(self.image_paths)
        img_path = self.image_paths[reaL_idx]
        msk_path = self.mask_paths[reaL_idx]

        img = self._load_image(img_path)
        msk = self._load_mask(msk_path)

        H, W = IMAGE_SIZE

        #make images quadratic before resizing 
        min_dim = min(img.size)
        img = img.crop((0, 0, min_dim, min_dim))
        msk = msk.crop((0, 0, min_dim, min_dim))

        # Resize:
        # - image: bilinear is fine
        # - mask: nearest is REQUIRED to keep integer class IDs
        img = img.resize((W, H), resample=Image.BILINEAR)
        msk = msk.resize((W, H), resample=Image.NEAREST)

        if idx >= len(self.image_paths)/self.repeat:
            if self.transform is not None:
                img, msk = self.transform(img, msk)


        img_np = np.array(img, dtype=np.float32) / 255.0  # [H,W,3] float
        msk_np = np.array(msk, dtype=np.int64)            # [H,W] int

        if msk_np.ndim == 3:
            raise ValueError(
                f"Mask at {msk_path} has 3 channels. "
                "Expected a single-channel mask with class IDs."
            )

        img_np = np.transpose(img_np, (2, 0, 1))

        image = torch.from_numpy(img_np).float()     
        mask = torch.from_numpy(msk_np).long()        

        return image, mask
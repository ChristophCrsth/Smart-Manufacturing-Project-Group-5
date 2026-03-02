from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


@dataclass
class SegDatasetConfig:
    image_size: Tuple[int, int] = (512, 512)  # (H, W)

    # cropping based on mask "class divergence"
    num_classes: int = 6
    background_id: int = 0

    # speed/robustness knobs (keep defaults unless needed)
    downsample_max_side: int = 1024   # compute entropy on a smaller mask for speed
    search_stride: int = 16           # stride on the downsampled mask
    eps: float = 1e-9


class ToolWearSegmentationDataset(Dataset):
    """
    Segmentation dataset that crops a fixed-size patch (image_size) from very large images.

    Crop selection uses the mask: choose the window with maximum local class entropy
    ("highest class divergence") so that training focuses on the cutting edge / wear.

    Expects:
      - images: RGB
      - masks: single-channel integer IDs in [0..num_classes-1]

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
        return Image.open(path).convert("RGB")

    def _load_mask(self, path: Path) -> Image.Image:
        # do NOT convert to RGB; keep integer IDs
        return Image.open(path)

    @staticmethod
    def _integral_image(binary: np.ndarray) -> np.ndarray:
        # binary: [h,w] uint8/0-1
        # returns integral with shape [h+1, w+1]
        ii = np.zeros((binary.shape[0] + 1, binary.shape[1] + 1), dtype=np.int64)
        ii[1:, 1:] = np.cumsum(np.cumsum(binary, axis=0), axis=1)
        return ii

    @staticmethod
    def _rect_sum(ii: np.ndarray, y0: int, x0: int, y1: int, x1: int) -> int:
        # sum over [y0:y1, x0:x1]
        return int(ii[y1, x1] - ii[y0, x1] - ii[y1, x0] + ii[y0, x0])

    def _find_best_crop_top_left_entropy(self, mask_full: np.ndarray) -> Tuple[int, int]:
        """
        Returns (top, left) in full-resolution coordinates for a crop of size cfg.image_size.
        Uses downsampled mask + sliding window entropy for speed.
        """
        cfg = self.cfg
        crop_h, crop_w = cfg.image_size
        Hf, Wf = mask_full.shape

        # If full image is smaller than crop, just start at (0,0) and we will pad later
        if Hf <= crop_h and Wf <= crop_w:
            return 0, 0

        # Downsample mask for faster search (nearest to preserve IDs)
        scale = 1.0
        mask_small = mask_full
        max_side = max(Hf, Wf)
        if max_side > cfg.downsample_max_side:
            scale = cfg.downsample_max_side / float(max_side)
            new_h = max(1, int(round(Hf * scale)))
            new_w = max(1, int(round(Wf * scale)))
            mask_small = np.array(
                Image.fromarray(mask_full.astype(np.uint8), mode="L").resize((new_w, new_h), resample=Image.NEAREST),
                dtype=np.int64,
            )

        hs, ws = mask_small.shape
        # Crop size in small space (at least 1)
        crop_hs = max(1, int(round(crop_h * scale)))
        crop_ws = max(1, int(round(crop_w * scale)))

        # If downsampled mask is smaller than crop, fallback to top-left and pad later
        if hs <= crop_hs and ws <= crop_ws:
            return 0, 0

        # Precompute integral images per class
        # Note: Keep it simple; this is fast enough at <=1024.
        integrals = []
        for c in range(cfg.num_classes):
            bin_map = (mask_small == c).astype(np.uint8)
            integrals.append(self._integral_image(bin_map))

        # Sliding window search
        best_score = -1.0
        best_y0, best_x0 = 0, 0

        stride = max(1, cfg.search_stride)

        # Limit top-left such that window fits
        y_max = hs - crop_hs
        x_max = ws - crop_ws

        area = float(crop_hs * crop_ws)

        for y0 in range(0, y_max + 1, stride):
            y1 = y0 + crop_hs
            for x0 in range(0, x_max + 1, stride):
                x1 = x0 + crop_ws

                counts = np.zeros(cfg.num_classes, dtype=np.float32)
                for c in range(cfg.num_classes):
                    counts[c] = self._rect_sum(integrals[c], y0, x0, y1, x1)

                # Convert to probabilities
                p = counts / area

                # Optional: encourage non-background content (helps when background dominates)
                # If everything is background, entropy can be ~0 everywhere.
                non_bg_mass = 1.0 - p[cfg.background_id]
                if non_bg_mass < 1e-6:
                    score = 0.0
                else:
                    # Shannon entropy over classes in the window
                    # (includes background; fine, but non_bg_mass gate avoids all-background patches)
                    p_safe = np.clip(p, cfg.eps, 1.0)
                    entropy = float(-(p_safe * np.log(p_safe)).sum())
                    score = entropy

                if score > best_score:
                    best_score = score
                    best_y0, best_x0 = y0, x0

        # Map back to full-res coordinates
        if scale != 1.0:
            top = int(round(best_y0 / scale))
            left = int(round(best_x0 / scale))
        else:
            top, left = best_y0, best_x0

        # Clamp to ensure crop fits in full-res (we shift inside bounds; padding handled later)
        top = max(0, min(top, max(0, Hf - crop_h)))
        left = max(0, min(left, max(0, Wf - crop_w)))

        return top, left

    @staticmethod
    def _crop_with_padding(
        img: np.ndarray,
        top: int,
        left: int,
        crop_h: int,
        crop_w: int,
        pad_value: int | float = 0,
    ) -> np.ndarray:
        """
        Crops [top:top+crop_h, left:left+crop_w] from img.
        If it falls outside, pads with pad_value.
        Works for HxW or HxWxC arrays.
        """
        H, W = img.shape[:2]
        bottom = top + crop_h
        right = left + crop_w

        y0 = max(0, top)
        x0 = max(0, left)
        y1 = min(H, bottom)
        x1 = min(W, right)

        crop = img[y0:y1, x0:x1]

        # pad if needed
        pad_top = y0 - top
        pad_left = x0 - left
        pad_bottom = bottom - y1
        pad_right = right - x1

        if pad_top == pad_left == pad_bottom == pad_right == 0:
            return crop

        if img.ndim == 2:
            out = np.full((crop_h, crop_w), pad_value, dtype=img.dtype)
            out[pad_top:pad_top + crop.shape[0], pad_left:pad_left + crop.shape[1]] = crop
            return out

        out = np.full((crop_h, crop_w, img.shape[2]), pad_value, dtype=img.dtype)
        out[pad_top:pad_top + crop.shape[0], pad_left:pad_left + crop.shape[1], :] = crop
        return out

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        img_path = self.image_paths[idx]
        msk_path = self.mask_paths[idx]

        img_pil = self._load_image(img_path)
        msk_pil = self._load_mask(msk_path)

        img_np_full = np.array(img_pil, dtype=np.uint8)          # [H,W,3]
        msk_np_full = np.array(msk_pil, dtype=np.int64)          # [H,W] ideally

        if msk_np_full.ndim == 3:
            raise ValueError(
                f"Mask at {msk_path} has 3 channels. Expected single-channel integer IDs."
            )

        crop_h, crop_w = cfg.image_size
        top, left = self._find_best_crop_top_left_entropy(msk_np_full)

        # Crop both image and mask (pad if needed)
        img_crop = self._crop_with_padding(img_np_full, top, left, crop_h, crop_w, pad_value=0)
        msk_crop = self._crop_with_padding(msk_np_full, top, left, crop_h, crop_w, pad_value=cfg.background_id)

        # Convert image to float in [0,1]
        img_f = img_crop.astype(np.float32) / 255.0  # [H,W,3]

        # Normalize
        if cfg.normalize:
            mean = np.array(cfg.mean, dtype=np.float32)
            std = np.array(cfg.std, dtype=np.float32)
            img_f = (img_f - mean) / std

        # HWC -> CHW
        img_f = np.transpose(img_f, (2, 0, 1))  # [3,H,W]

        image = torch.from_numpy(img_f).float()
        mask = torch.from_numpy(msk_crop.astype(np.int64)).long()

        return image, mask
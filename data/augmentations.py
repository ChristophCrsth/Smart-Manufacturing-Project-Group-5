import random
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F

class SimpleSegAugment:
    def __init__(
        self,
        p_rot=0.75,
        p_jitter=0.7,
        p_gamma=0.5,
        p_noise=0.5,
        p_blur=0.5,
        noise_std=0.02,   # <-- add this
    ):
        self.p_rot = p_rot
        self.p_jitter = p_jitter
        self.p_gamma = p_gamma
        self.p_noise = p_noise
        self.p_blur = p_blur
        self.noise_std = noise_std

        self.jitter = T.ColorJitter(brightness=0.2, contrast=0.2)
        self.blur = T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))

    def __call__(self, img_pil, mask_pil):
        # --- geometry: rotate by k*90 degrees (apply to both) ---
        if random.random() < self.p_rot:
            angle = 90 * random.choice([1, 2, 3])  # 90, 180, 270
            img_pil = F.rotate(img_pil, angle, interpolation=F.InterpolationMode.BILINEAR, expand=False)
            mask_pil = F.rotate(mask_pil, angle, interpolation=F.InterpolationMode.NEAREST, expand=False)

        # --- photometric (image only) ---
        if random.random() < self.p_jitter:
            img_pil = self.jitter(img_pil)

        if random.random() < self.p_gamma:
            gamma = random.uniform(0.8, 1.2)
            img_pil = F.adjust_gamma(img_pil, gamma=gamma)

        if random.random() < self.p_blur:
            img_pil = self.blur(img_pil)

        # --- noise (image only) ---
        if random.random() < self.p_noise:
            img_t = F.to_tensor(img_pil)  # [C,H,W] float in [0,1]
            img_t = (img_t + torch.randn_like(img_t) * self.noise_std).clamp(0.0, 1.0)
            img_pil = F.to_pil_image(img_t)

        return img_pil, mask_pil
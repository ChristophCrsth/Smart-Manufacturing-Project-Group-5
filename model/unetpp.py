import torch
import segmentation_models_pytorch as smp


def build_model(
    num_classes: int,
    encoder_name: str = "efficientnet-b0",
    encoder_weights: str | None = "imagenet",
    in_channels: int = 3,
) -> torch.nn.Module:
    """
    Build a pretrained U-Net++ model.

    Args:
        num_classes: number of segmentation classes (mask values 0..num_classes-1)
        encoder_name: backbone, e.g. 'resnet34', 'efficientnet-b0', 'mobilenet_v2'
        encoder_weights: 'imagenet' for pretrained encoders, or None
        in_channels: 3 for RGB

    Returns:
        torch.nn.Module: SMP UnetPlusPlus model producing logits [B, num_classes, H, W]
    """
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2 for semantic segmentation.")

    model = smp.UnetPlusPlus(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=num_classes,   # output channels
        activation=None,       # IMPORTANT: keep None for training with CrossEntropyLoss
    )
    return model
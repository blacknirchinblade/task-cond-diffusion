"""Perceptual loss using VGG features for improved texture fidelity.

Extension: Computes the L1/L2 distance between VGG features of predicted
and target images, encouraging perceptually similar outputs beyond pixel MSE.

Reference:
    - Johnson et al., ECCV 2016: Perceptual Losses for Real-Time Style Transfer
    - LPIPS (Zhang et al., CVPR 2018): Learned perceptual similarity
    - Palette limitation: Only pixel-space L1/L2 loss tends to produce blurry outputs
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn
from torchvision import models
from torchvision.models import VGG16_Weights


class VGGPerceptualLoss(nn.Module):
    """Perceptual loss using pretrained VGG16 features.

    Extracts features from specified VGG16 layers and computes the L1 or L2
    distance between predicted and target feature maps.

    Args:
        layers: List of layer names to extract features from.
            Available: "relu1_2", "relu2_2", "relu3_3", "relu4_3", "relu5_3"
        loss_type: Distance metric, "l1" or "l2".
        normalize_input: Whether to normalize inputs to ImageNet statistics.
    """

    # VGG16 layer name to index mapping
    LAYER_NAME_TO_IDX = {
        "relu1_2": 4,
        "relu2_2": 9,
        "relu3_3": 16,
        "relu4_3": 23,
        "relu5_3": 30,
    }

    # ImageNet normalization parameters
    IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

    def __init__(
        self,
        layers: Optional[list[str]] = None,
        loss_type: str = "l1",
        normalize_input: bool = True,
    ) -> None:
        super().__init__()

        if layers is None:
            layers = ["relu2_2", "relu3_3", "relu4_3"]

        self.layers = layers
        self.loss_type = loss_type.lower()
        self.normalize_input = normalize_input

        # Validate layer names
        for layer in layers:
            if layer not in self.LAYER_NAME_TO_IDX:
                raise ValueError(
                    f"Unknown VGG layer '{layer}'. "
                    f"Available: {list(self.LAYER_NAME_TO_IDX.keys())}"
                )

        # Load pretrained VGG16 and freeze weights
        vgg = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)
        vgg.eval()
        for param in vgg.parameters():
            param.requires_grad = False

        # Extract only the layers we need (up to the last requested layer)
        max_idx = max(self.LAYER_NAME_TO_IDX[layer] for layer in layers) + 1
        self.vgg_layers = nn.Sequential(*list(vgg.features.children())[:max_idx])

        # Register normalization parameters as buffers
        self.register_buffer("mean", self.IMAGENET_MEAN)
        self.register_buffer("std", self.IMAGENET_STD)

    def _normalize(self, x: Tensor) -> Tensor:
        """Normalize input from [-1, 1] to ImageNet statistics.

        Args:
            x: Input tensor in [-1, 1] range.

        Returns:
            Normalized tensor suitable for VGG.
        """
        # Convert from [-1, 1] to [0, 1]
        x = (x + 1.0) / 2.0
        # Apply ImageNet normalization
        return (x - self.mean) / self.std

    def _extract_features(self, x: Tensor, detach: bool = False) -> dict[str, Tensor]:
        """Extract features from specified VGG layers.

        Args:
            x: Input tensor, shape (B, 3, H, W) in [-1, 1] or [0, 1].
            detach: If True, avoid tracking gradients through the input.

        Returns:
            Dictionary mapping layer names to feature tensors.
        """
        features: dict[str, Tensor] = {}

        if self.normalize_input:
            x = self._normalize(x)

        if detach:
            x = x.detach()

        for idx, layer in enumerate(self.vgg_layers):
            x = layer(x)
            # Check if this index corresponds to a requested layer
            for name, layer_idx in self.LAYER_NAME_TO_IDX.items():
                if name in self.layers and idx == layer_idx - 1:
                    features[name] = x

        return features

    def forward(self, predicted: Tensor, target: Tensor) -> Tensor:
        """Compute perceptual loss between predicted and target images.

        Args:
            predicted: Model output, shape (B, 3, H, W) in [-1, 1].
            target: Ground truth, shape (B, 3, H, W) in [-1, 1].

        Returns:
            Scalar loss tensor.
        """
        pred_features = self._extract_features(predicted)
        with torch.no_grad():
            target_features = self._extract_features(target, detach=True)

        total_loss = torch.tensor(0.0, device=predicted.device)

        for layer in self.layers:
            pred_feat = pred_features[layer]
            target_feat = target_features[layer]

            if self.loss_type == "l1":
                layer_loss = torch.mean(torch.abs(pred_feat - target_feat))
            else:
                layer_loss = torch.mean((pred_feat - target_feat) ** 2)

            total_loss = total_loss + layer_loss

        # Average across layers
        return total_loss / len(self.layers)


def create_perceptual_loss(config: dict) -> VGGPerceptualLoss:
    """Factory function for perceptual loss from config.

    Args:
        config: Config dict with keys "layers" and optional "loss_type".

    Returns:
        VGGPerceptualLoss instance.
    """
    layers = config.get("layers", ["relu2_2", "relu3_3", "relu4_3"])
    loss_type = config.get("loss_type", "l1")
    return VGGPerceptualLoss(layers=layers, loss_type=loss_type)

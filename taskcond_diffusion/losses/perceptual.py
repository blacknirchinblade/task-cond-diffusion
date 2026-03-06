"""
taskcond_diffusion.losses.perceptual
=======================================
VGG-16 perceptual (feature-matching) loss for image restoration.

Computes the L2 distance between intermediate VGG-16 feature maps of
the predicted and target images.  The VGG backbone is frozen — only the
downstream model is trained.

References
----------
- Johnson et al., "Perceptual Losses for Real-Time Style Transfer and
  Super-Resolution", ECCV 2016. arXiv:1603.08155
- Simonyan & Zisserman, "Very Deep Convolutional Networks for
  Large-Scale Image Recognition" (VGG-16), ICLR 2015. arXiv:1409.1556
- Palette (Saharia et al., SIGGRAPH 2022): perceptual term in combined
  loss. arXiv:2111.05826

Public API::

    from taskcond_diffusion.losses.perceptual import PerceptualLoss

Example
-------
>>> loss_fn = PerceptualLoss(layer_ids=[3, 8, 15])
>>> loss = loss_fn(torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64))
>>> loss.shape
torch.Size([])
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PerceptualLoss(nn.Module):
    """VGG-16 perceptual loss with a frozen feature extractor.

    Requires ``torchvision``.  The VGG backbone is downloaded on first use
    and its parameters are permanently frozen (``requires_grad=False``).

    Parameters
    ----------
    layer_ids : list[int]
        Indices into ``torchvision.models.vgg16.features`` to extract
        activations from.  Common choices:
        - ``[3]``        — relu1_2  (low-level edges/textures)
        - ``[8]``        — relu2_2  (mid-level patterns)
        - ``[15]``       — relu3_3  (semantic content)
        - ``[3, 8, 15]`` — multi-scale default
    weights : list[float] | None
        Per-layer loss weight.  If ``None``, all layers get weight 1.
    loss_weight : float
        Global scale applied to the total perceptual loss (default 0.1).
    normalize_input : bool
        If True (default), re-normalize input to VGG ImageNet statistics
        ``mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]``.
        Set to False if your images are already in ImageNet-normalised space.

    Notes
    -----
    - Input tensors should be in ``[-1, 1]`` (or ``[0, 1]``) range before
      calling this loss.  The module internally scales them to satisfy VGG
      input requirements when ``normalize_input=True``.
    - Images are assumed to be ``(B, 3, H, W)``.

    Example
    -------
    >>> pl = PerceptualLoss(layer_ids=[3, 8, 15], loss_weight=0.1)
    >>> pl(torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)).shape
    torch.Size([])
    """

    def __init__(
        self,
        layer_ids: list[int] | None = None,
        weights: list[float] | None = None,
        loss_weight: float = 0.1,
        normalize_input: bool = True,
    ) -> None:
        super().__init__()
        self.loss_weight = float(loss_weight)
        self.normalize_input = normalize_input

        if layer_ids is None:
            layer_ids = [3, 8, 15]
        self.layer_ids: list[int] = list(layer_ids)

        if weights is not None:
            if len(weights) != len(layer_ids):
                raise ValueError(
                    f"len(weights)={len(weights)} != len(layer_ids)={len(layer_ids)}"
                )
            self.weights: list[float] = list(weights)
        else:
            self.weights = [1.0] * len(layer_ids)

        # Build frozen VGG-16 feature extractor
        try:
            from torchvision import models  # type: ignore
        except ImportError as e:
            raise ImportError(
                "PerceptualLoss requires 'torchvision'. "
                "Install with: pip install torchvision"
            ) from e

        vgg_full = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        vgg_features = vgg_full.features

        # Build sub-networks up to each requested layer
        max_layer = max(self.layer_ids) + 1
        self.vgg_slices = nn.ModuleList()
        prev = 0
        for lid in sorted(set(self.layer_ids)):
            self.vgg_slices.append(nn.Sequential(*list(vgg_features.children())[prev: lid + 1]))
            prev = lid + 1
            if prev >= max_layer:
                break

        # Freeze all VGG parameters
        for param in self.vgg_slices.parameters():
            param.requires_grad_(False)

        # ImageNet normalisation constants (for normalize_input)
        self.register_buffer(
            "_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Scale from ``[-1, 1]`` to ``[0, 1]`` then apply ImageNet norm."""
        x = (x + 1.0) * 0.5          # [-1,1] → [0,1]
        mean = self._mean.to(x.device, x.dtype)
        std = self._std.to(x.device, x.dtype)
        return (x - mean) / std

    def _extract_features(self, x: torch.Tensor) -> list[torch.Tensor]:
        features = []
        h = x
        for slc in self.vgg_slices:
            h = slc(h)
            features.append(h)
        return features

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute perceptual loss.

        Parameters
        ----------
        pred : torch.Tensor
            Predicted image, shape ``(B, 3, H, W)``, values in ``[-1, 1]``.
        target : torch.Tensor
            Ground-truth image, same shape.

        Returns
        -------
        torch.Tensor
            Scalar perceptual loss.
        """
        if self.normalize_input:
            pred = self._preprocess(pred)
            target = self._preprocess(target)

        with torch.no_grad():
            target_feats = self._extract_features(target)

        pred_feats = self._extract_features(pred)

        loss = torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
        for pf, tf, w in zip(pred_feats, target_feats, self.weights):
            loss = loss + w * F.mse_loss(pf, tf.detach())

        return self.loss_weight * loss

    def __repr__(self) -> str:
        return (
            f"PerceptualLoss("
            f"layers={self.layer_ids}, "
            f"weights={self.weights}, "
            f"loss_weight={self.loss_weight})"
        )

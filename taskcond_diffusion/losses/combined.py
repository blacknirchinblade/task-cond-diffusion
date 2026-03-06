"""
taskcond_diffusion.losses.combined
=====================================
CombinedLoss: weighted sum of spatial, frequency and perceptual terms.

Supports a per-task weight override so the trainer can apply different
loss mixes for denoising vs. super-resolution vs. low-light tasks without
subclassing.

References
----------
- Palette (Saharia et al., SIGGRAPH 2022): combined L1 + perceptual.
  arXiv:2111.05826
- FocalFrequencyLoss (Jiang et al., ICCV 2021). arXiv:2012.12821
- PromptIR (Potlapalli et al., NeurIPS 2023). arXiv:2306.13090

Public API::

    from taskcond_diffusion.losses.combined import CombinedLoss

Example
-------
>>> from omegaconf import OmegaConf
>>> cfg = OmegaConf.create({
...     "spatial": {"type": "mse"},
...     "frequency": {"weight": 0.1},
...     "perceptual": {"weight": 0.05},
... })
>>> loss_fn = CombinedLoss(cfg)
>>> loss = loss_fn(torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64))
>>> loss.shape
torch.Size([])
"""

from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from taskcond_diffusion.losses.spatial import CharbonnierLoss, MSELoss
from taskcond_diffusion.losses.frequency import FocalFrequencyLoss
from taskcond_diffusion.losses.perceptual import PerceptualLoss


class CombinedLoss(nn.Module):
    """Weighted combination of spatial, frequency and perceptual losses.

    Parameters
    ----------
    cfg : DictConfig
        Loss configuration node.  Expected sub-nodes:

        ``spatial``
            - ``type`` : ``"mse"`` | ``"charbonnier"`` (default ``"mse"``)
            - ``weight`` : float (default ``1.0``)
            - ``eps``    : float, Charbonnier only (default ``1e-3``)

        ``frequency``
            - ``enabled`` : bool (default ``True``)
            - ``weight``  : float (default ``0.1``)
            - ``alpha``   : float (default ``1.0``)
            - ``patch_factor`` : int (default ``1``)
            - ``log_matrix``   : bool (default ``False``)

        ``perceptual``
            - ``enabled``      : bool (default ``False``)
            - ``weight``       : float (default ``0.05``)
            - ``layer_ids``    : list[int] (default ``[3, 8, 15]``)
            - ``normalize_input`` : bool (default ``True``)

    Notes
    -----
    The perceptual term is disabled by default because it requires
    ``torchvision`` VGG-16 weights and is expensive for small batches.
    Enable it via ``cfg.perceptual.enabled = True``.

    Example
    -------
    >>> cfg = OmegaConf.create({"spatial": {"type": "charbonnier"}})
    >>> fn  = CombinedLoss(cfg)
    >>> fn(torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)).shape
    torch.Size([])
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.cfg = cfg

        # ── Spatial loss ──────────────────────────────────────────────
        sp_cfg = cfg.get("spatial", {})
        sp_type: str = str(sp_cfg.get("type", "mse")).lower()
        self.spatial_weight: float = float(sp_cfg.get("weight", 1.0))

        if sp_type == "charbonnier":
            eps: float = float(sp_cfg.get("eps", 1e-3))
            self.spatial_loss: nn.Module = CharbonnierLoss(eps=eps)
        elif sp_type == "mse":
            self.spatial_loss = MSELoss()
        else:
            raise ValueError(
                f"CombinedLoss: unknown spatial type '{sp_type}'. "
                "Choose 'mse' or 'charbonnier'."
            )

        # ── Frequency loss ────────────────────────────────────────────
        fr_cfg = cfg.get("frequency", {})
        self.use_frequency: bool = bool(fr_cfg.get("enabled", True))
        self.frequency_loss: nn.Module | None = None
        if self.use_frequency:
            self.frequency_loss = FocalFrequencyLoss(
                loss_weight=float(fr_cfg.get("weight", 0.1)),
                alpha=float(fr_cfg.get("alpha", 1.0)),
                patch_factor=int(fr_cfg.get("patch_factor", 1)),
                log_matrix=bool(fr_cfg.get("log_matrix", False)),
            )

        # ── Perceptual loss ───────────────────────────────────────────
        pc_cfg = cfg.get("perceptual", {})
        self.use_perceptual: bool = bool(pc_cfg.get("enabled", False))
        self.perceptual_loss: nn.Module | None = None
        if self.use_perceptual:
            layer_ids = list(pc_cfg.get("layer_ids", [3, 8, 15]))
            self.perceptual_loss = PerceptualLoss(
                layer_ids=layer_ids,
                loss_weight=float(pc_cfg.get("weight", 0.05)),
                normalize_input=bool(pc_cfg.get("normalize_input", True)),
            )

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        """Compute combined loss.

        Parameters
        ----------
        pred : torch.Tensor
            Predicted output, shape ``(B, C, H, W)``.
        target : torch.Tensor
            Ground-truth target, same shape.

        Returns
        -------
        torch.Tensor
            Scalar combined loss.
        """
        loss = self.spatial_weight * self.spatial_loss(pred, target)

        if self.use_frequency and self.frequency_loss is not None:
            loss = loss + self.frequency_loss(pred, target)

        if self.use_perceptual and self.perceptual_loss is not None:
            loss = loss + self.perceptual_loss(pred, target)

        return loss

    def __repr__(self) -> str:
        parts = [f"spatial={self.spatial_loss}"]
        if self.use_frequency:
            parts.append(f"frequency={self.frequency_loss}")
        if self.use_perceptual:
            parts.append(f"perceptual={self.perceptual_loss}")
        return f"CombinedLoss({', '.join(parts)})"

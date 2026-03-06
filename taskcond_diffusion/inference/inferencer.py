"""
taskcond_diffusion.inference.inferencer
==========================================
Single-image and batch inference for task-conditioned diffusion restoration.

Wraps a trained ``TaskCondUNet`` + ``GaussianDiffusion`` pair to restore
degraded images from disk or from tensors.

References
----------
- DDIM (Song et al., ICLR 2021). arXiv:2010.02502
- Palette (Saharia et al., SIGGRAPH 2022). arXiv:2111.05826

Public API::

    from taskcond_diffusion.inference.inferencer import Inferencer

Example
-------
>>> inf = Inferencer.from_checkpoint("outputs/checkpoints/latest.pt", cfg, diffusion)
>>> restored = inf.restore_image("input.png", task_id=0)
>>> restored.save("output.png")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from omegaconf import DictConfig

logger = logging.getLogger(__name__)


class Inferencer:
    """Runs diffusion reverse-process to restore degraded images.

    Parameters
    ----------
    model : nn.Module
        Trained ``TaskCondUNet`` (in eval mode).
    diffusion : object
        ``GaussianDiffusion`` instance.
    cfg : DictConfig
        Inference config node.  Expected keys:

        - ``num_steps``    : int   sampling steps (default 50)
        - ``image_size``   : int   resize input to this square size (default 256)
        - ``clamp_output`` : bool  clamp restored image to [−1, 1] (default True)
    device : str | torch.device | None
        Target device.  Inferred from model if ``None``.

    Example
    -------
    >>> infer = Inferencer(model, diffusion, cfg)
    >>> tensor_in = torch.rand(1, 3, 256, 256)          # degraded, [-1,1]
    >>> restored  = infer.restore_tensor(tensor_in, task_id=torch.tensor([0]))
    >>> restored.shape
    torch.Size([1, 3, 256, 256])
    """

    def __init__(
        self,
        model: nn.Module,
        diffusion: Any,
        cfg: DictConfig,
        device: str | torch.device | None = None,
    ) -> None:
        self.model     = model
        self.diffusion = diffusion
        self.cfg       = cfg
        self.device    = device or next(model.parameters()).device

        self.num_steps: int    = int(cfg.get("num_steps", 50))
        self.image_size: int   = int(cfg.get("image_size", 256))
        self.clamp_output: bool = bool(cfg.get("clamp_output", True))

        self.model.eval()

    # ------------------------------------------------------------------
    # Class method constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        model: nn.Module,
        diffusion: Any,
        cfg: DictConfig,
        device: str | torch.device | None = None,
    ) -> "Inferencer":
        """Load model weights from *checkpoint_path* and return an Inferencer.

        Parameters
        ----------
        checkpoint_path : str | Path
            Path to a ``.pt`` checkpoint saved by ``Trainer._save_checkpoint``.
        model : nn.Module
            Unloaded model instance (weights will be filled from checkpoint).
        diffusion : object
            ``GaussianDiffusion`` instance.
        cfg : DictConfig
            Inference config node.
        device : str | torch.device | None
            Target device.

        Returns
        -------
        Inferencer
            Ready-to-use inferencer with loaded weights.
        """
        path = Path(checkpoint_path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        _device = device or "cpu"
        state   = torch.load(path, map_location=_device)

        # Support both bare state_dict and Trainer checkpoint format
        if "model_state" in state:
            model.load_state_dict(state["model_state"])
        else:
            model.load_state_dict(state)

        logger.info("Loaded model weights from: %s", path)
        return cls(model, diffusion, cfg, device=_device)

    # ------------------------------------------------------------------
    # Core restoration methods
    # ------------------------------------------------------------------

    @torch.no_grad()
    def restore_tensor(
        self,
        condition: torch.Tensor,
        task_id: torch.Tensor,
    ) -> torch.Tensor:
        """Restore a batch of degraded tensors.

        Parameters
        ----------
        condition : torch.Tensor
            Degraded images, shape ``(B, C, H, W)``, values in ``[-1, 1]``.
        task_id : torch.Tensor
            Task IDs, shape ``(B,)``, integer.

        Returns
        -------
        torch.Tensor
            Restored images, same shape, values in ``[-1, 1]``.
        """
        condition = condition.to(self.device)
        task_id   = task_id.to(self.device)

        if hasattr(self.diffusion, "sample"):
            pred = self.diffusion.sample(
                self.model,
                shape=condition.shape,
                condition=condition,
                task_id=task_id,
                num_steps=self.num_steps,
            )
        else:
            pred = self._ddpm_loop(condition, task_id)

        if self.clamp_output:
            pred = pred.clamp(-1.0, 1.0)
        return pred

    @torch.no_grad()
    def restore_image(
        self,
        image_path: str | Path,
        task_id: int,
    ):
        """Restore a single image file.

        Parameters
        ----------
        image_path : str | Path
            Path to the degraded input image (any format supported by PIL).
        task_id : int
            Integer task ID (0=denoise, 1=deblur, 2=superres, 3=lowlight).

        Returns
        -------
        PIL.Image.Image
            Restored image in RGB mode.

        Raises
        ------
        ImportError
            If PIL (Pillow) is not installed.
        """
        try:
            from PIL import Image  # type: ignore
            import torchvision.transforms.functional as TF  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "restore_image requires 'Pillow' and 'torchvision'. "
                "Install with: pip install Pillow torchvision"
            ) from exc

        img = Image.open(image_path).convert("RGB")
        img = img.resize((self.image_size, self.image_size), Image.BICUBIC)
        tensor = TF.to_tensor(img).unsqueeze(0) * 2.0 - 1.0  # [0,1] → [-1,1]

        tid_tensor = torch.tensor([task_id], dtype=torch.long)
        restored   = self.restore_tensor(tensor, tid_tensor)  # (1, 3, H, W)

        # Convert back to PIL
        out = (restored.squeeze(0).clamp(-1, 1) + 1.0) * 0.5  # [-1,1] → [0,1]
        return TF.to_pil_image(out.cpu())

    # ------------------------------------------------------------------
    # Internal sampler
    # ------------------------------------------------------------------

    def _ddpm_loop(
        self,
        condition: torch.Tensor,
        task_id: torch.Tensor,
    ) -> torch.Tensor:
        """Fallback DDPM denoising loop."""
        B, C, H, W = condition.shape
        x_t = torch.randn(B, C, H, W, device=self.device)

        T = self.diffusion.num_timesteps
        step_size = max(1, T // self.num_steps)
        timesteps = list(range(T - 1, -1, -step_size))

        for t_val in timesteps:
            t = torch.full((B,), t_val, dtype=torch.long, device=self.device)
            x_input    = torch.cat([condition, x_t], dim=1)
            pred_noise = self.model(x_input, t, task_id=task_id)

            alpha_bar_t = self.diffusion.alphas_cumprod[t_val].to(self.device)
            x_t = (x_t - (1 - alpha_bar_t).sqrt() * pred_noise) / alpha_bar_t.sqrt()

        return x_t

    def __repr__(self) -> str:
        return (
            f"Inferencer("
            f"steps={self.num_steps}, "
            f"image_size={self.image_size}, "
            f"device={self.device})"
        )

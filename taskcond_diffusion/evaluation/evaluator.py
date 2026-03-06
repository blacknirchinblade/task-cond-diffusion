"""
taskcond_diffusion.evaluation.evaluator
==========================================
Evaluation pipeline: runs DDIM/DDPM sampling and computes PSNR/SSIM/LPIPS.

The Evaluator loads a trained model, iterates over a validation DataLoader,
generates restored images via the diffusion reverse process, and aggregates
quality metrics per task and overall.

References
----------
- DDIM (Song et al., ICLR 2021). arXiv:2010.02502
- Palette (Saharia et al., SIGGRAPH 2022): evaluation protocol. arXiv:2111.05826

Public API::

    from taskcond_diffusion.evaluation.evaluator import Evaluator

Example
-------
>>> evaluator = Evaluator(cfg.evaluation, model, diffusion, val_loader)
>>> results = evaluator.evaluate()
>>> results["psnr"]   # mean PSNR over all tasks
>>> results["task_0/psnr"]  # per-task metrics
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Any

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from taskcond_diffusion.evaluation.metrics import compute_psnr, compute_ssim

logger = logging.getLogger(__name__)


class Evaluator:
    """Runs the diffusion reverse process and computes image quality metrics.

    Parameters
    ----------
    cfg : DictConfig
        Evaluation config node.  Expected keys:

        - ``num_steps``         : int   DDIM/DDPM sampling steps (default 50)
        - ``use_ema``           : bool  Use EMA model for sampling (default True)
        - ``compute_lpips``     : bool  Compute LPIPS (requires ``lpips`` pkg,
                                        default False)
        - ``max_batches``       : int | None — stop after N batches (default None)
        - ``task_names``        : list[str] — optional task-ID→name mapping
        - ``clamp_output``      : bool  Clamp generated images to [−1, 1]
                                        (default True)

    model : nn.Module
        Trained ``TaskCondUNet``.
    diffusion : object
        ``GaussianDiffusion`` with a ``sample()`` (or ``ddim_sample_loop``)
        method that accepts ``(model, shape, condition, task_id)``.
    val_loader : DataLoader
        Validation DataLoader producing batches consistent with
        ``restoration_collate``.
    device : str | torch.device | None
        Target device.  Inferred from ``model`` if ``None``.

    Example
    -------
    >>> ev  = Evaluator(cfg, model, diffusion, val_loader)
    >>> res = ev.evaluate()
    >>> print(res["psnr"], res["ssim"])
    """

    def __init__(
        self,
        cfg: DictConfig,
        model: nn.Module,
        diffusion: Any,
        val_loader: DataLoader,
        device: str | torch.device | None = None,
    ) -> None:
        self.cfg = cfg
        self.model = model
        self.diffusion = diffusion
        self.val_loader = val_loader
        self.device = device or next(model.parameters()).device

        self.num_steps: int        = int(cfg.get("num_steps", 50))
        self.compute_lpips_: bool  = bool(cfg.get("compute_lpips", False))
        self.max_batches: int | None = cfg.get("max_batches", None)
        task_names_list             = list(cfg.get("task_names", []))
        self.task_names: dict[int, str] = {
            i: n for i, n in enumerate(task_names_list)
        }
        self.clamp_output: bool    = bool(cfg.get("clamp_output", True))

        if self.max_batches is not None:
            self.max_batches = int(self.max_batches)

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        """Run evaluation and return aggregated metrics.

        Returns
        -------
        dict[str, float]
            Keys:
            - ``"psnr"`` / ``"ssim"`` : mean over all samples
            - ``"task_{id}/psnr"`` etc.: per-task means
            - ``"lpips"`` if enabled
        """
        self.model.eval()

        all_metrics: dict[str, list[float]] = defaultdict(list)
        task_metrics: dict[int, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )

        _lpips_fn = None
        if self.compute_lpips_:
            try:
                import lpips as _lpips_lib  # type: ignore
                _lpips_fn = _lpips_lib.LPIPS(net="alex", verbose=False).to(self.device)
            except ImportError:
                logger.warning("compute_lpips=True but 'lpips' not installed. Skipping.")
                self.compute_lpips_ = False

        n_batches = 0
        for batch in self.val_loader:
            if self.max_batches is not None and n_batches >= self.max_batches:
                break

            condition = batch["input"].to(self.device)
            target    = batch["target"].to(self.device)
            task_id   = batch["task_id"].to(self.device)

            # Generate restored image via diffusion sampling
            pred = self._sample(condition, task_id)

            if self.clamp_output:
                pred = pred.clamp(-1.0, 1.0)

            # Rescale from [-1, 1] → [0, 1] for PSNR/SSIM
            pred_01   = (pred   + 1.0) * 0.5
            target_01 = (target + 1.0) * 0.5

            psnr = compute_psnr(pred_01, target_01)  # (B,)
            ssim = compute_ssim(pred_01, target_01)  # (B,)

            all_metrics["psnr"].extend(psnr.cpu().tolist())
            all_metrics["ssim"].extend(ssim.cpu().tolist())

            if self.compute_lpips_ and _lpips_fn is not None:
                with torch.no_grad():
                    lp = _lpips_fn(pred, target).squeeze().cpu()
                if lp.ndim == 0:
                    lp = lp.unsqueeze(0)
                all_metrics["lpips"].extend(lp.tolist())

            # Per-task accumulation
            for i, tid in enumerate(task_id.tolist()):
                task_metrics[int(tid)]["psnr"].append(psnr[i].item())
                task_metrics[int(tid)]["ssim"].append(ssim[i].item())

            n_batches += 1

        results: dict[str, float] = {}

        for metric_key, values in all_metrics.items():
            finite_vals = [v for v in values if v != float("inf") and v == v]
            results[metric_key] = sum(finite_vals) / max(len(finite_vals), 1)

        for tid, m in task_metrics.items():
            name = self.task_names.get(tid, str(tid))
            prefix = f"task_{name}"
            for mk, vals in m.items():
                finite_vals = [v for v in vals if v != float("inf") and v == v]
                results[f"{prefix}/{mk}"] = sum(finite_vals) / max(len(finite_vals), 1)

        self.model.train()

        logger.info(
            "Evaluation complete — PSNR=%.2f  SSIM=%.4f  (n=%d batches)",
            results.get("psnr", float("nan")),
            results.get("ssim", float("nan")),
            n_batches,
        )
        return results

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def _sample(
        self,
        condition: torch.Tensor,
        task_id: torch.Tensor,
    ) -> torch.Tensor:
        """Generate restored images from *condition* using the diffusion model.

        Calls ``diffusion.sample()`` if available; otherwise falls back
        to sequential DDPM denoising.

        Parameters
        ----------
        condition : torch.Tensor
            Degraded input, shape ``(B, C, H, W)``.
        task_id : torch.Tensor
            Task IDs, shape ``(B,)``.

        Returns
        -------
        torch.Tensor
            Restored images, shape ``(B, C, H, W)``.
        """
        if hasattr(self.diffusion, "sample"):
            return self.diffusion.sample(
                self.model,
                shape=condition.shape,
                condition=condition,
                task_id=task_id,
                num_steps=self.num_steps,
            )

        # Fallback: manual DDPM-style denoising
        return self._ddpm_fallback(condition, task_id)

    def _ddpm_fallback(
        self,
        condition: torch.Tensor,
        task_id: torch.Tensor,
    ) -> torch.Tensor:
        """Sequential DDPM reverse-process (timestep-by-timestep)."""
        B, C, H, W = condition.shape
        x_t = torch.randn(B, C, H, W, device=self.device)

        T = self.diffusion.num_timesteps
        step_size = max(1, T // self.num_steps)
        timesteps = list(range(T - 1, -1, -step_size))

        for t_val in timesteps:
            t = torch.full((B,), t_val, dtype=torch.long, device=self.device)
            x_input = torch.cat([condition, x_t], dim=1)
            pred_noise = self.model(x_input, t, task_id=task_id)

            if hasattr(self.diffusion, "p_mean_variance"):
                out = self.diffusion.p_mean_variance(
                    self.model, x_t, t, condition=condition, task_id=task_id
                )
                x_t = out["mean"]
            else:
                # Direct noise subtraction fallback
                alpha_bar_t = self.diffusion.alphas_cumprod[t_val]
                x_t = (x_t - (1 - alpha_bar_t).sqrt() * pred_noise) / alpha_bar_t.sqrt()

        return x_t

"""
taskcond_diffusion.evaluation.evaluator
==========================================
Evaluation pipeline: runs DDIM/DDPM sampling and computes PSNR/SSIM/LPIPS
plus runtime and memory profiling for the efficiency analysis.

The Evaluator loads a trained model, iterates over a validation DataLoader,
generates restored images via the diffusion reverse process, and aggregates
quality metrics per task and overall.

References
----------
- DDIM (Song et al., ICLR 2021). arXiv:2010.02502
- Palette (Saharia et al., SIGGRAPH 2022): evaluation protocol. arXiv:2111.05826
- DiffBIR (Lin et al., 2023): arXiv:2308.14197

Public API::

    from taskcond_diffusion.evaluation.evaluator import Evaluator

Example
-------
>>> evaluator = Evaluator(cfg.evaluation, model, diffusion, val_loader)
>>> results = evaluator.evaluate()
>>> results["psnr"]                    # mean PSNR over all tasks
>>> results["inference_time_per_img"]  # seconds per image
>>> results["gpu_memory_mb"]           # peak GPU memory in MB
>>> results["task_denoise/psnr"]       # per-task metrics
"""

from __future__ import annotations

import logging
import time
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

        - ``num_steps``              : int    DDIM/DDPM sampling steps (default 50)
        - ``compute_lpips``          : bool   Compute LPIPS (default False)
        - ``compute_runtime``        : bool   Measure inference time + GPU memory
                                              (default True)
        - ``max_batches``            : int | None — stop after N batches
        - ``task_names``             : list[str] — task-ID → name mapping
        - ``clamp_output``           : bool   Clamp generated images to [−1, 1]
        - ``save_per_sample``        : bool   Return per-sample metric list for
                                              failure analysis (default False)

    model : nn.Module
        Trained ``TaskCondUNet``.
    diffusion : object
        ``GaussianDiffusion`` with a ``sample()`` method accepting
        ``(model, shape, condition, task_id)``.
    val_loader : DataLoader
        Validation DataLoader (``restoration_collate`` format).
    device : str | torch.device | None
        Target device.  Inferred from ``model`` if ``None``.

    Example
    -------
    >>> ev  = Evaluator(cfg, model, diffusion, val_loader)
    >>> res = ev.evaluate()
    >>> print(f"PSNR={res['psnr']:.2f}  time={res['inference_time_per_img']:.3f}s")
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

        self.num_steps: int          = int(cfg.get("num_steps", 50))
        self.compute_lpips_: bool    = bool(cfg.get("compute_lpips", False))
        self.compute_runtime: bool   = bool(cfg.get("compute_runtime", True))
        self.max_batches: int | None = cfg.get("max_batches", None)
        self.clamp_output: bool      = bool(cfg.get("clamp_output", True))
        self.save_per_sample: bool   = bool(cfg.get("save_per_sample", False))

        task_names_list = list(cfg.get("task_names", []))
        self.task_names: dict[int, str] = {
            i: n for i, n in enumerate(task_names_list)
        }

        if self.max_batches is not None:
            self.max_batches = int(self.max_batches)

        # Per-sample records — populated when save_per_sample=True
        self.per_sample_records: list[dict] = []

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        """Run full evaluation and return aggregated metrics.

        Returns
        -------
        dict[str, float]
            Keys include:

            - ``"psnr"`` / ``"ssim"`` / ``"lpips"`` — global means
            - ``"task_{name}/psnr"`` etc. — per-task means
            - ``"inference_time_per_img"`` — seconds (if compute_runtime=True)
            - ``"inference_time_total"`` — total seconds
            - ``"gpu_memory_mb"`` — peak GPU MB (CUDA only)
            - ``"n_samples"`` — total images evaluated
        """
        self.model.eval()
        self.per_sample_records = []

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

        # Reset GPU memory tracking
        if self.compute_runtime and self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        total_time = 0.0
        n_samples  = 0
        n_batches  = 0

        for batch in self.val_loader:
            if self.max_batches is not None and n_batches >= self.max_batches:
                break

            condition = batch["input"].to(self.device)
            target    = batch["target"].to(self.device)
            task_id   = batch["task_id"].to(self.device)
            B         = condition.shape[0]

            # ── Timed sampling ─────────────────────────────────────────
            t_start = time.perf_counter()
            pred    = self._sample(condition, task_id)
            if self.compute_runtime and self.device.type == "cuda":
                torch.cuda.synchronize(self.device)   # wait for GPU kernel
            t_elapsed = time.perf_counter() - t_start

            total_time += t_elapsed
            n_samples  += B

            if self.clamp_output:
                pred = pred.clamp(-1.0, 1.0)

            # Rescale [-1, 1] → [0, 1] for PSNR/SSIM
            pred_01   = (pred   + 1.0) * 0.5
            target_01 = (target + 1.0) * 0.5

            psnr = compute_psnr(pred_01, target_01)   # (B,)
            ssim = compute_ssim(pred_01, target_01)   # (B,)

            all_metrics["psnr"].extend(psnr.cpu().tolist())
            all_metrics["ssim"].extend(ssim.cpu().tolist())
            all_metrics["inference_time_s"].extend([t_elapsed / B] * B)

            if self.compute_lpips_ and _lpips_fn is not None:
                with torch.no_grad():
                    lp = _lpips_fn(pred, target).squeeze().cpu()
                if lp.ndim == 0:
                    lp = lp.unsqueeze(0)
                all_metrics["lpips"].extend(lp.tolist())

            # ── Per-task accumulation ──────────────────────────────────
            for i, tid in enumerate(task_id.tolist()):
                tid = int(tid)
                task_metrics[tid]["psnr"].append(psnr[i].item())
                task_metrics[tid]["ssim"].append(ssim[i].item())

                if self.save_per_sample:
                    self.per_sample_records.append({
                        "task_id":       tid,
                        "task_name":     self.task_names.get(tid, str(tid)),
                        "psnr":          psnr[i].item(),
                        "ssim":          ssim[i].item(),
                        "time_s":        t_elapsed / B,
                        "pred":          pred[i].cpu(),
                        "target":        target[i].cpu(),
                        "condition":     condition[i].cpu(),
                    })

            n_batches += 1

        # ── Aggregate ─────────────────────────────────────────────────
        results: dict[str, float] = {}

        for metric_key, values in all_metrics.items():
            finite = [v for v in values if v == v and v != float("inf")]
            results[metric_key] = sum(finite) / max(len(finite), 1)

        for tid, m in task_metrics.items():
            name   = self.task_names.get(tid, str(tid))
            prefix = f"task_{name}"
            for mk, vals in m.items():
                finite = [v for v in vals if v == v and v != float("inf")]
                results[f"{prefix}/{mk}"] = sum(finite) / max(len(finite), 1)

        # ── Runtime summary ───────────────────────────────────────────
        if self.compute_runtime:
            results["inference_time_per_img"] = (
                total_time / max(n_samples, 1)
            )
            results["inference_time_total"] = total_time
            results["n_samples"] = float(n_samples)

            if self.device.type == "cuda":
                peak_bytes = torch.cuda.max_memory_allocated(self.device)
                results["gpu_memory_mb"] = peak_bytes / (1024 ** 2)

        self.model.train()

        logger.info(
            "Evaluation — PSNR=%.2f  SSIM=%.4f  "
            "time/img=%.3fs  mem=%.0f MB  (n=%d)",
            results.get("psnr", float("nan")),
            results.get("ssim", float("nan")),
            results.get("inference_time_per_img", float("nan")),
            results.get("gpu_memory_mb", 0.0),
            n_samples,
        )
        return results

    # ------------------------------------------------------------------
    # Failure analysis helper
    # ------------------------------------------------------------------

    def worst_samples(
        self,
        n: int = 16,
        metric: str = "psnr",
        per_task: bool = False,
    ) -> list[dict]:
        """Return the *n* samples with the lowest *metric* score.

        Must call :meth:`evaluate` with ``save_per_sample=True`` first.

        Parameters
        ----------
        n : int
            Number of worst samples to return (default 16).
        metric : str
            ``"psnr"`` (default) or ``"ssim"`` — lower = worse.
        per_task : bool
            If True, return *n* worst samples **per task** separately.

        Returns
        -------
        list[dict]
            Sorted from worst to best.  Each dict has keys:
            ``task_id``, ``task_name``, ``psnr``, ``ssim``,
            ``pred``, ``target``, ``condition``.
        """
        if not self.per_sample_records:
            raise RuntimeError(
                "No per-sample records found. "
                "Call evaluate() with save_per_sample=True first."
            )

        reverse = metric in ("psnr", "ssim")   # lower is worse for PSNR/SSIM
        records = sorted(self.per_sample_records, key=lambda r: r[metric],
                         reverse=False)   # ascending → worst first

        if not per_task:
            return records[:n]

        by_task: dict[int, list] = defaultdict(list)
        for r in records:
            by_task[r["task_id"]].append(r)

        out = []
        for task_records in by_task.values():
            out.extend(task_records[:n])
        return out

    # ------------------------------------------------------------------
    # Sampling
    # ------------------------------------------------------------------

    def _sample(
        self,
        condition: torch.Tensor,
        task_id: torch.Tensor,
    ) -> torch.Tensor:
        """Generate restored images via the diffusion model."""
        if hasattr(self.diffusion, "sample"):
            return self.diffusion.sample(
                self.model,
                shape=condition.shape,
                condition=condition,
                task_id=task_id,
                num_steps=self.num_steps,
            )
        return self._ddpm_fallback(condition, task_id)

    def _ddpm_fallback(
        self,
        condition: torch.Tensor,
        task_id: torch.Tensor,
    ) -> torch.Tensor:
        """Sequential DDPM reverse-process (timestep-by-timestep)."""
        B, C, H, W = condition.shape
        x_t = torch.randn(B, C, H, W, device=self.device)

        T         = self.diffusion.num_timesteps
        step_size = max(1, T // self.num_steps)
        timesteps = list(range(T - 1, -1, -step_size))

        for t_val in timesteps:
            t          = torch.full((B,), t_val, dtype=torch.long, device=self.device)
            x_input    = torch.cat([condition, x_t], dim=1)
            pred_noise = self.model(x_input, t, task_id=task_id)

            if hasattr(self.diffusion, "p_mean_variance"):
                out = self.diffusion.p_mean_variance(
                    self.model, x_t, t, condition=condition, task_id=task_id
                )
                x_t = out["mean"]
            else:
                alpha_bar_t = self.diffusion.alphas_cumprod[t_val].to(self.device)
                x_t = (x_t - (1 - alpha_bar_t).sqrt() * pred_noise) / alpha_bar_t.sqrt()

        return x_t

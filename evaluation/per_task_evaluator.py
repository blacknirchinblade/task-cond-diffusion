"""Per-task evaluator for multi-task restoration models.

Evaluates a trained model on each task's test set, computing the full
set of image quality metrics appropriate for each restoration task:

- **Denoise / Deblur / Low-light**: PSNR, SSIM, LPIPS, MAE
- **Super-Resolution**: PSNR-Y, SSIM-Y (Y-channel, standard for SR papers),
  PSNR (RGB), SSIM (RGB), LPIPS, MAE

All metrics are computed per-image and averaged, avoiding the batch-size
weighting artefact from per-batch averaging.

Reference:
    - All-in-One (Li et al., CVPR 2022) — per-task evaluation protocol
    - EDSR / SwinIR — PSNR-Y / SSIM-Y as primary SR metrics
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import torch
import torch.nn as nn
from omegaconf import DictConfig
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from torch import Tensor
from torch.utils.data import DataLoader

from diffusion.reverse_process import ReverseDiffusion
from diffusion.schedule import DiffusionSchedule
from evaluation.metrics import (
    LPIPSMetric,
    mae_batch,
    psnr_batch,
    psnr_y_batch,
    ssim_batch,
    ssim_y_batch,
    to_01,
)

logger = logging.getLogger(__name__)
console = Console(force_terminal=True, force_jupyter=False)

# Tasks for which Y-channel metrics are the primary benchmark standard
_SR_TASKS: frozenset[str] = frozenset({"superres", "super_res", "sr"})


def _collect(tensor: Tensor) -> list[float]:
    """Convert a scalar or (B,) tensor to a flat Python list."""
    t = tensor.detach().cpu().reshape(-1)
    return t.tolist()


class PerTaskEvaluator:
    """Evaluates a restoration model on each task independently.

    Runs reverse diffusion sampling on each task's test set, then computes
    all relevant image quality metrics between the restored and ground-truth
    images.  Metrics are accumulated per-image for correct unweighted
    averaging regardless of last-batch size.

    Args:
        model:  Trained noise-predicting network.
        config: Full project configuration.
        device: Torch device for evaluation.
    """

    def __init__(
        self,
        model: nn.Module,
        config: DictConfig,
        device: torch.device,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device

        self.schedule = DiffusionSchedule(config).to(device)
        self.reverse_diffusion = ReverseDiffusion(self.schedule, config)
        self.lpips_metric = LPIPSMetric(net="alex")

        vr = config.data.get("value_range", [-1.0, 1.0])
        self.vmin: float = float(vr[0])
        self.vmax: float = float(vr[1])

    @staticmethod
    def _make_batch_progress(disable: bool = False) -> Progress:
        """Create per-task batch progress bar."""
        return Progress(
            SpinnerColumn(style="cyan"),
            TextColumn("{task.description}"),
            BarColumn(bar_width=None),
            TaskProgressColumn(style="bold white"),
            MofNCompleteColumn(),
            TextColumn("PSNR {task.fields[psnr]}"),
            TextColumn("SSIM {task.fields[ssim]}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            transient=False,
            disable=disable,
        )

    @staticmethod
    def _make_task_progress(disable: bool = False) -> Progress:
        """Create overall task-level progress bar."""
        return Progress(
            SpinnerColumn(style="magenta"),
            TextColumn("{task.description}"),
            BarColumn(bar_width=None),
            TaskProgressColumn(style="bold white"),
            MofNCompleteColumn(),
            TextColumn("Current: {task.fields[current]}"),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
            transient=False,
            disable=disable,
        )

    # ------------------------------------------------------------------
    # Single-task evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def evaluate_task(
        self,
        dataloader: DataLoader,
        task_name: str,
        sampling_method: Optional[str] = None,
        sampling_steps: Optional[int] = None,
        show_progress: bool = True,
    ) -> dict[str, float]:
        """Evaluate the model on a single task.

        For **super-resolution** tasks the primary metrics are PSNR-Y and
        SSIM-Y (Y-channel of BT.601 YCbCr), consistent with EDSR / SwinIR /
        RealESRGAN benchmarks.  RGB PSNR / SSIM are also reported.

        For all other tasks PSNR, SSIM, LPIPS and MAE are reported.

        Args:
            dataloader: DataLoader for the task's test set.
            task_name: Name of the task (``"superres"``, ``"denoise"``, etc.).
            sampling_method: Override sampling method (``"ddpm"`` or ``"ddim"``).
            sampling_steps: Override number of DDIM steps.

        Returns:
            Dictionary of per-image-averaged metrics.
        """
        self.model.eval()
        is_sr = task_name.lower() in _SR_TASKS

        # Per-image metric accumulators
        all_psnr:   list[float] = []
        all_ssim:   list[float] = []
        all_lpips:  list[float] = []
        all_mae:    list[float] = []
        all_psnr_y: list[float] = []
        all_ssim_y: list[float] = []

        method = sampling_method or self.config.diffusion.sampling.method
        steps  = sampling_steps or self.config.diffusion.sampling.get("ddim_steps", 100)

        try:
            total_batches = len(dataloader)
        except TypeError:
            total_batches = None

        with self._make_batch_progress(disable=not show_progress) as progress:
            batch_task = progress.add_task(
                f"[cyan]Eval {task_name} ({method.upper()})",
                total=total_batches,
                psnr="--",
                ssim="--",
            )
            if total_batches is None:
                log_every = 50
            else:
                # Print ~20 textual checkpoints max to keep logs readable.
                log_every = max(1, total_batches // 20)

            for batch_idx, batch in enumerate(dataloader, start=1):
                should_log_batch = (
                    batch_idx == 1
                    or batch_idx % log_every == 0
                    or (total_batches is not None and batch_idx == total_batches)
                )
                if should_log_batch:
                    console.print(
                        f"[dim]{task_name}: starting batch {batch_idx}/"
                        f"{total_batches if total_batches is not None else '?'}[/dim]"
                    )

                degraded = batch["degraded"].to(self.device)
                clean    = batch["clean"].to(self.device)
                task_ids = batch["task_id"]
                if isinstance(task_ids, Tensor):
                    task_ids = task_ids.to(self.device)
                else:
                    task_ids = torch.tensor(task_ids, device=self.device)

                # ---- Reverse diffusion ----------------------------------------
                if method == "ddim":
                    restored = self.reverse_diffusion.ddim_sample(
                        self.model, clean.shape, degraded,
                        task_id=task_ids, steps=steps, progress=False,
                    )
                else:
                    restored = self.reverse_diffusion.p_sample_loop(
                        self.model, clean.shape, degraded,
                        task_id=task_ids, progress=False,
                    )

                restored = torch.clamp(restored, self.vmin, self.vmax)

                # ---- Normalise to [0, 1] for PSNR / SSIM / MAE ---------------
                r01 = to_01(restored, self.vmin, self.vmax)
                c01 = to_01(clean,    self.vmin, self.vmax)

                # RGB PSNR + SSIM (all tasks)
                all_psnr.extend(_collect(psnr_batch(r01, c01, data_range=1.0)))
                all_ssim.extend(_collect(ssim_batch(r01, c01, data_range=1.0)))

                # MAE (all tasks)
                all_mae.extend(_collect(mae_batch(r01, c01)))

                # Y-channel metrics (super-resolution tasks)
                if is_sr:
                    all_psnr_y.extend(_collect(psnr_y_batch(r01, c01, data_range=1.0)))
                    all_ssim_y.extend(_collect(ssim_y_batch(r01, c01, data_range=1.0)))

                # LPIPS: expects [-1, 1] (use original restored / clean)
                if self.lpips_metric is not None:
                    lpips_vals = _collect(self.lpips_metric(restored, clean))
                    all_lpips.extend(lpips_vals)

                progress.update(
                    batch_task,
                    advance=1,
                    psnr=f"{sum(all_psnr) / len(all_psnr):.2f}" if all_psnr else "--",
                    ssim=f"{sum(all_ssim) / len(all_ssim):.4f}" if all_ssim else "--",
                )

                if should_log_batch:
                    console.print(
                        f"[dim]{task_name}: finished batch {batch_idx}/{total_batches if total_batches is not None else '?'} "
                        f"| PSNR {sum(all_psnr) / len(all_psnr):.2f} | SSIM {sum(all_ssim) / len(all_ssim):.4f}[/dim]"
                    )

        n = max(len(all_psnr), 1)
        results: dict[str, float] = {
            "psnr":  sum(all_psnr)  / n,
            "ssim":  sum(all_ssim)  / n,
            "lpips": sum(all_lpips) / max(len(all_lpips), 1),
            "mae":   sum(all_mae)   / n,
            "num_samples": float(n),
        }

        if is_sr:
            results["psnr_y"] = sum(all_psnr_y) / n
            results["ssim_y"] = sum(all_ssim_y) / n

        return results

    # ------------------------------------------------------------------
    # Multi-task wrapper
    # ------------------------------------------------------------------

    def evaluate_all_tasks(
        self,
        task_loaders: dict[str, DataLoader],
        sampling_method: Optional[str] = None,
        sampling_steps: Optional[int] = None,
        show_progress: bool = True,
    ) -> dict[str, dict[str, float]]:
        """Evaluate the model on all tasks and display a summary table.

        Args:
            task_loaders: Mapping from task name to its test DataLoader.
            sampling_method: Override sampling method for all tasks.
            sampling_steps: Override DDIM steps for all tasks.

        Returns:
            Nested dict: ``{task_name: {metric_name: value}}``.
        """
        all_results: dict[str, dict[str, float]] = {}
        items = list(task_loaders.items())

        with self._make_task_progress(disable=not show_progress) as progress:
            overall_task = progress.add_task(
                "[bold cyan]Evaluating tasks",
                total=len(items),
                current="-",
            )

            for task_name, loader in items:
                progress.update(overall_task, current=task_name)
                console.rule(f"[bold cyan]Evaluating task: {task_name}[/bold cyan]")
                results = self.evaluate_task(
                    loader, task_name,
                    sampling_method=sampling_method,
                    sampling_steps=sampling_steps,
                    show_progress=show_progress,
                )
                all_results[task_name] = results
                progress.advance(overall_task)

        self._print_results_table(all_results)
        return all_results

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    @staticmethod
    def _print_results_table(results: dict[str, dict[str, float]]) -> None:
        """Prints a Rich table with all available metrics per task."""
        # Check if any SR task exists (determines whether to show Y columns)
        has_sr = any(
            "psnr_y" in metrics
            for metrics in results.values()
        )

        table = Table(
            title="[bold]Evaluation Results[/bold]",
            show_header=True,
            header_style="bold magenta",
            border_style="bright_blue",
        )
        table.add_column("Task",      style="cyan",    no_wrap=True)
        table.add_column("PSNR ↑",    justify="right")
        table.add_column("SSIM ↑",    justify="right")
        if has_sr:
            table.add_column("PSNR-Y ↑", justify="right")
            table.add_column("SSIM-Y ↑", justify="right")
        table.add_column("LPIPS ↓",   justify="right")
        table.add_column("MAE ↓",     justify="right")
        table.add_column("# Samples", justify="right")

        for task, m in results.items():
            is_sr = "psnr_y" in m
            row: list[str] = [
                task,
                f"{m['psnr']:.2f} dB",
                f"{m['ssim']:.4f}",
            ]
            if has_sr:
                row += [
                    f"{m['psnr_y']:.2f} dB" if is_sr else "—",
                    f"{m['ssim_y']:.4f}"     if is_sr else "—",
                ]
            row += [
                f"{m['lpips']:.4f}",
                f"{m['mae']:.5f}",
                str(int(m.get("num_samples", 0))),
            ]
            table.add_row(*row)

        console.print()
        console.print(table)

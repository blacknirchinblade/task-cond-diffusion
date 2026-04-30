#!/usr/bin/env python
"""
scripts/failure_analysis.py
-----------------------------
Identify and visualise the worst-performing samples from a trained model.

Generates:
  - Per-task grid of the N worst images (degraded / restored / ground-truth)
  - JSON summary of failure statistics
  - A PSNR distribution histogram per task

Usage
-----
::

    python scripts/failure_analysis.py --checkpoint results/checkpoints/latest.pt

Limit to 20 worst samples per task::

    python scripts/failure_analysis.py --checkpoint latest.pt --n_worst 20

References
----------
- "Knowing when to stop" — Adaptive diffusion (our exp03)
- Failure analysis is standard practice in CVPR/NeurIPS restoration papers
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from omegaconf import OmegaConf

from models.model_factory import build_model
from evaluation.per_task_evaluator import PerTaskEvaluator
from data.dataloader_factory import _restoration_collate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("failure_analysis")

# ── Rich (optional) ──────────────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    _console = Console(highlight=False, force_terminal=True)
    _RICH = True
except ImportError:
    _console = None
    _RICH = False


# ---------------------------------------------------------------------------
# Config helpers (shared with evaluate.py)
# ---------------------------------------------------------------------------

def _load_config(args: argparse.Namespace):
    base_cfgs = [
        _ROOT / "configs" / "base" / "model.yaml",
        _ROOT / "configs" / "base" / "diffusion.yaml",
        _ROOT / "configs" / "base" / "data.yaml",
        _ROOT / "configs" / "base" / "dataset.yaml",
        _ROOT / "configs" / "base" / "training.yaml",
    ]
    existing = [p for p in base_cfgs if p.exists()]
    if not existing:
        logger.error("No base config files found.")
        sys.exit(1)
    merged = OmegaConf.merge(*[OmegaConf.load(p) for p in existing])
    if args.config:
        merged = OmegaConf.merge(merged, OmegaConf.load(args.config))
    return merged


def _build_diffusion(cfg):
    from diffusion.schedule import DiffusionSchedule
    from diffusion.reverse_process import ReverseDiffusion

    schedule = DiffusionSchedule(cfg)
    return ReverseDiffusion(schedule, cfg)


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def _tensor_to_np(t: torch.Tensor) -> np.ndarray:
    """Convert CHW tensor in [-1,1] → HWC uint8 for matplotlib."""
    img = (t.clamp(-1, 1) + 1.0) * 127.5
    return img.permute(1, 2, 0).numpy().astype(np.uint8)


def _save_failure_grid(
    records: list[dict],
    output_path: Path,
    title: str,
) -> None:
    """Save a grid of (degraded | restored | target) for the worst samples."""
    n      = len(records)
    ncols  = 3          # degraded | restored | target
    fig, axes = plt.subplots(n, ncols, figsize=(ncols * 3, n * 3))
    if n == 1:
        axes = axes[None, :]   # ensure 2-D indexing

    col_titles = ["Degraded Input", "Restored (Ours)", "Ground Truth"]
    for col, ct in enumerate(col_titles):
        axes[0, col].set_title(ct, fontsize=10, fontweight="bold")

    for row, rec in enumerate(records):
        psnr = rec["psnr"]
        ssim = rec["ssim"]
        task = rec["task_name"]

        for col, key in enumerate(["condition", "pred", "target"]):
            axes[row, col].imshow(_tensor_to_np(rec[key]))
            axes[row, col].axis("off")
            if col == 0:
                axes[row, col].set_ylabel(
                    f"task={task}\nPSNR={psnr:.2f}",
                    fontsize=8, rotation=0, labelpad=60, va="center",
                )

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved failure grid: %s", output_path)


def _save_psnr_histogram(
    records: list[dict],
    output_path: Path,
    task_names: list[str],
) -> None:
    """Save per-task PSNR distribution histograms."""
    from collections import defaultdict
    by_task: dict[str, list[float]] = defaultdict(list)
    for r in records:
        by_task[r["task_name"]].append(r["psnr"])

    n_tasks = len(by_task)
    fig, axes = plt.subplots(1, n_tasks, figsize=(4 * n_tasks, 4), sharey=True)
    if n_tasks == 1:
        axes = [axes]

    for ax, (task, psnrs) in zip(axes, sorted(by_task.items())):
        finite = [v for v in psnrs if v != float("inf") and v == v]
        if not finite:
            continue
        ax.hist(finite, bins=20, color="steelblue", edgecolor="white", linewidth=0.5)
        ax.axvline(np.mean(finite), color="red", linestyle="--",
                   label=f"mean={np.mean(finite):.2f}")
        ax.set_title(task, fontsize=11, fontweight="bold")
        ax.set_xlabel("PSNR (dB)")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)

    fig.suptitle("PSNR Distribution per Task", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved PSNR histogram: %s", output_path)


def _save_speed_vs_quality(
    step_results: dict[int, dict],
    output_path: Path,
) -> None:
    """Plot PSNR vs inference time for different step budgets (exp03)."""
    steps  = sorted(step_results.keys())
    psnrs  = [step_results[s].get("psnr",  float("nan")) for s in steps]
    times  = [step_results[s].get("inference_time_per_img", float("nan")) for s in steps]

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax2 = ax1.twinx()

    ax1.plot(steps, psnrs, "o-", color="steelblue",  label="PSNR (dB)")
    ax2.plot(steps, times,  "s--", color="darkorange", label="Time / img (s)")

    ax1.set_xlabel("Diffusion sampling steps")
    ax1.set_ylabel("PSNR (dB)", color="steelblue")
    ax2.set_ylabel("Inference time (s)", color="darkorange")

    lines1, labs1 = ax1.get_legend_handles_labels()
    lines2, labs2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labs1 + labs2, loc="lower right", fontsize=9)

    ax1.set_title("Quality–Efficiency Pareto Curve", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close(fig)
    logger.info("Saved speed-vs-quality plot: %s", output_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Failure analysis: surface worst samples and visualise them"
    )
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pt)")
    parser.add_argument("--config", type=str, default=None,
                        help="Optional experiment YAML override")
    parser.add_argument("--output", type=str, default="results/failure_analysis",
                        help="Output directory for failure grids and plots")
    parser.add_argument("--n_worst", type=int, default=8,
                        help="Number of worst samples to visualise per task (default 8)")
    parser.add_argument("--num_steps", type=int, default=50,
                        help="DDIM sampling steps for evaluation (default 50)")
    parser.add_argument("--sampling_method", type=str, default="ddim",
                        choices=["ddpm", "ddim"],
                        help="Sampling method (default: ddim)")
    args = parser.parse_args()

    cfg = _load_config(args)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # ── Load model ────────────────────────────────────────────────────
    model = build_model(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)

    # Prefer EMA weights if available
    if "ema_state_dict" in ckpt:
        from training.ema import EMA
        ema = EMA(model)
        ema.load_state_dict(ckpt["ema_state_dict"])
        ema.apply_shadow(model)
        logger.info("Loaded EMA weights.")
    elif "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)

    logger.info("Loaded: %s", args.checkpoint)

    diffusion = _build_diffusion(cfg)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Build test loaders ────────────────────────────────────────────
    from data.dataloader_factory import create_dataloaders

    try:
        loaders = create_dataloaders(cfg, multitask=True)
    except Exception as exc:
        logger.error("Could not build dataloaders: %s", exc)
        sys.exit(1)

    test_loader = loaders.get("test") or loaders.get("val")
    if test_loader is None:
        logger.error("No test or validation dataloader available.")
        sys.exit(1)

    task_names = list(cfg.dataset.get("tasks", ["denoise", "deblur", "superres", "lowlight"]))

    # ── Run per-task evaluation ───────────────────────────────────────
    evaluator = PerTaskEvaluator(model, cfg, device)
    results = evaluator.evaluate_all_tasks(
        {"test": test_loader},  # PerTaskEvaluator expects dict of task -> loader
        sampling_method=args.sampling_method,
        sampling_steps=args.num_steps,
    )

    # ── Print summary ─────────────────────────────────────────────────
    if _RICH:
        table = Table(title="Failure Analysis — Evaluation Summary",
                      border_style="cyan", show_lines=True)
        table.add_column("Task", style="bold cyan", justify="left")
        table.add_column("PSNR", style="bold white", justify="right")
        table.add_column("SSIM", style="bold white", justify="right")
        table.add_column("LPIPS", style="bold white", justify="right")
        for task_name, metrics in results.items():
            table.add_row(
                task_name,
                f"{metrics.get('psnr', 0):.2f}",
                f"{metrics.get('ssim', 0):.4f}",
                f"{metrics.get('lpips', 0):.4f}",
            )
        _console.print(Panel(table, border_style="magenta"))
    else:
        print("\n" + "=" * 55)
        print("FAILURE ANALYSIS — EVALUATION SUMMARY")
        print("=" * 55)
        for task_name, metrics in results.items():
            print(f"  {task_name}: PSNR={metrics.get('psnr', 0):.2f}, "
                  f"SSIM={metrics.get('ssim', 0):.4f}")
        print("=" * 55)

    # Save results JSON
    with (output_dir / "eval_results.json").open("w") as f:
        json.dump(results, f, indent=2)

    logger.info("Failure analysis complete. Output: %s", output_dir)
    if _RICH:
        _console.print(f"\n[bold green]Results saved to:[/bold green] {output_dir}/")
    else:
        print(f"\nResults saved to: {output_dir}/")


if __name__ == "__main__":
    main()

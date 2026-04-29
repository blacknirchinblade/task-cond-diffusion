"""Evaluation entry point for TaskCondDiff.

Loads a trained checkpoint, runs inference on test sets, computes metrics,
and generates comparison figures.

Usage::

    python scripts/evaluate.py --config configs/experiments/multitask_base.yaml \\
        --checkpoint results/checkpoints/best.pt \\
        --sampling_method ddim --sampling_steps 100
"""

from __future__ import annotations

import argparse
import csv
import logging
import multiprocessing
import os
import sys
from pathlib import Path

multiprocessing.set_start_method("spawn", force=True)

import torch
from omegaconf import DictConfig, OmegaConf
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from data.dataloader_factory import create_dataloaders, DATASET_REGISTRY, _build_task_dataset
from evaluation.per_task_evaluator import PerTaskEvaluator
from models.model_factory import build_model
from training.ema import EMA

console = Console(force_terminal=True, force_jupyter=False)


def setup_logging() -> None:
    """Configures Rich-based logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


def load_config(config_path: str) -> DictConfig:
    """Loads and merges base + experiment configs."""
    base_dir = PROJECT_ROOT / "configs" / "base"
    base_configs = []
    for name in ("model", "training", "data", "dataset", "diffusion", "loss"):
        path = base_dir / f"{name}.yaml"
        if path.exists():
            base_configs.append(OmegaConf.load(str(path)))
    base = OmegaConf.merge(*base_configs)
    config_file = Path(config_path)
    if not config_file.is_absolute():
        config_file = PROJECT_ROOT / config_file
    experiment = OmegaConf.load(str(config_file))
    return OmegaConf.merge(base, experiment)


def load_checkpoint(
    model: torch.nn.Module, checkpoint_path: str, device: torch.device, use_ema: bool = True
) -> torch.nn.Module:
    """Loads model weights from checkpoint, preferring EMA weights.

    Args:
        model: Model to load weights into.
        checkpoint_path: Path to ``.pt`` checkpoint.
        device: Target device.
        use_ema: Whether to use EMA weights if available.

    Returns:
        Model with loaded weights.
    """
    state = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if use_ema and "ema_state_dict" in state:
        console.print("[bold yellow]Loading EMA weights.[/bold yellow]")
        ema = EMA(model)
        ema.load_state_dict(state["ema_state_dict"])
        ema.apply_shadow(model)
    else:
        model.load_state_dict(state["model_state_dict"])

    console.print(
        f"Loaded checkpoint from epoch {state.get('epoch', '?')} "
        f"(step {state.get('global_step', '?')})"
    )
    return model


def build_test_loaders(config: DictConfig) -> dict[str, torch.utils.data.DataLoader]:
    """Builds per-task test dataloaders.

    Args:
        config: Full project config.

    Returns:
        Dictionary mapping task names to test DataLoaders.
    """
    from torch.utils.data import DataLoader

    task_loaders: dict[str, DataLoader] = {}

    for task_name in DATASET_REGISTRY:
        ds = _build_task_dataset(config, task_name, "test")
        if ds is not None:
            nw = config.training.num_workers
            task_loaders[task_name] = DataLoader(
                ds,
                batch_size=config.training.batch_size,
                shuffle=False,
                num_workers=nw,
                pin_memory=config.training.pin_memory,
                persistent_workers=(nw > 0),
            )

    return task_loaders


def save_results_csv(
    results: dict[str, dict[str, float]], output_path: str | Path
) -> None:
    """Saves evaluation results to a CSV file.

    All available metrics are written.  Super-resolution tasks include
    additional ``psnr_y`` and ``ssim_y`` columns (Y-channel metrics standard
    in SR benchmarks); other tasks have empty strings for those fields.

    Args:
        results: Nested dict of {task: {metric: value}}.
        output_path: Path to the output CSV.
    """
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["task", "psnr", "ssim", "psnr_y", "ssim_y", "lpips", "mae", "num_samples"]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for task, m in results.items():
            writer.writerow({
                "task":        task,
                "psnr":        f"{m.get('psnr', 0.0):.4f}",
                "ssim":        f"{m.get('ssim', 0.0):.6f}",
                "psnr_y":      f"{m['psnr_y']:.4f}" if "psnr_y" in m else "",
                "ssim_y":      f"{m['ssim_y']:.6f}" if "ssim_y" in m else "",
                "lpips":       f"{m.get('lpips', 0.0):.6f}",
                "mae":         f"{m.get('mae', 0.0):.6f}",
                "num_samples": int(m.get("num_samples", 0)),
            })

    console.print(f"Results saved to: [bold]{path}[/bold]")


def main() -> None:
    """Main evaluation entry point."""
    parser = argparse.ArgumentParser(description="TaskCondDiff Evaluation")
    parser.add_argument(
        "--config", type=str, required=True,
        help="Path to experiment config YAML",
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to model checkpoint (.pt)",
    )
    parser.add_argument(
        "--sampling_method", type=str, default=None,
        choices=["ddpm", "ddim"],
        help="Sampling method override",
    )
    parser.add_argument(
        "--sampling_steps", type=int, default=None,
        help="Number of DDIM sampling steps",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Directory for evaluation outputs",
    )
    parser.add_argument(
        "--no_ema", action="store_true",
        help="Skip loading EMA weights",
    )
    parser.add_argument(
        "--override", type=str, action="append", default=[],
        help="Config overrides in key=value format (can be repeated)",
    )
    parser.add_argument(
        "--no_progress", action="store_true",
        help="Disable task/batch progress bars during evaluation",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    # Apply command-line overrides
    if args.override:
        overrides = OmegaConf.from_dotlist(args.override)
        config = OmegaConf.merge(config, overrides)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = build_model(config)
    model = load_checkpoint(model, args.checkpoint, device, use_ema=not args.no_ema)
    model = model.to(device)

    task_loaders = build_test_loaders(config)
    if not task_loaders:
        console.print("[bold red]No test data found. Check data config.[/bold red]")
        sys.exit(1)

    loader_table = Table(
        title="[bold]Evaluation Plan[/bold]",
        show_header=True,
        header_style="bold magenta",
        border_style="bright_blue",
    )
    loader_table.add_column("Task", style="cyan", no_wrap=True)
    loader_table.add_column("# Samples", justify="right")
    loader_table.add_column("# Batches", justify="right")
    for task_name, loader in task_loaders.items():
        num_samples = len(loader.dataset) if hasattr(loader, "dataset") else "?"
        try:
            num_batches = len(loader)
        except TypeError:
            num_batches = "?"
        loader_table.add_row(task_name, str(num_samples), str(num_batches))
    console.print(loader_table)

    evaluator = PerTaskEvaluator(model, config, device)
    results = evaluator.evaluate_all_tasks(
        task_loaders,
        sampling_method=args.sampling_method,
        sampling_steps=args.sampling_steps,
        show_progress=not args.no_progress,
    )

    output_dir = Path(args.output_dir or config.get("output_dir", "results"))
    save_results_csv(results, output_dir / "tables" / "evaluation_results.csv")


if __name__ == "__main__":
    main()

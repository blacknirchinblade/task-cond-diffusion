"""Data pipeline verification script.

Tests degradation correctness, dataset loading, multi-task sampling,
and visualizes sample pairs for manual inspection.

Usage::

    python scripts/test_data_pipeline.py --config configs/base/data.yaml
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.degradations.degradation_engine import DegradationFactory
from evaluation.visualizer import tensor_to_numpy

console = Console(force_terminal=True, force_jupyter=False)


def setup_logging() -> None:
    """Configures Rich-based logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )


def load_full_config() -> object:
    """Loads all base configs merged together."""
    base_dir = PROJECT_ROOT / "configs" / "base"
    configs = []
    for name in ("model", "training", "data", "diffusion", "loss"):
        p = base_dir / f"{name}.yaml"
        if p.exists():
            configs.append(OmegaConf.load(str(p)))
    return OmegaConf.merge(*configs)


def test_degradations(config: object) -> None:
    """Tests each degradation type on a synthetic image."""
    console.print(Panel("[bold cyan]Testing Degradation Engine[/bold cyan]"))

    dummy_image = np.random.rand(256, 256, 3).astype(np.float32)

    degradation_configs = {
        "gaussian": config.data.degradation.denoise,
        "downsample": config.data.degradation.superres,
        "lowlight": config.data.degradation.lowlight,
    }

    factory = DegradationFactory(config.data.degradation.denoise)

    table = Table(title="Degradation Tests", show_header=True, header_style="bold green")
    table.add_column("Degradation")
    table.add_column("Input Shape")
    table.add_column("Output Shape")
    table.add_column("Output Range")
    table.add_column("Status")

    for name, deg_config in degradation_configs.items():
        try:
            local_factory = DegradationFactory(deg_config)
            deg = local_factory.create(name)
            output = deg(dummy_image.copy())
            out_min, out_max = output.min(), output.max()
            table.add_row(
                name,
                str(dummy_image.shape),
                str(output.shape),
                f"[{out_min:.3f}, {out_max:.3f}]",
                "[green]PASS[/green]",
            )
        except Exception as e:
            table.add_row(name, str(dummy_image.shape), "N/A", "N/A", f"[red]FAIL: {e}[/red]")

    console.print(table)


def test_datasets(config: object) -> None:
    """Tests loading a sample from each task dataset."""
    console.print(Panel("[bold cyan]Testing Dataset Classes[/bold cyan]"))

    from data.dataloader_factory import DATASET_REGISTRY, _build_task_dataset

    table = Table(title="Dataset Tests", show_header=True, header_style="bold green")
    table.add_column("Task")
    table.add_column("Samples")
    table.add_column("Degraded Shape")
    table.add_column("Clean Shape")
    table.add_column("Task ID")
    table.add_column("Status")

    for task_name in DATASET_REGISTRY:
        try:
            ds = _build_task_dataset(config, task_name, "train")
            if ds is None:
                table.add_row(task_name, "0", "N/A", "N/A", "N/A", "[yellow]NO DATA[/yellow]")
                continue

            sample = ds[0]
            table.add_row(
                task_name,
                str(len(ds)),
                str(tuple(sample["degraded"].shape)),
                str(tuple(sample["clean"].shape)),
                str(sample["task_id"]),
                "[green]PASS[/green]",
            )
        except Exception as e:
            table.add_row(task_name, "?", "N/A", "N/A", "N/A", f"[red]FAIL: {e}[/red]")

    console.print(table)


def test_multitask_dataset(config: object) -> None:
    """Tests the multi-task dataset and balanced sampler."""
    console.print(Panel("[bold cyan]Testing Multi-Task Dataset[/bold cyan]"))

    from data.dataloader_factory import DATASET_REGISTRY, _build_task_dataset
    from data.datasets.multitask_dataset import MultiTaskDataset, TaskBalancedSampler

    task_datasets = {}
    for task_name in DATASET_REGISTRY:
        ds = _build_task_dataset(config, task_name, "train")
        if ds is not None:
            task_datasets[task_name] = ds

    if not task_datasets:
        console.print("[yellow]No datasets available for multi-task test.[/yellow]")
        return

    multi_ds = MultiTaskDataset(task_datasets)
    sampler = TaskBalancedSampler(multi_ds, shuffle=True)

    console.print(f"Total samples: [bold]{len(multi_ds)}[/bold]")
    console.print(f"Balanced sampler length: [bold]{len(sampler)}[/bold]")

    task_counts: dict[str, int] = {}
    sample_count = min(200, len(sampler))
    indices = list(sampler)[:sample_count]

    for idx in indices:
        sample = multi_ds[idx]
        name = sample["task_name"]
        task_counts[name] = task_counts.get(name, 0) + 1

    table = Table(title="Balanced Sampling Distribution (200 samples)")
    table.add_column("Task")
    table.add_column("Count", justify="right")
    table.add_column("Percentage", justify="right")

    for task, count in sorted(task_counts.items()):
        table.add_row(task, str(count), f"{100*count/sample_count:.1f}%")

    console.print(table)


def visualize_samples(config: object, output_dir: Path) -> None:
    """Saves sample degraded/clean pairs for visual inspection."""
    console.print(Panel("[bold cyan]Visualizing Samples[/bold cyan]"))

    from data.dataloader_factory import DATASET_REGISTRY, _build_task_dataset

    output_dir.mkdir(parents=True, exist_ok=True)
    value_range = tuple(config.data.value_range)

    for task_name in DATASET_REGISTRY:
        ds = _build_task_dataset(config, task_name, "train")
        if ds is None:
            continue

        fig, axes = plt.subplots(2, 4, figsize=(16, 8))

        for i in range(min(4, len(ds))):
            sample = ds[i]
            degraded = tensor_to_numpy(sample["degraded"], value_range)
            clean = tensor_to_numpy(sample["clean"], value_range)

            axes[0, i].imshow(degraded)
            axes[0, i].set_title(f"Degraded {i}")
            axes[0, i].axis("off")

            axes[1, i].imshow(clean)
            axes[1, i].set_title(f"Clean {i}")
            axes[1, i].axis("off")

        fig.suptitle(f"Task: {task_name}", fontsize=14, fontweight="bold")
        fig.tight_layout()

        save_path = output_dir / f"samples_{task_name}.png"
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        console.print(f"  Saved: {save_path}")


def main() -> None:
    """Run all data pipeline tests."""
    setup_logging()
    config = load_full_config()

    console.print(Panel(
        "[bold green]Data Pipeline Verification[/bold green]",
        title="TaskCondDiff",
        border_style="green",
    ))

    test_degradations(config)
    test_datasets(config)
    test_multitask_dataset(config)

    output_dir = PROJECT_ROOT / "results" / "figures" / "data_pipeline"
    visualize_samples(config, output_dir)

    console.print("\n[bold green]All data pipeline tests complete.[/bold green]")


if __name__ == "__main__":
    main()

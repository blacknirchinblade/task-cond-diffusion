#!/usr/bin/env python3
"""Generate evaluation results and comparison tables for all completed experiments.

Scans the results/ directory for completed training runs, loads the best
checkpoint for each, runs per-task evaluation, and produces:

- Per-experiment CSV with PSNR / SSIM / LPIPS / MAE
- Combined comparison table (all experiments side by side)
- Markdown summary table for the paper/report

Usage::

    python scripts/generate_results.py

    # Or target a specific experiment::

    python scripts/generate_results.py --exp results/multitask_base
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf
from rich.console import Console
from rich.table import Table

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.model_factory import build_model
from training.ema import EMA
from evaluation.per_task_evaluator import PerTaskEvaluator
from data.dataloader_factory import create_dataloaders

console = Console(force_terminal=True, force_jupyter=False)
logger = logging.getLogger(__name__)


def find_checkpoints(results_dir: Path) -> list[dict]:
    """Find all experiment directories with checkpoints."""
    experiments = []
    if not results_dir.exists():
        return experiments

    for exp_dir in sorted(results_dir.iterdir()):
        if not exp_dir.is_dir():
            continue
        ckpt_dir = exp_dir / "checkpoints"
        if not ckpt_dir.exists():
            continue

        best_ckpt = ckpt_dir / "best.pt"
        if best_ckpt.exists():
            experiments.append({
                "name": exp_dir.name,
                "path": exp_dir,
                "checkpoint": str(best_ckpt),
            })

    return experiments


def load_experiment_config(ckpt_path: str) -> OmegaConf:
    """Load config from a checkpoint file."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    config = state.get("config")
    if config is None:
        # Try loading from experiment directory
        ckpt_dir = Path(ckpt_path).parent
        exp_dir = ckpt_dir.parent
        config_file = exp_dir / "config.yaml"
        if config_file.exists():
            config = OmegaConf.load(str(config_file))

    if config is None:
        # Fall back to base config
        base_dir = PROJECT_ROOT / "configs" / "base"
        configs = []
        for name in ("model", "training", "data", "dataset", "diffusion", "loss"):
            path = base_dir / f"{name}.yaml"
            if path.exists():
                configs.append(OmegaConf.load(str(path)))
        config = OmegaConf.merge(*configs) if configs else OmegaConf.create()

    return OmegaConf.create(config) if isinstance(config, dict) else config


def evaluate_experiment(exp_info: dict, device: torch.device,
                      skip_eval: bool = False) -> dict:
    """Evaluate a single experiment checkpoint."""
    ckpt_path = exp_info["checkpoint"]
    console.rule(f"[bold cyan]Evaluating: {exp_info['name']}[/bold cyan]")
    console.print(f"Checkpoint: {ckpt_path}")

    config = load_experiment_config(ckpt_path)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    # Build model
    model = build_model(config)

    # Load weights (prefer EMA)
    if "ema_state_dict" in state:
        console.print("[yellow]Loading EMA weights[/yellow]")
        ema = EMA(model)
        ema.load_state_dict(state["ema_state_dict"])
        ema.apply_shadow(model)
    elif "model_state_dict" in state:
        model.load_state_dict(state["model_state_dict"])
    else:
        model.load_state_dict(state)

    model = model.to(device)
    model.eval()

    if skip_eval:
        console.print("[dim]Skipping evaluation (skip_eval=True)[/dim]")
        return {"status": "skipped", "checkpoint": ckpt_path}

    # Try to build dataloaders
    try:
        loaders = create_dataloaders(config, multitask=True)
    except Exception as e:
        logger.warning("Could not build dataloaders: %s", e)
        return {
            "status": "error",
            "error": str(e),
            "checkpoint": ckpt_path,
            "config": config,
        }

    test_loader = loaders.get("test") or loaders.get("val")
    if test_loader is None:
        return {
            "status": "error",
            "error": "No test or validation dataloader available",
            "checkpoint": ckpt_path,
        }

    # Run evaluation
    evaluator = PerTaskEvaluator(model, config, device)
    results = evaluator.evaluate_all_tasks(
        {"evaluation": test_loader},
        sampling_method="ddim",
        sampling_steps=100,
    )

    return {
        "status": "complete",
        "results": results,
        "checkpoint": ckpt_path,
        "config": config,
    }


def save_comparison_table(all_results: list[dict], output_dir: Path) -> None:
    """Save a combined comparison table across all experiments."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect all metrics
    rows = []
    for exp_result in all_results:
        exp_name = exp_result.get("name", "unknown")
        if exp_result.get("status") != "complete":
            rows.append({"experiment": exp_name, "status": exp_result.get("status", "unknown")})
            continue

        for task_name, metrics in exp_result["results"].items():
            row = {
                "experiment": exp_name,
                "task": task_name,
                "psnr": metrics.get("psnr", None),
                "ssim": metrics.get("ssim", None),
                "lpips": metrics.get("lpips", None),
                "mae": metrics.get("mae", None),
                "num_samples": metrics.get("num_samples", None),
            }
            rows.append(row)

    # Save CSV
    csv_path = output_dir / "comparison_results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "experiment", "task", "psnr", "ssim", "lpips", "mae", "num_samples"
        ])
        writer.writeheader()
        writer.writerows(rows)

    console.print(f"\n[green]Comparison table saved to:[/green] {csv_path}")

    # Save JSON
    json_path = output_dir / "comparison_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    console.print(f"[green]Full results saved to:[/green] {json_path}")

    # Print summary table
    table = Table(title="Evaluation Summary", show_header=True, header_style="bold magenta")
    table.add_column("Experiment", style="cyan")
    table.add_column("Task", style="green")
    table.add_column("PSNR ↑", justify="right")
    table.add_column("SSIM ↑", justify="right")
    table.add_column("LPIPS ↓", justify="right")

    for row in rows:
        if row.get("status") == "complete":
            table.add_row(
                row["experiment"],
                row["task"],
                f"{row['psnr']:.2f}" if row["psnr"] else "—",
                f"{row['ssim']:.4f}" if row["ssim"] else "—",
                f"{row['lpips']:.4f}" if row["lpips"] else "—",
            )
        else:
            table.add_row(row["experiment"], "—", "—", "—", row.get("status", "—"))

    console.print()
    console.print(table)


def generate_markdown_report(all_results: list[dict], output_dir: Path) -> None:
    """Generate a markdown summary table for the paper/report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "RESULTS_SUMMARY.md"

    lines = [
        "# Evaluation Results Summary",
        "",
        "Generated automatically by `scripts/generate_results.py`.",
        "",
        "## Per-Experiment Results",
        "",
    ]

    for exp_result in all_results:
        exp_name = exp_result.get("name", "unknown")
        lines.append(f"### {exp_name}")
        lines.append("")

        if exp_result.get("status") != "complete":
            lines.append(f"Status: **{exp_result.get('status', 'unknown')}**")
            lines.append("")
            continue

        lines.append("| Task | PSNR ↑ | SSIM ↑ | LPIPS ↓ | MAE ↓ |")
        lines.append("|------|--------|--------|---------|-------|")

        for task_name, metrics in exp_result["results"].items():
            psnr = f"{metrics['psnr']:.2f}" if "psnr" in metrics else "—"
            ssim = f"{metrics['ssim']:.4f}" if "ssim" in metrics else "—"
            lpips = f"{metrics['lpips']:.4f}" if "lpips" in metrics else "—"
            mae = f"{metrics['mae']:.5f}" if "mae" in metrics else "—"
            lines.append(f"| {task_name} | {psnr} | {ssim} | {lpips} | {mae} |")

        lines.append("")

    with open(md_path, "w") as f:
        f.write("\n".join(lines))

    console.print(f"[green]Markdown report saved to:[/green] {md_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate evaluation results for all experiments")
    parser.add_argument("--exp", type=str, default=None,
                        help="Evaluate a specific experiment (path to checkpoint or exp dir)")
    parser.add_argument("--output", type=str, default="results/evaluation",
                        help="Output directory for results tables")
    parser.add_argument("--skip-eval", action="store_true",
                        help="Skip actual evaluation (just collect checkpoint info)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device to use (default: auto-detect)")
    args = parser.parse_args()

    device = torch.device(args.device if args.device else
                          "cuda" if torch.cuda.is_available() else "cpu")
    console.print(f"[bold]Device:[/bold] {device}")

    output_dir = Path(args.output)

    if args.exp:
        # Single experiment
        exp_path = Path(args.exp)
        if exp_path.is_dir():
            ckpt = exp_path / "checkpoints" / "best.pt"
        else:
            ckpt = exp_path

        if not ckpt.exists():
            console.print(f"[bold red]Checkpoint not found:[/bold red] {ckpt}")
            sys.exit(1)

        exp_info = {
            "name": exp_path.stem if exp_path.is_dir() else ckpt.stem,
            "path": exp_path,
            "checkpoint": str(ckpt),
        }
        results = [evaluate_experiment(exp_info, device, skip_eval=args.skip_eval)]
    else:
        # Scan all experiments
        results_dir = PROJECT_ROOT / "results"
        experiments = find_checkpoints(results_dir)

        if not experiments:
            console.print("[yellow]No completed experiments found.[/yellow]")
            console.print("Run some experiments first, or use --exp to target a specific checkpoint.")
            sys.exit(0)

        console.print(f"[bold]Found {len(experiments)} experiments with checkpoints[/bold]")
        for exp in experiments:
            console.print(f"  • {exp['name']}")

        results = []
        for exp_info in experiments:
            result = evaluate_experiment(exp_info, device, skip_eval=args.skip_eval)
            result["name"] = exp_info["name"]
            results.append(result)

    # Save outputs
    save_comparison_table(results, output_dir)
    generate_markdown_report(results, output_dir)

    console.print(f"\n[bold green]Evaluation complete. Results saved to {output_dir}/[/bold green]")


if __name__ == "__main__":
    main()

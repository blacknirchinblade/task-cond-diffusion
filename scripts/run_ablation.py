#!/usr/bin/env python3
"""Ablation study runner for TaskCondDiff.

Trains all ablation variants (A through E) sequentially or in parallel,
collects results, and produces the final ablation comparison table.

Ablation variants::

    A — Baseline:            No task embed, no freq loss, no adaptive, no prompt
    B — + Task embed:        Task ID → embedding added to time embed
    C — + Freq loss:         B + focal frequency loss
    D — + Adaptive steps:    C + confidence-based early stopping
    E — Full model:          D + prompt conditioning

Usage::

    # Run all ablations sequentially::
    python scripts/run_ablation.py

    # Run a specific variant::
    python scripts/run_ablation.py --variant E

    # Skip training, just generate table from existing results::
    python scripts/run_ablation.py --generate-table-only
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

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

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

console = Console(force_terminal=True, force_jupyter=False)
logger = logging.getLogger(__name__)

# ─── Ablation Definitions ─────────────────────────────────────────────────────

ABLATION_VARIANTS = {
    "A": {
        "name": "Baseline (Palette-style)",
        "config": "configs/experiments/exp01_baseline.yaml",
        "description": "Single-task baseline, no conditioning extensions",
        "overrides": [
            "model.task_conditioning.enabled=false",
            "loss.frequency.enabled=false",
            "diffusion.adaptive_sampling.enabled=false",
            "model.prompt_conditioning.enabled=false",
            "model.confidence_head.enabled=false",
        ],
    },
    "B": {
        "name": "+ Task Embedding",
        "config": "configs/experiments/exp02_multitask.yaml",
        "description": "Multi-task training with learnable task identity embedding",
        "overrides": [
            "model.task_conditioning.enabled=true",
            "loss.frequency.enabled=false",
            "diffusion.adaptive_sampling.enabled=false",
            "model.prompt_conditioning.enabled=false",
            "model.confidence_head.enabled=false",
        ],
    },
    "C": {
        "name": "+ Focal Frequency Loss",
        "config": "configs/experiments/exp04_freq_loss.yaml",
        "description": "B + FFT-domain MSE loss for sharper edges",
        "overrides": [
            "model.task_conditioning.enabled=true",
            "loss.frequency.enabled=true",
            "loss.frequency.weight=0.1",
            "loss.frequency.type=fft_l1",
            "diffusion.adaptive_sampling.enabled=false",
            "model.prompt_conditioning.enabled=false",
            "model.confidence_head.enabled=false",
        ],
    },
    "D": {
        "name": "+ Adaptive Steps",
        "config": "configs/experiments/exp03_adaptive_steps.yaml",
        "description": "C + confidence-based early stopping (1000→~100 steps)",
        "overrides": [
            "model.task_conditioning.enabled=true",
            "loss.frequency.enabled=true",
            "loss.frequency.weight=0.1",
            "diffusion.adaptive_sampling.enabled=true",
            "diffusion.adaptive_sampling.confidence_threshold=0.95",
            "model.prompt_conditioning.enabled=false",
            "model.confidence_head.enabled=true",
        ],
    },
    "E": {
        "name": "Full Model",
        "config": "configs/experiments/full_model.yaml",
        "description": "D + prompt conditioning (all extensions enabled)",
        "overrides": [
            "model.task_conditioning.enabled=true",
            "loss.frequency.enabled=true",
            "loss.frequency.weight=0.1",
            "diffusion.adaptive_sampling.enabled=true",
            "diffusion.adaptive_sampling.confidence_threshold=0.95",
            "model.prompt_conditioning.enabled=true",
            "model.confidence_head.enabled=true",
        ],
    },
}


def _python_cmd() -> list[str]:
    """Choose Python command for subprocesses.

    Priority:
    1) TASKCONDDIFF_PYTHON env override
    2) Current interpreter if key deps are present
    3) `conda run -n <env> python` fallback (default env: aip_diffusion)
    """
    override = os.environ.get("TASKCONDDIFF_PYTHON", "").strip()
    if override:
        return [override]

    try:
        import omegaconf  # noqa: F401, PLC0415
        return [sys.executable]
    except Exception:
        conda_exe = os.environ.get("CONDA_EXE", "conda")
        conda_env = os.environ.get("TASKCONDDIFF_CONDA_ENV", "aip_diffusion")
        return [conda_exe, "run", "-n", conda_env, "python"]


def _make_progress(disable: bool = False) -> Progress:
    """Create consistent progress bars for ablation workflow."""
    return Progress(
        SpinnerColumn(style="cyan"),
        TextColumn("{task.description}"),
        BarColumn(bar_width=None),
        TaskProgressColumn(style="bold white"),
        MofNCompleteColumn(),
        TextColumn("{task.fields[status]}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
        disable=disable,
    )


def _select_checkpoint(exp_dir: Path) -> Path | None:
    """Select best available checkpoint for evaluation."""
    best = exp_dir / "checkpoints" / "best.pt"
    latest = exp_dir / "checkpoints" / "latest.pt"
    if best.exists():
        return best
    if latest.exists():
        return latest
    return None


def _load_eval_csv(csv_path: Path) -> dict | None:
    """Parse evaluate.py CSV output and derive aggregate metrics."""
    if not csv_path.exists():
        return None

    rows: list[dict] = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    if not rows:
        return None

    per_task: dict[str, dict] = {}
    total = 0
    acc = {
        "psnr": 0.0,
        "ssim": 0.0,
        "lpips": 0.0,
        "mae": 0.0,
        "psnr_y": 0.0,
        "ssim_y": 0.0,
    }
    y_total = 0

    for row in rows:
        task = row.get("task", "unknown")
        n = int(float(row.get("num_samples") or 0))
        total += n

        def _to_float(value: str | None) -> float | None:
            if value is None or value == "":
                return None
            return float(value)

        m = {
            "psnr": _to_float(row.get("psnr")),
            "ssim": _to_float(row.get("ssim")),
            "lpips": _to_float(row.get("lpips")),
            "mae": _to_float(row.get("mae")),
            "psnr_y": _to_float(row.get("psnr_y")),
            "ssim_y": _to_float(row.get("ssim_y")),
            "num_samples": n,
        }
        per_task[task] = m

        for key in ("psnr", "ssim", "lpips", "mae"):
            if m[key] is not None:
                acc[key] += m[key] * n
        if m["psnr_y"] is not None and m["ssim_y"] is not None:
            acc["psnr_y"] += m["psnr_y"] * n
            acc["ssim_y"] += m["ssim_y"] * n
            y_total += n

    if total <= 0:
        return None

    data = {
        "per_task": per_task,
        "psnr": acc["psnr"] / total,
        "ssim": acc["ssim"] / total,
        "lpips": acc["lpips"] / total,
        "mae": acc["mae"] / total,
        "num_samples": total,
    }
    if y_total > 0:
        data["psnr_y"] = acc["psnr_y"] / y_total
        data["ssim_y"] = acc["ssim_y"] / y_total
    return data


def _default_variant_dir(variant: str) -> Path:
    """Default results directory for an ablation variant."""
    return PROJECT_ROOT / "results" / f"ablation_{variant.lower()}"


def _variant_result_dirs(variant: str, preferred_dir: Path | None = None) -> list[Path]:
    """Candidate result directories for a variant (new + legacy layouts)."""
    candidates: list[Path] = []
    seen: set[str] = set()

    def _add(path: Path) -> None:
        key = str(path)
        if key not in seen:
            seen.add(key)
            candidates.append(path)

    if preferred_dir is not None:
        _add(preferred_dir)
    _add(_default_variant_dir(variant))
    legacy_name = Path(ABLATION_VARIANTS[variant]["config"]).stem
    _add(PROJECT_ROOT / "results" / legacy_name)
    # Legacy stagewise naming from train_all pipeline.
    if variant == "B":
        _add(PROJECT_ROOT / "results" / "multitask_base")
    return candidates


def run_training(variant: str, epochs: int = None, output_dir: str = None) -> Path:
    """Run training for a single ablation variant.

    Args:
        variant: One of "A", "B", "C", "D", "E".
        epochs: Override number of training epochs.
        output_dir: Override output directory.

    Returns:
        Path to the experiment output directory.
    """
    var = ABLATION_VARIANTS[variant]
    console.rule(f"[bold cyan]Training Ablation {variant}: {var['name']}[/bold cyan]")
    console.print(f"[dim]{var['description']}[/dim]")

    # Build command
    cmd = _python_cmd() + [str(PROJECT_ROOT / "scripts" / "train.py"), "--config", var["config"]]

    # Add overrides
    for override in var["overrides"]:
        cmd.extend(["--override", override])

    if epochs:
        cmd.extend(["--override", f"training.epochs={epochs}"])

    if output_dir:
        cmd.extend(["--override", f"output_dir={output_dir}"])

    console.print(f"[dim]Command: {' '.join(cmd)}[/dim]")

    # Run training
    start = time.time()
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    elapsed = time.time() - start

    if result.returncode != 0:
        console.print(f"[bold red]Training failed for variant {variant} (exit code {result.returncode})[/bold red]")
        return None

    # Determine output directory
    out_dir = Path(output_dir) if output_dir else _default_variant_dir(variant)
    console.print(f"[green]✓ Training completed in {elapsed/3600:.1f}h[/green]")
    console.print(f"[dim]Output: {out_dir}[/dim]")

    return out_dir


def _evaluate_baseline_stage(
    config_rel: str,
    stage_dir: Path,
    sampling_method: str,
    sampling_steps: int | None,
) -> Path | None:
    """Ensure evaluation CSV exists for one task-specific baseline stage."""
    csv_path = stage_dir / "tables" / "evaluation_results.csv"
    if csv_path.exists():
        return csv_path

    checkpoint = _select_checkpoint(stage_dir)
    if checkpoint is None:
        return None

    cmd = _python_cmd() + [
        str(PROJECT_ROOT / "scripts" / "evaluate.py"),
        "--config", config_rel,
        "--checkpoint", str(checkpoint),
        "--output_dir", str(stage_dir),
        "--sampling_method", sampling_method,
    ]
    if sampling_method == "ddim" and sampling_steps is not None:
        cmd.extend(["--sampling_steps", str(sampling_steps)])

    console.print(f"[dim]Eval command: {' '.join(cmd)}[/dim]")
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        return None
    return csv_path if csv_path.exists() else None


def _evaluate_variant_a_from_stage_baselines(
    sampling_method: str,
    sampling_steps: int | None,
) -> Path | None:
    """Build variant-A evaluation from stagewise baseline checkpoints (AIP pipeline)."""
    stage_defs = [
        ("configs/experiments/baseline_denoise.yaml", PROJECT_ROOT / "results" / "baseline_denoise"),
        ("configs/experiments/baseline_deblur.yaml", PROJECT_ROOT / "results" / "baseline_deblur"),
        ("configs/experiments/baseline_superres.yaml", PROJECT_ROOT / "results" / "baseline_superres"),
        ("configs/experiments/baseline_lowlight.yaml", PROJECT_ROOT / "results" / "baseline_lowlight"),
    ]

    rows: list[dict] = []
    for config_rel, stage_dir in stage_defs:
        csv_path = _evaluate_baseline_stage(
            config_rel=config_rel,
            stage_dir=stage_dir,
            sampling_method=sampling_method,
            sampling_steps=sampling_steps,
        )
        if csv_path is None:
            continue
        with open(csv_path, newline="") as f:
            rows.extend(list(csv.DictReader(f)))

    if not rows:
        return None

    out_csv = _default_variant_dir("A") / "tables" / "evaluation_results.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["task", "psnr", "ssim", "psnr_y", "ssim_y", "lpips", "mae", "num_samples"]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return out_csv


def run_evaluation(
    variant: str,
    exp_dir: Path,
    sampling_method: str = "ddim",
    sampling_steps: int | None = None,
) -> Path | None:
    """Run evaluation for a trained ablation variant and return CSV path."""
    var = ABLATION_VARIANTS[variant]
    selected_dir: Path | None = None
    checkpoint: Path | None = None
    for candidate in _variant_result_dirs(variant, exp_dir):
        ckpt = _select_checkpoint(candidate)
        if ckpt is not None:
            selected_dir = candidate
            checkpoint = ckpt
            break

    if checkpoint is None:
        if variant == "A":
            merged_csv = _evaluate_variant_a_from_stage_baselines(
                sampling_method=sampling_method,
                sampling_steps=sampling_steps,
            )
            if merged_csv is not None:
                return merged_csv

        all_dirs = ", ".join(str(p) for p in _variant_result_dirs(variant, exp_dir))
        console.print(
            f"[bold yellow]No checkpoint found for variant {variant}, skipping eval.[/bold yellow]\n"
            f"[dim]Checked: {all_dirs}[/dim]"
        )
        return None
    assert selected_dir is not None

    cmd = _python_cmd() + [
        str(PROJECT_ROOT / "scripts" / "evaluate.py"),
        "--config", var["config"],
        "--checkpoint", str(checkpoint),
        "--output_dir", str(selected_dir),
        "--sampling_method", sampling_method,
    ]
    if sampling_method == "ddim" and sampling_steps is not None:
        cmd.extend(["--sampling_steps", str(sampling_steps)])

    console.print(f"[dim]Eval command: {' '.join(cmd)}[/dim]")
    result = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
    if result.returncode != 0:
        console.print(f"[bold red]Evaluation failed for variant {variant} (exit code {result.returncode})[/bold red]")
        return None

    csv_path = selected_dir / "tables" / "evaluation_results.csv"
    if not csv_path.exists():
        console.print(f"[bold red]Expected evaluation CSV not found: {csv_path}[/bold red]")
        return None
    return csv_path


def collect_results(variants: list[str] = None, show_progress: bool = True) -> dict:
    """Collect evaluation results for all ablation variants.

    Args:
        variants: List of variant names to collect. None = all.

    Returns:
        Dict mapping variant name to results dict.
    """
    if variants is None:
        variants = list(ABLATION_VARIANTS.keys())

    results = {}
    with _make_progress(disable=not show_progress) as progress:
        collect_task = progress.add_task(
            "[bold cyan]Collecting ablation results",
            total=len(variants),
            status="initializing",
        )
        for variant in variants:
            progress.update(collect_task, status=f"variant {variant}")
            found = False
            last_dir = _default_variant_dir(variant)
            for exp_dir in _variant_result_dirs(variant):
                last_dir = exp_dir
                if not exp_dir.exists():
                    continue

                # Look for evaluation results
                eval_json = exp_dir / "evaluation_results.json"
                if eval_json.exists():
                    with open(eval_json) as f:
                        results[variant] = {"status": "complete", "data": json.load(f)}
                    found = True
                    break

                eval_csv = exp_dir / "tables" / "evaluation_results.csv"
                parsed = _load_eval_csv(eval_csv)
                if parsed is not None:
                    results[variant] = {"status": "complete", "data": parsed}
                    found = True
                    break

                # Check for metrics.json
                metrics_json = exp_dir / "metrics.json"
                if metrics_json.exists():
                    with open(metrics_json) as f:
                        results[variant] = {"status": "complete", "data": json.load(f)}
                    found = True
                    break

            if not found:
                results[variant] = {"status": "no_results", "dir": str(last_dir)}
            progress.advance(collect_task)

    return results


def generate_ablation_table(results: dict, output_path: Path = None) -> None:
    """Generate the final ablation comparison table.

    Args:
        results: Dict from collect_results().
        output_path: Path to save markdown table. None = print only.
    """
    # Rich table
    table = Table(title="Ablation Study Results", show_header=True, header_style="bold magenta",
                  border_style="bright_blue")
    table.add_column("Variant", style="cyan", no_wrap=True)
    table.add_column("Task Embed", justify="center")
    table.add_column("Freq Loss", justify="center")
    table.add_column("Adaptive", justify="center")
    table.add_column("Prompt", justify="center")
    table.add_column("PSNR ↑", justify="right")
    table.add_column("SSIM ↑", justify="right")
    table.add_column("LPIPS ↓", justify="right")
    table.add_column("Steps", justify="right")

    for variant in ["A", "B", "C", "D", "E"]:
        var_info = ABLATION_VARIANTS[variant]
        result = results.get(variant, {})

        if result.get("status") == "complete":
            data = result.get("data", {})
            # Extract metrics (handle nested structure)
            if "evaluation" in data:
                data = data["evaluation"]

            psnr = data.get("psnr", data.get("avg_psnr", None))
            ssim = data.get("ssim", data.get("avg_ssim", None))
            lpips = data.get("lpips", data.get("avg_lpips", None))
        else:
            psnr = ssim = lpips = None

        # Feature flags
        task_emb = "✓" if variant >= "B" else "✗"
        freq = "✓" if variant >= "C" else "✗"
        adaptive = "✓" if variant >= "D" else "✗"
        prompt = "✓" if variant == "E" else "✗"

        table.add_row(
            f"{variant} — {var_info['name']}",
            task_emb, freq, adaptive, prompt,
            f"{psnr:.2f}" if psnr is not None else "—",
            f"{ssim:.4f}" if ssim is not None else "—",
            f"{lpips:.4f}" if lpips is not None else "—",
            "~100" if variant >= "D" else "200",
        )

    console.print()
    console.print(table)

    # Markdown table
    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            "# Ablation Study Results",
            "",
            "| Variant | Task Embed | Freq Loss | Adaptive | Prompt | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Steps |",
            "|---------|-----------|-----------|----------|--------|--------|--------|---------|-------|",
        ]

        for variant in ["A", "B", "C", "D", "E"]:
            result = results.get(variant, {})
            if result.get("status") == "complete":
                data = result.get("data", {})
                if "evaluation" in data:
                    data = data["evaluation"]
                psnr = f"{data.get('psnr', 0):.2f}"
                ssim = f"{data.get('ssim', 0):.4f}"
                lpips = f"{data.get('lpips', 0):.4f}"
            else:
                psnr = ssim = lpips = "—"

            task_emb = "✓" if variant >= "B" else "✗"
            freq = "✓" if variant >= "C" else "✗"
            adaptive = "✓" if variant >= "D" else "✗"
            prompt = "✓" if variant == "E" else "✗"
            steps = "~100" if variant >= "D" else "200"

            lines.append(
                f"| {variant} | {task_emb} | {freq} | {adaptive} | {prompt} "
                f"| {psnr} | {ssim} | {lpips} | {steps} |"
            )

        lines.append("")
        lines.append("---")
        lines.append(f"*Generated: {time.strftime('%Y-%m-%d %H:%M')}*")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        console.print(f"[green]Markdown table saved to:[/green] {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ablation study runner")
    parser.add_argument("--variant", type=str, default=None,
                        choices=list(ABLATION_VARIANTS.keys()),
                        help="Run a specific ablation variant (A-E)")
    parser.add_argument("--epochs", type=int, default=None,
                        help="Override training epochs")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Override output directory")
    parser.add_argument("--generate-table-only", action="store_true",
                        help="Skip training, just generate table from existing results")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip training and evaluate existing checkpoints only")
    parser.add_argument("--table-output", type=str, default="results/ablation/ABLATION_TABLE.md",
                        help="Path to save ablation table")
    parser.add_argument("--eval-sampling-method", type=str, default="ddim",
                        choices=["ddim", "ddpm"],
                        help="Sampling method used for per-variant evaluation")
    parser.add_argument("--eval-sampling-steps", type=int, default=100,
                        help="DDIM steps used for per-variant evaluation")
    args = parser.parse_args()

    if args.generate_table_only:
        console.print("[bold]Generating ablation table from existing results...[/bold]")
        results = collect_results(show_progress=True)
        generate_ablation_table(results, Path(args.table_output))
        return

    if args.variant:
        # Run single variant
        with _make_progress() as progress:
            if args.eval_only:
                exp_dir = Path(args.output_dir) if args.output_dir else _default_variant_dir(args.variant)
            else:
                single_train_task = progress.add_task(
                    "[bold cyan]Running ablation variant",
                    total=1,
                    status=f"training {args.variant}",
                )
                exp_dir = run_training(args.variant, epochs=args.epochs, output_dir=args.output_dir)
                progress.update(single_train_task, advance=1, status="training done")

                if exp_dir is None:
                    console.print(f"[bold red]Variant {args.variant} training failed.[/bold red]")
                    return

            single_eval_task = progress.add_task(
                "[bold cyan]Evaluating ablation variant",
                total=1,
                status=f"evaluating {args.variant}",
            )
            eval_csv = run_evaluation(
                args.variant,
                exp_dir,
                sampling_method=args.eval_sampling_method,
                sampling_steps=args.eval_sampling_steps,
            )
            if eval_csv is None:
                progress.update(single_eval_task, status="evaluation failed")
                console.print(f"[bold red]Variant {args.variant} evaluation failed.[/bold red]")
                return
            progress.update(single_eval_task, advance=1, status="done")
        results = collect_results([args.variant], show_progress=True)
        generate_ablation_table(results, Path(args.table_output))
    else:
        # Run all ablations sequentially
        if args.eval_only:
            console.print("[bold]Running ablation evaluation-only pass (A → E)[/bold]")
            console.print("[dim]Using existing checkpoints only (no retraining).[/dim]")
        else:
            console.print("[bold]Running full ablation study (A → E)[/bold]")
            console.print("[dim]This will train 5 models sequentially.[/dim]")
            console.print("[dim]Progress tracks training + evaluation phases (10 total).[/dim]")
        console.print()

        variants = ["A", "B", "C", "D", "E"]
        total_phases = len(variants) if args.eval_only else len(variants) * 2
        with _make_progress() as progress:
            overall_task = progress.add_task(
                "[bold cyan]Ablation phases",
                total=total_phases,
                status="starting",
            )
            for variant in variants:
                var_info = ABLATION_VARIANTS[variant]
                if args.output_dir:
                    exp_dir = Path(args.output_dir) / f"ablation_{variant.lower()}"
                else:
                    exp_dir = _default_variant_dir(variant)

                if not args.eval_only:
                    progress.update(overall_task, status=f"training {variant}: {var_info['name']}")
                    console.print(f"[bold cyan]→ Starting variant {variant}: {var_info['name']}[/bold cyan]")

                    trained_dir = run_training(
                        variant,
                        epochs=args.epochs,
                        output_dir=str(exp_dir),
                    )

                    if trained_dir is None:
                        progress.update(overall_task, status=f"failed at {variant}")
                        console.print(f"[bold red]✗ Variant {variant} failed. Aborting ablation study.[/bold red]")
                        return
                    exp_dir = trained_dir
                    progress.advance(overall_task)

                progress.update(overall_task, status=f"evaluating {variant}: {var_info['name']}")
                eval_csv = run_evaluation(
                    variant,
                    exp_dir,
                    sampling_method=args.eval_sampling_method,
                    sampling_steps=args.eval_sampling_steps,
                )
                if eval_csv is None:
                    if args.eval_only:
                        progress.update(overall_task, status=f"missing eval inputs for {variant}")
                        console.print(f"[bold yellow]⚠ Skipping variant {variant}: missing checkpoint or eval output.[/bold yellow]")
                        progress.advance(overall_task)
                        console.print()
                        continue
                    progress.update(overall_task, status=f"eval failed at {variant}")
                    console.print(f"[bold red]✗ Variant {variant} evaluation failed. Aborting ablation study.[/bold red]")
                    return

                progress.advance(overall_task)
                console.print()

        # Collect and generate table
        console.print("[bold green]All ablations complete. Generating comparison table...[/bold green]")
        results = collect_results(show_progress=True)
        generate_ablation_table(results, Path(args.table_output))


if __name__ == "__main__":
    main()

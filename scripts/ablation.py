#!/usr/bin/env python
"""
scripts/ablation.py
--------------------
Ablation study runner: trains and evaluates multiple experimental configs
and compares results in a summary table.

Usage
-----
Run all experiment configs::

    python scripts/ablation.py

Run specific experiments::

    python scripts/ablation.py --experiments exp01_baseline exp04_freq_loss

With limited steps (for quick testing)::

    python scripts/ablation.py --max_steps 10000

References
----------
- FocalFrequencyLoss ablation: Jiang et al., ICCV 2021. arXiv:2012.12821
- Task-conditioning ablation: Palette, arXiv:2111.05826
- Sampling steps ablation: DDIM, Song et al., ICLR 2021. arXiv:2010.02502
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("ablation")

# ── Rich (optional) ──────────────────────────────────────────────────────────
try:
    from rich.console import Console
    from rich.panel import Panel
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
    _console = Console(highlight=False, force_terminal=True)
    _RICH = True
except ImportError:
    _console = None
    _RICH = False


# ---------------------------------------------------------------------------
# Default experiment list
# ---------------------------------------------------------------------------

_ALL_EXPERIMENTS = [
    "exp01_baseline",
    "exp02_multitask",
    "exp03_adaptive_steps",
    "exp04_freq_loss",
    "exp05_ablation",
]


def _make_progress(disable: bool = False) -> Progress:
    """Create ablation progress bars."""
    return Progress(
        SpinnerColumn(style="cyan"),
        TextColumn("{task.description}"),
        BarColumn(bar_width=None),
        TaskProgressColumn(style="bold white"),
        MofNCompleteColumn(),
        TextColumn("{task.fields[status]}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=_console,
        transient=False,
        disable=disable,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _results_path(exp_name: str, output_root: Path) -> Path:
    return output_root / exp_name / "tables" / "evaluation_results.csv"


def _read_result_metrics(exp_name: str, output_root: Path) -> dict | None:
    """Read per-experiment metrics from CSV (preferred) or legacy JSON files."""
    csv_path = _results_path(exp_name, output_root)
    if csv_path.exists():
        rows = []
        with csv_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return None
        total = 0
        acc = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0, "mae": 0.0}
        for r in rows:
            n = int(float(r.get("num_samples") or 0))
            total += n
            for k in acc:
                v = r.get(k)
                if v not in (None, ""):
                    acc[k] += float(v) * n
        if total <= 0:
            return None
        return {k: acc[k] / total for k in acc}

    # Legacy fallback paths
    legacy_eval_json = output_root / exp_name / "eval_results.json"
    if legacy_eval_json.exists():
        with legacy_eval_json.open() as f:
            return json.load(f)

    metrics_json = output_root / exp_name / "metrics.json"
    if metrics_json.exists():
        with metrics_json.open() as f:
            return json.load(f)

    return None


def _run_training(
    exp_name: str,
    output_root: Path,
    max_steps: int | None,
) -> bool:
    """Launch training as a subprocess; returns True on success."""
    exp_cfg_path = _ROOT / "configs" / "experiments" / f"{exp_name}.yaml"
    if not exp_cfg_path.exists():
        logger.warning("Experiment config not found: %s — skipping", exp_cfg_path)
        return False

    output_dir = output_root / exp_name
    overrides  = [f"training.output_dir={output_dir}"]
    if max_steps is not None:
        overrides.append(f"training.max_steps={max_steps}")

    cmd = [sys.executable, str(_ROOT / "scripts" / "train.py"),
           "--config", str(exp_cfg_path)]
    for ov in overrides:
        cmd += ["--override", ov]

    logger.info("Training %s …", exp_name)
    logger.info("Command: %s", " ".join(cmd))

    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        logger.error("Training failed for %s (exit %d)", exp_name, ret.returncode)
        return False
    return True


def _run_evaluation(
    exp_name: str,
    output_root: Path,
) -> dict | None:
    """Launch evaluation as a subprocess; returns results dict or None."""
    exp_dir = output_root / exp_name
    checkpoint = exp_dir / "checkpoints" / "best.pt"
    if not checkpoint.exists():
        checkpoint = exp_dir / "checkpoints" / "latest.pt"
    if not checkpoint.exists():
        logger.warning("Checkpoint not found: %s — skipping evaluation", checkpoint)
        return None

    exp_cfg_path = _ROOT / "configs" / "experiments" / f"{exp_name}.yaml"
    if not exp_cfg_path.exists():
        logger.warning("Experiment config not found: %s — skipping evaluation", exp_cfg_path)
        return None

    cmd = [
        sys.executable, str(_ROOT / "scripts" / "evaluate.py"),
        "--config", str(exp_cfg_path),
        "--checkpoint", str(checkpoint),
        "--output_dir", str(exp_dir),
        "--sampling_method", "ddim",
        "--sampling_steps", "100",
    ]

    logger.info("Evaluating %s …", exp_name)
    ret = subprocess.run(cmd)
    if ret.returncode != 0:
        logger.error("Evaluation failed for %s (exit %d)", exp_name, ret.returncode)
        return None

    return _read_result_metrics(exp_name, output_root)


def _print_summary(all_results: dict[str, dict]) -> None:
    """Print a formatted comparison table of all experiment results."""
    if not all_results:
        logger.warning("No results to summarise.")
        return

    metric_keys = sorted(set(
        k for v in all_results.values() for k in v.keys()
    ))
    top_keys = [k for k in ["psnr", "ssim"] if k in metric_keys]
    other_keys = [k for k in metric_keys if k not in top_keys]
    display_keys = top_keys + other_keys[:6]

    if _RICH:
        table = Table(title="Ablation Summary", border_style="cyan", show_lines=True)
        table.add_column("Experiment", style="bold cyan", justify="left")
        for k in display_keys:
            table.add_column(k, style="white", justify="right")
        for exp, results in sorted(all_results.items()):
            row = [exp] + [f"{results.get(k, float('nan')):.4f}" for k in display_keys]
            table.add_row(*row)
        _console.print(Panel(table, border_style="magenta"))
    else:
        col_w = 12
        header = f"{'Experiment':<25s}" + "".join(f"{k:>{col_w}}" for k in display_keys)
        sep    = "-" * len(header)
        print("\n" + sep)
        print("ABLATION SUMMARY")
        print(sep)
        print(header)
        print(sep)
        for exp, results in sorted(all_results.items()):
            row = f"{exp:<25s}"
            for k in display_keys:
                val = results.get(k, float("nan"))
                row += f"{val:>{col_w}.4f}"
            print(row)
        print(sep + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ablation study across multiple experiment configs"
    )
    parser.add_argument(
        "--experiments", nargs="+", default=None,
        help="Experiment names (without .yaml extension). Default: all.",
    )
    parser.add_argument(
        "--max_steps", type=int, default=None,
        help="Override max_steps for each experiment (useful for quick smoke tests).",
    )
    parser.add_argument(
        "--output_root", type=str, default="results/ablation",
        help="Root directory for experiment outputs.",
    )
    parser.add_argument(
        "--eval_only", action="store_true",
        help="Skip training; only run evaluation on existing checkpoints.",
    )
    parser.add_argument(
        "--summary_only", action="store_true",
        help="Only print summary from existing results JSONs.",
    )
    args = parser.parse_args()

    experiments  = args.experiments or _ALL_EXPERIMENTS
    output_root  = Path(args.output_root)
    all_results: dict[str, dict] = {}

    if args.summary_only:
        if _RICH:
            with _make_progress() as progress:
                summary_task = progress.add_task(
                    "[bold cyan]Loading ablation summaries",
                    total=len(experiments),
                    status="initializing",
                )
                for exp in experiments:
                    progress.update(summary_task, status=exp)
                    metrics = _read_result_metrics(exp, output_root)
                    if metrics is not None:
                        all_results[exp] = metrics
                    progress.advance(summary_task)
        else:
            for exp in experiments:
                metrics = _read_result_metrics(exp, output_root)
                if metrics is not None:
                    all_results[exp] = metrics
        _print_summary(all_results)
        return

    if _RICH:
        with _make_progress() as progress:
            run_task = progress.add_task(
                "[bold cyan]Running ablation experiments",
                total=len(experiments),
                status="starting",
            )
            for exp in experiments:
                progress.update(run_task, status=exp)
                logger.info("=" * 50)
                logger.info("Experiment: %s", exp)
                logger.info("=" * 50)

                if not args.eval_only:
                    ok = _run_training(exp, output_root, args.max_steps)
                    if not ok:
                        progress.advance(run_task)
                        continue

                results = _run_evaluation(exp, output_root)
                if results is not None:
                    all_results[exp] = results
                progress.advance(run_task)
    else:
        for exp in experiments:
            logger.info("=" * 50)
            logger.info("Experiment: %s", exp)
            logger.info("=" * 50)

            if not args.eval_only:
                ok = _run_training(exp, output_root, args.max_steps)
                if not ok:
                    continue

            results = _run_evaluation(exp, output_root)
            if results is not None:
                all_results[exp] = results

    _print_summary(all_results)

    # Save aggregated summary
    summary_path = output_root / "ablation_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Ablation summary saved to: %s", summary_path)


if __name__ == "__main__":
    main()

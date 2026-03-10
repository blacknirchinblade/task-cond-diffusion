#!/usr/bin/env python
"""
scripts/evaluate.py
--------------------
Evaluate a trained TaskCondUNet checkpoint on validation sets.

Computes PSNR, SSIM, and optionally LPIPS per task and overall.
Results are printed to stdout and saved as JSON.

Usage
-----
::

    python scripts/evaluate.py --checkpoint results/checkpoints/latest.pt

Override number of sampling steps::

    python scripts/evaluate.py --checkpoint results/checkpoints/latest.pt \\
        evaluation.num_steps=50

References
----------
- Palette (Saharia et al., SIGGRAPH 2022): evaluation protocol.
  arXiv:2111.05826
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
from omegaconf import OmegaConf, DictConfig

from taskcond_diffusion.models import build_model
from taskcond_diffusion.evaluation import Evaluator
from taskcond_diffusion.training.collate import restoration_collate

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("evaluate")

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


def _load_config(args: argparse.Namespace) -> DictConfig:
    base_cfgs = [
        _ROOT / "configs" / "base" / "model.yaml",
        _ROOT / "configs" / "base" / "diffusion.yaml",
        _ROOT / "configs" / "base" / "dataset.yaml",
        _ROOT / "configs" / "base" / "training.yaml",
    ]
    merged = OmegaConf.merge(*[OmegaConf.load(p) for p in base_cfgs])

    if args.config:
        merged = OmegaConf.merge(merged, OmegaConf.load(args.config))
    if args.overrides:
        merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(args.overrides))

    return merged


def _build_diffusion(cfg: DictConfig):
    from taskcond_diffusion.diffusion import GaussianDiffusion, NoiseSchedule  # type: ignore
    schedule = NoiseSchedule(
        schedule   = str(cfg.diffusion.get("schedule", "cosine")),
        timesteps  = int(cfg.diffusion.get("timesteps", 2000)),
        beta_start = float(cfg.diffusion.get("beta_start", 1e-4)),
        beta_end   = float(cfg.diffusion.get("beta_end", 0.02)),
        cosine_s   = float(cfg.diffusion.get("cosine_s", 0.008)),
    )
    return GaussianDiffusion(schedule)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TaskCondUNet checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to model checkpoint (.pt)")
    parser.add_argument("--config", type=str, default=None,
                        help="Optional experiment YAML override")
    parser.add_argument("--output", type=str, default=None,
                        help="Optional path to save results JSON")
    parser.add_argument("overrides", nargs="*",
                        help="OmegaConf dot-list overrides")
    args = parser.parse_args()

    cfg = _load_config(args)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # ── Load model ────────────────────────────────────────────────────
    model = build_model(cfg.model).to(device)
    ckpt  = torch.load(args.checkpoint, map_location=device, weights_only=False)
    if "model_state" in ckpt:
        model.load_state_dict(ckpt["model_state"])
    else:
        model.load_state_dict(ckpt)
    logger.info("Loaded checkpoint: %s", args.checkpoint)

    # ── Build diffusion ───────────────────────────────────────────────
    diffusion = _build_diffusion(cfg)

    # ── Build val loader ──────────────────────────────────────────────
    from taskcond_diffusion.data import build_dataset, build_dataloader  # type: ignore
    ds_cfg = cfg.dataset
    try:
        val_ds = build_dataset(ds_cfg, split="val")
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not build val dataset: %s", exc)
        sys.exit(1)

    loader_cfg = ds_cfg.get("dataloader", {})
    val_loader = build_dataloader(val_ds, loader_cfg, collate_fn=restoration_collate)

    # ── Build evaluator ───────────────────────────────────────────────
    eval_cfg = OmegaConf.create({
        "num_steps":     int(cfg.diffusion.get("sampling_timesteps", 200)),
        "compute_lpips": False,
        "max_batches":   None,
        "task_names":    list(cfg.dataset.get("tasks", [])),
        "clamp_output":  True,
    })
    # Allow CLI overrides to evaluation section
    if args.overrides:
        overrides_cfg = OmegaConf.from_dotlist(args.overrides)
        if "evaluation" in overrides_cfg:
            eval_cfg = OmegaConf.merge(eval_cfg, overrides_cfg.evaluation)

    evaluator = Evaluator(eval_cfg, model, diffusion, val_loader, device=device)
    results   = evaluator.evaluate()

    # ── Print results ─────────────────────────────────────────────────
    if _RICH:
        table = Table(title="Evaluation Results", border_style="cyan", show_lines=True)
        table.add_column("Metric", style="bold cyan", justify="left")
        table.add_column("Value", style="bold white", justify="right")
        for k, v in sorted(results.items()):
            table.add_row(k, f"{v:.4f}")
        _console.print(Panel(table, border_style="magenta"))
    else:
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        for k, v in sorted(results.items()):
            print(f"  {k:<30s}: {v:.4f}")
        print("=" * 60)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w") as f:
            json.dump(results, f, indent=2)
        logger.info("Results saved to: %s", out_path)


if __name__ == "__main__":
    main()

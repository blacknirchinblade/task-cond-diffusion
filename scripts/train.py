#!/usr/bin/env python
"""
scripts/train.py
-----------------
Entry-point for training the TaskCondUNet diffusion restoration model.

Usage
-----
Single GPU (default config)::

    python scripts/train.py

Custom experiment config::

    python scripts/train.py --config configs/experiments/exp01_baseline.yaml

CLI overrides (OmegaConf dot-list syntax)::

    python scripts/train.py training.optimizer.lr=2e-4 training.max_steps=50000

Multi-GPU (DDP) — 2 GPUs::

    torchrun --nproc_per_node=2 scripts/train.py

References
----------
- Palette (Saharia et al., SIGGRAPH 2022). arXiv:2111.05826
- DDPM (Ho et al., NeurIPS 2020). arXiv:2006.11239
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

# Ensure project root is on PYTHONPATH when running as a script
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

import torch
import torch.nn as nn
from omegaconf import OmegaConf, DictConfig

from taskcond_diffusion.models import build_model
from taskcond_diffusion.losses import build_loss
from taskcond_diffusion.training import (
    Trainer,
    EMAModel,
    build_scheduler,
    restoration_collate,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")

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


def _rich_panel(cfg: DictConfig, train_loader, max_steps: int, device: torch.device) -> None:
    """Print a startup config summary panel using Rich."""
    if not _RICH:
        return
    tr = cfg.training
    table = Table.grid(padding=(0, 2))
    table.add_column(style="bold cyan", justify="right")
    table.add_column(style="white")

    table.add_row("experiment",    str(cfg.get("experiment", {}).get("name", "—")))
    table.add_row("device",        str(device))
    table.add_row("max steps",     f"{max_steps:,}")
    table.add_row("num epochs",    str(tr.get("num_epochs", "?")))
    table.add_row("steps/epoch",   str(len(train_loader)))
    table.add_row("batch size",    str(tr.get("dataloader", {}).get("batch_size",
                                   cfg.dataset.get("dataloader", {}).get("batch_size", "?"))))
    table.add_row("optimizer",     str(tr.optimizer.get("name", "adamw")))
    table.add_row("lr",            str(tr.optimizer.get("lr", 1e-4)))
    table.add_row("warmup steps",  str(tr.scheduler.get("warmup_steps", 5000)))
    table.add_row("min lr",        str(tr.scheduler.get("min_lr", 1e-6)))
    table.add_row("early stop",    str(tr.early_stopping.get("enabled", False))
                                   + f"  patience={tr.early_stopping.get('patience', 30)}")
    table.add_row("EMA decay",     str(cfg.model.get("ema", {}).get("decay", 0.9999)))
    table.add_row("AMP",           str(tr.get("mixed_precision", "no")))
    table.add_row("output dir",    str(tr.get("output_dir", "results")))

    exp_name = str(cfg.get("experiment", {}).get("name", "TaskCondDiffusion"))
    _console.print(
        Panel(
            table,
            title=f"[bold magenta]TaskCondDiffusion  —  {exp_name}[/bold magenta]",
            border_style="magenta",
        )
    )


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _load_config(args: argparse.Namespace) -> DictConfig:
    """Merge base configs → experiment override → CLI overrides."""
    base_cfgs = [
        _ROOT / "configs" / "base" / "model.yaml",
        _ROOT / "configs" / "base" / "diffusion.yaml",
        _ROOT / "configs" / "base" / "dataset.yaml",
        _ROOT / "configs" / "base" / "training.yaml",
        _ROOT / "configs" / "base" / "losses.yaml",
    ]
    merged = OmegaConf.merge(*[OmegaConf.load(p) for p in base_cfgs])

    if args.config:
        exp_cfg = OmegaConf.load(args.config)
        merged  = OmegaConf.merge(merged, exp_cfg)

    if args.overrides:
        cli_cfg = OmegaConf.from_dotlist(args.overrides)
        merged  = OmegaConf.merge(merged, cli_cfg)

    return merged


# ---------------------------------------------------------------------------
# Component builders
# ---------------------------------------------------------------------------

def _build_diffusion(cfg: DictConfig):
    """Instantiate GaussianDiffusion from diffusion config."""
    from taskcond_diffusion.diffusion import GaussianDiffusion, NoiseSchedule  # type: ignore
    schedule = NoiseSchedule(cfg.diffusion)
    return GaussianDiffusion(schedule, cfg.diffusion)


def _build_optimizer(model: nn.Module, cfg: DictConfig) -> torch.optim.Optimizer:
    opt_cfg  = cfg.training.optimizer
    opt_name = str(opt_cfg.get("name", "adamw")).lower()
    lr       = float(opt_cfg.get("lr", 1e-4))
    wd       = float(opt_cfg.get("weight_decay", 0.0))
    betas    = tuple(float(b) for b in opt_cfg.get("betas", [0.9, 0.999]))
    eps      = float(opt_cfg.get("eps", 1e-8))

    if opt_name in ("adamw", "adam_w"):
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd,
                                 betas=betas, eps=eps)
    if opt_name == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, betas=betas, eps=eps)
    raise ValueError(f"Unknown optimizer '{opt_name}'. Choose 'adamw' or 'adam'.")


def _build_dataloader(cfg: DictConfig, split: str):
    """Build DataLoader for a given split, catching missing datasets gracefully."""
    from taskcond_diffusion.data import build_dataset, build_dataloader  # type: ignore
    ds_cfg = cfg.dataset
    try:
        dataset = build_dataset(ds_cfg, split=split)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not build %s dataset: %s", split, exc)
        return None

    loader_cfg = ds_cfg.get("dataloader", {})
    loader_dict = OmegaConf.to_container(loader_cfg, resolve=True) if loader_cfg else {}
    bld_cfg = OmegaConf.create({"loader": loader_dict})
    return build_dataloader(bld_cfg, split=split, dataset=dataset, collate_fn=restoration_collate)


def _build_trainer_cfg(cfg: DictConfig, steps_per_epoch: int) -> DictConfig:
    """Extract / translate the Trainer-specific config node."""
    tr        = cfg.training
    num_epochs = int(tr.get("num_epochs", 500))
    max_steps  = tr.get("max_steps")
    if max_steps is None:
        max_steps = num_epochs * steps_per_epoch
        logger.info(
            "max_steps computed from %d epochs × %d steps/epoch = %d",
            num_epochs, steps_per_epoch, max_steps,
        )
    else:
        max_steps = int(max_steps)

    es = tr.get("early_stopping", {})

    return OmegaConf.create({
        "max_steps":       max_steps,
        "grad_clip":       float(tr.optimizer.get("gradient_clip_norm", 1.0)),
        "log_every":       int(tr.logging.get("log_every_n_steps", 50)),
        "save_every":      int(tr.checkpointing.get("save_every_n_epochs", 10)) * steps_per_epoch,
        "val_every":       int(tr.validation.get("every_n_epochs", 5)) * steps_per_epoch,
        "output_dir":      str(tr.get("output_dir", "results")),
        "use_wandb":       bool(tr.logging.get("use_wandb", False)),
        "wandb_project":   str(tr.logging.get("project", "task-cond-diffusion")),
        "wandb_run_name":  tr.logging.get("run_name", None),
        "amp_dtype":       str(tr.get("mixed_precision", "no")),
        "ema_decay":       float(cfg.model.ema.get("decay", 0.9999))
                           if cfg.model.get("ema", {}).get("enabled", True) else 0.0,
        "resume":          tr.get("resume_from", None),
        "early_stopping":  bool(es.get("enabled", False)),
        "patience":        int(es.get("patience", 30)),
        "save_top_k":      int(tr.checkpointing.get("save_top_k", 5)),
        "grad_accum_steps": int(tr.get("gradient_accumulation_steps", 1)),
    })


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train TaskCondUNet diffusion model")
    parser.add_argument("--config", type=str, default=None,
                        help="Path to experiment YAML file (overrides base configs)")
    parser.add_argument("overrides", nargs="*",
                        help="OmegaConf dot-list overrides, e.g. training.optimizer.lr=1e-4")
    args = parser.parse_args()

    cfg = _load_config(args)

    # ── Reproducibility ───────────────────────────────────────────────
    seed = int(cfg.training.get("seed", 42))
    torch.manual_seed(seed)

    # ── Device ────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # ── Model ─────────────────────────────────────────────────────────
    model = build_model(cfg.model).to(device)
    logger.info("Model: %s", model)

    # ── Diffusion ─────────────────────────────────────────────────────
    diffusion = _build_diffusion(cfg)
    diffusion.schedule.to(device)  # move schedule tensors to training device
    logger.info("Diffusion: T=%d, schedule=%s",
                diffusion.T, cfg.diffusion.get("schedule"))

    # ── Loss ──────────────────────────────────────────────────────────
    loss_cfg = OmegaConf.create({
        "name": "combined",
        "spatial": {
            "type":   "mse" if cfg.losses.mse.get("enabled", True) else "charbonnier",
            "weight": float(cfg.losses.mse.get("weight", 1.0)),
        },
        "frequency": {
            "enabled":      bool(cfg.losses.frequency.get("enabled", False)),
            "weight":       float(cfg.losses.frequency.get("weight", 0.1)),
            "alpha":        float(cfg.losses.frequency.get("ffl_alpha", 1.0)),
            "patch_factor": int(cfg.losses.frequency.get("ffl_patch_factor", 1)),
        },
        "perceptual": {
            "enabled": bool(cfg.losses.perceptual.get("enabled", False)),
            "weight":  float(cfg.losses.perceptual.get("weight", 0.05)),
        },
    })
    loss_fn = build_loss(loss_cfg)
    logger.info("Loss: %s", loss_fn)

    # ── Datasets ──────────────────────────────────────────────────────
    train_loader = _build_dataloader(cfg, "train")
    val_loader   = _build_dataloader(cfg, "val")
    if train_loader is None:
        logger.error("Could not build training DataLoader. Exiting.")
        sys.exit(1)

    # ── Optimizer + Scheduler ─────────────────────────────────────────
    optimizer    = _build_optimizer(model, cfg)
    trainer_cfg  = _build_trainer_cfg(cfg, steps_per_epoch=len(train_loader))
    min_lr_ratio = float(cfg.training.scheduler.get("min_lr", 1e-6)) / float(
        cfg.training.optimizer.get("lr", 1e-4)
    )
    sched_cfg = OmegaConf.create({
        "type":               "warmup_cosine",
        "num_warmup_steps":   int(cfg.training.scheduler.get("warmup_steps", 5000)),
        "num_training_steps": int(trainer_cfg.max_steps),
        "min_lr_ratio":       float(min_lr_ratio),
    })
    scheduler = build_scheduler(optimizer, sched_cfg)

    # ── Rich banner ───────────────────────────────────────────────────
    _rich_panel(cfg, train_loader, int(trainer_cfg.max_steps), device)

    # ── Trainer ───────────────────────────────────────────────────────
    trainer = Trainer(
        cfg          = trainer_cfg,
        model        = model,
        diffusion    = diffusion,
        loss_fn      = loss_fn,
        optimizer    = optimizer,
        train_loader = train_loader,
        val_loader   = val_loader,
        scheduler    = scheduler,
    )

    logger.info("Starting training: max_steps=%d", trainer.max_steps)
    trainer.train()
    logger.info("Training complete.")


if __name__ == "__main__":
    main()

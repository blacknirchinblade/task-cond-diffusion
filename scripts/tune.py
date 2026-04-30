"""Hyperparameter tuning for TaskCondDiff using Optuna.

Runs a search over learning rate, batch size, optimizer betas, loss weights,
and model capacity using Optuna's TPE sampler with MedianPruner to stop
bad trials early.

Usage::

    # Basic search (20 trials, 5 warm-up epochs each)
    python scripts/tune.py --config configs/experiments/multitask_base.yaml

    # Resume existing study
    python scripts/tune.py --config configs/experiments/multitask_base.yaml \\
        --study-name taskcond_search --storage sqlite:///results/optuna.db

    # Launch Optuna Dashboard to visualize live
    optuna-dashboard sqlite:///results/optuna.db
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import optuna
from omegaconf import DictConfig, OmegaConf
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel
from rich.rule import Rule

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from data.dataloader_factory import create_dataloaders
from models.unet.task_conditioned_unet import TaskConditionedUNet
from models.unet.unet import ConditionalUNet
from training.trainer import DiffusionTrainer

console = Console(force_terminal=True, force_jupyter=False)
logger = logging.getLogger(__name__)

# ── Hyperparameter search space ───────────────────────────────────────────────
SEARCH_SPACE = {
    "lr":               ("float_log", 1e-5, 5e-4),        # learning rate
    "weight_decay":     ("float_log", 1e-4, 1e-1),        # AdamW weight decay
    "batch_size":       ("categorical", [4, 8, 16]),       # batch size
    "grad_clip_norm":   ("float", 0.5, 2.0),              # gradient clip norm
    "spatial_weight":   ("float", 0.5, 2.0),              # spatial loss weight
    "freq_weight":      ("float", 0.0, 0.5),              # frequency loss weight
    "ema_decay":        ("categorical", [0.999, 0.9999]), # EMA decay
    "accumulation":     ("categorical", [1, 2, 4]),        # gradient accumulation steps
}


def load_base_config(config_path: str) -> DictConfig:
    """Loads and merges base configs from configs/base/."""
    base_dir = PROJECT_ROOT / "configs" / "base"
    cfgs = []
    for name in ("model", "training", "data", "dataset", "diffusion", "loss"):
        p = base_dir / f"{name}.yaml"
        if p.exists():
            cfgs.append(OmegaConf.load(str(p)))

    base = OmegaConf.merge(*cfgs)
    exp = OmegaConf.load(Path(config_path) if Path(config_path).is_absolute() else PROJECT_ROOT / config_path)
    config = OmegaConf.merge(base, exp)
    if "output_dir" not in config:
        config.output_dir = str(PROJECT_ROOT / "results" / Path(config_path).stem)
    return config


def suggest_hyperparams(trial: optuna.Trial, config: DictConfig) -> DictConfig:
    """Applies Optuna-suggested hyperparameters to the config.

    Args:
        trial: Optuna trial object used to suggest values.
        config: Base config to modify.

    Returns:
        Modified config with trial hyperparameters applied.
    """
    cfg = OmegaConf.to_container(config, resolve=True)
    cfg = OmegaConf.create(cfg)

    for name, spec in SEARCH_SPACE.items():
        kind = spec[0]
        if kind == "float_log":
            val = trial.suggest_float(name, spec[1], spec[2], log=True)
        elif kind == "float":
            val = trial.suggest_float(name, spec[1], spec[2])
        elif kind == "int":
            val = trial.suggest_int(name, spec[1], spec[2])
        elif kind == "categorical":
            val = trial.suggest_categorical(name, list(spec[1]))
        else:
            raise ValueError(f"Unknown search space kind: {kind}")

        # Apply to config paths
        if name == "lr":
            cfg.training.optimizer.lr = val
        elif name == "weight_decay":
            cfg.training.optimizer.weight_decay = val
        elif name == "batch_size":
            cfg.training.batch_size = val
            cfg.dataset.dataloader.batch_size = val
        elif name == "grad_clip_norm":
            cfg.training.grad_clip_norm = val
        elif name == "spatial_weight":
            cfg.loss.spatial.weight = val
        elif name == "freq_weight":
            cfg.loss.frequency.weight = val
        elif name == "ema_decay":
            cfg.training.ema.decay = val
        elif name == "accumulation":
            cfg.training.accumulation_steps = val

    return cfg


def objective(
    trial: optuna.Trial,
    base_config: DictConfig,
    tune_epochs: int,
) -> float:
    """Optuna objective: train for a few epochs, return best val loss.

    Args:
        trial: Optuna trial providing hyperparameter suggestions.
        base_config: Base project configuration.
        tune_epochs: Number of epochs to run per trial.

    Returns:
        Best validation loss achieved (lower is better).
    """
    config = suggest_hyperparams(trial, base_config)
    # Point output to a trial-specific dir
    config.output_dir = str(
        PROJECT_ROOT / "results" / "optuna_trials" / f"trial_{trial.number:04d}"
    )
    # Limit epochs for fast trials
    config.training.epochs = tune_epochs
    config.training.early_stopping.enabled = True
    config.training.early_stopping.patience = max(3, tune_epochs // 5)
    config.training.logging.val_every = 1

    console.print(
        Panel(
            "\n".join(
                f"  [cyan]{k}[/cyan] = [bold white]{trial.params.get(k, '?')}[/bold white]"
                for k in SEARCH_SPACE
            ),
            title=f"[bold yellow]⚡ Trial #{trial.number}[/bold yellow]",
            border_style="yellow",
        )
    )

    loaders = create_dataloaders(config, multitask=config.model.task_conditioning.get("enabled", False))
    if "train" not in loaders:
        raise ValueError("No training data found.")

    multitask = config.model.task_conditioning.get("enabled", False)
    model_cls = TaskConditionedUNet if multitask else ConditionalUNet
    model = model_cls(config)

    trainer = DiffusionTrainer(
        model=model,
        config=config,
        train_loader=loaders["train"],
        val_loader=loaders.get("val"),
        trial=trial,
    )

    best = trainer.train()
    return best if best is not None else float("inf")


def main() -> None:
    """Main Optuna tuning entry point."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(console=console, rich_tracebacks=True)],
    )
    # Silence noisy sub-loggers during tuning
    for name in ("optuna", "PIL", "matplotlib"):
        logging.getLogger(name).setLevel(logging.WARNING)

    parser = argparse.ArgumentParser(description="TaskCondDiff Hyperparameter Tuning")
    parser.add_argument(
        "--config", type=str,
        default="configs/experiments/multitask_base.yaml",
        help="Base experiment config YAML",
    )
    parser.add_argument(
        "--trials", type=int, default=20,
        help="Number of Optuna trials to run (default: 20)",
    )
    parser.add_argument(
        "--tune-epochs", type=int, default=10,
        help="Epochs per trial (default: 10)",
    )
    parser.add_argument(
        "--study-name", type=str, default="taskcond_search",
        help="Optuna study name",
    )
    parser.add_argument(
        "--storage", type=str,
        default=f"sqlite:///{PROJECT_ROOT}/results/optuna.db",
        help="Optuna storage URL (default: sqlite in results/)",
    )
    parser.add_argument(
        "--direction", type=str, default="minimize",
        choices=["minimize", "maximize"],
        help="Optimization direction (default: minimize loss)",
    )
    args = parser.parse_args()

    Path(PROJECT_ROOT / "results").mkdir(parents=True, exist_ok=True)

    base_config = load_base_config(args.config)

    console.print(Panel(
        f"[cyan]Config    :[/cyan] {args.config}\n"
        f"[cyan]Trials    :[/cyan] {args.trials}\n"
        f"[cyan]Epochs/trial:[/cyan] {args.tune_epochs}\n"
        f"[cyan]Study     :[/cyan] {args.study_name}\n"
        f"[cyan]Storage   :[/cyan] {args.storage}\n"
        f"[cyan]Direction :[/cyan] {args.direction}\n\n"
        f"[dim]Launch dashboard: optuna-dashboard {args.storage}[/dim]",
        title="[bold white]🔬 Optuna Hyperparameter Search[/bold white]",
        border_style="bright_cyan",
        padding=(1, 2),
    ))

    # TPE sampler with median pruner — stops bad trials early
    sampler = optuna.samplers.TPESampler(seed=42)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=5,
        n_warmup_steps=3,
        interval_steps=1,
    )

    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        direction=args.direction,
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    study.optimize(
        lambda trial: objective(trial, base_config, args.tune_epochs),
        n_trials=args.trials,
        show_progress_bar=False,  # We use Rich instead
        callbacks=[_rich_trial_callback],
    )

    # ── Print best result ──────────────────────────────────────────────────────
    best = study.best_trial
    console.print(Rule("[bold green]🏆 Best Trial Found[/bold green]"))
    table_rows = []
    for k, v in best.params.items():
        table_rows.append(f"  [cyan]{k:<20}[/cyan] = [bold white]{v}[/bold white]")

    console.print(Panel(
        f"[bold green]Best value:[/bold green] {best.value:.6f}  "
        f"(trial #{best.number})\n\n"
        + "\n".join(table_rows),
        title="[bold white]Best Hyperparameters[/bold white]",
        border_style="bright_green",
        padding=(1, 2),
    ))

    # Save best params to YAML
    best_params_path = PROJECT_ROOT / "results" / "best_params.yaml"
    OmegaConf.save(OmegaConf.create(best.params), str(best_params_path))
    console.print(f"[dim]Best params saved → {best_params_path}[/dim]")


def _rich_trial_callback(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
    """Prints a compact Rich summary after each completed trial."""
    completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    pruned = len([t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED])
    status = (
        "[green]COMPLETE[/green]"
        if trial.state == optuna.trial.TrialState.COMPLETE
        else "[yellow]PRUNED[/yellow]"
    )
    val = f"{trial.value:.6f}" if trial.value is not None else "N/A"
    best_val = f"{study.best_value:.6f}" if study.best_trial else "N/A"
    console.print(
        f"  Trial #{trial.number:03d} {status}  "
        f"val={val}  best={best_val}  "
        f"[dim]({completed} done, {pruned} pruned)[/dim]"
    )


if __name__ == "__main__":
    main()

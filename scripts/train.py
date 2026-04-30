"""Main training entry point for TaskCondDiff.

Loads config, builds model and data pipeline, and runs the training loop.
Supports both single-task baseline and multi-task training.

Usage::

    # Single-task baseline (denoise)
    python scripts/train.py --config configs/experiments/baseline_denoise.yaml

    # Multi-task training
    python scripts/train.py --config configs/experiments/multitask_base.yaml

    # Resume from checkpoint
    python scripts/train.py --config configs/experiments/multitask_base.yaml \\
        --resume results/checkpoints/epoch_0050.pt

    # Multi-GPU (2 GPUs)
    torchrun --nproc_per_node=2 scripts/train.py \\
        --config configs/experiments/multitask_base.yaml
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
import sys
from pathlib import Path
from typing import Iterable

# Use "spawn" to avoid SIGSEGV in DataLoader workers with CUDA.
# "fork" copies CUDA contexts into worker processes, causing memory
# corruption in pin_memory threads during long training runs.
multiprocessing.set_start_method("spawn", force=True)

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf
from rich.markup import escape as markup_escape
from rich.console import Console
from rich.logging import RichHandler
from rich.panel import Panel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from data.dataloader_factory import create_dataloaders
from models.model_factory import build_model
from training.trainer import DiffusionTrainer

console = Console()


def setup_logging(log_level: str = "INFO") -> None:
    """Configures Rich-based logging for the entire application."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, enable_link_path=False)],
    )


def _read_env_value(env_file: Path, keys: Iterable[str]) -> str | None:
    """Read the first matching key from an env file."""
    if not env_file.exists() or not env_file.is_file():
        return None

    wanted = set(keys)
    try:
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue

            key, value = stripped.split("=", 1)
            key = key.strip()
            if key not in wanted:
                continue

            value = value.strip().strip("\"").strip("'")
            if value:
                return value
    except OSError:
        return None

    return None


def bootstrap_wandb_env(project_root: Path) -> None:
    """Populate WANDB_API_KEY from env vars or standard .env files."""
    key = (
        os.environ.get("WANDB_API_KEY")
        or os.environ.get("WANDB_KEY")
        or os.environ.get("WANDB_APIKEY")
    )
    if not key:
        for env_file in (project_root / ".env", Path.home() / ".env", Path.home() / ".env.local"):
            key = _read_env_value(env_file, ("WANDB_API_KEY", "WANDB_KEY", "WANDB_APIKEY"))
            if key:
                break

    if key:
        key = key.strip().strip("\"").strip("'")
        os.environ["WANDB_API_KEY"] = key
        os.environ["WANDB_KEY"] = key


def configure_runtime_performance(config: DictConfig) -> None:
    """Enable safe CUDA performance options controlled by config."""
    perf_cfg = config.training.get("performance", {})
    allow_tf32 = bool(perf_cfg.get("allow_tf32", True))
    cudnn_benchmark = bool(perf_cfg.get("cudnn_benchmark", True))
    matmul_precision = str(perf_cfg.get("matmul_precision", "high")).lower()

    if matmul_precision in {"highest", "high", "medium"}:
        torch.set_float32_matmul_precision(matmul_precision)

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32
        torch.backends.cudnn.allow_tf32 = allow_tf32
        torch.backends.cudnn.benchmark = cudnn_benchmark

    logging.getLogger(__name__).info(
        "Runtime performance: tf32=%s, cudnn_benchmark=%s, matmul_precision=%s",
        allow_tf32,
        cudnn_benchmark,
        matmul_precision,
    )


def load_config(config_path: str) -> DictConfig:
    """Loads and merges base + experiment configs.

    Args:
        config_path: Path to the experiment config YAML.

    Returns:
        Merged OmegaConf DictConfig.
    """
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
    config = OmegaConf.merge(base, experiment)

    if "output_dir" not in config:
        exp_name = Path(config_path).stem
        config.output_dir = str(PROJECT_ROOT / "results" / exp_name)

    return config


def setup_distributed(backend: str = "nccl") -> None:
    """Initializes PyTorch distributed training if launched with torchrun.

    Args:
        backend: Communication backend (``"nccl"`` for GPU, ``"gloo"`` for CPU).
    """
    if "LOCAL_RANK" in os.environ:
        world_size = int(os.environ.get("LOCAL_WORLD_SIZE", os.environ.get("WORLD_SIZE", "1")))
        if world_size <= 1:
            return

        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(
            backend=backend,
            device_id=torch.device(f"cuda:{local_rank}"),  # silences barrier() UserWarning
        )


def main() -> None:
    """Main training entry point."""
    parser = argparse.ArgumentParser(
        description="TaskCondDiff Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  Single GPU:
    python scripts/train.py --config configs/experiments/multitask_base.yaml

  Multi-GPU (2 GPUs):
    torchrun --nproc_per_node=2 scripts/train.py \\
        --config configs/experiments/multitask_base.yaml

  Resume from checkpoint:
    python scripts/train.py --config configs/experiments/multitask_base.yaml \\
        --resume results/multitask_base/checkpoints/best.pt

  Override config keys:
    python scripts/train.py --config configs/experiments/multitask_base.yaml \\
        --override training.optimizer.lr=5e-5 --override training.batch_size=16

  Hyperparameter tuning:
    python scripts/tune.py --config configs/experiments/multitask_base.yaml \\
        --trials 20 --tune-epochs 10
        """,
    )
    parser.add_argument("--config", type=str, required=True, help="Experiment config YAML")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from")
    parser.add_argument(
        "--override", type=str, action="append", default=[],
        help="Config override: key=value (repeatable). E.g. --override training.lr=1e-5",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    if args.override:
        overrides = OmegaConf.from_dotlist(args.override)
        config = OmegaConf.merge(config, overrides)

    bootstrap_wandb_env(PROJECT_ROOT)
    configure_runtime_performance(config)

    backend = config.training.distributed.get("backend", "nccl")
    setup_distributed(backend=backend)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_main = local_rank == 0

    if is_main:
        import torch as _torch
        gpu_info = ""
        if _torch.cuda.is_available():
            for i in range(_torch.cuda.device_count()):
                mem = _torch.cuda.get_device_properties(i).total_memory // (1024 ** 3)
                gpu_info += f"\n  [dim]GPU {i}: {_torch.cuda.get_device_name(i)} ({mem}GB)[/dim]"

        console.print(Panel(
            f"[cyan]Config    :[/cyan] [bold]{args.config}[/bold]\n"
            f"[cyan]Output    :[/cyan] [bold]{config.get('output_dir', 'results')}[/bold]\n"
            f"[cyan]Resume    :[/cyan] [bold]{args.resume or 'no'}[/bold]"
            + (f"\n[cyan]Overrides :[/cyan] [dim]{markup_escape(', '.join(args.override))}[/dim]" if args.override else "")
            + gpu_info,
            title="[bold white]⚡ TaskCondDiff[/bold white]",
            border_style="cyan",
            padding=(1, 2),
        ))

    multitask = config.model.task_conditioning.get("enabled", False)
    loaders = create_dataloaders(config, multitask=multitask)

    if "train" not in loaders:
        console.print("[bold red]❌ No training data found. Check dataset config paths.[/bold red]")
        sys.exit(1)

    if is_main:
        train_loader = loaders["train"]
        val_loader = loaders.get("val")
        train_samples = len(train_loader.dataset)
        train_batches = len(train_loader)
        val_samples = len(val_loader.dataset) if val_loader is not None else 0
        val_batches = len(val_loader) if val_loader is not None else 0
        console.print(
            f"[green]✓[/green] DataLoaders ready  "
            f"train={train_samples} samples ({train_batches} batches)  "
            f"val={val_samples} samples ({val_batches} batches)"
        )

    model = build_model(config)

    trainer = DiffusionTrainer(
        model=model,
        config=config,
        train_loader=loaders["train"],
        val_loader=loaders.get("val"),
        resume_checkpoint_path=args.resume,
    )

    if args.resume:
        trainer.resume_from_checkpoint(args.resume)

    trainer.train()


if __name__ == "__main__":
    main()

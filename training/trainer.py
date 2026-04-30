"""Diffusion model trainer with Rich Live UI, WandB, TensorBoard, and DDP.

Orchestrates the full training loop including forward diffusion, loss
computation, EMA updates, checkpointing, and validation. Supports both
single-GPU and multi-GPU (DistributedDataParallel) training.

Features:
    - Rich Live dashboard with real-time progress bars and metrics table
    - Mixed-precision training (AMP)
    - Gradient accumulation and clipping
    - Early stopping with configurable patience
    - EMA (Exponential Moving Average) weights
    - Distributed Data Parallel (DDP) with proper metric sync
    - WandB experiment tracking + TensorBoard logging
    - Best checkpoint + rolling latest checkpoint saving

References:
    - Palette (Saharia et al., SIGGRAPH 2022) for training procedure
    - DDPM (Ho et al., NeurIPS 2020) for diffusion training objective
"""

from __future__ import annotations

import logging
import netrc
import os
import random
import shlex
import shutil
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from rich.columns import Columns
from rich.console import Console
from rich.layout import Layout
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
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from diffusion.forward_process import ForwardDiffusion
from diffusion.schedule import DiffusionSchedule
from losses.combined_loss import CombinedLoss
from training.ema import EMA
from training.optimizer import create_optimizer, create_scheduler

logger = logging.getLogger(__name__)
FORCE_PROGRESS = str(os.environ.get("TASKCOND_FORCE_PROGRESS", "1")).strip().lower() in {
    "1", "true", "yes", "on"
}
console = Console(force_terminal=FORCE_PROGRESS)


class DiffusionTrainer:
    """End-to-end trainer for conditional diffusion models.

    Manages the training loop, validation, checkpointing, logging, and
    optional EMA. Supports mixed-precision training and distributed
    data-parallel across multiple GPUs.

    Args:
        model: The noise-predicting network (UNet or TaskConditionedUNet).
        config: Full project configuration (OmegaConf DictConfig).
        train_loader: Training DataLoader.
        val_loader: Optional validation DataLoader.
    """

    def __init__(
        self,
        model: nn.Module,
        config: DictConfig,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        resume_checkpoint_path: str | None = None,
        trial=None,  # optuna.Trial for hyperparameter search
    ) -> None:
        self.config = config
        self.train_cfg = config.training
        self.device = self._resolve_device()
        self.is_distributed = (
            self.train_cfg.distributed.get("enabled", False)
            or dist.is_initialized()
        )
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.is_main = self.local_rank == 0
        self._trial = trial  # Optuna pruning trial
        self._resume_checkpoint_path = resume_checkpoint_path

        self._set_seed(self.train_cfg.seed + self.local_rank)

        self.model = model.to(self.device)
        self._eager_model = self.model
        perf_cfg = self.train_cfg.get("performance", {})
        self.channels_last = bool(perf_cfg.get("channels_last", True)) and self.device.type == "cuda"
        self.zero_grad_set_to_none = bool(self.train_cfg.optimizer.get("set_to_none", True))

        if self.channels_last:
            self.model = self.model.to(memory_format=torch.channels_last)
            logger.info("Channels-last memory format enabled.")

        # Enable gradient checkpointing if configured (saves ~40% VRAM at ~20% speed cost)
        if config.model.get("gradient_checkpointing", False):
            if hasattr(model, "enable_gradient_checkpointing"):
                model.enable_gradient_checkpointing()
                logger.info("Gradient checkpointing enabled.")

        self.use_torch_compile = False
        self._maybe_enable_torch_compile(perf_cfg)

        if self.is_distributed:
            self.model = DDP(
                self.model,
                device_ids=[self.local_rank],
                output_device=self.local_rank,
            )

        self.schedule = DiffusionSchedule(config).to(self.device)
        self.forward_diffusion = ForwardDiffusion(self.schedule)
        from diffusion.reverse_process import ReverseDiffusion
        self.reverse_diff_train = ReverseDiffusion(self.schedule, config)

        self.criterion = CombinedLoss(config).to(self.device)
        self.optimizer = create_optimizer(self._unwrapped_model, config)

        steps_per_epoch = len(train_loader) // max(
            self.train_cfg.accumulation_steps, 1
        )
        self.scheduler = create_scheduler(
            self.optimizer, config, steps_per_epoch
        )

        self.scaler = torch.amp.GradScaler(
            device=self.device.type,
            enabled=self.train_cfg.mixed_precision,
        )

        self.ema: Optional[EMA] = None
        # Only maintain EMA on main rank in DDP mode to avoid divergence
        if self.train_cfg.ema.enabled and self.is_main:
            self.ema = EMA(self._unwrapped_model, decay=self.train_cfg.ema.decay)

        self.train_loader = train_loader
        self.val_loader = val_loader

        dl_cfg = self.config.dataset.get("dataloader", {})
        self.task_weighting_cfg = dl_cfg.get("task_weighting", {})
        task_weight_mode = str(self.task_weighting_cfg.get("mode", "fixed")).strip().lower()
        self.use_adaptive_task_weighting = task_weight_mode in {
            "adaptive",
            "adaptive_loss",
            "loss_aware",
            "learned",
        }
        self.task_loss_ema: dict[int, float] = {}

        if self.use_adaptive_task_weighting and not hasattr(
            self.train_loader.dataset,
            "update_sampling_weights_from_task_losses",
        ):
            logger.warning(
                "Adaptive task weighting requested, but train dataset does not support dynamic weights. "
                "Falling back to fixed task sampling."
            )
            self.use_adaptive_task_weighting = False

        self.save_dir = Path(config.get("output_dir", "results"))
        self.checkpoint_dir = self.save_dir / "checkpoints"
        self.log_dir = self.save_dir / "logs"
        self.wandb_dir = self.log_dir / "wandb"
        self.wandb_run_id_file = self.log_dir / "wandb_run_id.txt"
        if self.is_main:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.wandb_dir.mkdir(parents=True, exist_ok=True)

        self.start_epoch = 0
        self.global_step = 0
        self.best_metric = float("-inf") if self.train_cfg.checkpoint.mode == "max" else float("inf")
        self._train_start_time: float = 0.0

        # Early stopping state
        es_cfg = self.train_cfg.get("early_stopping", {})
        self.early_stopping_enabled = es_cfg.get("enabled", False)
        self.es_patience = es_cfg.get("patience", 50)
        self.es_monitor = es_cfg.get("monitor", "val_total")
        self.es_mode = es_cfg.get("mode", "min")
        self.es_min_delta = es_cfg.get("min_delta", 1e-5)
        self.es_counter = 0
        self.es_best = float("inf") if self.es_mode == "min" else float("-inf")

        # WandB
        self.wandb_run = None
        self.wandb_run_id: str | None = None
        if self.train_cfg.logging.use_wandb and self.is_main:
            try:
                import wandb

                api_key = (
                    os.environ.get("WANDB_API_KEY")
                    or os.environ.get("WANDB_KEY")
                    or os.environ.get("WANDB_APIKEY")
                )
                wandb_mode_env = os.environ.get("WANDB_MODE", "").strip().lower()
                offline_mode = wandb_mode_env in {"offline", "dryrun"}
                has_valid_env_key = False
                if api_key:
                    api_key = api_key.strip().strip("\"").strip("'")
                    if len(api_key) >= 40:
                        os.environ["WANDB_API_KEY"] = api_key
                        os.environ["WANDB_KEY"] = api_key
                        wandb.login(key=api_key, relogin=True)
                        has_valid_env_key = True
                    else:
                        logger.info(
                            "Ignoring WANDB API key from environment: expected 40+ chars, got %d.",
                            len(api_key),
                        )
                        os.environ.pop("WANDB_API_KEY", None)
                        os.environ.pop("WANDB_KEY", None)
                        os.environ.pop("WANDB_APIKEY", None)

                has_netrc_key = self._has_wandb_netrc_key()
                if not (has_valid_env_key or has_netrc_key or offline_mode):
                    logger.info(
                        "WandB disabled: no valid API key in env/netrc. "
                        "Set WANDB_API_KEY or run `wandb login` to enable."
                    )
                else:
                    run_id = self._resolve_wandb_run_id(self._resume_checkpoint_path)
                    run_name = Path(config.get("output_dir", "run")).stem
                    init_kwargs = {
                        "project": self.train_cfg.logging.wandb_project,
                        "name": run_name,
                        "config": OmegaConf.to_container(config, resolve=True),
                        "dir": str(self.wandb_dir),
                        "resume": "allow",
                    }
                    if offline_mode:
                        init_kwargs["mode"] = "offline"

                    if run_id:
                        init_kwargs["id"] = run_id
                        init_kwargs["resume"] = "must"

                    try:
                        self.wandb_run = wandb.init(**init_kwargs)
                    except Exception as init_err:
                        if run_id:
                            logger.warning(
                                "WandB resume with run_id=%s failed (%s). Falling back to auto-resume.",
                                run_id,
                                init_err,
                            )
                            init_kwargs.pop("id", None)
                            init_kwargs["resume"] = "allow"
                            self.wandb_run = wandb.init(**init_kwargs)
                        else:
                            raise

                    if self.wandb_run is not None:
                        self.wandb_run_id = str(self.wandb_run.id)
                        os.environ["WANDB_RUN_ID"] = self.wandb_run_id
                        self._write_wandb_run_id(self.wandb_run_id)

                        self.wandb_run.define_metric("global_step")
                        self.wandb_run.define_metric("train/*", step_metric="global_step")
                        self.wandb_run.define_metric("val_*", step_metric="global_step")
                        self.wandb_run.define_metric("lr", step_metric="global_step")

                        logger.info(
                            "WandB logging enabled: run_id=%s, resume=%s",
                            self.wandb_run_id,
                            "yes" if run_id else "new",
                        )
            except Exception as e:
                logger.warning("WandB init failed: %s. Continuing without WandB.", e)

        # TensorBoard SummaryWriter (main process only)
        self.tb_writer = None
        if self.train_cfg.logging.get("use_tensorboard", True) and self.is_main:
            try:
                from torch.utils.tensorboard import SummaryWriter
                self.tb_writer = SummaryWriter(log_dir=str(self.log_dir / "tensorboard"))
                logger.info("TensorBoard logging: %s", self.log_dir / "tensorboard")
            except Exception as e:
                logger.warning("TensorBoard init failed: %s", e)

    @property
    def _unwrapped_model(self) -> nn.Module:
        """Return base model without DDP/torch.compile wrappers."""
        model = self.model
        if isinstance(model, DDP):
            model = model.module

        # torch.compile wraps modules in OptimizedModule exposing _orig_mod.
        while hasattr(model, "_orig_mod"):
            inner = getattr(model, "_orig_mod")
            if not isinstance(inner, nn.Module):
                break
            model = inner

        return model

    @staticmethod
    def _normalize_checkpoint_param_keys(state_dict: dict) -> dict:
        """Normalize checkpoint parameter keys across compile/DDP wrappers.

        Older checkpoints may store keys prefixed with wrapper scopes such as
        ``_orig_mod.`` (torch.compile) or ``module.`` (DDP). This helper strips
        common global prefixes when every key shares the same wrapper prefix.
        """
        if not isinstance(state_dict, dict) or not state_dict:
            return state_dict

        normalized = state_dict
        for prefix in ("module.", "_orig_mod."):
            keys = [k for k in normalized.keys() if isinstance(k, str)]
            if keys and all(k.startswith(prefix) for k in keys):
                normalized = {k[len(prefix):]: v for k, v in normalized.items()}
        return normalized

    @classmethod
    def _normalize_ema_state_dict(cls, ema_state_dict: dict) -> dict:
        """Normalize EMA state dict keys for backward compatibility."""
        if not isinstance(ema_state_dict, dict):
            return ema_state_dict

        normalized = dict(ema_state_dict)
        if "shadow" in normalized and isinstance(normalized["shadow"], dict):
            normalized["shadow"] = cls._normalize_checkpoint_param_keys(normalized["shadow"])
        else:
            normalized = cls._normalize_checkpoint_param_keys(normalized)
        return normalized

    def _resolve_device(self) -> torch.device:
        """Resolves the training device from environment and config."""
        if torch.cuda.is_available():
            local_rank = int(os.environ.get("LOCAL_RANK", 0))
            return torch.device(f"cuda:{local_rank}")
        return torch.device("cpu")

    @staticmethod
    def _set_seed(seed: int) -> None:
        """Sets all random seeds for reproducibility."""
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @staticmethod
    def _parse_bool_or_auto(value: object, auto_value: bool) -> bool:
        """Parse bool-like config values with support for "auto"."""
        if isinstance(value, bool):
            return value
        if value is None:
            return auto_value

        v = str(value).strip().lower()
        if v == "auto":
            return auto_value
        if v in {"1", "true", "yes", "on"}:
            return True
        if v in {"0", "false", "no", "off"}:
            return False
        return auto_value

    def _maybe_enable_torch_compile(self, perf_cfg: DictConfig | dict) -> None:
        """Enable torch.compile when configured and safe for current runtime."""
        compile_cfg = perf_cfg.get("torch_compile", {}) if perf_cfg is not None else {}
        enabled = self._parse_bool_or_auto(
            compile_cfg.get("enabled", "auto"),
            auto_value=(self.device.type == "cuda" and not self.is_distributed),
        )

        if not enabled:
            return
        if self.is_distributed:
            logger.info("torch.compile skipped: distributed mode active.")
            return
        if not hasattr(torch, "compile"):
            logger.info("torch.compile not available in this torch build; using eager mode.")
            return
        if self.device.type == "cuda" and not self._has_system_c_compiler():
            logger.warning(
                "torch.compile skipped: no system C compiler found (install gcc/clang or set CC)."
            )
            return

        # Fix Windows UNC path issues by setting short temp directory
        if os.name == 'nt':
            short_temp = r"C:\tmp\torchinductor"
            os.makedirs(short_temp, exist_ok=True)
            os.environ["TMP"] = short_temp
            os.environ["TEMP"] = short_temp
            os.environ["TRITON_CACHE_DIR"] = short_temp
            logger.info("Using short temp dir for torch.compile: %s", short_temp)

        mode = str(compile_cfg.get("mode", "default"))
        dynamic = bool(compile_cfg.get("dynamic", False))
        fullgraph = bool(compile_cfg.get("fullgraph", False))

        try:
            self.model = torch.compile(
                self.model,
                mode=mode,
                dynamic=dynamic,
                fullgraph=fullgraph,
            )
            self.use_torch_compile = True
            logger.info(
                "torch.compile enabled: mode=%s, dynamic=%s, fullgraph=%s",
                mode,
                dynamic,
                fullgraph,
            )
        except Exception as exc:
            logger.warning("torch.compile failed; falling back to eager mode: %s", exc)

    @staticmethod
    def _has_system_c_compiler() -> bool:
        """Return True if a usable C compiler is visible for Triton builds."""
        cc_env = os.environ.get("CC", "").strip()
        if cc_env:
            try:
                cc_bin = shlex.split(cc_env)[0]
            except ValueError:
                cc_bin = cc_env.split()[0] if cc_env.split() else cc_env
            if cc_bin:
                if Path(cc_bin).exists() or shutil.which(cc_bin) is not None:
                    return True

        # Check common compilers including MSYS2 Windows paths and VS 2026
        for candidate in ("cc", "gcc", "clang",
                          r"C:\msys64\ucrt64\bin\gcc.exe",
                          r"C:\msys64\mingw64\bin\gcc.exe",
                          r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC",
                          r"C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC"):
            if Path(candidate).exists() or shutil.which(candidate) is not None:
                return True
        return False

    @staticmethod
    def _is_compile_backend_error(exc: Exception) -> bool:
        """Heuristic for torch.compile backend failures that should fall back."""
        msg = str(exc).lower()
        markers = (
            "failed to find c compiler",
            "inductorerror",
            "torch._inductor",
            "triton",
            "backendcompilerfailed",
            "cuda driver error",
            "device not ready",
            "cudaerrordevice",
            "device-side assert triggered",
        )
        return any(marker in msg for marker in markers)

    def _disable_torch_compile(self, reason: Exception | None = None) -> None:
        """Switch back to eager model after compile/runtime backend failure."""
        if not self.use_torch_compile:
            return

        self.model = self._eager_model
        self.use_torch_compile = False
        if reason is None:
            logger.warning("torch.compile disabled at runtime; continuing in eager mode.")
        else:
            logger.warning(
                "torch.compile runtime failure (%s). Falling back to eager mode.",
                reason,
            )

    def _forward_model(
        self,
        x_t: Tensor,
        t: Tensor,
        degraded: Tensor,
        task_id: Tensor,
    ) -> Tensor:
        """Model forward with safe eager fallback if compile backend fails."""
        try:
            return self.model(x_t, t, degraded, task_id=task_id)
        except Exception as exc:
            if self.use_torch_compile and self._is_compile_backend_error(exc):
                self._disable_torch_compile(exc)
                return self.model(x_t, t, degraded, task_id=task_id)
            raise

    def _to_device_image(self, image: Tensor) -> Tensor:
        """Transfer image tensor to device and apply optional channels-last format."""
        image = image.to(self.device, non_blocking=True)
        if self.channels_last and image.ndim == 4:
            image = image.contiguous(memory_format=torch.channels_last)
        return image

    @staticmethod
    def _has_wandb_netrc_key() -> bool:
        """Return True when netrc contains a plausible api.wandb.ai token."""
        try:
            auth_db = netrc.netrc()
        except (OSError, netrc.NetrcParseError):
            return False

        for host in ("api.wandb.ai", "https://api.wandb.ai"):
            auth = auth_db.authenticators(host)
            if auth and isinstance(auth[2], str) and len(auth[2].strip()) >= 40:
                return True
        return False

    def _read_wandb_run_id(self) -> str | None:
        """Read persisted WandB run id from disk, if available."""
        try:
            if self.wandb_run_id_file.exists():
                run_id = self.wandb_run_id_file.read_text(encoding="utf-8").strip()
                return run_id or None
        except OSError as exc:
            logger.warning("Failed reading WandB run-id file: %s", exc)
        return None

    def _write_wandb_run_id(self, run_id: str) -> None:
        """Persist WandB run id for deterministic future resume."""
        if not run_id:
            return
        try:
            self.wandb_run_id_file.write_text(run_id.strip() + "\n", encoding="utf-8")
        except OSError as exc:
            logger.warning("Failed writing WandB run-id file: %s", exc)

    @staticmethod
    def _load_wandb_run_id_from_checkpoint(checkpoint_path: str | None) -> str | None:
        """Load WandB run id from a checkpoint without requiring trainer state."""
        if not checkpoint_path:
            return None
        path = Path(checkpoint_path)
        if not path.exists() or not path.is_file():
            return None

        try:
            state = torch.load(path, map_location="cpu", weights_only=False)
        except Exception as exc:
            logger.warning("Unable to inspect checkpoint for WandB run id: %s", exc)
            return None

        run_id = state.get("wandb_run_id")
        if isinstance(run_id, str):
            run_id = run_id.strip()
            return run_id or None
        return None

    def _resolve_wandb_run_id(self, resume_checkpoint_path: str | None) -> str | None:
        """Resolve WandB run id precedence for resuming training logs.

        Precedence:
        1) explicit WANDB_RUN_ID env var
        2) run id embedded in resume checkpoint
        3) persisted run id file under output logs directory
        """
        env_run_id = os.environ.get("WANDB_RUN_ID", "").strip()
        if env_run_id:
            return env_run_id

        ckpt_run_id = self._load_wandb_run_id_from_checkpoint(resume_checkpoint_path)
        if ckpt_run_id:
            return ckpt_run_id

        return self._read_wandb_run_id()

    def _sync_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
        """Synchronize metrics across all DDP ranks."""
        if not self.is_distributed:
            return metrics

        synced = {}
        for key, value in metrics.items():
            tensor = torch.tensor(value, device=self.device)
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            synced[key] = tensor.item() / dist.get_world_size()
        return synced

    def _merge_task_loss_stats(
        self,
        loss_sums: dict[int, float],
        loss_counts: dict[int, int],
    ) -> tuple[dict[int, float], dict[int, int]]:
        """Merge per-task loss stats across DDP ranks (no-op for single GPU)."""
        if not self.is_distributed:
            return loss_sums, loss_counts

        payload = {
            "sums": {int(k): float(v) for k, v in loss_sums.items()},
            "counts": {int(k): int(v) for k, v in loss_counts.items()},
        }
        gathered = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered, payload)

        merged_sums: dict[int, float] = {}
        merged_counts: dict[int, int] = {}
        for item in gathered:
            if not isinstance(item, dict):
                continue
            for k, v in item.get("sums", {}).items():
                tid = int(k)
                merged_sums[tid] = merged_sums.get(tid, 0.0) + float(v)
            for k, v in item.get("counts", {}).items():
                tid = int(k)
                merged_counts[tid] = merged_counts.get(tid, 0) + int(v)

        return merged_sums, merged_counts

    def _maybe_update_task_sampling(
        self,
        epoch: int,
        task_loss_sums: dict[int, float],
        task_loss_counts: dict[int, int],
    ) -> None:
        """Update task sampling weights using epoch loss statistics."""
        if not self.use_adaptive_task_weighting:
            return

        update_every = max(1, int(self.task_weighting_cfg.get("update_every_epochs", 1)))
        if (epoch + 1) % update_every != 0:
            return

        dataset = self.train_loader.dataset
        if not hasattr(dataset, "update_sampling_weights_from_task_losses"):
            return

        merged_sums, merged_counts = self._merge_task_loss_stats(task_loss_sums, task_loss_counts)
        if not merged_sums:
            return

        ema_decay = min(max(float(self.task_weighting_cfg.get("loss_ema", 0.9)), 0.0), 0.999)
        task_losses_for_update: dict[int, float] = {}
        for task_id, total in merged_sums.items():
            count = max(1, int(merged_counts.get(task_id, 1)))
            epoch_mean = float(total) / float(count)

            prev = self.task_loss_ema.get(task_id)
            if prev is None:
                smoothed = epoch_mean
            else:
                smoothed = ema_decay * prev + (1.0 - ema_decay) * epoch_mean
            self.task_loss_ema[task_id] = smoothed
            task_losses_for_update[task_id] = smoothed

        new_weights = dataset.update_sampling_weights_from_task_losses(
            task_losses_for_update,
            momentum=float(self.task_weighting_cfg.get("momentum", 0.7)),
            temperature=float(self.task_weighting_cfg.get("temperature", 1.0)),
            min_weight=float(self.task_weighting_cfg.get("min_weight", 0.15)),
            max_weight=float(self.task_weighting_cfg.get("max_weight", 0.40)),
        )

        if self.is_main and isinstance(new_weights, dict):
            readable = ", ".join(f"{k}={v:.3f}" for k, v in sorted(new_weights.items()))
            logger.info("Adaptive task sampling weights updated (epoch %d): %s", epoch + 1, readable)

            if self.wandb_run is not None:
                self.wandb_run.log(
                    {
                        **{f"train/task_weight/{k}": float(v) for k, v in new_weights.items()},
                        "global_step": self.global_step,
                    },
                    step=self.global_step,
                )

            if self.tb_writer is not None:
                for k, v in new_weights.items():
                    self.tb_writer.add_scalar(f"train/task_weight/{k}", float(v), epoch + 1)

    def _make_progress(self, disable: bool = False) -> Progress:
        """Creates a Rich Progress bar with professional columns."""
        interactive_terminal = bool(
            FORCE_PROGRESS or (console.is_terminal and not console.is_dumb_terminal)
        )
        return Progress(
            SpinnerColumn(style="bold magenta"),
            TextColumn("[bold cyan]Epoch {task.fields[epoch]}[/bold cyan]"),
            BarColumn(bar_width=40, complete_style="bright_green"),
            TaskProgressColumn(style="bold white"),
            TextColumn("•"),
            TextColumn("[dim]Batch[/dim]"),
            MofNCompleteColumn(),
            TextColumn("•"),
            TextColumn("[cyan]{task.fields[rate]}[/cyan]"),
            TextColumn("•"),
            TextColumn("[blue]{task.fields[sps]}[/blue]"),
            TextColumn("•"),
            TextColumn("[magenta]{task.fields[mem]}[/magenta]"),
            TextColumn("•"),
            TextColumn("[bright_yellow]{task.fields[loss]}[/bright_yellow]"),
            TextColumn("•"),
            TextColumn("[dim]{task.fields[lr]}[/dim]"),
            TextColumn("•"),
            TimeElapsedColumn(),
            TextColumn("•"),
            TimeRemainingColumn(),
            TextColumn("•"),
            TextColumn("[dim]ETA: {task.fields[eta]}[/dim]"),
            console=console,
            transient=False,
            disable=(disable or not interactive_terminal),
            expand=True,
            refresh_per_second=2,  # Reduced from 5 to lower CPU overhead
        )

    def _memory_status(self) -> str:
        """Return a compact VRAM status string for progress UI."""
        if self.device.type != "cuda" or not torch.cuda.is_available():
            return "CPU"
        try:
            device_idx = self.device.index if self.device.index is not None else torch.cuda.current_device()
            allocated = torch.cuda.memory_allocated(device_idx) / (1024 ** 3)
            total = torch.cuda.get_device_properties(device_idx).total_memory / (1024 ** 3)
            return f"VRAM {allocated:.1f}/{total:.1f}G"
        except Exception:
            return "VRAM n/a"

    def _build_metrics_table(
        self,
        epoch: int,
        total_epochs: int,
        train_metrics: dict[str, float],
        val_metrics: dict[str, float],
        elapsed: float,
    ) -> Table:
        """Builds a Rich Table showing all epoch metrics."""
        table = Table(
            title=f"📊 Epoch {epoch + 1}/{total_epochs}  |  ⏱ {elapsed:.0f}s elapsed",
            show_header=True,
            header_style="bold magenta",
            border_style="bright_blue",
            show_lines=True,
        )
        table.add_column("Metric", style="cyan", no_wrap=True)
        table.add_column("Value", justify="right", style="bold white")
        table.add_column("Status", justify="center")

        ck_mode = self.train_cfg.checkpoint.mode
        for k, v in sorted(train_metrics.items()):
            table.add_row(f"train/{k}", f"{v:.6f}", "")

        for k, v in sorted(val_metrics.items()):
            is_monitor = k == self.train_cfg.checkpoint.monitor
            # Use task-appropriate formatting
            if "psnr" in k:
                fmt = f"{v:.2f} dB"
            elif "ssim" in k:
                fmt = f"{v:.4f}"
            else:
                fmt = f"{v:.6f}"
            if is_monitor:
                best_v = self.best_metric
                is_best = (v < best_v if ck_mode == "min" else v > best_v)
                status = "[bold green]★ BEST[/bold green]" if is_best else f"best={best_v:.6f}"
            else:
                status = ""
            table.add_row(k, fmt, status)

        table.add_row("lr", f"{self.optimizer.param_groups[0]['lr']:.3e}", "")
        table.add_row("step", f"{self.global_step:,}", "")
        if self.early_stopping_enabled:
            es_bar = f"{self.es_counter}/{self.es_patience}"
            table.add_row("early_stop", es_bar, "[yellow]patience[/yellow]")
        return table

    def train(self) -> Optional[float]:
        """Runs the full training loop.

        Returns:
            Best monitored metric value (used by Optuna when tuning).
        """
        total_epochs = self.train_cfg.epochs
        self._train_start_time = time.time()

        if self.is_main:
            gpu_info = ""
            if torch.cuda.is_available():
                for i in range(torch.cuda.device_count()):
                    mem = torch.cuda.get_device_properties(i).total_memory // (1024 ** 3)
                    gpu_info += f"\n  GPU {i}: {torch.cuda.get_device_name(i)} ({mem}GB)"

            param_count = sum(p.numel() for p in self._unwrapped_model.parameters())
            console.print(Panel(
                f"[bold green]▶  Training Start[/bold green]{gpu_info}\n\n"
                f"[cyan]Model      :[/cyan] [bold]{type(self._unwrapped_model).__name__}[/bold]  "
                f"([dim]{param_count:,} params[/dim])\n"
                f"[cyan]Epochs     :[/cyan] [bold]{total_epochs:,}[/bold]  |  "
                f"[cyan]Batch Size :[/cyan] [bold]{self.train_cfg.batch_size}[/bold]  "
                f"(×{self.train_cfg.accumulation_steps} accum = "
                f"{self.train_cfg.batch_size * self.train_cfg.accumulation_steps} effective)\n"
                f"[cyan]AMP        :[/cyan] [bold]{self.train_cfg.mixed_precision}[/bold]  |  "
                f"[cyan]EMA        :[/cyan] [bold]{self.train_cfg.ema.enabled}[/bold]  |  "
                f"[cyan]DDP        :[/cyan] [bold]{self.is_distributed}[/bold]\n"
                f"[cyan]Compile    :[/cyan] [bold]{self.use_torch_compile}[/bold]  |  "
                f"[cyan]ChannelsLast:[/cyan] [bold]{self.channels_last}[/bold]\n"
                f"[cyan]WandB      :[/cyan] [bold]{self.wandb_run is not None}[/bold]  |  "
                f"[cyan]TensorBoard:[/cyan] [bold]{self.tb_writer is not None}[/bold]\n"
                f"[cyan]Early Stop :[/cyan] [bold]{self.early_stopping_enabled}[/bold] "
                f"(patience={self.es_patience}, monitor={self.es_monitor})\n"
                f"[cyan]Checkpoints:[/cyan] latest+best → [dim]{self.checkpoint_dir}[/dim]",
                title="[bold white]⚡ TaskCondDiff Trainer[/bold white]",
                border_style="bright_green",
                padding=(1, 2),
            ))

        stopped_early = False
        
        # Verify CUDA health before starting training
        if torch.cuda.is_available() and self.device.type == "cuda":
            try:
                torch.cuda.synchronize()
                logger.info("CUDA status: %s, Memory: %.1f GB / %.1f GB",
                    torch.cuda.get_device_name(0),
                    torch.cuda.memory_allocated(0) / 1e9,
                    torch.cuda.get_device_properties(0).total_memory / 1e9
                )
            except Exception as e:
                logger.error("CUDA initialization failed: %s", e)
                raise
        
        for epoch in range(self.start_epoch, total_epochs):
            if hasattr(self.train_loader.sampler, "set_epoch"):
                self.train_loader.sampler.set_epoch(epoch)

            train_metrics = self._train_epoch(epoch, total_epochs)

            val_metrics: dict[str, float] = {}
            if (
                self.val_loader is not None
                and (epoch + 1) % self.train_cfg.logging.val_every == 0
            ):
                val_metrics = self._validate_epoch(epoch, total_epochs)

                # Periodic image-quality eval (PSNR/SSIM) via fast DDIM sampling.
                # Runs every psnr_eval_every epochs on a small subset to avoid
                # slowing training. Skipped if disabled or on non-main rank.
                psnr_every = self.train_cfg.logging.get("psnr_eval_every", 50)
                if (
                    self.is_main
                    and self.val_loader is not None
                    and psnr_every > 0
                    and (epoch + 1) % psnr_every == 0
                ):
                    eval_batches = int(self.train_cfg.logging.get("psnr_eval_batches", 4))
                    eval_steps = int(self.train_cfg.logging.get("psnr_eval_steps", 20))
                    iq_metrics = self._eval_image_quality(
                        max_batches=max(1, eval_batches),
                        ddim_steps=max(1, eval_steps),
                    )
                    val_metrics.update(iq_metrics)

            if self.is_main:
                elapsed = time.time() - self._train_start_time
                table = self._build_metrics_table(
                    epoch, total_epochs, train_metrics, val_metrics, elapsed
                )
                console.print(table)
                self._log_metrics(epoch, train_metrics, val_metrics)
                epoch_metrics = {f"train_{k}": v for k, v in train_metrics.items()}
                epoch_metrics.update(val_metrics)
                self._save_latest_checkpoint(epoch, epoch_metrics)

                # Best checkpoint
                if self.train_cfg.checkpoint.save_best and val_metrics:
                    monitored = val_metrics.get(self.train_cfg.checkpoint.monitor, None)
                    if monitored is not None:
                        is_best = (
                            monitored > self.best_metric
                            if self.train_cfg.checkpoint.mode == "max"
                            else monitored < self.best_metric
                        )
                        if is_best:
                            self.best_metric = monitored
                            self._save_best_checkpoint(epoch, val_metrics)

            if self.is_distributed:
                dist.barrier()

            # Optuna pruning hook
            if self._trial is not None and val_metrics:
                import optuna
                val_obj = val_metrics.get(self.es_monitor, None)
                if val_obj is not None:
                    self._trial.report(val_obj, epoch)
                    if self._trial.should_prune():
                        raise optuna.exceptions.TrialPruned()

            # Early stopping
            if self.early_stopping_enabled and val_metrics:
                es_val = val_metrics.get(self.es_monitor, None)
                if es_val is not None:
                    improved = (
                        es_val < self.es_best - self.es_min_delta
                        if self.es_mode == "min"
                        else es_val > self.es_best + self.es_min_delta
                    )
                    if improved:
                        self.es_best = es_val
                        self.es_counter = 0
                    else:
                        self.es_counter += 1
                        if self.is_main:
                            console.print(
                                f"[yellow]⏳ Early stopping: {self.es_counter}/{self.es_patience} "
                                f"epochs without improvement "
                                f"({self.es_monitor}={es_val:.6f}, best={self.es_best:.6f})[/yellow]"
                            )
                        if self.es_counter >= self.es_patience:
                            if self.is_main:
                                console.print(Rule(
                                    f"[bold red]🛑 Early Stopping at epoch {epoch + 1} "
                                    f"| best {self.es_monitor}={self.es_best:.6f}[/bold red]"
                                ))
                            stopped_early = True
                            break

        if self.is_main:
            elapsed = time.time() - self._train_start_time
            if not stopped_early:
                console.print(Rule(
                    f"[bold green]✅ Training complete — {total_epochs} epochs in "
                    f"{elapsed / 60:.1f}min | best={self.best_metric:.6f}[/bold green]"
                ))
            if self.tb_writer is not None:
                self.tb_writer.close()
            if self.wandb_run is not None:
                self.wandb_run.finish()

        return self.best_metric

    def _train_epoch(self, epoch: int, total_epochs: int) -> dict[str, float]:
        """Runs a single training epoch with Rich progress bar.

        Args:
            epoch: Current epoch number (0-indexed).
            total_epochs: Total number of training epochs.

        Returns:
            Dictionary of averaged training metrics.
        """
        self.model.train()
        accum_steps = self.train_cfg.accumulation_steps
        log_every = self.train_cfg.logging.log_every
        grad_clip = self.train_cfg.get("grad_clip_norm", 1.0)

        running_losses: dict[str, float] = {}
        task_loss_sums: dict[int, float] = {}
        task_loss_counts: dict[int, int] = {}
        num_batches = 0
        self.optimizer.zero_grad(set_to_none=self.zero_grad_set_to_none)

        progress = self._make_progress(disable=not self.is_main)
        task_id_prog = progress.add_task(
            "",
            total=len(self.train_loader),
            epoch=f"{epoch + 1}/{total_epochs}",
            rate="0.00 it/s",
            sps="0.0 img/s",
            mem=self._memory_status(),
            loss="loss=?.????",
            lr="lr=?.?",
            eta="??:??:??",
        )

        mem_status = self._memory_status()
        with progress:
            for batch_idx, batch in enumerate(self.train_loader):
                degraded = self._to_device_image(batch["degraded"])
                clean = self._to_device_image(batch["clean"])
                task_id = batch["task_id"]
                if isinstance(task_id, Tensor):
                    task_id = task_id.to(self.device, non_blocking=True)
                else:
                    task_id = torch.tensor(task_id, device=self.device)

                b = clean.shape[0]
                t = torch.randint(
                    0, self.schedule.num_timesteps, (b,), device=self.device
                )
                noise = torch.randn_like(clean)
                x_t = self.forward_diffusion.q_sample(clean, t, noise)

                with torch.amp.autocast(
                    device_type=self.device.type,
                    enabled=self.train_cfg.mixed_precision,
                ):
                    model_output = self._forward_model(x_t, t, degraded, task_id)

                    # Handle both dict output (new UNet) and tensor output (legacy)
                    if isinstance(model_output, dict):
                        predicted_noise = model_output["noise_pred"]
                        confidence_pred = model_output.get("confidence")
                    else:
                        predicted_noise = model_output
                        confidence_pred = None

                    # Image-domain x_0_hat for frequency / perceptual losses.
                    # Applying those losses on (eps_pred, eps) is meaningless —
                    # Gaussian noise has no spatial/perceptual structure.
                    # Clamp to [-1, 1] (the data value range): at large t,
                    # sqrt(alpha_bar) → 0 so unclamped x0_pred can blow up and
                    # overflow fp16 / send VGG out-of-range. Hard clamp gives a
                    # straight-through gradient inside the range.
                    x0_pred = self.reverse_diff_train.predict_x0_from_noise(
                        x_t, t, predicted_noise
                    ).clamp(-1.0, 1.0)

                    loss_dict = self.criterion(
                        predicted_noise, noise,
                        confidence_pred=confidence_pred,
                        current_sample=x_t,
                        x0_pred=x0_pred,
                        x0_target=clean,
                    )
                    loss = loss_dict["total"] / accum_steps

                # Check for NaN/Inf losses before proceeding
                if not torch.isfinite(loss_dict["total"]):
                    logger.warning(
                        "Non-finite loss detected at step %d (task=%s). Skipping batch.",
                        self.global_step,
                        self.task_names.get(int(task_id[0].item()), "unknown") if len(task_id) > 0 else "unknown"
                    )
                    self.optimizer.zero_grad(set_to_none=True)
                    continue

                batch_total_loss = float(loss_dict["total"].detach().item())
                unique_task_ids, task_counts = torch.unique(task_id.detach(), return_counts=True)
                for task_idx, task_count in zip(unique_task_ids, task_counts):
                    tid = int(task_idx.item())
                    frac = float(task_count.item()) / float(max(1, b))
                    task_loss_sums[tid] = task_loss_sums.get(tid, 0.0) + batch_total_loss * frac
                    task_loss_counts[tid] = task_loss_counts.get(tid, 0) + 1

                self.scaler.scale(loss).backward()

                if (batch_idx + 1) % accum_steps == 0:
                    self.scaler.unscale_(self.optimizer)
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self._unwrapped_model.parameters(), grad_clip
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=self.zero_grad_set_to_none)
                    self.scheduler.step()
                    self.global_step += 1

                    if self.ema is not None:
                        self.ema.update(self._unwrapped_model)

                for key, val in loss_dict.items():
                    running_losses[key] = running_losses.get(key, 0.0) + val.item()
                num_batches += 1

                # Always update progress (disable=True on non-main rank is a no-op)
                avg_loss = running_losses.get("total", 0.0) / num_batches
                current_lr = self.optimizer.param_groups[0]["lr"]

                # Calculate ETA
                elapsed_time = time.time() - self._train_start_time
                batches_per_sec = num_batches / (elapsed_time + 1e-9)
                remaining_batches = len(self.train_loader) - num_batches
                eta_sec = remaining_batches / (batches_per_sec + 1e-9)
                eta_str = f"{int(eta_sec // 3600)}:{int((eta_sec % 3600) // 60):02d}:{int(eta_sec % 60):02d}"
                if num_batches == 1 or num_batches % 20 == 0:
                    mem_status = self._memory_status()

                progress.update(
                    task_id_prog,
                    advance=1,
                    rate=f"{batches_per_sec:.2f} it/s",
                    sps=f"{(batches_per_sec * b):.1f} img/s",
                    mem=mem_status,
                    loss=f"loss={avg_loss:.4f}",
                    lr=f"lr={current_lr:.2e}",
                    eta=eta_str,
                )

                if self.is_main and (batch_idx + 1) % log_every == 0:
                    if self.wandb_run is not None:
                        self.wandb_run.log({
                            "train/loss_step": avg_loss,
                            "train/lr": current_lr,
                            "global_step": self.global_step,
                        }, step=self.global_step)
                    if self.tb_writer is not None:
                        self.tb_writer.add_scalar("train/loss_step", avg_loss, self.global_step)
                        self.tb_writer.add_scalar("train/lr", current_lr, self.global_step)

        # Flush remaining gradients from incomplete accumulation window
        if num_batches % accum_steps != 0:
            self.scaler.unscale_(self.optimizer)
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self._unwrapped_model.parameters(), grad_clip
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.optimizer.zero_grad(set_to_none=self.zero_grad_set_to_none)
            self.scheduler.step()
            self.global_step += 1
            if self.ema is not None:
                self.ema.update(self._unwrapped_model)

        avg_metrics = {k: v / max(num_batches, 1) for k, v in running_losses.items()}
        self._maybe_update_task_sampling(epoch, task_loss_sums, task_loss_counts)
        return self._sync_metrics(avg_metrics)

    @torch.inference_mode()
    def _validate_epoch(self, epoch: int, total_epochs: int) -> dict[str, float]:
        """Runs validation using EMA weights if available.

        Args:
            epoch: Current epoch number.
            total_epochs: Total number of training epochs.

        Returns:
            Dictionary of averaged validation metrics.
        """
        if self.ema is not None:
            self.ema.apply_shadow(self._unwrapped_model)

        self.model.eval()
        running_losses: dict[str, float] = {}
        num_batches = 0

        progress = self._make_progress(disable=not self.is_main)
        task_id_prog = progress.add_task(
            f"[magenta]Val   {epoch + 1}/{total_epochs}",
            total=len(self.val_loader),
            epoch=f"{epoch + 1}/{total_epochs}",
            rate="0.00 it/s",
            sps="0.0 img/s",
            mem=self._memory_status(),
            loss="loss=?",
            lr="val",
            eta="--:--:--",
        )

        val_start_time = time.time()
        val_mem_status = self._memory_status()
        with progress:
            for batch in self.val_loader:
                degraded = self._to_device_image(batch["degraded"])
                clean = self._to_device_image(batch["clean"])
                task_id = batch["task_id"]
                if isinstance(task_id, Tensor):
                    task_id = task_id.to(self.device, non_blocking=True)
                else:
                    task_id = torch.tensor(task_id, device=self.device)

                b = clean.shape[0]
                t = torch.randint(
                    0, self.schedule.num_timesteps, (b,), device=self.device
                )
                noise = torch.randn_like(clean)
                x_t = self.forward_diffusion.q_sample(clean, t, noise)

                with torch.amp.autocast(
                    device_type=self.device.type,
                    enabled=self.train_cfg.mixed_precision,
                ):
                    model_output = self._forward_model(x_t, t, degraded, task_id)

                    if isinstance(model_output, dict):
                        predicted_noise = model_output["noise_pred"]
                    else:
                        predicted_noise = model_output

                    x0_pred = self.reverse_diff_train.predict_x0_from_noise(
                        x_t, t, predicted_noise
                    ).clamp(-1.0, 1.0)

                    loss_dict = self.criterion(
                        predicted_noise, noise,
                        x0_pred=x0_pred,
                        x0_target=clean,
                    )

                for key, val in loss_dict.items():
                    running_losses[key] = running_losses.get(key, 0.0) + val.item()
                num_batches += 1

                avg_loss = running_losses.get("total", 0.0) / num_batches
                elapsed_time = time.time() - val_start_time
                batches_per_sec = num_batches / (elapsed_time + 1e-9)
                remaining_batches = len(self.val_loader) - num_batches
                eta_sec = remaining_batches / (batches_per_sec + 1e-9)
                eta_str = f"{int(eta_sec // 3600)}:{int((eta_sec % 3600) // 60):02d}:{int(eta_sec % 60):02d}"
                if num_batches == 1 or num_batches % 20 == 0:
                    val_mem_status = self._memory_status()
                progress.update(
                    task_id_prog,
                    advance=1,
                    rate=f"{batches_per_sec:.2f} it/s",
                    sps=f"{(batches_per_sec * b):.1f} img/s",
                    mem=val_mem_status,
                    loss=f"loss={avg_loss:.4f}",
                    eta=eta_str,
                )

        if self.ema is not None:
            self.ema.restore(self._unwrapped_model)

        avg_metrics = {
            f"val_{k}": v / max(num_batches, 1) for k, v in running_losses.items()
        }
        return self._sync_metrics(avg_metrics)

    @torch.inference_mode()
    def _eval_image_quality(self, max_batches: int = 4, ddim_steps: int = 20) -> dict[str, float]:
        """Compute PSNR and SSIM via fast DDIM sampling on a val subset.

        Uses configurable DDIM steps on at most ``max_batches`` val batches.
        Images are normalized to [0, 1] before computing metrics so results
        match paper benchmarks.

        Returns:
            Dict with keys ``"val_psnr"`` and ``"val_ssim"``.
        """
        from diffusion.reverse_process import ReverseDiffusion
        from evaluation.metrics import psnr_batch, ssim_batch, to_01

        if self.ema is not None:
            self.ema.apply_shadow(self._unwrapped_model)

        self.model.eval()
        reverse_diff = ReverseDiffusion(self.schedule, self.config)

        vr = self.config.data.get("value_range", [-1.0, 1.0])
        vmin, vmax = float(vr[0]), float(vr[1])

        all_psnr: list[float] = []
        all_ssim: list[float] = []

        for i, batch in enumerate(self.val_loader):
            if i >= max_batches:
                break
            degraded = self._to_device_image(batch["degraded"])
            clean = self._to_device_image(batch["clean"])
            task_id  = batch["task_id"]
            if isinstance(task_id, Tensor):
                task_id = task_id.to(self.device)
            else:
                task_id = torch.tensor(task_id, device=self.device)

            restored = reverse_diff.ddim_sample(
                self.model, clean.shape, degraded,
                task_id=task_id, steps=ddim_steps, progress=False,
            )
            restored = torch.clamp(restored, vmin, vmax)

            # Normalize to [0,1] for standard metric reporting
            r01 = to_01(restored, vmin, vmax)
            c01 = to_01(clean,    vmin, vmax)

            all_psnr.extend(psnr_batch(r01, c01, data_range=1.0).cpu().tolist())
            all_ssim.extend(ssim_batch(r01, c01, data_range=1.0).cpu().tolist())

        if self.ema is not None:
            self.ema.restore(self._unwrapped_model)

        result = {}
        if all_psnr:
            result["val_psnr"] = sum(all_psnr) / len(all_psnr)
            result["val_ssim"] = sum(all_ssim) / len(all_ssim)
            if self.is_main:
                console.print(
                    f"[cyan]  📊 Image Quality (DDIM-{ddim_steps}): "
                    f"PSNR={result['val_psnr']:.2f} dB  "
                    f"SSIM={result['val_ssim']:.4f}[/cyan]"
                )
        return result

    def _log_metrics(
        self,
        epoch: int,
        train_metrics: dict[str, float],
        val_metrics: dict[str, float],
    ) -> None:
        """Logs metrics to WandB and TensorBoard (main process only)."""
        log_dict: dict[str, float] = {f"train/{k}": v for k, v in train_metrics.items()}
        log_dict.update(val_metrics)
        log_dict["epoch"] = epoch + 1
        log_dict["global_step"] = self.global_step
        log_dict["lr"] = self.optimizer.param_groups[0]["lr"]

        if self.wandb_run is not None:
            self.wandb_run.log(log_dict, step=self.global_step)

        if self.tb_writer is not None:
            for k, v in train_metrics.items():
                self.tb_writer.add_scalar(f"train/{k}", v, epoch + 1)
            for k, v in val_metrics.items():
                self.tb_writer.add_scalar(k, v, epoch + 1)
            self.tb_writer.add_scalar("lr", log_dict["lr"], epoch + 1)

    def _build_checkpoint_state(self, epoch: int, metrics: dict[str, float]) -> dict:
        """Build shared checkpoint payload."""
        model_state = self._normalize_checkpoint_param_keys(self._eager_model.state_dict())
        state = {
            "epoch": epoch + 1,
            "global_step": self.global_step,
            "model_state_dict": model_state,
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_metric": self.best_metric,
            "metrics": metrics,
            "config": OmegaConf.to_container(self.config, resolve=True),
            "es_counter": self.es_counter,
            "es_best": self.es_best,
            "wandb_run_id": self.wandb_run_id,
        }
        if self.ema is not None:
            state["ema_state_dict"] = self._normalize_ema_state_dict(self.ema.state_dict())
        return state

    def _save_latest_checkpoint(self, epoch: int, metrics: dict[str, float]) -> None:
        """Save rolling latest checkpoint for crash-safe resume."""
        state = self._build_checkpoint_state(epoch, metrics)
        latest_path = self.checkpoint_dir / "latest.pt"
        tmp_path = self.checkpoint_dir / "latest.pt.tmp"
        torch.save(state, tmp_path)
        tmp_path.replace(latest_path)

    def _save_best_checkpoint(self, epoch: int, metrics: dict[str, float]) -> None:
        """Saves best checkpoint (overwrites previous best)."""
        state = self._build_checkpoint_state(epoch, metrics)

        best_path = self.checkpoint_dir / "best.pt"
        # Save atomically: write to tmp then rename to avoid corruption
        tmp_path = self.checkpoint_dir / "best.pt.tmp"
        torch.save(state, tmp_path)
        tmp_path.replace(best_path)

        monitor = self.train_cfg.checkpoint.monitor
        console.print(
            f"[bold green]💾 Best checkpoint saved[/bold green]  "
            f"epoch={epoch + 1}  {monitor}={self.best_metric:.6f}  → {best_path}"
        )

    def resume_from_checkpoint(self, checkpoint_path: str) -> None:
        """Resumes training from a saved checkpoint.

        Args:
            checkpoint_path: Path to the ``.pt`` checkpoint file.
        """
        # Barrier before loading to ensure all ranks are ready
        if self.is_distributed:
            dist.barrier()

        state = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        model_state = self._normalize_checkpoint_param_keys(state["model_state_dict"])
        self._unwrapped_model.load_state_dict(model_state)
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.scaler.load_state_dict(state["scaler_state_dict"])
        self.start_epoch = state["epoch"]
        self.global_step = state["global_step"]
        self.best_metric = state.get("best_metric", self.best_metric)
        self.es_counter = state.get("es_counter", 0)
        self.es_best = state.get("es_best", self.es_best)

        ckpt_wandb_run_id = state.get("wandb_run_id")
        if isinstance(ckpt_wandb_run_id, str) and ckpt_wandb_run_id.strip():
            ckpt_wandb_run_id = ckpt_wandb_run_id.strip()
            self.wandb_run_id = ckpt_wandb_run_id
            os.environ["WANDB_RUN_ID"] = ckpt_wandb_run_id
            self._write_wandb_run_id(ckpt_wandb_run_id)

            if self.wandb_run is not None and self.wandb_run.id != ckpt_wandb_run_id:
                logger.warning(
                    "WandB run-id mismatch: active=%s checkpoint=%s. "
                    "Future runs will follow checkpoint run id.",
                    self.wandb_run.id,
                    ckpt_wandb_run_id,
                )

        if self.ema is not None and "ema_state_dict" in state:
            self.ema.load_state_dict(self._normalize_ema_state_dict(state["ema_state_dict"]))

        # Barrier after loading to ensure all ranks loaded successfully
        if self.is_distributed:
            dist.barrier()

        if self.is_main:
            console.print(
                f"[bold yellow]Resumed from epoch {self.start_epoch}[/bold yellow]"
            )

"""
taskcond_diffusion.training.trainer
======================================
Main Trainer for task-conditioned diffusion restoration.

Handles:
- Single-GPU and multi-GPU (DDP) training
- Mixed-precision via ``torch.amp`` (fp16 / bf16)
- EMA weight tracking
- Cosine warmup LR scheduling
- Early stopping on validation loss
- Best-model checkpoint saving
- WandB logging (optional — enabled via ``cfg.use_wandb=True``)
- Rich progress display (professional terminal UI)

Training objective
------------------
At each step::

    t     ~ Uniform{0, …, T-1}
    noise ~ N(0, I)
    x_t   = q_sample(target, t, noise)           # noisy target
    input = cat([condition, x_t], dim=1)         # 6-channel UNet input
    pred  = model(input, t, task_id=task_id)     # noise prediction
    loss  = loss_fn(pred, noise)

References
----------
- Palette (Saharia et al., SIGGRAPH 2022). arXiv:2111.05826
- DDPM (Ho et al., NeurIPS 2020). arXiv:2006.11239
- Improved DDPM (Nichol & Dhariwal, ICML 2021). arXiv:2102.09672

Public API::

    from taskcond_diffusion.training.trainer import Trainer
"""

from __future__ import annotations

import logging
import math
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from omegaconf import DictConfig
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from taskcond_diffusion.training.ema import EMAModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Rich helpers (graceful fallback when rich is not installed)
# ---------------------------------------------------------------------------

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
    from rich.text import Text
    _RICH = True
except ImportError:
    _RICH = False

_console: Any = Console(highlight=False, force_terminal=True) if _RICH else None


def _rich_print(msg: str) -> None:
    if _RICH and _console is not None:
        _console.print(msg)
    else:
        print(msg)


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class Trainer:
    """Task-conditioned diffusion training loop.

    Parameters
    ----------
    cfg : DictConfig
        Training config node. Expected keys:

        - ``max_steps``          : int  (default 100 000)
        - ``grad_clip``          : float (default 1.0; 0 = disabled)
        - ``log_every``          : int  (default 50)
        - ``save_every``         : int  (default 5 000)
        - ``val_every``          : int  (default 1 000)
        - ``output_dir``         : str  (default ``"results"``)
        - ``use_wandb``          : bool (default False)
        - ``amp``                : bool (default True)
        - ``ema_decay``          : float (default 0.9999)
        - ``resume``             : str | None
        - ``early_stopping``     : bool (default False)
        - ``patience``           : int  (default 30; validation checks)
        - ``save_top_k``         : int  (default 5)

    model, diffusion, loss_fn, optimizer, train_loader : standard components.
    val_loader   : optional validation DataLoader.
    scheduler    : optional LR scheduler (stepped each training step).
    ema          : optional pre-built EMAModel (else auto-created from ema_decay).
    """

    def __init__(
        self,
        cfg: DictConfig,
        model: nn.Module,
        diffusion: Any,
        loss_fn: nn.Module,
        optimizer: Optimizer,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        scheduler: LambdaLR | None = None,
        ema: EMAModel | None = None,
    ) -> None:
        self.cfg          = cfg
        self.model        = model
        self.diffusion    = diffusion
        self.loss_fn      = loss_fn
        self.optimizer    = optimizer
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.scheduler    = scheduler

        # ── Hyper-parameters ──────────────────────────────────────────
        self.max_steps:  int   = int(cfg.get("max_steps",   100_000))
        self.grad_clip:  float = float(cfg.get("grad_clip", 1.0))
        self.log_every:  int   = int(cfg.get("log_every",   50))
        self.save_every: int   = int(cfg.get("save_every",  5_000))
        self.val_every:  int   = int(cfg.get("val_every",   1_000))
        self.output_dir: Path  = Path(str(cfg.get("output_dir", "results")))
        self.use_wandb:     bool       = bool(cfg.get("use_wandb",  False))
        self.wandb_project: str        = str(cfg.get("wandb_project", "task-cond-diffusion"))
        self.wandb_run_name: str | None = cfg.get("wandb_run_name", None)
        self.amp_dtype:  str   = str(cfg.get("amp_dtype", "bf16"))
        self.use_amp:    bool  = self.amp_dtype != "no"
        self.ema_decay:  float = float(cfg.get("ema_decay", 0.9999))
        self.resume_path: str | None = cfg.get("resume", None)
        self.grad_accum_steps: int = int(cfg.get("grad_accum_steps", 1))

        # ── Early stopping ────────────────────────────────────────────
        self.early_stopping: bool = bool(cfg.get("early_stopping", False))
        self.patience:       int  = int(cfg.get("patience", 30))
        self.save_top_k:     int  = int(cfg.get("save_top_k", 5))
        self._best_val_loss: float = math.inf
        self._patience_counter: int = 0
        self._top_k_checkpoints: list[tuple[float, Path]] = []  # (val_loss, path)

        # ── Device ────────────────────────────────────────────────────
        self.device = next(model.parameters()).device

        # ── EMA ───────────────────────────────────────────────────────
        if ema is not None:
            self.ema: EMAModel | None = ema
        elif self.ema_decay > 0.0:
            self.ema = EMAModel(model, decay=self.ema_decay)
        else:
            self.ema = None

        # ── Mixed precision ───────────────────────────────────────────
        self.scaler: Any = None
        self._autocast_dtype: torch.dtype | None = None
        if self.use_amp and self.device.type == "cuda":
            if self.amp_dtype == "bf16":
                self._autocast_dtype = torch.bfloat16
                # bf16 has fp32-range exponents — no GradScaler needed
            else:
                self._autocast_dtype = torch.float16
                try:
                    self.scaler = torch.amp.GradScaler("cuda")
                except TypeError:
                    self.scaler = torch.cuda.amp.GradScaler()  # type: ignore[attr-defined]

        # ── WandB (optional) ──────────────────────────────────────────
        self._wandb = None
        if self.use_wandb:
            try:
                import wandb  # type: ignore
                self._wandb = wandb
            except ImportError:
                logger.warning("use_wandb=True but 'wandb' not installed. Disabling.")
                self.use_wandb = False

        # ── State ─────────────────────────────────────────────────────
        self.global_step: int = 0
        self._accum_count: int = 0
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full training loop up to ``max_steps`` (or early stop)."""
        if self.resume_path:
            self._load_checkpoint(self.resume_path)

        # ── WandB init ────────────────────────────────────────────────
        if self.use_wandb and self._wandb is not None:
            self._wandb.init(
                project  = self.wandb_project,
                name     = self.wandb_run_name,
                resume   = "allow",
                config   = {
                    "max_steps":      self.max_steps,
                    "ema_decay":      self.ema_decay,
                    "early_stopping": self.early_stopping,
                    "patience":       self.patience,
                    "grad_clip":      self.grad_clip,
                },
            )

        self.model.train()
        data_iter   = iter(self.train_loader)
        stop_early  = False

        if _RICH:
            self._print_startup_banner()

        progress = self._make_progress()

        with progress:
            task_id = (
                progress.add_task(
                    "[cyan]Training",
                    total=self.max_steps,
                    completed=self.global_step,
                )
                if _RICH else None
            )

            while self.global_step < self.max_steps and not stop_early:
                # ── fetch next batch (cycle dataloader) ───────────────
                try:
                    batch = next(data_iter)
                except StopIteration:
                    data_iter = iter(self.train_loader)
                    batch     = next(data_iter)

                metrics          = self._train_step(batch)
                self.global_step += 1

                # ── progress bar update ───────────────────────────────
                if _RICH and task_id is not None:
                    progress.update(
                        task_id,
                        advance=1,
                        description=(
                            f"[cyan]Step {self.global_step:>7d}  "
                            f"[bold white]loss=[yellow]{metrics['loss']:.4f}[/yellow]  "
                            f"lr=[green]{metrics['lr']:.2e}[/green]"
                        ),
                    )
                else:
                    if self.global_step % self.log_every == 0:
                        print(
                            f"[step {self.global_step}]"
                            f" loss={metrics['loss']:.4f}"
                            f" lr={metrics['lr']:.2e}"
                        )

                # ── structured log (every log_every steps) ────────────
                if self.global_step % self.log_every == 0:
                    self._log(metrics, self.global_step)

                # ── validation ────────────────────────────────────────
                if (
                    self.val_loader is not None
                    and self.global_step % self.val_every == 0
                ):
                    val_metrics  = self._validate()
                    self._log(val_metrics, self.global_step, prefix="val")
                    val_loss     = val_metrics["loss"]

                    # best-model checkpoint
                    if val_loss < self._best_val_loss:
                        self._best_val_loss = val_loss
                        self._patience_counter = 0
                        self._save_best_checkpoint()
                        if _RICH:
                            _rich_print(
                                f"[bold green]  New best val loss: {val_loss:.5f}  "
                                f"(step {self.global_step})[/bold green]"
                            )
                    else:
                        self._patience_counter += 1
                        if _RICH:
                            _rich_print(
                                f"[dim]  val loss {val_loss:.5f}  "
                                f"patience {self._patience_counter}/{self.patience}[/dim]"
                            )

                    # top-k checkpoint management
                    self._maybe_save_top_k(val_loss, self.global_step)

                    # early stopping check
                    if (
                        self.early_stopping
                        and self._patience_counter >= self.patience
                    ):
                        if _RICH:
                            _rich_print(
                                f"[bold red]Early stopping triggered after "
                                f"{self._patience_counter} val checks without "
                                f"improvement.[/bold red]"
                            )
                        else:
                            logger.info(
                                "Early stopping triggered at step %d", self.global_step
                            )
                        stop_early = True

                # ── periodic checkpoint ───────────────────────────────
                if self.global_step % self.save_every == 0:
                    self._save_checkpoint(self.global_step)

        # ── final checkpoint ──────────────────────────────────────────
        self._save_checkpoint(self.global_step)
        if _RICH:
            self._print_final_summary(stop_early)
        if self.use_wandb and self._wandb is not None:
            self._wandb.finish()

    # ------------------------------------------------------------------
    # Single training step
    # ------------------------------------------------------------------

    def _train_step(self, batch: dict[str, Any]) -> dict[str, float]:
        """Run one forward-backward-update step (with optional gradient accumulation)."""
        condition = batch["input"].to(self.device,  non_blocking=True)
        target    = batch["target"].to(self.device, non_blocking=True)
        task_id   = batch["task_id"].to(self.device, non_blocking=True)

        B     = target.shape[0]
        t     = torch.randint(0, self.diffusion.num_timesteps, (B,), device=self.device)
        noise = torch.randn_like(target)
        x_t   = self.diffusion.q_sample(x_start=target, t=t, noise=noise)

        # Channel-concatenate degraded image + noisy target → 6-ch input
        x_input = torch.cat([condition, x_t], dim=1)

        # Determine if we should step the optimizer on this micro-step
        is_accum_step = (self.global_step + 1) % self.grad_accum_steps != 0
        if self._accum_count == 0:
            self.optimizer.zero_grad(set_to_none=True)

        # ── Forward / backward ────────────────────────────────────────
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=self._autocast_dtype)
            if self.use_amp and self._autocast_dtype is not None
            else _null_context()
        )
        with amp_ctx:
            pred = self.model(x_input, t, task_id=task_id)
            loss = self.loss_fn(pred, noise)
            if self.grad_accum_steps > 1:
                loss = loss / self.grad_accum_steps

        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        self._accum_count += 1

        # ── Optimizer step (only after accumulation is complete) ──────
        if self._accum_count >= self.grad_accum_steps:
            if self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                if self.grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if self.grad_clip > 0.0:
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                self.optimizer.step()

            if self.scheduler is not None:
                self.scheduler.step()
            if self.ema is not None:
                self.ema.update(self.model)
            self._accum_count = 0

        lr = self.optimizer.param_groups[0]["lr"]
        return {"loss": loss.item() * self.grad_accum_steps, "lr": lr}

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _validate(self) -> dict[str, float]:
        """Run one pass over val_loader, return average loss."""
        self.model.eval()
        total_loss = 0.0
        n_batches  = 0

        ctx_fn = (
            lambda: self.ema.average_parameters(self.model)
            if self.ema is not None
            else lambda: _null_context()
        )

        with ctx_fn():
            for batch in self.val_loader:
                condition = batch["input"].to(self.device,  non_blocking=True)
                target    = batch["target"].to(self.device, non_blocking=True)
                task_id   = batch["task_id"].to(self.device, non_blocking=True)

                B     = target.shape[0]
                t     = torch.randint(0, self.diffusion.num_timesteps, (B,), device=self.device)
                noise = torch.randn_like(target)
                x_t   = self.diffusion.q_sample(x_start=target, t=t, noise=noise)
                x_input = torch.cat([condition, x_t], dim=1)

                pred  = self.model(x_input, t, task_id=task_id)
                loss  = self.loss_fn(pred, noise)
                total_loss += loss.item()
                n_batches  += 1

        self.model.train()
        return {"loss": total_loss / max(1, n_batches)}

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    # How many periodic step_*.pt checkpoints to keep on disk (rolling window).
    # Each full checkpoint is ~3 GB; keeping 2 caps periodic storage at ~6 GB.
    _MAX_PERIODIC_CKPTS: int = 2

    def _save_checkpoint(self, step: int) -> None:
        """Save full training state (model + optimiser + EMA + scheduler).

        Keeps only the last ``_MAX_PERIODIC_CKPTS`` periodic checkpoints on
        disk to prevent filling the drive.
        """
        ckpt_dir  = self.output_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"step_{step:08d}.pt"

        state: dict[str, Any] = {
            "step":            step,
            "model_state":     self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
        }
        if self.ema is not None:
            state["ema_state"] = self.ema.state_dict()
        if self.scheduler is not None:
            state["scheduler_state"] = self.scheduler.state_dict()
        if self.scaler is not None:
            state["scaler_state"] = self.scaler.state_dict()

        torch.save(state, ckpt_path)

        # Rolling window: delete oldest periodic checkpoints beyond the limit
        periodic = sorted(ckpt_dir.glob("step_????????.pt"))
        for old in periodic[: -self._MAX_PERIODIC_CKPTS]:
            try:
                old.unlink()
                logger.info("Removed old checkpoint: %s", old.name)
            except FileNotFoundError:
                pass

        # Keep a "latest" symlink
        latest = ckpt_dir / "latest.pt"
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        try:
            latest.symlink_to(ckpt_path.name)
        except OSError:
            pass

        logger.info("Saved checkpoint: %s", ckpt_path)

    def _save_best_checkpoint(self) -> None:
        """Overwrite ``best_model.pt`` with current EMA (or raw) weights."""
        ckpt_dir = self.output_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_path = ckpt_dir / "best_model.pt"

        state: dict[str, Any] = {
            "step":        self.global_step,
            "val_loss":    self._best_val_loss,
            "model_state": self.model.state_dict(),
        }
        if self.ema is not None:
            state["ema_state"] = self.ema.state_dict()

        torch.save(state, best_path)
        logger.info(
            "Saved best model (val_loss=%.5f): %s", self._best_val_loss, best_path
        )

    def _maybe_save_top_k(self, val_loss: float, step: int) -> None:
        """Keep the top-k checkpoints by validation loss (lowest = best)."""
        if self.save_top_k <= 0:
            return

        ckpt_dir  = self.output_dir / "checkpoints"
        ckpt_path = ckpt_dir / f"topk_step_{step:08d}_loss{val_loss:.5f}.pt"

        state: dict[str, Any] = {
            "step":        step,
            "val_loss":    val_loss,
            "model_state": self.model.state_dict(),
        }
        if self.ema is not None:
            state["ema_state"] = self.ema.state_dict()
        torch.save(state, ckpt_path)

        self._top_k_checkpoints.append((val_loss, ckpt_path))
        # Sort ascending (lower loss = better) and prune extras
        self._top_k_checkpoints.sort(key=lambda x: x[0])
        while len(self._top_k_checkpoints) > self.save_top_k:
            _, remove_path = self._top_k_checkpoints.pop()  # worst (highest loss)
            try:
                remove_path.unlink()
            except FileNotFoundError:
                pass

    def _load_checkpoint(self, path: str | Path) -> None:
        """Load training state from a checkpoint file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        state = torch.load(path, map_location=self.device, weights_only=False)
        self.global_step = int(state.get("step", 0))
        self.model.load_state_dict(state["model_state"])
        self.optimizer.load_state_dict(state["optimizer_state"])

        if self.ema is not None and "ema_state" in state:
            self.ema.load_state_dict(state["ema_state"])
        if self.scheduler is not None and "scheduler_state" in state:
            self.scheduler.load_state_dict(state["scheduler_state"])
        if self.scaler is not None and "scaler_state" in state:
            self.scaler.load_state_dict(state["scaler_state"])

        logger.info("Resumed from checkpoint: %s (step %d)", path, self.global_step)

    # ------------------------------------------------------------------
    # Logging
    # ------------------------------------------------------------------

    def _log(
        self, metrics: dict[str, float], step: int, prefix: str = "train"
    ) -> None:
        """Log metrics to stdout and optionally WandB."""
        tagged = {f"{prefix}/{k}": v for k, v in metrics.items()}
        msg    = "  ".join(f"{k}={v:.5f}" for k, v in tagged.items())
        logger.info("[step %d] %s", step, msg)

        if self.use_wandb and self._wandb is not None:
            self._wandb.log(tagged, step=step)

    # ------------------------------------------------------------------
    # Rich UI helpers
    # ------------------------------------------------------------------

    def _make_progress(self) -> Any:
        """Return a Rich Progress bar (or a no-op context if rich absent)."""
        if not _RICH:
            return _null_context()

        return Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(bar_width=30),
            TaskProgressColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=_console,
            refresh_per_second=4,
            transient=False,
        )

    def _print_startup_banner(self) -> None:
        """Print a Rich panel summarising the training run."""
        table = Table.grid(padding=(0, 2))
        table.add_column(style="bold cyan", justify="right")
        table.add_column(style="white")

        table.add_row("max steps",    f"{self.max_steps:,}")
        table.add_row("device",       str(self.device))
        table.add_row("AMP",          str(self.scaler is not None))
        table.add_row("EMA decay",    str(self.ema_decay) if self.ema else "disabled")
        table.add_row("log every",    f"{self.log_every} steps")
        table.add_row("val every",    f"{self.val_every} steps")
        table.add_row("save every",   f"{self.save_every} steps")
        table.add_row("save top-k",   str(self.save_top_k))
        table.add_row("early stop",   f"{self.early_stopping} (patience={self.patience})")
        table.add_row("output dir",   str(self.output_dir))

        _rich_print(
            Panel(table, title="[bold magenta]TaskCondDiffusion Training[/bold magenta]",
                  border_style="magenta")
        )

    def _print_final_summary(self, stopped_early: bool) -> None:
        """Print final training summary."""
        status = (
            "[bold red]early stopping[/bold red]"
            if stopped_early
            else "[bold green]completed[/bold green]"
        )
        _rich_print(
            f"\n[bold]Training {status}[/bold]  "
            f"steps={self.global_step:,}  "
            f"best_val_loss={self._best_val_loss:.5f}"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@contextmanager
def _null_context():
    yield

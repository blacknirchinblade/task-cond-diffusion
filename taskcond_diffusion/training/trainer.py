"""
taskcond_diffusion.training.trainer
======================================
Main Trainer for task-conditioned diffusion restoration.

Handles:
- Single-GPU and multi-GPU (DDP) training
- Mixed-precision via ``torch.cuda.amp``
- EMA weight tracking
- Cosine warmup LR scheduling
- WandB logging (optional — enabled via ``cfg.training.use_wandb=True``)
- Checkpoint save / resume
- Rich / tqdm progress display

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
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from taskcond_diffusion.training.ema import EMAModel

logger = logging.getLogger(__name__)


class Trainer:
    """Task-conditioned diffusion training loop.

    Parameters
    ----------
    cfg : DictConfig
        Training config node (``training`` section of the main config).
        Expected keys:

        - ``max_steps``   : int  (default 100 000)
        - ``grad_clip``   : float (default 1.0, 0 = disabled)
        - ``log_every``   : int  (default 50)
        - ``save_every``  : int  (default 5 000)
        - ``val_every``   : int  (default 1 000)
        - ``output_dir``  : str  (default ``"outputs"``)
        - ``use_wandb``   : bool (default False)
        - ``amp``         : bool (default True — use mixed precision)
        - ``ema_decay``   : float (default 0.9999)
        - ``resume``      : str | None — path to checkpoint to resume from

    model : nn.Module
        UNet model (``TaskCondUNet``).
    diffusion : object
        ``GaussianDiffusion`` instance with a ``q_sample(x_start, t, noise)``
        method and ``num_timesteps`` attribute.
    loss_fn : nn.Module
        Loss function (e.g. ``CombinedLoss``).
    optimizer : Optimizer
        Configured optimiser.
    train_loader : DataLoader
        Training data loader (all tasks, random sampling).
    val_loader : DataLoader | None
        Optional validation data loader.
    scheduler : LambdaLR | None
        LR scheduler; stepped once per training step.
    ema : EMAModel | None
        Pre-constructed EMA tracker.  If ``None`` and ``cfg.ema_decay > 0``,
        one is created automatically.

    Example
    -------
    >>> trainer = Trainer(cfg.training, model, diffusion, loss_fn,
    ...                   optimizer, train_loader)
    >>> trainer.train()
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
        self.cfg = cfg
        self.model = model
        self.diffusion = diffusion
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.scheduler = scheduler

        # ── Hyper-parameters ──────────────────────────────────────────
        self.max_steps: int     = int(cfg.get("max_steps", 100_000))
        self.grad_clip: float   = float(cfg.get("grad_clip", 1.0))
        self.log_every: int     = int(cfg.get("log_every", 50))
        self.save_every: int    = int(cfg.get("save_every", 5_000))
        self.val_every: int     = int(cfg.get("val_every", 1_000))
        self.output_dir: Path   = Path(str(cfg.get("output_dir", "outputs")))
        self.use_wandb: bool    = bool(cfg.get("use_wandb", False))
        self.use_amp: bool      = bool(cfg.get("amp", True))
        self.ema_decay: float   = float(cfg.get("ema_decay", 0.9999))
        self.resume_path: str | None = cfg.get("resume", None)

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
        self.scaler: torch.cuda.amp.GradScaler | None = None
        if self.use_amp and self.device.type == "cuda":
            self.scaler = torch.cuda.amp.GradScaler()

        # ── WandB (optional) ──────────────────────────────────────────
        self._wandb = None
        if self.use_wandb:
            try:
                import wandb  # type: ignore
                self._wandb = wandb
            except ImportError:
                logger.warning("use_wandb=True but 'wandb' is not installed. Disabling.")
                self.use_wandb = False

        # ── Progress display ──────────────────────────────────────────
        try:
            from tqdm import tqdm  # type: ignore
            self._tqdm = tqdm
        except ImportError:
            self._tqdm = None

        # ── State ─────────────────────────────────────────────────────
        self.global_step: int = 0
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        """Run the full training loop up to ``max_steps``."""
        if self.resume_path:
            self._load_checkpoint(self.resume_path)

        self.model.train()
        data_iter = iter(self.train_loader)

        pbar = (
            self._tqdm(total=self.max_steps, initial=self.global_step, desc="Training")
            if self._tqdm is not None
            else None
        )

        while self.global_step < self.max_steps:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(self.train_loader)
                batch = next(data_iter)

            metrics = self._train_step(batch)
            self.global_step += 1

            if pbar is not None:
                pbar.update(1)
                pbar.set_postfix(loss=f"{metrics['loss']:.4f}")

            if self.global_step % self.log_every == 0:
                self._log(metrics, self.global_step)

            if self.val_loader is not None and self.global_step % self.val_every == 0:
                val_metrics = self._validate()
                self._log(val_metrics, self.global_step, prefix="val")

            if self.global_step % self.save_every == 0:
                self._save_checkpoint(self.global_step)

        # Final checkpoint
        self._save_checkpoint(self.global_step)
        if pbar is not None:
            pbar.close()

    # ------------------------------------------------------------------
    # Single training step
    # ------------------------------------------------------------------

    def _train_step(self, batch: dict[str, Any]) -> dict[str, float]:
        """Run one forward-backward-update step.

        Parameters
        ----------
        batch : dict
            Batch from ``restoration_collate`` with keys
            ``"input"`` (degraded), ``"target"`` (clean),
            ``"task_id"`` (long tensor).

        Returns
        -------
        dict[str, float]
            Metrics dict with at least ``"loss"`` and ``"lr"``.
        """
        condition = batch["input"].to(self.device, non_blocking=True)
        target    = batch["target"].to(self.device, non_blocking=True)
        task_id   = batch["task_id"].to(self.device, non_blocking=True)

        B = target.shape[0]
        t = torch.randint(0, self.diffusion.num_timesteps, (B,), device=self.device)
        noise = torch.randn_like(target)
        x_t = self.diffusion.q_sample(x_start=target, t=t, noise=noise)

        # Channel-concatenate degraded image + noisy target → 6-ch input
        x_input = torch.cat([condition, x_t], dim=1)

        self.optimizer.zero_grad(set_to_none=True)

        if self.scaler is not None:
            with torch.cuda.amp.autocast():
                pred = self.model(x_input, t, task_id=task_id)
                loss = self.loss_fn(pred, noise)
            self.scaler.scale(loss).backward()
            if self.grad_clip > 0.0:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            pred = self.model(x_input, t, task_id=task_id)
            loss = self.loss_fn(pred, noise)
            loss.backward()
            if self.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()

        if self.scheduler is not None:
            self.scheduler.step()

        if self.ema is not None:
            self.ema.update(self.model)

        lr = self.optimizer.param_groups[0]["lr"]
        return {"loss": loss.item(), "lr": lr}

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _validate(self) -> dict[str, float]:
        """Run one epoch of validation and return average loss."""
        self.model.eval()
        total_loss = 0.0
        n_batches = 0

        eval_fn = (
            lambda: self.ema.average_parameters(self.model)
            if self.ema is not None
            else _null_context()
        )

        with eval_fn():
            for batch in self.val_loader:
                condition = batch["input"].to(self.device, non_blocking=True)
                target    = batch["target"].to(self.device, non_blocking=True)
                task_id   = batch["task_id"].to(self.device, non_blocking=True)

                B = target.shape[0]
                t = torch.randint(0, self.diffusion.num_timesteps, (B,), device=self.device)
                noise = torch.randn_like(target)
                x_t = self.diffusion.q_sample(x_start=target, t=t, noise=noise)
                x_input = torch.cat([condition, x_t], dim=1)

                pred = self.model(x_input, t, task_id=task_id)
                loss = self.loss_fn(pred, noise)
                total_loss += loss.item()
                n_batches += 1

        self.model.train()
        avg_loss = total_loss / max(1, n_batches)
        return {"loss": avg_loss}

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def _save_checkpoint(self, step: int) -> None:
        """Save model, optimiser, EMA, and scheduler state to disk."""
        ckpt_dir = self.output_dir / "checkpoints"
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

        # Keep a "latest" symlink for easy resumption
        latest = ckpt_dir / "latest.pt"
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        try:
            latest.symlink_to(ckpt_path.name)
        except OSError:
            pass  # symlinks may not be supported on all filesystems

        logger.info("Saved checkpoint: %s", ckpt_path)

    def _load_checkpoint(self, path: str | Path) -> None:
        """Load training state from a checkpoint file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        state = torch.load(path, map_location=self.device)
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
        msg = "  ".join(f"{k}={v:.5f}" for k, v in tagged.items())
        logger.info("[step %d] %s", step, msg)

        if self.use_wandb and self._wandb is not None:
            self._wandb.log(tagged, step=step)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

from contextlib import contextmanager


@contextmanager
def _null_context():
    yield

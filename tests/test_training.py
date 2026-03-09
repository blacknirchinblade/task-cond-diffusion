"""
tests.test_training
====================
Unit tests for taskcond_diffusion.training (Phase 7).

Coverage
--------
- EMAModel         : update, apply_shadow, restore, context manager,
                     state_dict round-trip, decay formula
- WarmupCosineScheduler : LR profile at warmup end, cosine decay, min_lr_ratio
- build_scheduler  : correct class, cfg passthrough, unknown type error
- restoration_collate  : tensor stacking, meta key merging, None padding
- Trainer          : train_step executes, checkpoint save/load, EMA integration
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, TensorDataset

from taskcond_diffusion.training import (
    EMAModel,
    WarmupCosineScheduler,
    build_scheduler,
    restoration_collate,
    Trainer,
)
from taskcond_diffusion.losses import MSELoss


# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------

class _TinyModel(nn.Module):
    """2-layer model for fast testing."""
    def __init__(self, in_ch=6, out_ch=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, out_ch, 3, padding=1),
        )
    def forward(self, x, t, task_id=None, text_embed=None):
        return self.conv(x)


class _MockDiffusion:
    """Minimal GaussianDiffusion stub for trainer tests."""
    num_timesteps = 100

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        return x_start + 0.01 * noise   # trivial noising


def _make_batch(B=2, C=3, H=16, W=16):
    return {
        "input":   torch.randn(B, C, H, W),
        "target":  torch.randn(B, C, H, W),
        "task_id": torch.zeros(B, dtype=torch.long),
        "meta":    {},
    }


def _make_loader(n=4, B=2, C=3, H=16, W=16):
    """DataLoader that yields restoration-style dicts."""
    inputs  = torch.randn(n, C, H, W)
    targets = torch.randn(n, C, H, W)
    ids     = torch.zeros(n, dtype=torch.long)

    class _DS(torch.utils.data.Dataset):
        def __len__(self): return n
        def __getitem__(self, i):
            return {"degraded": inputs[i], "clean": targets[i],
                    "task_id": ids[i].item(), "meta": {}}

    return DataLoader(_DS(), batch_size=B, collate_fn=restoration_collate)


# ===========================================================================
# EMAModel
# ===========================================================================

class TestEMAModel:
    def _model_and_ema(self, decay=0.9):
        model = nn.Linear(4, 2)
        ema   = EMAModel(model, decay=decay)
        return model, ema

    def test_shadow_has_same_keys(self):
        model, ema = self._model_and_ema()
        model_keys = {n for n, p in model.named_parameters() if p.requires_grad}
        assert set(ema.shadow.keys()) == model_keys

    def test_update_moves_shadow_toward_params(self):
        torch.manual_seed(0)
        model, ema = self._model_and_ema(decay=0.0)  # zero decay → copy
        # Modify model weights
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(5.0)
        ema.update(model)
        for v in ema.shadow.values():
            assert torch.allclose(v, torch.tensor(5.0))

    def test_decay_formula(self):
        """After one update with decay=d, shadow = d*old + (1-d)*new."""
        torch.manual_seed(0)
        model = nn.Linear(2, 1, bias=False)
        # Set model and initial shadow to known values
        with torch.no_grad():
            model.weight.fill_(0.0)
        ema = EMAModel(model, decay=0.9)
        # Manually set shadow to 1.0
        for k in ema.shadow:
            ema.shadow[k].fill_(1.0)
        # Update model weights to 2.0
        with torch.no_grad():
            model.weight.fill_(2.0)
        ema.update(model)
        # Expected: 0.9 * 1.0 + 0.1 * 2.0 = 1.1
        for v in ema.shadow.values():
            assert torch.allclose(v, torch.full_like(v, 1.1), rtol=1e-4)

    def test_apply_shadow_changes_model(self):
        model, ema = self._model_and_ema()
        # Store original weights; set shadow to all-one
        for k in ema.shadow:
            ema.shadow[k].fill_(1.0)
        ema.apply_shadow(model)
        for p in model.parameters():
            assert torch.allclose(p.data, torch.ones_like(p.data))

    def test_average_parameters_context_restores(self):
        torch.manual_seed(0)
        model, ema = self._model_and_ema()
        # Shadow → all ones
        for k in ema.shadow:
            ema.shadow[k].fill_(1.0)
        orig = {n: p.data.clone() for n, p in model.named_parameters()}

        with ema.average_parameters(model):
            # Inside context: weights should be from shadow (all 1s)
            for p in model.parameters():
                assert torch.allclose(p.data, torch.ones_like(p.data))

        # Outside context: weights should be restored
        for name, p in model.named_parameters():
            assert torch.allclose(p.data, orig[name])

    def test_state_dict_round_trip(self):
        model, ema = self._model_and_ema(decay=0.999)
        ema.update(model)
        state  = ema.state_dict()

        new_ema = EMAModel(model, decay=0.1)
        new_ema.load_state_dict(state)

        assert new_ema.decay == pytest.approx(0.999)
        assert new_ema._step == 1
        for k in ema.shadow:
            assert torch.allclose(ema.shadow[k], new_ema.shadow[k])

    def test_repr(self):
        model, ema = self._model_and_ema()
        assert "EMAModel" in repr(ema)

    def test_update_after_step_copies_directly(self):
        """Before update_after_step, shadow == model params exactly."""
        model = nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(2.0)
        ema = EMAModel(model, decay=0.9, update_after_step=5)
        for _ in range(3):
            ema.update(model)
        for v in ema.shadow.values():
            assert torch.allclose(v, torch.full_like(v, 2.0), rtol=1e-5)


# ===========================================================================
# WarmupCosineScheduler
# ===========================================================================

class TestWarmupCosineScheduler:
    def _optimizer(self, lr=1e-3):
        model = nn.Linear(2, 1)
        return torch.optim.Adam(model.parameters(), lr=lr)

    def test_lr_zero_at_init(self):
        opt   = self._optimizer(lr=1e-3)
        sched = WarmupCosineScheduler(opt, num_warmup_steps=100, num_training_steps=1000)
        # At step 0 (initial state), LR multiplier = 0/100 = 0
        lrs = sched.get_last_lr()
        assert lrs[0] == pytest.approx(0.0, abs=1e-9)

    def test_lr_at_warmup_end_equals_base_lr(self):
        base_lr = 1e-3
        opt     = self._optimizer(lr=base_lr)
        sched   = WarmupCosineScheduler(opt, num_warmup_steps=10, num_training_steps=1000)
        for _ in range(10):
            opt.step()
            sched.step()
        assert opt.param_groups[0]["lr"] == pytest.approx(base_lr, rel=1e-4)

    def test_lr_decreases_after_warmup(self):
        opt   = self._optimizer(lr=1e-3)
        sched = WarmupCosineScheduler(opt, num_warmup_steps=10, num_training_steps=100)
        lrs = []
        for _ in range(100):
            opt.step()
            sched.step()
            lrs.append(opt.param_groups[0]["lr"])
        # LR should decrease after warmup peak
        assert lrs[11] < lrs[10]

    def test_min_lr_ratio_floor(self):
        base_lr = 1e-3
        min_ratio = 0.1
        opt   = self._optimizer(lr=base_lr)
        sched = WarmupCosineScheduler(
            opt,
            num_warmup_steps=0,
            num_training_steps=50,
            min_lr_ratio=min_ratio,
        )
        for _ in range(100):  # step past num_training_steps
            opt.step()
            sched.step()
        final_lr = opt.param_groups[0]["lr"]
        assert final_lr == pytest.approx(base_lr * min_ratio, rel=1e-4)

    def test_cosine_shape_monotone_in_decay_region(self):
        opt   = self._optimizer(lr=1e-3)
        sched = WarmupCosineScheduler(opt, num_warmup_steps=5, num_training_steps=100)
        lrs = []
        for _ in range(100):
            opt.step()
            sched.step()
            lrs.append(opt.param_groups[0]["lr"])
        # Decay region: indices >= 5 should be non-increasing
        decay_lrs = lrs[5:]
        for a, b in zip(decay_lrs, decay_lrs[1:]):
            assert a >= b - 1e-10


# ===========================================================================
# build_scheduler
# ===========================================================================

class TestBuildScheduler:
    def _optimizer(self):
        return torch.optim.Adam(nn.Linear(2, 1).parameters(), lr=1e-3)

    def test_builds_warmup_cosine(self):
        cfg   = OmegaConf.create({"type": "warmup_cosine", "num_training_steps": 1000})
        sched = build_scheduler(self._optimizer(), cfg)
        assert isinstance(sched, WarmupCosineScheduler)

    def test_default_type_is_warmup_cosine(self):
        cfg   = OmegaConf.create({"num_training_steps": 500})
        sched = build_scheduler(self._optimizer(), cfg)
        assert isinstance(sched, WarmupCosineScheduler)

    def test_unknown_type_raises(self):
        cfg = OmegaConf.create({"type": "step_lr"})
        with pytest.raises(ValueError, match="unknown scheduler"):
            build_scheduler(self._optimizer(), cfg)

    def test_cfg_passthrough_warmup_steps(self):
        cfg = OmegaConf.create({
            "type": "warmup_cosine",
            "num_warmup_steps": 500,
            "num_training_steps": 10_000,
        })
        sched = build_scheduler(self._optimizer(), cfg)
        assert sched.num_warmup_steps == 500


# ===========================================================================
# restoration_collate
# ===========================================================================

class TestRestorationCollate:
    def _sample(self, sigma=None, kernel_size=None):
        meta = {}
        if sigma is not None:
            meta["sigma"] = sigma
        if kernel_size is not None:
            meta["kernel_size"] = kernel_size
        return {
            "degraded": torch.randn(3, 16, 16),
            "clean":    torch.randn(3, 16, 16),
            "task_id":  0,
            "meta":     meta,
        }

    def test_stacks_inputs(self):
        batch  = [self._sample(sigma=0.1), self._sample(sigma=0.2)]
        result = restoration_collate(batch)
        assert result["input"].shape  == (2, 3, 16, 16)
        assert result["target"].shape == (2, 3, 16, 16)

    def test_task_id_tensor(self):
        batch  = [self._sample(), self._sample()]
        result = restoration_collate(batch)
        assert result["task_id"].dtype == torch.long
        assert result["task_id"].shape == (2,)

    def test_same_meta_keys_collated(self):
        batch  = [self._sample(sigma=0.1), self._sample(sigma=0.3)]
        result = restoration_collate(batch)
        assert "sigma" in result["meta"]
        assert result["meta"]["sigma"] == [0.1, 0.3]

    def test_missing_meta_keys_padded_with_none(self):
        batch = [
            self._sample(sigma=0.1),
            self._sample(kernel_size=5),
        ]
        result = restoration_collate(batch)
        assert result["meta"]["sigma"][0] == 0.1
        assert result["meta"]["sigma"][1] is None
        assert result["meta"]["kernel_size"][0] is None
        assert result["meta"]["kernel_size"][1] == 5

    def test_empty_meta(self):
        batch  = [self._sample(), self._sample()]
        result = restoration_collate(batch)
        assert result["meta"] == {}

    def test_single_sample_batch(self):
        batch  = [self._sample(sigma=0.1)]
        result = restoration_collate(batch)
        assert result["input"].shape == (1, 3, 16, 16)


# ===========================================================================
# Trainer
# ===========================================================================

class TestTrainer:
    def _make_trainer(self, tmp_path):
        model     = _TinyModel()
        diffusion = _MockDiffusion()
        loss_fn   = MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loader    = _make_loader(n=4, B=2, H=16, W=16)

        cfg = OmegaConf.create({
            "max_steps":   1,
            "grad_clip":   1.0,
            "log_every":   1,
            "save_every":  100,
            "val_every":   100,
            "output_dir":  str(tmp_path),
            "use_wandb":   False,
            "amp":         False,
            "ema_decay":   0.9,
        })
        return Trainer(cfg, model, diffusion, loss_fn, optimizer, loader)

    def test_train_step_returns_loss(self, tmp_path):
        trainer = self._make_trainer(tmp_path)
        batch   = _make_batch(B=2, H=16, W=16)
        metrics = trainer._train_step(batch)
        assert "loss" in metrics
        assert isinstance(metrics["loss"], float)

    def test_train_step_updates_step_count(self, tmp_path):
        trainer = self._make_trainer(tmp_path)
        trainer.train()
        assert trainer.global_step == 1

    def test_ema_created_automatically(self, tmp_path):
        trainer = self._make_trainer(tmp_path)
        assert trainer.ema is not None
        assert isinstance(trainer.ema, EMAModel)

    def test_checkpoint_save_and_load(self, tmp_path):
        trainer = self._make_trainer(tmp_path)
        # Take one train step
        batch = _make_batch(B=2, H=16, W=16)
        trainer._train_step(batch)
        trainer.global_step = 10

        trainer._save_checkpoint(10)
        ckpt_path = tmp_path / "checkpoints" / "step_00000010.pt"
        assert ckpt_path.exists()

        # Load into a fresh trainer
        trainer2 = self._make_trainer(tmp_path)
        trainer2._load_checkpoint(ckpt_path)
        assert trainer2.global_step == 10

    def test_missing_checkpoint_raises(self, tmp_path):
        trainer = self._make_trainer(tmp_path)
        with pytest.raises(FileNotFoundError):
            trainer._load_checkpoint(tmp_path / "nonexistent.pt")

    def test_train_loop_runs_without_error(self, tmp_path):
        trainer = self._make_trainer(tmp_path)
        trainer.train()  # max_steps=1

    def test_no_amp_on_cpu(self, tmp_path):
        """AMP should be disabled on CPU even if cfg.amp=True."""
        model     = _TinyModel()
        diffusion = _MockDiffusion()
        loss_fn   = MSELoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loader    = _make_loader(n=2, B=2, H=16, W=16)
        cfg = OmegaConf.create({
            "max_steps": 1, "grad_clip": 0.0, "log_every": 1,
            "save_every": 100, "val_every": 100, "output_dir": str(tmp_path),
            "use_wandb": False, "amp": True, "ema_decay": 0.0,
        })
        trainer = Trainer(cfg, model, diffusion, loss_fn, optimizer, loader)
        # On CPU, scaler should be None regardless of cfg.amp
        assert trainer.scaler is None

    def test_ema_zero_decay_disables_ema(self, tmp_path):
        model     = _TinyModel()
        diffusion = _MockDiffusion()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
        loader    = _make_loader(n=2, B=2, H=16, W=16)
        cfg = OmegaConf.create({
            "max_steps": 1, "grad_clip": 0.0, "log_every": 1,
            "save_every": 100, "val_every": 100, "output_dir": str(tmp_path),
            "use_wandb": False, "amp": False, "ema_decay": 0.0,
        })
        trainer = Trainer(cfg, model, diffusion, MSELoss(), optimizer, loader)
        assert trainer.ema is None

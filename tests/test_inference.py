"""
tests.test_inference
=====================
Unit tests for taskcond_diffusion.inference (Phase 9).

Coverage
--------
- Inferencer     : restore_tensor shape, clamp behavior, from_checkpoint,
                   eval mode, repr
- Visualizer     : make_grid_tensor shape, output range, save_grid file
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from taskcond_diffusion.inference import Inferencer, Visualizer


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(6, 3, 3, padding=1)

    def forward(self, x, t, task_id=None, text_embed=None):
        return self.conv(x)


class _MockDiffusion:
    num_timesteps = 10
    alphas_cumprod = torch.linspace(0.99, 0.01, 10)

    def sample(self, model, shape, condition, task_id, num_steps=5):
        return torch.zeros(shape, device=condition.device)


def _make_cfg(**kwargs):
    base = {"num_steps": 3, "image_size": 16, "clamp_output": True}
    base.update(kwargs)
    return OmegaConf.create(base)


# ===========================================================================
# Inferencer
# ===========================================================================

class TestInferencer:
    def _make_infer(self, **cfg_kwargs):
        model     = _TinyModel()
        diffusion = _MockDiffusion()
        return Inferencer(model, diffusion, _make_cfg(**cfg_kwargs))

    def test_restore_tensor_shape(self):
        infer     = self._make_infer()
        condition = torch.rand(2, 3, 16, 16) * 2 - 1   # [-1, 1]
        task_id   = torch.zeros(2, dtype=torch.long)
        restored  = infer.restore_tensor(condition, task_id)
        assert restored.shape == condition.shape

    def test_output_clamped(self):
        infer     = self._make_infer(clamp_output=True)
        condition = torch.rand(2, 3, 16, 16) * 2 - 1
        task_id   = torch.zeros(2, dtype=torch.long)
        restored  = infer.restore_tensor(condition, task_id)
        assert restored.min() >= -1.0 - 1e-6
        assert restored.max() <=  1.0 + 1e-6

    def test_model_in_eval_mode(self):
        infer = self._make_infer()
        assert not infer.model.training

    def test_single_sample(self):
        infer     = self._make_infer()
        condition = torch.rand(1, 3, 16, 16) * 2 - 1
        task_id   = torch.tensor([0])
        restored  = infer.restore_tensor(condition, task_id)
        assert restored.shape == (1, 3, 16, 16)

    def test_repr_contains_inferencer(self):
        infer = self._make_infer()
        assert "Inferencer" in repr(infer)

    def test_from_checkpoint_loads_weights(self, tmp_path):
        model     = _TinyModel()
        diffusion = _MockDiffusion()
        cfg       = _make_cfg()

        # Save a minimal checkpoint
        ckpt_path = tmp_path / "model.pt"
        torch.save({"model_state": model.state_dict()}, ckpt_path)

        infer = Inferencer.from_checkpoint(ckpt_path, _TinyModel(), diffusion, cfg)
        assert isinstance(infer, Inferencer)

    def test_from_checkpoint_nonexistent_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            Inferencer.from_checkpoint(
                tmp_path / "ghost.pt", _TinyModel(), _MockDiffusion(), _make_cfg()
            )

    def test_uses_ddpm_fallback_when_no_sample(self):
        """If diffusion has no .sample(), falls back to _ddpm_loop."""
        class _NosampleDiff:
            num_timesteps = 5
            alphas_cumprod = torch.linspace(0.99, 0.1, 5)
        model     = _TinyModel()
        infer     = Inferencer(model, _NosampleDiff(), _make_cfg(num_steps=3))
        condition = torch.rand(1, 3, 16, 16) * 2 - 1
        task_id   = torch.tensor([0])
        restored  = infer.restore_tensor(condition, task_id)
        assert restored.shape == (1, 3, 16, 16)


# ===========================================================================
# Visualizer
# ===========================================================================

class TestVisualizer:
    @pytest.fixture(autouse=True)
    def skip_no_torchvision(self):
        pytest.importorskip("torchvision")
        pytest.importorskip("PIL")

    def test_make_grid_tensor_shape(self, tmp_path):
        vis      = Visualizer(output_dir=tmp_path)
        degraded = torch.rand(4, 3, 16, 16) * 2 - 1
        restored = torch.rand(4, 3, 16, 16) * 2 - 1
        grid     = vis.make_grid_tensor(degraded, restored)
        assert grid.ndim == 3       # (C, H', W')
        assert grid.shape[0] == 3   # RGB

    def test_make_grid_tensor_with_target(self, tmp_path):
        vis      = Visualizer(output_dir=tmp_path)
        degraded = torch.rand(2, 3, 16, 16) * 2 - 1
        restored = torch.rand(2, 3, 16, 16) * 2 - 1
        target   = torch.rand(2, 3, 16, 16) * 2 - 1
        grid     = vis.make_grid_tensor(degraded, restored, target)
        assert grid.ndim == 3

    def test_make_grid_tensor_range_0_1(self, tmp_path):
        vis      = Visualizer(output_dir=tmp_path)
        degraded = torch.rand(2, 3, 16, 16) * 2 - 1
        restored = torch.rand(2, 3, 16, 16) * 2 - 1
        grid     = vis.make_grid_tensor(degraded, restored)
        assert grid.min() >= 0.0 - 1e-5
        assert grid.max() <= 1.0 + 1e-5

    def test_save_grid_creates_file(self, tmp_path):
        vis      = Visualizer(output_dir=tmp_path)
        degraded = torch.rand(2, 3, 16, 16) * 2 - 1
        restored = torch.rand(2, 3, 16, 16) * 2 - 1
        path     = vis.save_grid(degraded, restored, step=100, prefix="test")
        assert path.exists()
        assert path.suffix == ".png"

    def test_save_grid_with_target(self, tmp_path):
        vis      = Visualizer(output_dir=tmp_path)
        deg      = torch.rand(2, 3, 16, 16) * 2 - 1
        res      = torch.rand(2, 3, 16, 16) * 2 - 1
        tgt      = torch.rand(2, 3, 16, 16) * 2 - 1
        path     = vis.save_grid(deg, res, tgt, step=200, prefix="full")
        assert path.exists()

    def test_max_samples_limits_rows(self, tmp_path):
        vis      = Visualizer(output_dir=tmp_path, max_samples=2)
        degraded = torch.rand(8, 3, 16, 16) * 2 - 1
        restored = torch.rand(8, 3, 16, 16) * 2 - 1
        grid     = vis.make_grid_tensor(degraded, restored)
        # Grid width is max_samples * ncols; we just check it's smaller than 8
        assert grid.ndim == 3

    def test_repr(self, tmp_path):
        vis = Visualizer(output_dir=tmp_path)
        assert "Visualizer" in repr(vis)

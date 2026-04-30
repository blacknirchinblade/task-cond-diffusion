"""
tests.test_inference
=====================
Unit tests for InferencePipeline.

Run::

    cd TaskCondDiff
    pytest tests/test_inference.py -v
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn
import numpy as np
from omegaconf import OmegaConf
from PIL import Image

from inference import InferencePipeline, create_inference_pipeline


# ─── Fixtures ────────────────────────────────────────────────────────────────

class _TinyModel(nn.Module):
    """Minimal model stub for inference tests."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(6, 3, 3, padding=1)

    def forward(self, x, t, condition, task_id=None):
        # Input has 6 channels (concatenated), output 3
        return self.conv(x)


class _MockReverseDiffusion:
    """Mock diffusion that returns a zero tensor matching the shape."""
    num_timesteps = 10
    config = type("Cfg", (), {"sampling": type("Samp", (), {"method": "ddim"})()})()

    def sample(self, model, shape, condition, task_id=None, method=None):
        return torch.zeros(shape, device=condition.device)


def _make_full_cfg():
    """Create a full config sufficient for InferencePipeline init."""
    return OmegaConf.create({
        "model": {
            "in_channels": 6, "out_channels": 3, "base_channels": 32,
            "channel_multipliers": [1, 2], "num_res_blocks": 1,
            "attention_resolutions": [8], "dropout": 0.0, "num_heads": 4,
            "use_scale_shift_norm": True, "time_embed_dim": 128,
            "use_flash_attention": False,
            "task_conditioning": {"enabled": True, "num_tasks": 4, "task_embed_dim": 32},
        },
        "diffusion": {
            "num_timesteps": 10, "beta_schedule": "linear",
            "beta_start": 1e-4, "beta_end": 0.02,
            "sampling": {"method": "ddim", "ddim_steps": 5, "ddim_eta": 0.0},
        },
        "dataset": {
            "task_ids": {"denoise": 0, "deblur": 1, "superres": 2, "lowlight": 3},
        },
        "data": {"value_range": [-1.0, 1.0]},
    })


# ─── InferencePipeline ────────────────────────────────────────────────────────

class TestInferencePipeline:
    def _make_pipeline(self, device=None):
        model = _TinyModel()
        diffusion = _MockReverseDiffusion()
        return InferencePipeline(model, diffusion, device=device)

    def test_restore_tensor_shape(self):
        infer = self._make_pipeline()
        condition = torch.rand(2, 3, 16, 16) * 2 - 1  # [-1, 1]
        restored = infer.restore(condition, task="denoise", return_tensor=True)
        assert restored.shape == condition.shape

    def test_output_clamped(self):
        infer = self._make_pipeline()
        condition = torch.rand(2, 3, 16, 16) * 2 - 1
        restored = infer.restore(condition, task="denoise", return_tensor=True)
        # Mock returns zeros, which are within [-1, 1]
        assert restored.min() >= -1.0 - 1e-6
        assert restored.max() <= 1.0 + 1e-6

    def test_model_in_eval_mode(self):
        infer = self._make_pipeline()
        assert not infer.model.training

    def test_single_sample(self):
        infer = self._make_pipeline()
        condition = torch.rand(1, 3, 16, 16) * 2 - 1
        restored = infer.restore(condition, task="denoise", return_tensor=True)
        assert restored.shape == (1, 3, 16, 16)

    def test_task_by_name(self):
        infer = self._make_pipeline()
        condition = torch.rand(1, 3, 16, 16) * 2 - 1
        for task_name in ["denoise", "deblur", "superres", "lowlight"]:
            restored = infer.restore(condition, task=task_name, return_tensor=True)
            assert restored.shape == (1, 3, 16, 16)

    def test_task_by_id(self):
        infer = self._make_pipeline()
        condition = torch.rand(1, 3, 16, 16) * 2 - 1
        for task_id in [0, 1, 2, 3]:
            restored = infer.restore(condition, task=task_id, return_tensor=True)
            assert restored.shape == (1, 3, 16, 16)

    def test_unknown_task_name_raises(self):
        infer = self._make_pipeline()
        condition = torch.rand(1, 3, 16, 16) * 2 - 1
        with pytest.raises(ValueError, match="Unknown task"):
            infer.restore(condition, task="unknown_task")

    def test_unknown_task_id_raises(self):
        infer = self._make_pipeline()
        condition = torch.rand(1, 3, 16, 16) * 2 - 1
        with pytest.raises(ValueError, match="Task ID must be one of"):
            infer.restore(condition, task=99)

    def test_invalid_input_type_raises(self):
        infer = self._make_pipeline()
        with pytest.raises(TypeError):
            infer.restore("not_an_image", task="denoise")

    def test_from_checkpoint_loads_weights(self, tmp_path):
        model = _TinyModel()
        diffusion = _MockReverseDiffusion()
        cfg = _make_full_cfg()

        # Save a minimal checkpoint with config
        ckpt_path = tmp_path / "model.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": OmegaConf.to_container(cfg, resolve=True),
        }, ckpt_path)

        infer = InferencePipeline.from_checkpoint(
            ckpt_path,
            model_cls=_TinyModel,
            diffusion_cls=_MockReverseDiffusion,
            model_config={},
            diffusion_config={},
        )
        assert isinstance(infer, InferencePipeline)

    def test_from_checkpoint_nonexistent_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            InferencePipeline.from_checkpoint(
                tmp_path / "ghost.pt",
                model_cls=_TinyModel,
                diffusion_cls=_MockReverseDiffusion,
                model_config={},
                diffusion_config={},
            )

    def test_restore_numpy_input(self):
        infer = self._make_pipeline()
        img_np = np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)
        result = infer.restore(img_np, task="denoise")
        assert isinstance(result, np.ndarray)
        assert result.ndim == 3  # HWC

    def test_restore_pil_input(self):
        infer = self._make_pipeline()
        img = Image.fromarray(np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8))
        result = infer.restore(img, task="denoise")
        assert isinstance(result, np.ndarray)

    def test_restore_batch(self):
        infer = self._make_pipeline()
        images = [
            np.random.randint(0, 255, (16, 16, 3), dtype=np.uint8)
            for _ in range(3)
        ]
        results = infer.restore_batch(images, task="denoise", batch_size=2)
        assert len(results) == 3
        assert all(isinstance(r, np.ndarray) for r in results)

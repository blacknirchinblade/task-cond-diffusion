"""
tests/test_unet.py
===================
Unit tests for UNet architecture and conditioning modules.

Run::

    cd TaskCondDiff
    pytest tests/test_unet.py -v
"""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from models.unet.embeddings import SinusoidalTimeEmbedding, TimestepMLP
from models.unet.blocks import AttentionBlock, CrossAttentionBlock, Downsample, ResBlock, Upsample
from models.unet.unet import ConditionalUNet
from models.unet.task_conditioned_unet import TaskConditionedUNet
from models.conditioning.task_embedding import TaskEmbedding
from models.model_factory import build_model


# ─── Tiny model config for fast tests ────────────────────────────────────────

def _small_cfg(
    base: int = 32,
    mults: list[int] | None = None,
    attn_res: list[int] | None = None,
    task_conditioning: bool = False,
) -> OmegaConf:
    if mults is None:
        mults = [1, 2]
    if attn_res is None:
        attn_res = [8, 4]
    cfg_dict = {
        "model": {
            "name": "conditional_unet",
            "in_channels": 6,
            "out_channels": 3,
            "base_channels": base,
            "channel_multipliers": mults,
            "num_res_blocks": 1,
            "attention_resolutions": attn_res,
            "dropout": 0.0,
            "num_heads": 4,
            "use_scale_shift_norm": True,
            "time_embed_dim": base * 4,
            "use_flash_attention": False,
            "task_conditioning": {
                "enabled": task_conditioning,
                "num_tasks": 4,
                "task_embed_dim": base,
            },
        },
    }
    return OmegaConf.create(cfg_dict)


def _make_inputs(batch: int = 2, h: int = 32, w: int = 32):
    """Create dummy inputs for model forward pass.

    x = noisy image (3 channels, NOT pre-concatenated)
    condition = degraded image (3 channels)
    The model concatenates them internally.
    """
    x = torch.randn(batch, 3, h, w)       # noisy input only (3ch)
    t = torch.randint(1, 100, (batch,))
    task_id = torch.randint(0, 4, (batch,))
    condition = torch.randn(batch, 3, h, w)  # condition/degraded (3ch)
    return x, t, task_id, condition


# ─── SinusoidalTimeEmbedding ──────────────────────────────────────────────────

class TestSinusoidalTimeEmbedding:
    def test_output_shape(self) -> None:
        emb = SinusoidalTimeEmbedding(dim=128)
        t = torch.randint(1, 1000, (8,))
        out = emb(t)
        assert out.shape == (8, 128)

    def test_different_timesteps(self) -> None:
        emb = SinusoidalTimeEmbedding(dim=64)
        t1 = torch.tensor([1])
        t2 = torch.tensor([500])
        assert not torch.allclose(emb(t1), emb(t2))

    def test_same_timestep_reproducible(self) -> None:
        emb = SinusoidalTimeEmbedding(dim=64)
        t = torch.tensor([42])
        assert torch.allclose(emb(t), emb(t))

    def test_odd_dim_raises(self) -> None:
        with pytest.raises(ValueError):
            SinusoidalTimeEmbedding(dim=63)

    def test_no_nan(self) -> None:
        emb = SinusoidalTimeEmbedding(dim=256)
        t = torch.arange(1, 1001)
        out = emb(t)
        assert not torch.isnan(out).any()


# ─── TimestepMLP ──────────────────────────────────────────────────────────────

class TestTimestepMLP:
    def test_output_shape(self) -> None:
        mlp = TimestepMLP(time_embed_dim=128, output_dim=512)
        t = torch.randint(1, 1000, (4,))
        out = mlp(t)
        assert out.shape == (4, 512)

    def test_no_nan(self) -> None:
        mlp = TimestepMLP(time_embed_dim=64, output_dim=256)
        t = torch.randint(1, 1000, (8,))
        assert not torch.isnan(mlp(t)).any()


# ─── ResBlock ─────────────────────────────────────────────────────────────────

class TestResBlock:
    def test_same_channels(self) -> None:
        blk = ResBlock(64, 64, cond_embed_dim=256)
        x = torch.randn(2, 64, 16, 16)
        c = torch.randn(2, 256)
        out = blk(x, c)
        assert out.shape == (2, 64, 16, 16)

    def test_channel_expansion(self) -> None:
        blk = ResBlock(32, 128, cond_embed_dim=256)
        x = torch.randn(2, 32, 8, 8)
        c = torch.randn(2, 256)
        out = blk(x, c)
        assert out.shape == (2, 128, 8, 8)

    def test_no_nan(self) -> None:
        blk = ResBlock(64, 64, cond_embed_dim=128)
        x = torch.randn(2, 64, 8, 8)
        c = torch.randn(2, 128)
        assert not torch.isnan(blk(x, c)).any()

    def test_gradient_flows(self) -> None:
        blk = ResBlock(32, 32, cond_embed_dim=64)
        x = torch.randn(2, 32, 8, 8, requires_grad=True)
        c = torch.randn(2, 64)
        out = blk(x, c)
        out.sum().backward()
        assert x.grad is not None


# ─── Downsample / Upsample ────────────────────────────────────────────────────

class TestDownsampleUpsample:
    def test_downsample_halves(self) -> None:
        ds = Downsample(64)
        x = torch.randn(2, 64, 32, 32)
        assert ds(x).shape == (2, 64, 16, 16)

    def test_upsample_doubles(self) -> None:
        us = Upsample(64)
        x = torch.randn(2, 64, 16, 16)
        assert us(x).shape == (2, 64, 32, 32)

    def test_downsample_channels_preserved(self) -> None:
        ds = Downsample(128)
        x = torch.randn(1, 128, 64, 64)
        assert ds(x).shape[1] == 128

    def test_upsample_channels_preserved(self) -> None:
        us = Upsample(128)
        x = torch.randn(1, 128, 8, 8)
        assert us(x).shape[1] == 128


# ─── AttentionBlock ───────────────────────────────────────────────────────────

class TestAttentionBlock:
    def test_output_shape(self) -> None:
        blk = AttentionBlock(channels=64, num_heads=4)
        x = torch.randn(2, 64, 8, 8)
        assert blk(x).shape == (2, 64, 8, 8)

    def test_no_nan(self) -> None:
        blk = AttentionBlock(channels=32, num_heads=2)
        x = torch.randn(2, 32, 8, 8)
        assert not torch.isnan(blk(x)).any()

    def test_invalid_heads_raises(self) -> None:
        # 64 not divisible by 3 → fails during forward pass (view reshape)
        blk = AttentionBlock(channels=64, num_heads=3)
        x = torch.randn(2, 64, 8, 8)
        with pytest.raises(RuntimeError):
            blk(x)


# ─── CrossAttentionBlock ──────────────────────────────────────────────────────

class TestCrossAttentionBlock:
    def test_output_shape(self) -> None:
        blk = CrossAttentionBlock(channels=64, context_dim=128, num_heads=2)
        x = torch.randn(2, 64, 8, 8)
        ctx = torch.randn(2, 16, 128)  # 16 context tokens
        assert blk(x, context=ctx).shape == (2, 64, 8, 8)

    def test_no_nan(self) -> None:
        blk = CrossAttentionBlock(channels=32, context_dim=64, num_heads=2)
        x = torch.randn(1, 32, 4, 4)
        ctx = torch.randn(1, 8, 64)
        assert not torch.isnan(blk(x, context=ctx)).any()


# ─── TaskEmbedding ────────────────────────────────────────────────────────────

class TestTaskEmbedding:
    def test_output_shape(self) -> None:
        te = TaskEmbedding(num_tasks=4, embed_dim=32, output_dim=128)
        ids = torch.tensor([0, 1, 2, 3])
        out = te(ids)
        assert out.shape == (4, 128)

    def test_different_tasks_different_embeds(self) -> None:
        te = TaskEmbedding(num_tasks=4, embed_dim=32, output_dim=64)
        out0 = te(torch.tensor([0]))
        out1 = te(torch.tensor([1]))
        assert not torch.allclose(out0, out1)

    def test_no_nan(self) -> None:
        te = TaskEmbedding(num_tasks=4, embed_dim=32, output_dim=128)
        ids = torch.tensor([0, 1, 2, 3])
        assert not torch.isnan(te(ids)).any()

    def test_gradient_flows(self) -> None:
        te = TaskEmbedding(num_tasks=4, embed_dim=16, output_dim=32)
        ids = torch.tensor([0, 2])
        out = te(ids)
        out.sum().backward()


# ─── ConditionalUNet ──────────────────────────────────────────────────────────

class TestConditionalUNet:
    def test_forward_shape(self) -> None:
        cfg = _small_cfg()
        model = ConditionalUNet(cfg)
        x, t, task_id, condition = _make_inputs()
        result = model(x, t, condition, task_id=task_id)
        # ConditionalUNet returns a tensor directly (not dict)
        assert result.shape == (2, 3, 32, 32)

    def test_forward_without_task_id(self) -> None:
        cfg = _small_cfg()
        model = ConditionalUNet(cfg)
        x, t, _, condition = _make_inputs()
        result = model(x, t, condition)
        assert result.shape == (2, 3, 32, 32)

    def test_no_nan(self) -> None:
        cfg = _small_cfg()
        model = ConditionalUNet(cfg)
        x, t, task_id, condition = _make_inputs()
        result = model(x, t, condition, task_id=task_id)
        assert not torch.isnan(result).any()

    def test_gradient_flows(self) -> None:
        cfg = _small_cfg()
        model = ConditionalUNet(cfg)
        x, t, task_id, condition = _make_inputs()
        x = x.requires_grad_(True)
        result = model(x, t, condition, task_id=task_id)
        result.sum().backward()
        assert x.grad is not None

    def test_different_batch_sizes(self) -> None:
        cfg = _small_cfg()
        model = ConditionalUNet(cfg)
        for bs in [1, 3, 4]:
            x, t, task_id, condition = _make_inputs(batch=bs)
            result = model(x, t, condition, task_id=task_id)
            assert result.shape == (bs, 3, 32, 32)

    def test_bottleneck_channels_exposed(self) -> None:
        cfg = _small_cfg(base=32, mults=[1, 2])
        model = ConditionalUNet(cfg)
        # With mults=[1,2], bottleneck = 32 * 2 = 64
        assert model.bottleneck_channels == 64


# ─── TaskConditionedUNet ──────────────────────────────────────────────────────

class TestTaskConditionedUNet:
    def test_forward_shape(self) -> None:
        cfg = _small_cfg(task_conditioning=True)
        cfg.model.name = "taskconditionedunet"
        model = TaskConditionedUNet(cfg)
        x, t, task_id, condition = _make_inputs()
        result = model(x, t, condition, task_id=task_id)
        assert "noise_pred" in result
        assert result["noise_pred"].shape == (2, 3, 32, 32)

    def test_forward_without_task_id(self) -> None:
        """When task_id is None, model still works (just skips task embedding)."""
        cfg = _small_cfg(task_conditioning=True)
        cfg.model.name = "taskconditionedunet"
        model = TaskConditionedUNet(cfg)
        x, t, _, condition = _make_inputs()
        result = model(x, t, condition)
        assert "noise_pred" in result
        assert result["noise_pred"].shape == (2, 3, 32, 32)

    def test_no_nan(self) -> None:
        cfg = _small_cfg(task_conditioning=True)
        cfg.model.name = "taskconditionedunet"
        model = TaskConditionedUNet(cfg)
        x, t, task_id, condition = _make_inputs()
        result = model(x, t, condition, task_id=task_id)
        assert not torch.isnan(result["noise_pred"]).any()


# ─── build_model factory ──────────────────────────────────────────────────────

class TestBuildModel:
    def test_build_conditional_unet(self) -> None:
        cfg = _small_cfg()
        model = build_model(cfg)
        assert isinstance(model, ConditionalUNet)

    def test_build_task_conditioned_unet(self) -> None:
        cfg = _small_cfg(task_conditioning=True)
        cfg.model.name = "taskconditionedunet"
        model = build_model(cfg)
        assert isinstance(model, TaskConditionedUNet)

    def test_unknown_name_raises(self) -> None:
        cfg = OmegaConf.create({"model": {"name": "NonExistentModel"}})
        with pytest.raises(ValueError, match="Unknown model"):
            build_model(cfg)

    def test_forward_after_build(self) -> None:
        cfg = _small_cfg()
        model = build_model(cfg)
        x, t, task_id, condition = _make_inputs()
        out = model(x, t, condition, task_id=task_id)
        assert out.shape == (2, 3, 32, 32)

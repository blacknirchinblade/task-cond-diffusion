"""
tests/test_unet.py
===================
Unit tests for Phase 4 (UNet architecture) and Phase 5 (conditioning).

All tests use small model config (base=32, 2 levels) to keep
memory and compute low — architecturally equivalent to the full model.

Run::

    conda activate aip_diffusion
    cd TaskCondDiff
    pytest tests/test_unet.py -v
"""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from taskcond_diffusion.models.unet.embeddings import (
    SinusoidalTimeEmbedding,
    TimeEmbeddingMLP,
)
from taskcond_diffusion.models.unet.attention import (
    CrossAttentionBlock,
    SelfAttentionBlock,
)
from taskcond_diffusion.models.unet.blocks import Downsample, ResBlock, Upsample
from taskcond_diffusion.models.unet.unet import TaskCondUNet
from taskcond_diffusion.models.conditioning.task_embedding import TaskEmbedding
from taskcond_diffusion.models.factory import build_model


# ─── Tiny model config for fast tests ────────────────────────────────────────

def _small_cfg(
    base: int = 32,
    mults: list[int] | None = None,
    image_size: int = 32,
    attn_res: list[int] | None = None,
) -> object:
    if mults is None:
        mults = [1, 2]
    if attn_res is None:
        attn_res = [8, 4]
    return OmegaConf.create({
        "name": "TaskCondUNet",
        "image_size": image_size,
        "in_channels": 6,
        "out_channels": 3,
        "base_channels": base,
        "channel_multipliers": mults,
        "num_res_blocks": 1,
        "attention_resolutions": attn_res,
        "dropout": 0.0,
        "use_scale_shift_norm": True,
        "use_checkpoint": False,
        "time_embed_dim": base * 4,
        "conditioning": {
            "mode": "task_embed",
            "num_tasks": 4,
            "task_embed_dim": base,
            "text_embed_dim": 64,
        },
    })


# ─── SinusoidalTimeEmbedding ──────────────────────────────────────────────────


class TestSinusoidalTimeEmbedding:
    def test_output_shape(self) -> None:
        emb = SinusoidalTimeEmbedding(dim=128)
        t = torch.randint(1, 1000, (8,))
        out = emb(t)
        assert out.shape == (8, 128)

    def test_different_timesteps(self) -> None:
        """Different timesteps should produce different embeddings."""
        emb = SinusoidalTimeEmbedding(dim=64)
        t1 = torch.tensor([1])
        t2 = torch.tensor([500])
        assert not torch.allclose(emb(t1), emb(t2))

    def test_same_timestep_reproducible(self) -> None:
        """Same timestep always produces same embedding (no randomness)."""
        emb = SinusoidalTimeEmbedding(dim=64)
        t = torch.tensor([42])
        assert torch.allclose(emb(t), emb(t))

    def test_odd_dim_raises(self) -> None:
        with pytest.raises(AssertionError):
            SinusoidalTimeEmbedding(dim=63)

    def test_no_nan(self) -> None:
        emb = SinusoidalTimeEmbedding(dim=256)
        t = torch.arange(1, 1001)
        out = emb(t)
        assert not torch.isnan(out).any()

    def test_repr(self) -> None:
        emb = SinusoidalTimeEmbedding(dim=128)
        assert "SinusoidalTimeEmbedding" in repr(emb)


# ─── TimeEmbeddingMLP ─────────────────────────────────────────────────────────


class TestTimeEmbeddingMLP:
    def test_output_shape(self) -> None:
        mlp = TimeEmbeddingMLP(in_dim=128, out_dim=512)
        x = torch.randn(4, 128)
        out = mlp(x)
        assert out.shape == (4, 512)

    def test_no_nan(self) -> None:
        mlp = TimeEmbeddingMLP(in_dim=64, out_dim=256)
        x = torch.randn(8, 64)
        assert not torch.isnan(mlp(x)).any()

    def test_repr(self) -> None:
        mlp = TimeEmbeddingMLP(in_dim=128, out_dim=512)
        assert "TimeEmbeddingMLP" in repr(mlp)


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

    def test_repr(self) -> None:
        blk = ResBlock(32, 64, 128)
        assert "ResBlock" in repr(blk)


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

    def test_downsample_repr(self) -> None:
        assert "Downsample" in repr(Downsample(32))

    def test_upsample_repr(self) -> None:
        assert "Upsample" in repr(Upsample(32))

    def test_downsample_channels_preserved(self) -> None:
        ds = Downsample(128)
        x = torch.randn(1, 128, 64, 64)
        assert ds(x).shape[1] == 128

    def test_upsample_channels_preserved(self) -> None:
        us = Upsample(128)
        x = torch.randn(1, 128, 8, 8)
        assert us(x).shape[1] == 128


# ─── SelfAttentionBlock ───────────────────────────────────────────────────────


class TestSelfAttentionBlock:
    def test_output_shape(self) -> None:
        blk = SelfAttentionBlock(channels=64, num_heads=4)
        x = torch.randn(2, 64, 8, 8)
        assert blk(x).shape == (2, 64, 8, 8)

    def test_residual_connection_zero_init(self) -> None:
        """At init, zero-init proj_out → output should equal input."""
        blk = SelfAttentionBlock(channels=32, num_heads=2)
        x = torch.randn(1, 32, 4, 4)
        # proj_out is zero-init → attention contribution = 0 → output = input
        out = blk(x)
        assert torch.allclose(out, x, atol=1e-5)

    def test_no_nan(self) -> None:
        blk = SelfAttentionBlock(channels=32, num_heads=2)
        x = torch.randn(2, 32, 8, 8)
        assert not torch.isnan(blk(x)).any()

    def test_invalid_heads_raises(self) -> None:
        with pytest.raises(ValueError, match="divisible"):
            SelfAttentionBlock(channels=64, num_heads=3)  # 64 not divisible by 3

    def test_repr(self) -> None:
        blk = SelfAttentionBlock(64, 4)
        assert "SelfAttentionBlock" in repr(blk)


# ─── CrossAttentionBlock ──────────────────────────────────────────────────────


class TestCrossAttentionBlock:
    def test_output_shape(self) -> None:
        blk = CrossAttentionBlock(query_dim=64, context_dim=128, num_heads=2, head_dim=32)
        x = torch.randn(2, 64, 8, 8)
        ctx = torch.randn(2, 16, 128)   # 16 context tokens
        assert blk(x, context=ctx).shape == (2, 64, 8, 8)

    def test_self_attention_fallback(self) -> None:
        """context=None should fall back to self-attention (no error)."""
        blk = CrossAttentionBlock(query_dim=32, context_dim=32, num_heads=2, head_dim=16)
        x = torch.randn(1, 32, 4, 4)
        out = blk(x, context=None)
        assert out.shape == (1, 32, 4, 4)

    def test_repr(self) -> None:
        blk = CrossAttentionBlock(64, 128, 2)
        assert "CrossAttentionBlock" in repr(blk)


# ─── TaskEmbedding ────────────────────────────────────────────────────────────


class TestTaskEmbedding:
    def test_output_shape(self) -> None:
        te = TaskEmbedding(num_tasks=4, embed_dim=32, out_dim=128)
        ids = torch.tensor([0, 1, 2, 3])
        out = te(ids)
        assert out.shape == (4, 128)

    def test_different_tasks_different_embeds(self) -> None:
        te = TaskEmbedding(num_tasks=4, embed_dim=32, out_dim=64)
        out0 = te(torch.tensor([0]))
        out1 = te(torch.tensor([1]))
        assert not torch.allclose(out0, out1)

    def test_no_nan(self) -> None:
        te = TaskEmbedding(num_tasks=4, embed_dim=32, out_dim=128)
        ids = torch.tensor([0, 1, 2, 3])
        assert not torch.isnan(te(ids)).any()

    def test_repr(self) -> None:
        te = TaskEmbedding()
        assert "TaskEmbedding" in repr(te)

    def test_gradient_flows(self) -> None:
        te = TaskEmbedding(num_tasks=4, embed_dim=16, out_dim=32)
        ids = torch.tensor([0, 2])
        out = te(ids)
        out.sum().backward()


# ─── TaskCondUNet ─────────────────────────────────────────────────────────────


class TestTaskCondUNet:
    def _make_inputs(
        self,
        batch: int = 2,
        h: int = 32,
        w: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.randn(batch, 6, h, w)          # degraded + noisy (6ch)
        t = torch.randint(1, 100, (batch,))
        task_id = torch.randint(0, 4, (batch,))
        return x, t, task_id

    def test_forward_shape(self) -> None:
        cfg = _small_cfg()
        model = TaskCondUNet(cfg)
        x, t, tid = self._make_inputs()
        out = model(x, t, task_id=tid)
        assert out.shape == (2, 3, 32, 32)

    def test_forward_no_task_id(self) -> None:
        """Model should run without task_id (unconditional)."""
        cfg = _small_cfg()
        model = TaskCondUNet(cfg)
        x, t, _ = self._make_inputs()
        out = model(x, t)
        assert out.shape == (2, 3, 32, 32)

    def test_no_nan(self) -> None:
        cfg = _small_cfg()
        model = TaskCondUNet(cfg)
        x, t, tid = self._make_inputs()
        out = model(x, t, task_id=tid)
        assert not torch.isnan(out).any()

    def test_gradient_flows(self) -> None:
        cfg = _small_cfg()
        model = TaskCondUNet(cfg)
        x, t, tid = self._make_inputs()
        x = x.requires_grad_(True)
        out = model(x, t, task_id=tid)
        out.sum().backward()
        assert x.grad is not None

    def test_different_batch_sizes(self) -> None:
        cfg = _small_cfg()
        model = TaskCondUNet(cfg)
        for bs in [1, 3, 4]:
            x, t, tid = self._make_inputs(batch=bs)
            out = model(x, t, task_id=tid)
            assert out.shape == (bs, 3, 32, 32)

    def test_count_parameters(self) -> None:
        cfg = _small_cfg()
        model = TaskCondUNet(cfg)
        n = model.count_parameters()
        assert n > 0
        assert isinstance(n, int)

    def test_repr(self) -> None:
        cfg = _small_cfg()
        model = TaskCondUNet(cfg)
        r = repr(model)
        assert "TaskCondUNet" in r

    def test_zero_output_at_zero_init(self) -> None:
        """Zero-init conv_out → all-zero output at init time."""
        cfg = _small_cfg(base=16)
        model = TaskCondUNet(cfg)
        # conv_out final conv is zero-init
        x, t, tid = self._make_inputs()
        out = model(x, t, task_id=tid)
        assert torch.allclose(out, torch.zeros_like(out), atol=1e-6)

    def test_4_level_model(self) -> None:
        cfg = _small_cfg(base=16, mults=[1, 2, 4, 8], image_size=64, attn_res=[16, 8])
        model = TaskCondUNet(cfg)
        x = torch.randn(1, 6, 64, 64)
        t = torch.randint(1, 100, (1,))
        out = model(x, t)
        assert out.shape == (1, 3, 64, 64)


# ─── build_model factory ─────────────────────────────────────────────────────


class TestBuildModel:
    def test_build_task_cond_unet(self) -> None:
        cfg = _small_cfg()
        model = build_model(cfg)
        assert isinstance(model, TaskCondUNet)

    def test_unknown_name_raises(self) -> None:
        cfg = OmegaConf.create({"name": "NonExistentModel"})
        with pytest.raises(ValueError, match="Unknown model"):
            build_model(cfg)

    def test_forward_after_build(self) -> None:
        cfg = _small_cfg()
        model = build_model(cfg)
        x = torch.randn(2, 6, 32, 32)
        t = torch.randint(1, 100, (2,))
        out = model(x, t)
        assert out.shape == (2, 3, 32, 32)

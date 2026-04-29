"""
tests/test_diffusion_core.py
=============================
Unit tests for the diffusion core: DiffusionSchedule, ForwardDiffusion,
ReverseDiffusion, and AdaptiveSampler.

Run::

    cd TaskCondDiff
    pytest tests/test_diffusion_core.py -v
"""

import pytest
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from diffusion.schedule import DiffusionSchedule
from diffusion.forward_process import ForwardDiffusion
from diffusion.reverse_process import ReverseDiffusion


# ─── Helpers ─────────────────────────────────────────────────────────────────


def _make_schedule_cfg(
    beta_schedule: str = "cosine",
    num_timesteps: int = 100,
    beta_start: float = 1e-4,
    beta_end: float = 0.02,
) -> OmegaConf:
    """Create a config compatible with DiffusionSchedule."""
    return OmegaConf.create({
        "diffusion": {
            "beta_schedule": beta_schedule,
            "num_timesteps": num_timesteps,
            "beta_start": beta_start,
            "beta_end": beta_end,
            "sampling": {
                "method": "ddim",
                "ddim_steps": 10,
                "ddim_eta": 0.0,
            },
            "adaptive_sampling": {
                "enabled": False,
                "confidence_threshold": 0.95,
                "min_steps": 2,
                "max_steps": 50,
            },
        },
    })


def _make_full_cfg() -> OmegaConf:
    """Full config sufficient for ReverseDiffusion and AdaptiveSampler tests."""
    base = _make_schedule_cfg()
    base.model = {
        "in_channels": 6, "out_channels": 3, "base_channels": 32,
        "channel_multipliers": [1, 2], "num_res_blocks": 1,
        "attention_resolutions": [8, 4], "dropout": 0.0, "num_heads": 4,
        "use_scale_shift_norm": True, "time_embed_dim": 128,
        "use_flash_attention": False,
        "task_conditioning": {"enabled": False},
    }
    return base


class TinyUNet(nn.Module):
    """Minimal UNet stub for testing diffusion.

    Receives x (3ch noisy) and condition (3ch degraded) separately,
    concatenates them internally to match the actual UNet API.
    """

    def __init__(self, in_channels: int = 6, out_channels: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, out_channels, 3, padding=1),
        )

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
        task_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_in = torch.cat([x, condition], dim=1)
        return self.net(x_in)


# ─── Tests: DiffusionSchedule ────────────────────────────────────────────────


class TestDiffusionSchedule:
    @pytest.mark.parametrize("schedule", ["linear", "cosine"])
    def test_betas_range(self, schedule: str) -> None:
        """Beta values must lie strictly in (0, 1)."""
        cfg = _make_schedule_cfg(beta_schedule=schedule)
        sched = DiffusionSchedule(cfg)
        assert sched.betas.min() > 0.0
        assert sched.betas.max() < 1.0

    @pytest.mark.parametrize("schedule", ["linear", "cosine"])
    def test_alphas_cumprod_monotone(self, schedule: str) -> None:
        """ᾱ_t must be strictly decreasing."""
        cfg = _make_schedule_cfg(beta_schedule=schedule)
        sched = DiffusionSchedule(cfg)
        diffs = sched.alphas_cumprod[1:] - sched.alphas_cumprod[:-1]
        assert (diffs < 0).all(), "alphas_cumprod must be monotonically decreasing"

    def test_q_sample_shape(self) -> None:
        cfg = _make_schedule_cfg()
        sched = DiffusionSchedule(cfg)
        fwd = ForwardDiffusion(sched)
        x = torch.randn(4, 3, 32, 32)
        t = torch.randint(0, 100, (4,))
        x_t = fwd.q_sample(x, t)
        assert x_t.shape == x.shape

    def test_q_sample_zero_noise_at_t0(self) -> None:
        cfg = _make_schedule_cfg()
        sched = DiffusionSchedule(cfg)
        fwd = ForwardDiffusion(sched)
        x = torch.randn(2, 3, 16, 16)
        t = torch.zeros(2, dtype=torch.long)
        noise = torch.zeros_like(x)
        x_t = fwd.q_sample(x, t, noise=noise)
        assert torch.allclose(x_t, sched.sqrt_alphas_cumprod[0] * x, atol=1e-5)

    def test_schedule_to_device(self) -> None:
        cfg = _make_schedule_cfg()
        sched = DiffusionSchedule(cfg)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sched.to(device)
        assert sched.betas.device.type == device.split(":")[0]

    def test_invalid_schedule_raises(self) -> None:
        cfg = _make_schedule_cfg(beta_schedule="unknown")
        with pytest.raises(ValueError, match="Unknown beta schedule"):
            DiffusionSchedule(cfg)

    def test_cosine_betas_bounded(self) -> None:
        cfg = _make_schedule_cfg(beta_schedule="cosine", num_timesteps=1000)
        sched = DiffusionSchedule(cfg)
        assert (sched.betas >= 0).all()
        assert (sched.betas < 1).all()


# ─── Tests: ForwardDiffusion ─────────────────────────────────────────────────


class TestForwardDiffusion:
    def test_q_sample_shape(self) -> None:
        cfg = _make_schedule_cfg()
        sched = DiffusionSchedule(cfg)
        fwd = ForwardDiffusion(sched)
        x = torch.randn(8, 3, 64, 64)
        t = torch.randint(0, 100, (8,))
        x_t = fwd.q_sample(x, t)
        assert x_t.shape == x.shape

    def test_q_posterior_mean_variance_shape(self) -> None:
        """Posterior mean matches input shape; variance is broadcastable."""
        cfg = _make_schedule_cfg()
        sched = DiffusionSchedule(cfg)
        fwd = ForwardDiffusion(sched)
        x_0 = torch.randn(4, 3, 32, 32)
        x_t = torch.randn(4, 3, 32, 32)
        t = torch.randint(0, 100, (4,))
        mean, var, log_var = fwd.q_posterior_mean_variance(x_0, x_t, t)
        assert mean.shape == x_t.shape
        # Variance is broadcastable (same for all channels/pixels at given t)
        assert var.shape[0] == x_t.shape[0]
        assert log_var.shape[0] == x_t.shape[0]

    def test_reparameterization_correctness(self) -> None:
        """At t=0, q_sample should return approximately x_0."""
        cfg = _make_schedule_cfg(beta_schedule="linear", num_timesteps=100, beta_start=1e-6)
        sched = DiffusionSchedule(cfg)
        fwd = ForwardDiffusion(sched)
        x = torch.randn(2, 3, 16, 16)
        t = torch.zeros(2, dtype=torch.long)
        x_t = fwd.q_sample(x, t)
        # With tiny beta_0, x_t should be very close to x but not exact
        assert torch.allclose(x_t, x, atol=0.01)


# ─── Tests: ReverseDiffusion ─────────────────────────────────────────────────


class TestReverseDiffusion:
    def _make_reverse(self, schedule: DiffusionSchedule):
        cfg = _make_schedule_cfg()
        return ReverseDiffusion(schedule, cfg)

    def test_predict_x0_from_noise_shape(self) -> None:
        cfg = _make_schedule_cfg()
        sched = DiffusionSchedule(cfg)
        rev = self._make_reverse(sched)
        x_t = torch.randn(4, 3, 16, 16)
        t = torch.randint(1, 99, (4,))
        noise = torch.randn_like(x_t)
        x_0 = rev.predict_x0_from_noise(x_t, t, noise)
        assert x_0.shape == x_t.shape

    def test_p_mean_variance_shape(self) -> None:
        cfg = _make_full_cfg()
        sched = DiffusionSchedule(cfg)
        rev = ReverseDiffusion(sched, cfg)
        model = TinyUNet()
        x_t = torch.randn(2, 3, 16, 16)
        t = torch.randint(1, 99, (2,))
        cond = torch.randn(2, 3, 16, 16)
        mean, var, log_var = rev.p_mean_variance(model, x_t, t, condition=cond)
        assert mean.shape == x_t.shape  # mean has full shape
        # Variance is broadcastable
        assert var.shape[0] == x_t.shape[0]
        assert log_var.shape[0] == x_t.shape[0]

    def test_ddim_sample_shape(self) -> None:
        cfg = _make_full_cfg()
        cfg.diffusion.sampling.ddim_steps = 5
        sched = DiffusionSchedule(cfg)
        rev = ReverseDiffusion(sched, cfg)
        model = TinyUNet()
        shape = (2, 3, 16, 16)
        cond = torch.randn(*shape)
        x_0 = rev.ddim_sample(model, shape, condition=cond, steps=5, progress=False)
        assert x_0.shape == torch.Size(shape)

    def test_p_sample_loop_shape(self) -> None:
        cfg = _make_full_cfg()
        cfg.diffusion.num_timesteps = 10
        sched = DiffusionSchedule(cfg)
        rev = ReverseDiffusion(sched, cfg)
        model = TinyUNet()
        shape = (1, 3, 8, 8)
        cond = torch.randn(*shape)
        x_0 = rev.p_sample_loop(model, shape, condition=cond, progress=False)
        assert x_0.shape == torch.Size(shape)

    def test_sample_dispatch_ddim(self) -> None:
        cfg = _make_full_cfg()
        cfg.diffusion.sampling.method = "ddim"
        cfg.diffusion.sampling.ddim_steps = 5
        sched = DiffusionSchedule(cfg)
        rev = ReverseDiffusion(sched, cfg)
        model = TinyUNet()
        shape = (1, 3, 8, 8)
        cond = torch.randn(*shape)
        x_0 = rev.sample(model, shape, condition=cond)
        assert x_0.shape == torch.Size(shape)

    def test_sample_dispatch_ddpm(self) -> None:
        cfg = _make_full_cfg()
        cfg.diffusion.sampling.method = "ddpm"
        cfg.diffusion.num_timesteps = 5
        sched = DiffusionSchedule(cfg)
        rev = ReverseDiffusion(sched, cfg)
        model = TinyUNet()
        shape = (1, 3, 8, 8)
        cond = torch.randn(*shape)
        x_0 = rev.sample(model, shape, condition=cond)
        assert x_0.shape == torch.Size(shape)

    def test_unknown_method_raises(self) -> None:
        cfg = _make_full_cfg()
        cfg.diffusion.sampling.method = "invalid"
        sched = DiffusionSchedule(cfg)
        rev = ReverseDiffusion(sched, cfg)
        model = TinyUNet()
        shape = (1, 3, 8, 8)
        cond = torch.randn(*shape)
        with pytest.raises(ValueError, match="Unknown sampling method"):
            rev.sample(model, shape, condition=cond)

    def test_deterministic_ddim_with_zero_model(self) -> None:
        """With eta=0 and a zero-output model, two DDIM runs with same seed are identical."""
        cfg = _make_full_cfg()
        cfg.diffusion.sampling.ddim_steps = 5
        cfg.diffusion.sampling.ddim_eta = 0.0
        sched = DiffusionSchedule(cfg)
        rev = ReverseDiffusion(sched, cfg)

        class ZeroUNet(nn.Module):
            def forward(self, x, t, condition, task_id=None):
                return torch.zeros(x.shape[0], x.shape[1] // 2, x.shape[2], x.shape[3],
                                   device=x.device)

        model = ZeroUNet()
        shape = (1, 3, 8, 8)
        cond = torch.randn(*shape)

        torch.manual_seed(42)
        x_a = rev.ddim_sample(model, shape, condition=cond, steps=5, progress=False)
        torch.manual_seed(42)
        x_b = rev.ddim_sample(model, shape, condition=cond, steps=5, progress=False)

        assert not x_a.isnan().any()
        assert torch.allclose(x_a, x_b, atol=1e-5)


# ─── Tests: AdaptiveSampler ──────────────────────────────────────────────────


class TestAdaptiveSampler:
    def test_adaptive_sample_runs(self) -> None:
        """Verify adaptive sampler can run without crashing."""
        from diffusion.adaptive_sampler import AdaptiveSampler
        from models.conditioning.confidence_head import ConfidenceHead

        cfg = _make_full_cfg()
        cfg.diffusion.num_timesteps = 20
        cfg.diffusion.adaptive_sampling = {
            "enabled": True,
            "confidence_threshold": 0.95,
            "min_steps": 2,
            "max_steps": 10,
        }
        sched = DiffusionSchedule(cfg)
        rev = ReverseDiffusion(sched, cfg)

        model = TinyUNet()
        confidence_model = ConfidenceHead(in_channels=6, hidden_dim=64)

        sampler = AdaptiveSampler(rev, cfg, confidence_model)

        shape = (1, 3, 16, 16)
        cond = torch.randn(*shape)

        x_out, steps_used = sampler.adaptive_sample(
            model, confidence_model, shape, condition=cond
        )
        assert x_out.shape == torch.Size(shape)
        assert steps_used >= 1

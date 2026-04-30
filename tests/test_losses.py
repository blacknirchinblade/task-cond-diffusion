"""
tests.test_losses
==================
Unit tests for loss modules.

Run::

    cd TaskCondDiff
    pytest tests/test_losses.py -v
"""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from losses import (
    L1PixelLoss,
    L2PixelLoss,
    CharbonnierLoss,
    create_pixel_loss,
    FFTLoss,
    FocalFrequencyLoss,
    CombinedLoss,
    build_loss,
    VGGPerceptualLoss,
    ConfidenceLoss,
)


# ─── Fixtures ────────────────────────────────────────────────────────────────

@pytest.fixture()
def rand_batch():
    """Return (pred, target) tensors of shape (2, 3, 64, 64)."""
    torch.manual_seed(0)
    return torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)


@pytest.fixture()
def same_batch():
    """Return (pred, target) where pred == target (perfect prediction)."""
    x = torch.randn(2, 3, 64, 64)
    return x.clone(), x.clone()


# ─── Pixel Losses ─────────────────────────────────────────────────────────────

class TestL1PixelLoss:
    def test_output_is_scalar(self, rand_batch):
        pred, target = rand_batch
        loss = L1PixelLoss()(pred, target)
        assert loss.shape == torch.Size([])

    def test_perfect_prediction_zero(self, same_batch):
        pred, target = same_batch
        loss = L1PixelLoss()(pred, target)
        assert loss.item() == pytest.approx(0.0, abs=1e-7)

    def test_known_value(self):
        pred = torch.ones(1, 1, 2, 2) * 2.0
        target = torch.zeros(1, 1, 2, 2)
        loss = L1PixelLoss()(pred, target)
        assert loss.item() == pytest.approx(2.0)

    def test_non_negative(self, rand_batch):
        pred, target = rand_batch
        assert L1PixelLoss()(pred, target).item() >= 0.0


class TestL2PixelLoss:
    def test_output_is_scalar(self, rand_batch):
        pred, target = rand_batch
        loss = L2PixelLoss()(pred, target)
        assert loss.shape == torch.Size([])

    def test_perfect_prediction_zero(self, same_batch):
        pred, target = same_batch
        loss = L2PixelLoss()(pred, target)
        assert loss.item() == pytest.approx(0.0, abs=1e-7)

    def test_known_value(self):
        pred = torch.ones(1, 1, 2, 2) * 2.0
        target = torch.zeros(1, 1, 2, 2)
        loss = L2PixelLoss()(pred, target)
        assert loss.item() == pytest.approx(4.0)

    def test_non_negative(self, rand_batch):
        pred, target = rand_batch
        assert L2PixelLoss()(pred, target).item() >= 0.0


class TestCharbonnierLoss:
    def test_output_is_scalar(self, rand_batch):
        pred, target = rand_batch
        loss = CharbonnierLoss()(pred, target)
        assert loss.shape == torch.Size([])

    def test_zero_zero_equals_eps(self):
        z = torch.zeros(2, 3, 64, 64)
        eps = 1e-3
        loss = CharbonnierLoss(eps=eps)(z, z)
        assert loss.item() == pytest.approx(eps, rel=1e-4)

    def test_perfect_prediction_equals_eps(self, same_batch):
        pred, target = same_batch
        eps = 1e-3
        loss = CharbonnierLoss(eps=eps)(pred, target)
        assert loss.item() == pytest.approx(eps, rel=1e-4)

    def test_larger_eps_gives_larger_zero_loss(self):
        z = torch.zeros(1, 3, 8, 8)
        l1 = CharbonnierLoss(eps=1e-3)(z, z).item()
        l2 = CharbonnierLoss(eps=1e-1)(z, z).item()
        assert l2 > l1

    def test_non_negative(self, rand_batch):
        pred, target = rand_batch
        assert CharbonnierLoss()(pred, target).item() >= 0.0


class TestCreatePixelLoss:
    def test_l1(self):
        loss = create_pixel_loss("l1")
        assert isinstance(loss, L1PixelLoss)

    def test_l2(self):
        loss = create_pixel_loss("l2")
        assert isinstance(loss, L2PixelLoss)

    def test_charbonnier(self):
        loss = create_pixel_loss("charbonnier")
        assert isinstance(loss, CharbonnierLoss)

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="Unknown pixel loss"):
            create_pixel_loss("huber")

    def test_case_insensitive(self):
        assert isinstance(create_pixel_loss("L1"), L1PixelLoss)


# ─── Frequency Losses ────────────────────────────────────────────────────────

class TestFFTLoss:
    def test_output_is_scalar(self, rand_batch):
        pred, target = rand_batch
        loss = FFTLoss()(pred, target)
        assert loss.shape == torch.Size([])

    def test_non_negative(self, rand_batch):
        pred, target = rand_batch
        loss = FFTLoss()(pred, target)
        assert loss.item() >= 0.0

    def test_perfect_prediction_near_zero(self, same_batch):
        pred, target = same_batch
        loss = FFTLoss()(pred, target)
        assert loss.item() == pytest.approx(0.0, abs=1e-5)

    def test_l1_vs_l2_types(self, rand_batch):
        pred, target = rand_batch
        l1 = FFTLoss(loss_type="fft_l1")(pred, target)
        l2 = FFTLoss(loss_type="fft_l2")(pred, target)
        # Both should be non-negative and finite
        assert l1.item() >= 0.0
        assert l2.item() >= 0.0


class TestFocalFrequencyLoss:
    def test_output_is_scalar(self, rand_batch):
        pred, target = rand_batch
        loss = FocalFrequencyLoss()(pred, target)
        assert loss.shape == torch.Size([])

    def test_non_negative(self, rand_batch):
        pred, target = rand_batch
        loss = FocalFrequencyLoss()(pred, target)
        assert loss.item() >= 0.0

    def test_perfect_prediction_near_zero(self, same_batch):
        pred, target = same_batch
        loss = FocalFrequencyLoss()(pred, target)
        # Should be very small but may not be exactly 0 due to focal weight
        assert loss.item() < 1e-4

    def test_alpha_1_and_2_differ(self, rand_batch):
        pred, target = rand_batch
        l1 = FocalFrequencyLoss(alpha=1.0)(pred, target).item()
        l2 = FocalFrequencyLoss(alpha=2.0)(pred, target).item()
        assert l1 != pytest.approx(l2, rel=1e-3)

    def test_log_matrix_enabled(self, rand_batch):
        pred, target = rand_batch
        loss = FocalFrequencyLoss(log_matrix=True)(pred, target)
        assert loss.shape == torch.Size([])
        assert loss.item() >= 0.0


# ─── Perceptual Loss ──────────────────────────────────────────────────────────

class TestVGGPerceptualLoss:
    @pytest.fixture(autouse=True)
    def skip_no_torchvision(self):
        pytest.importorskip("torchvision")

    def test_output_is_scalar(self, rand_batch):
        pred, target = rand_batch
        loss = VGGPerceptualLoss()(pred, target)
        assert loss.shape == torch.Size([])

    def test_vgg_params_frozen(self):
        pl = VGGPerceptualLoss()
        for param in pl.vgg_layers.parameters():
            assert not param.requires_grad

    def test_perfect_prediction_near_zero(self, same_batch):
        pred, target = same_batch
        loss = VGGPerceptualLoss()(pred, target)
        assert loss.item() == pytest.approx(0.0, abs=1e-4)

    def test_multi_layer(self, rand_batch):
        pred, target = rand_batch
        loss = VGGPerceptualLoss(layers=["relu2_2"])(pred, target)
        assert loss.shape == torch.Size([])

    def test_unknown_layer_raises(self):
        with pytest.raises(ValueError, match="Unknown VGG layer"):
            VGGPerceptualLoss(layers=["invalid_layer_xyz"])

    def test_l2_loss_type(self, rand_batch):
        pred, target = rand_batch
        loss = VGGPerceptualLoss(loss_type="l2")(pred, target)
        assert loss.shape == torch.Size([])
        assert loss.item() >= 0.0


# ─── Combined Loss ────────────────────────────────────────────────────────────

class TestCombinedLoss:
    def _cfg(self, **overrides):
        base = {
            "spatial": {"name": "l2", "weight": 1.0},
            "frequency": {"enabled": False},
            "perceptual": {"enabled": False},
            "confidence": {"enabled": False},
        }
        for k, v in overrides.items():
            if k in base and isinstance(v, dict):
                base[k].update(v)
            else:
                base[k] = v
        return OmegaConf.create({"loss": base})

    def test_spatial_only_scalar(self, rand_batch):
        pred, target = rand_batch
        fn = CombinedLoss(self._cfg())
        result = fn(pred, target)
        assert "total" in result
        assert "spatial" in result
        assert result["total"].shape == torch.Size([])

    def test_charbonnier_spatial(self, rand_batch):
        pred, target = rand_batch
        cfg = self._cfg(spatial={"name": "charbonnier"})
        result = CombinedLoss(cfg)(pred, target)
        assert result["total"].shape == torch.Size([])

    def test_with_frequency(self, rand_batch):
        pred, target = rand_batch
        cfg = self._cfg(frequency={"enabled": True, "weight": 0.1, "type": "fft_l1"})
        result = CombinedLoss(cfg)(pred, target)
        assert "frequency" in result
        assert result["total"].shape == torch.Size([])

    def test_frequency_increases_loss(self, rand_batch):
        pred, target = rand_batch
        spatial_only = CombinedLoss(self._cfg())(pred, target)["total"].item()
        with_frequency = CombinedLoss(
            self._cfg(frequency={"enabled": True, "weight": 0.1})
        )(pred, target)["total"].item()
        assert with_frequency >= spatial_only - 1e-6

    def test_perfect_pred_near_zero_no_perceptual(self, same_batch):
        pred, target = same_batch
        cfg = self._cfg(frequency={"enabled": True, "weight": 0.1})
        result = CombinedLoss(cfg)(pred, target)
        # Spatial should be near-zero for L2; frequency near-zero for identical
        assert result["spatial"].item() == pytest.approx(0.0, abs=1e-7)

    def test_spatial_weight_scale(self, rand_batch):
        pred, target = rand_batch
        l1 = CombinedLoss(self._cfg(spatial={"weight": 1.0}))(pred, target)["total"].item()
        l2 = CombinedLoss(self._cfg(spatial={"weight": 2.0}))(pred, target)["total"].item()
        assert l2 == pytest.approx(2.0 * l1, rel=1e-4)


# ─── Confidence Loss ──────────────────────────────────────────────────────────

class TestConfidenceLoss:
    def test_regression_mode(self):
        loss = ConfidenceLoss(mode="regression")
        confidence_pred = torch.tensor([[0.5], [0.8]])
        current_sample = torch.randn(2, 3, 8, 8)
        target = torch.randn(2, 3, 8, 8)
        result = loss(confidence_pred, current_sample, target)
        assert "confidence_loss" in result
        assert result["confidence_loss"].shape == torch.Size([])

    def test_binary_mode(self):
        loss = ConfidenceLoss(mode="binary")
        confidence_pred = torch.tensor([[0.5], [0.8]])
        current_sample = torch.randn(2, 3, 8, 8)
        target = torch.randn(2, 3, 8, 8)
        result = loss(confidence_pred, current_sample, target)
        assert "confidence_loss" in result

    def test_quality_target_in_range(self):
        loss = ConfidenceLoss(mode="regression", quality_metric="psnr")
        confidence_pred = torch.tensor([[0.5]])
        current_sample = torch.ones(1, 3, 8, 8) * 0.5
        target = torch.ones(1, 3, 8, 8) * 0.5
        result = loss(confidence_pred, current_sample, target)
        assert 0.0 <= result["quality_target"].item() <= 1.0

    def test_identical_images_high_quality(self):
        loss = ConfidenceLoss(mode="regression", quality_metric="mse")
        confidence_pred = torch.tensor([[0.99]])
        x = torch.ones(1, 3, 16, 16) * 0.5
        result = loss(confidence_pred, x, x)
        # MSE of identical images → quality ~1.0
        assert result["quality_target"].item() > 0.9


# ─── build_loss factory ──────────────────────────────────────────────────────

class TestBuildLoss:
    def test_build_default_combined(self):
        cfg = OmegaConf.create({
            "loss": {
                "spatial": {"name": "l2", "weight": 1.0},
                "frequency": {"enabled": False},
                "perceptual": {"enabled": False},
                "confidence": {"enabled": False},
            },
        })
        loss = build_loss(cfg)
        assert isinstance(loss, CombinedLoss)

    def test_build_with_frequency(self):
        cfg = OmegaConf.create({
            "loss": {
                "spatial": {"name": "l1", "weight": 1.0},
                "frequency": {"enabled": True, "weight": 0.1, "type": "fft_l1"},
                "perceptual": {"enabled": False},
                "confidence": {"enabled": False},
            },
        })
        loss = build_loss(cfg)
        assert isinstance(loss, CombinedLoss)
        assert loss.freq_enabled

    def test_build_forward(self, rand_batch):
        pred, target = rand_batch
        cfg = OmegaConf.create({
            "loss": {
                "spatial": {"name": "l2", "weight": 1.0},
                "frequency": {"enabled": False},
                "perceptual": {"enabled": False},
                "confidence": {"enabled": False},
            },
        })
        result = build_loss(cfg)(pred, target)
        assert "total" in result
        assert result["total"].shape == torch.Size([])

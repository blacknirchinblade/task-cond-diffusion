"""
tests.test_losses
==================
Unit tests for taskcond_diffusion.losses (Phase 6).

Coverage
--------
- MSELoss            : shape, correctness, reduction modes
- CharbonnierLoss    : shape, zero-input value, reduction modes, eps sensitivity
- FocalFrequencyLoss : shape, non-negative, patch_factor, perfect-prediction=0
- PerceptualLoss     : shape, frozen VGG params, layer_ids validation, repr
- CombinedLoss       : spatial-only, +frequency, +perceptual, cfg overrides
- build_loss factory : all name keys, unknown key error, cfg passthrough
"""

from __future__ import annotations

import pytest
import torch
from omegaconf import OmegaConf

from taskcond_diffusion.losses import (
    MSELoss,
    CharbonnierLoss,
    FocalFrequencyLoss,
    PerceptualLoss,
    CombinedLoss,
    build_loss,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture()
def rand_batch():
    """Return (pred, target) tensors of shape (2, 3, 64, 64)."""
    torch.manual_seed(0)
    return torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)


@pytest.fixture()
def zero_batch():
    """Return (pred=0, target=0) tensors."""
    return torch.zeros(2, 3, 64, 64), torch.zeros(2, 3, 64, 64)


@pytest.fixture()
def same_batch():
    """Return (pred, target) where pred == target (perfect prediction)."""
    x = torch.randn(2, 3, 64, 64)
    return x.clone(), x.clone()


# ===========================================================================
# MSELoss
# ===========================================================================

class TestMSELoss:
    def test_output_is_scalar(self, rand_batch):
        pred, target = rand_batch
        loss = MSELoss()(pred, target)
        assert loss.shape == torch.Size([])

    def test_value_mean_reduction(self):
        pred   = torch.ones(2, 3, 4, 4) * 2.0
        target = torch.ones(2, 3, 4, 4)
        loss   = MSELoss()(pred, target)
        assert torch.isclose(loss, torch.tensor(1.0))

    def test_perfect_prediction_zero(self, same_batch):
        pred, target = same_batch
        loss = MSELoss()(pred, target)
        assert loss.item() == pytest.approx(0.0, abs=1e-7)

    def test_sum_reduction(self):
        pred   = torch.ones(1, 1, 2, 2) * 2.0
        target = torch.zeros(1, 1, 2, 2)
        loss   = MSELoss(reduction="sum")(pred, target)
        assert torch.isclose(loss, torch.tensor(4.0 * 4.0))  # sum of (2-0)^2 over 4 elements

    def test_invalid_reduction_raises(self):
        with pytest.raises(ValueError, match="reduction"):
            MSELoss(reduction="none")

    def test_repr(self):
        assert "MSELoss" in repr(MSELoss())


# ===========================================================================
# CharbonnierLoss
# ===========================================================================

class TestCharbonnierLoss:
    def test_output_is_scalar(self, rand_batch):
        pred, target = rand_batch
        loss = CharbonnierLoss()(pred, target)
        assert loss.shape == torch.Size([])

    def test_zero_zero_equals_eps(self, zero_batch):
        """At zero residual, loss = mean(sqrt(0 + eps^2)) = eps."""
        pred, target = zero_batch
        eps = 1e-3
        loss = CharbonnierLoss(eps=eps)(pred, target)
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

    def test_sum_reduction(self):
        z = torch.zeros(2, 3, 4, 4)
        eps = 1e-3
        mean_loss = CharbonnierLoss(eps=eps, reduction="mean")(z, z).item()
        sum_loss  = CharbonnierLoss(eps=eps, reduction="sum")(z, z).item()
        n = 2 * 3 * 4 * 4
        assert sum_loss == pytest.approx(mean_loss * n, rel=1e-4)

    def test_invalid_reduction_raises(self):
        with pytest.raises(ValueError, match="reduction"):
            CharbonnierLoss(reduction="none")

    def test_non_negative(self, rand_batch):
        pred, target = rand_batch
        assert CharbonnierLoss()(pred, target).item() >= 0.0

    def test_repr(self):
        assert "CharbonnierLoss" in repr(CharbonnierLoss())


# ===========================================================================
# FocalFrequencyLoss
# ===========================================================================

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
        assert loss.item() == pytest.approx(0.0, abs=1e-5)

    def test_patch_factor_2(self, rand_batch):
        pred, target = rand_batch
        loss = FocalFrequencyLoss(patch_factor=2)(pred, target)
        assert loss.shape == torch.Size([])

    def test_loss_weight_scaling(self, rand_batch):
        pred, target = rand_batch
        l1 = FocalFrequencyLoss(loss_weight=1.0)(pred, target).item()
        l2 = FocalFrequencyLoss(loss_weight=2.0)(pred, target).item()
        assert l2 == pytest.approx(2.0 * l1, rel=1e-4)

    def test_invalid_patch_factor_raises(self, rand_batch):
        pred, target = rand_batch
        with pytest.raises(ValueError, match="divisible"):
            FocalFrequencyLoss(patch_factor=3)(pred, target)

    def test_repr(self):
        assert "FocalFrequencyLoss" in repr(FocalFrequencyLoss())

    def test_alpha_1_and_2_differ(self, rand_batch):
        pred, target = rand_batch
        l1 = FocalFrequencyLoss(alpha=1.0)(pred, target).item()
        l2 = FocalFrequencyLoss(alpha=2.0)(pred, target).item()
        assert l1 != pytest.approx(l2, rel=1e-3)


# ===========================================================================
# PerceptualLoss
# ===========================================================================

class TestPerceptualLoss:
    @pytest.fixture(autouse=True)
    def skip_no_torchvision(self):
        pytest.importorskip("torchvision")

    def test_output_is_scalar(self, rand_batch):
        pred, target = rand_batch
        loss = PerceptualLoss(layer_ids=[3])(pred, target)
        assert loss.shape == torch.Size([])

    def test_vgg_params_frozen(self):
        pl = PerceptualLoss(layer_ids=[3])
        for param in pl.vgg_slices.parameters():
            assert not param.requires_grad

    def test_perfect_prediction_near_zero(self, same_batch):
        pred, target = same_batch
        loss = PerceptualLoss(layer_ids=[3])(pred, target)
        assert loss.item() == pytest.approx(0.0, abs=1e-4)

    def test_loss_weight(self, rand_batch):
        pred, target = rand_batch
        l1 = PerceptualLoss(layer_ids=[3], loss_weight=0.1)(pred, target).item()
        l2 = PerceptualLoss(layer_ids=[3], loss_weight=0.2)(pred, target).item()
        assert l2 == pytest.approx(2.0 * l1, rel=1e-4)

    def test_multi_layer(self, rand_batch):
        pred, target = rand_batch
        loss = PerceptualLoss(layer_ids=[3, 8])(pred, target)
        assert loss.shape == torch.Size([])

    def test_weights_length_mismatch_raises(self):
        with pytest.raises(ValueError, match="len"):
            PerceptualLoss(layer_ids=[3, 8], weights=[1.0])

    def test_non_negative(self, rand_batch):
        pred, target = rand_batch
        loss = PerceptualLoss(layer_ids=[3])(pred, target)
        assert loss.item() >= 0.0

    def test_repr(self):
        assert "PerceptualLoss" in repr(PerceptualLoss(layer_ids=[3]))


# ===========================================================================
# CombinedLoss
# ===========================================================================

class TestCombinedLoss:
    def _cfg(self, **overrides):
        base = {
            "spatial":    {"type": "mse", "weight": 1.0},
            "frequency":  {"enabled": False},
            "perceptual": {"enabled": False},
        }
        base.update(overrides)
        return OmegaConf.create(base)

    def test_spatial_only_scalar(self, rand_batch):
        pred, target = rand_batch
        fn = CombinedLoss(self._cfg())
        loss = fn(pred, target)
        assert loss.shape == torch.Size([])

    def test_spatial_charbonnier(self, rand_batch):
        pred, target = rand_batch
        cfg = self._cfg(spatial={"type": "charbonnier", "weight": 1.0})
        loss = CombinedLoss(cfg)(pred, target)
        assert loss.shape == torch.Size([])

    def test_with_frequency(self, rand_batch):
        pred, target = rand_batch
        cfg = self._cfg(frequency={"enabled": True, "weight": 0.1, "alpha": 1.0})
        loss = CombinedLoss(cfg)(pred, target)
        assert loss.shape == torch.Size([])

    def test_frequency_increases_loss(self, rand_batch):
        pred, target = rand_batch
        spatial_only    = CombinedLoss(self._cfg())(pred, target).item()
        with_frequency  = CombinedLoss(
            self._cfg(frequency={"enabled": True, "weight": 0.1, "alpha": 1.0})
        )(pred, target).item()
        # Adding a non-negative term should increase (or equal) the loss
        assert with_frequency >= spatial_only - 1e-6

    def test_perfect_pred_near_zero_no_perceptual(self, same_batch):
        pred, target = same_batch
        cfg = self._cfg(frequency={"enabled": True, "weight": 0.1, "alpha": 1.0})
        loss = CombinedLoss(cfg)(pred, target)
        assert loss.item() == pytest.approx(0.0, abs=1e-4)

    def test_unknown_spatial_type_raises(self):
        cfg = OmegaConf.create({"spatial": {"type": "l_infinity"}})
        with pytest.raises(ValueError, match="unknown spatial type"):
            CombinedLoss(cfg)

    def test_spatial_weight_scale(self, rand_batch):
        pred, target = rand_batch
        l1 = CombinedLoss(self._cfg(spatial={"type": "mse", "weight": 1.0}))(pred, target).item()
        l2 = CombinedLoss(self._cfg(spatial={"type": "mse", "weight": 2.0}))(pred, target).item()
        assert l2 == pytest.approx(2.0 * l1, rel=1e-4)

    def test_repr(self):
        assert "CombinedLoss" in repr(CombinedLoss(self._cfg()))

    @pytest.mark.skipif(
        not pytest.importorskip("torchvision", reason="torchvision required"),
        reason="torchvision not installed",
    )
    def test_with_perceptual(self, rand_batch):
        pred, target = rand_batch
        cfg = self._cfg(perceptual={"enabled": True, "weight": 0.05, "layer_ids": [3]})
        loss = CombinedLoss(cfg)(pred, target)
        assert loss.shape == torch.Size([])


# ===========================================================================
# build_loss factory
# ===========================================================================

class TestBuildLoss:
    def test_build_mse(self):
        cfg  = OmegaConf.create({"name": "mse"})
        loss = build_loss(cfg)
        assert isinstance(loss, MSELoss)

    def test_build_charbonnier(self):
        cfg  = OmegaConf.create({"name": "charbonnier", "eps": 1e-3})
        loss = build_loss(cfg)
        assert isinstance(loss, CharbonnierLoss)
        assert loss.eps == pytest.approx(1e-3)

    def test_build_focal_freq(self):
        cfg  = OmegaConf.create({"name": "focal_freq", "weight": 0.5, "alpha": 1.0})
        loss = build_loss(cfg)
        assert isinstance(loss, FocalFrequencyLoss)

    def test_build_combined_default(self):
        cfg  = OmegaConf.create({"name": "combined"})
        loss = build_loss(cfg)
        assert isinstance(loss, CombinedLoss)

    def test_build_combined_with_spatial(self):
        cfg = OmegaConf.create({
            "name": "combined",
            "spatial": {"type": "charbonnier"},
            "frequency": {"enabled": False},
            "perceptual": {"enabled": False},
        })
        loss = build_loss(cfg)
        assert isinstance(loss, CombinedLoss)
        assert isinstance(loss.spatial_loss, CharbonnierLoss)

    def test_unknown_name_raises(self):
        cfg = OmegaConf.create({"name": "l_infinity_norm"})
        with pytest.raises(ValueError, match="unknown loss"):
            build_loss(cfg)

    def test_build_mse_forward(self, rand_batch):
        pred, target = rand_batch
        cfg  = OmegaConf.create({"name": "mse"})
        loss = build_loss(cfg)(pred, target)
        assert loss.shape == torch.Size([])

    def test_build_charbonnier_forward(self, rand_batch):
        pred, target = rand_batch
        cfg  = OmegaConf.create({"name": "charbonnier"})
        loss = build_loss(cfg)(pred, target)
        assert loss.shape == torch.Size([])

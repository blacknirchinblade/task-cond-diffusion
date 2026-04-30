"""
tests/test_degradations.py
===========================
Unit tests for degradation operators.

Tests the numpy-based degradation classes from degradation_engine.py
and the torch-based pipeline from pipeline.py.

Run::

    cd TaskCondDiff
    pytest tests/test_degradations.py -v
"""

import pytest
import numpy as np
import torch
from omegaconf import OmegaConf

from data.degradations import (
    GaussianNoiseDegradation,
    PoissonNoiseDegradation,
    SaltPepperDegradation,
    JPEGDegradation,
    MotionBlurDegradation,
    DownsampleDegradation,
    LowLightDegradation,
    GaussianBlurDegradation,
    BicubicDownsampleDegradation,
    DegradationPipeline,
    TASK_ID_TO_NAME,
    TASK_NAME_TO_ID,
)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def rand_image(C: int = 3, H: int = 64, W: int = 64) -> np.ndarray:
    """Random float32 image in [0, 1], HWC format (numpy-based degradations)."""
    return np.random.rand(H, W, C).astype(np.float32)


def rand_image_chw(C: int = 3, H: int = 64, W: int = 64) -> torch.Tensor:
    """Random float32 image in [0, 1], CHW format (torch-based degradations)."""
    return torch.rand(C, H, W, dtype=torch.float32)


# ─── Task ID Mapping ──────────────────────────────────────────────────────────

class TestTaskMapping:
    def test_id_to_name_coverage(self) -> None:
        assert set(TASK_ID_TO_NAME.values()) == {
            "denoise", "deblur", "superres", "lowlight"
        }

    def test_name_to_id_inverse(self) -> None:
        for task_id, name in TASK_ID_TO_NAME.items():
            assert TASK_NAME_TO_ID[name] == task_id


# ─── Noise Degradations (numpy-based) ────────────────────────────────────────

class TestGaussianNoise:
    def test_output_shape(self) -> None:
        cfg = OmegaConf.create({"sigma_range": [10, 50]})
        deg = GaussianNoiseDegradation(cfg)
        img = rand_image()
        out = deg(img)
        assert out.shape == img.shape

    def test_output_range(self) -> None:
        cfg = OmegaConf.create({"sigma_range": [10, 50]})
        deg = GaussianNoiseDegradation(cfg)
        out = deg(rand_image())
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_noisy_differs_from_clean(self) -> None:
        cfg = OmegaConf.create({"sigma_range": [50, 50]})
        deg = GaussianNoiseDegradation(cfg)
        img = rand_image()
        out = deg(img)
        assert not np.allclose(out, img)


class TestPoissonNoise:
    def test_output_shape_and_range(self) -> None:
        cfg = OmegaConf.create({"poisson_scale_range": [0.1, 1.0]})
        deg = PoissonNoiseDegradation(cfg)
        img = rand_image()
        out = deg(img)
        assert out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0


class TestSaltPepper:
    def test_output_shape_and_range(self) -> None:
        cfg = OmegaConf.create({"salt_pepper_prob_range": [0.05, 0.1]})
        deg = SaltPepperDegradation(cfg)
        img = rand_image()
        out = deg(img)
        assert out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_corrupted_pixels_are_0_or_1(self) -> None:
        cfg = OmegaConf.create({"salt_pepper_prob_range": [0.5, 0.5]})
        deg = SaltPepperDegradation(cfg)
        img = np.full((32, 32, 3), 0.5, dtype=np.float32)
        out = deg(img)
        changed = out != img
        if changed.any():
            changed_vals = out[changed]
            assert ((changed_vals == 0.0) | (changed_vals == 1.0)).all()


class TestJPEGDegradation:
    def test_output_shape_and_range(self) -> None:
        cfg = OmegaConf.create({"jpeg_quality_range": [10, 95]})
        deg = JPEGDegradation(cfg)
        img = rand_image()
        out = deg(img)
        assert out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_low_quality_degrades(self) -> None:
        cfg = OmegaConf.create({"jpeg_quality_range": [5, 10]})
        deg = JPEGDegradation(cfg)
        img = rand_image()
        out = deg(img)
        mse = np.mean((out - img) ** 2)
        assert mse > 1e-4


# ─── Blur Degradations (numpy-based) ─────────────────────────────────────────

class TestMotionBlur:
    def test_output_shape_and_range(self) -> None:
        cfg = OmegaConf.create({"kernel_size_range": [7, 15], "angle_range": [0, 180]})
        deg = MotionBlurDegradation(cfg)
        img = rand_image()
        out = deg(img)
        assert out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0


# ─── Super-Resolution Degradations ────────────────────────────────────────────

class TestDownsampleDegradation:
    def test_output_shape(self) -> None:
        cfg = OmegaConf.create({"scale_factors": [4], "downsampling": "bicubic"})
        deg = DownsampleDegradation(cfg)
        img = rand_image(H=64, W=64)
        out = deg(img)
        assert out.shape == img.shape  # downsample then upsample back

    def test_output_range(self) -> None:
        cfg = OmegaConf.create({"scale_factors": [4], "downsampling": "bicubic"})
        deg = DownsampleDegradation(cfg)
        out = deg(rand_image(H=64, W=64))
        # Bicubic interpolation can produce significant overshoot on random data
        assert out.min() >= -0.5 and out.max() <= 1.5


# ─── Low-Light Degradation ────────────────────────────────────────────────────

class TestLowLightDegradation:
    def test_output_shape_and_range(self) -> None:
        cfg = OmegaConf.create({
            "gamma_range": [1.5, 3.0], "exposure_range": [0.3, 0.7]
        })
        deg = LowLightDegradation(cfg)
        img = rand_image()
        out = deg(img)
        assert out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_output_is_darker(self) -> None:
        cfg = OmegaConf.create({
            "gamma_range": [3.0, 3.0], "exposure_range": [0.1, 0.1]
        })
        deg = LowLightDegradation(cfg)
        img = np.full((32, 32, 3), 0.5, dtype=np.float32)
        out = deg(img)
        assert out.mean() < img.mean()


# ─── Torch-based Degradations (blur, downsample) ─────────────────────────────

class TestGaussianBlurTorch:
    def test_output_shape_and_range(self) -> None:
        cfg = OmegaConf.create({"sigma_min": 0.5, "sigma_max": 5.0})
        deg = GaussianBlurDegradation(cfg)
        img = rand_image_chw()
        out, meta = deg(img)
        assert out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0
        assert meta["blur_type"] == "gaussian"
        assert "sigma" in meta


class TestBicubicDownsampleTorch:
    def test_upsampled_shape(self) -> None:
        cfg = OmegaConf.create({
            "scale": 4, "mode": "bicubic", "return_upsampled": True,
        })
        deg = BicubicDownsampleDegradation(cfg)
        img = rand_image_chw(H=64, W=64)
        out, meta = deg(img)
        assert out.shape == img.shape

    def test_lr_shape(self) -> None:
        cfg = OmegaConf.create({
            "scale": 4, "mode": "area", "return_upsampled": False,
        })
        deg = BicubicDownsampleDegradation(cfg)
        img = rand_image_chw(H=64, W=64)
        out, meta = deg(img)
        assert out.shape == (3, 16, 16)

    def test_metadata(self) -> None:
        cfg = OmegaConf.create({
            "scale": 4, "mode": "bicubic", "return_upsampled": True,
        })
        deg = BicubicDownsampleDegradation(cfg)
        _, meta = deg(rand_image_chw(H=64, W=64))
        assert meta["scale"] == 4


# ─── DegradationPipeline Factory ──────────────────────────────────────────────

class TestDegradationPipeline:
    def test_build_denoise_gaussian(self) -> None:
        cfg = OmegaConf.create({
            "denoise": {"noise_type": "gaussian", "sigma_min": 10, "sigma_max": 50},
        })
        pipeline = DegradationPipeline.build("denoise", cfg)
        img = rand_image_chw()
        out, meta = pipeline(img)
        assert isinstance(out, torch.Tensor)
        assert isinstance(meta, dict)
        assert out.shape == img.shape

    def test_build_deblur_motion(self) -> None:
        cfg = OmegaConf.create({
            "deblur": {"blur_type": "motion", "kernel_min": 13, "kernel_max": 21},
        })
        pipeline = DegradationPipeline.build("deblur", cfg)
        img = rand_image_chw(H=64, W=64)
        out, meta = pipeline(img)
        assert out.shape == img.shape
        assert meta["blur_type"] == "motion"

    def test_build_superres(self) -> None:
        cfg = OmegaConf.create({
            "superres": {"scale": 4, "mode": "bicubic", "return_upsampled": True},
        })
        pipeline = DegradationPipeline.build("superres", cfg)
        img = rand_image_chw(H=64, W=64)
        out, meta = pipeline(img)
        assert out.shape == img.shape
        assert meta["scale"] == 4

    def test_build_lowlight_synthetic(self) -> None:
        cfg = OmegaConf.create({
            "lowlight": {"lowlight_type": "synthetic",
                         "gamma_min": 1.5, "gamma_max": 3.0,
                         "exposure_min": 0.3, "exposure_max": 0.7},
        })
        pipeline = DegradationPipeline.build("lowlight", cfg)
        img = rand_image_chw()
        out, meta = pipeline(img)
        assert out.shape == img.shape

    def test_unknown_task_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown task"):
            DegradationPipeline.build("unknown_task", OmegaConf.create({}))

    def test_repr_includes_task(self) -> None:
        cfg = OmegaConf.create({
            "denoise": {"noise_type": "gaussian", "sigma_min": 10, "sigma_max": 50},
        })
        pipeline = DegradationPipeline.build("denoise", cfg)
        assert "denoise" in repr(pipeline)

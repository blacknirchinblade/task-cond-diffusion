"""
tests/test_degradations.py
===========================
Unit tests for all degradation operators and the DegradationPipeline factory.

Run::

    conda activate aip_diffusion
    cd TaskCondDiff
    pytest tests/test_degradations.py -v
"""

import pytest
import torch
from omegaconf import OmegaConf

from taskcond_diffusion.data.degradations import (
    BicubicDownsampleDegradation,
    DegradationPipeline,
    GaussianBlurDegradation,
    GaussianNoiseDegradation,
    JPEGDegradation,
    LowLightDegradation,
    MotionBlurDegradation,
    PoissonNoiseDegradation,
    SaltPepperDegradation,
    TASK_ID_TO_NAME,
    TASK_NAME_TO_ID,
)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def rand_image(C: int = 3, H: int = 64, W: int = 64) -> torch.Tensor:
    """Random float32 image in [0, 1]."""
    return torch.rand(C, H, W, dtype=torch.float32)


# ─── Task ID Mapping ─────────────────────────────────────────────────────────


class TestTaskMapping:
    def test_id_to_name_coverage(self) -> None:
        """All 4 tasks must be mapped."""
        assert set(TASK_ID_TO_NAME.values()) == {
            "denoise", "deblur", "superres", "lowlight"
        }

    def test_name_to_id_inverse(self) -> None:
        """TASK_NAME_TO_ID must be the exact inverse of TASK_ID_TO_NAME."""
        for task_id, name in TASK_ID_TO_NAME.items():
            assert TASK_NAME_TO_ID[name] == task_id


# ─── Noise Degradations ───────────────────────────────────────────────────────


class TestGaussianNoise:
    def test_output_shape(self) -> None:
        deg = GaussianNoiseDegradation(OmegaConf.create({}))
        img = rand_image()
        out, _ = deg(img)
        assert out.shape == img.shape

    def test_output_range(self) -> None:
        deg = GaussianNoiseDegradation(OmegaConf.create({}))
        out, _ = deg(rand_image())
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_metadata_keys(self) -> None:
        deg = GaussianNoiseDegradation(OmegaConf.create({}))
        _, meta = deg(rand_image())
        assert "sigma" in meta and "noise_type" in meta
        assert meta["noise_type"] == "gaussian"

    def test_fixed_sigma(self) -> None:
        cfg = OmegaConf.create({"sigma_fixed": 25.0})
        deg = GaussianNoiseDegradation(cfg)
        _, meta = deg(rand_image())
        assert meta["sigma"] == pytest.approx(25.0)

    def test_noisy_differs_from_clean(self) -> None:
        deg = GaussianNoiseDegradation(OmegaConf.create({"sigma_min": 50, "sigma_max": 50}))
        img = rand_image()
        out, _ = deg(img)
        assert not torch.allclose(out, img)


class TestPoissonNoise:
    def test_output_shape_and_range(self) -> None:
        deg = PoissonNoiseDegradation(OmegaConf.create({}))
        img = rand_image()
        out, meta = deg(img)
        assert out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_metadata(self) -> None:
        deg = PoissonNoiseDegradation(OmegaConf.create({}))
        _, meta = deg(rand_image())
        assert "peak" in meta and meta["noise_type"] == "poisson"


class TestSaltPepper:
    def test_output_shape_and_range(self) -> None:
        deg = SaltPepperDegradation(OmegaConf.create({}))
        img = rand_image()
        out, _ = deg(img)
        assert out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_corrupted_pixels_are_0_or_1(self) -> None:
        """Salt-and-pepper pixels should be exactly 0 or 1."""
        cfg = OmegaConf.create({"prob_fixed": 0.5})
        deg = SaltPepperDegradation(cfg)
        img = torch.full((3, 32, 32), 0.5)  # uniform grey
        out, _ = deg(img)
        # Pixels that changed must be 0.0 or 1.0
        changed = out != img
        if changed.any():
            changed_vals = out[changed]
            assert ((changed_vals == 0.0) | (changed_vals == 1.0)).all()


class TestJPEGDegradation:
    def test_output_shape_and_range(self) -> None:
        deg = JPEGDegradation(OmegaConf.create({}))
        img = rand_image()
        out, meta = deg(img)
        assert out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_metadata(self) -> None:
        deg = JPEGDegradation(OmegaConf.create({}))
        _, meta = deg(rand_image())
        assert "quality" in meta and meta["noise_type"] == "jpeg"

    def test_low_quality_degrades(self) -> None:
        """Low quality JPEG must produce noticeable artefacts (MSE > 0)."""
        cfg = OmegaConf.create({"quality_fixed": 5})
        deg = JPEGDegradation(cfg)
        img = rand_image()
        out, _ = deg(img)
        mse = (out - img).pow(2).mean().item()
        assert mse > 1e-4


# ─── Blur Degradations ────────────────────────────────────────────────────────


class TestMotionBlur:
    def test_output_shape_and_range(self) -> None:
        cfg = OmegaConf.create({"kernel_min": 7, "kernel_max": 15})
        deg = MotionBlurDegradation(cfg)
        img = rand_image()
        out, meta = deg(img)
        assert out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_metadata(self) -> None:
        cfg = OmegaConf.create({"kernel_min": 7, "kernel_max": 15})
        deg = MotionBlurDegradation(cfg)
        _, meta = deg(rand_image())
        assert "kernel_size" in meta and "angle" in meta
        assert meta["blur_type"] == "motion"

    def test_kernel_size_is_odd(self) -> None:
        cfg = OmegaConf.create({"kernel_min": 7, "kernel_max": 15})
        deg = MotionBlurDegradation(cfg)
        for _ in range(5):
            _, meta = deg(rand_image())
            assert meta["kernel_size"] % 2 == 1


class TestGaussianBlur:
    def test_output_shape_and_range(self) -> None:
        deg = GaussianBlurDegradation(OmegaConf.create({}))
        img = rand_image()
        out, meta = deg(img)
        assert out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_metadata(self) -> None:
        deg = GaussianBlurDegradation(OmegaConf.create({}))
        _, meta = deg(rand_image())
        assert meta["blur_type"] == "gaussian" and "sigma" in meta


# ─── Super-Resolution Degradation ────────────────────────────────────────────


class TestBicubicDownsample:
    @pytest.mark.parametrize("scale", [2, 4])
    def test_upsampled_shape(self, scale: int) -> None:
        """With return_upsampled=True, output must match input resolution."""
        cfg = OmegaConf.create({"scale": scale, "mode": "bicubic", "return_upsampled": True})
        deg = BicubicDownsampleDegradation(cfg)
        img = rand_image(H=64, W=64)
        out, _ = deg(img)
        assert out.shape == img.shape

    @pytest.mark.parametrize("scale", [2, 4])
    def test_lr_shape(self, scale: int) -> None:
        """With return_upsampled=False, output must be scale× smaller."""
        cfg = OmegaConf.create({"scale": scale, "mode": "area", "return_upsampled": False})
        deg = BicubicDownsampleDegradation(cfg)
        img = rand_image(H=64, W=64)
        out, _ = deg(img)
        assert out.shape == (3, 64 // scale, 64 // scale)

    def test_output_range(self) -> None:
        cfg = OmegaConf.create({"scale": 4, "mode": "bicubic", "return_upsampled": True})
        deg = BicubicDownsampleDegradation(cfg)
        out, _ = deg(rand_image(H=64, W=64))
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_metadata(self) -> None:
        cfg = OmegaConf.create({"scale": 4, "mode": "bicubic", "return_upsampled": True})
        deg = BicubicDownsampleDegradation(cfg)
        _, meta = deg(rand_image(H=64, W=64))
        assert meta["scale"] == 4 and "lr_size" in meta


# ─── Low-Light Degradation ───────────────────────────────────────────────────


class TestLowLightDegradation:
    def test_output_shape_and_range(self) -> None:
        deg = LowLightDegradation(OmegaConf.create({}))
        img = rand_image()
        out, _ = deg(img)
        assert out.shape == img.shape
        assert out.min() >= 0.0 and out.max() <= 1.0

    def test_output_is_darker(self) -> None:
        """Mean brightness must decrease after low-light degradation."""
        cfg = OmegaConf.create({
            "gamma_fixed": 3.0, "exposure_fixed": 0.1,
            "dark_noise_sigma": 0.0, "color_jitter": False,
        })
        deg = LowLightDegradation(cfg)
        img = torch.full((3, 32, 32), 0.5)
        out, _ = deg(img)
        assert out.mean() < img.mean()

    def test_metadata_keys(self) -> None:
        deg = LowLightDegradation(OmegaConf.create({}))
        _, meta = deg(rand_image())
        assert "gamma" in meta and "exposure" in meta


# ─── DegradationPipeline Factory ─────────────────────────────────────────────


class TestDegradationPipeline:
    @pytest.mark.parametrize(
        "task,extra_cfg",
        [
            ("denoise",  {"noise_type": "gaussian"}),
            ("deblur",   {"blur_type": "motion", "kernel_min": 7, "kernel_max": 13}),
            ("superres", {"scale": 4, "mode": "bicubic", "return_upsampled": True}),
            ("lowlight", {"lowlight_type": "synthetic"}),
        ],
    )
    def test_pipeline_build_and_call(self, task: str, extra_cfg: dict) -> None:
        """Pipeline must build and produce (Tensor, dict) without error."""
        cfg = OmegaConf.create({task: extra_cfg})
        pipeline = DegradationPipeline.build(task, cfg)
        img = rand_image(H=64, W=64)
        out, meta = pipeline(img)
        assert isinstance(out, torch.Tensor)
        assert isinstance(meta, dict)
        assert out.shape[0] == 3

    def test_unknown_task_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown task"):
            DegradationPipeline.build("unknown_task", OmegaConf.create({}))

    def test_mixed_noise_pipeline(self) -> None:
        """Mixed noise pipeline must iterate without error over many calls."""
        cfg = OmegaConf.create({"denoise": {"noise_type": "mixed"}})
        pipeline = DegradationPipeline.build("denoise", cfg)
        img = rand_image()
        for _ in range(10):
            out, meta = pipeline(img)
            assert out.shape == img.shape
            assert "noise_type" in meta

    def test_repr_includes_task(self) -> None:
        cfg = OmegaConf.create({"denoise": {"noise_type": "gaussian"}})
        pipeline = DegradationPipeline.build("denoise", cfg)
        assert "denoise" in repr(pipeline)

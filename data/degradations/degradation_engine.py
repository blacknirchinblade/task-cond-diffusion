"""Degradation engine for generating synthetic degraded images.

Provides a unified interface for applying various image degradations including
Gaussian noise, Poisson noise, motion blur, downsampling, low-light simulation,
JPEG compression artifacts, and salt-and-pepper noise. All parameters are
config-driven with no hardcoded values.

Reference:
    - Palette (Saharia et al., SIGGRAPH 2022) for degradation setup
    - All-in-One (Li et al., CVPR 2022) for mixed degradation strategy
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Optional

import cv2
import numpy as np
import torch
from omegaconf import DictConfig


class BaseDegradation(ABC):
    """Abstract base class for all image degradation operations.

    Args:
        config: Degradation-specific configuration from OmegaConf.
    """

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    @abstractmethod
    def __call__(self, image: np.ndarray) -> np.ndarray:
        """Apply degradation to a clean image.

        Args:
            image: Clean image as float32 numpy array in [0, 1] range, shape (H, W, C).

        Returns:
            Degraded image as float32 numpy array in [0, 1] range, shape (H, W, C).
        """
        ...


class GaussianNoiseDegradation(BaseDegradation):
    """Adds Gaussian noise with sigma uniformly sampled from a configured range.

    Config keys:
        sigma_range: List[float] — [min_sigma, max_sigma] in pixel intensity scale [0, 255].
    """

    def __call__(self, image: np.ndarray) -> np.ndarray:
        sigma_min, sigma_max = self.config.sigma_range
        sigma = random.uniform(sigma_min, sigma_max) / 255.0
        noise = np.random.randn(*image.shape).astype(np.float32) * sigma
        return np.clip(image + noise, 0.0, 1.0)


class PoissonNoiseDegradation(BaseDegradation):
    """Adds Poisson noise scaled by a configurable intensity factor.

    Config keys:
        poisson_scale_range: List[float] — [min_scale, max_scale] controlling noise intensity.
    """

    def __call__(self, image: np.ndarray) -> np.ndarray:
        scale_min, scale_max = self.config.poisson_scale_range
        scale = random.uniform(scale_min, scale_max)
        noisy = np.random.poisson(image * 255.0 * scale) / (255.0 * scale)
        return np.clip(noisy.astype(np.float32), 0.0, 1.0)


class SaltPepperDegradation(BaseDegradation):
    """Adds salt-and-pepper noise with a configurable probability.

    Config keys:
        salt_pepper_prob_range: List[float] — [min_prob, max_prob] for noise density.
    """

    def __call__(self, image: np.ndarray) -> np.ndarray:
        prob_min, prob_max = self.config.salt_pepper_prob_range
        prob = random.uniform(prob_min, prob_max)
        noisy = image.copy()
        mask = np.random.random(image.shape[:2])
        noisy[mask < prob / 2] = 0.0
        noisy[mask > 1 - prob / 2] = 1.0
        return noisy


class JPEGDegradation(BaseDegradation):
    """Simulates JPEG compression artifacts by encoding and decoding with OpenCV.

    Config keys:
        jpeg_quality_range: List[int] — [min_quality, max_quality] for JPEG quality factor.
    """

    def __call__(self, image: np.ndarray) -> np.ndarray:
        q_min, q_max = self.config.jpeg_quality_range
        quality = random.randint(q_min, q_max)
        img_uint8 = (image * 255.0).clip(0, 255).astype(np.uint8)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, encoded = cv2.imencode(".jpg", img_uint8, encode_param)
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        return decoded.astype(np.float32) / 255.0


class MotionBlurDegradation(BaseDegradation):
    """Applies synthetic motion blur using a linear kernel with random size and angle.

    Config keys:
        kernel_size_range: List[int] — [min_size, max_size] for kernel length in pixels.
        angle_range: List[float] — [min_angle, max_angle] in degrees.
    """

    def __call__(self, image: np.ndarray) -> np.ndarray:
        k_min, k_max = self.config.kernel_size_range
        a_min, a_max = self.config.angle_range
        kernel_size = random.randint(k_min, k_max)
        angle = random.uniform(a_min, a_max)
        kernel = self._create_motion_kernel(kernel_size, angle)
        blurred = cv2.filter2D(image, -1, kernel)
        return np.clip(blurred, 0.0, 1.0)

    @staticmethod
    def _create_motion_kernel(size: int, angle: float) -> np.ndarray:
        """Creates a linear motion blur kernel of given size and angle."""
        kernel = np.zeros((size, size), dtype=np.float32)
        center = size // 2
        kernel[center, :] = 1.0
        rotation_matrix = cv2.getRotationMatrix2D((center, center), angle, 1.0)
        kernel = cv2.warpAffine(kernel, rotation_matrix, (size, size))
        kernel = kernel / (kernel.sum() + 1e-8)
        return kernel


class DownsampleDegradation(BaseDegradation):
    """Downsamples the image by a random scale factor using bicubic interpolation.

    The image is first downsampled then upsampled back to original resolution to
    simulate low-resolution degradation for super-resolution tasks.

    Config keys:
        scale_factors: List[int] — available scale factors (e.g., [2, 3, 4]).
        downsampling: str — interpolation method ("bicubic", "bilinear", "nearest").
    """

    INTERPOLATION_MAP = {
        "bicubic": cv2.INTER_CUBIC,
        "bilinear": cv2.INTER_LINEAR,
        "nearest": cv2.INTER_NEAREST,
    }

    def __call__(self, image: np.ndarray) -> np.ndarray:
        scale = random.choice(self.config.scale_factors)
        h, w = image.shape[:2]
        interp = self.INTERPOLATION_MAP.get(self.config.downsampling, cv2.INTER_CUBIC)
        small = cv2.resize(image, (w // scale, h // scale), interpolation=interp)
        upscaled = cv2.resize(small, (w, h), interpolation=interp)
        return upscaled.astype(np.float32)


class LowLightDegradation(BaseDegradation):
    """Simulates low-light conditions via gamma correction and exposure reduction.

    Config keys:
        gamma_range: List[float] — [min_gamma, max_gamma] for gamma correction.
        exposure_range: List[float] — [min_exposure, max_exposure] as multiplier.
    """

    def __call__(self, image: np.ndarray) -> np.ndarray:
        g_min, g_max = self.config.gamma_range
        e_min, e_max = self.config.exposure_range
        gamma = random.uniform(g_min, g_max)
        exposure = random.uniform(e_min, e_max)
        darkened = np.power(image.clip(1e-8, 1.0), gamma) * exposure
        return np.clip(darkened.astype(np.float32), 0.0, 1.0)


class DegradationFactory:
    """Factory for creating degradation instances from config.

    Provides a unified interface to instantiate any degradation type
    by name, using the corresponding section of the data config.

    Args:
        config: The full data config containing degradation parameters.
    """

    REGISTRY: dict[str, type[BaseDegradation]] = {
        "gaussian": GaussianNoiseDegradation,
        "poisson": PoissonNoiseDegradation,
        "salt_pepper": SaltPepperDegradation,
        "jpeg": JPEGDegradation,
        "motion_blur": MotionBlurDegradation,
        "downsample": DownsampleDegradation,
        "lowlight": LowLightDegradation,
    }

    def __init__(self, config: DictConfig) -> None:
        self.config = config

    def create(self, name: str) -> BaseDegradation:
        """Creates a degradation instance by registered name.

        Args:
            name: Degradation type name (must be in REGISTRY).

        Returns:
            Instantiated degradation object.

        Raises:
            ValueError: If name is not registered.
        """
        if name not in self.REGISTRY:
            raise ValueError(
                f"Unknown degradation '{name}'. Available: {list(self.REGISTRY.keys())}"
            )
        return self.REGISTRY[name](self.config)


class MixedDegradation:
    """Applies a random composition of multiple degradation types.

    Used for noise-robust training (Extension 3) where multiple
    degradation types are randomly composed per sample.

    Args:
        config: Data config with degradation.robust section.
    """

    def __init__(self, config: DictConfig) -> None:
        robust_cfg = config.data.degradation.robust
        self.factory = DegradationFactory(robust_cfg)
        self.noise_types = list(robust_cfg.noise_types)

    def __call__(
        self, image: np.ndarray, num_degradations: int = 1
    ) -> np.ndarray:
        """Applies a random subset of degradations sequentially.

        Args:
            image: Clean image as float32 array in [0, 1], shape (H, W, C).
            num_degradations: Number of degradations to compose. Sampled
                uniformly from [1, num_degradations] if > 1.

        Returns:
            Degraded image as float32 array in [0, 1].
        """
        n = random.randint(1, num_degradations)
        selected = random.sample(self.noise_types, min(n, len(self.noise_types)))
        result = image.copy()
        for noise_type in selected:
            degradation = self.factory.create(noise_type)
            result = degradation(result)
        return result

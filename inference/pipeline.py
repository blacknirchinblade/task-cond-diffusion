"""Optimized inference pipeline for trained diffusion models.

Provides a high-level API for running inference with optional optimizations:
- torch.compile for ~2x speedup on PyTorch 2.0+
- Mixed precision inference
- Batch processing utilities
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional, Union, Mapping

import torch
from torch import Tensor
import torch.nn as nn
from PIL import Image
import numpy as np

logger = logging.getLogger(__name__)


class InferencePipeline:
    """Optimized inference pipeline for diffusion models.

    Args:
        model: The diffusion model (TaskConditionedUNet or similar).
        diffusion: The diffusion process handler.
        device: Device to run inference on.
        use_compile: Whether to use torch.compile for speedup (PyTorch 2.0+).
        use_amp: Whether to use automatic mixed precision.
        compile_mode: Compilation mode ("default", "reduce-overhead", "max-autotune").
    """

    DEFAULT_TASK_IDS = {
        "denoise": 0,
        "deblur": 1,
        "superres": 2,
        "lowlight": 3,
    }

    def __init__(
        self,
        model: nn.Module,
        diffusion,
        device: Optional[torch.device] = None,
        use_compile: bool = False,
        use_amp: bool = True,
        compile_mode: str = "reduce-overhead",
        task_ids: Optional[Mapping[str, int]] = None,
    ) -> None:
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = use_amp
        self.compile_mode = compile_mode

        raw_task_ids = dict(task_ids) if task_ids is not None else dict(self.DEFAULT_TASK_IDS)
        self.task_ids: dict[str, int] = {
            str(name).lower(): int(task_id)
            for name, task_id in raw_task_ids.items()
        }
        if not self.task_ids:
            self.task_ids = dict(self.DEFAULT_TASK_IDS)
        self.task_names: list[str] = [
            name for name, _ in sorted(self.task_ids.items(), key=lambda kv: kv[1])
        ]
        self.valid_task_ids: set[int] = set(self.task_ids.values())

        # Move model to device
        self.model = model.to(self.device)
        self.model.eval()

        self.diffusion = diffusion

        # Apply torch.compile if requested and available
        self._compiled = False
        if use_compile:
            self._try_compile()

    def _try_compile(self) -> None:
        """Attempt to compile the model with torch.compile."""
        if not hasattr(torch, "compile"):
            logger.warning("torch.compile not available (requires PyTorch 2.0+)")
            return

        try:
            logger.info(f"Compiling model with mode='{self.compile_mode}'...")
            self.model = torch.compile(
                self.model,
                mode=self.compile_mode,
                fullgraph=False,  # Allow graph breaks for flexibility
            )
            self._compiled = True
            logger.info("Model compilation successful")
        except Exception as e:
            logger.warning(f"torch.compile failed: {e}. Using eager mode.")

    @property
    def is_compiled(self) -> bool:
        """Whether the model has been compiled."""
        return self._compiled

    def _preprocess_image(self, image: Union[Image.Image, np.ndarray, Tensor]) -> Tensor:
        """Convert input to normalized tensor.

        Args:
            image: Input image (PIL, numpy, or tensor).

        Returns:
            Tensor of shape (1, C, H, W) in [-1, 1] range.
        """
        if isinstance(image, Image.Image):
            image = np.array(image)

        if isinstance(image, np.ndarray):
            # Handle grayscale
            if image.ndim == 2:
                image = np.stack([image] * 3, axis=-1)
            # HWC -> CHW
            image = image.transpose(2, 0, 1)
            image = torch.from_numpy(image).float() / 255.0
        elif isinstance(image, Tensor):
            if image.ndim == 3:
                image = image.unsqueeze(0)
            # Assume [0, 1] if max > 1, normalize
            if image.max() > 1.0:
                image = image / 255.0

        # Normalize to [-1, 1]
        image = image * 2.0 - 1.0

        if image.ndim == 3:
            image = image.unsqueeze(0)

        return image.to(self.device, non_blocking=True)

    def _postprocess_image(self, tensor: Tensor) -> np.ndarray:
        """Convert output tensor to numpy array.

        Args:
            tensor: Output tensor in [-1, 1] range.

        Returns:
            Numpy array in [0, 255] range, uint8.
        """
        # Denormalize from [-1, 1] to [0, 1]
        tensor = (tensor + 1.0) / 2.0
        tensor = torch.clamp(tensor, 0.0, 1.0)

        # Move to CPU and convert
        array = tensor.squeeze(0).cpu().numpy()
        array = (array * 255.0).astype(np.uint8)

        # CHW -> HWC
        if array.ndim == 3:
            array = array.transpose(1, 2, 0)

        return array

    @torch.inference_mode()
    def restore(
        self,
        degraded_image: Union[Image.Image, np.ndarray, Tensor],
        task: Union[str, int],
        num_steps: Optional[int] = None,
        guidance_scale: float = 1.0,
        return_tensor: bool = False,
    ) -> Union[np.ndarray, Tensor, Image.Image]:
        """Restore a degraded image.

        Args:
            degraded_image: Input degraded image.
            task: Task name ("denoise", "deblur", "superres", "lowlight") or ID.
            num_steps: Number of diffusion steps (None for default).
            guidance_scale: Classifier-free guidance scale.
            return_tensor: If True, return tensor instead of numpy/PIL.

        Returns:
            Restored image as numpy array, tensor, or PIL Image.

        Raises:
            ValueError: If task is invalid or image format is unsupported.
            TypeError: If degraded_image is not a supported type.
        """
        # Validate input type
        if not isinstance(degraded_image, (Image.Image, np.ndarray, Tensor)):
            raise TypeError(
                f"Expected PIL Image, numpy array, or Tensor, got {type(degraded_image).__name__}"
            )

        # Convert task name to ID
        if isinstance(task, str):
            task = self.task_ids.get(task.lower())
            if task is None:
                raise ValueError(f"Unknown task. Available: {self.task_names}")
        elif isinstance(task, int):
            if task not in self.valid_task_ids:
                raise ValueError(
                    f"Task ID must be one of {sorted(self.valid_task_ids)}, got {task}"
                )

        # Preprocess input
        x_cond = self._preprocess_image(degraded_image)
        batch_size = x_cond.shape[0]

        # Validate image dimensions
        if x_cond.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B,C,H,W), got {x_cond.ndim}D")
        if x_cond.shape[1] != 3:
            raise ValueError(f"Expected 3-channel image, got {x_cond.shape[1]} channels")

        # Create task tensor
        task_id = torch.tensor([task] * batch_size, device=self.device)

        # Run diffusion sampling
        with torch.amp.autocast('cuda', enabled=self.use_amp):
            if hasattr(self.diffusion, "sample"):
                output = self.diffusion.sample(
                    model=self.model,
                    shape=x_cond.shape,
                    condition=x_cond,
                    task_id=task_id,
                )
            else:
                # Fallback: use reverse_process if sample not available
                output = self.diffusion.p_sample_loop(
                    model=self.model,
                    shape=x_cond.shape,
                    condition=x_cond,
                    task_id=task_id,
                    progress=False,
                )

        if return_tensor:
            return output

        # Postprocess to numpy
        result = self._postprocess_image(output)
        return result

    @torch.inference_mode()
    def restore_batch(
        self,
        images: list[Union[Image.Image, np.ndarray]],
        task: Union[str, int],
        batch_size: int = 4,
        **kwargs,
    ) -> list[np.ndarray]:
        """Restore multiple images efficiently.

        Args:
            images: List of input images.
            task: Task name or ID.
            batch_size: Processing batch size.
            **kwargs: Additional arguments passed to restore().

        Returns:
            List of restored images.
        """
        results = []

        for i in range(0, len(images), batch_size):
            batch = images[i : i + batch_size]

            # Stack batch
            tensors = [self._preprocess_image(img) for img in batch]
            batch_tensor = torch.cat(tensors, dim=0)

            # Process batch
            output = self.restore(
                batch_tensor, task, return_tensor=True, **kwargs
            )

            # Split and postprocess
            for j in range(output.shape[0]):
                results.append(self._postprocess_image(output[j : j + 1]))

        return results

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        model_cls,
        diffusion_cls,
        model_config: dict,
        diffusion_config: dict,
        **kwargs,
    ) -> "InferencePipeline":
        """Create pipeline from a saved checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file.
            model_cls: Model class to instantiate.
            diffusion_cls: Diffusion class to instantiate.
            model_config: Model configuration dict.
            diffusion_config: Diffusion configuration dict.
            **kwargs: Additional arguments for InferencePipeline.

        Returns:
            Configured InferencePipeline instance.
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location="cpu")

        checkpoint_task_ids: dict[str, int] | None = None
        config_blob = checkpoint.get("config") if isinstance(checkpoint, dict) else None
        if isinstance(config_blob, dict):
            dataset_cfg = config_blob.get("dataset", {})
            if isinstance(dataset_cfg, dict):
                raw_ids = dataset_cfg.get("task_ids", {})
                if isinstance(raw_ids, dict) and raw_ids:
                    checkpoint_task_ids = {
                        str(name).lower(): int(task_id)
                        for name, task_id in raw_ids.items()
                    }
        if checkpoint_task_ids and "task_ids" not in kwargs:
            kwargs["task_ids"] = checkpoint_task_ids

        # Create model and load weights
        model = model_cls(**model_config)

        # Handle different checkpoint formats
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        elif "ema_state_dict" in checkpoint:
            # Prefer EMA weights for inference
            model.load_state_dict(checkpoint["ema_state_dict"])
        else:
            model.load_state_dict(checkpoint)

        # Create diffusion process
        diffusion = diffusion_cls(**diffusion_config)

        return cls(model=model, diffusion=diffusion, **kwargs)


def create_inference_pipeline(
    checkpoint_path: str,
    device: str = "cuda",
    use_compile: bool = True,
    use_amp: bool = True,
) -> InferencePipeline:
    """Convenience function to create an inference pipeline.

    Args:
        checkpoint_path: Path to model checkpoint.
        device: Device string ("cuda" or "cpu").
        use_compile: Whether to use torch.compile.
        use_amp: Whether to use mixed precision.

    Returns:
        Configured InferencePipeline.
    """
    # Import model classes lazily to avoid circular imports
    from models.unet import TaskConditionedUNet
    from models.model_factory import build_model
    from diffusion.reverse_process import ReverseDiffusion
    from diffusion.schedule import DiffusionSchedule

    # Load checkpoint to get config
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint.get("config")
    if config is None:
        raise ValueError(
            "Checkpoint does not contain 'config'. "
            "Use from_checkpoint() with explicit config instead."
        )

    # Create model
    model = build_model(config)
    if "ema_state_dict" in checkpoint:
        from training.ema import EMA
        ema = EMA(model)
        ema.load_state_dict(checkpoint["ema_state_dict"])
        ema.apply_shadow(model)
    elif "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)

    # Create diffusion
    schedule = DiffusionSchedule(config)
    diffusion = ReverseDiffusion(schedule, config)

    return InferencePipeline(
        model=model,
        diffusion=diffusion,
        device=torch.device(device),
        use_compile=use_compile,
        use_amp=use_amp,
    )

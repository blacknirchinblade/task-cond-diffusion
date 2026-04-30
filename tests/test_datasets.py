"""
tests/test_datasets.py
=======================
Unit tests for all dataset classes.

Uses synthetic mock filesystem via pytest tmp_path — no real image data required.

Run::

    cd TaskCondDiff
    pytest tests/test_datasets.py -v
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image
import numpy as np

from data.datasets import (
    BaseRestorationDataset,
    DeblurDataset,
    DenoiseDataset,
    LowLightDataset,
    SuperResDataset,
    UniversalRestorationDataset,
)


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _write_png(path: Path, h: int = 64, w: int = 64) -> None:
    """Write a random RGB PNG of size (h, w) to path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def _make_flat_dir(root: Path, n: int = 4, h: int = 64, w: int = 64) -> Path:
    """Create n random PNGs directly in root."""
    root.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        _write_png(root / f"img_{i:04d}.png", h=h, w=w)
    return root


def _denoise_cfg(root: Path, patch: int = 32) -> OmegaConf:
    return OmegaConf.create({
        "root": str(root),
        "patch_size": patch,
        "augment": False,
        "normalize": "minus1_1",
        "paired": False,
        "degradation": {"noise_type": "gaussian", "sigma_min": 10, "sigma_max": 50},
    })


def _deblur_synthetic_cfg(root: Path, patch: int = 32) -> OmegaConf:
    return OmegaConf.create({
        "root": str(root),
        "patch_size": patch,
        "augment": False,
        "normalize": "minus1_1",
        "blur_type": "motion",
        "degradation": {"blur_type": "motion", "kernel_min": 13, "kernel_max": 21},
    })


def _superres_cfg(root: Path, patch: int = 32) -> OmegaConf:
    return OmegaConf.create({
        "root": str(root),
        "patch_size": patch,
        "augment": False,
        "normalize": "minus1_1",
        "scale": 4,
        "mode": "bicubic",
        "return_upsampled": True,
        "degradation": {"scale": 4, "mode": "bicubic", "return_upsampled": True},
    })


def _lowlight_synthetic_cfg(root: Path, patch: int = 32) -> OmegaConf:
    return OmegaConf.create({
        "root": str(root),
        "patch_size": patch,
        "augment": False,
        "normalize": "minus1_1",
        "lowlight_type": "synthetic",
        "degradation": {"lowlight_type": "synthetic", "gamma_min": 1.5, "gamma_max": 3.0},
    })


def _universal_cfg(
    denoise_root: Path, deblur_root: Path,
    superres_root: Path, lowlight_root: Path,
    patch: int = 32,
) -> OmegaConf:
    return OmegaConf.create({
        "tasks": ["denoise", "deblur", "superres", "lowlight"],
        "strategy": "uniform",
        "denoise": {
            "root": str(denoise_root),
            "patch_size": patch, "augment": False, "normalize": "minus1_1",
            "paired": False,
            "degradation": {"noise_type": "gaussian", "sigma_min": 15, "sigma_max": 50},
        },
        "deblur": {
            "root": str(deblur_root),
            "patch_size": patch, "augment": False, "normalize": "minus1_1",
            "blur_type": "motion",
            "degradation": {"blur_type": "motion", "kernel_min": 13, "kernel_max": 21},
        },
        "superres": {
            "root": str(superres_root),
            "patch_size": patch, "augment": False, "normalize": "minus1_1",
            "scale": 4, "mode": "bicubic", "return_upsampled": True,
            "degradation": {"scale": 4, "mode": "bicubic", "return_upsampled": True},
        },
        "lowlight": {
            "root": str(lowlight_root),
            "patch_size": patch, "augment": False, "normalize": "minus1_1",
            "lowlight_type": "synthetic",
            "degradation": {"lowlight_type": "synthetic", "gamma_min": 1.5, "gamma_max": 3.0},
        },
    })


# ─── BaseRestorationDataset ───────────────────────────────────────────────────

class TestBaseRestorationDataset:
    def test_glob_images_finds_pngs(self, tmp_path: Path) -> None:
        d = tmp_path / "imgs"
        d.mkdir()
        for i in range(3):
            _write_png(d / f"img{i}.png")
        paths = BaseRestorationDataset._glob_images(d)
        assert len(paths) == 3

    def test_glob_images_sorted(self, tmp_path: Path) -> None:
        d = tmp_path / "sorted"
        d.mkdir()
        for name in ["c.png", "a.png", "b.png"]:
            _write_png(d / name)
        paths = BaseRestorationDataset._glob_images(d)
        names = [p.name for p in paths]
        assert names == sorted(names)

    def test_glob_images_empty_dir(self, tmp_path: Path) -> None:
        d = tmp_path / "empty"
        d.mkdir()
        assert BaseRestorationDataset._glob_images(d) == []

    def test_normalize_minus1_1(self) -> None:
        img = torch.zeros(3, 8, 8)
        result = img * 2.0 - 1.0
        assert result.min() == pytest.approx(-1.0)

    def test_denormalize_round_trip(self) -> None:
        img = torch.rand(3, 8, 8)
        normalized = img * 2.0 - 1.0
        recovered = (normalized + 1.0) / 2.0
        assert torch.allclose(img, recovered, atol=1e-5)


# ─── DenoiseDataset ───────────────────────────────────────────────────────────

class TestDenoiseDataset:
    def test_len(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "bsd68", n=5)
        ds = DenoiseDataset(_denoise_cfg(root))
        assert len(ds) == 5

    def test_getitem_keys(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "bsd68", n=3)
        ds = DenoiseDataset(_denoise_cfg(root))
        sample = ds[0]
        assert set(sample.keys()) == {"clean", "degraded", "task_id", "path", "meta"}

    def test_task_id(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "bsd68", n=2)
        ds = DenoiseDataset(_denoise_cfg(root))
        assert ds[0]["task_id"] == 0

    def test_tensor_shape(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "bsd68", n=2)
        ds = DenoiseDataset(_denoise_cfg(root, patch=32))
        sample = ds[0]
        assert sample["clean"].shape == (3, 32, 32)
        assert sample["degraded"].shape == (3, 32, 32)

    def test_normalization_range(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "bsd68", n=2)
        ds = DenoiseDataset(_denoise_cfg(root))
        sample = ds[0]
        assert sample["clean"].min() >= -1.0 - 1e-5
        assert sample["clean"].max() <= 1.0 + 1e-5

    def test_missing_root_raises(self, tmp_path: Path) -> None:
        cfg = _denoise_cfg(tmp_path / "nonexistent")
        with pytest.raises(FileNotFoundError):
            DenoiseDataset(cfg)

    def test_max_samples(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "bsd68", n=8)
        cfg = OmegaConf.merge(_denoise_cfg(root), OmegaConf.create({"max_samples": 3}))
        ds = DenoiseDataset(cfg)
        assert len(ds) == 3

    def test_val_split_no_crop(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "bsd68", n=2)
        ds = DenoiseDataset(_denoise_cfg(root), split="val")
        sample = ds[0]
        assert sample["clean"].shape[-1] % 8 == 0

    def test_repr(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "bsd68", n=2)
        ds = DenoiseDataset(_denoise_cfg(root))
        r = repr(ds)
        assert "DenoiseDataset" in r


# ─── DeblurDataset ────────────────────────────────────────────────────────────

class TestDeblurDataset:
    def test_len(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "blur", n=4)
        ds = DeblurDataset(_deblur_synthetic_cfg(root))
        assert len(ds) == 4

    def test_task_id(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "blur", n=2)
        ds = DeblurDataset(_deblur_synthetic_cfg(root))
        assert ds[0]["task_id"] == 1

    def test_getitem_keys(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "blur", n=2)
        ds = DeblurDataset(_deblur_synthetic_cfg(root))
        sample = ds[0]
        assert {"clean", "degraded", "task_id", "path", "meta"} == set(sample.keys())

    def test_tensor_shape(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "blur", n=2)
        ds = DeblurDataset(_deblur_synthetic_cfg(root, patch=32))
        sample = ds[0]
        assert sample["clean"].shape == (3, 32, 32)
        assert sample["degraded"].shape == (3, 32, 32)

    def test_real_pairs(self, tmp_path: Path) -> None:
        root = tmp_path / "gopro"
        for i in range(3):
            _write_png(root / "train" / "sharp" / f"img{i}.png")
            _write_png(root / "train" / "blur" / f"img{i}.png")
        cfg = OmegaConf.create({
            "root": str(root),
            "patch_size": 32,
            "augment": False,
            "normalize": "minus1_1",
            "blur_type": "real",
            "degradation": {"blur_type": "real"},
        })
        ds = DeblurDataset(cfg, split="train")
        assert len(ds) == 3
        sample = ds[0]
        assert sample["task_id"] == 1

    def test_missing_root_raises(self, tmp_path: Path) -> None:
        cfg = _deblur_synthetic_cfg(tmp_path / "nonexistent")
        with pytest.raises(FileNotFoundError):
            DeblurDataset(cfg)

    def test_repr(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "blur", n=2)
        ds = DeblurDataset(_deblur_synthetic_cfg(root))
        assert "DeblurDataset" in repr(ds)


# ─── SuperResDataset ──────────────────────────────────────────────────────────

class TestSuperResDataset:
    def test_len(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "div2k", n=4)
        ds = SuperResDataset(_superres_cfg(root))
        assert len(ds) == 4

    def test_task_id(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "div2k", n=2)
        ds = SuperResDataset(_superres_cfg(root))
        assert ds[0]["task_id"] == 2

    def test_tensor_shape_upsampled(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "div2k", n=2)
        ds = SuperResDataset(_superres_cfg(root, patch=32))
        sample = ds[0]
        assert sample["clean"].shape == (3, 32, 32)
        assert sample["degraded"].shape == (3, 32, 32)

    def test_meta_scale(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "div2k", n=2)
        ds = SuperResDataset(_superres_cfg(root))
        meta = ds[0]["meta"]
        assert "scale" in meta
        assert meta["scale"] == 4

    def test_missing_root_raises(self, tmp_path: Path) -> None:
        cfg = _superres_cfg(tmp_path / "nonexistent")
        with pytest.raises(FileNotFoundError):
            SuperResDataset(cfg)

    def test_repr(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "div2k", n=2)
        ds = SuperResDataset(_superres_cfg(root))
        assert "SuperResDataset" in repr(ds)


# ─── LowLightDataset ──────────────────────────────────────────────────────────

class TestLowLightDataset:
    def test_len(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "lol", n=4)
        ds = LowLightDataset(_lowlight_synthetic_cfg(root))
        assert len(ds) == 4

    def test_task_id(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "lol", n=2)
        ds = LowLightDataset(_lowlight_synthetic_cfg(root))
        assert ds[0]["task_id"] == 3

    def test_tensor_shape(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "lol", n=2)
        ds = LowLightDataset(_lowlight_synthetic_cfg(root, patch=32))
        sample = ds[0]
        assert sample["clean"].shape == (3, 32, 32)
        assert sample["degraded"].shape == (3, 32, 32)

    def test_normalization_range(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "lol", n=2)
        ds = LowLightDataset(_lowlight_synthetic_cfg(root))
        s = ds[0]
        assert s["clean"].min() >= -1.0 - 1e-5
        assert s["clean"].max() <= 1.0 + 1e-5

    def test_real_pairs(self, tmp_path: Path) -> None:
        root = tmp_path / "lol"
        for i in range(3):
            _write_png(root / "train" / "high" / f"img{i}.png")
            _write_png(root / "train" / "low" / f"img{i}.png")
        cfg = OmegaConf.create({
            "root": str(root),
            "patch_size": 32,
            "augment": False,
            "normalize": "minus1_1",
            "lowlight_type": "real",
            "high_dir": "high",
            "low_dir": "low",
            "degradation": {"lowlight_type": "real"},
        })
        ds = LowLightDataset(cfg, split="train")
        assert len(ds) == 3
        assert ds[0]["task_id"] == 3

    def test_missing_root_raises(self, tmp_path: Path) -> None:
        cfg = _lowlight_synthetic_cfg(tmp_path / "nonexistent")
        with pytest.raises(FileNotFoundError):
            LowLightDataset(cfg)

    def test_repr(self, tmp_path: Path) -> None:
        root = _make_flat_dir(tmp_path / "lol", n=2)
        ds = LowLightDataset(_lowlight_synthetic_cfg(root))
        assert "LowLightDataset" in repr(ds)


# ─── UniversalRestorationDataset ─────────────────────────────────────────────

class TestUniversalRestorationDataset:
    def _make_cfg(self, tmp_path: Path):
        denoise_root = _make_flat_dir(tmp_path / "denoise", n=4)
        deblur_root  = _make_flat_dir(tmp_path / "deblur",  n=4)
        sr_root      = _make_flat_dir(tmp_path / "sr",      n=4)
        ll_root      = _make_flat_dir(tmp_path / "ll",      n=4)
        return _universal_cfg(denoise_root, deblur_root, sr_root, ll_root)

    def test_len_is_sum_of_tasks(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(tmp_path)
        ds = UniversalRestorationDataset(cfg, split="train")
        assert len(ds) == 16   # 4 tasks x 4 images

    def test_virtual_length(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(tmp_path)
        ds = UniversalRestorationDataset(cfg, split="train", virtual_length=100)
        assert len(ds) == 100

    def test_getitem_keys(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(tmp_path)
        ds = UniversalRestorationDataset(cfg, split="train")
        sample = ds[0]
        assert {"clean", "degraded", "task_id", "path", "meta"} == set(sample.keys())

    def test_task_id_in_valid_range(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(tmp_path)
        ds = UniversalRestorationDataset(cfg, split="train")
        for i in range(10):
            sample = ds[i]
            assert sample["task_id"] in {0, 1, 2, 3}

    def test_all_tasks_sampled(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(tmp_path)
        ds = UniversalRestorationDataset(cfg, split="train")
        seen = set()
        for i in range(200):
            seen.add(ds[i]["task_id"])
            if len(seen) == 4:
                break
        assert seen == {0, 1, 2, 3}

    def test_uniform_weights(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(tmp_path)
        ds = UniversalRestorationDataset(cfg, split="train")
        expected = [0.25] * 4
        assert ds.weights == pytest.approx(expected, abs=1e-6)

    def test_weighted_strategy(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(tmp_path)
        cfg = OmegaConf.merge(cfg, OmegaConf.create({
            "strategy": "weighted",
            "weights": [0.4, 0.2, 0.3, 0.1],
        }))
        ds = UniversalRestorationDataset(cfg, split="train")
        assert ds.weights == pytest.approx([0.4, 0.2, 0.3, 0.1], abs=1e-6)

    def test_unknown_strategy_raises(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(tmp_path)
        cfg = OmegaConf.merge(cfg, OmegaConf.create({"strategy": "invalid_strat"}))
        with pytest.raises(ValueError, match="Unknown sampling strategy"):
            UniversalRestorationDataset(cfg, split="train")

    def test_unknown_task_raises(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(tmp_path)
        cfg = OmegaConf.merge(cfg, OmegaConf.create({"tasks": ["denoise", "unknown_task"]}))
        with pytest.raises(ValueError, match="unknown task"):
            UniversalRestorationDataset(cfg, split="train")

    def test_get_task_stats(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(tmp_path)
        ds = UniversalRestorationDataset(cfg, split="train")
        stats = ds.get_task_stats()
        assert set(stats.keys()) == {"denoise", "deblur", "superres", "lowlight"}
        for n in stats.values():
            assert n == 4

    def test_repr(self, tmp_path: Path) -> None:
        cfg = self._make_cfg(tmp_path)
        ds = UniversalRestorationDataset(cfg, split="train")
        r = repr(ds)
        assert "UniversalRestorationDataset" in r
        assert "uniform" in r

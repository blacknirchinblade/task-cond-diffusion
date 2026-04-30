#!/usr/bin/env python3
"""
Check dataset availability and organization for TaskCondDiff.
Run from project root:
    python scripts/check_datasets.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def _iter_entries(path: Path):
    """Yield all file-system entries under path without following symlinks."""
    for root, dirnames, filenames in os.walk(path, followlinks=False):
        root_path = Path(root)
        for name in dirnames:
            yield root_path / name
        for name in filenames:
            yield root_path / name


def count_images(path: Path) -> int:
    if not _safe_exists(path):
        return 0
    count = 0
    for entry in _iter_entries(path):
        if entry.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        if os.path.isfile(entry):
            count += 1
    return count


def count_broken_symlinks(path: Path) -> int:
    if not _safe_exists(path):
        return 0
    count = 0
    for entry in _iter_entries(path):
        if os.path.islink(entry) and not os.path.exists(entry):
            count += 1
    return count


def count_sidd_gt_images(path: Path) -> int:
    if not _safe_exists(path):
        return 0
    count = 0
    for entry in _iter_entries(path):
        if (
            entry.suffix.lower() in IMAGE_EXTENSIONS
            and "_GT_SRGB_" in entry.name.upper()
            and os.path.isfile(entry)
        ):
            count += 1
    return count


def count_sidd_clean_split(sidd_root: Path, split: str) -> int:
    """Count clean SIDD images across alias and scene-based layouts."""
    alias_count = count_images(sidd_root / f"{split}_clean")
    if alias_count > 0:
        return alias_count

    split_clean_count = count_images(sidd_root / split / "clean")
    if split_clean_count > 0:
        return split_clean_count

    return count_sidd_gt_images(sidd_root / split)


def count_gopro_split(split_root: Path, kind: str) -> int:
    """Count GoPro images for one split, supporting flat + scene layouts.

    kind:
      - "sharp"
      - "blur" (falls back to blur_gamma in scene layout)
    """
    flat_count = count_images(split_root / kind)
    if flat_count > 0:
        return flat_count

    total = 0
    for scene in sorted(split_root.glob("GOPR*")):
        if not scene.is_dir():
            continue

        scene_kind_dir = scene / kind
        if kind == "blur" and not _safe_exists(scene_kind_dir):
            scene_kind_dir = scene / "blur_gamma"
        total += count_images(scene_kind_dir)

    return total


def _status(n: int, required: bool = False) -> str:
    if n > 0:
        return f"  ✓ {n:>6} images"
    return f"  {'✗' if required else '○'}      0  (missing)"


def check_denoising() -> dict:
    d = DATASETS_DIR / "denoise"
    sidd_root = d / "SIDD"
    return {
        "BSD400_train":    count_images(d / "BSD400/train"),
        "SIDD_train":      count_sidd_clean_split(sidd_root, "train"),
        "SIDD_val_clean":  count_sidd_clean_split(sidd_root, "val"),
        "SIDD_test_clean": count_sidd_clean_split(sidd_root, "test"),
        "BSD68_test":      count_images(d / "BSD68/test"),
        "DND_train":       count_images(d / "DND/train"),
    }


def check_deblurring() -> dict:
    d = DATASETS_DIR / "deblur"
    gopro = d / "GoPro"
    return {
        "GoPro_train_sharp":  count_gopro_split(gopro / "train", "sharp"),
        "GoPro_train_blur":   count_gopro_split(gopro / "train", "blur"),
        "GoPro_val_sharp":    count_gopro_split(gopro / "val", "sharp"),
        "GoPro_test_sharp":   count_gopro_split(gopro / "test", "sharp"),
        "HIDE_train_sharp":   count_images(d / "HIDE/train/sharp"),
        "HIDE_train_blur":    count_images(d / "HIDE/train/blur"),
        "RSBlur_train_sharp": count_images(d / "RSBlur/train/sharp"),
    }


def check_superres() -> dict:
    d = DATASETS_DIR / "superres"
    return {
        "DIV2K_train":  count_images(d / "DIV2K/train"),
        "DIV2K_val":    count_images(d / "DIV2K/val"),
        "Flickr2K":     count_images(d / "Flickr2K/train"),
        "OST_train":    count_images(d / "OST/train"),
        "Set5":         count_images(d / "Set5/test"),
        "Set14":        count_images(d / "Set14/test"),
        "Urban100":     count_images(d / "Urban100/test"),
    }


def check_lowlight() -> dict:
    d = DATASETS_DIR / "lowlight"
    return {
        "LOL_train":              count_images(d / "LOL/train/low"),
        "LOL_val":                count_images(d / "LOL/val/low"),
        "LOL_test":               count_images(d / "LOL/eval15/low"),
        "SID_train":              count_images(d / "SID/train"),
        "LOLv2_real_train":       count_images(d / "LOLv2/Real_captured/train/low"),
        "LOLv2_syn_train":        count_images(d / "LOLv2/Synthetic/train/low"),
        "VE-LOL-L_Cap_train":     count_images(d / "VE-LOL-L/Cap/train/low"),
        "VE-LOL-L_Syn_train":     count_images(d / "VE-LOL-L/Syn/train/low"),
        "LSRW_train":             count_images(d / "LSRW/train/low"),
        "MIT_train":              count_images(d / "MIT/train/low"),
    }


def main() -> None:
    print("=" * 60)
    print("  TaskCondDiff Dataset Status Check")
    print("=" * 60)

    sections = {
        "Denoising":       (check_denoising,  {"BSD400_train", "SIDD_val_clean"}),
        "Deblurring":      (check_deblurring, {"GoPro_train_sharp", "GoPro_test_sharp"}),
        "Super-Resolution":(check_superres,   {"DIV2K_train", "DIV2K_val"}),
        "Low-Light":       (check_lowlight,   {"LOL_train", "LOL_test"}),
    }

    critical_issues: list[str] = []
    for title, (fn, required_keys) in sections.items():
        counts = fn()
        print(f"\n[{title}]")
        for key, n in counts.items():
            req = key in required_keys
            print(f"  {key:<28} {_status(n, req)}")
            if req and n == 0:
                critical_issues.append(f"{title}: {key} is missing")

    print("\n" + "=" * 60)
    sidd_root = DATASETS_DIR / "denoise" / "SIDD"
    sidd_broken = sum(
        count_broken_symlinks(sidd_root / f"{split}_clean")
        for split in ("train", "val", "test")
    )

    if critical_issues:
        print("CRITICAL ISSUES:")
        for issue in critical_issues:
            print(f"  ✗ {issue}")
        print("\nRun:  python scripts/extract_datasets.py")
        sys.exit(1)
    else:
        print("✓ All critical datasets present. Ready to train.")

    if sidd_broken > 0:
        print(
            f"⚠ Detected {sidd_broken} broken SIDD *_clean symlinks. "
            "Training can still use scene GT images, but repairing links is recommended."
        )
        print("  Optional fix: python scripts/repair_sidd_links.py")


if __name__ == "__main__":
    main()

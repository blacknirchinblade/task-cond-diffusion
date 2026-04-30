#!/usr/bin/env python3
"""Organize downloaded datasets into the structure expected by TaskCondDiff.

Run from the project root:
    python scripts/organize_datasets.py

Expected source structure (at /saga/media/DATA1/.../TaskCondDiff/datasets/):
    deblur/GoPro/train/blur/, sharp/     (2103 images each)
    deblur/GoPro/test/blur/, sharp/      (1111 images each)
    denoise/SIDD/train/<scene_dirs>/     (GT + NOISY sRGB PNGs)
    superres/DIV2K/train/DIV2K_train_HR/ (800 PNGs)
    superres/DIV2K/val/                  (100 PNGs)
    lowlight/LOL/our485/low/, high/      (485 images each)
    lowlight/LOL/eval15/low/, high/      (15 images each)

What this script does:
    1. Create val/test splits where missing
    2. Flatten nested directories (e.g., DIV2K_train_HR subfolder)
    3. Reorganize LOL from our485/eval15 to train/val/test
    4. Extract SIDD paired patches for denoising training
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from rich.console import Console

console = Console(force_terminal=True, force_jupyter=False)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def count_images(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for f in path.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS)


def organize_gopro():
    """Create val split from train if missing."""
    console.print("\n[bold cyan]>>> GoPro[/bold cyan]")
    gopro = DATASETS_DIR / "deblur" / "GoPro"

    train_blur = gopro / "train" / "blur"
    val_blur = gopro / "val" / "blur"
    val_sharp = gopro / "val" / "sharp"
    val_blur.mkdir(parents=True, exist_ok=True)
    val_sharp.mkdir(parents=True, exist_ok=True)

    n_train = count_images(train_blur)
    n_val = count_images(val_blur)

    if n_train > 0 and n_val == 0:
        # Move last 10% of train to val
        train_files = sorted(f for f in train_blur.glob("*.png"))
        val_count = len(train_files) // 10
        console.print(f"  Moving {val_count} pairs from train to val...")
        for f in train_files[-val_count:]:
            shutil.move(str(f), str(val_blur / f.name))
            sharp_f = gopro / "train" / "sharp" / f.name
            if sharp_f.exists():
                shutil.move(str(sharp_f), str(val_sharp / f.name))

    for split in ["train", "val", "test"]:
        n = count_images(gopro / split / "blur")
        console.print(f"  {split}: {n} blur/sharp pairs")


def organize_div2k():
    """Flatten DIV2K_train_HR subfolder if it exists."""
    console.print("\n[bold cyan]>>> DIV2K[/bold cyan]")
    div2k = DATASETS_DIR / "superres" / "DIV2K"

    # Check if images are nested in a subfolder
    train_dir = div2k / "train"
    nested = train_dir / "DIV2K_train_HR"
    if nested.exists() and nested.is_dir():
        console.print("  Flattening DIV2K_train_HR subfolder...")
        for f in nested.glob("*.png"):
            shutil.move(str(f), str(train_dir / f.name))
        # Also check for HR subfolder
        hr_dir = train_dir / "HR"
        if hr_dir.exists():
            for f in hr_dir.glob("*.png"):
                shutil.move(str(f), str(train_dir / f.name))
        # Clean up empty dirs
        if nested.exists() and not any(nested.iterdir()):
            nested.rmdir()
        if hr_dir.exists() and not any(hr_dir.iterdir()):
            hr_dir.rmdir()

    for split in ["train", "val"]:
        n = count_images(div2k / split)
        console.print(f"  {split}: {n} images")


def organize_lol():
    """Reorganize LOL from our485/eval15 to train/val/test."""
    console.print("\n[bold cyan]>>> LOL[/bold cyan]")
    lol = DATASETS_DIR / "lowlight" / "LOL"

    for split in ["train", "val", "test"]:
        (lol / split / "low").mkdir(parents=True, exist_ok=True)
        (lol / split / "high").mkdir(parents=True, exist_ok=True)

    train_low = lol / "train" / "low"
    our485_low = lol / "our485" / "low"
    eval15_low = lol / "eval15" / "low"

    # If train is empty but our485 exists, copy from our485
    if count_images(train_low) == 0 and our485_low.exists():
        console.print("  Copying our485 to train split...")
        for f in (lol / "our485" / "low").iterdir():
            if f.is_file():
                shutil.copy2(f, lol / "train" / "low" / f.name)
        for f in (lol / "our485" / "high").iterdir():
            if f.is_file():
                shutil.copy2(f, lol / "train" / "high" / f.name)

    # If test is empty but eval15 exists, copy from eval15
    if count_images(lol / "test" / "low") == 0 and eval15_low.exists():
        console.print("  Copying eval15 to test split...")
        for f in (lol / "eval15" / "low").iterdir():
            if f.is_file():
                shutil.copy2(f, lol / "test" / "low" / f.name)
        for f in (lol / "eval15" / "high").iterdir():
            if f.is_file():
                shutil.copy2(f, lol / "test" / "high" / f.name)

    # Create val from last 15% of train
    if count_images(lol / "val" / "low") == 0 and count_images(train_low) > 0:
        train_files = sorted(f for f in train_low.glob("*") if f.is_file())
        val_count = max(1, len(train_files) * 15 // 100)
        console.print(f"  Moving {val_count} pairs to val split...")
        for f in train_files[-val_count:]:
            shutil.move(str(f), str(lol / "val" / "low" / f.name))
            high_f = lol / "train" / "high" / f.name
            if high_f.exists():
                shutil.move(str(high_f), str(lol / "val" / "high" / f.name))

    for split in ["train", "val", "test"]:
        n = count_images(lol / split / "low")
        console.print(f"  {split}: {n} low/high pairs")


def organize_sidd():
    """Extract SIDD scene images into flat train/val structure."""
    console.print("\n[bold cyan]>>> SIDD[/bold cyan]")
    sidd = DATASETS_DIR / "denoise" / "SIDD"
    train_dir = sidd / "train"
    val_dir = sidd / "val"
    test_dir = sidd / "test"

    for d in [train_dir, val_dir, test_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Check if train contains scene directories (SIDD Medium format)
    scene_dirs = [d for d in train_dir.iterdir()
                  if d.is_dir() and not d.name.startswith('.')]

    if scene_dirs:
        # SIDD Medium: scene folders with GT_SRGB and NOISY_SRGB images
        gt_count = 0
        for scene in scene_dirs:
            gt_files = list(scene.glob("*GT_SRGB*.PNG"))
            gt_count += len(gt_files)

        console.print(f"  Found {len(scene_dirs)} SIDD scenes with {gt_count} GT images")
        console.print("  (SIDD scenes left in place — DenoiseDataset scans recursively)")

    # Count
    n_train = count_images(train_dir)
    n_val = count_images(val_dir)
    n_test = count_images(test_dir)
    console.print(f"  train: {n_train} images ({len(scene_dirs)} scenes)")
    console.print(f"  val: {n_val} images")
    console.print(f"  test: {n_test} images")


def organize_bsd():
    """Check BSD400 and BSD68 status."""
    console.print("\n[bold cyan]>>> BSD400 + BSD68[/bold cyan]")
    bsd400 = DATASETS_DIR / "denoise" / "BSD400" / "train"
    bsd68 = DATASETS_DIR / "denoise" / "BSD68" / "test"
    bsd400.mkdir(parents=True, exist_ok=True)
    bsd68.mkdir(parents=True, exist_ok=True)
    console.print(f"  BSD400 train: {count_images(bsd400)} images")
    console.print(f"  BSD68 test: {count_images(bsd68)} images")


def organize_sr_benchmarks():
    """Check SR benchmark test sets."""
    console.print("\n[bold cyan]>>> SR Benchmarks[/bold cyan]")
    sr = DATASETS_DIR / "superres"
    for name in ["Set5", "Set14", "Urban100", "BSDS100"]:
        test_dir = sr / name / "test"
        test_dir.mkdir(parents=True, exist_ok=True)
        n = count_images(test_dir)
        status = "[green]OK[/green]" if n > 0 else "[red]MISSING[/red]"
        console.print(f"  {name}: {n} images {status}")


def main():
    console.rule("[bold]Organizing Datasets for TaskCondDiff")
    organize_bsd()
    organize_sidd()
    organize_gopro()
    organize_div2k()
    organize_sr_benchmarks()
    organize_lol()
    console.rule("[bold]Done")


if __name__ == "__main__":
    main()

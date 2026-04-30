"""
scripts/prepare_sidd_val.py
============================
Download SIDD validation set from HuggingFace (talib-sid/sidd-val) and save
as PNG files in the expected directory structure for DenoiseDataset.

Output
------
datasets/denoise/SIDD/val/
  clean/   *.png   ← GT normal-exposure images
  noisy/   *.png   ← corresponding noisy images

Usage
-----
    conda run -n aip_diffusion python scripts/prepare_sidd_val.py

    # If behind a proxy or HF mirror:
    HF_ENDPOINT=https://hf-mirror.com \\
        conda run -n aip_diffusion python scripts/prepare_sidd_val.py
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parent.parent
VAL_ROOT     = PROJECT_ROOT / "datasets" / "denoise" / "SIDD" / "val"
CLEAN_DIR    = VAL_ROOT / "clean"
NOISY_DIR    = VAL_ROOT / "noisy"


def save_array_as_png(arr: np.ndarray | object, out_path: Path) -> None:
    """Save a numpy array or PIL image to PNG."""
    if not isinstance(arr, np.ndarray):
        # HuggingFace may return PIL images directly
        arr = np.array(arr)
    if arr.dtype != np.uint8:
        # Normalize to 0-255 if float
        if arr.max() <= 1.0:
            arr = (arr * 255).clip(0, 255).astype(np.uint8)
        else:
            arr = arr.clip(0, 255).astype(np.uint8)
    Image.fromarray(arr).save(str(out_path))


def main():
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    NOISY_DIR.mkdir(parents=True, exist_ok=True)

    # Check how many already exist
    existing = len(list(CLEAN_DIR.glob("*.png")))
    if existing > 0:
        print(f"Found {existing} existing clean images. Will skip already-saved ones.")

    print("Loading talib-sid/sidd-val from HuggingFace …")
    print("(First run will download ~1-2 GB. Subsequent runs use cache.)\n")

    try:
        from datasets import load_dataset
    except ImportError:
        print("ERROR: 'datasets' package not installed.")
        print("Run: pip install datasets")
        return

    ds = load_dataset("talib-sid/sidd-val", split="validation")   # only split available

    print(f"Dataset loaded: {len(ds)} samples")
    print(f"Columns: {ds.column_names}\n")

    # Detect column names (different versions of the dataset use different names)
    col_lower = {c.lower(): c for c in ds.column_names}
    clean_col = (col_lower.get("clean_srgb_patch") or
                 col_lower.get("clean") or
                 col_lower.get("gt") or
                 col_lower.get("target") or
                 ds.column_names[0])
    noisy_col = (col_lower.get("noisy_srgb_patch") or
                 col_lower.get("noisy") or
                 col_lower.get("input") or
                 col_lower.get("source") or
                 ds.column_names[1])

    print(f"Using  clean_col='{clean_col}'  noisy_col='{noisy_col}'\n")

    saved = 0
    skipped = 0
    for i, sample in enumerate(tqdm(ds, desc="Saving PNG", unit="sample")):
        clean_out = CLEAN_DIR / f"{i:05d}.png"
        noisy_out = NOISY_DIR / f"{i:05d}.png"

        if clean_out.exists() and noisy_out.exists():
            skipped += 1
            continue

        save_array_as_png(sample[clean_col], clean_out)
        save_array_as_png(sample[noisy_col], noisy_out)
        saved += 1

    print(f"\nDone.  Saved: {saved}  |  Skipped (already existed): {skipped}")
    print(f"SIDD val clean : {len(list(CLEAN_DIR.glob('*.png')))} images")
    print(f"SIDD val noisy : {len(list(NOISY_DIR.glob('*.png')))} images")
    print(f"\nOutput → {VAL_ROOT}")


if __name__ == "__main__":
    main()

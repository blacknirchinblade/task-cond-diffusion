"""
scripts/prepare_sid.py
=======================
Extract Sony2025.zip / Fuji2025.zip, demosaic RAW files with rawpy, and
save as 8-bit PNG pairs organised for LowLightDataset.

Output structure
----------------
datasets/lowlight/SID/
  train/
    high/   ← long-exposure  GT  (scene IDs 00xxx)
    low/    ← short-exposure input (scene IDs 00xxx)
  test/
    high/   ← long-exposure  GT  (scene IDs 10xxx / 20xxx)
    low/    ← short-exposure input

Usage
-----
    conda run -n aip_diffusion python scripts/prepare_sid.py

Notes
-----
- SID train split  : scene IDs starting with 00
- SID test  split  : scene IDs starting with 10 (Sony), 10/20 (Fuji)
- Multiple short exposures per scene all pair with the same long GT.
- Conversion uses rawpy with camera white-balance, 8-bit PNG output.
  Expect ~30-60 min for ~5000 RAW files.
- Uses multiprocessing 'spawn' start method to avoid rawpy+OpenMP deadlocks.
"""

from __future__ import annotations

import re
import zipfile
import multiprocessing
from pathlib import Path

import numpy as np
import rawpy
from PIL import Image
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ZIP_FILES = {
    "Sony": Path("/home/ganeshi/Sem 4/AIP/Sony2025.zip"),
    "Fuji": Path("/home/ganeshi/Sem 4/AIP/Fuji2025.zip"),
}
EXTRACT_TMP = PROJECT_ROOT / "datasets" / "lowlight" / "_sid_raw_tmp"
SID_OUT     = PROJECT_ROOT / "datasets" / "lowlight" / "SID"
WORKERS     = max(1, multiprocessing.cpu_count() - 2)   # leave 2 cores for OS


# ---------------------------------------------------------------------------
# RAW → 8-bit numpy
# ---------------------------------------------------------------------------

def raw_to_rgb8(raw_path: Path) -> np.ndarray:
    """Demosaic a RAW file to an 8-bit uint8 RGB array (H, W, 3)."""
    with rawpy.imread(str(raw_path)) as raw:
        rgb16 = raw.postprocess(
            use_camera_wb=True,
            half_size=False,
            no_auto_bright=True,
            output_bps=16,          # rawpy returns uint16
        )
    # Downscale to 8-bit — PIL PNG requires uint8 for RGB images
    return (rgb16 >> 8).astype(np.uint8)


def convert_pair(args):
    """Worker: convert one (long_path, short_path, hi_out, lo_out) pair."""
    long_path, short_path, hi_out, lo_out = args
    hi_out  = Path(hi_out)
    lo_out  = Path(lo_out)
    hi_out.parent.mkdir(parents=True, exist_ok=True)
    lo_out.parent.mkdir(parents=True, exist_ok=True)

    try:
        if not hi_out.exists():
            rgb8 = raw_to_rgb8(Path(long_path))
            Image.fromarray(rgb8).save(str(hi_out))

        if not lo_out.exists():
            rgb8 = raw_to_rgb8(Path(short_path))
            Image.fromarray(rgb8).save(str(lo_out))
        return True, None
    except Exception as e:
        return False, f"{short_path}: {e}"


# ---------------------------------------------------------------------------
# Pair-building
# ---------------------------------------------------------------------------

def build_pairs(sensor: str, raw_root: Path, out_root: Path) -> list[tuple]:
    """
    Match every short-exposure file to its long-exposure GT.

    Naming convention: SSSSS_II_Xs.EXT
      SSSSS = 5-digit scene ID
      II    = shot index (00, 01, ...)
      X     = exposure (0.1s, 0.3s, 10s, 30s, ...)
    """
    long_dir  = raw_root / sensor / "long"
    short_dir = raw_root / sensor / "short"

    if not long_dir.exists() or not short_dir.exists():
        print(f"  [{sensor}] long/short dirs not found under {raw_root}/{sensor}")
        return []

    # Index long files by scene ID
    long_by_scene: dict[str, Path] = {}
    for f in long_dir.iterdir():
        m = re.match(r"^(\d{5})_", f.name)
        if m:
            long_by_scene[m.group(1)] = f

    pairs = []
    for short_f in sorted(short_dir.iterdir()):
        m = re.match(r"^(\d{5})_(\d{2})_", short_f.name)
        if not m:
            continue
        scene_id  = m.group(1)
        shot_idx  = m.group(2)
        long_f    = long_by_scene.get(scene_id)
        if long_f is None:
            continue

        # Train = scenes starting with 0, test = scenes starting with 1 or 2
        split = "train" if scene_id.startswith("0") else "test"

        out_name = f"{sensor}_{scene_id}_{shot_idx}.png"
        hi_out   = out_root / split / "high" / out_name
        lo_out   = out_root / split / "low"  / out_name

        pairs.append((str(long_f), str(short_f), str(hi_out), str(lo_out)))

    return pairs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # ── Step 1: Extract zips ──────────────────────────────────────────────
    EXTRACT_TMP.mkdir(parents=True, exist_ok=True)
    for sensor, zip_path in ZIP_FILES.items():
        sensor_tmp = EXTRACT_TMP / sensor
        if sensor_tmp.exists() and any(sensor_tmp.rglob("*")):
            print(f"[{sensor}] Already extracted — skipping.")
            continue
        print(f"[{sensor}] Extracting {zip_path.name} …")
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(EXTRACT_TMP)
        print(f"[{sensor}] Extracted to {EXTRACT_TMP}")

    # ── Step 2: Build all pairs ───────────────────────────────────────────
    all_pairs: list[tuple] = []
    for sensor in ZIP_FILES:
        pairs = build_pairs(sensor, EXTRACT_TMP, SID_OUT)
        print(f"[{sensor}] Found {len(pairs)} short/long pairs")
        all_pairs.extend(pairs)

    print(f"\nTotal pairs to convert: {len(all_pairs)}")
    if not all_pairs:
        print("Nothing to convert.")
        return

    # How many are new (not yet converted)?
    new_pairs = [p for p in all_pairs if not Path(p[2]).exists() or not Path(p[3]).exists()]
    print(f"New (not yet on disk): {len(new_pairs)}")

    if not new_pairs:
        print("All pairs already converted.")
    else:
        # ── Step 3: Convert in parallel ───────────────────────────────────
        print(f"Converting with {WORKERS} workers …\n")
        errors = []
        ctx = multiprocessing.get_context("spawn")
        with ctx.Pool(WORKERS) as pool:
            for ok, err in tqdm(
                pool.imap_unordered(convert_pair, new_pairs, chunksize=4),
                total=len(new_pairs),
                desc="RAW→PNG",
                unit="pair",
            ):
                if not ok:
                    errors.append(err)

        if errors:
            print(f"\n{len(errors)} errors:")
            for e in errors[:10]:
                print(" ", e)

    # ── Step 4: Summary ───────────────────────────────────────────────────
    for split in ("train", "test"):
        hi = SID_OUT / split / "high"
        lo = SID_OUT / split / "low"
        n_hi = len(list(hi.glob("*.png"))) if hi.exists() else 0
        n_lo = len(list(lo.glob("*.png"))) if lo.exists() else 0
        print(f"\nSID/{split}/high : {n_hi} PNG files")
        print(f"SID/{split}/low  : {n_lo} PNG files")

    # ── Step 5: Clean up temp RAW files ──────────────────────────────────
    import shutil
    ans = input("\nDelete extracted RAW temp files? [y/N] ").strip().lower()
    if ans == "y":
        shutil.rmtree(EXTRACT_TMP)
        print("Temp RAW files deleted.")
    else:
        print(f"Kept at: {EXTRACT_TMP}")


if __name__ == "__main__":
    main()

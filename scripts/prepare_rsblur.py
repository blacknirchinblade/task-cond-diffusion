#!/usr/bin/env python3
"""
Prepare RSBlur dataset by creating symlinks in flat sharp/ and blur/ structure.

RSBlur has nested structure: RSBlur/{scene}/{frame}/gt/gt_sharp.png
                                                        real_blur/real_blur.png
This script creates:
  datasets/deblur/RSBlur/train/sharp/{scene}_{frame}_sharp.png -> original
  datasets/deblur/RSBlur/train/blur/{scene}_{frame}_blur.png   -> original
"""
import zipfile
import shutil
import os
from pathlib import Path
import sys

ARCHIVES = Path("/saga/media/DATA1/Ganeshi_Sem4_Project/downloaded_datasets")
DATASETS = Path("/saga/media/DATA1/Ganeshi_Sem4_Project/AIP/FInal_Semister_Project/TaskCondDiff/datasets")
EXTRACT_ROOT = DATASETS / "deblur/RSBlur_raw"
SHARP_DIR    = DATASETS / "deblur/RSBlur/train/sharp"
BLUR_DIR     = DATASETS / "deblur/RSBlur/train/blur"

def log(msg): print(f"[INFO] {msg}", flush=True)

def extract_rsblur():
    z = ARCHIVES / "RSBlur.zip"
    if not z.exists():
        print("RSBlur.zip not found"); sys.exit(1)

    EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)
    SHARP_DIR.mkdir(parents=True, exist_ok=True)
    BLUR_DIR.mkdir(parents=True, exist_ok=True)

    log("Extracting RSBlur.zip (107GB - this will take a while)...")
    with zipfile.ZipFile(z) as zf:
        members = [m for m in zf.namelist() if not m.endswith("/")]
        total = len(members)
        for i, name in enumerate(members):
            if i % 1000 == 0:
                log(f"  {i}/{total} files extracted")
            dest = EXTRACT_ROOT / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                with zf.open(name) as src, open(dest, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    log("Extraction done. Creating symlinks...")

    # Create symlinks with unique flat names
    sharp_count = 0
    blur_count = 0
    for scene_dir in sorted(EXTRACT_ROOT.glob("RSBlur/*")):
        if not scene_dir.is_dir(): continue
        scene = scene_dir.name
        for frame_dir in sorted(scene_dir.iterdir()):
            if not frame_dir.is_dir(): continue
            frame = frame_dir.name
            sharp_src = frame_dir / "gt" / "gt_sharp.png"
            blur_src  = frame_dir / "real_blur" / "real_blur.png"
            if sharp_src.exists() and blur_src.exists():
                fname = f"{scene}_{frame}.png"
                sharp_dst = SHARP_DIR / fname
                blur_dst  = BLUR_DIR / fname
                if not sharp_dst.exists():
                    sharp_dst.symlink_to(sharp_src.resolve())
                    sharp_count += 1
                if not blur_dst.exists():
                    blur_dst.symlink_to(blur_src.resolve())
                    blur_count += 1

    log(f"Created {sharp_count} sharp symlinks, {blur_count} blur symlinks")
    log("RSBlur ready.")

if __name__ == "__main__":
    extract_rsblur()

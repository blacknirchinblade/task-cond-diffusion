#!/usr/bin/env python3
"""
Extract downloaded dataset archives to correct locations.
Run from: /saga/media/DATA1/Ganeshi_Sem4_Project/AIP/FInal_Semister_Project/TaskCondDiff
  python scripts/extract_datasets.py [sr] [cone] [hide] [lolv2] [velol]
"""
import os
import sys
import shutil
import zipfile
import subprocess
from pathlib import Path

PROJ_ROOT = Path("/saga/media/DATA1/Ganeshi_Sem4_Project/AIP/FInal_Semister_Project/TaskCondDiff")
ARCHIVES  = Path("/saga/media/DATA1/Ganeshi_Sem4_Project/downloaded_datasets")
DATASETS  = PROJ_ROOT / "datasets"

def log(msg): print(f"[INFO] {msg}", flush=True)
def warn(msg): print(f"[WARN] {msg}", flush=True)


def _copy_from_zip(zf, name, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        with zf.open(name) as src, open(dest, "wb") as dst:
            shutil.copyfileobj(src, dst)


# ─────────────────────────────────────────────────────────────────────────────
# 1. archive.zip → Super-resolution datasets (DIV2K, Flickr2K, OST)
# ─────────────────────────────────────────────────────────────────────────────
def extract_sr():
    z = ARCHIVES / "archive.zip"
    if not z.exists():
        warn("archive.zip not found, skipping SR datasets"); return

    mapping = {
        "train/DIV2K":              DATASETS / "superres/DIV2K/train",
        "test/DIV2K_valid":         DATASETS / "superres/DIV2K/val",
        "train/Flickr2K":           DATASETS / "superres/Flickr2K/train",
        "train/OST":                DATASETS / "superres/OST/train",
        "test/OutdoorSceneTest300": DATASETS / "superres/OST/test",
    }

    log("Opening archive.zip for SR datasets (19GB)...")
    with zipfile.ZipFile(z) as zf:
        members = zf.namelist()
        total = len(members)
        done = 0
        for name in members:
            done += 1
            if done % 1000 == 0:
                log(f"  SR: {done}/{total}")
            if name.endswith("/"):
                continue
            for prefix, dest_dir in mapping.items():
                if name.startswith(prefix + "/"):
                    rel = name[len(prefix) + 1:]
                    dest = dest_dir / rel
                    _copy_from_zip(zf, name, dest)
                    break
    log("SR datasets extracted.")


# ─────────────────────────────────────────────────────────────────────────────
# 2. cone-data-master.zip → LSRW + MIT lowlight (input→low, gt→high)
# ─────────────────────────────────────────────────────────────────────────────
def extract_cone():
    z = ARCHIVES / "cone-data-master.zip"
    if not z.exists():
        warn("cone-data-master.zip not found"); return

    sub_map = {
        "cone-data-master/lsrw/train/gt":    DATASETS / "lowlight/LSRW/train/high",
        "cone-data-master/lsrw/train/input": DATASETS / "lowlight/LSRW/train/low",
        "cone-data-master/lsrw/test/gt":     DATASETS / "lowlight/LSRW/test/high",
        "cone-data-master/lsrw/test/input":  DATASETS / "lowlight/LSRW/test/low",
        "cone-data-master/mit/train/gt":     DATASETS / "lowlight/MIT/train/high",
        "cone-data-master/mit/train/input":  DATASETS / "lowlight/MIT/train/low",
        "cone-data-master/mit/test/gt":      DATASETS / "lowlight/MIT/test/high",
        "cone-data-master/mit/test/input":   DATASETS / "lowlight/MIT/test/low",
    }

    log("Opening cone-data-master.zip (877MB) for LSRW + MIT datasets...")
    with zipfile.ZipFile(z) as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            for prefix, dest_dir in sub_map.items():
                if name.startswith(prefix + "/"):
                    fname = Path(name).name
                    dest = dest_dir / fname
                    _copy_from_zip(zf, name, dest)
                    break
    log("LSRW + MIT datasets extracted.")


# ─────────────────────────────────────────────────────────────────────────────
# 3. HIDE_dataset.zip → deblur HIDE (GT=sharp, train/=blur)
# ─────────────────────────────────────────────────────────────────────────────
def extract_hide():
    z = ARCHIVES / "HIDE_dataset.zip"
    if not z.exists():
        warn("HIDE_dataset.zip not found"); return

    sharp_dir = DATASETS / "deblur/HIDE/train/sharp"
    blur_dir  = DATASETS / "deblur/HIDE/train/blur"

    log("Opening HIDE_dataset.zip for deblur dataset (16GB)...")
    with zipfile.ZipFile(z) as zf:
        members = zf.namelist()
        total = len(members)
        done = 0
        for name in members:
            done += 1
            if done % 2000 == 0:
                log(f"  HIDE: {done}/{total}")
            if name.endswith("/"):
                continue
            fname = Path(name).name
            if not fname.lower().endswith(".png"):
                continue
            # HIDE_dataset/GT/ → train/sharp/
            if name.startswith("HIDE_dataset/GT/"):
                _copy_from_zip(zf, name, sharp_dir / fname)
            # HIDE_dataset/train/ (top-level blur files only, not sub-dirs)
            elif name.startswith("HIDE_dataset/train/") and \
                    "/" not in name[len("HIDE_dataset/train/"):]:
                _copy_from_zip(zf, name, blur_dir / fname)
    log("HIDE deblur dataset extracted.")


# ─────────────────────────────────────────────────────────────────────────────
# 4. LOL-v2.rar → lowlight LOLv2 Real + Synthetic (uses bsdtar)
# ─────────────────────────────────────────────────────────────────────────────
def extract_lolv2():
    rar = ARCHIVES / "LOL-v2.rar"
    if not rar.exists():
        warn("LOL-v2.rar not found"); return

    bsdtar = shutil.which("bsdtar") or "/home/ganeshi/miniconda3/bin/bsdtar"
    if not bsdtar or not Path(bsdtar).exists():
        warn("bsdtar not found; cannot extract LOL-v2.rar. Install bsdtar."); return

    tmpdir = Path("/tmp/lolv2_extract")
    tmpdir.mkdir(parents=True, exist_ok=True)

    log("Extracting LOL-v2.rar with bsdtar (999MB)...")
    subprocess.run([bsdtar, "-xf", str(rar), "-C", str(tmpdir)], check=True)
    log("LOL-v2.rar extracted to temp dir. Organizing...")

    sub_map = {
        tmpdir / "LOL-v2/Real_captured/Train/Low":    DATASETS / "lowlight/LOLv2/Real_captured/train/low",
        tmpdir / "LOL-v2/Real_captured/Train/Normal": DATASETS / "lowlight/LOLv2/Real_captured/train/high",
        tmpdir / "LOL-v2/Real_captured/Test/Low":     DATASETS / "lowlight/LOLv2/Real_captured/test/low",
        tmpdir / "LOL-v2/Real_captured/Test/Normal":  DATASETS / "lowlight/LOLv2/Real_captured/test/high",
        tmpdir / "LOL-v2/Synthetic/Train/Low":        DATASETS / "lowlight/LOLv2/Synthetic/train/low",
        tmpdir / "LOL-v2/Synthetic/Train/Normal":     DATASETS / "lowlight/LOLv2/Synthetic/train/high",
        tmpdir / "LOL-v2/Synthetic/Test/Low":         DATASETS / "lowlight/LOLv2/Synthetic/test/low",
        tmpdir / "LOL-v2/Synthetic/Test/Normal":      DATASETS / "lowlight/LOLv2/Synthetic/test/high",
    }

    for src_dir, dest_dir in sub_map.items():
        if src_dir.exists():
            dest_dir.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                ["rsync", "-a", "--ignore-existing", f"{src_dir}/", f"{dest_dir}/"],
                check=True
            )

    shutil.rmtree(tmpdir, ignore_errors=True)
    log("LOL-v2 lowlight dataset organized.")


# ─────────────────────────────────────────────────────────────────────────────
# 5. VE-LOL-L.zip → lowlight VE-LOL-L (Cap + Syn)
# ─────────────────────────────────────────────────────────────────────────────
def extract_velol():
    z = ARCHIVES / "VE-LOL-L.zip"
    if not z.exists():
        warn("VE-LOL-L.zip not found"); return

    sub_map = {
        "VE-LOL-L-Cap-Full/VE-LOL-L-Cap-Low_train":    DATASETS / "lowlight/VE-LOL-L/Cap/train/low",
        "VE-LOL-L-Cap-Full/VE-LOL-L-Cap-Normal_train": DATASETS / "lowlight/VE-LOL-L/Cap/train/high",
        "VE-LOL-L-Cap-Full/VE-LOL-L-Cap-Low_test":     DATASETS / "lowlight/VE-LOL-L/Cap/test/low",
        "VE-LOL-L-Cap-Full/VE-LOL-L-Cap-Normal_test":  DATASETS / "lowlight/VE-LOL-L/Cap/test/high",
        "VE-LOL-L-Syn/VE-LOL-L-Syn-Low_train":         DATASETS / "lowlight/VE-LOL-L/Syn/train/low",
        "VE-LOL-L-Syn/VE-LOL-L-Syn-Normal_train":      DATASETS / "lowlight/VE-LOL-L/Syn/train/high",
        "VE-LOL-L-Syn/VE-LOL-L-Syn-Low_test":          DATASETS / "lowlight/VE-LOL-L/Syn/test/low",
        "VE-LOL-L-Syn/VE-LOL-L-Syn-Normal_test":       DATASETS / "lowlight/VE-LOL-L/Syn/test/high",
    }

    log("Opening VE-LOL-L.zip (1.8GB)...")
    with zipfile.ZipFile(z) as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            for prefix, dest_dir in sub_map.items():
                if name.startswith(prefix + "/"):
                    fname = Path(name).name
                    _copy_from_zip(zf, name, dest_dir / fname)
                    break
    log("VE-LOL-L lowlight dataset extracted.")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tasks = {
        "sr":    extract_sr,
        "cone":  extract_cone,
        "hide":  extract_hide,
        "lolv2": extract_lolv2,
        "velol": extract_velol,
    }
    to_run = sys.argv[1:] if len(sys.argv) > 1 else list(tasks.keys())
    for t in to_run:
        if t in tasks:
            log(f"=== Starting: {t} ===")
            tasks[t]()
            log(f"=== Done: {t} ===")
        else:
            warn(f"Unknown task: {t}")
    log("All extractions complete.")

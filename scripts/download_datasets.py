#!/usr/bin/env python3
"""Download and organize all datasets for TaskCondDiff.

Usage:
    conda activate aip_diffusion
    python scripts/download_datasets.py --all
    python scripts/download_datasets.py --dataset gopro div2k lol bsd400 sr_benchmarks
    python scripts/download_datasets.py --status
    python scripts/download_datasets.py --guide
    python scripts/download_datasets.py --organize-gopro /path/to/GOPRO_Large.zip
    python scripts/download_datasets.py --organize-lol /path/to/LOLdataset.zip
    python scripts/download_datasets.py --organize-div2k-train /path/to/DIV2K_train_HR.zip
    python scripts/download_datasets.py --organize-div2k-val /path/to/DIV2K_valid_HR.zip
    python scripts/download_datasets.py --organize-bsd400 /path/to/Train400.zip
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

console = Console(force_terminal=True, force_jupyter=False)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = PROJECT_ROOT / "datasets"
TMP_DIR = PROJECT_ROOT / ".tmp_downloads"
TMP_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def count_images(directory: Path) -> int:
    if not directory.exists():
        return 0
    return sum(1 for f in directory.rglob("*") if f.suffix.lower() in IMAGE_EXTENSIONS)


def run_cmd(cmd: list[str], cwd: Path | None = None, verbose: bool = False) -> bool:
    try:
        kwargs = dict(cwd=cwd, check=True)
        if not verbose:
            kwargs["capture_output"] = True
        subprocess.run(cmd, **kwargs)
        return True
    except (subprocess.CalledProcessError, FileNotFoundError):
        return False


def _wget(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1000:
        console.print(f"  [dim]Already downloaded: {dest.name}[/dim]")
        return True
    console.print(f"  Downloading {dest.name}...")
    if run_cmd(["wget", "-q", "--show-progress", "-O", str(dest), url], verbose=True):
        return dest.exists() and dest.stat().st_size > 1000
    if run_cmd(["curl", "-L", "-o", str(dest), url], verbose=True):
        return dest.exists() and dest.stat().st_size > 1000
    return False


def _gdown(file_id: str, output: Path) -> bool:
    if output.exists() and output.stat().st_size > 1000:
        console.print(f"  [dim]Already downloaded: {output.name}[/dim]")
        return True
    try:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gdown"],
                       check=True, capture_output=True)
    except subprocess.CalledProcessError:
        pass
    console.print(f"  Downloading {output.name} from Google Drive...")
    try:
        import gdown
        gdown.download(id=file_id, output=str(output), quiet=False)
        return output.exists() and output.stat().st_size > 1000
    except Exception as e:
        console.print(f"  [red]gdown failed: {e}[/red]")
        return False


def _unzip(zip_path: Path, extract_dir: Path) -> bool:
    console.print(f"  Extracting {zip_path.name}...")
    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_dir)
        return True
    except Exception as e:
        console.print(f"  [red]Extraction failed: {e}[/red]")
        return False


def copy_images(src_dir: Path, dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for f in src_dir.rglob("*"):
        if f.suffix.lower() in IMAGE_EXTENSIONS and f.is_file():
            shutil.copy2(f, dst_dir / f.name)
            count += 1
    return count


# ════════════════════════════════════════════════════
# 1. BSD68 (Test) + BSD400 (Train) — Denoising
# ════════════════════════════════════════════════════
def download_bsd68():
    dest = DATASETS_DIR / "denoise" / "BSD68" / "test"
    dest.mkdir(parents=True, exist_ok=True)
    if count_images(dest) >= 68:
        console.print("  [green]BSD68 test: 68 images (complete)[/green]")
        return
    repo_dir = TMP_DIR / "BSD68_repo"
    if not repo_dir.exists():
        console.print("  Cloning CBSD68 repository...")
        run_cmd(["git", "clone", "--depth", "1",
                 "https://github.com/clausmichele/CBSD68-dataset.git", str(repo_dir)])
    src = repo_dir / "CBSD68" / "original_png"
    if src.exists():
        n = copy_images(src, dest)
        console.print(f"  [green]BSD68 test: {n} images[/green]")
    else:
        console.print("  [red]CBSD68 original_png not found in cloned repo[/red]")


def download_bsd400():
    dest = DATASETS_DIR / "denoise" / "BSD400" / "train"
    dest.mkdir(parents=True, exist_ok=True)
    if count_images(dest) >= 400:
        console.print("  [green]BSD400 train: 400 images (complete)[/green]")
        return
    zip_path = TMP_DIR / "Train400.zip"
    url = "https://github.com/cszn/DnCNN/raw/master/TrainingCodes/DnCNN_TrainingCodes_v1.0/data/Train400.zip"
    if _wget(url, zip_path):
        extract_dir = TMP_DIR / "Train400_extract"
        _unzip(zip_path, extract_dir)
        n = copy_images(extract_dir, dest)
        console.print(f"  [green]BSD400 train: {n} images[/green]")
    else:
        console.print("  [yellow]Auto-download failed. Use --organize-bsd400 with manually downloaded zip[/yellow]")


def organize_bsd400(zip_path_str: str):
    zip_path = Path(zip_path_str)
    if not zip_path.exists():
        console.print(f"[red]File not found: {zip_path}[/red]")
        return
    dest = DATASETS_DIR / "denoise" / "BSD400" / "train"
    dest.mkdir(parents=True, exist_ok=True)
    extract_dir = TMP_DIR / "Train400_extract"
    _unzip(zip_path, extract_dir)
    n = copy_images(extract_dir, dest)
    console.print(f"[green]BSD400 train: {n} images[/green]")


# ════════════════════════════════════════════════════
# 2. SIDD — Smartphone Image Denoising
# ════════════════════════════════════════════════════
def download_sidd():
    sidd_dir = DATASETS_DIR / "denoise" / "SIDD"
    for split in ["train", "val", "test"]:
        (sidd_dir / split).mkdir(parents=True, exist_ok=True)
    if count_images(sidd_dir / "val") > 0:
        console.print(f"  [green]SIDD already has data[/green]")
        return
    console.print("  [yellow]SIDD requires manual download from:[/yellow]")
    console.print("  https://www.eecs.yorku.ca/~karim/sidd/dataset.php")
    console.print("  (BSD400 + BSD68 is sufficient to start denoising training)")


# ════════════════════════════════════════════════════
# 3. GoPro Large — Motion Deblurring
# ════════════════════════════════════════════════════
def download_gopro():
    gopro_dir = DATASETS_DIR / "deblur" / "GoPro"
    for split in ["train", "val", "test"]:
        (gopro_dir / split / "blur").mkdir(parents=True, exist_ok=True)
        (gopro_dir / split / "sharp").mkdir(parents=True, exist_ok=True)
    if count_images(gopro_dir / "train" / "blur") > 100:
        n = count_images(gopro_dir / "train" / "blur")
        console.print(f"  [green]GoPro train: {n} blur images (complete)[/green]")
        return
    zip_path = TMP_DIR / "GOPRO_Large.zip"
    if _gdown("1H0PIXvJH4c40pk7ou6nAwoxuR4Qh_Sa2", zip_path):
        _organize_gopro_from_zip(zip_path)
    else:
        console.print("  [yellow]Use --organize-gopro with manually downloaded zip[/yellow]")


def _organize_gopro_from_zip(zip_path: Path):
    gopro_dir = DATASETS_DIR / "deblur" / "GoPro"
    for split in ["train", "val", "test"]:
        (gopro_dir / split / "blur").mkdir(parents=True, exist_ok=True)
        (gopro_dir / split / "sharp").mkdir(parents=True, exist_ok=True)

    extract_dir = TMP_DIR / "GOPRO_extract"
    _unzip(zip_path, extract_dir)

    gopro_root = None
    for candidate in [extract_dir / "GOPRO_Large", extract_dir]:
        if (candidate / "train").exists():
            gopro_root = candidate
            break
    if gopro_root is None:
        for p in extract_dir.rglob("train"):
            if p.is_dir() and any(p.iterdir()):
                gopro_root = p.parent
                break
    if gopro_root is None:
        console.print("  [red]Could not find GOPRO structure in zip[/red]")
        return

    for split in ["train", "test"]:
        split_dir = gopro_root / split
        if not split_dir.exists():
            continue
        console.print(f"  Organizing {split}...")
        for scene in sorted(split_dir.iterdir()):
            if not scene.is_dir():
                continue
            blur_src = scene / "blur"
            sharp_src = scene / "sharp"
            if blur_src.exists():
                for f in blur_src.glob("*.png"):
                    shutil.copy2(f, gopro_dir / split / "blur")
            if sharp_src.exists():
                for f in sharp_src.glob("*.png"):
                    shutil.copy2(f, gopro_dir / split / "sharp")

    # Create val from last 10% of train
    train_blurs = sorted((gopro_dir / "train" / "blur").glob("*.png"))
    val_count = len(train_blurs) // 10
    if val_count > 0:
        console.print(f"  Moving {val_count} pairs to val split...")
        for f in train_blurs[-val_count:]:
            shutil.move(str(f), str(gopro_dir / "val" / "blur" / f.name))
            sharp_f = gopro_dir / "train" / "sharp" / f.name
            if sharp_f.exists():
                shutil.move(str(sharp_f), str(gopro_dir / "val" / "sharp" / f.name))

    for split in ["train", "val", "test"]:
        n = count_images(gopro_dir / split / "blur")
        console.print(f"  [green]GoPro {split}: {n} blur/sharp pairs[/green]")


def organize_gopro(zip_path_str: str):
    zip_path = Path(zip_path_str)
    if not zip_path.exists():
        console.print(f"[red]File not found: {zip_path}[/red]")
        return
    _organize_gopro_from_zip(zip_path)


# ════════════════════════════════════════════════════
# 4. DIV2K — Super-Resolution
# ════════════════════════════════════════════════════
def download_div2k():
    div2k_dir = DATASETS_DIR / "superres" / "DIV2K"
    for split, url_part, expected in [
        ("train", "DIV2K_train_HR", 800),
        ("val", "DIV2K_valid_HR", 100),
    ]:
        dest = div2k_dir / split
        dest.mkdir(parents=True, exist_ok=True)
        if count_images(dest) >= expected:
            console.print(f"  [green]DIV2K {split}: {count_images(dest)} images (complete)[/green]")
            continue
        zip_name = f"{url_part}.zip"
        zip_path = TMP_DIR / zip_name
        url = f"http://data.vision.ee.ethz.ch/cvl/DIV2K/{zip_name}"
        if _wget(url, zip_path):
            extract_dir = TMP_DIR / "DIV2K_extract"
            _unzip(zip_path, extract_dir)
            src = extract_dir / url_part
            if src.exists():
                n = copy_images(src, dest)
                console.print(f"  [green]DIV2K {split}: {n} images[/green]")
        else:
            console.print(f"  [yellow]DIV2K {split} auto-download failed[/yellow]")


def organize_div2k(zip_path_str: str, split: str):
    zip_path = Path(zip_path_str)
    if not zip_path.exists():
        console.print(f"[red]File not found: {zip_path}[/red]")
        return
    dest = DATASETS_DIR / "superres" / "DIV2K" / split
    dest.mkdir(parents=True, exist_ok=True)
    extract_dir = TMP_DIR / "DIV2K_extract"
    _unzip(zip_path, extract_dir)
    # Find the HR image directory
    for candidate in extract_dir.iterdir():
        if candidate.is_dir() and "HR" in candidate.name:
            n = copy_images(candidate, dest)
            console.print(f"[green]DIV2K {split}: {n} images[/green]")
            return
    # Fallback: copy all images from extract root
    n = copy_images(extract_dir, dest)
    console.print(f"[green]DIV2K {split}: {n} images[/green]")


# ════════════════════════════════════════════════════
# 5. SR Benchmarks: Set5, Set14, Urban100, BSDS100
# ════════════════════════════════════════════════════
def download_sr_benchmarks():
    sr_dir = DATASETS_DIR / "superres"
    repo_dir = TMP_DIR / "SR_benchmarks"
    if not repo_dir.exists():
        console.print("  Cloning SR benchmark repository...")
        run_cmd(["git", "clone", "--depth", "1",
                 "https://github.com/jbhuang0604/SelfExSR.git", str(repo_dir)])

    mapping = {"Set5": "Set5", "Set14": "Set14", "Urban100": "Urban100", "BSDS100": "BSD100"}
    for our_name, repo_name in mapping.items():
        dest = sr_dir / our_name / "test"
        dest.mkdir(parents=True, exist_ok=True)
        if count_images(dest) > 0:
            console.print(f"  [green]{our_name}: {count_images(dest)} images (exists)[/green]")
            continue
        src = repo_dir / "data" / repo_name
        if src.exists():
            n = copy_images(src, dest)
            console.print(f"  [green]{our_name}: {n} images[/green]")
        else:
            console.print(f"  [red]{our_name}: source not found[/red]")


# ════════════════════════════════════════════════════
# 6. LOL — Low-Light Enhancement
# ════════════════════════════════════════════════════
def download_lol():
    lol_dir = DATASETS_DIR / "lowlight" / "LOL"
    for split in ["train", "val", "test"]:
        (lol_dir / split / "low").mkdir(parents=True, exist_ok=True)
        (lol_dir / split / "high").mkdir(parents=True, exist_ok=True)
    if count_images(lol_dir / "train" / "low") > 0:
        n = count_images(lol_dir / "train" / "low")
        console.print(f"  [green]LOL train: {n} images (exists)[/green]")
        return
    zip_path = TMP_DIR / "LOLdataset.zip"
    if _gdown("157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB", zip_path):
        _organize_lol_from_zip(zip_path)
    else:
        console.print("  [yellow]Use --organize-lol with manually downloaded zip[/yellow]")


def _organize_lol_from_zip(zip_path: Path):
    lol_dir = DATASETS_DIR / "lowlight" / "LOL"
    for split in ["train", "val", "test"]:
        (lol_dir / split / "low").mkdir(parents=True, exist_ok=True)
        (lol_dir / split / "high").mkdir(parents=True, exist_ok=True)

    extract_dir = TMP_DIR / "LOL_extract"
    _unzip(zip_path, extract_dir)

    lol_root = None
    for candidate in [extract_dir, extract_dir / "LOLdataset", extract_dir / "LOL"]:
        if (candidate / "our485").exists():
            lol_root = candidate
            break
    if lol_root is None:
        for p in extract_dir.rglob("our485"):
            if p.is_dir():
                lol_root = p.parent
                break
    if lol_root is None:
        console.print("  [red]Could not find LOL structure (our485/eval15)[/red]")
        return

    if (lol_root / "our485" / "low").exists():
        for f in (lol_root / "our485" / "low").iterdir():
            if f.is_file():
                shutil.copy2(f, lol_dir / "train" / "low")
        for f in (lol_root / "our485" / "high").iterdir():
            if f.is_file():
                shutil.copy2(f, lol_dir / "train" / "high")

    if (lol_root / "eval15" / "low").exists():
        for f in (lol_root / "eval15" / "low").iterdir():
            if f.is_file():
                shutil.copy2(f, lol_dir / "test" / "low")
        for f in (lol_root / "eval15" / "high").iterdir():
            if f.is_file():
                shutil.copy2(f, lol_dir / "test" / "high")

    # Val: last 15% of training
    train_lows = sorted(f for f in (lol_dir / "train" / "low").glob("*") if f.is_file())
    val_count = max(1, len(train_lows) * 15 // 100)
    for f in train_lows[-val_count:]:
        shutil.move(str(f), str(lol_dir / "val" / "low" / f.name))
        high_f = lol_dir / "train" / "high" / f.name
        if high_f.exists():
            shutil.move(str(high_f), str(lol_dir / "val" / "high" / f.name))

    for split in ["train", "val", "test"]:
        n = count_images(lol_dir / split / "low")
        console.print(f"  [green]LOL {split}: {n} low/high pairs[/green]")


def organize_lol(zip_path_str: str):
    zip_path = Path(zip_path_str)
    if not zip_path.exists():
        console.print(f"[red]File not found: {zip_path}[/red]")
        return
    _organize_lol_from_zip(zip_path)


# ════════════════════════════════════════════════════
# Status + Manual Guide
# ════════════════════════════════════════════════════
def print_summary():
    table = Table(title="Dataset Status", show_lines=True)
    table.add_column("Task", style="cyan")
    table.add_column("Dataset", style="bold")
    table.add_column("Split")
    table.add_column("Images", justify="right", style="green")
    table.add_column("Status")

    rows = [
        ("Denoise", "BSD400", "train", DATASETS_DIR / "denoise" / "BSD400" / "train", 400),
        ("Denoise", "BSD68", "test", DATASETS_DIR / "denoise" / "BSD68" / "test", 68),
        ("Denoise", "SIDD", "train", DATASETS_DIR / "denoise" / "SIDD" / "train", 160),
        ("Deblur", "GoPro", "train", DATASETS_DIR / "deblur" / "GoPro" / "train" / "blur", 2000),
        ("Deblur", "GoPro", "val", DATASETS_DIR / "deblur" / "GoPro" / "val" / "blur", 200),
        ("Deblur", "GoPro", "test", DATASETS_DIR / "deblur" / "GoPro" / "test" / "blur", 1000),
        ("SuperRes", "DIV2K", "train", DATASETS_DIR / "superres" / "DIV2K" / "train", 800),
        ("SuperRes", "DIV2K", "val", DATASETS_DIR / "superres" / "DIV2K" / "val", 100),
        ("SuperRes", "Set5", "test", DATASETS_DIR / "superres" / "Set5" / "test", 5),
        ("SuperRes", "Set14", "test", DATASETS_DIR / "superres" / "Set14" / "test", 14),
        ("SuperRes", "Urban100", "test", DATASETS_DIR / "superres" / "Urban100" / "test", 100),
        ("SuperRes", "BSDS100", "test", DATASETS_DIR / "superres" / "BSDS100" / "test", 100),
        ("LowLight", "LOL", "train", DATASETS_DIR / "lowlight" / "LOL" / "train" / "low", 413),
        ("LowLight", "LOL", "val", DATASETS_DIR / "lowlight" / "LOL" / "val" / "low", 72),
        ("LowLight", "LOL", "test", DATASETS_DIR / "lowlight" / "LOL" / "test" / "low", 15),
    ]

    for task, ds, split, path, expected in rows:
        n = count_images(path)
        if n >= expected:
            status = "[green]READY[/green]"
        elif n > 0:
            status = f"[yellow]PARTIAL ({n}/{expected})[/yellow]"
        else:
            status = "[red]MISSING[/red]"
        table.add_row(task, ds, split, str(n), status)

    console.print(table)


def print_guide():
    console.print(Panel(
        "[bold underline]Complete Manual Download Guide[/bold underline]\n\n"

        "[bold cyan]1. BSD400 — Denoising Training (400 images, ~50MB)[/bold cyan]\n"
        "   wget https://github.com/cszn/DnCNN/raw/master/TrainingCodes/DnCNN_TrainingCodes_v1.0/data/Train400.zip\n"
        "   python scripts/download_datasets.py --organize-bsd400 Train400.zip\n\n"

        "[bold cyan]2. GoPro Large — Motion Deblurring (~6.5GB)[/bold cyan]\n"
        "   pip install gdown\n"
        "   gdown 1H0PIXvJH4c40pk7ou6nAwoxuR4Qh_Sa2 -O GOPRO_Large.zip\n"
        "   OR: https://drive.google.com/file/d/1H0PIXvJH4c40pk7ou6nAwoxuR4Qh_Sa2/view\n"
        "   python scripts/download_datasets.py --organize-gopro GOPRO_Large.zip\n\n"

        "[bold cyan]3. DIV2K — Super-Resolution Training (~3.3GB train + ~800MB val)[/bold cyan]\n"
        "   wget http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip\n"
        "   wget http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip\n"
        "   python scripts/download_datasets.py --organize-div2k-train DIV2K_train_HR.zip\n"
        "   python scripts/download_datasets.py --organize-div2k-val DIV2K_valid_HR.zip\n\n"

        "[bold cyan]4. SR Benchmarks — Set5/Set14/Urban100/BSDS100 (~60MB total)[/bold cyan]\n"
        "   git clone --depth 1 https://github.com/jbhuang0604/SelfExSR.git /tmp/SelfExSR\n"
        "   cp /tmp/SelfExSR/data/Set5/* datasets/superres/Set5/test/\n"
        "   cp /tmp/SelfExSR/data/Set14/* datasets/superres/Set14/test/\n"
        "   cp /tmp/SelfExSR/data/Urban100/* datasets/superres/Urban100/test/\n"
        "   cp /tmp/SelfExSR/data/BSD100/* datasets/superres/BSDS100/test/\n\n"

        "[bold cyan]5. LOL — Low-Light Enhancement (~350MB)[/bold cyan]\n"
        "   pip install gdown\n"
        "   gdown 157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB -O LOLdataset.zip\n"
        "   OR: https://drive.google.com/file/d/157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB/view\n"
        "   python scripts/download_datasets.py --organize-lol LOLdataset.zip\n\n"

        "[bold cyan]6. SIDD — Real-World Denoising (optional, ~12GB)[/bold cyan]\n"
        "   Visit: https://www.eecs.yorku.ca/~karim/sidd/dataset.php\n"
        "   Download 'SIDD-Medium Dataset - sRGB images only'\n"
        "   Place in: datasets/denoise/SIDD/train/ val/ test/\n",
        border_style="cyan",
    ))


# ════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════
ALL_DATASETS = {
    "bsd68": download_bsd68,
    "bsd400": download_bsd400,
    "sidd": download_sidd,
    "gopro": download_gopro,
    "div2k": download_div2k,
    "sr_benchmarks": download_sr_benchmarks,
    "lol": download_lol,
}


def main():
    parser = argparse.ArgumentParser(description="TaskCondDiff Dataset Downloader")
    parser.add_argument("--all", action="store_true", help="Try to download all datasets")
    parser.add_argument("--dataset", nargs="+", choices=list(ALL_DATASETS.keys()),
                        help="Download specific datasets")
    parser.add_argument("--status", action="store_true", help="Show dataset status only")
    parser.add_argument("--guide", action="store_true", help="Show manual download guide")
    parser.add_argument("--organize-gopro", type=str, metavar="ZIP",
                        help="Organize manually downloaded GoPro zip")
    parser.add_argument("--organize-lol", type=str, metavar="ZIP",
                        help="Organize manually downloaded LOL zip")
    parser.add_argument("--organize-div2k-train", type=str, metavar="ZIP",
                        help="Organize manually downloaded DIV2K train HR zip")
    parser.add_argument("--organize-div2k-val", type=str, metavar="ZIP",
                        help="Organize manually downloaded DIV2K val HR zip")
    parser.add_argument("--organize-bsd400", type=str, metavar="ZIP",
                        help="Organize manually downloaded BSD400/Train400 zip")
    args = parser.parse_args()

    if args.organize_gopro:
        organize_gopro(args.organize_gopro)
        print_summary()
        return
    if args.organize_lol:
        organize_lol(args.organize_lol)
        print_summary()
        return
    if args.organize_div2k_train:
        organize_div2k(args.organize_div2k_train, "train")
        print_summary()
        return
    if args.organize_div2k_val:
        organize_div2k(args.organize_div2k_val, "val")
        print_summary()
        return
    if args.organize_bsd400:
        organize_bsd400(args.organize_bsd400)
        print_summary()
        return
    if args.status:
        print_summary()
        return
    if args.guide:
        print_guide()
        print_summary()
        return

    if args.all:
        datasets_to_download = list(ALL_DATASETS.keys())
    elif args.dataset:
        datasets_to_download = args.dataset
    else:
        print_guide()
        print_summary()
        return

    console.rule("[bold]TaskCondDiff Dataset Downloader")
    for name in datasets_to_download:
        console.print(f"\n[bold yellow]>>> {name.upper()}[/bold yellow]")
        ALL_DATASETS[name]()

    console.print()
    print_summary()


if __name__ == "__main__":
    main()

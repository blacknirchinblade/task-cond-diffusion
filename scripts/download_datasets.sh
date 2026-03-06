#!/usr/bin/env bash
# =============================================================================
# scripts/download_datasets.sh
# Downloads all datasets required for Task-Conditioned Diffusion training.
#
# Usage:
#   chmod +x scripts/download_datasets.sh
#   ./scripts/download_datasets.sh --root datasets/ --tasks all
#   ./scripts/download_datasets.sh --root datasets/ --tasks denoise,superres
#
# Requirements: wget, unzip, tar (all standard on Linux/macOS)
# =============================================================================

set -euo pipefail

# ── Defaults ──────────────────────────────────────────────────────────────────
ROOT="datasets"
TASKS="all"

# ── Argument Parsing ──────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
  case "$1" in
    --root)   ROOT="$2";  shift 2 ;;
    --tasks)  TASKS="$2"; shift 2 ;;
    *) echo "Unknown argument: $1"; exit 1 ;;
  esac
done

log()  { echo "[$(date '+%H:%M:%S')] $*"; }
warn() { echo "[WARN] $*" >&2; }

mkdir -p "$ROOT"

# =============================================================================
# 1. DENOISING DATASETS
# =============================================================================
download_denoising() {
  log "=== Denoising Datasets ==="

  # ── BSD68 ──────────────────────────────────────────────────────────────────
  # Reference: Martin et al., ICCV 2001. Standard 68-image grayscale benchmark.
  log " -> BSD68"
  mkdir -p "$ROOT/denoise/BSD68"
  wget -q --show-progress -O "$ROOT/denoise/BSD68.zip" \
    "https://github.com/cszn/FFDNet/raw/master/testsets/BSD68.zip" || \
  warn "BSD68: direct link may be unavailable. Download manually from:"
  warn "  https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/"
  [ -f "$ROOT/denoise/BSD68.zip" ] && unzip -q "$ROOT/denoise/BSD68.zip" -d "$ROOT/denoise/" && rm "$ROOT/denoise/BSD68.zip"

  # ── SIDD (Smartphone Image Denoising Dataset) ──────────────────────────────
  # Reference: Abdelhamed et al., CVPR 2018.
  # Download from: https://www.eecs.yorku.ca/~kamel/sidd/
  log " -> SIDD (manual download required)"
  mkdir -p "$ROOT/denoise/SIDD/train"
  mkdir -p "$ROOT/denoise/SIDD/val"
  warn "SIDD requires registration. Download from:"
  warn "  https://www.eecs.yorku.ca/~kamel/sidd/dataset.php"
  warn "  Place: SIDD_Medium_Raw/Data/ → $ROOT/denoise/SIDD/train/"
  warn "  Place: SIDD_Validation/ → $ROOT/denoise/SIDD/val/"

  # ── DND (Darmstadt Noise Dataset) ─────────────────────────────────────────
  # Reference: Plotz & Roth, CVPR 2017.
  # Download from: https://noise.visinf.tu-darmstadt.de/
  log " -> DND (manual download required)"
  mkdir -p "$ROOT/denoise/DND"
  warn "DND requires form submission. Download from:"
  warn "  https://noise.visinf.tu-darmstadt.de/downloads/"
  warn "  Place contents → $ROOT/denoise/DND/"
}

# =============================================================================
# 2. DEBLURRING DATASETS
# =============================================================================
download_deblur() {
  log "=== Deblurring Datasets ==="

  # ── GoPro ─────────────────────────────────────────────────────────────────
  # Reference: Nah et al., CVPR 2017. 3214 pairs (train+test).
  log " -> GoPro"
  mkdir -p "$ROOT/deblur/GoPro"
  log "    Downloading GoPro (9.4 GB) — this may take a while..."
  wget -q --show-progress -O "$ROOT/deblur/GoPro.zip" \
    "https://seungjunnah.github.io/Datasets/gopro_large.zip" || {
    warn "Primary link failed. Try Google Drive:"
    warn "  https://drive.google.com/file/d/1y4wvPdOG3mojpFCHTqLgriexhbjoWVkK"
    warn "  Place extracted folder → $ROOT/deblur/GoPro/"
  }
  [ -f "$ROOT/deblur/GoPro.zip" ] && {
    unzip -q "$ROOT/deblur/GoPro.zip" -d "$ROOT/deblur/"
    rm "$ROOT/deblur/GoPro.zip"
  }

  # ── HIDE (additional deblur data) ─────────────────────────────────────────
  # Reference: Shen et al., ICCV 2019.
  log " -> HIDE (supplementary deblur, manual)"
  warn "HIDE dataset: https://github.com/joanshen0508/HA_deblur"
  warn "  Place extracted → $ROOT/deblur/HIDE/"
}

# =============================================================================
# 3. SUPER-RESOLUTION DATASETS
# =============================================================================
download_superres() {
  log "=== Super-Resolution Datasets ==="

  # ── DIV2K ─────────────────────────────────────────────────────────────────
  # Reference: Agustsson & Timofte, CVPR Workshop (NTIRE) 2017.
  # 800 training + 100 validation high-res images.
  log " -> DIV2K train HR"
  mkdir -p "$ROOT/superres/DIV2K/train"
  wget -q --show-progress -O "$ROOT/superres/DIV2K_train_HR.zip" \
    "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip"
  unzip -q "$ROOT/superres/DIV2K_train_HR.zip" -d "$ROOT/superres/DIV2K/train/"
  rm "$ROOT/superres/DIV2K_train_HR.zip"

  log " -> DIV2K val HR"
  mkdir -p "$ROOT/superres/DIV2K/val"
  wget -q --show-progress -O "$ROOT/superres/DIV2K_valid_HR.zip" \
    "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
  unzip -q "$ROOT/superres/DIV2K_valid_HR.zip" -d "$ROOT/superres/DIV2K/val/"
  rm "$ROOT/superres/DIV2K_valid_HR.zip"

  # ── Flickr2K (additional SR training data, ~2650 images) ──────────────────
  # Reference: Timofte et al., CVPR Workshop 2017.
  log " -> Flickr2K"
  mkdir -p "$ROOT/superres/Flickr2K"
  wget -q --show-progress -O "$ROOT/superres/Flickr2K.zip" \
    "http://cv.snu.ac.kr/research/EDSR/Flickr2K.tar" || \
  warn "Flickr2K: place manually → $ROOT/superres/Flickr2K/"

  # ── Classic SR Benchmark Sets ─────────────────────────────────────────────
  log " -> Set5 / Set14 / Urban100 / BSDS100"
  wget -q --show-progress -O "$ROOT/superres/benchmark.zip" \
    "https://cv.snu.ac.kr/research/EDSR/benchmark.tar" || {
    warn "Benchmark sets: download from EDSR repo"
    warn "  https://github.com/sanghyun-son/EDSR-PyTorch"
    warn "  Place: Set5/ Set14/ Urban100/ BSDS100/ → $ROOT/superres/"
  }
  [ -f "$ROOT/superres/benchmark.zip" ] && {
    tar -xf "$ROOT/superres/benchmark.zip" -C "$ROOT/superres/"
    rm "$ROOT/superres/benchmark.zip"
  }
}

# =============================================================================
# 4. LOW-LIGHT ENHANCEMENT DATASETS
# =============================================================================
download_lowlight() {
  log "=== Low-Light Datasets ==="

  # ── LOL (Low-Light Dataset) ────────────────────────────────────────────────
  # Reference: Wei et al., BMVC 2018. 485 train + 15 eval paired images.
  log " -> LOL v1"
  mkdir -p "$ROOT/lowlight/LOL/train"
  mkdir -p "$ROOT/lowlight/LOL/eval15"
  warn "LOL v1: Download from:"
  warn "  https://daooshee.github.io/BMVC2018website/"
  warn "  Or: https://drive.google.com/open?id=157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB"
  warn "  Place: our485/ → $ROOT/lowlight/LOL/train/"
  warn "  Place: eval15/ → $ROOT/lowlight/LOL/eval15/"

  # ── LOL v2 (Real/Synthetic) ────────────────────────────────────────────────
  # Reference: Yang et al., TPAMI 2021.
  log " -> LOL v2 (Real + Synthetic)"
  mkdir -p "$ROOT/lowlight/LOL_v2_real"
  mkdir -p "$ROOT/lowlight/LOL_v2_synthetic"
  warn "LOL v2: https://github.com/flyywh/CVPR-2020-Semi-Low-Light"
  warn "  Place Real → $ROOT/lowlight/LOL_v2_real/"
  warn "  Place Synthetic → $ROOT/lowlight/LOL_v2_synthetic/"

  # ── SID (See-In-the-Dark) ─────────────────────────────────────────────────
  # Reference: Chen et al., CVPR 2018. Sony + Fuji raw short/long exposure pairs.
  log " -> SID (manual, ~25 GB)"
  mkdir -p "$ROOT/lowlight/SID/train"
  mkdir -p "$ROOT/lowlight/SID/val"
  warn "SID: Download from:"
  warn "  https://cchen156.github.io/SID.html"
  warn "  Sony subset (~25 GB) is sufficient for initial experiments"
  warn "  Place Sony/short/ Sony/long/ → $ROOT/lowlight/SID/"

  # ── VE-LOL (additional) ────────────────────────────────────────────────────
  log " -> VE-LOL (supplementary)"
  warn "VE-LOL: https://flyywh.github.io/IJCV2021LowLight_VELOL/"
  warn "  Place → $ROOT/lowlight/VE-LOL/"
}

# =============================================================================
# DISPATCH
# =============================================================================
case "$TASKS" in
  all)
    download_denoising
    download_deblur
    download_superres
    download_lowlight
    ;;
  *denoise*)  download_denoising ;&
  *deblur*)   download_deblur ;;
  *superres*) download_superres ;;
  *lowlight*) download_lowlight ;;
esac

log "=== Dataset download complete. ==="
log "Check $ROOT/ for any datasets requiring manual download (see WARN messages above)."

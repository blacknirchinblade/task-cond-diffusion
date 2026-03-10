#!/usr/bin/env bash
# ============================================================================
# Download missing benchmark/test datasets for TaskCondDiff
# Run: bash scripts/download_missing_datasets.sh
# ============================================================================
set -euo pipefail

DATASETS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/datasets"
TMP="/tmp/taskcond_downloads"
mkdir -p "$TMP"

echo "╔══════════════════════════════════════════════════════════╗"
echo "║       TaskCondDiff — Missing Dataset Downloader         ║"
echo "╚══════════════════════════════════════════════════════════╝"

# ── 1. BSD68 (Color, 68 test images for denoising) ───────────────────────
echo ""
echo "[1/4] BSD68 test set..."
BSD68_DIR="${DATASETS_DIR}/denoise/BSD68/test"
mkdir -p "$BSD68_DIR"
if [ "$(ls "$BSD68_DIR"/*.png 2>/dev/null | wc -l)" -lt 68 ]; then
    cd "$TMP"
    git clone --depth 1 https://github.com/clausmichele/CBSD68-dataset.git cbsd68 2>/dev/null || true
    if [ -d "cbsd68/CBSD68" ]; then
        cp cbsd68/CBSD68/*.png "$BSD68_DIR/"
        echo "  ✓ BSD68: $(ls "$BSD68_DIR"/*.png | wc -l) images"
    else
        echo "  ✗ Failed. Manual: git clone https://github.com/clausmichele/CBSD68-dataset.git"
        echo "    Then: cp CBSD68-dataset/CBSD68/*.png $BSD68_DIR/"
    fi
else
    echo "  ✓ BSD68 already has $(ls "$BSD68_DIR"/*.png | wc -l) images"
fi

# ── 2. SR Benchmark Sets (Set5, Set14, BSDS100, Urban100) ────────────────
echo ""
echo "[2/4] SR benchmark test sets..."
cd "$TMP"
if [ ! -d "SelfExSR" ]; then
    git clone --depth 1 https://github.com/jbhuang0604/SelfExSR.git 2>/dev/null || true
fi

for name in Set5 Set14 Urban100; do
    DIR="${DATASETS_DIR}/superres/${name}/test"
    mkdir -p "$DIR"
    if [ "$(find "$DIR" -type f \( -name '*.png' -o -name '*.bmp' \) | wc -l)" -eq 0 ]; then
        if [ -d "SelfExSR/data/${name}" ]; then
            cp SelfExSR/data/${name}/*.bmp "$DIR/" 2>/dev/null || true
            cp SelfExSR/data/${name}/*.png "$DIR/" 2>/dev/null || true
            echo "  ✓ ${name}: $(find "$DIR" -type f | wc -l) images"
        else
            echo "  ✗ ${name}: SelfExSR/data/${name} not found"
        fi
    else
        echo "  ✓ ${name} already has $(find "$DIR" -type f | wc -l) images"
    fi
done

# BSDS100
BSDS_DIR="${DATASETS_DIR}/superres/BSDS100/test"
mkdir -p "$BSDS_DIR"
if [ "$(find "$BSDS_DIR" -type f \( -name '*.png' -o -name '*.jpg' \) | wc -l)" -eq 0 ]; then
    if [ -d "SelfExSR/data/BSD100" ]; then
        cp SelfExSR/data/BSD100/*.jpg "$BSDS_DIR/" 2>/dev/null || true
        cp SelfExSR/data/BSD100/*.png "$BSDS_DIR/" 2>/dev/null || true
        echo "  ✓ BSDS100: $(find "$BSDS_DIR" -type f | wc -l) images"
    fi
else
    echo "  ✓ BSDS100 already has $(find "$BSDS_DIR" -type f | wc -l) images"
fi

# ── 3. DIV2K validation (if not already downloaded) ──────────────────────
echo ""
echo "[3/4] DIV2K validation HR..."
DIV2K_VAL="${DATASETS_DIR}/superres/DIV2K/val"
mkdir -p "$DIV2K_VAL"
if [ "$(ls "$DIV2K_VAL"/*.png 2>/dev/null | wc -l)" -lt 100 ]; then
    cd "$TMP"
    if [ ! -f "DIV2K_valid_HR.zip" ]; then
        wget -q --show-progress "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip" -O DIV2K_valid_HR.zip
    fi
    unzip -qo DIV2K_valid_HR.zip -d div2k_val 2>/dev/null
    cp div2k_val/DIV2K_valid_HR/*.png "$DIV2K_VAL/" 2>/dev/null || true
    echo "  ✓ DIV2K val: $(ls "$DIV2K_VAL"/*.png | wc -l) images"
else
    echo "  ✓ DIV2K val already has $(ls "$DIV2K_VAL"/*.png | wc -l) images"
fi

# ── 4. Fix DIV2K train structure ─────────────────────────────────────────
echo ""
echo "[4/4] Verifying DIV2K train structure..."
DIV2K_TRAIN="${DATASETS_DIR}/superres/DIV2K/train"
# Images are in DIV2K_train_HR/ subdirectory — move or symlink them to train/
if [ -d "${DIV2K_TRAIN}/DIV2K_train_HR" ] && [ "$(ls "${DIV2K_TRAIN}"/*.png 2>/dev/null | wc -l)" -lt 800 ]; then
    # Move images up one level
    mv "${DIV2K_TRAIN}/DIV2K_train_HR/"*.png "${DIV2K_TRAIN}/" 2>/dev/null || true
    rmdir "${DIV2K_TRAIN}/DIV2K_train_HR" 2>/dev/null || true
    rmdir "${DIV2K_TRAIN}/HR" 2>/dev/null || true
    echo "  ✓ DIV2K train: $(ls "${DIV2K_TRAIN}"/*.png 2>/dev/null | wc -l) images (moved from subdirectory)"
else
    echo "  ✓ DIV2K train: $(ls "${DIV2K_TRAIN}"/*.png 2>/dev/null | wc -l) images"
fi

# ── Summary ──────────────────────────────────────────────────────────────
echo ""
echo "╔══════════════════════════════════════════════════════════╗"
echo "║                     DATASET SUMMARY                     ║"
echo "╠══════════════════════════════════════════════════════════╣"
echo "║                                                          ║"
for task in deblur denoise lowlight superres; do
    printf "║  %-56s ║\n" "[$task]"
    for ds in "${DATASETS_DIR}/${task}/"*/; do
        dsname=$(basename "$ds")
        for split in train val test; do
            if [ -d "${ds}${split}" ]; then
                cnt=$(find "${ds}${split}" -type f \( -name '*.png' -o -name '*.PNG' -o -name '*.jpg' -o -name '*.bmp' \) | wc -l)
                printf "║    %-20s %-8s %5d images      ║\n" "$dsname" "$split" "$cnt"
            fi
        done
    done
done
echo "║                                                          ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""
echo "Disk usage: $(du -sh "${DATASETS_DIR}" | cut -f1)"

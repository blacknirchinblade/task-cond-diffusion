#!/usr/bin/env bash
# Download and organize all datasets for TaskCondDiff
# Usage: bash scripts/download_datasets.sh
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASETS_DIR="${PROJECT_ROOT}/datasets"
TMP_DIR="${PROJECT_ROOT}/.tmp_downloads"
mkdir -p "$TMP_DIR"

echo "==============================================="
echo " TaskCondDiff Dataset Downloader"
echo " Project root: ${PROJECT_ROOT}"
echo "==============================================="

# ──────────────────────────────────────────────────
# 1. BSD400 (Training) + BSD68 (Testing) — Denoising
# ──────────────────────────────────────────────────
download_bsd() {
    echo ""
    echo "[1/7] Downloading BSD400 + BSD68 for denoising..."

    local DENOISE_DIR="${DATASETS_DIR}/denoise"
    mkdir -p "${DENOISE_DIR}/BSD400/train" "${DENOISE_DIR}/BSD68/test"

    # BSD68 — standard 68-image denoising test set (color version CBSD68)
    if [ -z "$(ls -A "${DENOISE_DIR}/BSD68/test" 2>/dev/null)" ]; then
        echo "  Downloading CBSD68 test set..."
        cd "$TMP_DIR"
        if [ ! -d "BSD68_repo" ]; then
            git clone --depth 1 https://github.com/clausmichele/CBSD68-dataset.git BSD68_repo 2>/dev/null || true
        fi
        if [ -d "BSD68_repo/CBSD68" ]; then
            cp BSD68_repo/CBSD68/*.png "${DENOISE_DIR}/BSD68/test/" 2>/dev/null || true
        fi
        echo "  BSD68 test: $(ls "${DENOISE_DIR}/BSD68/test" 2>/dev/null | wc -l) images"
    else
        echo "  BSD68 already exists, skipping."
    fi

    # BSD400 — 400-image training set from DnCNN
    if [ -z "$(ls -A "${DENOISE_DIR}/BSD400/train" 2>/dev/null)" ]; then
        echo "  Downloading BSD400 training set..."
        cd "$TMP_DIR"
        if [ ! -f "Train400.zip" ]; then
            wget -q --show-progress -O Train400.zip \
                "https://github.com/cszn/DnCNN/raw/master/TrainingCodes/DnCNN_TrainingCodes_v1.0/data/Train400.zip" 2>/dev/null || true
        fi
        if [ -f "Train400.zip" ]; then
            unzip -qo Train400.zip -d Train400_extract 2>/dev/null || true
            find Train400_extract -type f \( -name "*.png" -o -name "*.jpg" -o -name "*.bmp" \) \
                -exec cp {} "${DENOISE_DIR}/BSD400/train/" \; 2>/dev/null || true
        fi
        echo "  BSD400 train: $(ls "${DENOISE_DIR}/BSD400/train" 2>/dev/null | wc -l) images"
    else
        echo "  BSD400 already exists, skipping."
    fi
}

# ──────────────────────────────────────────────────
# 2. SIDD — Smartphone Image Denoising Dataset
# ──────────────────────────────────────────────────
download_sidd() {
    echo ""
    echo "[2/7] Downloading SIDD for denoising..."

    local SIDD_DIR="${DATASETS_DIR}/denoise/SIDD"
    mkdir -p "${SIDD_DIR}/train" "${SIDD_DIR}/val" "${SIDD_DIR}/test"

    if [ -z "$(ls -A "${SIDD_DIR}/val" 2>/dev/null)" ]; then
        echo "  SIDD requires manual download from https://www.eecs.yorku.ca/~karim/sidd/dataset.php"
        echo "  Download SIDD-Medium Dataset (sRGB) and extract to ${SIDD_DIR}/"
        echo "  Place noisy+clean pairs in train/, val/, test/ subfolders."
        echo "  Skipping automatic download for now (using BSD400 as primary denoising training data)."
    else
        echo "  SIDD already exists, skipping."
    fi
}

# ──────────────────────────────────────────────────
# 3. GoPro — Motion Deblurring Dataset
# ──────────────────────────────────────────────────
download_gopro() {
    echo ""
    echo "[3/7] Downloading GoPro for deblurring..."

    local GOPRO_DIR="${DATASETS_DIR}/deblur/GoPro"
    mkdir -p "${GOPRO_DIR}/train/blur" "${GOPRO_DIR}/train/sharp" \
             "${GOPRO_DIR}/val/blur" "${GOPRO_DIR}/val/sharp" \
             "${GOPRO_DIR}/test/blur" "${GOPRO_DIR}/test/sharp"

    if [ -z "$(ls -A "${GOPRO_DIR}/train/blur" 2>/dev/null)" ]; then
        echo "  Downloading GoPro Large dataset via gdown..."
        cd "$TMP_DIR"

        pip install -q gdown 2>/dev/null || true

        if [ ! -f "GOPRO_Large.zip" ]; then
            gdown "1H0PIXvJH4c40pk7ou6nAwoxuR4Qh_Sa2" -O GOPRO_Large.zip 2>/dev/null || true
        fi

        if [ -f "GOPRO_Large.zip" ]; then
            echo "  Extracting GoPro (this may take a while)..."
            unzip -qo GOPRO_Large.zip -d GOPRO_extract 2>/dev/null || true

            if [ -d "GOPRO_extract/GOPRO_Large" ]; then
                for split in train test; do
                    if [ -d "GOPRO_extract/GOPRO_Large/${split}" ]; then
                        for scene in GOPRO_extract/GOPRO_Large/${split}/*/; do
                            if [ -d "${scene}blur" ]; then
                                cp "${scene}blur/"*.png "${GOPRO_DIR}/${split}/blur/" 2>/dev/null || true
                            fi
                            if [ -d "${scene}sharp" ]; then
                                cp "${scene}sharp/"*.png "${GOPRO_DIR}/${split}/sharp/" 2>/dev/null || true
                            fi
                        done
                    fi
                done

                # Create val from last 10% of train
                total=$(ls "${GOPRO_DIR}/train/blur/" 2>/dev/null | wc -l)
                val_count=$((total / 10))
                if [ "$val_count" -gt 0 ]; then
                    ls "${GOPRO_DIR}/train/blur/" | sort | tail -n "$val_count" | while read f; do
                        mv "${GOPRO_DIR}/train/blur/$f" "${GOPRO_DIR}/val/blur/" 2>/dev/null || true
                        mv "${GOPRO_DIR}/train/sharp/$f" "${GOPRO_DIR}/val/sharp/" 2>/dev/null || true
                    done
                fi
            fi
        else
            echo "  GoPro download failed. Please download manually:"
            echo "  gdown 1H0PIXvJH4c40pk7ou6nAwoxuR4Qh_Sa2 -O GOPRO_Large.zip"
        fi

        echo "  GoPro train blur: $(ls "${GOPRO_DIR}/train/blur" 2>/dev/null | wc -l) images"
        echo "  GoPro val blur: $(ls "${GOPRO_DIR}/val/blur" 2>/dev/null | wc -l) images"
        echo "  GoPro test blur: $(ls "${GOPRO_DIR}/test/blur" 2>/dev/null | wc -l) images"
    else
        echo "  GoPro already exists, skipping."
    fi
}

# ──────────────────────────────────────────────────
# 4. DIV2K — Super-Resolution Training
# ──────────────────────────────────────────────────
download_div2k() {
    echo ""
    echo "[4/7] Downloading DIV2K for super-resolution..."

    local DIV2K_DIR="${DATASETS_DIR}/superres/DIV2K"
    mkdir -p "${DIV2K_DIR}/train" "${DIV2K_DIR}/val"

    if [ -z "$(ls -A "${DIV2K_DIR}/train" 2>/dev/null)" ]; then
        echo "  Downloading DIV2K training HR images..."
        cd "$TMP_DIR"

        if [ ! -f "DIV2K_train_HR.zip" ]; then
            wget -q --show-progress \
                "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_train_HR.zip" \
                -O DIV2K_train_HR.zip 2>/dev/null || true
        fi

        if [ -f "DIV2K_train_HR.zip" ]; then
            unzip -qo DIV2K_train_HR.zip -d DIV2K_extract 2>/dev/null || true
            if [ -d "DIV2K_extract/DIV2K_train_HR" ]; then
                cp DIV2K_extract/DIV2K_train_HR/*.png "${DIV2K_DIR}/train/" 2>/dev/null || true
            fi
        fi
        echo "  DIV2K train: $(ls "${DIV2K_DIR}/train" 2>/dev/null | wc -l) images"
    else
        echo "  DIV2K train already exists, skipping."
    fi

    if [ -z "$(ls -A "${DIV2K_DIR}/val" 2>/dev/null)" ]; then
        echo "  Downloading DIV2K validation HR images..."
        cd "$TMP_DIR"

        if [ ! -f "DIV2K_valid_HR.zip" ]; then
            wget -q --show-progress \
                "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip" \
                -O DIV2K_valid_HR.zip 2>/dev/null || true
        fi

        if [ -f "DIV2K_valid_HR.zip" ]; then
            unzip -qo DIV2K_valid_HR.zip -d DIV2K_extract 2>/dev/null || true
            if [ -d "DIV2K_extract/DIV2K_valid_HR" ]; then
                cp DIV2K_extract/DIV2K_valid_HR/*.png "${DIV2K_DIR}/val/" 2>/dev/null || true
            fi
        fi
        echo "  DIV2K val: $(ls "${DIV2K_DIR}/val" 2>/dev/null | wc -l) images"
    else
        echo "  DIV2K val already exists, skipping."
    fi
}

# ──────────────────────────────────────────────────
# 5. SR Benchmark Sets: Set5, Set14, BSDS100, Urban100
# ──────────────────────────────────────────────────
download_sr_benchmarks() {
    echo ""
    echo "[5/7] Downloading SR benchmark test sets..."

    local SR_DIR="${DATASETS_DIR}/superres"

    cd "$TMP_DIR"
    if [ ! -d "SR_benchmarks" ]; then
        echo "  Cloning SR benchmark repository..."
        git clone --depth 1 https://github.com/jbhuang0604/SelfExSR.git SR_benchmarks 2>/dev/null || true
    fi

    # Set5
    if [ -z "$(ls -A "${SR_DIR}/Set5/test" 2>/dev/null)" ]; then
        mkdir -p "${SR_DIR}/Set5/test"
        if [ -d "SR_benchmarks/data/Set5" ]; then
            find SR_benchmarks/data/Set5 -type f \( -name "*.bmp" -o -name "*.png" \) \
                -exec cp {} "${SR_DIR}/Set5/test/" \; 2>/dev/null || true
        fi
        echo "  Set5: $(ls "${SR_DIR}/Set5/test" 2>/dev/null | wc -l) images"
    fi

    # Set14
    if [ -z "$(ls -A "${SR_DIR}/Set14/test" 2>/dev/null)" ]; then
        mkdir -p "${SR_DIR}/Set14/test"
        if [ -d "SR_benchmarks/data/Set14" ]; then
            find SR_benchmarks/data/Set14 -type f \( -name "*.bmp" -o -name "*.png" \) \
                -exec cp {} "${SR_DIR}/Set14/test/" \; 2>/dev/null || true
        fi
        echo "  Set14: $(ls "${SR_DIR}/Set14/test" 2>/dev/null | wc -l) images"
    fi

    # Urban100
    if [ -z "$(ls -A "${SR_DIR}/Urban100/test" 2>/dev/null)" ]; then
        mkdir -p "${SR_DIR}/Urban100/test"
        if [ -d "SR_benchmarks/data/Urban100" ]; then
            find SR_benchmarks/data/Urban100 -type f \( -name "*.bmp" -o -name "*.png" \) \
                -exec cp {} "${SR_DIR}/Urban100/test/" \; 2>/dev/null || true
        fi
        echo "  Urban100: $(ls "${SR_DIR}/Urban100/test" 2>/dev/null | wc -l) images"
    fi

    # BSDS100
    if [ -z "$(ls -A "${SR_DIR}/BSDS100/test" 2>/dev/null)" ]; then
        mkdir -p "${SR_DIR}/BSDS100/test"
        if [ -d "SR_benchmarks/data/BSD100" ]; then
            find SR_benchmarks/data/BSD100 -type f \( -name "*.jpg" -o -name "*.png" \) \
                -exec cp {} "${SR_DIR}/BSDS100/test/" \; 2>/dev/null || true
        fi
        echo "  BSDS100: $(ls "${SR_DIR}/BSDS100/test" 2>/dev/null | wc -l) images"
    fi
}

# ──────────────────────────────────────────────────
# 6. LOL — Low-light Enhancement
# ──────────────────────────────────────────────────
download_lol() {
    echo ""
    echo "[6/7] Downloading LOL for low-light enhancement..."

    local LOL_DIR="${DATASETS_DIR}/lowlight/LOL"
    mkdir -p "${LOL_DIR}/train/low" "${LOL_DIR}/train/high" \
             "${LOL_DIR}/val/low" "${LOL_DIR}/val/high" \
             "${LOL_DIR}/test/low" "${LOL_DIR}/test/high"

    if [ -z "$(ls -A "${LOL_DIR}/train/low" 2>/dev/null)" ]; then
        echo "  Downloading LOL dataset via gdown..."
        cd "$TMP_DIR"

        pip install -q gdown 2>/dev/null || true

        if [ ! -f "LOLdataset.zip" ]; then
            gdown "157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB" \
                -O LOLdataset.zip 2>/dev/null || true
        fi

        if [ -f "LOLdataset.zip" ]; then
            echo "  Extracting LOL..."
            unzip -qo LOLdataset.zip -d LOL_extract 2>/dev/null || true

            # Find the actual root
            LOL_ROOT=""
            for candidate in "LOL_extract" "LOL_extract/LOLdataset" "LOL_extract/LOL" "LOL_extract/our485"; do
                if [ -d "${candidate}/our485" ]; then
                    LOL_ROOT="$candidate"
                    break
                fi
            done

            if [ -n "$LOL_ROOT" ]; then
                # Training data (our485)
                if [ -d "${LOL_ROOT}/our485/low" ]; then
                    cp "${LOL_ROOT}/our485/low/"* "${LOL_DIR}/train/low/" 2>/dev/null || true
                    cp "${LOL_ROOT}/our485/high/"* "${LOL_DIR}/train/high/" 2>/dev/null || true
                fi

                # Test data (eval15)
                if [ -d "${LOL_ROOT}/eval15/low" ]; then
                    cp "${LOL_ROOT}/eval15/low/"* "${LOL_DIR}/test/low/" 2>/dev/null || true
                    cp "${LOL_ROOT}/eval15/high/"* "${LOL_DIR}/test/high/" 2>/dev/null || true
                fi

                # Create val from last 15% of train
                total=$(ls "${LOL_DIR}/train/low/" 2>/dev/null | wc -l)
                val_count=$((total * 15 / 100))
                if [ "$val_count" -gt 0 ]; then
                    ls "${LOL_DIR}/train/low/" | sort | tail -n "$val_count" | while read f; do
                        mv "${LOL_DIR}/train/low/$f" "${LOL_DIR}/val/low/" 2>/dev/null || true
                        mv "${LOL_DIR}/train/high/$f" "${LOL_DIR}/val/high/" 2>/dev/null || true
                    done
                fi
            fi
        else
            echo "  LOL download failed. Please download manually:"
            echo "  gdown 157bjO1_cFuSd0HWDUuAmcHRJDVyWpOxB -O LOLdataset.zip"
        fi

        echo "  LOL train low: $(ls "${LOL_DIR}/train/low" 2>/dev/null | wc -l) images"
        echo "  LOL val low: $(ls "${LOL_DIR}/val/low" 2>/dev/null | wc -l) images"
        echo "  LOL test low: $(ls "${LOL_DIR}/test/low" 2>/dev/null | wc -l) images"
    else
        echo "  LOL already exists, skipping."
    fi
}

# ──────────────────────────────────────────────────
# 7. Summary
# ──────────────────────────────────────────────────
print_summary() {
    echo ""
    echo "==============================================="
    echo " Dataset Download Summary"
    echo "==============================================="
    echo ""
    for task_dir in "${DATASETS_DIR}"/*/; do
        task=$(basename "$task_dir")
        echo "[$task]"
        for dataset_dir in "${task_dir}"*/; do
            dataset=$(basename "$dataset_dir")
            for split_dir in "${dataset_dir}"*/; do
                split=$(basename "$split_dir")
                if [ -d "$split_dir" ]; then
                    count=$(find "$split_dir" -type f \( -name "*.png" -o -name "*.jpg" -o -name "*.bmp" -o -name "*.jpeg" \) | wc -l)
                    echo "  ${dataset}/${split}: ${count} images"
                fi
            done
        done
        echo ""
    done
    echo "==============================================="
    du -sh "${DATASETS_DIR}" 2>/dev/null || true
    echo "==============================================="
}

# ──────────────────────────────────────────────────
# Run all downloads
# ──────────────────────────────────────────────────
download_bsd
download_sidd
download_gopro
download_div2k
download_sr_benchmarks
download_lol
print_summary

echo ""
echo "Done! Check the summary above for any datasets that need manual download."

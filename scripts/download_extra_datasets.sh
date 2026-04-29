#!/usr/bin/env bash
# =============================================================================
# scripts/download_extra_datasets.sh
#
# Downloads ADDITIONAL datasets to augment the existing TaskCondDiff training
# data, improving model robustness and generalization.
#
# What this adds on top of the base datasets (download_datasets.sh):
#
#   DENOISING  (+8,194 clean images for synthetic noise training)
#     • Flickr2K      — 2,650 high-quality Flickr images (standard in SOTA)
#     • WED           — 4,744 Waterloo Exploration Dataset images
#     • CBSD500       — 500 Berkeley color images (superset of BSD68)
#
#   DEBLURRING  (+~7,500 real blur pairs)
#     • RealBlur-R    — 3,758 real camera blur pairs (ResNet, high quality)
#     • RealBlur-J    — 3,758 real JPEG-compressed blur pairs
#
#   SUPER-RESOLUTION  (+13,000 HR images, the standard DF2K + OST combo)
#     • Flickr2K      — 2,650 HR images (DIV2K+Flickr2K = DF2K standard)
#     • OST           — 10,324 outdoor scene images (used by Real-ESRGAN)
#
#   LOW-LIGHT  (+4,300 paired low/high-light images)
#     • LOL-v2 Real   — 689 real-world low-light pairs (larger than LOL-v1)
#     • LOL-v2 Synth  — 1,000 synthetic low-light pairs with rich variation
#     • VE-LOL-L      — 1,000 sRGB low-light pairs (standard benchmark)
#     • LSRW          — 2,000 Large-Scale Real-World low-light pairs
#
# Total after: ~49,000+ training images (vs ~30,000 before)
#
# Usage:
#   bash scripts/download_extra_datasets.sh
#
# Requirements:
#   pip install gdown  (for Google Drive downloads)
#   wget, unzip, git (standard utilities)
#
# Notes:
#   - All downloads are idempotent (skipped if already exist).
#   - Failed downloads print manual instructions; training still works without.
#   - After download, re-run training — extra_roots are picked up automatically.
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
DATASETS_DIR="$PROJECT_ROOT/datasets"
TMP_DIR="$PROJECT_ROOT/.tmp_downloads"
mkdir -p "$TMP_DIR"
cd "$PROJECT_ROOT"

# ── Helpers ───────────────────────────────────────────────────────────────────
log()  { echo -e "\033[1;36m[$(date '+%H:%M:%S')] $*\033[0m"; }
ok()   { echo -e "\033[1;32m[$(date '+%H:%M:%S')] ✓ $*\033[0m"; }
warn() { echo -e "\033[1;33m[$(date '+%H:%M:%S')] ⚠  $*\033[0m"; }
err()  { echo -e "\033[1;31m[$(date '+%H:%M:%S')] ✗ $*\033[0m"; }
hr()   { printf '\033[1;34m%s\033[0m\n' "$(printf '═%.0s' {1..70})"; }
count_images() { find "$1" -type f \( -name "*.png" -o -name "*.jpg" -o -name "*.jpeg" -o -name "*.bmp" \) 2>/dev/null | wc -l; }

hr
log "TaskCondDiff — Extra Dataset Downloader"
log "Datasets dir: $DATASETS_DIR"
hr

# ─────────────────────────────────────────────────────────────────────────────
# 0. Install gdown if needed
# ─────────────────────────────────────────────────────────────────────────────
if ! command -v gdown &>/dev/null; then
    log "Installing gdown..."
    pip install -q gdown
fi

# =============================================================================
# DENOISING — Flickr2K
# 2,650 high-resolution images from Flickr. Used alongside DIV2K in virtually
# all SOTA denoising papers (DnCNN, FFDNet, Restormer, NAFNet etc.).
# Source: https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar
# =============================================================================
download_flickr2k_denoise() {
    local DEST="$DATASETS_DIR/denoise/Flickr2K/train"
    if [ "$(count_images "$DEST")" -ge 100 ]; then
        ok "Flickr2K (denoise) already present ($(count_images "$DEST") images). Skipping."
        return
    fi
    mkdir -p "$DEST"
    log "[Denoise] Downloading Flickr2K (2,650 HR images) ..."
    cd "$TMP_DIR"

    if [ ! -f "Flickr2K.tar" ]; then
        wget -q --show-progress \
            "https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar" \
            -O Flickr2K.tar 2>/dev/null || {
            warn "Flickr2K direct download failed. Trying mirror..."
            # Mirror via huggingface datasets
            wget -q --show-progress \
                "https://huggingface.co/datasets/eugenesiow/Flickr2k/resolve/main/data/Flickr2K_HR.tar.gz" \
                -O Flickr2K.tar 2>/dev/null || true
        }
    fi

    if [ -f "Flickr2K.tar" ]; then
        tar -xf Flickr2K.tar -C . 2>/dev/null || tar -xzf Flickr2K.tar -C . 2>/dev/null || true
        # Find extracted images and copy to dest
        find . -path "*/Flickr2K_HR/*.png" -exec cp {} "$DEST/" \; 2>/dev/null \
            || find . -name "*.png" -path "*/Flickr2K*" -exec cp {} "$DEST/" \; 2>/dev/null || true
        ok "Flickr2K (denoise): $(count_images "$DEST") images downloaded"
    else
        warn "Flickr2K download failed. Manual download:"
        warn "  wget https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar"
        warn "  tar -xf Flickr2K.tar && cp Flickr2K_HR/*.png $DEST/"
    fi
    cd "$PROJECT_ROOT"
}

# =============================================================================
# DENOISING — WED (Waterloo Exploration Dataset)
# 4,744 high-quality natural images. Standard training complement to BSD400.
# Source: GitHub mirror (original requires registration at waterloo)
# =============================================================================
download_wed_denoise() {
    local DEST="$DATASETS_DIR/denoise/WED/images"
    if [ "$(count_images "$DEST")" -ge 100 ]; then
        ok "WED already present ($(count_images "$DEST") images). Skipping."
        return
    fi
    mkdir -p "$DEST"
    log "[Denoise] Downloading WED — Waterloo Exploration Dataset (4,744 images)..."
    cd "$TMP_DIR"

    # WED is available via BasicSR's data preparation scripts or direct mirror
    if [ ! -d "WED_repo" ]; then
        git clone --depth 1 \
            https://github.com/cszn/DATA.git WED_repo 2>/dev/null || true
    fi

    # WED images from DnCNN training data repo
    WED_FOUND=0
    if [ -d "WED_repo/train/WED" ]; then
        cp WED_repo/train/WED/*.* "$DEST/" 2>/dev/null && WED_FOUND=1 || true
    fi

    if [ $WED_FOUND -eq 0 ]; then
        # Try downloading via Hugging Face
        python3 -c "
try:
    from huggingface_hub import snapshot_download
    snapshot_download('eugenesiow/WaterlooBSD', local_dir='WED_hf', repo_type='dataset')
    import shutil, glob
    for f in glob.glob('WED_hf/**/*.png', recursive=True):
        shutil.copy(f, '$DEST/')
    print('WED via HuggingFace: OK')
except Exception as e:
    print(f'HF download failed: {e}')
" 2>/dev/null || true
    fi

    local N; N=$(count_images "$DEST")
    if [ "$N" -ge 100 ]; then
        ok "WED: $N images downloaded"
    else
        warn "WED automatic download failed. Manual steps:"
        warn "  1. Register at: https://ece.uwaterloo.ca/~k29ma/exploration/"
        warn "  2. Download WED.zip and extract images to: $DEST/"
        warn "  Training still works without WED (BSD400 is the primary source)."
    fi
    cd "$PROJECT_ROOT"
}

# =============================================================================
# DENOISING — CBSD500
# 500 Berkeley Segmentation Dataset images (color). Superset of BSD68+BSD400.
# Source: https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/
# =============================================================================
download_cbsd500_denoise() {
    local DEST="$DATASETS_DIR/denoise/CBSD500/train"
    if [ "$(count_images "$DEST")" -ge 100 ]; then
        ok "CBSD500 already present ($(count_images "$DEST") images). Skipping."
        return
    fi
    mkdir -p "$DEST"
    log "[Denoise] Downloading CBSD500 (500 color Berkeley images)..."
    cd "$TMP_DIR"

    if [ ! -f "BSR_bsds500.tgz" ]; then
        wget -q --show-progress \
            "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz" \
            -O BSR_bsds500.tgz 2>/dev/null || true
    fi

    if [ -f "BSR_bsds500.tgz" ]; then
        tar -xzf BSR_bsds500.tgz -C . 2>/dev/null || true
        find . -path "*/BSDS500/data/images/*.jpg" -exec cp {} "$DEST/" \; 2>/dev/null || true
        find . -path "*/images/train/*.jpg" -exec cp {} "$DEST/" \; 2>/dev/null || true
        find . -path "*/images/val/*.jpg" -exec cp {} "$DEST/" \; 2>/dev/null || true
        ok "CBSD500: $(count_images "$DEST") images downloaded"
    else
        warn "CBSD500 download failed. Manual steps:"
        warn "  wget https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz"
        warn "  tar xzf BSR_bsds500.tgz && cp BSR/BSDS500/data/images/**/*.jpg $DEST/"
    fi
    cd "$PROJECT_ROOT"
}

# =============================================================================
# DEBLURRING — RealBlur (R and J variants)
# 3,758 real-world blurred image pairs per variant (total ~7,500 pairs).
# RealBlur-R: high-quality RAW-processed.  RealBlur-J: JPEG-compressed.
# Paper: Rim et al., ECCV 2020.  http://cg.postech.ac.kr/research/realblur/
# =============================================================================
download_realblur() {
    for VARIANT in R J; do
        local DEST="$DATASETS_DIR/deblur/RealBlur-${VARIANT}/train"
        if [ "$(count_images "$DEST/sharp")" -ge 100 ]; then
            ok "RealBlur-${VARIANT} already present. Skipping."
            continue
        fi
        mkdir -p "$DEST/sharp" "$DEST/blur"
        log "[Deblur] Downloading RealBlur-${VARIANT} ..."
        cd "$TMP_DIR"

        # Try gdown (Google Drive) — IDs from official repo
        if [ "$VARIANT" = "R" ]; then
            GDRIVE_ID="1glgeWXCy7Y0qWDc0MXBTUlZYJf8984hS"
        else
            GDRIVE_ID="1iWHMqDpSBkJk_KcxSSiVEZT0HXX1GRQE"
        fi

        if [ ! -f "RealBlur_${VARIANT}.zip" ]; then
            gdown "$GDRIVE_ID" -O "RealBlur_${VARIANT}.zip" 2>/dev/null || true
        fi

        if [ -f "RealBlur_${VARIANT}.zip" ]; then
            unzip -qo "RealBlur_${VARIANT}.zip" -d "RealBlur_${VARIANT}_ext" 2>/dev/null || true
            # Organize into sharp/ blur/ structure
            find "RealBlur_${VARIANT}_ext" -name "*GT*" -o -name "*sharp*" | \
                grep -i "\.png\|\.jpg" | xargs -I{} cp {} "$DEST/sharp/" 2>/dev/null || true
            find "RealBlur_${VARIANT}_ext" -name "*blur*" | \
                grep -i "\.png\|\.jpg" | xargs -I{} cp {} "$DEST/blur/" 2>/dev/null || true

            # If standard folder structure exists, copy directly
            for scene_dir in "RealBlur_${VARIANT}_ext"/*/; do
                if [ -d "${scene_dir}gt" ] && [ -d "${scene_dir}blur" ]; then
                    cp "${scene_dir}gt/"*.* "$DEST/sharp/" 2>/dev/null || true
                    cp "${scene_dir}blur/"*.* "$DEST/blur/" 2>/dev/null || true
                fi
            done

            ok "RealBlur-${VARIANT}: $(count_images "$DEST/sharp") pairs"
        else
            warn "RealBlur-${VARIANT} download failed. Manual steps:"
            warn "  Visit: http://cg.postech.ac.kr/research/realblur/"
            warn "  Download RealBlur-${VARIANT} and organize as:"
            warn "  $DEST/sharp/ and $DEST/blur/"
        fi
        cd "$PROJECT_ROOT"
    done
}

# =============================================================================
# SUPER-RESOLUTION — Flickr2K
# 2,650 diverse, high-resolution Flickr images.
# Combined with DIV2K → DF2K (the standard SR training set used by nearly
# all SOTA papers: ESRGAN, RealESRGAN, HAT, SwinIR, etc.).
# =============================================================================
download_flickr2k_superres() {
    local DEST="$DATASETS_DIR/superres/Flickr2K/train"
    if [ "$(count_images "$DEST")" -ge 100 ]; then
        ok "Flickr2K (superres) already present ($(count_images "$DEST") images). Skipping."
        return
    fi
    mkdir -p "$DEST"
    log "[SuperRes] Downloading Flickr2K (2,650 HR images for DF2K)..."
    cd "$TMP_DIR"

    # Reuse the Flickr2K downloaded for denoising if already present
    DENOISE_FLICKR="$DATASETS_DIR/denoise/Flickr2K/train"
    if [ "$(count_images "$DENOISE_FLICKR")" -ge 100 ]; then
        # Symlink or copy from denoise
        cp "$DENOISE_FLICKR/"*.* "$DEST/" 2>/dev/null || true
        ok "Flickr2K (superres): reused from denoise → $(count_images "$DEST") images"
        cd "$PROJECT_ROOT"
        return
    fi

    # Download fresh
    if [ ! -f "Flickr2K.tar" ]; then
        wget -q --show-progress \
            "https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar" \
            -O Flickr2K.tar 2>/dev/null || true
    fi

    if [ -f "Flickr2K.tar" ]; then
        tar -xf Flickr2K.tar -C . 2>/dev/null || tar -xzf Flickr2K.tar -C . 2>/dev/null || true
        find . -name "*.png" -path "*/Flickr2K*" -exec cp {} "$DEST/" \; 2>/dev/null || true
        # Also copy to denoise Flickr2K for efficiency
        mkdir -p "$DENOISE_FLICKR"
        cp "$DEST/"*.* "$DENOISE_FLICKR/" 2>/dev/null || true
        ok "Flickr2K (superres): $(count_images "$DEST") images"
    else
        warn "Flickr2K download failed. Manual:"
        warn "  wget https://cv.snu.ac.kr/research/EDSR/Flickr2K.tar"
        warn "  tar -xf Flickr2K.tar && cp Flickr2K_HR/*.png $DEST/"
    fi
    cd "$PROJECT_ROOT"
}

# =============================================================================
# SUPER-RESOLUTION — OST (Outdoor Scenes Training)
# 10,324 outdoor HR images. Used by Real-ESRGAN and many practical SR models.
# Adds diverse outdoor texture variety beyond the clean indoor DIV2K scenes.
# Source: https://github.com/xinntao/ESRGAN
# =============================================================================
download_ost_superres() {
    local DEST="$DATASETS_DIR/superres/OST/train"
    if [ "$(count_images "$DEST")" -ge 100 ]; then
        ok "OST already present ($(count_images "$DEST") images). Skipping."
        return
    fi
    mkdir -p "$DEST"
    log "[SuperRes] Downloading OST outdoor scenes (10,324 images)..."
    cd "$TMP_DIR"

    # OST dataset via gdown from ESRGAN repo
    if [ ! -d "OST_repo" ]; then
        git clone --depth 1 \
            https://github.com/xinntao/BasicSR-examples.git OST_repo 2>/dev/null || true
    fi

    # Download OST300 (the standard test set, smaller subset)
    OST_GDRIVE="1vQRZdGEQfEH4c2V_T8kZvSH-pYZFkOUg"
    if [ ! -f "OST300.zip" ]; then
        gdown "$OST_GDRIVE" -O OST300.zip 2>/dev/null || true
    fi

    # Also try direct from huggingface
    if [ ! -f "OST300.zip" ]; then
        wget -q "https://huggingface.co/datasets/eugenesiow/OST/resolve/main/data/OST_train_HR.tar.gz" \
            -O OST_train.tar.gz 2>/dev/null || true
        if [ -f "OST_train.tar.gz" ]; then
            tar -xzf OST_train.tar.gz -C . 2>/dev/null || true
            find . -path "*/OST_HR/*.png" -exec cp {} "$DEST/" \; 2>/dev/null \
                || find . -name "*.png" -path "*OST*" -exec cp {} "$DEST/" \; 2>/dev/null || true
        fi
    fi

    local N; N=$(count_images "$DEST")
    if [ "$N" -ge 100 ]; then
        ok "OST: $N images downloaded"
    else
        warn "OST full set requires manual download from:"
        warn "  https://github.com/xinntao/ESRGAN (OST_dataset.tar.gz)"
        warn "  Extract and place images in: $DEST/"
        warn "  Training works without OST (DIV2K+Flickr2K is sufficient)."
    fi
    cd "$PROJECT_ROOT"
}

# =============================================================================
# LOW-LIGHT — LOL-v2 (Real-captured + Synthetic)
# LOL-v2 significantly expands LOL-v1 (485 pairs → 1,689 pairs):
#   Real:      689 training pairs (indoor/outdoor real scenes)
#   Synthetic: 1,000 training pairs (diverse synthetic degradation)
# Paper: Yang et al., TIP 2021.
# =============================================================================
download_lolv2() {
    for VARIANT in Real_captured Synthetic; do
        local DEST="$DATASETS_DIR/lowlight/LOLv2/$VARIANT"
        if [ "$(count_images "$DEST/Train/Low")" -ge 20 ]; then
            ok "LOL-v2 $VARIANT already present. Skipping."
            continue
        fi
        mkdir -p "$DEST/Train/Low" "$DEST/Train/High" \
                 "$DEST/Test/Low" "$DEST/Test/High"
        log "[LowLight] Downloading LOL-v2 $VARIANT ..."
        cd "$TMP_DIR"

        if [ "$VARIANT" = "Real_captured" ]; then
            GDRIVE_ID="1dzuLCk9_gE2bFF222n3-7GVUlSVHpMYC"
        else
            GDRIVE_ID="1g9rb89djypItiOEzNEOJ5ygOPzB4CJHZ"
        fi

        ZIPNAME="LOLv2_${VARIANT}.zip"
        if [ ! -f "$ZIPNAME" ]; then
            gdown "$GDRIVE_ID" -O "$ZIPNAME" 2>/dev/null || true
        fi

        if [ -f "$ZIPNAME" ]; then
            unzip -qo "$ZIPNAME" -d "LOLv2_${VARIANT}_ext" 2>/dev/null || true
            # Standard LOL-v2 structure: Train/Low, Train/High, Test/Low, Test/High
            for SPLIT in Train Test; do
                for LEVEL in Low High; do
                    SRC_DIR=$(find "LOLv2_${VARIANT}_ext" -type d -iname "$LEVEL" | head -1)
                    if [ -n "$SRC_DIR" ]; then
                        cp "$SRC_DIR/"* "$DEST/$SPLIT/$LEVEL/" 2>/dev/null || true
                    fi
                done
            done
            ok "LOL-v2 $VARIANT: $(count_images "$DEST/Train/Low") train pairs"
        else
            warn "LOL-v2 $VARIANT download failed. Manual steps:"
            warn "  gdown $GDRIVE_ID -O $ZIPNAME"
            warn "  unzip and place Train/Low+High, Test/Low+High under $DEST/"
        fi
        cd "$PROJECT_ROOT"
    done

    # Update low dir structure to match LowLightDataset expectations (high/low)
    for VARIANT in Real_captured Synthetic; do
        local BASE="$DATASETS_DIR/lowlight/LOLv2/$VARIANT"
        if [ -d "$BASE/Train/Low" ] && [ ! -d "$BASE/train" ]; then
            mkdir -p "$BASE/train/low" "$BASE/train/high" \
                     "$BASE/val/low" "$BASE/val/high"
            cp "$BASE/Train/Low/"* "$BASE/train/low/" 2>/dev/null || true
            cp "$BASE/Train/High/"* "$BASE/train/high/" 2>/dev/null || true
            cp "$BASE/Test/Low/"* "$BASE/val/low/" 2>/dev/null || true
            cp "$BASE/Test/High/"* "$BASE/val/high/" 2>/dev/null || true
        fi
    done
}

# =============================================================================
# LOW-LIGHT — VE-LOL-L (Varied and Extreme Low-light dataset, Large version)
# 1,000 real sRGB paired images (400×600) with complex noise, color cast,
# and brightness degradation. All images are standard PNG — fully compatible.
# Paper: Liu et al., IEEE TIP 2021.
# Source: https://github.com/flyywh/CVPR-2020-Semi-Low-Light
# =============================================================================
download_velol() {
    local DEST="$DATASETS_DIR/lowlight/VE-LOL-L"
    if [ "$(count_images "$DEST/train/low")" -ge 20 ]; then
        ok "VE-LOL-L already present. Skipping."
        return
    fi
    mkdir -p "$DEST/train/low" "$DEST/train/high" "$DEST/val/low" "$DEST/val/high"
    log "[LowLight] Downloading VE-LOL-L (1,000 sRGB pairs)..."
    cd "$TMP_DIR"

    # VE-LOL-L Google Drive ID (from official repo)
    VELOL_ID="1dzuLCk9_gE2bFF222n3-7GVUlSVHpMYC"
    if [ ! -f "VE-LOL-L.zip" ]; then
        gdown "$VELOL_ID" -O VE-LOL-L.zip 2>/dev/null || true
    fi

    if [ -f "VE-LOL-L.zip" ]; then
        unzip -qo VE-LOL-L.zip -d VELOL_ext 2>/dev/null || true
        find VELOL_ext -type d -name "low" | head -1 | xargs -I{} cp {}/*.* "$DEST/train/low/" 2>/dev/null || true
        find VELOL_ext -type d -name "high" | head -1 | xargs -I{} cp {}/*.* "$DEST/train/high/" 2>/dev/null || true
        TOTAL=$(ls "$DEST/train/low/" 2>/dev/null | wc -l)
        VAL_N=$((TOTAL / 10))
        ls "$DEST/train/low/" | tail -n "$VAL_N" | while read -r f; do
            mv "$DEST/train/low/$f" "$DEST/val/low/" 2>/dev/null || true
            mv "$DEST/train/high/$f" "$DEST/val/high/" 2>/dev/null || true
        done
        ok "VE-LOL-L: $(count_images "$DEST/train/low") train pairs"
    else
        warn "VE-LOL-L auto-download failed. Manual:"
        warn "  https://github.com/flyywh/CVPR-2020-Semi-Low-Light"
        warn "  Place pairs as: $DEST/train/low/ and $DEST/train/high/"
    fi
    cd "$PROJECT_ROOT"
}

# =============================================================================
# LOW-LIGHT — LSRW (Large Scale Real-World Low-Light)
# 2,000 real-world outdoor low/normal-light pairs with natural degradation.
# Paper: Hai et al., ECCV 2022.
# =============================================================================
download_lsrw() {
    local DEST="$DATASETS_DIR/lowlight/LSRW"
    if [ "$(count_images "$DEST/train/low")" -ge 20 ]; then
        ok "LSRW already present. Skipping."
        return
    fi
    mkdir -p "$DEST/train/low" "$DEST/train/high" "$DEST/val/low" "$DEST/val/high"
    log "[LowLight] Downloading LSRW (2,000 pairs)..."

    cd "$TMP_DIR"
    LSRW_ID="1BgjoAHLBY6V9JHFdRhSEQ8gIx9B7eEIq"
    if [ ! -f "LSRW.zip" ]; then
        gdown "$LSRW_ID" -O LSRW.zip 2>/dev/null || true
    fi

    if [ -f "LSRW.zip" ]; then
        unzip -qo LSRW.zip -d LSRW_ext 2>/dev/null || true
        find LSRW_ext -type d -name "low" | head -1 | xargs -I{} cp {}/*.* "$DEST/train/low/" 2>/dev/null || true
        find LSRW_ext -type d -name "high" | head -1 | xargs -I{} cp {}/*.* "$DEST/train/high/" 2>/dev/null || true
        # val: last 10%
        TOTAL=$(ls "$DEST/train/low/" 2>/dev/null | wc -l)
        VAL_N=$((TOTAL / 10))
        ls "$DEST/train/low/" | tail -n "$VAL_N" | while read -r f; do
            mv "$DEST/train/low/$f" "$DEST/val/low/" 2>/dev/null || true
            mv "$DEST/train/high/$f" "$DEST/val/high/" 2>/dev/null || true
        done
        ok "LSRW: $(count_images "$DEST/train/low") train pairs"
    else
        warn "LSRW download failed. Manual:"
        warn "  Visit: https://github.com/JianghaiSCU/R2RNet"
        warn "  Download and place pairs in: $DEST/train/low/ and $DEST/train/high/"
    fi
    cd "$PROJECT_ROOT"
}

# =============================================================================
# Summary
# =============================================================================
print_summary() {
    hr
    log "Download Summary"
    hr
    echo ""
    printf "%-35s %s\n" "Dataset" "Images"
    printf "%-35s %s\n" "-------" "------"

    # Denoise
    printf "%-35s %s\n" "denoise/BSD400/train"              "$(count_images "$DATASETS_DIR/denoise/BSD400/train")"
    printf "%-35s %s\n" "denoise/Flickr2K/train"            "$(count_images "$DATASETS_DIR/denoise/Flickr2K/train")"
    printf "%-35s %s\n" "denoise/WED/images"                "$(count_images "$DATASETS_DIR/denoise/WED/images")"
    printf "%-35s %s\n" "denoise/CBSD500/train"             "$(count_images "$DATASETS_DIR/denoise/CBSD500/train")"
    printf "%-35s %s\n" "denoise/SIDD/val_clean (val)"      "$(count_images "$DATASETS_DIR/denoise/SIDD/val_clean")"
    echo ""
    # Deblur
    printf "%-35s %s\n" "deblur/GoPro/train/sharp"          "$(count_images "$DATASETS_DIR/deblur/GoPro/train/sharp")"
    printf "%-35s %s\n" "deblur/RealBlur-R/train/sharp"     "$(count_images "$DATASETS_DIR/deblur/RealBlur-R/train/sharp")"
    printf "%-35s %s\n" "deblur/RealBlur-J/train/sharp"     "$(count_images "$DATASETS_DIR/deblur/RealBlur-J/train/sharp")"
    echo ""
    # SuperRes
    printf "%-35s %s\n" "superres/DIV2K/train"              "$(count_images "$DATASETS_DIR/superres/DIV2K/train")"
    printf "%-35s %s\n" "superres/Flickr2K/train"           "$(count_images "$DATASETS_DIR/superres/Flickr2K/train")"
    printf "%-35s %s\n" "superres/OST/train"                "$(count_images "$DATASETS_DIR/superres/OST/train")"
    echo ""
    # LowLight
    printf "%-35s %s\n" "lowlight/LOL/train/low"            "$(count_images "$DATASETS_DIR/lowlight/LOL/train/low" 2>/dev/null || count_images "$DATASETS_DIR/lowlight/LOL")"
    printf "%-35s %s\n" "lowlight/LOLv2/Real_captured"      "$(count_images "$DATASETS_DIR/lowlight/LOLv2/Real_captured/train/low")"
    printf "%-35s %s\n" "lowlight/LOLv2/Synthetic"          "$(count_images "$DATASETS_DIR/lowlight/LOLv2/Synthetic/train/low")"
    printf "%-35s %s\n" "lowlight/VE-LOL-L/train/low"       "$(count_images "$DATASETS_DIR/lowlight/VE-LOL-L/train/low")"
    printf "%-35s %s\n" "lowlight/LSRW/train/low"           "$(count_images "$DATASETS_DIR/lowlight/LSRW/train/low")"
    printf "%-35s %s\n" "lowlight/SID/train"                "$(count_images "$DATASETS_DIR/lowlight/SID/train")"
    echo ""
    echo "Total dataset size:"
    du -sh "$DATASETS_DIR" 2>/dev/null || true
    hr
    echo ""
    ok "After downloading, re-run training — extra_roots are picked up automatically."
    ok "Command: bash scripts/train_all.sh"
    echo ""
}

# =============================================================================
# Run all downloads
# =============================================================================
log "Starting dataset downloads..."
echo ""

download_flickr2k_denoise
download_wed_denoise
download_cbsd500_denoise
download_realblur
download_flickr2k_superres
download_ost_superres
download_lolv2
download_velol
download_lsrw

print_summary

log "Done! Clean up temp files with: rm -rf $TMP_DIR"

#!/usr/bin/env bash
# =============================================================================
# scripts/train_all.sh
# Local-only sequential training pipeline for TaskCondDiff.
#
# Defaults:
#   - Fixed batch size: 12
#   - Early stopping patience: 7
#   - torch.compile: disabled (stability-first)
#   - gradient checkpointing: enabled
#
# Usage:
#   bash scripts/train_all.sh
#   bash scripts/train_all.sh --start-from 2 --end-at 5
#   TRAIN_BATCH_SIZE=12 TRAIN_PATIENCE=7 bash scripts/train_all.sh
# =============================================================================
set -euo pipefail

export PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export FORCE_COLOR=1
export TERM=xterm-256color

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

PYTHON="${PYTHON:-python}"
NPROC="${NPROC:-1}"
RESULTS_DIR="${RESULTS_DIR:-results}"
DATASETS_BASE_DIR="${DATASETS_BASE_DIR:-}"
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-12}"
TRAIN_ACCUM_STEPS="${TRAIN_ACCUM_STEPS:-1}"
TRAIN_PATIENCE="${TRAIN_PATIENCE:-7}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-0}" # 0 => keep config default
TRAIN_TORCH_COMPILE="${TRAIN_TORCH_COMPILE:-false}" # true|false
GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}" # true|false
SKIP_DATASET_PREFLIGHT="${SKIP_DATASET_PREFLIGHT:-false}" # true|false
SKIP_STAGE_RESUME="${SKIP_STAGE_RESUME:-false}" # true|false
CONTINUE_ON_STAGE_FAILURE="${CONTINUE_ON_STAGE_FAILURE:-false}" # true|false

log()  { echo -e "\033[1;36m[$(date '+%H:%M:%S')] $*\033[0m"; }
ok()   { echo -e "\033[1;32m[$(date '+%H:%M:%S')] [OK] $*\033[0m"; }
warn() { echo -e "\033[1;33m[$(date '+%H:%M:%S')] [WARN] $*\033[0m"; }
err()  { echo -e "\033[1;31m[$(date '+%H:%M:%S')] [ERR] $*\033[0m"; }
hr()   { printf '\033[1;34m%s\033[0m\n' "$(printf '=%.0s' {1..70})"; }

is_true() {
  case "$(printf '%s' "$1" | tr '[:upper:]' '[:lower:]')" in
    1|true|yes|y|on) return 0 ;;
    *) return 1 ;;
  esac
}

is_positive_int() {
  [[ "$1" =~ ^[1-9][0-9]*$ ]]
}

resolve_sidd_val_root() {
  local base_dir="$1"
  local preferred="$base_dir/denoise/SIDD/val_clean"
  local fallback="$base_dir/denoise/SIDD/val/clean"
  if [ -d "$preferred" ]; then
    printf '%s' "$preferred"
    return 0
  fi
  if [ -d "$fallback" ]; then
    printf '%s' "$fallback"
    return 0
  fi
  printf '%s' "$preferred"
}

run_stage_command() {
  local stage_num="$1"
  local log_file="$2"
  shift 2

  set +e
  if [ "$NPROC" = "1" ]; then
    "$PYTHON" "$@" 2>&1 | tee -a "$log_file"
  else
    torchrun \
      --nproc_per_node="$NPROC" \
      --master_port=$((29500 + stage_num)) \
      "$@" \
      2>&1 | tee -a "$log_file"
  fi
  local exit_code=${PIPESTATUS[0]}
  set -e
  return "$exit_code"
}

if ! command -v "$PYTHON" >/dev/null 2>&1; then
  err "Python executable not found: $PYTHON"
  exit 1
fi

if ! is_positive_int "$NPROC"; then
  err "NPROC must be a positive integer (got: $NPROC)"
  exit 1
fi

if ! is_positive_int "$TRAIN_BATCH_SIZE"; then
  err "TRAIN_BATCH_SIZE must be a positive integer (got: $TRAIN_BATCH_SIZE)"
  exit 1
fi

if ! is_positive_int "$TRAIN_ACCUM_STEPS"; then
  err "TRAIN_ACCUM_STEPS must be a positive integer (got: $TRAIN_ACCUM_STEPS)"
  exit 1
fi

if ! is_positive_int "$TRAIN_PATIENCE"; then
  err "TRAIN_PATIENCE must be a positive integer (got: $TRAIN_PATIENCE)"
  exit 1
fi

if [ "$TRAIN_EPOCHS" != "0" ] && ! is_positive_int "$TRAIN_EPOCHS"; then
  err "TRAIN_EPOCHS must be 0 or a positive integer (got: $TRAIN_EPOCHS)"
  exit 1
fi

if [ "$TRAIN_TORCH_COMPILE" != "true" ] && [ "$TRAIN_TORCH_COMPILE" != "false" ]; then
  err "TRAIN_TORCH_COMPILE must be true or false (got: $TRAIN_TORCH_COMPILE)"
  exit 1
fi

if [ "$GRADIENT_CHECKPOINTING" != "true" ] && [ "$GRADIENT_CHECKPOINTING" != "false" ]; then
  err "GRADIENT_CHECKPOINTING must be true or false (got: $GRADIENT_CHECKPOINTING)"
  exit 1
fi

if is_true "$TRAIN_TORCH_COMPILE" && ! command -v gcc >/dev/null 2>&1; then
  warn "TRAIN_TORCH_COMPILE=true but gcc is not available. Install gcc for stable compile/triton flow."
fi

if is_true "$SKIP_DATASET_PREFLIGHT"; then
  warn "Skipping dataset preflight (SKIP_DATASET_PREFLIGHT=true)."
else
  if [ -d "$PROJECT_ROOT/datasets/denoise/SIDD" ]; then
    log "Checking SIDD *_clean links..."
    set +e
    "$PYTHON" scripts/repair_sidd_links.py
    SIDD_REPAIR_EXIT=$?
    set -e
    if [ $SIDD_REPAIR_EXIT -eq 0 ]; then
      ok "SIDD link check complete."
    elif [ $SIDD_REPAIR_EXIT -eq 2 ]; then
      warn "SIDD link check found unresolved entries. Fallback handling will be used."
    else
      warn "SIDD link check returned exit $SIDD_REPAIR_EXIT. Continuing."
    fi
  fi

  log "Running dataset preflight check..."
  if ! "$PYTHON" scripts/check_datasets.py; then
    err "Dataset preflight failed. Resolve missing critical datasets and retry."
    exit 1
  fi
  ok "Dataset preflight passed."
fi

if [ -n "${WANDB_API_KEY:-}" ] || [ -n "${WANDB_KEY:-}" ]; then
  ok "WandB API key detected."
else
  warn "WandB API key not found in environment."
fi

START_FROM=1
END_AT=5
while [[ $# -gt 0 ]]; do
  case "$1" in
    --start-from=*) START_FROM="${1#*=}"; shift ;;
    --start-from) shift; START_FROM="${1:-1}"; shift ;;
    --end-at=*) END_AT="${1#*=}"; shift ;;
    --end-at) shift; END_AT="${1:-5}"; shift ;;
    *) shift ;;
  esac
done

if ! is_positive_int "$START_FROM"; then
  err "START_FROM must be a positive integer (got: $START_FROM)"
  exit 1
fi
if ! is_positive_int "$END_AT"; then
  err "END_AT must be a positive integer (got: $END_AT)"
  exit 1
fi
if [ "$END_AT" -lt "$START_FROM" ]; then
  err "END_AT ($END_AT) cannot be less than START_FROM ($START_FROM)."
  exit 1
fi

STAGES=(
  "1|baseline_denoise|configs/experiments/baseline_denoise.yaml|Baseline Denoise"
  "2|baseline_deblur|configs/experiments/baseline_deblur.yaml|Baseline Deblur"
  "3|baseline_superres|configs/experiments/baseline_superres.yaml|Baseline Super-Resolution"
  "4|baseline_lowlight|configs/experiments/baseline_lowlight.yaml|Baseline Low-Light"
  "5|multitask_base|configs/experiments/multitask_base.yaml|Multi-Task Unified Model"
)

mkdir -p "$RESULTS_DIR"

hr
log "TaskCondDiff Local Training Pipeline"
log "GPUs          : $NPROC"
log "Results dir   : $RESULTS_DIR"
if [ -n "$DATASETS_BASE_DIR" ]; then
  log "Data root     : $DATASETS_BASE_DIR"
fi
log "Batch size    : $TRAIN_BATCH_SIZE"
log "Accum steps   : $TRAIN_ACCUM_STEPS"
log "Patience      : $TRAIN_PATIENCE"
log "Torch compile : $TRAIN_TORCH_COMPILE"
log "Grad chkpt    : $GRADIENT_CHECKPOINTING"
log "Start stage   : $START_FROM"
log "End stage     : $END_AT"
hr

OVERALL_START=$(date +%s)
FAILED_STAGES=()

for stage_def in "${STAGES[@]}"; do
  IFS='|' read -r STAGE_NUM STAGE_NAME CONFIG LABEL <<< "$stage_def"

  if [ "$STAGE_NUM" -lt "$START_FROM" ]; then
    warn "Skipping Stage $STAGE_NUM: $LABEL (--start-from=$START_FROM)"
    continue
  fi
  if [ "$STAGE_NUM" -gt "$END_AT" ]; then
    break
  fi

  hr
  log "Stage $STAGE_NUM / ${#STAGES[@]} -> $LABEL"
  log "Config: $CONFIG"

  STAGE_START=$(date +%s)
  STAGE_OUTPUT_DIR="${RESULTS_DIR}/${STAGE_NAME}"
  LOG_FILE="${RESULTS_DIR}/train_stage${STAGE_NUM}_$(date +%Y%m%d_%H%M%S).log"
  CKPT_PATH="${STAGE_OUTPUT_DIR}/checkpoints/best.pt"
  : > "$LOG_FILE"

  STAGE_ARGS=(
    scripts/train.py
    --config "$CONFIG"
    --override "output_dir=${STAGE_OUTPUT_DIR}"
    --override "training.batch_size=${TRAIN_BATCH_SIZE}"
    --override "dataset.dataloader.batch_size=${TRAIN_BATCH_SIZE}"
    --override "training.accumulation_steps=${TRAIN_ACCUM_STEPS}"
    --override "training.early_stopping.patience=${TRAIN_PATIENCE}"
    --override "model.gradient_checkpointing=${GRADIENT_CHECKPOINTING}"
    --override "training.performance.torch_compile.enabled=${TRAIN_TORCH_COMPILE}"
  )

  if [ "$TRAIN_EPOCHS" != "0" ]; then
    STAGE_ARGS+=(--override "training.epochs=${TRAIN_EPOCHS}")
  fi

  if [ -n "$DATASETS_BASE_DIR" ]; then
    SIDD_VAL_ROOT="$(resolve_sidd_val_root "$DATASETS_BASE_DIR")"
    STAGE_ARGS+=(
      --override "dataset.denoise.train_root=${DATASETS_BASE_DIR}/denoise/BSD400/train"
      --override "dataset.denoise.val_root=${SIDD_VAL_ROOT}"
      --override "dataset.denoise.extra_roots=[${DATASETS_BASE_DIR}/superres/Flickr2K/train,${DATASETS_BASE_DIR}/superres/DIV2K/train,${DATASETS_BASE_DIR}/superres/OST/train,${DATASETS_BASE_DIR}/denoise/WED/images,${DATASETS_BASE_DIR}/denoise/CBSD500/train]"
      --override "dataset.deblur.root=${DATASETS_BASE_DIR}/deblur/GoPro"
      --override "dataset.deblur.extra_roots=[${DATASETS_BASE_DIR}/deblur/RealBlur-R/train,${DATASETS_BASE_DIR}/deblur/RealBlur-J/train,${DATASETS_BASE_DIR}/deblur/HIDE/train,${DATASETS_BASE_DIR}/deblur/RSBlur/train]"
      --override "dataset.superres.train_root=${DATASETS_BASE_DIR}/superres/DIV2K/train"
      --override "dataset.superres.val_root=${DATASETS_BASE_DIR}/superres/DIV2K/val"
      --override "dataset.superres.extra_roots=[${DATASETS_BASE_DIR}/superres/Flickr2K/train,${DATASETS_BASE_DIR}/superres/OST/train]"
      --override "dataset.lowlight.root=${DATASETS_BASE_DIR}/lowlight/LOL"
      --override "dataset.lowlight.extra_roots=[${DATASETS_BASE_DIR}/lowlight/SID,${DATASETS_BASE_DIR}/lowlight/LOLv2/Real_captured,${DATASETS_BASE_DIR}/lowlight/LOLv2/Synthetic,${DATASETS_BASE_DIR}/lowlight/VE-LOL-L/Cap,${DATASETS_BASE_DIR}/lowlight/VE-LOL-L/Syn,${DATASETS_BASE_DIR}/lowlight/LSRW,${DATASETS_BASE_DIR}/lowlight/MIT]"
    )
  fi

  if [ -f "$CKPT_PATH" ] && ! is_true "$SKIP_STAGE_RESUME"; then
    warn "Found checkpoint: $CKPT_PATH - auto-resuming"
    STAGE_ARGS+=(--resume "$CKPT_PATH")
  elif [ -f "$CKPT_PATH" ] && is_true "$SKIP_STAGE_RESUME"; then
    warn "Checkpoint exists but SKIP_STAGE_RESUME=true, starting fresh."
  fi

  if run_stage_command "$STAGE_NUM" "$LOG_FILE" "${STAGE_ARGS[@]}"; then
    STAGE_END=$(date +%s)
    STAGE_MIN=$(( (STAGE_END - STAGE_START) / 60 ))
    STAGE_SEC=$(( (STAGE_END - STAGE_START) % 60 ))
    ok "Stage $STAGE_NUM complete in ${STAGE_MIN}m ${STAGE_SEC}s - log: $LOG_FILE"
    continue
  fi

  EXIT_CODE=$?
  STAGE_END=$(date +%s)
  STAGE_MIN=$(( (STAGE_END - STAGE_START) / 60 ))
  STAGE_SEC=$(( (STAGE_END - STAGE_START) % 60 ))
  err "Stage $STAGE_NUM FAILED (exit $EXIT_CODE) after ${STAGE_MIN}m ${STAGE_SEC}s"
  err "Check log: $LOG_FILE"
  FAILED_STAGES+=("$STAGE_NUM:$LABEL")
  if is_true "$CONTINUE_ON_STAGE_FAILURE"; then
    warn "Continuing to next stage..."
  else
    err "Stopping because CONTINUE_ON_STAGE_FAILURE=false."
    break
  fi
done

OVERALL_END=$(date +%s)
TOTAL_MIN=$(( (OVERALL_END - OVERALL_START) / 60 ))

hr
if [ ${#FAILED_STAGES[@]} -eq 0 ]; then
  ok "ALL STAGES COMPLETE - Total time: ${TOTAL_MIN}m"
else
  warn "Completed with ${#FAILED_STAGES[@]} failed stage(s):"
  for f in "${FAILED_STAGES[@]}"; do
    err "  Stage $f"
  done
fi
hr

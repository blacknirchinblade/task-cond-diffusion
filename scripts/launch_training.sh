#!/usr/bin/env bash
# ============================================================================
# TaskCondDiff — Tmux Training Session Launcher
# Creates a neat tmux session with training, monitoring, and GPU status
#
# Usage:
#   bash scripts/launch_training.sh [experiment_config] [extra_overrides...]
#
# Examples:
#   bash scripts/launch_training.sh                           # exp01_baseline (denoise)
#   bash scripts/launch_training.sh exp02_multitask           # multi-task model
#   bash scripts/launch_training.sh exp01_baseline task=deblur
#   bash scripts/launch_training.sh exp04_freq_loss
# ============================================================================
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_ENV="aip_diffusion"
SESSION_NAME="taskcond"

load_wandb_api_key_from_file() {
    local env_file="$1"
    [ -f "$env_file" ] || return 1

    local raw
    raw="$(grep -E '^[[:space:]]*(WANDB_API_KEY|WANDB_KEY|WANDB_APIKEY)[[:space:]]*=' "$env_file" | tail -n 1 | sed -E 's/^[[:space:]]*(WANDB_API_KEY|WANDB_KEY|WANDB_APIKEY)[[:space:]]*=[[:space:]]*//' || true)"
    [ -n "$raw" ] || return 1

    raw="${raw%\"}"
    raw="${raw#\"}"
    raw="${raw%\'}"
    raw="${raw#\'}"
    raw="$(printf '%s' "$raw" | sed -E 's/[[:space:]]+$//')"
    [ -n "$raw" ] || return 1

    printf '%s' "$raw"
}

# Default experiment or first arg
EXP="${1:-exp01_baseline}"
shift 2>/dev/null || true
EXTRA_OVERRIDES="$*"

CONFIG_PATH="${PROJECT_ROOT}/configs/experiments/${EXP}.yaml"
if [ ! -f "$CONFIG_PATH" ]; then
    echo "Error: Config not found: $CONFIG_PATH"
    echo "Available experiments:"
    ls "${PROJECT_ROOT}/configs/experiments/"*.yaml | xargs -I{} basename {} .yaml | sed 's/^/  /'
    exit 1
fi

# Resolve WandB key from env or .env files for tmux sessions.
if [ -z "${WANDB_API_KEY:-}" ] && [ -n "${WANDB_KEY:-}" ]; then
    export WANDB_API_KEY="$WANDB_KEY"
fi
if [ -z "${WANDB_API_KEY:-}" ] && [ -n "${WANDB_APIKEY:-}" ]; then
    export WANDB_API_KEY="$WANDB_APIKEY"
fi
if [ -z "${WANDB_API_KEY:-}" ]; then
    for env_file in "$PROJECT_ROOT/.env" "$HOME/.env" "$HOME/.env.local"; do
        key_from_file="$(load_wandb_api_key_from_file "$env_file" || true)"
        if [ -n "$key_from_file" ]; then
            export WANDB_API_KEY="$key_from_file"
            break
        fi
    done
fi
if [ -n "${WANDB_API_KEY:-}" ]; then
    export WANDB_KEY="$WANDB_API_KEY"
fi

echo "╔══════════════════════════════════════════════════════════╗"
echo "║       TaskCondDiff — Training Session Launcher          ║"
echo "╠══════════════════════════════════════════════════════════╣"
echo "║  Experiment : ${EXP}"
echo "║  Config     : ${CONFIG_PATH}"
echo "║  Conda env  : ${CONDA_ENV}"
echo "║  Overrides  : ${EXTRA_OVERRIDES:-none}"
echo "║  WandB key  : $( [ -n "${WANDB_API_KEY:-}" ] && echo detected || echo missing )"
echo "╚══════════════════════════════════════════════════════════╝"
echo ""

# Kill existing session if any
tmux kill-session -t "$SESSION_NAME" 2>/dev/null || true

# Create tmux session with 3 panes:
#   [0] Training (main)
#   [1] GPU monitor (nvidia-smi)
#   [2] Log tail / shell

WAND_CMD=""
if [ -n "${WANDB_API_KEY:-}" ]; then
    WAND_CMD="export WANDB_API_KEY='${WANDB_API_KEY}' && export WANDB_KEY='${WANDB_API_KEY}' && export WANDB_MODE=online &&"
fi

TRAIN_CMD="cd ${PROJECT_ROOT} && conda activate ${CONDA_ENV} && ${WAND_CMD} python scripts/train.py --config ${CONFIG_PATH} ${EXTRA_OVERRIDES}"
GPU_CMD="watch -n 2 nvidia-smi"
LOG_CMD="cd ${PROJECT_ROOT} && conda activate ${CONDA_ENV} && ${WAND_CMD} echo 'Ready. Use this pane for:' && echo '  - tail -f results/wandb/latest-run/files/output.log' && echo '  - python scripts/evaluate.py --checkpoint results/checkpoints/latest.pt' && echo '  - nvidia-smi -l 5' && bash"

# Create session with first window (training)
tmux new-session -d -s "$SESSION_NAME" -n "train" "$TRAIN_CMD; bash"

# Split horizontally for GPU monitor (bottom-right)
tmux split-window -h -t "${SESSION_NAME}:0" "$GPU_CMD"

# Split the right pane vertically for a log/shell
tmux split-window -v -t "${SESSION_NAME}:0.1" "$LOG_CMD"

# Set layout: main-vertical (training on left, GPU+shell on right)
tmux select-layout -t "$SESSION_NAME" main-vertical

# Resize training pane to 65% width
tmux resize-pane -t "${SESSION_NAME}:0.0" -x "65%"

# Focus on training pane
tmux select-pane -t "${SESSION_NAME}:0.0"

echo "Tmux session '${SESSION_NAME}' created with 3 panes:"
echo "  [Left]         Training output (Rich progress bar)"
echo "  [Top-Right]    GPU monitor (nvidia-smi)"
echo "  [Bottom-Right] Shell for evaluation/debugging"
echo ""
echo "Attaching now... (Ctrl+B, D to detach)"
echo ""

tmux attach-session -t "$SESSION_NAME"

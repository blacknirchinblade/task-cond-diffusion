# Task-Conditioned Efficient Diffusion for Universal Image Restoration

**Advanced Image Processing — Final Project (Option 1)**
**Base Paper:** Palette: Image-to-Image Diffusion Models (Saharia et al., SIGGRAPH 2022)
**Extensions:** Multi-task conditioning · Adaptive step reduction · Frequency-aware loss · Prompt conditioning

---

## Project Overview

This project builds a single diffusion-based restoration model capable of handling four degradation tasks simultaneously:

| Task | Input | Output |
|------|-------|--------|
| Denoising | Noisy image (σ ∈ [10, 50]) | Clean image |
| Deblurring | Motion-blurred image | Sharp image |
| Super-Resolution | Low-res image (×4) | High-res image |
| Low-Light Enhancement | Dark image | Normal-exposure image |

**Core contributions over the Palette baseline:**

1. **Task-Conditioned UNet** — task embeddings (and optionally CLIP text prompts) injected at every diffusion block
2. **Adaptive Diffusion Steps** — confidence-based early stopping to reduce from 1000 → ~100 steps
3. **Frequency-Aware Loss** — FFT-domain MSE added to spatial loss for sharper edges
4. **Noise-Robust Training** — multi-degradation type training (Gaussian, Poisson, salt-and-pepper, JPEG)

---

## Repository Structure

```
TaskCondDiff/
├── configs/               # All experiment configs (OmegaConf / Hydra)
│   ├── base/              # Model, dataset, training base configs
│   ├── experiments/       # Per-experiment override configs
│   └── inference/         # Inference / evaluation configs
├── data/                  # Dataset classes and degradation pipelines
│   ├── degradations/      # Noise, blur, downsample, lowlight generators
│   └── datasets/          # Per-task and universal dataset classes
├── models/                # Neural network architectures
│   ├── unet/              # Time-conditioned UNet (Palette-style)
│   └── conditioning/      # Task embedding + text prompt encoder
├── diffusion/             # Diffusion process: forward, reverse, schedules
├── losses/                # Spatial MSE, frequency loss, perceptual loss
├── training/              # Trainer, EMA, LR scheduler
├── evaluation/            # PSNR / SSIM / LPIPS metrics + evaluator
├── inference/             # Single-image inference + visualization
├── scripts/               # train.py, evaluate.py, ablation, download scripts
├── notebooks/             # Exploratory analysis notebooks
├── results/               # Checkpoints, logs, figures, tables
├── datasets/              # Dataset storage (see Datasets section)
└── Reference Papers/      # PDFs organized by category
```

---

## Environment Setup

```bash
# 1. Create conda environment
conda create -n aip_diffusion python=3.11 -y
conda activate aip_diffusion

# 2. Install PyTorch (CUDA 12.8 build for CUDA 13.0 compatibility)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Install project as editable package
pip install -e .
```

---

## Datasets

See `scripts/download_datasets.sh` for automated download instructions.

| Task | Dataset | Size | Source |
|------|---------|------|--------|
| Denoise | BSD68 | ~10 MB | BSDS |
| Denoise | SIDD | ~8 GB | SIDD Benchmark |
| Denoise | DND | ~2 GB | DND Benchmark |
| Deblur | GoPro | ~9 GB | CVPR 2017 |
| SR | DIV2K | ~8 GB | NTIRE |
| SR | Set5 / Set14 / Urban100 | ~50 MB | Standard SR benchmarks |
| Low-Light | LOL | ~350 MB | LOL Benchmark |
| Low-Light | SID | ~25 GB | Sony / Fuji dataset |

---

## Training

```bash
# Single-task baseline
python scripts/train.py --config-name=exp01_baseline task=denoise

# Universal multi-task model
python scripts/train.py --config-name=exp02_multitask

# Multi-GPU (DDP)
torchrun --nproc_per_node=2 scripts/train.py --config-name=exp02_multitask
```

---

## Evaluation

```bash
python scripts/evaluate.py \
    checkpoint=results/checkpoints/multitask_best.pt \
    split=test
```

---

## Reference Papers

Papers must be placed in `Reference Papers/` before running training.
See the **Papers Checklist** section below for exact filenames and download links.

---

## Experiments

| Experiment | Config | Description |
|------------|--------|-------------|
| E1 | `exp01_baseline` | Palette-style single-task baseline |
| E2 | `exp02_multitask` | Task-conditioned universal model |
| E3 | `exp03_adaptive_steps` | Step reduction: 1000→500→200→100→50 |
| E4 | `exp04_freq_loss` | + Frequency-aware loss |
| E5 | `exp05_ablation` | Full ablation table |
| E6 | `exp06_robustness` | Out-of-distribution noise types |

---

## Citation

```bibtex
@inproceedings{saharia2022palette,
  title     = {Palette: Image-to-Image Diffusion Models},
  author    = {Saharia, Chitwan and Chan, William and Chang, Huiwen and Lee, Chris and Ho, Jonathan and Salimans, Tim and Fleet, David and Norouzi, Mohammad},
  booktitle = {ACM SIGGRAPH},
  year      = {2022}
}
```

---

*Final Project — Advanced Image Processing, 2026*

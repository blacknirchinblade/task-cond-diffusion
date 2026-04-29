<div align="center">

<img src="web_ui/static/img/taskconddiff-logo.svg" width="80" alt="TaskCondDiff logo">

# TaskCondDiff

### One diffusion model. Four restoration tasks. Switched at inference time.

**Task-Conditioned Efficient Diffusion for Universal Image Restoration**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.x-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![License](https://img.shields.io/badge/License-MIT-4caf50)](LICENSE)
[![Repo](https://img.shields.io/badge/GitHub-task--cond--diffusion-181717?logo=github)](https://github.com/blacknirchinblade/task-cond-diffusion)

*IISc Advanced Image Processing — Sem 4 Final Project · Apr 2026*

</div>

---

## Highlights

A single Task-Conditioned U-Net jointly trained for **denoising, deblurring, super-resolution, and low-light enhancement**, using conditional reverse diffusion. Tasks are switched at inference by a learned 4-way embedding `tau ∈ {0..3}` injected via FiLM/AdaGN at every U-Net block.

| | |
|---|---|
| **Base paper**     | Palette: Image-to-Image Diffusion Models (Saharia et al., SIGGRAPH 2022) |
| **Backbone**       | Conditional U-Net, 6-channel input (`x_t || y`), epsilon prediction |
| **Conditioning**   | Sinusoidal timestep + 4-way task embedding (dim=128) → AdaGN scale/shift |
| **Schedule**       | Cosine, T = 2000 |
| **Sampling**       | DDPM (T) · DDIM (K=100, eta=0) · Confidence-adaptive early stop |
| **Losses**         | Charbonnier + Focal Frequency (λ=0.1) + VGG16 perceptual (λ=0.05) |
| **Speedups**       | AMP, TF32, channels-last, torch.compile, EMA 0.9999 |
| **Hardware**       | RTX 5090 (24 GB), batch 12 × accum 2 |

---

## Visual overview

| Architecture | Diffusion process |
|---|---|
| ![U-Net](web_ui/static/img/architecture-unet.svg) | ![Diffusion](web_ui/static/img/diffusion-flow.svg) |

---

## Tasks

| τ | Task | Train | Test |
|---|------|-------|------|
| 0 | Denoise          | BSD400 (synthetic σ ∈ [10, 50])           | BSD68 + SIDD val |
| 1 | Deblur           | GoPro (paired sharp/blur, real)            | GoPro test |
| 2 | Super-Resolution | DIV2K (×4 bicubic LR)                      | Set5 + Set14 + Urban100 + BSDS100 |
| 3 | Low-Light        | LOL v1 (paired low/high, real)             | LOL eval15 |

All trained from one shared backbone — no per-task heads.

---

## Quick start

### 1. Set up the environment

```bash
conda env create -f environment.yml
conda activate aip_diffusion
```

### 2. Download datasets

Place under `datasets/`:

```
datasets/
├── denoise/BSD400/, BSD68/, SIDD/
├── deblur/GoPro/
├── superres/DIV2K/, Set5/, Set14/, Urban100/, BSDS100/
└── lowlight/LOL/
```

### 3. Run the full pipeline (train → eval → ablation → UI)

```powershell
.\scripts\run_all.ps1                              # full pipeline
.\scripts\run_all.ps1 -SkipAblation -SkipBaselines # main + eval + UI only
.\scripts\run_all.ps1 -StartPhase 2 -EndPhase 3    # eval only
```

The pipeline auto-resumes from `checkpoints/latest.pt` and persists a WandB run_id, so a crash mid-epoch resumes cleanly.

### 4. Launch the web UI

```bash
python web_ui/app.py --port 5000
```

Open <http://localhost:5000> for the dashboard, then `/inference` to upload an image and pick a task.

---

## Repository layout

```
TaskCondDiff/
├── configs/                # OmegaConf configs
│   ├── base/               # model, dataset, training base
│   └── experiments/        # multitask_v2.yaml, ablations
├── data/                   # dataset + degradation pipelines
├── diffusion/              # schedule, forward, reverse, DDIM, adaptive sampler
├── models/                 # UNet, TaskConditionedUNet, confidence head
├── losses/                 # Charbonnier, focal frequency, VGG perceptual
├── training/               # trainer, EMA, schedulers
├── evaluation/             # PSNR/SSIM/LPIPS metrics
├── inference/              # CLI inference entry-point
├── scripts/                # train.py, evaluate.py, run_all.ps1
├── web_ui/                 # Flask app (templates, static, app.py)
├── PROPOSAL.md             # original proposal
├── PROJECT_DOC.md          # technical deep-dive (math + diagrams)
└── README.md
```

---

## Results

> Final results populated after `run_all.ps1` completes. Numbers below are placeholders pending the v2 retrain.

| Task | Test set | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
|------|----------|--------|--------|---------|
| Denoise          | BSD68 (σ=25)        | _tbd_ | _tbd_ | _tbd_ |
| Deblur           | GoPro test          | _tbd_ | _tbd_ | _tbd_ |
| Super-Resolution | Set5 (×4)           | _tbd_ | _tbd_ | _tbd_ |
| Low-Light        | LOL eval15          | _tbd_ | _tbd_ | _tbd_ |

Ablation grid (frequency loss, perceptual loss, task-conditioning) is run in Phase 4 of `run_all.ps1`.

---

## Sampling modes

| Mode | Steps | Notes |
|---|---|---|
| DDPM full         | T = 2000      | Reference quality |
| DDIM              | K = 100 (eta=0) | ~20× faster, near-identical PSNR |
| DDIM auto-policy  | 80 / 120 / 160 / 100 | Per-task default in the UI |
| Confidence stop   | early-out at c<sub>φ</sub>(x<sub>t</sub>) ≥ τ_c | Requires confidence head |

---

## Citation

If you find this useful, please cite:

```bibtex
@misc{taskconddiff2026,
  title  = {Task-Conditioned Efficient Diffusion for Universal Image Restoration},
  author = {Ganesh and Ravula Chandrakiran},
  year   = {2026},
  note   = {IISc Advanced Image Processing, Sem 4 Final Project},
  url    = {https://github.com/blacknirchinblade/task-cond-diffusion}
}
```

Built on top of:

- Saharia et al., *Palette: Image-to-Image Diffusion Models*, SIGGRAPH 2022
- Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020
- Song et al., *Denoising Diffusion Implicit Models*, ICLR 2021
- Jiang et al., *Focal Frequency Loss*, ICCV 2021
- Johnson et al., *Perceptual Losses for Real-Time Style Transfer and Super-Resolution*, ECCV 2016

---

## License

MIT — see [LICENSE](LICENSE).

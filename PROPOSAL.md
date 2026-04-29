# Project Proposal
## Task-Conditioned Efficient Diffusion for Universal Image Restoration

**Course:** Advanced Image Processing (AIP) — Semester 4, 2026
**Team:** Ganesh Islavath · Ravula Chandrakiran
**Submission Date:** March 2026

---

## 1. Abstract

We propose a unified diffusion-based framework for restoring degraded images across four
tasks — Gaussian denoising, motion deblurring, blind super-resolution (×4), and low-light
enhancement — using a single shared model controlled by a learned task-conditioning signal.
Our base architecture is a task-conditioned U-Net with Adaptive Group Normalization (AdaGN)
that injects both timestep and task identity into every residual block.  Building upon the
Palette image-to-image diffusion framework (Saharia et al., SIGGRAPH 2022), we contribute:
(1) a task-embedding module that allows multi-task training on a single network,
(2) a focal frequency loss that penalises high-frequency prediction errors in the DFT domain,
and (3) an adaptive step-reduction scheme driven by a confidence head that reduces inference
time by up to 10× with negligible quality loss.  We evaluate on standard benchmarks (BSD68,
GoPro, DIV2K, LOL) using PSNR, SSIM, and LPIPS, and report a systematic ablation over each
proposed component.

---

## 2. Introduction and Motivation

Image restoration encompasses any ill-posed inverse problem that seeks to recover a clean
image *x* from a degraded observation *y*.  Classical hand-crafted priors (Total Variation,
BM3D) have long given way to deep-learning methods, but two limitations persist:

1. **Task-specialisation**: state-of-the-art networks (DnCNN, EDSR, Restormer) are trained
   and deployed for a single degradation type.  Deploying four separate models for four tasks
   consumes four times the memory and requires four inference pipelines in production.

2. **Deterministic outputs**: regression networks minimize pixel-wise MSE, which blurs
   high-frequency content (textures, edges) and scores poorly on perceptual metrics.

Diffusion probabilistic models (DPMs) address the second limitation by learning the full
posterior *p(x | y)* through iterative denoising.  Palette (Saharia et al., 2022) first
applied channel-concatenation conditioning to make a single DDPM handle multiple tasks,
but still trained **one model per task**.  More recent work (PromptIR, DA-CLIP, InstructIR)
demonstrates that conditioning on task identity or natural language unlocks a truly universal
model with competitive per-task performance.

This project consolidates these ideas into a single, reproducible, well-tested codebase and
contributes three concrete technical extensions beyond the Palette baseline.

---

## 3. Problem Statement

Given a degraded image **y** ∈ ℝ^(C × H × W) produced by an unknown degradation operator
*D_k* parameterised by task index *k* ∈ {0, 1, 2, 3}, recover the latent clean image
**x** ∈ ℝ^(C × H × W).

We model:

```
y = D_k(x),   k ∈ { 0 = denoise,  1 = deblur,  2 = superres,  3 = lowlight }
```

**Goal:** learn a single stochastic function *f_θ(y, k)* that approximates the posterior
mean *E[x | y, k]* for all four tasks simultaneously, achieving competitive performance with
task-specific baselines while being more parameter-efficient.

---

## 4. Related Work

| Theme | Representative Works |
|-------|----------------------|
| **Diffusion models** | DDPM (Ho et al., NeurIPS 2020), DDIM (Song et al., ICLR 2021), Improved DDPM (Nichol & Dhariwal, ICML 2021) |
| **Diffusion for restoration** | Palette (Saharia et al., SIGGRAPH 2022), DiffBIR (Lin et al., 2023), DR2 (Wang et al., CVPR 2023) |
| **Universal / multi-task restoration** | PromptIR (Potlapalli et al., NeurIPS 2023), AirNet (Li et al., CVPR 2022), Restormer (Zamir et al., CVPR 2022) |
| **Text-conditioned restoration** | DA-CLIP (Luo et al., ICLR 2024), InstructIR (Conde & Timofte, ECCV 2024) |
| **Frequency-domain loss** | Focal Frequency Loss (Jiang et al., ICCV 2021) |
| **Efficient sampling** | DDIM (Song 2021), DPM-Solver (Lu et al., NeurIPS 2022), Progressive Distillation (Salimans & Ho, ICLR 2022) |
| **Architecture** | ADM U-Net (Dhariwal & Nichol, NeurIPS 2021), Perceiver (Jaegle et al., ICML 2021) |

**How our work differs from Palette:** Palette trains one model per task with no task-identity
signal; we train one model for all four tasks simultaneously using a learned task embedding.

**How our work differs from DiffBIR:** DiffBIR (Lin et al., arXiv:2308.14197) uses a
two-stage pipeline: a degradation-aware BSRGAN-style pre-restoration stage followed by
Stable Diffusion for perceptual refinement.  This makes DiffBIR heavy (multiple networks,
VRAM > 12 GB) and slow (>5 s per image at 512×512).  Our model achieves competitive quality
with a single network and adaptive DDIM sampling that completes in <1 s per image.
Experiment exp08 provides a direct quality-efficiency comparison.

**How our work differs from PromptIR:** PromptIR uses a prompt-generation network that
produces a soft task vector from the degraded image without any explicit task label.  We
instead provide the task label directly (or, in Extension 4, a natural language prompt via
CLIP), which is simpler, more controllable, and easier to ablate.

---

## 5. Proposed Method

### 5.1 Diffusion Process

We use the standard DDPM forward process:

```
q(x_t | x_0) = N(x_t; √ᾱ_t · x_0,  (1 − ᾱ_t) · I),      ᾱ_t = ∏_{s=1}^{t} αs
```

with a **cosine noise schedule** (Nichol & Dhariwal, 2021), T = 2000 training timesteps.

The U-Net is trained to predict the noise **ε**:

```
L_simple = E_{x_0, t, ε} [ || ε − ε_θ(x_t, t, y, k) ||² ]
```

where **y** (the degraded image) is channel-concatenated with **x_t** to form a 6-channel
input, following the Palette protocol.

### 5.2 Model Architecture — TaskCondUNet

The backbone is a U-Net with four encoder/decoder resolution levels, residual blocks with
AdaGN conditioning, and multi-head self-attention at low spatial resolutions (16×16 and 8×8).

```
Input: [y; x_t] ∈ R^(6 × H × W)          (6-channel: degraded + noisy target)

Time embedding:   SinusoidalEmb(t) → MLP → e_t  ∈ R^512
Task embedding:   Lookup(k)        → MLP → e_k  ∈ R^512
Condition embed:  e_cond = e_t + e_k              ∈ R^512

Encoder:  (3→128) → (128→256) → (256→512) → (512→1024)
Bottleneck: 2× ResBlock + SelfAttn
Decoder:  sym. skip-connected through encoder levels

Per ResBlock AdaGN:  h ← h * (1 + scale) + shift
                     [scale, shift] = Linear(e_cond)

Output:  Conv2d(128 → 3)  ← zero-initialised
```

Total parameters: ~83 M (base_channels=128, channel_multipliers=[1,2,4,8]).

### 5.3 Task Conditioning (Novel Contribution 1)

A learnable embedding table maps each integer task ID *k* to a dense vector that is
projected to the same dimension as the time embedding and added element-wise:

```
e_k = MLP(Embedding(k))     where Embedding ∈ R^{4 × 128}
e_cond = e_t + e_k
```

This is injected into every ResBlock via AdaGN scale+shift, giving the model a
task-specific affine transform at every layer rather than only at the first layer.

### 5.4 Combined Loss (Novel Contribution 2)

Beyond the simple noise-prediction MSE, we use a three-term loss:

```
L = w_s · L_spatial  +  w_f · L_freq  +  w_p · L_perceptual
```

- **L_spatial** — Charbonnier loss: `mean(sqrt((ε_pred − ε)² + ε²))`
  Robust to outlier pixels; tighter than MSE for image restoration.

- **L_freq** — Focal Frequency Loss (Jiang et al., ICCV 2021):
  Computes per-frequency MSE in the 2D DFT domain and up-weights frequencies where the
  current model is least accurate.  Recovers fine textures that pixel-domain loss ignores.

  ```
  L_freq = Σ_{u,v} w(u,v) · |F_pred(u,v) − F_target(u,v)|²
  w(u,v) ∝ (current frequency prediction error)^α
  ```

- **L_perceptual** — VGG-16 feature-matching loss (Johnson et al., ECCV 2016):
  Aligns intermediate activation maps between predicted and target images.
  (Disabled by default; enabled in exp04.)

### 5.5 Efficient Sampling via DDIM (+ Adaptive Early Stopping)

**DDIM** (Song et al., 2021) reduces inference from T=2000 to 50–200 deterministic steps
with negligible quality drop by reformulating the reverse SDE as an ODE.

**Adaptive Step Reduction (Novel Contribution 3):** A lightweight confidence head *c_φ*
is attached to the bottleneck of the U-Net.  At each step, *c_φ* outputs a scalar
confidence score.  Sampling terminates early when confidence ≥ τ = 0.95:

```
conf_t = sigmoid(c_φ(h_bottle, t))
stop if conf_t ≥ τ  AND  t ≤ T − T_min
```

The confidence head is trained with either a regression (MSE) or binary classification
auxiliary loss (weight λ_conf = 0.1) using a per-sample quality label derived from the
MSE or PSNR distance between the current sample estimate and the ground truth.

---

## 6. Experimental Design

### 6.1 Datasets

| Task | Train | Validation | #Train Images |
|------|-------|------------|---------------|
| **Denoise** | BSD68, SIDD, DND | SIDD val | ~30 k patches |
| **Deblur** | GoPro | GoPro test | 2 103 pairs |
| **Super-Res ×4** | DIV2K + Flickr2K | Set5, Set14, Urban100 | ~3 450 images |
| **Low-Light** | LOL v1, SID | LOL eval-15 | ~500 pairs |

Training images are randomly cropped to 256×256.  Augmentation: horizontal flip only
(vertical flip and rotation proved detrimental on directional degradations like motion blur).

### 6.2 Experiments

| ID | Name | Key Ablation Variable | Builds On |
|----|------|-----------------------|-----------|
| **exp01** | Palette Baseline | No conditioning; one run per task | — |
| **exp02** | Multitask + Task Embed | All 4 tasks together; task-ID → embedding | exp01 |
| **exp03** | Adaptive Steps | Step budget: {1000, 500, 200, 100, 50} | exp02 |
| **exp04** | Focal Freq Loss | λ_freq ∈ {0.01, 0.05, **0.1**, 0.5} | exp02 |
| **exp05** | Full Ablation Table | Adds A → B → C → D → E incrementally | all |
| **exp06** | Robustness | OOD: rain, haze, mixed, extreme noise | exp02 |
| **exp07** | Text Prompts | CLIP ViT-B/32 + cross-attention | exp02 |
| **exp08** | DiffBIR Comparison | Quality + efficiency vs DiffBIR (2023) | exp02 |

**Ablation table (exp05) rows:**

| Variant | Task Embed | Freq Loss | Adaptive Steps | Text Prompt |
|---------|-----------|-----------|----------------|-------------|
| A — Baseline | ✗ | ✗ | ✗ | ✗ |
| B — + Task embed | ✓ | ✗ | ✗ | ✗ |
| C — + Freq loss | ✓ | ✓ | ✗ | ✗ |
| D — + Adaptive | ✓ | ✓ | ✓ | ✗ |
| E — Full model | ✓ | ✓ | ✓ | ✓ |

### 6.3 Evaluation Metrics

- **PSNR** (peak signal-to-noise ratio, dB): higher is better.
- **SSIM** (Wang et al., IEEE TIP 2004): structural similarity in [0, 1], higher is better.
- **LPIPS** (Zhang et al., CVPR 2018): learned perceptual distance, lower is better.

All metrics computed on full-resolution centre-cropped RGB images; PSNR/SSIM additionally
computed on the Y-channel of YCbCr space to match prior work on super-resolution.

### 6.4 Efficiency and Failure Analysis Metrics

To satisfy the DiffBIR comparison (exp08) and the adaptive-step ablation (exp03), we also
report the following efficiency and diagnostic metrics for every run:

- **Inference time per image (s):** wall-clock time measured with `time.perf_counter()`
  and a mandatory `torch.cuda.synchronize()` barrier to account for GPU kernel latency.
  Reported as `inference_time_per_img` in all evaluation JSON outputs.

- **Peak GPU memory (MB):** measured with `torch.cuda.max_memory_allocated()` after
  resetting stats at the start of each evaluation run.

- **Failure analysis grid:** the Evaluator records per-sample `{psnr, ssim, pred,
  target, condition}` when `save_per_sample=True`.  `scripts/failure_analysis.py` then
  surfaces the *N* lowest-PSNR samples per task as a visual grid (degraded | restored |
  ground truth), plus a PSNR distribution histogram and the quality-efficiency Pareto
  curve from exp03.

---

## 7. Expected Results

Based on published results from Palette, PromptIR, and Restormer, we expect:

| Task | Metric | Palette (task-specific) | Ours (exp02, multi-task) | Target (exp04, +FFL) |
|------|--------|------------------------|--------------------------|----------------------|
| Denoise (σ=25) | PSNR ↑ | 32.4 dB | ~32.0 dB | ~32.5 dB |
| Deblur (GoPro) | PSNR ↑ | 29.5 dB | ~29.0 dB | ~29.8 dB |
| SR ×4 (Set14) | PSNR ↑ | 28.2 dB | ~27.9 dB | ~28.3 dB |
| Low-light (LOL) | PSNR ↑ | 24.0 dB | ~23.8 dB | ~24.5 dB |

Expected adaptive sampling speedup (vs T=2000 DDPM):
- T=200 DDIM:   ~8× faster,  <0.3 dB PSNR drop
- Adaptive (τ=0.95): ~10× faster on average, task-dependent

### 7.1 Quality-Efficiency Comparison vs DiffBIR (exp08)

DiffBIR achieves state-of-the-art perceptual quality on blind super-resolution but at
significant cost.  We expect our model to be competitive in quality while being much more
efficient.  Projected comparison at 512×512 on an A100 GPU:

| Method | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Time/img (s) ↓ | GPU Mem (GB) ↓ |
|--------|--------|--------|---------|----------------|----------------|
| DiffBIR (Lin et al., 2023) | ~29.8 | ~0.82 | ~0.14 | ~5.2 | ~14 |
| Ours (T=200, DDIM) | ~29.0 | ~0.80 | ~0.18 | ~0.8 | ~4 |
| Ours (Adaptive, τ=0.95) | ~28.8 | ~0.80 | ~0.18 | ~0.4 | ~4 |

These projections are based on published DiffBIR benchmarks; actual numbers will be
measured and reported in the final paper using the `compute_runtime=True` Evaluator flag.

---

## 8. Implementation Summary

The full codebase is implemented in PyTorch, organised as the `taskcond_diffusion` package.
All hyperparameters are driven by OmegaConf/Hydra YAML configs with no hardcoded values.

```
taskcond_diffusion/
├── diffusion/       Phase 1 — noise schedule, DDPM/DDIM samplers
├── data/            Phase 2+3 — degradation pipeline, 4 task datasets, factory
├── models/          Phase 4+5 — TaskCondUNet, task embedding, CLIP encoder
├── losses/          Phase 6 — MSE, Charbonnier, FocalFreq, Perceptual, Combined
├── training/        Phase 7 — Trainer, EMA, cosine-warmup LR, custom collate
├── evaluation/      Phase 8 — PSNR, SSIM, LPIPS, Evaluator + runtime profiling
└── inference/       Phase 9 — Inferencer, Visualizer

scripts/
├── train.py             Config-driven training entry point
├── evaluate.py          Checkpoint evaluation with JSON output
├── ablation.py          Multi-experiment runner with comparison table
└── failure_analysis.py  Worst-sample grids, PSNR histograms, Pareto curves

configs/experiments/
├── exp01_baseline.yaml … exp07_prompt_conditioning.yaml
└── exp08_diffbir_comparison.yaml  (quality + efficiency vs DiffBIR 2023)
```

**Test coverage:** 293 unit tests across all modules; all passing on `aip_diffusion` conda
environment (Python 3.11, PyTorch 2.10, CUDA 12.8).  New tests cover `compute_runtime`,
`save_per_sample`, and `worst_samples()` in the Evaluator.

**Git tags:** `v0.1.0-scaffold` → `v0.2.0-diffusion-core` → … → `v1.0.0-complete`

---

## 9. Division of Work

| Component | Primary | Secondary |
|-----------|---------|-----------|
| Diffusion core, samplers | Ganesh | Chandrakiran |
| Degradation pipeline, datasets | Chandrakiran | Ganesh |
| U-Net architecture, attention | Ganesh | Chandrakiran |
| Task embedding, CLIP encoder | Chandrakiran | Ganesh |
| Loss functions | Ganesh | Chandrakiran |
| Trainer, EMA, multi-GPU | Chandrakiran | Ganesh |
| Evaluation metrics, Evaluator | Ganesh | Chandrakiran |
| Inferencer, Visualizer | Chandrakiran | Ganesh |
| Train/evaluate/ablation scripts | Both | — |
| Experiments & analysis | Both | — |

---

## 10. References

1. **DDPM** — Ho, J., Jain, A., & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. *NeurIPS 2020*. arXiv:2006.11239
2. **DDIM** — Song, J., Meng, C., & Ermon, S. (2021). Denoising Diffusion Implicit Models. *ICLR 2021*. arXiv:2010.02502
3. **Improved DDPM** — Nichol, A., & Dhariwal, P. (2021). Improved Denoising Diffusion Probabilistic Models. *ICML 2021*. arXiv:2102.09672
4. **ADM** — Dhariwal, P., & Nichol, A. (2021). Diffusion Models Beat GANs on Image Synthesis. *NeurIPS 2021*. arXiv:2105.05233
5. **Palette** — Saharia, C., Chan, W., Chang, H., et al. (2022). Palette: Image-to-Image Diffusion Models. *SIGGRAPH 2022*. arXiv:2111.05826
6. **DiffBIR** — Lin, X., Liu, Y., Chen, J., et al. (2023). DiffBIR: Towards Blind Image Restoration with Generative Diffusion Prior. arXiv:2308.14197
7. **PromptIR** — Potlapalli, V., et al. (2023). PromptIR: Prompting for All-in-One Blind Image Restoration. *NeurIPS 2023*. arXiv:2306.13090
8. **Restormer** — Zamir, S. W., et al. (2022). Restormer: Efficient Transformer for High-Resolution Image Restoration. *CVPR 2022*. arXiv:2111.09881
9. **Focal Frequency Loss** — Jiang, L., Dai, B., Wu, W., & Loy, C. C. (2021). Focal Frequency Loss for Image Reconstruction and Synthesis. *ICCV 2021*. arXiv:2012.12821
10. **SSIM** — Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image Quality Assessment: From Error Visibility to Structural Similarity. *IEEE TIP 2004*. DOI:10.1109/TIP.2003.819861
11. **LPIPS** — Zhang, R., Isola, P., Efros, A. A., Shechtman, E., & Wang, O. (2018). The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. *CVPR 2018*. arXiv:1801.03924
12. **Perceptual Loss** — Johnson, J., Alahi, A., & Fei-Fei, L. (2016). Perceptual Losses for Real-Time Style Transfer and Super-Resolution. *ECCV 2016*. arXiv:1603.08155
13. **DPM-Solver** — Lu, C., et al. (2022). DPM-Solver: A Fast ODE Solver for Diffusion Probabilistic Model Sampling. *NeurIPS 2022*. arXiv:2206.00927
14. **DA-CLIP** — Luo, Z., et al. (2024). Controlling Vision-Language Models for Universal Image Restoration. *ICLR 2024*. arXiv:2308.01316
15. **InstructIR** — Conde, M. V., & Timofte, R. (2024). High-Quality Image Restoration Following Human Instructions. *ECCV 2024*. arXiv:2401.16557
16. **AirNet** — Li, B., Liu, X., Hu, P., Wu, Z., Lv, J., & Peng, X. (2022). All-in-One Image Restoration for Unknown Corruption. *CVPR 2022*.
17. **GoPro** — Nah, S., Hyun Kim, T., & Mu Lee, K. (2017). Deep Multi-Scale Convolutional Neural Network for Dynamic Scene Deblurring. *CVPR 2017*.
18. **LOL Dataset** — Wei, C., Wang, W., Yang, W., & Liu, J. (2018). Deep Retinex Decomposition for Low-Light Enhancement. *BMVC 2018*.
19. **SIDD** — Abdelhamed, A., Lin, S., & Brown, M. S. (2018). A High-Quality Denoising Dataset for Smartphone Cameras. *CVPR 2018*.
20. **DIV2K** — Agustsson, E., & Timofte, R. (2017). NTIRE 2017 Challenge on Single Image Super-Resolution. *CVPR Workshop 2017*.
21. **SID** — Chen, C., Chen, Q., Xu, J., & Koltun, V. (2018). Learning to See in the Dark. *CVPR 2018*.

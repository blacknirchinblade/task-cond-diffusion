# Project Documentation — TaskCondDiff

A technical deep-dive into the math, model, and engineering behind **Task-Conditioned Efficient Diffusion for Universal Image Restoration**. Read alongside `README.md` (the elevator pitch) and `PROPOSAL.md` (the original brief).

---

## 1. Problem statement

Most restoration networks are trained per task — one for denoising, one for deblurring, etc. We want a **single model** that:

1. Solves four restoration tasks (denoise, deblur, super-resolution, low-light).
2. Switches behaviour at inference via a discrete task token, with no fine-tuning.
3. Produces outputs that are sharp, faithful, and perceptually realistic.

Formally, given a degraded image `y` and a task index `tau in {0..3}`, learn a conditional generator that samples from `p(x_0 | y, tau)` where `x_0` is the clean image.

---

## 2. Approach in one paragraph

We model `p(x_0 | y, tau)` with a **conditional diffusion model**. Forward diffusion adds Gaussian noise to `x_0` over `T` steps; reverse diffusion is parameterised by a **Task-Conditioned U-Net** that learns to predict the noise. The U-Net sees the noisy image stacked with the degraded condition `y`, and gets the timestep `t` plus the task token `tau` injected at every block via FiLM/AdaGN. At inference time we pick a sampler (DDPM full, DDIM-K, or confidence-adaptive early stop), feed `y` and `tau`, and iteratively denoise to recover `x_0`.

---

## 3. Math (the bits that matter)

### 3.1 Forward process

The forward (noising) chain is fixed:

```text
q(x_t | x_{t-1}) = N(x_t ; sqrt(1 - beta_t) x_{t-1},  beta_t I)
```

The marginal at step `t` has a closed form that we use in training:

```text
q(x_t | x_0) = N(x_t ; sqrt(alpha_bar_t) x_0,  (1 - alpha_bar_t) I)

x_t = sqrt(alpha_bar_t) * x_0  +  sqrt(1 - alpha_bar_t) * eps,    eps ~ N(0, I)
alpha_t      = 1 - beta_t
alpha_bar_t  = prod_{s=1..t} alpha_s
```

We use a **cosine schedule** with `T = 2000`, which gives a slower noise ramp than the linear schedule and avoids numerical issues at large `t`.

### 3.2 Reverse process (the model)

We parameterise the reverse:

```text
p_theta(x_{t-1} | x_t, y, tau) = N(x_{t-1} ;  mu_theta(x_t, t, y, tau),  sigma_t^2 I)
```

Following Ho et al. (DDPM) we predict noise instead of the mean. The network output `eps_theta` gives:

```text
mu_theta(x_t, t, y, tau)
  = (1 / sqrt(alpha_t)) *
    [  x_t  -  ((1 - alpha_t) / sqrt(1 - alpha_bar_t)) * eps_theta(x_t, t, y, tau) ]
```

with `sigma_t^2 = beta_t` (DDPM's "small fixed variance" choice).

### 3.3 Training objective

The simplified objective (Ho et al., 2020) is:

```text
L_simple
  = E_{x_0, t, eps, y, tau} [ || eps  -  eps_theta(x_t, t, y, tau) ||_2^2 ]
```

We additionally apply pixel-space, frequency, and perceptual losses on the predicted `x_0_hat`:

```text
x_0_hat = (x_t - sqrt(1 - alpha_bar_t) * eps_theta) / sqrt(alpha_bar_t)

L_total =      L_simple
       + 1.0 * Charbonnier(x_0, x_0_hat)
       + 0.1 * FocalFrequency(x_0, x_0_hat)
       + 0.05 * VGG_perceptual(x_0, x_0_hat)
```

- **Charbonnier**: `sqrt((x - y)^2 + eps^2)` — robust pixel loss.
- **Focal Frequency Loss** (Jiang et al., ICCV 2021): emphasises hard frequency bands in the FFT magnitude spectrum.
- **VGG perceptual** (Johnson et al., ECCV 2016): L1 between intermediate activations of a frozen VGG16 (relu2_2, relu3_3, relu4_3) — encourages texture realism.

### 3.4 DDIM sampling

DDIM (Song et al., 2021) is a non-Markovian generalisation that supports arbitrary, deterministic step skipping when `eta = 0`:

```text
x_{t-1} =  sqrt(alpha_bar_{t-1}) * x_0_hat
        +  sqrt(1 - alpha_bar_{t-1}) * eps_theta(x_t, t, y, tau)
```

We use `K = 100` strided steps by default — about **20× faster** than full DDPM with negligible PSNR loss.

### 3.5 Confidence-adaptive sampling (optional)

A small **confidence head** `c_phi(x_t)` predicts the probability that the current sample is already "good enough". During inference, after a minimum warmup, we stop early when:

```text
c_phi(x_t) >= tau_c     (default tau_c = 0.95)
```

Only available on checkpoints where the head is trained jointly.

---

## 4. Architecture

### 4.1 Inputs and outputs

| Symbol | Shape | Description |
|---|---|---|
| `x_t`     | (B, 3, 256, 256)  | Noisy image at step `t` |
| `y`       | (B, 3, 256, 256)  | Degraded condition (channel-concatenated to `x_t`) |
| `t`       | (B,)              | Timestep index |
| `tau`     | (B,)              | Task index in {0, 1, 2, 3} |
| `eps_hat` | (B, 3, 256, 256)  | Predicted noise |

The model input has **6 channels** (`x_t || y`). This is the Palette construction.

### 4.2 Task-Conditioned U-Net

![U-Net diagram](web_ui/static/img/architecture-unet.svg)

- **Encoder**: 3 down stages, channel widths `(128, 256, 512)`, two residual blocks per stage with GroupNorm.
- **Bottleneck**: residual + self-attention at the lowest resolution (32×32).
- **Decoder**: symmetric upsampling with skip connections.
- **Conditioning rail**:
  - timestep `t` → sinusoidal positional embedding → MLP
  - task `tau` → learned `Embedding(num_tasks=4, dim=128)` → MLP
  - sum → projected to per-block `(scale, shift)`
- **AdaGN / FiLM**: each residual block applies `h' = scale * GroupNorm(h) + shift`.

This is exactly the construction in `models/unet/task_conditioned_unet.py`.

### 4.3 Why this conditioning works

A pure architectural switch (e.g., per-task heads) wastes parameters. FiLM/AdaGN lets the **same** convolutional features be re-purposed across tasks: each task learns its own gain/bias that selects which features matter. Empirically, a single shared backbone with conditioning outperforms multi-head designs at parameter parity.

---

## 5. Diffusion process diagram

![Forward and reverse diffusion](web_ui/static/img/diffusion-flow.svg)

The forward chain is closed-form (no learned parameters), so we sample any `(x_0, t, eps)` triple in one shot during training. The reverse chain is what the model learns — and at inference we walk it backwards from pure noise to a clean image, conditioned on `(y, tau)`.

---

## 6. Data pipeline

| Task | Train clean source | Degradation | Val | Test |
|---|---|---|---|---|
| Denoise          | BSD400  | Gaussian σ ∈ [10, 50] (Poisson, S&P, JPEG also available) | SIDD val_clean | BSD68 |
| Deblur           | GoPro train (paired)   | Real motion blur (paired sharp/blur)            | GoPro val | GoPro test |
| Super-Resolution | DIV2K train           | Bicubic ×4 downsample, upsample back to 256² | DIV2K val | Set5 + Set14 + Urban100 + BSDS100 |
| Low-Light        | LOL v1 train (paired) | Real low/high pairs                            | LOL val | LOL eval15 |

All inputs cropped to **256 × 256**, normalised to `[-1, 1]`. Augmentation: random crop + horizontal flip. (Vertical flip and 90° rotations are intentionally disabled to avoid orientation-sensitive task leakage and CPU bottleneck.)

The dataloader uses **weighted task sampling** — `[0.3, 0.3, 0.2, 0.2]` over `(denoise, deblur, superres, lowlight)`. With `task_weighting.mode = "adaptive_loss"` the weights are re-balanced every epoch via per-task EMA loss to prevent any single task from dominating gradients.

---

## 7. Training recipe

| Knob | Value |
|---|---|
| Optimizer       | AdamW (lr 1e-4, wd 0, betas 0.9/0.999) |
| LR schedule     | Cosine warmup (10 epochs warmup, min_lr 1e-6) |
| Batch / accum   | 12 × 2 (effective 24) |
| Mixed precision | fp16 AMP with grad scaler |
| Grad clip       | 1.0 |
| EMA             | 0.9999 |
| Compile         | `torch.compile` mode = default |
| Checkpoint sel. | `save_best` on `val_psnr` (mode = max) |
| Early stop      | patience = 4 on `val_psnr`, min_delta = 0.01 dB |
| WandB           | run_id persisted in checkpoint for crash-resume |

Validation runs every epoch, and PSNR/SSIM are evaluated on a 4-batch sample with 20 DDIM steps so the early-stop signal stays current without dominating runtime.

---

## 8. Inference modes (what the UI exposes)

| Mode | Steps | Use case |
|---|---|---|
| **DDPM full**      | T = 2000               | Reference quality |
| **DDIM**           | K user-specified       | Manual quality/speed trade-off |
| **DDIM auto**      | 80 / 120 / 160 / 100   | Per-task default in the UI (denoise/deblur/superres/lowlight) |
| **Confidence stop**| early-out `c_phi >= τ_c` | Adaptive checkpoints only |

The web UI exposes all four modes in one settings panel (`templates/inference.html`), plus a "run all 4 tasks on this image" button that generates a comparison panel.

---

## 9. Code map

```text
configs/
├── base/                     # OmegaConf bases
│   ├── data.yaml             # patch_size, augmentation
│   ├── dataset.yaml          # task roots, splits, sampling weights
│   ├── diffusion.yaml        # T, schedule, sampler
│   ├── loss.yaml             # spatial / freq / perceptual
│   ├── model.yaml            # UNet + task_conditioning
│   └── training.yaml         # optimizer, sched, ckpt, logging
└── experiments/
    └── multitask_v2.yaml     # combined-loss retrain (this run)

diffusion/
├── schedule.py               # beta/alpha/alpha_bar tables
├── forward_process.py        # q(x_t | x_0)
├── reverse_process.py        # p_theta and DDPM/DDIM samplers
└── adaptive_sampler.py       # confidence-based early stop

models/
├── unet/
│   ├── unet.py                       # vanilla ConditionalUNet
│   └── task_conditioned_unet.py      # 4-task embed + AdaGN
└── conditioning/
    └── confidence_head.py            # optional confidence c_phi

losses/
├── charbonnier.py
├── focal_frequency.py        # Jiang et al. 2021
└── perceptual.py             # VGG16 features

training/
├── trainer.py                # main loop, EMA, atomic ckpt, wandb resume
├── ema.py
└── schedulers.py

evaluation/
├── psnr.py
├── ssim.py
└── lpips_metric.py

scripts/
├── train.py                  # entry-point used by run_all
├── evaluate.py
└── run_all.ps1               # full pipeline (env → train → eval → ablation → UI)

web_ui/
├── app.py                    # Flask routes + thread-safe model cache
├── templates/                # base, index (landing), inference, training, results
└── static/                   # css, js, svgs (logo, U-Net, diffusion flow)
```

---

## 10. Reproducing the headline results

```powershell
# Full pipeline — env probe, train multitask_v2, evaluate, run ablations,
# launch the UI. Auto-resumes from latest.pt if interrupted.
.\scripts\run_all.ps1

# Just the main experiment + eval + UI (skip ablations and per-task baselines)
.\scripts\run_all.ps1 -SkipAblation -SkipBaselines

# Re-evaluate an existing checkpoint at multiple DDIM step counts
.\scripts\run_all.ps1 -StartPhase 2 -EndPhase 3
```

`run_all.ps1` is a single PowerShell file with six phases:

1. **Env probe** — Python + GPU sanity, WandB key, `WANDB_RESUME=allow`.
2. **Train** — `multitask_v2.yaml`, batch 12 × accum 2, patience 4 on val_psnr.
3. **Evaluate** — DDIM K=100 across all four task test sets.
4. **Sampling-step ablation** — DDIM K = 50 / 100 / 200 (eval-time only).
5. **Architectural ablations** — variants A–D (with/without task-cond, freq, perceptual).
6. **UI** — launches `web_ui/app.py` on port 5000 in the background.

---

## 11. References

1. Saharia et al., *Palette: Image-to-Image Diffusion Models*, SIGGRAPH 2022.
2. Ho et al., *Denoising Diffusion Probabilistic Models*, NeurIPS 2020.
3. Song et al., *Denoising Diffusion Implicit Models*, ICLR 2021.
4. Jiang et al., *Focal Frequency Loss for Image Reconstruction and Synthesis*, ICCV 2021.
5. Johnson et al., *Perceptual Losses for Real-Time Style Transfer and Super-Resolution*, ECCV 2016.
6. Perez et al., *FiLM: Visual Reasoning with a General Conditioning Layer*, AAAI 2018.

---

*Last updated: 2026-04-29 — v2 retrain in progress.*

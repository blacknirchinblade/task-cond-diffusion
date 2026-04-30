# TaskCondDiff - Detailed 30-Slide Content Bank

This file contains detailed content for 30 slides so you can edit and customize later.

---

## Slide 1 - Title
**On slide**
- TaskCondDiff: Task-Conditioned Efficient Diffusion for Universal Image Restoration
- Course: Advanced Image Processing (Sem 4)
- Team members, institute, date
- Subtitle: One model for denoise, deblur, super-resolution, low-light

**Speaker note**
- This project builds a single diffusion model that handles four restoration tasks with one shared backbone and task conditioning.

---

## Slide 2 - Roadmap
**On slide**
- Problem motivation
- Gaps in existing approaches
- Proposed method + math
- Architecture + training pipeline
- Experiments + current results
- Limitations + future improvements

**Speaker note**
- I will show theory, implementation proof, current results, and realistic next steps.

---

## Slide 3 - Motivation
**On slide**
- Real images degrade in multiple ways: noise, blur, low resolution, low light
- Most methods use separate models per task
- Separate models increase memory, maintenance, and deployment complexity

**Speaker note**
- The practical need is a unified restoration system, not four isolated models.

---

## Slide 4 - Problem Statement
**On slide**
- Given degraded image `y`, task ID `tau in {0,1,2,3}`, recover clean image `x0`
- Tasks: denoise, deblur, 4x SR, low-light enhancement

**Math**
```tex
y = D_tau(x_0),    x_hat_0 = f_theta(y, tau)
```

**Speaker note**
- We model restoration as conditional generation with explicit task control.

---

## Slide 5 - Project Objectives
**On slide**
1. One shared model for 4 tasks
2. Explicit task selection at inference
3. Fully reproducible train/eval flow
4. Quantitative + qualitative evidence

**Speaker note**
- Goal is system completeness and defendable implementation.

---

## Slide 6 - Contributions Snapshot
**On slide**
- Diffusion core + conditional U-Net pipeline
- Task embedding conditioning
- Combined spatial/frequency/perceptual losses
- End-to-end runner + resume flow
- Evaluation scripts + web demo UI

**Speaker note**
- This is an engineering-complete project, not just a notebook experiment.

---

## Slide 7 - Related Work Positioning
**On slide**
- DDPM/DDIM foundations
- Palette-style conditional diffusion
- Frequency/perceptual loss literature
- Multi-task restoration motivation

**Speaker note**
- We integrate strong ideas into one reproducible multitask implementation.

---

## Slide 8 - High-Level Pipeline
**On slide**
- Input: degraded image `y`, task token `tau`
- Forward diffusion on clean target to get `x_t`
- Model predicts `eps_theta(x_t, t, y, tau)`
- Reverse denoising reconstructs `x_hat_0`

**Speaker note**
- This is conditional diffusion with explicit task control.

---

## Slide 9 - Forward Diffusion Math
**Math**
```tex
q(x_t | x_{t-1}) = N(sqrt(1-beta_t) x_{t-1}, beta_t I)
```
```tex
x_t = sqrt(alpha_bar_t) x_0 + sqrt(1-alpha_bar_t) eps,  eps ~ N(0,I)
```

**Speaker note**
- Closed-form noising lets us sample any timestep directly during training.

---

## Slide 10 - Reverse Process Math
**Math**
```tex
p_theta(x_{t-1} | x_t, y, tau) = N(mu_theta, sigma_t^2 I)
```
```tex
mu_theta = 1/sqrt(alpha_t) * [x_t - ((1-alpha_t)/sqrt(1-alpha_bar_t)) eps_theta(x_t,t,y,tau)]
```

**Speaker note**
- The model learns to remove noise step-by-step conditioned on image and task.

---

## Slide 11 - Core Training Objective
**Math**
```tex
L_simple = E[ || eps - eps_theta(x_t,t,y,tau) ||_2^2 ]
```
```tex
x_hat_0 = (x_t - sqrt(1-alpha_bar_t) eps_theta) / sqrt(alpha_bar_t)
```

**Speaker note**
- Noise prediction is the base diffusion objective; x_hat_0 is used by auxiliary losses.

---

## Slide 12 - Task Conditioning
**On slide**
- Learn embedding for each task ID
- Fuse with timestep embedding
- Inject into residual blocks using AdaGN/FiLM

**Math**
```tex
e_t = MLP_t(SinEmb(t)),   e_tau = MLP_tau(Emb(tau))
```
```tex
h' = gamma(e_t,e_tau) * GN(h) + beta(e_t,e_tau)
```

**Speaker note**
- One backbone, different behavior through conditioning.

---

## Slide 13 - Architecture Details
**On slide**
- 6-channel input `(x_t || y)`
- Encoder -> bottleneck attention -> decoder
- Shared backbone across tasks
- Task-conditioned modulation at multiple blocks

**Speaker note**
- Use architecture diagram from `web_ui/static/img/architecture-unet.svg`.

---

## Slide 14 - Combined Loss
**Math**
```tex
L = L_simple + lambda_s L_charb + lambda_f L_ffl + lambda_p L_perc
```
- Current v2 weights: `lambda_f = 0.1`, `lambda_p = 0.05`

**Speaker note**
- Balances fidelity and perceptual quality.

---

## Slide 15 - Loss Components
**Math**
```tex
L_charb = (1/N) sum_i sqrt((x_i - xhat_i)^2 + eps^2)
```
```tex
L_ffl = sum_{u,v} w_{u,v} |F(x_hat_0)_{u,v} - F(x_0)_{u,v}|^2
```
- Perceptual term: VGG feature distance

**Speaker note**
- Frequency/perceptual terms improve details missed by pixel-only losses.

---

## Slide 16 - DDIM Inference
**Math**
```tex
x_{t-1} = sqrt(alpha_bar_{t-1}) x_hat_0 + sqrt(1-alpha_bar_{t-1}) eps_theta,   eta=0
```
- Fast deterministic sampling
- Quality-speed trade controlled by step count `K`

---

## Slide 17 - Training Recipe
**On slide**
- Optimizer: AdamW
- AMP mixed precision
- EMA updates
- Early-stop/checkpoint monitor: `val_psnr`
- Resume-safe checkpointing
- Logging: WandB + TensorBoard

---

## Slide 18 - End-to-End Phase Flow
**On slide**
1. Phase 0: environment + preflight
2. Phase 1: multitask training
3. Phase 2: DDIM(100) evaluation
4. Phase 3: step study
5. Phase 4: architecture ablation
6. Phase 5: single-task baselines
7. Phase 6: UI launch

---

## Slide 19 - Dataset Coverage
**On slide**
- Denoise: BSD/SIDD style
- Deblur: GoPro
- Super-resolution: DIV2K + SR benchmarks
- Low-light: LOL family

**Speaker note**
- Show dataset table from report.

---

## Slide 20 - Metrics
**On slide**
- PSNR (higher better)
- SSIM (higher better)
- LPIPS (lower better)
- MAE (lower better)

---

## Slide 21 - Current Results Snapshot A
| Task | PSNR | SSIM | LPIPS | MAE |
|---|---:|---:|---:|---:|
| denoise | 16.4972 | 0.7049 | 0.2997 | 0.1429 |
| deblur | 15.1429 | 0.7032 | 0.4171 | 0.1677 |
| superres | 15.0836 | 0.5639 | 0.4849 | 0.1631 |
| lowlight | 10.9053 | 0.5278 | 0.6855 | 0.2764 |

Source: `results/multitask_base/tables/evaluation_results.csv`

---

## Slide 22 - Current Results Snapshot B (Eval100)
| Task | PSNR | SSIM | LPIPS | MAE |
|---|---:|---:|---:|---:|
| denoise | 15.8123 | 0.7040 | 0.3194 | 0.1576 |
| deblur | 14.9845 | 0.7020 | 0.4193 | 0.1684 |
| superres | 15.0663 | 0.5671 | 0.4897 | 0.1644 |
| lowlight | 10.9385 | 0.5257 | 0.6851 | 0.2769 |

Source: `results/multitask_base_eval100/tables/evaluation_results.csv`

---

## Slide 23 - Training Progress Evidence
Run ID: `viwtyrw1`

| Epoch | val_psnr | val_ssim | val_total |
|---:|---:|---:|---:|
| 60 | 13.2424 | 0.3940 | 0.2561 |
| 104 | 13.4579 | 0.4065 | 0.2104 |
| 110 | 12.9122 | 0.4465 | 0.1817 |
| 125 | 13.0303 | 0.5203 | 0.1657 |

Interpretation:
- Training is active
- Metrics are moving
- Convergence still in progress

---

## Slide 24 - Two Method Analyses (Viva Requirement)
1. Adaptive task-loss-based sampling
2. Crash-resilient orchestration and resume-safe training

---

## Slide 25 - Analysis 1: Adaptive Task Sampling
**Concept**
```tex
l_tilde_k^(e) = (1-rho) l_k^(e) + rho l_tilde_k^(e-1)
```
```tex
p_k^(e+1) = clip((1-mu)p_k^(e) + mu * l_tilde_k^(e)/sum_j l_tilde_j^(e))
```

**Takeaway**
- Helps reduce multi-task imbalance during training.

---

## Slide 26 - Analysis 2: Reliability Engineering
**On slide**
- Atomic checkpoint writes
- Auto-resume from latest checkpoint
- Persistent run identity (WandB run id)
- Single-command phase orchestration

**Takeaway**
- Critical for long diffusion runs on limited hardware.

---

## Slide 27 - Limitations
1. Long training time for complete convergence
2. Full ablation/baseline sweep still running
3. Limited hyperparameter search budget before deadline
4. Current submission uses interim checkpoints

---

## Slide 28 - Why Better Results Are Expected
1. Training still ongoing
2. Full epoch budget not exhausted
3. Hyperparameter tuning plan exists
4. Pending ablations will isolate component gains

---

## Slide 29 - Future Work Plan
1. Complete long-run training
2. Tune loss weights and DDIM policy
3. Finalize architecture and baseline tables
4. Add final quality-efficiency comparisons
5. Improve practical inference latency

---

## Slide 30 - Conclusion
**On slide**
- Unified 4-task restoration model implemented
- End-to-end reproducible flow demonstrated
- Measured preliminary results available
- Ongoing training + clear optimization roadmap

**Closing line**
- The project is technically complete as a unified restoration system with measurable outputs and reproducible flow; current numbers are interim due to ongoing training under laptop-GPU limits, with clear paths to improve final performance.

---

## Demo/Inference Mode Slide Insert (Optional)
If you want one dedicated "modes" slide:

| Mode | Steps | Use |
|---|---|---|
| DDPM full | T=2000 | Reference quality |
| DDIM manual | K user-defined | Quality/speed trade |
| DDIM auto-policy | 80/120/160/100 | Task-wise default |
| Confidence stop | early stop at c_phi >= tau | Adaptive checkpoints |

---

## Quick Viva Reminder
Always state clearly:
1. What is completed (implementation + pipeline + measurable outputs).
2. What is in progress (long training/ablations).
3. Why interim results are reasonable (compute/time constraints).
4. What will improve with more training/hyperparameter tuning.


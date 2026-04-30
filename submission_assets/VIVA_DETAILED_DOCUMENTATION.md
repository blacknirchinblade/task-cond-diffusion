# TaskCondDiff - Detailed Viva Documentation (Study Notes)

This document is for your viva and presentation preparation. It is written from the **current project status** (implemented system + available measured results + ongoing training).

---

## 1. One-line and one-minute explanations

### One-line version
TaskCondDiff is a **single task-conditioned diffusion model** that performs 4 restoration tasks (denoise, deblur, super-resolution, low-light) by changing only a task token at inference.

### One-minute version
Most restoration systems train separate models per task, which is expensive and hard to maintain. In this project, we built one shared conditional diffusion backbone and use a learned task embedding to switch behavior for denoising, deblurring, super-resolution, and low-light enhancement. We implemented the full pipeline end-to-end: data loading, model, training, evaluation, run orchestration, and web demo UI. Current numbers are preliminary because long training and some ablation runs are still in progress on laptop-GPU runtime budgets, but the system is already operational and measurable on all four tasks.

---

## 2. Motivation and objective

### Problem addressed
1. Single-task restoration models increase deployment and maintenance complexity.
2. Real images may require different restoration operations; users need one unified interface.
3. A course project should demonstrate both method and engineering reproducibility.

### Objective
Build a **unified restoration framework** where:
1. One model handles all 4 tasks.
2. Task is selected via task ID/token at inference.
3. Pipeline is fully reproducible from one command.
4. Output quality is measured with PSNR, SSIM, LPIPS, MAE.

---

## 3. What has been completed (clear contributions)

## A) Implemented from scratch in this project
1. Diffusion training/evaluation pipeline integration (`scripts/train.py`, `scripts/evaluate.py`).
2. Task-conditioned model wiring (task token -> conditioning path -> shared U-Net).
3. Combined-loss training pipeline (spatial + frequency + perceptual losses).
4. Trainer infrastructure (EMA, checkpointing, resume path, logging integration).
5. End-to-end phase runner (`scripts/run_all.ps1`) for train/eval/ablation/UI.
6. Flask web UI for model demo and inference flow.

## B) Used external code/components (must mention in viva)
1. PyTorch ecosystem (core training/inference framework).
2. WandB + TensorBoard SDKs for tracking.
3. Pretrained VGG features for perceptual loss.
4. Standard diffusion ideas from DDPM/DDIM/Palette literature.

---

## 4. Story flow of the project (presentation-friendly)

Your pipeline story:
1. **Phase 0** - environment + GPU + dataset preflight.
2. **Phase 1** - multi-task training (auto-resume).
3. **Phase 2** - default DDIM(100) evaluation.
4. **Phase 3** - sampling-step study (50/200).
5. **Phase 4** - architectural ablation variants.
6. **Phase 5** - single-task baselines.
7. **Phase 6** - web UI launch for demo.

This gives a complete "problem -> method -> experiment -> evidence -> demo" story.

---

## 5. Method details (math + architecture points to explain)

## Forward diffusion
\[
q(x_t|x_0)=\mathcal{N}(\sqrt{\bar{\alpha_t}}x_0,\ (1-\bar{\alpha_t})I)
\]

## Reverse model prediction
\[
\epsilon_\theta = f_\theta(x_t,\ t,\ y,\ \tau)
\]
Where:
1. \(x_t\): noisy sample
2. \(y\): degraded input image (condition)
3. \(t\): timestep
4. \(\tau\): task token in \(\{0,1,2,3\}\)

## Task conditioning concept
1. Learn embedding for each task ID.
2. Fuse with timestep embedding.
3. Inject across U-Net blocks via AdaGN/FiLM-style modulation.
4. Same backbone, different behavior based on task token.

## Total training loss
\[
\mathcal{L} = \lambda_s\mathcal{L}_{spatial} + \lambda_f\mathcal{L}_{freq} + \lambda_p\mathcal{L}_{perceptual}
\]
Current v2 setup uses:
1. \(\lambda_f = 0.1\)
2. \(\lambda_p = 0.05\)

---

## 6. Two method analyses (for viva requirement)

These two are strong to discuss as your project analysis work:

## Method analysis 1: Adaptive task-weighted sampling
Instead of static task sampling forever, task weights can be adapted from per-task loss trend (EMA-based) so one difficult task does not dominate or starve others.

Why this matters:
1. Multi-task diffusion can become imbalanced.
2. Adaptive weighting helps stabilize shared training.

## Method analysis 2: Reliability-focused orchestration
A reproducible one-command phase runner + checkpoint auto-resume + persistent run tracking provides robust long-run training on limited hardware.

Why this matters:
1. Practical reproducibility for course evaluation.
2. Evidence of engineering contribution beyond model equations.

---

## 7. Current available results (status snapshot)

These are available measured snapshots from current repo outputs.

## Snapshot A (from `results/multitask_base/tables/evaluation_results.csv`)

| Task | PSNR | SSIM | LPIPS | MAE | Samples |
|---|---:|---:|---:|---:|---:|
| denoise | 16.4972 | 0.7049 | 0.2997 | 0.1429 | 68 |
| deblur | 15.1429 | 0.7032 | 0.4171 | 0.1677 | 1111 |
| superres | 15.0836 | 0.5639 | 0.4849 | 0.1631 | 219 |
| lowlight | 10.9053 | 0.5278 | 0.6855 | 0.2764 | 1870 |

## Snapshot B (from `results/multitask_base_eval100/tables/evaluation_results.csv`)

| Task | PSNR | SSIM | LPIPS | MAE | Samples |
|---|---:|---:|---:|---:|---:|
| denoise | 15.8123 | 0.7040 | 0.3194 | 0.1576 | 68 |
| deblur | 14.9845 | 0.7020 | 0.4193 | 0.1684 | 1111 |
| superres | 15.0663 | 0.5671 | 0.4897 | 0.1644 | 219 |
| lowlight | 10.9385 | 0.5257 | 0.6851 | 0.2769 | 1870 |

## Training-progress evidence (WandB summaries for active run ID `viwtyrw1`)

| Epoch | val_psnr | val_ssim | val_total |
|---:|---:|---:|---:|
| 60 | 13.2424 | 0.3940 | 0.2561 |
| 104 | 13.4579 | 0.4065 | 0.2104 |
| 110 | 12.9122 | 0.4465 | 0.1817 |
| 125 | 13.0303 | 0.5203 | 0.1657 |

Interpretation:
1. Pipeline is actively training and updating.
2. Metrics are moving; run is not static.
3. Final convergence and full sweeps are still under progress.

---

## 8. Why results are currently preliminary (important viva answer)

Use this directly if asked:

1. Final epoch budget and all ablation sweeps are not fully finished yet.
2. Diffusion training is compute-heavy and time-intensive on laptop GPU workflows.
3. We are reporting transparent current status, not overclaiming final numbers.
4. System implementation is complete; optimization cycle is ongoing.

---

## 9. Limitations to mention honestly

1. Long training time for complete convergence.
2. Full ablation table/baselines still being finalized.
3. Runtime constraints limit broad hyperparameter sweeps before deadline.
4. Current report uses interim checkpoints.

---

## 10. Improvement plan (what will likely improve performance)

1. Longer training to complete planned epoch schedule.
2. Task-wise hyperparameter tuning:
   - DDIM step policy
   - loss weights
   - sampling weights
3. Complete architectural ablations and single-task baseline comparisons.
4. Add final efficiency-quality table after run completion.

---

## 11. File-level proof checklist (show these if asked)

1. `scripts/train.py` - training entry.
2. `training/trainer.py` - training logic, EMA, validation.
3. `models/model_factory.py` and U-Net files - model build path.
4. `diffusion/*` - schedule + reverse process logic.
5. `scripts/evaluate.py` - metrics/evaluation path.
6. `scripts/run_all.ps1` - end-to-end orchestration.
7. `web_ui/app.py` - demo layer.
8. `results/*/tables/evaluation_results.csv` - quantitative outputs.

---

## 12. Viva Q&A bank (concise, high-signal answers)

## Q1. What is your core contribution?
A unified diffusion-based restoration system with one shared backbone for four tasks, plus a full reproducible pipeline and demo.

## Q2. Why not train four separate models?
A single model reduces maintenance/deployment complexity and provides one unified inference interface.

## Q3. How do you switch tasks?
Using a learned task embedding (task token) injected into model conditioning.

## Q4. Why diffusion for restoration?
Diffusion provides a strong conditional generative framework for hard inverse problems and can preserve perceptual realism.

## Q5. Are these final results?
No, these are current validated snapshots; final training/ablations are still in progress.

## Q6. Then why is submission still valid?
Because implementation, method, and measurable end-to-end system are complete; pending part is additional optimization time.

## Q7. What are your key metrics?
PSNR, SSIM, LPIPS, MAE.

## Q8. What are your major practical constraints?
GPU runtime budget and long diffusion training time on laptop setup.

## Q9. What would improve results most?
Longer converged training + targeted hyperparameter tuning + completed ablation cycle.

## Q10. How can you prove it works now?
Show phase runner, active checkpoints, evaluation CSV outputs, and live UI inference path.

---

## 13. Suggested speaking script (3-minute)

1. Problem and motivation (30-40 sec).
2. Method overview with task-conditioning + diffusion equations (60 sec).
3. Engineering flow and what is implemented from scratch (40 sec).
4. Current results and honest status (30 sec).
5. Limitations + clear next-step plan (20 sec).

---

## 14. Commands for demonstration

```powershell
# Full pipeline
.\scripts\run_all.ps1

# Train only (example)
python scripts/train.py --config configs/experiments/multitask_v2.yaml

# Evaluate checkpoint
python scripts/evaluate.py --config configs/experiments/multitask_v2.yaml --checkpoint results/v2_multitask_base/checkpoints/best.pt

# UI
python web_ui/app.py --port 5000
```

---

## 15. Final line to use in viva

"The project is technically complete as a unified restoration system with measurable results and reproducible pipeline flow. Current numbers are interim because training is still running under laptop-GPU constraints, and we have a clear optimization roadmap to improve final performance."


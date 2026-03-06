# Implementation Roadmap
## Task-Conditioned Efficient Diffusion for Universal Image Restoration

> This document is the single source of truth for implementation order.
> Every file listed here maps to a specific module in the codebase.
> Git tags mark each completed phase.

---

## Phase 0 — Scaffold ✅ `v0.1.0-scaffold`
- [x] Project directory structure
- [x] Git initialization + tagging strategy
- [x] `requirements.txt` / `setup.py`
- [x] Base configs: `model.yaml`, `diffusion.yaml`, `dataset.yaml`, `training.yaml`, `losses.yaml`
- [x] Experiment configs: `exp01` → `exp07`
- [x] Python package `__init__.py` files (all modules)
- [x] `scripts/download_datasets.sh`
- [x] conda env: `aip_diffusion` (Python 3.11, CUDA 13.0)

---

## Phase 1 — Noise Schedule & Diffusion Core `v0.2.0-diffusion-core`

### 1.1 `diffusion/schedule.py`
**Class:** `NoiseSchedule`
- Implements linear and cosine β-schedules (Ho 2020, Nichol 2021)
- Precomputes: `betas`, `alphas`, `alphas_cumprod`, `sqrt_alphas_cumprod`, `sqrt_one_minus_alphas_cumprod`, `posterior_variance`
- Methods: `q_sample(x_start, t, noise)` — forward process

### 1.2 `diffusion/gaussian_diffusion.py`
**Class:** `GaussianDiffusion`
- Core forward/reverse process
- `training_losses(model, x_start, t, task_id, condition)` → returns loss dict
- `p_mean_variance(model, x, t, ...)` → predicted mean/variance
- `p_sample(...)` → single DDPM reverse step
- Supports `epsilon`, `x_start`, `v_prediction` prediction types
- Reference: DDPM (Ho 2020), Improved DDPM (Nichol 2021), Palette (Saharia 2022)

### 1.3 `diffusion/samplers.py`
**Classes:** `DDPMSampler`, `DDIMSampler`
- `DDPMSampler.sample(model, shape, condition, task_id, num_steps)` — standard ancestral
- `DDIMSampler.sample(model, shape, condition, task_id, num_steps, eta)` — deterministic, η=0
- Reference: DDIM (Song 2021), DPM-Solver (Lu 2022)

---

## Phase 2 — Degradation Pipeline `v0.3.0-degradations`

### 2.1 `data/degradations/noise.py`
**Classes:** `GaussianNoiseDegradation`, `PoissonNoiseDegradation`, `SaltPepperDegradation`, `JPEGDegradation`
- All take `(image: Tensor, cfg: DictConfig) → Tuple[Tensor, dict]`
- Return degraded image + metadata (e.g., `sigma`, `noise_type`)

### 2.2 `data/degradations/blur.py`
**Class:** `MotionBlurDegradation`
- Generates random motion blur kernels (Nah 2017 GoPro protocol)
- `__call__(image, cfg) → (blurred, {"kernel": k})`

### 2.3 `data/degradations/downsample.py`
**Class:** `BicubicDownsampleDegradation`
- Bicubic downsample + upsample for paired training (×4)
- Also supports `area` and `bilinear` modes

### 2.4 `data/degradations/lowlight.py`
**Class:** `LowLightDegradation`
- Gamma compression + exposure reduction (synthetic only)
- For real pairs (LOL, SID): identity pass-through

### 2.5 `data/degradations/pipeline.py`
**Class:** `DegradationPipeline`
- Registry-based: builds the right degradation from config task name
- `DegradationPipeline.build(task: str, cfg: DictConfig) → callable`

---

## Phase 3 — Dataset Classes `v0.4.0-datasets`

### 3.1 `data/datasets/base.py`
**Class:** `BaseRestorationDataset(Dataset)`
- Abstract base: `__len__`, `__getitem__` → `{"degraded": Tensor, "clean": Tensor, "task_id": int}`
- Handles: image loading, caching, augmentation (random crop, flip)
- Uses `lmdb` for fast I/O when cache exists

### 3.2 `data/datasets/denoise.py`
**Class:** `DenoiseDataset(BaseRestorationDataset)`
- Loads BSD68 / SIDD / DND
- Applies `DegradationPipeline("denoise", cfg)` on-the-fly

### 3.3 `data/datasets/deblur.py`
**Class:** `DeblurDataset(BaseRestorationDataset)`
- Loads GoPro (pre-paired) + optional HIDE
- Optionally applies synthetic blur augmentation

### 3.4 `data/datasets/superres.py`
**Class:** `SuperResDataset(BaseRestorationDataset)`
- Loads DIV2K / Flickr2K train; Set5/Set14/Urban100/BSDS100 for val
- LR image generated on-the-fly unless pre-computed cache exists

### 3.5 `data/datasets/lowlight.py`
**Class:** `LowLightDataset(BaseRestorationDataset)`
- Loads LOL v1/v2, SID, VE-LOL
- Returns real paired images if available; synthetic otherwise

### 3.6 `data/datasets/universal.py`
**Class:** `UniversalRestorationDataset(Dataset)`
- ConcatDataset wrapper with configurable task sampling weights
- `sample_strategy`: uniform | weighted | curriculum

### 3.7 `data/factory.py`
**Functions:** `build_dataset(cfg, split)`, `build_dataloader(cfg, split)`
- Config-driven construction, no hardcoding

---

## Phase 4 — UNet Architecture `v0.5.0-unet`

### 4.1 `models/unet/embeddings.py`
**Classes:**
- `SinusoidalTimeEmbedding` — positional encoding for timestep t
- `TimeEmbeddingMLP` — 2-layer MLP to project to `time_embed_dim`

### 4.2 `models/unet/blocks.py`
**Classes:**
- `ResBlock` — ResNet block with AdaGN (scale+shift from time+task embedding)
- `AttentionBlock` — Multi-head self-attention at low resolutions
- `Downsample` / `Upsample` — strided conv / transposed conv with anti-aliasing

### 4.3 `models/unet/attention.py`
**Classes:**
- `SelfAttention` — QKV attention with optional RoPE
- `CrossAttention` — for text prompt injection (Extension 4)

### 4.4 `models/unet/unet.py`
**Class:** `TaskCondUNet(nn.Module)`
- Full encoder-decoder with skip connections
- Accepts: `(x_noisy, t, condition, task_id=None, text_embed=None)`
- Returns: predicted noise ε (or x_start / v)
- Reference: Dhariwal & Nichol NeurIPS 2021, Palette SIGGRAPH 2022

---

## Phase 5 — Task Conditioning Modules `v0.6.0-conditioning`

### 5.1 `models/conditioning/task_embedding.py`
**Class:** `TaskEmbedding(nn.Module)`
- `nn.Embedding(num_tasks, task_embed_dim)` → projected to `time_embed_dim`
- Added element-wise to time embedding at each ResBlock
- Reference: PromptIR (Potlapalli 2023)

### 5.2 `models/conditioning/prompt_encoder.py`
**Class:** `TextPromptEncoder(nn.Module)`
- Wraps `transformers.CLIPTextModel` (frozen)
- Linear projection: `clip_dim → time_embed_dim`
- Optional cross-attention injection instead of add
- Reference: DA-CLIP (Luo 2024), InstructIR (Conde 2024)

### 5.3 `models/registry.py`
**Function:** `build_model(cfg) → nn.Module`
- Reads `cfg.model.name` and instantiates the right architecture
- Passes full config dict to constructor

---

## Phase 6 — Loss Functions `v0.7.0-losses`

### 6.1 `losses/spatial.py`
**Classes:** `MSELoss`, `CharbonnierLoss`

### 6.2 `losses/frequency.py`
**Class:** `FocalFrequencyLoss`
- Computes 2D FFT of predicted and target images
- Weighted L2 in frequency domain with focus on high-frequency components
- Reference: Jiang et al., ICCV 2021. arXiv:2012.12821

### 6.3 `losses/perceptual.py`
**Class:** `PerceptualLoss`
- VGG-16 feature matching loss
- Reference: LPIPS (Zhang 2018)

### 6.4 `losses/combined.py`
**Class:** `CombinedLoss`
- Weighted sum: `L = w_mse * L_mse + w_freq * L_freq + w_perc * L_perc`
- Weights read from config — no hardcoding

### 6.5 `losses/factory.py`
**Function:** `build_loss(cfg) → CombinedLoss`

---

## Phase 7 — Training System `v0.8.0-training`

### 7.1 `training/ema.py`
**Class:** `EMA`
- Exponential moving average of model weights (Palette default: decay=0.9999)
- `EMA.update(model)`, `EMA.apply_shadow()`, `EMA.restore()`

### 7.2 `training/scheduler.py`
**Function:** `build_scheduler(optimizer, cfg) → LRScheduler`
- Cosine annealing with warmup (default)
- Wraps HuggingFace `get_cosine_schedule_with_warmup`

### 7.3 `training/trainer.py`
**Class:** `Trainer`
- Full training loop with `rich` progress display and `tqdm` per-epoch bar
- Methods: `train()`, `validate()`, `save_checkpoint()`, `load_checkpoint()`
- Multi-GPU via `torch.nn.parallel.DistributedDataParallel`
- Mixed precision: `torch.cuda.amp.GradScaler` (fp16/bf16)
- WandB + TensorBoard logging
- Saves top-k checkpoints by val PSNR

---

## Phase 8 — Evaluation System `v0.9.0-evaluation`

### 8.1 `evaluation/metrics.py`
**Functions:** `compute_psnr`, `compute_ssim`, `compute_lpips`
- All operate on `torch.Tensor` in `[0, 1]` range
- Batch-aware: returns per-image and mean values

### 8.2 `evaluation/evaluator.py`
**Class:** `Evaluator`
- Runs full test set evaluation
- Outputs rich-formatted table per task
- Saves results to `results/tables/{experiment_name}.csv`

---

## Phase 9 — Inference & Visualization `v1.0.0-inference`

### 9.1 `inference/infer.py`
**Class:** `Inferencer`
- Single-image and batch inference
- Supports DDPM / DDIM / step-sweep
- `infer(degraded: Tensor, task: str) → Tensor`

### 9.2 `inference/visualize.py`
**Class:** `Visualizer`
- Side-by-side: `[degraded | prediction | ground_truth]` panels
- Saves to `results/figures/`
- Generates frequency spectrum comparison plots (for freq loss paper)

---

## Phase 10 — Training Scripts `v1.0.0-inference`

### 10.1 `scripts/train.py`
- Hydra main entry point
- `@hydra.main(config_path="configs", config_name="experiments/exp02_multitask")`
- Single-GPU and multi-GPU (torchrun) support

### 10.2 `scripts/evaluate.py`
- Loads checkpoint, runs `Evaluator` on test splits
- Produces LaTeX-ready tables

### 10.3 `scripts/run_ablation.py`
- Orchestrates all ablation variants from `exp05_ablation.yaml`
- Collects results into a unified comparison table

---

## Phase 11 — Experiments (Run After Training)

| Phase | Experiment | Git Tag |
|-------|-----------|---------|
| E1 | Baseline single-task | `v1.1.0-exp01-baseline` |
| E2 | Universal multi-task | `v1.2.0-exp02-multitask` |
| E3 | Adaptive step sweep | `v1.3.0-exp03-adaptive` |
| E4 | Frequency loss | `v1.4.0-exp04-freq` |
| E5 | Ablation table | `v1.5.0-exp05-ablation` |
| E6 | Robustness | `v1.6.0-exp06-robust` |
| E7 | Prompt conditioning | `v1.7.0-exp07-prompt` |

---

## Git Branching Strategy

```
main          ← stable, tagged releases only
dev           ← active development
feature/unet  ← UNet arch work
feature/losses ← loss function experiments
experiment/E2  ← experiment branches (short-lived)
```

**Convention:**
```bash
# Start new feature
git checkout -b feature/unet

# When ready to merge
git checkout dev && git merge feature/unet

# When phase complete
git checkout main && git merge dev
git tag -a v0.5.0-unet -m "Phase 4: UNet architecture complete"
```

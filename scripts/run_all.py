#!/usr/bin/env python3
"""
run_all.py — TaskCondDiff end-to-end pipeline (Python, single-GPU local).

SYNOPSIS
    One-shot launcher that:
      Phase 0  Environment / WandB / dataset preflight
      Phase 1  Multi-task v2 training            -> results/v2_multitask_fixed
                  (val_total monitor, stable LR, freq+perceptual loss,
                   PSNR every 2 epochs, auto-resume from latest.pt + wandb run-id)
      Phase 2  Per-task evaluation (DDIM=100)    -> results/v2_multitask_fixed/tables/
      Phase 3  Adaptive-step eval (50/200 DDIM)  -> results/v2_multitask_fixed/tables/
      Phase 4  Ablation fine-tunes (A/B/C/D)     -> results/v2_ablation/<variant>/
      Phase 5  Optional Phase A baselines        -> results/v2_baseline_<task>/
      Phase 6  Web UI launch (background)        -> http://127.0.0.1:5000

    Every phase is idempotent. If you re-run after a crash, training resumes
    from the rolling latest.pt and the same WandB run id.

EXAMPLES
    python run_all.py                                    # full pipeline
    python run_all.py --skip-ablation --skip-baselines   # main run + eval + UI only
    python run_all.py --start-phase 2                    # eval an existing checkpoint
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Third-party deps (install once: pip install tqdm colorama) ────────────────
try:
    from tqdm import tqdm
    from tqdm.auto import trange
except ImportError:
    print("[FATAL] tqdm not found. Run: pip install tqdm")
    sys.exit(1)

try:
    import colorama
    from colorama import Fore, Style
    colorama.init(autoreset=True)
    _COLOR = True
except ImportError:
    _COLOR = False
    class Fore:   CYAN = GREEN = YELLOW = RED = WHITE = ""
    class Style:  RESET_ALL = BRIGHT = ""

# ═══════════════════════════════════════════════════════════════════════════════
# Logging helpers (mirror W-Hdr / W-Info / W-Ok / W-Warn / W-Err)
# ═══════════════════════════════════════════════════════════════════════════════

def _ts() -> str:
    return datetime.now().strftime("%H:%M:%S")

def w_hdr(msg: str) -> None:
    bar = "=" * 64
    print(f"\n{Fore.CYAN}{bar}")
    print(f"  {Style.BRIGHT}{Fore.WHITE}{msg}")
    print(f"{Fore.CYAN}{bar}{Style.RESET_ALL}")

def w_info(msg: str) -> None:
    print(f"{Fore.CYAN}[{_ts()}] {msg}{Style.RESET_ALL}")

def w_ok(msg: str) -> None:
    print(f"{Fore.GREEN}[{_ts()}] [OK]   {msg}{Style.RESET_ALL}")

def w_warn(msg: str) -> None:
    print(f"{Fore.YELLOW}[{_ts()}] [WARN] {msg}{Style.RESET_ALL}")

def w_err(msg: str) -> None:
    print(f"{Fore.RED}[{_ts()}] [ERR]  {msg}{Style.RESET_ALL}")

# ═══════════════════════════════════════════════════════════════════════════════
# Argument parsing  (mirrors PowerShell param block)
# ═══════════════════════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--batch-size",        type=int,   default=12)
    p.add_argument("--accum-steps",       type=int,   default=2)
    p.add_argument("--patience",          type=int,   default=100)
    p.add_argument("--epochs",            type=int,   default=0,
                   help="0 = use config (1000 with early-stop)")
    p.add_argument("--ablation-epochs",   type=int,   default=30,
                   help="Short fine-tune budget per ablation variant")
    p.add_argument("--baseline-epochs",   type=int,   default=50)
    p.add_argument("--ddim-steps",        type=int,   default=200)
    p.add_argument("--nproc",             type=int,   default=1,
                   help="Number of GPUs for distributed training")
    p.add_argument("--start-phase",       type=int,   default=0)
    p.add_argument("--end-phase",         type=int,   default=6)
    p.add_argument("--skip-ablation",     action="store_true")
    p.add_argument("--skip-baselines",    action="store_true")
    p.add_argument("--skip-webui",        action="store_true")
    p.add_argument("--skip-dataset-preflight", action="store_true")
    p.add_argument("--no-torch-compile",  action="store_true")
    p.add_argument("--webui-port",        type=str,   default="5000")
    p.add_argument("--process-priority",
                   choices=["normal", "abovenormal", "high"],
                   default="abovenormal")
    return p.parse_args()

# ═══════════════════════════════════════════════════════════════════════════════
# Paths
# ═══════════════════════════════════════════════════════════════════════════════

SCRIPT_PATH   = Path(__file__).resolve()
# run_all.py lives in  <project>/scripts/  → parent.parent = project root
PROJECT_ROOT  = SCRIPT_PATH.parent.parent
RESULTS_DIR   = PROJECT_ROOT / "results"
DATASETS_DIR  = PROJECT_ROOT / "datasets"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Python-executable resolution  (mirrors $PythonCandidates in ps1)
# ═══════════════════════════════════════════════════════════════════════════════

def _resolve_python() -> str:
    home = Path.home()
    candidates = [
        home / ".conda/envs/aip_diffusion/python.exe",
        home / ".conda/envs/aip_diffusin/python.exe",
        home / "miniconda3/envs/aip_diffusion/python.exe",
        home / "miniconda3/envs/aip_diffusin/python.exe",
        home / "anaconda3/envs/aip_diffusion/python.exe",
        home / "anaconda3/envs/aip_diffusin/python.exe",
        # Linux/Mac conda paths
        home / "miniconda3/envs/aip_diffusion/bin/python",
        home / "miniconda3/envs/aip_diffusin/bin/python",
        home / "anaconda3/envs/aip_diffusion/bin/python",
        home / "anaconda3/envs/aip_diffusin/bin/python",
    ]
    for c in candidates:
        if c.exists():
            return str(c)
    # Fall back to whatever python is on PATH
    py = shutil.which("python") or shutil.which("python3")
    if py:
        return py
    return ""

# ═══════════════════════════════════════════════════════════════════════════════
# Environment setup
# ═══════════════════════════════════════════════════════════════════════════════

def setup_env(args: argparse.Namespace, python: str) -> None:
    """Set all runtime environment variables (mirrors the ps1 env block)."""
    os.environ["PYTHONIOENCODING"]        = "utf-8"
    os.environ["PYTHONUTF8"]             = "1"
    os.environ["PYTHONFAULTHANDLER"]     = "1"
    os.environ["PYTHONUNBUFFERED"]       = "1"
    os.environ["TASKCOND_FORCE_PROGRESS"]= "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["OMP_NUM_THREADS"]        = "1"
    os.environ["FORCE_COLOR"]            = "1"
    os.environ["TERM"]                   = "xterm-256color"

    # Short temp for torch.compile / triton
    tmp_dir = Path("C:/tmp/torchinductor") if sys.platform == "win32" \
              else Path("/tmp/torchinductor")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMP"]              = str(tmp_dir)
    os.environ["TEMP"]             = str(tmp_dir)
    os.environ["TRITON_CACHE_DIR"] = str(tmp_dir)

    # WandB: try .env file if key not in environment
    wandb_key = os.environ.get("WANDB_API_KEY", "")
    if not wandb_key or wandb_key == "your_wandb_api_key_here":
        env_file = PROJECT_ROOT / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                m = re.match(r'^\s*WANDB_API_KEY\s*=\s*["\']?([^"\'\\r\\n]+)["\']?\s*$', line)
                if m:
                    wandb_key = m.group(1).strip().strip('"').strip("'")
                    break

    if wandb_key and len(wandb_key) >= 40:
        os.environ["WANDB_API_KEY"] = wandb_key
        os.environ["WANDB_KEY"]     = wandb_key
        os.environ["WANDB_RESUME"]  = "allow"
        w_ok("WandB key loaded (resume=allow)")
    else:
        w_warn("WandB key missing/invalid (<40 chars). WandB will run in offline mode only if WANDB_MODE=offline.")

    # Process priority (Windows only; no-op on Linux/Mac)
    if sys.platform == "win32":
        try:
            import ctypes
            priority_map = {
                "normal":      0x00000020,
                "abovenormal": 0x00008000,
                "high":        0x00000080,
            }
            flag = priority_map.get(args.process_priority.lower(), 0x00008000)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            ctypes.windll.kernel32.SetPriorityClass(handle, flag)
            w_info(f"Process priority: {args.process_priority}")
        except Exception as exc:
            w_warn(f"Could not set priority to {args.process_priority}: {exc}")

# ═══════════════════════════════════════════════════════════════════════════════
# Train / run helpers
# ═══════════════════════════════════════════════════════════════════════════════

def build_train_args(
    python: str,
    config: str,
    out_dir: str,
    batch_size: int,
    accum_steps: int,
    patience: int,
    torch_compile: str,
    epochs: int = 0,
    resume_ckpt: str = "",
    nproc: int = 1,
    extra_overrides: list[str] | None = None,
) -> list[str]:
    """Build the full argv list for scripts/train.py (mirrors New-TrainArgs)."""
    if nproc > 1:
        cmd = [
            python, "-m", "torch.distributed.run",
            f"--nproc_per_node={nproc}",
            "--master_port=29500",
        ]
    else:
        cmd = [python]

    cmd += [
        "scripts/train.py",
        "--config", config,
        "--override", f"output_dir={out_dir}",
        "--override", f"training.batch_size={batch_size}",
        "--override", f"dataset.dataloader.batch_size={batch_size}",
        "--override", f"training.accumulation_steps={accum_steps}",
        "--override", f"training.early_stopping.patience={patience}",
        "--override",  "training.checkpoint.monitor=val_total",
        "--override",  "training.checkpoint.mode=min",
        "--override",  "training.early_stopping.monitor=val_total",
        "--override",  "training.early_stopping.mode=min",
        "--override",  "training.logging.psnr_eval_every=2",
        "--override", f"training.performance.torch_compile.enabled={torch_compile}",
    ]
    if epochs > 0:
        cmd += ["--override", f"training.epochs={epochs}"]
    if resume_ckpt and Path(resume_ckpt).exists():
        cmd += ["--resume", resume_ckpt.replace("\\", "/")]
    if extra_overrides:
        for ov in extra_overrides:
            cmd += ["--override", ov]
    return cmd


def auto_resume_path(out_dir: str | Path) -> str:
    """Return latest.pt > best.pt if either exists, else empty string."""
    base = Path(out_dir) / "checkpoints"
    for name in ("latest.pt", "best.pt"):
        p = base / name
        if p.exists():
            return str(p)
    return ""


def run_command(cmd: list[str], log_file: Path | None = None) -> int:
    """
    Run a subprocess, tee stdout+stderr to the terminal in real time,
    and optionally mirror output to a log file.
    Returns the exit code.
    """
    w_info("CMD: " + " ".join(str(c) for c in cmd))
    log_fh = open(log_file, "w", encoding="utf-8", errors="replace") if log_file else None
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=str(PROJECT_ROOT),
            env=os.environ.copy(),
        )
        for line in proc.stdout:  # type: ignore[union-attr]
            sys.stdout.write(line)
            sys.stdout.flush()
            if log_fh:
                log_fh.write(line)
        proc.wait()
        return proc.returncode
    finally:
        if log_fh:
            log_fh.close()


def run_eval(
    python: str,
    config: str,
    checkpoint: str,
    output_dir: str,
    ddim_steps: int,
    log_file: Path | None = None,
) -> int:
    cmd = [
        python, "scripts/evaluate.py",
        "--config", config,
        "--checkpoint", checkpoint.replace("\\", "/"),
        "--sampling_method", "ddim",
        "--sampling_steps", str(ddim_steps),
        "--output_dir", output_dir.replace("\\", "/"),
    ]
    return run_command(cmd, log_file)


# ═══════════════════════════════════════════════════════════════════════════════
# Phase progress tracker (wraps tqdm)
# ═══════════════════════════════════════════════════════════════════════════════

class PipelineProgress:
    """Top-level tqdm bar tracking completed phases."""

    def __init__(self, phases: list[str]) -> None:
        self.phases = phases
        self.total  = len(phases)
        self._bar   = tqdm(
            total=self.total,
            desc="Pipeline",
            unit="phase",
            ncols=80,
            colour="cyan",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} phases [{elapsed}<{remaining}]",
        )

    def start_phase(self, name: str) -> None:
        self._bar.set_description(f"▶ {name}")

    def complete_phase(self, name: str) -> None:
        self._bar.update(1)
        self._bar.set_description(f"✓ {name}")

    def close(self) -> None:
        self._bar.close()


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 0 — Environment + WandB + Dataset preflight
# ═══════════════════════════════════════════════════════════════════════════════

def phase0(args: argparse.Namespace, prog: PipelineProgress) -> str:
    w_hdr("PHASE 0  Environment + WandB + Dataset preflight")
    prog.start_phase("Phase 0 – Environment")

    python = _resolve_python()
    if not python:
        w_err("Python not found. Activate aip_diffusion and retry.")
        sys.exit(1)
    w_info(f"Python: {python}")

    # Verify PyTorch + CUDA
    check_torch = subprocess.run(
        [python, "-c",
         "import torch; print('PyTorch', torch.__version__, "
         "'| CUDA', torch.cuda.is_available(), "
         "'| GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')"],
        capture_output=True, text=True,
    )
    if check_torch.returncode != 0:
        w_err("PyTorch import failed.")
        sys.exit(1)
    print(check_torch.stdout.strip())

    cuda_ok = subprocess.run(
        [python, "-c",
         "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 2)"],
        capture_output=True,
    )
    if cuda_ok.returncode != 0:
        w_err("No CUDA GPU detected. Aborting.")
        sys.exit(1)
    w_ok("GPU OK")

    setup_env(args, python)

    # Dataset preflight
    if not args.skip_dataset_preflight:
        preflight = PROJECT_ROOT / "scripts" / "check_datasets.py"
        if preflight.exists():
            w_info("Running dataset preflight...")
            ret = run_command([python, str(preflight)])
            if ret != 0:
                w_warn("Dataset preflight had warnings (continuing).")
            else:
                w_ok("Dataset preflight passed.")

    w_ok("Phase 0 complete")
    prog.complete_phase("Phase 0 – Environment")
    return python


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 1 — Multi-task v2 training
# ═══════════════════════════════════════════════════════════════════════════════

def phase1(args: argparse.Namespace, python: str, prog: PipelineProgress) -> None:
    w_hdr("PHASE 1  Multi-task v2 training (results/v2_multitask_fixed)")
    prog.start_phase("Phase 1 – Multi-task training")

    v2_out    = RESULTS_DIR / "v2_multitask_fixed"
    torch_compile = "false" if args.no_torch_compile else "true"
    resume    = auto_resume_path(v2_out)
    if resume:
        w_warn(f"Auto-resuming from {resume}")

    cmd = build_train_args(
        python       = python,
        config       = "configs/experiments/multitask_v2.yaml",
        out_dir      = str(v2_out).replace("\\", "/"),
        batch_size   = args.batch_size,
        accum_steps  = args.accum_steps,
        patience     = args.patience,
        torch_compile= torch_compile,
        epochs       = args.epochs,
        resume_ckpt  = resume,
        nproc        = args.nproc,
    )
    log_file = RESULTS_DIR / f"v2_train_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    with tqdm(total=1, desc="Phase 1 – training", unit="run",
              bar_format="{l_bar}{bar}| {elapsed}", colour="blue") as bar:
        exit_code = run_command(cmd, log_file)
        bar.update(1)

    if exit_code != 0:
        w_err(f"Phase 1 train.py exit {exit_code}. Log: {log_file}")
        sys.exit(exit_code)

    best = v2_out / "checkpoints" / "best.pt"
    w_ok(f"Phase 1 complete. Best ckpt: {best}")
    prog.complete_phase("Phase 1 – Multi-task training")


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 2 — Evaluation @ DDIM=100
# ═══════════════════════════════════════════════════════════════════════════════

def phase2(args: argparse.Namespace, python: str, prog: PipelineProgress) -> None:
    w_hdr(f"PHASE 2  Evaluate v2 on test sets (DDIM={args.ddim_steps})")
    prog.start_phase("Phase 2 – Evaluation")

    v2_out = RESULTS_DIR / "v2_multitask_fixed"
    best   = v2_out / "checkpoints" / "best.pt"

    if not best.exists():
        w_err(f"Best checkpoint missing: {best}. Skipping eval.")
    else:
        with tqdm(total=1, desc="Phase 2 – evaluate", unit="run",
                  bar_format="{l_bar}{bar}| {elapsed}", colour="blue") as bar:
            ret = run_eval(
                python      = python,
                config      = "configs/experiments/multitask_v2.yaml",
                checkpoint  = str(best),
                output_dir  = str(v2_out),
                ddim_steps  = args.ddim_steps,
            )
            bar.update(1)

        if ret != 0:
            w_warn(f"Evaluate exit {ret}")
        else:
            w_ok("Phase 2 complete.")

    prog.complete_phase("Phase 2 – Evaluation")


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 3 — Adaptive-step eval (DDIM 50 / 200)
# ═══════════════════════════════════════════════════════════════════════════════

def phase3(args: argparse.Namespace, python: str, prog: PipelineProgress) -> None:
    w_hdr("PHASE 3  Sampling-step ablation (DDIM 50 / 200) – proposal exp03")
    prog.start_phase("Phase 3 – Sampling-step ablation")

    v2_out = RESULTS_DIR / "v2_multitask_fixed"
    best   = v2_out / "checkpoints" / "best.pt"

    if not best.exists():
        w_warn("No best.pt; skipping Phase 3.")
    else:
        sampling_steps = [50, 200]
        for s in tqdm(sampling_steps, desc="Phase 3 – DDIM steps", unit="step",
                      bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}]",
                      colour="magenta"):
            out_dir = v2_out / f"eval_ddim{s}"
            out_dir.mkdir(parents=True, exist_ok=True)
            tqdm.write(f"  [{_ts()}] Running DDIM={s} -> {out_dir}")
            ret = run_eval(
                python     = python,
                config     = "configs/experiments/multitask_v2.yaml",
                checkpoint = str(best),
                output_dir = str(out_dir),
                ddim_steps = s,
            )
            if ret != 0:
                tqdm.write(f"  [{_ts()}] [WARN] DDIM={s} eval failed (continuing)")
            else:
                tqdm.write(f"  [{_ts()}] [OK]   DDIM={s} done -> {out_dir}")

    w_ok("Phase 3 complete.")
    prog.complete_phase("Phase 3 – Sampling-step ablation")


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 4 — Ablation fine-tunes (A/B/C/D)
# ═══════════════════════════════════════════════════════════════════════════════

ABLATION_VARIANTS = [
    dict(id="A_baseline",   cond="false", freq="false", freq_w="0.0", perc="false"),
    dict(id="B_task_embed", cond="true",  freq="false", freq_w="0.0", perc="false"),
    dict(id="C_freq_loss",  cond="true",  freq="true",  freq_w="0.1", perc="false"),
    dict(id="D_full",       cond="true",  freq="true",  freq_w="0.1", perc="true"),
]


def phase4(args: argparse.Namespace, python: str, prog: PipelineProgress) -> None:
    w_hdr(f"PHASE 4  Ablation fine-tunes (proposal exp05 – {args.ablation_epochs}-epoch runs)")
    prog.start_phase("Phase 4 – Ablation variants")

    abl_root = RESULTS_DIR / "v2_ablation"
    abl_root.mkdir(parents=True, exist_ok=True)
    torch_compile = "false" if args.no_torch_compile else "true"

    variant_bar = tqdm(
        ABLATION_VARIANTS,
        desc="Phase 4 – variants",
        unit="variant",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        colour="yellow",
    )
    for v in variant_bar:
        v_id  = v["id"]
        v_out = abl_root / v_id
        variant_bar.set_postfix_str(v_id)
        tqdm.write(f"\n{Fore.CYAN}[{_ts()}] Ablation variant {v_id} -> {v_out}{Style.RESET_ALL}")

        resume = auto_resume_path(v_out)
        if resume:
            tqdm.write(f"  [{_ts()}] Auto-resuming from {resume}")

        extra = [
            f"model.task_conditioning.enabled={v['cond']}",
            f"loss.frequency.enabled={v['freq']}",
            f"loss.frequency.weight={v['freq_w']}",
            f"loss.perceptual.enabled={v['perc']}",
        ]
        cmd = build_train_args(
            python        = python,
            config        = "configs/experiments/multitask_base.yaml",
            out_dir       = str(v_out).replace("\\", "/"),
            batch_size    = args.batch_size,
            accum_steps   = args.accum_steps,
            patience      = args.patience,
            torch_compile = torch_compile,
            epochs        = args.ablation_epochs,
            resume_ckpt   = resume,
            nproc         = args.nproc,
            extra_overrides=extra,
        )
        log_file = abl_root / f"{v_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        exit_code = run_command(cmd, log_file)

        if exit_code != 0:
            tqdm.write(f"  [{_ts()}] [WARN] {v_id} failed (exit {exit_code}). Continuing.")
            continue

        # Evaluate this variant
        v_best = v_out / "checkpoints" / "best.pt"
        if v_best.exists():
            tqdm.write(f"  [{_ts()}] Evaluating {v_id}...")
            run_eval(
                python     = python,
                config     = "configs/experiments/multitask_base.yaml",
                checkpoint = str(v_best),
                output_dir = str(v_out),
                ddim_steps = args.ddim_steps,
            )
        tqdm.write(f"  [{_ts()}] [OK]   {v_id} done.")

    w_ok("Phase 4 complete.")
    prog.complete_phase("Phase 4 – Ablation variants")


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 5 — Single-task baselines
# ═══════════════════════════════════════════════════════════════════════════════

BASELINE_CONFIGS = [
    dict(task="denoise",  cfg="configs/experiments/baseline_denoise.yaml"),
    dict(task="deblur",   cfg="configs/experiments/baseline_deblur.yaml"),
    dict(task="superres", cfg="configs/experiments/baseline_superres.yaml"),
    dict(task="lowlight", cfg="configs/experiments/baseline_lowlight.yaml"),
]


def phase5(args: argparse.Namespace, python: str, prog: PipelineProgress) -> None:
    w_hdr(f"PHASE 5  Single-task baselines (proposal exp01) – {args.baseline_epochs} ep each")
    prog.start_phase("Phase 5 – Single-task baselines")

    torch_compile = "false" if args.no_torch_compile else "true"

    baseline_bar = tqdm(
        BASELINE_CONFIGS,
        desc="Phase 5 – baselines",
        unit="task",
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        colour="green",
    )
    for b in baseline_bar:
        task  = b["task"]
        cfg   = b["cfg"]
        b_out = RESULTS_DIR / f"v2_baseline_{task}"
        baseline_bar.set_postfix_str(task)
        tqdm.write(f"\n{Fore.CYAN}[{_ts()}] Baseline {task} -> {b_out}{Style.RESET_ALL}")

        resume = auto_resume_path(b_out)
        if resume:
            tqdm.write(f"  [{_ts()}] Auto-resuming from {resume}")

        cmd = build_train_args(
            python        = python,
            config        = cfg,
            out_dir       = str(b_out).replace("\\", "/"),
            batch_size    = args.batch_size,
            accum_steps   = args.accum_steps,
            patience      = args.patience,
            torch_compile = torch_compile,
            epochs        = args.baseline_epochs,
            resume_ckpt   = resume,
            nproc         = args.nproc,
        )
        log_file = RESULTS_DIR / f"v2_baseline_{task}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        exit_code = run_command(cmd, log_file)

        if exit_code != 0:
            tqdm.write(f"  [{_ts()}] [WARN] Baseline {task} failed (exit {exit_code}). Continuing.")
            continue

        b_best = b_out / "checkpoints" / "best.pt"
        if b_best.exists():
            tqdm.write(f"  [{_ts()}] Evaluating baseline {task}...")
            run_eval(
                python     = python,
                config     = cfg,
                checkpoint = str(b_best),
                output_dir = str(b_out),
                ddim_steps = args.ddim_steps,
            )
        tqdm.write(f"  [{_ts()}] [OK]   Baseline {task} done.")

    w_ok("Phase 5 complete.")
    prog.complete_phase("Phase 5 – Single-task baselines")


# ═══════════════════════════════════════════════════════════════════════════════
# Phase 6 — Web UI (background process)
# ═══════════════════════════════════════════════════════════════════════════════

def phase6(args: argparse.Namespace, python: str, prog: PipelineProgress) -> None:
    w_hdr("PHASE 6  Web UI")
    prog.start_phase("Phase 6 – Web UI launch")

    v2_best = RESULTS_DIR / "v2_multitask_fixed" / "checkpoints" / "best.pt"
    os.environ["TASKCOND_CHECKPOINT"] = str(v2_best).replace("\\", "/")
    os.environ["TASKCOND_CONFIG"]     = "configs/experiments/multitask_v2.yaml"

    ui_log     = RESULTS_DIR / f"web_ui_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    ui_log_err = ui_log.with_suffix(".err.log")

    w_info(f"Launching Web UI on http://127.0.0.1:{args.webui_port}  (log: {ui_log})")

    ui_proc = subprocess.Popen(
        [python, "web_ui/app.py", "--port", args.webui_port],
        stdout=open(ui_log, "w", encoding="utf-8"),
        stderr=open(ui_log_err, "w", encoding="utf-8"),
        cwd=str(PROJECT_ROOT),
        env=os.environ.copy(),
    )

    # Write PID file
    pid_file = RESULTS_DIR / "web_ui.pid"
    pid_file.write_text(str(ui_proc.pid), encoding="ascii")

    w_ok(f"Web UI PID: {ui_proc.pid}  -> http://127.0.0.1:{args.webui_port}")
    prog.complete_phase("Phase 6 – Web UI launch")


# ═══════════════════════════════════════════════════════════════════════════════
# Planned-phases calculator (mirrors $PlannedPhases in ps1)
# ═══════════════════════════════════════════════════════════════════════════════

def planned_phases(args: argparse.Namespace) -> list[str]:
    phases = []
    sp, ep = args.start_phase, args.end_phase
    if sp <= 0:                                         phases.append("Phase 0")
    if sp <= 1 <= ep:                                   phases.append("Phase 1")
    if sp <= 2 <= ep:                                   phases.append("Phase 2")
    if sp <= 3 <= ep:                                   phases.append("Phase 3")
    if not args.skip_ablation   and sp <= 4 <= ep:      phases.append("Phase 4")
    if not args.skip_baselines  and sp <= 5 <= ep:      phases.append("Phase 5")
    if not args.skip_webui      and sp <= 6 <= ep:      phases.append("Phase 6")
    return phases


# ═══════════════════════════════════════════════════════════════════════════════
# Summary banner
# ═══════════════════════════════════════════════════════════════════════════════

def print_summary() -> None:
    v2_out = RESULTS_DIR / "v2_multitask_fixed"
    w_hdr("All requested phases complete")
    w_info("Outputs:")
    w_info(f"  Main run    : {v2_out}")
    w_info(f"  Eval CSV    : {v2_out / 'tables' / 'evaluation_results.csv'}")
    w_info(f"  Ablations   : {RESULTS_DIR / 'v2_ablation' / '<variant>'}")
    w_info(f"  Baselines   : {RESULTS_DIR / 'v2_baseline_<task>'}")
    w_info(f"  WandB run id: {v2_out / 'logs' / 'wandb_run_id.txt'}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    args   = parse_args()
    phases = planned_phases(args)

    if not phases:
        w_warn("No phases selected. Check --start-phase / --end-phase flags.")
        sys.exit(0)

    prog   = PipelineProgress(phases)
    python = ""  # resolved in phase0 or below

    try:
        # ── Phase 0 ────────────────────────────────────────────────────────────
        if args.start_phase <= 0:
            python = phase0(args, prog)
        else:
            # When skipping Phase 0, still resolve python so later phases work
            python = _resolve_python()
            if not python:
                w_err("Python not on PATH; cannot skip Phase 0.")
                sys.exit(1)
            w_info(f"Skipping Phase 0; using Python: {python}")
            setup_env(args, python)   # still set runtime env vars

        # ── Phase 1 ────────────────────────────────────────────────────────────
        if args.start_phase <= 1 <= args.end_phase:
            phase1(args, python, prog)

        # ── Phase 2 ────────────────────────────────────────────────────────────
        if args.start_phase <= 2 <= args.end_phase:
            phase2(args, python, prog)

        # ── Phase 3 ────────────────────────────────────────────────────────────
        if args.start_phase <= 3 <= args.end_phase:
            phase3(args, python, prog)

        # ── Phase 4 (ablation) ─────────────────────────────────────────────────
        if not args.skip_ablation and args.start_phase <= 4 <= args.end_phase:
            phase4(args, python, prog)

        # ── Phase 5 (baselines) ────────────────────────────────────────────────
        if not args.skip_baselines and args.start_phase <= 5 <= args.end_phase:
            phase5(args, python, prog)

        # ── Phase 6 (Web UI) ───────────────────────────────────────────────────
        if not args.skip_webui and args.start_phase <= 6 <= args.end_phase:
            phase6(args, python, prog)

        print_summary()

    finally:
        prog.close()


if __name__ == "__main__":
    main()

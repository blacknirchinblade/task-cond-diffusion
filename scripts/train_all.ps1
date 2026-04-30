<#
.SYNOPSIS
    TaskCondDiff local training pipeline (PowerShell, local GPU only).

.DESCRIPTION
    Sequentially trains stages 1..5 with fixed defaults:
      - batch size = 12
      - early-stopping patience = 7
    No auto-batch probing, no Slurm/Mahamati-specific logic.

.EXAMPLE
    .\scripts\train_all.ps1
    .\scripts\train_all.ps1 -StartFrom 1 -EndAt 1 -Epochs 1
    .\scripts\train_all.ps1 -BatchSize 12 -Patience 7 -TorchCompile false
#>

param(
    [int]$StartFrom = 1,
    [int]$EndAt = 5,
    [int]$BatchSize = 12,
    [int]$AccumSteps = 2,
    [int]$Patience = 7,
    [int]$Epochs = 0, # 0 => use config default
    [string]$DatasetsBaseDir = "",
    [int]$NProc = 1,
    [ValidateSet("Normal", "AboveNormal", "High")]
    [string]$ProcessPriority = "AboveNormal",
    [ValidateSet("true", "false")]
    [string]$TorchCompile = "true",
    [ValidateSet("true", "false")]
    [string]$GradientCheckpointing = "true",
    [switch]$SkipStageResume,
    [switch]$SkipDatasetPreflight,
    [bool]$ContinueOnFailure = $false
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

# -- Colors / logging --
$C_INFO = "Cyan"; $C_OK = "Green"; $C_WARN = "Yellow"; $C_ERR = "Red"
$C_HEADER = "White"; $C_DIM = "DarkGray"
function W-Info  { param($m) Write-Host "[$(Get-Date -Format 'HH:mm:ss')] $m" -ForegroundColor $C_INFO }
function W-Ok    { param($m) Write-Host "[$(Get-Date -Format 'HH:mm:ss')] [OK] $m" -ForegroundColor $C_OK }
function W-Warn  { param($m) Write-Host "[$(Get-Date -Format 'HH:mm:ss')] [WARN] $m" -ForegroundColor $C_WARN }
function W-Err   { param($m) Write-Host "[$(Get-Date -Format 'HH:mm:ss')] [ERR] $m" -ForegroundColor $C_ERR }
function W-Hr    { Write-Host "======================================================================" -ForegroundColor $C_INFO }

# -- Validation --
if ($StartFrom -lt 1 -or $StartFrom -gt 5) { W-Err "StartFrom must be between 1 and 5."; exit 1 }
if ($EndAt -lt 1 -or $EndAt -gt 5) { W-Err "EndAt must be between 1 and 5."; exit 1 }
if ($EndAt -lt $StartFrom) { W-Err "EndAt cannot be less than StartFrom."; exit 1 }
if ($BatchSize -le 0) { W-Err "BatchSize must be > 0."; exit 1 }
if ($AccumSteps -le 0) { W-Err "AccumSteps must be > 0."; exit 1 }
if ($Patience -le 0) { W-Err "Patience must be > 0."; exit 1 }
if ($Epochs -lt 0) { W-Err "Epochs must be 0 or > 0."; exit 1 }
if ($NProc -le 0) { W-Err "NProc must be > 0."; exit 1 }

# -- Project setup --
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot

$ResultsDir = Join-Path $ProjectRoot "results"
$DatasetsDir = if ($DatasetsBaseDir) { $DatasetsBaseDir } else { Join-Path $ProjectRoot "datasets" }
$DatasetsDirUnix = ($DatasetsDir -replace '\\', '/')

# -- Python resolution (prefer user conda envs) --
$PythonCandidates = @(
    (Join-Path $env:USERPROFILE ".conda\envs\aip_diffusin\python.exe"),
    (Join-Path $env:USERPROFILE ".conda\envs\aip_diffusion\python.exe"),
    (Join-Path $env:USERPROFILE "miniconda3\envs\aip_diffusin\python.exe"),
    (Join-Path $env:USERPROFILE "miniconda3\envs\aip_diffusion\python.exe"),
    (Join-Path $env:USERPROFILE "anaconda3\envs\aip_diffusin\python.exe"),
    (Join-Path $env:USERPROFILE "anaconda3\envs\aip_diffusion\python.exe")
)

$Python = $null
foreach ($p in $PythonCandidates) {
    if (Test-Path $p) { $Python = $p; break }
}
if (-not $Python) {
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $Python = $cmd.Source }
}
if (-not $Python) {
    W-Err "Python not found. Activate your conda env (aip_diffusin) and retry."
    exit 1
}

W-Info "Python: $Python"
& $Python -c "import torch; gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'; print('PyTorch {} | CUDA={} | GPU={}'.format(torch.__version__, torch.cuda.is_available(), gpu))" 2>$null
if ($LASTEXITCODE -ne 0) {
    W-Err "PyTorch import failed. Activate env 'aip_diffusin' and retry."
    exit 1
}
& $Python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 2)" 2>$null
if ($LASTEXITCODE -ne 0) {
    W-Err "CUDA GPU not detected. This launcher is GPU-only; check CUDA driver/env and retry."
    exit 1
}
W-Ok "Environment ready"

# Keep process above normal priority for long, uninterrupted GPU runs.
try {
    $proc = Get-Process -Id $PID -ErrorAction Stop
    if ($proc.PriorityClass.ToString() -ne $ProcessPriority) {
        $proc.PriorityClass = $ProcessPriority
    }
    W-Info "Process priority: $($proc.PriorityClass)"
} catch {
    W-Warn "Unable to set process priority to '$ProcessPriority'. Continuing with current priority."
}

# Drop obviously invalid WandB keys to avoid noisy runtime warnings.
$WandbKey = $env:WANDB_API_KEY
if (-not $WandbKey) { $WandbKey = $env:WANDB_KEY }
if (-not $WandbKey) { $WandbKey = $env:WANDB_APIKEY }

# Load WandB key from .env file if not in environment
if (-not $WandbKey -or $WandbKey -eq "your_wandb_api_key_here") {
    $envFile = Join-Path $ProjectRoot ".env"
    if (Test-Path $envFile) {
        W-Info "Loading WandB key from .env file..."
        Get-Content $envFile | ForEach-Object {
            if ($_ -match '^\s*WANDB_API_KEY\s*=\s*"?([^"\r\n]+)"?\s*$') {
                $WandbKey = $matches[1].Trim()
                $env:WANDB_API_KEY = $WandbKey
                $env:WANDB_KEY = $WandbKey
            }
            if ($_ -match '^\s*WANDB_RESUME\s*=\s*"?([^"\r\n]+)"?\s*$') {
                $env:WANDB_RESUME = $matches[1].Trim()
            }
        }
    }
}

if ($WandbKey) {
    $SanitizedWandbKey = $WandbKey.Trim().Trim('"').Trim("'")
    if ($SanitizedWandbKey.Length -lt 40) {
        W-Warn "Ignoring invalid WANDB API key (<40 chars) to avoid startup warning noise."
        Remove-Item Env:WANDB_API_KEY -ErrorAction SilentlyContinue
        Remove-Item Env:WANDB_KEY -ErrorAction SilentlyContinue
        Remove-Item Env:WANDB_APIKEY -ErrorAction SilentlyContinue
    } else {
        W-Ok "WandB API key loaded (length: $($SanitizedWandbKey.Length))"
        $env:WANDB_API_KEY = $SanitizedWandbKey
        $env:WANDB_KEY = $SanitizedWandbKey
        # Enable auto-resume for WandB
        $env:WANDB_RESUME = "allow"
    }
}

# Optional compile dependency hints
if ($TorchCompile -eq "true") {
    $hasGcc = $null -ne (Get-Command gcc -ErrorAction SilentlyContinue)
    $hasCl = $null -ne (Get-Command cl.exe -ErrorAction SilentlyContinue)
    if (-not $hasGcc -and -not $hasCl) {
        W-Warn "TorchCompile=true but no gcc/cl.exe found. Install build tools for triton/inductor."
    }
    & $Python -c "import triton" 2>$null
    if ($LASTEXITCODE -ne 0) {
        W-Warn "Triton not found in env. Install with: pip install triton-windows"
    }
}

# -- Runtime environment vars --
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$env:PYTHONFAULTHANDLER = "1"
$env:PYTHONUNBUFFERED = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS = "1"
$env:FORCE_COLOR = "1"
$env:TERM = "xterm-256color"

# Set short temp paths for torch.compile on Windows
$env:TMP = "C:\tmp\torchinductor"
$env:TEMP = "C:\tmp\torchinductor"
$env:TRITON_CACHE_DIR = "C:\tmp\torchinductor"
New-Item -ItemType Directory -Force -Path $env:TMP | Out-Null

# Try to use MSVC compiler if available
$vsPaths = @(
    "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC",
    "C:\Program Files\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC",
    "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC",
    "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC"
)
foreach ($vsPath in $vsPaths) {
    if (Test-Path $vsPath) {
        $clDir = Get-ChildItem $vsPath -Directory | Sort-Object Name -Descending | Select-Object -First 1
        if ($clDir) {
            $clExe = Join-Path $clDir.FullName "bin\Hostx64\x64\cl.exe"
            if (Test-Path $clExe) {
                $env:CC = $clExe
                $env:Path = (Split-Path $clExe) + ";" + $env:Path
                Write-Host "Using MSVC compiler: $($clExe)" -ForegroundColor Cyan
                break
            }
        }
    }
}

# -- Dataset preflight --
function Resolve-SiddValRoot {
    param([string]$Root)
    $preferred = Join-Path $Root "denoise/SIDD/val_clean"
    $fallback = Join-Path $Root "denoise/SIDD/val/clean"
    if (Test-Path $preferred) { return ($preferred -replace '\\', '/') }
    if (Test-Path $fallback) { return ($fallback -replace '\\', '/') }
    return ($preferred -replace '\\', '/')
}

if (-not $SkipDatasetPreflight) {
    if (Test-Path (Join-Path $DatasetsDir "denoise/SIDD")) {
        W-Info "Checking SIDD links..."
        & $Python scripts/repair_sidd_links.py
        $SiddRepairExit = $LASTEXITCODE
        if ($SiddRepairExit -eq 0) {
            W-Ok "SIDD link check complete."
        } elseif ($SiddRepairExit -eq 2) {
            W-Warn "SIDD link check reported unresolved entries. Fallback path handling will be used."
        } else {
            W-Warn "SIDD link check returned exit $SiddRepairExit. Continuing."
        }
    }

    if (Test-Path (Join-Path $ProjectRoot "scripts/check_datasets.py")) {
        W-Info "Running dataset preflight check..."
        & $Python scripts/check_datasets.py
        if ($LASTEXITCODE -ne 0) {
            W-Err "Dataset preflight failed. Fix missing critical datasets and retry."
            exit 1
        }
        W-Ok "Dataset preflight passed."
    }
} else {
    W-Warn "Skipping dataset preflight."
}

# -- Header --
W-Hr
Write-Host "  TaskCondDiff Local Training Pipeline (PowerShell)" -ForegroundColor $C_HEADER
Write-Host "  GPUs           : $NProc" -ForegroundColor $C_INFO
Write-Host "  Results        : $ResultsDir" -ForegroundColor $C_INFO
Write-Host "  Batch / Accum  : $BatchSize / $AccumSteps" -ForegroundColor $C_INFO
Write-Host "  Patience       : $Patience" -ForegroundColor $C_INFO
Write-Host "  TorchCompile   : $TorchCompile (max-autotune)" -ForegroundColor $C_INFO
Write-Host "  GradCheckpoint : $GradientCheckpointing" -ForegroundColor $C_INFO
Write-Host "  Priority       : $ProcessPriority" -ForegroundColor $C_INFO
Write-Host "  Start..End     : $StartFrom .. $EndAt" -ForegroundColor $C_INFO
W-Hr

$Stages = @(
    @{ Num = 1; Name = "baseline_denoise";  Config = "configs/experiments/baseline_denoise.yaml";  Label = "Baseline Denoise" },
    @{ Num = 2; Name = "baseline_deblur";   Config = "configs/experiments/baseline_deblur.yaml";   Label = "Baseline Deblur" },
    @{ Num = 3; Name = "baseline_superres"; Config = "configs/experiments/baseline_superres.yaml"; Label = "Baseline Super-Resolution" },
    @{ Num = 4; Name = "baseline_lowlight"; Config = "configs/experiments/baseline_lowlight.yaml"; Label = "Baseline Low-Light" },
    @{ Num = 5; Name = "multitask_base";    Config = "configs/experiments/multitask_base.yaml";    Label = "Multi-Task Unified Model" }
)

New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null
$OverallStart = Get-Date
$FailedStages = @()
$InteractiveConsole = (-not [Console]::IsOutputRedirected) -and (-not [Console]::IsErrorRedirected)
if ($InteractiveConsole) {
    W-Info "Console mode: live Rich progress (single updating bar)."
} else {
    W-Warn "Console output is redirected; falling back to captured output mode."
}

foreach ($S in $Stages) {
    if ($S.Num -lt $StartFrom) { W-Warn "Skipping Stage $($S.Num): $($S.Label)"; continue }
    if ($S.Num -gt $EndAt) { break }

    W-Hr
    W-Info "Stage $($S.Num)/5 -> $($S.Label)"
    W-Info "Config: $($S.Config)"

    $StageStart = Get-Date
    $OutDir = Join-Path $ResultsDir $S.Name
    $OutDirUnix = ($OutDir -replace '\\', '/')
    $LatestCkpt = Join-Path $OutDir "checkpoints/latest.pt"
    $LatestCkptUnix = ($LatestCkpt -replace '\\', '/')
    $Ckpt = Join-Path $OutDir "checkpoints/best.pt"
    $CkptUnix = ($Ckpt -replace '\\', '/')
    $LogFile = Join-Path $ResultsDir ("train_stage{0}_{1}.log" -f $S.Num, (Get-Date -Format "yyyyMMdd_HHmmss"))

    $StageArgs = @(
        "scripts/train.py",
        "--config", $S.Config,
        "--override", "output_dir=$OutDirUnix",
        "--override", "training.batch_size=$BatchSize",
        "--override", "dataset.dataloader.batch_size=$BatchSize",
        "--override", "training.accumulation_steps=$AccumSteps",
        "--override", "training.early_stopping.patience=$Patience",
        "--override", "training.performance.torch_compile.enabled=$TorchCompile",
        "--override", "model.gradient_checkpointing=$GradientCheckpointing"
    )

    if ($Epochs -gt 0) {
        $StageArgs += @("--override", "training.epochs=$Epochs")
    }

    if ($DatasetsBaseDir) {
        $SiddValRootUnix = Resolve-SiddValRoot -Root $DatasetsDir
        $StageArgs += @(
            "--override", "dataset.denoise.train_root=$DatasetsDirUnix/denoise/BSD400/train",
            "--override", "dataset.denoise.val_root=$SiddValRootUnix",
            "--override", "dataset.denoise.extra_roots=[$DatasetsDirUnix/superres/Flickr2K/train,$DatasetsDirUnix/superres/DIV2K/train,$DatasetsDirUnix/superres/OST/train,$DatasetsDirUnix/denoise/WED/images,$DatasetsDirUnix/denoise/CBSD500/train]",
            "--override", "dataset.deblur.root=$DatasetsDirUnix/deblur/GoPro",
            "--override", "dataset.deblur.extra_roots=[$DatasetsDirUnix/deblur/RealBlur-R/train,$DatasetsDirUnix/deblur/RealBlur-J/train,$DatasetsDirUnix/deblur/HIDE/train,$DatasetsDirUnix/deblur/RSBlur/train]",
            "--override", "dataset.superres.train_root=$DatasetsDirUnix/superres/DIV2K/train",
            "--override", "dataset.superres.val_root=$DatasetsDirUnix/superres/DIV2K/val",
            "--override", "dataset.superres.extra_roots=[$DatasetsDirUnix/superres/Flickr2K/train,$DatasetsDirUnix/superres/OST/train]",
            "--override", "dataset.lowlight.root=$DatasetsDirUnix/lowlight/LOL",
            "--override", "dataset.lowlight.extra_roots=[$DatasetsDirUnix/lowlight/SID,$DatasetsDirUnix/lowlight/LOLv2/Real_captured,$DatasetsDirUnix/lowlight/LOLv2/Synthetic,$DatasetsDirUnix/lowlight/VE-LOL-L/Cap,$DatasetsDirUnix/lowlight/VE-LOL-L/Syn,$DatasetsDirUnix/lowlight/LSRW,$DatasetsDirUnix/lowlight/MIT]"
        )
    }

    if (-not $SkipStageResume) {
        if (Test-Path $LatestCkpt) {
            W-Warn "Found checkpoint: $LatestCkpt (auto-resume latest)"
            $StageArgs += @("--resume", $LatestCkptUnix)
        } elseif (Test-Path $Ckpt) {
            W-Warn "Found checkpoint: $Ckpt (auto-resume best)"
            $StageArgs += @("--resume", $CkptUnix)
        }
    } elseif ((Test-Path $LatestCkpt) -or (Test-Path $Ckpt)) {
        W-Warn "Checkpoint exists but SkipStageResume=true; starting fresh."
    }

    $RunArgs = @()
    if ($NProc -gt 1) {
        $RunArgs = @("-m", "torch.distributed.run", "--nproc_per_node=$NProc", "--master_port=$([int](29500 + $S.Num))") + $StageArgs
    } else {
        $RunArgs = $StageArgs
    }

    W-Info "Running stage $($S.Num) with batch_size=$BatchSize, patience=$Patience"
    Write-Host ""
    if (Test-Path $LogFile) { Remove-Item $LogFile -Force }
    if ($InteractiveConsole) {
        @(
            "Live Rich console mode enabled. Stream capture is intentionally disabled for clean in-place progress bars.",
            "Stage: $($S.Num) - $($S.Label)",
            "OutputDir: $OutDir",
            "StartedAt: $((Get-Date).ToString('o'))"
        ) | Out-File -FilePath $LogFile -Encoding utf8
        & $Python @RunArgs
        $ExitCode = $LASTEXITCODE
    } else {
        $PrevErrorAction = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & $Python @RunArgs *>&1 | ForEach-Object {
                $line = $_.ToString()
                Write-Host $line
                $line | Out-File -FilePath $LogFile -Append -Encoding utf8
            }
            $ExitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $PrevErrorAction
        }
    }

    $Elapsed = [math]::Floor(((Get-Date) - $StageStart).TotalMinutes)
    $Sec = [math]::Floor(((Get-Date) - $StageStart).TotalSeconds % 60)

    if ($ExitCode -eq 0) {
        W-Ok "Stage $($S.Num) COMPLETE in ${Elapsed}m ${Sec}s"
        W-Ok "Log: $LogFile"
    } else {
        W-Err "Stage $($S.Num) FAILED (exit $ExitCode) after ${Elapsed}m ${Sec}s"
        W-Err "Log: $LogFile"
        $FailedStages += "$($S.Num):$($S.Label)"
        if (-not $ContinueOnFailure) {
            W-Err "Stopping because ContinueOnFailure=false."
            break
        }
        W-Warn "Continuing to next stage..."
    }
}

# -- Summary --
$TotalMin = [math]::Floor(((Get-Date) - $OverallStart).TotalMinutes)
W-Hr
if ($FailedStages.Count -eq 0) {
    W-Ok "ALL STAGES COMPLETE - Total time: ${TotalMin}m"
} else {
    W-Warn "Completed with $($FailedStages.Count) failed stage(s):"
    foreach ($f in $FailedStages) { W-Err "  Stage $f" }
}
W-Hr

<#
.SYNOPSIS
    TaskCondDiff end-to-end pipeline (PowerShell, single-GPU local).

.DESCRIPTION
    One-shot launcher that:
      Phase 0  Environment / WandB / dataset preflight
      Phase 1  Multi-task v2 training            -> results/v2_multitask_base
                  (val_psnr monitor, patience=4, freq+perceptual loss,
                   PSNR every epoch, auto-resume from latest.pt + wandb run-id)
      Phase 2  Per-task evaluation (DDIM=100)    -> results/v2_multitask_base/tables/
      Phase 3  Adaptive-step eval (50/200 DDIM)  -> results/v2_multitask_base/tables/
      Phase 4  Ablation fine-tunes (A/B/C/D)     -> results/v2_ablation/<variant>/
      Phase 5  Optional Phase A baselines        -> results/v2_baseline_<task>/
      Phase 6  Web UI launch (background)        -> http://127.0.0.1:5000

    Every phase is idempotent. If you re-run after a crash, training resumes
    from the rolling latest.pt and the same WandB run id.

.EXAMPLE
    .\scripts\run_all.ps1                                # full pipeline
    .\scripts\run_all.ps1 -SkipAblation -SkipBaselines   # main run + eval + UI only
    .\scripts\run_all.ps1 -StartPhase 2                  # eval an existing checkpoint
#>

param(
    [int]$BatchSize           = 12,
    [int]$AccumSteps          = 2,
    [int]$Patience            = 4,
    [int]$Epochs              = 0,         # 0 = use config (1000 with early-stop)
    [int]$AblationEpochs      = 30,        # short fine-tune budget per ablation variant
    [int]$BaselineEpochs      = 50,
    [int]$DDIMSteps           = 100,
    [int]$NProc               = 1,
    [int]$StartPhase          = 0,
    [int]$EndPhase            = 6,
    [switch]$SkipAblation,
    [switch]$SkipBaselines,
    [switch]$SkipWebUI,
    [switch]$SkipDatasetPreflight,
    [switch]$NoTorchCompile,
    [string]$WebUIPort        = "5000",
    [ValidateSet("Normal","AboveNormal","High")]
    [string]$ProcessPriority  = "AboveNormal"
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
if (Get-Variable -Name PSNativeCommandUseErrorActionPreference -ErrorAction SilentlyContinue) {
    $PSNativeCommandUseErrorActionPreference = $false
}

# ─── Logging helpers ────────────────────────────────────────────────────────────
function W-Hdr  { param($m) Write-Host ""; Write-Host "================================================================" -ForegroundColor Cyan; Write-Host "  $m" -ForegroundColor White; Write-Host "================================================================" -ForegroundColor Cyan }
function W-Info { param($m) Write-Host "[$(Get-Date -Format 'HH:mm:ss')] $m" -ForegroundColor Cyan }
function W-Ok   { param($m) Write-Host "[$(Get-Date -Format 'HH:mm:ss')] [OK]   $m" -ForegroundColor Green }
function W-Warn { param($m) Write-Host "[$(Get-Date -Format 'HH:mm:ss')] [WARN] $m" -ForegroundColor Yellow }
function W-Err  { param($m) Write-Host "[$(Get-Date -Format 'HH:mm:ss')] [ERR]  $m" -ForegroundColor Red }

# ─── Progress helpers ───────────────────────────────────────────────────────────
$PlannedPhases = @()
if ($StartPhase -le 0) { $PlannedPhases += "Phase 0" }
if ($StartPhase -le 1 -and $EndPhase -ge 1) { $PlannedPhases += "Phase 1" }
if ($StartPhase -le 2 -and $EndPhase -ge 2) { $PlannedPhases += "Phase 2" }
if ($StartPhase -le 3 -and $EndPhase -ge 3) { $PlannedPhases += "Phase 3" }
if (-not $SkipAblation -and $StartPhase -le 4 -and $EndPhase -ge 4) { $PlannedPhases += "Phase 4" }
if (-not $SkipBaselines -and $StartPhase -le 5 -and $EndPhase -ge 5) { $PlannedPhases += "Phase 5" }
if (-not $SkipWebUI -and $StartPhase -le 6 -and $EndPhase -ge 6) { $PlannedPhases += "Phase 6" }

$TotalPlannedPhases = if ($PlannedPhases.Count -gt 0) { $PlannedPhases.Count } else { 1 }
$script:CompletedPhases = 0

function Start-PhaseProgress {
    param([string]$Name)
    $next = $script:CompletedPhases + 1
    $pct = [int](($script:CompletedPhases * 100) / $TotalPlannedPhases)
    Write-Progress -Id 0 -Activity "TaskCondDiff pipeline" -Status "Running $Name ($next/$TotalPlannedPhases)" -PercentComplete $pct
}

function Complete-PhaseProgress {
    param([string]$Name)
    $script:CompletedPhases++
    $pct = [int](($script:CompletedPhases * 100) / $TotalPlannedPhases)
    Write-Progress -Id 1 -ParentId 0 -Activity "Task progress" -Completed
    Write-Progress -Id 0 -Activity "TaskCondDiff pipeline" -Status "Completed $Name ($($script:CompletedPhases)/$TotalPlannedPhases)" -PercentComplete $pct
}

function Update-ItemProgress {
    param(
        [string]$Activity,
        [int]$Current,
        [int]$Total,
        [string]$Status
    )
    if ($Total -le 0) { $Total = 1 }
    $pct = [int](($Current * 100) / $Total)
    Write-Progress -Id 1 -ParentId 0 -Activity $Activity -Status "$Status ($Current/$Total)" -PercentComplete $pct
}

function Complete-ItemProgress {
    param([string]$Activity)
    Write-Progress -Id 1 -ParentId 0 -Activity $Activity -Completed
}

# ─── Paths ──────────────────────────────────────────────────────────────────────
$ScriptDir   = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot

$ResultsDir  = Join-Path $ProjectRoot "results"
$DatasetsDir = Join-Path $ProjectRoot "datasets"
New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null

# ─── Phase 0: environment ───────────────────────────────────────────────────────
if ($StartPhase -le 0) {
W-Hdr "PHASE 0  Environment + WandB + Dataset preflight"
Start-PhaseProgress "Phase 0 - Environment"

# Python resolution (prefer aip_diffusion / aip_diffusin conda env)
$PythonCandidates = @(
    (Join-Path $env:USERPROFILE ".conda\envs\aip_diffusion\python.exe"),
    (Join-Path $env:USERPROFILE ".conda\envs\aip_diffusin\python.exe"),
    (Join-Path $env:USERPROFILE "miniconda3\envs\aip_diffusion\python.exe"),
    (Join-Path $env:USERPROFILE "miniconda3\envs\aip_diffusin\python.exe"),
    (Join-Path $env:USERPROFILE "anaconda3\envs\aip_diffusion\python.exe"),
    (Join-Path $env:USERPROFILE "anaconda3\envs\aip_diffusin\python.exe")
)
$Python = $null
foreach ($p in $PythonCandidates) { if (Test-Path $p) { $Python = $p; break } }
if (-not $Python) { $cmd = Get-Command python -ErrorAction SilentlyContinue; if ($cmd) { $Python = $cmd.Source } }
if (-not $Python) { W-Err "Python not found. Activate aip_diffusion and retry."; exit 1 }
W-Info "Python: $Python"

& $Python -c "import torch; print('PyTorch', torch.__version__, '| CUDA', torch.cuda.is_available(), '| GPU', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None')" 2>$null
if ($LASTEXITCODE -ne 0) { W-Err "PyTorch import failed."; exit 1 }
& $Python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 2)" 2>$null
if ($LASTEXITCODE -ne 0) { W-Err "No CUDA GPU detected. Aborting."; exit 1 }
W-Ok  "GPU OK"

# Process priority for long uninterrupted runs
try {
    $proc = Get-Process -Id $PID
    if ($proc.PriorityClass.ToString() -ne $ProcessPriority) { $proc.PriorityClass = $ProcessPriority }
    W-Info "Process priority: $($proc.PriorityClass)"
} catch { W-Warn "Could not set priority to $ProcessPriority" }

# WandB key from .env if needed
$WandbKey = $env:WANDB_API_KEY
if (-not $WandbKey -or $WandbKey -eq "your_wandb_api_key_here") {
    $envFile = Join-Path $ProjectRoot ".env"
    if (Test-Path $envFile) {
        Get-Content $envFile | ForEach-Object {
            if ($_ -match '^\s*WANDB_API_KEY\s*=\s*"?([^"\r\n]+)"?\s*$') {
                $WandbKey = $matches[1].Trim(); $env:WANDB_API_KEY = $WandbKey; $env:WANDB_KEY = $WandbKey
            }
        }
    }
}
if ($WandbKey -and $WandbKey.Length -ge 40) {
    $env:WANDB_API_KEY = $WandbKey.Trim().Trim('"').Trim("'")
    $env:WANDB_KEY     = $env:WANDB_API_KEY
    $env:WANDB_RESUME  = "allow"
    W-Ok "WandB key loaded (resume=allow)"
} else {
    W-Warn "WandB key missing/invalid (<40 chars). WandB will run in offline mode only if WANDB_MODE=offline."
}

# Runtime env
$env:PYTHONIOENCODING   = "utf-8"
$env:PYTHONUTF8         = "1"
$env:PYTHONFAULTHANDLER = "1"
$env:PYTHONUNBUFFERED   = "1"
$env:TASKCOND_FORCE_PROGRESS = "1"
$env:TOKENIZERS_PARALLELISM = "false"
$env:OMP_NUM_THREADS    = "1"
$env:FORCE_COLOR        = "1"
$env:TERM               = "xterm-256color"

# Short temp for torch.compile / triton
$env:TMP                = "C:\tmp\torchinductor"
$env:TEMP               = "C:\tmp\torchinductor"
$env:TRITON_CACHE_DIR   = "C:\tmp\torchinductor"
New-Item -ItemType Directory -Force -Path $env:TMP | Out-Null

# Dataset preflight (skippable)
if (-not $SkipDatasetPreflight -and (Test-Path "$ProjectRoot\scripts\check_datasets.py")) {
    W-Info "Running dataset preflight..."
    & $Python scripts/check_datasets.py 2>&1
    if ($LASTEXITCODE -ne 0) { W-Warn "Dataset preflight had warnings (continuing)." } else { W-Ok "Dataset preflight passed." }
}

W-Ok "Phase 0 complete"
$global:PYTHON = $Python
Complete-PhaseProgress "Phase 0"
} else {
    # Re-resolve python if starting from a later phase
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $global:PYTHON = $cmd.Source } else { W-Err "Python not on PATH; cannot skip Phase 0."; exit 1 }
}

# ─── Compile flag ──────────────────────────────────────────────────────────────
$TorchCompile = if ($NoTorchCompile) { "false" } else { "true" }

# ─── Helper: build train args ──────────────────────────────────────────────────
function New-TrainArgs {
    param(
        [string]$Config,
        [string]$OutDir,
        [int]$Pat = $Patience,
        [string]$ResumeCkpt = ""
    )
    $args = @(
        "scripts/train.py",
        "--config", $Config,
        "--override", "output_dir=$OutDir",
        "--override", "training.batch_size=$BatchSize",
        "--override", "dataset.dataloader.batch_size=$BatchSize",
        "--override", "training.accumulation_steps=$AccumSteps",
        "--override", "training.early_stopping.patience=$Pat",
        "--override", "training.checkpoint.monitor=val_psnr",
        "--override", "training.checkpoint.mode=max",
        "--override", "training.early_stopping.monitor=val_psnr",
        "--override", "training.early_stopping.mode=max",
        "--override", "training.logging.psnr_eval_every=1",
        "--override", "training.performance.torch_compile.enabled=$TorchCompile"
    )
    if ($Epochs -gt 0) { $args += @("--override", "training.epochs=$Epochs") }
    if ($ResumeCkpt -and (Test-Path $ResumeCkpt)) { $args += @("--resume", ($ResumeCkpt -replace '\\','/')) }
    return ,$args
}

function Invoke-Train {
    param([string[]]$ArgList, [string]$LogFile)
    $RunArgs = if ($NProc -gt 1) {
        @("-m","torch.distributed.run","--nproc_per_node=$NProc","--master_port=29500") + $ArgList
    } else { $ArgList }
    if (Test-Path $LogFile) { Remove-Item $LogFile -Force }
    $prevErrorAction = $ErrorActionPreference
    $transcriptStarted = $false
    try {
        # Keep native stderr from becoming terminating PowerShell errors.
        $ErrorActionPreference = "Continue"

        # Keep stdout attached to the terminal so Rich/tqdm training bars stay live.
        if ($LogFile) {
            try {
                Start-Transcript -Path $LogFile -Append -ErrorAction Stop | Out-Null
                $transcriptStarted = $true
            } catch {
                W-Warn "Could not start transcript at ${LogFile}: $($_.Exception.Message)"
            }
        }

        & $global:PYTHON @RunArgs 2>&1
        $exitCode = $LASTEXITCODE
    } finally {
        if ($transcriptStarted) { Stop-Transcript | Out-Null }
        $ErrorActionPreference = $prevErrorAction
    }
    return $exitCode
}

function Auto-Resume-Path { param([string]$OutDir)
    $latest = Join-Path $OutDir "checkpoints/latest.pt"
    $best   = Join-Path $OutDir "checkpoints/best.pt"
    if (Test-Path $latest) { return $latest }
    if (Test-Path $best)   { return $best }
    return ""
}

# ─── Phase 1: main multitask v2 training ───────────────────────────────────────
$V2_Out = Join-Path $ResultsDir "v2_multitask_base"
$V2_Best = Join-Path $V2_Out "checkpoints/best.pt"

if ($StartPhase -le 1 -and $EndPhase -ge 1) {
W-Hdr "PHASE 1  Multi-task v2 training (results/v2_multitask_base)"
Start-PhaseProgress "Phase 1 - Multi-task training"
$resume = Auto-Resume-Path -OutDir $V2_Out
if ($resume) { W-Warn "Auto-resuming from $resume" }
$args = New-TrainArgs -Config "configs/experiments/multitask_v2.yaml" -OutDir ($V2_Out -replace '\\','/') -ResumeCkpt $resume
$logf = Join-Path $ResultsDir ("v2_train_$(Get-Date -Format 'yyyyMMdd_HHmmss').log")
$exit = Invoke-Train -ArgList $args -LogFile $logf
if ($exit -ne 0) { W-Err "Phase 1 train.py exit $exit. Log: $logf"; exit $exit }
W-Ok "Phase 1 complete. Best ckpt: $V2_Best"
Complete-PhaseProgress "Phase 1"
}

# ─── Phase 2: evaluation @ DDIM=100 ────────────────────────────────────────────
if ($StartPhase -le 2 -and $EndPhase -ge 2) {
W-Hdr "PHASE 2  Evaluate v2 on test sets (DDIM=$DDIMSteps)"
Start-PhaseProgress "Phase 2 - Evaluation"
if (-not (Test-Path $V2_Best)) { W-Err "Best checkpoint missing: $V2_Best. Skipping eval."; }
else {
    $evalArgs = @(
        "scripts/evaluate.py",
        "--config", "configs/experiments/multitask_v2.yaml",
        "--checkpoint", ($V2_Best -replace '\\','/'),
        "--sampling_method", "ddim",
        "--sampling_steps", "$DDIMSteps",
        "--output_dir", ($V2_Out -replace '\\','/')
    )
    & $global:PYTHON @evalArgs 2>&1
    if ($LASTEXITCODE -ne 0) { W-Warn "Evaluate exit $LASTEXITCODE" } else { W-Ok "Phase 2 complete." }
}
Complete-PhaseProgress "Phase 2"
}

# ─── Phase 3: adaptive-step ablation (eval-only) ───────────────────────────────
if ($StartPhase -le 3 -and $EndPhase -ge 3) {
W-Hdr "PHASE 3  Sampling-step ablation (DDIM 50 / 200) - proposal exp03"
Start-PhaseProgress "Phase 3 - Sampling-step ablation"
if (-not (Test-Path $V2_Best)) { W-Warn "No best.pt; skipping Phase 3." }
else {
    $SamplingSteps = @(50, 200)
    $stepCount = $SamplingSteps.Count
    $stepIndex = 0
    foreach ($s in $SamplingSteps) {
        $stepIndex++
        Update-ItemProgress -Activity "Phase 3 DDIM evaluations" -Current $stepIndex -Total $stepCount -Status "Running DDIM=$s"
        $tag = "ddim$s"
        $outDir = Join-Path $V2_Out "eval_$tag"
        & $global:PYTHON scripts/evaluate.py `
            --config configs/experiments/multitask_v2.yaml `
            --checkpoint ($V2_Best -replace '\\','/') `
            --sampling_method ddim --sampling_steps $s `
            --output_dir ($outDir -replace '\\','/') 2>&1
        if ($LASTEXITCODE -ne 0) { W-Warn "DDIM=$s eval failed (continuing)" } else { W-Ok "DDIM=$s done -> $outDir" }
    }
    Complete-ItemProgress -Activity "Phase 3 DDIM evaluations"
}
Complete-PhaseProgress "Phase 3"
}

# ─── Phase 4: ablation fine-tunes (variants A/B/C/D from proposal §6.2 exp05) ──
if (-not $SkipAblation -and $StartPhase -le 4 -and $EndPhase -ge 4) {
W-Hdr "PHASE 4  Ablation fine-tunes (proposal exp05 table - short $AblationEpochs-epoch runs)"
Start-PhaseProgress "Phase 4 - Ablation variants"

$AblRoot = Join-Path $ResultsDir "v2_ablation"
New-Item -ItemType Directory -Force -Path $AblRoot | Out-Null

$Variants = @(
    @{ Id = "A_baseline";       Cond = "false"; Freq = "false"; FreqW = "0.0"; Perc = "false" },
    @{ Id = "B_task_embed";     Cond = "true";  Freq = "false"; FreqW = "0.0"; Perc = "false" },
    @{ Id = "C_freq_loss";      Cond = "true";  Freq = "true";  FreqW = "0.1"; Perc = "false" },
    @{ Id = "D_full";           Cond = "true";  Freq = "true";  FreqW = "0.1"; Perc = "true"  }
)

$variantCount = $Variants.Count
$variantIndex = 0
foreach ($v in $Variants) {
    $variantIndex++
    Update-ItemProgress -Activity "Phase 4 ablation variants" -Current $variantIndex -Total $variantCount -Status "Running $($v.Id)"
    $vOut = Join-Path $AblRoot $v.Id
    $resume = Auto-Resume-Path -OutDir $vOut

    $vArgs = @(
        "scripts/train.py",
        "--config", "configs/experiments/multitask_base.yaml",
        "--override", "output_dir=$($vOut -replace '\\','/')",
        "--override", "training.batch_size=$BatchSize",
        "--override", "dataset.dataloader.batch_size=$BatchSize",
        "--override", "training.accumulation_steps=$AccumSteps",
        "--override", "training.epochs=$AblationEpochs",
        "--override", "training.early_stopping.patience=$Patience",
        "--override", "training.checkpoint.monitor=val_psnr",
        "--override", "training.checkpoint.mode=max",
        "--override", "training.early_stopping.monitor=val_psnr",
        "--override", "training.early_stopping.mode=max",
        "--override", "training.logging.psnr_eval_every=1",
        "--override", "training.performance.torch_compile.enabled=$TorchCompile",
        "--override", "model.task_conditioning.enabled=$($v.Cond)",
        "--override", "loss.frequency.enabled=$($v.Freq)",
        "--override", "loss.frequency.weight=$($v.FreqW)",
        "--override", "loss.perceptual.enabled=$($v.Perc)"
    )
    if ($resume) { $vArgs += @("--resume", ($resume -replace '\\','/')) }

    $logf = Join-Path $AblRoot ("$($v.Id)_$(Get-Date -Format 'yyyyMMdd_HHmmss').log")
    W-Info "Ablation variant $($v.Id) -> $vOut"
    $exit = Invoke-Train -ArgList $vArgs -LogFile $logf
    if ($exit -ne 0) { W-Warn "$($v.Id) failed (exit $exit). Continuing." ; continue }

    # Evaluate this variant
    $vBest = Join-Path $vOut "checkpoints/best.pt"
    if (Test-Path $vBest) {
        & $global:PYTHON scripts/evaluate.py `
            --config configs/experiments/multitask_base.yaml `
            --checkpoint ($vBest -replace '\\','/') `
            --sampling_method ddim --sampling_steps $DDIMSteps `
            --output_dir ($vOut -replace '\\','/') 2>&1
    }
    W-Ok "$($v.Id) done."
}
Complete-ItemProgress -Activity "Phase 4 ablation variants"
W-Ok "Phase 4 complete."
Complete-PhaseProgress "Phase 4"
}

# ─── Phase 5: optional Phase-A baselines (single-task each) ────────────────────
if (-not $SkipBaselines -and $StartPhase -le 5 -and $EndPhase -ge 5) {
W-Hdr "PHASE 5  Single-task baselines (proposal exp01) - $BaselineEpochs ep each"
Start-PhaseProgress "Phase 5 - Single-task baselines"
$BaselineConfigs = @(
    @{ Task="denoise";  Cfg="configs/experiments/baseline_denoise.yaml" },
    @{ Task="deblur";   Cfg="configs/experiments/baseline_deblur.yaml" },
    @{ Task="superres"; Cfg="configs/experiments/baseline_superres.yaml" },
    @{ Task="lowlight"; Cfg="configs/experiments/baseline_lowlight.yaml" }
)
$baselineCount = $BaselineConfigs.Count
$baselineIndex = 0
foreach ($b in $BaselineConfigs) {
    $baselineIndex++
    Update-ItemProgress -Activity "Phase 5 baseline tasks" -Current $baselineIndex -Total $baselineCount -Status "Running $($b.Task)"
    $bOut = Join-Path $ResultsDir "v2_baseline_$($b.Task)"
    $resume = Auto-Resume-Path -OutDir $bOut
    $bArgs = New-TrainArgs -Config $b.Cfg -OutDir ($bOut -replace '\\','/') -ResumeCkpt $resume
    $bArgs += @("--override", "training.epochs=$BaselineEpochs")
    $logf = Join-Path $ResultsDir ("v2_baseline_$($b.Task)_$(Get-Date -Format 'yyyyMMdd_HHmmss').log")
    W-Info "Baseline $($b.Task) -> $bOut"
    $exit = Invoke-Train -ArgList $bArgs -LogFile $logf
    if ($exit -ne 0) { W-Warn "Baseline $($b.Task) failed (exit $exit). Continuing."; continue }
    $bBest = Join-Path $bOut "checkpoints/best.pt"
    if (Test-Path $bBest) {
        & $global:PYTHON scripts/evaluate.py --config $b.Cfg --checkpoint ($bBest -replace '\\','/') `
            --sampling_method ddim --sampling_steps $DDIMSteps --output_dir ($bOut -replace '\\','/') 2>&1
    }
    W-Ok "Baseline $($b.Task) done."
}
Complete-ItemProgress -Activity "Phase 5 baseline tasks"
W-Ok "Phase 5 complete."
Complete-PhaseProgress "Phase 5"
}

# ─── Phase 6: Web UI ───────────────────────────────────────────────────────────
if (-not $SkipWebUI -and $StartPhase -le 6 -and $EndPhase -ge 6) {
W-Hdr "PHASE 6  Web UI"
Start-PhaseProgress "Phase 6 - Web UI launch"
$uiLog = Join-Path $ResultsDir ("web_ui_$(Get-Date -Format 'yyyyMMdd_HHmmss').log")
$env:TASKCOND_CHECKPOINT = ($V2_Best -replace '\\','/')
$env:TASKCOND_CONFIG     = "configs/experiments/multitask_v2.yaml"
W-Info "Launching Web UI on http://127.0.0.1:$WebUIPort  (log: $uiLog)"
$uiProc = Start-Process -FilePath $global:PYTHON -ArgumentList @("web_ui/app.py","--port",$WebUIPort) `
    -RedirectStandardOutput $uiLog -RedirectStandardError "$uiLog.err" -PassThru -NoNewWindow
W-Ok "Web UI PID: $($uiProc.Id)  -> http://127.0.0.1:$WebUIPort"
"$($uiProc.Id)" | Out-File -FilePath (Join-Path $ResultsDir "web_ui.pid") -Encoding ascii
Complete-PhaseProgress "Phase 6"
}

W-Hdr "All requested phases complete"
W-Info "Outputs:"
W-Info "  Main run    : $V2_Out"
W-Info "  Eval CSV    : $V2_Out\tables\evaluation_results.csv"
W-Info "  Ablations   : $ResultsDir\v2_ablation\<variant>\"
W-Info "  Baselines   : $ResultsDir\v2_baseline_<task>\"
W-Info "  WandB run id: $V2_Out\logs\wandb_run_id.txt"
Write-Progress -Id 0 -Activity "TaskCondDiff pipeline" -Completed

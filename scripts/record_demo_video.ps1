param(
    [string]$PythonExe = "python",
    [int]$Port = 5000,
    [ValidateSet("single","all_tasks")]
    [string]$RunMode = "single",
    [ValidateSet("denoise","deblur","superres","lowlight")]
    [string]$Task = "denoise",
    [ValidateSet("ddim","ddpm")]
    [string]$SamplingMethod = "ddim",
    [switch]$ManualSteps,
    [int]$Steps = 100,
    [switch]$ConfidenceAdaptive,
    [double]$ConfThreshold = 0.95,
    [string]$Image = "",
    [string]$CheckpointContains = "",
    [string]$Name = "",
    [string]$OutDir = "submission_assets/demo_recording"
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Definition
$ProjectRoot = Split-Path -Parent $ScriptDir
Set-Location $ProjectRoot

$ArgsList = @(
    "scripts/record_demo_video.py",
    "--port", "$Port",
    "--run-mode", "$RunMode",
    "--task", "$Task",
    "--sampling-method", "$SamplingMethod",
    "--steps", "$Steps",
    "--conf-threshold", "$ConfThreshold",
    "--out-dir", "$OutDir"
)

if ($ManualSteps) { $ArgsList += "--manual-steps" }
if ($ConfidenceAdaptive) { $ArgsList += "--confidence-adaptive" }
if ($Image) { $ArgsList += @("--image", $Image) }
if ($CheckpointContains) { $ArgsList += @("--checkpoint-contains", $CheckpointContains) }
if ($Name) { $ArgsList += @("--name", $Name) }

Write-Host "[INFO] Running demo recorder with $PythonExe ..."
& $PythonExe @ArgsList
if ($LASTEXITCODE -ne 0) {
    throw "Demo recording failed with exit code $LASTEXITCODE"
}


<#
.SYNOPSIS
    Windows Installer & Pascal (sm_61) Driver Preflight for sfnx-inkling2-pascal.
.DESCRIPTION
    Checks mandatory NVIDIA Pascal driver rules (blocks 590+/R595+, requires
    nvdriver-windows for multi-GPU GeForce GTX/Titan, supports Factory 580 LTS
    for Quadro/Tesla or single-GPU Pascal, requires CUDA 12.8/12.9 < 13.0),
    validates Python 3 + tkinter, optionally compiles bin\sfnx-inkling.exe, and
    creates desktop launchers for Inkling 2 Pascal Studio.
#>
param(
    [switch]$CheckOnly,
    [switch]$NoBuild,
    [switch]$SkipDriverCheck,
    [int]$NCard = 0
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "===========================================================================" -ForegroundColor Cyan
Write-Host "  sfnx-inkling2-pascal — Pure Pascal (sm_61) Windows Installer" -ForegroundColor Cyan
Write-Host "===========================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "MANDATORY PASCAL (sm_61) DRIVER REQUIREMENT:" -ForegroundColor Yellow
Write-Host "  1. Current NVIDIA drivers (590+ / R595+) WILL NOT WORK with Pascal (sm_61)." -ForegroundColor Yellow
Write-Host "     You MUST use CUDA 12.8 or 12.9 (< 13.0)." -ForegroundColor Yellow
Write-Host "  2. Multi-GPU GeForce GTX / Titan (1070, 1080, 1080 Ti, Titan Xp) MUST use" -ForegroundColor Yellow
Write-Host "     nvdriver-windows: https://github.com/nvdriver/nvdriver-windows" -ForegroundColor Yellow
Write-Host "     (Hardware-verified on dual GTX 1080 Ti running Qwen4-35B sFNX >110 tok/s)" -ForegroundColor Yellow
Write-Host "  3. Factory NVIDIA 580 LTS drivers are supported ONLY for Quadro / Tesla" -ForegroundColor Yellow
Write-Host "     (P4000, P5000, P6000, P40) or single-GPU Pascal setups." -ForegroundColor Yellow
Write-Host ""

# 1. Detect GPUs & Driver via nvidia-smi.exe
$Gpus = @()
$DriverVer = ""
$HasGeForce = $false
$HasQuadro = $false
$DriverBlocked = $false

$NvidiaSmi = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
if ($NvidiaSmi) {
    $lines = & $NvidiaSmi.Source --query-gpu=index,name,memory.total,driver_version --format=csv,noheader,nounits 2>$null
    foreach ($line in $lines) {
        if (-not $line.Trim()) { continue }
        $parts = $line.Split(",") | ForEach-Object { $_.Trim() }
        if ($parts.Count -ge 4) {
            $Gpus += [PSCustomObject]@{
                Index = $parts[0]; Name = $parts[1]; VramMiB = $parts[2]; Driver = $parts[3]
            }
            if (-not $DriverVer) { $DriverVer = $parts[3] }
            Write-Host ("  [GPU {0}] {1} ({2} MiB) | Driver: {3}" -f $parts[0], $parts[1], $parts[2], $parts[3])
            if ($parts[1] -match "GeForce|GTX|Titan") { $HasGeForce = $true }
            if ($parts[1] -match "Quadro|Tesla") { $HasQuadro = $true }
        }
    }
} else {
    Write-Host "  [WARN] nvidia-smi.exe not found in PATH." -ForegroundColor Yellow
}

$DriverMajor = 0
if ($DriverVer -match "^(\d+)") { $DriverMajor = [int]$Matches[1] }

Write-Host ""
Write-Host "=== Pascal (sm_61) Driver & CUDA Audit ===" -ForegroundColor Cyan
if ($Gpus.Count -eq 0) {
    Write-Host "  [WARN] No NVIDIA GPUs detected." -ForegroundColor Yellow
} elseif ($DriverMajor -ge 590) {
    Write-Host "  [ERROR] NVIDIA driver $DriverVer (590+/R595+) detected — WILL NOT WORK with Pascal!" -ForegroundColor Red
    Write-Host "          Install nvdriver-windows (https://github.com/nvdriver/nvdriver-windows)" -ForegroundColor Red
    Write-Host "          or Factory NVIDIA 580 LTS (Quadro/Tesla or 1x GPU) + CUDA 12.8/12.9." -ForegroundColor Red
    $DriverBlocked = $true
} elseif ($Gpus.Count -gt 1 -and $HasGeForce) {
    Write-Host "  [WARN] Multi-GPU GeForce GTX / Titan detected (driver $DriverVer)." -ForegroundColor Yellow
    Write-Host "         Ensure nvdriver-windows is installed for direct BAR1 P2P:" -ForegroundColor Yellow
    Write-Host "         https://github.com/nvdriver/nvdriver-windows" -ForegroundColor Yellow
} elseif ($DriverMajor -ge 550 -and $DriverMajor -lt 590) {
    Write-Host "  [OK] NVIDIA $DriverVer LTS detected (supported for Quadro/Tesla or single-GPU Pascal)." -ForegroundColor Green
} else {
    Write-Host "  [WARN] Driver '$DriverVer' — verify Pascal sm_61 & CUDA 12.8/12.9 compatibility." -ForegroundColor Yellow
}

# 2. Check CUDA Toolkit (< 13.0)
$Nvcc = Get-Command nvcc.exe -ErrorAction SilentlyContinue
if ($Nvcc) {
    $nvOut = (& $Nvcc.Source --version) -join "`n"
    if ($nvOut -match "release\s+(\d+)\.(\d+)") {
        $CudaMajor = [int]$Matches[1]
        $CudaMinor = [int]$Matches[2]
        Write-Host "  [CUDA] nvcc release $CudaMajor.$CudaMinor ($($Nvcc.Source))"
        if ($CudaMajor -ge 13) {
            Write-Host "  [ERROR] CUDA $CudaMajor.$CudaMinor dropped Pascal sm_61! Install CUDA 12.8 or 12.9." -ForegroundColor Red
            $DriverBlocked = $true
        }
    }
} else {
    Write-Host "  [WARN] nvcc.exe not found. Install CUDA Toolkit 12.8 or 12.9 (< 13.0) to build native binary." -ForegroundColor Yellow
}

# 3. Check Python 3 & built-in tkinter
$Python = Get-Command python.exe -ErrorAction SilentlyContinue
if (-not $Python) { $Python = Get-Command py.exe -ErrorAction SilentlyContinue }
if ($Python) {
    Write-Host "  [Python] $($Python.Source)"
    & $Python.Source -c "import tkinter; print('  [OK] Built-in tkinter available for Inkling 2 Pascal Studio GUI')" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "  [WARN] tkinter not detected in Python install (re-install Python with Tcl/Tk checked)." -ForegroundColor Yellow
    }
} else {
    Write-Host "  [ERROR] Python 3 not found. Install Python 3.10+ from https://www.python.org/downloads/." -ForegroundColor Red
}

if ($DriverBlocked -and -not $SkipDriverCheck) {
    Write-Host "`nAborting due to incompatible driver/CUDA. Re-run with -SkipDriverCheck to bypass." -ForegroundColor Red
    exit 1
}

if ($NCard -le 0) {
    if ($Gpus.Count -ge 8) { $NCard = 8 }
    elseif ($Gpus.Count -ge 4) { $NCard = 4 }
    elseif ($Gpus.Count -ge 2) { $NCard = 2 }
    else { $NCard = 1 }
}
Write-Host "  [PLAN] Selected INK_NCARD=$NCard (detected $($Gpus.Count) GPU(s))" -ForegroundColor Green

if ($CheckOnly) {
    Write-Host "=== Preflight check complete (-CheckOnly) ===" -ForegroundColor Cyan
    exit 0
}

# 4. Create Python venv & optional jinja2 (pure stdlib fallback works even offline)
if ($Python) {
    $VenvDir = Join-Path $RepoRoot ".venv"
    if (-not (Test-Path $VenvDir)) {
        Write-Host "`nCreating Python virtual environment (.venv)..." -ForegroundColor Cyan
        & $Python.Source -m venv $VenvDir
    }
    $VenvPy = Join-Path $VenvDir "Scripts\python.exe"
    if (Test-Path $VenvPy) {
        & $VenvPy -m pip install --quiet jinja2 2>$null
    }
}

# 5. Optional Native Windows CUDA Build (MSVC + nvcc 12.8/12.9)
if (-not $NoBuild -and $Nvcc) {
    $Cl = Get-Command cl.exe -ErrorAction SilentlyContinue
    if ($Cl) {
        Write-Host "`nBuilding bin\sfnx-inkling.exe (Pure Pascal sm_61, INK_NCARD=$NCard)..." -ForegroundColor Cyan
        New-Item -ItemType Directory -Force -Path (Join-Path $RepoRoot "bin") | Out-Null
        Push-Location $RepoRoot
        try {
            & $Nvcc.Source -O3 --use_fast_math -std=c++17 `
                -gencode arch=compute_61,code=sm_61 `
                -DINK_NCARD=$NCard --expt-relaxed-constexpr `
                src\main_server.cpp src\gguf.cpp src\peer_probe.cu src\model.cpp `
                src\dspark.cu src\prefill.cu src\engine.cu `
                -o bin\sfnx-inkling.exe
        } finally {
            Pop-Location
        }
    } else {
        Write-Host "`n[INFO] cl.exe not in current shell; run from 'x64 Native Tools Command Prompt for VS 2022' to build bin\sfnx-inkling.exe." -ForegroundColor Yellow
    }
}

# 6. Create Launchers
$LauncherBat = Join-Path $RepoRoot "Launch_Inkling_Studio.bat"
@"
@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    start "" ".venv\Scripts\pythonw.exe" gui\inkling_studio.py --host 127.0.0.1 --port 8098
) else (
    start "" pythonw gui\inkling_studio.py --host 127.0.0.1 --port 8098
)
"@ | Set-Content -Path $LauncherBat -Encoding ASCII

Write-Host ""
Write-Host "=== Windows Setup Complete ===" -ForegroundColor Green
Write-Host "  1. Start Server (default :8098):"
Write-Host "     python -m front.server --config serve\2x1080ti-q4_1.json --host 127.0.0.1 --port 8098"
Write-Host "  2. Launch Inkling 2 Pascal Studio GUI:"
Write-Host "     $LauncherBat   (or: python gui\inkling_studio.py)"
Write-Host "  3. Open Browser Studio UI:"
Write-Host "     http://127.0.0.1:8098/"

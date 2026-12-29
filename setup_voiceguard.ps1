<#
.SYNOPSIS
    VoiceGuard monorepo setup script (Windows / PowerShell).

.DESCRIPTION
    Sets up the VoiceGuard workspace:
      1. Creates the folder structure (with .gitkeep files)
      2. Initializes Git and writes .gitignore
      3. Creates two isolated virtual environments:
           .venv_ml   - PyTorch / Torchaudio / Librosa / Transformers / MLflow / ASR + AASIST
           .venv_app  - FastAPI / Uvicorn / WebSockets / aiortc
      4. Writes requirements-ml.txt and requirements-app.txt, then installs them

    Usage (from the repository root):
        powershell -ExecutionPolicy Bypass -File .\setup_voiceguard.ps1

    Options:
        -SkipInstall    Create folders/venvs but skip pip installs (faster, offline)
        -Python <exe>   Python executable to use (default: python)

.NOTES
    Requires Python 3.10+ and Git on PATH.
#>
[CmdletBinding()]
param(
    [string]$Python = "python",
    [switch]$SkipInstall
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Write-Step([string]$msg) { Write-Host "`n==> $msg" -ForegroundColor Cyan }

# --- sanity checks ---------------------------------------------------------
if (-not (Get-Command $Python -ErrorAction SilentlyContinue)) {
    Write-Error "Python not found. Install Python 3.10+ from https://www.python.org/downloads/ and make sure '$Python' is on PATH."
    exit 1
}
if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Error "Git not found. Install Git from https://git-scm.com/download/win and make sure it is on PATH."
    exit 1
}
Write-Host "Using Python: $(& $Python --version)"

# --- 1. folder structure ---------------------------------------------------
Write-Step "Creating folder structure"
$dirs = @(
    "data\raw_dual_track",
    "data\cloned",
    "data\channel_degraded",
    "data\annotations",
    "experiments\asr_gate",
    "experiments\e0_e1_audio",
    "experiments\e2_e3_asr_fraud",
    "experiments\e4_e5_policy",
    "models\audio_spoof",
    "models\asr_stream",
    "models\fraud_intent",
    "models\decision_engine",
    "backend",
    "frontend"
)
foreach ($d in $dirs) {
    New-Item -ItemType Directory -Path $d -Force | Out-Null
    $keep = Join-Path $d ".gitkeep"
    if (-not (Test-Path $keep)) { New-Item -ItemType File -Path $keep | Out-Null }
}
Write-Host "    Created $($dirs.Count) directories."

# --- 2. git + .gitignore ---------------------------------------------------
Write-Step "Initializing Git"
if (Test-Path ".git") {
    Write-Host "    Existing repo found - skipping 'git init'."
} else {
    git init | Out-Null
    Write-Host "    git init done."
}

$gitignore = @'
# --- Python ---
__pycache__/
*.py[cod]
*.egg-info/
.venv*/
.pytest_cache/
.mypy_cache/
.ruff_cache/
.ipynb_checkpoints/

# --- ML / data ---
mlruns/
*.pt
*.pth
*.ckpt
*.bin
*.safetensors
data/raw_*
data/cloned/
*.wav
*.mp3
*.flac

# --- Node / frontend ---
node_modules/
frontend/dist/
frontend/.vite/

# --- OS / editor / env ---
.DS_Store
Thumbs.db
.env
.idea/
.vscode/
*.log
'@
Set-Content -Path ".gitignore" -Value $gitignore -Encoding UTF8
Write-Host "    .gitignore written."

# --- 3. requirements files -------------------------------------------------
Write-Step "Writing requirements files"

$reqMl = @'
# VoiceGuard ML environment (.venv_ml)
# PyTorch / audio / ML stack for training, evaluation and experiments.
#
# CUDA note: the default PyPI wheels for Windows bundle CUDA support.
# For a specific CUDA build, install torch first, e.g.:
#   pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124

torch>=2.2
torchaudio>=2.2
numpy>=1.26
scipy>=1.12
librosa>=0.10
soundfile>=0.12
transformers>=4.40
scikit-learn>=1.4
pandas>=2.2
matplotlib>=3.8
tqdm>=4.66
mlflow>=2.10
'@
Set-Content -Path "requirements-ml.txt" -Value $reqMl -Encoding UTF8

$reqApp = @'
# VoiceGuard app environment (.venv_app)
# FastAPI backend + WebRTC runtime (lightweight).

fastapi>=0.110
uvicorn[standard]>=0.29
websockets>=12.0
aiortc>=1.8
pydantic>=2.6
httpx>=0.27
python-dotenv>=1.0
numpy>=1.26
soundfile>=0.12
'@
Set-Content -Path "requirements-app.txt" -Value $reqApp -Encoding UTF8
Write-Host "    requirements-ml.txt and requirements-app.txt written."

# --- 4. virtual environments ----------------------------------------------
Write-Step "Creating virtual environments"
foreach ($venv in @(".venv_ml", ".venv_app")) {
    if (Test-Path "$venv\Scripts\python.exe") {
        Write-Host "    $venv already exists - skipping."
    } else {
        & $Python -m venv $venv
        Write-Host "    $venv created."
    }
}

# --- 5. install dependencies ----------------------------------------------
if ($SkipInstall) {
    Write-Host "`nSkipping pip installs (-SkipInstall)."
} else {
    Write-Step "Installing ML dependencies into .venv_ml (this can take a while)"
    & ".\.venv_ml\Scripts\python.exe" -m pip install --upgrade pip
    & ".\.venv_ml\Scripts\python.exe" -m pip install -r requirements-ml.txt

    Write-Step "Installing app dependencies into .venv_app"
    & ".\.venv_app\Scripts\python.exe" -m pip install --upgrade pip
    & ".\.venv_app\Scripts\python.exe" -m pip install -r requirements-app.txt
}

# --- done ------------------------------------------------------------------
Write-Host "`nSetup complete." -ForegroundColor Green
Write-Host "Next steps:"
Write-Host "  - Verify the ML env:  .\.venv_ml\Scripts\python.exe verify_env.py"
Write-Host "  - Activate the app env: .\.venv_app\Scripts\Activate.ps1"

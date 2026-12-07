# ─────────────────────────────────────────────────────────────────────
#  Studio Toolbox Nodes — one-time Python setup on Windows.
#
#  The Windows twin of tools/setup_python.sh, with nothing needed first
#  and no administrator rights:
#    1. Miniforge (conda) into %USERPROFILE%\.ai_toolbox\miniforge3,
#       unless a conda is already on this PC (then that one is used)
#    2. a conda env "studio-toolbox": Python 3.12, ffmpeg and git
#    3. pip: torch (the CUDA build when an Nvidia card is there),
#       opencv-python, numpy, pillow, OpenEXR, fal-client, onnxruntime,
#       transformers
#    4. %USERPROFILE%\.ai_toolbox\python = that env's python.exe, which
#       the launcher reads first -- from then on the app just opens.
#
#  Run by the launcher when it finds no usable Python, from the Start
#  menu ("Set Up Python"), or at the end of the installer. Safe to run
#  again: every step is skipped when it is already done.
#
#  Usage: setup_python.ps1 [-OpenApp]   (-OpenApp: open the app at the end)
# ─────────────────────────────────────────────────────────────────────
param([switch]$OpenApp)
$ErrorActionPreference = "Continue"
$ProgressPreference = "SilentlyContinue"      # Invoke-WebRequest is 10x faster without the bar
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Here    = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root    = Join-Path $env:USERPROFILE ".ai_toolbox"
$MF      = Join-Path $Root "miniforge3"
$EnvName = "studio-toolbox"
$PyVer   = "3.12"
$Needs   = "torch, cv2, numpy, PIL, OpenEXR"

function Step($t) { Write-Host ""; Write-Host $t -ForegroundColor White }
function Die($t) {
    Write-Host ""; Write-Host $t -ForegroundColor Red; Write-Host ""
    if (-not $env:CI) { Read-Host "Press Enter to close" }; exit 1
}

New-Item -ItemType Directory -Force -Path $Root | Out-Null
$Host.UI.RawUI.WindowTitle = "Studio Toolbox - Python setup"
Write-Host "=============================================="
Write-Host "  Studio Toolbox - Python setup"
Write-Host "=============================================="
Write-Host "This takes 10-20 minutes and a few GB of disk (mostly torch)."
Write-Host "Everything goes into your user folder; no administrator rights."

# ── 1. conda ─────────────────────────────────────────────────────────
$cands = @(
    (Join-Path $MF "Scripts\conda.exe"),
    (Join-Path $env:USERPROFILE "miniforge3\Scripts\conda.exe"),
    (Join-Path $env:USERPROFILE "miniconda3\Scripts\conda.exe"),
    (Join-Path $env:USERPROFILE "anaconda3\Scripts\conda.exe"),
    (Join-Path $env:ProgramData "miniforge3\Scripts\conda.exe"),
    (Join-Path $env:ProgramData "miniconda3\Scripts\conda.exe"),
    (Join-Path $env:ProgramData "anaconda3\Scripts\conda.exe"),
    $env:CONDA_EXE
)
$conda = $cands | Where-Object { $_ -and (Test-Path $_) } | Select-Object -First 1

if (-not $conda) {
    Step "1/4  Installing Miniforge (conda) into $MF"
    $url  = "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe"
    $inst = Join-Path $Root "Miniforge3-installer.exe"
    Write-Host "Downloading $url"
    try { Invoke-WebRequest -Uri $url -OutFile $inst -UseBasicParsing }
    catch { Die "Download failed. Is the PC online?  ($($_.Exception.Message))" }
    # NSIS wants /D= last and unquoted, even with spaces in the path.
    $p = Start-Process -FilePath $inst -Wait -PassThru -ArgumentList `
        "/InstallationType=JustMe /RegisterPython=0 /AddToPath=0 /S /D=$MF"
    Remove-Item $inst -ErrorAction SilentlyContinue
    $conda = Join-Path $MF "Scripts\conda.exe"
    if (-not (Test-Path $conda)) { Die "Miniforge install failed (exit $($p.ExitCode))." }
} else {
    Step "1/4  conda found: $conda"
}

# The env lives beside whichever conda is used.
$CondaRoot = Split-Path -Parent (Split-Path -Parent $conda)
$Prefix    = Join-Path $CondaRoot "envs\$EnvName"
$Py        = Join-Path $Prefix "python.exe"

# ── 2. env with Python + ffmpeg + git ────────────────────────────────
if (Test-Path $Py) {
    Step "2/4  env exists: $Prefix"
} else {
    Step "2/4  Creating env $EnvName (Python $PyVer, ffmpeg, git)"
    & $conda create -y -p $Prefix -c conda-forge "python=$PyVer" ffmpeg git
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Py)) { Die "conda create failed." }
}
if (-not (Test-Path (Join-Path $Prefix "Library\bin\ffmpeg.exe"))) {
    Write-Host "Adding ffmpeg and git to the env..."
    & $conda install -y -p $Prefix -c conda-forge ffmpeg git
    if ($LASTEXITCODE -ne 0) { Write-Host "ffmpeg install failed - the Setup tab can retry." -ForegroundColor Yellow }
}

# ── 3. packages ──────────────────────────────────────────────────────
Step "3/4  Installing Python packages (torch is the big one, be patient)"
& $Py -m pip install --upgrade pip | Out-Null
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    Write-Host "Nvidia GPU found: torch for CUDA."
    & $Py -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cu126
} else {
    Write-Host "No Nvidia GPU found: torch for the CPU (models run, slowly)."
    & $Py -m pip install --upgrade torch torchvision
}
if ($LASTEXITCODE -ne 0) { Die "torch install failed. Scroll up for the error." }
& $Py -m pip install --upgrade opencv-python numpy pillow OpenEXR fal-client onnxruntime transformers
if ($LASTEXITCODE -ne 0) { Die "pip install failed. Scroll up for the error." }

# ── 4. verify + remember ─────────────────────────────────────────────
Step "4/4  Checking"
& $Py -c "import torch, cv2, numpy, PIL, OpenEXR; print('torch', torch.__version__, '- CUDA' if torch.cuda.is_available() else '- CPU')"
if ($LASTEXITCODE -ne 0) { Die "The env is missing something ($Needs). Scroll up for the error." }
[IO.File]::WriteAllText((Join-Path $Root "python"), $Py)
Write-Host "OK - $Needs all import."
Write-Host "Remembered $Py"

Write-Host ""
Write-Host "Python setup done." -ForegroundColor Green
if ($OpenApp -and (Test-Path (Join-Path $Here "launch.ps1"))) {
    Write-Host "Opening Studio Toolbox Nodes..."
    Start-Process powershell.exe -WindowStyle Hidden -ArgumentList `
        "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File `"$(Join-Path $Here 'launch.ps1')`""
    Start-Sleep -Seconds 2
} else {
    Write-Host "Open Studio Toolbox Nodes from the Start menu. Then on its Setup"
    Write-Host "page press Install for the parts you use (RIFE, Real-ESRGAN, SAM 3)."
    Write-Host ""
    Read-Host "Press Enter to close this window"
}

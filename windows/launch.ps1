# Studio Toolbox Nodes — Windows launcher (what the Start-menu shortcut runs).
#
# The same idea as the Mac app's launcher: no frozen build, the app runs
# from its .py files on a Python that has its libraries. That Python is
# the one setup_python.ps1 remembered in %USERPROFILE%\.ai_toolbox\python;
# failing that, an existing conda env that can import them. None found:
# offer the one-time setup.
$Here = Split-Path -Parent $MyInvocation.MyCommand.Path
$Root = Join-Path $env:USERPROFILE ".ai_toolbox"
$Remember = Join-Path $Root "python"
$App = Join-Path $Here "ai_toolbox.py"
if (-not (Test-Path $App)) {
    # (run from the repo's windows\ folder: the app is one level up)
    $Up = Split-Path -Parent $Here
    if (Test-Path (Join-Path $Up "ai_toolbox.py")) { $Here = $Up; $App = Join-Path $Up "ai_toolbox.py" }
}

function Usable($p) {
    if (-not $p -or -not (Test-Path $p)) { return $false }
    & $p -c "import torch, cv2, numpy, PIL" 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
}

function Find-Python {
    if (Test-Path $Remember) {
        $p = ([IO.File]::ReadAllText($Remember)).Trim()
        if ($p -and (Test-Path $p)) { return $p }      # trusted: checked when it was set up
    }
    $cands = @()
    if ($env:CONDA_PREFIX) { $cands += (Join-Path $env:CONDA_PREFIX "python.exe") }
    foreach ($r in @("$env:USERPROFILE\.ai_toolbox\miniforge3", "$env:USERPROFILE\miniforge3",
                     "$env:USERPROFILE\miniconda3", "$env:USERPROFILE\anaconda3")) {
        $cands += (Join-Path $r "envs\studio-toolbox\python.exe")
    }
    foreach ($c in $cands) {
        if (Usable $c) {
            New-Item -ItemType Directory -Force -Path $Root | Out-Null
            [IO.File]::WriteAllText($Remember, $c)
            return $c
        }
    }
    return $null
}

$py = Find-Python
if (-not $py) {
    Add-Type -AssemblyName System.Windows.Forms
    $msg = "Studio Toolbox Nodes needs its own Python (torch, OpenCV, OpenEXR...).`n`n" +
           "Set it up now? A window installs it into your user folder: about " +
           "10-20 minutes and a few GB. Nothing else on this PC is touched."
    $r = [System.Windows.Forms.MessageBox]::Show($msg, "Studio Toolbox Nodes", "OKCancel", "Question")
    if ($r -ne "OK") { exit 1 }
    Start-Process powershell.exe -Wait -ArgumentList `
        "-NoProfile -ExecutionPolicy Bypass -File `"$(Join-Path $PSScriptRoot 'setup_python.ps1')`""
    $py = Find-Python
    if (-not $py) { exit 1 }
}

# pythonw: no console window behind the app. What it prints goes to a
# log, for when something goes wrong.
$pyw = Join-Path (Split-Path -Parent $py) "pythonw.exe"
if (-not (Test-Path $pyw)) { $pyw = $py }
New-Item -ItemType Directory -Force -Path $Root | Out-Null
Start-Process -FilePath $pyw -WorkingDirectory $Here `
    -ArgumentList "`"$App`"" `
    -RedirectStandardError (Join-Path $Root "app_errors.log") `
    -RedirectStandardOutput (Join-Path $Root "app_output.log")

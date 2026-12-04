$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Venv = Join-Path $Root ".venv"
$Python = Join-Path $Venv "Scripts\python.exe"

foreach ($Tool in @("ffmpeg", "ffprobe")) {
    if (-not (Get-Command $Tool -ErrorAction SilentlyContinue)) {
        throw "FFmpeg was not found on PATH. Install it and reopen PowerShell."
    }
}

if (-not (Test-Path $Python)) {
    if (-not (Get-Command py.exe -ErrorAction SilentlyContinue)) {
        throw "Install Python 3.11 for Windows with the Python launcher, then reopen PowerShell."
    }
    & py -3.11 -m venv $Venv
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the virtual environment. Check that Python 3.11 is installed."
    }
}

& $Python -m pip install -r (Join-Path $Root "requirements.txt")
if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed."
}
& $Python (Join-Path $Root "app.py")

$ErrorActionPreference = "Stop"

$ArcEnvironment = Join-Path $PSScriptRoot ".venv-arc"
$ArcPython = Join-Path $ArcEnvironment "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $ArcPython)) {
    & py -3.11 -m venv $ArcEnvironment
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the Intel environment. Check that Python 3.11 is installed."
    }
}

& $ArcPython -m pip install --index-url https://download.pytorch.org/whl/xpu "torch==2.8.0+xpu" "torchaudio==2.8.0+xpu"
if ($LASTEXITCODE -ne 0) {
    throw "PyTorch for Intel GPU installation failed."
}
& $ArcPython -m pip install "demucs==4.0.1" "soundfile==0.12.1"
if ($LASTEXITCODE -ne 0) {
    throw "Intel Demucs dependencies could not be installed."
}
& $ArcPython -I -c "import torch; print(torch.xpu.get_device_name(0)); torch.ones(1, device='xpu').cpu()"
if ($LASTEXITCODE -ne 0) {
    throw "PyTorch could not run on the Intel GPU. Check the GPU driver."
}

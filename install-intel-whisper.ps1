$ErrorActionPreference = "Stop"

$Environment = Join-Path $PSScriptRoot ".venv-openvino"
$Python = Join-Path $Environment "Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    & py -3.11 -m venv $Environment
    if ($LASTEXITCODE -ne 0) {
        throw "Could not create the Whisper environment. Check that Python 3.11 is installed."
    }
}

& $Python -m pip install "openvino-genai==2026.5.0.0" "huggingface-hub==2.5.0"
if ($LASTEXITCODE -ne 0) {
    throw "OpenVINO Whisper installation failed."
}
& $Python -I -c "import openvino as ov; from openvino_genai import ASRPipeline; core = ov.Core(); print(core.get_property('GPU', 'FULL_DEVICE_NAME'))"
if ($LASTEXITCODE -ne 0) {
    throw "OpenVINO could not find an Intel GPU. Check the graphics driver."
}

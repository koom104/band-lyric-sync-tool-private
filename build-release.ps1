param(
    [ValidatePattern('^\d+\.\d+\.\d+$')]
    [string]$Version = "0.6.4",
    [string]$CompilerPath,
    [switch]$SkipDependencies,
    [switch]$SkipArchive,
    [switch]$SkipInstaller
)

$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BuildRoot = Join-Path $Root "build"
$PortableRoot = Join-Path $BuildRoot "BandLyricSync-portable"
$RuntimeRoot = Join-Path $PortableRoot "runtime"
$SitePackages = Join-Path $RuntimeRoot "Lib\site-packages"
$OpenVinoRoot = Join-Path $PortableRoot "runtime-openvino"
$OpenVinoPackages = Join-Path $OpenVinoRoot "Lib\site-packages"
$ReleaseRoot = Join-Path $Root "release"
$CacheRoot = Join-Path $BuildRoot "cache"
$DevPython = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $DevPython)) {
    throw "Development virtual environment was not found: $DevPython"
}

New-Item -ItemType Directory -Force -Path $BuildRoot, $ReleaseRoot, $CacheRoot | Out-Null

function Assert-ContainedPath([string]$Path, [string]$Parent) {
    $Item = Get-Item -LiteralPath $Path -Force
    $Prefix = (Resolve-Path -LiteralPath $Parent).Path.TrimEnd('\') + '\'
    if ($Item.LinkType -or -not $Item.FullName.StartsWith($Prefix, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to operate on an unexpected build path: $($Item.FullName)"
    }
}

function Expand-PythonRuntime([string]$Archive, [string]$Target) {
    New-Item -ItemType Directory -Force -Path (Join-Path $Target "Lib\site-packages") | Out-Null
    Expand-Archive -LiteralPath $Archive -DestinationPath $Target -Force
    $PathConfig = Join-Path $Target "python311._pth"
    $PathLines = Get-Content -LiteralPath $PathConfig
    $PathLines -replace "^#import site$", "import site" | Set-Content -LiteralPath $PathConfig -Encoding ASCII
    foreach ($RuntimeDll in @("msvcp140.dll", "msvcp140_1.dll", "msvcp140_2.dll",
                              "msvcp140_atomic_wait.dll", "msvcp140_codecvt_ids.dll", "vcomp140.dll")) {
        Copy-Item -LiteralPath (Join-Path "$env:WINDIR\System32" $RuntimeDll) -Destination $Target -ErrorAction Stop
    }
}

if (-not $SkipDependencies) {
    if (Test-Path -LiteralPath $PortableRoot) {
        Assert-ContainedPath $PortableRoot $BuildRoot
        Remove-Item -LiteralPath $PortableRoot -Recurse -Force
    }

    $PythonArchive = Join-Path $CacheRoot "python-3.11.9-embed-amd64.zip"
    if (-not (Test-Path -LiteralPath $PythonArchive)) {
        Invoke-WebRequest `
            -Uri "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip" `
            -OutFile $PythonArchive
    }
    Expand-PythonRuntime $PythonArchive $RuntimeRoot
    Expand-PythonRuntime $PythonArchive $OpenVinoRoot

    $Wheels = Join-Path $CacheRoot "cuda-wheels"
    New-Item -ItemType Directory -Force -Path $Wheels | Out-Null
    & $DevPython -m pip download --disable-pip-version-check --no-deps --dest $Wheels `
        --index-url https://download.pytorch.org/whl/cu128 "torch==2.8.0+cu128" "torchaudio==2.8.0+cu128"
    if ($LASTEXITCODE -ne 0) {
        throw "CUDA runtime download failed."
    }
    $TorchWheel = Join-Path $Wheels "torch-2.8.0+cu128-cp311-cp311-win_amd64.whl"
    $AudioWheel = Join-Path $Wheels "torchaudio-2.8.0+cu128-cp311-cp311-win_amd64.whl"

    & $DevPython -m pip install `
        --disable-pip-version-check `
        --upgrade `
        --target $SitePackages `
        pip "ctranslate2==4.9.1" $TorchWheel $AudioWheel `
        -r (Join-Path $Root "requirements-core.txt")
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency installation failed."
    }

    # PySoundFile is a legacy Sync Toolbox dependency that installs the same
    # soundfile.py module. Reinstall the pinned modern package last.
    & $DevPython -m pip install `
        --disable-pip-version-check `
        --upgrade `
        --force-reinstall `
        --no-deps `
        --target $SitePackages `
        "soundfile==0.12.1"
    if ($LASTEXITCODE -ne 0) {
        throw "SoundFile compatibility repair failed."
    }

    & $DevPython -m pip install --disable-pip-version-check --target $OpenVinoPackages `
        pip "openvino-genai==2026.5.0.0" "huggingface-hub==2.5.0"
    if ($LASTEXITCODE -ne 0) {
        throw "OpenVINO runtime installation failed."
    }
}

foreach ($PrefixDirectory in @("Library", "share")) {
    $TargetInstalledPath = Join-Path $SitePackages $PrefixDirectory
    $RuntimePrefixPath = Join-Path $RuntimeRoot $PrefixDirectory
    if (Test-Path -LiteralPath $TargetInstalledPath) {
        Assert-ContainedPath $TargetInstalledPath $SitePackages
        if (Test-Path -LiteralPath $RuntimePrefixPath) {
            Assert-ContainedPath $RuntimePrefixPath $RuntimeRoot
            Remove-Item -LiteralPath $RuntimePrefixPath -Recurse -Force
        }
        Move-Item -LiteralPath $TargetInstalledPath -Destination $RuntimePrefixPath
    }
}

New-Item -ItemType Directory -Force -Path `
    (Join-Path $PortableRoot "app"), `
    (Join-Path $PortableRoot "bin") | Out-Null

Copy-Item -LiteralPath (Join-Path $Root "app.py") -Destination (Join-Path $PortableRoot "app\app.py") -Force
Copy-Item -LiteralPath (Join-Path $Root "openvino_asr.py") -Destination (Join-Path $PortableRoot "app\openvino_asr.py") -Force
Copy-Item -LiteralPath (Join-Path $Root "packaging\launcher.py") -Destination (Join-Path $PortableRoot "app\launcher.py") -Force
Copy-Item -LiteralPath (Join-Path $Root "README.md") -Destination (Join-Path $PortableRoot "README.md") -Force
Copy-Item -LiteralPath (Join-Path $Root "THIRD_PARTY_NOTICES.txt") -Destination (Join-Path $PortableRoot "THIRD_PARTY_NOTICES.txt") -Force

$FontRoot = Join-Path $Root "packaging\fonts"
if (Test-Path -LiteralPath $FontRoot -PathType Container) {
    $PortableFonts = Join-Path $PortableRoot "fonts"
    New-Item -ItemType Directory -Force -Path $PortableFonts | Out-Null
    Copy-Item -Path (Join-Path $FontRoot "*.otf"), (Join-Path $FontRoot "*.ttf") -Destination $PortableFonts -Force -ErrorAction SilentlyContinue
}

foreach ($ToolName in @("ffmpeg", "ffprobe")) {
    $Command = Get-Command $ToolName -ErrorAction Stop
    $CommandItem = Get-Item -LiteralPath $Command.Source
    $ToolSource = if ($CommandItem.Target) { $CommandItem.Target } else { $CommandItem.FullName }
    Copy-Item -LiteralPath $ToolSource -Destination (Join-Path $PortableRoot "bin\$ToolName.exe") -Force
    if ($ToolName -eq "ffmpeg") {
        $ToolRoot = (Get-Item -LiteralPath $ToolSource).Directory.Parent.FullName
        foreach ($Notice in @("LICENSE", "LICENSE.txt", "README.txt")) {
            $NoticeSource = Join-Path $ToolRoot $Notice
            if (Test-Path -LiteralPath $NoticeSource -PathType Leaf) {
                Copy-Item -LiteralPath $NoticeSource -Destination (Join-Path $PortableRoot "bin\FFmpeg-$Notice") -Force
            }
        }
    }
}

$LauncherOutput = Join-Path $PortableRoot "BandLyricSync.exe"
if (Test-Path -LiteralPath $LauncherOutput) {
    Remove-Item -LiteralPath $LauncherOutput -Force
}
$Csc = "${env:WINDIR}\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path -LiteralPath $Csc)) {
    throw "Windows C# compiler was not found: $Csc"
}
& $Csc `
    /nologo `
    /codepage:65001 `
    /target:winexe `
    /optimize+ `
    "/out:$LauncherOutput" `
    /reference:System.dll `
    /reference:System.Windows.Forms.dll `
    (Join-Path $Root "packaging\Launcher.cs")
if ($LASTEXITCODE -ne 0) {
    throw "Native launcher compilation failed."
}

@"
@echo off
start "" "%~dp0runtime\pythonw.exe" "%~dp0app\launcher.py"
"@ | Set-Content -LiteralPath (Join-Path $PortableRoot "Launch Band Lyric Sync.cmd") -Encoding ASCII

@"
Band Lyric Sync $Version

실행:
  BandLyricSync.exe

사용자 데이터:
  %LOCALAPPDATA%\BandLyricSync

GPU:
  NVIDIA CUDA와 Intel Arc 음성 인식 라이브러리가 포함되어 있습니다.
  지원되는 그래픽 드라이버는 Windows 또는 제조사의 도구로 설치하세요.
  Intel Arc 음성 인식은 정렬 탭에서 선택할 수 있습니다.
  GPU를 사용할 수 없으면 CPU로 처리합니다.

모델:
  Whisper 및 Demucs 모델은 최초 사용 시 다운로드됩니다.
"@ | ForEach-Object {
    [IO.File]::WriteAllText((Join-Path $PortableRoot "DISTRIBUTION.txt"), $_, [Text.UTF8Encoding]::new($true))
}

$CudaLibraries = Join-Path $SitePackages "torch\lib"
$env:PATH = @((Join-Path $PortableRoot "bin"), $CudaLibraries, $env:PATH) -join [IO.Path]::PathSeparator
$env:BAND_LYRIC_SYNC_DATA_DIR = Join-Path $BuildRoot "validation-data"
& (Join-Path $RuntimeRoot "python.exe") -c "import gradio, torch, demucs, stable_whisper, synctoolbox, soundfile, faster_whisper; assert torch.version.cuda == '12.8' and hasattr(soundfile, 'SoundFileRuntimeError'); print('runtime-ok', torch.__version__, torch.cuda.is_available(), soundfile.__version__)"
if ($LASTEXITCODE -ne 0) {
    throw "Portable runtime import validation failed."
}
& (Join-Path $RuntimeRoot "python.exe") -m pip check
if ($LASTEXITCODE -ne 0) {
    throw "Portable runtime dependency validation failed."
}
foreach ($Library in @("cublas64_12.dll", "cublasLt64_12.dll", "cudnn64_9.dll")) {
    if (-not (Test-Path -LiteralPath (Join-Path $CudaLibraries $Library) -PathType Leaf)) {
        throw "A required CUDA DLL is missing: $Library"
    }
}
& (Join-Path $OpenVinoRoot "python.exe") -c "from openvino_genai import ASRPipeline; import openvino as ov; print('openvino-runtime-ok', ov.Core().available_devices)"
if ($LASTEXITCODE -ne 0) {
    throw "OpenVINO runtime validation failed."
}

$VideoExcludes = @('mp4', 'mov', 'mkv', 'webm', 'avi', 'wmv', 'm4v', 'mts', 'mpeg', 'mpg') | ForEach-Object { "--exclude=*.$_" }
$PortableArchive = Join-Path $ReleaseRoot "BandLyricSync-$Version-portable-win64.zip"
if (-not $SkipArchive) {
    if (Test-Path -LiteralPath $PortableArchive) {
        Remove-Item -LiteralPath $PortableArchive -Force
    }
    & tar.exe -a -c -f $PortableArchive @VideoExcludes -C $BuildRoot "BandLyricSync-portable"
    if ($LASTEXITCODE -ne 0) {
        throw "Portable archive creation failed."
    }
}

if (-not $SkipInstaller) {
    $Iscc = if ($CompilerPath) { Get-Item -LiteralPath $CompilerPath } else {
        Get-Command iscc.exe -ErrorAction SilentlyContinue
    }
    if (-not $Iscc) {
        $DefaultIscc = "${env:LOCALAPPDATA}\Programs\Inno Setup 7\ISCC.exe"
        if (Test-Path -LiteralPath $DefaultIscc) {
            $Iscc = Get-Item -LiteralPath $DefaultIscc
        }
    }
    if (-not $Iscc) {
        throw "Inno Setup compiler (ISCC.exe) was not found."
    }
    $IsccPath = if ($Iscc.Source) { $Iscc.Source } else { $Iscc.FullName }
    $InstallerStaging = Join-Path $BuildRoot "installer-output"
    New-Item -ItemType Directory -Force -Path $InstallerStaging | Out-Null
    $PayloadArchive = Join-Path $InstallerStaging "payload.zip"
    $PayloadInputs = @(Get-ChildItem -LiteralPath $PortableRoot -Name)
    Write-Host "Compressing the installer payload."
    & tar.exe -a -c -f $PayloadArchive --options "zip:compression-level=1" @VideoExcludes `
        --exclude "__pycache__" --exclude "*.pyc" `
        --exclude "runtime/Lib/site-packages/torch/include" `
        --exclude "runtime/Lib/site-packages/torch/lib/*.lib" `
        -C $PortableRoot @PayloadInputs
    if ($LASTEXITCODE -ne 0) {
        throw "Installer payload creation failed."
    }
    $PayloadSize = & $DevPython -I -c "import sys, zipfile; files=zipfile.ZipFile(sys.argv[1]).infolist(); assert not any(f.filename.startswith('./') for f in files); print(sum(f.file_size for f in files))" $PayloadArchive
    if ($LASTEXITCODE -ne 0 -or $PayloadSize -notmatch '^\d+$' -or [long]$PayloadSize -le 0) {
        throw "Installer payload could not be verified."
    }
    Write-Host "Compiling the Windows installer."
    $FontRoot = Join-Path $Root "packaging\fonts"
    $IsccArgs = @(
        "/Qp",
        "/DAppVersion=$Version",
        "/DSourceRoot=$PortableRoot",
        "/DOutputRoot=$InstallerStaging",
        "/DPayloadArchive=$PayloadArchive",
        "/DPayloadSize=$PayloadSize"
    )
    if (Test-Path -LiteralPath $FontRoot) {
        $IsccArgs += "/DFontRoot=$FontRoot"
    }
    $IsccArgs += (Join-Path $Root "packaging\BandLyricSync.iss")
    & $IsccPath @IsccArgs
    if ($LASTEXITCODE -ne 0) {
        throw "Installer creation failed."
    }
    $InstallerName = "BandLyricSync-Setup-$Version-win64.exe"
    Get-ChildItem -LiteralPath $InstallerStaging -File | Where-Object {
        $_.Name -eq $InstallerName -or $_.Name -like "BandLyricSync-Setup-$Version-win64-*.bin"
    } | ForEach-Object {
        Move-Item -LiteralPath $_.FullName -Destination $ReleaseRoot -Force
    }
}

$Artifacts = @(Get-ChildItem -LiteralPath $ReleaseRoot -File | Where-Object {
    (-not $SkipInstaller -and ($_.Name -eq "BandLyricSync-Setup-$Version-win64.exe" -or $_.Name -like "BandLyricSync-Setup-$Version-win64-*.bin")) -or
    (-not $SkipArchive -and $_.Name -eq "BandLyricSync-$Version-portable-win64.zip")
} | ForEach-Object {
    [PSCustomObject]@{
        Name = $_.Name
        Size = $_.Length
        Sha256 = (Get-FileHash -LiteralPath $_.FullName -Algorithm SHA256).Hash
    }
})
if ($Artifacts.Count) {
    ConvertTo-Json -InputObject $Artifacts | Set-Content -LiteralPath (Join-Path $ReleaseRoot "release-manifest.json") -Encoding UTF8
    $Artifacts | Format-Table -AutoSize
}

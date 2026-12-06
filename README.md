# Band Lyric Sync Tool

밴드 공연 영상을 입력하고, 붙여넣은 가사를 줄 단위로 싱크해 `ASS`, `SRT`, 자막 입힌 `MP4`를 만드는 로컬 웹앱입니다.

## Windows 설치

Windows 10/11 x64에서 `BandLyricSync-Setup-0.4.1-win64.exe`를 실행한 뒤 시작 메뉴의 **Band Lyric Sync**를 엽니다. Python이나 FFmpeg를 따로 설치할 필요는 없습니다. 기본 브라우저에서 열리지만 서버와 영상 처리는 이 PC에서 실행됩니다.

- Whisper와 Demucs 모델은 처음 사용할 때 인터넷에서 자동으로 다운로드됩니다. LRCLIB 및 YouTube 조회에도 인터넷이 필요합니다.
- 지원되는 NVIDIA GPU의 CUDA와 Intel Arc의 OpenVINO, Quick Sync를 사용할 수 있습니다. GPU 가속에는 호환 드라이버가 필요합니다. Intel Arc용 Demucs 가속은 별도 소스 설정이며, 설치본에서는 Intel PC의 보컬 분리에 CPU를 사용합니다.
- 작업 결과, 캐시, 로그는 `%LOCALAPPDATA%\BandLyricSync`에 저장됩니다.

## 소스로 실행

GitHub 릴리스의 소스 ZIP을 압축 해제하고, Windows x64용 Python 3.11과 FFmpeg를 설치합니다. Python 설치 시 Python Launcher를 포함하고, `ffmpeg`와 `ffprobe`를 PATH에서 실행할 수 있어야 합니다.

소스 폴더에서 PowerShell을 열고 실행합니다. 처음 실행할 때 필요한 패키지가 설치됩니다.

```powershell
cd band-lyric-sync-tool
.\run.ps1
```

브라우저에 표시되는 로컬 주소를 열면 됩니다.
이미 실행 중이면 [http://127.0.0.1:7860](http://127.0.0.1:7860)으로 접속하면 됩니다.

## Windows 설치본 빌드

개발 환경에서 설치본과 portable 압축 파일을 만들려면:

```powershell
.\build-release.ps1 -Version 0.4.1 -SkipArchive -CompilerPath 'C:\Path\To\ISCC.exe'
```

- 설치본: `release/BandLyricSync-Setup-0.4.1-win64.exe`
- Portable ZIP도 만들려면 `-SkipArchive`를 빼고 실행합니다.
- 큰 설치 파일 하나로 빌드하려면 Inno Setup 7 x64 컴파일러를 사용합니다. 개발 PC에서만 필요합니다.
- 패키징 시 Python, FFmpeg, CUDA 12.8 PyTorch와 cuDNN 9, OpenVINO를 포함합니다.

## Intel Arc 가속

- FFmpeg에 Intel Quick Sync 인코더가 있으면 자막 MP4 저장에 `h264_qsv`를 사용합니다. 지원되는 NVIDIA 인코더를 먼저 확인하고, 둘 다 사용할 수 없으면 CPU로 인코딩합니다.
- 지원되는 Windows 11 Intel Arc PC에서는 소스 폴더에서 `.\install-intel-arc.ps1`을 한 번 실행한 뒤 앱을 다시 시작하면 Demucs가 Arc를 사용합니다. 이 스크립트는 기존 Python 환경과 별도로 `.venv-arc`에 PyTorch XPU를 설치합니다. [지원되는 Intel GPU와 드라이버](https://docs.pytorch.org/docs/2.8/notes/get_start_xpu.html)
- Intel 보컬 분리 환경을 다른 위치에 설치했다면 `BAND_LYRIC_SYNC_XPU_PYTHON`에 해당 환경의 `python.exe` 절대 경로를 지정합니다. GPU에서 분리가 실패하면 CPU로 재시도합니다.
- 공연 보컬 인식도 가속하려면 `.\install-intel-whisper.ps1`을 한 번 실행한 뒤, **정렬 → 공연 보컬 인식 → Intel Arc GPU (OpenVINO)**를 선택합니다. 처음 사용하는 모델은 다운로드 및 GPU 컴파일에 시간이 걸립니다. 기존 Whisper(CUDA/CPU)가 기본값이며 OpenVINO에서 실패해도 기존 경로로 실행됩니다. 다른 위치에 설치한 경우 `BAND_LYRIC_SYNC_OPENVINO_PYTHON`으로 Python 실행 파일을 지정할 수 있습니다.

## 사용 흐름

생성 중 **작업 중단**을 누르면 현재 탭의 자막 작업을 중단합니다. 이전에 완성된 결과는 그대로 남습니다.

**스타일**의 설치된 글꼴 목록에서 이 PC의 글꼴을 검색할 수 있습니다. **자막 위치 → 직접 배치**에서 가로·세로 위치를 0.1% 단위로 조절하고, 자막의 기준점을 지정할 수 있습니다. 위치와 글꼴은 ASS 및 자막을 입힌 MP4에 적용되며, SRT에는 가사와 시간만 저장됩니다.

**공연 보컬 기준점** 모드는 입력 LRC와 입력 가사에 일치하는 LRCLIB 시간을 우선합니다. 원곡 파일과 URL을 모두 비우면 입력한 아티스트와 곡 제목으로 YouTube 공식 음원을 찾습니다. 공식 후보가 여러 개면 작업 상태 아래에서 버전을 고른 뒤 다시 생성합니다. 직접 넣은 파일이나 URL은 교체하지 않습니다.

시간 가사가 없고 원곡이 있으면, 원곡에서 LRC 초안을 만든 뒤 오디오를 비교해 공연에 옮깁니다. 타임라인의 **검토 필요**와 CSV에서 이유를 확인할 수 있습니다. 배치할 수 없는 줄은 검토 목록에만 남고, 배치된 검토 대상은 영상과 ASS에서 노란색으로 표시됩니다. 원곡을 찾지 못하면 기존의 공연 보컬 직접 정렬을 사용합니다.

1. 공연 영상 파일을 업로드합니다.
2. 아티스트/곡 제목을 입력합니다.
3. 가사를 붙여넣습니다.
   - 일반 가사: 자동으로 줄 단위 싱크를 시도합니다.
   - LRC 형식: `[01:23.45]가사` 타임스탬프를 초기 탐색에 사용합니다.
   - 가사나 번역을 여러 줄로 표시하려면 같은 자막 블록 안에 이어서 입력하세요.
4. 폰트, 크기, 위치, 색상, 테두리 등을 지정합니다.
   - 스타일 탭에서 미리 볼 수 있으며, 스타일은 ASS와 자막을 입힌 MP4에 적용됩니다. SRT에는 가사와 시간만 저장됩니다.
5. 자막을 생성하고 결과 영상에서 타임라인을 검토합니다. 타임라인에서 행을 선택하면 MP4 미리보기가 해당 시점으로 이동합니다. `ASS`, `SRT`, 자막 입힌 `MP4`를 저장할 수 있습니다.

## 정확도 메모

- 기본 `공연 보컬 기준점` 모드는 공연의 단어 시각을 빈 줄로 구분한 가사 또는 LRC와 대조합니다. 원곡 파일이나 URL은 초기 시간축을 잡는 데 쓰며, 시간이 있는 LRC만으로도 실행할 수 있습니다.
- 초반의 원곡-공연 시간차가 뒤쪽의 안정된 시간차와 크게 다를 때만 공연 보컬의 첫 최대 5줄을 두 구간에서 다시 정렬합니다. 일치하는 줄만 보정하고, 시각을 확인하지 못한 줄은 검토로 표시합니다. 뒤쪽 자막 시간은 이 보정으로 이동하지 않습니다.
- 구간 보간은 가까이 있는 두 보컬 기준점 사이에서만 적용합니다. 타임라인의 `검토 필요`에는 보간된 줄과 참조 시각을 유지한 줄을 표시합니다.
- 이전 방식과 비교하려면 정렬 탭의 `기존 레퍼런스 DTW`를 선택합니다.

- `Reference audio DTW`는 빈 줄로 나눈 모든 입력 가사 블록을 각각 별도 자막으로 보존합니다.
- `Find LRCLIB match`는 오타와 괄호 표기를 보정하고, YouTube 공식 음원의 아티스트·곡 메타데이터까지 사용해 입력란을 자동완성합니다.
- LRCLIB에 동기화 가사가 정말 없으면 공식 음원의 분리된 보컬을 Whisper로 강제정렬해 자동으로 대체합니다.
- 입력한 YouTube 음원의 길이가 공연과 크게 다르면 아티스트/곡명으로 길이가 맞는 후보를 자동 선택합니다.
- 전체 가사가 실수로 두 번 붙여넣어진 경우 한 복사본만 자동으로 사용합니다.
- LRC의 내용 없는 타임스탬프도 절/간주 경계로 사용해 이전 가사가 오래 남지 않게 합니다.
- 반복 후렴을 잘못 연결하지 않도록 DTW의 진행 속도와 탐색 범위를 제한합니다.
- 전조를 12개 반음 후보에서 자동 탐색하고, 크로마와 피치 온셋을 결합한 다중 해상도 DTW를 사용합니다.
- 새 다중 해상도 정렬과 기존 정렬을 함께 채점해 더 안정적인 시간축을 자동 선택합니다.
- `Separate vocals first`를 켠 Reference DTW 모드는 공연 보컬을 겹치는 구간으로 두 번 강제정렬하고, 두 결과가 합의하는 가사 줄만 추가로 보정합니다.
- 호환되는 NVIDIA GPU 및 드라이버가 있고 PyTorch에서 CUDA가 활성화되면 Demucs 보컬 분리에 GPU를 사용합니다.
- 공연 보컬 기준점 모드의 Faster Whisper도 NVIDIA 가속을 시도합니다. GPU 실행에는 설치된 CTranslate2 버전과 맞는 CUDA, cuBLAS, cuDNN 라이브러리가 필요합니다. GPU 실행이 실패하면 CPU로 재시도합니다. [Faster Whisper GPU 요구 사항](https://github.com/SYSTRAN/faster-whisper#gpu)
- DTW 특징 추출과 시간 경로 계산은 CPU에서 실행합니다.
- 밴드 공연 음원은 악기/관객 소리 때문에 자동 싱크가 흔들릴 수 있습니다.
- `Separate vocals first`를 켜면 Demucs로 보컬을 분리한 뒤 정렬해서 정확도가 좋아질 수 있지만 시간이 더 걸립니다.
- 첫 사용 시 Whisper/Demucs 모델 파일을 추가로 다운로드할 수 있습니다.
- 가장 안정적인 입력은 사용자가 직접 확인한 정확한 가사입니다.

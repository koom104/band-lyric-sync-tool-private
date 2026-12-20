#define AppName "Band Lyric Sync"
#define AppPublisher "koom104"
#ifndef AppVersion
  #define AppVersion "0.6.3"
#endif
#ifndef SourceRoot
  #define SourceRoot "..\build\BandLyricSync-portable"
#endif
#ifndef OutputRoot
  #define OutputRoot "..\release"
#endif

[Setup]
#ifdef VerificationOnly
AppId=BandLyricSync-ArchiveVerification
CreateUninstallRegKey=no
Uninstallable=no
#else
AppId={{65A5E8F3-891E-4BE4-A6FB-E1A74E8B5D09}
#endif
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher={#AppPublisher}
VersionInfoVersion={#AppVersion}
VersionInfoProductName={#AppName}
MinVersion=10.0
DefaultDirName={localappdata}\Programs\BandLyricSync
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupArchitecture=x64
OutputDir={#OutputRoot}
OutputBaseFilename=BandLyricSync-Setup-{#AppVersion}-win64
DiskSpanning=yes
DiskSliceSize=1800000000
SlicesPerDisk=1
Compression=lzma2/fast
ArchiveExtraction=full
WizardStyle=modern
InfoBeforeFile={#SourceRoot}\DISTRIBUTION.txt
UninstallDisplayIcon={app}\BandLyricSync.exe
CloseApplications=yes
RestartApplications=no

[Files]
Source: "{#PayloadArchive}"; DestDir: "{tmp}"; DestName: "band-lyric-sync.zip"; Flags: deleteafterinstall ignoreversion nocompression
Source: "{tmp}\band-lyric-sync.zip"; DestDir: "{app}"; ExternalSize: {#PayloadSize}; Flags: external extractarchive ignoreversion recursesubdirs createallsubdirs
#ifdef AppOverlay
Source: "{#AppOverlay}\app.py"; DestDir: "{app}\app"; Flags: ignoreversion
Source: "{#AppOverlay}\launcher.py"; DestDir: "{app}\app"; Flags: ignoreversion
Source: "{#AppOverlay}\README.md"; DestDir: "{app}"; Flags: ignoreversion
Source: "{#AppOverlay}\DISTRIBUTION.txt"; DestDir: "{app}"; Flags: ignoreversion
#endif
#ifdef FontRoot
Source: "{#FontRoot}\BMDOHYEON.otf"; DestDir: "{autofonts}"; FontInstall: "BM DoHyeon OTF (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\BMEULJIRO.otf"; DestDir: "{autofonts}"; FontInstall: "BM EULJIRO (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\BMHANNAPro.otf"; DestDir: "{autofonts}"; FontInstall: "BM HANNA Pro OTF (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\BMJUA.otf"; DestDir: "{autofonts}"; FontInstall: "BM JUA_OTF (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\BMYEONSUNG.otf"; DestDir: "{autofonts}"; FontInstall: "BM YEONSUNG OTF (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\Cafe24Dangdanghae.otf"; DestDir: "{autofonts}"; FontInstall: "Cafe24 Dangdanghae (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\Cafe24Danjunghae.otf"; DestDir: "{autofonts}"; FontInstall: "Cafe24 Danjunghae (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\Cafe24Dongdong.otf"; DestDir: "{autofonts}"; FontInstall: "Cafe24 Dongdong (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\Cafe24Ohsquare.otf"; DestDir: "{autofonts}"; FontInstall: "Cafe24 Ohsquare Bold (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\Cafe24OhsquareAir.otf"; DestDir: "{autofonts}"; FontInstall: "Cafe24 Ohsquare air Light (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\Cafe24Oneprettynight.ttf"; DestDir: "{autofonts}"; FontInstall: "Cafe24 Oneprettynight (TrueType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\Cafe24Shiningstar.otf"; DestDir: "{autofonts}"; FontInstall: "Cafe24 Shiningstar (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\Cafe24Simplehae.ttf"; DestDir: "{autofonts}"; FontInstall: "Cafe24 Simplehae (TrueType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\Cafe24Ssurround.ttf"; DestDir: "{autofonts}"; FontInstall: "Cafe24 Ssurround Bold (TrueType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\Cafe24Syongsyong.otf"; DestDir: "{autofonts}"; FontInstall: "Cafe24 Syongsyong (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\D2Coding-Regular.ttf"; DestDir: "{autofonts}"; FontInstall: "D2Coding (TrueType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\GyeonggiBatang-Regular.otf"; DestDir: "{autofonts}"; FontInstall: "GyeonggiBatangOTF (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\GyeonggiTitle-Medium.otf"; DestDir: "{autofonts}"; FontInstall: "GyeonggiTitleOTF Medium (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\Jalnan.otf"; DestDir: "{autofonts}"; FontInstall: "Jalnan OTF (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\JejuGothic.ttf"; DestDir: "{autofonts}"; FontInstall: "JejuGothic (TrueType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\JejuHallasan.ttf"; DestDir: "{autofonts}"; FontInstall: "JejuHallasan (TrueType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\JejuMyeongjo.ttf"; DestDir: "{autofonts}"; FontInstall: "JejuMyeongjo (TrueType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\KoPubBatang-Medium.otf"; DestDir: "{autofonts}"; FontInstall: "KoPubBatang_Pro Medium (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\KoPubDotum-Medium.otf"; DestDir: "{autofonts}"; FontInstall: "KoPubDotum_Pro Medium (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\NanumBarunGothic.ttf"; DestDir: "{autofonts}"; FontInstall: "NanumBarunGothic (TrueType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\NanumBarunpen.otf"; DestDir: "{autofonts}"; FontInstall: "NanumBarunpenOTF (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\NanumMyeongjo.otf"; DestDir: "{autofonts}"; FontInstall: "NanumMyeongjoOTF (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\NanumSquareB.ttf"; DestDir: "{autofonts}"; FontInstall: "NanumSquare Bold (TrueType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\NotoSansCJKkr-Bold.otf"; DestDir: "{autofonts}"; FontInstall: "Noto Sans CJK KR Bold (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\NotoSansCJKkr-Regular.otf"; DestDir: "{autofonts}"; FontInstall: "Noto Sans CJK KR (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\NotoSerifCJKkr-Bold.otf"; DestDir: "{autofonts}"; FontInstall: "Noto Serif CJK KR Bold (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\NotoSerifCJKkr-Regular.otf"; DestDir: "{autofonts}"; FontInstall: "Noto Serif CJK KR (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\PretendardJP-Bold.otf"; DestDir: "{autofonts}"; FontInstall: "Pretendard JP Bold (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\PretendardJP-Regular.otf"; DestDir: "{autofonts}"; FontInstall: "Pretendard JP (OpenType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\SeoulHangang-Medium.ttf"; DestDir: "{autofonts}"; FontInstall: "SeoulHangang M (TrueType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\SeoulNamsan-Medium.ttf"; DestDir: "{autofonts}"; FontInstall: "SeoulNamsan (TrueType)"; Flags: onlyifdoesntexist uninsneveruninstall
Source: "{#FontRoot}\TmonMonsori.ttf"; DestDir: "{autofonts}"; FontInstall: "TmonMonsori Black (TrueType)"; Flags: onlyifdoesntexist uninsneveruninstall
#endif

[Languages]
Name: "korean"; MessagesFile: "compiler:Languages\Korean.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

#ifndef VerificationOnly
[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\BandLyricSync.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\BandLyricSync.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Tasks]
Name: "desktopicon"; Description: "바탕 화면 바로가기 만들기"; GroupDescription: "추가 바로가기:"

[Run]
Filename: "{app}\BandLyricSync.exe"; Description: "{#AppName} 실행"; Flags: nowait postinstall skipifsilent
#endif

[Code]
procedure CurStepChanged(CurStep: TSetupStep);
var
  AppModule: String;
begin
  if CurStep <> ssPostInstall then
    Exit;
  AppModule := ExpandConstant('{app}\app\app.py');
  if (not FileExists(ExpandConstant('{app}\BandLyricSync.exe'))) or
     (not FileExists(ExpandConstant('{app}\runtime\python.exe'))) or
     (not FileExists(AppModule)) then
    RaiseException('The application files could not be extracted.');
#ifdef ExpectedAppHash
  if CompareText(GetSHA256OfFile(AppModule), '{#ExpectedAppHash}') <> 0 then
    RaiseException('The installed application does not match the requested build.');
#endif
end;

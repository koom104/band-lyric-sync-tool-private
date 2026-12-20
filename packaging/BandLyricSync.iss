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
Source: "{#FontRoot}\*.otf"; DestDir: "{app}\fonts"; Flags: ignoreversion
Source: "{#FontRoot}\*.ttf"; DestDir: "{app}\fonts"; Flags: ignoreversion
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

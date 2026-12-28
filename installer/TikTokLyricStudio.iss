#ifndef MyAppVersion
  #define MyAppVersion "1.2.1"
#endif

#define MyAppName "TikTok Lyric Studio"
#define MyAppPublisher "TikTok Lyric Studio"
#define MyAppURL "https://github.com/dangkhoa15022006-sys/tiktok-lyric-studio"
#define MyAppExeName "TikTokLyricStudio.exe"

[Setup]
AppId={{8D4F6E2A-9B31-4C5E-A712-3F9E1C0B5421}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} version {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
AppSupportURL={#MyAppURL}/issues
AppUpdatesURL={#MyAppURL}/releases
DefaultDirName={autopf}\{#MyAppName}
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
DisableWelcomePage=no
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=commandline
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=TikTokLyricStudio-Setup-{#MyAppVersion}
SetupIconFile=..\assets\app.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
UninstallDisplayName={#MyAppName}
WizardStyle=modern
WizardImageFile=..\assets\wizard_banner.bmp
WizardSmallImageFile=..\assets\wizard_small.bmp
Compression=lzma2/max
SolidCompression=yes
AppMutex=TikTokLyricStudio_SingleInstance
CloseApplications=yes
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; GroupDescription: "Additional shortcuts:"

[Dirs]
Name: "{app}\bin"

[Files]
Source: "..\dist\TikTokLyricStudio\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{tmp}\node.exe"; DestDir: "{app}\bin"; Flags: external ignoreversion; Check: HasDownloadedNode

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"; IconFilename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -Command ""Add-Type -AssemblyName System.IO.Compression.FileSystem; $z = [System.IO.Compression.ZipFile]::OpenRead('{tmp}\ffmpeg-gpl-shared.zip'); $dst = '{app}\bin'; New-Item -ItemType Directory -Path $dst -Force | Out-Null; foreach ($e in $z.Entries) {{ if (-not $e.Name) {{ continue }}; $n = $e.FullName -replace '\\','/'; if ($n -match '/bin/' -and ($e.Name -match '^(ffmpeg|ffprobe)\.exe$|\.dll$')) {{ [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e, (Join-Path $dst $e.Name), $true) }} }}; $z.Dispose()"""; StatusMsg: "Extracting FFmpeg runtime..."; Flags: waituntilterminated runhidden; Check: HasDownloadedFFmpeg
Filename: "{tmp}\MicrosoftEdgeWebview2Setup.exe"; Parameters: "/silent /install"; StatusMsg: "Installing Microsoft Edge WebView2 Runtime..."; Flags: waituntilterminated runhidden; Check: HasDownloadedWebView2
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall skipifsilent

[Code]
var
  DownloadPage: TDownloadWizardPage;
  DidDownloadFFmpeg: Boolean;
  DidDownloadNode: Boolean;
  DidDownloadWebView2: Boolean;

function HasExeInAppOrPath(const ExeName: String): Boolean;
begin
  Result := FileExists(ExpandConstant('{app}\bin\' + ExeName)) or (FileSearch(ExeName, GetEnv('PATH')) <> '');
end;

function NeedsFFmpeg: Boolean;
begin
  Result := not (HasExeInAppOrPath('ffmpeg.exe') and HasExeInAppOrPath('ffprobe.exe'));
end;

function NeedsNode: Boolean;
begin
  Result := not HasExeInAppOrPath('node.exe');
end;

function IsWebView2InstalledInRoot(RootKey: Integer; const SubKey: String): Boolean;
var
  Version: String;
begin
  Result := False;
  if RegQueryStringValue(RootKey, SubKey, 'pv', Version) then
  begin
    if (Version <> '') and (Version <> '0.0.0.0') then
      Result := True;
  end;
end;

function NeedsWebView2Runtime: Boolean;
var
  KeyWow: String;
  KeyStd: String;
begin
  KeyWow := 'SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';
  KeyStd := 'SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}';
  Result := not (
    IsWebView2InstalledInRoot(HKEY_LOCAL_MACHINE, KeyWow) or
    IsWebView2InstalledInRoot(HKEY_LOCAL_MACHINE, KeyStd) or
    IsWebView2InstalledInRoot(HKEY_CURRENT_USER, KeyStd)
  );
end;

function HasDownloadedFFmpeg: Boolean;
begin
  Result := DidDownloadFFmpeg and FileExists(ExpandConstant('{tmp}\ffmpeg-gpl-shared.zip'));
end;

function HasDownloadedNode: Boolean;
begin
  Result := DidDownloadNode and FileExists(ExpandConstant('{tmp}\node.exe'));
end;

function HasDownloadedWebView2: Boolean;
begin
  Result := DidDownloadWebView2 and FileExists(ExpandConstant('{tmp}\MicrosoftEdgeWebview2Setup.exe'));
end;

procedure InitializeWizard;
begin
  DidDownloadFFmpeg := False;
  DidDownloadNode := False;
  DidDownloadWebView2 := False;
  DownloadPage := CreateDownloadPage(
    'Downloading Required Components',
    'Please wait while Setup automatically downloads missing runtime components for TikTok Lyric Studio.',
    nil
  );
  DownloadPage.ShowBaseNameInsteadOfUrl := True;
end;

function RunDownloadsIfNeeded(var ErrorMsg: String): Boolean;
var
  Count: Integer;
begin
  Result := True;
  ErrorMsg := '';
  DownloadPage.Clear;
  Count := 0;
  DidDownloadFFmpeg := False;
  DidDownloadNode := False;
  DidDownloadWebView2 := False;

  if NeedsFFmpeg then
  begin
    DownloadPage.Add(
      'https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl-shared.zip',
      'ffmpeg-gpl-shared.zip',
      ''
    );
    DidDownloadFFmpeg := True;
    Count := Count + 1;
  end;

  if NeedsNode then
  begin
    DownloadPage.Add(
      'https://nodejs.org/dist/v22.14.0/win-x64/node.exe',
      'node.exe',
      ''
    );
    DidDownloadNode := True;
    Count := Count + 1;
  end;

  if NeedsWebView2Runtime then
  begin
    DownloadPage.Add(
      'https://go.microsoft.com/fwlink/p/?LinkId=2124703',
      'MicrosoftEdgeWebview2Setup.exe',
      ''
    );
    DidDownloadWebView2 := True;
    Count := Count + 1;
  end;

  if Count = 0 then
    Exit;

  DownloadPage.Show;
  try
    try
      DownloadPage.Download;
      Result := True;
    except
      if DownloadPage.AbortedByUser then
        ErrorMsg := 'Download cancelled by user.'
      else
        ErrorMsg := Format('%s: %s', [DownloadPage.LastBaseNameOrUrl, GetExceptionMessage]);
      DidDownloadFFmpeg := False;
      DidDownloadNode := False;
      DidDownloadWebView2 := False;
      Result := False;
    end;
  finally
    DownloadPage.Hide;
  end;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Err: String;
begin
  Result := True;
  if CurPageID = wpReady then
  begin
    if not RunDownloadsIfNeeded(Err) then
    begin
      if Err <> 'Download cancelled by user.' then
        SuppressibleMsgBox(AddPeriod(Err), mbCriticalError, MB_OK, IDOK);
      Result := False;
    end;
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Err: String;
begin
  Result := '';
  if WizardSilent then
  begin
    if not RunDownloadsIfNeeded(Err) then
      Result := Err;
  end;
end;

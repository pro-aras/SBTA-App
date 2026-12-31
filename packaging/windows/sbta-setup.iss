; SBTA Windows Setup Wizard (Inno Setup 6)
; Double-click SBTA-<version>-Windows-x64-Setup.exe -> installs SBTA cleanly
; and launches straight into SBTA's full-screen guided onboarding experience.

#ifndef MyAppVersion
  #define MyAppVersion "4.0.1"
#endif

[Setup]
AppId={{8F9D4C21-3B7E-4A92-9D1A-5B6E2C0A4F11}
AppName=SBTA
AppVersion={#MyAppVersion}
AppPublisher=Pro-Aras
AppPublisherURL=https://shariah.proaras.app
AppSupportURL=https://github.com/pro-aras/SBTA-App
AppUpdatesURL=https://shariah.proaras.app/#/download
DefaultDirName={autopf}\SBTA
UsePreviousAppDir=yes
DefaultGroupName=SBTA
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=commandline dialog
OutputBaseFilename=SBTA-{#MyAppVersion}-Windows-x64-Setup
Compression=lzma2/normal
SolidCompression=no
WizardStyle=modern
SetupIconFile=..\..\assets\sbta-logo.ico
UninstallDisplayIcon={app}\sbta-logo.ico
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
CloseApplicationsFilter=*.exe,*.dll
RestartApplications=no

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
Type: files; Name: "{app}\README.md"

[Files]
Source: "..\..\target\release\sbta-live.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\target\release\sbta-infer.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\assets\aras-cmm-v1.bin"; DestDir: "{app}\models"; Flags: ignoreversion
Source: "..\..\assets\aras-jepa-v1.bin"; DestDir: "{app}\models"; Flags: ignoreversion
Source: "..\..\assets\aras-core-v1.bin"; DestDir: "{app}\models"; Flags: ignoreversion
Source: "{tmp}\Nanbeige4.3-3B-Q4_K_M.gguf"; DestDir: "{app}\models"; Flags: external ignoreversion skipifsourcedoesntexist
Source: "..\..\assets\sbta-logo.png"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\assets\sbta-logo.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\API_CONTRACT.md"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\SBTA"; Filename: "{app}\sbta-live.exe"; IconFilename: "{app}\sbta-logo.ico"
Name: "{group}\Uninstall SBTA"; Filename: "{uninstallexe}"; IconFilename: "{app}\sbta-logo.ico"
Name: "{autodesktop}\SBTA"; Filename: "{app}\sbta-live.exe"; IconFilename: "{app}\sbta-logo.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\sbta-live.exe"; Description: "Launch SBTA and begin guided setup"; Flags: nowait postinstall skipifsilent runasoriginaluser
Filename: "{app}\sbta-live.exe"; Flags: nowait skipifnotsilent runasoriginaluser

[Code]
var
  DownloadPage: TDownloadWizardPage;

function HasLocalArasModel(): Boolean;
begin
  Result :=
    FileExists(ExpandConstant('{app}\models\Nanbeige4.3-3B-Q4_K_M.gguf')) or
    FileExists(ExpandConstant('{localappdata}\sbta\models\Nanbeige4.3-3B-Q4_K_M.gguf')) or
    FileExists(ExpandConstant('{userappdata}\sbta\models\Nanbeige4.3-3B-Q4_K_M.gguf'));
end;

function OnArasDownloadProgress(const Url, FileName: String; const Progress, ProgressMax: Int64): Boolean;
begin
  Result := True;
end;

procedure InitializeWizard;
begin
  DownloadPage := CreateDownloadPage(
    'Installing Aras AI On-Device',
    'Preparing your private on-device AI engine as part of SBTA Setup...',
    @OnArasDownloadProgress
  );
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  if (CurPageID = wpReady) and (not HasLocalArasModel()) then begin
    DownloadPage.Clear;
    DownloadPage.Add(
      'https://shariah.proaras.app/downloads/Nanbeige4.3-3B-Q4_K_M.gguf',
      'Nanbeige4.3-3B-Q4_K_M.gguf',
      '13e6af49c47760a4f05cb438ca6d0828ff351f937e9f3fd78ae87a54b23c67d8'
    );
    DownloadPage.ShowBaseNameInsteadOfUrl := True;
    DownloadPage.Show;
    try
      try
        DownloadPage.Download;
      except
        // If offline or interrupted, continue installing SBTA so it resumes automatically in-app.
        Log('Aras AI pre-download skipped: ' + GetExceptionMessage);
      end;
    finally
      DownloadPage.Hide;
    end;
  end;
end;

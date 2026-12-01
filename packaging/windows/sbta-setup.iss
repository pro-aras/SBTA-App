; SBTA Windows Setup Wizard (Inno Setup 6)
; Double-click SBTA-<version>-Windows-x64-Setup.exe -> installs SBTA cleanly
; and launches straight into SBTA's full-screen guided onboarding experience.

#ifndef MyAppVersion
  #define MyAppVersion "3.1.0"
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
DefaultGroupName=SBTA
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
OutputBaseFilename=SBTA-{#MyAppVersion}-Windows-x64-Setup
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern
SetupIconFile=..\..\assets\sbta-logo.ico
UninstallDisplayIcon={app}\sbta-live.exe
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\..\target\release\sbta-live.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\assets\sbta-logo.png"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\..\API_CONTRACT.md"; DestDir: "{app}"; Flags: ignoreversion
; Optional bundled inference engine when present in release staging
Source: "..\..\target\release\sbta-infer.exe"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
Name: "{group}\SBTA"; Filename: "{app}\sbta-live.exe"
Name: "{group}\Uninstall SBTA"; Filename: "{uninstallexe}"
Name: "{autodesktop}\SBTA"; Filename: "{app}\sbta-live.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\sbta-live.exe"; Description: "Launch SBTA and begin guided setup"; Flags: nowait postinstall skipifsilent

; Inno Setup 6 installer script for IntellAero-FSAE Studio (Windows x64)

#ifndef MyAppVersion
  #define MyAppVersion "0.1.0"
#endif

[Setup]
AppId={{8F6E6E9E-7C5A-4B21-9A4B-58F4E29140A1}
AppName=IntellAero-FSAE Studio
AppVersion={#MyAppVersion}
AppPublisher=IntellAero-FSAE
DefaultDirName={localappdata}\Programs\IntellAero-FSAE
DefaultGroupName=IntellAero-FSAE Studio
AllowNoIcons=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
OutputDir=..\..\dist
OutputBaseFilename=IntellAero-FSAE-Setup-{#MyAppVersion}-x64
UninstallDisplayIcon={app}\IntellAero-FSAE.exe

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\..\dist\IntellAero-FSAE\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\IntellAero-FSAE Studio"; Filename: "{app}\IntellAero-FSAE.exe"
Name: "{autodesktop}\IntellAero-FSAE Studio"; Filename: "{app}\IntellAero-FSAE.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\IntellAero-FSAE.exe"; Description: "{cm:LaunchProgram,IntellAero-FSAE Studio}"; Flags: nowait postinstall skipifsilent

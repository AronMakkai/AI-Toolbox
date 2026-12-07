; Studio Toolbox Nodes - Windows installer (Inno Setup 6)
;
; Per-user, no administrator rights: the app's .py files, its icon and
; the two PowerShell scripts (launch.ps1, setup_python.ps1) go into
; %LOCALAPPDATA%\Programs\Studio Toolbox Nodes. The app runs from its
; .py files on the Python that setup_python.ps1 installs, as on the Mac.
;
; Build:  ISCC.exe windows\installer.iss   (from the repo folder)
;         -> dist\Studio-Toolbox-Nodes-Setup.exe

#define AppName "Studio Toolbox Nodes"
#define AppVersion GetEnv("APP_VERSION")
#if AppVersion == ""
  #define AppVersion "1.0"
#endif
#define PS "{sys}\WindowsPowerShell\v1.0\powershell.exe"

[Setup]
AppId={{6E3D3B0A-5C1F-4E7B-9A44-3C2E7F1D9B21}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Aron Makkai
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=Studio-Toolbox-Nodes-Setup
SetupIconFile=..\AppIcon.ico
UninstallDisplayIcon={app}\AppIcon.ico
UninstallDisplayName={#AppName}
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Files]
Source: "..\*.py"; Excludes: "test_*.py"; DestDir: "{app}"; Flags: ignoreversion
Source: "..\AppIcon.ico"; DestDir: "{app}"; Flags: ignoreversion
Source: "launch.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "setup_python.ps1"; DestDir: "{app}"; Flags: ignoreversion
Source: "READ ME FIRST.txt"; DestDir: "{app}"; Flags: ignoreversion isreadme
; The studio's own tracker values (ShotGrid key ...): not in git, so only
; in an installer built on a machine that has the file.
Source: "..\tracker_site.json"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

[Icons]
Name: "{group}\{#AppName}"; Filename: "{#PS}"; \
  Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\launch.ps1"""; \
  WorkingDir: "{app}"; IconFilename: "{app}\AppIcon.ico"
Name: "{group}\Set Up Python"; Filename: "{#PS}"; \
  Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\setup_python.ps1"" -OpenApp"; \
  WorkingDir: "{app}"; IconFilename: "{app}\AppIcon.ico"
Name: "{group}\Uninstall {#AppName}"; Filename: "{uninstallexe}"
Name: "{userdesktop}\{#AppName}"; Filename: "{#PS}"; \
  Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\launch.ps1"""; \
  WorkingDir: "{app}"; IconFilename: "{app}\AppIcon.ico"; Tasks: desktopicon

[Run]
Filename: "{#PS}"; \
  Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\setup_python.ps1"" -OpenApp"; \
  Description: "Set up Python now (10-20 minutes, needs internet)"; \
  Flags: postinstall nowait skipifsilent; Check: NeedsPython
Filename: "{#PS}"; \
  Parameters: "-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File ""{app}\launch.ps1"""; \
  Description: "Open {#AppName}"; \
  Flags: postinstall nowait skipifsilent runhidden; Check: HasPython

[UninstallDelete]
Type: filesandordirs; Name: "{app}\__pycache__"

[Code]
function NeedsPython: Boolean;
begin
  Result := not FileExists(ExpandConstant('{%USERPROFILE}\.ai_toolbox\python'));
end;

function HasPython: Boolean;
begin
  Result := not NeedsPython;
end;

; Kylmaro AI installer (Inno Setup). Copies files and makes shortcuts. No admin rights, no background service, nothing at start-up.
[Setup]
AppId={{6B0E0A52-3C0B-4B43-9C53-2F7B1A9D16A1}
AppName=Kylmaro AI
AppVersion={#AppVersion}
AppPublisher=Kylmaro
DefaultDirName={localappdata}\Programs\Kylmaro AI
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
OutputDir={#Out}
OutputBaseFilename=KylmaroAI-Setup
SetupIconFile={#Stage}\agent\assets\kylmaro_logo.ico
UninstallDisplayIcon={app}\agent\assets\kylmaro_logo.ico
LicenseFile={#Stage}\LICENSE
Compression=lzma2/fast
SolidCompression=no
LZMANumBlockThreads=2
WizardStyle=modern

[Files]
Source: "{#Stage}\models\*"; DestDir: "{app}\models"; Flags: recursesubdirs ignoreversion
Source: "{#Stage}\*"; Excludes: "\models\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Tasks]
Name: desktopicon; Description: "Make a desktop shortcut"

[Icons]
Name: "{autoprograms}\Kylmaro AI"; Filename: "{app}\python\pythonw.exe"; Parameters: "-s ""{app}\agent\kylmaro_app.py"""; WorkingDir: "{app}\agent"; IconFilename: "{app}\agent\assets\kylmaro_logo.ico"; AppUserModelID: "Kylmaro.KylmaroAI"
Name: "{autodesktop}\Kylmaro AI"; Filename: "{app}\python\pythonw.exe"; Parameters: "-s ""{app}\agent\kylmaro_app.py"""; WorkingDir: "{app}\agent"; IconFilename: "{app}\agent\assets\kylmaro_logo.ico"; AppUserModelID: "Kylmaro.KylmaroAI"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: "-s ""{app}\agent\kylmaro_app.py"""; WorkingDir: "{app}\agent"; Description: "Start Kylmaro AI"; Flags: postinstall nowait skipifsilent

; Your match history (agent\runs), settings and models you added yourself stay.
[UninstallDelete]
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\cr_ai"
Type: filesandordirs; Name: "{app}\native_runner"
Type: filesandordirs; Name: "{app}\agent\kata_net"
Type: filesandordirs; Name: "{app}\agent\planc_net"
Type: filesandordirs; Name: "{app}\agent\third_party"
Type: filesandordirs; Name: "{app}\agent\runs\webview"
Type: filesandordirs; Name: "{app}\agent\__pycache__"
Type: files; Name: "{app}\agent\kylmaro_app.log"

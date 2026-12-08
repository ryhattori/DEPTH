; DEPTH's Windows installer (Inno Setup 6). Built by build_installer.py, which passes the version, the commit and
; the staging folder:  ISCC /DAppVersion=1.0.0 /DCommit=d2de19a /DStage=<folder> depth.iss
; Per-user install (no administrator rights) into %LOCALAPPDATA%\Programs\DEPTH. The setup copies uv, DEPTH's wheel
; and the pinned package list, then install_env.ps1 builds the Python environment (online).

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef Commit
  #define Commit "unknown"
#endif
#ifndef Stage
  #define Stage "build\stage"
#endif

[Setup]
AppId={{7E222B41-9261-465F-97E6-DADA2C87DB0C}
AppName=DEPTH
AppVersion={#AppVersion} ({#Commit})
AppVerName=DEPTH {#AppVersion}
AppPublisher=Hattori Lab, University of Florida
AppPublisherURL=https://github.com/ryhattori/DEPTH
DefaultDirName={localappdata}\Programs\DEPTH
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=dist
OutputBaseFilename=DEPTH-Setup-{#AppVersion}-{#Commit}
SetupIconFile=..\depth_gui\assets\depth.ico
UninstallDisplayIcon={app}\depth.ico
UninstallDisplayName=DEPTH
WizardStyle=modern
Compression=lzma2
SolidCompression=yes
CloseApplications=yes
; Off: Windows' RedirectionGuard (on by default since Inno Setup 6.5) is inherited by install_env.ps1, and uv then
; cannot pass the folder link it makes for the downloaded Python ("untrusted mount point", error 448). The guard
; stops junction tricks that raise privileges; this setup runs with the user's own rights only.
RedirectionGuard=no

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"

[Files]
Source: "{#Stage}\uv.exe"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "{#Stage}\requirements.txt"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "{#Stage}\install.json"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "{#Stage}\*.whl"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "install_env.ps1"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "..\depth_gui\assets\depth.ico"; DestDir: "{app}"; Flags: ignoreversion

[InstallDelete]
; wheels of an earlier version, which would otherwise be installed beside this one's
Type: files; Name: "{app}\setup\*.whl"

[Icons]
; AppUserModelID: the id DEPTH's windows have (depth_gui/app.py), so a pin to the taskbar is this shortcut
Name: "{autoprograms}\DEPTH"; Filename: "{app}\env\Scripts\depth.exe"; IconFilename: "{app}\depth.ico"; Comment: "Brain sections placed in the 3-D mouse brain atlas"; AppUserModelID: "HattoriLab.DEPTH"
Name: "{autodesktop}\DEPTH"; Filename: "{app}\env\Scripts\depth.exe"; IconFilename: "{app}\depth.ico"; Tasks: desktopicon; AppUserModelID: "HattoriLab.DEPTH"

[Run]
Filename: "{app}\env\Scripts\depth.exe"; Description: "Start DEPTH"; Flags: nowait postinstall skipifsilent unchecked

[UninstallDelete]
; built during installation, so not in the uninstaller's own list
Type: filesandordirs; Name: "{app}\env"
Type: filesandordirs; Name: "{app}\setup"

[Messages]
FinishedLabel=DEPTH is installed. Start it from the Start menu.%n%nAn atlas is downloaded the first time it is chosen. Your settings are kept in your Windows account, and uninstalling leaves them in place.

[Code]
var
  EnvFailed: Boolean;

{ Setup's exit code: 1 when the environment could not be built (a silent install's caller sees it). }
function GetCustomSetupExitCode: Integer;
begin
  if EnvFailed then
    Result := 1
  else
    Result := 0;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
  Params: String;
begin
  if CurStep = ssPostInstall then
  begin
    WizardForm.StatusLabel.Caption := 'Building DEPTH''s Python environment (downloads about 1 GB; a window shows the progress)...';
    Params := '-NoProfile -ExecutionPolicy Bypass -File "' + ExpandConstant('{app}\setup\install_env.ps1') +
              '" -App "' + ExpandConstant('{app}') + '"';
    if not Exec('powershell.exe', Params, '', SW_SHOW, ewWaitUntilTerminated, ResultCode) or (ResultCode <> 0) then
    begin
      SuppressibleMsgBox('DEPTH''s Python environment could not be built (code ' + IntToStr(ResultCode) + ').' + #13#10 + #13#10 +
             'Check the internet connection and run the installer again. The log is' + #13#10 +
             ExpandConstant('{app}\setup\install.log'), mbError, MB_OK, IDOK);
      EnvFailed := True;
    end;
  end;
end;

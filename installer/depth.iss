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
DisableWelcomePage=no
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=dist
OutputBaseFilename=DEPTH-Setup-{#AppVersion}-{#Commit}
SetupIconFile=..\depth_gui\assets\depth.ico
UninstallDisplayIcon={app}\depth.ico
UninstallDisplayName=DEPTH
; The programs' dark look (as the update and install windows), in any Windows theme: the windows' background, and
; the mark beside the first and last pages and at the top of the others (installer/make_wizard_images.py)
WizardStyle=modern dark
WizardBackColor=#0d1117
WizardImageFile=wizard\large-100.bmp,wizard\large-125.bmp,wizard\large-150.bmp,wizard\large-200.bmp
WizardSmallImageFile=wizard\small-100.bmp,wizard\small-125.bmp,wizard\small-150.bmp,wizard\small-200.bmp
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
Source: "install_window.ps1"; DestDir: "{app}\setup"; Flags: ignoreversion
Source: "..\depth_gui\assets\depth-256.png"; DestDir: "{app}\setup"; DestName: "icon.png"; Flags: ignoreversion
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

{ The environment is built by install_env.ps1: shown by install_window.ps1 (the updater's look, no console), or, in a
  silent install, run hidden. }
procedure CurStepChanged(CurStep: TSetupStep);
var
  ResultCode: Integer;
  Script: String;
begin
  if CurStep = ssPostInstall then
  begin
    WizardForm.StatusLabel.Caption := 'Building DEPTH''s Python environment (downloads about 1 GB)...';
    if WizardSilent then
      Script := 'install_env.ps1'
    else
      Script := 'install_window.ps1';
    if not Exec('powershell.exe', '-NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File "' +
                ExpandConstant('{app}\setup\') + Script + '" -App "' + ExpandConstant('{app}') + '"',
                '', SW_HIDE, ewWaitUntilTerminated, ResultCode) or (ResultCode <> 0) then
    begin
      EnvFailed := True;
      if WizardSilent then
        SuppressibleMsgBox('DEPTH''s Python environment could not be built (code ' + IntToStr(ResultCode) + ').' + #13#10 + #13#10 +
               'Check the internet connection and run the installer again. The log is' + #13#10 +
               ExpandConstant('{app}\setup\install.log'), mbError, MB_OK, IDOK);
    end;
  end;
end;

{ The last page says so when the environment was not built (the window has said why). }
procedure CurPageChanged(CurPageID: Integer);
begin
  if (CurPageID = wpFinished) and EnvFailed then
  begin
    WizardForm.FinishedHeadingLabel.Caption := 'DEPTH is not installed yet';
    WizardForm.FinishedLabel.Caption := 'Its Python environment could not be built, or the installation was stopped. ' +
      'Check the internet connection and run the installer again.' + #13#10 + #13#10 + 'The log is ' +
      ExpandConstant('{app}\setup\install.log');
    WizardForm.RunList.Visible := False;
  end;
end;

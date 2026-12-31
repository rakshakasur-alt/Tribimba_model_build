; Inno Setup 6 script. Build: ISCC.exe /DAppVersion=1.0.0 installer\setup.iss  (after pyinstaller installer/photogrammetry.spec)
; Per-user install by default, no admin needed; "all users" offered. Core only: optional features are in-app add-ons.
#ifndef AppVersion
  #define AppVersion "1.0.0"
#endif

[Setup]
AppId={{6C9A1D52-3B7E-4E43-9C1A-5D2B8E7F4A10}
AppName=Photogrammetry
AppVersion={#AppVersion}
AppPublisher=Photogrammetry project
DefaultDirName={autopf}\Photogrammetry
DefaultGroupName=Photogrammetry
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=Output
OutputBaseFilename=PhotogrammetrySetup-{#AppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
UninstallDisplayIcon={app}\Photogrammetry.exe
CloseApplications=yes
RestartApplications=no
LicenseFile=..\LICENSE

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Files]
Source: "..\dist\Photogrammetry\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Photogrammetry"; Filename: "{app}\Photogrammetry.exe"
Name: "{autodesktop}\Photogrammetry"; Filename: "{app}\Photogrammetry.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Photogrammetry.exe"; Description: "Start Photogrammetry"; Flags: nowait postinstall skipifsilent
; after a silent update started from inside the app: start the new version again
Filename: "{app}\Photogrammetry.exe"; Flags: nowait; Check: WizardSilent

[UninstallDelete]
; add-ons belong to the app; scans, settings and camera profiles are the user's and stay
Type: filesandordirs; Name: "{localappdata}\Photogrammetry\addons"

[Code]
function ScansFolder(): String;
var S: String;
begin
  if RegQueryStringValue(HKCU, 'Software\Photogrammetry\Photogrammetry', 'scans_dir', S) and (S <> '') then
    Result := S
  else
    Result := ExpandConstant('{userdocs}\Photogrammetry Scans');
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var Dir: String;
begin
  if (CurUninstallStep = usPostUninstall) and not UninstallSilent() then
  begin
    Dir := ScansFolder();
    if DirExists(Dir) then
      if MsgBox('Also delete my scans?' #13#10 + Dir + #13#10#13#10 + 'Choose No to keep them (recommended).',
                mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDYES then
        DelTree(Dir, True, True, True);
  end;
end;

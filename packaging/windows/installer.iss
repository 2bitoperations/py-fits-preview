#ifndef AppVersion
  #define AppVersion "0.1.0"
#endif
#ifndef DistDir
  #define DistDir "..\..\dist\fits-preview"
#endif
#ifndef IconPath
  #define IconPath "..\..\build\icons\icon.ico"
#endif
#ifndef OutputDir
  #define OutputDir "..\..\dist"
#endif

[Setup]
AppId={{A7E4C9D2-5B1F-4E83-9C2A-6D8F1B3E7A90}
AppName=FITS Preview
AppVersion={#AppVersion}
AppVerName=FITS Preview {#AppVersion}
VersionInfoVersion={#AppVersion}.0
AppPublisher=2bitoperations
AppPublisherURL=https://github.com/2bitoperations/py-fits-preview
AppSupportURL=https://github.com/2bitoperations/py-fits-preview
DefaultDirName={localappdata}\Programs\py-fits-preview
DefaultGroupName=FITS Preview
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=py-fits-preview-{#AppVersion}-windows-x64-install
SetupIconFile={#IconPath}
UninstallDisplayIcon={app}\fits-preview.exe
Compression=lzma2/normal
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
ChangesAssociations=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked
Name: "fileassoc"; Description: "Register as default viewer for .fit, .fits, and .fts files"; GroupDescription: "File Associations:"

[Files]
Source: "{#DistDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\FITS Preview"; Filename: "{app}\fits-preview.exe"; IconFilename: "{app}\fits-preview.exe"
Name: "{autodesktop}\FITS Preview"; Filename: "{app}\fits-preview.exe"; IconFilename: "{app}\fits-preview.exe"; Tasks: desktopicon

[Registry]
Root: HKCU; Subkey: "Software\Classes\.fit"; ValueType: string; ValueName: ""; ValueData: "py_fits_preview_file"; Flags: uninsdeletevalue; Tasks: fileassoc
Root: HKCU; Subkey: "Software\Classes\.fit\OpenWithProgids"; ValueType: string; ValueName: "py_fits_preview_file"; ValueData: ""; Flags: uninsdeletevalue; Tasks: fileassoc
Root: HKCU; Subkey: "Software\Classes\.fits"; ValueType: string; ValueName: ""; ValueData: "py_fits_preview_file"; Flags: uninsdeletevalue; Tasks: fileassoc
Root: HKCU; Subkey: "Software\Classes\.fits\OpenWithProgids"; ValueType: string; ValueName: "py_fits_preview_file"; ValueData: ""; Flags: uninsdeletevalue; Tasks: fileassoc
Root: HKCU; Subkey: "Software\Classes\.fts"; ValueType: string; ValueName: ""; ValueData: "py_fits_preview_file"; Flags: uninsdeletevalue; Tasks: fileassoc
Root: HKCU; Subkey: "Software\Classes\.fts\OpenWithProgids"; ValueType: string; ValueName: "py_fits_preview_file"; ValueData: ""; Flags: uninsdeletevalue; Tasks: fileassoc
Root: HKCU; Subkey: "Software\Classes\py_fits_preview_file"; ValueType: string; ValueName: ""; ValueData: "FITS Image"; Flags: uninsdeletekey; Tasks: fileassoc
Root: HKCU; Subkey: "Software\Classes\py_fits_preview_file\DefaultIcon"; ValueType: string; ValueName: ""; ValueData: """{app}\fits-preview.exe"",0"; Flags: uninsdeletekey; Tasks: fileassoc
Root: HKCU; Subkey: "Software\Classes\py_fits_preview_file\shell\open\command"; ValueType: string; ValueName: ""; ValueData: """{app}\fits-preview.exe"" ""%1"""; Flags: uninsdeletekey; Tasks: fileassoc

[Run]
Filename: "{app}\fits-preview.exe"; Description: "{cm:LaunchProgram,FITS Preview}"; Flags: nowait postinstall skipifsilent

[Code]
procedure StopRunningFitsPreview();
var
  ResultCode: Integer;
begin
  Exec('taskkill.exe', '/F /IM fits-preview.exe', '', SW_HIDE, ewWaitUntilTerminated, ResultCode);
end;

function HasVcRedistX64(): Boolean;
var
  InstalledVal: Cardinal;
begin
  Result := False;
  if RegQueryDWordValue(HKLM, 'SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64', 'Installed', InstalledVal) then
    Result := (InstalledVal = 1);
end;

procedure EnsureVcRedistX64();
var
  TempExe: String;
  ResultCode: Integer;
begin
  if HasVcRedistX64() then
    Exit;

  TempExe := ExpandConstant('{tmp}\vc_redist.x64.exe');
  try
    DownloadTemporaryFile('https://aka.ms/vs/17/release/vc_redist.x64.exe', 'vc_redist.x64.exe', '', nil);
    if FileExists(TempExe) then
      Exec(TempExe, '/install /passive /norestart', '', SW_SHOWNORMAL, ewWaitUntilTerminated, ResultCode);
  except
    // Continue if offline or cancelled; PyInstaller --onedir includes app-local runtime DLLs.
  end;
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  StopRunningFitsPreview();
  Result := '';
end;

function InitializeUninstall(): Boolean;
begin
  StopRunningFitsPreview();
  Result := True;
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then
  begin
    EnsureVcRedistX64();
  end
  else if CurStep = ssPostInstall then
  begin
    // Cross-path ARP hygiene: remove PowerShell ARP entry if user switched installers
    RegDeleteKeyIncludingSubkeys(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\py-fits-preview');
  end;
end;

; Open-Trading-Engine-Setup.exe, built by .github/workflows/setup.yml from the files of one commit:
;     iscc /DVersion=1.2.3 /DFiles=C:\path\to\the\files /DOut=C:\path\to\dist installer\engine.iss
; It fills a new or empty folder and never changes one that is in use. Its uninstall removes the shortcuts and the entry in
; Windows' list, and no file of the engine: uninsneveruninstall.
#define Name "Open Trading Engine"
#define Site "https://github.com/AssassinxJack/Open-Trading-Engine"

[Setup]
AppId=OpenTradingEngine
AppName={#Name}
AppVersion={#Version}
VersionInfoVersion={#Version}
AppPublisher={#Name}
AppPublisherURL={#Site}
AppSupportURL={#Site}
AppUpdatesURL={#Site}/releases
DefaultDirName={localappdata}\Programs\Open-Trading-Engine
DisableDirPage=no
DirExistsWarning=no
UsePreviousAppDir=no
AllowNetworkDrive=no
AllowUNCPath=no
DisableProgramGroupPage=yes
DefaultGroupName={#Name}
UninstallFilesDir={app}\uninstall
SetupMutex=OpenTradingEngineSetup
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible and not arm64
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0.17763
LicenseFile={#Files}\LICENSE
InfoBeforeFile={#Files}\installer\before.txt
ExtraDiskSpaceRequired=1500000000
CloseApplications=no
SetupLogging=yes
WizardStyle=modern
SolidCompression=yes
OutputDir={#Out}
OutputBaseFilename=Open-Trading-Engine-Setup

[Files]
Source: "{#Files}\*"; DestDir: "{app}\Open-Trading-Engine"; Flags: recursesubdirs ignoreversion uninsneveruninstall

[Messages]
ConfirmUninstall=This removes the shortcuts of %1 and its entry in Windows' list of programs. It deletes no engine, settings, OKX key or data, and it stops nothing. Go on?
UninstalledAll=The shortcuts of %1 and its entry in Windows' list of programs are gone. Its folder is still there.

[Icons]
Name: "{group}\Start {#Name}"; Filename: "{app}\Open-Trading-Engine\Start {#Name}.bat"; WorkingDir: "{app}\Open-Trading-Engine"
Name: "{group}\Uninstall {#Name}"; Filename: "{uninstallexe}"

[Run]
Filename: "{app}\Open-Trading-Engine\Start {#Name}.bat"; Description: "Start {#Name}"; Flags: postinstall nowait skipifsilent shellexec; Check: IsReady

[Code]
var
  Said: String;
  Ready: Boolean;

function IsReady: Boolean;
begin
  Result := Ready;
end;

{ Why this folder cannot be used, or nothing }
function Refusal(const Folder: String): String;
var
  Found: TFindRec;
  Part, Old: String;
begin
  Result := '';
  if Length(Folder) > 80 then   { Windows stops at 260, and a package has names of 150 }
    Result := 'This folder''s name is too long. Choose one of at most 80 characters.';
  Part := Folder;
  while (Result = '') and (Length(Part) > 3) do
  begin
    if FindFirst(Part, Found) then
    begin
      if Found.Attributes and $400 <> 0 then
        Result := Part + ' is a link to another place. Choose a real folder.';
      FindClose(Found);
    end;
    Part := ExtractFileDir(Part);
  end;
  if (Result = '') and FindFirst(AddBackslash(Folder) + '*', Found) then
  begin
    repeat
      if (Found.Name <> '.') and (Found.Name <> '..') then
        Result := 'This folder is not empty: ' + Folder + #13#10#13#10 + 'Choose a new or empty one. This setup does not update an engine that is already there. ' +
          'How to get a new version: {#Site}/blob/HEAD/docs/install.md' + #13#10#13#10 +
          'Did an earlier setup not finish in this folder? Then delete the folder and try again.';
    until (Result <> '') or not FindNext(Found);
    FindClose(Found);
  end;
  { Windows' list has room for one. When the user deleted that folder the entry is still there, and does not count }
  if (Result = '') and RegQueryStringValue(HKCU, 'Software\Microsoft\Windows\CurrentVersion\Uninstall\OpenTradingEngine_is1', 'UninstallString', Old) and
     FileExists(RemoveQuotes(Old)) then
    Result := 'Already installed in ' + ExtractFileDir(ExtractFileDir(RemoveQuotes(Old))) + '. Uninstall it first; that leaves the folder.';
  if Result <> '' then
    Log('Refused: ' + Result);
end;

function NextButtonClick(CurPageID: Integer): Boolean;
var
  Why: String;
begin
  Result := True;
  if (CurPageID <> wpSelectDir) or WizardSilent then   { without a window PrepareToInstall refuses, with its own exit code }
    exit;
  Why := Refusal(RemoveBackslashUnlessRoot(WizardDirValue));
  Result := Why = '';
  if not Result then
    MsgBox(Why, mbError, MB_OK);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  Result := Refusal(ExpandConstant('{app}'));
end;

procedure Show(const S: String; const Error, FirstLine: Boolean);
begin
  Log(S);
  if Trim(S) <> '' then
  begin
    Said := Copy(S, 1, 200);
    WizardForm.FilenameLabel.Caption := Said;
  end;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: Integer;
  Folder: String;
begin
  if CurStep <> ssPostInstall then
    exit;
  Folder := ExpandConstant('{app}\Open-Trading-Engine');
  WizardForm.StatusLabel.Caption := 'Downloading Python and the packages. This takes some minutes...';
  WizardForm.ProgressGauge.Style := npbstMarquee;
  try
    Ready := ExecAndLogOutput(Folder + '\installer\python.cmd', 'requirements.txt', Folder, SW_SHOWNORMAL, ewWaitUntilTerminated, Code, @Show) and (Code = 0);
  except
    Said := GetExceptionMessage;
  end;
  WizardForm.ProgressGauge.Style := npbstNormal;
  if not Ready then
    Log('The install did not finish: ' + Said);
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if (CurPageID <> wpFinished) or Ready then
    exit;
  WizardForm.FinishedHeadingLabel.Caption := 'The install did not finish';
  WizardForm.FinishedLabel.Caption := Said + #13#10#13#10 + 'Delete this folder and try again:' + #13#10 + ExpandConstant('{app}');
end;

function GetCustomSetupExitCode: Integer;
begin
  Result := Ord(not Ready);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Left: String;
begin
  if CurUninstallStep <> usPostUninstall then
    exit;
  Left := 'Your engine, settings, OKX key and data are still in ' + ExpandConstant('{app}') +
    '. Stop Live, check at OKX that no position or order is open, close the engine, then delete that folder yourself.';
  Log(Left);
  SuppressibleMsgBox(Left, mbInformation, MB_OK, IDOK);
end;

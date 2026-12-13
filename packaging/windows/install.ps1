[CmdletBinding()]
param(
    [string]$Source = "",
    [string]$InstallDir = "$env:LOCALAPPDATA\Programs\py-fits-preview",
    [string]$Version = "",
    [switch]$SkipVcRedist,
    [switch]$NoShortcut,
    [switch]$NoFileAssoc,
    [switch]$Silent
)

$ErrorActionPreference = "Stop"

$AppSlug = "py-fits-preview"
$AppDisplayName = "FITS Preview"
$Publisher = "2bitoperations"
$RepoUrl = "https://github.com/2bitoperations/py-fits-preview"
$InnoArpKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{A7E4C9D2-5B1F-4E83-9C2A-6D8F1B3E7A90}_is1"
$PsArpKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\$AppSlug"

function Write-Info {
    param([string]$Message)
    if (-not $Silent) {
        Write-Host $Message
    }
}

function Remove-Tree {
    param([Parameter(Mandatory = $true)][string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) {
        return
    }
    Remove-Item -LiteralPath $Path -Recurse -Force -ErrorAction SilentlyContinue
    if (Test-Path -LiteralPath $Path) {
        & cmd.exe /c "rmdir /s /q `"$Path`"" 2>$null | Out-Null
    }
    if (Test-Path -LiteralPath $Path) {
        throw "Failed to remove directory: $Path"
    }
}

function Stop-RunningInstances {
    $procs = Get-Process -Name "fits-preview" -ErrorAction SilentlyContinue
    if ($procs) {
        Write-Info "Stopping running FITS Preview instances..."
        $procs | Stop-Process -Force -ErrorAction SilentlyContinue
        for ($i = 0; $i -lt 25; $i++) {
            Start-Sleep -Milliseconds 200
            if (-not (Get-Process -Name "fits-preview" -ErrorAction SilentlyContinue)) {
                break
            }
        }
    }
}

function Clear-ZoneIdentifier {
    param([string]$RootPath)
    if (-not (Test-Path -LiteralPath $RootPath)) {
        return
    }
    Get-ChildItem -LiteralPath $RootPath -Recurse -File -ErrorAction SilentlyContinue | ForEach-Object {
        Unblock-File -LiteralPath $_.FullName -ErrorAction SilentlyContinue
    }
}

function Test-VcRedistInstalled {
    $regPath = "HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64"
    if (-not (Test-Path -LiteralPath $regPath)) {
        return $false
    }
    try {
        $props = Get-ItemProperty -LiteralPath $regPath -ErrorAction Stop
        return ($props.Installed -eq 1)
    } catch {
        return $false
    }
}

function Install-VcRedistIfNeeded {
    if ($SkipVcRedist) {
        return
    }
    if (Test-VcRedistInstalled) {
        return
    }
    Write-Info "Microsoft Visual C++ 2015-2022 Redistributable (x64) not detected; downloading..."
    $vcTemp = Join-Path $env:TEMP "vc_redist.x64.exe"
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12 -bor [Net.SecurityProtocolType]::Tls13
        Invoke-WebRequest -Uri "https://aka.ms/vs/17/release/vc_redist.x64.exe" -OutFile $vcTemp -UseBasicParsing
        Write-Info "Installing Visual C++ Redistributable (may prompt for UAC)..."
        $proc = Start-Process -FilePath $vcTemp -ArgumentList @("/install", "/passive", "/norestart") -Wait -PassThru
        if ($proc.ExitCode -notin @(0, 1638, 3010)) {
            Write-Warning "vc_redist.x64.exe exited with code $($proc.ExitCode); continuing with bundled app-local runtime DLLs."
        }
    } catch {
        Write-Warning "Could not install vc_redist.x64.exe ($($_.Exception.Message)); continuing with bundled app-local runtime DLLs."
    } finally {
        Remove-Item -LiteralPath $vcTemp -Force -ErrorAction SilentlyContinue
    }
}

function Notify-ShellAssociationsChanged {
    $code = @'
using System;
using System.Runtime.InteropServices;
public static class ShellRefresh {
    [DllImport("shell32.dll")]
    public static extern void SHChangeNotify(int wEventId, uint uFlags, IntPtr dwItem1, IntPtr dwItem2);
}
'@
    try {
        Add-Type -TypeDefinition $code -ErrorAction SilentlyContinue
        [ShellRefresh]::SHChangeNotify(0x08000000, 0x0000, [IntPtr]::Zero, [IntPtr]::Zero)
    } catch {
    }
}

# Clear Zone.Identifier on scripts beside install.ps1
Clear-ZoneIdentifier -RootPath $PSScriptRoot

# Locate payload directory
$PayloadDir = $Source
if ([string]::IsNullOrWhiteSpace($PayloadDir)) {
    $ZipPayload = Join-Path $PSScriptRoot "app"
    $RepoPayload = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\..\dist\fits-preview"))
    if (Test-Path -LiteralPath (Join-Path $ZipPayload "fits-preview.exe")) {
        $PayloadDir = $ZipPayload
    } elseif (Test-Path -LiteralPath (Join-Path $RepoPayload "fits-preview.exe")) {
        $PayloadDir = $RepoPayload
    }
}

if ([string]::IsNullOrWhiteSpace($PayloadDir) -or -not (Test-Path -LiteralPath (Join-Path $PayloadDir "fits-preview.exe"))) {
    throw "Could not find fits-preview.exe payload. Extract the release zip or run packaging\build_windows.ps1 first, or pass -Source <dir>."
}

$PayloadExe = Join-Path $PayloadDir "fits-preview.exe"
Clear-ZoneIdentifier -RootPath $PayloadDir

# Resolve version
if ([string]::IsNullOrWhiteSpace($Version)) {
    $VersionFile = Join-Path $PSScriptRoot "VERSION.txt"
    if (Test-Path -LiteralPath $VersionFile) {
        $Version = (Get-Content -LiteralPath $VersionFile -Raw).Trim()
    }
}
if ([string]::IsNullOrWhiteSpace($Version)) {
    $pv = (Get-Item -LiteralPath $PayloadExe).VersionInfo.ProductVersion
    if (-not [string]::IsNullOrWhiteSpace($pv)) {
        $Version = $pv.Trim()
    } else {
        $Version = "0.1.0"
    }
}

Install-VcRedistIfNeeded
Stop-RunningInstances

# Cross-path ARP hygiene: remove Inno Setup ARP entry if switching install methods
if (Test-Path -LiteralPath $InnoArpKey) {
    Write-Info "Cleaning up previous Inno Setup installation entry..."
    try {
        $innoProps = Get-ItemProperty -LiteralPath $InnoArpKey -ErrorAction SilentlyContinue
        if ($innoProps -and $innoProps.InstallLocation) {
            $prevDir = $innoProps.InstallLocation.TrimEnd('\')
            if ($prevDir -and ($prevDir -ne $InstallDir.TrimEnd('\')) -and (Test-Path -LiteralPath $prevDir)) {
                Remove-Tree -Path $prevDir
            }
        }
    } catch {
    }
    Remove-Item -LiteralPath $InnoArpKey -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Info "Installing $AppDisplayName $Version to $InstallDir..."
$InstallParent = Split-Path -Parent $InstallDir
if (-not (Test-Path -LiteralPath $InstallParent)) {
    New-Item -ItemType Directory -Path $InstallParent -Force | Out-Null
}
if (Test-Path -LiteralPath $InstallDir) {
    Remove-Tree -Path $InstallDir
}
New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
Copy-Item -Path (Join-Path $PayloadDir "*") -Destination $InstallDir -Recurse -Force

# Copy uninstall scripts so Add/Remove Programs can cleanly uninstall
foreach ($helper in @("uninstall.ps1", "uninstall.cmd")) {
    $srcHelper = Join-Path $PSScriptRoot $helper
    if (Test-Path -LiteralPath $srcHelper) {
        Copy-Item -LiteralPath $srcHelper -Destination (Join-Path $InstallDir $helper) -Force
    }
}

$InstalledExe = Join-Path $InstallDir "fits-preview.exe"
$UninstallCmd = Join-Path $InstallDir "uninstall.cmd"

# Start Menu shortcut
if (-not $NoShortcut) {
    $StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"
    if (-not (Test-Path -LiteralPath $StartMenuDir)) {
        New-Item -ItemType Directory -Path $StartMenuDir -Force | Out-Null
    }
    $ShortcutPath = Join-Path $StartMenuDir "$AppDisplayName.lnk"
    $Shell = New-Object -ComObject WScript.Shell
    $Shortcut = $Shell.CreateShortcut($ShortcutPath)
    $Shortcut.TargetPath = $InstalledExe
    $Shortcut.WorkingDirectory = $InstallDir
    $Shortcut.IconLocation = "$InstalledExe,0"
    $Shortcut.Description = "Fast preloading FITS image viewer"
    $Shortcut.Save()
}

# File associations (.fit, .fits, .fts) in HKCU
if (-not $NoFileAssoc) {
    $ClassesRoot = "HKCU:\Software\Classes"
    $ProgId = "py_fits_preview_file"
    foreach ($ext in @(".fit", ".fits", ".fts")) {
        $extKey = Join-Path $ClassesRoot $ext
        New-Item -Path $extKey -Force | Out-Null
        Set-Item -Path $extKey -Value $ProgId
        $openWithKey = Join-Path $extKey "OpenWithProgids"
        New-Item -Path $openWithKey -Force | Out-Null
        New-ItemProperty -Path $openWithKey -Name $ProgId -Value ([byte[]]@()) -PropertyType Binary -Force | Out-Null
    }
    $progKey = Join-Path $ClassesRoot $ProgId
    New-Item -Path $progKey -Force | Out-Null
    Set-Item -Path $progKey -Value "FITS Image"
    New-Item -Path (Join-Path $progKey "DefaultIcon") -Force | Out-Null
    Set-Item -Path (Join-Path $progKey "DefaultIcon") -Value "`"$InstalledExe`",0"
    $cmdKey = Join-Path $progKey "shell\open\command"
    New-Item -Path $cmdKey -Force | Out-Null
    Set-Item -Path $cmdKey -Value "`"$InstalledExe`" `"%1`""
    Notify-ShellAssociationsChanged
}

# Register in Add/Remove Programs (Installed Apps)
$TotalBytes = (Get-ChildItem -LiteralPath $InstallDir -Recurse -File -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
if (-not $TotalBytes) { $TotalBytes = 0 }
$EstimatedSizeKb = [int][Math]::Ceiling($TotalBytes / 1024.0)

New-Item -Path $PsArpKey -Force | Out-Null
New-ItemProperty -Path $PsArpKey -Name "DisplayName" -Value $AppDisplayName -PropertyType String -Force | Out-Null
New-ItemProperty -Path $PsArpKey -Name "DisplayVersion" -Value $Version -PropertyType String -Force | Out-Null
New-ItemProperty -Path $PsArpKey -Name "Publisher" -Value $Publisher -PropertyType String -Force | Out-Null
New-ItemProperty -Path $PsArpKey -Name "DisplayIcon" -Value "`"$InstalledExe`",0" -PropertyType String -Force | Out-Null
New-ItemProperty -Path $PsArpKey -Name "InstallLocation" -Value $InstallDir -PropertyType String -Force | Out-Null
New-ItemProperty -Path $PsArpKey -Name "EstimatedSize" -Value $EstimatedSizeKb -PropertyType DWord -Force | Out-Null
New-ItemProperty -Path $PsArpKey -Name "NoModify" -Value 1 -PropertyType DWord -Force | Out-Null
New-ItemProperty -Path $PsArpKey -Name "NoRepair" -Value 1 -PropertyType DWord -Force | Out-Null
New-ItemProperty -Path $PsArpKey -Name "URLInfoAbout" -Value $RepoUrl -PropertyType String -Force | Out-Null
New-ItemProperty -Path $PsArpKey -Name "UninstallString" -Value "`"$UninstallCmd`"" -PropertyType String -Force | Out-Null
New-ItemProperty -Path $PsArpKey -Name "QuietUninstallString" -Value "`"$UninstallCmd`" -Silent" -PropertyType String -Force | Out-Null

Write-Info "Done! $AppDisplayName $Version is installed and registered in Add/Remove Programs."

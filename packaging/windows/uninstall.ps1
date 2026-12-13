[CmdletBinding()]
param(
    [string]$InstallDir = "",
    [switch]$Silent
)

$ErrorActionPreference = "Stop"

$AppSlug = "py-fits-preview"
$AppDisplayName = "FITS Preview"
$PsArpKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\$AppSlug"
$InnoArpKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\{A7E4C9D2-5B1F-4E83-9C2A-6D8F1B3E7A90}_is1"

if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    if (Test-Path -LiteralPath $PsArpKey) {
        try {
            $props = Get-ItemProperty -LiteralPath $PsArpKey -ErrorAction SilentlyContinue
            if ($props -and $props.InstallLocation) {
                $InstallDir = $props.InstallLocation
            }
        } catch {
        }
    }
}
if ([string]::IsNullOrWhiteSpace($InstallDir)) {
    $InstallDir = "$env:LOCALAPPDATA\Programs\$AppSlug"
}

function Write-Info {
    param([string]$Message)
    if (-not $Silent) {
        Write-Host $Message
    }
}

function Notify-ShellAssociationsChanged {
    $code = @'
using System;
using System.Runtime.InteropServices;
public static class ShellRefreshUninstall {
    [DllImport("shell32.dll")]
    public static extern void SHChangeNotify(int wEventId, uint uFlags, IntPtr dwItem1, IntPtr dwItem2);
}
'@
    try {
        Add-Type -TypeDefinition $code -ErrorAction SilentlyContinue
        [ShellRefreshUninstall]::SHChangeNotify(0x08000000, 0x0000, [IntPtr]::Zero, [IntPtr]::Zero)
    } catch {
    }
}

# Leave install directory immediately so Windows never holds a cwd lock on it
Set-Location -LiteralPath $env:TEMP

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

# Remove shortcuts
$StartMenuShortcut = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\$AppDisplayName.lnk"
$DesktopShortcut = Join-Path ([Environment]::GetFolderPath("Desktop")) "$AppDisplayName.lnk"
foreach ($lnk in @($StartMenuShortcut, $DesktopShortcut)) {
    if (Test-Path -LiteralPath $lnk) {
        Remove-Item -LiteralPath $lnk -Force -ErrorAction SilentlyContinue
    }
}

# Clean up HKCU file associations owned by py_fits_preview_file
$ClassesRoot = "HKCU:\Software\Classes"
$ProgId = "py_fits_preview_file"
foreach ($ext in @(".fit", ".fits", ".fts")) {
    $extKey = Join-Path $ClassesRoot $ext
    if (Test-Path -LiteralPath $extKey) {
        try {
            $cur = (Get-ItemProperty -LiteralPath $extKey -Name "(default)" -ErrorAction SilentlyContinue)."(default)"
            if ($cur -eq $ProgId) {
                Remove-ItemProperty -LiteralPath $extKey -Name "(default)" -ErrorAction SilentlyContinue
            }
        } catch {
        }
        $openWithKey = Join-Path $extKey "OpenWithProgids"
        if (Test-Path -LiteralPath $openWithKey) {
            Remove-ItemProperty -LiteralPath $openWithKey -Name $ProgId -ErrorAction SilentlyContinue
        }
    }
}
$progKey = Join-Path $ClassesRoot $ProgId
if (Test-Path -LiteralPath $progKey) {
    Remove-Item -LiteralPath $progKey -Recurse -Force -ErrorAction SilentlyContinue
}
Notify-ShellAssociationsChanged

# Remove Add/Remove Programs entries
foreach ($arpKey in @($PsArpKey, $InnoArpKey)) {
    if (Test-Path -LiteralPath $arpKey) {
        Remove-Item -LiteralPath $arpKey -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# Remove application payload, then schedule self-cleanup of install folder
if (Test-Path -LiteralPath $InstallDir) {
    Write-Info "Removing $InstallDir..."
    Get-ChildItem -LiteralPath $InstallDir -Force -ErrorAction SilentlyContinue | Where-Object {
        $_.Name -notin @("uninstall.ps1", "uninstall.cmd")
    } | ForEach-Object {
        Remove-Item -LiteralPath $_.FullName -Recurse -Force -ErrorAction SilentlyContinue
    }
    Start-Process -FilePath "cmd.exe" -ArgumentList @("/c", "timeout /t 1 /nobreak >nul & rmdir /s /q `"$InstallDir`"") -WindowStyle Hidden
}

Write-Info "$AppDisplayName has been uninstalled."

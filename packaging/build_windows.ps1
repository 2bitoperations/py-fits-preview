[CmdletBinding()]
param(
    [string]$Version = "",
    [switch]$CI,
    [switch]$SkipInstaller,
    [switch]$SkipMsix,
    [switch]$SignDevCert,
    [string]$Publisher = "CN=2bitoperations"
)

$ErrorActionPreference = "Stop"

$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot ".."))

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

function Find-Iscc {
    $cmd = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    foreach ($candidate in @(
        "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
        "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
        "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    )) {
        if (Test-Path -LiteralPath $candidate) {
            return $candidate
        }
    }
    return $null
}

function Find-WindowsSdkTool {
    param([Parameter(Mandatory = $true)][string]$ExeName)
    $cmd = Get-Command $ExeName -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $kitsBin = "${env:ProgramFiles(x86)}\Windows Kits\10\bin"
    if (Test-Path -LiteralPath $kitsBin) {
        $found = Get-ChildItem -LiteralPath $kitsBin -Directory -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending |
            ForEach-Object { Join-Path $_.FullName "x64\$ExeName" } |
            Where-Object { Test-Path -LiteralPath $_ } |
            Select-Object -First 1
        if ($found) { return $found }
    }
    return $null
}

# Resolve strict numeric X.Y.Z version
if ([string]::IsNullOrWhiteSpace($Version)) {
    $Version = $env:BUILD_VERSION
}
if ([string]::IsNullOrWhiteSpace($Version)) {
    $pyproject = Get-Content -LiteralPath (Join-Path $RepoRoot "pyproject.toml") -Raw
    if ($pyproject -match '(?m)^version\s*=\s*"([^"]+)"') {
        $Version = $Matches[1]
    }
}
if ([string]::IsNullOrWhiteSpace($Version) -or ($Version -notmatch '^\d+\.\d+\.\d+$')) {
    throw "Invalid or missing version '$Version' (expected strict X.Y.Z)."
}

$IconsDir = Join-Path $RepoRoot "build\icons"
$VersionInfoFile = Join-Path $RepoRoot "build\version_info.txt"
$DistAppDir = Join-Path $RepoRoot "dist\fits-preview"
$DistExe = Join-Path $DistAppDir "fits-preview.exe"

Push-Location -LiteralPath $RepoRoot
try {
    Write-Host "Building py-fits-preview $Version for Windows x64..."

    $versionPyText = Get-Content -LiteralPath (Join-Path $RepoRoot "version.py") -Raw
    if ($versionPyText -match '(?m)^__version__\s*=\s*"([^"]+)"') {
        $repoVersion = $Matches[1]
        if ($repoVersion -ne $Version) {
            if ($CI) {
                throw "version.py ($repoVersion) does not match requested CI version ($Version). Run packaging/bump_version.py first."
            }
            Write-Warning "version.py ($repoVersion) differs from -Version ($Version); setting BUILD_VERSION=$Version for local build."
            $env:BUILD_VERSION = $Version
        }
    }

    # Clean previous dist/build dirs safely
    Remove-Tree -Path (Join-Path $RepoRoot "build")
    Remove-Tree -Path $DistAppDir

    # Generate icons & PE version info
    & uv run python packaging\make_icons.py --out $IconsDir
    if ($LASTEXITCODE -ne 0) { throw "make_icons.py failed with exit code $LASTEXITCODE" }

    & uv run python packaging\make_version_info.py --version $Version --out $VersionInfoFile
    if ($LASTEXITCODE -ne 0) { throw "make_version_info.py failed with exit code $LASTEXITCODE" }

    $env:FITS_PREVIEW_ICON = Join-Path $IconsDir "icon.ico"
    $env:FITS_PREVIEW_VERSION_FILE = $VersionInfoFile

    # Freeze with PyInstaller
    & uv run pyinstaller fits-preview.spec --noconfirm --clean
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed with exit code $LASTEXITCODE" }
    if (-not (Test-Path -LiteralPath $DistExe)) {
        throw "Expected frozen executable not found: $DistExe"
    }

    function Invoke-FrozenExe {
        param(
            [Parameter(Mandatory = $true)][string]$ExePath,
            [Parameter(Mandatory = $true)][string[]]$ArgList
        )
        $outFile = Join-Path $env:TEMP ("fp-out-" + [guid]::NewGuid().ToString("N") + ".txt")
        $errFile = Join-Path $env:TEMP ("fp-err-" + [guid]::NewGuid().ToString("N") + ".txt")
        try {
            $proc = Start-Process -FilePath $ExePath -ArgumentList $ArgList -Wait -PassThru -NoNewWindow -RedirectStandardOutput $outFile -RedirectStandardError $errFile
            $stdout = if (Test-Path -LiteralPath $outFile) { (Get-Content -LiteralPath $outFile -Raw) } else { "" }
            $stderr = if (Test-Path -LiteralPath $errFile) { (Get-Content -LiteralPath $errFile -Raw) } else { "" }
            return [PSCustomObject]@{
                ExitCode = $proc.ExitCode
                StdOut   = if ($stdout) { $stdout.Trim() } else { "" }
                StdErr   = if ($stderr) { $stderr.Trim() } else { "" }
            }
        } finally {
            Remove-Item -LiteralPath $outFile, $errFile -Force -ErrorAction SilentlyContinue
        }
    }

    # Smoke test 1: --version (use Start-Process -Wait since console=False GUI exe won't block PowerShell otherwise)
    Write-Host "Running smoke test 1: --version..."
    $verRes = Invoke-FrozenExe -ExePath $DistExe -ArgList @("--version")
    if ($verRes.ExitCode -ne 0) {
        throw "Smoke test --version failed with exit code $($verRes.ExitCode)`nSTDOUT: $($verRes.StdOut)`nSTDERR: $($verRes.StdErr)"
    }
    if ($verRes.StdOut -notmatch [regex]::Escape($Version)) {
        throw "Expected version '$Version' in --version output, got STDOUT='$($verRes.StdOut)' STDERR='$($verRes.StdErr)'"
    }
    Write-Host "  --version OK: $($verRes.StdOut)"

    # Smoke test 2: headless FITS MTF stretch (verifies frozen astropy + numba + llvmlite + cv2)
    Write-Host "Running smoke test 2: --headless FITS MTF pipeline..."
    $SmokeDir = Join-Path $env:TEMP ("fits-preview-smoke-" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $SmokeDir -Force | Out-Null
    try {
        $SmokeFits = Join-Path $SmokeDir "smoke.fit"
        $SmokePng = Join-Path $SmokeDir "smoke.png"
        $genScript = @"
import numpy as np
from astropy.io import fits
data = np.linspace(100, 12000, 64 * 64, dtype=np.uint16).reshape((64, 64))
hdu = fits.PrimaryHDU(data)
hdu.header['BAYERPAT'] = 'RGGB'
hdu.header['BZERO'] = 0.0
hdu.header['BSCALE'] = 1.0
hdu.writeto(r'$SmokeFits', overwrite=True)
"@
        & uv run python -c $genScript
        if ($LASTEXITCODE -ne 0) { throw "Failed to generate smoke FITS file" }

        $hlRes = Invoke-FrozenExe -ExePath $DistExe -ArgList @("--headless", $SmokeFits, "--out", $SmokePng, "--stretch", "mtf")
        if ($hlRes.ExitCode -ne 0) {
            throw "Frozen --headless smoke test failed with exit code $($hlRes.ExitCode)`nSTDOUT: $($hlRes.StdOut)`nSTDERR: $($hlRes.StdErr)"
        }
        if (-not (Test-Path -LiteralPath $SmokePng) -or ((Get-Item -LiteralPath $SmokePng).Length -le 0)) {
            throw "Frozen --headless smoke test did not produce output PNG: $SmokePng"
        }
        Write-Host "  --headless OK: $((Get-Item -LiteralPath $SmokePng).Length) bytes"
    } finally {
        Remove-Tree -Path $SmokeDir
    }

    # Artifact 1: PowerShell / Portable Zip
    $ZipStage = Join-Path $RepoRoot "build\zip-stage"
    Remove-Tree -Path $ZipStage
    New-Item -ItemType Directory -Path (Join-Path $ZipStage "app") -Force | Out-Null
    Copy-Item -Path (Join-Path $DistAppDir "*") -Destination (Join-Path $ZipStage "app") -Recurse -Force
    foreach ($f in @("install.ps1", "install.cmd", "uninstall.ps1", "uninstall.cmd")) {
        Copy-Item -LiteralPath (Join-Path $RepoRoot "packaging\windows\$f") -Destination (Join-Path $ZipStage $f) -Force
    }
    Set-Content -LiteralPath (Join-Path $ZipStage "VERSION.txt") -Value $Version -Encoding ASCII
    $ReadmeTxt = @"
FITS Preview $Version (Windows x64)

Quick Install (PowerShell / Double-click):
  1. Double-click install.cmd (or run: powershell -ExecutionPolicy Bypass -File install.ps1)
  2. Installs per-user into %LOCALAPPDATA%\Programs\py-fits-preview, registers .fit/.fits/.fts,
     adds a Start Menu shortcut, and registers in Windows Add/Remove Programs.

Uninstall:
  Use Windows "Installed Apps" / "Add or Remove Programs", or run uninstall.cmd.
"@
    Set-Content -LiteralPath (Join-Path $ZipStage "README-windows.txt") -Value $ReadmeTxt -Encoding ASCII

    $ZipPath = Join-Path $RepoRoot "dist\py-fits-preview-$Version-windows-x64.zip"
    if (Test-Path -LiteralPath $ZipPath) { Remove-Item -LiteralPath $ZipPath -Force }
    Compress-Archive -Path (Join-Path $ZipStage "*") -DestinationPath $ZipPath -CompressionLevel Optimal
    Write-Host "Created ZIP: $ZipPath"

    # Artifact 2: Graphical Inno Setup Installer
    if (-not $SkipInstaller) {
        $Iscc = Find-Iscc
        if (-not $Iscc) {
            if ($CI) {
                throw "Inno Setup 6 (ISCC.exe) is required in -CI mode but was not found."
            }
            Write-Warning "ISCC.exe not found; skipping graphical installer (-install.exe)."
        } else {
            $IssPath = Join-Path $RepoRoot "packaging\windows\installer.iss"
            & $Iscc "/DAppVersion=$Version" "/DDistDir=$DistAppDir" "/DIconPath=$(Join-Path $IconsDir 'icon.ico')" "/DOutputDir=$(Join-Path $RepoRoot 'dist')" $IssPath
            if ($LASTEXITCODE -ne 0) { throw "ISCC.exe failed with exit code $LASTEXITCODE" }
            $SetupExe = Join-Path $RepoRoot "dist\py-fits-preview-$Version-windows-x64-install.exe"
            if (-not (Test-Path -LiteralPath $SetupExe)) {
                throw "Expected installer not created: $SetupExe"
            }
            Write-Host "Created Installer: $SetupExe"
        }
    }

    # Artifact 3: Microsoft Store / MSIX Package
    if (-not $SkipMsix) {
        $MakeAppx = Find-WindowsSdkTool -ExeName "makeappx.exe"
        if (-not $MakeAppx) {
            if ($CI) {
                throw "Windows SDK makeappx.exe is required in -CI mode but was not found."
            }
            Write-Warning "makeappx.exe not found; skipping MSIX package."
        } else {
            $MsixStage = Join-Path $RepoRoot "build\msix-stage"
            Remove-Tree -Path $MsixStage
            New-Item -ItemType Directory -Path (Join-Path $MsixStage "app") -Force | Out-Null
            New-Item -ItemType Directory -Path (Join-Path $MsixStage "Assets") -Force | Out-Null
            Copy-Item -Path (Join-Path $DistAppDir "*") -Destination (Join-Path $MsixStage "app") -Recurse -Force
            foreach ($asset in @("StoreLogo.png", "Square44x44Logo.png", "Square150x150Logo.png", "Wide310x150Logo.png")) {
                Copy-Item -LiteralPath (Join-Path $IconsDir $asset) -Destination (Join-Path $MsixStage "Assets\$asset") -Force
            }
            $ManifestTemplate = Get-Content -LiteralPath (Join-Path $RepoRoot "packaging\windows\AppxManifest.xml.in") -Raw
            $ManifestXml = $ManifestTemplate.Replace("@APP_VERSION@", "$Version.0").Replace("@PUBLISHER@", $Publisher)
            Set-Content -LiteralPath (Join-Path $MsixStage "AppxManifest.xml") -Value $ManifestXml -Encoding UTF8

            $MsixPath = Join-Path $RepoRoot "dist\py-fits-preview-$Version-windows-x64.msix"
            if (Test-Path -LiteralPath $MsixPath) { Remove-Item -LiteralPath $MsixPath -Force }
            & $MakeAppx pack /o /d $MsixStage /p $MsixPath
            if ($LASTEXITCODE -ne 0) { throw "makeappx.exe failed with exit code $LASTEXITCODE" }
            Write-Host "Created MSIX: $MsixPath"

            if ($SignDevCert) {
                $SignTool = Find-WindowsSdkTool -ExeName "signtool.exe"
                if (-not $SignTool) {
                    throw "signtool.exe not found for -SignDevCert"
                }
                $cert = New-SelfSignedCertificate -Type Custom -Subject $Publisher -KeyUsage DigitalSignature -FriendlyName "FITS Preview Dev Cert" -CertStoreLocation "Cert:\CurrentUser\My" -TextExtension @("2.5.29.37={text}1.3.6.1.5.5.7.3.3", "2.5.29.19={text}")
                & $SignTool sign /fd SHA256 /sha1 $cert.Thumbprint $MsixPath
                if ($LASTEXITCODE -ne 0) { throw "signtool.exe failed with exit code $LASTEXITCODE" }
                Write-Host "Signed MSIX with dev cert thumbprint: $($cert.Thumbprint)"
            }
        }
    }
} finally {
    Remove-Item Env:\FITS_PREVIEW_ICON -ErrorAction SilentlyContinue
    Remove-Item Env:\FITS_PREVIEW_VERSION_FILE -ErrorAction SilentlyContinue
    Pop-Location
}

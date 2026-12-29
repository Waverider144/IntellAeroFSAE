<#
.SYNOPSIS
    Build a standalone Windows x64 IntellAero-FSAE Studio directory and Inno Setup .exe installer.
.EXAMPLE
    .\packaging\windows\build_windows_installer.ps1 -IntellFoamPath C:\src\intellfoam-runtime
.EXAMPLE
    .\packaging\windows\build_windows_installer.ps1 -IntellFoamWheel C:\wheels\intellfoam-2.4.0-py3-none-any.whl
#>
[CmdletBinding()]
param(
    [string]$PythonExe = "python",
    [string]$IntellFoamWheel = "",
    [string]$IntellFoamPath = "",
    [switch]$SkipInnoSetup,
    [string]$Version = "0.1.0"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Push-Location $RepoRoot

try {
    $VenvDir = Join-Path $RepoRoot ".venv-winbuild"
    if (-not (Test-Path $VenvDir)) {
        & $PythonExe -m venv $VenvDir
    }
    $VenvPy = Join-Path $VenvDir "Scripts\python.exe"
    $PyInstaller = Join-Path $VenvDir "Scripts\pyinstaller.exe"

    & $VenvPy -m pip install --upgrade pip
    if ($IntellFoamWheel -ne "") {
        & $VenvPy -m pip install --force-reinstall $IntellFoamWheel
    }
    elseif ($IntellFoamPath -ne "") {
        & $VenvPy -m pip install --no-deps -e $IntellFoamPath
    }

    & $VenvPy -m pip install --no-deps -e .
    & $VenvPy -m pip install "numpy>=1.26" "scipy>=1.11" "pyyaml>=6.0" "PySide6>=6.7" "PyOpenGL>=3.1.7" "pyinstaller>=6.10"

    if (Test-Path "build\IntellAero-FSAE") { Remove-Item -Recurse -Force "build\IntellAero-FSAE" }
    if (Test-Path "dist\IntellAero-FSAE") { Remove-Item -Recurse -Force "dist\IntellAero-FSAE" }

    & $PyInstaller --clean --noconfirm "packaging\windows\IntellAeroFSAE.spec"
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed ($LASTEXITCODE)." }

    $ExePath = Join-Path $RepoRoot "dist\IntellAero-FSAE\IntellAero-FSAE.exe"
    if (-not (Test-Path $ExePath)) { throw "Expected executable missing: $ExePath" }

    & $ExePath --help | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Frozen exe smoke check (--help) failed ($LASTEXITCODE)." }

    $ZipPath = Join-Path $RepoRoot "dist\IntellAero-FSAE-Portable-$Version-win64.zip"
    if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
    Compress-Archive -Path (Join-Path $RepoRoot "dist\IntellAero-FSAE\*") -DestinationPath $ZipPath -CompressionLevel Optimal
    Write-Host "Built portable zip: $ZipPath"

    if (-not $SkipInnoSetup) {
        $Iscc = Get-Command "ISCC.exe" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source
        if (-not $Iscc) {
            $Candidates = @(
                "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe",
                "$env:ProgramFiles\Inno Setup 6\ISCC.exe",
                "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
            )
            $Iscc = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
        }
        if (-not $Iscc) {
            throw "Inno Setup 6 ISCC.exe not found. Install Inno Setup 6 or pass -SkipInnoSetup."
        }
        & $Iscc "/DMyAppVersion=$Version" "packaging\windows\IntellAeroFSAE.iss"
        if ($LASTEXITCODE -ne 0) { throw "Inno Setup ISCC failed ($LASTEXITCODE)." }

        $SetupExe = Join-Path $RepoRoot "dist\IntellAero-FSAE-Setup-$Version-x64.exe"
        $Hash = (Get-FileHash -Path $SetupExe -Algorithm SHA256).Hash.ToLower()
        "$Hash  $(Split-Path -Leaf $SetupExe)" | Out-File -Encoding ascii "$SetupExe.sha256"
        Write-Host "Built Windows installer: $SetupExe (SHA256: $Hash)"
    }
}
finally {
    Pop-Location
}

param(
    [string]$PythonExe = "py -3.11",
    [string]$BundledModelDir = $env:TRANSCRIBE_BUNDLED_MODEL_DIR
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venvPath = Join-Path $root ".venv-transcribe-build"
$venvPython = Join-Path $venvPath "Scripts\python.exe"
$venvPyInstaller = Join-Path $venvPath "Scripts\pyinstaller.exe"
$distRoot = Join-Path $root "dist\TranscriptGpuApp"
$portableReadme = Join-Path $root "docs\README_FIRST.txt"
$portableRunbook = Join-Path $root "docs\RUNBOOK_PORTABLE.md"
$validatorScript = Join-Path $root "scripts\validate_portable_dist.py"

if (-not $BundledModelDir) {
    $BundledModelDir = Join-Path $env:USERPROFILE ".cache\faster-whisper-large-v3-direct"
}
$BundledModelDir = [System.IO.Path]::GetFullPath($BundledModelDir)

if (-not (Test-Path (Join-Path $BundledModelDir "model.bin"))) {
    throw "Bundled model not found at '$BundledModelDir'. Set -BundledModelDir or TRANSCRIBE_BUNDLED_MODEL_DIR to a local large-v3 model directory."
}

Push-Location $root
try {
    if (-not (Test-Path $venvPython)) {
        Write-Host "Creating build venv at $venvPath"
        $launcher = $PythonExe -split " "
        if ($launcher.Length -gt 1) {
            & $launcher[0] $launcher[1..($launcher.Length - 1)] -m venv $venvPath
        }
        else {
            & $launcher[0] -m venv $venvPath
        }
    }

    & $venvPython -m pip install --upgrade pip
    & $venvPython -m pip install -r requirements-transcribe.txt pyinstaller
    $env:TRANSCRIBE_BUNDLED_MODEL_DIR = $BundledModelDir
    & $venvPyInstaller --noconfirm --clean transcribe_app.spec

    if (-not (Test-Path $distRoot)) {
        throw "Build output missing: $distRoot"
    }

    Copy-Item $portableReadme -Destination (Join-Path $distRoot "README_FIRST.txt") -Force
    Copy-Item $portableRunbook -Destination (Join-Path $distRoot "RUNBOOK_PORTABLE.md") -Force

    & $venvPython $validatorScript $distRoot --write-report (Join-Path $distRoot "portable-manifest.txt")
    if ($LASTEXITCODE -ne 0) {
        throw "Portable distribution validation failed."
    }

    Write-Host ""
    Write-Host "Build completed. Output: $distRoot"
    Write-Host "Bundled model: $BundledModelDir"
    Write-Host "Validation manifest: $(Join-Path $distRoot 'portable-manifest.txt')"
}
finally {
    Pop-Location
}

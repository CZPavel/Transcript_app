param(
    [string]$PythonExe = "py -3.11"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venvPath = Join-Path $root ".venv-transcribe-build"
$venvPython = Join-Path $venvPath "Scripts\python.exe"
$venvPyInstaller = Join-Path $venvPath "Scripts\pyinstaller.exe"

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
    & $venvPyInstaller --noconfirm --clean transcribe_app.spec

    Write-Host ""
    Write-Host "Build completed. Output: $root\\dist\\TranscriptGpuApp"
}
finally {
    Pop-Location
}

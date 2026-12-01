param(
    [string]$PythonExe = "py -3.11",
    [string]$BundledModelDir = $env:TRANSCRIBE_BUNDLED_MODEL_DIR,
    [string]$TorchIndexUrl = "https://download.pytorch.org/whl/cu128",
    [switch]$InstallDependencies
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$venvPath = Join-Path $root ".venv-transcribe-build"
$venvPython = Join-Path $venvPath "Scripts\python.exe"
$venvPyInstaller = Join-Path $venvPath "Scripts\pyinstaller.exe"
$distRoot = Join-Path $root "dist\TranscriptGpuApp"
$releaseDistRoot = Join-Path $root "dist\TranscriptGpuApp_V03"
$portableReadme = Join-Path $root "docs\README_FIRST.txt"
$portableRunbook = Join-Path $root "docs\RUNBOOK_PORTABLE.md"
$releaseNotes = Join-Path $root "docs\releases\V03.md"
$validatorScript = Join-Path $root "scripts\validate_portable_dist.py"
$iconScript = Join-Path $root "scripts\generate_app_icon.py"
$dfModelScript = Join-Path $root "scripts\fetch_deepfilternet_model.py"
$iconOutput = Join-Path $root "assets\app_icon_v02.ico"

function Assert-SafeBuildTarget([string]$Path, [string]$ExpectedName) {
    $distParent = [System.IO.Path]::GetFullPath((Join-Path $root "dist"))
    $target = [System.IO.Path]::GetFullPath($Path)
    $expected = [System.IO.Path]::GetFullPath((Join-Path $distParent $ExpectedName))
    if (-not [string]::Equals($target, $expected, [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "Refusing to remove unexpected build target: $target"
    }
    foreach ($candidate in @($distParent, $target)) {
        if (Test-Path -LiteralPath $candidate) {
            $item = Get-Item -LiteralPath $candidate -Force
            if ($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
                throw "Refusing to remove through a reparse point: $candidate"
            }
            if (-not $item.PSIsContainer) {
                throw "Expected a directory: $candidate"
            }
        }
    }
}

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

    if ($InstallDependencies) {
        & $venvPython -m pip install --index-url $TorchIndexUrl torch==2.11.0 torchaudio==2.11.0
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to install CUDA-enabled torch/torchaudio."
        }
        & $venvPython -m pip install -r requirements-transcribe.txt pyinstaller pillow
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to install build dependencies."
        }
    }
    if (-not (Test-Path $venvPyInstaller)) {
        throw "Build dependencies are missing. Re-run with -InstallDependencies to install them."
    }
    $dfModelDir = (& $venvPython $dfModelScript --print-path).Trim()
    if ($LASTEXITCODE -ne 0 -or -not $dfModelDir) {
        throw "DeepFilterNet model fetch failed."
    }
    & $venvPython $iconScript
    if ($LASTEXITCODE -ne 0) {
        throw "Icon generation failed."
    }
    if (-not (Test-Path $iconOutput)) {
        throw "Generated icon missing: $iconOutput"
    }
    $env:TRANSCRIBE_BUNDLED_MODEL_DIR = $BundledModelDir
    $env:TRANSCRIBE_DF_MODEL_DIR = $dfModelDir
    if (Test-Path $distRoot) {
        Assert-SafeBuildTarget $distRoot "TranscriptGpuApp"
        Remove-Item -LiteralPath $distRoot -Recurse -Force
    }
    & $venvPyInstaller --noconfirm --clean transcribe_app.spec
    if ($LASTEXITCODE -ne 0) {
        throw "PyInstaller build failed."
    }

    if (-not (Test-Path $distRoot)) {
        throw "Build output missing: $distRoot"
    }

    if (Test-Path $releaseDistRoot) {
        Assert-SafeBuildTarget $releaseDistRoot "TranscriptGpuApp_V03"
        Remove-Item -LiteralPath $releaseDistRoot -Recurse -Force
    }
    Copy-Item -Recurse -Force $distRoot $releaseDistRoot

    Copy-Item $portableReadme -Destination (Join-Path $releaseDistRoot "README_FIRST.txt") -Force
    Copy-Item $portableRunbook -Destination (Join-Path $releaseDistRoot "RUNBOOK_PORTABLE.md") -Force
    Copy-Item $releaseNotes -Destination (Join-Path $releaseDistRoot "RELEASE_NOTES_V03.md") -Force
    Copy-Item (Join-Path $root "docs\PROVENANCE.md") -Destination $releaseDistRoot -Force
    Copy-Item (Join-Path $root "docs\THIRD_PARTY_AUDIO_NOTICES.md") -Destination $releaseDistRoot -Force
    Copy-Item (Join-Path $root "docs\AUDIO_FORMAT_SUPPORT.md") -Destination $releaseDistRoot -Force
    Copy-Item (Join-Path $root "docs\releases\V03_VALIDATION.md") -Destination $releaseDistRoot -Force
    $licensesDir = Join-Path $releaseDistRoot "licenses"
    New-Item -ItemType Directory -Force -Path $licensesDir | Out-Null
    Copy-Item (Join-Path $root "docs\licenses\FFmpeg-COPYING.*.txt") -Destination $licensesDir -Force
    $pyavLicense = Get-ChildItem (Join-Path $venvPath "Lib\site-packages\av-*.dist-info\licenses\LICENSE.txt") | Select-Object -First 1
    if (-not $pyavLicense) {
        throw "PyAV license is missing from the build environment."
    }
    Copy-Item $pyavLicense.FullName -Destination (Join-Path $licensesDir "PyAV-LICENSE.txt") -Force

    & $venvPython $validatorScript $releaseDistRoot --write-report (Join-Path $releaseDistRoot "portable-manifest.txt")
    if ($LASTEXITCODE -ne 0) {
        throw "Portable distribution validation failed."
    }

    Write-Host ""
    Write-Host "Build completed. Output: $releaseDistRoot"
    Write-Host "Bundled model: $BundledModelDir"
    Write-Host "Bundled DeepFilterNet model: $dfModelDir"
    Write-Host "Icon: $iconOutput"
    Write-Host "Validation manifest: $(Join-Path $releaseDistRoot 'portable-manifest.txt')"
}
finally {
    Pop-Location
}

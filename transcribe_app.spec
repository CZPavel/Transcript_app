# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs, collect_submodules


root = Path(__file__).resolve().parent
hiddenimports = collect_submodules("av") + ["faster_whisper", "ctranslate2"]
binaries = []
for package_name in ("nvidia.cublas.bin", "nvidia.cudnn.bin", "nvidia.cuda_runtime.bin"):
    try:
        binaries += collect_dynamic_libs(package_name)
    except Exception:
        pass

a = Analysis(
    ["app/transcribe_main.py"],
    pathex=[str(root)],
    binaries=binaries,
    datas=[
        (str(root / "app" / "transcribe" / "assets" / "std.rnnn"), "app/transcribe/assets"),
    ],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[str(root / "scripts" / "pyinstaller" / "runtime_hook_cuda_paths.py")],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="TranscriptGpuApp",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="TranscriptGpuApp",
)

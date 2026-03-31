# -*- mode: python ; coding: utf-8 -*-

import importlib.util
import os
import sys
import types
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules


root = Path(os.getcwd()).resolve()
icon_path = root / "assets" / "app_icon_v02.ico"


def install_torchaudio_backend_common_shim() -> None:
    try:
        import torchaudio  # type: ignore
    except Exception:
        return
    if "torchaudio.backend.common" in sys.modules:
        return
    shim = types.ModuleType("torchaudio.backend.common")
    shim.AudioMetaData = getattr(torchaudio, "AudioMetaData", object)
    sys.modules["torchaudio.backend.common"] = shim


def collect_installed_package_tree(package_name: str, dest_prefix: str) -> list[tuple[str, str]]:
    spec = importlib.util.find_spec(package_name)
    if spec is None or not spec.submodule_search_locations:
        return []
    package_dir = Path(next(iter(spec.submodule_search_locations))).resolve()
    return collect_tree(package_dir, dest_prefix)


install_torchaudio_backend_common_shim()
hiddenimports = (
    collect_submodules("av")
    + collect_submodules("df")
    + [
        "faster_whisper",
        "ctranslate2",
        "torch",
        "torchaudio",
        "libdf",
        "df.enhance",
        "df.model",
        "df.io",
        "df.deepfilternet",
        "df.deepfilternet2",
        "df.deepfilternet3",
        "df.deepfilternetmf",
    ]
)
binaries = []
for package_name in ("nvidia.cublas.bin", "nvidia.cudnn.bin", "nvidia.cuda_runtime.bin"):
    try:
        binaries += collect_dynamic_libs(package_name)
    except Exception:
        pass


def collect_tree(source: Path, dest_prefix: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    if not source.exists():
        return items
    for file_path in source.rglob("*"):
        if file_path.is_file():
            relative_parent = file_path.relative_to(source).parent
            target_dir = Path(dest_prefix) / relative_parent
            items.append((str(file_path), str(target_dir).replace("\\", "/")))
    return items


bundled_model_dir = Path(
    os.environ.get(
        "TRANSCRIBE_BUNDLED_MODEL_DIR",
        str(Path.home() / ".cache" / "faster-whisper-large-v3-direct"),
    )
).expanduser()
bundled_df_model_dir = Path(
    os.environ.get(
        "TRANSCRIBE_DF_MODEL_DIR",
        str(Path.home() / "AppData" / "Local" / "DeepFilterNet" / "DeepFilterNet" / "Cache" / "DeepFilterNet3"),
    )
).expanduser()
datas = [
    (str(root / "app" / "transcribe" / "assets" / "std.rnnn"), "app/transcribe/assets"),
]
datas += collect_data_files("faster_whisper", includes=["assets/*"])
datas += collect_data_files("df")
datas += collect_installed_package_tree("df", "df")
datas += collect_tree(bundled_model_dir, "models/large-v3")
datas += collect_tree(bundled_df_model_dir, "models/deepfilternet/DeepFilterNet3")

a = Analysis(
    ["app/transcribe_main.py"],
    pathex=[str(root)],
    binaries=binaries,
    datas=datas,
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
    icon=str(icon_path) if icon_path.exists() else None,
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

from __future__ import annotations

import ctypes
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from .types import EnvironmentCheck


REQUIRED_DLLS = ("cublas64_12.dll", "cudnn64_9.dll", "cudart64_12.dll")
NVIDIA_PACKAGE_HINTS = (
    "nvidia.cublas.bin",
    "nvidia.cudnn.bin",
    "nvidia.cuda_runtime.bin",
)
_DLL_HANDLES: list[object] = []


def _find_package_dir(module_name: str) -> Path | None:
    spec = importlib.util.find_spec(module_name)
    if spec is None:
        return None
    if spec.submodule_search_locations:
        return Path(next(iter(spec.submodule_search_locations)))
    if spec.origin:
        return Path(spec.origin).resolve().parent
    return None


def collect_nvidia_dll_directories() -> list[Path]:
    dirs: list[Path] = []
    for module_name in NVIDIA_PACKAGE_HINTS:
        package_dir = _find_package_dir(module_name)
        if package_dir and package_dir.exists():
            dirs.append(package_dir)
    unique: list[Path] = []
    seen: set[str] = set()
    for path in dirs:
        key = str(path.resolve()).lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(path.resolve())
    return unique


def add_nvidia_dll_directories() -> tuple[str, ...]:
    added: list[str] = []
    if os.name != "nt":
        return tuple(added)
    for directory in collect_nvidia_dll_directories():
        try:
            handle = os.add_dll_directory(str(directory))
            _DLL_HANDLES.append(handle)
            added.append(str(directory))
        except (FileNotFoundError, OSError):
            continue
    return tuple(added)


def _visible_dll_paths(directories: list[Path]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    visible: list[str] = []
    missing: list[str] = []
    for dll_name in REQUIRED_DLLS:
        path = next((d / dll_name for d in directories if (d / dll_name).exists()), None)
        if path is None:
            missing.append(dll_name)
        else:
            visible.append(str(path))
    return tuple(visible), tuple(missing)


def _dll_runtime_ok(visible_paths: tuple[str, ...]) -> tuple[bool, tuple[str, ...]]:
    warnings: list[str] = []
    if os.name != "nt":
        return False, ("Windows GPU runtime checks require os.name == 'nt'.",)
    try:
        for dll_path in visible_paths:
            ctypes.WinDLL(dll_path)
        return True, tuple(warnings)
    except OSError as exc:
        warnings.append(str(exc))
        return False, tuple(warnings)


def query_nvidia_smi() -> tuple[bool, str, str, tuple[str, ...]]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except Exception as exc:
        return False, "", "", (f"nvidia-smi unavailable: {exc}",)
    if result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip() or "nvidia-smi failed."
        return False, "", "", (stderr,)
    line = next((ln.strip() for ln in result.stdout.splitlines() if ln.strip()), "")
    if not line:
        return False, "", "", ("nvidia-smi returned no GPU rows.",)
    parts = [part.strip() for part in line.split(",")]
    gpu_name = parts[0] if parts else ""
    driver = parts[1] if len(parts) > 1 else ""
    return True, gpu_name, driver, ()


def inspect_runtime_environment() -> EnvironmentCheck:
    warnings: list[str] = []
    errors: list[str] = []

    faster_whisper_available = importlib.util.find_spec("faster_whisper") is not None
    ctranslate2_available = importlib.util.find_spec("ctranslate2") is not None
    av_available = importlib.util.find_spec("av") is not None

    added_dirs = list(add_nvidia_dll_directories())
    package_dirs = collect_nvidia_dll_directories()
    visible_dlls, missing_dlls = _visible_dll_paths(package_dirs)
    dll_runtime_ok, dll_warnings = _dll_runtime_ok(visible_dlls)
    warnings.extend(dll_warnings)

    gpu_visible, gpu_name, gpu_driver, gpu_warnings = query_nvidia_smi()
    warnings.extend(gpu_warnings)

    if not faster_whisper_available:
        errors.append("Package 'faster-whisper' is not installed.")
    if not ctranslate2_available:
        errors.append("Package 'ctranslate2' is not installed.")
    if not av_available:
        errors.append("Package 'av' is not installed.")
    if not visible_dlls:
        errors.append("Required CUDA/cuDNN DLLs were not found.")
    elif missing_dlls:
        errors.append(f"Missing required DLLs: {', '.join(missing_dlls)}")
    if not gpu_visible:
        errors.append("No NVIDIA GPU detected via nvidia-smi.")
    if visible_dlls and not dll_runtime_ok:
        errors.append("CUDA runtime DLLs are visible but failed to load.")

    model_cache_hint = os.environ.get("HF_HOME", "") or os.environ.get("TRANSCRIBE_MODEL_DIR", "")

    return EnvironmentCheck(
        python_version=sys.version.split()[0],
        faster_whisper_available=faster_whisper_available,
        ctranslate2_available=ctranslate2_available,
        av_available=av_available,
        nvidia_gpu_visible=gpu_visible,
        cuda_runtime_ok=dll_runtime_ok,
        required_dlls_visible=not missing_dlls and bool(visible_dlls),
        gpu_name=gpu_name,
        gpu_driver=gpu_driver,
        dll_directories=tuple(str(path) for path in package_dirs or [Path(p) for p in added_dirs if p]),
        visible_dlls=visible_dlls,
        missing_dlls=missing_dlls,
        model_cache_hint=model_cache_hint,
        warnings=tuple(warnings),
        errors=tuple(errors),
    )

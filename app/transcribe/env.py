from __future__ import annotations

import ctypes
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

from .runtime_paths import resolve_faster_whisper_asset, resolve_model_source, resolve_portable_root
from .types import EnvironmentCheck


REQUIRED_DLLS = ("cublas64_12.dll", "cudnn64_9.dll", "cudart64_12.dll")
MINIMUM_VRAM_MB = 8_000
RECOMMENDED_VRAM_MB = 10_000
REQUIRED_VAD_ASSET = "silero_vad_v6.onnx"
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


def query_nvidia_smi() -> tuple[bool, str, str, int | None, tuple[str, ...]]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=False,
            timeout=5,
        )
    except Exception as exc:
        return False, "", "", None, (f"nvidia-smi unavailable: {exc}",)
    if result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip() or "nvidia-smi failed."
        return False, "", "", None, (stderr,)
    line = next((ln.strip() for ln in result.stdout.splitlines() if ln.strip()), "")
    if not line:
        return False, "", "", None, ("nvidia-smi returned no GPU rows.",)
    parts = [part.strip() for part in line.split(",")]
    gpu_name = parts[0] if parts else ""
    driver = parts[1] if len(parts) > 1 else ""
    memory_total_mb: int | None = None
    if len(parts) > 2:
        try:
            memory_total_mb = int(parts[2])
        except ValueError:
            memory_total_mb = None
    return True, gpu_name, driver, memory_total_mb, ()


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

    gpu_visible, gpu_name, gpu_driver, gpu_memory_total_mb, gpu_warnings = query_nvidia_smi()
    warnings.extend(gpu_warnings)
    model_resolution = resolve_model_source()
    vad_asset_path = resolve_faster_whisper_asset(REQUIRED_VAD_ASSET)
    vad_asset_present = vad_asset_path.exists()
    portable_root = resolve_portable_root()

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
        errors.append("No NVIDIA GPU found. Transcript_app requires an NVIDIA CUDA GPU.")
    if visible_dlls and not dll_runtime_ok:
        errors.append("CUDA runtime not found or failed to load correctly.")
    if getattr(sys, "frozen", False) and model_resolution.source_kind != "bundled_portable":
        errors.append("Model bundle missing. Portable EXE folder must contain a bundled large-v3 model.")
    elif model_resolution.source_kind == "alias":
        warnings.append("No local model bundle or cache found; model resolution may require network access.")
    if not vad_asset_present:
        errors.append("Bundled faster-whisper VAD asset missing.")
    if gpu_memory_total_mb is not None:
        if gpu_memory_total_mb < MINIMUM_VRAM_MB:
            errors.append(
                f"Insufficient VRAM for large-v3. Detected {gpu_memory_total_mb} MB, require at least {MINIMUM_VRAM_MB} MB."
            )
        elif gpu_memory_total_mb < RECOMMENDED_VRAM_MB:
            warnings.append(
                f"VRAM below recommended level for large-v3 ({gpu_memory_total_mb} MB detected, {RECOMMENDED_VRAM_MB} MB recommended)."
            )

    model_cache_hint = model_resolution.resolved_path or os.environ.get("HF_HOME", "") or os.environ.get("TRANSCRIBE_MODEL_DIR", "")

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
        gpu_memory_total_mb=gpu_memory_total_mb,
        minimum_vram_mb=MINIMUM_VRAM_MB,
        recommended_vram_mb=RECOMMENDED_VRAM_MB,
        dll_directories=tuple(str(path) for path in package_dirs or [Path(p) for p in added_dirs if p]),
        visible_dlls=visible_dlls,
        missing_dlls=missing_dlls,
        model_cache_hint=model_cache_hint,
        model_source_kind=model_resolution.source_kind,
        model_path_hint=model_resolution.resolved_path,
        vad_asset_present=vad_asset_present,
        vad_asset_path=str(vad_asset_path),
        portable_root=str(portable_root),
        warnings=tuple(warnings),
        errors=tuple(errors),
    )


def build_environment_report_lines(environment: EnvironmentCheck) -> list[str]:
    status = "READY" if environment.ready else "NOT READY"
    lines = [f"Environment status: {status}"]
    lines.append(f"Python: {environment.python_version}")
    if environment.portable_root:
        lines.append(f"Portable root: {environment.portable_root}")
    if environment.gpu_name:
        gpu_line = f"GPU: {environment.gpu_name}"
        if environment.gpu_driver:
            gpu_line += f" | driver={environment.gpu_driver}"
        if environment.gpu_memory_total_mb is not None:
            gpu_line += f" | VRAM={environment.gpu_memory_total_mb} MB"
        lines.append(gpu_line)
    if environment.model_source_kind or environment.model_path_hint:
        lines.append(
            "Model source: "
            f"{environment.model_source_kind or 'unknown'}"
            f"{f' | {environment.model_path_hint}' if environment.model_path_hint else ''}"
        )
    lines.append(
        "VAD asset: "
        f"{'present' if environment.vad_asset_present else 'missing'}"
        f"{f' | {environment.vad_asset_path}' if environment.vad_asset_path else ''}"
    )
    if environment.visible_dlls:
        lines.append(f"CUDA DLLs: {', '.join(Path(p).name for p in environment.visible_dlls)}")
    if environment.missing_dlls:
        lines.append(f"Missing DLLs: {', '.join(environment.missing_dlls)}")
    if environment.errors:
        lines.append("Errors:")
        lines.extend(f"- {item}" for item in environment.errors)
    if environment.warnings:
        lines.append("Warnings:")
        lines.extend(f"- {item}" for item in environment.warnings)
    return lines


def build_not_ready_user_message(environment: EnvironmentCheck) -> str:
    reasons = list(environment.errors) or ["GPU environment is not ready."]
    hints: list[str] = []
    if not environment.nvidia_gpu_visible:
        hints.append("Check that the PC has an NVIDIA CUDA-capable GPU and that the driver is installed.")
    if not environment.cuda_runtime_ok or not environment.required_dlls_visible:
        hints.append("Check bundled/system CUDA 12 + cuDNN 9 runtime DLLs and verify nvidia-smi works.")
    if environment.gpu_memory_total_mb is not None and environment.gpu_memory_total_mb < environment.minimum_vram_mb:
        hints.append(
            f"large-v3 requires at least {environment.minimum_vram_mb} MB VRAM on this app profile."
        )
    if getattr(sys, "frozen", False) and environment.model_source_kind != "bundled_portable":
        hints.append("Portable EXE folder must contain models\\large-v3 with model.bin and tokenizer/config files.")
    if not environment.vad_asset_present:
        hints.append(
            "Portable/source runtime must contain faster_whisper\\assets\\silero_vad_v6.onnx for vad_filter=True."
        )
    hints.append("Review the run/session log for details and run 'TranscriptGpuApp.exe --env-report' for a full report.")
    body = ["Transcript_app cannot start because the GPU preflight failed.", "", "Problems:"]
    body.extend(f"- {item}" for item in reasons)
    if hints:
        body.extend(["", "Suggested checks:"])
        body.extend(f"- {item}" for item in hints)
    return "\n".join(body)

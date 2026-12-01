from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .env import REQUIRED_DLLS


@dataclass(slots=True)
class PortableDistributionReport:
    dist_root: Path
    exe_path: Path
    model_dir: Path
    ai_model_dir: Path
    ai_package_dir: Path
    ai_module_path: Path
    asset_path: Path
    vad_asset_path: Path
    helper_mode: str
    found_dlls: dict[str, str] = field(default_factory=dict)
    missing_items: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    env_report: dict[str, object] | None = None
    audio_report: dict[str, object] | None = None
    audio_library_paths: list[str] = field(default_factory=list)

    @property
    def ready(self) -> bool:
        return not self.missing_items


def inspect_portable_distribution(dist_root: Path, *, run_env_report: bool = False) -> PortableDistributionReport:
    dist_root = dist_root.resolve()
    exe_path = dist_root / "TranscriptGpuApp.exe"
    model_candidates = [
        dist_root / "models" / "large-v3",
        dist_root / "_internal" / "models" / "large-v3",
    ]
    ai_model_candidates = [
        dist_root / "models" / "deepfilternet" / "DeepFilterNet3",
        dist_root / "_internal" / "models" / "deepfilternet" / "DeepFilterNet3",
    ]
    ai_package_candidates = [
        dist_root / "df",
        dist_root / "_internal" / "df",
    ]
    ai_module_candidates = [
        dist_root / "df" / "deepfilternet3.py",
        dist_root / "_internal" / "df" / "deepfilternet3.py",
    ]
    asset_candidates = [
        dist_root / "app" / "transcribe" / "assets" / "std.rnnn",
        dist_root / "_internal" / "app" / "transcribe" / "assets" / "std.rnnn",
    ]
    vad_asset_candidates = [
        dist_root / "faster_whisper" / "assets" / "silero_vad_v6.onnx",
        dist_root / "_internal" / "faster_whisper" / "assets" / "silero_vad_v6.onnx",
    ]
    model_dir = next((path for path in model_candidates if (path / "model.bin").exists()), model_candidates[0])
    ai_model_dir = next((path for path in ai_model_candidates if (path / "config.ini").exists()), ai_model_candidates[0])
    ai_package_dir = next((path for path in ai_package_candidates if path.exists()), ai_package_candidates[0])
    ai_module_path = next((path for path in ai_module_candidates if path.exists()), ai_module_candidates[0])
    asset_path = next((path for path in asset_candidates if path.exists()), asset_candidates[0])
    vad_asset_path = next((path for path in vad_asset_candidates if path.exists()), vad_asset_candidates[0])
    report = PortableDistributionReport(
        dist_root=dist_root,
        exe_path=exe_path,
        model_dir=model_dir,
        ai_model_dir=ai_model_dir,
        ai_package_dir=ai_package_dir,
        ai_module_path=ai_module_path,
        asset_path=asset_path,
        vad_asset_path=vad_asset_path,
        helper_mode="same-exe --worker-helper/--preprocess-helper",
    )

    if not exe_path.exists():
        report.missing_items.append("TranscriptGpuApp.exe")
    if not (model_dir / "model.bin").exists():
        report.missing_items.append("models/large-v3/model.bin")
    if not (ai_model_dir / "config.ini").exists():
        report.missing_items.append("models/deepfilternet/DeepFilterNet3/config.ini")
    if not ai_package_dir.exists():
        report.missing_items.append("df/")
    if not ai_module_path.exists():
        report.missing_items.append("df/deepfilternet3.py")
    if not asset_path.exists():
        report.missing_items.append("app/transcribe/assets/std.rnnn")
    if not vad_asset_path.exists():
        report.missing_items.append("faster_whisper/assets/silero_vad_v6.onnx")

    for dll_name in REQUIRED_DLLS:
        hit = next((path for path in dist_root.rglob(dll_name)), None)
        if hit is None:
            report.missing_items.append(dll_name)
        else:
            report.found_dlls[dll_name] = str(hit.resolve())

    for lib_dir in (dist_root / "av.libs", dist_root / "_internal" / "av.libs"):
        if lib_dir.is_dir():
            report.audio_library_paths.extend(str(path) for path in sorted(lib_dir.glob("*.dll")))
    if not report.audio_library_paths:
        report.warnings.append("No DLLs found in av.libs; actual audio decoding must be checked in the executable.")

    if run_env_report and exe_path.exists():
        try:
            with tempfile.TemporaryDirectory(prefix="transcript-portable-check-") as temp_dir:
                result_path = Path(temp_dir) / "env.json"
                result = subprocess.run(
                    [str(exe_path), "--env-report", "--json", "--output-json", str(result_path)],
                    timeout=90, check=False, cwd=str(dist_root),
                )
                if not result_path.exists():
                    raise RuntimeError(f"Environment report was not written (exit {result.returncode}).")
                report.env_report = json.loads(result_path.read_text(encoding="utf-8"))
                if not bool(report.env_report.get("ai_runtime_import_ok", False)):
                    report.missing_items.append("DeepFilterNet runtime import test failed")
                if result.returncode != 0:
                    report.missing_items.append("Portable environment is not ready")
                audio_path = Path(temp_dir) / "audio.json"
                audio_result = subprocess.run(
                    [str(exe_path), "--audio-self-test", "--output-json", str(audio_path)],
                    timeout=60, check=False, cwd=str(dist_root),
                )
                if not audio_path.exists():
                    raise RuntimeError(f"Audio self-test report was not written (exit {audio_result.returncode}).")
                report.audio_report = json.loads(audio_path.read_text(encoding="utf-8"))
                if audio_result.returncode != 0 or not report.audio_report.get("ok"):
                    report.missing_items.append("Portable audio decoding self-test failed")
        except Exception as exc:
            report.missing_items.append(f"Portable runtime validation failed: {exc}")
    return report


def render_portable_distribution_report(report: PortableDistributionReport) -> str:
    lines = [
        "# Portable Distribution Validation",
        f"Dist root: {report.dist_root}",
        f"Executable: {report.exe_path}",
        f"Bundled model: {report.model_dir}",
        f"Bundled DeepFilterNet model: {report.ai_model_dir}",
        f"Bundled DeepFilterNet package dir: {report.ai_package_dir}",
        f"Bundled DeepFilterNet entry module: {report.ai_module_path}",
        f"ARNNDN asset: {report.asset_path}",
        f"VAD asset: {report.vad_asset_path}",
        f"Helper entry mode: {report.helper_mode}",
        "",
        "## CUDA DLLs",
    ]
    if report.found_dlls:
        for dll_name, dll_path in sorted(report.found_dlls.items()):
            lines.append(f"- {dll_name}: {dll_path}")
    else:
        lines.append("- none found")
    lines.extend(["", "## PyAV native libraries"])
    lines.extend(f"- {path}" for path in report.audio_library_paths)
    if not report.audio_library_paths:
        lines.append("- none found")
    lines.extend(["", "## Missing items"])
    if report.missing_items:
        lines.extend(f"- {item}" for item in report.missing_items)
    else:
        lines.append("- none")
    if report.warnings:
        lines.extend(["", "## Warnings"])
        lines.extend(f"- {item}" for item in report.warnings)
    if report.env_report is not None:
        lines.extend(
            [
                "",
                "## Embedded env report",
                json.dumps(report.env_report, ensure_ascii=False, indent=2),
            ]
        )
    if report.audio_report is not None:
        lines.extend(["", "## Embedded audio decode self-test", json.dumps(report.audio_report, ensure_ascii=False, indent=2)])
    lines.extend(["", f"Ready: {'YES' if report.ready else 'NO'}"])
    return "\n".join(lines) + "\n"


def portable_validation_exit_code(report: PortableDistributionReport) -> int:
    return 0 if report.ready else 2


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()
    validation = inspect_portable_distribution(target, run_env_report=True)
    print(render_portable_distribution_report(validation))
    raise SystemExit(portable_validation_exit_code(validation))

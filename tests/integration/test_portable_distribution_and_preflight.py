from __future__ import annotations

import tkinter as tk
from pathlib import Path
import json
import subprocess

import pytest

from app.transcribe.portable_validation import inspect_portable_distribution
from app.transcribe.types import EnvironmentCheck
from app.transcribe_gui import TranscriptGpuApp


def _not_ready_env() -> EnvironmentCheck:
    return EnvironmentCheck(
        python_version="3.11.9",
        faster_whisper_available=True,
        ctranslate2_available=True,
        av_available=True,
        nvidia_gpu_visible=False,
        cuda_runtime_ok=False,
        required_dlls_visible=False,
        gpu_name="",
        gpu_driver="",
        errors=("No NVIDIA GPU found. Transcript_app requires an NVIDIA CUDA GPU.",),
    )


def _base_ready_env(*, ai_ready: bool) -> EnvironmentCheck:
    return EnvironmentCheck(
        python_version="3.11.9",
        faster_whisper_available=True,
        ctranslate2_available=True,
        av_available=True,
        nvidia_gpu_visible=True,
        cuda_runtime_ok=True,
        required_dlls_visible=True,
        gpu_name="RTX Test",
        gpu_driver="999.99",
        deepfilternet_available=ai_ready,
        torch_available=ai_ready,
        torchaudio_available=ai_ready,
        ai_runtime_import_ok=ai_ready,
        ai_cuda_available=ai_ready,
        ai_model_present=ai_ready,
        ai_errors=() if ai_ready else ("DeepFilterNet package is not installed.",),
    )


def test_gui_blocks_start_when_environment_not_ready(monkeypatch) -> None:
    try:
        app = TranscriptGpuApp(startup_check=False)
    except tk.TclError as exc:
        pytest.skip(f"Tk not available in this environment: {exc}")

    captured: list[tuple[str, str]] = []
    monkeypatch.setattr("app.transcribe_gui.messagebox.showerror", lambda title, message: captured.append((title, message)))
    try:
        app._handle_environment(_not_ready_env())
        assert str(app.btn_start.cget("state")) == tk.DISABLED
        app._start()
        assert captured
        assert "GPU preflight failed" in captured[0][1]
        assert "No NVIDIA GPU found" in captured[0][1]
    finally:
        app.destroy()


def test_inspect_portable_distribution_reports_expected_bundle(tmp_path: Path) -> None:
    dist_root = tmp_path / "TranscriptGpuApp"
    (dist_root / "models" / "large-v3").mkdir(parents=True)
    (dist_root / "models" / "large-v3" / "model.bin").write_bytes(b"model")
    (dist_root / "models" / "deepfilternet" / "DeepFilterNet3").mkdir(parents=True)
    (dist_root / "models" / "deepfilternet" / "DeepFilterNet3" / "config.ini").write_text("[model]\n")
    (dist_root / "df").mkdir(parents=True)
    (dist_root / "df" / "deepfilternet3.py").write_text("# df module\n")
    (dist_root / "app" / "transcribe" / "assets").mkdir(parents=True)
    (dist_root / "app" / "transcribe" / "assets" / "std.rnnn").write_bytes(b"arnndn")
    (dist_root / "faster_whisper" / "assets").mkdir(parents=True)
    (dist_root / "faster_whisper" / "assets" / "silero_vad_v6.onnx").write_bytes(b"vad")
    (dist_root / "TranscriptGpuApp.exe").write_bytes(b"exe")
    for dll_name in ("cublas64_12.dll", "cudnn64_9.dll", "cudart64_12.dll"):
        dll_path = dist_root / "runtime" / dll_name
        dll_path.parent.mkdir(parents=True, exist_ok=True)
        dll_path.write_bytes(b"dll")

    report = inspect_portable_distribution(dist_root, run_env_report=False)

    assert report.ready is True
    assert report.missing_items == []
    assert report.found_dlls["cublas64_12.dll"].endswith("cublas64_12.dll")
    assert report.vad_asset_path.name == "silero_vad_v6.onnx"
    assert report.ai_module_path.name == "deepfilternet3.py"


def test_inspect_portable_distribution_flags_missing_vad_asset(tmp_path: Path) -> None:
    dist_root = tmp_path / "TranscriptGpuApp"
    (dist_root / "models" / "large-v3").mkdir(parents=True)
    (dist_root / "models" / "large-v3" / "model.bin").write_bytes(b"model")
    (dist_root / "models" / "deepfilternet" / "DeepFilterNet3").mkdir(parents=True)
    (dist_root / "models" / "deepfilternet" / "DeepFilterNet3" / "config.ini").write_text("[model]\n")
    (dist_root / "df").mkdir(parents=True)
    (dist_root / "app" / "transcribe" / "assets").mkdir(parents=True)
    (dist_root / "app" / "transcribe" / "assets" / "std.rnnn").write_bytes(b"arnndn")
    (dist_root / "TranscriptGpuApp.exe").write_bytes(b"exe")
    for dll_name in ("cublas64_12.dll", "cudnn64_9.dll", "cudart64_12.dll"):
        dll_path = dist_root / "runtime" / dll_name
        dll_path.parent.mkdir(parents=True, exist_ok=True)
        dll_path.write_bytes(b"dll")

    report = inspect_portable_distribution(dist_root, run_env_report=False)

    assert report.ready is False
    assert "df/deepfilternet3.py" in report.missing_items
    assert "faster_whisper/assets/silero_vad_v6.onnx" in report.missing_items


def test_portable_validation_uses_json_files_for_windowed_exe(monkeypatch, tmp_path: Path) -> None:
    exe = tmp_path / "TranscriptGpuApp.exe"
    exe.write_bytes(b"stub")
    calls: list[list[str]] = []

    def run(command, **_kwargs):
        calls.append(command)
        output = Path(command[command.index("--output-json") + 1])
        payload = {"ai_runtime_import_ok": True} if "--env-report" in command else {"ok": True}
        output.write_text(json.dumps(payload), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr("app.transcribe.portable_validation.subprocess.run", run)
    report = inspect_portable_distribution(tmp_path, run_env_report=True)

    assert len(calls) == 2
    assert report.env_report == {"ai_runtime_import_ok": True}
    assert report.audio_report == {"ok": True}
    assert not any("runtime validation failed" in item for item in report.missing_items)


def test_portable_validation_fails_when_exe_does_not_write_report(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "TranscriptGpuApp.exe").write_bytes(b"stub")
    monkeypatch.setattr(
        "app.transcribe.portable_validation.subprocess.run",
        lambda command, **_kwargs: subprocess.CompletedProcess(command, 0),
    )

    report = inspect_portable_distribution(tmp_path, run_env_report=True)

    assert any("report was not written" in item for item in report.missing_items)


def test_gui_blocks_add_ai_enhance_when_ai_runtime_not_ready(monkeypatch, tmp_path: Path) -> None:
    try:
        app = TranscriptGpuApp(startup_check=False)
    except tk.TclError as exc:
        pytest.skip(f"Tk not available in this environment: {exc}")

    captured: list[tuple[str, str]] = []
    monkeypatch.setattr("app.transcribe_gui.messagebox.showerror", lambda title, message: captured.append((title, message)))
    try:
        input_path = tmp_path / "meeting.mp3"
        input_path.write_bytes(b"fake")
        out_dir = tmp_path / "out"
        out_dir.mkdir()

        app._handle_environment(_base_ready_env(ai_ready=False))
        app.var_input.set(str(input_path))
        app.var_output_dir.set(str(out_dir))
        app.var_processing_mode.set("quad_compare")
        app.var_add_ai_enhance.set(True)
        app._update_processing_mode_ui()

        assert str(app.btn_start.cget("state")) == tk.DISABLED
        app._start()
        assert captured
        assert "Add AI Enhance" in captured[0][1]
    finally:
        app.destroy()

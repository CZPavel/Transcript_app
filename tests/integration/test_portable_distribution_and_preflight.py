from __future__ import annotations

import tkinter as tk
from pathlib import Path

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


def test_inspect_portable_distribution_flags_missing_vad_asset(tmp_path: Path) -> None:
    dist_root = tmp_path / "TranscriptGpuApp"
    (dist_root / "models" / "large-v3").mkdir(parents=True)
    (dist_root / "models" / "large-v3" / "model.bin").write_bytes(b"model")
    (dist_root / "app" / "transcribe" / "assets").mkdir(parents=True)
    (dist_root / "app" / "transcribe" / "assets" / "std.rnnn").write_bytes(b"arnndn")
    (dist_root / "TranscriptGpuApp.exe").write_bytes(b"exe")
    for dll_name in ("cublas64_12.dll", "cudnn64_9.dll", "cudart64_12.dll"):
        dll_path = dist_root / "runtime" / dll_name
        dll_path.parent.mkdir(parents=True, exist_ok=True)
        dll_path.write_bytes(b"dll")

    report = inspect_portable_distribution(dist_root, run_env_report=False)

    assert report.ready is False
    assert "faster_whisper/assets/silero_vad_v6.onnx" in report.missing_items

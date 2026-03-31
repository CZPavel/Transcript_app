from __future__ import annotations

import sys
from pathlib import Path

from app.transcribe.env import (
    build_ai_not_ready_user_message,
    build_environment_report_lines,
    build_not_ready_user_message,
    inspect_runtime_environment,
)
from app.transcribe.runtime_paths import resolve_deepfilternet_model_source, resolve_faster_whisper_asset, resolve_model_source
from app.transcribe.types import EnvironmentCheck, ModelResolution


def test_resolve_model_source_prefers_bundled_portable(monkeypatch, tmp_path: Path) -> None:
    bundled = tmp_path / "portable" / "models" / "large-v3"
    bundled.mkdir(parents=True)
    (bundled / "model.bin").write_bytes(b"model")

    monkeypatch.setattr("app.transcribe.runtime_paths.resolve_portable_root", lambda: bundled.parents[1])
    monkeypatch.setattr("app.transcribe.runtime_paths.resolve_packaged_root", lambda: bundled.parents[1])

    resolution = resolve_model_source()

    assert resolution.source_kind == "bundled_portable"
    assert Path(resolution.resolved_path) == bundled.resolve()
    assert resolution.local_only is True


def test_resolve_faster_whisper_asset_prefers_portable_bundle(monkeypatch, tmp_path: Path) -> None:
    vad_asset = tmp_path / "portable" / "faster_whisper" / "assets" / "silero_vad_v6.onnx"
    vad_asset.parent.mkdir(parents=True)
    vad_asset.write_bytes(b"vad")

    monkeypatch.setattr("app.transcribe.runtime_paths.resolve_portable_root", lambda: vad_asset.parents[2])
    monkeypatch.setattr("app.transcribe.runtime_paths.resolve_packaged_root", lambda: vad_asset.parents[2])

    resolved = resolve_faster_whisper_asset("silero_vad_v6.onnx")

    assert resolved == vad_asset.resolve()


def test_inspect_runtime_environment_flags_insufficient_vram(monkeypatch, tmp_path: Path) -> None:
    model_dir = tmp_path / "models" / "large-v3"
    model_dir.mkdir(parents=True)
    (model_dir / "model.bin").write_bytes(b"model")

    monkeypatch.setattr("app.transcribe.env.importlib.util.find_spec", lambda _name: object())
    monkeypatch.setattr("app.transcribe.env.add_nvidia_dll_directories", lambda: ())
    monkeypatch.setattr("app.transcribe.env.collect_nvidia_dll_directories", lambda: [tmp_path])
    monkeypatch.setattr(
        "app.transcribe.env._visible_dll_paths",
        lambda _directories: (
            tuple(str(tmp_path / name) for name in ("cublas64_12.dll", "cudnn64_9.dll", "cudart64_12.dll")),
            (),
        ),
    )
    monkeypatch.setattr("app.transcribe.env._dll_runtime_ok", lambda _paths: (True, ()))
    monkeypatch.setattr(
        "app.transcribe.env.query_nvidia_smi",
        lambda: (True, "RTX Test", "999.99", 7000, ()),
    )
    monkeypatch.setattr(
        "app.transcribe.env.resolve_model_source",
        lambda: ModelResolution(resolved_path=str(model_dir), source_kind="bundled_portable", local_only=True),
    )
    monkeypatch.setattr("app.transcribe.env.resolve_portable_root", lambda: tmp_path / "portable")
    monkeypatch.setattr(
        "app.transcribe.env.probe_deepfilternet_runtime",
        lambda: type("Probe", (), {"ready": True, "errors": ()})(),
    )

    environment = inspect_runtime_environment()

    assert environment.ready is False
    assert any("Insufficient VRAM" in item for item in environment.errors)
    report = "\n".join(build_environment_report_lines(environment))
    assert "VRAM=7000 MB" in report
    assert "bundled_portable" in report
    not_ready_message = build_not_ready_user_message(environment)
    assert "at least 8000 MB VRAM" in not_ready_message


def test_inspect_runtime_environment_requires_bundled_model_in_frozen_mode(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("app.transcribe.env.importlib.util.find_spec", lambda _name: object())
    monkeypatch.setattr("app.transcribe.env.add_nvidia_dll_directories", lambda: ())
    monkeypatch.setattr("app.transcribe.env.collect_nvidia_dll_directories", lambda: [tmp_path])
    monkeypatch.setattr(
        "app.transcribe.env._visible_dll_paths",
        lambda _directories: (
            tuple(str(tmp_path / name) for name in ("cublas64_12.dll", "cudnn64_9.dll", "cudart64_12.dll")),
            (),
        ),
    )
    monkeypatch.setattr("app.transcribe.env._dll_runtime_ok", lambda _paths: (True, ()))
    monkeypatch.setattr(
        "app.transcribe.env.query_nvidia_smi",
        lambda: (True, "RTX Test", "999.99", 16000, ()),
    )
    monkeypatch.setattr(
        "app.transcribe.env.resolve_model_source",
        lambda: ModelResolution(resolved_path="large-v3", source_kind="alias", local_only=False),
    )
    monkeypatch.setattr(
        "app.transcribe.env.resolve_faster_whisper_asset",
        lambda _name: tmp_path / "portable" / "faster_whisper" / "assets" / "silero_vad_v6.onnx",
    )
    monkeypatch.setattr("app.transcribe.env.resolve_portable_root", lambda: tmp_path / "portable")
    monkeypatch.setattr(
        "app.transcribe.env.probe_deepfilternet_runtime",
        lambda: type("Probe", (), {"ready": True, "errors": ()})(),
    )
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    environment = inspect_runtime_environment()

    assert environment.ready is False
    assert any("Model bundle missing" in item for item in environment.errors)


def test_inspect_runtime_environment_flags_missing_vad_asset(monkeypatch, tmp_path: Path) -> None:
    model_dir = tmp_path / "models" / "large-v3"
    model_dir.mkdir(parents=True)
    (model_dir / "model.bin").write_bytes(b"model")

    monkeypatch.setattr("app.transcribe.env.importlib.util.find_spec", lambda _name: object())
    monkeypatch.setattr("app.transcribe.env.add_nvidia_dll_directories", lambda: ())
    monkeypatch.setattr("app.transcribe.env.collect_nvidia_dll_directories", lambda: [tmp_path])
    monkeypatch.setattr(
        "app.transcribe.env._visible_dll_paths",
        lambda _directories: (
            tuple(str(tmp_path / name) for name in ("cublas64_12.dll", "cudnn64_9.dll", "cudart64_12.dll")),
            (),
        ),
    )
    monkeypatch.setattr("app.transcribe.env._dll_runtime_ok", lambda _paths: (True, ()))
    monkeypatch.setattr(
        "app.transcribe.env.query_nvidia_smi",
        lambda: (True, "RTX Test", "999.99", 16000, ()),
    )
    monkeypatch.setattr(
        "app.transcribe.env.resolve_model_source",
        lambda: ModelResolution(resolved_path=str(model_dir), source_kind="bundled_portable", local_only=True),
    )
    monkeypatch.setattr(
        "app.transcribe.env.resolve_faster_whisper_asset",
        lambda _name: tmp_path / "portable" / "faster_whisper" / "assets" / "silero_vad_v6.onnx",
    )
    monkeypatch.setattr("app.transcribe.env.resolve_portable_root", lambda: tmp_path / "portable")
    monkeypatch.setattr(
        "app.transcribe.env.probe_deepfilternet_runtime",
        lambda: type("Probe", (), {"ready": True, "errors": ()})(),
    )

    environment = inspect_runtime_environment()

    assert environment.ready is False
    assert environment.vad_asset_present is False
    assert any("Bundled faster-whisper VAD asset missing" in item for item in environment.errors)
    report = "\n".join(build_environment_report_lines(environment))
    assert "VAD asset: missing" in report
    not_ready_message = build_not_ready_user_message(environment)
    assert "silero_vad_v6.onnx" in not_ready_message


def test_resolve_deepfilternet_model_source_prefers_bundled_portable(monkeypatch, tmp_path: Path) -> None:
    bundled = tmp_path / "portable" / "models" / "deepfilternet" / "DeepFilterNet3"
    bundled.mkdir(parents=True)
    (bundled / "config.ini").write_text("[model]\n", encoding="utf-8")

    monkeypatch.setattr("app.transcribe.runtime_paths.resolve_portable_root", lambda: bundled.parents[2])
    monkeypatch.setattr("app.transcribe.runtime_paths.resolve_packaged_root", lambda: bundled.parents[2])

    resolution = resolve_deepfilternet_model_source()

    assert resolution.source_kind == "bundled_portable"
    assert Path(resolution.resolved_path) == bundled.resolve()


def test_build_ai_not_ready_user_message_mentions_cuda_and_model() -> None:
    environment = EnvironmentCheck(
        python_version="3.11.9",
        faster_whisper_available=True,
        ctranslate2_available=True,
        av_available=True,
        nvidia_gpu_visible=True,
        cuda_runtime_ok=True,
        required_dlls_visible=True,
        ai_runtime_import_ok=False,
        torch_available=True,
        ai_errors=(
            "Required DeepFilterNet module missing or broken: df.deepfilternet3 (ModuleNotFoundError)",
            "DeepFilterNet GPU runtime is not available (torch CUDA is unavailable).",
            "DeepFilterNet model bundle/cache is missing.",
        ),
    )
    message = build_ai_not_ready_user_message(environment)
    assert "DeepFilterNet" in message
    assert "CUDA-enabled PyTorch" in message
    assert "DeepFilterNet3" in message
    assert "df.deepfilternet3" in message


def test_inspect_runtime_environment_flags_missing_deepfilternet_submodule(monkeypatch, tmp_path: Path) -> None:
    model_dir = tmp_path / "models" / "large-v3"
    model_dir.mkdir(parents=True)
    (model_dir / "model.bin").write_bytes(b"model")
    df_model_dir = tmp_path / "models" / "deepfilternet" / "DeepFilterNet3"
    df_model_dir.mkdir(parents=True)
    (df_model_dir / "config.ini").write_text("[model]\n", encoding="utf-8")
    vad_asset = tmp_path / "portable" / "faster_whisper" / "assets" / "silero_vad_v6.onnx"
    vad_asset.parent.mkdir(parents=True, exist_ok=True)
    vad_asset.write_bytes(b"vad")

    monkeypatch.setattr("app.transcribe.env.importlib.util.find_spec", lambda _name: object())
    monkeypatch.setattr("app.transcribe.env.add_nvidia_dll_directories", lambda: ())
    monkeypatch.setattr("app.transcribe.env.collect_nvidia_dll_directories", lambda: [tmp_path])
    monkeypatch.setattr(
        "app.transcribe.env._visible_dll_paths",
        lambda _directories: (
            tuple(str(tmp_path / name) for name in ("cublas64_12.dll", "cudnn64_9.dll", "cudart64_12.dll")),
            (),
        ),
    )
    monkeypatch.setattr("app.transcribe.env._dll_runtime_ok", lambda _paths: (True, ()))
    monkeypatch.setattr(
        "app.transcribe.env.query_nvidia_smi",
        lambda: (True, "RTX Test", "999.99", 16000, ()),
    )
    monkeypatch.setattr(
        "app.transcribe.env.resolve_model_source",
        lambda: ModelResolution(resolved_path=str(model_dir), source_kind="bundled_portable", local_only=True),
    )
    monkeypatch.setattr(
        "app.transcribe.env.resolve_deepfilternet_model_source",
        lambda: ModelResolution(resolved_path=str(df_model_dir), source_kind="bundled_portable", local_only=True),
    )
    monkeypatch.setattr("app.transcribe.env.resolve_faster_whisper_asset", lambda _name: vad_asset)
    monkeypatch.setattr("app.transcribe.env.resolve_portable_root", lambda: tmp_path / "portable")
    monkeypatch.setattr(
        "app.transcribe.env.probe_deepfilternet_runtime",
        lambda: type(
            "Probe",
            (),
            {
                "ready": False,
                "errors": ("Required DeepFilterNet module missing or broken: df.deepfilternet3 (ModuleNotFoundError)",),
            },
        )(),
    )

    environment = inspect_runtime_environment()

    assert environment.ai_ready is False
    assert environment.ai_runtime_import_ok is False
    assert any("df.deepfilternet3" in item for item in environment.ai_errors)
    report = "\n".join(build_environment_report_lines(environment))
    assert "imports=False" in report

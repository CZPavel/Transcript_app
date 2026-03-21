from __future__ import annotations

from pathlib import Path

from app.transcribe.formatting import (
    build_output_path,
    build_primary_output_path,
    format_raw_segment_line,
    format_seconds_compact,
)
from app.transcribe.preprocessing import build_preprocess_plan, build_preprocess_subprocess_command
from app.transcribe.runtime_paths import resolve_model_source
from app.transcribe.service import should_retry_with_int8_float16
from app.transcribe.worker import estimate_eta_seconds


def test_format_seconds_compact_and_raw_line_contract() -> None:
    assert format_seconds_compact(12.34) == "12.3"
    assert format_raw_segment_line(12.34, 14.68, " ahoj svete ") == "[12.3-14.7] ahoj svete"


def test_build_output_path_matches_contract() -> None:
    output = build_output_path(Path("C:/tmp/sample.mp3"), Path("D:/out"))
    assert output.as_posix().endswith("/sample.transcript.raw.large-v3-gpu.txt")
    compare_output = build_primary_output_path(Path("C:/tmp/sample.mp3"), Path("D:/out"), "quad_compare")
    assert compare_output.as_posix().endswith("/sample.quad_compare.md")
    legacy_output = build_primary_output_path(Path("C:/tmp/sample.mp3"), Path("D:/out"), "triple_compare")
    assert legacy_output.as_posix().endswith("/sample.quad_compare.md")


def test_estimate_eta_seconds() -> None:
    assert estimate_eta_seconds(0.0, 120.0, 10.0) is None
    assert round(float(estimate_eta_seconds(30.0, 120.0, 15.0)), 1) == 45.0


def test_gpu_retry_marker_detection() -> None:
    assert should_retry_with_int8_float16(RuntimeError("cublas64_12.dll is not found"))
    assert should_retry_with_int8_float16(RuntimeError("CUDA out of memory"))
    assert not should_retry_with_int8_float16(RuntimeError("input file missing"))


def test_resolve_model_source_prefers_explicit_local_cache(monkeypatch, tmp_path: Path) -> None:
    cache_dir = tmp_path / "large-v3-local"
    cache_dir.mkdir()
    (cache_dir / "model.bin").write_bytes(b"x")
    monkeypatch.setenv("TRANSCRIBE_MODEL_DIR", str(cache_dir))
    resolution = resolve_model_source("large-v3")
    assert resolution.source_kind == "env"
    assert resolution.local_only is True
    assert Path(resolution.resolved_path) == cache_dir


def test_build_preprocess_plan_with_and_without_arnndn_model(tmp_path: Path) -> None:
    model_path = tmp_path / "std.rnnn"
    model_path.write_bytes(b"x")
    full = build_preprocess_plan(enabled=True, profile="speech_enhance", arnndn_model_path=model_path)
    assert full.used_arnndn is True
    assert full.degraded is False
    assert "arnndn=m=" in full.effective_filter_chain

    fallback = build_preprocess_plan(enabled=True, profile="speech_enhance", arnndn_model_path=tmp_path / "missing.rnnn")
    assert fallback.used_arnndn is False
    assert fallback.degraded is True
    assert "arnndn" not in fallback.effective_filter_chain
    assert "speechnorm" in fallback.effective_filter_chain


def test_build_preprocess_subprocess_command_contains_helper_args(tmp_path: Path) -> None:
    cmd = build_preprocess_subprocess_command(
        input_path=tmp_path / "in.mp3",
        output_path=tmp_path / "out.wav",
        profile="speech_enhance",
        arnndn_model_path="C:/models/std.rnnn",
    )
    joined = " ".join(cmd)
    assert "--preprocess-helper" in joined
    assert "--input" in cmd
    assert "--output" in cmd
    assert "--profile" in cmd

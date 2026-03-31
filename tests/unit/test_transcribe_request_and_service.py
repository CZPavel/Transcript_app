from __future__ import annotations

import tkinter as tk
import types
from pathlib import Path

import pytest

from app.transcribe.service import FasterWhisperService
from app.transcribe.types import (
    DEFAULT_BEAM_SIZE,
    DEFAULT_CONDITION_ON_PREVIOUS_TEXT,
    DEFAULT_LANGUAGE_STRATEGY,
    DEFAULT_VAD_FILTER,
    DEFAULT_WORD_TIMESTAMPS,
    LANGUAGE_STRATEGY_FORCE_EN,
    LANGUAGE_STRATEGY_FORCE_CS,
    LANGUAGE_STRATEGY_MIXED,
    ModelResolution,
    RUN_MODE_QUAD_COMPARE,
    RUN_MODE_SINGLE_RAW,
    TranscriptionRequest,
)
from app.transcribe_gui import TranscriptGpuApp


def test_transcription_request_defaults() -> None:
    request = TranscriptionRequest(input_path=Path("C:/tmp/input.mp3"), output_dir=Path("C:/tmp"))
    assert request.beam_size == DEFAULT_BEAM_SIZE
    assert request.beam_size == 7
    assert request.language_strategy == DEFAULT_LANGUAGE_STRATEGY
    assert request.language_strategy == LANGUAGE_STRATEGY_FORCE_CS
    assert request.vad_filter is DEFAULT_VAD_FILTER
    assert request.word_timestamps is DEFAULT_WORD_TIMESTAMPS
    assert request.condition_on_previous_text is DEFAULT_CONDITION_ON_PREVIOUS_TEXT
    assert request.condition_on_previous_text is False


def test_faster_whisper_service_forwards_tuning_flags(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    class FakeModel:
        def __init__(self, *args, **kwargs) -> None:
            captured["model_args"] = args
            captured["model_kwargs"] = kwargs

        def transcribe(self, path: str, **kwargs):
            captured["audio_path"] = path
            captured["transcribe_kwargs"] = kwargs
            return iter(()), types.SimpleNamespace(language="cs", language_probability=1.0)

    monkeypatch.setattr("app.transcribe.service.add_nvidia_dll_directories", lambda: None)
    monkeypatch.setattr(
        "app.transcribe.service.resolve_model_source",
        lambda model_name: ModelResolution(
            resolved_path=f"C:/models/{model_name}",
            source_kind="known_cache",
            local_only=True,
        ),
    )
    monkeypatch.setitem(__import__("sys").modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))

    request = TranscriptionRequest(
        input_path=tmp_path / "meeting.mp3",
        output_dir=tmp_path,
        beam_size=7,
        vad_filter=False,
        word_timestamps=False,
        condition_on_previous_text=False,
    )
    service = FasterWhisperService(request)
    service.start_transcription(audio_path=tmp_path / "override.mp3")

    assert captured["audio_path"] == str(tmp_path / "override.mp3")
    assert captured["transcribe_kwargs"] == {
        "language": "cs",
        "beam_size": 7,
        "vad_filter": False,
        "word_timestamps": False,
        "condition_on_previous_text": False,
    }


def test_faster_whisper_service_force_en_sets_language(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    class FakeModel:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def transcribe(self, path: str, **kwargs):
            captured["transcribe_kwargs"] = kwargs
            return iter(()), types.SimpleNamespace(language="en", language_probability=1.0)

    monkeypatch.setattr("app.transcribe.service.add_nvidia_dll_directories", lambda: None)
    monkeypatch.setattr(
        "app.transcribe.service.resolve_model_source",
        lambda model_name: ModelResolution(
            resolved_path=f"C:/models/{model_name}",
            source_kind="known_cache",
            local_only=True,
        ),
    )
    monkeypatch.setitem(__import__("sys").modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))

    request = TranscriptionRequest(
        input_path=tmp_path / "meeting.mp3",
        output_dir=tmp_path,
        language="en",
        language_strategy=LANGUAGE_STRATEGY_FORCE_EN,
    )
    FasterWhisperService(request).start_transcription(audio_path=tmp_path / "override.mp3")

    assert captured["transcribe_kwargs"]["language"] == "en"


def test_faster_whisper_service_mixed_omits_language(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    class FakeModel:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def transcribe(self, path: str, **kwargs):
            captured["transcribe_kwargs"] = kwargs
            return iter(()), types.SimpleNamespace(language="cs", language_probability=1.0)

    monkeypatch.setattr("app.transcribe.service.add_nvidia_dll_directories", lambda: None)
    monkeypatch.setattr(
        "app.transcribe.service.resolve_model_source",
        lambda model_name: ModelResolution(
            resolved_path=f"C:/models/{model_name}",
            source_kind="known_cache",
            local_only=True,
        ),
    )
    monkeypatch.setitem(__import__("sys").modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))

    request = TranscriptionRequest(
        input_path=tmp_path / "meeting.mp3",
        output_dir=tmp_path,
        language="",
        language_strategy=LANGUAGE_STRATEGY_MIXED,
    )
    FasterWhisperService(request).start_transcription(audio_path=tmp_path / "override.mp3")

    assert "language" not in captured["transcribe_kwargs"]


def test_gui_build_request_uses_advanced_transcript_settings(tmp_path: Path) -> None:
    try:
        app = TranscriptGpuApp(startup_check=False)
    except tk.TclError as exc:
        pytest.skip(f"Tk not available in this environment: {exc}")

    try:
        input_path = tmp_path / "meeting.mp3"
        input_path.write_bytes(b"fake")
        out_dir = tmp_path / "out"
        out_dir.mkdir()

        app.var_input.set(str(input_path))
        app.var_output_dir.set(str(out_dir))
        app.var_beam_size.set("3")
        app.var_vad_filter.set(False)
        app.var_word_timestamps.set(False)
        app.var_condition_prev_text.set(True)

        request = app._build_request()

        assert request.beam_size == 3
        assert request.vad_filter is False
        assert request.word_timestamps is False
        assert request.condition_on_previous_text is True
        assert request.run_mode == RUN_MODE_SINGLE_RAW
        assert request.language_strategy == LANGUAGE_STRATEGY_FORCE_CS
    finally:
        app.destroy()


def test_gui_build_request_supports_quad_compare_mode(tmp_path: Path) -> None:
    try:
        app = TranscriptGpuApp(startup_check=False)
    except tk.TclError as exc:
        pytest.skip(f"Tk not available in this environment: {exc}")

    try:
        input_path = tmp_path / "meeting.mp3"
        input_path.write_bytes(b"fake")
        out_dir = tmp_path / "out"
        out_dir.mkdir()

        app.var_input.set(str(input_path))
        app.var_output_dir.set(str(out_dir))
        app.var_processing_mode.set("quad_compare")
        app._update_processing_mode_ui()
        app.var_keep_temp.set(True)

        request = app._build_request()

        assert request.run_mode == RUN_MODE_QUAD_COMPARE
        assert request.preprocess_enabled is False
        assert request.preprocess_keep_temp is True
        assert request.add_ai_enhance is False
    finally:
        app.destroy()


def test_gui_build_request_add_ai_enhance_only_applies_to_quad_compare(tmp_path: Path) -> None:
    try:
        app = TranscriptGpuApp(startup_check=False)
    except tk.TclError as exc:
        pytest.skip(f"Tk not available in this environment: {exc}")

    try:
        input_path = tmp_path / "meeting.mp3"
        input_path.write_bytes(b"fake")
        out_dir = tmp_path / "out"
        out_dir.mkdir()

        app.var_input.set(str(input_path))
        app.var_output_dir.set(str(out_dir))
        app.var_add_ai_enhance.set(True)

        raw_request = app._build_request()
        assert raw_request.run_mode == RUN_MODE_SINGLE_RAW
        assert raw_request.add_ai_enhance is False

        app.var_processing_mode.set("quad_compare")
        app._update_processing_mode_ui()
        compare_request = app._build_request()
        assert compare_request.run_mode == RUN_MODE_QUAD_COMPARE
        assert compare_request.add_ai_enhance is True
    finally:
        app.destroy()


def test_gui_build_request_supports_language_strategy_selection(tmp_path: Path) -> None:
    try:
        app = TranscriptGpuApp(startup_check=False)
    except tk.TclError as exc:
        pytest.skip(f"Tk not available in this environment: {exc}")

    try:
        input_path = tmp_path / "meeting.mp3"
        input_path.write_bytes(b"fake")
        out_dir = tmp_path / "out"
        out_dir.mkdir()

        app.var_input.set(str(input_path))
        app.var_output_dir.set(str(out_dir))
        app.var_language_strategy.set("Mixed")

        request = app._build_request()

        assert request.language_strategy == LANGUAGE_STRATEGY_MIXED
        assert request.language == ""
        assert "lang=Mixed" in app.var_profile.get()
    finally:
        app.destroy()

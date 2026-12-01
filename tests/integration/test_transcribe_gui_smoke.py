from __future__ import annotations

import tkinter as tk
from types import SimpleNamespace

import pytest

from app.transcribe_gui import TranscriptGpuApp


def test_transcribe_gui_constructs_and_destroys() -> None:
    try:
        app = TranscriptGpuApp(startup_check=False)
    except tk.TclError as exc:
        pytest.skip(f"Tk not available in this environment: {exc}")
    try:
        app.update_idletasks()
        assert "Whisper large-v3" in app.title()
    finally:
        app.destroy()


def test_input_metadata_discards_stale_results_and_shows_selected_stream() -> None:
    try:
        app = TranscriptGpuApp(startup_check=False)
    except tk.TclError as exc:
        pytest.skip(f"Tk not available in this environment: {exc}")
    try:
        app.var_input.set("old.mp3")
        old_generation = app._metadata_generation
        app.var_input.set("new.m4a")
        metadata = SimpleNamespace(
            duration_seconds=2.0, channels=2, sample_rate_hz=48000,
            container="mov,mp4,m4a", codec="aac", stream_index=2, stream_count=2,
        )
        app._metadata_queue.put((old_generation, 10, metadata, "stale error"))
        app._metadata_queue.put((app._metadata_generation, 20, metadata, ""))
        app._poll_input_metadata()
        assert app.var_input_status.get() == "Ready"
        assert app.var_input_codec.get() == "aac"
        assert app.var_input_container.get() == "mov,mp4,m4a"
        assert app.var_input_stream.get() == "index 2 (2 audio streams)"
        assert app.var_input_audio.get() == "2ch / 48000Hz"
    finally:
        app.destroy()


def test_keep_temporary_audio_applies_to_raw_request(tmp_path) -> None:
    try:
        app = TranscriptGpuApp(startup_check=False)
    except tk.TclError as exc:
        pytest.skip(f"Tk not available in this environment: {exc}")
    try:
        source = tmp_path / "audio.m4a"
        source.write_bytes(b"fixture")
        app.var_input.set(str(source))
        app.var_output_dir.set(str(tmp_path))
        app.var_keep_temp.set(True)
        assert str(app.chk_keep_temp.cget("state")) == "normal"
        assert app._build_request().preprocess_keep_temp is True
    finally:
        app.destroy()

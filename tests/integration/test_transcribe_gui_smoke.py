from __future__ import annotations

import tkinter as tk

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

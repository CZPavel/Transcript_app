from __future__ import annotations

import io
from pathlib import Path

from app.transcribe.ipc import (
    event_from_payload,
    event_to_payload,
    parse_event_json_line,
    request_from_payload,
    request_to_payload,
    write_event_json_line,
)
from app.transcribe.types import EnvironmentCheck, TranscriptionEvent, TranscriptionProgress, TranscriptionRequest


def test_request_roundtrip_payload(tmp_path: Path) -> None:
    request = TranscriptionRequest(
        input_path=tmp_path / "Schůzka lock‑in.mp3",
        output_dir=tmp_path / "out",
        run_mode="quad_compare",
        run_id="run-česky",
        debug_log_path=str(tmp_path / "běh.log"),
        language_strategy="mixed",
        language="",
        add_ai_enhance=True,
        preprocess_enabled=True,
        preprocess_profile="speech_enhance",
        preprocess_keep_temp=True,
    )

    restored = request_from_payload(request_to_payload(request))

    assert restored == request


def test_request_from_payload_accepts_legacy_triple_compare_alias(tmp_path: Path) -> None:
    restored = request_from_payload(
        {
            "input_path": str(tmp_path / "meeting.mp3"),
            "output_dir": str(tmp_path / "out"),
            "run_mode": "triple_compare",
            "language": "en",
        }
    )
    assert restored.run_mode == "quad_compare"
    assert restored.language_strategy == "force_en"
    assert restored.add_ai_enhance is False


def test_event_roundtrip_payload(tmp_path: Path) -> None:
    event = TranscriptionEvent(
        kind="completed",
        message="done",
        progress=TranscriptionProgress(
            phase="completed",
            phase_label="Completed",
            message="done",
            processed_seconds=12.3,
            audio_duration=15.0,
            eta_seconds=0.0,
            segment_count=7,
            gpu_mode="cuda/float16",
            model_state="Recovered",
            preprocess_state="Enhanced",
        ),
        environment=EnvironmentCheck(
            python_version="3.11.9",
            faster_whisper_available=True,
            ctranslate2_available=True,
            av_available=True,
            nvidia_gpu_visible=True,
            cuda_runtime_ok=True,
            required_dlls_visible=True,
            gpu_name="RTX Test",
            gpu_driver="999.99",
        ),
        output_path=tmp_path / "out.txt",
        extra={"key": "value"},
    )

    restored = event_from_payload(event_to_payload(event))

    assert restored == event


def test_write_event_json_line_is_transport_safe_for_cp1250_stream() -> None:
    event = TranscriptionEvent(
        kind="log",
        message="Cesta: Schůzka lock‑in",
        output_path=Path(r"C:\tmp\Schůzka lock‑in.txt"),
    )
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1250", errors="strict")

    write_event_json_line(stream, event)
    stream.flush()

    payload = raw.getvalue().decode("ascii").strip()
    restored = parse_event_json_line(payload)
    assert restored.message == "Cesta: Schůzka lock‑in"
    assert restored.output_path == Path(r"C:\tmp\Schůzka lock‑in.txt")

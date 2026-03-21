from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

from .types import EnvironmentCheck, TranscriptionEvent, TranscriptionProgress, TranscriptionRequest


def request_to_payload(request: TranscriptionRequest) -> dict[str, Any]:
    return {
        "input_path": str(request.input_path),
        "output_dir": str(request.output_dir),
        "run_id": request.run_id,
        "debug_log_path": request.debug_log_path,
        "model_name": request.model_name,
        "language": request.language,
        "device": request.device,
        "compute_type": request.compute_type,
        "beam_size": request.beam_size,
        "vad_filter": request.vad_filter,
        "word_timestamps": request.word_timestamps,
        "condition_on_previous_text": request.condition_on_previous_text,
        "preprocess_enabled": request.preprocess_enabled,
        "preprocess_profile": request.preprocess_profile,
        "preprocess_keep_temp": request.preprocess_keep_temp,
    }


def request_from_payload(payload: dict[str, Any]) -> TranscriptionRequest:
    return TranscriptionRequest(
        input_path=Path(str(payload["input_path"])),
        output_dir=Path(str(payload["output_dir"])),
        run_id=str(payload.get("run_id", "")),
        debug_log_path=str(payload.get("debug_log_path", "")),
        model_name=str(payload.get("model_name", "")),
        language=str(payload.get("language", "")),
        device=str(payload.get("device", "")),
        compute_type=str(payload.get("compute_type", "")),
        beam_size=int(payload.get("beam_size", 5)),
        vad_filter=bool(payload.get("vad_filter", True)),
        word_timestamps=bool(payload.get("word_timestamps", True)),
        condition_on_previous_text=bool(payload.get("condition_on_previous_text", True)),
        preprocess_enabled=bool(payload.get("preprocess_enabled", False)),
        preprocess_profile=str(payload.get("preprocess_profile", "off")),
        preprocess_keep_temp=bool(payload.get("preprocess_keep_temp", False)),
    )


def progress_to_payload(progress: TranscriptionProgress) -> dict[str, Any]:
    return asdict(progress)


def progress_from_payload(payload: dict[str, Any]) -> TranscriptionProgress:
    return TranscriptionProgress(**payload)


def environment_to_payload(environment: EnvironmentCheck) -> dict[str, Any]:
    return asdict(environment)


def environment_from_payload(payload: dict[str, Any]) -> EnvironmentCheck:
    return EnvironmentCheck(**payload)


def event_to_payload(event: TranscriptionEvent) -> dict[str, Any]:
    return {
        "kind": event.kind,
        "message": event.message,
        "progress": progress_to_payload(event.progress) if event.progress is not None else None,
        "environment": environment_to_payload(event.environment) if event.environment is not None else None,
        "output_path": str(event.output_path) if event.output_path is not None else "",
        "extra": dict(event.extra),
    }


def event_from_payload(payload: dict[str, Any]) -> TranscriptionEvent:
    progress_payload = payload.get("progress")
    environment_payload = payload.get("environment")
    output_path = str(payload.get("output_path", "") or "")
    return TranscriptionEvent(
        kind=str(payload["kind"]),
        message=str(payload.get("message", "")),
        progress=progress_from_payload(progress_payload) if isinstance(progress_payload, dict) else None,
        environment=environment_from_payload(environment_payload)
        if isinstance(environment_payload, dict)
        else None,
        output_path=Path(output_path) if output_path else None,
        extra={str(k): str(v) for k, v in dict(payload.get("extra", {})).items()},
    )


def dump_request_json(path: Path | str, request: TranscriptionRequest) -> None:
    Path(path).write_text(json.dumps(request_to_payload(request), ensure_ascii=False), encoding="utf-8")


def load_request_json(path: Path | str) -> TranscriptionRequest:
    return request_from_payload(json.loads(Path(path).read_text(encoding="utf-8")))


def write_event_json_line(stream: TextIO, event: TranscriptionEvent) -> None:
    stream.write(json.dumps(event_to_payload(event), ensure_ascii=True) + "\n")
    stream.flush()


def parse_event_json_line(line: str) -> TranscriptionEvent:
    return event_from_payload(json.loads(line))

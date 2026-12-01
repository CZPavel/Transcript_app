from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, TextIO

from .types import (
    DEFAULT_BEAM_SIZE,
    DEFAULT_COMPUTE_TYPE,
    DEFAULT_CONDITION_ON_PREVIOUS_TEXT,
    DEFAULT_DEVICE,
    DEFAULT_LANGUAGE,
    DEFAULT_LANGUAGE_STRATEGY,
    DEFAULT_MODEL_NAME,
    DEFAULT_VAD_FILTER,
    DEFAULT_WORD_TIMESTAMPS,
    EnvironmentCheck,
    LANGUAGE_STRATEGY_FORCE_CS,
    LANGUAGE_STRATEGY_FORCE_EN,
    RUN_MODE_QUAD_COMPARE,
    RUN_MODE_TRIPLE_COMPARE,
    TranscriptionEvent,
    TranscriptionProgress,
    TranscriptionRequest,
)


def request_to_payload(request: TranscriptionRequest) -> dict[str, Any]:
    return {
        "input_path": str(request.input_path),
        "output_dir": str(request.output_dir),
        "run_mode": request.run_mode,
        "run_id": request.run_id,
        "debug_log_path": request.debug_log_path,
        "model_name": request.model_name,
        "language": request.language,
        "language_strategy": request.language_strategy,
        "device": request.device,
        "compute_type": request.compute_type,
        "beam_size": request.beam_size,
        "vad_filter": request.vad_filter,
        "word_timestamps": request.word_timestamps,
        "condition_on_previous_text": request.condition_on_previous_text,
        "add_ai_enhance": request.add_ai_enhance,
        "preprocess_enabled": request.preprocess_enabled,
        "preprocess_profile": request.preprocess_profile,
        "preprocess_keep_temp": request.preprocess_keep_temp,
    }


def request_from_payload(payload: dict[str, Any]) -> TranscriptionRequest:
    run_mode = str(payload.get("run_mode", "single_raw"))
    if run_mode == RUN_MODE_TRIPLE_COMPARE:
        run_mode = RUN_MODE_QUAD_COMPARE
    language_strategy = str(payload.get("language_strategy", "")).strip()
    if not language_strategy:
        legacy_language = str(payload.get("language", DEFAULT_LANGUAGE)).strip().lower()
        if legacy_language == "en":
            language_strategy = LANGUAGE_STRATEGY_FORCE_EN
        else:
            language_strategy = LANGUAGE_STRATEGY_FORCE_CS
    return TranscriptionRequest(
        input_path=Path(str(payload["input_path"])),
        output_dir=Path(str(payload["output_dir"])),
        run_mode=run_mode,
        run_id=str(payload.get("run_id", "")),
        debug_log_path=str(payload.get("debug_log_path", "")),
        model_name=str(payload.get("model_name", DEFAULT_MODEL_NAME)),
        language=str(payload.get("language", DEFAULT_LANGUAGE)),
        language_strategy=language_strategy or DEFAULT_LANGUAGE_STRATEGY,
        device=str(payload.get("device", DEFAULT_DEVICE)),
        compute_type=str(payload.get("compute_type", DEFAULT_COMPUTE_TYPE)),
        beam_size=int(payload.get("beam_size", DEFAULT_BEAM_SIZE)),
        vad_filter=bool(payload.get("vad_filter", DEFAULT_VAD_FILTER)),
        word_timestamps=bool(payload.get("word_timestamps", DEFAULT_WORD_TIMESTAMPS)),
        condition_on_previous_text=bool(
            payload.get("condition_on_previous_text", DEFAULT_CONDITION_ON_PREVIOUS_TEXT)
        ),
        add_ai_enhance=bool(payload.get("add_ai_enhance", False)),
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

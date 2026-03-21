from __future__ import annotations

from pathlib import Path
from typing import Any

from .env import add_nvidia_dll_directories
from .runtime_paths import resolve_model_source
from .types import ModelResolution, TranscriptionRequest


GPU_RETRY_MARKERS = (
    "cublas",
    "cudnn",
    "cuda",
    "out of memory",
    "not enough memory",
    "failed to allocate",
    "insufficient memory",
)


class FasterWhisperService:
    def __init__(self, request: TranscriptionRequest) -> None:
        self.request = request
        self._model: Any | None = None

    def resolve_model(self) -> ModelResolution:
        return resolve_model_source(self.request.model_name)

    def create_model(self) -> tuple[Any, ModelResolution]:
        add_nvidia_dll_directories()
        from faster_whisper import WhisperModel  # type: ignore

        resolution = self.resolve_model()
        self._model = WhisperModel(
            resolution.resolved_path,
            device=self.request.device,
            compute_type=self.request.compute_type,
            local_files_only=resolution.local_only,
        )
        return self._model, resolution

    def start_transcription(self, *, audio_path: Path | None = None) -> tuple[Any, Any, ModelResolution]:
        model, resolution = self.create_model()
        segments, info = model.transcribe(
            str(audio_path or self.request.input_path),
            language=self.request.language,
            beam_size=int(self.request.beam_size),
            vad_filter=bool(self.request.vad_filter),
            word_timestamps=bool(self.request.word_timestamps),
            condition_on_previous_text=bool(self.request.condition_on_previous_text),
        )
        return segments, info, resolution

    def unload_model(self) -> None:
        self._model = None


def should_retry_with_int8_float16(exc: BaseException) -> bool:
    text = str(exc).lower()
    return any(marker in text for marker in GPU_RETRY_MARKERS)

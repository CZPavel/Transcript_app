from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path


DEFAULT_MODEL_NAME = "large-v3"
DEFAULT_DEVICE = "cuda"
DEFAULT_COMPUTE_TYPE = "float16"
FALLBACK_COMPUTE_TYPE = "int8_float16"
DEFAULT_LANGUAGE = "cs"
PREPROCESS_PROFILE_OFF = "off"
PREPROCESS_PROFILE_SPEECH_ENHANCE = "speech_enhance"


@dataclass(slots=True)
class TranscriptionRequest:
    input_path: Path
    output_dir: Path
    run_id: str = ""
    debug_log_path: str = ""
    model_name: str = DEFAULT_MODEL_NAME
    language: str = DEFAULT_LANGUAGE
    device: str = DEFAULT_DEVICE
    compute_type: str = DEFAULT_COMPUTE_TYPE
    beam_size: int = 5
    vad_filter: bool = True
    word_timestamps: bool = True
    condition_on_previous_text: bool = True
    preprocess_enabled: bool = False
    preprocess_profile: str = PREPROCESS_PROFILE_OFF
    preprocess_keep_temp: bool = False

    def validate(self) -> None:
        if self.input_path.suffix.lower() != ".mp3":
            raise ValueError("Only .mp3 input files are supported in v1.")
        if not self.input_path.exists() or not self.input_path.is_file():
            raise FileNotFoundError(f"Input file not found: {self.input_path}")
        if not self.output_dir.exists():
            raise FileNotFoundError(f"Output directory not found: {self.output_dir}")
        if not self.output_dir.is_dir():
            raise NotADirectoryError(f"Output path is not a directory: {self.output_dir}")
        if self.device != "cuda":
            raise ValueError("This application is GPU-only and requires device='cuda'.")
        if self.compute_type not in {DEFAULT_COMPUTE_TYPE, FALLBACK_COMPUTE_TYPE}:
            raise ValueError(f"Unsupported compute_type: {self.compute_type}")
        if not self.model_name.strip():
            raise ValueError("model_name must not be empty.")
        if self.run_id and not self.run_id.strip():
            raise ValueError("run_id must not be blank when provided.")
        if int(self.beam_size) <= 0:
            raise ValueError("beam_size must be > 0")
        if self.preprocess_profile not in {PREPROCESS_PROFILE_OFF, PREPROCESS_PROFILE_SPEECH_ENHANCE}:
            raise ValueError(f"Unsupported preprocess_profile: {self.preprocess_profile}")

    def with_compute_type(self, compute_type: str) -> "TranscriptionRequest":
        return replace(self, compute_type=compute_type)


@dataclass(slots=True)
class TranscriptionProgress:
    phase: str
    phase_label: str = ""
    message: str = ""
    processed_seconds: float = 0.0
    audio_duration: float | None = None
    eta_seconds: float | None = None
    elapsed_phase_seconds: float = 0.0
    segment_count: int = 0
    gpu_mode: str = ""
    model_state: str = ""
    preprocess_state: str = ""
    indeterminate: bool = False
    warning_text: str = ""
    error_text: str = ""


@dataclass(slots=True)
class EnvironmentCheck:
    python_version: str
    faster_whisper_available: bool
    ctranslate2_available: bool
    av_available: bool
    nvidia_gpu_visible: bool
    cuda_runtime_ok: bool
    required_dlls_visible: bool
    gpu_name: str = ""
    gpu_driver: str = ""
    dll_directories: tuple[str, ...] = ()
    visible_dlls: tuple[str, ...] = ()
    missing_dlls: tuple[str, ...] = ()
    model_cache_hint: str = ""
    warnings: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()

    @property
    def ready(self) -> bool:
        return (
            self.faster_whisper_available
            and self.ctranslate2_available
            and self.av_available
            and self.nvidia_gpu_visible
            and self.cuda_runtime_ok
            and self.required_dlls_visible
        )


@dataclass(slots=True)
class TranscriptionEvent:
    kind: str
    message: str = ""
    progress: TranscriptionProgress | None = None
    environment: EnvironmentCheck | None = None
    output_path: Path | None = None
    extra: dict[str, str] = field(default_factory=dict)


@dataclass(slots=True)
class ModelResolution:
    resolved_path: str
    source_kind: str
    local_only: bool


@dataclass(slots=True)
class PreprocessPlan:
    enabled: bool
    profile: str
    filter_chain: str = ""
    effective_filter_chain: str = ""
    arnndn_model_path: str = ""
    used_arnndn: bool = False
    degraded: bool = False


@dataclass(slots=True)
class PreprocessResult:
    output_path: Path
    plan: PreprocessPlan
    elapsed_seconds: float

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path


DEFAULT_MODEL_NAME = "large-v3"
DEFAULT_DEVICE = "cuda"
DEFAULT_COMPUTE_TYPE = "float16"
FALLBACK_COMPUTE_TYPE = "int8_float16"
DEFAULT_LANGUAGE = "cs"
LANGUAGE_STRATEGY_FORCE_CS = "force_cs"
LANGUAGE_STRATEGY_FORCE_EN = "force_en"
LANGUAGE_STRATEGY_MIXED = "mixed"
DEFAULT_LANGUAGE_STRATEGY = LANGUAGE_STRATEGY_FORCE_CS
DEFAULT_BEAM_SIZE = 7
DEFAULT_VAD_FILTER = True
DEFAULT_WORD_TIMESTAMPS = True
DEFAULT_CONDITION_ON_PREVIOUS_TEXT = False
DEFAULT_ADD_AI_ENHANCE = False
RUN_MODE_SINGLE_RAW = "single_raw"
RUN_MODE_QUAD_COMPARE = "quad_compare"
RUN_MODE_TRIPLE_COMPARE = "triple_compare"
PREPROCESS_PROFILE_OFF = "off"
PREPROCESS_PROFILE_SPEECH_ENHANCE = "speech_enhance"
PREPROCESS_PROFILE_UNIVERSAL_BALANCED = "universal_balanced"
PREPROCESS_PROFILE_FAR_FIELD_VOICE_FOCUS = "far_field_voice_focus"
PREPROCESS_PROFILE_NOISY_MEETING_MULTISPEAKER = "noisy_meeting_multispeaker"
PREPROCESS_PROFILE_AI_UNIVERSAL = "ai_universal"
PREPROCESS_PROFILE_AI_FAR_FIELD = "ai_far_field"


@dataclass(slots=True)
class TranscriptionRequest:
    input_path: Path
    output_dir: Path
    run_mode: str = RUN_MODE_SINGLE_RAW
    run_id: str = ""
    debug_log_path: str = ""
    model_name: str = DEFAULT_MODEL_NAME
    language: str = DEFAULT_LANGUAGE
    language_strategy: str = DEFAULT_LANGUAGE_STRATEGY
    device: str = DEFAULT_DEVICE
    compute_type: str = DEFAULT_COMPUTE_TYPE
    beam_size: int = DEFAULT_BEAM_SIZE
    vad_filter: bool = DEFAULT_VAD_FILTER
    word_timestamps: bool = DEFAULT_WORD_TIMESTAMPS
    condition_on_previous_text: bool = DEFAULT_CONDITION_ON_PREVIOUS_TEXT
    add_ai_enhance: bool = DEFAULT_ADD_AI_ENHANCE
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
        if self.run_mode not in {RUN_MODE_SINGLE_RAW, RUN_MODE_QUAD_COMPARE, RUN_MODE_TRIPLE_COMPARE}:
            raise ValueError(f"Unsupported run_mode: {self.run_mode}")
        if self.language_strategy not in {
            LANGUAGE_STRATEGY_FORCE_CS,
            LANGUAGE_STRATEGY_FORCE_EN,
            LANGUAGE_STRATEGY_MIXED,
        }:
            raise ValueError(f"Unsupported language_strategy: {self.language_strategy}")
        if self.run_id and not self.run_id.strip():
            raise ValueError("run_id must not be blank when provided.")
        if int(self.beam_size) <= 0:
            raise ValueError("beam_size must be > 0")
        if self.preprocess_profile not in {
            PREPROCESS_PROFILE_OFF,
            PREPROCESS_PROFILE_SPEECH_ENHANCE,
            PREPROCESS_PROFILE_UNIVERSAL_BALANCED,
            PREPROCESS_PROFILE_FAR_FIELD_VOICE_FOCUS,
            PREPROCESS_PROFILE_NOISY_MEETING_MULTISPEAKER,
            PREPROCESS_PROFILE_AI_UNIVERSAL,
            PREPROCESS_PROFILE_AI_FAR_FIELD,
        }:
            raise ValueError(f"Unsupported preprocess_profile: {self.preprocess_profile}")

    def with_compute_type(self, compute_type: str) -> "TranscriptionRequest":
        return replace(self, compute_type=compute_type)

    def effective_language(self) -> str | None:
        if self.language_strategy == LANGUAGE_STRATEGY_FORCE_CS:
            return "cs"
        if self.language_strategy == LANGUAGE_STRATEGY_FORCE_EN:
            return "en"
        return None


def language_strategy_label(strategy: str) -> str:
    return {
        LANGUAGE_STRATEGY_FORCE_CS: "Force CS",
        LANGUAGE_STRATEGY_FORCE_EN: "Force EN",
        LANGUAGE_STRATEGY_MIXED: "Mixed",
    }.get(strategy, strategy)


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
    gpu_memory_total_mb: int | None = None
    minimum_vram_mb: int = 0
    recommended_vram_mb: int = 0
    dll_directories: tuple[str, ...] = ()
    visible_dlls: tuple[str, ...] = ()
    missing_dlls: tuple[str, ...] = ()
    model_cache_hint: str = ""
    model_source_kind: str = ""
    model_path_hint: str = ""
    vad_asset_present: bool = False
    vad_asset_path: str = ""
    deepfilternet_available: bool = False
    torch_available: bool = False
    torchaudio_available: bool = False
    ai_runtime_import_ok: bool = False
    ai_runtime_import_errors: tuple[str, ...] = ()
    ai_cuda_available: bool = False
    ai_model_source_kind: str = ""
    ai_model_path_hint: str = ""
    ai_model_present: bool = False
    ai_errors: tuple[str, ...] = ()
    ai_warnings: tuple[str, ...] = ()
    portable_root: str = ""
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
            and not self.errors
        )

    @property
    def ai_ready(self) -> bool:
        return (
            self.deepfilternet_available
            and self.torch_available
            and self.torchaudio_available
            and self.ai_runtime_import_ok
            and self.ai_cuda_available
            and self.ai_model_present
            and not self.ai_errors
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
class PreprocessProfileDefinition:
    profile_id: str
    short_heading: str
    display_name: str
    description: str
    filter_chain_template: str
    consolidation_role: str = ""
    pre_filters: tuple[str, ...] = ()
    arnndn_mix: float | None = None
    post_filters: tuple[str, ...] = ()
    supports_single_mode: bool = False
    direct_preprocess_supported: bool = True
    derived_from_profile_id: str = ""
    ai_enhance_backend: str = ""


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


@dataclass(slots=True)
class TranscriptSegment:
    start_seconds: float
    end_seconds: float
    text: str


@dataclass(slots=True)
class TranscriptionRunResult:
    segments: tuple[TranscriptSegment, ...]
    resolution: ModelResolution
    detected_language: str
    language_probability: float | None
    audio_duration: float | None
    model_load_seconds: float
    transcription_seconds: float


@dataclass(slots=True)
class TripleCompareProfileResult:
    profile: PreprocessProfileDefinition
    plan: PreprocessPlan | None = None
    transcript: TranscriptionRunResult | None = None
    success: bool = False
    error_text: str = ""
    processing_summary: str = ""
    ai_enhance_applied: bool = False
    ai_enhance_elapsed_seconds: float = 0.0

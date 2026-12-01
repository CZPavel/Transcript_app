from __future__ import annotations

import queue
from pathlib import Path

from app.transcribe.audio import AudioMetadata
from app.transcribe.ai_enhancement import AiEnhancementResult
from app.transcribe.types import (
    EnvironmentCheck,
    LANGUAGE_STRATEGY_MIXED,
    ModelResolution,
    PreprocessPlan,
    PREPROCESS_PROFILE_AI_FAR_FIELD,
    PREPROCESS_PROFILE_AI_UNIVERSAL,
    PreprocessResult,
    RUN_MODE_QUAD_COMPARE,
    TranscriptionRequest,
)
from app.transcribe.worker import TranscriptionWorker


class _FakeSegment:
    def __init__(self, start: float, end: float, text: str) -> None:
        self.start = start
        self.end = end
        self.text = text


class _FakeInfo:
    def __init__(self, *, language: str = "cs", probability: float = 1.0, duration: float = 0.0) -> None:
        self.language = language
        self.language_probability = probability
        self.duration = duration


def _ready_env() -> EnvironmentCheck:
    return EnvironmentCheck(
        python_version="3.11.9",
        faster_whisper_available=True,
        ctranslate2_available=True,
        av_available=True,
        nvidia_gpu_visible=True,
        cuda_runtime_ok=True,
        required_dlls_visible=True,
        gpu_name="RTX Test",
        gpu_driver="999.99",
    )


def test_quad_compare_worker_writes_markdown_and_marks_failed_profile(tmp_path: Path) -> None:
    input_path = tmp_path / "meeting.mp3"
    input_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    q: queue.Queue = queue.Queue()

    class FakeService:
        def __init__(self, request: TranscriptionRequest) -> None:
            self.request = request

        def start_transcription(self, *, audio_path: Path | None = None):
            profile_id = audio_path.parent.name if audio_path is not None else "unknown"
            texts = {
                "universal_balanced": [
                    _FakeSegment(0.0, 1.0, "Universal one"),
                    _FakeSegment(1.0, 2.0, "Universal two"),
                ],
                "far_field_voice_focus": [
                    _FakeSegment(0.1, 0.9, "Far one"),
                    _FakeSegment(1.1, 1.9, "Far two"),
                ],
                "noisy_meeting_multispeaker": [
                    _FakeSegment(0.0, 1.0, "Meeting one"),
                    _FakeSegment(1.0, 2.0, "Meeting two"),
                ],
                "speech_enhance": [
                    _FakeSegment(0.0, 1.0, "Enhanced one"),
                    _FakeSegment(1.0, 2.0, "Enhanced two"),
                ],
            }
            if profile_id == "noisy_meeting_multispeaker":
                raise RuntimeError("simulated compare profile failure")
            return iter(texts[profile_id]), _FakeInfo(duration=2.0), ModelResolution(
                resolved_path="C:/cache/large-v3",
                source_kind="known_cache",
                local_only=True,
            )

        def unload_model(self) -> None:
            return

    def fake_preprocessor(*, input_path: Path, temp_dir: Path, plan: PreprocessPlan, **kwargs) -> PreprocessResult:
        temp_dir.mkdir(parents=True, exist_ok=True)
        out = temp_dir / f"{input_path.stem}.enhanced.wav"
        out.write_bytes(b"wav")
        return PreprocessResult(output_path=out, plan=plan, elapsed_seconds=0.2)

    worker = TranscriptionWorker(
        request=TranscriptionRequest(
            input_path=input_path,
            output_dir=out_dir,
            run_mode=RUN_MODE_QUAD_COMPARE,
            language_strategy=LANGUAGE_STRATEGY_MIXED,
            language="",
        ),
        output_queue=q,
        environment_checker=_ready_env,
        metadata_probe=lambda _path: AudioMetadata(duration_seconds=2.0),
        service_factory=FakeService,
        preprocessor=fake_preprocessor,
    )
    worker.start()
    worker.join(timeout=5.0)

    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break

    output_path = out_dir / "meeting.quad_compare.md"
    assert output_path.exists()
    markdown = output_path.read_text(encoding="utf-8")
    assert "# Quad Compare Transcript" in markdown
    assert "Language strategy: `Mixed`" in markdown
    assert "Anchor profile: `speech_enhance`" in markdown
    assert "## Merge guidance" in markdown
    assert markdown.index("**ENHANCED**") < markdown.index("**UNIVERSAL**") < markdown.index("**FAR_FIELD**") < markdown.index("**MEETING**")
    assert "Enhanced one" in markdown
    assert "Universal one" in markdown
    assert "Far one" in markdown
    assert "_(profile failed)_" in markdown
    assert any(evt.kind == "completed" for evt in events)
    phase_labels = [evt.progress.phase_label for evt in events if evt.kind == "progress" and evt.progress is not None]
    assert any("Preprocessing 1/4 (ENHANCED)" == label for label in phase_labels)
    assert any("Transcribing 2/4 (UNIVERSAL)" == label for label in phase_labels)
    assert any("Preprocessing 4/4 (MEETING)" == label for label in phase_labels)
    assert any("Merging compare output" == label for label in phase_labels)


def test_quad_compare_with_ai_enhance_adds_two_ai_branches_and_tolerates_ai_failure(tmp_path: Path) -> None:
    input_path = tmp_path / "meeting.mp3"
    input_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    q: queue.Queue = queue.Queue()

    class FakeService:
        def __init__(self, request: TranscriptionRequest) -> None:
            self.request = request

        def start_transcription(self, *, audio_path: Path | None = None):
            profile_id = audio_path.parent.name if audio_path is not None else "unknown"
            texts = {
                "speech_enhance": [_FakeSegment(0.0, 1.0, "Enhanced one")],
                "universal_balanced": [_FakeSegment(0.0, 1.0, "Universal one")],
                "far_field_voice_focus": [_FakeSegment(0.0, 1.0, "Far one")],
                "noisy_meeting_multispeaker": [_FakeSegment(0.0, 1.0, "Meeting one")],
                "ai_universal": [_FakeSegment(0.0, 1.0, "AI Universal one")],
            }
            if profile_id == "ai_far_field":
                raise RuntimeError("simulated AI branch failure")
            return iter(texts[profile_id]), _FakeInfo(duration=1.0), ModelResolution(
                resolved_path="C:/cache/large-v3",
                source_kind="known_cache",
                local_only=True,
            )

        def unload_model(self) -> None:
            return

    def fake_preprocessor(*, input_path: Path, temp_dir: Path, plan: PreprocessPlan, **kwargs) -> PreprocessResult:
        temp_dir.mkdir(parents=True, exist_ok=True)
        out = temp_dir / f"{input_path.stem}.enhanced.wav"
        out.write_bytes(b"wav")
        return PreprocessResult(output_path=out, plan=plan, elapsed_seconds=0.2)

    def fake_ai_enhancer(*, input_path: Path, output_path: Path, **kwargs) -> AiEnhancementResult:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"aiwav")
        return AiEnhancementResult(
            output_path=output_path,
            backend="DeepFilterNet",
            elapsed_seconds=0.4,
            model_resolution=ModelResolution(
                resolved_path="C:/df/DeepFilterNet3",
                source_kind="env",
                local_only=True,
            ),
        )

    worker = TranscriptionWorker(
        request=TranscriptionRequest(
            input_path=input_path,
            output_dir=out_dir,
            run_mode=RUN_MODE_QUAD_COMPARE,
            language_strategy=LANGUAGE_STRATEGY_MIXED,
            language="",
            add_ai_enhance=True,
        ),
        output_queue=q,
        environment_checker=_ready_env,
        metadata_probe=lambda _path: AudioMetadata(duration_seconds=1.0),
        service_factory=FakeService,
        preprocessor=fake_preprocessor,
        ai_enhancer=fake_ai_enhancer,
    )
    worker.start()
    worker.join(timeout=5.0)

    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break

    output_path = out_dir / "meeting.quad_compare.md"
    assert output_path.exists()
    markdown = output_path.read_text(encoding="utf-8")
    assert "Add AI Enhance: `on`" in markdown
    assert "AI enhancement backend: `DeepFilterNet`" in markdown
    assert "**AI_UNIVERSAL**" in markdown
    assert "**AI_FAR_FIELD**" in markdown
    assert "AI Universal one" in markdown
    assert "_(profile failed)_" in markdown
    phase_labels = [evt.progress.phase_label for evt in events if evt.kind == "progress" and evt.progress is not None]
    assert any("Preprocessing 1/6 (ENHANCED)" == label for label in phase_labels)
    assert any("AI Enhance 5/6 (AI_UNIVERSAL)" == label for label in phase_labels)
    assert any("AI Enhance 6/6 (AI_FAR_FIELD)" == label for label in phase_labels)
    assert any(evt.kind == "completed" for evt in events)


def test_quad_compare_fails_when_only_two_profiles_succeed(tmp_path: Path) -> None:
    input_path = tmp_path / "meeting.mp3"
    input_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    q: queue.Queue = queue.Queue()

    class FakeService:
        def __init__(self, request: TranscriptionRequest) -> None:
            self.request = request

        def start_transcription(self, *, audio_path: Path | None = None):
            profile_id = audio_path.parent.name if audio_path is not None else "unknown"
            if profile_id in {"noisy_meeting_multispeaker", "speech_enhance"}:
                raise RuntimeError("simulated compare profile failure")
            return iter([_FakeSegment(0.0, 1.0, profile_id)]), _FakeInfo(duration=1.0), ModelResolution(
                resolved_path="C:/cache/large-v3",
                source_kind="known_cache",
                local_only=True,
            )

        def unload_model(self) -> None:
            return

    def fake_preprocessor(*, input_path: Path, temp_dir: Path, plan: PreprocessPlan, **kwargs) -> PreprocessResult:
        temp_dir.mkdir(parents=True, exist_ok=True)
        out = temp_dir / f"{input_path.stem}.enhanced.wav"
        out.write_bytes(b"wav")
        return PreprocessResult(output_path=out, plan=plan, elapsed_seconds=0.2)

    worker = TranscriptionWorker(
        request=TranscriptionRequest(
            input_path=input_path,
            output_dir=out_dir,
            run_mode=RUN_MODE_QUAD_COMPARE,
        ),
        output_queue=q,
        environment_checker=_ready_env,
        metadata_probe=lambda _path: AudioMetadata(duration_seconds=1.0),
        service_factory=FakeService,
        preprocessor=fake_preprocessor,
    )
    worker.start()
    worker.join(timeout=5.0)

    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break

    assert not (out_dir / "meeting.quad_compare.md").exists()
    assert any(evt.kind == "error" and "fewer than 3 profiles" in evt.message for evt in events)


def test_single_run_compatibility_still_writes_raw_output(tmp_path: Path) -> None:
    input_path = tmp_path / "meeting.mp3"
    input_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    q: queue.Queue = queue.Queue()

    class FakeService:
        def __init__(self, request: TranscriptionRequest) -> None:
            self.request = request

        def start_transcription(self, *, audio_path: Path | None = None):
            return iter([_FakeSegment(0.0, 1.0, "Hello world")]), _FakeInfo(duration=1.0), ModelResolution(
                resolved_path="C:/cache/large-v3",
                source_kind="known_cache",
                local_only=True,
            )

        def unload_model(self) -> None:
            return

    worker = TranscriptionWorker(
        request=TranscriptionRequest(input_path=input_path, output_dir=out_dir),
        output_queue=q,
        environment_checker=_ready_env,
        metadata_probe=lambda _path: AudioMetadata(duration_seconds=1.0),
        service_factory=FakeService,
    )
    worker.start()
    worker.join(timeout=5.0)

    assert (out_dir / "meeting.transcript.raw.large-v3-gpu.txt").exists()

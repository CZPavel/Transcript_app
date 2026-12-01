from __future__ import annotations

import queue
import time
import wave
from pathlib import Path

import pytest

from app.transcribe.audio import AudioMetadata, probe_audio
from app.transcribe.types import EnvironmentCheck, ModelResolution, PreprocessPlan, PreprocessResult, TranscriptionRequest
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


def test_transcribe_worker_writes_final_raw_output(tmp_path: Path) -> None:
    input_path = tmp_path / "meeting.mp3"
    input_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    q: queue.Queue = queue.Queue()

    class FakeService:
        def __init__(self, request: TranscriptionRequest) -> None:
            self.request = request

        def start_transcription(self, *, audio_path: Path | None = None):
            return iter(
                [
                    _FakeSegment(0.0, 1.2, "Ahoj"),
                    _FakeSegment(1.2, 3.0, "Jak se mas"),
                ]
            ), _FakeInfo(duration=3.0), ModelResolution(resolved_path="C:/cache/large-v3", source_kind="known_cache", local_only=True)

        def unload_model(self) -> None:
            return

    worker = TranscriptionWorker(
        request=TranscriptionRequest(input_path=input_path, output_dir=out_dir),
        output_queue=q,
        environment_checker=_ready_env,
        metadata_probe=lambda _path: AudioMetadata(duration_seconds=3.0, channels=1, sample_rate_hz=16000),
        service_factory=FakeService,
    )
    worker.start()
    worker.join(timeout=2.0)

    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break

    output_path = out_dir / "meeting.transcript.raw.large-v3-gpu.txt"
    assert output_path.exists()
    assert output_path.read_text(encoding="utf-8").splitlines() == [
        "[0.0-1.2] Ahoj",
        "[1.2-3.0] Jak se mas",
    ]
    assert any(evt.kind == "completed" for evt in events)
    progress_events = [evt.progress for evt in events if evt.kind == "progress" and evt.progress is not None]
    assert any(p.phase == "loading-model" and p.indeterminate for p in progress_events)
    assert any(p.phase == "transcribing" and not p.indeterminate for p in progress_events)


def test_transcribe_worker_cancel_removes_partial_and_final(tmp_path: Path) -> None:
    input_path = tmp_path / "meeting.mp3"
    input_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    q: queue.Queue = queue.Queue()

    class SlowService:
        def __init__(self, request: TranscriptionRequest) -> None:
            self.request = request

        def start_transcription(self, *, audio_path: Path | None = None):
            def _segments():
                for idx in range(10):
                    time.sleep(0.05)
                    yield _FakeSegment(float(idx), float(idx + 1), f"Segment {idx}")

            return _segments(), _FakeInfo(duration=10.0), ModelResolution(resolved_path="C:/cache/large-v3", source_kind="known_cache", local_only=True)

        def unload_model(self) -> None:
            return

    worker = TranscriptionWorker(
        request=TranscriptionRequest(input_path=input_path, output_dir=out_dir),
        output_queue=q,
        environment_checker=_ready_env,
        metadata_probe=lambda _path: AudioMetadata(duration_seconds=10.0),
        service_factory=SlowService,
    )
    worker.start()
    time.sleep(0.12)
    worker.stop()
    worker.join(timeout=2.0)

    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break

    output_path = out_dir / "meeting.transcript.raw.large-v3-gpu.txt"
    partial_path = out_dir / "meeting.transcript.raw.large-v3-gpu.txt.partial"
    assert not output_path.exists()
    assert not partial_path.exists()
    assert any(evt.kind == "cancelled" for evt in events)


def test_transcribe_worker_preprocess_fallback_and_temp_cleanup(tmp_path: Path) -> None:
    input_path = tmp_path / "meeting.mp3"
    input_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    q: queue.Queue = queue.Queue()
    temp_holder: dict[str, Path] = {}

    class FakeService:
        def __init__(self, request: TranscriptionRequest) -> None:
            self.request = request

        def start_transcription(self, *, audio_path: Path | None = None):
            return iter([_FakeSegment(0.0, 1.0, "Hello")]), _FakeInfo(duration=1.0), ModelResolution(resolved_path="large-v3", source_kind="alias", local_only=False)

        def unload_model(self) -> None:
            return

    def fake_preprocessor(*, input_path: Path, temp_dir: Path, plan: PreprocessPlan, **kwargs) -> PreprocessResult:
        temp_holder["dir"] = temp_dir
        out = temp_dir / "enhanced.wav"
        out.write_bytes(b"wav")
        degraded_plan = PreprocessPlan(
            enabled=True,
            profile="speech_enhance",
            effective_filter_chain="highpass=f=120,speechnorm=e=6.25:r=0.00001:l=1",
            degraded=True,
            used_arnndn=False,
        )
        return PreprocessResult(output_path=out, plan=degraded_plan, elapsed_seconds=0.2)

    worker = TranscriptionWorker(
        request=TranscriptionRequest(
            input_path=input_path,
            output_dir=out_dir,
            preprocess_enabled=True,
            preprocess_profile="speech_enhance",
        ),
        output_queue=q,
        environment_checker=_ready_env,
        metadata_probe=lambda _path: AudioMetadata(duration_seconds=1.0),
        service_factory=FakeService,
        preprocessor=fake_preprocessor,
    )
    worker.start()
    worker.join(timeout=2.0)

    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break

    progress_events = [evt.progress for evt in events if evt.kind == "progress" and evt.progress is not None]
    assert any(p.phase == "preprocessing" and p.indeterminate for p in progress_events)
    assert any(evt.kind == "log" and "fallback" in evt.message.lower() for evt in events)
    assert "dir" in temp_holder
    assert not temp_holder["dir"].exists()


@pytest.mark.parametrize("keep", [False, True])
def test_raw_conversion_keep_policy(tmp_path: Path, keep: bool) -> None:
    source = tmp_path / "řeč.neznámá"
    with wave.open(str(source), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        file.writeframes(b"\x00" * 32000)
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    output_dir = tmp_path / "output"
    output_dir.mkdir()
    metadata = probe_audio(source)
    metadata.conversion_reason = "test required conversion"

    class FakeService:
        def __init__(self, request: TranscriptionRequest) -> None:
            self.request = request

        def start_transcription(self, *, audio_path: Path):
            assert audio_path == job_dir / "audio" / "source-audio.wav"
            assert probe_audio(audio_path).duration_seconds == 1
            return iter([_FakeSegment(0.0, 0.9, "Ahoj")]), _FakeInfo(duration=1), ModelResolution(
                resolved_path="cache", source_kind="known_cache", local_only=True
            )

    events: queue.Queue = queue.Queue()
    worker = TranscriptionWorker(
        request=TranscriptionRequest(input_path=source, output_dir=output_dir, preprocess_keep_temp=keep),
        output_queue=events,
        environment_checker=_ready_env,
        metadata_probe=lambda _: metadata,
        service_factory=FakeService,
        gui_job_dir=job_dir,
    )
    worker.run()
    assert any(event.kind == "completed" for event in list(events.queue))
    assert (job_dir / "audio" / "source-audio.wav").exists() is keep
    assert (output_dir / "řeč.transcript.raw.large-v3-gpu.txt").read_text(encoding="utf-8").startswith("[0.0-0.9]")
    assert (job_dir / "published.txt").exists()

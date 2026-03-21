from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Callable

from .audio import AudioMetadata, probe_audio_metadata
from .env import inspect_runtime_environment
from .formatting import build_output_path, format_raw_segment_line
from .preprocessing import build_preprocess_plan, cleanup_job_temp_dir, create_job_temp_dir, run_preprocess_subprocess
from .service import FasterWhisperService, should_retry_with_int8_float16
from .types import (
    FALLBACK_COMPUTE_TYPE,
    PREPROCESS_PROFILE_OFF,
    PreprocessResult,
    TranscriptionEvent,
    TranscriptionProgress,
    TranscriptionRequest,
)


class TranscriptionCancelled(Exception):
    pass


def estimate_eta_seconds(
    processed_seconds: float,
    audio_duration: float | None,
    wall_seconds: float,
) -> float | None:
    if audio_duration is None or audio_duration <= 0 or processed_seconds <= 0 or wall_seconds <= 0:
        return None
    rate = processed_seconds / wall_seconds
    if rate <= 0:
        return None
    return max(0.0, (audio_duration - processed_seconds) / rate)


class TranscriptionWorker(threading.Thread):
    def __init__(
        self,
        *,
        request: TranscriptionRequest,
        output_queue: queue.Queue,
        environment_checker: Callable[[], object] = inspect_runtime_environment,
        metadata_probe: Callable[[Path], AudioMetadata] = probe_audio_metadata,
        service_factory: Callable[[TranscriptionRequest], FasterWhisperService] = FasterWhisperService,
        preprocessor: Callable[..., PreprocessResult] = run_preprocess_subprocess,
    ) -> None:
        super().__init__(daemon=True)
        self.request = request
        self.output_queue = output_queue
        self.environment_checker = environment_checker
        self.metadata_probe = metadata_probe
        self.service_factory = service_factory
        self.preprocessor = preprocessor
        self._stop_event = threading.Event()
        self._phase_started = time.monotonic()
        self._job_temp_dir: Path | None = None

    def stop(self) -> None:
        self._stop_event.set()

    def _emit(self, event: TranscriptionEvent) -> None:
        self.output_queue.put_nowait(event)

    def _emit_log(self, message: str) -> None:
        self._emit(TranscriptionEvent(kind="log", message=message))

    def _begin_phase(
        self,
        phase: str,
        *,
        message: str,
        phase_label: str,
        audio_duration: float | None = None,
        processed_seconds: float = 0.0,
        segment_count: int = 0,
        gpu_mode: str = "",
        model_state: str = "",
        preprocess_state: str = "",
        indeterminate: bool = False,
        warning_text: str = "",
        error_text: str = "",
        eta_seconds: float | None = None,
    ) -> None:
        self._phase_started = time.monotonic()
        self._emit_progress(
            phase=phase,
            phase_label=phase_label,
            message=message,
            audio_duration=audio_duration,
            processed_seconds=processed_seconds,
            segment_count=segment_count,
            gpu_mode=gpu_mode,
            model_state=model_state,
            preprocess_state=preprocess_state,
            indeterminate=indeterminate,
            warning_text=warning_text,
            error_text=error_text,
            eta_seconds=eta_seconds,
        )

    def _emit_progress(self, **kwargs) -> None:
        kwargs.setdefault("elapsed_phase_seconds", time.monotonic() - self._phase_started)
        self._emit(TranscriptionEvent(kind="progress", progress=TranscriptionProgress(**kwargs)))

    def _cleanup_partial(self, path: Path) -> None:
        if path.exists():
            try:
                path.unlink()
            except OSError:
                pass

    def run(self) -> None:
        try:
            self.request.validate()
            self._run_impl()
        except TranscriptionCancelled:
            self._emit(TranscriptionEvent(kind="cancelled", message="Transcription cancelled by user."))
        except Exception as exc:
            self._emit(
                TranscriptionEvent(
                    kind="error",
                    message=str(exc),
                    progress=TranscriptionProgress(
                        phase="error",
                        phase_label="Error",
                        error_text=str(exc),
                        message="Failed.",
                        indeterminate=False,
                    ),
                )
            )
        finally:
            if not self.request.preprocess_keep_temp:
                cleanup_job_temp_dir(self._job_temp_dir)

    def _raise_if_stopped(self) -> None:
        if self._stop_event.is_set():
            raise TranscriptionCancelled()

    def _run_impl(self) -> None:
        self._begin_phase(
            "checking-environment",
            message="Checking GPU runtime environment...",
            phase_label="GPU check",
            model_state="Not loaded",
            preprocess_state="Disabled" if not self.request.preprocess_enabled else "Pending",
            indeterminate=True,
        )
        env = self.environment_checker()
        self._emit(TranscriptionEvent(kind="environment", environment=env))
        if not getattr(env, "ready", False):
            errors = getattr(env, "errors", ()) or ()
            joined = "; ".join(errors) if errors else "GPU environment is not ready."
            raise RuntimeError(joined)
        self._emit_log("Environment check passed.")
        self._raise_if_stopped()

        self._begin_phase(
            "validating",
            message="Reading audio metadata...",
            phase_label="Preparing",
            model_state="Not loaded",
            preprocess_state="Disabled" if not self.request.preprocess_enabled else "Pending",
            indeterminate=True,
        )
        metadata = self.metadata_probe(self.request.input_path)
        audio_duration = metadata.duration_seconds
        self._emit_log(
            f"Input: {self.request.input_path.name} | duration={audio_duration or 0:.1f}s | device={self.request.device}"
        )

        active_audio_path = self.request.input_path
        preprocess_state = "Disabled"
        if self.request.preprocess_enabled and self.request.preprocess_profile != PREPROCESS_PROFILE_OFF:
            self._job_temp_dir = create_job_temp_dir()
            preprocess_state = "Running"
            self._begin_phase(
                "preprocessing",
                message="Applying speech enhancement preprocessing...",
                phase_label="Preprocessing",
                audio_duration=audio_duration,
                model_state="Not loaded",
                preprocess_state=preprocess_state,
                indeterminate=True,
            )
            preprocess_result = self.preprocessor(
                input_path=self.request.input_path,
                temp_dir=self._job_temp_dir,
                plan=build_preprocess_plan(
                    enabled=self.request.preprocess_enabled,
                    profile=self.request.preprocess_profile,
                ),
                audio_duration=audio_duration,
                run_id=self.request.run_id,
                debug_log_path=self.request.debug_log_path,
                progress_callback=lambda processed, elapsed: self._emit_progress(
                    phase="preprocessing",
                    phase_label="Preprocessing",
                    message="Applying speech enhancement preprocessing...",
                    processed_seconds=processed,
                    audio_duration=audio_duration,
                    elapsed_phase_seconds=elapsed,
                    model_state="Not loaded",
                    preprocess_state="Running",
                    indeterminate=True,
                ),
                stop_callback=self._raise_if_stopped,
            )
            active_audio_path = preprocess_result.output_path
            preprocess_state = "Enhanced" if preprocess_result.plan.used_arnndn else "Enhanced (fallback)"
            self._emit_log(f"Preprocessing chain: {preprocess_result.plan.effective_filter_chain}")
            self._emit_log(f"Preprocessing time: {preprocess_result.elapsed_seconds:.1f}s")
            if preprocess_result.plan.degraded:
                self._emit_log("WARNING: ARNNDN model unavailable; used fallback highpass + speechnorm chain.")
        self._raise_if_stopped()

        output_path = build_output_path(self.request.input_path, self.request.output_dir)
        partial_path = output_path.with_suffix(output_path.suffix + ".partial")
        self._emit_log(f"Output target: {output_path}")

        attempts = [self.request.compute_type]
        if self.request.compute_type != FALLBACK_COMPUTE_TYPE:
            attempts.append(FALLBACK_COMPUTE_TYPE)

        last_error: Exception | None = None
        for idx, compute_type in enumerate(attempts):
            self._raise_if_stopped()
            self._cleanup_partial(partial_path)
            active_request = self.request.with_compute_type(compute_type)
            service = self.service_factory(active_request)
            try:
                self._transcribe_once(
                    service=service,
                    active_request=active_request,
                    audio_path=active_audio_path,
                    output_path=output_path,
                    partial_path=partial_path,
                    audio_duration=audio_duration,
                    preprocess_state=preprocess_state,
                )
                return
            except TranscriptionCancelled:
                self._cleanup_partial(partial_path)
                service.unload_model()
                raise
            except Exception as exc:
                self._cleanup_partial(partial_path)
                service.unload_model()
                last_error = exc
                can_retry = (
                    idx == 0
                    and compute_type != FALLBACK_COMPUTE_TYPE
                    and should_retry_with_int8_float16(exc)
                    and not self._stop_event.is_set()
                )
                if can_retry:
                    self._emit_log(
                        "GPU float16 run failed; retrying once with int8_float16 fallback for the same large-v3 model."
                    )
                    self._begin_phase(
                        "retrying",
                        message="Retrying with GPU fallback compute type.",
                        phase_label="Retrying",
                        audio_duration=audio_duration,
                        gpu_mode=f"{self.request.device}/{FALLBACK_COMPUTE_TYPE}",
                        model_state="Reloading",
                        preprocess_state=preprocess_state,
                        indeterminate=True,
                        warning_text=str(exc),
                    )
                    continue
                raise

        if last_error is not None:
            raise last_error

    def _transcribe_once(
        self,
        *,
        service: FasterWhisperService,
        active_request: TranscriptionRequest,
        audio_path: Path,
        output_path: Path,
        partial_path: Path,
        audio_duration: float | None,
        preprocess_state: str,
    ) -> None:
        self._begin_phase(
            "loading-model",
            message="Loading model from local cache...",
            phase_label="Loading model",
            audio_duration=audio_duration,
            gpu_mode=f"{active_request.device}/{active_request.compute_type}",
            model_state="Loading",
            preprocess_state=preprocess_state,
            indeterminate=True,
        )
        load_started = time.monotonic()
        self._emit_log(f"Loading model={active_request.model_name} compute_type={active_request.compute_type}")
        segments, info, resolution = service.start_transcription(audio_path=audio_path)
        model_load_seconds = time.monotonic() - load_started
        self._emit_log(
            f"Model source={resolution.source_kind} path={resolution.resolved_path} local_only={resolution.local_only}"
        )
        self._emit_log(f"Model load + graph init time: {model_load_seconds:.1f}s")

        info_duration = getattr(info, "duration", None)
        if audio_duration is None and info_duration:
            audio_duration = float(info_duration)
        info_language = getattr(info, "language", "") or active_request.language
        language_probability = getattr(info, "language_probability", None)
        prob_text = f"{language_probability:.3f}" if isinstance(language_probability, (float, int)) else "n/a"
        self._emit_log(f"Detected language={info_language} probability={prob_text}")

        self._begin_phase(
            "transcribing",
            message="Transcribing on GPU...",
            phase_label="Transcribing",
            audio_duration=audio_duration,
            gpu_mode=f"{active_request.device}/{active_request.compute_type}",
            model_state="Loaded",
            preprocess_state=preprocess_state,
            indeterminate=False,
        )
        started = time.monotonic()
        last_progress_emit = 0.0
        segment_count = 0
        processed_seconds = 0.0

        with partial_path.open("w", encoding="utf-8") as fh:
            for segment in segments:
                self._raise_if_stopped()
                text = getattr(segment, "text", "")
                start_seconds = float(getattr(segment, "start", 0.0))
                end_seconds = float(getattr(segment, "end", 0.0))
                fh.write(format_raw_segment_line(start_seconds, end_seconds, text) + "\n")
                segment_count += 1
                processed_seconds = max(processed_seconds, end_seconds)

                now = time.monotonic()
                if now - last_progress_emit >= 0.25:
                    eta = estimate_eta_seconds(processed_seconds, audio_duration, now - started)
                    self._emit_progress(
                        phase="transcribing",
                        phase_label="Transcribing",
                        message="Transcribing on GPU...",
                        processed_seconds=processed_seconds,
                        audio_duration=audio_duration,
                        eta_seconds=eta,
                        segment_count=segment_count,
                        gpu_mode=f"{active_request.device}/{active_request.compute_type}",
                        model_state="Loaded",
                        preprocess_state=preprocess_state,
                        indeterminate=False,
                    )
                    last_progress_emit = now

        self._begin_phase(
            "writing-output",
            message="Writing transcript output...",
            phase_label="Writing output",
            processed_seconds=processed_seconds,
            audio_duration=audio_duration,
            segment_count=segment_count,
            gpu_mode=f"{active_request.device}/{active_request.compute_type}",
            model_state="Loaded",
            preprocess_state=preprocess_state,
            indeterminate=True,
        )
        if output_path.exists():
            output_path.unlink()
        partial_path.replace(output_path)
        total_wall = time.monotonic() - started
        self._emit_log(f"Transcription time: {total_wall:.1f}s, segments={segment_count}")
        segments = None
        info = None
        resolution = None
        self._emit_log("Model cleanup deferred to avoid post-transcription native cleanup crash risk.")
        self._emit_progress(
            phase="completed",
            phase_label="Completed",
            message="Transcription completed.",
            processed_seconds=processed_seconds,
            audio_duration=audio_duration,
            eta_seconds=0.0,
            segment_count=segment_count,
            gpu_mode=f"{active_request.device}/{active_request.compute_type}",
            model_state="Loaded (cleanup deferred)",
            preprocess_state=preprocess_state,
            indeterminate=False,
        )
        self._emit(
            TranscriptionEvent(
                kind="completed",
                message="RAW transcript created successfully.",
                output_path=output_path,
                progress=TranscriptionProgress(
                    phase="completed",
                    phase_label="Completed",
                    message="RAW transcript created successfully.",
                    processed_seconds=processed_seconds,
                    audio_duration=audio_duration,
                    eta_seconds=0.0,
                    segment_count=segment_count,
                    gpu_mode=f"{active_request.device}/{active_request.compute_type}",
                    model_state="Loaded (cleanup deferred)",
                    preprocess_state=preprocess_state,
                    indeterminate=False,
                ),
            )
        )

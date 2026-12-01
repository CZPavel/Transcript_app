from __future__ import annotations

import queue
import threading
import time
from datetime import datetime
from pathlib import Path
from collections.abc import Callable, Iterable
from uuid import uuid4

from .ai_enhancement import AiEnhancementResult, run_ai_enhance_subprocess
from .audio import AudioMetadata, convert_audio_to_wav, probe_audio
from .compare_markdown import choose_anchor_profile, render_quad_compare_markdown
from .env import inspect_runtime_environment
from .formatting import format_raw_segment_line, publish_transcript
from .preprocess_profiles import QUAD_COMPARE_BASE_PROFILE_IDS, build_quad_compare_profile_ids, get_preprocess_profile
from .preprocessing import build_preprocess_plan, cleanup_job_temp_dir, create_job_temp_dir, run_preprocess_subprocess
from .service import FasterWhisperService, should_retry_with_int8_float16
from .types import (
    FALLBACK_COMPUTE_TYPE,
    PREPROCESS_PROFILE_AI_FAR_FIELD,
    PREPROCESS_PROFILE_AI_UNIVERSAL,
    PREPROCESS_PROFILE_OFF,
    RUN_MODE_QUAD_COMPARE,
    RUN_MODE_TRIPLE_COMPARE,
    PreprocessResult,
    TranscriptionEvent,
    TranscriptionProgress,
    TranscriptionRequest,
    TranscriptionRunResult,
    TripleCompareProfileResult,
    TranscriptSegment,
    language_strategy_label,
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
        gui_job_dir: Path | None = None,
        environment_checker: Callable[[], object] = inspect_runtime_environment,
        metadata_probe: Callable[[Path], AudioMetadata] = probe_audio,
        service_factory: Callable[[TranscriptionRequest], FasterWhisperService] = FasterWhisperService,
        preprocessor: Callable[..., PreprocessResult] = run_preprocess_subprocess,
        ai_enhancer: Callable[..., AiEnhancementResult] = run_ai_enhance_subprocess,
    ) -> None:
        super().__init__(daemon=True)
        self.request = request
        self.output_queue = output_queue
        self.environment_checker = environment_checker
        self.metadata_probe = metadata_probe
        self.service_factory = service_factory
        self.preprocessor = preprocessor
        self.ai_enhancer = ai_enhancer
        self._stop_event = threading.Event()
        self._phase_started = time.monotonic()
        self._job_temp_dir: Path | None = None
        self._gui_job_dir = gui_job_dir
        self._active_audio_path = request.input_path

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

    def _raise_if_stopped(self) -> None:
        if self._stop_event.is_set():
            raise TranscriptionCancelled()

    def _ensure_job_temp_dir(self) -> Path:
        if self._job_temp_dir is None:
            if self._gui_job_dir is None:
                self._job_temp_dir = create_job_temp_dir()
            else:
                self._job_temp_dir = self._gui_job_dir / "audio"
                self._job_temp_dir.mkdir()
        return self._job_temp_dir

    def _publish_transcript(self, lines: Iterable[str]) -> Path:
        job_id = self._gui_job_dir.name if self._gui_job_dir is not None else uuid4().hex
        output_path = publish_transcript(
            self.request.input_path,
            self.request.output_dir,
            self.request.run_mode,
            self.request.output_dir / f".{job_id}.partial",
            lines,
            self._raise_if_stopped,
        )
        if self._gui_job_dir is not None:
            try:
                (self._gui_job_dir / "published.txt").write_text(str(output_path), encoding="utf-8")
            except OSError as exc:
                self._emit_log(f"WARNING: Could not record published output for recovery: {exc}")
        self._emit_log(f"Output published: {output_path}")
        return output_path

    def run(self) -> None:
        completed = False
        try:
            self.request.validate()
            self._run_impl()
            completed = True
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
            if self.request.preprocess_keep_temp and completed and self._job_temp_dir is not None:
                self._emit_log(f"Temporary audio kept: {self._job_temp_dir}")
            else:
                cleanup_job_temp_dir(self._job_temp_dir)

    def _run_impl(self) -> None:
        self._begin_phase(
            "checking-environment",
            message="Checking GPU runtime environment...",
            phase_label="GPU check",
            model_state="Not loaded",
            preprocess_state=(
                "Disabled"
                if self.request.run_mode not in {RUN_MODE_QUAD_COMPARE, RUN_MODE_TRIPLE_COMPARE}
                else "Quad Compare pending"
            ),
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
            message="Checking audio stream and decoding a sample...",
            phase_label="Preparing",
            model_state="Not loaded",
            preprocess_state="Pending",
            indeterminate=True,
        )
        metadata = self.metadata_probe(self.request.input_path)
        audio_duration = metadata.duration_seconds
        self._emit_log(
            f"Input: {self.request.input_path.name} | extension={self.request.input_path.suffix or '(none)'} | "
            f"{metadata.describe()} | backend=PyAV / FFmpeg | device={self.request.device}"
        )
        self._raise_if_stopped()
        if metadata.conversion_reason:
            self._begin_phase(
                "converting-audio",
                message="Decoding / converting audio...",
                phase_label="Decoding / converting audio",
                audio_duration=audio_duration,
                indeterminate=audio_duration is None,
            )
            self._emit_log(f"Audio conversion reason: {metadata.conversion_reason}")
            self._active_audio_path = self._ensure_job_temp_dir() / "source-audio.wav"
            converted = convert_audio_to_wav(
                self.request.input_path,
                self._active_audio_path,
                metadata,
                stop_callback=self._raise_if_stopped,
                progress_callback=lambda seconds: self._emit_progress(
                    phase="converting-audio",
                    phase_label="Decoding / converting audio",
                    message="Decoding / converting audio...",
                    processed_seconds=seconds,
                    audio_duration=audio_duration,
                    indeterminate=audio_duration is None,
                ),
            )
            audio_duration = converted.duration_seconds
            self._emit_log(
                f"Audio input: Converted | WAV pcm_s16le | {converted.sample_rate_hz} Hz | "
                f"{converted.channels} channels ({converted.layout}) | duration={audio_duration:.3f}s | "
                f"conversion time={converted.elapsed_seconds:.3f}s"
            )
        else:
            self._emit_log("Audio input: Direct decoding")
        self._emit_log(
            f"Language strategy: {language_strategy_label(self.request.language_strategy)} | runtime language="
            f"{self.request.effective_language() or 'auto'}"
        )

        if self.request.run_mode in {RUN_MODE_QUAD_COMPARE, RUN_MODE_TRIPLE_COMPARE}:
            self._run_quad_compare(audio_duration=audio_duration, metadata=metadata)
            return
        self._run_single(audio_duration=audio_duration)

    def _run_single(self, *, audio_duration: float | None) -> None:
        active_audio_path = self._active_audio_path
        preprocess_state = "Disabled"
        if self.request.preprocess_enabled and self.request.preprocess_profile != PREPROCESS_PROFILE_OFF:
            preprocess_result = self._run_preprocess_step(
                profile_id=self.request.preprocess_profile,
                step_label="Preprocessing",
                step_message="Applying speech enhancement preprocessing...",
                audio_duration=audio_duration,
            )
            active_audio_path = preprocess_result.output_path
            preprocess_state = "Enhanced" if preprocess_result.plan.used_arnndn else "Enhanced (fallback)"
            self._emit_log(f"Preprocessing chain: {preprocess_result.plan.effective_filter_chain}")
            self._emit_log(f"Preprocessing time: {preprocess_result.elapsed_seconds:.1f}s")
            if preprocess_result.plan.degraded:
                self._emit_log("WARNING: ARNNDN model unavailable; used fallback preprocessing chain.")

        service_cache: dict[str, FasterWhisperService] = {}
        run_result, final_compute_type = self._transcribe_with_retry(
            audio_path=active_audio_path,
            audio_duration=audio_duration,
            preprocess_state=preprocess_state,
            step_label="Transcribing",
            step_message="Transcribing on GPU...",
            service_cache=service_cache,
        )
        self._write_raw_output(
            run_result=run_result,
            compute_type=final_compute_type,
            preprocess_state=preprocess_state,
            success_message="RAW transcript created successfully.",
        )

    def _run_quad_compare(self, *, audio_duration: float | None, metadata: AudioMetadata) -> None:
        self._emit_log("Quad Compare mode enabled.")
        self._emit_log(f"Add AI Enhance: {'enabled' if self.request.add_ai_enhance else 'disabled'}")

        profile_results: list[TripleCompareProfileResult] = []
        service_cache: dict[str, FasterWhisperService] = {}
        current_compute_type = self.request.compute_type
        compare_profile_ids = build_quad_compare_profile_ids(self.request.add_ai_enhance)
        total_profiles = len(compare_profile_ids)
        base_preprocess_results: dict[str, PreprocessResult] = {}

        for index, profile_id in enumerate(compare_profile_ids, start=1):
            self._raise_if_stopped()
            profile = get_preprocess_profile(profile_id)
            result = TripleCompareProfileResult(profile=profile)
            try:
                if profile.profile_id in {PREPROCESS_PROFILE_AI_UNIVERSAL, PREPROCESS_PROFILE_AI_FAR_FIELD}:
                    base_profile_id = profile.derived_from_profile_id
                    base_preprocess = base_preprocess_results[base_profile_id]
                    result.plan = base_preprocess.plan
                    ai_output_path = (
                        self._ensure_job_temp_dir()
                        / profile.profile_id
                        / f"{self.request.input_path.stem}.ai_enhanced.wav"
                    )
                    ai_result = self._run_ai_enhance_step(
                        input_audio_path=base_preprocess.output_path,
                        output_audio_path=ai_output_path,
                        profile_id=profile.profile_id,
                        step_label=f"AI Enhance {index}/{total_profiles} ({profile.short_heading})",
                        step_message=f"Quad Compare: AI enhancing {index}/{total_profiles} ({profile.short_heading})...",
                    )
                    result.ai_enhance_applied = True
                    result.ai_enhance_elapsed_seconds = ai_result.elapsed_seconds
                    result.processing_summary = (
                        f"{base_preprocess.plan.effective_filter_chain} -> {ai_result.backend}"
                        if base_preprocess.plan.effective_filter_chain
                        else ai_result.backend
                    )
                    self._emit_log(
                        f"{profile.short_heading}: AI enhancement backend={ai_result.backend} time={ai_result.elapsed_seconds:.1f}s"
                    )
                    transcription_input = ai_result.output_path
                else:
                    preprocess_result = self._run_preprocess_step(
                        profile_id=profile_id,
                        step_label=f"Preprocessing {index}/{total_profiles} ({profile.short_heading})",
                        step_message=f"Quad Compare: preprocessing {index}/{total_profiles} ({profile.short_heading})...",
                        audio_duration=audio_duration,
                        profile_subdir=profile.profile_id,
                    )
                    base_preprocess_results[profile_id] = preprocess_result
                    result.plan = preprocess_result.plan
                    result.processing_summary = preprocess_result.plan.effective_filter_chain
                    self._emit_log(
                        f"{profile.short_heading}: preprocessing chain: {preprocess_result.plan.effective_filter_chain}"
                    )
                    self._emit_log(f"{profile.short_heading}: preprocessing time: {preprocess_result.elapsed_seconds:.1f}s")
                    if preprocess_result.plan.degraded:
                        self._emit_log(f"WARNING: {profile.short_heading}: ARNNDN model unavailable; used fallback chain.")
                    transcription_input = preprocess_result.output_path

                transcript_result, current_compute_type = self._transcribe_with_retry(
                    audio_path=transcription_input,
                    audio_duration=audio_duration,
                    preprocess_state=profile.short_heading,
                    step_label=f"Transcribing {index}/{total_profiles} ({profile.short_heading})",
                    step_message=f"Quad Compare: transcribing {index}/{total_profiles} ({profile.short_heading})...",
                    service_cache=service_cache,
                    preferred_compute_type=current_compute_type,
                )
                result.transcript = transcript_result
                result.success = True
            except TranscriptionCancelled:
                raise
            except Exception as exc:
                if result.plan is None:
                    if profile.direct_preprocess_supported:
                        result.plan = build_preprocess_plan(enabled=True, profile=profile.profile_id)
                result.error_text = str(exc)
                self._emit_log(f"WARNING: Quad Compare profile {profile.short_heading} failed: {exc}")
            profile_results.append(result)

        base_results = [item for item in profile_results if item.profile.profile_id in QUAD_COMPARE_BASE_PROFILE_IDS]
        base_success_count = sum(1 for item in base_results if item.success)
        if base_success_count < 3:
            raise RuntimeError(
                "Quad Compare failed: fewer than 3 profiles completed successfully."
            )
        total_success_count = sum(1 for item in profile_results if item.success)
        if total_success_count < len(compare_profile_ids):
            self._emit_log(
                "WARNING: Quad Compare completed partially; Markdown will mark failed profile(s)."
            )

        self._begin_phase(
            "merging-output",
            message="Merging Quad Compare Markdown output...",
            phase_label="Merging compare output",
            audio_duration=audio_duration,
            gpu_mode=f"{self.request.device}/{current_compute_type}",
            model_state="Loaded",
            preprocess_state="Quad Compare merge",
            indeterminate=True,
        )
        anchor_profile_id = choose_anchor_profile(profile_results)
        detected_language_map = {
            item.profile.profile_id: item.transcript.detected_language
            for item in profile_results
            if item.transcript is not None and item.transcript.detected_language
        }
        markdown = render_quad_compare_markdown(
            source_path=self.request.input_path,
            request=self.request,
            profile_results=profile_results,
            anchor_profile_id=anchor_profile_id,
            generated_at=datetime.now(),
            source_audio=metadata,
        )
        output_path = self._publish_transcript((markdown,))
        self._emit_log(f"Quad Compare anchor profile: {anchor_profile_id}")
        self._emit_progress(
            phase="completed",
            phase_label="Completed",
            message="Quad Compare Markdown created successfully.",
            processed_seconds=audio_duration or 0.0,
            audio_duration=audio_duration,
            eta_seconds=0.0,
            segment_count=sum(
                len(item.transcript.segments) if item.transcript is not None else 0 for item in profile_results
            ),
            gpu_mode=f"{self.request.device}/{current_compute_type}",
            model_state="Loaded (cleanup deferred)",
            preprocess_state="Quad Compare completed",
            indeterminate=False,
        )
        self._emit(
            TranscriptionEvent(
                kind="completed",
                message="Quad Compare Markdown created successfully.",
                output_path=output_path,
                extra={
                    "language_strategy": language_strategy_label(self.request.language_strategy),
                    "detected_language": detected_language_map.get(anchor_profile_id, ""),
                    "detected_languages": ", ".join(
                        f"{profile_id}={lang}" for profile_id, lang in detected_language_map.items()
                    ),
                },
                progress=TranscriptionProgress(
                    phase="completed",
                    phase_label="Completed",
                    message="Quad Compare Markdown created successfully.",
                    processed_seconds=audio_duration or 0.0,
                    audio_duration=audio_duration,
                    eta_seconds=0.0,
                    segment_count=sum(
                        len(item.transcript.segments) if item.transcript is not None else 0
                        for item in profile_results
                    ),
                    gpu_mode=f"{self.request.device}/{current_compute_type}",
                    model_state="Loaded (cleanup deferred)",
                    preprocess_state="Quad Compare completed",
                    indeterminate=False,
                ),
            )
        )

    def _run_ai_enhance_step(
        self,
        *,
        input_audio_path: Path,
        output_audio_path: Path,
        profile_id: str,
        step_label: str,
        step_message: str,
    ) -> AiEnhancementResult:
        self._raise_if_stopped()
        output_audio_path.parent.mkdir(parents=True, exist_ok=True)
        self._begin_phase(
            "ai-enhance",
            message=step_message,
            phase_label=step_label,
            model_state="Not loaded",
            preprocess_state=profile_id,
            indeterminate=True,
        )
        return self.ai_enhancer(
            input_path=input_audio_path,
            output_path=output_audio_path,
            run_id=self.request.run_id,
            debug_log_path=self.request.debug_log_path,
            stop_callback=self._raise_if_stopped,
        )

    def _run_preprocess_step(
        self,
        *,
        profile_id: str,
        step_label: str,
        step_message: str,
        audio_duration: float | None,
        profile_subdir: str | None = None,
    ) -> PreprocessResult:
        self._raise_if_stopped()
        temp_root = self._ensure_job_temp_dir()
        temp_dir = temp_root / profile_subdir if profile_subdir else temp_root
        plan = build_preprocess_plan(enabled=True, profile=profile_id)
        self._begin_phase(
            "preprocessing",
            message=step_message,
            phase_label=step_label,
            audio_duration=audio_duration,
            model_state="Not loaded",
            preprocess_state=profile_id,
            indeterminate=True,
        )
        return self.preprocessor(
            input_path=self._active_audio_path,
            temp_dir=temp_dir,
            plan=plan,
            audio_duration=audio_duration,
            run_id=self.request.run_id,
            debug_log_path=self.request.debug_log_path,
            progress_callback=lambda processed, elapsed: self._emit_progress(
                phase="preprocessing",
                phase_label=step_label,
                message=step_message,
                processed_seconds=processed,
                audio_duration=audio_duration,
                elapsed_phase_seconds=elapsed,
                model_state="Not loaded",
                preprocess_state=profile_id,
                indeterminate=True,
            ),
            stop_callback=self._raise_if_stopped,
        )

    def _get_service(
        self,
        *,
        service_cache: dict[str, FasterWhisperService],
        compute_type: str,
    ) -> FasterWhisperService:
        service = service_cache.get(compute_type)
        if service is not None:
            return service
        active_request = self.request.with_compute_type(compute_type)
        service = self.service_factory(active_request)
        service_cache[compute_type] = service
        return service

    def _transcribe_with_retry(
        self,
        *,
        audio_path: Path,
        audio_duration: float | None,
        preprocess_state: str,
        step_label: str,
        step_message: str,
        service_cache: dict[str, FasterWhisperService],
        preferred_compute_type: str | None = None,
    ) -> tuple[TranscriptionRunResult, str]:
        attempts = [preferred_compute_type or self.request.compute_type]
        if FALLBACK_COMPUTE_TYPE not in attempts:
            attempts.append(FALLBACK_COMPUTE_TYPE)

        last_error: Exception | None = None
        for idx, compute_type in enumerate(attempts):
            self._raise_if_stopped()
            try:
                service = self._get_service(service_cache=service_cache, compute_type=compute_type)
                return (
                    self._capture_transcription(
                        service=service,
                        audio_path=audio_path,
                        audio_duration=audio_duration,
                        preprocess_state=preprocess_state,
                        step_label=step_label,
                        step_message=step_message,
                    ),
                    compute_type,
                )
            except TranscriptionCancelled:
                raise
            except Exception as exc:
                last_error = exc
                failed_service = service_cache.pop(compute_type, None)
                if failed_service is not None:
                    failed_service.unload_model()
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
        raise RuntimeError("Transcription failed before any attempt started.")

    def _capture_transcription(
        self,
        *,
        service: FasterWhisperService,
        audio_path: Path,
        audio_duration: float | None,
        preprocess_state: str,
        step_label: str,
        step_message: str,
    ) -> TranscriptionRunResult:
        active_request = service.request
        self._begin_phase(
            "loading-model",
            message="Loading model from local cache...",
            phase_label=step_label if "Transcribing" not in step_label else step_label.replace("Transcribing", "Loading"),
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
        effective_duration = float(info_duration) if info_duration else audio_duration
        info_language = getattr(info, "language", "") or active_request.effective_language() or "auto-unknown"
        language_probability = getattr(info, "language_probability", None)
        prob_text = f"{language_probability:.3f}" if isinstance(language_probability, (float, int)) else "n/a"
        self._emit_log(f"{preprocess_state}: detected language={info_language} probability={prob_text}")

        self._begin_phase(
            "transcribing",
            message=step_message,
            phase_label=step_label,
            audio_duration=effective_duration,
            gpu_mode=f"{active_request.device}/{active_request.compute_type}",
            model_state="Loaded",
            preprocess_state=preprocess_state,
            indeterminate=False,
        )
        started = time.monotonic()
        last_progress_emit = 0.0
        segment_count = 0
        processed_seconds = 0.0
        captured_segments: list[TranscriptSegment] = []

        for segment in segments:
            self._raise_if_stopped()
            text = str(getattr(segment, "text", ""))
            start_seconds = float(getattr(segment, "start", 0.0))
            end_seconds = float(getattr(segment, "end", 0.0))
            captured_segments.append(
                TranscriptSegment(
                    start_seconds=start_seconds,
                    end_seconds=end_seconds,
                    text=text,
                )
            )
            segment_count += 1
            processed_seconds = max(processed_seconds, end_seconds)

            now = time.monotonic()
            if now - last_progress_emit >= 0.25:
                eta = estimate_eta_seconds(processed_seconds, effective_duration, now - started)
                self._emit_progress(
                    phase="transcribing",
                    phase_label=step_label,
                    message=step_message,
                    processed_seconds=processed_seconds,
                    audio_duration=effective_duration,
                    eta_seconds=eta,
                    segment_count=segment_count,
                    gpu_mode=f"{active_request.device}/{active_request.compute_type}",
                    model_state="Loaded",
                    preprocess_state=preprocess_state,
                    indeterminate=False,
                )
                last_progress_emit = now

        total_wall = time.monotonic() - started
        self._emit_log(f"Transcription time: {total_wall:.1f}s, segments={segment_count}")
        return TranscriptionRunResult(
            segments=tuple(captured_segments),
            resolution=resolution,
            detected_language=info_language,
            language_probability=float(language_probability) if isinstance(language_probability, (float, int)) else None,
            audio_duration=effective_duration,
            model_load_seconds=model_load_seconds,
            transcription_seconds=total_wall,
        )

    def _write_raw_output(
        self,
        *,
        run_result: TranscriptionRunResult,
        compute_type: str,
        preprocess_state: str,
        success_message: str,
    ) -> None:
        self._begin_phase(
            "writing-output",
            message="Writing transcript output...",
            phase_label="Writing output",
            processed_seconds=run_result.audio_duration or 0.0,
            audio_duration=run_result.audio_duration,
            segment_count=len(run_result.segments),
            gpu_mode=f"{self.request.device}/{compute_type}",
            model_state="Loaded",
            preprocess_state=preprocess_state,
            indeterminate=True,
        )
        output_path = self._publish_transcript(
            format_raw_segment_line(segment.start_seconds, segment.end_seconds, segment.text) + "\n"
            for segment in run_result.segments
        )
        self._emit_log("Model cleanup deferred to avoid post-transcription native cleanup crash risk.")
        self._emit_progress(
            phase="completed",
            phase_label="Completed",
            message="Transcription completed.",
            processed_seconds=run_result.audio_duration or 0.0,
            audio_duration=run_result.audio_duration,
            eta_seconds=0.0,
            segment_count=len(run_result.segments),
            gpu_mode=f"{self.request.device}/{compute_type}",
            model_state="Loaded (cleanup deferred)",
            preprocess_state=preprocess_state,
            indeterminate=False,
        )
        self._emit(
            TranscriptionEvent(
                kind="completed",
                message=success_message,
                output_path=output_path,
                extra={
                    "language_strategy": language_strategy_label(self.request.language_strategy),
                    "detected_language": run_result.detected_language,
                },
                progress=TranscriptionProgress(
                    phase="completed",
                    phase_label="Completed",
                    message=success_message,
                    processed_seconds=run_result.audio_duration or 0.0,
                    audio_duration=run_result.audio_duration,
                    eta_seconds=0.0,
                    segment_count=len(run_result.segments),
                    gpu_mode=f"{self.request.device}/{compute_type}",
                    model_state="Loaded (cleanup deferred)",
                    preprocess_state=preprocess_state,
                    indeterminate=False,
                ),
            )
        )

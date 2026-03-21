from __future__ import annotations

import argparse
import time
from pathlib import Path

from app.transcribe.audio import probe_audio_metadata
from app.transcribe.env import inspect_runtime_environment
from app.transcribe.formatting import format_raw_segment_line
from app.transcribe.service import FasterWhisperService, should_retry_with_int8_float16
from app.transcribe.types import FALLBACK_COMPUTE_TYPE, TranscriptionRequest


def _run_once(request: TranscriptionRequest, output_path: Path) -> None:
    attempts = [request.compute_type]
    if request.compute_type != FALLBACK_COMPUTE_TYPE:
        attempts.append(FALLBACK_COMPUTE_TYPE)

    last_error: Exception | None = None
    for idx, compute_type in enumerate(attempts):
        active_request = request.with_compute_type(compute_type)
        service = FasterWhisperService(active_request)
        try:
            started = time.monotonic()
            segments, info, _resolution = service.start_transcription()
            with output_path.open("w", encoding="utf-8") as fh:
                for segment in segments:
                    fh.write(
                        format_raw_segment_line(
                            float(getattr(segment, "start", 0.0)),
                            float(getattr(segment, "end", 0.0)),
                            str(getattr(segment, "text", "")),
                        )
                        + "\n"
                    )
            duration = getattr(info, "duration", None)
            print(
                f"Created: {output_path} | compute_type={compute_type} | detected_language={getattr(info, 'language', 'n/a')} | "
                f"audio_duration={duration if duration is not None else 'n/a'} | wall={time.monotonic() - started:.1f}s"
            )
            return
        except Exception as exc:
            last_error = exc
            should_retry = idx == 0 and should_retry_with_int8_float16(exc)
            if should_retry:
                print(f"float16 run failed ({exc}); retrying with {FALLBACK_COMPUTE_TYPE}...")
                continue
            raise
        finally:
            service.unload_model()

    if last_error is not None:
        raise last_error


def main() -> int:
    parser = argparse.ArgumentParser(
        description="A/B compare faster-whisper RAW transcripts with condition_on_previous_text on vs off."
    )
    parser.add_argument("input_mp3", help="Path to input MP3 file")
    parser.add_argument(
        "--output-dir",
        help="Directory for comparison outputs (default: alongside input MP3 in compare-condition-prev-text)",
    )
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--no-vad-filter", action="store_true")
    parser.add_argument("--no-word-timestamps", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input_mp3).resolve()
    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else input_path.parent / "compare-condition-prev-text"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    env = inspect_runtime_environment()
    if not env.ready:
        print("GPU environment is not ready.")
        for error in env.errors:
            print(f"ERROR: {error}")
        return 1

    metadata = probe_audio_metadata(input_path)
    print(
        f"Input: {input_path.name} | duration={metadata.duration_seconds or 0:.1f}s | "
        f"output_dir={output_dir}"
    )

    common = dict(
        input_path=input_path,
        output_dir=output_dir,
        beam_size=args.beam_size,
        vad_filter=not args.no_vad_filter,
        word_timestamps=not args.no_word_timestamps,
    )
    variants = [
        ("condition-prev-off", False),
        ("condition-prev-on", True),
    ]

    for suffix, condition_on_previous_text in variants:
        request = TranscriptionRequest(
            **common,
            condition_on_previous_text=condition_on_previous_text,
        )
        request.validate()
        output_path = output_dir / f"{input_path.stem}.{suffix}.raw.txt"
        print(
            "Running variant: "
            f"beam_size={request.beam_size}, vad_filter={request.vad_filter}, "
            f"word_timestamps={request.word_timestamps}, "
            f"condition_on_previous_text={request.condition_on_previous_text}"
        )
        _run_once(request, output_path)

    print("Done. Compare the two RAW outputs for repetition, coherence, and segment quality.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

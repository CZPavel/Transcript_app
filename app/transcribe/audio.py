from __future__ import annotations

import errno
import math
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from itertools import chain
from pathlib import Path


AUDIO_EXTENSIONS = (
    ".mp3", ".m4a", ".wav", ".aac", ".flac", ".ogg", ".opus", ".wma",
    ".aiff", ".aif", ".m4b", ".amr", ".3gp", ".caf", ".ac3", ".mp2",
)
VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".webm", ".avi", ".mpeg", ".mpg", ".m4v")
DIRECT_DEMUXERS = frozenset({
    "mp3", "mov", "wav", "aac", "flac", "ogg", "asf", "aiff", "amr", "caf",
    "ac3", "matroska", "avi", "mpeg", "mpegts", "eac3", "au", "ape", "wv",
})
WAV_DATA_LIMIT = 2**32 - 4096
DISK_RESERVE = 1024 * 1024


class AudioInputError(ValueError):
    """The selected local file cannot be used as audio."""


@dataclass(slots=True)
class AudioMetadata:
    duration_seconds: float | None
    channels: int | None = None
    sample_rate_hz: int | None = None
    container: str = ""
    codec: str = ""
    stream_index: int | None = None
    stream_count: int = 0
    layout: str = ""
    conversion_reason: str = ""

    def describe(self) -> str:
        stream = self.stream_index if self.stream_index is not None else "unknown"
        duration = f"{self.duration_seconds:.3f}s" if self.duration_seconds is not None else "unknown"
        return (
            f"container={self.container or 'unknown'} | codec={self.codec or 'unknown'} | "
            f"stream index={stream} ({self.stream_count} audio) | "
            f"rate={self.sample_rate_hz or 'unknown'} Hz | channels={self.channels or 'unknown'} | "
            f"duration={duration}"
        )


@dataclass(slots=True, frozen=True)
class AudioConversion:
    sample_rate_hz: int
    layout: str
    channels: int
    duration_seconds: float
    elapsed_seconds: float


def audio_runtime_info() -> dict:
    import av

    return {
        "backend": "PyAV / FFmpeg",
        "pyav_version": av.__version__,
        "ffmpeg_version": getattr(av, "ffmpeg_version_info", "unknown"),
        "ffmpeg_libraries": {name: ".".join(map(str, version)) for name, version in av.library_versions.items()},
    }


def validate_local_audio_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.stat().st_size == 0:
        raise AudioInputError(f"Input file is empty: {path.name}")


def _reject_external_input(*_args):
    raise AudioInputError("Audio input must be a self-contained local media file.")


@contextmanager
def open_local_media(path: Path) -> Iterator:
    import av

    validate_local_audio_file(path)
    try:
        # The primary input comes from Python I/O. Demuxers cannot open secondary files or network URLs.
        with path.open("rb") as source, av.open(
            source, io_open=_reject_external_input, metadata_errors="ignore"
        ) as container:
            yield container
    except (av.error.DecoderNotFoundError, av.error.PatchWelcomeError) as exc:
        raise AudioInputError(f"Unsupported audio codec in {path.name}: {exc}") from exc
    except av.error.InvalidDataError as exc:
        raise AudioInputError(f"Invalid or damaged media file {path.name}: {exc}") from exc
    except av.error.FFmpegError as exc:
        if exc.errno == errno.ENOSPC:
            raise AudioInputError("Not enough disk space for audio conversion.") from exc
        raise AudioInputError(f"Could not decode audio in {path.name}: {exc}") from exc


def _selected_stream(container):
    streams = container.streams.audio
    if not streams:
        raise AudioInputError("The input file has no audio stream.")
    return next((stream for stream in streams if stream.disposition & type(stream.disposition).default), streams[0])


def _first_frame(frames):
    frame = next(frames, None)
    if frame is None or frame.samples <= 0 or frame.sample_rate <= 0:
        raise AudioInputError("The selected audio stream contains no decodable audio frames.")
    return frame


def _media_origin(container, stream) -> Fraction | None:
    if container.streams.video and container.start_time is not None:
        return Fraction(container.start_time, 1_000_000)
    if stream.start_time is not None and stream.time_base is not None:
        return Fraction(stream.start_time * stream.time_base)
    return None


def _frame_time(frame) -> Fraction | None:
    if frame.pts is not None and frame.time_base is not None:
        return Fraction(frame.pts * frame.time_base)
    return None


def _canonical_layout(frame) -> str:
    channels = len(frame.layout.channels)
    if channels == 1:
        return "mono"
    if channels == 2:
        return "stereo"
    if any(channel.name == "NONE" for channel in frame.layout.channels):
        return "stereo"
    return frame.layout.name


def probe_audio(path: Path) -> AudioMetadata:
    import av

    with open_local_media(path) as container:
        stream = _selected_stream(container)
        frames = container.decode(stream)
        try:
            frame = _first_frame(frames)
            duration = None
            if stream.duration is not None and stream.time_base is not None:
                duration = float(stream.duration * stream.time_base)
            elif container.duration is not None:
                duration = float(container.duration) / av.time_base

            format_names = container.format.name.split(",")
            first_time = _frame_time(frame)
            origin = _media_origin(container, stream)
            delay = max(0.0, float(first_time - origin)) if first_time is not None and origin is not None else 0.0
            if container.streams.video and delay > 0.02 and stream.duration is not None and duration is not None:
                duration += delay
            reasons = []
            if stream.index != container.streams.audio[0].index:
                reasons.append("default audio stream differs from the first audio stream")
            if not DIRECT_DEMUXERS.intersection(format_names):
                reasons.append("use an isolated PCM input for this demuxer")
            if container.streams.video and delay > 0.02:
                reasons.append("preserve the audio start offset in the video timeline")
            if len(frame.layout.channels) > 2 and _canonical_layout(frame) != frame.layout.name:
                reasons.append("provide a compatible PCM channel layout")
            return AudioMetadata(
                duration_seconds=duration,
                channels=len(frame.layout.channels),
                sample_rate_hz=frame.sample_rate,
                container=container.format.name,
                codec=stream.codec_context.name,
                stream_index=stream.index,
                stream_count=len(container.streams.audio),
                layout=frame.layout.name,
                conversion_reason="; ".join(reasons),
            )
        finally:
            frames.close()


def _check_wav_space(path: Path, data_bytes: int) -> None:
    if data_bytes > WAV_DATA_LIMIT:
        raise AudioInputError("Audio conversion would exceed the 4 GiB PCM WAV limit. Split the source into shorter files.")
    if shutil.disk_usage(path.parent).free < data_bytes + DISK_RESERVE:
        raise AudioInputError("Not enough disk space for audio conversion.")


def convert_audio_to_wav(
    source: Path,
    target: Path,
    metadata: AudioMetadata,
    *,
    stop_callback: Callable[[], None],
    progress_callback: Callable[[float], None],
) -> AudioConversion:
    import av

    started = time.monotonic()
    partial = target.with_suffix(".wav.partial")
    try:
        with open_local_media(source) as container:
            stream = next(s for s in container.streams.audio if s.index == metadata.stream_index)
            frames = container.decode(stream)
            first = _first_frame(frames)
            rate = first.sample_rate
            layout = _canonical_layout(first)
            channels = len(av.AudioLayout(layout).channels)
            frame_bytes = 2 * channels
            estimated_bytes = math.ceil((metadata.duration_seconds or 0) * rate) * frame_bytes
            _check_wav_space(partial, estimated_bytes)
            origin = _media_origin(container, stream)
            first_time = _frame_time(first)
            if origin is None or (not container.streams.video and first_time is not None and first_time < origin):
                origin = first_time
            written = 0
            last_check = 0
            last_progress = started

            with av.open(str(partial), "w", format="wav") as dest:
                out = dest.add_stream("pcm_s16le", rate=rate)
                out.layout = layout

                def write_frame(frame) -> None:
                    nonlocal written, last_check
                    stop_callback()
                    proposed = written + frame.samples
                    if proposed * frame_bytes > WAV_DATA_LIMIT:
                        raise AudioInputError("Audio conversion exceeded the 4 GiB PCM WAV limit. Split the source.")
                    if proposed - last_check >= rate:
                        _check_wav_space(partial, (proposed - written) * frame_bytes)
                        last_check = proposed
                    frame.sample_rate = rate
                    frame.pts = written
                    frame.time_base = Fraction(1, rate)
                    for packet in out.encode(frame):
                        dest.mux(packet)
                    written = proposed

                resampler = None
                input_format = None
                for frame in chain((first,), frames):
                    stop_callback()
                    current_format = (frame.format.name, frame.layout.name, frame.sample_rate)
                    if current_format != input_format:
                        if resampler is not None:
                            for result in resampler.resample(None):
                                write_frame(result)
                        resampler = av.AudioResampler(format="s16", layout=layout, rate=rate)
                        input_format = current_format
                    timestamp = _frame_time(frame)
                    if origin is None and timestamp is not None:
                        origin = timestamp - Fraction(written, rate)
                    if timestamp is not None and origin is not None:
                        expected = round((timestamp - origin) * rate)
                        # Allow codec buffering and coarse container time bases without accumulating jitter.
                        if expected - written > rate // 50:
                            for result in resampler.resample(None):
                                write_frame(result)
                            resampler = av.AudioResampler(format="s16", layout=layout, rate=rate)
                            while written < expected:
                                samples = min(rate, expected - written)
                                silence = av.AudioFrame(format="s16", layout=layout, samples=samples)
                                silence.planes[0].update(bytes(silence.planes[0].buffer_size))
                                write_frame(silence)
                    frame.pts = None
                    for result in resampler.resample(frame):
                        write_frame(result)
                    now = time.monotonic()
                    if now - last_progress >= 0.25:
                        progress_callback(written / rate)
                        last_progress = now

                for result in resampler.resample(None):
                    write_frame(result)
                for packet in out.encode(None):
                    dest.mux(packet)
            stop_callback()
            partial.replace(target)
            progress_callback(written / rate)
            return AudioConversion(rate, layout, channels, written / rate, time.monotonic() - started)
    finally:
        partial.unlink(missing_ok=True)

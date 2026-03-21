from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(slots=True)
class AudioMetadata:
    duration_seconds: float | None
    channels: int | None = None
    sample_rate_hz: int | None = None


def probe_audio_metadata(path: Path) -> AudioMetadata:
    try:
        import av  # type: ignore
    except Exception:
        return AudioMetadata(duration_seconds=None)

    container = av.open(str(path))
    try:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        duration_seconds: float | None = None
        if container.duration is not None:
            duration_seconds = float(container.duration) / float(av.time_base)
        elif stream is not None and stream.duration is not None and stream.time_base is not None:
            duration_seconds = float(stream.duration * stream.time_base)
        channels = getattr(stream.codec_context, "channels", None) if stream is not None else None
        sample_rate = getattr(stream.codec_context, "sample_rate", None) if stream is not None else None
        return AudioMetadata(
            duration_seconds=duration_seconds,
            channels=channels,
            sample_rate_hz=sample_rate,
        )
    finally:
        container.close()

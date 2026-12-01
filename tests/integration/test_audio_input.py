from __future__ import annotations

import hashlib
import threading
import tracemalloc
import wave
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
import pytest
from faster_whisper.audio import decode_audio

from app.transcribe import audio
from app.transcribe.audio import AudioInputError, convert_audio_to_wav, probe_audio
from app.transcribe.formatting import publish_transcript
from app.transcribe.gui_worker import probe_audio_in_subprocess


def _tone(rate: int, frequency: int, channels: int, *, seconds: float = 0.4) -> np.ndarray:
    values = np.arange(round(seconds * rate))
    signal = np.sin(values * (2 * np.pi * frequency / rate)) * 0.5
    return np.repeat(signal.astype("float32")[None, :], channels, axis=0)


def _encode_tone(stream, rate: int, frequency: int = 480, channels: int = 1):
    frame = av.AudioFrame.from_ndarray(
        _tone(rate, frequency, channels), format="fltp", layout=stream.layout.name
    )
    frame.sample_rate = rate
    frame.pts = 0
    return [*stream.encode(frame), *stream.encode(None)]


@pytest.mark.parametrize(
    ("name", "muxer", "encoder", "demuxer", "decoder", "rate", "channels"),
    [
        ("SCHŮZKA.MP3", "mp3", "libmp3lame", "mp3", "mp3float", 44100, 1),
        ("Technická porada.m4a", "ipod", "aac", "m4a", "aac", 32000, 1),
        ("lossless.m4a", "ipod", "alac", "m4a", "alac", 44100, 2),
        ("RIFF.wav", "wav", "pcm_s16le", "wav", "pcm_s16le", 48000, 2),
        ("lossless.flac", "flac", "flac", "flac", "flac", 32000, 1),
        ("raw.aac", "adts", "aac", "aac", "aac", 44100, 1),
        ("audio.ogg", "ogg", "libvorbis", "ogg", "vorbis", 44100, 2),
        ("audio.ogg", "ogg", "libopus", "ogg", "opus", 48000, 2),
        ("audio.opus", "opus", "libopus", "ogg", "opus", 48000, 1),
        ("audio.wma", "asf", "wmav2", "asf", "wmav2", 44100, 1),
        ("jiná přípona.xyz", "ipod", "aac", "m4a", "aac", 32000, 1),
    ],
)
def test_media_content_and_engine_decode(tmp_path, name, muxer, encoder, demuxer, decoder, rate, channels):
    try:
        av.Codec(encoder, "w")
    except av.codec.codec.UnknownCodecError:
        pytest.skip(f"Fixture encoder {encoder} is unavailable in this PyAV build")

    path = tmp_path / name
    with av.open(str(path), "w", format=muxer) as container:
        stream = container.add_stream(encoder, rate=rate)
        stream.layout = "mono" if channels == 1 else "stereo"
        if encoder == "wmav2":
            stream.bit_rate = 64000
        for packet in _encode_tone(stream, rate, channels=channels):
            container.mux(packet)

    metadata = probe_audio(path)
    assert demuxer in metadata.container.split(",")
    assert metadata.codec == decoder
    assert (metadata.sample_rate_hz, metadata.channels, metadata.stream_count) == (rate, channels, 1)
    assert metadata.duration_seconds == pytest.approx(0.4, abs=0.15)
    assert not metadata.conversion_reason
    # Exercise the actual faster-whisper PCM decoding path over the entire input.
    decoded = decode_audio(str(path))
    assert len(decoded) / 16000 == pytest.approx(0.4, abs=0.12)
    assert np.abs(decoded).max() > 0.2


def _video_with_audio(path: Path, *, include_audio: bool = True, audio_offset: int = 0) -> None:
    with av.open(str(path), "w", format="mp4") as container:
        video = container.add_stream("mpeg4", rate=25)
        video.width = video.height = 32
        video.pix_fmt = "yuv420p"
        sound = container.add_stream("aac", rate=48000) if include_audio else None
        if sound is not None:
            sound.layout = "mono"
        for i in range(25):
            picture = av.VideoFrame.from_ndarray(np.zeros((32, 32, 3), dtype="uint8"), format="rgb24")
            picture.pts = i
            container.mux(video.encode(picture))
        container.mux(video.encode(None))
        if sound is not None:
            frame = av.AudioFrame.from_ndarray(_tone(48000, 750, 1), format="fltp", layout="mono")
            frame.sample_rate = 48000
            frame.pts = audio_offset
            frame.time_base = Fraction(1, 48000)
            container.mux(sound.encode(frame))
            container.mux(sound.encode(None))


def test_video_audio_and_delay(tmp_path):
    path = tmp_path / "source.mp4"
    _video_with_audio(path)
    metadata = probe_audio(path)
    assert metadata.stream_index == 1 and metadata.codec == "aac"
    assert np.abs(decode_audio(str(path))).max() > 0.2

    delayed = tmp_path / "delayed.mp4"
    _video_with_audio(delayed, audio_offset=24000)
    metadata = probe_audio(delayed)
    assert "start offset" in metadata.conversion_reason
    target = tmp_path / "converted.wav"
    conversion = convert_audio_to_wav(delayed, target, metadata, stop_callback=lambda: None, progress_callback=lambda _: None)
    assert conversion.duration_seconds == pytest.approx(0.9, abs=0.05)
    with wave.open(str(target), "rb") as wav:
        payload = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
        assert not payload[:20000].any()
        assert np.abs(payload[25000:]).max() > 5000


def test_invalid_inputs(tmp_path):
    path = tmp_path / "missing.m4a"
    with pytest.raises(FileNotFoundError, match="not found"):
        probe_audio(path)
    path.touch()
    with pytest.raises(AudioInputError, match="empty"):
        probe_audio(path)
    path.write_bytes(b"this is not a media container")
    with pytest.raises(AudioInputError, match="Invalid or damaged"):
        probe_audio(path)
    silent_video = tmp_path / "video.mp4"
    _video_with_audio(silent_video, include_audio=False)
    with pytest.raises(AudioInputError, match="no audio stream"):
        probe_audio(silent_video)


@pytest.fixture
def multitrack(tmp_path):
    path = tmp_path / "source.mkv"
    with av.open(str(path), "w", format="matroska") as container:
        first = container.add_stream("pcm_s16le", rate=32000)
        second = container.add_stream("pcm_s16le", rate=32000)
        first.layout = second.layout = "stereo"
        first.disposition = 0
        second.disposition = av.stream.Disposition.default.value
        container.mux(_encode_tone(first, 32000, 480, 2))
        container.mux(_encode_tone(second, 32000, 1200, 2))
    return path


def test_stream_selection_and_wav_integrity(multitrack, tmp_path):
    before = hashlib.sha256(multitrack.read_bytes()).digest()
    metadata = probe_audio(multitrack)
    assert (metadata.stream_index, metadata.stream_count) == (1, 2)
    assert "default audio stream" in metadata.conversion_reason
    target = tmp_path / "source-audio.wav"
    progress = []
    result = convert_audio_to_wav(multitrack, target, metadata, stop_callback=lambda: None, progress_callback=progress.append)
    assert (result.sample_rate_hz, result.channels, result.layout) == (32000, 2, "stereo")
    assert result.duration_seconds == pytest.approx(0.4, abs=0.001)
    assert progress[-1] == result.duration_seconds
    with wave.open(str(target), "rb") as wav:
        assert wav.getsampwidth() == 2
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")[::2]
    peak = np.argmax(np.abs(np.fft.rfft(samples))) * 32000 / len(samples)
    assert peak == pytest.approx(1200)
    assert hashlib.sha256(multitrack.read_bytes()).digest() == before
    assert not list(tmp_path.glob("*.partial"))


def test_conversion_cancel_and_limits(multitrack, tmp_path, monkeypatch):
    metadata = probe_audio(multitrack)
    target = tmp_path / "source-audio.wav"
    calls = 0

    def stop():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise InterruptedError("cancel")

    with pytest.raises(InterruptedError, match="cancel"):
        convert_audio_to_wav(multitrack, target, metadata, stop_callback=stop, progress_callback=lambda _: None)
    assert not target.exists() and not list(tmp_path.glob("*.partial"))

    with monkeypatch.context() as patch:
        patch.setattr(audio.shutil, "disk_usage", lambda _: type("Usage", (), {"free": 1})())
        with pytest.raises(AudioInputError, match="Not enough disk space"):
            convert_audio_to_wav(multitrack, target, metadata, stop_callback=lambda: None, progress_callback=lambda _: None)
    monkeypatch.setattr(audio, "WAV_DATA_LIMIT", 4)
    with pytest.raises(AudioInputError, match="4 GiB"):
        convert_audio_to_wav(multitrack, target, metadata, stop_callback=lambda: None, progress_callback=lambda _: None)
    assert not target.exists() and not list(tmp_path.glob("*.partial"))


def test_long_conversion_uses_bounded_python_memory(tmp_path):
    path = tmp_path / "long.wav"
    duration = 180
    rate = 48000
    with wave.open(str(path), "wb") as wav:
        wav.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        second = b"\0" * (rate * 4)
        for _ in range(duration):
            wav.writeframesraw(second)
    target = tmp_path / "converted.wav"
    metadata = probe_audio(path)
    tracemalloc.start()
    try:
        result = convert_audio_to_wav(path, target, metadata, stop_callback=lambda: None, progress_callback=lambda _: None)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert result.duration_seconds == duration
    assert target.stat().st_size > 32_000_000
    assert peak < 4_000_000


@pytest.mark.parametrize("mode", ["single_raw", "quad_compare"])
def test_concurrent_publication_preserves_same_stem_outputs(tmp_path, mode):
    start = threading.Barrier(2)

    def publish(source_suffix):
        start.wait(timeout=5)
        return publish_transcript(
            Path(f"meeting.{source_suffix}"), tmp_path, mode, tmp_path / f".{source_suffix}.partial",
            [source_suffix], lambda: None,
        )

    with ThreadPoolExecutor(max_workers=2) as pool:
        paths = list(pool.map(publish, ("mp3", "m4a")))
    assert len(set(paths)) == 2
    assert {path.read_text() for path in paths} == {"mp3", "m4a"}
    assert not list(tmp_path.glob("*.partial"))


def test_gui_probe_reports_local_manifest_and_worker_crash(tmp_path, monkeypatch):
    segment = tmp_path / "segment.mp3"
    with av.open(str(segment), "w") as container:
        stream = container.add_stream("libmp3lame", rate=44100)
        stream.layout = "mono"
        container.mux(_encode_tone(stream, 44100))
    manifest = tmp_path / "audio.m3u8"
    manifest.write_text(
        "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n"
        "#EXTINF:0.4,\nsegment.mp3\n#EXT-X-ENDLIST\n", encoding="utf-8"
    )
    assert probe_audio_in_subprocess(segment).container == "mp3"
    with pytest.raises(AudioInputError, match="self-contained local"):
        probe_audio_in_subprocess(manifest)

    def simulate_native_exit(*args, **kwargs):
        return type("Exit", (), {"returncode": 0xC0000005})()

    monkeypatch.setattr("app.transcribe.gui_worker.subprocess.run", simulate_native_exit)
    with pytest.raises(AudioInputError, match="stopped before checking"):
        probe_audio_in_subprocess(segment)

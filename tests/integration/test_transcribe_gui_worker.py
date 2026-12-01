from __future__ import annotations

import queue
import sys
from pathlib import Path

from app.transcribe.gui_worker import GuiTranscriptionWorker, build_worker_subprocess_command
from app.transcribe.types import TranscriptionRequest


def test_build_worker_subprocess_command_uses_same_exe_in_frozen_mode(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "TranscriptGpuApp.exe"))
    command = build_worker_subprocess_command(tmp_path / "job.json")

    assert command[0].endswith("TranscriptGpuApp.exe")
    assert command[1:] == ["--worker-helper", "--request-json", str(tmp_path / "job.json")]


def test_gui_worker_forwards_completed_event(tmp_path: Path, monkeypatch) -> None:
    input_path = tmp_path / "meeting.mp3"
    input_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    q: queue.Queue = queue.Queue()

    script = r"""
import sys
from pathlib import Path
from app.transcribe.formatting import build_output_path
from app.transcribe.ipc import load_request_json, write_event_json_line
from app.transcribe.types import TranscriptionEvent, TranscriptionProgress

request = load_request_json(Path(sys.argv[1]))
output_path = build_output_path(request.input_path, request.output_dir)
output_path.write_text('[0.0-1.0] Ahoj\n', encoding='utf-8')
write_event_json_line(sys.stdout, TranscriptionEvent(
    kind='progress',
    progress=TranscriptionProgress(
        phase='loading-model',
        phase_label='Loading model',
        message='Loading...',
        indeterminate=True,
    ),
))
write_event_json_line(sys.stdout, TranscriptionEvent(
    kind='completed',
    message='OK',
    output_path=output_path,
    progress=TranscriptionProgress(
        phase='completed',
        phase_label='Completed',
        message='OK',
        processed_seconds=1.0,
        audio_duration=1.0,
        eta_seconds=0.0,
        segment_count=1,
        gpu_mode='cuda/float16',
        model_state='Loaded',
        preprocess_state='Disabled',
        indeterminate=False,
    ),
))
"""

    monkeypatch.setattr(
        "app.transcribe.gui_worker.build_worker_subprocess_command",
        lambda path: [sys.executable, "-c", script, str(path)],
    )

    worker = GuiTranscriptionWorker(
        request=TranscriptionRequest(input_path=input_path, output_dir=out_dir),
        output_queue=q,
    )
    worker.start()
    worker.join(timeout=5.0)

    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break

    assert any(evt.kind == "completed" for evt in events)
    assert (out_dir / "meeting.transcript.raw.large-v3-gpu.txt").exists()


def test_gui_worker_handles_unicode_transport_payload(tmp_path: Path, monkeypatch) -> None:
    input_path = tmp_path / "Schůzka lock‑in.mp3"
    input_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    q: queue.Queue = queue.Queue()

    script = r"""
import io
import sys
from pathlib import Path
from app.transcribe.ipc import load_request_json, write_event_json_line
from app.transcribe.types import TranscriptionEvent

request = load_request_json(Path(sys.argv[1]))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='cp1250', errors='strict', line_buffering=True)
write_event_json_line(sys.stdout, TranscriptionEvent(
    kind='log',
    message=f'Unicode OK: {request.input_path.name}',
))
"""

    monkeypatch.setattr(
        "app.transcribe.gui_worker.build_worker_subprocess_command",
        lambda path: [sys.executable, "-c", script, str(path)],
    )

    worker = GuiTranscriptionWorker(
        request=TranscriptionRequest(input_path=input_path, output_dir=out_dir),
        output_queue=q,
    )
    worker.start()
    worker.join(timeout=5.0)

    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break

    assert any(evt.kind == "log" and "Unicode OK" in evt.message for evt in events)


def test_gui_worker_recovers_output_after_helper_exit(tmp_path: Path, monkeypatch) -> None:
    input_path = tmp_path / "meeting.mp3"
    input_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    q: queue.Queue = queue.Queue()

    script = r"""
import sys
from pathlib import Path
from app.transcribe.formatting import build_output_path
from app.transcribe.ipc import load_request_json, write_event_json_line
from app.transcribe.types import TranscriptionEvent, TranscriptionProgress

request = load_request_json(Path(sys.argv[1]))
output_path = build_output_path(request.input_path, request.output_dir)
output_path.write_text('[0.0-1.0] recovered\n', encoding='utf-8')
(Path(sys.argv[1]).parent / 'published.txt').write_text(str(output_path), encoding='utf-8')
write_event_json_line(sys.stdout, TranscriptionEvent(
    kind='progress',
    progress=TranscriptionProgress(
        phase='writing-output',
        phase_label='Writing output',
        message='Writing...',
        processed_seconds=1.0,
        audio_duration=1.0,
        segment_count=1,
        gpu_mode='cuda/float16',
        model_state='Loaded',
        preprocess_state='Enhanced',
        indeterminate=True,
    ),
))
print('native crash simulation', file=sys.stderr, flush=True)
raise SystemExit(1)
"""

    monkeypatch.setattr(
        "app.transcribe.gui_worker.build_worker_subprocess_command",
        lambda path: [sys.executable, "-c", script, str(path)],
    )

    worker = GuiTranscriptionWorker(
        request=TranscriptionRequest(
            input_path=input_path,
            output_dir=out_dir,
            preprocess_enabled=True,
            preprocess_profile="speech_enhance",
        ),
        output_queue=q,
    )
    worker.start()
    worker.join(timeout=5.0)

    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break

    assert any(evt.kind == "completed" for evt in events)
    assert any(evt.kind == "log" and "recovered" in evt.message.lower() for evt in events)
    assert (out_dir / "meeting.transcript.raw.large-v3-gpu.txt").read_text(encoding="utf-8").strip() == (
        "[0.0-1.0] recovered"
    )


def test_gui_worker_avoids_duplicate_completed_when_helper_crashes_after_completed(
    tmp_path: Path, monkeypatch
) -> None:
    input_path = tmp_path / "meeting.mp3"
    input_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    q: queue.Queue = queue.Queue()

    script = r"""
import sys
from pathlib import Path
from app.transcribe.formatting import build_output_path
from app.transcribe.ipc import load_request_json, write_event_json_line
from app.transcribe.types import TranscriptionEvent, TranscriptionProgress

request = load_request_json(Path(sys.argv[1]))
output_path = build_output_path(request.input_path, request.output_dir)
output_path.write_text('[0.0-1.0] final\n', encoding='utf-8')
write_event_json_line(sys.stdout, TranscriptionEvent(
    kind='completed',
    message='OK',
    output_path=output_path,
    progress=TranscriptionProgress(
        phase='completed',
        phase_label='Completed',
        message='OK',
        processed_seconds=1.0,
        audio_duration=1.0,
        eta_seconds=0.0,
        segment_count=1,
        gpu_mode='cuda/float16',
        model_state='Loaded',
        preprocess_state='Enhanced',
        indeterminate=False,
    ),
))
raise SystemExit(1)
"""

    monkeypatch.setattr(
        "app.transcribe.gui_worker.build_worker_subprocess_command",
        lambda path: [sys.executable, "-c", script, str(path)],
    )

    worker = GuiTranscriptionWorker(
        request=TranscriptionRequest(
            input_path=input_path,
            output_dir=out_dir,
            preprocess_enabled=True,
            preprocess_profile="speech_enhance",
        ),
        output_queue=q,
    )
    worker.start()
    worker.join(timeout=5.0)

    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break

    completed_events = [evt for evt in events if evt.kind == "completed"]
    assert len(completed_events) == 1
    assert any(evt.kind == "log" and "after completion" in evt.message.lower() for evt in events)


def test_gui_worker_reports_hard_failure_without_output(tmp_path: Path, monkeypatch) -> None:
    input_path = tmp_path / "meeting.mp3"
    input_path.write_bytes(b"fake")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    q: queue.Queue = queue.Queue()

    script = r"""
import sys
print('helper exploded before output', file=sys.stderr, flush=True)
raise SystemExit(1)
"""

    monkeypatch.setattr(
        "app.transcribe.gui_worker.build_worker_subprocess_command",
        lambda path: [sys.executable, "-c", script, str(path)],
    )

    worker = GuiTranscriptionWorker(
        request=TranscriptionRequest(input_path=input_path, output_dir=out_dir),
        output_queue=q,
    )
    worker.start()
    worker.join(timeout=5.0)

    events = []
    while True:
        try:
            events.append(q.get_nowait())
        except queue.Empty:
            break

    assert any(evt.kind == "error" and "helper exploded" in evt.message for evt in events)

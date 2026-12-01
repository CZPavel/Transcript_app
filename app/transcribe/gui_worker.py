from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from .audio import AudioInputError, AudioMetadata, validate_local_audio_file
from .debug_utils import append_debug_log, build_python_subprocess_env
from .ipc import dump_request_json, parse_event_json_line
from .preprocessing import cleanup_job_temp_dir, create_job_temp_dir
from .types import RUN_MODE_QUAD_COMPARE, RUN_MODE_TRIPLE_COMPARE, TranscriptionEvent, TranscriptionProgress, TranscriptionRequest


def build_worker_subprocess_command(request_json_path: Path) -> list[str]:
    argv = [sys.executable]
    if getattr(sys, "frozen", False):
        argv.extend(["--worker-helper", "--request-json", str(request_json_path)])
    else:
        argv.extend(["-m", "app.transcribe_main", "--worker-helper", "--request-json", str(request_json_path)])
    return argv


def probe_audio_in_subprocess(path: Path) -> AudioMetadata:
    validate_local_audio_file(path)
    with tempfile.TemporaryDirectory(prefix="transcribe-audio-probe-") as temp_dir:
        report = Path(temp_dir) / "probe.json"
        cmd = [sys.executable]
        if not getattr(sys, "frozen", False):
            cmd.extend(("-m", "app.transcribe_main"))
        cmd.extend(("--audio-probe", str(path.resolve()), "--output-json", str(report)))
        try:
            result = subprocess.run(
                cmd, capture_output=True, timeout=30, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
        except subprocess.TimeoutExpired as exc:
            raise AudioInputError("Audio decoder timed out while checking the input file.") from exc
        if not report.is_file():
            raise AudioInputError(f"Audio decoder stopped before checking the file (exit code {result.returncode}).")
        payload = json.loads(report.read_text(encoding="utf-8"))
        if not payload.get("ok"):
            raise AudioInputError(payload["error"])
        return AudioMetadata(**payload["metadata"])


class GuiTranscriptionWorker(threading.Thread):
    def __init__(self, *, request: TranscriptionRequest, output_queue: queue.Queue) -> None:
        super().__init__(daemon=True)
        self.request = request
        self.output_queue = output_queue
        self._stop_event = threading.Event()
        self._proc: subprocess.Popen[str] | None = None
        self._terminal_event: TranscriptionEvent | None = None

    def stop(self) -> None:
        self._stop_event.set()

    def _emit(self, event: TranscriptionEvent) -> None:
        if event.kind in {"completed", "cancelled", "error"}:
            self._terminal_event = event
        else:
            self.output_queue.put_nowait(event)

    def _emit_log(self, message: str) -> None:
        self._emit(TranscriptionEvent(kind="log", message=message))

    def _recover_completed_output(
        self,
        *,
        output_path: Path,
        run_started: float,
        last_progress: TranscriptionProgress | None,
        returncode: int,
        stderr_text: str,
    ) -> bool:
        if not output_path.exists():
            return False
        try:
            stat = output_path.stat()
        except OSError:
            return False
        if stat.st_size <= 0 or stat.st_mtime < run_started:
            return False

        artifact_label = (
            "Quad Compare Markdown"
            if self.request.run_mode in {RUN_MODE_QUAD_COMPARE, RUN_MODE_TRIPLE_COMPARE}
            else "RAW transcript"
        )
        warning = f"Transcript helper exited unexpectedly after writing output; recovered final {artifact_label}."
        if stderr_text:
            self._emit_log(f"WARNING: {warning} stderr={stderr_text}")
        else:
            self._emit_log(f"WARNING: {warning} returncode={returncode}")

        progress = last_progress or TranscriptionProgress(
            phase="completed",
            phase_label="Completed",
            message="Transcription completed with recovered output.",
            indeterminate=False,
        )
        progress = TranscriptionProgress(
            phase="completed",
            phase_label="Completed",
            message="Transcription completed with recovered output.",
            processed_seconds=progress.processed_seconds,
            audio_duration=progress.audio_duration,
            eta_seconds=0.0,
            elapsed_phase_seconds=progress.elapsed_phase_seconds,
            segment_count=progress.segment_count,
            gpu_mode=progress.gpu_mode,
            model_state=progress.model_state or "Recovered",
            preprocess_state=progress.preprocess_state,
            indeterminate=False,
            warning_text=progress.warning_text,
            error_text="",
        )
        self._emit(
            TranscriptionEvent(
                kind="completed",
                message=f"{artifact_label} created successfully (recovered after helper exit).",
                output_path=output_path,
                progress=progress,
            )
        )
        return True

    def run(self) -> None:
        job_dir: Path | None = None
        stop_requested_at: float | None = None
        stdout_queue: queue.Queue[str] = queue.Queue()
        stderr_queue: queue.Queue[str] = queue.Queue()
        last_progress: TranscriptionProgress | None = None
        saw_terminal = False
        saw_completed = False
        run_started = time.time()

        def _reader(pipe, target: queue.Queue[str]) -> None:
            if pipe is None:
                return
            try:
                for line in iter(pipe.readline, ""):
                    if not line:
                        break
                    target.put(line.rstrip("\r\n"))
            finally:
                pipe.close()

        try:
            self.request.validate()
            job_dir = create_job_temp_dir(prefix="transcribe-job-")
            request_json_path = job_dir / "request.json"
            dump_request_json(request_json_path, self.request)

            cmd = build_worker_subprocess_command(request_json_path)
            cmd.append("--gui-job")
            repo_root = str(Path(__file__).resolve().parents[2])
            env = build_python_subprocess_env(os.environ, pythonpath_prepend=repo_root)
            self._emit_log("Starting isolated transcript helper process...")
            self._emit_log(f"Run ID: {self.request.run_id or '-'}")
            if self.request.debug_log_path:
                self._emit_log(f"Run log: {self.request.debug_log_path}")
            self._proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            append_debug_log(
                self.request.debug_log_path,
                f"GUI worker started helper PID={self._proc.pid}",
                run_id=self.request.run_id,
                source="gui-worker",
            )
            self._emit_log(f"Helper PID: {self._proc.pid}")
            stdout_thread = threading.Thread(target=_reader, args=(self._proc.stdout, stdout_queue), daemon=True)
            stderr_thread = threading.Thread(target=_reader, args=(self._proc.stderr, stderr_queue), daemon=True)
            stdout_thread.start()
            stderr_thread.start()

            while True:
                while True:
                    try:
                        line = stdout_queue.get_nowait()
                    except queue.Empty:
                        break
                    if not line.strip():
                        continue
                    event = parse_event_json_line(line)
                    if event.progress is not None:
                        last_progress = event.progress
                    if event.kind in {"completed", "cancelled", "error"}:
                        saw_terminal = True
                    if event.kind == "completed":
                        saw_completed = True
                    self._emit(event)

                if self._stop_event.is_set():
                    proc = self._proc
                    if stop_requested_at is None:
                        (job_dir / "cancel").touch()
                        stop_requested_at = time.monotonic()
                    elif proc is not None and proc.poll() is None and time.monotonic() - stop_requested_at > 5.0:
                        proc.terminate()

                proc = self._proc
                if proc is not None and proc.poll() is not None and not stdout_thread.is_alive() and stdout_queue.empty():
                    break
                time.sleep(0.05)

            stdout_thread.join(timeout=1.0)
            stderr_thread.join(timeout=1.0)

            stderr_lines: list[str] = []
            while True:
                try:
                    stderr_lines.append(stderr_queue.get_nowait())
                except queue.Empty:
                    break
            stderr_text = " | ".join(line for line in stderr_lines if line.strip())

            proc = self._proc
            returncode = proc.returncode if proc is not None else 1
            append_debug_log(
                self.request.debug_log_path,
                f"GUI worker observed helper exit returncode={returncode}",
                run_id=self.request.run_id,
                source="gui-worker",
            )
            if self._stop_event.is_set():
                if not saw_terminal:
                    self._emit(TranscriptionEvent(kind="cancelled", message="Transcription cancelled by user."))
                return
            if returncode == 0:
                if not saw_terminal:
                    self._emit(
                        TranscriptionEvent(
                            kind="error",
                            message="Transcript helper exited without a terminal event.",
                            progress=last_progress,
                        )
                    )
                return
            if saw_completed:
                self._emit_log(
                    f"WARNING: Transcript helper exited after completion (returncode={returncode}); GUI kept the finished output."
                )
                return
            published = job_dir / "published.txt"
            if published.is_file() and self._recover_completed_output(
                output_path=Path(published.read_text(encoding="utf-8")),
                run_started=run_started,
                last_progress=last_progress,
                returncode=returncode,
                stderr_text=stderr_text,
            ):
                saw_completed = True
                return
            if saw_terminal:
                return
            self._emit(
                TranscriptionEvent(
                    kind="error",
                    message=stderr_text or f"Transcript helper failed with exit code {returncode}.",
                    progress=last_progress,
                )
            )
        except Exception as exc:
            self._emit(
                TranscriptionEvent(
                    kind="error",
                    message=str(exc),
                    progress=last_progress,
                )
            )
        finally:
            proc = self._proc
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    append_debug_log(
                        self.request.debug_log_path,
                        f"Helper PID={proc.pid} did not terminate in time; killing process.",
                        run_id=self.request.run_id,
                        source="gui-worker",
                    )
                    proc.kill()
                    try:
                        proc.wait(timeout=1.0)
                    except subprocess.TimeoutExpired:
                        pass
            self._proc = None
            if job_dir is not None:
                try:
                    (self.request.output_dir / f".{job_dir.name}.partial").unlink(missing_ok=True)
                except OSError:
                    pass
                if saw_completed and self.request.preprocess_keep_temp and (job_dir / "audio").is_dir():
                    for name in ("request.json", "cancel", "published.txt"):
                        try:
                            (job_dir / name).unlink(missing_ok=True)
                        except OSError:
                            pass
                else:
                    cleanup_job_temp_dir(job_dir)
            if self._terminal_event is not None:
                self.output_queue.put_nowait(self._terminal_event)

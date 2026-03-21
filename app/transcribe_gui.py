from __future__ import annotations

import queue
import threading
import tkinter as tk
import traceback
from datetime import datetime
from pathlib import Path
import tempfile
from tkinter import filedialog, messagebox, scrolledtext, ttk
import uuid

from app.transcribe.audio import probe_audio_metadata
from app.transcribe.debug_utils import summarize_error_for_ui
from app.transcribe.env import inspect_runtime_environment
from app.transcribe.formatting import build_output_path, format_bytes_human, format_human_duration
from app.transcribe.gui_worker import GuiTranscriptionWorker
from app.transcribe.types import EnvironmentCheck, TranscriptionEvent, TranscriptionRequest


class TranscriptGpuApp(tk.Tk):
    def __init__(self, *, startup_check: bool = True) -> None:
        super().__init__()
        self.title("MP3 GPU Transcript (Whisper large-v3)")
        self.geometry("1080x820")
        self.minsize(960, 720)

        self.event_queue: queue.Queue = queue.Queue()
        self.worker: GuiTranscriptionWorker | None = None
        self._startup_check = startup_check
        self._startup_check_running = False
        self._last_environment: EnvironmentCheck | None = None
        self._progress_indeterminate = False
        self._session_log_path = Path(tempfile.gettempdir()) / f"transcribe-gui-{datetime.now():%Y%m%d-%H%M%S}.log"
        self._current_run_log_path: Path | None = None

        self._init_vars()
        self._build_layout()
        self._set_fixed_profile_info()
        self._set_status("Ready.")
        self.report_callback_exception = self._report_callback_exception
        self._append_log(f"Session log: {self._session_log_path}")

        self.after(100, self._poll_events)
        if self._startup_check:
            self.after(150, self._kickoff_startup_check)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _init_vars(self) -> None:
        self.var_input = tk.StringVar(value="")
        self.var_output_dir = tk.StringVar(value="")
        self.var_status = tk.StringVar(value="")
        self.var_profile = tk.StringVar(value="")
        self.var_input_name = tk.StringVar(value="-")
        self.var_input_size = tk.StringVar(value="-")
        self.var_input_duration = tk.StringVar(value="-")
        self.var_input_audio = tk.StringVar(value="-")
        self.var_environment = tk.StringVar(value="Not checked yet.")
        self.var_gpu = tk.StringVar(value="GPU: waiting for environment check")
        self.var_eta = tk.StringVar(value="ETA: -")
        self.var_progress = tk.StringVar(value="Progress: 0.0s / -")
        self.var_output_file = tk.StringVar(value="-")
        self.var_run_id = tk.StringVar(value="-")
        self.var_run_log = tk.StringVar(value="-")
        self.var_last_error = tk.StringVar(value="-")
        self.var_spacer = tk.StringVar(value="")
        self.var_segments = tk.StringVar(value="Segments: 0")
        self.var_runtime_mode = tk.StringVar(value="Mode: cuda/float16")
        self.var_phase = tk.StringVar(value="Phase: idle")
        self.var_model_state = tk.StringVar(value="Model: not loaded")
        self.var_preprocess_state = tk.StringVar(value="Preprocess: disabled")
        self.var_elapsed = tk.StringVar(value="Phase elapsed: 00:00")
        self.var_speech_enhance = tk.BooleanVar(value=False)
        self.var_keep_temp = tk.BooleanVar(value=False)

    def _build_layout(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill=tk.BOTH, expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(4, weight=1)

        frm_job = ttk.LabelFrame(root, text="Transcript job", padding=10)
        frm_job.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        frm_job.columnconfigure(1, weight=1)

        ttk.Label(frm_job, text="MP3 file").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.ent_input = ttk.Entry(frm_job, textvariable=self.var_input)
        self.ent_input.grid(row=0, column=1, sticky="ew", padx=4, pady=4)
        self.btn_browse_input = ttk.Button(frm_job, text="Browse...", command=self._browse_input)
        self.btn_browse_input.grid(row=0, column=2, sticky="w", padx=4, pady=4)

        ttk.Label(frm_job, text="Output folder").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        self.ent_output = ttk.Entry(frm_job, textvariable=self.var_output_dir)
        self.ent_output.grid(row=1, column=1, sticky="ew", padx=4, pady=4)
        self.btn_browse_output = ttk.Button(frm_job, text="Browse...", command=self._browse_output_dir)
        self.btn_browse_output.grid(row=1, column=2, sticky="w", padx=4, pady=4)

        frm_options = ttk.LabelFrame(root, text="Options", padding=10)
        frm_options.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        frm_options.columnconfigure(1, weight=1)
        self.chk_speech = ttk.Checkbutton(
            frm_options,
            text="Speech enhancement (better for noisy / distant speech)",
            variable=self.var_speech_enhance,
        )
        self.chk_speech.grid(row=0, column=0, columnspan=2, sticky="w", padx=4, pady=2)
        ttk.Label(
            frm_options,
            text="Uses highpass -> arnndn -> speechnorm; may slightly change clean audio.",
            foreground="#555",
        ).grid(row=1, column=0, columnspan=2, sticky="w", padx=24, pady=(0, 4))
        self.chk_keep_temp = ttk.Checkbutton(
            frm_options,
            text="Keep temp enhanced WAV (debug)",
            variable=self.var_keep_temp,
        )
        self.chk_keep_temp.grid(row=2, column=0, columnspan=2, sticky="w", padx=4, pady=2)

        frm_info = ttk.LabelFrame(root, text="Input + runtime info", padding=10)
        frm_info.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        for idx in range(4):
            frm_info.columnconfigure(idx, weight=1)

        info_rows = [
            ("File", self.var_input_name, "Size", self.var_input_size),
            ("Duration", self.var_input_duration, "Audio", self.var_input_audio),
            ("Profile", self.var_profile, "GPU", self.var_gpu),
            ("Environment", self.var_environment, "Output", self.var_output_file),
            ("Run ID", self.var_run_id, "Run log", self.var_run_log),
            ("Phase", self.var_phase, "Elapsed", self.var_elapsed),
            ("Model", self.var_model_state, "Preprocess", self.var_preprocess_state),
            ("Last error", self.var_last_error, "Mode", self.var_runtime_mode),
            ("Progress", self.var_progress, "ETA", self.var_eta),
            ("Segments", self.var_segments, "", self.var_spacer),
        ]
        for row_idx, (l1, v1, l2, v2) in enumerate(info_rows):
            ttk.Label(frm_info, text=l1).grid(row=row_idx, column=0, sticky="w", padx=4, pady=2)
            ttk.Label(frm_info, textvariable=v1).grid(row=row_idx, column=1, sticky="w", padx=4, pady=2)
            if l2:
                ttk.Label(frm_info, text=l2).grid(row=row_idx, column=2, sticky="w", padx=4, pady=2)
                ttk.Label(frm_info, textvariable=v2).grid(row=row_idx, column=3, sticky="w", padx=4, pady=2)

        frm_runtime = ttk.LabelFrame(root, text="Control", padding=10)
        frm_runtime.grid(row=3, column=0, sticky="ew", pady=(0, 8))
        frm_runtime.columnconfigure(3, weight=1)
        self.btn_start = ttk.Button(frm_runtime, text="Start", command=self._start)
        self.btn_start.grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.btn_stop = ttk.Button(frm_runtime, text="Stop", command=self._stop, state=tk.DISABLED)
        self.btn_stop.grid(row=0, column=1, sticky="w", padx=4, pady=4)
        self.btn_recheck = ttk.Button(frm_runtime, text="Re-check GPU env", command=self._kickoff_startup_check)
        self.btn_recheck.grid(row=0, column=2, sticky="w", padx=4, pady=4)
        self.progress = ttk.Progressbar(frm_runtime, orient=tk.HORIZONTAL, mode="determinate", maximum=100.0)
        self.progress.grid(row=0, column=3, sticky="ew", padx=6, pady=4)

        frm_logs = ttk.LabelFrame(root, text="Logs / debug", padding=10)
        frm_logs.grid(row=4, column=0, sticky="nsew")
        frm_logs.rowconfigure(0, weight=1)
        frm_logs.columnconfigure(0, weight=1)
        self.txt_logs = scrolledtext.ScrolledText(frm_logs, wrap=tk.WORD, height=20, font=("Consolas", 10))
        self.txt_logs.grid(row=0, column=0, sticky="nsew")
        self.txt_logs.configure(state=tk.DISABLED)

        status = ttk.Frame(root)
        status.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        ttk.Label(status, text="Status:").pack(side=tk.LEFT)
        ttk.Label(status, textvariable=self.var_status).pack(side=tk.LEFT, padx=6)

    def _set_fixed_profile_info(self) -> None:
        self.var_profile.set("Whisper large-v3 / faster-whisper / language=cs")
        self.var_runtime_mode.set("Mode: cuda/float16 (fallback int8_float16)")

    def _set_status(self, text: str) -> None:
        self.var_status.set(text)

    def _append_log(self, text: str) -> None:
        try:
            with self._session_log_path.open("a", encoding="utf-8-sig") as fh:
                fh.write(text.rstrip() + "\n")
        except OSError:
            pass
        if self._current_run_log_path is not None:
            try:
                with self._current_run_log_path.open("a", encoding="utf-8-sig") as fh:
                    fh.write(text.rstrip() + "\n")
            except OSError:
                pass
        self.txt_logs.configure(state=tk.NORMAL)
        self.txt_logs.insert(tk.END, text.rstrip() + "\n")
        self.txt_logs.see(tk.END)
        self.txt_logs.configure(state=tk.DISABLED)

    def _report_callback_exception(self, exc, val, tb) -> None:
        details = "".join(traceback.format_exception(exc, val, tb))
        self._append_log("UNHANDLED TK ERROR:")
        self._append_log(details)
        messagebox.showerror("Application error", f"{val}\n\nLog: {self._session_log_path}")

    def _browse_input(self) -> None:
        path = filedialog.askopenfilename(
            title="Select MP3 file",
            filetypes=[("MP3 files", "*.mp3"), ("All files", "*.*")],
        )
        if not path:
            return
        self.var_input.set(path)
        if not self.var_output_dir.get().strip():
            self.var_output_dir.set(str(Path(path).resolve().parent))
        self._refresh_input_metadata()

    def _browse_output_dir(self) -> None:
        path = filedialog.askdirectory(title="Select output directory")
        if path:
            self.var_output_dir.set(path)
            self._refresh_output_target()

    def _refresh_input_metadata(self) -> None:
        raw = self.var_input.get().strip()
        if not raw:
            self.var_input_name.set("-")
            self.var_input_size.set("-")
            self.var_input_duration.set("-")
            self.var_input_audio.set("-")
            self.var_output_file.set("-")
            return
        path = Path(raw)
        if not path.exists():
            self.var_input_name.set(path.name)
            self.var_input_size.set("missing")
            self.var_input_duration.set("unknown")
            self.var_input_audio.set("unknown")
            self.var_output_file.set("-")
            return

        stat = path.stat()
        self.var_input_name.set(path.name)
        self.var_input_size.set(format_bytes_human(stat.st_size))

        metadata = probe_audio_metadata(path)
        self.var_input_duration.set(format_human_duration(metadata.duration_seconds))
        audio_bits: list[str] = []
        if metadata.channels is not None:
            audio_bits.append(f"{metadata.channels}ch")
        if metadata.sample_rate_hz is not None:
            audio_bits.append(f"{metadata.sample_rate_hz}Hz")
        self.var_input_audio.set(" / ".join(audio_bits) if audio_bits else "unknown")
        self._refresh_output_target()

    def _refresh_output_target(self) -> None:
        input_raw = self.var_input.get().strip()
        output_raw = self.var_output_dir.get().strip()
        if not input_raw or not output_raw:
            self.var_output_file.set("-")
            return
        self.var_output_file.set(str(build_output_path(Path(input_raw), Path(output_raw))))

    def _kickoff_startup_check(self) -> None:
        if self._startup_check_running or self.worker is not None:
            return
        self._startup_check_running = True
        self._append_log("Running startup GPU environment check...")
        self._set_status("Checking GPU environment...")
        thread = threading.Thread(target=self._run_startup_check, daemon=True)
        thread.start()

    def _run_startup_check(self) -> None:
        try:
            env = inspect_runtime_environment()
            self.event_queue.put_nowait(TranscriptionEvent(kind="environment", environment=env))
        except Exception as exc:
            self.event_queue.put_nowait(TranscriptionEvent(kind="error", message=str(exc)))
        finally:
            self.event_queue.put_nowait(TranscriptionEvent(kind="startup-check-finished"))

    def _build_request(self) -> TranscriptionRequest:
        request = TranscriptionRequest(
            input_path=Path(self.var_input.get().strip()).resolve(),
            output_dir=Path(self.var_output_dir.get().strip()).resolve(),
            preprocess_enabled=bool(self.var_speech_enhance.get()),
            preprocess_profile="speech_enhance" if self.var_speech_enhance.get() else "off",
            preprocess_keep_temp=bool(self.var_keep_temp.get()),
        )
        request.validate()
        return request

    def _set_controls_running(self, running: bool) -> None:
        readonly_state = tk.DISABLED if running else tk.NORMAL
        self.ent_input.configure(state=readonly_state)
        self.ent_output.configure(state=readonly_state)
        self.btn_browse_input.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.btn_browse_output.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.btn_recheck.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.chk_speech.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.chk_keep_temp.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.btn_start.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.btn_stop.configure(state=tk.NORMAL if running else tk.DISABLED)

    def _set_progress_indeterminate(self, enabled: bool) -> None:
        if enabled == self._progress_indeterminate:
            return
        if enabled:
            self.progress.stop()
            self.progress.configure(mode="indeterminate")
            self.progress.start(12)
        else:
            self.progress.stop()
            self.progress.configure(mode="determinate", maximum=100.0)
        self._progress_indeterminate = enabled

    def _start(self) -> None:
        if self.worker is not None:
            self._set_status("A transcription job is already running.")
            return
        try:
            request = self._build_request()
        except Exception as exc:
            messagebox.showerror("Invalid input", str(exc))
            self._set_status("Validation failed.")
            return
        self.txt_logs.configure(state=tk.NORMAL)
        self.txt_logs.delete("1.0", tk.END)
        self.txt_logs.configure(state=tk.DISABLED)
        self.progress["value"] = 0.0
        self.var_segments.set("Segments: 0")
        self.var_eta.set("ETA: -")
        self.var_progress.set("Progress: 0.0s / -")
        self.var_phase.set("Phase: validating")
        self.var_model_state.set("Model: waiting to load")
        self.var_preprocess_state.set(
            "Preprocess: pending" if request.preprocess_enabled else "Preprocess: disabled"
        )
        self.var_elapsed.set("Phase elapsed: 00:00")
        self.var_runtime_mode.set("Mode: cuda/float16 (fallback int8_float16)")
        self.var_last_error.set("-")
        self._refresh_output_target()
        run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
        run_log_path = Path(tempfile.gettempdir()) / f"transcribe-run-{run_id}.log"
        request.run_id = run_id
        request.debug_log_path = str(run_log_path)
        self._current_run_log_path = run_log_path
        self.var_run_id.set(run_id)
        self.var_run_log.set(str(run_log_path))
        self._append_log(f"Starting transcription for: {request.input_path}")
        self._append_log(f"Output path: {build_output_path(request.input_path, request.output_dir)}")
        if request.preprocess_enabled:
            self._append_log("Speech enhancement enabled.")
        else:
            self._append_log("Speech enhancement disabled.")
        self._set_controls_running(True)
        self._set_progress_indeterminate(True)
        self._set_status("Working...")
        self.worker = GuiTranscriptionWorker(request=request, output_queue=self.event_queue)
        self.worker.start()

    def _stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self._set_status("Stopping transcription...")
            self._append_log("Stop requested by user.")

    def _handle_environment(self, env: EnvironmentCheck) -> None:
        self._last_environment = env
        status = "READY" if env.ready else "NOT READY"
        gpu = env.gpu_name or "NVIDIA GPU not detected"
        driver = f" driver={env.gpu_driver}" if env.gpu_driver else ""
        self.var_environment.set(f"{status} | Python {env.python_version}")
        self.var_gpu.set(f"{gpu}{driver}")
        self._append_log(f"Environment status: {status}")
        if env.visible_dlls:
            self._append_log(f"Visible CUDA DLLs: {', '.join(Path(p).name for p in env.visible_dlls)}")
        for warning in env.warnings:
            self._append_log(f"WARNING: {warning}")
        for error in env.errors:
            self._append_log(f"ERROR: {error}")
        if env.ready:
            self._set_status("GPU environment ready.")
        else:
            self._set_status("GPU environment not ready.")

    def _handle_progress(self, event: TranscriptionEvent) -> None:
        progress = event.progress
        if progress is None:
            return
        self.var_phase.set(f"Phase: {progress.phase_label or progress.phase}")
        self.var_model_state.set(f"Model: {progress.model_state or 'n/a'}")
        self.var_preprocess_state.set(f"Preprocess: {progress.preprocess_state or 'n/a'}")
        self.var_elapsed.set(f"Phase elapsed: {format_human_duration(progress.elapsed_phase_seconds)}")
        self._set_progress_indeterminate(bool(progress.indeterminate))
        if progress.audio_duration:
            pct = min(100.0, (progress.processed_seconds / progress.audio_duration) * 100.0)
            if not progress.indeterminate:
                self.progress["value"] = pct
            self.var_progress.set(
                f"Progress: {progress.processed_seconds:.1f}s / {progress.audio_duration:.1f}s"
            )
        else:
            self.var_progress.set(f"Progress: {progress.processed_seconds:.1f}s / -")
        if progress.eta_seconds is not None and not progress.indeterminate:
            self.var_eta.set(f"ETA: {format_human_duration(progress.eta_seconds)}")
        else:
            self.var_eta.set("ETA: -")
        self.var_segments.set(f"Segments: {progress.segment_count}")
        if progress.gpu_mode:
            self.var_runtime_mode.set(f"Mode: {progress.gpu_mode}")
        if progress.warning_text:
            self._append_log(f"WARNING: {progress.warning_text}")
        if progress.error_text:
            self._append_log(f"ERROR: {progress.error_text}")
        if progress.message:
            self._set_status(progress.message)

    def _poll_events(self) -> None:
        while True:
            try:
                event = self.event_queue.get_nowait()
            except queue.Empty:
                break
            self._dispatch_event(event)
        self.after(120, self._poll_events)

    def _dispatch_event(self, event: TranscriptionEvent) -> None:
        if event.kind == "log":
            self._append_log(event.message)
            return
        if event.kind == "progress":
            self._handle_progress(event)
            return
        if event.kind == "environment":
            if event.environment is not None:
                self._handle_environment(event.environment)
            return
        if event.kind == "startup-check-finished":
            self._startup_check_running = False
            return
        if event.kind == "completed":
            if event.progress:
                self._handle_progress(event)
            self._append_log(event.message or "Completed.")
            if event.output_path is not None:
                self.var_output_file.set(str(event.output_path))
            self._set_status("Transcription completed.")
            self._set_progress_indeterminate(False)
            self.progress["value"] = 100.0
            self.var_last_error.set("-")
            self._finalize_job_state()
            return
        if event.kind == "cancelled":
            self._append_log(event.message)
            self._set_status("Transcription cancelled.")
            self._set_progress_indeterminate(False)
            self.progress["value"] = 0.0
            self._finalize_job_state()
            return
        if event.kind == "error":
            if event.progress:
                self._handle_progress(event)
            self._append_log(f"ERROR: {event.message}")
            self.var_last_error.set(summarize_error_for_ui(event.message))
            self._set_status("Transcription failed.")
            self._set_progress_indeterminate(False)
            self._finalize_job_state()
            messagebox.showerror("Transcription failed", event.message)
            return

    def _finalize_job_state(self) -> None:
        if self.worker is not None:
            self.worker.join(timeout=0.1)
        self.worker = None
        self._current_run_log_path = None
        self._set_controls_running(False)

    def _on_close(self) -> None:
        if self.worker is not None:
            self.worker.stop()
            self.worker.join(timeout=1.5)
        self.destroy()


def run_gui() -> None:
    app = TranscriptGpuApp()
    app.mainloop()

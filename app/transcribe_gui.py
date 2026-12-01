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

from app.transcribe.audio import AUDIO_EXTENSIONS, VIDEO_EXTENSIONS
from app.transcribe.debug_utils import summarize_error_for_ui
from app.transcribe.env import (
    build_ai_not_ready_user_message,
    build_environment_report_lines,
    build_not_ready_user_message,
    inspect_runtime_environment,
)
from app.transcribe.formatting import build_primary_output_path, format_bytes_human, format_human_duration
from app.transcribe.gui_worker import GuiTranscriptionWorker, probe_audio_in_subprocess
from app.transcribe.release_info import PORTABLE_RELEASE_VERSION
from app.transcribe.types import (
    DEFAULT_BEAM_SIZE,
    DEFAULT_CONDITION_ON_PREVIOUS_TEXT,
    DEFAULT_LANGUAGE_STRATEGY,
    DEFAULT_VAD_FILTER,
    DEFAULT_WORD_TIMESTAMPS,
    EnvironmentCheck,
    LANGUAGE_STRATEGY_FORCE_CS,
    LANGUAGE_STRATEGY_FORCE_EN,
    LANGUAGE_STRATEGY_MIXED,
    PREPROCESS_PROFILE_OFF,
    PREPROCESS_PROFILE_SPEECH_ENHANCE,
    RUN_MODE_QUAD_COMPARE,
    RUN_MODE_SINGLE_RAW,
    RUN_MODE_TRIPLE_COMPARE,
    TranscriptionEvent,
    TranscriptionRequest,
    language_strategy_label,
)

GUI_MODE_RAW = "raw"
GUI_MODE_ENHANCED = "enhanced"
GUI_MODE_QUAD_COMPARE = "quad_compare"
GUI_LANGUAGE_FORCE_CS = "Force CS"
GUI_LANGUAGE_FORCE_EN = "Force EN"
GUI_LANGUAGE_MIXED = "Mixed"


class TranscriptGpuApp(tk.Tk):
    def __init__(self, *, startup_check: bool = True) -> None:
        super().__init__()
        self.title(f"Transcript GPU App {PORTABLE_RELEASE_VERSION} (Whisper large-v3)")
        self.geometry("1280x760")
        self.minsize(1080, 700)

        self.event_queue: queue.Queue = queue.Queue()
        self._metadata_queue: queue.Queue = queue.Queue()
        self._metadata_generation = 0
        self._metadata_refresh_after: str | None = None
        self.worker: GuiTranscriptionWorker | None = None
        self._startup_check = startup_check
        self._startup_check_running = False
        self._last_environment: EnvironmentCheck | None = None
        self._progress_indeterminate = False
        self._session_log_path = Path(tempfile.gettempdir()) / f"transcribe-gui-{datetime.now():%Y%m%d-%H%M%S}.log"
        self._current_run_log_path: Path | None = None

        self._init_vars()
        self._bind_profile_refresh()
        self._build_layout()
        self.var_input.trace_add("write", self._schedule_input_metadata_refresh)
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
        self.var_input_container = tk.StringVar(value="-")
        self.var_input_codec = tk.StringVar(value="-")
        self.var_input_stream = tk.StringVar(value="-")
        self.var_input_status = tk.StringVar(value="-")
        self.var_environment = tk.StringVar(value="Not checked yet.")
        self.var_gpu = tk.StringVar(value="GPU: waiting for environment check")
        self.var_eta = tk.StringVar(value="ETA: -")
        self.var_progress = tk.StringVar(value="Progress: 0.0s / -")
        self.var_output_file = tk.StringVar(value="-")
        self.var_run_id = tk.StringVar(value="-")
        self.var_run_log = tk.StringVar(value="-")
        self.var_last_error = tk.StringVar(value="-")
        self.var_language_runtime = tk.StringVar(value="Force CS / detected: -")
        self.var_spacer = tk.StringVar(value="")
        self.var_segments = tk.StringVar(value="Segments: 0")
        self.var_runtime_mode = tk.StringVar(value="Mode: cuda/float16")
        self.var_phase = tk.StringVar(value="Phase: idle")
        self.var_model_state = tk.StringVar(value="Model: not loaded")
        self.var_preprocess_state = tk.StringVar(value="Preprocess: disabled")
        self.var_elapsed = tk.StringVar(value="Phase elapsed: 00:00")
        self.var_processing_mode = tk.StringVar(value=GUI_MODE_RAW)
        self.var_keep_temp = tk.BooleanVar(value=False)
        self.var_show_advanced = tk.BooleanVar(value=False)
        self.var_language_strategy = tk.StringVar(value=language_strategy_label(DEFAULT_LANGUAGE_STRATEGY))
        self.var_beam_size = tk.StringVar(value=str(DEFAULT_BEAM_SIZE))
        self.var_vad_filter = tk.BooleanVar(value=DEFAULT_VAD_FILTER)
        self.var_word_timestamps = tk.BooleanVar(value=DEFAULT_WORD_TIMESTAMPS)
        self.var_condition_prev_text = tk.BooleanVar(value=DEFAULT_CONDITION_ON_PREVIOUS_TEXT)
        self.var_mode_description = tk.StringVar(value="")
        self.var_add_ai_enhance = tk.BooleanVar(value=False)

    def _build_layout(self) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill=tk.BOTH, expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(4, weight=1)

        frm_job = ttk.LabelFrame(root, text="Transcript job", padding=10)
        frm_job.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        frm_job.columnconfigure(1, weight=1)

        ttk.Label(frm_job, text="Audio / video file").grid(row=0, column=0, sticky="w", padx=4, pady=4)
        self.ent_input = ttk.Entry(frm_job, textvariable=self.var_input)
        self.ent_input.grid(row=0, column=1, sticky="ew", padx=4, pady=4)
        self.btn_browse_input = ttk.Button(frm_job, text="Browse...", command=self._browse_input)
        self.btn_browse_input.grid(row=0, column=2, sticky="w", padx=4, pady=4)

        ttk.Label(frm_job, text="Output folder").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        self.ent_output = ttk.Entry(frm_job, textvariable=self.var_output_dir)
        self.ent_output.grid(row=1, column=1, sticky="ew", padx=4, pady=4)
        self.btn_browse_output = ttk.Button(frm_job, text="Browse...", command=self._browse_output_dir)
        self.btn_browse_output.grid(row=1, column=2, sticky="w", padx=4, pady=4)

        frm_config = ttk.Frame(root)
        frm_config.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        frm_config.columnconfigure(0, weight=1)
        frm_config.columnconfigure(1, weight=1)

        frm_mode = ttk.LabelFrame(frm_config, text="Processing mode", padding=10)
        frm_mode.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        frm_mode.columnconfigure(0, weight=1)
        self.rad_mode_raw = ttk.Radiobutton(
            frm_mode,
            text="Raw transcript",
            variable=self.var_processing_mode,
            value=GUI_MODE_RAW,
            command=self._update_processing_mode_ui,
        )
        self.rad_mode_raw.grid(row=0, column=0, sticky="w", padx=4, pady=2)
        self.rad_mode_enhanced = ttk.Radiobutton(
            frm_mode,
            text="Speech enhancement",
            variable=self.var_processing_mode,
            value=GUI_MODE_ENHANCED,
            command=self._update_processing_mode_ui,
        )
        self.rad_mode_enhanced.grid(row=0, column=1, sticky="w", padx=4, pady=2)
        self.rad_mode_quad = ttk.Radiobutton(
            frm_mode,
            text="Quad Compare",
            variable=self.var_processing_mode,
            value=GUI_MODE_QUAD_COMPARE,
            command=self._update_processing_mode_ui,
        )
        self.rad_mode_quad.grid(row=0, column=2, sticky="w", padx=4, pady=2)
        ttk.Label(
            frm_mode,
            textvariable=self.var_mode_description,
            foreground="#555",
            wraplength=500,
            justify=tk.LEFT,
        ).grid(row=1, column=0, columnspan=3, sticky="w", padx=4, pady=(2, 6))
        self.chk_keep_temp = ttk.Checkbutton(
            frm_mode,
            text="Keep temporary audio files (debug)",
            variable=self.var_keep_temp,
        )
        self.chk_add_ai_enhance = ttk.Checkbutton(
            frm_mode,
            text="Add AI Enhance (DeepFilterNet for UNIVERSAL and FAR_FIELD)",
            variable=self.var_add_ai_enhance,
            command=self._update_processing_mode_ui,
        )
        self.chk_add_ai_enhance.grid(row=2, column=0, columnspan=3, sticky="w", padx=4, pady=2)
        self.chk_keep_temp.grid(row=3, column=0, columnspan=3, sticky="w", padx=4, pady=2)

        frm_tuning = ttk.LabelFrame(frm_config, text="Transcript tuning", padding=10)
        frm_tuning.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        frm_tuning.columnconfigure(0, weight=1)
        frm_lang = ttk.Frame(frm_tuning)
        frm_lang.grid(row=0, column=0, sticky="ew", padx=4, pady=(0, 6))
        frm_lang.columnconfigure(1, weight=1)
        ttk.Label(frm_lang, text="Language strategy").grid(row=0, column=0, sticky="w", padx=(0, 6))
        self.cmb_language_strategy = ttk.Combobox(
            frm_lang,
            state="readonly",
            values=(GUI_LANGUAGE_FORCE_CS, GUI_LANGUAGE_FORCE_EN, GUI_LANGUAGE_MIXED),
            textvariable=self.var_language_strategy,
            width=16,
        )
        self.cmb_language_strategy.grid(row=0, column=1, sticky="w")
        self.chk_show_advanced = ttk.Checkbutton(
            frm_tuning,
            text="Show advanced transcript settings",
            variable=self.var_show_advanced,
            command=self._toggle_advanced_settings,
        )
        self.chk_show_advanced.grid(row=1, column=0, sticky="w", padx=4, pady=(0, 6))

        self.frm_advanced = ttk.Frame(frm_tuning)
        self.frm_advanced.grid(row=2, column=0, sticky="ew")
        for idx in range(4):
            self.frm_advanced.columnconfigure(idx, weight=1 if idx in {1, 2, 3} else 0)

        ttk.Label(self.frm_advanced, text="Beam size").grid(row=0, column=0, sticky="w", padx=4, pady=2)
        self.spn_beam_size = ttk.Spinbox(
            self.frm_advanced,
            from_=1,
            to=10,
            increment=1,
            textvariable=self.var_beam_size,
            width=6,
        )
        self.spn_beam_size.grid(row=0, column=1, sticky="w", padx=4, pady=2)
        self.chk_vad = ttk.Checkbutton(
            self.frm_advanced,
            text="VAD filter",
            variable=self.var_vad_filter,
        )
        self.chk_vad.grid(row=0, column=2, sticky="w", padx=4, pady=2)
        self.chk_word_timestamps = ttk.Checkbutton(
            self.frm_advanced,
            text="Word timestamps",
            variable=self.var_word_timestamps,
        )
        self.chk_word_timestamps.grid(row=0, column=3, sticky="w", padx=4, pady=2)

        self.chk_condition_prev = ttk.Checkbutton(
            self.frm_advanced,
            text="Condition on previous text",
            variable=self.var_condition_prev_text,
        )
        self.chk_condition_prev.grid(row=1, column=0, columnspan=2, sticky="w", padx=4, pady=2)
        ttk.Label(
            self.frm_advanced,
            text="Quality-first default: beam=7. Recommended OFF for previous-text conditioning on long Czech meetings.",
            foreground="#555",
        ).grid(row=1, column=2, columnspan=2, sticky="w", padx=4, pady=2)

        self._toggle_advanced_settings()
        self._update_processing_mode_ui()

        frm_info = ttk.LabelFrame(root, text="Input + runtime info", padding=10)
        frm_info.grid(row=2, column=0, sticky="ew", pady=(0, 8))
        for idx in range(4):
            frm_info.columnconfigure(idx, weight=1)

        info_rows = [
            ("File", self.var_input_name, "Size", self.var_input_size),
            ("Duration", self.var_input_duration, "Audio", self.var_input_audio),
            ("Container", self.var_input_container, "Audio codec", self.var_input_codec),
            ("Audio stream", self.var_input_stream, "Input status", self.var_input_status),
            ("Profile", self.var_profile, "GPU", self.var_gpu),
            ("Environment", self.var_environment, "Output", self.var_output_file),
            ("Run ID", self.var_run_id, "Run log", self.var_run_log),
            ("Phase", self.var_phase, "Elapsed", self.var_elapsed),
            ("Model", self.var_model_state, "Preprocess", self.var_preprocess_state),
            ("Last error", self.var_last_error, "Language", self.var_language_runtime),
            ("Progress", self.var_progress, "Mode", self.var_runtime_mode),
            ("Segments", self.var_segments, "ETA", self.var_eta),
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
        self.btn_start = ttk.Button(frm_runtime, text="Start", command=self._start, state=tk.DISABLED)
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

    def _bind_profile_refresh(self) -> None:
        for variable in (
            self.var_beam_size,
            self.var_vad_filter,
            self.var_word_timestamps,
            self.var_condition_prev_text,
            self.var_processing_mode,
            self.var_language_strategy,
            self.var_add_ai_enhance,
        ):
            variable.trace_add("write", lambda *_args: (self._set_fixed_profile_info(), self._refresh_output_target()))

    def _current_language_strategy(self) -> str:
        selection = self.var_language_strategy.get()
        if selection == GUI_LANGUAGE_FORCE_EN:
            return LANGUAGE_STRATEGY_FORCE_EN
        if selection == GUI_LANGUAGE_MIXED:
            return LANGUAGE_STRATEGY_MIXED
        return LANGUAGE_STRATEGY_FORCE_CS

    def _current_request_mode(self) -> tuple[str, bool, str]:
        mode = self.var_processing_mode.get()
        if mode == GUI_MODE_QUAD_COMPARE:
            return RUN_MODE_QUAD_COMPARE, False, PREPROCESS_PROFILE_OFF
        if mode == GUI_MODE_ENHANCED:
            return RUN_MODE_SINGLE_RAW, True, PREPROCESS_PROFILE_SPEECH_ENHANCE
        return RUN_MODE_SINGLE_RAW, False, PREPROCESS_PROFILE_OFF

    def _is_ai_compare_requested(self) -> bool:
        return self.var_processing_mode.get() == GUI_MODE_QUAD_COMPARE and bool(self.var_add_ai_enhance.get())

    def _set_fixed_profile_info(self) -> None:
        run_mode, preprocess_enabled, _preprocess_profile = self._current_request_mode()
        language_strategy = self._current_language_strategy()
        cond_text = "on" if self.var_condition_prev_text.get() else "off"
        vad_text = "on" if self.var_vad_filter.get() else "off"
        words_text = "on" if self.var_word_timestamps.get() else "off"
        is_quad = run_mode in {RUN_MODE_QUAD_COMPARE, RUN_MODE_TRIPLE_COMPARE}
        mode_label = "Quad Compare" if is_quad else (
            "Speech enhancement" if preprocess_enabled else "Raw transcript"
        )
        compare_bits = ""
        if is_quad:
            compare_bits = f" / branches={'6' if self._is_ai_compare_requested() else '4'}"
            if self._is_ai_compare_requested():
                compare_bits += " / AI=DeepFilterNet"
        self.var_profile.set(
            f"{mode_label}{compare_bits} / Whisper large-v3 / faster-whisper / lang={language_strategy_label(language_strategy)} / beam={self.var_beam_size.get()} / "
            f"vad={vad_text} / words={words_text} / prev_text={cond_text}"
        )
        if self.var_language_runtime.get().endswith("detected: -"):
            self.var_language_runtime.set(f"{language_strategy_label(language_strategy)} / detected: -")
        self.var_runtime_mode.set("Mode: cuda/float16 (fallback int8_float16)")

    def _toggle_advanced_settings(self) -> None:
        if self.var_show_advanced.get():
            self.frm_advanced.grid()
        else:
            self.frm_advanced.grid_remove()
        self._set_fixed_profile_info()

    def _update_processing_mode_ui(self) -> None:
        mode = self.var_processing_mode.get()
        if mode == GUI_MODE_QUAD_COMPARE:
            compare_branch_count = "6" if self._is_ai_compare_requested() else "4"
            self.var_mode_description.set(
                f"Runs {compare_branch_count} compare branches and produces one GPT-ready Markdown compare output. "
                "Enhanced is used as the primary anchor for chunk alignment. "
                "When Add AI Enhance is enabled, UNIVERSAL and FAR_FIELD are additionally processed through DeepFilterNet."
            )
            self.chk_add_ai_enhance.grid()
            self.chk_add_ai_enhance.configure(state=tk.NORMAL if self.worker is None else tk.DISABLED)
            self.chk_keep_temp.configure(state=tk.NORMAL if self.worker is None else tk.DISABLED)
        elif mode == GUI_MODE_ENHANCED:
            self.var_mode_description.set(
                "Single enhanced run using the existing speech enhancement profile before transcription."
            )
            self.chk_add_ai_enhance.grid_remove()
            self.chk_add_ai_enhance.configure(state=tk.DISABLED)
            self.chk_keep_temp.configure(state=tk.NORMAL if self.worker is None else tk.DISABLED)
        else:
            self.var_mode_description.set(
                "Single transcription from the source audio without preprocessing."
            )
            self.chk_add_ai_enhance.grid_remove()
            self.chk_add_ai_enhance.configure(state=tk.DISABLED)
            self.chk_keep_temp.configure(state=tk.NORMAL if self.worker is None else tk.DISABLED)
        self._set_fixed_profile_info()
        self._refresh_start_button_state()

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
            title="Select audio or video file",
            filetypes=[
                ("Audio and video files", " ".join(f"*{ext}" for ext in (*AUDIO_EXTENSIONS, *VIDEO_EXTENSIONS))),
                ("Audio files", " ".join(f"*{ext}" for ext in AUDIO_EXTENSIONS)),
                ("Video files", " ".join(f"*{ext}" for ext in VIDEO_EXTENSIONS)),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self.var_input.set(path)
        if not self.var_output_dir.get().strip():
            self.var_output_dir.set(str(Path(path).resolve().parent))
        self._refresh_output_target()

    def _browse_output_dir(self) -> None:
        path = filedialog.askdirectory(title="Select output directory")
        if path:
            self.var_output_dir.set(path)
            self._refresh_output_target()

    def _schedule_input_metadata_refresh(self, *_args: object) -> None:
        self._metadata_generation += 1
        if self._metadata_refresh_after is not None:
            self.after_cancel(self._metadata_refresh_after)
        self._metadata_refresh_after = self.after(350, self._refresh_input_metadata)

    def _refresh_input_metadata(self) -> None:
        self._metadata_refresh_after = None
        raw = self.var_input.get().strip()
        for variable in (
            self.var_input_duration,
            self.var_input_audio,
            self.var_input_container,
            self.var_input_codec,
            self.var_input_stream,
        ):
            variable.set("-")
        if not raw:
            self.var_input_name.set("-")
            self.var_input_size.set("-")
            self.var_input_duration.set("-")
            self.var_input_audio.set("-")
            self.var_input_status.set("-")
            self.var_output_file.set("-")
            return
        path = Path(raw)
        self.var_input_name.set(path.name)
        self.var_input_size.set("Checking...")
        self.var_input_status.set("Checking audio...")
        self._refresh_output_target()
        generation = self._metadata_generation

        def probe() -> None:
            try:
                metadata = probe_audio_in_subprocess(path)
                size = path.stat().st_size
                self._metadata_queue.put((generation, size, metadata, ""))
            except Exception as exc:
                self._metadata_queue.put((generation, None, None, str(exc)))

        threading.Thread(target=probe, daemon=True).start()

    def _poll_input_metadata(self) -> None:
        while True:
            try:
                generation, size, metadata, error = self._metadata_queue.get_nowait()
            except queue.Empty:
                return
            if generation != self._metadata_generation:
                continue
            if error:
                self.var_input_size.set("unknown")
                self.var_input_status.set(error)
                continue
            self.var_input_size.set(format_bytes_human(size))
            self.var_input_duration.set(format_human_duration(metadata.duration_seconds))
            audio_bits = []
            if metadata.channels is not None:
                audio_bits.append(f"{metadata.channels}ch")
            if metadata.sample_rate_hz is not None:
                audio_bits.append(f"{metadata.sample_rate_hz}Hz")
            self.var_input_audio.set(" / ".join(audio_bits) if audio_bits else "unknown")
            self.var_input_container.set(metadata.container or "unknown")
            self.var_input_codec.set(metadata.codec or "unknown")
            self.var_input_stream.set(f"index {metadata.stream_index} ({metadata.stream_count} audio streams)")
            self.var_input_status.set("Ready")

    def _refresh_output_target(self) -> None:
        input_raw = self.var_input.get().strip()
        output_raw = self.var_output_dir.get().strip()
        if not input_raw or not output_raw:
            self.var_output_file.set("-")
            return
        run_mode, _preprocess_enabled, _preprocess_profile = self._current_request_mode()
        self.var_output_file.set(str(build_primary_output_path(Path(input_raw), Path(output_raw), run_mode)))

    def _kickoff_startup_check(self) -> None:
        if self._startup_check_running or self.worker is not None:
            return
        self._startup_check_running = True
        self._refresh_start_button_state()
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
        try:
            beam_size = int(self.var_beam_size.get().strip())
        except ValueError as exc:
            raise ValueError("Beam size must be a whole number.") from exc
        run_mode, preprocess_enabled, preprocess_profile = self._current_request_mode()
        language_strategy = self._current_language_strategy()
        language_value = "cs"
        if language_strategy == LANGUAGE_STRATEGY_FORCE_EN:
            language_value = "en"
        elif language_strategy == LANGUAGE_STRATEGY_MIXED:
            language_value = ""
        request = TranscriptionRequest(
            input_path=Path(self.var_input.get().strip()).resolve(),
            output_dir=Path(self.var_output_dir.get().strip()).resolve(),
            run_mode=run_mode,
            language=language_value,
            language_strategy=language_strategy,
            beam_size=beam_size,
            vad_filter=bool(self.var_vad_filter.get()),
            word_timestamps=bool(self.var_word_timestamps.get()),
            condition_on_previous_text=bool(self.var_condition_prev_text.get()),
            add_ai_enhance=bool(self.var_add_ai_enhance.get()) if run_mode == RUN_MODE_QUAD_COMPARE else False,
            preprocess_enabled=preprocess_enabled,
            preprocess_profile=preprocess_profile,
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
        self.rad_mode_raw.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.rad_mode_enhanced.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.rad_mode_quad.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.chk_add_ai_enhance.configure(state=tk.DISABLED if running else tk.NORMAL)
        if running:
            self.chk_keep_temp.configure(state=tk.DISABLED)
        else:
            self._update_processing_mode_ui()
        self.chk_show_advanced.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.cmb_language_strategy.configure(state=tk.DISABLED if running else "readonly")
        self.spn_beam_size.configure(state="disabled" if running else "normal")
        self.chk_vad.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.chk_word_timestamps.configure(state=tk.DISABLED if running else tk.NORMAL)
        self.chk_condition_prev.configure(state=tk.DISABLED if running else tk.NORMAL)
        if running:
            self.btn_start.configure(state=tk.DISABLED)
        else:
            self._refresh_start_button_state()
        self.btn_stop.configure(state=tk.NORMAL if running else tk.DISABLED)

    def _refresh_start_button_state(self) -> None:
        if not hasattr(self, "btn_start"):
            return
        if self.worker is not None or self._startup_check_running:
            self.btn_start.configure(state=tk.DISABLED)
            return
        environment = self._last_environment
        if environment is None or not environment.ready:
            self.btn_start.configure(state=tk.DISABLED)
            return
        if self._is_ai_compare_requested() and not environment.ai_ready:
            self.btn_start.configure(state=tk.DISABLED)
            return
        self.btn_start.configure(state=tk.NORMAL)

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
        if self._last_environment is None:
            self._set_status("Run GPU environment check first.")
            messagebox.showerror(
                "GPU preflight required",
                "Transcript_app must complete the GPU environment check before starting.\n\n"
                "Click 'Re-check GPU env' and wait for a READY status.",
            )
            return
        if not self._last_environment.ready:
            self._set_status("GPU environment not ready.")
            self.var_last_error.set(summarize_error_for_ui("; ".join(self._last_environment.errors)))
            messagebox.showerror("GPU environment not ready", build_not_ready_user_message(self._last_environment))
            return
        try:
            request = self._build_request()
        except Exception as exc:
            messagebox.showerror("Invalid input", str(exc))
            self._set_status("Validation failed.")
            return
        if request.add_ai_enhance and not self._last_environment.ai_ready:
            self._set_status("AI enhancement runtime not ready.")
            self.var_last_error.set(summarize_error_for_ui("; ".join(self._last_environment.ai_errors)))
            messagebox.showerror("AI enhancement not ready", build_ai_not_ready_user_message(self._last_environment))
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
        if request.run_mode in {RUN_MODE_QUAD_COMPARE, RUN_MODE_TRIPLE_COMPARE}:
            self.var_preprocess_state.set("Preprocess: Quad Compare pending")
        else:
            self.var_preprocess_state.set(
                "Preprocess: pending" if request.preprocess_enabled else "Preprocess: disabled"
            )
        self.var_elapsed.set("Phase elapsed: 00:00")
        self.var_runtime_mode.set("Mode: cuda/float16 (fallback int8_float16)")
        self.var_last_error.set("-")
        self.var_language_runtime.set(f"{language_strategy_label(request.language_strategy)} / detected: -")
        self._set_fixed_profile_info()
        self._refresh_output_target()
        run_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
        run_log_path = Path(tempfile.gettempdir()) / f"transcribe-run-{run_id}.log"
        request.run_id = run_id
        request.debug_log_path = str(run_log_path)
        self._current_run_log_path = run_log_path
        self.var_run_id.set(run_id)
        self.var_run_log.set(str(run_log_path))
        self._append_log(f"Starting transcription for: {request.input_path}")
        self._append_log(
            f"Output path: {build_primary_output_path(request.input_path, request.output_dir, request.run_mode)}"
        )
        self._append_log(f"Run mode: {request.run_mode}")
        self._append_log(
            "Transcript settings: "
            f"beam_size={request.beam_size}, "
            f"vad_filter={request.vad_filter}, "
            f"word_timestamps={request.word_timestamps}, "
            f"condition_on_previous_text={request.condition_on_previous_text}"
        )
        self._append_log(
            f"Language strategy: {language_strategy_label(request.language_strategy)} "
            f"(runtime={request.effective_language() or 'auto'})"
        )
        if request.run_mode in {RUN_MODE_QUAD_COMPARE, RUN_MODE_TRIPLE_COMPARE}:
            self._append_log("Quad Compare enabled.")
            self._append_log(f"Add AI Enhance: {'enabled' if request.add_ai_enhance else 'disabled'}")
            self._append_log(f"Quad Compare branches: {'6' if request.add_ai_enhance else '4'}")
        elif request.preprocess_enabled:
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
        vram_text = f" | VRAM={env.gpu_memory_total_mb} MB" if env.gpu_memory_total_mb is not None else ""
        self.var_environment.set(
            f"{status} | Python {env.python_version} | model={env.model_source_kind or 'unknown'} | AI={'READY' if env.ai_ready else 'NOT READY'}"
        )
        self.var_gpu.set(f"{gpu}{driver}{vram_text}")
        self.var_last_error.set(summarize_error_for_ui("; ".join(env.errors)) if env.errors else "-")
        for line in build_environment_report_lines(env):
            if line.startswith("Errors:") or line.startswith("Warnings:"):
                continue
            self._append_log(line)
        for warning in env.warnings:
            self._append_log(f"WARNING: {warning}")
        for error in env.errors:
            self._append_log(f"ERROR: {error}")
        if env.ready:
            self._set_status("GPU environment ready.")
        else:
            self._set_status("GPU environment not ready.")
        self._refresh_start_button_state()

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
        self._poll_input_metadata()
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
            self._refresh_start_button_state()
            return
        if event.kind == "completed":
            if event.progress:
                self._handle_progress(event)
            self._append_log(event.message or "Completed.")
            if event.extra:
                detected_language = event.extra.get("detected_language", "").strip()
                strategy = event.extra.get("language_strategy", "").strip() or self.var_language_strategy.get()
                details = detected_language or "-"
                detected_languages = event.extra.get("detected_languages", "").strip()
                if detected_languages:
                    details = detected_languages
                self.var_language_runtime.set(f"{strategy} / detected: {details}")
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
        self._refresh_start_button_state()

    def _on_close(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            self.worker.stop()
            self.after(100, self._on_close)
            return
        self.destroy()


def run_gui() -> None:
    app = TranscriptGpuApp()
    app.mainloop()

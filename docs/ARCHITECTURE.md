# Architecture

## High-level flow

1. GUI collects input `.mp3`, output folder, and enhancement option.
2. GUI starts an isolated transcription helper subprocess.
3. Helper runs `TranscriptionWorker` and streams progress events back via JSON lines.
4. Optional preprocessing runs through a second isolated helper subprocess.
5. Transcription writes to a `.partial` file and atomically promotes to final output on success.
6. GUI updates status, progress, logs, and recovered-completion behavior.

## Main components

### GUI shell

- `app/transcribe_gui.py`
- handles operator workflow, status lines, progressbar, run log path, and user-facing errors

### Core transcription runtime

- `app/transcribe/worker.py`
- `app/transcribe/service.py`
- `app/transcribe/formatting.py`
- `app/transcribe/audio.py`

Responsibilities:

- validation
- environment check
- model loading
- transcription loop
- output formatting
- fallback from `float16` to `int8_float16`

### Helper IPC

- `app/transcribe/gui_worker.py`
- `app/transcribe/helper_cli.py`
- `app/transcribe/ipc.py`
- `app/transcribe/debug_utils.py`

Responsibilities:

- subprocess launch
- UTF-8-safe transport
- run IDs and debug logs
- recovered completion after helper exit
- hard-failure reporting when no valid output exists

### Preprocessing

- `app/transcribe/preprocessing.py`
- `app/transcribe/assets/std.rnnn`

Responsibilities:

- build enhancement plan
- run isolated enhancement helper
- keep preprocessing failures separated from GUI stability concerns

## Output contract

```text
<input_stem>.transcript.raw.large-v3-gpu.txt
```

Line format:

```text
[12.3-14.7] segment text here
```


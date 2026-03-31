# Architecture

## Product-level flow

The app is designed around a simple operator story:

1. choose one MP3
2. choose output folder
3. choose processing mode and language strategy
4. pass GPU preflight
5. run transcription or compare mode
6. optionally extend Quad Compare with DeepFilterNet-derived AI branches
7. collect either a RAW transcript or a GPT-ready compare Markdown

## High-level runtime flow

1. GUI collects input `.mp3`, output folder, processing mode, tuning, and language strategy.
2. GUI runs startup preflight:
   - NVIDIA GPU visibility
   - CUDA/cuDNN DLL visibility and loadability
   - bundled/local model resolution
   - VRAM suitability for `large-v3`
3. GUI starts an isolated transcription helper subprocess.
4. Helper runs `TranscriptionWorker` and streams progress events back via JSON lines.
5. Optional preprocessing runs through a second isolated helper subprocess.
6. Optional DeepFilterNet enhancement for `AI_UNIVERSAL` / `AI_FAR_FIELD` runs through its own isolated helper subprocess.
7. Transcription writes to a `.partial` file and atomically promotes to final output on success.
8. GUI updates status, progress, logs, detected language info, and recovered-completion behavior.

## Main components

### GUI shell

- `app/transcribe_gui.py`
- handles operator workflow, status lines, progressbar, run log path, and user-facing errors
- blocks Start when the GPU runtime is not ready
- blocks `Add AI Enhance` runs when the DeepFilterNet runtime is not ready
- exposes:
  - processing mode
  - language strategy
  - advanced faster-whisper tuning
  - `Add AI Enhance` inside Quad Compare only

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
- Quad Compare orchestration
- derived AI-compare orchestration for `AI_UNIVERSAL` and `AI_FAR_FIELD`
- per-profile language capture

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
- frozen/portable helper execution through the same EXE

### Preprocessing

- `app/transcribe/preprocessing.py`
- `app/transcribe/assets/std.rnnn`

Responsibilities:

- build enhancement plan
- run isolated enhancement helper
- keep preprocessing failures separated from GUI stability concerns

### AI enhancement

- `app/transcribe/ai_enhancement.py`

Responsibilities:

- run DeepFilterNet in an isolated helper process
- resolve bundled or cached `DeepFilterNet3` model assets
- convert audio into a DeepFilterNet-compatible form when needed
- produce derived WAV files for:
  - `AI_UNIVERSAL`
  - `AI_FAR_FIELD`
- keep AI branch failures isolated so the base 4-branch Quad Compare can still complete

### Packaging and portable validation

- `transcribe_app.spec`
- `scripts/build_transcribe_app.ps1`
- `scripts/validate_portable_dist.py`
- `app/transcribe/portable_validation.py`

Responsibilities:

- generate the one-folder portable build
- bundle the `large-v3` model
- bundle the `DeepFilterNet3` model for `Add AI Enhance`
- bundle CUDA runtime DLLs and `std.rnnn`
- validate that the resulting folder is self-contained
- support copied execution from another GPU-capable Windows workstation

## Output contract

```text
<input_stem>.transcript.raw.large-v3-gpu.txt
```

Line format:

```text
[12.3-14.7] segment text here
```

Quad Compare contract:

```text
<input_stem>.quad_compare.md
```

This file is intentionally structured for later consolidation in GPT, with aligned chunks and profile-specific transcript blocks.

When `Add AI Enhance` is enabled, the same output expands to 6 ordered sections:

- `ENHANCED`
- `UNIVERSAL`
- `FAR_FIELD`
- `MEETING`
- `AI_UNIVERSAL`
- `AI_FAR_FIELD`

`ENHANCED` remains the alignment anchor; the two AI branches are derived from the preprocessed `UNIVERSAL` and `FAR_FIELD` WAVs rather than re-running the original FFmpeg preprocessing from scratch.

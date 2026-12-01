# Architecture

## Product-level flow

The app is designed around a simple operator story:

1. choose one local audio or video file
2. choose output folder
3. choose processing mode and language strategy
4. pass GPU preflight
5. run transcription or compare mode
6. optionally extend Quad Compare with DeepFilterNet-derived AI branches
7. collect either a RAW transcript or a GPT-ready compare Markdown

## High-level runtime flow

1. GUI collects a local media path, output folder, processing mode, tuning, and language strategy.
2. GUI runs startup preflight:
   - NVIDIA GPU visibility
   - CUDA/cuDNN DLL visibility and loadability
   - bundled/local model resolution
   - VRAM suitability for `large-v3`
3. The GUI uses an isolated JSON audio probe for input metadata and starts a separate transcription helper for a run.
4. The helper probes the selected stream again, prepares a shared PCM WAV when needed, and streams progress events via JSON lines.
5. Optional preprocessing runs through a second isolated helper subprocess.
6. Optional DeepFilterNet enhancement for `AI_UNIVERSAL` / `AI_FAR_FIELD` runs through its own isolated helper subprocess.
7. The worker atomically publishes the complete RAW or Markdown output from a uniquely named partial file. On a name collision it adds the source extension and, if needed, a sequence number.
8. A per-job directory coordinates cancellation, temporary audio and exact-path recovery if the helper exits after publishing.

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

## Audio compatibility boundary

`app/transcribe/audio.py` opens the local file through PyAV, rejects secondary input opens and identifies the first default audio stream, falling back to the first stream. Faster-whisper and the filter profiles can use compatible inputs directly. When a different stream or compatible PCM representation is required, the worker decodes and writes frames once into a PCM s16le WAV, retaining rate and layout where available. Converted video audio keeps its leading offset and detectable positive gaps through silence insertion. The faster-whisper model and the DeepFilterNet branches retain their existing memory and preprocessing behavior.

See [Audio format support](AUDIO_FORMAT_SUPPORT.md) for limits and tested combinations.

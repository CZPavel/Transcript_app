# Transcript_app

Standalone Windows GPU desktop app for local transcription from audio and video files with:

- `Whisper large-v3`
- `faster-whisper`
- NVIDIA CUDA GPU execution
- optional speech enhancement
- optional DeepFilterNet-based AI enhancement branches inside Quad Compare
- advanced transcript tuning controls for faster-whisper
- Quad Compare mode for 4-profile or 6-profile preprocessing comparison in one run
- RAW output compatible with the previous transcript contract:

```text
[12.3-14.7] segment text here
```

This repository was extracted from `sound-camera-payload-lab-byPJ` to isolate the transcript product into a dedicated codebase and delivery flow.

## What this app is for

Transcript_app is aimed at operators and engineers who need:

- local transcription of meeting-style recordings
- better results on noisy or far-field recordings
- multiple preprocessing variants for later editorial consolidation
- a GPU-only workflow that stays portable between capable Windows workstations

The main intended use case is: take one local audio or video file, run a reliable local transcript, and then optionally produce a richer compare output that can be pasted into GPT for final cleanup or consolidation.

## Highlights

- Tkinter GUI for single-file audio or video transcription
- GPU-first runtime profile: `cuda` + `float16`, with `int8_float16` retry fallback
- honest runtime phases: `Preparing`, `Preprocessing`, `Loading model`, `Transcribing`, `Writing output`
- isolated helper subprocesses for risky stages
- Unicode-safe IPC transport for Windows paths and Czech filenames
- per-run debug logs with `run_id`, helper PID, exit code, and recovery diagnostics
- optional speech enhancement: `highpass -> arnndn -> speechnorm`
- advanced transcript settings for `beam_size`, `vad_filter`, `word_timestamps`, and `condition_on_previous_text`
- language strategy selector: `Force CS`, `Force EN`, `Mixed`
- Quad Compare output: one GPT-ready Markdown file with aligned compare chunks
- optional `Add AI Enhance` checkbox in Quad Compare:
  - adds `AI_UNIVERSAL`
  - adds `AI_FAR_FIELD`
  - both use DeepFilterNet after the existing FFmpeg preprocessing branch
- portable PyInstaller one-folder build with bundled `large-v3` model support
- PR-time GPT code review workflow
- content-based PyAV audio detection, stream selection, and automatic PCM WAV conversion when required

## Functional modes

### 1. Raw transcript

- direct transcription from compatible sources with automatic conversion when required
- output:
  - `<input_stem>.transcript.raw.large-v3-gpu.txt`

### 2. Speech enhancement

- preprocessing before transcription
- intended for noisy or distant speech
- still produces the same RAW transcript contract

### 3. Quad Compare

- runs 4 preprocessing/transcription branches in one job by default:
  - `ENHANCED`
  - `UNIVERSAL`
  - `FAR_FIELD`
  - `MEETING`
- optional `Add AI Enhance` expands this to 6 branches:
  - `AI_UNIVERSAL`
  - `AI_FAR_FIELD`
- produces:
  - `<input_stem>.quad_compare.md`
- intended as a GPT-ready comparison file for later consolidation
- `ENHANCED` remains the alignment anchor
- `AI_UNIVERSAL` = `UNIVERSAL + DeepFilterNet`
- `AI_FAR_FIELD` = `FAR_FIELD + DeepFilterNet`

### 4. Language strategy

- `Force CS`
- `Force EN`
- `Mixed`

This lets the operator decide whether the model should stay fixed on Czech, fixed on English, or run in autodetect mode.

## Quick start

```powershell
cd C:\VS_CODE_PROJECTS\Transcript_app
py -3.11 -m venv .venv-transcribe
.\.venv-transcribe\Scripts\Activate.ps1
pip install -r requirements-transcribe.txt
python -m app.transcribe_main
```

## Output contract

- input scope: one local media file per run
- output file:

```text
<input_stem>.transcript.raw.large-v3-gpu.txt
```

- final file is written only on success
- transcript format remains:

```text
[12.3-14.7] segment text here
```

Quad Compare mode writes:

```text
<input_stem>.quad_compare.md
```

This Markdown contains either 4 preprocessing variants (`ENHANCED`, `UNIVERSAL`, `FAR_FIELD`, `MEETING`) or 6 variants when `Add AI Enhance` is enabled (`AI_UNIVERSAL`, `AI_FAR_FIELD` are appended). All branches are aligned into compare chunks for downstream GPT consolidation. `ENHANCED` is used as the primary anchor layer.

## How it works

High-level pipeline:

1. GUI selects an audio or video file and output folder
2. startup preflight checks GPU, CUDA DLLs, model availability, and VRAM suitability
3. GUI starts an isolated helper subprocess
4. optional preprocessing runs in its own helper process
5. optional DeepFilterNet AI enhancement runs in its own helper process for `AI_UNIVERSAL` and `AI_FAR_FIELD`
6. `faster-whisper` transcribes using `large-v3` on CUDA
7. output is written atomically on success
8. logs and run metadata are preserved for troubleshooting

Key design principles:

- **GPU-first, GPU-only**: this app is intentionally optimized for NVIDIA CUDA workstations
- **portable delivery**: the build can be copied as a folder to another capable PC
- **honest runtime feedback**: explicit phases and preflight errors
- **stability over cleverness**: risky steps are isolated in helper subprocesses
- **GPT-friendly compare output**: Quad Compare is structured for later prompt-based consolidation
- **AI augmentation without replacing the baseline**: Add AI Enhance extends Quad Compare while keeping the original 4 core branches as the success gate

## Transcript defaults

The GUI keeps a simple default profile and exposes deeper tuning only in **Advanced transcript settings**.

Current recommended defaults:

- `Language strategy = Force CS`
- `beam_size=7`
- `vad_filter=True`
- `word_timestamps=True`
- `condition_on_previous_text=False`

`beam_size=7` is the quality-first default: slower than beam 5, but better suited for final transcripts and Quad Compare consolidation. For long Czech meetings, the default `condition_on_previous_text=False` is preferred to reduce repetition and hallucination risk.

Language strategies:

- `Force CS` - passes `language="cs"` to the model
- `Force EN` - passes `language="en"` to the model
- `Mixed` - leaves language unset and relies on model autodetection

## Internal tuning / A-B comparison

For direct comparison of `condition_on_previous_text=False` vs `True` on the same MP3, use:

```powershell
python scripts/compare_transcript_settings.py C:\path\to\meeting.mp3
```

This creates two RAW outputs in a comparison folder so they can be reviewed side by side.

## Documentation map

- setup and GPU prerequisites: `docs/SETUP_WINDOWS_GPU.md`
- portable deployment: `docs/PORTABLE_DEPLOYMENT.md`
- portable validation checklist: `docs/PORTABLE_VALIDATION_CHECKLIST.md`
- architecture and helpers: `docs/ARCHITECTURE.md`
- troubleshooting known failures: `docs/TROUBLESHOOTING.md`
- current state and handoff notes: `docs/HANDOFF.md`
- provenance and extraction notes: `docs/PROVENANCE.md`
- release notes: [V03](docs/releases/V03.md) and [V02](docs/releases/V02.md)
- [audio format support](docs/AUDIO_FORMAT_SUPPORT.md) and [V03 validation](docs/releases/V03_VALIDATION.md)
- change history: `CHANGELOG.md`
- next development targets: `ROADMAP.md`

## GPT PR review

The repository includes `.github/workflows/gpt-pr-review.yml`.

Behavior:

- runs on pull requests
- collects the PR diff
- calls the OpenAI Responses API via the official Python SDK
- publishes a review comment to the PR
- if `OPENAI_API_KEY` is missing, the workflow comments that GPT review was skipped instead of hard-failing

Expected repo secrets / vars:

- secret: `OPENAI_API_KEY`
- optional repository variable: `OPENAI_REVIEW_MODEL`

Default review model:

- `gpt-5-mini`

## Tests

```powershell
pip install -r requirements-dev.txt
pytest -q
```

## Build one-folder EXE

```powershell
.\scripts\build_transcribe_app.ps1
```

This produces the current portable folder:

```text
dist\TranscriptGpuApp_V03\
```

V03 reuses the V02 DeepFilterNet bundle and includes PyAV/FFmpeg DLLs and [third-party audio notices](docs/THIRD_PARTY_AUDIO_NOTICES.md). Use `-InstallDependencies` when preparing a fresh build environment.

The build bundles:

- `TranscriptGpuApp.exe`
- CUDA/cuDNN DLLs collected from the build environment
- `faster_whisper\assets\silero_vad_v6.onnx`
- `std.rnnn`
- bundled `models\large-v3`
- bundled `models\deepfilternet\DeepFilterNet3`
- bundled `df` runtime with `df.deepfilternet3`
- `README_FIRST.txt`
- `RUNBOOK_PORTABLE.md`
- `RELEASE_NOTES_V03.md`
- `portable-manifest.txt`

Portable validation command:

```powershell
python scripts/validate_portable_dist.py dist\TranscriptGpuApp_V03
```

## License

MIT License. See `LICENSE`.

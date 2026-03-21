# Transcript_app

Standalone Windows GPU desktop app for local MP3 transcription with:

- `Whisper large-v3`
- `faster-whisper`
- NVIDIA CUDA GPU execution
- optional speech enhancement
- advanced transcript tuning controls for faster-whisper
- Quad Compare mode for 4-profile preprocessing comparison in one run
- RAW output compatible with the previous transcript contract:

```text
[12.3-14.7] segment text here
```

This repository was extracted from `sound-camera-payload-lab-byPJ` to isolate the transcript product into a dedicated codebase and delivery flow.

## Highlights

- Tkinter GUI for single-file `.mp3` transcription
- GPU-first runtime profile: `cuda` + `float16`, with `int8_float16` retry fallback
- honest runtime phases: `Preparing`, `Preprocessing`, `Loading model`, `Transcribing`, `Writing output`
- isolated helper subprocesses for risky stages
- Unicode-safe IPC transport for Windows paths and Czech filenames
- per-run debug logs with `run_id`, helper PID, exit code, and recovery diagnostics
- optional speech enhancement: `highpass -> arnndn -> speechnorm`
- advanced transcript settings for `beam_size`, `vad_filter`, `word_timestamps`, and `condition_on_previous_text`
- language strategy selector: `Force CS`, `Force EN`, `Mixed`
- Quad Compare output: one GPT-ready Markdown file with aligned compare chunks
- portable PyInstaller one-folder build with bundled `large-v3` model support
- PR-time GPT code review workflow

## Quick start

```powershell
cd C:\VS_CODE_PROJECTS\Transcript_app
py -3.11 -m venv .venv-transcribe
.\.venv-transcribe\Scripts\Activate.ps1
pip install -r requirements-transcribe.txt
python -m app.transcribe_main
```

## Output contract

- input scope: one `.mp3` file per run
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

This Markdown contains 4 preprocessing variants (`ENHANCED`, `UNIVERSAL`, `FAR_FIELD`, `MEETING`) aligned into compare chunks for downstream GPT consolidation. `ENHANCED` is used as the primary anchor layer.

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

This produces a portable folder:

```text
dist\TranscriptGpuApp\
```

The build bundles:

- `TranscriptGpuApp.exe`
- CUDA/cuDNN DLLs collected from the build environment
- `std.rnnn`
- bundled `models\large-v3`
- `README_FIRST.txt`
- `RUNBOOK_PORTABLE.md`
- `portable-manifest.txt`

Portable validation command:

```powershell
python scripts/validate_portable_dist.py dist\TranscriptGpuApp
```

## License

MIT License. See `LICENSE`.

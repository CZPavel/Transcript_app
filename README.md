# Transcript_app

Standalone Windows GPU desktop app for local MP3 transcription with:

- `Whisper large-v3`
- `faster-whisper`
- NVIDIA CUDA GPU execution
- optional speech enhancement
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
- PyInstaller one-folder build support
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

## Documentation map

- setup and GPU prerequisites: `docs/SETUP_WINDOWS_GPU.md`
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

## License

MIT License. See `LICENSE`.


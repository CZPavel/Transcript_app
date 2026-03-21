# Windows GPU Setup

## Supported profile

- Windows 10/11
- Python 3.11
- NVIDIA GPU with CUDA support
- CUDA 12 runtime
- cuDNN 9
- `faster-whisper`, `ctranslate2`, `av`

Default inference profile:

- model: `large-v3`
- device: `cuda`
- compute type: `float16`
- fallback: `int8_float16`
- language: `cs`
- beam size: `5`
- `vad_filter=True`
- `word_timestamps=True`
- `condition_on_previous_text=True`

Expected VRAM use for this profile on the target workstation is roughly ~5 GB.

## Development setup

```powershell
cd C:\VS_CODE_PROJECTS\Transcript_app
py -3.11 -m venv .venv-transcribe
.\.venv-transcribe\Scripts\Activate.ps1
pip install -r requirements-transcribe.txt
python -m app.transcribe_main
```

## Runtime startup checks

The app checks:

- Python version
- availability of `faster-whisper`, `ctranslate2`, `av`
- NVIDIA GPU visibility via `nvidia-smi`
- required CUDA/cuDNN DLL visibility

## Model resolution order

1. `TRANSCRIBE_MODEL_DIR`
2. known cache path `~/.cache/faster-whisper-large-v3-direct`
3. alias fallback `large-v3`

## Optional speech enhancement

Default OFF.

When enabled:

```text
highpass -> arnndn -> speechnorm
```

Fallback if `arnndn` model is unavailable:

```text
highpass -> speechnorm
```

Use enhancement for noisy or distant speech. Leave it OFF for already clean meeting recordings.

## Build EXE

```powershell
.\scripts\build_transcribe_app.ps1
```

Output:

```text
dist\TranscriptGpuApp\
```


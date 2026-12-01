# Portable Deployment

Transcript_app is packaged as a **portable Windows folder app**:

- `TranscriptGpuApp.exe`
- bundled CUDA/cuDNN DLLs collected from the build environment
- bundled `faster_whisper` VAD asset `silero_vad_v6.onnx`
- bundled speech-enhancement asset `std.rnnn`
- bundled `large-v3` model under `models\large-v3`
- bundled DeepFilterNet model under `models\deepfilternet\DeepFilterNet3`
- custom application icon generated from the project PNG source

Current release target:

- `dist\TranscriptGpuApp_V03\`

The entire versioned folder is intended to be copied as-is to another Windows PC.

## Build the portable folder

```powershell
cd C:\VS_CODE_PROJECTS\Transcript_app
.\scripts\build_transcribe_app.ps1
```

The build script now also:

- reuses the build venv; pass `-InstallDependencies` to install CUDA-enabled `torch` / `torchaudio` and the other dependencies on a fresh setup
- fetches the default DeepFilterNet model (`DeepFilterNet3`)
- bundles that model into the portable folder for `Add AI Enhance`

Optional custom model source:

```powershell
.\scripts\build_transcribe_app.ps1 -BundledModelDir C:\path\to\faster-whisper-large-v3-direct
```

## Resulting folder layout

Expected output:

```text
dist\TranscriptGpuApp_V03\
  TranscriptGpuApp.exe
  README_FIRST.txt
  RUNBOOK_PORTABLE.md
  RELEASE_NOTES_V03.md
  portable-manifest.txt
  _internal\av.libs\
  _internal\df\deepfilternet3.py
  licenses\
  _internal\app\transcribe\assets\std.rnnn
  _internal\faster_whisper\assets\silero_vad_v6.onnx
  _internal\models\large-v3\model.bin
  _internal\models\deepfilternet\DeepFilterNet3\config.ini
  ...
```

## Copying to another PC

1. Copy the **whole folder** `TranscriptGpuApp_V03`.
2. Do not move only the `.exe`.
3. On the target PC, verify:
   - Windows 10/11
   - NVIDIA GPU with CUDA support
   - enough VRAM for `large-v3`
4. Run:

```powershell
Start-Process -Wait -FilePath .\TranscriptGpuApp.exe -ArgumentList '--env-report --json --output-json env.json'
Get-Content .\env.json
```

If the preflight is ready, start the GUI normally:

```powershell
.\TranscriptGpuApp.exe
```

## GPU/VRAM policy

This app is **GPU-only**.

- no NVIDIA CUDA GPU -> Start is blocked
- missing CUDA/cuDNN runtime -> Start is blocked
- missing bundled model in frozen mode -> Start is blocked
- missing bundled `faster_whisper` VAD asset -> Start is blocked
- `Add AI Enhance` requested but DeepFilterNet runtime/model missing -> Start is blocked for that run
- clearly insufficient VRAM -> Start is blocked

Current thresholds:

- hard minimum: **8000 MB VRAM**
- recommended: **10000 MB VRAM**

## Notes

- The app prefers the **bundled portable model** before local cache paths.
- The app also expects `faster_whisper\assets\silero_vad_v6.onnx` to be present in the portable folder because `vad_filter=True` is the default.
- `Add AI Enhance` expects both a CUDA-enabled PyTorch/torchaudio runtime and a bundled `DeepFilterNet3` model.
- V03 expects the bundled DeepFilterNet python runtime to be complete, including `df.deepfilternet3`.
- Helper subprocesses in the frozen build reuse the same `TranscriptGpuApp.exe` with helper flags.
- Portable distribution artifacts are **not committed** into GitHub; only source, docs, and sample logs are.
- The V03 build uses the same project-specific embedded EXE icon created from the source PNG with square padding.

The folder includes PyAV and FFmpeg DLLs. Run the V03 portable validator for a real decoder check and see [Third-party audio notices](THIRD_PARTY_AUDIO_NOTICES.md) before redistribution.

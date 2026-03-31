# Portable Validation Checklist

Use this after building `dist\TranscriptGpuApp_V02\` or after copying the folder to another PC.

## Static file checks

- [ ] `TranscriptGpuApp.exe` exists
- [ ] `app\transcribe\assets\std.rnnn` exists
- [ ] `faster_whisper\assets\silero_vad_v6.onnx` exists
- [ ] `models\large-v3\model.bin` exists
- [ ] `models\deepfilternet\DeepFilterNet3\config.ini` exists
- [ ] `df\deepfilternet3.py` or `_internal\df\deepfilternet3.py` exists
- [ ] CUDA DLLs are present somewhere in the folder:
  - [ ] `cublas64_12.dll`
  - [ ] `cudnn64_9.dll`
  - [ ] `cudart64_12.dll`
- [ ] `README_FIRST.txt` exists
- [ ] `RUNBOOK_PORTABLE.md` exists
- [ ] `portable-manifest.txt` exists

## Preflight checks on the target PC

Run:

```powershell
.\TranscriptGpuApp.exe --env-report
```

Expected:

- [ ] NVIDIA GPU visible
- [ ] CUDA runtime loadable
- [ ] model source reported as `bundled_portable`
- [ ] VAD asset reported as `present`
- [ ] AI Enhance reported as `READY` if the build should support `Add AI Enhance`
- [ ] AI import check reported as `imports=True` if the build should support `Add AI Enhance`
- [ ] VRAM is at least 8000 MB
- [ ] no blocking errors

## GUI checks

- [ ] app opens without relying on an activated venv
- [ ] Start button stays disabled when environment is NOT READY
- [ ] Start button becomes enabled when environment is READY
- [ ] not-ready message clearly explains the blocking reason
- [ ] `Add AI Enhance` is only offered in Quad Compare
- [ ] enabling `Add AI Enhance` blocks Start when AI runtime is NOT READY

## Runtime checks

- [ ] RAW transcript works
- [ ] Speech enhancement works
- [ ] Quad Compare works
- [ ] Quad Compare + `Add AI Enhance` produces `AI_UNIVERSAL` and `AI_FAR_FIELD` sections when AI runtime is READY
- [ ] run logs are written
- [ ] output files are created in the selected output folder

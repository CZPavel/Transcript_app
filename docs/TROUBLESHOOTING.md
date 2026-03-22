# Troubleshooting

## 1) Unicode / Czech filename issues on Windows

Symptom:

- helper crashes with `UnicodeEncodeError`
- paths include Czech diacritics or special Unicode characters such as `U+2011`

Current mitigation:

- helper entrypoints force UTF-8 stdio
- child subprocesses get `PYTHONUTF8=1` and `PYTHONIOENCODING=utf-8`
- IPC event transport uses ASCII-safe JSON escaping for wire safety
- run logs remain UTF-8 for human-readable diagnostics

## 2) Helper crashes after transcript completion

Symptom:

- transcript finishes
- final file exists
- helper exits with a native Windows return code (for example access violation)

Current behavior:

- GUI should stay alive
- final RAW output should remain available
- GUI reports a recovered completion warning instead of crashing

## 3) GPU environment not ready

Typical causes:

- missing CUDA 12 runtime DLLs
- missing cuDNN 9 DLLs
- `nvidia-smi` unavailable
- no visible NVIDIA GPU
- portable model bundle missing
- insufficient VRAM for `large-v3`

Check:

- GPU driver installed
- `nvidia-smi` works in shell
- runtime packages installed into the Python environment
- in portable mode, `models\large-v3\model.bin` exists next to the EXE folder
- run `TranscriptGpuApp.exe --env-report`

Current behavior:

- the GUI may still open
- **Start** stays blocked until the environment is READY
- a blocking error dialog explains why transcription cannot start

## 4) Model loading is slow

Notes:

- part of the delay is expected GPU graph/model initialization
- the app prefers local cache paths to avoid unnecessary network/model resolution latency
- use the run log to inspect model load time separately from transcription time

## 5) Portable build looks READY but transcript fails on missing `silero_vad_v6.onnx`

Symptom:

- startup looked mostly correct
- transcript fails after `Loading model=large-v3`
- helper logs mention:
  - `NO_SUCHFILE`
  - `faster_whisper\\assets\\silero_vad_v6.onnx`

Cause:

- the portable folder is incomplete
- `vad_filter=True` requires the bundled `faster_whisper` VAD asset

Checks:

- confirm this file exists in the portable build:
  - `_internal\\faster_whisper\\assets\\silero_vad_v6.onnx`
  - or `faster_whisper\\assets\\silero_vad_v6.onnx`
- run:
  - `TranscriptGpuApp.exe --env-report`
- run:
  - `python scripts/validate_portable_dist.py dist\\TranscriptGpuApp_V01`

Current behavior:

- the fixed build blocks **Start** when the VAD asset is missing
- the environment report explicitly shows whether the VAD asset is present

## 6) GPU out of memory / insufficient VRAM

Typical causes:

- target GPU has too little VRAM for `large-v3`
- another app is already using most GPU memory

Current behavior:

- preflight blocks clearly insufficient VRAM before Start
- runtime OOM during load/transcription is surfaced as an explicit error
- float16 failures may retry once with `int8_float16`

Recommended checks:

- close other GPU-heavy applications
- run `nvidia-smi`
- compare total VRAM to the app thresholds
- inspect the run log and sample log in `docs/samples/portable-gpu-oom.log`

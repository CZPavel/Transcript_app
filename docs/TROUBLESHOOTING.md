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

Check:

- GPU driver installed
- `nvidia-smi` works in shell
- runtime packages installed into the Python environment

## 4) Model loading is slow

Notes:

- part of the delay is expected GPU graph/model initialization
- the app prefers local cache paths to avoid unnecessary network/model resolution latency
- use the run log to inspect model load time separately from transcription time


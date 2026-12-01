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
- run `TranscriptGpuApp.exe --env-report --json --output-json env.json`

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
  - `TranscriptGpuApp.exe --env-report --json --output-json env.json`
- run:
  - `python scripts/validate_portable_dist.py dist\\TranscriptGpuApp_V03`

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

## 7) Add AI Enhance is unavailable / blocked

Symptom:

- `Add AI Enhance` is disabled by policy or Start stays blocked when it is enabled
- env report shows:
  - `AI Enhance: NOT READY`

Typical causes:

- `df` / DeepFilterNet package missing
- `torch` or `torchaudio` missing
- CPU-only PyTorch installed
- DeepFilterNet model bundle/cache missing
- portable EXE folder missing `models\deepfilternet\DeepFilterNet3`
- portable EXE folder missing bundled `df.deepfilternet3`

Checks:

- run:
  - `TranscriptGpuApp.exe --env-report --json --output-json env.json`
- confirm the report contains:
  - `AI Enhance: READY`
- in portable mode confirm:
  - `models\deepfilternet\DeepFilterNet3\config.ini`
  - `df\deepfilternet3.py` or `_internal\df\deepfilternet3.py`
- in build/source mode confirm:
  - CUDA-enabled `torch` / `torchaudio` are installed, not CPU-only wheels
  - the DeepFilterNet package imports cleanly with the torchaudio compatibility shim

Current behavior:

- the base app can still run RAW transcript, Speech enhancement, and standard 4-branch Quad Compare
- only the AI-expanded compare run is blocked until the DeepFilterNet runtime is ready

## 8) Portable EXE fails on `ModuleNotFoundError: df.deepfilternet3`

Symptom:

- base Quad Compare branches succeed
- `AI_UNIVERSAL` / `AI_FAR_FIELD` fail in the frozen EXE
- helper log mentions:
  - `ModuleNotFoundError: No module named 'df.deepfilternet3'`
  - or missing `_internal\\df`

Cause:

- the portable folder is incomplete for the DeepFilterNet python runtime
- model files alone are not enough; the bundled `df` package must also be present

Checks:

- run:
  - `TranscriptGpuApp.exe --env-report --json --output-json env.json`
- confirm the report shows:
  - `AI Enhance: READY`
  - `imports=True`
- run:
  - `python scripts/validate_portable_dist.py dist\\TranscriptGpuApp_V03`

Expected V03 bundle contents:

- `models\\deepfilternet\\DeepFilterNet3\\config.ini`
- `df\\deepfilternet3.py` or `_internal\\df\\deepfilternet3.py`

Current behavior:

- V03 packaging and validation explicitly check the bundled DeepFilterNet runtime import path
- `Add AI Enhance` should be blocked before start if the AI runtime is incomplete

## 9) AI compare branch failed but Quad Compare still produced Markdown

Symptom:

- `AI_UNIVERSAL` or `AI_FAR_FIELD` is marked as failed in the Markdown
- the compare output still exists

Current behavior:

- this is expected by design
- the original 4 base branches remain the core success gate
- AI branches are additive and may fail without destroying an otherwise successful compare run

Checks:

- inspect the run log for:
  - `WARNING: Quad Compare profile AI_UNIVERSAL failed`
  - or `WARNING: Quad Compare profile AI_FAR_FIELD failed`
- inspect the Markdown for:
  - `_(profile failed)_`

## V03 input errors

Check the GUI's Input status and the run log. A video needs an audio stream. File extensions filter the picker; All files also accepts files detected by content. For a tool-readable result, use `--audio-probe <file> --output-json probe.json` in the complete portable directory. A missing diagnostic report after a nonzero exit indicates the decoder process stopped before returning a result. For a conversion capacity error, free space on the Windows temporary drive or split the source when it exceeds the classic WAV limit.

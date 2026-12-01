# Changelog

## V03 - 2026-12-01

- Added local audio and video input detection based on decodable frames in PyAV.
- Added deterministic default-stream selection and one streaming PCM WAV conversion per job when required.
- Exposed source metadata and conversion progress in the GUI, with isolated decoder probing.
- Made RAW and Compare output publication atomic and non-overwriting.
- Added portable JSON diagnostics for CUDA, AI and real audio decoding.

## [0.1.0] - 2026-03-21

Initial standalone extraction of the transcript application from `sound-camera-payload-lab-byPJ`.

### Added

- dedicated transcript runtime package under `app/transcribe`
- Tkinter transcript GUI entrypoint
- helper subprocess architecture for transcription and preprocessing
- speech enhancement asset and preprocessing pipeline
- UTF-8-safe IPC transport for Windows Unicode paths
- per-run debug logging with `run_id`
- PyInstaller one-folder build files
- transcript-specific automated tests
- GPT PR review workflow scaffold
- standalone project documentation for setup, architecture, troubleshooting, handoff, provenance, and roadmap

### Known issues

- native post-completion helper crash may still occur after successful enhanced transcript completion; GUI should preserve the finished output and report recovery instead of crashing

## [0.1.1] - 2026-03-21

### Changed

- changed the default faster-whisper setting `condition_on_previous_text` from `True` to `False`
- kept the recommended default tuning profile at `beam_size=5`, `vad_filter=True`, `word_timestamps=True`
- added GUI advanced transcript settings for faster-whisper tuning without changing the main RAW output contract

### Added

- internal A/B comparison script for `condition_on_previous_text` on the same MP3 input
- automated tests covering new request defaults, GUI request building, and service parameter forwarding

## [0.2.0] - 2026-03-21

### Added

- new `Triple Compare` processing mode for 3 preprocessing profiles and a single GPT-ready Markdown compare output
- 3 new compare profiles: `universal_balanced`, `far_field_voice_focus`, `noisy_meeting_multispeaker`
- Markdown merge/render pipeline with deterministic anchor-on-UNIVERSAL chunking
- automated tests for compare profiles, markdown rendering, triple compare orchestration, and single-run compatibility

### Changed

- compacted the GUI into a more horizontal FHD-friendly layout
- replaced the old preprocessing checkbox flow with explicit processing modes: raw, speech enhancement, triple compare

## [0.2.1] - 2026-03-21

### Added

- new `speech_enhance` branch inside compare mode, so compare runs now cover 4 preprocessing variants
- Quad Compare Markdown rendering with `UNIVERSAL`, `FAR_FIELD`, `MEETING`, and `ENHANCED` sections
- compatibility handling so legacy `triple_compare` requests still map to the new compare mode

### Changed

- renamed the user-facing compare mode from `Triple Compare` to `Quad Compare`
- changed compare output naming from `.triple_compare.md` to `.quad_compare.md`
- updated compare progress reporting from `1/3 ... 3/3` to `1/4 ... 4/4`
- tightened compare success policy so Markdown is produced only when at least 3 of 4 compare profiles succeed

## [0.2.2] - 2026-03-21

### Changed

- changed the global quality-first default from `beam_size=5` to `beam_size=7`
- switched Quad Compare anchoring and Markdown ordering to prefer `speech_enhance` / `ENHANCED`
- added merge guidance and per-profile consolidation roles to the Quad Compare Markdown output
- updated the Quad Compare UI text to make the enhanced anchor behavior explicit

## [0.2.3] - 2026-03-21

### Added

- portable distribution validation module and `scripts/validate_portable_dist.py`
- `--env-report` CLI mode for both source and frozen executable runs
- portable deployment docs, validation checklist, runbook, and sanitized sample logs
- automated tests for bundled-model preference, GPU/VRAM preflight blocking, and portable dist readiness

### Changed

- portable/runtime path resolution now prefers bundled model directories in the EXE folder
- startup preflight now reports model source, portable root, and VRAM details
- GUI Start is blocked when the GPU runtime is not ready
- build script now bundles `large-v3`, copies portable docs, and writes a validation manifest

### Fixed

- clearer blocking messages for no-GPU, missing CUDA runtime, missing bundled model, and insufficient VRAM scenarios

## [0.2.4] - 2026-03-21

### Added

- V01 portable release notes and versioned deployment docs
- icon generation script for building a Windows `.ico` from the project PNG source
- release metadata constants and automated tests for V01 packaging expectations

### Changed

- PyInstaller build now embeds a custom application icon
- portable build output is now versioned as `TranscriptGpuApp_V01`
- build pipeline now generates and validates the versioned V01 folder and copies release notes into the bundle
- README and architecture docs now describe the product purpose, functional modes, runtime principles, and portable usage in more detail

## [0.2.5] - 2026-03-22

### Fixed

- portable V01 build now explicitly bundles `faster_whisper/assets/silero_vad_v6.onnx`
- portable validation now fails if the bundled faster-whisper VAD asset is missing
- startup preflight now reports `VAD asset: present/missing` and blocks Start when the VAD asset is unavailable

### Changed

- portable docs and release notes now document the required VAD asset for `vad_filter=True`
- validation checklist now includes the faster-whisper VAD asset as a required file

## [0.3.0] - 2026-03-31

### Added

- new Quad Compare option `Add AI Enhance`
- two derived compare branches:
  - `AI_UNIVERSAL`
  - `AI_FAR_FIELD`
- isolated DeepFilterNet helper runtime for AI enhancement after the existing FFmpeg preprocessing branches
- DeepFilterNet model resolution helpers for bundled portable builds and local cache fallback
- AI runtime readiness reporting in environment checks and `--env-report`
- automated tests covering AI branch planning, GUI request building, Markdown rendering, and failure policy
- build helper script for fetching the default DeepFilterNet model before PyInstaller packaging

### Changed

- Quad Compare Markdown renderer now supports dynamic ordered branch counts instead of assuming a fixed 4-branch layout
- GUI now exposes `Add AI Enhance` only in Quad Compare and blocks that run when the AI runtime is not ready
- portable build metadata/tests now cover bundled DeepFilterNet packaging
- build script now installs CUDA PyTorch from the PyTorch CUDA wheel index and fetches `DeepFilterNet3` for bundling

### Notes

- the original 4 Quad Compare branches remain the core success gate
- AI branch failures are rendered as warnings / `_(profile failed)_` without destroying an otherwise successful compare run

## [0.3.1] - 2026-03-31

### Fixed

- portable AI runtime packaging now explicitly includes the bundled `df` package tree needed by DeepFilterNet helper runs
- startup AI readiness now probes required DeepFilterNet imports, including `df.deepfilternet3`
- portable validation now fails when the bundled DeepFilterNet runtime is incomplete even if the model folder exists

### Changed

- current portable release target is now `TranscriptGpuApp_V02`
- release metadata, build script, icon output, and release notes were updated for V02
- env-report now surfaces whether DeepFilterNet imports are actually ready inside the runtime

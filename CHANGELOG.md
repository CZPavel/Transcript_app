# Changelog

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


# Roadmap

## Near term

- verify the new faster-whisper default `condition_on_previous_text=False` on more long Czech meeting recordings
- keep transcript tuning scope limited to faster-whisper only; no WhisperX/token/diarization branch for now
- further isolate the native post-completion crash in enhancement-enabled runs
- repeat V03 portable acceptance on a second Windows CUDA workstation
- improve transcript smoke-test automation for Unicode paths and Czech filenames
- add clearer GUI surfacing for recovered completion vs clean completion

## Mid term

- add optional SRT export
- add optional plain cleaned transcript and meeting-notes generation as separate post-processing actions
- add lightweight telemetry for model load time vs transcription time
- improve enhancement toggles and operator guidance

## Later

- batch processing queue
- expand format coverage as new container and codec combinations are tested
- more robust Windows installer/distribution packaging

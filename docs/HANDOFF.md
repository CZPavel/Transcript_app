# Handoff

## Where it started

V03 extends the V02 Windows GPU application at `C:\VS_CODE_PROJECTS\Transcript_app`. The branch was `bootstrap/transcript-app` at V02 commit `be6db2c`. Both versions have separate portable folders under `dist`.

## Decisions locked + what shipped

- Use the existing PyAV/FFmpeg backend. Probe audio from content, choose the default audio stream, and write a shared PCM WAV only when required.
- Run GUI metadata probing in the executable helper. This isolates native demuxer faults from Tk and provides file-based JSON diagnostics.
- Leave the faster-whisper/VAD settings, four Quad Compare filters and two derived DeepFilterNet3 branches as in V02.
- Atomically publish source-stem transcripts. Collisions receive the input extension and an additional sequence number when needed.
- Reuse the installed build venv. CUDA dependencies install only when explicitly selected with `-InstallDependencies`.

## Key files for next session

- `app/transcribe/audio.py` and `app/transcribe/worker.py` own source preparation and stream selection.
- `app/transcribe_gui.py` and `app/transcribe/gui_worker.py` own GUI metadata, helper lifecycle and recovery.
- `scripts/build_transcribe_app.ps1` and `scripts/validate_portable_dist.py` build and verify the portable package.
- [Audio format support](AUDIO_FORMAT_SUPPORT.md), [V03 validation](releases/V03_VALIDATION.md) and [third-party notices](THIRD_PARTY_AUDIO_NOTICES.md) contain the runtime evidence and limitations.

## Running state

Start the local V03 distribution from `dist\TranscriptGpuApp_V03\TranscriptGpuApp.exe`. Use the V03 runbook for JSON and portable diagnostics. Development validation uses `.venv-transcribe-build\Scripts\python.exe`. The test recordings are generated and kept outside Git.

## Verification

V02 passed the baseline suite and the three MP3 EXE runs. For V03 test results, including decoded formats, output branches and relocated execution, see [V03 validation](releases/V03_VALIDATION.md).

## Deferred + open questions

Portable acceptance on another physical CUDA PC and full redistribution clearance remain open. Very long transcription remains subject to faster-whisper's waveform/model memory use. Preserve the existing native teardown recovery when changing subprocess behavior.

## Pick up here

Use the [portable checklist](PORTABLE_VALIDATION_CHECKLIST.md) on a second Windows NVIDIA workstation and record GPU, driver, runtime, selected media and actual branch results.

# Provenance

This repository was created by extracting the transcript-related application from the original repository:

- source project: `CZPavel/sound-camera-payload-lab-byPJ`

The new repository intentionally keeps only the parts required to build, run, test, and evolve the transcript application.

Retained areas:

- transcript runtime modules
- transcript GUI and helper entrypoints
- transcript tests
- build scripts and PyInstaller spec
- transcript-specific documentation

Intentionally excluded:

- preview / payload visualization runtime
- unrelated audio rendering code
- transcript outputs and local run logs
- caches, venvs, build artifacts, and local machine configuration


## V03 audio runtime

The Windows build uses the installed PyAV 17.0.0 win_amd64 wheel with FFmpeg 8.0.1 shared DLLs from `av.libs`. The FFmpeg libraries report avutil 60.8.100, avcodec 62.11.100, avformat 62.3.100, avdevice 62.1.100, avfilter 11.4.100, swscale 9.1.100 and swresample 6.1.100. See [Third-party audio notices](THIRD_PARTY_AUDIO_NOTICES.md) for the licensing evidence and distribution prerequisites.

The validation speech for V02 and V03 was synthesized on Windows with System.Speech from text written for the test. The test corpus and outputs stay outside Git. Automated codec fixtures use a generated signal with no personal data.

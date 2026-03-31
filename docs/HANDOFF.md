# Handoff

## Current state

The transcript application is operational as a standalone GPU-first Windows app with:

- Tkinter GUI
- helper subprocess architecture
- optional speech enhancement
- Unicode-safe helper IPC
- per-run debug logs
- transcript-specific tests
- advanced faster-whisper transcript tuning controls in the GUI
- Quad Compare mode with 4 preprocessing profiles and a merged Markdown compare output
- optional `Add AI Enhance` inside Quad Compare for two extra DeepFilterNet-derived branches
- `speech_enhance` / `ENHANCED` is the primary Quad Compare anchor for chunk alignment and GPT consolidation
- portable one-folder build pipeline with bundled `large-v3` model support
- portable one-folder build now also bundles `faster_whisper/assets/silero_vad_v6.onnx`
- portable/build flow now also expects bundled `DeepFilterNet3` model assets for AI-enhanced compare runs
- portable/build flow now also bundles and validates the `df` runtime needed for `df.deepfilternet3`
- GPU-only preflight with explicit no-GPU / CUDA / model-bundle / VRAM blocking errors
- portable validation script and deployment docs

## Current transcript defaults

The recommended runtime defaults are now:

- `beam_size=7`
- `vad_filter=True`
- `word_timestamps=True`
- `condition_on_previous_text=False`

Rationale:

- keep strong segmentation and VAD behavior
- prefer higher beam search quality for final transcript and compare runs
- reduce repetition / hallucination risk on longer Czech meeting recordings

The app remains faster-whisper only. WhisperX, tokens, diarization, and speaker labeling are intentionally out of scope for the current iteration.

## AI branch success policy

- the original 4 Quad Compare branches remain the core success gate
- `AI_UNIVERSAL` and `AI_FAR_FIELD` are additive branches only
- AI branch failure should not destroy an otherwise successful compare run
- failed AI branches are surfaced as warnings and rendered as `_(profile failed)_` in the Markdown

## Known unresolved technical issue

The main remaining low-level issue is:

- native post-completion helper crash after successful enhanced transcript completion in some runs

Impact:

- final transcript may still be produced successfully
- GUI should survive and report recovery
- issue is likely in native cleanup layers rather than normal Python control flow

## Recently fixed packaging issues

The initial V01 portable build could be incomplete for `vad_filter=True` runs because the bundled EXE folder did not always include:

- `faster_whisper/assets/silero_vad_v6.onnx`

This is now fixed in the packaging config, validation script, preflight report, and V01 docs.

The next concrete portable AI issue was:

- `ModuleNotFoundError: No module named 'df.deepfilternet3'`
- sometimes accompanied by a missing `_internal\df` path in the AI helper

V02 addresses this by:

- hardening DeepFilterNet packaging in the frozen build
- validating the bundled `df` runtime explicitly
- surfacing AI import readiness in env-report and portable validation

## Recommended next work

1. reproduce and isolate the native post-completion crash with enhancement ON
2. validate frozen EXE behavior on a second CUDA-equipped PC after copying the V02 portable folder
3. add stronger recovered-completion UI messaging
4. use `scripts/compare_transcript_settings.py` on representative MP3 samples to validate whether the new default should stay permanent
5. validate DeepFilterNet CUDA behavior and `df.deepfilternet3` importability in the frozen EXE on a second GPU-equipped PC
6. optionally add SRT export after runtime stability is satisfactory

## Operational acceptance on this PC

Use smoke tests for:

- ASCII filename + enhancement OFF
- Czech diacritics + `U+2011` filename + enhancement ON
- recovered completion scenario
- portable copy to a different folder without activated venv
- `TranscriptGpuApp.exe --env-report`

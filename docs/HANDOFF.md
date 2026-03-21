# Handoff

## Current state

The transcript application is operational as a standalone GPU-first Windows app with:

- Tkinter GUI
- helper subprocess architecture
- optional speech enhancement
- Unicode-safe helper IPC
- per-run debug logs
- transcript-specific tests

## Known unresolved technical issue

The main remaining low-level issue is:

- native post-completion helper crash after successful enhanced transcript completion in some runs

Impact:

- final transcript may still be produced successfully
- GUI should survive and report recovery
- issue is likely in native cleanup layers rather than normal Python control flow

## Recommended next work

1. reproduce and isolate the native post-completion crash with enhancement ON
2. validate PyInstaller frozen helper behavior end-to-end
3. add stronger recovered-completion UI messaging
4. optionally add SRT export after runtime stability is satisfactory

## Operational acceptance on this PC

Use smoke tests for:

- ASCII filename + enhancement OFF
- Czech diacritics + `U+2011` filename + enhancement ON
- recovered completion scenario


Transcript_app portable folder (V02)
====================================

This folder is meant to be copied as a whole.
Do NOT copy only TranscriptGpuApp.exe without the rest of the files.

Quick checks
------------
1) Open PowerShell in this folder.
2) Run:
   .\TranscriptGpuApp.exe --env-report
3) If the report says READY, start the GUI:
   .\TranscriptGpuApp.exe

Blocking conditions
-------------------
- no NVIDIA CUDA GPU
- missing CUDA/cuDNN runtime
- missing bundled large-v3 model
- insufficient VRAM for large-v3

If the app does not start transcription:
- read RUNBOOK_PORTABLE.md
- check portable-manifest.txt
- check the run/session log mentioned by the GUI
- if Add AI Enhance is enabled, confirm the env report says AI imports are READY

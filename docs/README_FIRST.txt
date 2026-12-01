Transcript_app portable folder (V03)
====================================

Copy the complete folder, including _internal and licenses.
Launch TranscriptGpuApp.exe and select a local audio or video file.

To save the startup report from PowerShell:
  Start-Process -Wait -FilePath .\TranscriptGpuApp.exe -ArgumentList '--env-report --json --output-json env.json'
  Get-Content .\env.json

Look for CUDA readiness and DeepFilterNet import, model and CUDA readiness.
For a decoder test independent of the GPU:
  Start-Process -Wait -FilePath .\TranscriptGpuApp.exe -ArgumentList '--audio-self-test --output-json audio.json'
  Get-Content .\audio.json

Read RUNBOOK_PORTABLE.md or portable-manifest.txt for additional checks.
The GUI shows the run log path and selected audio stream.

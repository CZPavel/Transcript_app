# Portable Runbook

## 1) Verify the folder

The portable folder must contain:

- `TranscriptGpuApp.exe`
- `_internal\models\large-v3\model.bin`
- `_internal\app\transcribe\assets\std.rnnn`
- `_internal\av.libs` with the PyAV wheel's FFmpeg DLLs
- CUDA DLLs (`cublas64_12.dll`, `cudnn64_9.dll`, `cudart64_12.dll`)

## 2) Verify the target PC

Required:

- Windows 10/11
- NVIDIA CUDA-capable GPU
- enough VRAM for `large-v3`

Recommended first command:

```powershell
Start-Process -Wait -FilePath .\TranscriptGpuApp.exe -ArgumentList '--env-report --json --output-json env.json'
Get-Content .\env.json
Start-Process -Wait -FilePath .\TranscriptGpuApp.exe -ArgumentList '--audio-self-test --output-json audio.json'
Get-Content .\audio.json
```

## 3) Common failures

### No NVIDIA GPU found

Meaning:
- the PC is unsupported for this build

Action:
- move the folder to a PC with a supported NVIDIA GPU

### CUDA runtime not found / failed to load correctly

Meaning:
- DLLs are missing, corrupted, or blocked

Action:
- re-copy the whole portable folder
- verify `portable-manifest.txt`
- verify `nvidia-smi` works on the target PC

### Model bundle missing

Meaning:
- `_internal\models\large-v3` is absent or incomplete

Action:
- rebuild or re-copy the portable folder

### Insufficient VRAM for large-v3

Meaning:
- the target GPU does not meet the minimum supported profile

Action:
- use a stronger GPU PC

## 4) Logs

The GUI writes:

- a session log in the temp directory
- a per-run log with a unique `run_id`

When troubleshooting:
- copy the error message from the GUI
- attach the run log path
- attach `portable-manifest.txt`

## 5) Check an input

Use `--audio-probe <file> --output-json probe.json` to check a first decoded frame without running Whisper. Check the original file name, selected stream and Direct decoding or Converted entry in the run log for a real transcription. When Keep temporary audio files is checked, the log prints the retained audio directory after completion.

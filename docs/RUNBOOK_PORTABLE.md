# Portable Runbook

## 1) Verify the folder

The portable folder must contain:

- `TranscriptGpuApp.exe`
- `models\large-v3\model.bin`
- `app\transcribe\assets\std.rnnn`
- CUDA DLLs (`cublas64_12.dll`, `cudnn64_9.dll`, `cudart64_12.dll`)

## 2) Verify the target PC

Required:

- Windows 10/11
- NVIDIA CUDA-capable GPU
- enough VRAM for `large-v3`

Recommended first command:

```powershell
.\TranscriptGpuApp.exe --env-report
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
- `models\large-v3` is absent or incomplete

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

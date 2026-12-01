# V03 validation

## Environment

Validation ran on the local Windows workstation with an NVIDIA RTX A5000 Laptop GPU, 16 GB VRAM and driver 596.52. The build environment was Python 3.11.9, PyAV 17.0.0 (FFmpeg 8.0.1), faster-whisper 1.2.1, CTranslate2 4.7.1, PyInstaller 6.19.0, Torch and Torchaudio 2.11.0+cu128, and DeepFilterNet 0.5.6. GPU runs used large-v3, CUDA float16 and a short local Windows System.Speech sample with three spoken sentences. No recordings or output logs are published in Git.

## Evidence

| Check | Result | Observation |
| --- | --- | --- |
| V02 baseline suite | PASS | 56 tests |
| V02 MP3 portable GPU | PASS | RAW had text. Quad had 4/4 branches with text and status `ok`. Quad + AI had 6/6 with text and status `ok`. |
| V03 pytest | PASS | 81 passed in final source run. Includes bounded Python allocation during a 180-second, 48 kHz stereo WAV conversion, PCM duration and video offset, keep and cleanup, same-stem concurrent output, and isolated GUI probe. |
| V03 development PyAV decode | PASS | Full frame decoding for 26 generated inputs. See [format matrix](../AUDIO_FORMAT_SUPPORT.md). |
| V03 development GPU | PASS | MP3 RAW / Quad / Quad + AI, AAC M4A RAW / Quad / Quad + AI, ALAC M4A / WAV / FLAC / MP4 / MPEG-PS RAW. Multi-track M4A RAW and Quad used the second, default speech track. |
| V03 portable auto-validator | PASS | `Ready: YES`, exit 0. Frozen CUDA, both bundled models, VAD, DeepFilterNet imports and real WAV decode were checked. |
| V03 portable GUI launch | PASS | Window opened as `Transcript GPU App V03 (Whisper large-v3)`. |
| V03 portable decoder probes | PASS | First audio frame for all 26 generated inputs. No-audio, empty and corrupt files returned the expected errors. |
| V03 portable GPU | PASS | Ten runs with real output. MP3 RAW / Quad / Quad + AI, M4A AAC RAW / Quad + AI, M4A ALAC RAW, WAV RAW, FLAC RAW, MP4 RAW and multi-track M4A RAW. |
| V03 portable GUI helper cancellation and Keep temporary audio | PASS | Two-track RAW kept the shared PCM WAV after success. Cancellation during conversion of a ten-minute source returned exit 2, removed the temporary audio directory and published no transcript. |
| Relocated portable copy | PASS | Full copy under a separate temporary path with Czech characters and spaces. Environment report, bundled CUDA/AI/models, PCM WAV self-test and GPU M4A AAC RAW all passed. |
| Second physical CUDA PC | NOT TESTED | One CUDA workstation was available. |
| Redistribution clearance | NOT TESTED | The bundle has license texts and a provenance notice. Exact corresponding source and complete dependency notices remain open. |

## Six-branch acceptance

The four AI-enabled runs below produced real transcript text for all three speech passages in each branch. The Markdown profile status was `ok` in every branch, and the run logs recorded both DeepFilterNet subprocesses completing successfully.

| Branch | Dev MP3 | Dev M4A AAC | Portable MP3 | Portable M4A AAC |
| --- | --- | --- | --- | --- |
| ENHANCED | PASS | PASS | PASS | PASS |
| UNIVERSAL | PASS | PASS | PASS | PASS |
| FAR_FIELD | PASS | PASS | PASS | PASS |
| MEETING | PASS | PASS | PASS | PASS |
| AI_UNIVERSAL | PASS | PASS | PASS | PASS |
| AI_FAR_FIELD | PASS | PASS | PASS | PASS |

Development and portable evidence is local under `%TEMP%\transcript-v03-validation` and the auto-validator report is in `dist\TranscriptGpuApp_V03\portable-manifest.txt`. A development-only experimental FFmpeg option triggered a native fault when probing MPEG-PS. The final implementation uses PyAV's secondary-open callback instead. Both final development and frozen probes accepted MPEG-PS.

# V03 audio format support

V03 identifies the container and codec with PyAV 17.0.0 and FFmpeg 8.0.1. The picker uses file extensions for convenience. All files accepts media with an unfamiliar extension when the content can be read. An input must be a self-contained filesystem file. It cannot reference separate media via a playlist. A video needs an audio stream.

## Tested combinations

Development applies to the installed Python environment. Portable means successful decoding of at least one audio frame from the frozen EXE. The full speech test and branch results are listed in [V03 validation](releases/V03_VALIDATION.md).

| File extension | Container / audio decoder | Development | Portable |
| --- | --- | --- | --- |
| MP3, including uppercase | MP3 / MP3 (mp3float) | PASS | PASS |
| M4A | ISO BMFF / AAC | PASS | PASS |
| M4A | ISO BMFF / ALAC | PASS | PASS |
| WAV | RIFF WAVE / PCM s16le | PASS | PASS |
| FLAC | FLAC / FLAC | PASS | PASS |
| AAC | ADTS / AAC | PASS | PASS |
| OGG | Ogg / Vorbis | PASS | PASS |
| OGG, OPUS | Ogg / Opus | PASS | PASS |
| WMA | ASF / WMA v2 | PASS | PASS |
| AIFF, AIF | AIFF / PCM s16be | PASS | PASS |
| M4B | ISO BMFF / AAC | PASS | PASS |
| AMR | AMR / AMR-NB | PASS | PASS |
| 3GP | ISO BMFF / AAC | PASS | PASS |
| CAF | CAF / PCM s16le | PASS | PASS |
| AC3 | AC-3 elementary / AC-3 | PASS | PASS |
| MP2 | MPEG audio elementary / MP2 | PASS | PASS |
| MP4, MOV, M4V | ISO BMFF or QuickTime / AAC | PASS | PASS |
| MKV, WEBM | Matroska or WebM / Opus | PASS | PASS |
| AVI | AVI / MP3 | PASS | PASS |
| MPEG, MPG | MPEG-PS / MP2 | PASS | PASS |

The table describes specific samples. Other codecs in the same container, encrypted media and inputs that change codec parameters midstream are unverified. For new recordings, PCM WAV, FLAC or ALAC preserve the recording without an additional lossy encoding. For existing recordings, use the original file.

## Direct input and temporary PCM

The first stream marked default wins. If no audio stream is marked default, the first audio stream wins. The log shows the original container, decoder and selected stream's zero-based index across all streams. All compare branches share that selection.

The tested single-track combinations run directly with ordinary layouts and without a material video audio offset. V03 writes one shared WAV when the selected track differs from the first audio track, the video has a later audio start, a channel layout needs adaptation, or a demuxer requires an isolated PCM input. Audio conversion writes PCM signed 16-bit little-endian, preserves the original sample rate and preserves a supported original layout. An unmapped layout with more than two channels is mixed to stereo. The log describes the relevant conversion and its output parameters. Quad Compare still uses separate WAV files as part of its established preprocessing profiles.

WAV conversion streams frames and checks the temporary drive. Estimate space as duration × sampling rate × channels × 2 bytes. One hour of 48 kHz stereo requires about 691 MB for the shared WAV, plus any Compare files. A classic WAV near 4 GiB requires splitting the input. Successful runs retain files only when Keep temporary audio files is checked. Cancelling or failing a job triggers cleanup.

Container durations can be estimates, especially for raw ADTS AAC. The transcription engine reports the decoded duration when available. Converted video preserves its leading audio offset and detectable positive gaps. The decoder and WAV conversion operate on bounded chunks. Whisper still loads the decoded waveform for transcription, so long-run memory limits also depend on faster-whisper and its model.

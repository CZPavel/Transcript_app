from __future__ import annotations

import argparse
import json
import sys
import tempfile
import wave
from dataclasses import asdict
from pathlib import Path

from app.transcribe.env import build_environment_report_lines, inspect_runtime_environment


def _write_diagnostic(payload: dict, output_json: str | None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if output_json:
        Path(output_json).write_text(text + "\n", encoding="utf-8")
    elif sys.stdout is not None:
        print(text)


def _audio_diagnostic(path: Path) -> dict:
    from app.transcribe.audio import audio_runtime_info, probe_audio

    try:
        runtime = audio_runtime_info()
    except Exception as exc:
        runtime = {"backend": "PyAV / FFmpeg", "error": str(exc)}
    try:
        return {"ok": True, "input": str(path), "metadata": asdict(probe_audio(path)), "runtime": runtime}
    except Exception as exc:
        return {"ok": False, "input": str(path), "error": str(exc), "runtime": runtime}


if __name__ == "__main__":
    if any(flag in sys.argv[1:] for flag in ("--env-report", "--audio-probe", "--audio-self-test")):
        parser = argparse.ArgumentParser()
        parser.add_argument("--env-report", action="store_true")
        parser.add_argument("--audio-probe")
        parser.add_argument("--audio-self-test", action="store_true")
        parser.add_argument("--json", action="store_true")
        parser.add_argument("--output-json")
        args = parser.parse_args(sys.argv[1:])
        if args.audio_probe:
            result = _audio_diagnostic(Path(args.audio_probe))
            _write_diagnostic(result, args.output_json)
            raise SystemExit(0 if result["ok"] else 2)
        if args.audio_self_test:
            with tempfile.TemporaryDirectory(prefix="transcript-audio-test-") as temp_dir:
                path = Path(temp_dir) / "test.wav"
                with wave.open(str(path), "wb") as audio:
                    audio.setnchannels(1)
                    audio.setsampwidth(2)
                    audio.setframerate(16000)
                    audio.writeframes(b"\x00\x00" * 1600)
                result = _audio_diagnostic(path)
            _write_diagnostic(result, args.output_json)
            raise SystemExit(0 if result["ok"] else 2)
        from app.transcribe.audio import audio_runtime_info

        environment = inspect_runtime_environment()
        if args.json or args.output_json:
            payload = asdict(environment)
            try:
                payload["audio_runtime"] = audio_runtime_info()
            except Exception as exc:
                payload["audio_runtime"] = {"backend": "PyAV / FFmpeg", "error": str(exc)}
            _write_diagnostic(payload, args.output_json)
        elif sys.stdout is not None:
            print("\n".join(build_environment_report_lines(environment)))
        raise SystemExit(0 if environment.ready else 2)
    if "--preprocess-helper" in sys.argv[1:]:
        from app.transcribe.preprocessing import run_preprocess_helper_cli

        raise SystemExit(run_preprocess_helper_cli(sys.argv[1:]))
    if "--ai-enhance-helper" in sys.argv[1:]:
        from app.transcribe.ai_enhancement import run_ai_enhance_helper_cli

        raise SystemExit(run_ai_enhance_helper_cli(sys.argv[1:]))
    if "--worker-helper" in sys.argv[1:]:
        from app.transcribe.helper_cli import run_worker_helper_cli

        raise SystemExit(run_worker_helper_cli(sys.argv[1:]))
    from app.transcribe_gui import run_gui

    run_gui()

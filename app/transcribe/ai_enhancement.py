from __future__ import annotations

import argparse
import importlib
import json
import subprocess
import sys
import time
import types
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .debug_utils import append_debug_log, build_python_subprocess_env, ensure_utf8_stdio
from .runtime_paths import resolve_deepfilternet_model_source
from .types import ModelResolution


DEFAULT_AI_ENHANCEMENT_MODEL = "DeepFilterNet3"
REQUIRED_DF_MODULES: tuple[str, ...] = (
    "df.enhance",
    "df.model",
    "df.deepfilternet3",
)


@dataclass(slots=True)
class AiEnhancementResult:
    output_path: Path
    backend: str
    elapsed_seconds: float
    model_resolution: ModelResolution


@dataclass(slots=True)
class DeepFilterNetRuntimeProbe:
    ready: bool
    errors: tuple[str, ...] = ()


def ensure_torchaudio_compat_shim() -> None:
    try:
        import torchaudio  # type: ignore
    except Exception:
        return
    if "torchaudio.backend.common" in sys.modules:
        return
    shim = types.ModuleType("torchaudio.backend.common")
    audio_metadata = getattr(torchaudio, "AudioMetaData", object)
    shim.AudioMetaData = audio_metadata
    sys.modules["torchaudio.backend.common"] = shim


def probe_deepfilternet_runtime() -> DeepFilterNetRuntimeProbe:
    errors: list[str] = []
    try:
        ensure_torchaudio_compat_shim()
    except Exception as exc:
        errors.append(f"Failed to install torchaudio compatibility shim: {exc}")
        return DeepFilterNetRuntimeProbe(ready=False, errors=tuple(errors))
    for module_name in REQUIRED_DF_MODULES:
        try:
            importlib.import_module(module_name)
        except Exception as exc:
            errors.append(f"Required DeepFilterNet module missing or broken: {module_name} ({exc})")
    return DeepFilterNetRuntimeProbe(ready=not errors, errors=tuple(errors))


def build_ai_enhance_subprocess_command(
    *,
    input_path: Path,
    output_path: Path,
    model_dir: str = "",
    run_id: str = "",
    debug_log_path: str = "",
) -> list[str]:
    argv = [sys.executable]
    if getattr(sys, "frozen", False):
        argv.append("--ai-enhance-helper")
    else:
        argv.extend(["-m", "app.transcribe_main", "--ai-enhance-helper"])
    argv.extend(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ]
    )
    if model_dir:
        argv.extend(["--model-dir", model_dir])
    if run_id:
        argv.extend(["--run-id", run_id])
    if debug_log_path:
        argv.extend(["--debug-log-path", debug_log_path])
    return argv


def enhance_audio_with_deepfilternet(
    *,
    input_path: Path,
    output_path: Path,
    model_dir: str = "",
) -> AiEnhancementResult:
    started = time.monotonic()
    runtime_probe = probe_deepfilternet_runtime()
    if not runtime_probe.ready:
        raise RuntimeError("; ".join(runtime_probe.errors))

    import torch  # type: ignore
    import numpy as np  # type: ignore
    import torchaudio as ta  # type: ignore
    from df import enhance, init_df  # type: ignore
    from df.model import ModelParams  # type: ignore

    resolution = (
        ModelResolution(resolved_path=model_dir, source_kind="env", local_only=True)
        if model_dir
        else resolve_deepfilternet_model_source(DEFAULT_AI_ENHANCEMENT_MODEL)
    )
    if not resolution.resolved_path or resolution.source_kind == "alias":
        raise RuntimeError("DeepFilterNet model directory is not available locally.")
    if not torch.cuda.is_available():
        raise RuntimeError("DeepFilterNet GPU runtime is not available (torch.cuda.is_available() == False).")

    model, df_state, _suffix = init_df(
        model_base_dir=resolution.resolved_path,
        log_file=None,
        config_allow_defaults=True,
    )
    target_sr = int(ModelParams().sr)
    with wave.open(str(input_path), "rb") as wav_file:
        channel_count = wav_file.getnchannels()
        sample_width = wav_file.getsampwidth()
        sample_rate = int(wav_file.getframerate())
        if sample_width != 2:
            raise RuntimeError(f"DeepFilterNet helper expects 16-bit PCM WAV input, got sample_width={sample_width}.")
        pcm_bytes = wav_file.readframes(wav_file.getnframes())

    pcm = np.frombuffer(pcm_bytes, dtype="<i2").astype("float32")
    if channel_count > 1:
        pcm = pcm.reshape(-1, channel_count).mean(axis=1)
    audio = torch.from_numpy(pcm).unsqueeze(0) / 32768.0
    if int(sample_rate) != target_sr:
        audio = ta.functional.resample(audio, int(sample_rate), target_sr)

    enhanced = enhance(model, df_state, audio, pad=True)
    if target_sr != int(sample_rate):
        enhanced = ta.functional.resample(enhanced.cpu(), target_sr, int(sample_rate))
    else:
        enhanced = enhanced.cpu()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pcm_out = enhanced.squeeze(0).clamp(-1.0, 1.0).mul(32767.0).round().to(torch.int16).numpy()
    with wave.open(str(output_path), "wb") as wav_out:
        wav_out.setnchannels(1)
        wav_out.setsampwidth(2)
        wav_out.setframerate(int(sample_rate))
        wav_out.writeframes(pcm_out.astype("<i2").tobytes())
    return AiEnhancementResult(
        output_path=output_path,
        backend="DeepFilterNet",
        elapsed_seconds=time.monotonic() - started,
        model_resolution=resolution,
    )


def run_ai_enhance_subprocess(
    *,
    input_path: Path,
    output_path: Path,
    progress_callback: Callable[[float], None] | None = None,
    stop_callback: Callable[[], None] | None = None,
    run_id: str = "",
    debug_log_path: str = "",
) -> AiEnhancementResult:
    started = time.monotonic()
    resolution = resolve_deepfilternet_model_source(DEFAULT_AI_ENHANCEMENT_MODEL)
    cmd = build_ai_enhance_subprocess_command(
        input_path=input_path,
        output_path=output_path,
        model_dir=resolution.resolved_path if resolution.source_kind != "alias" else "",
        run_id=run_id,
        debug_log_path=debug_log_path,
    )
    append_debug_log(
        debug_log_path,
        f"Starting AI enhance helper input={input_path} output={output_path}",
        run_id=run_id,
        source="ai-parent",
    )
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=build_python_subprocess_env(),
    )
    try:
        while True:
            if stop_callback:
                stop_callback()
            if progress_callback:
                progress_callback(time.monotonic() - started)
            ret = proc.poll()
            if ret is not None:
                break
            time.sleep(0.25)
    except Exception:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise

    stdout, stderr = proc.communicate()
    append_debug_log(
        debug_log_path,
        f"AI helper finished returncode={proc.returncode}",
        run_id=run_id,
        source="ai-parent",
    )
    if proc.returncode != 0:
        err_text = (stderr or stdout or "AI enhancement helper failed").strip()
        append_debug_log(
            debug_log_path,
            f"AI helper error: {err_text}",
            run_id=run_id,
            source="ai-parent",
        )
        raise RuntimeError(f"DeepFilterNet subprocess failed: {err_text}")
    payload_line = next(
        (line.strip() for line in reversed(stdout.splitlines()) if line.strip().startswith("{") and line.strip().endswith("}")),
        "",
    )
    if not payload_line:
        append_debug_log(
            debug_log_path,
            f"AI helper stdout did not contain a JSON payload. stdout={stdout!r} stderr={stderr!r}",
            run_id=run_id,
            source="ai-parent",
        )
        raise RuntimeError("DeepFilterNet subprocess returned no JSON payload.")
    payload = json.loads(payload_line)
    return AiEnhancementResult(
        output_path=Path(payload["output_path"]),
        backend=str(payload["backend"]),
        elapsed_seconds=float(payload["elapsed_seconds"]),
        model_resolution=ModelResolution(
            resolved_path=str(payload["model_resolution"]["resolved_path"]),
            source_kind=str(payload["model_resolution"]["source_kind"]),
            local_only=bool(payload["model_resolution"]["local_only"]),
        ),
    )


def run_ai_enhance_helper_cli(argv: list[str] | None = None) -> int:
    ensure_utf8_stdio()
    parser = argparse.ArgumentParser()
    parser.add_argument("--ai-enhance-helper", action="store_true")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-dir", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--debug-log-path", default="")
    args = parser.parse_args(argv)

    append_debug_log(
        args.debug_log_path,
        f"AI helper starting input={args.input} output={args.output}",
        run_id=args.run_id,
        source="ai-helper",
    )
    result = enhance_audio_with_deepfilternet(
        input_path=Path(args.input).resolve(),
        output_path=Path(args.output).resolve(),
        model_dir=args.model_dir,
    )
    payload = {
        "output_path": str(result.output_path),
        "backend": result.backend,
        "elapsed_seconds": result.elapsed_seconds,
        "model_resolution": {
            "resolved_path": result.model_resolution.resolved_path,
            "source_kind": result.model_resolution.source_kind,
            "local_only": result.model_resolution.local_only,
        },
    }
    append_debug_log(
        args.debug_log_path,
        f"AI helper completed backend={result.backend} model={result.model_resolution.resolved_path}",
        run_id=args.run_id,
        source="ai-helper",
    )
    print(json.dumps(payload, ensure_ascii=True), flush=True)
    return 0

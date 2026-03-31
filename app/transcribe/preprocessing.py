from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from itertools import chain
from pathlib import Path
from typing import Callable

import av

from .debug_utils import append_debug_log, build_python_subprocess_env, ensure_utf8_stdio
from .preprocess_profiles import get_preprocess_profile
from .runtime_paths import ffmpeg_escape_filter_path, resolve_arnndn_model_asset
from .types import (
    PREPROCESS_PROFILE_OFF,
    PREPROCESS_PROFILE_SPEECH_ENHANCE,
    PreprocessPlan,
    PreprocessResult,
)


def build_preprocess_plan(
    *,
    enabled: bool,
    profile: str,
    arnndn_model_path: Path | None = None,
) -> PreprocessPlan:
    if not enabled or profile == PREPROCESS_PROFILE_OFF:
        return PreprocessPlan(enabled=False, profile=PREPROCESS_PROFILE_OFF)

    profile_def = get_preprocess_profile(profile)
    if not profile_def.direct_preprocess_supported:
        raise ValueError(f"Profile does not support direct preprocessing: {profile}")

    chain_parts = list(profile_def.pre_filters)
    degraded = False
    arnndn_path = arnndn_model_path or resolve_arnndn_model_asset()
    if profile_def.arnndn_mix is not None and arnndn_path is not None and arnndn_path.exists():
        escaped = ffmpeg_escape_filter_path(arnndn_path)
        chain_parts.append(f"arnndn=m={escaped}:mix={profile_def.arnndn_mix:.2f}")
        used_arnndn = True
        arnndn_path_str = str(arnndn_path.resolve())
    else:
        used_arnndn = False
        arnndn_path_str = ""
        degraded = profile_def.arnndn_mix is not None
    chain_parts.extend(profile_def.post_filters)
    effective_chain = ",".join(chain_parts)

    return PreprocessPlan(
        enabled=True,
        profile=profile,
        filter_chain=profile_def.filter_chain_template,
        effective_filter_chain=effective_chain,
        arnndn_model_path=arnndn_path_str,
        used_arnndn=used_arnndn,
        degraded=degraded,
    )


def create_job_temp_dir(prefix: str = "transcribe-pre-") -> Path:
    return Path(tempfile.mkdtemp(prefix=prefix))


def cleanup_job_temp_dir(path: Path | None) -> None:
    if path is None or not path.exists():
        return
    shutil.rmtree(path, ignore_errors=True)


def build_preprocess_subprocess_command(
    *,
    input_path: Path,
    output_path: Path,
    profile: str,
    arnndn_model_path: str = "",
    run_id: str = "",
    debug_log_path: str = "",
) -> list[str]:
    argv = [
        sys.executable,
    ]
    if getattr(sys, "frozen", False):
        argv.append("--preprocess-helper")
    else:
        argv.extend(["-m", "app.transcribe_main", "--preprocess-helper"])
    argv.extend(
        [
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--profile",
            profile,
        ]
    )
    if arnndn_model_path:
        argv.extend(["--arnndn-model", arnndn_model_path])
    if run_id:
        argv.extend(["--run-id", run_id])
    if debug_log_path:
        argv.extend(["--debug-log-path", debug_log_path])
    return argv


def preprocess_audio_to_wav(
    *,
    input_path: Path,
    temp_dir: Path,
    plan: PreprocessPlan,
    audio_duration: float | None,
    progress_callback: Callable[[float, float], None] | None = None,
    stop_callback: Callable[[], None] | None = None,
) -> PreprocessResult:
    if not plan.enabled:
        return PreprocessResult(output_path=input_path, plan=plan, elapsed_seconds=0.0)

    started = time.monotonic()
    output_path = temp_dir / f"{input_path.stem}.enhanced.wav"
    in_container = av.open(str(input_path))
    out_container = None
    try:
        in_stream = next(stream for stream in in_container.streams if stream.type == "audio")
        frames = in_container.decode(in_stream)
        first_frame = next(frames, None)
        if first_frame is None:
            raise RuntimeError("Audio preprocessing failed: no audio frames decoded.")

        out_container = av.open(str(output_path), "w")
        out_stream = out_container.add_stream("pcm_s16le", rate=first_frame.sample_rate)
        out_stream.layout = first_frame.layout.name

        graph = av.filter.Graph()
        abuffer = graph.add_abuffer(
            sample_rate=first_frame.sample_rate,
            format=first_frame.format.name,
            layout=first_frame.layout.name,
            time_base=in_stream.time_base,
        )
        previous = abuffer
        for filter_spec in plan.effective_filter_chain.split(","):
            name, _, args = filter_spec.partition("=")
            ctx = graph.add(name, args)
            previous.link_to(ctx)
            previous = ctx
        sink = graph.add("abuffersink")
        previous.link_to(sink)
        graph.configure()

        processed_seconds = 0.0
        last_emit = 0.0

        def _push_and_drain(frame) -> None:
            nonlocal processed_seconds, last_emit
            graph.push(frame)
            processed_seconds += float(frame.samples) / float(max(frame.sample_rate, 1))
            while True:
                try:
                    filtered = graph.pull()
                except av.error.BlockingIOError:
                    break
                for packet in out_stream.encode(filtered):
                    out_container.mux(packet)
            now = time.monotonic()
            if progress_callback and (now - last_emit >= 0.5):
                progress_callback(processed_seconds, now - started)
                last_emit = now

        for frame in chain([first_frame], frames):
            if stop_callback:
                stop_callback()
            _push_and_drain(frame)

        for packet in out_stream.encode(None):
            out_container.mux(packet)
        if progress_callback:
            progress_callback(audio_duration or processed_seconds, time.monotonic() - started)

        return PreprocessResult(
            output_path=output_path,
            plan=plan,
            elapsed_seconds=time.monotonic() - started,
        )
    finally:
        if out_container is not None:
            out_container.close()
        in_container.close()


def run_preprocess_subprocess(
    *,
    input_path: Path,
    temp_dir: Path,
    plan: PreprocessPlan,
    audio_duration: float | None,
    progress_callback: Callable[[float, float], None] | None = None,
    stop_callback: Callable[[], None] | None = None,
    run_id: str = "",
    debug_log_path: str = "",
) -> PreprocessResult:
    if not plan.enabled:
        return PreprocessResult(output_path=input_path, plan=plan, elapsed_seconds=0.0)

    started = time.monotonic()
    output_path = temp_dir / f"{input_path.stem}.enhanced.wav"
    cmd = build_preprocess_subprocess_command(
        input_path=input_path,
        output_path=output_path,
        profile=plan.profile,
        arnndn_model_path=plan.arnndn_model_path,
        run_id=run_id,
        debug_log_path=debug_log_path,
    )
    append_debug_log(
        debug_log_path,
        f"Starting preprocess helper input={input_path} output={output_path}",
        run_id=run_id,
        source="preprocess-parent",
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
                progress_callback(0.0, time.monotonic() - started)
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
        f"Preprocess helper finished returncode={proc.returncode}",
        run_id=run_id,
        source="preprocess-parent",
    )
    if proc.returncode != 0:
        err_text = (stderr or stdout or "preprocess helper failed").strip()
        append_debug_log(
            debug_log_path,
            f"Preprocess helper error: {err_text}",
            run_id=run_id,
            source="preprocess-parent",
        )
        raise RuntimeError(f"Speech enhancement subprocess failed: {err_text}")
    payload = json.loads(stdout.strip())
    effective_plan = PreprocessPlan(
        enabled=bool(payload["enabled"]),
        profile=str(payload["profile"]),
        filter_chain=str(payload.get("filter_chain", "")),
        effective_filter_chain=str(payload.get("effective_filter_chain", "")),
        arnndn_model_path=str(payload.get("arnndn_model_path", "")),
        used_arnndn=bool(payload.get("used_arnndn", False)),
        degraded=bool(payload.get("degraded", False)),
    )
    return PreprocessResult(
        output_path=Path(payload["output_path"]),
        plan=effective_plan,
        elapsed_seconds=float(payload["elapsed_seconds"]),
    )


def run_preprocess_helper_cli(argv: list[str] | None = None) -> int:
    ensure_utf8_stdio()
    parser = argparse.ArgumentParser()
    parser.add_argument("--preprocess-helper", action="store_true")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--profile", default=PREPROCESS_PROFILE_SPEECH_ENHANCE)
    parser.add_argument("--arnndn-model", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--debug-log-path", default="")
    args = parser.parse_args(argv)

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    arnndn_model = Path(args.arnndn_model).resolve() if args.arnndn_model else None
    append_debug_log(
        args.debug_log_path,
        f"Preprocess helper starting input={args.input} output={args.output}",
        run_id=args.run_id,
        source="preprocess-helper",
    )
    plan = build_preprocess_plan(enabled=True, profile=args.profile, arnndn_model_path=arnndn_model)
    started = time.monotonic()
    result = preprocess_audio_to_wav(
        input_path=Path(args.input).resolve(),
        temp_dir=output_path.parent,
        plan=plan,
        audio_duration=None,
    )
    if result.output_path.resolve() != output_path:
        if output_path.exists():
            output_path.unlink()
        result.output_path.replace(output_path)
        result = PreprocessResult(output_path=output_path, plan=result.plan, elapsed_seconds=result.elapsed_seconds)
    payload = {
        "enabled": result.plan.enabled,
        "profile": result.plan.profile,
        "filter_chain": result.plan.filter_chain,
        "effective_filter_chain": result.plan.effective_filter_chain,
        "arnndn_model_path": result.plan.arnndn_model_path,
        "used_arnndn": result.plan.used_arnndn,
        "degraded": result.plan.degraded,
        "output_path": str(result.output_path),
        "elapsed_seconds": max(result.elapsed_seconds, time.monotonic() - started),
    }
    append_debug_log(
        args.debug_log_path,
        f"Preprocess helper completed used_arnndn={result.plan.used_arnndn} degraded={result.plan.degraded}",
        run_id=args.run_id,
        source="preprocess-helper",
    )
    print(json.dumps(payload, ensure_ascii=True), flush=True)
    return 0

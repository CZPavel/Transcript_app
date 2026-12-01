from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from pathlib import Path

from .types import RUN_MODE_QUAD_COMPARE, RUN_MODE_SINGLE_RAW, RUN_MODE_TRIPLE_COMPARE


def format_seconds_compact(seconds: float) -> str:
    value = max(0.0, float(seconds))
    return f"{value:.1f}"


def format_human_duration(seconds: float | None) -> str:
    if seconds is None:
        return "unknown"
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def format_seconds_markdown_timestamp(seconds: float) -> str:
    value = max(0.0, float(seconds))
    total_ms = int(round(value * 1000.0))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def format_bytes_human(size_bytes: int) -> str:
    value = float(max(0, int(size_bytes)))
    units = ["B", "KB", "MB", "GB", "TB"]
    idx = 0
    while value >= 1024.0 and idx < len(units) - 1:
        value /= 1024.0
        idx += 1
    if idx == 0:
        return f"{int(value)} {units[idx]}"
    return f"{value:.1f} {units[idx]}"


def format_raw_segment_line(start_seconds: float, end_seconds: float, text: str) -> str:
    start = format_seconds_compact(start_seconds)
    end = format_seconds_compact(end_seconds)
    clean_text = (text or "").strip()
    return f"[{start}-{end}] {clean_text}"


def build_output_path(input_path: Path, output_dir: Path) -> Path:
    return output_dir / f"{input_path.stem}.transcript.raw.large-v3-gpu.txt"


def build_quad_compare_output_path(input_path: Path, output_dir: Path) -> Path:
    return output_dir / f"{input_path.stem}.quad_compare.md"


def build_primary_output_path(input_path: Path, output_dir: Path, run_mode: str = RUN_MODE_SINGLE_RAW) -> Path:
    if run_mode in {RUN_MODE_QUAD_COMPARE, RUN_MODE_TRIPLE_COMPARE}:
        return build_quad_compare_output_path(input_path, output_dir)
    return build_output_path(input_path, output_dir)


def publish_transcript(
    input_path: Path,
    output_dir: Path,
    run_mode: str,
    partial_path: Path,
    lines: Iterable[str],
    stop_callback: Callable[[], None],
) -> Path:
    primary = build_primary_output_path(input_path, output_dir, run_mode)
    ending = primary.name[len(input_path.stem):]
    source_label = input_path.suffix.lower().lstrip(".") or "audio"
    try:
        with partial_path.open("x", encoding="utf-8") as output:
            output.writelines(lines)
        candidate = primary
        number = 1
        while True:
            stop_callback()
            try:
                # Windows rename and POSIX hard linking both publish atomically without overwriting.
                if os.name == "nt":
                    partial_path.rename(candidate)
                else:
                    os.link(partial_path, candidate)
                return candidate
            except FileExistsError:
                disambiguator = source_label if number == 1 else f"{source_label}-{number}"
                candidate = output_dir / f"{input_path.stem}.{disambiguator}{ending}"
                number += 1
    finally:
        partial_path.unlink(missing_ok=True)

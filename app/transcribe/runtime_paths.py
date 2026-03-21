from __future__ import annotations

import os
import sys
from pathlib import Path

from .types import DEFAULT_MODEL_NAME, ModelResolution


def resolve_packaged_root() -> Path:
    if hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS")).resolve()
    return Path(__file__).resolve().parents[2]


def resolve_transcribe_asset(name: str) -> Path:
    candidates = [
        resolve_packaged_root() / "app" / "transcribe" / "assets" / name,
        Path(__file__).resolve().parent / "assets" / name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[-1].resolve()


def resolve_arnndn_model_asset() -> Path | None:
    env_path = os.environ.get("TRANSCRIBE_ARNNDN_MODEL", "").strip()
    if env_path:
        path = Path(env_path).expanduser()
        if path.exists():
            return path.resolve()
    asset = resolve_transcribe_asset("std.rnnn")
    if asset.exists():
        return asset
    return None


def known_model_cache_candidates(model_name: str = DEFAULT_MODEL_NAME) -> list[Path]:
    home = Path.home()
    candidates = [
        Path(os.environ.get("TRANSCRIBE_MODEL_DIR", "")).expanduser() if os.environ.get("TRANSCRIBE_MODEL_DIR") else None,
        home / ".cache" / f"faster-whisper-{model_name}-direct",
    ]
    hf_root = home / ".cache" / "huggingface" / "hub" / f"models--Systran--faster-whisper-{model_name}" / "snapshots"
    if hf_root.exists():
        for child in sorted(hf_root.iterdir(), reverse=True):
            candidates.append(child)
    result: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        if not candidate:
            continue
        candidate = candidate.resolve()
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(candidate)
    return result


def resolve_model_source(model_name: str = DEFAULT_MODEL_NAME) -> ModelResolution:
    for candidate in known_model_cache_candidates(model_name):
        if candidate.exists() and (candidate / "model.bin").exists():
            source_kind = "env" if os.environ.get("TRANSCRIBE_MODEL_DIR", "").strip() and candidate == Path(os.environ["TRANSCRIBE_MODEL_DIR"]).expanduser().resolve() else "known_cache"
            return ModelResolution(
                resolved_path=str(candidate),
                source_kind=source_kind,
                local_only=True,
            )
    return ModelResolution(
        resolved_path=model_name,
        source_kind="alias",
        local_only=False,
    )


def ffmpeg_escape_filter_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:")

from __future__ import annotations

import os
import sys
from pathlib import Path

from .types import DEFAULT_MODEL_NAME, ModelResolution


def resolve_portable_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def resolve_packaged_root() -> Path:
    if hasattr(sys, "_MEIPASS"):
        return Path(getattr(sys, "_MEIPASS")).resolve()
    return resolve_portable_root()


def resolve_transcribe_asset(name: str) -> Path:
    candidates = [
        resolve_portable_root() / "app" / "transcribe" / "assets" / name,
        resolve_packaged_root() / "app" / "transcribe" / "assets" / name,
        Path(__file__).resolve().parent / "assets" / name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[-1].resolve()


def resolve_faster_whisper_asset(name: str) -> Path:
    candidates = [
        resolve_portable_root() / "faster_whisper" / "assets" / name,
        resolve_packaged_root() / "faster_whisper" / "assets" / name,
    ]
    try:
        import faster_whisper  # type: ignore

        candidates.append(Path(faster_whisper.__file__).resolve().parent / "assets" / name)
    except Exception:
        pass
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


def bundled_model_candidates(model_name: str = DEFAULT_MODEL_NAME) -> list[Path]:
    roots = [resolve_portable_root(), resolve_packaged_root()]
    result: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        for candidate in (
            root / "models" / model_name,
            root / "models" / "large-v3",
            root / "app" / "transcribe" / "models" / model_name,
        ):
            key = str(candidate.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            result.append(candidate.resolve())
    return result


def known_model_cache_candidates(model_name: str = DEFAULT_MODEL_NAME) -> list[Path]:
    home = Path.home()
    candidates = [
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
    for candidate in bundled_model_candidates(model_name):
        if candidate.exists() and (candidate / "model.bin").exists():
            return ModelResolution(
                resolved_path=str(candidate),
                source_kind="bundled_portable",
                local_only=True,
            )
    env_model_dir = os.environ.get("TRANSCRIBE_MODEL_DIR", "").strip()
    if env_model_dir:
        candidate = Path(env_model_dir).expanduser().resolve()
        if candidate.exists() and (candidate / "model.bin").exists():
            return ModelResolution(
                resolved_path=str(candidate),
                source_kind="env",
                local_only=True,
            )
    for candidate in known_model_cache_candidates(model_name):
        if candidate.exists() and (candidate / "model.bin").exists():
            return ModelResolution(
                resolved_path=str(candidate),
                source_kind="known_cache",
                local_only=True,
            )
    return ModelResolution(
        resolved_path=model_name,
        source_kind="alias",
        local_only=False,
    )


def bundled_deepfilternet_model_candidates(model_name: str = "DeepFilterNet3") -> list[Path]:
    roots = [resolve_portable_root(), resolve_packaged_root()]
    result: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        for candidate in (
            root / "models" / "deepfilternet" / model_name,
            root / "models" / model_name,
            root / "_internal" / "models" / "deepfilternet" / model_name,
        ):
            key = str(candidate.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            result.append(candidate.resolve())
    return result


def known_deepfilternet_model_cache_candidates(model_name: str = "DeepFilterNet3") -> list[Path]:
    local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
    candidates: list[Path] = []
    if local_app_data:
        candidates.append(Path(local_app_data) / "DeepFilterNet" / "DeepFilterNet" / "Cache" / model_name)
    result: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)
        result.append(candidate)
    return result


def resolve_deepfilternet_model_source(model_name: str = "DeepFilterNet3") -> ModelResolution:
    for candidate in bundled_deepfilternet_model_candidates(model_name):
        if candidate.exists() and (candidate / "config.ini").exists():
            return ModelResolution(
                resolved_path=str(candidate),
                source_kind="bundled_portable",
                local_only=True,
            )
    env_model_dir = os.environ.get("TRANSCRIBE_DF_MODEL_DIR", "").strip()
    if env_model_dir:
        candidate = Path(env_model_dir).expanduser().resolve()
        if candidate.exists() and (candidate / "config.ini").exists():
            return ModelResolution(
                resolved_path=str(candidate),
                source_kind="env",
                local_only=True,
            )
    for candidate in known_deepfilternet_model_cache_candidates(model_name):
        if candidate.exists() and (candidate / "config.ini").exists():
            return ModelResolution(
                resolved_path=str(candidate),
                source_kind="known_cache",
                local_only=True,
            )
    return ModelResolution(
        resolved_path=model_name,
        source_kind="alias",
        local_only=False,
    )


def ffmpeg_escape_filter_path(path: Path) -> str:
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:")

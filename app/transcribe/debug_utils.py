from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Mapping


def ensure_utf8_stdio() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def build_python_subprocess_env(
    base_env: Mapping[str, str] | None = None,
    *,
    pythonpath_prepend: str | None = None,
) -> dict[str, str]:
    env = dict(base_env or os.environ)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if pythonpath_prepend:
        env["PYTHONPATH"] = (
            pythonpath_prepend + os.pathsep + env["PYTHONPATH"]
            if env.get("PYTHONPATH")
            else pythonpath_prepend
        )
    return env


def append_debug_log(
    log_path: str | Path | None,
    message: str,
    *,
    run_id: str = "",
    source: str = "",
) -> None:
    if not log_path:
        return
    prefix_parts = [datetime.now().strftime("%Y-%m-%d %H:%M:%S")]
    if run_id:
        prefix_parts.append(f"run={run_id}")
    if source:
        prefix_parts.append(source)
    line = f"[{' '.join(prefix_parts)}] {message.rstrip()}\n"
    try:
        Path(log_path).parent.mkdir(parents=True, exist_ok=True)
        with Path(log_path).open("a", encoding="utf-8-sig") as fh:
            fh.write(line)
    except OSError:
        pass


def summarize_error_for_ui(text: str, *, limit: int = 220) -> str:
    single = " ".join((text or "").split())
    if len(single) <= limit:
        return single or "-"
    return single[: max(0, limit - 1)].rstrip() + "…"

from __future__ import annotations

import os
import sys
from pathlib import Path


def _candidate_roots() -> list[Path]:
    roots: list[Path] = []
    exe_dir = Path(sys.executable).resolve().parent
    roots.append(exe_dir)
    if hasattr(sys, "_MEIPASS"):
        roots.append(Path(getattr(sys, "_MEIPASS")))
    return roots


def _iter_cuda_dirs(roots: list[Path]) -> list[Path]:
    wanted = {"cublas64_12.dll", "cudnn64_9.dll", "cudart64_12.dll"}
    dirs: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        for dll_name in wanted:
            for hit in root.rglob(dll_name):
                parent = hit.resolve().parent
                key = str(parent).lower()
                if key in seen:
                    continue
                seen.add(key)
                dirs.append(parent)
    return dirs


for directory in _iter_cuda_dirs(_candidate_roots()):
    try:
        os.add_dll_directory(str(directory))
    except (AttributeError, FileNotFoundError, OSError):
        continue

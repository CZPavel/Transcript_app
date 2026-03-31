from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.transcribe.ai_enhancement import DEFAULT_AI_ENHANCEMENT_MODEL, ensure_torchaudio_compat_shim


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_AI_ENHANCEMENT_MODEL)
    parser.add_argument("--print-path", action="store_true")
    args = parser.parse_args()

    ensure_torchaudio_compat_shim()
    from df.enhance import maybe_download_model  # type: ignore

    model_dir = Path(maybe_download_model(args.model)).resolve()
    if args.print_path:
        print(model_dir)
    else:
        print(f"DeepFilterNet model ready: {model_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

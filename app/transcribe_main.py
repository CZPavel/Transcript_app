from __future__ import annotations

import sys

from app.transcribe.helper_cli import run_worker_helper_cli
from app.transcribe.preprocessing import run_preprocess_helper_cli
from app.transcribe_gui import run_gui


if __name__ == "__main__":
    if "--preprocess-helper" in sys.argv[1:]:
        raise SystemExit(run_preprocess_helper_cli(sys.argv[1:]))
    if "--worker-helper" in sys.argv[1:]:
        raise SystemExit(run_worker_helper_cli(sys.argv[1:]))
    run_gui()

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from app.transcribe.ai_enhancement import run_ai_enhance_helper_cli
from app.transcribe.env import build_environment_report_lines, inspect_runtime_environment
from app.transcribe.helper_cli import run_worker_helper_cli
from app.transcribe.preprocessing import run_preprocess_helper_cli
from app.transcribe_gui import run_gui


if __name__ == "__main__":
    if "--env-report" in sys.argv[1:]:
        parser = argparse.ArgumentParser()
        parser.add_argument("--env-report", action="store_true")
        parser.add_argument("--json", action="store_true")
        args = parser.parse_args(sys.argv[1:])
        environment = inspect_runtime_environment()
        if args.json:
            print(json.dumps(asdict(environment), ensure_ascii=False, indent=2))
        else:
            print("\n".join(build_environment_report_lines(environment)))
        raise SystemExit(0 if environment.ready else 2)
    if "--preprocess-helper" in sys.argv[1:]:
        raise SystemExit(run_preprocess_helper_cli(sys.argv[1:]))
    if "--ai-enhance-helper" in sys.argv[1:]:
        raise SystemExit(run_ai_enhance_helper_cli(sys.argv[1:]))
    if "--worker-helper" in sys.argv[1:]:
        raise SystemExit(run_worker_helper_cli(sys.argv[1:]))
    run_gui()

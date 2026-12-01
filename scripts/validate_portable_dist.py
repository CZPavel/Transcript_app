from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.transcribe.portable_validation import (
    inspect_portable_distribution,
    portable_validation_exit_code,
    render_portable_distribution_report,
)
from app.transcribe.release_info import PORTABLE_DIST_DIR_NAME


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("dist_root", nargs="?", default=f"dist/{PORTABLE_DIST_DIR_NAME}")
    parser.add_argument("--no-env-report", action="store_true")
    parser.add_argument("--write-report", default="")
    args = parser.parse_args()

    report = inspect_portable_distribution(
        Path(args.dist_root),
        run_env_report=not args.no_env_report,
    )
    rendered = render_portable_distribution_report(report)
    print(rendered, end="")
    if args.write_report:
        Path(args.write_report).write_text(rendered, encoding="utf-8")
    return portable_validation_exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())

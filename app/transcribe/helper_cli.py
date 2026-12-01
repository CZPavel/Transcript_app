from __future__ import annotations

import argparse
import os
import queue
import sys
import traceback
from pathlib import Path

from .debug_utils import append_debug_log, ensure_utf8_stdio
from .ipc import load_request_json, write_event_json_line
from .worker import TranscriptionWorker


def run_worker_helper_cli(argv: list[str] | None = None) -> int:
    ensure_utf8_stdio()
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker-helper", action="store_true")
    parser.add_argument("--request-json", type=Path, required=True)
    parser.add_argument("--gui-job", action="store_true")
    args = parser.parse_args(argv)

    request = load_request_json(args.request_json)
    append_debug_log(
        request.debug_log_path,
        f"Worker helper starting PID={os.getpid()} input={request.input_path} output_dir={request.output_dir}",
        run_id=request.run_id,
        source="helper",
    )
    events: queue.Queue = queue.Queue()
    gui_job_dir = args.request_json.parent if args.gui_job else None
    cancel_path = gui_job_dir / "cancel" if gui_job_dir is not None else None
    worker = TranscriptionWorker(request=request, output_queue=events, gui_job_dir=gui_job_dir)
    worker.start()

    completed = False
    cancelled = False
    errored = False

    try:
        while worker.is_alive() or not events.empty():
            if cancel_path is not None and cancel_path.exists():
                worker.stop()
            try:
                event = events.get(timeout=0.1)
            except queue.Empty:
                continue
            if event.kind in {"log", "error"}:
                append_debug_log(request.debug_log_path, event.message, run_id=request.run_id, source="worker")
            write_event_json_line(sys.stdout, event)
            if event.kind == "completed":
                completed = True
            elif event.kind == "cancelled":
                cancelled = True
            elif event.kind == "error":
                errored = True
    except Exception:
        append_debug_log(
            request.debug_log_path,
            "Worker helper failed while forwarding events:\n" + traceback.format_exc(),
            run_id=request.run_id,
            source="helper",
        )
        raise
    finally:
        worker.join(timeout=1.0)

    exit_code = 1
    if completed:
        exit_code = 0
    elif cancelled:
        exit_code = 2
    elif errored:
        exit_code = 1

    append_debug_log(
        request.debug_log_path,
        f"Worker helper finished PID={os.getpid()} exit_code={exit_code} completed={completed} cancelled={cancelled} errored={errored}",
        run_id=request.run_id,
        source="helper",
    )
    return exit_code

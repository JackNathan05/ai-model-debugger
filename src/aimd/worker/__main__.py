"""Run the GPU worker: python -m aimd.worker --host 127.0.0.1 --port 8001 [--dry-run]"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m aimd.worker", description="AI Model Debugger GPU worker")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--dry-run", action="store_true",
                    help="Fake runtime: no torch/GPU, well-formed fake results (also WORKER_DRY_RUN=1)")
    ap.add_argument("--log-level", default="info")
    args = ap.parse_args(argv)

    import uvicorn

    from aimd.worker.server import create_app, default_runtime, dry_run_enabled

    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    dry = args.dry_run or dry_run_enabled()
    runtime = default_runtime(dry_run=dry)
    if hasattr(runtime, "address"):
        runtime.address = f"{args.host}:{args.port}"
    # Fake results must never end up among the real worker's jobs, so a dry run has its own folder.
    app = create_app(runtime, job_folder=Path(runtime.data_dir) / ("worker_jobs_dry_run" if dry else "worker_jobs"))
    logging.getLogger("aimd.worker").info("worker starting on %s:%s (dry_run=%s)", args.host, args.port, dry)
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()

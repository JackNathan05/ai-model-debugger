"""Run the backend API: ``python -m aimd.api --port 8000``.

Configuration (environment):
- AIMD_DB_URL      default sqlite:///data/aimd.db
- AIMD_WORKER_URL  default http://localhost:8001
- AIMD_UI_DIR      default frontend/dist in the repository (the built UI, served at /)
- AIMD_DATA_DIR    default the folder holding the results directory (data/); experiment deletion
                   only removes files inside it

aimd.storage and aimd.worker are imported inside main() so this module imports even when
those packages are not installed or not built yet.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

DEFAULT_DB_URL = "sqlite:///data/aimd.db"
DEFAULT_WORKER_URL = "http://localhost:8001"


def _ensure_sqlite_dir(db_url: str) -> None:
    prefix = "sqlite:///"
    if db_url.startswith(prefix) and ":memory:" not in db_url:
        Path(db_url[len(prefix):]).parent.mkdir(parents=True, exist_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m aimd.api", description="AI Model Debugger backend API")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    import uvicorn

    from aimd.api.app import create_app
    from aimd.storage import SqlExperimentStore
    from aimd.worker.client import HttpWorkerClient

    db_url = os.environ.get("AIMD_DB_URL", DEFAULT_DB_URL)
    worker_url = os.environ.get("AIMD_WORKER_URL", DEFAULT_WORKER_URL)
    _ensure_sqlite_dir(db_url)

    ui_dir = os.environ.get("AIMD_UI_DIR")
    data_dir = os.environ.get("AIMD_DATA_DIR")
    app = create_app(SqlExperimentStore(db_url), HttpWorkerClient(worker_url),
                     ui_dir=Path(ui_dir) if ui_dir else None, data_dir=Path(data_dir) if data_dir else None)
    print(f"AIMD API on http://{args.host}:{args.port}  (db={db_url}, worker={worker_url})")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

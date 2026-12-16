"""Serve the built UI (frontend/dist) from the API (ADR-005 decision 1).

With a build present, ``/assets/*`` are static files, other files at the top of the build (e.g. a
favicon) are served as they are, and every other GET outside ``/api`` returns ``index.html`` so
client-side routes work on reload. ``/api/*`` always has priority: an unknown API path still gets
the JSON 404. Without a build, ``GET /`` explains how to make one.

The fallback runs from the 404 handler (aimd.api.errors), so it never shadows an API route and
every HTTP method on an unknown ``/api`` path keeps its existing JSON error.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

DEFAULT_UI_DIR = Path(__file__).resolve().parents[3] / "frontend" / "dist"
BUILD_COMMAND = "npm --prefix frontend run build"


def install_ui(app: FastAPI, ui_dir: Path | None) -> None:
    ui = Path(ui_dir if ui_dir is not None else DEFAULT_UI_DIR).resolve()
    index = ui / "index.html"
    if not index.is_file():
        app.state.spa_fallback = None

        @app.get("/", include_in_schema=False)
        def ui_not_built() -> JSONResponse:
            return JSONResponse({
                "message": "The API is running, but the user interface has not been built, so there is "
                           "nothing to show here yet.",
                "hint": f"Run `{BUILD_COMMAND}` in the repository folder, then restart the API and reload "
                        "this page. For UI development, run `npm --prefix frontend run dev` and open "
                        "http://localhost:5173 instead.",
                "api": "/api/health",
            })

        return

    if (ui / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=ui / "assets"), name="ui-assets")

    def fallback(request: Request) -> Response | None:
        """Response for a GET that matched no route, or None to keep the JSON 404."""
        if request.method not in ("GET", "HEAD"):
            return None
        path = request.url.path
        if path == "/api" or path.startswith("/api/") or path.startswith("/assets/"):
            return None
        rel = path.lstrip("/")
        if rel:
            candidate = (ui / rel).resolve()
            if candidate.is_file() and candidate.is_relative_to(ui):
                return FileResponse(candidate)
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    app.state.spa_fallback = fallback

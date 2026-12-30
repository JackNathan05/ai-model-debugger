"""Saved comparisons: versions of one model (aimd.watch, ADR-018: read, mark an alarm, delete) and different models (aimd.compare, ADR-017: read, delete)."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from aimd.api.errors import ApiError, not_found
from aimd.contracts import ErrorCode


class Mark(BaseModel):
    layer: int = Field(ge=0)
    feature: int = Field(ge=0)
    mark: Literal["expected", "not_important"] | None  # None takes it back; the history keeps both
    reason: str = Field(default="", max_length=1000)


def install_watch_routes(app: FastAPI, data_dir: Path | None) -> None:
    folder = Path(data_dir) / "watch" if data_dir else None
    models = Path(data_dir) / "compare" if data_dir else None
    lock = threading.Lock()

    def path(watch_id: str, folder: Path | None = folder) -> Path:
        try:
            p = folder / f"{uuid.UUID(watch_id)}.json" if folder else None
        except ValueError:
            p = None
        if p is None or not p.is_file():
            raise not_found("comparison", watch_id)
        return p

    @app.get("/api/watch")
    def every() -> dict:
        rows = []
        for f in folder.glob("*.json") if folder and folder.is_dir() else []:
            w = json.loads(f.read_text(encoding="utf-8"))
            rows.append({k: w[k] for k in ("id", "created_at", "name", "model_id", "reference", "new", "n", "enough", "uncertain")}
                        | {"alarms": len(w["alarms"]), "answers_changed": sum(a["changed"] for a in w["answers"])})
        return {"comparisons": sorted(rows, key=lambda r: r["created_at"], reverse=True)}

    @app.get("/api/watch/{watch_id}")
    def one(watch_id: str) -> dict:
        return json.loads(path(watch_id).read_text(encoding="utf-8"))

    @app.post("/api/watch/{watch_id}/marks")
    def mark(watch_id: str, body: Mark) -> dict:
        if body.mark and not body.reason.strip():
            raise ApiError(422, ErrorCode.invalid_request, "Write why this alarm is expected or not important.", "The reason stays in the history.")
        with lock:
            p = path(watch_id)
            w = json.loads(p.read_text(encoding="utf-8"))
            if not any((a["layer"], a["feature"]) == (body.layer, body.feature) for a in w["alarms"]):
                raise ApiError(422, ErrorCode.invalid_request, "This feature gave no alarm here.", "Only alarms can be marked.")
            w["marks"].setdefault(f"{body.layer}/{body.feature}", []).append(
                {"mark": body.mark, "reason": body.reason.strip(), "at": datetime.now(timezone.utc).isoformat()})
            new = p.with_suffix(".new")
            new.write_text(json.dumps(w, ensure_ascii=False), encoding="utf-8")
            new.replace(p)
        return w

    @app.delete("/api/watch/{watch_id}", status_code=204)
    def delete(watch_id: str) -> None:
        with lock:
            path(watch_id).unlink()

    @app.get("/api/comparisons")
    def comparisons() -> dict:
        rows = [json.loads(f.read_text(encoding="utf-8")) for f in models.glob("*.json")] if models and models.is_dir() else []
        return {"comparisons": sorted(({k: r[k] for k in ("id", "created_at", "name", "sets")} for r in rows), key=lambda r: r["created_at"], reverse=True)}

    @app.get("/api/comparisons/{comparison_id}")
    def comparison(comparison_id: str) -> dict:
        return json.loads(path(comparison_id, models).read_text(encoding="utf-8"))

    @app.delete("/api/comparisons/{comparison_id}", status_code=204)
    def delete_comparison(comparison_id: str) -> None:
        path(comparison_id, models).unlink()

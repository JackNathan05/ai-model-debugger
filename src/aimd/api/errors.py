"""Error handling for the API backend.

Every error leaves the API as ``{"error": JobError}`` with a plain-language ``message`` and,
where possible, a ``hint`` saying what the user can do (PRD Phase 1.1: "Unsupported
configurations produce understandable errors").
"""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from aimd.contracts import ErrorCode, JobError
from aimd.ports import NotFoundError, WorkerUnavailableError
from aimd.registry import Registry, RegistryError

log = logging.getLogger("aimd.api")

WORKER_UNAVAILABLE_MESSAGE = "The GPU worker could not be reached, so this action cannot run right now."
WORKER_UNAVAILABLE_HINT = (
    "Check that the worker is running (python -m aimd.worker) and that AIMD_WORKER_URL points to it, "
    "then try again."
)


class ApiError(Exception):
    """An error with an HTTP status and a user-facing JobError body."""

    def __init__(self, status_code: int, code: ErrorCode, message: str, hint: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.error = JobError(code=code, message=message, hint=hint)


def error_response(status_code: int, error: JobError) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": error.model_dump(mode="json")})


def not_found(what: str, ident: str) -> ApiError:
    return ApiError(
        404,
        ErrorCode.not_found,
        f"No {what} with id {ident!r} exists.",
        f"Check the {what} id; it may have been typed incorrectly or belong to another database.",
    )


def worker_unavailable(detail: str | None = None) -> ApiError:
    message = WORKER_UNAVAILABLE_MESSAGE
    if detail:
        message = f"{message} ({detail})"
    return ApiError(503, ErrorCode.worker_unavailable, message, WORKER_UNAVAILABLE_HINT)


def registry_error(registry: Registry, exc: RegistryError, model_id: str | None) -> ApiError:
    """Map a RegistryError to unsupported_model (unknown model) or incompatible_assets."""
    known_models = {m.id for m in registry.models}
    if model_id is not None and model_id not in known_models:
        return ApiError(
            400,
            ErrorCode.unsupported_model,
            str(exc),
            "Pick one of the supported models listed under GET /api/models.",
        )
    hint = "Pick a transcoder set made for this model (see GET /api/models)."
    if model_id is not None and model_id in known_models:
        options = [t.id for t in registry.transcoder_sets if t.model_id == model_id]
        if options:
            hint = f"Pick a transcoder set made for {model_id!r}: {', '.join(options)}."
    return ApiError(400, ErrorCode.incompatible_assets, str(exc), hint)


def _format_validation_errors(exc: RequestValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors()[:5]:
        loc = [str(p) for p in err.get("loc", ()) if p not in ("body", "query", "path")]
        field = ".".join(loc) or "request body"
        parts.append(f"{field}: {err.get('msg', 'invalid value')}")
    more = len(exc.errors()) - len(parts)
    if more > 0:
        parts.append(f"and {more} more problem(s)")
    return "; ".join(parts)


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        return error_response(exc.status_code, exc.error)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError) -> JSONResponse:
        return error_response(
            422,
            JobError(
                code=ErrorCode.invalid_request,
                message=f"The request was not valid. {_format_validation_errors(exc)}",
                hint="Correct the listed fields and send the request again.",
            ),
        )

    @app.exception_handler(WorkerUnavailableError)
    async def _worker_unavailable(_: Request, exc: WorkerUnavailableError) -> JSONResponse:
        err = worker_unavailable(str(exc) or None)
        return error_response(err.status_code, err.error)

    @app.exception_handler(NotFoundError)
    async def _not_found(_: Request, exc: NotFoundError) -> JSONResponse:
        detail = exc.args[0] if exc.args else "the requested item"
        return error_response(
            404,
            JobError(code=ErrorCode.not_found, message=f"Not found: {detail}.", hint="Check the id."),
        )

    @app.exception_handler(RegistryError)
    async def _registry(_: Request, exc: RegistryError) -> JSONResponse:
        return error_response(400, JobError(code=ErrorCode.incompatible_assets, message=str(exc)))

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException) -> Response:
        if exc.status_code == 404:
            spa = getattr(request.app.state, "spa_fallback", None)  # aimd.api.ui: client-side routes
            page = spa(request) if spa is not None else None
            if page is not None:
                return page
            error = JobError(
                code=ErrorCode.not_found,
                message="This API address does not exist.",
                hint="Check the URL; all endpoints are under /api.",
            )
        elif exc.status_code == 405:
            error = JobError(
                code=ErrorCode.invalid_request,
                message="This API address does not accept that HTTP method.",
            )
        else:
            error = JobError(code=ErrorCode.invalid_request, message=str(exc.detail))
        return error_response(exc.status_code, error)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        log.exception("Unhandled error in API request")
        return error_response(
            500,
            JobError(
                code=ErrorCode.internal,
                message="Something went wrong inside the API server.",
                hint="Try again; if it keeps happening, check the API server log for details.",
            ),
        )

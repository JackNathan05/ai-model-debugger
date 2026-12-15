"""HttpWorkerClient: aimd.ports.WorkerClient over HTTP (httpx)."""

from __future__ import annotations

import httpx

from aimd.contracts import (
    ErrorCode,
    FitCheckRequest,
    FitCheckResponse,
    JobError,
    JobInfo,
    JobRequest,
    WorkerCapabilities,
)
from aimd.ports import NotFoundError, WorkerRequestError, WorkerUnavailableError

__all__ = ["HttpWorkerClient", "WorkerRequestError"]


class HttpWorkerClient:
    def __init__(self, base_url: str = "http://localhost:8001", timeout: float = 30.0,
                 transport: httpx.BaseTransport | None = None):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "HttpWorkerClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ transport
    def _request(self, method: str, path: str, json: dict | None = None,
                 params: dict | None = None) -> httpx.Response:
        try:
            resp = self._client.request(method, path, json=json, params=params)
        except (httpx.TransportError, httpx.TimeoutException) as e:
            raise WorkerUnavailableError(f"Worker at {self.base_url} is unreachable: {e}") from e
        if resp.status_code == 404:
            raise NotFoundError(path)
        if resp.status_code >= 400:
            raise WorkerRequestError(resp.status_code, self._parse_error(resp))
        return resp

    @staticmethod
    def _parse_error(resp: httpx.Response) -> JobError:
        try:
            return JobError.model_validate(resp.json()["error"])
        except Exception:
            code = ErrorCode.worker_unavailable if resp.status_code >= 500 else ErrorCode.invalid_request
            return JobError(code=code, message=f"Worker returned HTTP {resp.status_code}: {resp.text[:500]}")

    # ------------------------------------------------------------------ WorkerClient
    def health(self) -> dict:
        return self._request("GET", "/health").json()

    def capabilities(self) -> WorkerCapabilities:
        return WorkerCapabilities.model_validate(self._request("GET", "/capabilities").json())

    def fit_check(self, request: FitCheckRequest) -> FitCheckResponse:
        resp = self._request("POST", "/fit-check", json=request.model_dump(mode="json"))
        return FitCheckResponse.model_validate(resp.json())

    def submit(self, request: JobRequest) -> JobInfo:
        resp = self._request("POST", "/jobs", json=request.model_dump(mode="json"))
        return JobInfo.model_validate(resp.json())

    def status(self, job_id: str) -> JobInfo:
        return JobInfo.model_validate(self._request("GET", f"/jobs/{job_id}").json())

    def result(self, job_id: str) -> dict:
        return self._request("GET", f"/jobs/{job_id}/result").json()

    def cancel(self, job_id: str) -> JobInfo:
        return JobInfo.model_validate(self._request("POST", f"/jobs/{job_id}/cancel").json())

    def activations(self, job_id: str, component: str, layer: int | None = None,
                    positions: list[int] | None = None, summary: bool = True) -> dict:
        params: dict = {"component": str(getattr(component, "value", component)),
                        "summary": "true" if summary else "false"}
        if layer is not None:
            params["layer"] = str(layer)
        if positions is not None:
            params["positions"] = ",".join(str(p) for p in positions)
        return self._request("GET", f"/jobs/{job_id}/activations", params=params).json()

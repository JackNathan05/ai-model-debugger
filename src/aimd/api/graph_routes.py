"""Attribution graph endpoints: saved graphs of an experiment and hidden connections (PRD 1.3).

The worker returns, with each attribute result, a bounded "reserve" of edges that are not in the
displayed graph (removed by pruning or by the display caps; see RESERVE_EDGES_PER_NODE and
MAX_RESERVE_EDGES in aimd.worker.runtime). The API stores the reserve once, next to the result,
and drops it from the result the UI downloads. "Expand inputs/outputs" then pages through it here,
so the API never reads the worker's disk (the worker may be a rented GPU elsewhere).

The reserve is stored with the ExperimentStore's result storage under the key
"<job_id>.graph-reserve", so no new storage interface is needed.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Literal

from fastapi import FastAPI, Query

from aimd.api.errors import ApiError, not_found
from aimd.contracts import ErrorCode, JobStatus, JobType
from aimd.ports import ExperimentStore, NotFoundError

RESERVE_SUFFIX = ".graph-reserve"
MAX_NEIGHBOURS = 200
_CACHE_SIZE = 4


def reserve_key(job_id: str) -> str:
    return f"{job_id}{RESERVE_SUFFIX}"


def split_graph_reserve(store: ExperimentStore, job_id: str, payload: dict) -> dict:
    """Store an attribute result's reserve on its own and return the result without it."""
    if payload.get("kind") != "attribute" or "reserve" not in payload:
        return payload
    reserve = payload.pop("reserve")
    if reserve:
        store.save_result(reserve_key(job_id), reserve)
    return payload


class _Index:
    """A reserve indexed by node id: incoming and outgoing edges, strongest first."""

    def __init__(self, reserve: dict):
        self.nodes: list[dict] = reserve.get("nodes", [])
        incoming: dict[int, list[tuple[int, int, float]]] = {}
        outgoing: dict[int, list[tuple[int, int, float]]] = {}
        for s, t, w in reserve.get("edges", []):
            incoming.setdefault(t, []).append((s, t, w))
            outgoing.setdefault(s, []).append((s, t, w))
        for d in (incoming, outgoing):
            for lst in d.values():
                lst.sort(key=lambda e: -abs(e[2]))
        self.incoming, self.outgoing = incoming, outgoing
        self.by_id = {n["id"]: i for i, n in enumerate(self.nodes)}


def install_graph_routes(app: FastAPI, store: ExperimentStore) -> None:
    cache: OrderedDict[str, _Index] = OrderedDict()
    lock = threading.Lock()

    def index_for(job_id: str) -> _Index:
        with lock:
            if job_id in cache:
                cache.move_to_end(job_id)
                return cache[job_id]
        try:
            reserve = store.get_result(reserve_key(job_id))
        except NotFoundError:
            try:
                store.get_result(job_id)
            except NotFoundError:
                raise ApiError(
                    409, ErrorCode.invalid_request,
                    "This graph has not been loaded yet, so its hidden connections are not available.",
                    "Open the graph first, then expand the node again.",
                ) from None
            raise ApiError(
                404, ErrorCode.not_found,
                "This graph was built before hidden connections were saved with it, so only the "
                "connections on screen can be shown.",
                "Rebuild the graph to be able to load more connections from the full graph.",
            ) from None
        idx = _Index(reserve)
        with lock:
            cache[job_id] = idx
            while len(cache) > _CACHE_SIZE:
                cache.popitem(last=False)
        return idx

    @app.get("/api/jobs/{job_id}/graph/neighbours")
    def graph_neighbours(
        job_id: str,
        node: str = Query(..., description="Node id, e.g. f:L12:P3:4567"),
        direction: Literal["in", "out"] = Query("in", description="in = upstream inputs, out = downstream outputs"),
        limit: int = Query(25, ge=1, le=MAX_NEIGHBOURS),
        offset: int = Query(0, ge=0),
    ) -> dict:
        """Connections of a node that are not in the displayed graph, strongest first, paged."""
        try:
            job = store.get_job(job_id)
        except NotFoundError:
            raise not_found("job", job_id) from None
        if job.job_type is not JobType.attribute:
            raise ApiError(409, ErrorCode.invalid_request,
                           f"This is a {job.job_type.value} job; only attribute jobs have a graph.")
        idx = index_for(job_id)
        i = idx.by_id.get(node)
        edges = [] if i is None else (idx.incoming if direction == "in" else idx.outgoing).get(i, [])
        page = edges[offset:offset + limit]
        other = {s if direction == "in" else t for s, t, _ in page}
        return {
            "job_id": job_id,
            "node": node,
            "direction": direction,
            "total": len(edges),
            "offset": offset,
            "limit": limit,
            "edges": [{"source": idx.nodes[s]["id"], "target": idx.nodes[t]["id"], "weight": w} for s, t, w in page],
            "nodes": [idx.nodes[j] for j in sorted(other)],
        }

    @app.get("/api/experiments/{experiment_id}/graphs")
    def list_graphs(experiment_id: str) -> list[dict]:
        """The experiment's finished attribution graphs, newest first, with the tokens each explains."""
        try:
            store.get_experiment(experiment_id)
        except NotFoundError:
            raise not_found("experiment", experiment_id) from None
        jobs = [j for j in store.list_jobs(experiment_id)
                if j.job_type is JobType.attribute and j.status is JobStatus.succeeded]
        out = []
        for j in reversed(jobs):
            entry: dict = {"job_id": j.job_id, "created_at": j.created_at.isoformat(),
                           "finished_at": j.finished_at.isoformat() if j.finished_at else None,
                           "targets": None, "target_mode": None, "n_nodes": None, "n_edges": None,
                           "has_reserve": None}
            try:
                r = store.get_result(j.job_id)
            except NotFoundError:
                out.append(entry)
                continue
            pruning = r.get("pruning") or {}
            entry.update(
                targets=r.get("logit_targets"),
                target_mode=pruning.get("target_mode", "auto"),
                n_nodes=len(r.get("nodes", [])),
                n_edges=len(r.get("edges", [])),
                has_reserve="n_reserve_edges" in pruning,
            )
            out.append(entry)
        return out

"""Circuits, API side (ADR-008).

The worker finds a circuit in the graph it saved; the API adds what only it knows (which features are
broad, the prompt's words), checks that a test switches off exactly the circuit's features, and compares
saved circuits across prompts. A circuit is a candidate until a test of it reaches evidence level 2.
"""

from __future__ import annotations

from typing import Callable

from fastapi import FastAPI, Query

from aimd.api.errors import ApiError, not_found
from aimd.api.readings import reading
from aimd.contracts import (
    AloneParams,
    CircuitParams,
    ElsewhereParams,
    ErrorCode,
    Experiment,
    FeatureRef,
    InterveneParams,
    JobInfo,
    JobStatus,
    JobType,
)
from aimd.dictionary.store import DictionaryStore
from aimd.ports import ExperimentStore, NotFoundError

FetchResult = Callable[[str], dict]
PAGE = 200


def _bad(message: str, hint: str | None = None) -> ApiError:
    return ApiError(400, ErrorCode.invalid_request, message, hint)


class CircuitSupport:
    def __init__(self, store: ExperimentStore, fetch_result: FetchResult,
                 dictionary: Callable[[str], DictionaryStore | None]):
        self.store = store
        self.fetch_result = fetch_result
        self.dictionary = dictionary

    def _job(self, experiment: Experiment, job_id: str, kind: JobType, what: str) -> JobInfo:
        try:
            job = self.store.get_job(job_id)
        except NotFoundError:
            raise not_found(what, job_id) from None
        if job.experiment_id != experiment.id or job.job_type is not kind:
            raise _bad(f"Job {job_id!r} is not a {what} of this experiment.")
        return job

    # -- submit ------------------------------------------------------------------------------
    def prepare(self, experiment: Experiment, params: CircuitParams) -> CircuitParams:
        self._job(experiment, params.graph_job_id, JobType.attribute, "graph")
        graph = self.fetch_result(params.graph_job_id)
        dictionary = self.dictionary(experiment.load.transcoder_set_id)
        broad = dictionary.broad_features() if dictionary is not None else None
        if params.exclude_broad and broad is None:
            raise _bad("Broad features cannot be left out: this feature set has no example texts, so it is not "
                       "known which features are broad.", "Search again with broad features included.")
        return params.model_copy(update={
            "input_tokens": list(graph.get("input_tokens") or []),
            "broad": None if broad is None else [FeatureRef(layer=a, feature=b) for a, b in broad]})

    def prepare_test(self, experiment: Experiment, params: InterveneParams) -> InterveneParams:
        """Only a test of a whole circuit gets the looser controls (ADR-008 decision 9). A test locked before ADR-010 Amendment 4, and a
        repeat of an earlier run, keep the way of comparing they were saved with."""
        if params.circuit_job_id is None:
            old = params.reproduces_job_id is not None or "control_match" in params.model_fields_set
            return params.model_copy(update={"control_match": "close" if old and params.control_match == "close" else "word"})
        self._job(experiment, params.circuit_job_id, JobType.circuit, "circuit")
        circuit = self.fetch_result(params.circuit_job_id)
        members = {(f["layer"], f["position"], f["feature"]) for f in circuit["features"]}
        changed = [(iv.layer, iv.position, iv.feature) for iv in params.interventions]
        if len(changed) != len(members) or set(changed) != members or any(iv.op != "suppress"
                                                                         for iv in params.interventions):
            raise _bad("A circuit test must switch off exactly the features of that circuit.",
                       "Use the Test button of the circuit, or run the change as a combined intervention.")
        return params.model_copy(update={"control_match": "loose",
                                         "target_token_id": circuit["target"]["token_id"]})

    def prepare_alone(self, experiment: Experiment, params: AloneParams | ElsewhereParams) -> AloneParams | ElsewhereParams:
        """Whether a circuit is enough, or well tested, is about exactly its features and its output token (ADR-016)."""
        if isinstance(params, ElsewhereParams) and len({p.strip() for p in params.others} | {experiment.prompt.strip()}) != len(params.others) + 1:
            raise _bad("Each other prompt must be different, and none can be the circuit's own prompt.")
        if params.circuit_job_id is None:
            return params
        self._job(experiment, params.circuit_job_id, JobType.circuit, "circuit")
        circuit = self.fetch_result(params.circuit_job_id)
        members = {(f["layer"], f["position"], f["feature"]) for f in circuit["features"]}
        if len(params.features) != len(members) or {(f.layer, f.position, f.feature) for f in params.features} != members:
            raise _bad("This test must use exactly the features of that circuit.", "Use the buttons of the circuit.")
        return params.model_copy(update={"target_token_id": circuit["target"]["token_id"]})

    # -- saved circuits ----------------------------------------------------------------------
    def saved(self, experiment: Experiment) -> list[dict]:
        """The experiment's finished circuits, newest first, with the best evidence any test of each reached."""
        jobs = [j for j in self.store.list_jobs(experiment.id) if j.status is JobStatus.succeeded]
        levels: dict[str, int] = {}
        read: dict[str, dict[str, dict]] = {}  # circuit -> the newest reading of each stronger test
        for j in jobs:
            if j.job_type in (JobType.alone, JobType.elsewhere) and (r := self._load(j.job_id)) and r.get("circuit_job_id"):
                read.setdefault(r["circuit_job_id"], {})[j.job_type.value] = reading(r) | {"job_id": j.job_id}
            if j.job_type is JobType.intervene:
                r = self._load(j.job_id)
                level = ((r or {}).get("evidence") or {}).get("level")
                if level is not None and r.get("circuit_job_id"):
                    levels[r["circuit_job_id"]] = max(level, levels.get(r["circuit_job_id"], 0))
        out = []
        for j in reversed(jobs):
            r = self._load(j.job_id) if j.job_type is JobType.circuit else None
            if r is not None:
                out.append({"job_id": j.job_id, "experiment_id": experiment.id, "prompt": experiment.prompt,
                            "created_at": j.created_at.isoformat(), "evidence_level": levels.get(j.job_id),
                            "enough": read.get(j.job_id, {}).get("alone"), "well_tested": read.get(j.job_id, {}).get("elsewhere"),
                            "graph_job_id": r["graph_job_id"], "target": r["target"], "size": r["size"],
                            "n_features": len(r["features"]), "share_carried": r["share_carried"],
                            "exclude_broad": r["exclude_broad"], "is_alternative": bool(r["excluded"]),
                            "_result": r})
        return out

    def _load(self, job_id: str) -> dict | None:
        try:
            return self.fetch_result(job_id)
        except ApiError:
            return None

    def same_setup(self, experiment: Experiment) -> list[dict]:
        """Circuits of every experiment on the same model and feature set: only those share feature numbers."""
        key = (experiment.load.model_id, experiment.load.transcoder_set_id)
        out, offset = [], 0
        while page := self.store.list_experiments(limit=PAGE, offset=offset):
            offset += len(page)
            for e in page:
                if (e.load.model_id, e.load.transcoder_set_id) == key:
                    out += self.saved(e)
        return sorted(out, key=lambda c: c["created_at"], reverse=True)


def patterns(circuits: list[dict]) -> list[dict]:
    """Features in the circuits of two or more different prompts, most prompts first. Matched by layer and
    feature number; the word may differ. Several circuits of one prompt count once."""
    uses: dict[tuple[int, int], dict[str, dict]] = {}
    broad: dict[tuple[int, int], bool | None] = {}
    for c in circuits:  # newest first, so each prompt keeps its newest circuit with the feature
        for f in c["_result"]["features"]:
            key = (f["layer"], f["feature"])
            broad.setdefault(key, f["broad"])
            tokens = c["_result"]["input_tokens"]
            word = tokens[f["position"]] if f["position"] < len(tokens) else None
            use = uses.setdefault(key, {}).setdefault(
                c["prompt"], {"job_id": c["job_id"], "prompt": c["prompt"], "target": c["target"]["token"],
                              "words": [], "importance": 0.0})
            if use["job_id"] == c["job_id"]:
                use["words"].append(word)
                use["importance"] = max(use["importance"], f["importance"])
    rows = [{"layer": k[0], "feature": k[1], "broad": broad[k], "n_prompts": len(u), "uses": list(u.values())}
            for k, u in uses.items() if len(u) > 1]
    return sorted(rows, key=lambda r: (-r["n_prompts"], -sum(u["importance"] for u in r["uses"]),
                                       r["layer"], r["feature"]))


def install_circuit_routes(app: FastAPI, store: ExperimentStore, support: CircuitSupport) -> None:
    @app.get("/api/experiments/{experiment_id}/circuits")
    def list_circuits(experiment_id: str,
                      all_prompts: bool = Query(False, description="Also circuits of other experiments on the same "
                                                                   "model and feature set")) -> dict:
        """Saved circuits, newest first, and the features that repeat across prompts."""
        try:
            experiment = store.get_experiment(experiment_id)
        except NotFoundError:
            raise not_found("experiment", experiment_id) from None
        found = support.same_setup(experiment) if all_prompts else support.saved(experiment)
        return {"circuits": [{k: v for k, v in c.items() if k != "_result"} for c in found],
                "n_prompts": len({c["prompt"] for c in found}),
                "patterns": patterns(found) if all_prompts else []}
